"""
Rewrite nests that only accumulate scalars so that the device can run them.

A nest such as

    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          p = abs(u(i,j,k)) / dx
          umax = max(umax, p)
          if (v(i,j,k) > 0) count = count + 1
        end do
      end do
    end do

leaves nothing behind but ``umax`` and ``count``. No array element records one
iteration's result, so the nest cannot become an ordinary entry. It is replaced
by nests that can, and a few host statements:

* a nest gives each of up to ``SLOTS`` device threads every ``SLOTS``-th
  iteration of the original nest, in the original order, and stores what the
  thread accumulated in one element of a partial-result array;
* a second nest folds those partial results into ``FINAL`` values;
* the host brings the ``FINAL`` values back and folds them into the variables.

A nest of at most ``DIRECT`` iterations skips the middle step: ``FINAL``
threads take every ``FINAL``-th iteration. Nests that directly follow each
other bring their values back in one trip, unless a later one reads what an
earlier one accumulates. So do the nests over the arrays that loops around a
nest choose (``do j``, ``do i``, ``do k = 1, size(faces(i, j)%points)``): the
loops are written again, to start every array's nests before the one trip and
to fold every array's values after it. The original nest stays in place for
the time the values are not on the device.

A variable that a later nest reads does not come back at all: it is kept as
the one element of an array, the final values are folded into it by a nest,
and the scalar statements and the conditions between the nests that only
it decides are written for the device (``_keep_on_device``).

Maximum, minimum, integer sums and logical accumulation give the same result in
any order, so such nests are rewritten wherever they are found. A sum of reals
depends on the order of its terms: it is rewritten only where the source says
the order is free, with an OpenMP ``reduction`` clause (which the preparation
turns into the directive below) or with the directive itself:

    !$fort reduction(+: total) [private(p, q)]

or in a routine whose sums the description leaves in any order (its
``reorder_sums``, the ``unordered`` of the passes here).

The device order is fixed, so a run repeats its sums exactly, but they differ
in rounding from a serial host sum. A nest in the body of another loop is
rewritten only with the directive, whatever it accumulates: without it the
outer loop may be a nest whose every iteration accumulates for itself.
``private`` names scalars the nest assigns that carry no value out of it;
without it, such a scalar must be declared in the routine and not be named again
after the nest.

A nest with the directive may accumulate scalars beside other assignments. It is
split in two, each with the IFs around its statements
(``_split_accumulations``). The accumulations go first where they read an
element before the nest writes it, as here, and second otherwise:

    !$fort reduction(max: s)
    do i = 1, size(x)
      s = max(s, abs(x(i)))
      if (x(i) > 0) x(i) = x(i) + 1
    end do

A nest may also sum into elements of an array that its outer loops choose,
beside whatever else it does:

    !$fort reduction(+: profile)
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          profile(k) = profile(k) + flux(i,j,k)
          ...

Each element is the sum of what one iteration of the loop over ``k`` adds, one
term after another: as an entry, the nest would run the two inner loops inside
each of ``nz`` device threads. Where the directive (or the OpenMP clause) says
the order is free, ``lower_element_sums`` sums per iteration of all the loops
but the innermost first, into an array the routine keeps, and a nest after it
adds those sums to the elements: the device runs one short loop in each of many
threads, twice. The order is fixed, and it is the same on the host.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import cached_property
from textwrap import dedent
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.openmp import is_ordinary_comment
from compiler.frontend.resolver import Resolver
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    find_header,
    find_index_of,
    find_parent_begun_by,
    find_parent_of_kind,
    find_part,
    get_assignment_target,
    get_assignment_value,
    get_condition,
    get_conditional_statement,
    get_construct_name,
    get_label,
    get_reference_name,
    get_source_line,
    is_inside,
    kind_of,
    list_children,
    list_constructor_values,
    parse_alone,
    parse_fortran_once,
    require_part,
    walk_ancestors,
    walk_parent_pairs,
    walk_variable_names,
    widen_to_one_line_if,
)
from compiler.frontend.uses import read_use_statement
from compiler.ir.integers import INTEGER_MAX, INTEGER_MIN, write_integer
from compiler.resident.associations import Scopes
from compiler.resident.change_summaries import (
    FunctionSummaries,
    list_explicit_calls,
    list_own_statements,
    may_access_exposed_storage,
)
from compiler.resident.editing import (
    INDENT,
    OPENMP_ONLY_LINE,
    Code,
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    compile_name_pattern,
    find_closing_parenthesis,
    make_margin,
    read_code,
    read_comment,
    read_indent,
    rename_in_lines,
    split_comment,
)
from compiler.resident.elements import (
    ELEMENT_OPERATIONS,
    list_element_places,
    rewrite_element,
)
from compiler.resident.iteration_space import Row, are_disjoint, describe_row
from compiler.resident.names import (
    ALWAYS_CALLING,
    ELEMENTAL,
    Entity,
    Modules,
    Names,
    Unchanged,
    compute_once,
    list_subscripts,
)
from compiler.resident.routines import (
    LOOP,
    NEST_STATEMENTS,
    SMALL_ARRAY_ELEMENTS,
    Counting,
    Declaration,
    Kept,
    Loop,
    Place,
    Rewrite,
    Routine,
    RoutinePatterns,
    Selected,
    collect_escaping_names,
    find_declarations_end,
    find_do_variable,
    list_names_in,
    list_referenced_names,
    list_routines,
    list_type_declarations,
    normalize,
    read_constant_bounds,
    read_entity_name,
    read_header,
    read_line_span,
)
from compiler.resident.switches import write_switch, write_switch_test
from compiler.scopes.line_maps import GivenLines
from compiler.scopes.numerical import ARRAY_INQUIRIES
from compiler.scopes.resident_syntax import (
    DO_CONSTRUCT,
    DO_STATEMENT,
    collect_assigned_names,
    collect_inquired_arguments,
    find_target_base,
)
from compiler.scopes.segments import (
    ALONE,
    IF_PARTS,
    REDUCTION_LINE,
    count_collapsed_loops,
    parse_license,
    read_private_names,
    write_private_marker,
)

from .storage import write_allocation_lines

SLOTS = 65536
FINAL = 256

# A nest with at most this many iterations stores FINAL partial results
# directly.
DIRECT = SLOTS

# The nests a rewrite writes: SLOTS partial results, their fold into FINAL
# values, and FINAL partial results stored directly.
LOWERED_NESTS = 3

# What the name of the loop variable ends with that runs over the one element of
# an array which keeps a value on the device.
_ONE = "_one"

# A line that opens a loop without a name or a label, and one that closes a
# loop.
_DO_LINE = re.compile(r"(?i)\s*do\b")
_END_DO_LINE = re.compile(r"(?i)\s*end\s*do\b")


def write_original_marker(tag: str) -> str:
    """
    Write the comment that stands in the original nest of a rewritten reduction.

    The original nest runs where the rewritten nests do not.
    For the tag ``fort_red1_``, the comment is ``! fort_red1_original``.
    """
    return f"! {tag}original"


# What an operator accumulates with, as an assignment or a directive writes it.
# None for an operator whose accumulation is not rewritten.
_OPERATORS = {
    "+": "+",
    "-": "+",
    "max": "max",
    "min": "min",
    ".or.": ".or.",
    ".and.": ".and.",
    "ior": None,
    "iand": None,
    "ieor": None,
    "*": None,
    ".eqv.": None,
    ".neqv.": None,
}

# The names under which a rewritten nest uses what gives a REAL maximum or
# minimum its first value.
_IEEE_VALUE = f"{Prefix.REDUCTION}_ieee_value"
_NEGATIVE_INFINITY, _POSITIVE_INFINITY = (
    f"{Prefix.REDUCTION}_negative_inf",
    f"{Prefix.REDUCTION}_positive_inf",
)

# An integer that counts the iterations of any nest.
_WIDE = "integer(selected_int_kind(18))"

_DIRECTIVE = re.compile(r"\s*!\$")


@dataclass(frozen=True)
class _Tag:
    """
    The prefix of the names that the rewrite of one nest introduces, and the
    families of names made of it.

    As text it is the prefix: ``f"{tag}slot"`` is the name of the nest's
    ``slot``.
    """

    # Such as ``fort_red1_`` for the first rewritten nest of a source.
    prefix: str

    @classmethod
    def make(cls, number: int) -> _Tag:
        """Make the tag of the ``number``-th rewritten nest of a source."""
        return cls(f"{Prefix.REDUCTION}{number}_")

    def __str__(self) -> str:
        return self.prefix

    def write_on_test(self) -> str:
        """Use slots only where a default integer can count all iterations."""
        return (
            f"{self}on = {self}wide > 0 .and. {self}wide <= huge({self}total)"
        )

    def name_low(self, axis: int) -> str:
        """Name the lower bound of the ``axis``-th loop."""
        return f"{self}l{axis}"

    def name_stride(self, axis: int) -> str:
        """Name the step of the ``axis``-th loop."""
        return f"{self}s{axis}"

    def name_trips(self, axis: int) -> str:
        """Name the number of iterations of the ``axis``-th loop."""
        return f"{self}n{axis}"

    def name_copy(self, name: str) -> str:
        """Name the nest's own copy of a scalar it assigns or counts with."""
        return f"{self}v_{name}"

    def name_accumulator(self, index: int) -> str:
        """
        Name what one device thread accumulates of the ``index``-th variable.
        """
        return f"{self}a{index}"

    def name_partial(self, index: int) -> str:
        """
        Name the array of the partial results of the ``index``-th variable.
        """
        return f"{self}p{index}"

    def name_final(self, index: int) -> str:
        """Name the array of the final values of the ``index``-th variable."""
        return f"{self}q{index}"

    def name_identity(self, index: int) -> str:
        """
        Name the value that a maximum or minimum of the ``index``-th variable
        starts from.
        """
        return f"{self}i{index}"


def _classify_type(dtype: str) -> str | None:
    """
    Classify a type spec as ``real``, ``integer`` or ``logical``.

    None for any other type, and for an INTEGER or a LOGICAL of a stated kind.
    """
    text = " ".join(dtype.lower().split())
    if text.startswith(("real", "double precision")):
        return "real"
    return {"integer": "integer", "logical": "logical"}.get(text)


def _leads_sum(value: Base, leading: Callable[[Base], bool]) -> bool:
    """
    Tell whether ``value`` is a chain of additions and subtractions that what
    ``leading`` accepts leads.

    In ``total + a - b``, ``total`` leads the chain.
    """
    node = value
    while kind_of(node) == "Level_2_Expr" and len(node.items) == 3:
        node = node.items[0]
    return leading(node)


def _read_operator(statement: Base, name: str) -> str | None:
    """
    Read how one assignment to ``name`` accumulates.

    Returns ``+`` for ``s = s + x``, ``s = s - x`` and ``s = x + s``, ``max``
    or ``min`` for ``s = max(s, x)`` and ``s = min(x, s)``, ``.or.`` or
    ``.and.`` for ``s = s .or. x`` and ``s = s .and. x``, ``.or.`` for
    ``s = .true.`` and ``.and.`` for ``s = .false.``.
    None when the assignment does something else.
    """
    value = statement.items[2]
    kind = kind_of(value)
    occurrences = list_names_in(value).count(name)

    if kind == "Logical_Literal_Constant" and not occurrences:
        return ".or." if str(value).lower() == ".true." else ".and."

    if occurrences != 1:
        return None

    if kind == "Level_2_Expr":
        # name + a - b ...: the variable leads a chain of additions, or closes
        # one addition.
        if (
            kind_of(value.items[2]) == "Name"
            and str(value.items[2]).lower() == name
        ):
            return "+" if value.items[1] == "+" else None
        return (
            "+"
            if _leads_sum(
                value,
                lambda node: (
                    kind_of(node) == "Name" and str(node).lower() == name
                ),
            )
            else None
        )

    if kind == "Intrinsic_Function_Reference" and str(
        value.items[0]
    ).lower() in {"max", "min"}:
        arguments = getattr(value.items[1], "items", ())
        if any(
            kind_of(item) == "Name" and str(item).lower() == name
            for item in arguments
        ):
            return str(value.items[0]).lower()
        return None

    if kind in {"Equiv_Operand", "Or_Operand"} and any(
        kind_of(item) == "Name" and str(item).lower() == name
        for item in (value.items[0], value.items[2])
    ):
        return str(value.items[1]).lower()
    return None


class _Reduction(NamedTuple):
    """
    How a nest accumulates a variable: the operator, the category of its type,
    and its type spec.
    """

    # What the nest accumulates with: "+", "max", "min", ".or." or ".and.".
    operator: str

    # "real", "integer" or "logical".
    category: str

    dtype: str


@dataclass
class _Nest:
    # The loops distributed among slots, outermost first.
    loops: list[Counting]

    # First and last line of the innermost prefix loop's body.
    body: tuple[int, int]

    # By the variable the nest accumulates.
    reductions: dict[str, _Reduction]

    # The type spec of each scalar the nest assigns.
    temporaries: dict[str, str]

    # The maximum trip count where the last loop depends on outer ones.
    varying: Row | None = None


class _Lowered(TypedDict):
    """
    The lines that replace one nest, the declarations they need, and the names
    of its flag and folded results.
    """

    setup: list[str]
    device: list[str]
    host: list[str]
    bounds: list[str]
    declarations: list[str]
    infinity: bool
    on: str
    indent: str
    finals: list[str]
    folded: list[str]
    nests: int


class RewrittenReduction(Place):
    """
    A rewritten nest: the prefix of the names its rewrite introduced, and the
    variables it accumulates.
    """

    tag: str
    variables: list[str]

    # The nest stands in loops that go from array to array, and the values of
    # all the arrays come back at once.
    listed: NotRequired[bool]

    # The variables whose values stay on the device, and the nests the rewrite
    # wrote.
    kept: NotRequired[list[str]]
    nests: NotRequired[int]


class SplitNest(Place):
    """
    A nest that accumulated scalars beside other assignments, split in two
    before its accumulations were rewritten (see ``_split_accumulations``).
    """

    # The scalars that one of the two nests accumulates.
    split: list[str]


ReductionRecord = Kept | RewrittenReduction | SplitNest


def _list_prefix_loops(
    nest: Base, assigned: Collection[str]
) -> tuple[list[Counting], Base]:
    """
    List the loops of the nest's rectangular prefix, outermost first.

    Also returns the innermost of them.

    A loop with a bound that names something the nest assigns runs inside each
    iteration of the ones around it: the prefix ends before it.
    ``assigned`` names what the nest assigns; the variables of the loops
    around a loop count too, so ``do i = 1, j`` inside ``do j = 1, n`` ends
    the prefix.
    """
    loops: list[Counting] = []
    innermost, bound = nest, set(assigned)
    loop = Loop.match(nest)
    while (
        loop is not None
        and (counting := loop.read_counting()) is not None
        and not any(
            name in bound
            for limit in loop.limits
            for name in list_names_in(limit)
        )
    ):
        loops.append(counting)
        innermost = loop.node
        bound.add(counting.variable)
        loop = loop.find_inner()
    return loops, innermost


class _Scan(NamedTuple):
    """
    What a nest is made of: the variables of its loops that count and its
    assignments, in the order of the source, and the first reason it is none of
    such loops, conditions and assignments alone (None where it is).
    """

    loop_variables: set[str]
    assignments: list[Base]
    reason: str | None

    @property
    def assigned(self) -> set[str]:
        """
        The names the nest gives values: its loop variables, and the variable of
        each assignment's target.
        """
        return self.loop_variables | collect_assigned_names(
            self.assignments, target=find_target_base
        )


def _scan(
    nest: Base, names_only: bool = False, directives: bool = True
) -> _Scan:
    """
    Scan ``nest`` for its loop variables, its assignments and anything else.

    Anything else is a reason: a directive inside the nest, a statement of
    another kind or a loop that does not count.
    With ``names_only``, an assignment to an element or a field is a reason
    too. Without ``directives``, a directive is none.
    """
    opening = read_line_span(nest)[0]
    scan = _Scan(set(), [], None)
    reasons: list[str] = []
    for node in walk(nest):
        kind = kind_of(node)
        if kind == "Comment":
            # A comment before the DO statement belongs to the construct, but
            # not to the loop.
            if (
                directives
                and _DIRECTIVE.match(str(node))
                and node.item is not None
                and node.item.span[0] > opening
            ):
                reasons.append("a directive inside the nest")
        elif kind.endswith("_Stmt") and kind not in NEST_STATEMENTS:
            reasons.append(
                "a statement other than assignments, IF and DO: " + kind
            )
        elif kind == "Nonlabel_Do_Stmt":
            if (variable := find_do_variable(node)) is None:
                reasons.append("a loop that is not counted")
            else:
                scan.loop_variables.add(variable)
        elif kind == "Assignment_Stmt":
            if names_only and kind_of(node.items[0]) != "Name":
                reasons.append("an assignment to an array element or a field")
            else:
                scan.assignments.append(node)
    return scan._replace(reason=reasons[0]) if reasons else scan


def _analyse(
    nest: Base,
    routine: _Routine,
    operators: Mapping[str, str],
    private: Collection[str],
    lines: Sequence[str],
    last_line: int,
    left_out: Collection[str] | None = None,
) -> _Nest | str | None:
    """
    Describe ``nest`` when it only accumulates scalars the rewrite can handle;
    otherwise say why not.

    With ``left_out``, describe the nest that a split writes for the
    accumulations: without the assignments to those scalars and without
    comment lines, directives included.
    None for a nest that accumulates no scalar.
    A sum of reals needs a stated order, or a routine whose sums the description
    leaves in any order (``unordered``).
    """
    scan = _scan(nest, names_only=True, directives=left_out is None)
    assigned: dict[str, list[Base]] = {}
    for node in scan.assignments:
        name = str(node.items[0]).lower()
        if name not in (left_out or ()):
            assigned.setdefault(name, []).append(node)

    counts = Counter(list_names_in(nest))
    reductions: dict[str, str] = {}
    for name, statements in assigned.items():
        found = {_read_operator(statement, name) for statement in statements}
        written = next(iter(found)) if len(found) == 1 else None
        operator = _OPERATORS.get(written) if written is not None else None

        # Every mention of the variable is its own accumulation: the target, and
        # itself once on the right.
        mentions = sum(
            1 + list_names_in(statement.items[2]).count(name)
            for statement in statements
        )
        if operator is not None and counts[name] == mentions:
            reductions[name] = operator

    if not reductions:
        return None

    if scan.reason is not None:
        return scan.reason

    names = routine.names
    described: dict[str, _Reduction] = {}
    for name, operator in reductions.items():
        declaration = names.find_host_declaration(name, nest)
        stated = operators.get(name)
        if (
            declaration is None
            or declaration.bounds is not None
            or re.search(
                r"\b(parameter|pointer|allocatable)\b", declaration.attributes
            )
        ):
            return f"no scalar declaration of {name} in the routine, its host or its module"

        category = _classify_type(declaration.dtype)
        if category is None or (category == "logical") != (
            operator in {".or.", ".and."}
        ):
            return f"{name} has a type its accumulation is not rewritten for: {declaration.dtype}"

        if stated is not None and _OPERATORS.get(stated) != operator:
            return f"{name} accumulates with {operator}, not with the stated {stated}"

        if (
            operator == "+"
            and category == "real"
            and stated is None
            and not routine.unordered
        ):
            return (
                f"the sum {name} depends on the order of its terms; a reduction(+: {name}) directive, an "
                "OpenMP clause or the description's reorder_sums says the order is free"
            )

        described[name] = _Reduction(operator, category, declaration.dtype)

    loops, innermost = _list_prefix_loops(nest, assigned)
    if not loops:
        return "loop bounds that the nest computes"
    if any(loop.variable in assigned for loop in loops):
        return "an assignment to a loop variable"

    varying = None
    inner = Loop(innermost).find_inner()
    if inner is not None and (row := inner.read_counting()) is not None:
        reads = {
            name for bound in inner.limits for name in list_names_in(bound)
        }
        outer = {loop.variable for loop in loops}
        if reads & outer and reads.isdisjoint(
            set(assigned) | (scan.loop_variables - outer)
        ):
            try:
                varying = describe_row(
                    Loop(nest).list_chain(len(loops) + 1),
                    Scopes(routine.scope, names),
                )
            except Unchanged:
                pass
            else:
                loops.append(row)
                innermost = inner.node

    body = (
        read_line_span(Loop(innermost).statement)[1] + 1,
        read_line_span(Loop(innermost).end)[0] - 1,
    )

    temporaries = _collect_private_scalars(
        nest,
        names,
        assigned,
        (innermost, loops[-1].variable),
        private,
        lines,
        last_line,
        accumulated=described,
    )
    if isinstance(temporaries, str):
        return temporaries
    return _Nest(loops, body, described, temporaries, varying)


def _collect_private_scalars(
    nest: Base,
    names: Names,
    assigned: Collection[str],
    innermost: tuple[Base, str],
    private: Collection[str],
    lines: Sequence[str],
    last_line: int,
    *,
    accumulated: Collection[str] = (),
) -> dict[str, str] | str:
    """
    Collect the scalars that a rewritten nest computes in copies of its own.

    Returns each with its type spec, or why one of them cannot be such a
    scalar.

    They are the scalars the nest ``assigned`` and the variables of the
    loops in the innermost prefix loop, which ``innermost`` gives with its own
    variable, except the ``accumulated`` ones. Each is the routine's own and not
    read after the nest, or a ``private`` clause names it, and no iteration
    reads what one before it left.
    """
    loop, variable = innermost
    inner_variables = _scan(loop).loop_variables - {variable}
    escaping = collect_escaping_names(names.node)
    temporaries: dict[str, str] = {}
    after = "".join(
        read_code(line) + "\n"
        for line in lines[read_line_span(nest)[1] : last_line]
    )
    following = _list_following_statements(nest, names.node)

    for name in sorted((set(assigned) | inner_variables) - set(accumulated)):
        declaration = names.find_host_declaration(name, nest)
        if (
            declaration is None
            or declaration.bounds is not None
            or _classify_type(declaration.dtype) is None
        ):
            return f"no scalar declaration of {name} in the routine, its host or its module"

        if name not in private:
            # The rewritten nest computes it in a copy, so the variable itself
            # must not be needed afterwards.
            if (
                not names.declares(name)
                or "save" in declaration.attributes
                or name in escaping
            ):
                return f"{name} is not local to the routine and no private clause names it"
            if (
                _find_first_read(following, {name}, set()) is not None
                if following is not None
                else compile_name_pattern(name).search(after)
            ):
                return f"{name} is read after the nest and no private clause names it"

        temporaries[name] = declaration.dtype

    carried = _find_first_read(Loop(loop).list_body(), set(temporaries), set())
    if carried is not None:
        # Each iteration computes in copies of its own: none sees the value an
        # iteration before it left.
        return f"{carried} carries a value from one iteration to the next"
    return temporaries


# The statements that end the part of a construct a statement stands in: what
# runs next follows the construct.
_PART_ENDS = frozenset(
    {
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Case_Stmt",
        "End_Select_Stmt",
        "End_Block_Stmt",
        "End_Associate_Stmt",
    }
)

# What may go back to a statement before the nest.
_JUMPS = frozenset({"Goto_Stmt", "Computed_Goto_Stmt", "Arithmetic_If_Stmt"})


def _list_following_statements(nest: Base, routine: Base) -> list[Base] | None:
    """
    List the statements that run after a nest, in their order, to the end of the
    routine.

    None where that is not known: the nest stands in a loop, whose next
    iteration runs what stands before it, or a jump may go back.
    """
    if any(kind_of(item) in _JUMPS for item in walk(routine)):
        return None

    found: list[Base] = []
    for node, parent in walk_parent_pairs(nest):
        if Loop.match(parent) is not None or not hasattr(parent, "content"):
            return None

        index = find_index_of(parent.content, node)
        if kind_of(parent) == "Execution_Part":
            return found + list(parent.content[index + 1 :])

        for item in parent.content[index + 1 :]:
            if kind_of(item) in _PART_ENDS:
                break
            found.append(item)
    return None


def _find_first_read(
    statements: Sequence[Base], names: Collection[str], assigned: set[str]
) -> str | None:
    """
    Find the first of ``names`` that the statements read before they assign it.

    None where they read none so. ``assigned`` holds the names assigned
    before the statements, and gets those that the statements assign in every
    case.

    A branch, and the body of a loop, may not run: what they assign counts
    within them only, but for what all branches of an IF construct with an
    ELSE assign. A loop leaves its variable assigned.
    """

    def find_first(read: Iterable[str]) -> str | None:
        return next(
            (name for name in read if name in names and name not in assigned),
            None,
        )

    for node in statements:
        kind = kind_of(node)
        if kind == "Assignment_Stmt":
            target = get_assignment_target(node)
            found = find_first(
                list_names_in(get_assignment_value(node))
                + list_names_in(target)[1:]
            )
            if found is not None:
                return found

            if kind_of(target) == "Name":
                assigned.add(str(target).lower())
        elif kind == "If_Stmt":
            found = find_first(
                list_names_in(node.items[0])
            ) or _find_first_read([node.items[1]], names, set(assigned))
            if found is not None:
                return found
        elif kind == LOOP:
            loop = Loop(node)
            found = find_first(list_names_in(loop.limits)) or _find_first_read(
                loop.list_body(),
                names,
                assigned | ({loop.variable} if loop.variable else set()),
            )
            if found is not None:
                return found

            if loop.variable:
                assigned.add(loop.variable)
        elif kind == "If_Construct":
            # What every branch assigns is assigned after the construct, where
            # one of them always runs.
            branches: list[set[str]] = []
            for item in node.content:
                part = kind_of(item)
                if part in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
                    branches.append(set(assigned))
                    found = (
                        find_first(list_names_in(item.items[0]))
                        if part != "Else_Stmt"
                        else None
                    )
                elif part not in {"End_If_Stmt", "Comment"}:
                    found = _find_first_read([item], names, branches[-1])
                else:
                    found = None
                if found is not None:
                    return found
            if any(kind_of(item) == "Else_Stmt" for item in node.content):
                assigned.update(set.intersection(*branches))
        elif kind != "Comment":
            found = find_first(list_names_in(node))
            if found is not None:
                return found
    return None


def _find_nest_over_one_array(nest: Base) -> Base:
    """
    Find the nest inside ``nest`` that runs over one array, where the loops
    around it choose the array.

        do j = 1, 2
          do i = 1, 6
            do k = 1, size(faces(i, j)%points)
              total = total + faces(i, j)%points(k)%flux

    Each element of ``faces`` has a list of its own, and the loops over
    ``i`` and ``j`` go from list to list: they run around the nest over the
    elements of one list, which accumulates once for each. Here the nest is
    the loop over ``k``. Returns ``nest`` itself where its loops choose no
    array.
    """
    loop = Loop(nest)
    while True:
        inner = loop.find_inner()
        if loop.variable is None or inner is None:
            return loop.node

        variable = loop.variable

        # An element of an array component of the element that the loop's
        # variable selects.
        if not any(
            len(reference.items) >= 3
            and kind_of(reference.items[0]) == "Part_Ref"
            and kind_of(reference.items[1]) == "Part_Ref"
            and variable in list_names_in(reference.items[0].items[1])
            for reference in walk(inner.node)
            if kind_of(reference) == "Data_Ref"
        ):
            return loop.node

        loop = inner


class _Operation(NamedTuple):
    """
    How a nest accumulates with one operator.

    ``start`` is what an accumulator starts from, None for the identity of
    its type; ``taken(into, value)`` is the statement that takes a value
    into what accumulates.
    """

    start: str | None
    taken: Callable[[str, str], str]


# A logical accumulates one way only: .or. can turn true, .and. can turn false.
# Its partial results are integers.
_OPERATIONS = {
    "max": _Operation(
        None, lambda into, value: f"{into} = max({into}, {value})"
    ),
    "min": _Operation(
        None, lambda into, value: f"{into} = min({into}, {value})"
    ),
    "+": _Operation("0", lambda into, value: f"{into} = {into} + {value}"),
    ".or.": _Operation(
        ".false.", lambda into, value: f"if ({value} /= 0) {into} = .true."
    ),
    ".and.": _Operation(
        ".true.", lambda into, value: f"if ({value} == 0) {into} = .false."
    ),
}


@dataclass
class _Folds:
    """
    The statements of a rewritten nest that depend on what it accumulates, one
    group for each purpose.
    """

    declarations: list[str] = field(default_factory=lambda: [])

    # The first values of the identities, and of the accumulators of one thread.
    initial: list[str] = field(default_factory=lambda: [])
    start: list[str] = field(default_factory=lambda: [])

    # A partial result into an accumulator; a final value into its variable, on
    # the host or on the device.
    fold: list[str] = field(default_factory=lambda: [])
    merge: list[str] = field(default_factory=lambda: [])
    stay: list[str] = field(default_factory=lambda: [])

    # What stores each accumulator as a partial result and as a final value.
    store_partial: list[list[str]] = field(default_factory=lambda: [])
    store_final: list[list[str]] = field(default_factory=lambda: [])

    # Whether a REAL maximum or minimum starts from an IEEE infinity.
    infinity: bool = False


def _write_store(target: str, accumulator: str, logical: bool) -> list[str]:
    """
    Write the statements that store an accumulator in ``target``.

    A logical is stored as one or zero.
    """
    if logical:
        return dedent(f"""\
            if ({accumulator}) then
              {target} = 1
            else
              {target} = 0
            end if
            """).splitlines()

    return [f"{target} = {accumulator}"]


def _build_folds(
    tag: _Tag,
    reductions: Mapping[str, _Reduction],
    place: str,
    listed: bool,
    kept: Mapping[str, str],
) -> _Folds:
    """
    Build what a rewritten nest declares and does for each variable it
    accumulates.

    ``place`` is where a final value stands in its array.
    ``listed`` and ``kept`` are those of ``_lower_nest``.
    """
    folds = _Folds()
    for index, (name, (operator, category, dtype)) in enumerate(
        reductions.items(), 1
    ):
        accumulator, partial, final = (
            tag.name_accumulator(index),
            tag.name_partial(index),
            tag.name_final(index),
        )
        operation = _OPERATIONS[operator]
        stored = "integer" if category == "logical" else dtype

        # A scalar that lives only inside a compiled nest is a one-byte logical
        # there.
        folds.declarations.append(
            f"{'logical(1)' if category == 'logical' else dtype} :: {accumulator}"
        )

        if listed:
            folds.declarations += [
                f"{stored}, save, target :: {partial}({SLOTS})",
                f"{stored}, allocatable, save :: {final}(:)",
            ]
        else:
            folds.declarations.append(
                f"{stored}, save, target :: {partial}({SLOTS}), {final}({FINAL})"
            )

        start = operation.start
        if start is None:
            start = tag.name_identity(index)
            folds.declarations.append(f"{dtype} :: {start}")
            if category == "real":
                folds.infinity = True
                sign = (
                    _NEGATIVE_INFINITY
                    if operator == "max"
                    else _POSITIVE_INFINITY
                )
                folds.initial.append(f"{start} = {_IEEE_VALUE}({name}, {sign})")
            else:
                folds.initial.append(
                    f"{start} = "
                    + (
                        f"-huge({name}) - 1"
                        if operator == "max"
                        else f"huge({name})"
                    )
                )
        folds.start.append(f"{accumulator} = {start}")

        folds.fold.append(operation.taken(accumulator, f"{partial}({tag}t)"))
        if name in kept:
            folds.stay.append(
                operation.taken(f"{kept[name]}({tag}one)", f"{final}({place})")
            )
        else:
            folds.merge.append(operation.taken(name, f"{final}({place})"))

        folds.store_partial.append(
            _write_store(
                f"{partial}({tag}slot)", accumulator, category == "logical"
            )
        )
        folds.store_final.append(
            _write_store(
                f"{final}({place})", accumulator, category == "logical"
            )
        )
    return folds


def _put(indent: str, depth: int, items: Iterable[str]) -> list[str]:
    """Indent generated lines relative to the original nest."""
    return [indent + INDENT * depth + item + "\n" for item in items]


@dataclass(frozen=True)
class _Slots:
    """Divide the iterations of counted loops among slots in source order."""

    tag: _Tag
    loops: Sequence[Counting]
    temporaries: Mapping[str, str]
    varying: Row | None = None

    def name_copies(self) -> dict[str, str]:
        """Name each slot's loop variables and private scalars."""
        return {
            name: self.tag.name_copy(name)
            for name in (
                *self.temporaries,
                *(loop.variable for loop in self.loops),
            )
        }

    def write_declarations(self) -> Iterator[str]:
        """Declare loop bounds, loop variables and private scalars."""
        tag = self.tag
        for axis, loop in enumerate(self.loops, 1):
            yield f"integer :: {tag.name_low(axis)}, {tag.name_stride(axis)}, {tag.name_trips(axis)}, {tag.name_copy(loop.variable)}"
        for name, dtype in self.temporaries.items():
            yield f"{dtype} :: {tag.name_copy(name)}"

    def write_trips(self, axis: int, upper: str) -> str:
        tag = self.tag
        step = tag.name_stride(axis)
        low = tag.name_low(axis)
        if self.varying:
            # The difference can overflow even in an empty final row.
            return f"{tag.name_trips(axis)} = int(max(0_8, (int({upper},8) - {low} + {step}) / {step}))"
        return f"{tag.name_trips(axis)} = max(0, (({upper}) - {low} + {step}) / {step})"

    def write_bounds(self) -> list[str]:
        """
        Save rectangular bounds and the maximum for a varying last row.

        As in the nest, an inner bound is read only where every loop around it
        has an iteration. Without one, the array of ``lbound(phi(l)%arr, 1)``
        or an optional ``m`` need not be there.
        """
        tag = self.tag
        result = []
        for axis, loop in enumerate(self.loops, 1):
            trips = tag.name_trips(axis)
            if axis == len(self.loops) and self.varying:
                # The ordinal and its signed offset must fit in the default
                # integer before a slot can reconstruct the point.
                limit = min(
                    INTEGER_MAX, 1 + INTEGER_MAX // abs(self.varying.step)
                )
                bounds = [
                    f"{tag.name_stride(axis)} = {loop.step}",
                    f"{tag}wide = {self.varying.extent}",
                    f"{trips} = -1",
                    f"if ({tag}wide <= {limit}) {trips} = int({tag}wide)",
                ]
            else:
                bounds = [
                    f"{tag.name_low(axis)} = {loop.lower}",
                    f"{tag.name_stride(axis)} = {loop.step}",
                    self.write_trips(axis, loop.upper),
                ]
            if axis > 1:
                bounds = [
                    f"{trips} = 0",
                    f"if ({tag.name_trips(axis - 1)} > 0) then",
                    *("  " + line for line in bounds),
                    "end if",
                ]
            result.extend(bounds)
        return result

    def write_count(self) -> str:
        """Count iterations with a wide integer from the first product."""
        tag = self.tag
        factors = [
            f"int({tag}n1, kind({tag}wide))",
            *(tag.name_trips(axis) for axis in range(2, len(self.loops) + 1)),
        ]
        return f"{tag}wide = " + " * ".join(factors)

    def write_final_variables(self) -> list[str]:
        """Leave each DO variable one step past its last iteration."""
        tag = self.tag
        result = []
        for axis, loop in enumerate(self.loops, 1):
            if axis == len(self.loops) and self.varying:
                previous = {
                    item.variable: f"({tag.name_low(i)} + ({tag.name_trips(i)} - 1) * {tag.name_stride(i)})"
                    for i, item in enumerate(self.loops[:-1], 1)
                }
                low, high = rename_in_lines(
                    [loop.lower + "\n", loop.upper + "\n"], previous
                )
                result += [
                    f"  {tag.name_low(axis)} = {low.strip()}",
                    "  " + self.write_trips(axis, high.strip()),
                ]
            trips = tag.name_trips(axis)
            if self.varying:
                trips = f"int({trips},8)"
            result.append(
                f"  {loop.variable} = {tag.name_low(axis)} + {trips} * {tag.name_stride(axis)}"
            )
        return result

    def write_loop(
        self,
        indent: str,
        limit: str,
        stride: int,
        body: Sequence[str],
        start: Sequence[str] = (),
        store: Iterable[list[str]] = (),
    ) -> list[str]:
        """Give each slot every ``stride``-th iteration and store its sums."""
        tag = self.tag
        lines = _put(
            indent,
            0,
            [
                f"do {tag}slot = 1, {limit}",
                *("  " + item for item in start),
                f"  do {tag}t = {tag}slot, {tag}total, {stride}",
            ],
        )

        # Recover loop variables from the innermost out.
        offset = f"({tag}t - 1)"
        if len(self.loops) > 1:
            offset = f"{tag}o"
            lines += _put(indent, 2, [f"{offset} = {tag}t - 1"])
            for axis in range(len(self.loops), 1, -1):
                variable = tag.name_copy(self.loops[axis - 1].variable)
                first = (
                    "0"
                    if self.varying and axis == len(self.loops)
                    else tag.name_low(axis)
                )
                lines += _put(
                    indent,
                    2,
                    [
                        f"{variable} = {first} + mod({offset}, {tag.name_trips(axis)}) * {tag.name_stride(axis)}",
                        f"{offset} = {offset} / {tag.name_trips(axis)}",
                    ],
                )

        outer = tag.name_copy(self.loops[0].variable)
        lines += _put(indent, 2, [f"{outer} = {tag}l1 + {offset} * {tag}s1"])
        if self.varying:
            row = self.loops[-1]
            point = tag.name_copy(row.variable)
            low, high = rename_in_lines(
                [row.lower + "\n", row.upper + "\n"], self.name_copies()
            )
            # A padded point can lie beyond the integer range even when
            # every source iteration and final DO variable is representable.
            if self.varying.step > 0:
                fits = f"({low.strip()}) <= {INTEGER_MAX} - {point}"
                within = "<="
            else:
                fits = (
                    f"({low.strip()}) >= {write_integer(INTEGER_MIN)} - {point}"
                )
                within = ">="
            lines += _put(
                indent,
                2,
                [
                    f"if ({fits}) then",
                    f"  {point} = ({low.strip()}) + {point}",
                    f"  if ({point} {within} ({high.strip()})) then",
                ],
            )
        lines += body
        if self.varying:
            lines += _put(indent, 2, ["  end if", "end if"])
        lines += _put(indent, 1, ["end do"])
        for items in store:
            lines += _put(indent, 1, items)
        return lines + _put(indent, 0, ["end do"])


def _lower_nest(
    nest: Base,
    info: _Nest,
    tag: _Tag,
    lines: Sequence[str],
    listed: bool = False,
    kept: Mapping[str, str] | None = None,
) -> _Lowered:
    """
    Write the text that replaces the nest, and the declarations it needs.

    ``tag`` begins the names it introduces.

    ``listed`` is for a nest that loops go around from array to array: its
    final values go behind those of the arrays before it (``base``), into an
    array that holds them for all the arrays. ``kept`` names, for the
    variables whose value stays on the device, the array of one element that
    holds it: a nest folds the final values into it, in the order the host
    would.
    """
    kept = kept or {}
    first, last = read_line_span(nest)
    original = list(lines[first - 1 : last])
    # The host copy runs in order after the join consumes the private names.
    code, comment = split_comment(original[0])
    if collapse := count_collapsed_loops(comment):
        marker = write_private_marker(read_private_names(comment), collapse)
        original[0] = (
            code + comment.removeprefix(marker).lstrip()
        ).rstrip() + "\n"
    indent = read_indent(original[0])
    slots = _Slots(tag, info.loops, info.temporaries, info.varying)
    accumulators = {
        name: tag.name_accumulator(index)
        for index, name in enumerate(info.reductions, 1)
    }

    # Where a final value stands in its array.
    folds = _build_folds(
        tag,
        info.reductions,
        f"{tag}base + {tag}slot" if listed else f"{tag}slot",
        listed,
        kept,
    )

    declarations = [
        write_switch(str(tag)),
        f"logical :: {tag}on, {tag}now",
        f"{_WIDE} :: {tag}wide",
        f"integer :: {tag}slot, {tag}t, {tag}o, {tag}total, {tag}used, {tag}last",
        *slots.write_declarations(),
    ]
    if listed:
        declarations += [
            f"integer :: {tag}list, {tag}lists, {tag}base",
            f"{_WIDE}, allocatable, save :: {tag}wides(:)",
        ]
    declarations += folds.declarations

    body = rename_in_lines(
        lines[info.body[0] - 1 : info.body[1]],
        {**slots.name_copies(), **accumulators},
    )

    # The directive is all this text says about the domain, so the nests read as
    # plain Fortran.
    setup = _put(
        indent,
        0,
        dedent(f"""\
            {tag}wide = -1
            {tag}now = .false.
            !$fort active({tag}now)
            {write_switch_test(str(tag))}
              if ({tag}now) then
            """).splitlines(),
    )

    bounds = slots.write_bounds()
    setup += _put(indent, 2, [*bounds, slots.write_count()])

    setup += _put(
        indent,
        0,
        [
            "  end if",
            "end if",
            # One default integer counts the iterations: a nest with more of
            # them stays on the host.
            tag.write_on_test(),
        ],
    )

    device = _put(
        indent,
        0,
        [
            f"if ({tag}on) then",
            f"  {tag}total = int({tag}wide)",
            f"  {tag}last = min({FINAL}, {tag}total)",
            *("  " + item for item in folds.initial),
            f"  if ({tag}total <= {DIRECT}) then",
        ],
    )

    # A short nest gives FINAL slots every FINAL-th iteration; the host folds
    # what they store.
    device += slots.write_loop(
        indent + INDENT * 2,
        f"{tag}last",
        FINAL,
        body,
        folds.start,
        folds.store_final,
    )

    # A long one gives SLOTS slots every SLOTS-th iteration, and a second nest
    # folds their results.
    device += _put(
        indent, 1, ["else", f"  {tag}used = min({SLOTS}, {tag}total)"]
    )
    device += slots.write_loop(
        indent + INDENT * 2,
        f"{tag}used",
        SLOTS,
        body,
        folds.start,
        folds.store_partial,
    )
    device += _put(
        indent,
        2,
        [
            f"do {tag}slot = 1, {tag}last",
            *("  " + item for item in folds.start),
            f"  do {tag}t = {tag}slot, {tag}used, {FINAL}",
            *("    " + item for item in folds.fold),
            "  end do",
        ],
    )
    for items in folds.store_final:
        device += _put(indent, 3, items)
    device += _put(indent, 0, ["    end do", "  end if", "end if"])

    host = _put(
        indent,
        0,
        [
            f"if ({tag}on) then",
            # What stays on the device is folded there, by one thread: the order
            # is the host's.
            *(
                [
                    f"  do {tag}one = 1, 1",
                    f"    do {tag}slot = 1, {tag}last",
                    *("      " + item for item in folds.stay),
                    "    end do",
                    "  end do",
                ]
                if folds.stay
                else []
            ),
            *(
                [
                    f"  do {tag}slot = 1, {tag}last",
                    "    !$fort host",
                    *("    " + item for item in folds.merge),
                    "  end do",
                ]
                if folds.merge
                else []
            ),
            *slots.write_final_variables(),
            "else",
            # The nest of one array among others is the host's, which needs all
            # values back.
            # Any other is host code like a nest that does not compile, and gets
            # the **Host access** it needs.
            *([f"  !$fort publish if({tag}wide /= 0)"] if listed else []),
        ],
    )

    header = read_line_span(Loop(nest).statement)[1] - first + 1
    host += [
        *original[:header],
        indent
        + "  "
        + ("!$fort host" if listed else write_original_marker(str(tag)))
        + "\n",
        *original[header:],
    ]
    host += _put(indent, 0, ["end if"])

    if folds.stay:
        declarations.append(f"integer :: {tag}one")

    finals = [
        tag.name_final(index) for index in range(1, len(info.reductions) + 1)
    ]
    return {
        "setup": setup,
        "device": device,
        "host": host,
        "bounds": bounds,
        "declarations": declarations,
        "infinity": folds.infinity,
        "on": f"{tag}on",
        "indent": indent,
        "finals": finals,
        "folded": [
            final
            for final, name in zip(finals, info.reductions, strict=True)
            if name not in kept
        ],
        "nests": LOWERED_NESTS + bool(folds.stay),
    }


class ReductionMarker(NamedTuple):
    """A ``!$fort reduction`` line: where it stands, and its match."""

    # The index of the line in the lines of the source, counted from zero.
    position: int

    match: re.Match[str]


def find_marker_before(
    lines: Sequence[str], first: int
) -> ReductionMarker | None:
    """
    Find the ``!$fort reduction`` line that stands before line ``first``, blank
    lines and ordinary comments apart.

    None where no such line stands there.
    """
    stated = first - 2
    while stated >= 0 and is_ordinary_comment(lines[stated]):
        stated -= 1
    marker = REDUCTION_LINE.match(lines[stated]) if stated >= 0 else None
    return None if marker is None else ReductionMarker(stated, marker)


def _find_margin(scope: Routine, lines: Sequence[str]) -> str:
    """
    Find what the declarations of a routine are indented by, from the first line
    of its header.
    """
    return make_margin(lines[read_line_span(read_header(scope.node))[0] - 1])


@dataclass(frozen=True)
class _Candidate:
    """One nest and the directive, if any, that applies to it."""

    nest: Base
    first: int
    last: int
    stated: ReductionMarker | None
    operators: dict[str, str]
    private: set[str]
    in_loop: bool

    @property
    def start(self) -> int:
        """First line to replace when consuming the directive."""
        return self.first if self.stated is None else self.stated.position + 1

    def is_plain(self, lines: Sequence[str], inner: Base | None = None) -> bool:
        """Both ends are ordinary DO lines without a label or name."""
        first, last = (
            read_line_span(inner)
            if inner is not None
            else (self.first, self.last)
        )
        return bool(
            _DO_LINE.match(lines[first - 1])
            and _END_DO_LINE.match(lines[last - 1])
        )


@dataclass
class _Routine:
    """Candidates and new declarations shared by a routine's nests."""

    scope: Routine
    execution: Base
    rewrite: Rewrite
    modules: Modules
    unordered: bool
    declarations: list[str] = field(default_factory=list)
    infinity: bool = False

    @cached_property
    def names(self) -> Names:
        return Names(self.scope, self.modules)

    def read_candidate(self, nest: Base, in_loop: bool) -> _Candidate:
        """Read the nest's original lines, operators and private names."""
        first, last = read_line_span(nest)
        stated = find_marker_before(self.rewrite.lines, first)
        operators, private = (
            parse_license(stated.match.group(0)) if stated else ({}, set())
        )
        return _Candidate(
            nest, first, last, stated, operators, private, in_loop
        )

    def walk_nests(
        self, *, iteration_sums: bool = False
    ) -> Iterator[_Candidate]:
        """Visit nests outside prior edits in source order."""
        for nest in walk(
            self.execution, Fortran2003.Block_Nonlabel_Do_Construct
        ):
            # A rank associate can hide a local scalar.
            # Privatizing the associate would lose writes to the Dummy
            # argument, even through a nested ASSOCIATE.
            if is_inside(nest, {"Select_Rank_Construct"}, self.execution):
                scopes = Scopes(self.scope, self.names)
                if any(
                    scopes.is_associate_name(str(item).lower(), nest)
                    for item in walk_variable_names(nest)
                ):
                    continue

            candidate = self.read_candidate(
                nest, is_inside(nest, {LOOP}, self.execution)
            )
            if any(
                edit.first <= candidate.first <= edit.last
                for edit in self.rewrite.edits
            ):
                continue

            if iteration_sums:
                if candidate.stated is None:
                    yield candidate
            elif candidate.stated or (self.unordered and not candidate.in_loop):
                yield candidate

    def list_runs(self) -> Iterator[list[_Candidate]]:
        """Keep adjacent nests together, including ones a pass must skip."""
        for run, in_loop in _find_runs(self.execution):
            yield [self.read_candidate(nest, in_loop) for nest in run]

    def read_place(self, first: int) -> Place:
        """Identify the nest in a rewrite record."""
        return {"routine": self.scope.qualified, "line": first}

    def replace(self, candidate: _Candidate, summed: _Summed) -> None:
        """Replace the nest and its directive and collect its declarations."""
        self.declarations.extend(summed.declarations)
        self.rewrite.edits.append(
            Edit(candidate.start, candidate.last, summed.lines)
        )

    def declare(self) -> None:
        """Insert USE lines before declarations after a continued header."""
        scope, lines = self.scope, self.rewrite.lines
        margin = _find_margin(scope, lines)
        declarations = self.declarations
        if self.infinity:
            uses = [
                f"use, intrinsic :: ieee_arithmetic, only: {_IEEE_VALUE} => ieee_value, &",
                f"  {_NEGATIVE_INFINITY} => ieee_negative_inf, {_POSITIVE_INFINITY} => ieee_positive_inf",
            ]
            last = read_line_span(read_header(scope.node))[1]
            if find_declarations_end(scope.node) == last:
                uses += declarations
                declarations = []
            self.rewrite.edits.append(
                Edit.insert_after(last, _put(margin, 0, uses))
            )
        self.rewrite.declare(scope.node, declarations, margin)


def _list_routines(
    rewrite: Rewrite,
    sources: Sequence[str],
    unordered: RoutinePatterns = (),
    *,
    split_sources: SplitSources | None = None,
    need_order: bool = False,
) -> Iterator[_Routine]:
    """Visit selected routines and declare the names each pass introduces."""
    free = Selected.make(unordered)
    if (
        need_order
        and not free
        and not any(REDUCTION_LINE.match(line) for line in rewrite.lines)
    ):
        return

    modules = (
        split_sources.modules
        if split_sources is not None
        else Modules.read(rewrite.text, sources)
    )
    for scope, execution in rewrite.list_routines():
        routine = _Routine(
            scope, execution, rewrite, modules, scope.qualified in free
        )
        yield routine
        if routine.declarations:
            routine.declare()


class ElementSums(Place):
    """
    A nest that sums into elements of ``arrays``, whose sums it now takes in
    parts: one outer iteration at a time, or, at elements that its values
    choose, into copies of the arrays first.
    """

    arrays: list[str]

    # The nests that took its place, one for each subscript tuple, where it
    # added to elements through several tuples and was split instead (see
    # ``_split_scattered_additions``).
    split: NotRequired[int]


def _adds_to(statement: Base, name: str) -> bool:
    """
    Tell whether a statement only adds to an element of the array ``name``.

    It is ``a(s) = a(s) + ...`` or ``a(s) = ... + a(s)``, with nothing else of
    the array ``a`` on the right.
    """
    element, value = normalize(statement.items[0]), statement.items[2]
    if (
        kind_of(value) != "Level_2_Expr"
        or list_names_in(value).count(name) != 1
    ):
        return False

    if value.items[1] == "+" and normalize(value.items[2]) == element:
        return True
    return _leads_sum(value, lambda node: normalize(node) == element)


class _Summand(NamedTuple):
    """
    The element of an array that a nest only sums into, as the nest writes it,
    and the type spec of the array.
    """

    element: str
    dtype: str


def _find_element_sums(
    nest: Base,
    names: Names,
    summed: Collection[str] | None,
    first_line: str,
) -> tuple[list[Counting], dict[str, _Summand]]:
    """
    Find the arrays that ``nest`` only sums into elements of.

    Returns the prefix loops of ``nest`` and, for each such array, the element
    and its type spec.

    The arrays are those ``summed`` names (a directive's names with ``+``;
    any array for None) whose every mention in the nest is one of
    ``a(s) = a(s) + ...``, with one ``s`` that names nothing the nest assigns
    and not the variable of the innermost prefix loop. For None, ``s`` also
    leaves out an outer loop: where the outer loops choose every element, each
    is summed in an iteration of its own already. No array when the nest holds
    what the rewrite does not take: fewer than two prefix loops, a directive,
    a statement other than assignments, IF and DO.
    """
    nothing: tuple[list[Counting], dict[str, _Summand]] = ([], {})
    scan = _scan(nest)
    if scan.reason is not None:
        return nothing

    targets = scan.assigned
    sums: dict[str, list[Base]] = {}
    for node in scan.assignments:
        target = node.items[0]
        if kind_of(target) == "Part_Ref" and (
            summed is None or str(target.items[0]).lower() in summed
        ):
            sums.setdefault(str(target.items[0]).lower(), []).append(node)

    loops, _ = _list_prefix_loops(nest, targets)
    if len(loops) < 2 or not _DO_LINE.match(first_line):
        return nothing

    free = {loop.variable for loop in loops[:-1]}
    counts = Counter(list_names_in(nest))
    found: dict[str, _Summand] = {}
    for name, statements in sums.items():
        elements = {normalize(statement.items[0]) for statement in statements}
        declaration = names.find_host_declaration(name, nest)
        if (
            len(elements) != 1
            or declaration is None
            or declaration.bounds is None
            or _classify_type(declaration.dtype) not in {"real", "integer"}
            or "pointer" in declaration.attributes
        ):
            continue

        element = statements[0].items[0]
        subscripts = set(list_names_in(element.items[1]))
        if (
            subscripts & (targets - free)
            or name in subscripts
            or (summed is None and free <= subscripts)
        ):
            continue

        # Every mention of the array is its own sum: the element, and itself
        # once on the right.
        if all(
            _adds_to(statement, name) for statement in statements
        ) and counts[name] == 2 * len(statements):
            found[name] = _Summand(str(element), declaration.dtype)
    return loops, found


def _rewrite_references(
    lines: Sequence[str],
    pattern: re.Pattern[str],
    written: Callable[[str, str], str | None],
) -> tuple[list[str], int]:
    """
    Write anew the references in ``lines`` that ``pattern`` matches up to the
    opening parenthesis.

    ``written`` gives the new text of a reference from its text and from what
    its parentheses hold, or None to leave it.
    Returns the new lines and how many references were written anew.
    """
    replaced = 0
    result: list[str] = []
    for line in lines:
        code = Code([line])
        cursor = 0
        for match, opening, closing in code.list_references(
            pattern, text=code.text
        ):
            if match.start() < cursor or closing is None:
                continue

            new = written(
                code.text[match.start() : closing + 1],
                code.text[opening + 1 : closing],
            )
            if new is not None:
                code.change(match.start(), closing + 1, new)
                cursor = closing + 1
                replaced += 1

        result.extend(code.write_lines())
    return result, replaced


def _replace_element(
    lines: Sequence[str], name: str, element: str, new: str
) -> tuple[list[str], int]:
    """
    Replace every ``name(...)`` in ``lines`` that is ``element`` with ``new``.

    Returns the new lines and how many references were replaced.
    """
    wanted = normalize(element)
    return _rewrite_references(
        lines,
        compile_name_pattern(name, r"\s*\("),
        lambda reference, _held: (
            new if normalize(reference) == wanted else None
        ),
    )


def _write_loops_around(
    statements: Iterable[str], loops: Sequence[Counting], indent: str
) -> list[str]:
    """
    Write the lines of ``loops``, outermost first, around ``statements``.

    For two loops and one statement:

        do k = 1 + l, n - 1, 2
          do j = 1, n, 1
            fort_sum1_p1(j, k) = 0
          end do
        end do
    """
    depth = len(loops)
    return [
        *(
            f"{indent}{INDENT * level}do {loop.variable} = {loop.lower}, {loop.upper}, {loop.step}\n"
            for level, loop in enumerate(loops)
        ),
        *(f"{indent}{INDENT * depth}{statement}\n" for statement in statements),
        *(
            f"{indent}{INDENT * level}end do\n"
            for level in reversed(range(depth))
        ),
    ]


class _Summed(NamedTuple):
    """
    The lines that take the place of a nest and its directive, and the
    declarations of the arrays they use.
    """

    lines: list[str]
    declarations: list[str]


def _sum_in_parts(
    nest: Base,
    loops: Sequence[Counting],
    found: Mapping[str, _Summand],
    number: int,
    body: list[str],
    marker: str | None,
) -> _Summed | None:
    """
    Write a nest that sums into elements so that it sums one outer iteration at
    a time.

    The nest is the ``number``-th such nest of its source.
    ``body`` are the lines of the nest and ``marker`` is the line of its
    directive, if it has one. None where an element is written over several
    lines: the nest stays as it is.
    """
    outer = loops[:-1]

    # The innermost of the outer loops runs along the first dimension.
    position = ", ".join(loop.variable for loop in reversed(outer))
    lower = [f"min({loop.lower}, {loop.upper})" for loop in reversed(outer)]
    upper = [f"max({loop.lower}, {loop.upper})" for loop in reversed(outer)]

    indent = read_indent(body[0])
    declarations: list[str] = []
    setup: list[str] = []
    zero: list[str] = []
    fold: list[str] = []

    for index, (name, (element, dtype)) in enumerate(sorted(found.items()), 1):
        partial = f"{Prefix.ELEMENT_SUMS}{number}_p{index}"
        body, replaced = _replace_element(
            body, name, element, f"{partial}({position})"
        )
        if replaced != 2 * sum(
            1
            for statement in walk(nest)
            if kind_of(statement) == "Assignment_Stmt"
            and normalize(statement.items[0]) == normalize(element)
        ):
            return None

        declarations.append(
            f"{dtype}, allocatable, save :: {partial}({', '.join(':' * len(outer))})"
        )
        setup += write_allocation_lines(
            partial,
            f"any(lbound({partial}) > [{', '.join(lower)}]) .or. any(ubound({partial}) < [{', '.join(upper)}])",
            ", ".join(
                f"{low}:{high}" for low, high in zip(lower, upper, strict=True)
            ),
        )
        zero.append(f"{partial}({position}) = 0")
        fold.append(f"{element} = {element} + {partial}({position})")

    return _Summed(
        [
            *(indent + line + "\n" for line in setup),
            *_write_loops_around(zero, outer, indent),
            *([marker] if marker is not None else []),
            *body,
            *_write_loops_around(fold, outer, indent),
        ],
        declarations,
    )


def lower_element_sums(
    text: str,
    routines: RoutinePatterns,
    *,
    unordered: RoutinePatterns = (),
    sources: Sequence[str] = (),
) -> tuple[str, list[ElementSums]]:
    """
    Let the nests of the selected routines that sum into array elements sum one
    outer iteration at a time.

    A nest under ``!$fort reduction(+: a)`` that mentions the array ``a`` only
    as ``a(s) = a(s) + term``, where ``s`` is the same everywhere and names
    nothing the nest's innermost loop changes, gets partial sums: one for each
    iteration of the loops but the innermost. Such a nest over ``k``, ``j``
    and ``i`` that sums into ``profile(k)`` becomes::

        allocate the partial sums fort_sum1_p1
        do k = 1, nz, 1
          do j = 1, ny, 1
            fort_sum1_p1(j, k) = 0
          end do
        end do
        !$fort reduction(+: profile)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              fort_sum1_p1(j, k) = fort_sum1_p1(j, k) + flux(i,j,k)
            end do
          end do
        end do
        do k = 1, nz, 1
          do j = 1, ny, 1
            profile(k) = profile(k) + fort_sum1_p1(j, k)
          end do
        end do

    so that only the innermost loop has to run its iterations one after
    another. The partial sums are an allocatable array that the routine saves;
    it is allocated anew only when the loops leave its bounds. The directive
    stays before the nest for what else it names. In the routines ``unordered``
    names, whose sums the description leaves in any order, a nest that no loop
    holds sums so without a directive, where some outer loop does not choose the
    element. ``routines`` and ``unordered`` are ``module::name`` values or
    globs, as in a selection. ``sources`` are the other sources whose modules
    the routines may use. Returns the new text and a record per rewritten nest.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    lines = rewrite.lines
    records: list[ElementSums] = []
    numbers = Numbered(Prefix.ELEMENT_SUMS)
    for routine in _list_routines(rewrite, sources, unordered, need_order=True):
        for candidate in routine.walk_nests():
            first, last, stated = (
                candidate.first,
                candidate.last,
                candidate.stated,
            )
            named = (
                None
                if stated is None
                else {
                    name
                    for name, operator in candidate.operators.items()
                    if operator == "+"
                }
            )
            loops, found = _find_element_sums(
                candidate.nest, routine.names, named, lines[first - 1]
            )
            if not found:
                continue

            summed = _sum_in_parts(
                candidate.nest,
                loops,
                found,
                numbers.next,
                lines[first - 1 : last],
                None if stated is None else lines[stated.position],
            )
            if summed is None:
                continue

            numbers.take()
            routine.replace(candidate, summed)
            records.append(
                {**routine.read_place(first), "arrays": sorted(found)}
            )
    return rewrite.write_result(), records


# How many slots share the iterations of a nest that sums into elements its
# values choose (see ``lower_scattered_sums``), and how many elements an array
# of it has at most: the copies of a larger one would take more than 8 MiB (of
# reals of eight bytes).
SCATTER_SLOTS = 256
SCATTER_ELEMENTS = 4096


class _Target(NamedTuple):
    """
    An array that a nest sums into at elements its values choose: the type spec
    of its elements, how many sums the nest has of it, and whether it is
    allocatable.
    """

    dtype: str
    sums: int
    allocatable: bool


class _Scattered(NamedTuple):
    """
    A nest that sums into arrays at elements that its values choose: its prefix
    loops, the lines of the body of the innermost, the arrays by their names as
    the nest writes them (``a``, ``object%a``), and the scalars it assigns, each
    with its type spec.
    """

    loops: list[Counting]
    body: tuple[int, int]
    arrays: dict[str, _Target]
    temporaries: dict[str, str]


def _read_element_path(target: Base) -> list[str] | None:
    """
    Read the names of the array whose element ``target`` is, outermost first.

    For ``a(s)`` they are ``a`` alone, for ``object%a(s)`` ``object`` and
    ``a``. None for any other target.
    """
    *path, last = target.items if kind_of(target) == "Data_Ref" else [target]
    if (
        any(kind_of(part) != "Name" for part in path)
        or kind_of(last) != "Part_Ref"
    ):
        return None
    return [str(part).lower() for part in (*path, last.items[0])]


def _is_chosen(subscript: Base, computed: Collection[str]) -> bool:
    """
    Tell whether a subscript is a value of the nest's: it names a scalar the
    nest computes, or reads an element.
    """
    return bool(set(list_names_in(subscript)) & set(computed)) or any(
        kind_of(node) in {"Part_Ref", "Data_Ref"} for node in walk(subscript)
    )


# What lets an array, or the object that holds it, be reached by another name or
# be absent.
_NOT_PLAIN = re.compile(r"\b(pointer|target|volatile|asynchronous|optional)\b")


def _list_declaration_parts(scope: Base) -> Iterator[Base]:
    """Include lines that could define a routine after CONTAINS."""
    yield from list_children(find_part(scope, "Specification_Part"))

    # fparser puts comments between routines either in the surrounding
    # part or before the next routine's header.
    # Statements inside a routine matter only when a call reaches it.
    for part in ("Internal_Subprogram_Part", "Module_Subprogram_Part"):
        for item in list_children(find_part(scope, part)):
            if kind_of(item) == "Comment":
                yield item
            else:
                for leading in list_children(item):
                    if kind_of(leading) != "Comment":
                        break
                    yield leading


# A bare USE of the OpenMP library brings only omp_* and openmp_version.
# Keep the prefix through host and module association until an ONLY list
# limits the names.
# A renamed import or a project module is not this case.
_OPENMP_LIBRARY = re.compile(r"\s*!\$\s+use\s+(?:::\s*)?omp_lib\s*", re.I)


def _may_import(names: Collection[str], name: str) -> bool:
    return name in names or ("omp_*" in names and name.startswith("omp_"))


class SplitSources:
    """Declarations and call summaries for both passes over the same texts."""

    def __init__(self, texts: Sequence[str], outside_code: Sequence[str] = ()):
        self._texts = tuple(texts)
        self._outside_code = tuple(outside_code)

        # A missing module may bring any name for declaration lookups.
        self.modules = Modules(Resolver.read(self._texts))
        self._conditional_modules: dict[int, frozenset[str] | None] = {}

    @cached_property
    def summaries(self) -> FunctionSummaries:
        return FunctionSummaries(self._texts, self._outside_code)

    def has_conditional_lines(self, scopes: Scopes) -> bool:
        """
        Check the routine, its hosts and imports for OpenMP changes to calls.

        A line compiled only with OpenMP may add an effect or change a name.
        """
        routine = scopes.routine
        parts = [
            part
            for scope in routine.chain
            for part in _list_declaration_parts(scope)
        ]
        parts.extend(list_own_statements(routine))
        parts.extend(
            header
            for scope in routine.chain
            if (header := find_header(scope)) is not None
        )
        return self._collect_conditional_names(parts) is None

    def _collect_conditional_names(
        self, parts: Sequence[Base]
    ) -> frozenset[str] | None:
        """
        Return names that may change with OpenMP, or None for an unsafe scope.

        An ONLY list of ordinary names limits what a conditional module
        can add. Refuse renames, operators, assignments and any use of
        those names, including in declarations. Carry unused names on to
        scopes that might see them through another USE.
        """
        names: set[str] = set()
        for part in parts:
            if kind_of(part) != "Use_Stmt":
                for comment in walk(part, Fortran2003.Comment):
                    if not OPENMP_ONLY_LINE.match(str(comment)):
                        continue
                    if not _OPENMP_LIBRARY.fullmatch(str(comment)) or (
                        self.modules.resolver.find_module("omp_lib") is not None
                    ):
                        return None
                    names.update(("omp_*", "openmp_version"))
                continue

            used = read_use_statement(part)
            module = self.modules.resolver.find_used(used)
            if module is None:
                continue
            imported = self._read_conditional_names(module)
            if imported == frozenset():
                continue
            if any(
                item.renamed or not item.local.isidentifier()
                for item in used.items
            ):
                return None
            if used.only:
                names.update(
                    item.local
                    for item in used.items
                    if imported is None or _may_import(imported, item.local)
                )
            elif imported is None:
                return None
            else:
                names.update(imported)

        if names:
            for part in parts:
                if kind_of(part) != "Use_Stmt" and any(
                    _may_import(names, name)
                    for name in list_referenced_names(part)
                ):
                    return None
        return frozenset(names)

    def _read_conditional_names(self, module: Base) -> frozenset[str] | None:
        return compute_once(
            self._conditional_modules,
            id(module),
            provisional=None,
            compute=lambda: self._collect_conditional_names(
                list(_list_declaration_parts(module))
            ),
        )

    def read_calls(self, routine: _Routine) -> _SplitCalls:
        """Read calls only once a pass finds a candidate routine."""
        return _SplitCalls(Scopes(routine.scope, routine.names), self)


@dataclass(frozen=True)
class _SplitCalls:
    """What a split may call and what those calls can see."""

    scopes: Scopes
    sources: SplitSources

    @cached_property
    def _can_resolve(self) -> bool:
        return not (
            self.scopes.names.modules.may_redefine(self.scopes.routine)
            or self.sources.has_conditional_lines(self.scopes)
        )

    def can_repeat(
        self, statement: Base, hidden: Collection[str], unseen: Collection[str]
    ) -> bool:
        """
        A call may read an unseen name passed at the call, never a hidden
        one. Neither may be visible through host or module association.
        """
        names = self.scopes.names
        if not self._can_resolve:
            return False

        functions = self.sources.summaries.list_repeatable_functions(
            statement, self.scopes
        )
        if functions is None or may_access_exposed_storage(
            statement, self.scopes
        ):
            return False
        if not functions:
            return True

        protected = set(hidden) | set(unseen)
        host = self.scopes.routine.qualified
        return (
            all(
                name in names.own and names.locate(name) is not None
                for name in protected
            )
            and all(
                set(hidden).isdisjoint(list_referenced_names(call))
                for call in list_explicit_calls(statement, self.scopes)
            )
            and all(
                not self.sources.has_conditional_lines(called)
                and (
                    not called.routine.qualified.startswith(host + "::")
                    or protected.isdisjoint(
                        list_referenced_names(called.routine.node)
                    )
                )
                for called in self.sources.summaries.walk_called_scopes(
                    functions
                )
            )
        )


def _list_names_deciding(limit: Base, elements: Collection[str]) -> list[str]:
    """
    List the names whose values a bound or step depends on.

    Of the arrays ``elements``, which a nest assigns by element alone, the
    bound may ask the extents: ``x`` does not decide ``size(x)``.
    """
    inquired = collect_inquired_arguments(limit, ARRAY_INQUIRIES)
    asked = Counter(
        normalize(name)
        for name in walk(limit, Fortran2003.Name)
        if id(name) in inquired and normalize(name) in elements
    )
    return list((Counter(list_names_in(limit)) - asked).elements())


def _loops_count_alike(
    chain: Sequence[Loop],
    statements: Sequence[Base],
    calls: _SplitCalls,
) -> bool:
    """
    Tell whether copies of a nest's loops count as its loops do.

    A loop counts as its bounds said when it began; a copy after the nest begins
    where the nest ended.
    The copies count alike where the bounds and steps depend on nothing that the
    nest assigns, neither a loop's own variable nor an inner loop's, and where
    every function they call only computes its result and sees none of that
    (``_SplitCalls.can_repeat``): each copy calls it again.
    """
    assigned = collect_assigned_names(statements, target=find_target_base)
    elements = assigned - collect_assigned_names(statements)
    variables = [str(loop.variable) for loop in chain]
    return all(
        (assigned | set(variables[index:])).isdisjoint(
            _list_names_deciding(limit, elements)
        )
        and calls.can_repeat(limit, assigned, variables)
        for index, loop in enumerate(chain)
        for limit in loop.limits
    )


def _carries_scalars(body: Sequence[Base], scalars: Collection[str]) -> bool:
    """
    Tell whether the assignments and IFs of ``body`` may read one of ``scalars``
    before they assign it in the iteration: a value that one iteration leaves
    for the next.
    """
    return _find_unassigned(body, frozenset(scalars)) is None


def _find_unassigned(
    body: Sequence[Base], unassigned: frozenset[str]
) -> frozenset[str] | None:
    """
    Find which of the scalars ``unassigned`` some path through ``body`` leaves
    so.

    After ``if (x > 0) p = x`` that is ``p`` still.
    None where a path reads one of them before it assigns it.
    """
    for item in body:
        if kind_of(item) == "If_Construct":
            after = _find_unassigned_after_branches(item, unassigned)
            if after is None:
                return None
            unassigned = after
        elif not unassigned.isdisjoint(_list_names_read(item)):
            return None
        elif (
            kind_of(item) == "Assignment_Stmt"
            and kind_of(get_assignment_target(item)) == "Name"
        ):
            unassigned -= {str(get_assignment_target(item)).lower()}
    return unassigned


def _find_unassigned_after_branches(
    construct: Base, unassigned: frozenset[str]
) -> frozenset[str] | None:
    """Find what ``_find_unassigned`` does for one IF construct."""
    after: set[str] = set()
    path = unassigned
    has_else = False
    for item in construct.content:
        kind = kind_of(item)
        if kind in IF_PARTS:
            if not unassigned.isdisjoint(_list_names_read(item)):
                return None

            # The branch before this statement ends here.
            # Before the IF statement, nothing has run.
            after |= path if kind != "If_Then_Stmt" else set()
            has_else = has_else or kind == "Else_Stmt"
            path = unassigned
        else:
            left = _find_unassigned([item], path)
            if left is None:
                return None
            path = left
    return frozenset(after) if has_else else unassigned


def _is_unaliased(names: Names, name: str) -> bool:
    """
    Tell whether no other name reaches a variable: one that the sources declare
    and that is neither a pointer, a target, volatile, asynchronous nor
    optional.
    """
    located = names.locate(name)
    return located is not None and not _NOT_PLAIN.search(
        located.declaration.attributes
    )


def _is_plain_element(names: Names, target: Base) -> bool:
    """
    Tell whether an assignment's target is an element of an array that no other
    name reaches (see ``_is_unaliased``).
    """
    return (
        kind_of(target) == "Part_Ref"
        and names.is_array(get_reference_name(target))
        and _is_unaliased(names, get_reference_name(target))
    )


# The constructs that give names a meaning of their own in a part of a routine:
# an associate name stands for another variable.
_CONSTRUCT_SCOPES = frozenset({"Block_Construct", *ASSOCIATION_HEADERS})


def _has_unaliased_names(
    nest: Base, chain: Sequence[Loop], computed: Collection[str], names: Names
) -> bool:
    """
    Tell whether the names of a nest that a split would divide are the only
    ones that reach what they name.

    The split follows names: a write through one name that another name reads,
    or that a loop's bound reads, would escape it.
    So:
    - every scalar that the nest computes, ``computed``, and every variable of
      its loops is unaliased (``_is_unaliased``);
    - no variable that the nest writes has a second name in it
      (``_has_one_name_per_written_variable``);
    - the nest lies in no construct that declares or associates names.
    """
    return (
        not any(
            kind_of(item) in _CONSTRUCT_SCOPES for item in walk_ancestors(nest)
        )
        and all(
            _is_unaliased(names, name)
            for name in (*computed, *(str(loop.variable) for loop in chain))
        )
        and _has_one_name_per_written_variable(nest, names)
    )


def _has_one_name_per_written_variable(nest: Base, names: Names) -> bool:
    """
    Tell whether each variable that a nest writes, by an assignment or as the
    variable of a loop, has one name in the nest.

    USE statements may bring one variable of a module under two names, as
    ``use sizes, only: p => nx`` beside ``use sizes, only: nx``: a write to
    ``p`` changes the bound ``nx`` of a loop (see ``Names.find_entity``).
    """
    written = collect_assigned_names(
        [nest], target=find_target_base, loops=DO_STATEMENT
    )
    named: dict[Entity, set[str]] = {}
    for name in set(list_names_in(nest)):
        entity = names.find_entity(name)
        if entity is not None:
            named.setdefault(entity, set()).add(name)
    return not any(
        len(group) > 1 and group & written for group in named.values()
    )


def _is_data_only(nest: Base, names: Names) -> bool:
    """
    Tell whether ``nest`` calls no routine but intrinsic ones, so that nothing
    it calls reaches what it sums into.

    It calls none where each of its references with subscripts or components
    is to an element or a component of a variable that the routine sees, and it
    has no defined operation.
    """
    for node in walk(nest):
        kind = kind_of(node)
        if kind in ALWAYS_CALLING:
            return False

        if (
            kind == "Data_Ref" and names.locate_reference(node) is None
        ) or names.is_call(node):
            return False
    return True


def _find_scattered_sums(
    nest: Base,
    names: Names,
    operators: Mapping[str, str],
    private: Collection[str],
    lines: Sequence[str],
    unordered: bool,
) -> _Scattered | None:
    """
    Find what a nest sums into elements that its values choose.

    None for any other nest.

    The nest holds assignments, IF and DO alone, calls no routine but intrinsic
    ones (see ``_is_data_only``), and its prefix loops count with default
    integers. Each array that it assigns elements of is a variable, or an array
    component of one object that is neither an array nor allocatable, of rank
    one, of a size that it knows (no assumed size), and of REAL or default
    INTEGER elements. Neither the array nor the object is a pointer, a target,
    volatile, asynchronous or optional, and the nest names them only as
    ``a(s) = a(s) + x``, ``a(s) = x + a(s)`` or ``a(s) = a(s) - x``; the
    subscript of at least one of them is a value of the nest's: it names a
    scalar the nest computes (``k = points(l)%zk``) or reads an element
    (``a(idx(i))``). Every other scalar the nest assigns is its own for one
    iteration (see ``_collect_private_scalars``). The directive names each array
    with ``+`` (``operators``), unless ``unordered`` says that the order of the
    routine's sums is free.
    """
    scan = _scan(nest)
    if scan.reason is not None:
        return None

    sums: dict[str, list[Base]] = {}
    scalars: set[str] = set()
    for node in scan.assignments:
        target = node.items[0]
        if kind_of(target) == "Name":
            scalars.add(str(target).lower())
            continue

        path = _read_element_path(target)
        if path is None:
            return None

        sums.setdefault("%".join(path), []).append(node)

    loops, innermost = _list_prefix_loops(nest, scan.assigned)
    variables = {loop.variable for loop in loops}
    if not sums or not loops or variables & scalars:
        return None

    # The form of the sums first; what the names stand for, which may take
    # reading other sources, after.
    computed = scan.assigned - variables
    mentions: Counter[str] = Counter()
    chosen = False
    for array, statements in sums.items():
        holder = array.split("%")[0]
        elements = [
            list_subscripts(
                node.items[0] if holder == array else node.items[0].items[-1]
            )
            for node in statements
        ]
        if any(
            len(subscripts) != 1
            or kind_of(subscripts[0]) == "Subscript_Triplet"
            for subscripts in elements
        ) or not all(_adds_to(statement, holder) for statement in statements):
            return None

        chosen = chosen or any(
            _is_chosen(subscripts[0], computed) for subscripts in elements
        )
        mentions[holder] += 2 * len(statements)

    # Every mention of an array, or of the object that holds it, is one of its
    # sums.
    counts = Counter(list_names_in(nest))
    if not chosen or any(
        counts[name] != count for name, count in mentions.items()
    ):
        return None

    for variable in variables:
        # The rewrite counts with default integers, as the loops do.
        declared = names.find_host_declaration(variable, nest)
        if declared is None or _classify_type(declared.dtype) != "integer":
            return None

    arrays: dict[str, _Target] = {}
    for array, statements in sums.items():
        path = array.split("%")
        located, holder = names.locate_component(path), names.locate(path[0])
        if (
            located is None
            or holder is None
            or located.declaration.bounds is None
            or "*" in located.declaration.bounds
            or located.declaration.rank != 1
            or _NOT_PLAIN.search(
                f"{located.declaration.attributes} "
                f"{holder.declaration.attributes}"
            )
            or len(path) > 1
            and (
                holder.declaration.bounds is not None
                or "allocatable" in holder.declaration.attributes
            )
        ):
            return None

        module, declaration = located
        if (
            _classify_type(declaration.dtype) not in {"real", "integer"}
            or names.find_changed_kind(
                Fortran2003.Intrinsic_Type_Spec(declaration.dtype),
                module,
                variable=path[0] if len(path) == 1 else None,
            )
            is not None
            or not unordered
            and not (len(path) == 1 and operators.get(array) == "+")
        ):
            return None

        arrays[array] = _Target(
            declaration.dtype,
            len(statements),
            "allocatable" in declaration.attributes,
        )

    if not _is_data_only(nest, names):
        return None

    temporaries = _collect_private_scalars(
        nest,
        names,
        scalars,
        (innermost, loops[-1].variable),
        private,
        lines,
        read_line_span(names.node.content[-1])[1],
    )
    if isinstance(temporaries, str):
        return None

    body = (
        read_line_span(Loop(innermost).statement)[1] + 1,
        read_line_span(Loop(innermost).end)[0] - 1,
    )
    return _Scattered(loops, body, arrays, temporaries)


def _rewrite_with_slot(
    lines: Sequence[str], array: str, copy: str, slot: str
) -> tuple[list[str], int]:
    """
    Write each element of ``array`` in ``lines`` as an element of its copy in a
    slot: ``a(s)`` and ``object%a(s)`` become ``copy(s, slot)``.

    Returns the new lines and how many elements there were.
    """
    pattern = re.compile(
        r"(?i)(?<![\w%])"
        + r"\s*%\s*".join(map(re.escape, array.split("%")))
        + r"\s*\("
    )
    return _rewrite_references(
        lines, pattern, lambda _reference, held: f"{copy}({held}, {slot})"
    )


def _sum_in_copies(
    nest: Base, found: _Scattered, tag: _Tag, lines: Sequence[str]
) -> _Summed | None:
    """
    Write the lines that take the place of a nest that sums into elements its
    values choose (see ``lower_scattered_sums``).

    Returns them with their declarations; None where an element is written
    over several lines. ``tag`` begins the names they introduce.
    """
    first, last = read_line_span(nest)
    original = lines[first - 1 : last]
    indent = read_indent(original[0])
    slots = _Slots(tag, found.loops, found.temporaries)
    partials = {
        array: tag.name_partial(index)
        for index, array in enumerate(found.arrays, 1)
    }

    body = rename_in_lines(
        lines[found.body[0] - 1 : found.body[1]], slots.name_copies()
    )
    for array, partial in partials.items():
        body, replaced = _rewrite_with_slot(body, array, partial, f"{tag}slot")
        if replaced != 2 * found.arrays[array].sums:
            return None

    declarations = [
        f"logical :: {tag}on",
        f"{_WIDE} :: {tag}wide",
        f"integer :: {tag}slot, {tag}t, {tag}o, {tag}e, {tag}total, {tag}used",
        *slots.write_declarations(),
        *(
            f"{found.arrays[array].dtype}, allocatable, save :: {partial}(:, :)"
            for array, partial in partials.items()
        ),
    ]

    text = _put(
        indent,
        0,
        [
            *slots.write_bounds(),
            slots.write_count(),
            # One default integer counts the iterations, and the copies of an
            # array are a few MiB at most.
            # The bounds of an array are asked for only where the nest runs and
            # the array is allocated.
            tag.write_on_test(),
            *(
                f"if ({tag}on) {tag}on = allocated({array})"
                for array in partials
                if found.arrays[array].allocatable
            ),
            f"if ({tag}on) {tag}on = "
            + " .and. ".join(
                f"size({array}) <= {SCATTER_ELEMENTS}" for array in partials
            ),
            f"if ({tag}on) then",
            f"  {tag}total = int({tag}wide)",
            f"  {tag}used = min({SCATTER_SLOTS}, {tag}total)",
        ],
    )

    for array, partial in partials.items():
        text += _put(
            indent,
            1,
            write_allocation_lines(
                partial,
                f"lbound({partial}, 1) > lbound({array}, 1) .or. ubound({partial}, 1) < ubound({array}, 1)",
                f"lbound({array}, 1):ubound({array}, 1), {SCATTER_SLOTS}",
            ),
        )
        text += _put(
            indent,
            1,
            dedent(f"""\
                do {tag}slot = 1, {tag}used
                  do {tag}e = lbound({array}, 1), ubound({array}, 1)
                    {partial}({tag}e, {tag}slot) = 0
                  end do
                end do
                """).splitlines(),
        )

    # Each slot takes every SCATTER_SLOTS-th iteration of all the loops, in
    # their order.
    text += slots.write_loop(indent + INDENT, f"{tag}used", SCATTER_SLOTS, body)

    for array, partial in partials.items():
        text += _put(
            indent,
            1,
            dedent(f"""\
                do {tag}e = lbound({array}, 1), ubound({array}, 1)
                  do {tag}slot = 1, {tag}used
                    {array}({tag}e) = {array}({tag}e) + {partial}({tag}e, {tag}slot)
                  end do
                end do
                """).splitlines(),
        )

    text += _put(indent, 0, slots.write_final_variables())
    text += [
        *_put(indent, 0, ["else"]),
        *original,
        *_put(indent, 0, ["end if"]),
    ]
    return _Summed(text, declarations)


def _has_name_or_label(statement: Base) -> bool:
    """
    Tell whether a statement has a construct name or a label, which no copy of
    it in the same routine may repeat.
    """
    return (
        get_construct_name(statement) is not None
        or get_label(statement) is not None
    )


def _is_trailing_comment(node: Base) -> bool:
    """
    Tell whether a node is a comment that follows a statement on its line.

    A copy of the statement's lines already holds it.
    """
    return kind_of(node) == "Comment" and not get_source_line(
        node
    ).lstrip().startswith("!")


def _get_assignment(part: Base) -> Base | None:
    """
    Read the assignment that a part of a split nest is or, as an IF statement,
    runs; None for a statement that opens or ends a branch and for a comment.
    """
    if kind_of(part) == "If_Stmt":
        part = get_conditional_statement(part)
    return part if kind_of(part) == "Assignment_Stmt" else None


def _get_part_condition(part: Base) -> Base | None:
    """Read the condition that a part of a split nest evaluates, if any."""
    return (
        get_condition(part)
        if kind_of(part) in {"If_Stmt", "If_Then_Stmt", "Else_If_Stmt"}
        else None
    )


def _list_names_read(part: Base) -> list[str]:
    """
    List the names that an assignment, an IF statement or a statement that opens
    a branch reads.
    """
    read = list_names_in(_get_part_condition(part))
    assignment = _get_assignment(part)
    if assignment is not None:
        # The target's first name is what the assignment writes.
        read += list_names_in(get_assignment_target(assignment))[1:]
        read += list_names_in(get_assignment_value(assignment))
    return read


def _list_split_parts(
    body: Sequence[Base], *, masked: bool
) -> list[Base] | None:
    """
    List the assignments, the IF statements and those that open and end branches
    in ``body``, in the order of the source.

    None where the body holds anything but assignments, comments and, with
    ``masked``, IFs around assignments.
    """
    parts: list[Base] = []
    for item in body:
        kind = kind_of(item)
        if kind == "Comment":
            continue

        if kind == "If_Construct" and masked:
            inner = _list_split_parts(item.content, masked=True)
            if inner is None:
                return None
            parts += inner
        elif kind == "Assignment_Stmt" or (
            masked and (kind in IF_PARTS or _get_assignment(item) is not None)
        ):
            parts.append(item)
        else:
            return None
    return parts


def _list_kept_parts(body: Sequence[Base], kept: Collection[int]) -> list[Base]:
    """
    List what a nest of the assignments whose ids are ``kept`` holds of
    ``body``: them with the IFs around them, and the comments.

    An IF construct goes where it keeps no assignment, and so do its branches
    after the last that keeps one.
    An empty branch before that one stays, since it decides whether the later
    one runs: without its update, ``if (a) then; x(i) = 0; else; s = s + 1;
    end if`` still accumulates only where ``a`` is false.
    """
    parts: list[Base] = []
    for item in body:
        kind = kind_of(item)
        if kind == "Comment":
            if not _is_trailing_comment(item):
                parts.append(item)
        elif kind == "If_Construct":
            parts += _list_kept_branches(item, kept)
        elif id(_get_assignment(item)) in kept:
            parts.append(item)
    return parts


def _list_kept_branches(construct: Base, kept: Collection[int]) -> list[Base]:
    """List what ``_list_kept_parts`` does for one IF construct."""
    parts: list[Base] = []
    needed = 0
    for item in construct.content:
        if kind_of(item) == "End_If_Stmt":
            return [*parts[:needed], item] if needed else []

        if kind_of(item) in IF_PARTS:
            parts.append(item)
            continue

        inner = _list_kept_parts([item], kept)
        parts += inner
        if any(kind_of(part) != "Comment" for part in inner):
            needed = len(parts)
    raise ValueError("An IF construct without END IF")


def _list_element_reads(part: Base, array: str) -> list[Base]:
    """
    Exclude components and implied DOs, whose iterator may hide the loop's.
    The caller checks that the result accounts for every read of the array.
    """
    return [
        node
        for node in walk(part, Fortran2003.Part_Ref)
        if get_reference_name(node) == array
        and (
            find_parent_of_kind(node, "Data_Ref") is None
            or find_parent_begun_by(node, "Data_Ref") is not None
        )
        and not is_inside(node, {"Ac_Implied_Do"}, part)
    ]


class _SplitBody(NamedTuple):
    """
    Assignments under counted loops, and under IFs where a split takes them.
    """

    chain: list[Loop]

    # What the innermost loop holds, comments included.
    body: list[Base]

    # The assignments, the IF statements and those that open and end branches,
    # and of all these the assignments alone, in the order of the source.
    parts: list[Base]
    statements: list[Base]

    # The names that the assignments give values, the assignments to elements
    # and the arrays of those.
    computed: set[str]
    elements: list[Base]
    arrays: set[str]

    @property
    def conditions(self) -> list[Base]:
        return [
            condition
            for part in self.parts
            if (condition := _get_part_condition(part)) is not None
        ]

    def list_kept(self, statements: Iterable[Base]) -> list[Base]:
        """List the parts and comments of a nest of some of the statements."""
        return _list_kept_parts(self.body, {id(item) for item in statements})

    def can_split(
        self,
        nest: Base,
        calls: _SplitCalls,
        accumulating: Collection[str] = (),
    ) -> bool:
        """
        Copies must count alike, repeat no construct name or label, and only
        accumulations may carry values.
        """
        names = calls.scopes.names
        return (
            not any(
                _has_name_or_label(statement)
                for loop in self.chain
                for statement in (loop.statement, loop.end)
            )
            and _loops_count_alike(self.chain, self.statements, calls)
            and not _carries_scalars(
                self.body, self.computed.difference(accumulating)
            )
            and _has_unaliased_names(nest, self.chain, self.computed, names)
            and all(
                _is_plain_element(names, get_assignment_target(item))
                for item in self.elements
            )
        )

    def can_copy(
        self,
        calls: _SplitCalls,
        statements: Sequence[Base],
        hidden: Collection[str],
    ) -> bool:
        """Rule out calls that see values the other nest writes."""
        return all(
            calls.can_repeat(item, hidden, self.computed)
            for item in statements
            if kind_of(item) != "Comment"
        )

    def gives_own_elements(self, target: Base, calls: _SplitCalls) -> bool:
        """
        Tell whether each iteration has an element of its own in ``target``.

        Each loop's variable is a whole subscript, and the nest leaves the
        other subscripts alone: ``x(i,now,j)`` in loops over ``j`` and ``i``.
        """
        variables = {str(loop.variable) for loop in self.chain}
        changed = self.computed | self.arrays | variables
        whole: set[str] = set()
        for subscript in list_subscripts(target):
            if normalize(subscript) in variables:
                whole.add(normalize(subscript))
            elif not changed.isdisjoint(
                list_names_in(subscript)
            ) or not calls.can_repeat(subscript, self.arrays, changed):
                return False
        return whole == variables

    def find_order(
        self, taken: Sequence[Base], calls: _SplitCalls
    ) -> _Order | None:
        """
        Find the order in which a nest of the parts ``taken`` and one of the
        rest, which writes the elements, leave every value as it was.

        For ``s = max(s, x(i))`` before ``x(i) = x(i) + 1``, the nest that
        reads ``x`` goes first; for the opposite order of the two, the nest
        that writes it. Without such reads, that is also the order.
        None where ``taken`` may read an element of another iteration, or reads
        elements both before and after they are written; so also where it reads
        an array assigned as a whole too: ``z = 0`` before ``z(i) = 1``.
        """
        read = {name for part in taken for name in _list_names_read(part)}
        if read & self.arrays & self.computed:
            return None

        orders = {
            self.find_array_order(array, taken, calls)
            for array in self.arrays & read
        }
        orders.discard(_Order.EITHER)
        if len(orders) > 1:
            return None
        return orders.pop() if orders else _Order.WRITES_FIRST

    def find_array_order(
        self, array: str, taken: Sequence[Base], calls: _SplitCalls
    ) -> _Order | None:
        """
        Find the order that ``find_order`` does for one array of which the nest
        of ``taken`` reads elements.
        """
        taken_ids = {id(part) for part in taken}
        written_ids = {id(item) for item in self.elements}
        reads: list[int] = []
        targets: dict[int, Base] = {}
        for position, part in enumerate(self.parts):
            if id(part) in taken_ids and array in _list_names_read(part):
                reads.append(position)

            assignment = _get_assignment(part)
            if assignment is not None and id(assignment) in written_ids:
                target = get_assignment_target(assignment)
                if find_target_base(target) == array:
                    targets[position] = target

        written = next(iter(targets.values()))
        element = normalize(written)
        if any(
            normalize(target) != element for target in targets.values()
        ) or not self.gives_own_elements(written, calls):
            return None

        own = []
        others = []
        for position in reads:
            part = self.parts[position]
            references = _list_element_reads(part, array)
            if len(references) != _list_names_read(part).count(array):
                return None
            for node in references:
                if normalize(node) == element:
                    own.append(position)
                elif self.computed.intersection(list_names_in(node)):
                    return None
                else:
                    others.append(node)

        # A read outside the entire written set imposes no order.
        # Ignore IF masks in both sets, even for host execution.
        if others and not are_disjoint(
            self.chain, calls.scopes, written, others
        ):
            return None
        if not own:
            return _Order.EITHER

        # Two branches of one construct never run both, so that the order of the
        # source is also that of each iteration.
        if max(own) < min(targets):
            return _Order.READS_FIRST
        if min(own) > max(targets):
            return _Order.WRITES_FIRST
        return None


class _Order(Enum):
    """
    Which of two nests runs first: the one that reads the elements that the
    other writes, or that other one.
    """

    EITHER = auto()
    READS_FIRST = auto()
    WRITES_FIRST = auto()


def _read_split_body(nest: Base, *, masked: bool = False) -> _SplitBody | None:
    """
    Read a chain of counted loops around assignments alone or, with ``masked``,
    around assignments and IFs around assignments.
    """
    loop = Loop.match(nest)
    if loop is None:
        return None

    chain = loop.list_chain()
    if any(item.read_counting() is None for item in chain):
        return None

    body = chain[-1].list_body(comments=True)
    parts = _list_split_parts(body, masked=masked)
    if parts is None:
        return None

    statements = [
        assignment
        for part in parts
        if (assignment := _get_assignment(part)) is not None
    ]
    elements = [
        item
        for item in statements
        if kind_of(get_assignment_target(item)) != "Name"
    ]
    arrays = collect_assigned_names(elements, target=find_target_base)
    return _SplitBody(
        chain,
        body,
        parts,
        statements,
        collect_assigned_names(statements),
        elements,
        arrays,
    )


class _Copy(NamedTuple):
    """One copy's statements, DO comment and preceding directive."""

    statements: Sequence[Base]
    comment: str = ""
    marker: str = ""


def _write_split_nests(
    chain: Sequence[Loop], parts: Iterable[_Copy], lines: Sequence[str]
) -> list[str]:
    """Copy the counted loops around the statements of each part."""

    def copy(node: Base) -> Sequence[str]:
        first, last = read_line_span(node)
        return lines[first - 1 : last]

    heads = [line for loop in chain for line in copy(loop.statement)]
    ends = [line for loop in reversed(chain) for line in copy(loop.end)]
    result: list[str] = []
    for part in parts:
        if part.marker:
            result.append(part.marker)
        if part.comment:
            result.append(heads[0].rstrip("\n") + "  " + part.comment + "\n")
            result.extend(heads[1:])
        else:
            result.extend(heads)

        for item in part.statements:
            result.extend(copy(item))
        result.extend(ends)
    return result


class _Addition(NamedTuple):
    """
    The additions of a nest that is split that name one element, with the
    statements of their nest.
    """

    # The array they add to.
    array: str

    # The assignments of the nest's scalars and the additions, in the order of
    # the source.
    statements: list[Base]


def _divide_scattered_additions(
    nest: Base, calls: _SplitCalls
) -> list[_Addition] | None:
    """
    Divide a nest that adds to array elements through several subscript
    tuples into the statements of one nest for each tuple.

    Each nest takes all the assignments of scalars and the additions through one
    tuple, in the order of the source.
    Each element then ends with the same terms, added in another order, and each
    scalar with the same value.

    None where the nest:
    - is not a chain of counted loops around assignments alone;
    - adds through fewer than two tuples, or through one whose element no value
      of the nest chooses (the proof takes such a nest as it is);
    - assigns an element in another way;
    - has a construct name or a label that each nest would hold;
    - has loops whose copies would not count alike (``_loops_count_alike``);
    - reads a scalar before the iteration assigns it;
    - reads an array that it adds to anywhere but in the addition;
    - writes or counts with a variable that another name may reach, or lies in
      a construct with names of its own (``_has_unaliased_names``);
    - calls a function that does more than compute its result, or that may see
      the arrays or the scalars the nest computes (``_SplitCalls.can_repeat``).
    """
    split = _read_split_body(nest)
    if split is None:
        return None

    body, additions, arrays = split.statements, split.elements, split.arrays
    tuples: dict[str, list[Base]] = {}
    for item in additions:
        tuples.setdefault(normalize(get_assignment_target(item)), []).append(
            item
        )
    if (
        len(tuples) < 2
        or not all(
            any(
                _is_chosen(subscript, split.computed)
                for subscript in subscripts
            )
            for subscripts in (
                list_subscripts(get_assignment_target(item))
                for item in additions
            )
        )
        or not split.can_split(nest, calls)
    ):
        return None

    for item in body:
        target = list_names_in(get_assignment_target(item))
        read = set(_list_names_read(item))
        if kind_of(get_assignment_target(item)) == "Name":
            if read & arrays:
                return None
        elif not _adds_to(item, target[0]) or read & arrays - {target[0]}:
            return None

    if any(
        _has_name_or_label(item)
        for item in body
        if kind_of(get_assignment_target(item)) == "Name"
    ) or not split.can_copy(calls, body, arrays):
        return None

    return [
        _Addition(
            list_names_in(get_assignment_target(group[0]))[0],
            [
                item
                for item in body
                if any(item is addition for addition in group)
                or kind_of(get_assignment_target(item)) == "Name"
            ],
        )
        for group in tuples.values()
    ]


def _split_scattered_additions(
    nest: Base, parts: Sequence[_Addition], lines: Sequence[str]
) -> list[str]:
    """
    Write the nests that take the place of a nest that adds to array elements
    through several subscript tuples, one for each tuple (see
    ``_divide_scattered_additions``).

    A nest such as::

        do i = 1, size(points)
          k = points(i)%k
          q(k) = q(k) + flux(i)
          q(k+1) = q(k+1) - flux(i)
        end do

    adds to elements that its values choose: as an entry it needs the elements
    of all its additions to be distinct, and two points next to each other add
    to one element. It becomes::

        do i = 1, size(points)  !$fort alone
          k = points(i)%k
          q(k) = q(k) + flux(i)
        end do
        do i = 1, size(points)  !$fort alone
          k = points(i)%k
          q(k+1) = q(k+1) - flux(i)
        end do

    The DO statement of each says that it is an entry of its own: nests over
    the same iterations would be one kernel, whose elements would have to be
    distinct across both. As two entries, each needs the elements of its own
    tuple to be distinct.
    """

    return _write_split_nests(
        Loop(nest).list_chain(),
        (_Copy(part.statements, ALONE) for part in parts),
        lines,
    )


def lower_scattered_sums(
    text: str,
    routines: RoutinePatterns,
    *,
    unordered: RoutinePatterns = (),
    sources: Sequence[str] = (),
    split_sources: SplitSources | None = None,
) -> tuple[str, list[ElementSums]]:
    """
    Let the nests of the selected routines that sum into elements that their
    values choose sum into copies.

    A nest such as::

        do l = 1, size(points)
          k = points(l)%zk
          profile(k) = profile(k) + points(l)%flux * dz(k)
        end do

    sums into an element that a value it computes chooses, which several
    iterations may share: as an entry, it would run its iterations one
    after another. Where the order of the sums is free, it becomes::

        allocate a copy of profile for each of up to SCATTER_SLOTS slots
        set the copies to zero
        ! each slot takes every SCATTER_SLOTS-th iteration
        do slot = 1, used
          do t = slot, iterations, SCATTER_SLOTS
            l = 1 + (t - 1)
            k = points(l)%zk
            copies(k, slot) = copies(k, slot) + points(l)%flux * dz(k)
          end do
        end do
        do e = lbound(profile, 1), ubound(profile, 1)
          ! the copies of an element, slot after slot
          do slot = 1, used
            profile(e) = profile(e) + copies(e, slot)
          end do
        end do

    whose nests run their outer loops at once. The copies are an
    allocatable array that the routine saves, allocated anew only when the array
    leaves its bounds. The order of each sum is fixed, the same on the host and
    on the device: by slot, and within a slot in the order of the source. It is
    not the source's order, so a sum is taken only where a
    ``!$fort reduction(+: profile)`` directive (or an OpenMP clause) says the
    order is free, or in the routines ``unordered`` names, whose sums the
    description leaves in any order, for a nest in no loop. An array that is not
    allocated, or has more than ``SCATTER_ELEMENTS`` elements, keeps the nest as
    it is, which runs then; so does a nest of no iterations. See
    ``_find_scattered_sums`` for the nests taken.

    A nest that this does not take, and that adds to elements through several
    subscript tuples where the order of its sums is free in the same way, is
    split into one nest for each tuple (see ``_split_scattered_additions``).
    ``routines`` and ``unordered`` are ``module::name`` values or globs, as
    in a selection; ``sources`` the texts of the project's other sources, for
    what the names of a module stand for.
    Both passes that split nests share ``split_sources`` during preparation.
    No nest of a routine is split where the routine or its hosts use a module
    that neither ``text`` nor ``sources`` holds, directly or through the
    modules they use.
    Intrinsic modules, such as ``iso_fortran_env``, do not count.
    Returns the new text and a record per nest.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    lines = rewrite.lines
    records: list[ElementSums] = []
    numbers = Numbered(Prefix.SCATTERED_SUMS)
    if split_sources is None:
        split_sources = SplitSources([text, *sources])
    for routine in _list_routines(
        rewrite,
        sources,
        unordered,
        need_order=True,
        split_sources=split_sources,
    ):
        calls = split_sources.read_calls(routine)
        for candidate in routine.walk_nests():
            if not candidate.is_plain(lines):
                continue

            nest = candidate.nest
            found = _find_scattered_sums(
                nest,
                routine.names,
                candidate.operators,
                candidate.private,
                lines,
                routine.unordered,
            )
            written = (
                _sum_in_copies(
                    nest,
                    found,
                    _Tag(f"{Prefix.SCATTERED_SUMS}{numbers.next}_"),
                    lines,
                )
                if found is not None
                else None
            )
            if found is None or written is None:
                parts = _divide_scattered_additions(nest, calls)
                if parts is None or not all(
                    routine.unordered
                    or candidate.operators.get(part.array) == "+"
                    for part in parts
                ):
                    continue

                rewrite.edits.append(
                    Edit(
                        candidate.first,
                        candidate.last,
                        _split_scattered_additions(nest, parts, lines),
                    )
                )
                records.append(
                    {
                        **routine.read_place(candidate.first),
                        "arrays": sorted({part.array for part in parts}),
                        "split": len(parts),
                    }
                )
                continue

            numbers.take()
            routine.replace(candidate, written)
            records.append(
                {
                    **routine.read_place(candidate.first),
                    "arrays": sorted(found.arrays),
                }
            )
    return rewrite.write_result(), records


class ElementAccumulators(Place):
    """
    A nest that accumulated into ``elements`` that its loops do not choose, and
    now accumulates in scalars.
    """

    elements: list[str]


_NO_PLAIN_ARRAY = re.compile(r"\b(pointer|target|volatile|asynchronous)\b")

# What stands in for an element in a copy of a statement that is asked whether
# it accumulates the element.
_PROBE = f"{Prefix.ELEMENT_VALUE}_probe"

# What an expression of one value is made of besides names, elements and
# intrinsic functions.
_ONE_VALUE = ELEMENT_OPERATIONS | {
    "Level_4_Expr",
    "And_Operand",
    "Or_Operand",
    "Equiv_Operand",
    "Logical_Literal_Constant",
}


class _Accumulated(NamedTuple):
    """
    An array whose elements a nest accumulates into: the elements, each as the
    nest names it, the array's type spec, and the edits that write each
    assignment to the whole array as the assignments to its elements.
    """

    elements: list[str]
    dtype: str
    whole: list[Edit]


class _NotElementwise(Exception):
    """
    An expression that does not give each element of a small array a value of
    its own.
    """


def _is_one_value(node: object, names: Names) -> bool:
    """
    Tell whether an expression is one value: of constants, scalar variables,
    elements of arrays at scalar subscripts and elemental intrinsic functions of
    those.
    """
    if isinstance(node, (tuple, list)):
        return all(_is_one_value(item, names) for item in node)
    if not isinstance(node, Base):
        return True

    kind = kind_of(node)
    if kind == "Name":
        found = names.find(str(node))
        return found is not None and found.bounds is None

    if kind == "Part_Ref":
        found = names.find(str(node.items[0]))
        subscripts = list_subscripts(node)
        return (
            found is not None
            and found.bounds is not None
            and found.rank == len(subscripts)
            and all(
                kind_of(item) != "Subscript_Triplet"
                and _is_one_value(item, names)
                for item in subscripts
            )
        )

    if kind == "Intrinsic_Function_Reference":
        return str(node.items[0]).lower() in ELEMENTAL and _is_one_value(
            node.items[1], names
        )

    if kind == "Actual_Arg_Spec":
        return _is_one_value(node.items[1], names)
    return kind in _ONE_VALUE and _is_one_value(node.items, names)


def _rewrite_at_place(
    value: object, name: str, place: str, index: int, extent: int, names: Names
) -> object:
    """
    Write an expression of the whole small array ``name`` as the expression of
    its element at ``place``.

    The array stands for that element, an array constructor of ``extent``
    values for its ``index``-th value, counted from zero, and one value for
    itself: for the second of two elements, ``s + [x, y]`` becomes
    ``s(2) + (y)``.
    Raises ``_NotElementwise`` for any other expression.
    """

    def read_term(term: Base) -> str | Base | None:
        kind = kind_of(term)
        if kind == "Name" and str(term).lower() == name:
            return name

        if kind == "Array_Constructor":
            values = list_constructor_values(term)
            if len(values) != extent or not all(
                _is_one_value(item, names) for item in values
            ):
                raise _NotElementwise
            return parse_alone(Fortran2003.Parenthesis, f"({values[index]})")

        if _is_one_value(term, names):
            return term
        if kind in _ONE_VALUE or (
            kind == "Intrinsic_Function_Reference"
            and get_reference_name(term) in ELEMENTAL
        ):
            return None
        raise _NotElementwise

    return rewrite_element(value, place, read_term)


def _read_condition(statement: Base, lines: Sequence[str]) -> str:
    """
    Read the condition of an IF statement as its line writes it, or as the tree
    does where it takes several lines.
    """
    first, last = read_line_span(statement)
    code = read_code(lines[first - 1])
    opening = code.find("(")
    closing = (
        find_closing_parenthesis(code, opening)
        if first == last and opening >= 0
        else None
    )
    return (
        code[opening + 1 : closing]
        if closing is not None
        else str(statement.items[0])
    )


def _accumulates(statement: str, name: str, element: str) -> bool:
    """
    Tell whether an assignment, as text, accumulates ``element`` of the array
    ``name`` and names the array no other way.
    """
    replaced, count = _replace_element([statement], name, element, _PROBE)
    if count != 2 or compile_name_pattern(name).search(replaced[0]):
        return False

    try:
        probe = parse_alone(Fortran2003.Assignment_Stmt, replaced[0].strip())
    except NoMatchError:
        return False

    return (
        kind_of(probe.items[0]) == "Name"
        and _OPERATORS.get(_read_operator(probe, _PROBE) or "") is not None
    )


def _find_small_array(
    name: str,
    declared: Declaration,
    assignments: Sequence[Base],
    mentions: int,
    names: Names,
    lines: Sequence[str],
) -> _Accumulated | None:
    """
    Find how a nest accumulates into a small array of constant bounds, element
    by element or whole.

    None where ``name`` is no such array, or the nest does anything else with
    it.

    The nest assigns elements at integer constants, each the accumulation of
    the element (``s(2) = s(2) + x``), and the whole array, each element the
    accumulation of itself (``s = s + [x, y]``, ``s = max(s, x)``), and
    names the array nowhere else: ``mentions`` is how often it names it.
    """
    bounds = read_constant_bounds(declared)
    if (
        bounds is None
        or not 1
        <= math.prod(upper - lower + 1 for lower, upper in bounds)
        <= SMALL_ARRAY_ELEMENTS
        or sum(list_names_in(node).count(name) for node in assignments)
        != mentions
    ):
        return None

    places = list(list_element_places(bounds))
    used: set[str] = set()
    whole: list[Edit] = []
    for node in assignments:
        target = node.items[0]
        if kind_of(target) == "Part_Ref":
            subscripts = [normalize(item) for item in list_subscripts(target)]
            place = ",".join(subscripts)
            if place not in places or not _accumulates(
                str(node), name, f"{name}({place})"
            ):
                return None

            used.add(place)
            continue

        statement = widen_to_one_line_if(node)
        first, last = read_line_span(statement)
        margin = read_indent(lines[first - 1])
        if any(";" in read_code(line) for line in lines[first - 1 : last]):
            return None

        try:
            assigned = [
                f"{name}({place}) = {_rewrite_at_place(node.items[2], name, place, index, len(places), names)}"
                for index, place in enumerate(places)
            ]
        except _NotElementwise:
            return None

        if not all(
            _accumulates(text, name, f"{name}({place})")
            for text, place in zip(assigned, places, strict=True)
        ):
            return None

        if statement is node:
            written = [margin + text + "\n" for text in assigned]
        else:
            written = [
                f"{margin}if ({_read_condition(statement, lines)}) then\n",
                *(margin + INDENT + text + "\n" for text in assigned),
                f"{margin}end if\n",
            ]
        whole.append(Edit(first, last, written))
        used.update(places)

    return _Accumulated(
        [f"{name}({place})" for place in places if place in used],
        declared.dtype,
        whole,
    )


def _find_accumulated_elements(
    nest: Base,
    names: Names,
    lines: Sequence[str],
) -> dict[str, _Accumulated] | None:
    """
    Find the elements that ``nest`` assigns and that its loops do not choose.

    Returns, for each array of such elements, those elements and how the nest
    comes to name them alone; None where the nest holds anything else that a
    nest of scalars would not.

    The array is the routine's own, a local or a dummy argument, so that nothing
    the nest calls can reach it, and it is a plain one (no pointer, target,
    volatile or asynchronous one). The nest assigns one element of it, whose
    subscripts name variables and constants that the nest does not assign; or it
    is a small array of constant bounds (``SMALL_ARRAY_ELEMENTS`` elements at
    most) that the nest accumulates into element by element, each element at
    integer constants, or whole (see ``_find_small_array``).
    """
    scan = _scan(nest)
    if scan.reason is not None or any(
        kind_of(node.items[0]) not in {"Name", "Part_Ref"}
        for node in scan.assignments
    ):
        return None

    assigned = scan.assigned
    written: dict[str, list[Base]] = {}
    for node in scan.assignments:
        target = node.items[0]
        name = str(
            target.items[0] if kind_of(target) == "Part_Ref" else target
        ).lower()
        written.setdefault(name, []).append(node)

    counts = Counter(list_names_in(nest))
    found: dict[str, _Accumulated] = {}
    for name, nodes in written.items():
        targets = [get_assignment_target(node) for node in nodes]
        declaration = names.find_host_declaration(name, nest)
        if declaration is None or declaration.bounds is None:
            if all(kind_of(target) == "Name" for target in targets):
                continue
            return None

        if (
            name not in names.own
            or _NO_PLAIN_ARRAY.search(declaration.attributes)
            or _classify_type(declaration.dtype) is None
        ):
            return None

        listed = (
            targets[0].items[1] if kind_of(targets[0]) == "Part_Ref" else None
        )
        if (
            listed is not None
            and len({normalize(target) for target in targets}) == 1
            and not any(
                kind_of(item) == "Subscript_Triplet" or not _is_plain(item)
                for item in list_subscripts(targets[0])
            )
            and not set(list_names_in(listed)) & assigned
        ):
            found[name] = _Accumulated([str(targets[0])], declaration.dtype, [])
            continue

        small = _find_small_array(
            name, declaration, nodes, counts[name], names, lines
        )
        if small is None:
            return None
        found[name] = small
    return found


def lower_element_accumulators(
    text: str, routines: RoutinePatterns, sources: Sequence[str] = ()
) -> tuple[str, list[ElementAccumulators]]:
    """
    Let the nests of the selected routines that accumulate into elements
    accumulate in scalars instead.

    A nest such as::

        do k = 1, nz
          do j = 1, ny
            flux(west) = flux(west) + u(0,j,k) * area(j,k)
          end do
        end do

    adds to one element of a small array, which no loop of it chooses. It
    becomes::

        fort_elt1 = flux(west)
        do k = 1, nz
          do j = 1, ny
            fort_elt1 = fort_elt1 + u(0,j,k) * area(j,k)
          end do
        end do
        flux(west) = fort_elt1

    which computes the same values in the same order, and is a nest that
    only accumulates scalars (see ``lower_reductions``). A small array of
    constant bounds that the nest accumulates into whole, as an OpenMP
    reduction over an array does (``s = s + [a(i) * dz, dz]``), or element
    by element, gets a scalar for each element: the nest accumulates each of
    them, one assignment for each. That is done for a nest that assigns
    nothing but scalars and such elements (see ``_find_accumulated_elements``),
    where ``lower_reductions`` looks at it: a nest in no loop, or one under
    a ``!$fort reduction`` directive, which then names the scalars of each
    array it names. ``routines`` are ``module::name`` values or globs, as
    in a selection; ``sources`` the texts of the project's other sources,
    for what the names of a module stand for. Returns the new text and a
    record per nest.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    lines, edits = rewrite.lines, rewrite.edits
    records: list[ElementAccumulators] = []
    numbers = Numbered(Prefix.ELEMENT_VALUE)
    for routine in _list_routines(rewrite, sources):
        for run in routine.list_runs():
            for candidate in run:
                stated = candidate.stated
                if (
                    candidate.in_loop and stated is None
                ) or not candidate.is_plain(lines):
                    continue

                first, last = candidate.first, candidate.last
                found = _find_accumulated_elements(
                    candidate.nest, routine.names, lines
                )
                if not found:
                    continue

                # The assignments to a whole small array are those of its
                # elements first.
                shifted = [
                    Edit(
                        edit.first - first + 1,
                        edit.last - first + 1,
                        edit.lines,
                    )
                    for item in found.values()
                    for edit in item.whole
                ]
                body = apply_edits(lines[first - 1 : last], shifted)

                scalars: dict[str, str] = {}
                for name, accumulated in sorted(found.items()):
                    for element in accumulated.elements:
                        scalars[element] = (
                            f"{Prefix.ELEMENT_VALUE}{numbers.next + len(scalars)}"
                        )
                        body, _replaced = _replace_element(
                            body, name, element, scalars[element]
                        )

                    # Each mention of the array was one of these elements.
                    if any(
                        compile_name_pattern(name).search(read_code(line))
                        for line in body
                    ):
                        break
                else:
                    numbers.take(len(scalars))
                    indent = read_indent(lines[first - 1])
                    loaded = [
                        f"{indent}{scalars[element]} = {element}\n"
                        for element in scalars
                    ]
                    stored = [
                        f"{indent}{element} = {scalars[element]}\n"
                        for element in scalars
                    ]
                    elements = [
                        (name, element)
                        for name in sorted(found)
                        for element in found[name].elements
                    ]
                    routine.declarations += [
                        f"{found[name].dtype} :: {scalars[element]}"
                        for name, element in elements
                    ]

                    if stated is not None:
                        # The directive stands right before the nest, and says
                        # of each scalar what it says of the array.
                        operators = candidate.operators
                        clauses = "".join(
                            f" reduction({operators[name]}: {scalars[element]})"
                            for name, element in elements
                            if name in operators
                        )
                        body = [
                            lines[stated.position].rstrip("\n")
                            + clauses
                            + "\n",
                            *lines[stated.position + 1 : first - 1],
                            *body,
                        ]

                    edits.append(
                        Edit(candidate.start, last, [*loaded, *body, *stored])
                    )
                    records.append(
                        {
                            **routine.read_place(first),
                            "elements": [
                                element for _name, element in elements
                            ],
                        }
                    )

    return rewrite.write_result(), records


class IterationSums(Place):
    """
    A loop at ``line`` each of whose iterations sums into the scalars ``sums``,
    which the device now sums in parts.
    """

    sums: list[str]


class _First(NamedTuple):
    """
    The statement that gives a sum its first value in each iteration, and the
    type spec of the sum.
    """

    statement: Base
    dtype: str


class _IterationSum(NamedTuple):
    """
    A loop whose iterations each sum a nest's terms into scalars.

    How it counts, the nest that sums, the first value of each sum, and the
    statements after the nest.
    """

    counting: Counting
    nest: Base
    sums: dict[str, _First]
    after: list[Base]


def _find_iteration_sums(
    loop: Base,
    names: Names,
    lines: Sequence[str],
    unordered: bool,
) -> _IterationSum | None:
    """
    Find what makes a loop one whose iterations each sum a nest's terms into
    scalars.

    None for any other loop.
    A sum of reals is one only where the description leaves its order free
    (``unordered``).
    """
    counting = Loop(loop).read_counting()
    if counting is None:
        return None

    body = Loop(loop).list_body()
    nests = [index for index, item in enumerate(body) if kind_of(item) == LOOP]
    if (
        len(nests) != 1
        or not nests[0]
        or count_collapsed_loops(
            read_comment(lines[read_line_span(loop)[0] - 1])
        )
        > 1
    ):
        return None

    first, nest, after = body[: nests[0]], body[nests[0]], body[nests[0] + 1 :]

    # The nest holds loops, conditions and sums, and assigns nothing else.
    scan = _scan(nest, names_only=True)
    if scan.reason is not None:
        return None

    sums: dict[str, list[Base]] = {}
    for node in scan.assignments:
        sums.setdefault(str(node.items[0]).lower(), []).append(node)

    counts = Counter(list_names_in(nest))
    assigned = {counting.variable, *scan.assigned}
    found: dict[str, _First] = {}
    for statement in first:
        # Before the nest stands the first value of each sum, which is the same
        # for every term's order.
        name = (
            str(statement.items[0]).lower()
            if kind_of(statement) == "Assignment_Stmt"
            and kind_of(statement.items[0]) == "Name"
            else None
        )
        declaration = (
            names.find_host_declaration(name, loop)
            if name is not None
            else None
        )
        if (
            name is None
            or name not in sums
            or name in found
            or declaration is None
            or declaration.bounds is not None
            or _classify_type(declaration.dtype)
            not in ({"real", "integer"} if unordered else {"integer"})
            or declaration.attributes
            or set(list_names_in(statement.items[2])) & assigned
        ):
            return None

        found[name] = _First(statement, declaration.dtype)

    if (
        set(found) != set(sums)
        or not found
        or any(
            set(list_names_in(limit)) & assigned for limit in Loop(loop).limits
        )
    ):
        return None

    # The nest has a loop to spare: one that can run its iterations at once
    # around the innermost.
    if len(_list_prefix_loops(nest, set(sums))[0]) < 2:
        return None

    for name, statements in sums.items():
        if counts[name] != 2 * len(statements) or not all(
            _read_operator(statement, name) == "+" for statement in statements
        ):
            return None

    if not _are_apart(
        nest, [first.statement for first in found.values()], after
    ):
        return None
    return _IterationSum(counting, nest, found, after)


def _are_apart(
    nest: Base, firsts: Sequence[Base], after: Sequence[Base]
) -> bool:
    """
    Tell whether the statements after a nest leave alone what the nest and the
    first values of its sums read.

    The loop becomes three, and the nests of all iterations run before the
    statements after any of them: those may only be assignments, IF and DO,
    and none may change what the nest reads, in any iteration.
    """
    changed: set[str] = set()
    for statement in after:
        scan = _scan(statement)
        if scan.reason is not None:
            return False

        changed |= scan.assigned

    read = set(list_names_in(nest)).union(
        *(list_names_in(first.items[2]) for first in firsts)
    )
    return not changed & read


def _sum_by_iteration(
    found: _IterationSum,
    number: int,
    lines: Sequence[str],
    first: int,
    last: int,
) -> _Summed:
    """
    Write the three loops that take the place of a loop whose iterations sum.

    The loop stands on lines ``first`` to ``last``.
    The arrays of the sums are numbered from ``number`` on.
    """
    variable, lower, upper = (
        found.counting.variable,
        found.counting.lower,
        found.counting.upper,
    )
    indent = read_indent(lines[first - 1])
    names = {
        name: f"{Prefix.ITERATION_SUMS}{number + index}"
        for index, name in enumerate(sorted(found.sums))
    }

    start, end = read_line_span(found.nest)
    body: list[str] = []
    for line in lines[start - 1 : end]:
        code, comment = split_comment(line)
        for name, array in names.items():
            code = compile_name_pattern(name).sub(f"{array}({variable})", code)
        body.append(code + comment + "\n")

    declarations: list[str] = []
    setup: list[str] = []
    for name, array in names.items():
        declarations.append(
            f"{found.sums[name].dtype}, allocatable, save :: {array}(:)"
        )
        setup += write_allocation_lines(
            array,
            f"lbound({array}, 1) > min({lower}, {upper}) .or. ubound({array}, 1) < max({lower}, {upper})",
            f"min({lower}, {upper}):max({lower}, {upper})",
        )

    given = [
        f"{indent}  {array}({variable}) = {found.sums[name].statement.items[2]}\n"
        for name, array in names.items()
    ]
    taken = [
        f"{indent}  {name} = {array}({variable})\n"
        for name, array in names.items()
    ]

    after = found.after
    rest = (
        lines[read_line_span(after[0])[0] - 1 : read_line_span(after[-1])[1]]
        if after
        else []
    )

    return _Summed(
        [
            *(indent + line + "\n" for line in setup),
            lines[first - 1],
            *given,
            lines[last - 1],
            f"{indent}!$fort reduction(+: {', '.join(names.values())})\n",
            lines[first - 1],
            *body,
            lines[last - 1],
            lines[first - 1],
            *taken,
            *rest,
            lines[last - 1],
        ],
        declarations,
    )


def lower_iteration_sums(
    text: str,
    routines: RoutinePatterns,
    *,
    unordered: RoutinePatterns = (),
    sources: Sequence[str] = (),
) -> tuple[str, list[IterationSums]]:
    """
    Let the device sum in parts what each iteration of a loop sums into a
    scalar, in the selected routines.

    A profile of a field is a sum over each of its planes::

        do k = 1, nz
          s = 0
          do j = 1, ny
            do i = 1, nx
              if (inside(i,j,k)) s = s + u(i,j,k)
            end do
          end do
          profile(k) = s
        end do

    The source adds the terms of a plane in the order of its loops, which
    one thread of the device would have to do for each plane. The loop
    becomes three, with the sums of all iterations in an array that the
    routine saves::

        do k = 1, nz
          sums(k) = 0
        end do
        !$fort reduction(+: sums)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              if (inside(i,j,k)) sums(k) = sums(k) + u(i,j,k)
            end do
          end do
        end do
        do k = 1, nz
          s = sums(k)
          profile(k) = s
        end do

    and the second is then summed like any nest that sums into the elements
    of an array (see ``lower_element_sums``): the terms of each innermost
    loop first, then those sums. That is not the order of the source: the
    last bits of a sum of reals can differ from those of the host's, as they
    do between two orders of any sum, so such a sum is taken only in the
    routines ``unordered`` names (patterns as in a selection), those whose sums
    the description leaves in any order. It is done for a loop that holds, in
    this order, the first values of the sums, one nest of at least two loops
    that only adds to them (under conditions or not), and whatever uses them.
    ``sources`` are the other sources whose modules the routines may use.
    Returns the new text and a record per loop.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    lines = rewrite.lines
    records: list[IterationSums] = []
    numbers = Numbered(Prefix.ITERATION_SUMS)
    for routine in _list_routines(rewrite, sources, unordered):
        for candidate in routine.walk_nests(iteration_sums=True):
            if not candidate.is_plain(lines):
                continue

            found = _find_iteration_sums(
                candidate.nest, routine.names, lines, routine.unordered
            )
            if found is None:
                continue

            summed = _sum_by_iteration(
                found,
                numbers.take(len(found.sums)),
                lines,
                candidate.first,
                candidate.last,
            )
            routine.replace(candidate, summed)
            records.append(
                {
                    **routine.read_place(candidate.first),
                    "sums": sorted(found.sums),
                }
            )
    return rewrite.write_result(), records


_PLAIN_INTRINSICS = {
    "abs",
    "max",
    "min",
    "real",
    "int",
    "dble",
    "nint",
    "sqrt",
    "sign",
    "mod",
    "modulo",
    "kind",
}


def _is_plain(expression: Base | None) -> bool:
    """
    Tell whether an expression names only scalars: no element, no section and no
    call but of a numeric intrinsic.
    """
    for node in walk(expression):
        kind = kind_of(node)
        if kind in {
            "Part_Ref",
            "Function_Reference",
            "Array_Constructor",
            "Structure_Constructor",
            "Array_Section",
            "Section_Subscript_List",
            "Procedure_Designator",
        }:
            return False

        if (
            kind == "Intrinsic_Function_Reference"
            and str(node.items[0]).lower() not in _PLAIN_INTRINSICS
        ):
            return False
    return True


def _is_named(name: str, text: str) -> bool:
    """
    Tell whether lower-case ``text`` names the variable ``name`` (not a field of
    that name).
    """
    return compile_name_pattern(name).search(text) is not None


class _Cell(NamedTuple):
    """
    Where the value of a variable stays on the device: the array of one element
    that holds it, and its type spec.
    """

    array: str
    dtype: str


def _find_kept_values(
    scope: Routine,
    lines: Sequence[str],
    nests: Sequence[tuple[Base, _Nest]],
    taken: int,
) -> dict[str, _Cell]:
    """
    Find the variables of a routine whose accumulated value stays on the device.

    Returns each with where it stays.

    Such a variable is the routine's own and plain: a scalar it declares on one
    line with no attribute and no first value, that is no dummy argument, no
    function result and no loop variable, and that no directive and no internal
    routine names. Kept as the one element of an array, it is to host statements
    what any array is: they ask for it where they name it. So the rewrite is
    right whatever uses the variable; it is made where a nest reads it, which is
    where it saves the way to the host and back. ``taken`` is the number of the
    variables kept before in the source.
    """
    execution = require_part(scope.node, "Execution_Part")
    internal = find_part(scope.node, "Internal_Subprogram_Part")
    inner_names = (
        set(list_names_in(internal)) if internal is not None else set()
    )
    loop_variables = {
        find_do_variable(node)
        for node in walk(scope.node)
        if kind_of(node) == "Nonlabel_Do_Stmt"
    }
    first, last = read_line_span(scope.node)
    directives = " ".join(
        read_comment(line).lower()
        for line in lines[first - 1 : last]
        if "!$" in line and not REDUCTION_LINE.match(line)
    )
    specification = find_part(scope.node, "Specification_Part")
    accumulated = {
        name: reduction.dtype
        for _nest, info in nests
        for name, reduction in info.reductions.items()
        if reduction.category != "logical"
    }
    own = {id(nest) for nest, _info in nests}
    escaping = collect_escaping_names(scope.node)
    cells: dict[str, _Cell] = {}

    for name, dtype in sorted(accumulated.items()):
        declared = [
            (declaration, entity)
            for declaration in list_type_declarations(scope.node)
            for entity in declaration.entities
            if read_entity_name(entity) == name
        ]
        if (
            len(declared) != 1
            or name in escaping
            or name in loop_variables
            or name in inner_names
            or _is_named(name, directives)
        ):
            continue

        declaration, entity = declared[0]
        span = read_line_span(declaration.statement)
        if (
            declaration.attributes
            or any(item is not None for item in entity.items[1:])
            or span[0] != span[1]
            or lines[span[0] - 1].rstrip().endswith("&")
        ):
            continue

        # Its declaration is all the specifications say of it (no SAVE, COMMON,
        # NAMELIST or EQUIVALENCE names it).
        if (
            specification is not None
            and sum(
                _is_named(name, read_code(line).lower())
                for line in lines[
                    read_line_span(specification)[0] - 1 : read_line_span(
                        specification
                    )[1]
                ]
            )
            != 1
        ):
            continue

        # A nest that reads the value without accumulating it: what the device
        # runs with it.
        reads = any(
            kind_of(loop) == LOOP
            and id(loop) not in own
            and not is_inside(loop, {LOOP}, execution)
            and name in list_names_in(loop)
            and not any(
                kind_of(item) == "Assignment_Stmt"
                and kind_of(item.items[0]) == "Name"
                and str(item.items[0]).lower() == name
                for item in walk(loop)
            )
            for loop in walk(execution)
        )
        if reads:
            cells[name] = _Cell(
                f"{Prefix.KEPT_VALUE}{taken + len(cells) + 1}", dtype
            )
    return cells


class _Decided(NamedTuple):
    """
    An IF construct that a kept value decides: its condition, the nests it
    holds, and its first and last line.
    """

    condition: str
    nests: list[Base]
    span: tuple[int, int]


def _find_decided_nests(
    construct: Base,
    cells: Collection[str],
    execution: Base,
    lines: Sequence[str],
    end: int,
) -> _Decided | None:
    """
    Find the nests that a kept value decides: those of an IF construct whose
    nests can ask the value.

    None where ``construct`` is no such construct.

    The construct has one branch, a condition of kept values and constants
    on one line, and nothing but nests in it. Its loops then run
    whatever the value is: their bounds must be safe to ask for, nothing in
    them may change the value, and nothing after the construct may ask
    where a loop variable was left.
    """
    if kind_of(construct) != "If_Construct" or is_inside(
        construct, {LOOP}, execution
    ):
        return None

    # Comments before the IF statement belong to the construct.
    opening = require_part(construct, "If_Then_Stmt")
    body = [
        item
        for item in construct.content[construct.content.index(opening) + 1 : -1]
        if kind_of(item) != "Comment"
    ]
    named = set(list_names_in(opening.items[0]))
    if (
        not named
        or not named <= set(cells)
        or not _is_plain(opening.items[0])
        or not body
        or any(kind_of(item) != LOOP for item in body)
    ):
        return None
    statements = [item for nest in body for item in walk(nest)]
    controls = [
        item.items[1]
        for item in statements
        if kind_of(item) == "Nonlabel_Do_Stmt"
    ]
    if any(
        control is None
        or control.items[1] is None
        or not all(_is_plain(limit) for limit in control.items[1][1])
        for control in controls
    ) or any(
        kind_of(item) in {"Call_Stmt", "Function_Reference"}
        or (
            kind_of(item) == "Assignment_Stmt"
            and set(list_names_in(item.items[0])) & named
        )
        for item in statements
    ):
        return None
    span = (
        read_line_span(opening)[0],
        read_line_span(construct.content[-1])[1],
    )
    after = " ".join(read_code(line).lower() for line in lines[span[1] : end])
    if any(
        _is_named(str(control.items[1][0]).lower(), after)
        for control in controls
    ):
        return None
    match = re.match(
        r"(?i)\s*if\s*\((.*)\)\s*then\s*$", read_code(lines[span[0] - 1])
    )
    if (
        match is None
        or read_line_span(opening)[0] != read_line_span(opening)[1]
    ):
        return None
    return _Decided(match.group(1).strip(), body, span)


def _move_condition_into_nests(decided: _Decided, lines: Sequence[str]) -> Edit:
    """
    Write the edit that takes the condition of an IF construct into the
    innermost loop of each nest it holds.
    """
    first, last = decided.span
    replacement: list[str] = []
    cursor = first + 1
    for nest in decided.nests:
        innermost = Loop(nest).list_chain()[-1]
        opened, closed = (
            read_line_span(innermost.statement)[1],
            read_line_span(innermost.end)[0],
        )
        deep = read_indent(lines[opened - 1]) + INDENT
        replacement += [
            *lines[cursor - 1 : opened],
            f"{deep}if ({decided.condition}) then\n",
            *lines[opened : closed - 1],
            f"{deep}end if\n",
            *lines[closed - 1 : read_line_span(nest)[1]],
        ]
        cursor = read_line_span(nest)[1] + 1
    replacement += lines[cursor - 1 : last - 1]
    return Edit(first, last, replacement)


def _keep_on_device(text: str, kept: Mapping[str, Mapping[str, _Cell]]) -> str:
    """
    Write the variables ``kept`` names as the elements that hold them, and keep
    the host from asking for them.

    Every mention becomes ``array(1)``. Three kinds of statement would have
    the host ask for the value where only the device needs it, and are
    written for the device:

    * the nest that folds the final values of a rewritten nest (written by
      the rewrite itself);
    * an assignment to the variable from scalars, which becomes a loop of one
      iteration: ``mean = mean / count``;
    * an IF construct of one branch that the variable decides and that holds
      nothing but nests: the condition goes into each nest.

    Any other statement that names the variable is host code that names an
    array, and gets its value where it stands.
    """
    lines = text.splitlines(keepends=True)
    edits: list[Edit] = []
    for scope in list_routines(parse_fortran_once(text)):
        cells = kept.get(scope.qualified)
        execution = find_part(scope.node, "Execution_Part")
        if not cells or execution is None:
            continue

        first, last = read_line_span(execution)

        # The lines keep their numbers: what follows reads the tree of the text
        # before.
        lines[first - 1 : last] = rename_in_lines(
            lines[first - 1 : last],
            {name: f"{cell.array}(1)" for name, cell in cells.items()},
        )

        margin = _find_margin(scope, lines)
        for declaration in list_type_declarations(scope.node):
            rest, mine = declaration.split(cells)
            if mine:
                edits.append(
                    Edit(
                        *read_line_span(declaration.statement),
                        [
                            *(
                                [declaration.write_line(margin, rest)]
                                if rest
                                else []
                            ),
                            *(
                                f"{margin}{dtype}, save, target :: {cell}(1)\n{margin}integer :: {cell}{_ONE}\n"
                                for cell, dtype in (
                                    cells[read_entity_name(entity)]
                                    for entity in mine
                                )
                            ),
                        ],
                    )
                )

        decided: list[tuple[int, int]] = []
        for construct in walk(execution):
            found = _find_decided_nests(
                construct,
                cells,
                execution,
                lines,
                read_line_span(scope.node)[1],
            )
            if found is not None:
                edits.append(_move_condition_into_nests(found, lines))
                decided.append(found.span)

        for statement in walk(execution, Fortran2003.Assignment_Stmt):
            if (
                kind_of(statement.items[0]) != "Name"
                or str(statement.items[0]).lower() not in cells
                or not _is_plain(statement.items[2])
                or find_parent_of_kind(statement, "If_Stmt") is not None
                or is_inside(statement, {LOOP}, execution)
            ):
                continue

            span = read_line_span(statement)
            if span[0] != span[1] or any(
                low <= span[0] <= high for low, high in decided
            ):
                continue

            cell = cells[str(statement.items[0]).lower()].array
            indent = read_indent(lines[span[0] - 1])
            edits.append(
                Edit(
                    span[0],
                    span[1],
                    [
                        f"{indent}do {cell}{_ONE} = 1, 1\n",
                        "  "
                        + lines[span[0] - 1].replace(
                            f"{cell}(1)", f"{cell}({cell}{_ONE})"
                        ),
                        f"{indent}end do\n",
                    ],
                )
            )

    return "".join(apply_edits(lines, edits))


def _find_runs(
    node: Base, in_loop: bool = False
) -> Iterator[tuple[list[Base], bool]]:
    """
    Find the nests that directly follow each other, in every statement
    sequence of a routine.

    Each run comes with whether it stands in the body of a loop. A loop
    whose body holds a nest beside other statements may run around
    nests (an iteration, a time loop) or be a nest itself, with an
    accumulation of its own in every iteration; the source says which
    by stating the order of the accumulation there.
    """
    wrappers = {"If_Construct", "Block_Construct", "Associate_Construct"}
    run: list[Base] = []
    for item in getattr(node, "content", ()):
        kind = kind_of(item)
        if kind == LOOP:
            run.append(item)
            continue
        if kind == "Comment":
            continue

        if run:
            yield run, in_loop
            run = []
        if kind in wrappers:
            yield from _find_runs(item, in_loop)

    if run:
        yield run, in_loop

    for item in getattr(node, "content", ()):
        loop = Loop.match(item)
        if loop is None:
            continue
        if loop.runs_around_nests():
            yield from _find_runs(item, True)
        else:
            # A convergence loop can hold just an IF around both colours.
            # Do not revisit the inner loops of a perfect nest.
            for part in loop.list_body():
                if kind_of(part) in wrappers:
                    yield from _find_runs(part, True)


class _Part(NamedTuple):
    """
    A nest that is rewritten: what it accumulates, and the text that takes its
    place.
    """

    nest: Base
    info: _Nest
    lowered: _Lowered


def _list_own_scalars(nest: Base, info: _Nest) -> set[str]:
    """
    List the scalars a nest gives values of its own: its loop variables and its
    temporaries.
    """
    return collect_assigned_names(
        [nest], target=None, loops=DO_CONSTRUCT
    ) | set(info.temporaries)


class _Analysed(NamedTuple):
    """The nest over one array inside the candidate, and its reductions."""

    outer: Base
    nest: Base
    info: _Nest | str | None


class _RoutineReductions:
    """
    The nests of one routine that only accumulate scalars: what they are, and
    the edits that rewrite them.
    """

    def __init__(self, routine: _Routine) -> None:
        self.routine = routine
        self.lines = routine.rewrite.lines
        self.edits = routine.rewrite.edits
        self.records: list[ReductionRecord] = []
        self.last_line = read_line_span(routine.scope.node.content[-1])[1]
        self.runs = [
            [self.analyse(candidate) for candidate in run]
            for run in routine.list_runs()
        ]

    def analyse(
        self, candidate: _Candidate, left_out: Collection[str] | None = None
    ) -> _Analysed:
        # What is said of the loops that choose an array is said of the nest
        # over each array.
        outer = candidate.nest
        nest = _find_nest_over_one_array(outer)
        if nest is not outer:
            inner = self.routine.read_candidate(nest, True)
            if inner.stated:
                candidate = inner
        info = None
        if candidate.is_plain(self.lines, nest) and (
            candidate.stated is not None or not candidate.in_loop
        ):
            info = _analyse(
                nest,
                self.routine,
                candidate.operators,
                candidate.private,
                self.lines,
                self.last_line,
                left_out,
            )
        return _Analysed(outer, nest, info)

    def list_accumulating(self) -> list[tuple[Base, _Nest]]:
        """
        List the nests that only accumulate scalars the rewrite can handle, each
        with what it accumulates.
        """
        return [
            (nest, info)
            for run in self.runs
            for _, nest, info in run
            if isinstance(info, _Nest)
        ]

    def rewrite(self, cells: Mapping[str, _Cell], numbers: Numbered) -> None:
        """
        Rewrite the nests.

        ``cells`` are the variables whose values stay on the device.
        """
        for analysed in self.runs:
            run = [item.outer for item in analysed]
            group: list[_Part] = []
            accumulated: set[str] = set()
            for outer, nest, info in analysed:
                record = self.routine.read_place(read_line_span(nest)[0])
                if isinstance(info, str):
                    self.records.append({**record, "reason": info})
                if info is None or isinstance(info, str):
                    self._emit(group)
                    group, accumulated = [], set()
                    continue

                # Nests share one trip to the host unless a later one reads what
                # an earlier one leaves (what it accumulates, the last values of
                # its loop variables and of its temporaries), or one of them
                # stands in loops of its own.
                # The device parts of a group run before its host parts.
                own = _list_own_scalars(nest, info)
                if group and (
                    (set(list_names_in(nest)) - own)
                    & accumulated - set(info.reductions)
                    or not all(
                        item in run
                        for item in (*(part.nest for part in group), nest)
                    )
                ):
                    self._emit(group)
                    group, accumulated = [], set()

                tag = _Tag.make(numbers.take())
                repeated = (
                    self._find_loops_around(outer, nest, info)
                    if nest is not outer
                    else None
                )
                staying = {
                    name: cells[name].array
                    for name in info.reductions
                    if name in cells
                }
                part = _lower_nest(
                    nest,
                    info,
                    tag,
                    self.lines,
                    listed=repeated is not None,
                    kept=staying,
                )
                self.routine.declarations += part["declarations"]
                self.routine.infinity |= part["infinity"]

                rewritten: RewrittenReduction = {
                    **record,
                    "tag": str(tag),
                    "variables": sorted(info.reductions),
                }
                if staying:
                    rewritten["kept"], rewritten["nests"] = (
                        sorted(staying),
                        part["nests"],
                    )
                self.records.append(rewritten)

                if repeated is not None:
                    # The loops around the nest are rewritten with it: the nest
                    # of each array runs before any value is asked for.
                    self._emit(group)
                    group, accumulated = [], set()
                    self._emit_listed(outer, part, tag, *repeated)
                    rewritten["listed"] = True
                    continue

                group.append(_Part(nest, info, part))
                accumulated |= set(info.reductions) | own

            self._emit(group)

    def _emit(self, group: Sequence[_Part]) -> None:
        """
        Emit one replacement for nests whose results can come back together;
        none for no nest.
        """
        if not group:
            return

        lines = self.lines
        first, last = (
            read_line_span(group[0].nest)[0],
            read_line_span(group[-1].nest)[1],
        )
        parts = [item.lowered for item in group]
        indent = parts[0]["indent"]
        replacement = [line for part in parts for line in part["setup"]]
        replacement += [line for part in parts for line in part["device"]]
        condition = " .or. ".join(part["on"] for part in parts)

        # What stays on the device is not asked for.
        if any(part["folded"] for part in parts):
            replacement.append(
                f"{indent}!$fort observe({', '.join(name for part in parts for name in part['folded'])})"
                f" if({condition})\n"
            )

        previous = first
        for nest, _info, part in group:
            # Comments between the nests stay with the nest they precede.
            between = lines[previous - 1 : read_line_span(nest)[0] - 1]
            replacement += [
                line
                for line in between
                if line.strip() and not REDUCTION_LINE.match(line)
            ]
            replacement += part["host"]
            previous = read_line_span(nest)[1] + 1

        self.edits.append(Edit(first, last, replacement))

    def _find_loops_around(
        self, outer: Base, nest: Base, info: _Nest
    ) -> tuple[list[str], list[str]] | None:
        """
        Find the DO and END DO lines of the loops that go from array to array
        around ``nest``.

        None where they cannot be repeated.
        They are written three times: to count the arrays, to run the
        nest for each, and to take each array's values on the host.
        """
        lines = self.lines
        (first, last), (inner_first, inner_last) = (
            read_line_span(outer),
            read_line_span(nest),
        )
        head = [
            read_code(line).rstrip() + "\n"
            for line in lines[first - 1 : inner_first - 1]
        ]
        tail = [
            read_code(line).rstrip() + "\n" for line in lines[inner_last:last]
        ]
        head, tail = (
            [line for line in head if line.strip()],
            [line for line in tail if line.strip()],
        )
        if (
            not head
            or len(head) != len(tail)
            or any(line.rstrip().endswith("&") for line in head)
            or not all(re.match(r"(?i)\s*do\s+\w+\s*=", line) for line in head)
            or not all(re.match(r"(?i)\s*end\s*do\s*$", line) for line in tail)
        ):
            return None

        # What the nest assigns must not decide which arrays the loops go to.
        assigned = {*info.reductions, *info.temporaries}
        if any(
            assigned & set(re.findall(r"\w+", line.lower())) for line in head
        ):
            return None
        return head, tail

    def _emit_listed(
        self,
        outer: Base,
        part: _Lowered,
        tag: _Tag,
        head: Sequence[str],
        tail: Sequence[str],
    ) -> None:
        """
        Emit the replacement of loops around a nest: every array's nests first,
        then one trip for all their values.
        """
        first, last = read_line_span(outer)
        indent = part["indent"]
        margin = read_indent(self.lines[first - 1])

        def write_loops(
            body: Sequence[str], first: Sequence[str] = ()
        ) -> list[str]:
            return [
                *head,
                *_put(indent, 0, [*first, f"{tag}list = {tag}list + 1"]),
                *body,
                *tail,
            ]

        # Counting the arrays is the host's: no nest to try.
        replacement = _put(
            margin, 0, [f"{tag}lists = 0", f"{tag}list = 0"]
        ) + write_loops(
            _put(indent, 0, [f"{tag}lists = {tag}list"]), ["!$fort host"]
        )

        for final in part["finals"]:
            replacement += _put(
                margin,
                0,
                write_allocation_lines(
                    final,
                    f"size({final}) < {FINAL} * {tag}lists",
                    f"max(1, {FINAL} * {tag}lists)",
                ),
            )

        replacement += _put(
            margin,
            0,
            dedent(f"""\
                if (allocated({tag}wides)) then
                  if (size({tag}wides) < {tag}lists) deallocate({tag}wides)
                end if
                if (.not. allocated({tag}wides)) allocate({tag}wides(max(1, {tag}lists)))
                {tag}list = 0
                {tag}base = 0
                """).splitlines(),
        )

        # The values of one array stand behind those of the arrays before it, so
        # that what the device wrote of the array of final values is one piece.
        advance = _put(
            indent, 0, [f"if ({tag}on) {tag}base = {tag}base + {tag}last"]
        )
        replacement += write_loops(
            [
                *part["setup"],
                *_put(indent, 0, [f"{tag}wides({tag}list) = {tag}wide"]),
                *part["device"],
                *advance,
            ]
        )

        replacement += _put(
            margin,
            0,
            [
                *(
                    [
                        f"!$fort observe({', '.join(part['folded'])}) if({tag}base > 0)"
                    ]
                    if part["folded"]
                    else []
                ),
                f"{tag}list = 0",
                f"{tag}base = 0",
            ],
        )

        replacement += write_loops(
            [
                *_put(
                    indent,
                    0,
                    [
                        f"{tag}wide = {tag}wides({tag}list)",
                        tag.write_on_test(),
                        f"if ({tag}on) then",
                        # Save the full count before a varying row uses
                        # the wide integer for its own extent.
                        f"  {tag}total = int({tag}wide)",
                        *("  " + item for item in part["bounds"]),
                        f"  {tag}last = min({FINAL}, {tag}total)",
                        "end if",
                    ],
                ),
                *part["host"],
                *advance,
            ]
        )

        self.edits.append(Edit(first, last, replacement))


class _Division(NamedTuple):
    """The statements of a nest's innermost loop, divided between two nests."""

    # The statements that accumulate none of the stated scalars, with the IFs
    # around them and comments.
    others: list[Base]

    # The accumulations, with the assignments of the scalars of the nest that
    # they read and the IFs around both, in the order of the source.
    accumulating: list[Base]

    # The scalars that the nest of the accumulations accumulates.
    accumulated: list[str]

    # Which nest runs first: with ``READS_FIRST``, that of the accumulations.
    order: _Order

    # Whether the rest writes array elements.
    writes_elements: bool

    def list_left_out(self) -> set[str]:
        """List the variables that only the rest assigns."""
        return collect_assigned_names(
            self.others, target=find_target_base
        ) - collect_assigned_names(self.accumulating, target=find_target_base)


def _divide_accumulations(
    nest: Base,
    operators: Mapping[str, str],
    calls: _SplitCalls,
) -> _Division | None:
    """
    Divide the statements of a nest between the accumulations of the scalars
    that ``operators`` names and the rest.

    The accumulations take the assignments of the scalars that they and the
    conditions around them read with them, which stay among the rest as well.
    Each of the two keeps the IFs around its statements.

    None where the nest:
    - is not a chain of counted loops around assignments and IFs;
    - accumulates none of the scalars, or does nothing else;
    - names one of them in another way than in its accumulation;
    - has a construct name or a label that both nests would hold;
    - has loops whose copies would not count alike (``_loops_count_alike``);
    - reads a scalar before the iteration assigns it;
    - writes or counts with a variable that another name may reach, or lies in
      a construct with names of its own (``_has_unaliased_names``);
    - reads elements that it writes where neither order of the two nests keeps
      each value (``_SplitBody.find_order``);
    - calls a function that does more than compute its result, or that may see
      what the other nest writes or a scalar the nest computes
      (``_SplitCalls.can_repeat``).
    """
    split = _read_split_body(nest, masked=True)
    if split is None:
        return None

    statements = split.statements

    # A stated scalar is accumulated where every mention of it is one of its
    # accumulations: the target, and itself once on the right.
    accumulating: dict[str, list[Base]] = {}
    for statement in statements:
        target = statement.items[0]
        name = list_names_in(target)[0]
        if name not in operators:
            continue
        if kind_of(target) != "Name" or _OPERATORS.get(
            _read_operator(statement, name) or ""
        ) != _OPERATORS.get(operators[name]):
            return None
        accumulating.setdefault(name, []).append(statement)

    mentions = Counter(list_names_in(nest))
    if not accumulating or any(
        mentions[name]
        != sum(
            1 + list_names_in(item.items[2]).count(name) for item in assigned
        )
        for name, assigned in accumulating.items()
    ):
        return None

    accumulations = [item for items in accumulating.values() for item in items]
    accumulation_ids = {id(item) for item in accumulations}
    others = split.list_kept(
        item for item in statements if id(item) not in accumulation_ids
    )
    if all(
        kind_of(item) == "Comment" for item in others
    ) or not split.can_split(nest, calls, accumulating):
        return None

    # The scalars the accumulations read come with their assignments, and so
    # do the scalars those read, conditions included.
    scalars: dict[str, list[Base]] = {}
    for statement in statements:
        target = get_assignment_target(statement)
        if (
            kind_of(target) == "Name"
            and (name := str(target).lower()) not in accumulating
        ):
            scalars.setdefault(name, []).append(statement)

    kept = list(accumulations)
    while True:
        taken = [
            part for part in split.list_kept(kept) if kind_of(part) != "Comment"
        ]
        wanted = {name for part in taken for name in _list_names_read(part)}
        added = [scalars.pop(name) for name in wanted & scalars.keys()]
        if not added:
            break
        kept += [statement for group in added for statement in group]

    order = split.find_order(taken, calls)
    other_ids = {id(item) for item in others}
    if (
        order is None
        or any(
            _has_name_or_label(item) for item in taken if id(item) in other_ids
        )
        or not split.can_copy(calls, taken, split.arrays)
        or not split.can_copy(
            calls, [*others, *split.conditions], set(accumulating)
        )
    ):
        return None

    return _Division(
        others,
        taken,
        sorted(accumulating),
        order,
        bool(split.elements),
    )


def _write_accumulations(
    chain: Sequence[Loop],
    division: _Division,
    marker: str,
    private: Collection[str],
    lines: Sequence[str],
) -> list[str]:
    """
    Write the two nests that take the place of a divided nest, in its order:
    the rest, and the accumulations after the ``!$fort reduction`` line
    ``marker``.

    The DO statement of the rest says which of the ``private`` names it
    assigns, as the directive of the one nest did.
    """

    assigned = collect_assigned_names(
        division.others, target=find_target_base
    ) | {loop.variable for loop in chain}
    own = sorted(name for name in private if name in assigned)
    rest = _Copy(division.others, write_private_marker(own) if own else "")
    accumulations = _Copy(division.accumulating, marker=marker)
    return _write_split_nests(
        chain,
        (
            [accumulations, rest]
            if division.order is _Order.READS_FIRST
            else [rest, accumulations]
        ),
        lines,
    )


def _split_accumulations(
    text: str,
    routines: Selected,
    sources: Sequence[str],
    split_sources: SplitSources,
) -> tuple[str, list[SplitNest]]:
    """
    Split each nest of the selected routines that accumulates the scalars of its
    ``!$fort reduction`` line beside other assignments in two.

    A nest such as::

        !$fort reduction(max: bnorm) private(i, j, k)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              r(i,j,k) = b(i,j,k) - a(i,j,k)
              bnorm = max(bnorm, abs(b(i,j,k)))
            end do
          end do
        end do

    is no nest that only accumulates, and no nest whose iterations each write
    their own elements either. It becomes::

        do k = 1, nz  !$fort private(i, j, k)
          do j = 1, ny
            do i = 1, nx
              r(i,j,k) = b(i,j,k) - a(i,j,k)
            end do
          end do
        end do
        !$fort reduction(max: bnorm) private(i, j, k)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              bnorm = max(bnorm, abs(b(i,j,k)))
            end do
          end do
        end do

    whose first nest is an ordinary one, and whose second the rewrite of
    ``lower_reductions`` takes.

    The nest of the accumulations goes first where it reads elements before the
    other statements write them (``_SplitBody.find_order``), as in the example
    at the top of the module. Each nest keeps the IFs around its statements.

    See ``_divide_accumulations`` for the nests split. One that the rewrite
    takes whole stays whole: ``p = abs(x(i))`` before ``s = max(s, p)``, with a
    private ``p``. So does one that writes no elements and whose accumulations
    the rewrite would not take on their own either.
    ``sources`` are the texts of the project's other sources, for what the names
    of a module stand for.
    Returns the new text and a record for each nest split.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None or "!$fort reduction" not in text.lower():
        return text, []

    lines = rewrite.lines
    records: list[SplitNest] = []
    for routine in _list_routines(
        rewrite, sources, split_sources=split_sources
    ):
        calls = split_sources.read_calls(routine)
        reductions = _RoutineReductions(routine)
        for run in routine.list_runs():
            for candidate in run:
                # A nest that the rewrite takes whole needs no split.
                if candidate.stated is None or isinstance(
                    reductions.analyse(candidate).info, _Nest
                ):
                    continue

                division = _divide_accumulations(
                    candidate.nest,
                    candidate.operators,
                    calls,
                )
                # A nest of scalars alone gains nothing on the device, so the
                # split is for the accumulations: the rewrite must take theirs.
                if division is None or not (
                    division.writes_elements
                    or isinstance(
                        reductions.analyse(
                            candidate, division.list_left_out()
                        ).info,
                        _Nest,
                    )
                ):
                    continue

                rewrite.edits.append(
                    Edit(
                        candidate.start,
                        candidate.last,
                        _write_accumulations(
                            Loop(candidate.nest).list_chain(),
                            division,
                            lines[candidate.stated.position],
                            candidate.private,
                            lines,
                        ),
                    )
                )
                records.append(
                    {
                        **routine.read_place(candidate.first),
                        "split": division.accumulated,
                    }
                )
    return rewrite.write_result(), records


def lower_reductions(
    text: str,
    routines: RoutinePatterns,
    *,
    unordered: RoutinePatterns = (),
    sources: Sequence[str] = (),
    split_sources: SplitSources | None = None,
) -> tuple[str, list[ReductionRecord]]:
    """
    Rewrite the accumulating nests of the selected routines in one source.

    ``routines`` are ``module::name`` values or globs, as in a selection;
    in those ``unordered`` names, a sum of reals needs no stated order.
    The new text reaches the residency domain through directives only.
    Returns it and one record per nest that only accumulates scalars: its
    ``routine`` and ``line``, and either ``reason``, why it stays as it is, or
    ``tag``, the prefix of the names the rewrite introduced, with
    ``variables``. ``!$fort reduction`` lines are consumed either way.

    A nest that accumulates beside other assignments is split in two first
    (see ``_split_accumulations``), with a record of its own that names what
    one of the two accumulates (``split``).
    ``sources`` are the texts of the project's other sources, which the split
    reads.
    Both passes that split nests share ``split_sources`` during preparation.
    No nest of a routine is split where the routine or its hosts use a module
    that neither ``text`` nor ``sources`` holds, directly or through the
    modules they use.
    Intrinsic modules, such as ``iso_fortran_env``, do not count.
    """
    routines = Selected.make(routines)
    if split_sources is None:
        split_sources = SplitSources([text, *sources])

    # The records of the nests that a split left name lines of the split text.
    given = GivenLines(text)
    text, split = _split_accumulations(text, routines, sources, split_sources)
    given.follow(text)
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, list(split)

    lines, edits = rewrite.lines, rewrite.edits
    records: list[ReductionRecord] = [*split]
    kept_values: dict[str, dict[str, _Cell]] = {}
    numbers = Numbered(Prefix.REDUCTION)
    for routine in _list_routines(
        rewrite, sources, unordered, split_sources=split_sources
    ):
        scope = routine.scope
        reductions = _RoutineReductions(routine)

        # A value that only nests use after the nest that accumulates it stays
        # on the device.
        cells = _find_kept_values(
            scope,
            lines,
            reductions.list_accumulating(),
            sum(len(item) for item in kept_values.values()),
        )
        if cells:
            kept_values[scope.qualified] = cells

        reductions.rewrite(cells, numbers)
        records += map(given.write_given_line, reductions.records)

    # A stated order is used or not; either way the line has done its work.
    # A marker line inside a replaced nest cannot occur: nests with directives
    # are not rewritten.
    replaced = [
        (edit.first, edit.last) for edit in edits if edit.last >= edit.first
    ]
    for index, line in enumerate(lines):
        if REDUCTION_LINE.match(line) and not any(
            first <= index + 1 <= last for first, last in replaced
        ):
            edits.append(Edit(index + 1, index + 1, ["\n"]))

    text = rewrite.write_result()
    return (
        _keep_on_device(text, kept_values) if kept_values else text
    ), records
