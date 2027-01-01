"""
Write array assignments that stand outside every nest as nests of their own.

A statement such as

    a = a + b(1:n) * w

is a nest that the source does not spell out. Entries are made from nests, so
in a selected routine such a statement is replaced by its nest, which
has one loop per dimension, the last dimension outermost:

    do fort_arr1_1 = lbound(a,1), ubound(a,1)
      a(fort_arr1_1) = a(fort_arr1_1) + b(fort_arr1_1 - (lbound(a,1)) + (1)) * w
    end do

A WHERE statement (``where (mask) a = b``) is such a nest too, which asks the
mask of each element before it assigns the element. An array assignment
inside a loop that can be a nest needs none of this: the front end already
treats its sections as further loop dimensions.

The nest assigns element by element, in order, where the statement evaluates
its whole right-hand side first. The two agree unless the statement reads
elements it also assigns, so a statement is rewritten only when

* every name in it is declared in the project's sources, in the routine, its
  hosts or a module that reaches it through USE statements, as a scalar or as
  an array of known rank, and no array is a pointer;
* the assigned array appears on the right only as exactly the same elements,
  or as a section that shares no element with the assigned one, as when the
  layers at one side of a field are copied to the ghost layers at the other
  (``a(-1:0,:,:) = a(n-1:n,:,:)``). Whether two sections share an element is
  asked of their bounds when the statement runs: the nest runs where they
  share none, and the statement as it stands where they may;
* no other value that the nest reads again can change meanwhile: an element of
  the assigned array in a subscript, as in ``k(:,k(1,1)) = 2``, or a variable
  that may share its storage (see ``repeated_reads``);
* the right-hand side combines scalars, whole arrays, array sections and array
  elements by operators and by intrinsic functions that apply element by
  element;
* it assigns numbers to numbers or LOGICAL values to LOGICAL variables, by
  operators that no interface redefines for them. The program may define an
  assignment or operator for arrays only or for their elements only, and a
  nest would then run another than the statement;
* the target is not a whole allocatable polymorphic array. Its elements
  cannot receive intrinsic assignment even when the shape stays the same;
* an allocatable array that is assigned as a whole keeps its shape: it also
  appears on the right as a whole, or the right-hand side is a scalar, or the
  source declares it with its bounds and the preparation made it allocatable
  (see ``storage.keep_automatic_arrays``). Otherwise the assignment gives the
  array the shape of the right-hand side, allocating it anew where it has
  another or none: the nest runs where the array is allocated with that
  shape already, and the statement as it stands where it is not.

Anything else stays as it is, with the reason in the record. So does an array
assignment in a WHERE construct or in a FORALL, where Fortran allows no loop.
An assignment has no record where ``find_assigned_array`` finds no array in
its target.
"""

from __future__ import annotations

import re
from collections.abc import (
    Collection,
    Container,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from itertools import chain, takewhile
from typing import NamedTuple, NotRequired

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_arguments
from compiler.frontend.syntax import (
    collect_other_names,
    find_statement_of,
    get_assignment_target,
    get_assignment_value,
    get_condition,
    get_conditional_statement,
    get_literal_kind,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_children,
    parse_alone,
    read_base_name,
    walk_ancestors,
    walk_nodes,
    walk_parent_pairs,
)
from compiler.frontend.uses import read_use_statement
from compiler.ir.intrinsics import MODEL_INQUIRIES
from compiler.ir.kinds import DEFAULT_KIND
from compiler.scopes.numerical import LOGICAL_TYPES, NUMERIC_TYPES
from compiler.source_analysis.array_assignments import (
    find_assigned_array,
    get_target,
    list_assignments,
    list_outside_nests,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import assigns_plain_values
from compiler.source_analysis.change_summaries import (
    ChangeSummaries,
    summarize_changes,
)
from compiler.source_analysis.editing import (
    CHARACTER_LITERAL,
    INDENT,
    Edit,
    Numbered,
    Prefix,
    read_indent,
    rename_in_lines,
    shares_lines,
    wrap_statement,
)
from compiler.source_analysis.named_constants import IntegerConstants
from compiler.source_analysis.names import (
    ELEMENTAL,
    ELEMENTWISE_OPERATIONS,
    Modules,
    Names,
    Unchanged,
    list_subscripts,
)
from compiler.source_analysis.repeated_reads import check_repeated_reads
from compiler.source_analysis.routines import (
    LOOP,
    Kept,
    Place,
    Rewrite,
    RoutinePatterns,
    collapse_blanks,
    list_names_in,
    list_referenced_names,
    normalize,
    read_line_span,
)
from compiler.source_analysis.syntax_queries import (
    MANY_ASSIGNING,
    VARYING,
    collect_assigned_scalars,
    collect_inquired_arguments,
    is_whole_axis,
)
from compiler.source_analysis.value_types import Category, ValueTypes

from .component_names import NamedComponents, name_components
from .extents import Extents
from .forms import Form, parse_expression, parse_strict_form
from .specialize import Decider

# The type of a number or a LOGICAL, and the kind that it names.
_SCALAR_TYPE = re.compile(
    r"(integer|real|logical)(?:(?:\*|\((?:kind=)?)(.+?)\)?)?"
)


class _Section(NamedTuple):
    """
    One dimension that an array reference runs over, as Fortran texts.

    ``b(2:n, j)`` runs over one, from ``2`` to ``n``.
    A whole array ``a`` runs over each of its dimensions, the first from
    ``lbound(a,1)`` to ``ubound(a,1)``.
    """

    # The first and the last element.
    first: str
    last: str

    # None where the reference names no step.
    step: str | None

    # The size of the dimension, such as ``size(a,1)``, where the reference
    # runs over the whole of it.
    # None where it names a bound.
    whole: str | None = None

    @property
    def extent(self) -> str:
        """
        Write the number of elements that the reference runs over in the
        dimension, from the array's bounds.

        For ``1:n`` that is ``max(0, (n) - (1) + 1)``.
        """
        if self.whole is not None:
            return self.whole

        if self.step is None:
            return f"max(0, ({self.last}) - ({self.first}) + 1)"

        return f"max(0, (({self.last}) - ({self.first}) + ({self.step})) / ({self.step}))"


class LoopNest(NamedTuple):
    """The nest of an array assignment."""

    # The lines of the nest, each with its indentation and its end of line.
    lines: list[str]

    # The INTEGER variables that the lines use and the routine has to declare:
    # the loop variables, and the flag of a nest that runs under a condition.
    variables: list[str]

    # The arrays that the statement names, in lower case and sorted.
    arrays: list[str]


class LoweredArrayStatement(Place):
    """An array assignment written as a nest."""

    lowered: bool

    # The prefix of the nest's loop variables, such as ``fort_arr1_``.
    tag: str

    # The arrays that the statement names, in lower case and sorted.
    arrays: list[str]

    # The statement with single blanks, as the audit of host statements writes
    # it.
    text: str


# What ``lower_array_statements`` records for one array assignment: why it
# stays, or what it became.
ArrayStatementRecord = Kept | LoweredArrayStatement


def _collect_operands(
    node: Base | str,
    names: Names,
    found: list[Base],
    scalar_arrays: set[str] | None = None,
    spread: bool = False,
    reductions: Collection[str] = (),
) -> None:
    """
    Collect the array-valued references of an expression into ``found``.

    Such a reference is a whole array or a section of one: in
    ``a(2:n, j) + b(k) * w`` it is ``a(2:n, j)``.
    An element such as ``b(k)`` is a scalar; the lower-case name of its array
    goes into ``scalar_arrays`` where that is given.
    With ``spread``, a SPREAD of a reference is an operand of its own.

    Raises ``Unchanged`` when the expression has other parts than scalars and
    array-valued references that operators and elemental intrinsic functions
    combine.
    """
    kind = kind_of(node)
    if (
        isinstance(node, str)
        or kind.endswith("_Literal_Constant")
        or kind.startswith("Signed_")
    ):
        return

    if kind == "Name":
        if str(node).lower() not in reductions and names.read_rank(str(node)):
            found.append(node)
    elif kind == "Part_Ref":
        if names.is_call(node) and not _is_section(node):
            raise Unchanged("it may call a function: " + collapse_blanks(node))

        base = str(node.items[0])
        if not names.read_rank(base):
            raise Unchanged(f"{base} is not an array")

        if any(
            kind_of(item) == "Subscript_Triplet"
            for item in list_subscripts(node)
        ):
            found.append(node)
        elif scalar_arrays is not None:
            scalar_arrays.add(base.lower())

        for item in list_subscripts(node):
            if kind_of(item) != "Subscript_Triplet":
                _require_scalar(item, names, reductions)
    elif kind == "Intrinsic_Function_Reference":
        function = str(node.items[0]).lower()
        if spread and function == "spread":
            found.append(node)
            return

        if function not in ELEMENTAL:
            raise Unchanged(
                f"the intrinsic {function} is not applied element by element"
            )

        for item in (
            getattr(node.items[1], "items", ())
            if node.items[1] is not None
            else ()
        ):
            if kind_of(item) == "Actual_Arg_Spec":
                raise Unchanged(
                    f"the intrinsic {function} is called with a keyword"
                )

            _collect_operands(
                item, names, found, scalar_arrays, spread, reductions
            )
    elif kind in ELEMENTWISE_OPERATIONS:
        for item in node.items:
            if item is not None:
                _collect_operands(
                    item, names, found, scalar_arrays, spread, reductions
                )
    else:
        raise Unchanged(
            "a part of the statement is neither a scalar nor an array of this file: "
            + collapse_blanks(node)
        )


def _require_scalar(
    node: Base, names: Names, reductions: Collection[str]
) -> None:
    """
    Check that a subscript names no whole array or section, as ``a(list, 1)``
    does with the array ``list``.
    """
    found: list[Base] = []
    _collect_operands(node, names, found, reductions=reductions)
    if found:
        raise Unchanged(
            "an array is used as a subscript: " + collapse_blanks(node)
        )


def _list_sections(reference: Base, names: Names) -> list[_Section]:
    """
    List the dimensions that an array-valued reference runs over.

    For ``a(2:n, j, :)`` those are the first dimension, from ``2`` to ``n``,
    and the third, from ``lbound(a,3)`` to ``ubound(a,3)``.
    A whole array runs over each of its dimensions.

    Raises ``Unchanged`` when the reference has not a subscript for each
    dimension of its array.
    """
    if kind_of(reference) == "Name":
        name = str(reference)
        return [
            _Section(
                f"lbound({name},{axis})",
                f"ubound({name},{axis})",
                None,
                f"size({name},{axis})",
            )
            for axis in range(1, names.read_rank(name) + 1)
        ]

    name = str(reference.items[0])
    subscripts = list_subscripts(reference)
    if len(subscripts) != names.read_rank(name):
        raise Unchanged(f"{name} is not given a subscript for each dimension")

    return _read_triplets(name, subscripts)


def _read_triplets(name: str, subscripts: Iterable[Base]) -> list[_Section]:
    """Read the dimensions that the subscripts of an array run over."""
    result: list[_Section] = []
    for axis, item in enumerate(subscripts, 1):
        if kind_of(item) == "Subscript_Triplet":
            first, last, step = item.items
            result.append(
                _Section(
                    f"lbound({name},{axis})" if first is None else str(first),
                    f"ubound({name},{axis})" if last is None else str(last),
                    None if step is None else str(step),
                    f"size({name},{axis})" if is_whole_axis(item) else None,
                )
            )
    return result


def _write_element(reference: Base, positions: Iterable[str]) -> str:
    """
    Write the element of an array-valued reference at the given positions.

    ``positions`` has one text for each dimension that the reference runs
    over: for ``a(2:n, j)`` and the position ``i``, the element is ``a(i, j)``.
    """
    if kind_of(reference) == "Name":
        return f"{reference}({', '.join(positions)})"

    positions = iter(positions)
    return (
        f"{reference.items[0]}("
        + ", ".join(
            next(positions)
            if kind_of(item) == "Subscript_Triplet"
            else str(item)
            for item in list_subscripts(reference)
        )
        + ")"
    )


def _write_position(variable: str, target: _Section, source: _Section) -> str:
    """
    Write where a section stands when the assigned section stands at
    ``variable``.

    ``target`` is a dimension of the assigned section and ``source`` the same
    dimension of a section that is read.
    With the loop variable ``i``, ``a(2:n) = b(1:n-1)`` reads ``b`` at
    ``i - (2) + (1)``.
    Where the steps differ, as in ``a(n:1:-1) = b(1:2*n:2)``, it reads ``b`` at
    ``(1) + ((i - (n)) / (- 1)) * (2)``.
    """
    if normalize(target.step or "1") == normalize(source.step or "1"):
        if normalize(target.first) == normalize(source.first):
            return variable

        return f"{variable} - ({target.first}) + ({source.first})"

    steps = f"(({variable} - ({target.first})) / ({target.step or 1}))"
    return f"({source.first}) + {steps} * ({source.step or 1})"


def write_nest(
    statement: Base,
    names: Names,
    number: int,
    indent: str,
    prefix: str = Prefix.ARRAY_NEST,
    shaped: Collection[str] = (),
    otherwise: Sequence[str] | None = None,
    reductions: Collection[str] = (),
    components: Mapping[str, str] | None = None,
    at: Base | None = None,
) -> LoopNest | None:
    """
    Write the nest of one array assignment or WHERE statement.

    For ``c(1:n, 1:m) = d(1:n, 1:m) * w``, with the number 1:

        do fort_arr1_2 = 1, m
          do fort_arr1_1 = 1, n
            c(fort_arr1_1, fort_arr1_2) = d(fort_arr1_1, fort_arr1_2) * w
          end do
        end do

    The loop variables are ``<prefix><number>_<dimension>``, and every line
    starts with ``indent``.
    A section with other bounds is read at the matching element:
    ``c(2:n, j) = d(1:n-1, j) * w`` reads ``d(fort_arr1_1 - (2) + (1), j)``.

    A WHERE statement assigns where its mask holds, so the nest asks the mask
    of each element: ``if (<mask of the element>) <assignment>``.
    The statement evaluates the mask before it assigns any element, so the mask
    may read of the assigned array only the element that is assigned.

    ``reductions`` names the scalars that replace reductions in the value.
    Their declarations will be added only once the statement has its loops.
    ``components`` gives the text of each name that replaces a component (see
    ``name_components``), and the lines get it back.
    With either, ``at`` is the statement as the source has it.

    ``shaped`` are the allocatable arrays whose shape no assignment changes.
    Any other allocatable array that is assigned as a whole may get the shape
    of the right-hand side anew.
    Given ``otherwise``, the lines of the statement as it stands, the nest
    runs where the array has that shape already and the statement where it
    does not (see ``_write_shape_branches``).
    In the same way, and not under a mask, a nest that reads another section
    of the assigned array runs where the two sections share no element (see
    ``_write_apart_condition``).

    Returns None when ``find_assigned_array`` finds no array that the
    statement assigns.
    Raises ``Unchanged``, with the reason, for an array assignment that a nest
    would not repeat exactly.
    Without ``otherwise`` that includes the two cases above.
    """
    components = components or {}
    at = statement if at is None else at
    mask = None
    if kind_of(statement) == "Where_Stmt":
        mask, statement = statement.items

    target, _, value = statement.items
    name = find_assigned_array(target, names)
    if name is None:
        return None

    allocatable = kind_of(target) == "Name" and names.is_allocatable(name)
    declared = names.find(name) if allocatable else None
    if declared is not None and normalize(declared.dtype).startswith("class("):
        raise Unchanged(
            f"{name} is polymorphic and only the whole array is allocatable"
        )

    _collect_operands(target, names, [])
    operands: list[Base] = []
    scalar_arrays: set[str] = set()
    _collect_operands(
        value, names, operands, scalar_arrays, reductions=reductions
    )
    masking: list[Base] = []
    if mask is not None:
        _collect_operands(mask, names, masking, scalar_arrays)

    # An element of the target, read anywhere in the value or the mask, a
    # subscript included, would be read after the nest has changed it.
    if name in scalar_arrays or any(
        str(reference.items[0]).lower() == name
        and not any(
            kind_of(item) == "Subscript_Triplet"
            for item in list_subscripts(reference)
        )
        for part in (value, mask)
        if part is not None
        for reference in walk(part, Fortran2003.Part_Ref)
    ):
        raise Unchanged(
            f"it reads scalar elements of {name} while assigning to it"
        )

    apart: list[str] = []
    for operand in (*operands, *masking):
        own = str(
            operand if kind_of(operand) == "Name" else operand.items[0]
        ).lower()
        if own == name and normalize(operand) != normalize(target):
            # Elements that the nest has assigned already would be read where
            # the two overlap.
            condition = (
                _write_apart_condition(target, operand, names)
                if otherwise is not None and mask is None
                else None
            )
            if condition is None:
                raise Unchanged(
                    f"it reads other elements of {name} than it assigns"
                )

            apart.append(condition)

    # An assignment under a mask keeps the shape of what it assigns.
    reshaping = (
        mask is None
        and allocatable
        and name not in shaped
        and bool(operands)
        and not any(normalize(item) == name for item in operands)
    )
    if reshaping and otherwise is None:
        raise Unchanged(f"it may give {name} a new shape")

    # The assignment of one element, under the mask of that element.
    ranges = _list_sections(target, names)
    variables = [
        f"{prefix}{number}_{axis}" for axis in range(1, len(ranges) + 1)
    ]
    text = _substitute_elements(
        collapse_blanks(value), operands, names, variables, ranges
    )
    assigned = f"{_write_element(target, variables)} = {text}"
    if mask is not None:
        assigned = f"if ({_substitute_elements(collapse_blanks(mask), masking, names, variables, ranges)}) {assigned}"

    # One loop for each dimension, the last dimension outermost.
    # A nest that runs under a condition stands a level deeper.
    inner = indent + INDENT if reshaping or apart else indent
    opening, *repeated = [
        wrap_statement(
            f"do {variable} = {section.first}, {section.last}"
            + (f", {section.step}" if section.step else ""),
            inner + INDENT * depth,
        )
        for depth, (variable, section) in enumerate(
            reversed(list(zip(variables, ranges, strict=True)))
        )
    ]
    repeated.append(wrap_statement(assigned, inner + INDENT * len(ranges)))
    repeated += [
        [inner + INDENT * depth + "end do\n"]
        for depth in reversed(range(1, len(ranges)))
    ]
    body = rename_in_lines(chain.from_iterable(repeated), components)
    check_repeated_reads(body, at, names, {*variables, *reductions})
    lines = [*rename_in_lines(opening, components), *body, inner + "end do\n"]

    # See the module's docstring for defined assignments and operators.
    assignment = (
        get_conditional_statement(at) if kind_of(at) == "Where_Stmt" else at
    )
    if not assigns_plain_values(assignment, Scopes(names.scope, names)):
        raise Unchanged(
            "only numbers assigned to numbers and LOGICAL values to LOGICAL variables become loops"
        )

    if reshaping and otherwise is not None:
        flag = f"{prefix}{number}_fit"
        extents = [
            section.extent for section in _list_sections(operands[0], names)
        ]
        lines = _write_shape_branches(
            str(target), extents, flag, indent, lines, otherwise
        )
        variables.append(flag)

    # The nest where the sections are apart, and the statement where they may
    # share an element.
    # For ``a(1:2, j:n) = a(n-1:n, j:n) * w``:
    #
    #     fort_arr1_apart = 0
    #     if (((2) < (n - 1) .or. (n) < (1))) fort_arr1_apart = 1
    #     if (fort_arr1_apart == 1) then
    #       do fort_arr1_2 = j, n
    #         ...
    #       end do
    #     else
    #       a(1:2, j:n) = a(n-1:n, j:n) * w
    #     end if
    if apart and otherwise is not None:
        flag = f"{prefix}{number}_apart"
        lines = [
            f"{indent}{flag} = 0\n",
            *wrap_statement(f"if ({' .and. '.join(apart)}) {flag} = 1", indent),
            *wrap_statement(f"if ({flag} == 1) then", indent),
            *lines,
            f"{indent}else\n",
            *otherwise,
            f"{indent}end if\n",
        ]
        variables.append(flag)

    arrays = sorted(
        {
            name,
            *(
                str(item if kind_of(item) == "Name" else item.items[0]).lower()
                for item in (*operands, *masking)
            ),
        }
    )
    return LoopNest(lines, variables, arrays)


def guard_loops(
    loops: list[str], condition: Base | None, indent: str
) -> list[str]:
    """
    Put loops that replace the assignment or WHERE of a one-line IF under its
    condition.

    ``if (w > 0) a(:, 1) = 0`` becomes ``if (w > 0) then``, the loops and
    ``end if``. The loops are indented a level deeper than ``indent`` already.
    Without a condition they stay as they are.
    """
    if condition is None:
        return loops

    return [
        *wrap_statement(f"if ({condition}) then", indent),
        *loops,
        indent + "end if\n",
    ]


def _write_apart_condition(
    target: Base, source: Base, names: Names
) -> str | None:
    """
    Write the condition under which two sections of one array share no element.

    They share none where, in one dimension, one runs over elements before
    those of the other, or the two stand at different places:

    - ``a(1:2, j:n)`` and ``a(n-1:n, j:n)``:
      ``((2) < (n - 1) .or. (n) < (1))``
    - ``a(:, 1)`` and ``a(:, n)``: ``(1 /= n)``

    The sections run over every element between their bounds.
    A dimension where one of them has a step, and one that only one of them
    runs over, give no condition.
    Returns None where no dimension gives one.
    """
    if kind_of(target) != "Part_Ref" or kind_of(source) != "Part_Ref":
        return None

    name = str(target.items[0])
    conditions: list[str] = []
    for axis, (mine, theirs) in enumerate(
        zip(list_subscripts(target), list_subscripts(source), strict=False), 1
    ):
        if normalize(mine) == normalize(theirs):
            continue

        if (
            kind_of(mine) == "Subscript_Triplet"
            and kind_of(theirs) == "Subscript_Triplet"
        ):
            if mine.items[2] is not None or theirs.items[2] is not None:
                continue

            (first, last), (other_first, other_last) = (
                (
                    f"lbound({name},{axis})"
                    if item.items[0] is None
                    else f"({item.items[0]})",
                    f"ubound({name},{axis})"
                    if item.items[1] is None
                    else f"({item.items[1]})",
                )
                for item in (mine, theirs)
            )
            conditions.append(
                f"{last} < {other_first} .or. {other_last} < {first}"
            )
        elif all(
            kind_of(item) == "Int_Literal_Constant"
            or (kind_of(item) == "Name" and not names.is_array(str(item)))
            for item in (mine, theirs)
        ):
            conditions.append(f"{mine} /= {theirs}")
    return "(" + " .or. ".join(conditions) + ")" if conditions else None


class _Allocated(Decider):
    """Decides conditions for the case that an array is allocated."""

    def __init__(self, name: str) -> None:
        self.name = name

    def decide_atom(self, node: Base) -> bool | None:
        asked = (
            kind_of(node) == "Intrinsic_Function_Reference"
            and str(node.items[0]).lower() == "allocated"
            and [str(item).lower() for item in list_children(node.items[1])]
            == [self.name]
        )
        return True if asked else None


def _allocates(node: Base, name: str, top: Base) -> bool:
    """
    Check whether a statement runs only where ``name`` is not allocated.

    It does where a condition around it does not hold for an allocated array,
    as in ``if (.not. allocated(a)) a = b``.
    The condition is that of the IF statement which ``node`` is, or of the
    branch of an IF construct below ``top`` that it stands in.

    There an assignment to the whole array allocates it every time, and a
    nest that runs only where it is allocated would never run.
    """
    decider = _Allocated(name)
    if kind_of(node) == "If_Stmt" and decider.decide(node.items[0]) is False:
        return True

    for child, construct in walk_parent_pairs(node):
        if construct is top:
            break

        if kind_of(construct) != "If_Construct":
            continue

        # The header of the branch that holds ``child``: the last one before
        # it.
        place = next(
            index
            for index, item in enumerate(construct.content)
            if item is child
        )
        header = next(
            (
                item
                for item in reversed(construct.content[:place])
                if kind_of(item)
                in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}
            ),
            None,
        )
        if (
            header is not None
            and kind_of(header) != "Else_Stmt"
            and decider.decide(header.items[0]) is False
        ):
            return True
    return False


def _indent_deeper(lines: Sequence[str]) -> list[str]:
    """
    Indent the lines of a statement one level deeper.

    They stay as they are where one holds a quote: a character constant may
    go on in the next line.
    """
    return (
        list(lines)
        if any("'" in line or '"' in line for line in lines)
        else [INDENT + line for line in lines]
    )


def _write_shape_branches(
    name: str,
    extents: Sequence[str],
    flag: str,
    indent: str,
    nest: Sequence[str],
    otherwise: Sequence[str],
) -> list[str]:
    """
    Write a nest that runs only where an allocatable array has its shape.

    ``nest`` is that of an assignment to the whole of the array ``name``, and
    ``extents`` are those that the right-hand side gives it.
    Where the array has another shape or none, the statement ``otherwise``
    runs, which allocates the array anew.
    For ``total = other * w``:

        fort_arr1_fit = 0
        if (allocated(total)) then
          if (size(total,1) == size(other,1) .and. ...) fort_arr1_fit = 1
        end if
        if (fort_arr1_fit == 1) then
          do fort_arr1_2 = lbound(total,2), ubound(total,2)
            ...
          end do
        else
          total = other * w
        end if

    The extents are asked of the array only where it is allocated, and of
    the right-hand side through the bounds of its arrays, so that the
    question reads no value of either.
    """
    fits = " .and. ".join(
        f"size({name},{axis}) == {extent}"
        for axis, extent in enumerate(extents, 1)
    )
    return [
        f"{indent}{flag} = 0\n",
        *wrap_statement(f"if (allocated({name})) then", indent),
        *wrap_statement(f"if ({fits}) {flag} = 1", indent + INDENT),
        f"{indent}end if\n",
        *wrap_statement(f"if ({flag} == 1) then", indent),
        *nest,
        f"{indent}else\n",
        *otherwise,
        f"{indent}end if\n",
    ]


def _substitute_elements(
    text: str,
    operands: Sequence[Base],
    names: Names,
    variables: Sequence[str],
    ranges: Sequence[_Section],
) -> str:
    """
    Write an array expression as its value at one position of the nest.

    Each of the array-valued ``operands`` in ``text`` is replaced by its
    element at the nest's position, where the assigned section runs over
    ``ranges`` with the loop ``variables``.
    Under ``c(2:n, j) = ...`` with the variable ``i``, the expression
    ``d(1 : n - 1, j) * w`` becomes ``d(i - (2) + (1), j) * w``.

    An operand may be a SPREAD of a reference along a constant dimension:
    its element is the reference's at the position without that dimension.

    Raises ``Unchanged`` when an operand has not the dimensions of the assigned
    section, or its text is not found in ``text``.
    """
    replaced: dict[str, str] = {}
    for operand in operands:
        source, dimension = (
            _read_spread(operand, names)
            if kind_of(operand) == "Intrinsic_Function_Reference"
            else (operand, 0)
        )

        # The dimensions of the nest that the operand runs over: all but the
        # one a SPREAD repeats it along.
        mine = [
            (variable, section)
            for axis, (variable, section) in enumerate(
                zip(variables, ranges, strict=True), 1
            )
            if axis != dimension
        ]
        own = _list_sections(source, names)
        if len(own) != len(mine) or len(mine) != len(ranges) - bool(dimension):
            raise Unchanged(
                "its arrays do not have the same number of dimensions: "
                + collapse_blanks(operand)
            )

        replaced[collapse_blanks(operand)] = _write_element(
            source,
            [
                _write_position(variable, section, other)
                for (variable, section), other in zip(mine, own, strict=True)
            ],
        )

    found = _find_in_code(text, replaced)
    if {match.group() for match in found} != set(replaced):
        raise Unchanged("the statement could not be taken apart")

    # From the last one on, so that the places of the others stay.
    for match in reversed(found):
        text = (
            text[: match.start()]
            + replaced[match.group()]
            + text[match.end() :]
        )
    return text


def _find_in_code(text: str, keys: Collection[str]) -> list[re.Match[str]]:
    """
    Find the references ``keys`` in ``text``, in its order.

    Both are written by ``collapse_blanks``, with single blanks around ``%``.
    No match begins inside a character constant, a number such as ``1.D0`` or
    a longer name, or is a component.
    A key that is a name matches only with no parenthesis after it: ``b`` is
    found once in ``b + bb + b(1) + f('b')``.
    """
    if not keys:
        return []

    # Longer references first: a section holds its array's name.
    pattern = "|".join(
        r"(?<![\w%.])(?<!% )"
        + re.escape(key)
        + (r"(?!\w)(?!\s*\()" if re.fullmatch(r"\w+", key) else "")
        for key in sorted(keys, key=len, reverse=True)
    )

    # A match of a whole constant leaves nothing in it to be found.
    return [
        match
        for match in re.finditer(
            rf"{CHARACTER_LITERAL.pattern}|(?P<key>{pattern})", text
        )
        if match["key"] is not None
    ]


def _read_spread(call: Base, names: Names) -> tuple[Base, int]:
    """
    Read the reference that a SPREAD repeats and the dimension it repeats it
    along.

    For ``spread(dx(1:nx), 2, ny)`` those are ``dx(1:nx)`` and 2.
    Raises ``Unchanged`` unless the dimension is an integer literal and what
    is repeated is a whole array or a reference of one.
    """
    arguments = _read_arguments(call, ("source", "dim", "ncopies"))
    source, dimension = arguments.get("source"), arguments.get("dim")
    if (
        source is None
        or dimension is None
        or kind_of(dimension) != "Int_Literal_Constant"
        or kind_of(source) not in {"Name", "Part_Ref"}
        or not names.read_rank(
            str(source if kind_of(source) == "Name" else source.items[0])
        )
    ):
        raise Unchanged(
            "a SPREAD repeats no array along a constant dimension: "
            + collapse_blanks(call)
        )

    return source, int(str(dimension))


def _read_arguments(call: Base, keywords: Sequence[str]) -> dict[str, Base]:
    """
    Read the arguments of an intrinsic reference by their keywords.

    ``keywords`` are those of the intrinsic in the order of its arguments,
    which gives a positional argument its keyword.
    For ``sum(a, mask=a > 0)`` and the keywords ``array``, ``dim`` and
    ``mask``, the result has ``array`` and ``mask``.

    Raises ``Unchanged`` for arguments that the intrinsic does not take: a
    keyword that is not among ``keywords``, an argument given twice, or a
    positional argument that has no place.
    """
    found = pair_arguments(keywords, list_actual_arguments(call)).find_matched()
    if found is None:
        raise Unchanged(
            "an intrinsic has arguments it does not take: "
            + collapse_blanks(call)
        )
    return found


def _find_host_loops(
    execution: Base, scopes: Scopes, summaries: ChangeSummaries
) -> frozenset[int]:
    """
    Find the loops that can form no nest, since a CALL in them runs host code.

    The result has their ids.
    A loop whose calls may all reach a **Helper** is none of them: an entry
    can hold it with the helper.
    Neither is one that can leave the call out, as in
    ``if (n < 1) call fail()``: the entry then runs where the test does not
    hold (see ``DecidedBranches``).
    """
    found: set[int] = set()
    for call in walk(execution, Fortran2003.Call_Stmt):
        if not summaries.runs_host_code(call, scopes):
            continue

        # The conditions that decide each branch around the call.
        branches: list[list[Base]] = []
        for child, above in walk_parent_pairs(call):
            if kind_of(above) == "If_Stmt":
                branches.append([get_condition(above)])
            elif kind_of(above) == "If_Construct":
                branches.append(_list_branch_conditions(above, child))
            elif kind_of(above) == LOOP and not any(
                _leaves_alone(above, conditions, scopes.names)
                for conditions in branches
            ):
                found.add(id(above))
    return frozenset(found)


def _list_branch_conditions(construct: Base, child: Base) -> list[Base]:
    """
    List the conditions that decide the branch of an IF construct with
    ``child``.

    An ELSE has those of all branches before it, and any other its own.
    """
    conditions: list[Base] = []
    for item in construct.content:
        if item is child:
            break
        if kind_of(item) in {"If_Then_Stmt", "Else_If_Stmt"}:
            conditions.append(get_condition(item))
        elif kind_of(item) == "Else_Stmt":
            return conditions
    return conditions[-1:]


def _leaves_alone(loop: Base, conditions: Iterable[Base], names: Names) -> bool:
    """
    Check whether conditions name nothing but scalars that a loop neither
    changes nor hands to a CALL (see ``DecidedBranches.is_fixed``).
    """
    changed = collect_assigned_scalars([loop], passed=True)
    return all(
        not any(kind_of(item) in VARYING for item in walk(condition))
        and all(
            name not in changed
            and (found := names.find(name)) is not None
            and found.bounds is None
            for name in list_names_in(condition)
        )
        for condition in conditions
    )


def _list_masked_in_nests(
    execution: Base, host_loops: Container[int]
) -> Iterator[Base]:
    """List the one-line WHERE and FORALL statements that stand in nests."""
    outside = {
        id(inner)
        for node in list_outside_nests(list_children(execution), host_loops)
        for inner in walk(node)
    }
    for statement in walk(
        execution, (Fortran2003.Where_Stmt, Fortran2003.Forall_Stmt)
    ):
        if id(statement) not in outside:
            yield statement


def _explain_missing_loops(statement: Base, top: Base) -> str | None:
    """
    Explain why no loop can replace a statement in a WHERE or FORALL below
    ``top``.

    Returns None for any other statement.
    """
    for above in takewhile(
        lambda above: above is not top, walk_ancestors(statement)
    ):
        kind = kind_of(above)
        if kind in MANY_ASSIGNING:
            name, _, form = kind.partition("_")
            holder = "statement" if form == "Stmt" else "construct"
            return (
                f"it stands in a {name.upper()} {holder}, which allows no loop"
            )
    return None


def lower_array_statements(
    text: str,
    routines: RoutinePatterns,
    sources: Sequence[str] = (),
    shaped: Collection[tuple[str, str]] = (),
    summaries: ChangeSummaries | None = None,
) -> tuple[str, list[ArrayStatementRecord]]:
    """
    Write the array assignments outside nests of one source as nests.

    Only the selected routines are rewritten: ``routines`` are
    ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources: a name that
    reaches the routine through USE statements is looked up in the module that
    declares it.
    ``shaped`` are the ``(routine, array)`` pairs of the allocatable arrays
    that the source declares with their bounds: a statement that assigns one
    as a whole assigns values of its shape.
    ``summaries`` are the change summaries of all the sources, if they are
    available.

    Returns the new text and one record per array assignment found: its
    ``routine`` and ``line``, and the ``reason`` it stays, or ``lowered``
    with ``tag``, the prefix of the nest's loop variables, the ``arrays`` it
    names and its ``text`` as the audit of host statements writes it.
    An array that is working storage of the routine itself (one that it declares
    for itself without ALLOCATABLE, SAVE or TARGET) is not looked at.
    An assignment in a WHERE or FORALL that ``lower_section_operations`` records
    gets no second record. A one-line WHERE or FORALL in a nest stays with a
    ``reason``.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    if summaries is None:
        summaries = summarize_changes([text, *sources])

    lines, edits = rewrite.lines, rewrite.edits
    records: list[ArrayStatementRecord] = []
    numbers = Numbered(Prefix.ARRAY_NEST)
    modules = Modules.read(text, sources)
    for scope, execution in rewrite.list_routines():
        names = Names(scope, modules)
        own = {array for routine, array in shaped if routine == scope.qualified}
        added: list[str] = []
        host_loops = _find_host_loops(
            execution, Scopes(scope, names), summaries
        )
        for node, condition, statement in list_assignments(
            execution.content, host_loops
        ):
            first, last = read_line_span(node)
            record: Place = {"routine": scope.qualified, "line": first}
            indent = read_indent(lines[first - 1])

            # Where the statement may give the array a new shape, it runs as it
            # stands, a level deeper; where it can only allocate the array, it
            # stays as it is.
            inner = indent + (INDENT if condition is not None else "")
            otherwise = (
                wrap_statement(collapse_blanks(statement), inner + INDENT)
                if condition is not None
                else _indent_deeper(lines[first - 1 : last])
            )
            target = get_target(statement)

            kept = _explain_missing_loops(statement, execution)
            if kept is not None:
                assigned = find_assigned_array(target, names)
                nested = _is_in_loop(node, execution)
                if assigned is not None and not _is_section_operation(
                    node, names, nested
                ):
                    records.append({**record, "reason": kept})
                continue

            if kind_of(target) == "Name" and _allocates(
                node, str(target).lower(), execution
            ):
                otherwise = None

            try:
                # A statement with a label, or with another on its line, cannot
                # give its lines to a nest.
                # It is recorded only where it would have become one.
                if getattr(
                    node.item, "label", None
                ) is not None or shares_lines(lines[first - 1 : last]):
                    if (
                        write_nest(statement, names, 0, indent, shaped=own)
                        is None
                    ):
                        continue

                    raise Unchanged(
                        "it is labelled or shares its line with another statement"
                    )

                made = write_nest(
                    statement,
                    names,
                    numbers.next,
                    inner,
                    shaped=own,
                    otherwise=otherwise,
                )
            except Unchanged as reason:
                records.append({**record, "reason": str(reason)})
                continue

            if made is None:
                continue

            edits.append(
                Edit(first, last, guard_loops(made.lines, condition, indent))
            )
            added.extend(made.variables)
            records.append(
                {
                    **record,
                    "lowered": True,
                    "tag": f"{numbers.take_name()}_",
                    "arrays": made.arrays,
                    "text": collapse_blanks(node),
                }
            )

        records.extend(
            {
                "routine": scope.qualified,
                "line": read_line_span(find_statement_of(statement))[0],
                "reason": "no loops replace a one-line WHERE or FORALL in a nest",
            }
            for statement in _list_masked_in_nests(execution, host_loops)
            if find_assigned_array(get_target(statement), names) is not None
        )
        rewrite.declare(
            scope.node,
            [f"integer :: {', '.join(added)}"] if added else [],
            wrap=True,
        )
    return rewrite.write_result(), records


# The reductions of arrays that a nest may hold, with the keywords of their
# arguments.
_REDUCTIONS: dict[str, tuple[str, ...]] = {
    "sum": ("array", "dim", "mask"),
    "dot_product": ("vector_a", "vector_b"),
    "count": ("mask", "dim", "kind"),
    "any": ("mask", "dim"),
    "all": ("mask", "dim"),
    "maxval": ("array", "dim", "mask"),
    "minval": ("array", "dim", "mask"),
}

# The reductions whose result no order of the elements changes, with the
# operator of a ``!$fort reduction`` line that says so; a sum is one where it
# adds integers.
_ORDER_FREE = {
    "count": "+",
    "any": ".or.",
    "all": ".and.",
    "maxval": "max",
    "minval": "min",
}


class SectionOperationRecord(Place):
    """
    A statement that operates on sections of run-time extent: what became
    loops, or why it stays.
    """

    # The name of each reduction that became loops, such as ``sum``, and
    # ``assignment`` for an array assignment that did.
    loops: NotRequired[list[str]]

    reason: NotRequired[str]


class _Written(NamedTuple):
    """The lines that compute the array operations of one statement."""

    lines: list[str]

    # The INTEGER variables that the lines use and the routine has to declare.
    variables: list[str]

    # The declarations of the scalars that take the reductions, such as
    # ``integer :: fort_aop4``.
    declarations: list[str]

    # What became loops, as ``SectionOperationRecord`` has it.
    loops: list[str]

    # Whether the order of the elements changes the result of a reduction.
    ordered: bool = False


def _is_named_constant(name: str, names: Names) -> bool:
    """Check whether a name is a scalar **Named constant**."""
    found = names.find(name)
    return (
        found is not None
        and found.bounds is None
        and "parameter" in found.attributes
    )


def _read_affine_form(text: str, names: Names) -> Form | None:
    """
    Read a bound as a strict form (see ``forms.read_form``).

    A named integer constant counts as a constant whose value is not known
    here: with the constant ``n``, ``k + 2*n - 1`` is read as ``k - 1``.
    Returns None where the bound has no such form, as ``k / 2``.
    """
    form = parse_strict_form(text)
    if form is None:
        return None

    constants = {
        name for name in form.list_names() if _is_named_constant(name, names)
    }
    return form.substitute({name: Form() for name in constants})


def _has_constant_extent(section: _Section, names: Names) -> bool:
    """
    Check whether the extent of a dimension is a constant the compiler knows.

    The front end takes a section of such dimensions as a fixed vector.
    With a named constant ``n``, ``k:k + n - 1`` has such an extent and ``1:k``
    has none.
    """
    first, last = (
        _read_affine_form(section.first, names),
        _read_affine_form(section.last, names),
    )
    if (
        first is None
        or last is None
        or (
            section.step is not None
            and _read_affine_form(section.step, names) is None
        )
    ):
        return False

    return not last.add(first, -1).terms


def _read_declared_shape(reference: Base, names: Names) -> list[_Section]:
    """
    List the dimensions that a reference runs over, with declared bounds.

    Where the reference names no bound, the dimension has the bound that the
    declaration of the array gives: a whole array ``w`` that is declared
    ``w(3)`` runs from ``1`` to ``3``.
    A bound that the declaration does not give either is the empty text.
    """
    name = str(
        reference if kind_of(reference) == "Name" else reference.items[0]
    )
    found = names.find(name)
    declared = found.axes if found is not None else None
    sections = _list_sections(reference, names)

    # The number of the array's dimension, from zero, for each section.
    axes = (
        [
            axis
            for axis, item in enumerate(list_subscripts(reference))
            if kind_of(item) == "Subscript_Triplet"
        ]
        if kind_of(reference) == "Part_Ref"
        else list(range(len(sections)))
    )
    shaped: list[_Section] = []
    for axis, section in zip(axes, sections, strict=True):
        low, high = (
            declared[axis] if declared and axis < len(declared) else ("", "")
        )
        shaped.append(
            _Section(
                low if section.first.startswith("lbound(") else section.first,
                high if section.last.startswith("ubound(") else section.last,
                section.step,
            )
        )
    return shaped


def _runs_long(operands: Sequence[Base], names: Names) -> bool:
    """
    Check whether some operand has an extent that is no known constant.

    Such an operand is no fixed vector: one of the dimensions it runs over has
    an extent that only the run decides.
    A SPREAD is judged by the reference it repeats.
    """
    for operand in operands:
        source = (
            _read_spread(operand, names)[0]
            if kind_of(operand) == "Intrinsic_Function_Reference"
            else operand
        )
        if not all(
            _has_constant_extent(section, names)
            for section in _read_declared_shape(source, names)
        ):
            return True
    return False


def _read_element_type(arguments: Iterable[Base], names: Names) -> str:
    """
    Read the type of a scalar that holds what the elements of array
    expressions combine to.

    ``arguments`` are the expressions, whose elements are multiplied where
    there are several.
    The type is that of a variable that they name, as its declaration writes
    it, such as ``REAL(KIND = knd)``.

    Raises ``Unchanged`` where the sources do not show the type, where it is
    neither REAL nor INTEGER, where no variable has it, as for ``k * 0.5`` with
    an INTEGER ``k``, and where the name of its kind may mean something else in
    the routine.
    """
    arguments = list(arguments)
    values = ValueTypes(Scopes(names.scope, names))
    combined = values.find_product_type(arguments)
    if combined is None or combined.kind is None:
        raise Unchanged("the sources do not show the type of the elements")
    if combined.base not in {"real", "integer"}:
        raise Unchanged("the elements are no numbers")

    reason = "the elements have the type of no variable that they name"
    for node in walk(arguments, Fortran2003.Name):
        located = names.locate(str(node).lower())
        if (
            located is None
            or values.read_type(node, arguments[0]).intrinsic != combined
        ):
            continue

        dtype = located.declaration.dtype
        name = str(node).lower()
        changed = names.find_changed_kind(
            Fortran2003.Intrinsic_Type_Spec(dtype),
            located.module,
            variable=name,
        )
        if changed is None:
            return dtype
        reason = f"the kind {changed} of {name} may mean something else in {names.qualified}"
    raise Unchanged(reason)


def _read_reduction_arguments(call: Base, names: Names) -> dict[str, Base]:
    """
    Read the arguments of a reduction by their keywords (see
    ``_read_arguments``).
    """
    keywords = _REDUCTIONS[get_reference_name(call)]
    given = list_actual_arguments(call)
    if (
        keywords[1] == "dim"
        and len(given) > 1
        and kind_of(given[1]) != "Actual_Arg_Spec"
        and ValueTypes(Scopes(names.scope, names)).find_category(given[1])
        is Category.LOGICAL
    ):
        # The form without DIM: a LOGICAL second argument is the mask.
        keywords = tuple(keyword for keyword in keywords if keyword != "dim")
    return _read_arguments(call, keywords)


def _is_known_to_front_end(function: str, arguments: Collection[str]) -> bool:
    """Check whether the front end computes a reduction of fixed vectors."""
    return function == "dot_product" or (
        function == "sum" and "mask" not in arguments
    )


def _write_reduction(
    call: Base, names: Names, number: int, indent: str, alone: bool = False
) -> _Written | None:
    """
    Write the loops that compute an array reduction into a scalar.

    ``number`` is the number of the reduction in the source, which names the
    scalar and the loop variables.
    For ``sum(a(:,k))`` with the number 1:

        fort_aop1 = 0
        do fort_aop1_1 = lbound(a,1), ubound(a,1)
          fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))
        end do

    Returns None where the front end takes the reduction as it is: a
    DOT_PRODUCT, or a SUM without a mask, of fixed vectors.
    Raises ``Unchanged``, with the reason, for a reduction that has to stay.

    With ``alone`` the loops stand outside every nest and only accumulate: a
    ``!$fort reduction`` line before them says so where no order of the
    elements changes the result.
    A MAXVAL or MINVAL of reals passes over a NaN element, as GNU Fortran's
    does.
    Where its loops end on the value they start from, the elements may have
    been NaNs and infinities alone, of which the intrinsic gives a NaN or the
    infinity, and it is asked again:

        if (fort_aop1 == -huge(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))

    In a nest, where that cannot be, it stays as it is.
    """
    function = get_reference_name(call)
    arguments = _read_reduction_arguments(call, names)
    if "dim" in arguments or "kind" in arguments:
        raise Unchanged(
            f"{function} with DIM or KIND gives no scalar of its own type"
        )

    # The expressions whose elements the loops take: the array and its mask,
    # the two vectors, or the mask alone.
    if function == "dot_product":
        parts = [arguments.get("vector_a"), arguments.get("vector_b")]
    elif function in {"sum", "maxval", "minval"}:
        parts = [arguments.get("array"), arguments.get("mask")]
    else:
        parts = [arguments.get("mask")]

    if parts[0] is None or (function == "dot_product" and parts[1] is None):
        raise Unchanged(f"{function} is not given all its arrays")

    operands = [
        [] if part is None else _list_operands(part, names) for part in parts
    ]
    if any(
        part is not None and not found
        for part, found in zip(parts, operands, strict=True)
    ):
        raise Unchanged(f"{function} is not given arrays")

    # The front end computes these two itself where their operands are fixed
    # vectors.
    taken_if_fixed = _is_known_to_front_end(function, arguments)
    if taken_if_fixed and not _runs_long(
        [item for found in operands for item in found], names
    ):
        return None

    # The loops run over the dimensions of the first operand that is no
    # SPREAD.
    reference = next(
        (
            item
            for item in operands[0]
            if kind_of(item) != "Intrinsic_Function_Reference"
        ),
        None,
    )
    if reference is None:
        raise Unchanged(f"{function} is given only repeated arrays")

    ranges = _list_sections(reference, names)
    value = f"{Prefix.SECTION_LOOP}{number}"
    variables = [f"{value}_{axis}" for axis in range(1, len(ranges) + 1)]
    elements = [
        None
        if part is None
        else _substitute_elements(
            collapse_blanks(part), found, names, variables, ranges
        )
        for part, found in zip(parts, operands, strict=True)
    ]

    # The value that the scalar starts from, the statement that takes one
    # element into it, and its declaration.
    again: list[str] = []
    if function in {"sum", "maxval", "minval"}:
        # The array is given: the check above raised where it is not.
        array, element = parts[0], elements[0]
        assert array is not None
        assert element is not None
        dtype = _read_element_type([array], names)
        integer = normalize(dtype).startswith("integer")
        first, adds = _write_accumulation(function, value, element, integer)
        taken = elements[1]
        if function != "sum" and not integer:
            if not alone:
                raise Unchanged(
                    f"{function} of reals in a nest: its loops cannot give the NaN or the infinity it gives "
                    "where it takes no other element"
                )

            # A NaN is not equal to itself.
            compared = f"({elements[0]}) == ({elements[0]})"
            taken = compared if taken is None else f"({taken}) .and. {compared}"
            again = wrap_statement(
                f"if ({value} == {first}) {value} = {collapse_blanks(call)}",
                indent,
            )

        if taken is not None:
            adds = f"if ({taken}) {adds}"

        declaration = f"{dtype} :: {value}"
    elif function == "dot_product":
        first, adds = (
            "0",
            f"{value} = {value} + ({elements[0]}) * ({elements[1]})",
        )
        # Both vectors are given: the check above raised where one is not.
        vector_a, vector_b = parts
        assert vector_a is not None
        assert vector_b is not None
        declaration = (
            f"{_read_element_type([vector_a, vector_b], names)} :: {value}"
        )
    elif function == "count":
        first, adds, declaration = (
            "0",
            f"if ({elements[0]}) {value} = {value} + 1",
            f"integer :: {value}",
        )
    elif function == "any":
        first, adds, declaration = (
            ".false.",
            f"if ({elements[0]}) {value} = .true.",
            f"logical :: {value}",
        )
    else:
        first, adds, declaration = (
            ".true.",
            f"if (.not. ({elements[0]})) {value} = .false.",
            f"logical :: {value}",
        )

    lines = wrap_statement(f"{value} = {first}", indent)
    operator = _ORDER_FREE.get(function) or (
        "+" if declaration.lower().startswith("integer") else None
    )
    if alone and operator is not None:
        lines.append(f"{indent}!$fort reduction({operator}: {value})\n")

    for depth, (variable, section) in enumerate(
        reversed(list(zip(variables, ranges, strict=True)))
    ):
        lines += wrap_statement(
            f"do {variable} = {section.first}, {section.last}"
            + (f", {section.step}" if section.step else ""),
            indent + INDENT * depth,
        )
    lines += wrap_statement(adds, indent + INDENT * len(ranges))
    lines += [
        indent + INDENT * depth + "end do\n"
        for depth in reversed(range(len(ranges)))
    ]
    return _Written(
        [*lines, *again], variables, [declaration], [function], operator is None
    )


def _write_accumulation(
    function: str, value: str, element: str, integer: bool
) -> tuple[str, str]:
    """
    Write the first value of a SUM, MAXVAL or MINVAL and the statement that
    takes an element into it.

    For a MAXVAL of integers into ``fort_aop1``, those are
    ``-huge(fort_aop1) - 1`` and ``fort_aop1 = max(fort_aop1, (<element>))``.

    The first value is what GNU Fortran gives for no element: zero for SUM,
    the negative number of the greatest magnitude of the type for MAXVAL
    (one less than ``-huge`` for an INTEGER), ``huge`` for MINVAL.
    """
    if function == "sum":
        return "0", f"{value} = {value} + ({element})"

    if function == "maxval":
        return f"-huge({value})" + (
            " - 1" if integer else ""
        ), f"{value} = max({value}, ({element}))"

    return f"huge({value})", f"{value} = min({value}, ({element}))"


def _list_operands(part: Base, names: Names) -> list[Base]:
    """
    List the array-valued operands of an argument, SPREAD calls among them.
    """
    found: list[Base] = []
    _collect_operands(part, names, found, spread=True)
    return found


def _list_outermost_reductions(value: Base) -> list[Base]:
    """
    List the array reductions in an expression that stand in no other one.

    They come in the order of the source: of ``sum(a * sum(b))`` only the outer
    SUM is listed.
    """
    calls = [
        node
        for node in walk(value)
        if kind_of(node) == "Intrinsic_Function_Reference"
        and str(node.items[0]).lower() in _REDUCTIONS
    ]
    return [
        call
        for call in calls
        if not any(other is not call and call in walk(other) for other in calls)
    ]


def _list_section_numbers(source_names: Iterable[str]) -> set[int]:
    """
    Reserve the numbers of source names like fort_aop1 and fort_aop1_1.

    A name may continue across lines. Skip only the numbers in use, since
    starting after a long numeric suffix can make a counter name too long.
    """
    pattern = re.compile(rf"{Prefix.SECTION_LOOP}(\d+)(?:_\d+)?", re.IGNORECASE)
    return {
        int(match[1])
        for name in source_names
        if (match := pattern.fullmatch(name))
    }


def _check_names(statement: Base, names: Names) -> None:
    """
    Check the names of a section assignment with reductions.

    A loop can drop a bound, as in b(1:m) assigned to a(1:n). Check m even
    when only n will appear in the loop. A literal like 1_wp also names wp.
    """
    other = collect_other_names(statement)
    for node in walk_nodes(statement):
        if kind_of(node) in {"Name", "Type_Name"} and id(node) not in other:
            names.read_rank(str(node))

        kind = get_literal_kind(node)
        if (
            kind is not None
            and not kind.isdigit()
            and names.modules.constants.find_meaning(kind.lower(), names.chain)
            is None
        ):
            names.read_rank(kind)


def _is_section(node: Base) -> bool:
    """Check whether a node is a section of an array, such as ``a(2:n, j)``."""
    return kind_of(node) == "Part_Ref" and any(
        kind_of(item) == "Subscript_Triplet" for item in list_subscripts(node)
    )


def _is_fixed_vector(reference: Base, names: Names) -> bool:
    """
    Check whether the front end takes an array-valued reference as a fixed
    vector.

    It takes one dimension of constant extent, such as ``u(1:3, i)``.
    It knows the bounds that ``:`` leaves out for a **Private array** and a
    **Constant array** only.
    """
    name = read_base_name(reference)
    found = names.find(name)
    if names.is_private(name) or (
        found is not None and "parameter" in found.attributes
    ):
        sections = _read_declared_shape(reference, names)
    else:
        # A whole array runs over every dimension, none of constant extent.
        sections = (
            _read_triplets(name, list_subscripts(reference))
            if kind_of(reference) == "Part_Ref"
            else []
        )
    return len(sections) == 1 and _has_constant_extent(sections[0], names)


def _assigns_array(assignment: Base, names: Names) -> bool:
    """
    Check whether an assignment assigns an array or a section of one.

    A substring such as ``name(1:3)`` only looks like a section.
    """
    target = get_assignment_target(assignment)
    found = names.find(read_base_name(target))
    if found is None:
        return _is_section(target)

    return found.bounds is not None and (
        kind_of(target) == "Name" or _is_section(target)
    )


def _assigns_component_section(assignment: Base) -> bool:
    """Check whether an assignment assigns a section such as ``d%u(:, i)``."""
    target = get_assignment_target(assignment)
    return kind_of(target) == "Data_Ref" and bool(
        walk(target, Fortran2003.Subscript_Triplet)
    )


def _front_end_refuses(
    statement: Base, names: Names, constants: IntegerConstants
) -> bool:
    """
    Check whether the front end surely refuses an assignment in a nest.

    It refuses a reduction that it does not know, such as COUNT, and an extent
    that only the run decides, as in ``u(1:n, i) = 0`` or ``sum(w(:, i))``.
    Whole dimensions of plain arrays outside a reduction get their loops from
    it, unless another section of the statement names a bound.
    """
    named = name_components(statement, names)
    extents = Extents(named.names, constants)
    reductions = _list_outermost_reductions(
        get_assignment_value(named.assignment)
    )
    try:
        known = all(
            _is_known_to_front_end(
                get_reference_name(call),
                _read_reduction_arguments(call, named.names),
            )
            for call in reductions
        )
    except Unchanged:
        return False
    if not known:
        return True

    reduced = {id(item) for call in reductions for item in walk(call)}
    references = list(_list_array_references(named.assignment, named.names))
    open_shaped = [
        reference
        for reference in references
        if _has_open_shape(reference, extents)
    ]
    if any(id(reference) in reduced for reference in open_shaped):
        return True

    others = [item for item in references if id(item) not in reduced]
    return bool(open_shaped) and any(
        read_base_name(reference) in named.components or _names_bound(reference)
        for reference in others
    )


def _may_need_its_if(
    condition: Base, node: Base, names: Names, constants: IntegerConstants
) -> bool:
    """
    Check whether an entry may only exist without a one-line IF.

    An entry can leave the statement out by a condition that no iteration
    changes, together with the condition itself (see ``DecidedBranches``).
    With loops in an IF construct, the condition stays in the nest. That
    takes scalars that an entry can have, and named constants that are
    numbers, but neither ``debug`` nor ``scheme == 'up'`` with a LOGICAL
    constant and a CHARACTER variable.
    """
    loop = next(
        above for above in walk_ancestors(node) if kind_of(above) == LOOP
    )
    if not _leaves_alone(loop, [condition], names):
        return False

    def is_taken(name: str) -> bool:
        found = names.locate(name)
        if found is None:
            return False
        module, declaration = found
        dtype = normalize(declaration.dtype)
        if (
            dtype.startswith("logical")
            and "parameter" in declaration.attributes
        ):
            return False

        # The names in the kind mean what they do where the type is written.
        node = None if module is None else names.modules.find_module(module)
        chain = names.chain if node is None else [node]
        return _is_entry_type(dtype, chain, constants)

    if walk(
        condition,
        (
            Fortran2003.Char_Literal_Constant,
            Fortran2003.Logical_Literal_Constant,
        ),
    ):
        return True

    for literal in walk(condition):
        kind = get_literal_kind(literal)

        # The front end takes no kind of an INTEGER literal, such as ``1_4``.
        if kind is not None and not (
            kind_of(literal) == "Real_Literal_Constant"
            and _is_entry_type(
                f"real({normalize(kind)})", names.chain, constants
            )
        ):
            return True

    return not all(map(is_taken, list_names_in(condition)))


def _is_entry_type(
    dtype: str, chain: Sequence[Base], constants: IntegerConstants
) -> bool:
    """
    Check whether an entry can have a scalar of a type that stands in the
    first scope of ``chain``.

    The front end has to know the kind: ``integer(ip)`` counts with 4 for
    ``ip``, but not with ``max(1, 4)``.
    """
    if dtype == "doubleprecision":
        return True
    found = _SCALAR_TYPE.fullmatch(dtype)
    if found is None:
        return False
    name, kind = found.groups()
    return (
        name,
        DEFAULT_KIND
        if kind is None
        else constants.evaluate_kind(parse_expression(kind), chain),
    ) in NUMERIC_TYPES | LOGICAL_TYPES


def _names_bound(reference: Base) -> bool:
    """Check whether a section names a bound or a step, and not only ``:``."""
    return kind_of(reference) == "Part_Ref" and any(
        kind_of(item) == "Subscript_Triplet" and not is_whole_axis(item)
        for item in list_subscripts(reference)
    )


def _list_array_references(node: Base, names: Names) -> Iterator[Base]:
    """
    List the sections and the whole arrays that a statement reads or assigns.

    An array that is only asked for its size or its type, as in
    ``size(a, 1)`` and ``epsilon(a)``, is none.
    """
    left_out = {
        *collect_other_names(node),
        *collect_inquired_arguments(node),
        *(id(item.items[0]) for item in walk(node, Fortran2003.Part_Ref)),
        *(
            id(item)
            for call in walk(node, Fortran2003.Intrinsic_Function_Reference)
            if get_reference_name(call) in MODEL_INQUIRIES
            for item in walk(call)
        ),
    }
    for item in walk(node, (Fortran2003.Part_Ref, Fortran2003.Name)):
        if id(item) in left_out:
            continue
        if _is_section(item) or (
            kind_of(item) == "Name"
            and (found := names.find(str(item))) is not None
            and found.bounds is not None
        ):
            yield item


def _has_open_shape(reference: Base, extents: Extents) -> bool:
    """
    Check whether surely only the run decides the shape of an array reference:
    of ``u(1:n)``, but not of ``u(first(i):first(i) + 2)``.
    """
    name = read_base_name(reference)
    if extents.has_constant_shape(name) and not _names_bound(reference):
        return False
    return kind_of(reference) == "Name" or any(
        extents.is_open(section.first, section.last, section.step)
        for section in _read_triplets(name, list_subscripts(reference))
    )


def _needs_loops(named: NamedComponents, reductions: Collection[str]) -> bool:
    """
    Check whether an assignment names a section that the front end cannot take.

    The front end takes fixed vectors, as in ``u(1:3, i) = d%v(1:3, i)``.
    It writes the loops of ``u(:, i) = b(:, i)`` itself, but none for a
    statement that assigns or combines components.
    ``reductions`` names the scalars that replace reductions in the value.
    """
    names = named.names
    target = get_assignment_target(named.assignment)
    value = get_assignment_value(named.assignment)
    sections = [
        reference
        for reference in (target, *walk(value, Fortran2003.Part_Ref))
        if _is_section(reference)
    ]
    if not named.components:
        # The sections that name a bound or a step, and not only ``:``.
        partial = [section for section in sections if _names_bound(section)]
        return (
            _is_section(target) and bool(partial) and _runs_long(partial, names)
        )

    if not sections or not _assigns_array(named.assignment, names):
        return False

    # The front end takes no other section of a component, wherever it stands.
    components = [
        section
        for section in sections
        if get_reference_name(section) in named.components
    ]
    if not all(
        _is_fixed_vector(reference, names)
        for reference in (target, *components)
    ):
        return True

    operands: list[Base] = []
    try:
        _collect_operands(value, names, operands, reductions=reductions)
    except Unchanged:
        # The front end takes more than loops can, such as ``(/ x, y, z /)``.
        return False
    return not all(_is_fixed_vector(operand, names) for operand in operands)


def _name_component_section(reason: str, statement: Base, names: Names) -> str:
    """
    Add the component whose section stays to a reason that does not name it.

    "it stands in a WHERE construct, which allows no loop" gets ": d % u" for
    ``d%u(:, i) = 0``.
    """
    named = name_components(statement, names)
    stay = [
        named.components[get_reference_name(reference)]
        for reference in walk(named.assignment, Fortran2003.Part_Ref)
        if _is_section(reference)
        and get_reference_name(reference) in named.components
    ]
    if (
        not stay
        or not _assigns_array(named.assignment, named.names)
        or any(component in reason for component in stay)
    ):
        return reason

    return f"{reason}: {stay[0]}"


def _write_section_loops(
    statement: Base,
    assignment: Base,
    names: Names,
    reductions: Mapping[str, str],
    number: int,
    indent: str,
) -> LoopNest | None:
    """
    Write the loops of an assignment to a section in a nest.

    ``assignment`` is what the statement assigns, with the scalars that
    ``reductions`` names in place of its reductions.
    Returns None for an assignment to no section, and for one that the front
    end takes as it stands.
    Raises ``Unchanged``, with the reason, for a section that has to stay.
    """
    named = name_components(assignment, names)
    try:
        if not _needs_loops(named, reductions):
            return None

        made = write_nest(
            named.assignment,
            named.names,
            number,
            indent,
            prefix=Prefix.SECTION_LOOP,
            reductions=reductions,
            components=named.components,
            at=statement,
        )
        if made is None:
            raise Unchanged("it assigns no array of this file")

        if reductions:
            _check_names(statement, names)
    except Unchanged as reason:
        # A rejected subscript, for example, can contain a reduction.
        (original,) = rename_in_lines(
            [str(reason)], {**reductions, **named.components}
        )
        raise Unchanged(original.rstrip()) from reason

    return made


def _write_section_statement(
    statement: Base,
    names: Names,
    numbers: Numbered,
    reserved: set[int],
    indent: str,
    nested: bool = True,
    alone: bool = False,
) -> _Written | None:
    """
    Write one assignment with its array operations of run-time extent as loops.

    Those are the operations that the front end cannot take.
    First come the loops of the statement's reductions (see
    ``_write_reduction``), then the statement with their scalars in place of
    the reductions; with ``nested``, an assignment to a section of run-time
    extent becomes the loops it stands for in place of the statement.
    Outside every nest the loops of a reduction are nests of their own
    (``alone``), and an array assignment is ``lower_array_statements``'s unless
    it assigns a component.

    Returns None where the statement holds no such operation.
    Raises ``Unchanged``, with the reason, where one has to stay.
    """

    def skip_reserved() -> None:
        while numbers.next in reserved:
            numbers.take()

    written = _Written([], [], [], [])
    reductions: dict[str, str] = {}
    text = collapse_blanks(statement)
    for call in _list_outermost_reductions(statement.items[2]):
        skip_reserved()
        reduced = _write_reduction(call, names, numbers.next, indent, alone)
        if reduced is None:
            continue

        scalar = numbers.take_name()
        reductions[scalar] = collapse_blanks(call)
        found = _find_in_code(text, [reductions[scalar]])
        if not found:
            raise Unchanged("the statement could not be taken apart")

        first = found[0]
        text = text[: first.start()] + scalar + text[first.end() :]
        written = _Written(
            [*written.lines, *reduced.lines],
            [*written.variables, *reduced.variables],
            [*written.declarations, *reduced.declarations],
            [*written.loops, *reduced.loops],
            written.ordered or reduced.ordered,
        )

    if not nested:
        return (
            written._replace(
                lines=[*written.lines, *wrap_statement(text, indent)]
            )
            if written.lines
            else None
        )

    skip_reserved()
    made = _write_section_loops(
        statement,
        parse_alone(Fortran2003.Assignment_Stmt, text)
        if written.lines
        else statement,
        names,
        reductions,
        numbers.next,
        indent,
    )
    if made is not None:
        numbers.take()
        return _Written(
            [*written.lines, *made.lines],
            [*written.variables, *made.variables],
            written.declarations,
            [*written.loops, "assignment"],
            written.ordered,
        )

    if not written.lines:
        return None

    return written._replace(
        lines=[*written.lines, *wrap_statement(text, indent)]
    )


def _write_component_statement(
    statement: Base,
    names: Names,
    numbers: Numbered,
    reserved: set[int],
    indent: str,
) -> _Written | None:
    """
    Write an assignment to a section of a component in a loop around nests.

    ``lower_array_statements`` takes no components, so the assignment gets its
    loops here. Where it has to stay, its reductions still get theirs.
    """
    taken = numbers.taken
    try:
        return _write_section_statement(
            statement, names, numbers, reserved, indent, alone=True
        )
    except Unchanged:
        numbers.taken = taken
        written = _write_section_statement(
            statement,
            names,
            numbers,
            reserved,
            indent,
            nested=False,
            alone=True,
        )
        if written is None:
            raise
        return written


def _is_section_operation(statement: Base, names: Names, nested: bool) -> bool:
    """
    Check whether ``lower_section_operations`` records a statement in a WHERE
    or FORALL.

    It records an assignment that ``_write_section_statement`` writes as loops
    or gives a reason to keep, and no one-line WHERE or FORALL.
    This asks again, since its records cannot tell apart two statements on one
    line.
    """
    if kind_of(statement) != "Assignment_Stmt":
        return False

    try:
        written = _write_section_statement(
            statement,
            names,
            Numbered(Prefix.SECTION_LOOP),
            set(),
            "",
            nested,
            alone=not nested,
        )
    except Unchanged:
        return True
    return written is not None


def _list_outermost_loops(node: Base) -> Iterator[Base]:
    """List the loops below a node that stand in no other one."""
    for child in list_children(node):
        if kind_of(child) == LOOP:
            yield child
        elif isinstance(child, Base):
            yield from _list_outermost_loops(child)


def _is_in_loop(node: Base, top: Base) -> bool:
    """Check whether a statement stands in a loop below ``top``."""
    return any(
        kind_of(above) == LOOP
        for above in takewhile(
            lambda above: above is not top, walk_ancestors(node)
        )
    )


def lower_section_operations(
    text: str,
    routines: RoutinePatterns,
    sources: Sequence[str] = (),
    summaries: ChangeSummaries | None = None,
) -> tuple[str, list[SectionOperationRecord]]:
    """
    Write the array operations of run-time extent in nests as their loops.

    The front end takes a section in a nest only where its extent is a
    constant it knows, as a fixed vector: ``sum(w(i-1:i+1))`` is the sum of
    three elements. One that runs over what the run decides cannot be, nor
    COUNT, ANY and ALL of any extent. In the body of a loop, an assignment
    such as::

        rate = rate + sum(a(:,k)) * dz(k)

    gets the loops that compute its reduction into a scalar before it, which
    add the elements in the order of the array, as GNU Fortran does::

        fort_aop1 = 0
        do fort_aop1_1 = lbound(a,1), ubound(a,1)
          fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))
        end do
        rate = rate + fort_aop1 * dz(k)

    SUM, MAXVAL and MINVAL (each also with MASK), DOT_PRODUCT, COUNT, ANY
    and ALL of expressions that combine sections element by element are
    written so, a SPREAD of a section along a constant dimension among them.
    MAXVAL and MINVAL start from what GNU Fortran gives for no element; one
    of reals is written so outside nests only, where the intrinsic answers
    the few cases its loops cannot (see ``_write_reduction``). An array
    assignment of run-time extent becomes the loops it stands for (see
    ``write_nest``).
    So does one like ``d%u(:,i) = 0`` that assigns or combines components of
    objects: the front end does not know their bounds, and writes the loops of
    whole dimensions for plain arrays alone.

    Outside every nest (outside loops, and in loops that run around nests)
    the loops of a reduction are a nest of their own, which accumulates a
    scalar and nothing else (see ``compiler.resident.reductions``). Where no
    order of the elements changes the result (MAXVAL, MINVAL, COUNT, ANY,
    ALL, and a SUM or DOT_PRODUCT of integers), a ``!$fort reduction`` line
    before the nest says so; the order of a sum of reals is the source's to
    leave free. An array assignment there is ``lower_array_statements``'s.
    WHERE and FORALL constructs allow no loop, so their assignments stay. The
    one-line forms stay without a record here (see ``lower_array_statements``).

    A loop with a CALL that runs host code is one of those that run around
    nests, even where it holds none (see ``_find_host_loops``). Where it holds
    none, a reduction whose elements have an order stays unless the statement
    assigns an array: its loops would be a nest that stays on the host.

    In a nest below a CALL, whatever the call runs, only a statement that the
    front end surely refuses gets loops (see ``_front_end_refuses``). One that
    it may take stays without a record.

    Only the selected routines of the source ``text`` are rewritten:
    ``routines`` are ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources, and
    ``summaries`` the change summaries of all of them, if they are available.
    Returns the new text and a record per statement that holds such an
    operation: the ``loops`` it became, or the ``reason`` it stays as it is.
    """
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return text, []

    if summaries is None:
        summaries = summarize_changes([text, *sources])

    lines, edits = rewrite.lines, rewrite.edits
    records: list[SectionOperationRecord] = []
    numbers = Numbered(Prefix.SECTION_LOOP)
    modules = Modules.read(text, sources)
    constants = IntegerConstants(modules.resolver)

    # A reduction declaration can copy a kind from the routine's host.
    # A USE without ONLY, even inside a BLOCK, can bring additional names.
    reserved = _list_section_numbers(list_referenced_names(rewrite.tree))
    for node in walk(rewrite.tree, Fortran2003.Use_Stmt):
        used = read_use_statement(node)
        if not used.only:
            reserved.update(
                _list_section_numbers(
                    modules.resolver.list_offered(used.module)
                )
            )

    for scope, execution in rewrite.list_routines():
        names = Names(scope, modules)

        # The statements outside every nest, by their ids.
        # Those in WHERE and FORALL constructs are kept apart.
        host_loops = _find_host_loops(
            execution, Scopes(scope, names), summaries
        )
        outside: set[int] = set()
        in_constructs: set[int] = set()
        for item in list_outside_nests(execution.content, host_loops):
            if kind_of(item) in MANY_ASSIGNING:
                in_constructs.update(id(inner) for inner in walk(item))
            else:
                outside.add(id(item))

        # The statements of ``outside`` in a loop that holds a CALL and no nest.
        beside_call = outside - {
            id(item) for item in list_outside_nests(execution.content)
        }

        # What stands in an outermost loop that holds a CALL.
        below_calls = {
            id(item)
            for loop in _list_outermost_loops(execution)
            if walk(loop, Fortran2003.Call_Stmt)
            for item in walk(loop)
        }

        integers: list[str] = []
        declarations: list[str] = []
        for node in walk(execution):
            kind = kind_of(node)
            condition, statement = (
                (node.items[0], node.items[1])
                if kind == "If_Stmt"
                else (None, node)
            )

            # A statement of its own: not the action of a one-line IF (taken
            # with it), WHERE or FORALL.
            if (
                kind_of(statement) != "Assignment_Stmt"
                or getattr(node, "item", None) is None
            ):
                continue

            in_loop = _is_in_loop(node, execution)
            alone = id(node) in outside or id(node) in in_constructs
            if not alone and not in_loop:
                continue
            below_call = not alone and id(node) in below_calls
            if below_call and not _front_end_refuses(
                statement, names, constants
            ):
                continue

            component = (
                in_loop
                and id(node) in outside
                and _assigns_component_section(statement)
            )

            first, last = read_line_span(node)
            indent = read_indent(lines[first - 1])
            inner = indent + (INDENT if condition is not None else "")
            taken = numbers.taken
            try:
                if component:
                    written = _write_component_statement(
                        statement, names, numbers, reserved, inner
                    )
                else:
                    written = _write_section_statement(
                        statement,
                        names,
                        numbers,
                        reserved,
                        inner,
                        nested=not alone,
                        alone=alone,
                    )

                # A section assignment in a WHERE or FORALL construct beside a
                # nest is written as in a nest, only to record why it stays.
                if written is None and id(node) in in_constructs and in_loop:
                    written = _write_section_statement(
                        statement, names, numbers, reserved, indent
                    )

                if written is not None:
                    if (
                        below_call
                        and condition is not None
                        and _may_need_its_if(condition, node, names, constants)
                    ):
                        raise Unchanged(
                            "an entry may have to leave out its IF, and no loops can stand in a one-line IF"
                        )

                    kept = _explain_missing_loops(node, execution)
                    if kept is not None:
                        raise Unchanged(kept)

                    if (
                        id(node) in beside_call
                        and written.ordered
                        and "assignment" not in written.loops
                        and not _assigns_array(statement, names)
                    ):
                        raise Unchanged(
                            f"the loops of {' and '.join(written.loops)} beside a CALL would stay on the host"
                        )

                    if getattr(
                        node.item, "label", None
                    ) is not None or shares_lines(lines[first - 1 : last]):
                        raise Unchanged(
                            "it is labelled or shares its line with another statement"
                        )
            except Unchanged as reason:
                # The numbers that the statement took are free again.
                numbers.taken = taken
                records.append(
                    {
                        "routine": scope.qualified,
                        "line": first,
                        "reason": _name_component_section(
                            str(reason), statement, names
                        ),
                    }
                )
                continue

            if written is None:
                continue

            edits.append(
                Edit(first, last, guard_loops(written.lines, condition, indent))
            )
            integers += written.variables
            declarations += written.declarations
            records.append(
                {
                    "routine": scope.qualified,
                    "line": first,
                    "loops": written.loops,
                }
            )

        counters = [f"integer :: {', '.join(integers)}"] if integers else []
        rewrite.declare(scope.node, [*counters, *declarations], wrap=True)
    return rewrite.write_result(), records
