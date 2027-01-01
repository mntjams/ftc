"""
Replace calls to a small routine by its statements, so that its nests join
the caller's.

A routine that is called several times in a row with different arrays, such as a
halo update per field, gives one group of entries per call. Its nests touch
different arrays in each call and could run in the same launches, but entries
are formed per routine. With the calls replaced by the routine's statements the
nests stand next to each other in the caller, where the usual grouping and the
dependence proof decide what runs together.

The calls replaced are those to the routines a description names and, named or
not, those that keep their nest on the host: a call in a counted loop to an
internal routine of the caller, or of its host, with an argument that an entry
cannot pass on, as its calls pass whole arrays only:

* a section of an array, such as ``u(:,j,k)``, for a dummy that takes its
  shape from it;
* an array of the caller's whose size the run decides and which a loop around
  the call makes private. An entry has no such array of its own; with
  elements for each iteration (see ``compiler.resident.private_arrays``), the
  array is a section of the larger one.

With the routine's statements in place of the call, the arrays are read and
written element by element. Any other call stays a call, which an entry takes in
as it stands.

The replacement is exact text substitution, so it is made only where that is
the whole story of the call:

* caller and callee are routines of the same module, or the callee is an
  internal routine of the caller, and the callee has no USE statements, internal
  routines, RETURN or labelled statements;
* the callee declares only its dummies and scalar locals without attributes;
* each array dummy gets a whole array whose declared bounds in the caller are
  those of the dummy, so every subscript means the same element; or, where
  the dummy takes its shape from the actual argument, a whole array or its
  lines, such as ``u(:,j,k)``: each subscript is then written as the element
  of the array it stands for;
* each scalar dummy is INTENT(IN), is not assigned, and gets a name, a
  constant or an expression that the callee's statements do not change;
* each other name of the callee means in the caller what it means in the
  callee: no scope of the caller that the callee does not stand in gives it
  another meaning.

The callee's OpenMP directives are dropped as those of the caller are, with
their reduction clauses kept as ``!$fort reduction`` lines. A constant actual
argument decides the callee's branches on that dummy, which are folded. A
local that is assigned once, at the top of what remains, from values the
statements do not change is replaced by that value, so no scalar assignment
separates the nests. Other locals get names of their own in the caller.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import count
from typing import NamedTuple, TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.arguments import Actual, pair_arguments
from compiler.frontend.changed_references import ChangeKind
from compiler.frontend.control_flow import UnknownPart, list_jumps
from compiler.frontend.dummies import read_passing
from compiler.frontend.resolver import UNKNOWN, Declared, Resolver
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    find_parent_of_kind,
    find_part,
    find_statement_of,
    find_trailing_name,
    get_actual_value,
    get_assignment_target,
    get_assignment_value,
    get_construct_name,
    get_keyword,
    get_parent,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_children,
    list_declared_names,
    parse_alone,
    read_index_scope,
    require_part,
    walk_ancestors,
)
from compiler.ir.intrinsics import ARRAY_INQUIRIES
from compiler.source_analysis.associations import (
    Change,
    Scopes,
    list_associate_names,
)
from compiler.source_analysis.calls import find_reason_in_caller
from compiler.source_analysis.change_summaries import (
    ChangeSummaries,
    FollowedChanges,
    find_variable_at,
    list_referenced_variables,
    may_change_variable,
    summarize_changes,
)
from compiler.source_analysis.editing import (
    INTEGER_LITERAL,
    NAME_NUMBER_OR_OPERATOR,
    OPENMP_ONLY_LINE,
    Code,
    Edit,
    Numbered,
    Prefix,
    compile_name_pattern,
    find_top_level_parts,
    read_code,
    read_comment,
    read_indent,
    shares_lines,
    uncomment_openmp_line,
    uncomment_openmp_lines,
)
from compiler.source_analysis.named_constants import (
    NO_CONSTANTS,
    IntegerConstants,
)
from compiler.source_analysis.names import (
    Modules,
    Names,
    Unchanged,
    Variable,
    list_subscripts,
)
from compiler.source_analysis.routines import (
    Declaration,
    Loop,
    Rewrite,
    Routine,
    RoutinePatterns,
    Selected,
    collapse_blanks,
    find_do_variable,
    find_local_candidate,
    join_split_words,
    list_accepted_routines,
    list_dummy_names,
    list_names_in,
    list_referenced_names,
    normalize,
    read_constant_bounds,
    read_declarations,
    read_line_span,
)
from compiler.source_analysis.segments import read_private_names
from compiler.source_analysis.statement_effects import (
    describe,
    read_called_name,
)
from compiler.source_analysis.syntax_queries import (
    collect_inquired_arguments,
    is_whole_axis,
)

from .configure import serialize_openmp
from .specialize import Conditions, Folder

# A name in the bounds of an array or in the selector of a type spec: a
# variable, an inquiry, a named constant or a derived type.
_BOUND_NAME = re.compile(r"(?i)(?<![\w%.])[a-z]\w*")

# Reallocation or pointer association can change an array's bounds.
_DEFERRED_SHAPE = re.compile(r"\b(allocatable|pointer)\b")


class _CallPlace(TypedDict):
    """A call to a callee: the routines and the line of the call."""

    caller: str
    callee: str
    line: int


class KeptCall(_CallPlace):
    """A call that stays, and why."""

    reason: str


class InlinedCall(_CallPlace):
    """A call replaced by the callee's statements."""

    inlined: bool


InlineRecord = KeptCall | InlinedCall


def _has_openmp_line(node: Base, lines: Sequence[str]) -> bool:
    """Check the original lines from the header through the END statement."""
    first, last = read_line_span(node)
    return any(OPENMP_ONLY_LINE.match(line) for line in lines[first - 1 : last])


class _Callee:
    """
    What a routine looks like to a caller that takes its statements; ``reason``
    says why it cannot.
    """

    scope: Routine
    reason: str | None

    # The names of the dummy arguments, in their order.
    dummies: list[str]

    # What the routine itself declares, by name.
    declared: dict[str, Declaration]

    # The names its statements may change: the variables they assign to as a
    # whole or count a loop with, and all that they pass to a call.
    assigned: set[str]

    # Locals a statement can write besides a plain assignment.
    kept: set[str]

    # The type spec of each local, such as ``INTEGER``, by the local's name.
    locals: dict[str, str]

    # Span of each construct name by line, such as rows in rows: do i = 1, n.
    construct_positions: dict[int, tuple[int, int]]

    # The names that its statements, the bounds of its array dummies and the
    # type specs of its locals take from where the callee stands: its
    # module's, its host's, or those of intrinsic functions.
    free: set[str]

    execution: Base | None

    def __init__(self, scope: Routine, modules: Modules, lines: Sequence[str]):
        self.scope, self.reason = scope, None

        # What a routine that cannot be taken in has: no dummies, declarations,
        # changes or locals.
        (
            self.dummies,
            self.declared,
            self.assigned,
            self.kept,
            self.locals,
        ) = (
            [],
            {},
            set(),
            set(),
            {},
        )
        self.free: set[str] = set()
        self.construct_positions = {}

        # Arrays whose own bounds the statements need.
        self.inquiries: set[str] = set()

        # Constructs can hide names in an actual argument or in a value
        # substituted for a local.
        # BLOCKs need the resolver for USE statements.
        self.inner_scopes: list[_ConstructNames] = []
        self.blocks: list[Base] = []
        self.local_values: set[str] = set()

        node = scope.node
        self.execution = find_part(node, "Execution_Part")
        if _has_openmp_line(node, lines):
            self.reason = "the callee has an OpenMP-only line"
            return

        statement = find_part(node, "Subroutine_Stmt")
        if statement is None or self.execution is None:
            self.reason = "it is not a subroutine with statements"
            return

        self.dummies = list(list_dummy_names(node))
        self.declared = read_declarations(node)

        kinds = {
            kind_of(item)
            for item in list_children(find_part(node, "Specification_Part"))
        }
        if find_part(node, "Internal_Subprogram_Part") is not None or kinds - {
            "Type_Declaration_Stmt",
            "Contiguous_Stmt",
            "Comment",
            "Implicit_Part",
        }:
            self.reason = "it has more than declarations and statements"
            return

        passing = read_passing(node)
        for name, found in self.declared.items():
            if name in passing:
                if found.bounds is None and not passing[name].is_fixed():
                    self.reason = (
                        f"its scalar argument {name} is not INTENT(IN)"
                    )
            elif (
                found.bounds is not None
                or found.initialized
                or found.attributes.replace(",", "").strip()
            ):
                self.reason = f"its local {name} is more than a plain scalar"

        if set(self.dummies) - set(self.declared):
            self.reason = "it does not declare all its arguments"

        jumps = list_jumps(self.execution)
        if isinstance(jumps, UnknownPart):
            self.reason = f"control may leave it at an unknown place: {jumps}"
        else:
            for jump in jumps:
                # An EXIT or a CYCLE without a name goes on in a loop of the
                # callee's own, wherever its statements stand.
                if jump.target is None or jump.names_construct():
                    self.reason = f"it has a {jump.kind.value} statement" + (
                        " that names a loop" if jump.target is not None else ""
                    )

        assigned: set[str] = set()
        passed: set[str] = set()
        constructs: dict[int, str] = {}
        for item in walk(self.execution):
            kind = kind_of(item)
            opening = get_construct_name(item)
            if opening:
                constructs[id(get_parent(item))] = opening.lower()

            # END TYPE in a BLOCK can also have a trailing name.
            trailing = find_trailing_name(item)
            if opening or (
                trailing is not None and id(get_parent(item)) in constructs
            ):
                first, last = read_line_span(item)
                index = (first if opening else last) - 1
                name = opening or str(trailing)
                pattern = compile_name_pattern(
                    name, r"(?=\s*:)" if opening else r"(?=\s*$)"
                )
                match = pattern.search(read_code(lines[index]))
                if match is None or shares_lines(lines[first - 1 : last]):
                    self.reason = f"cannot locate the construct name {name}"
                else:
                    self.construct_positions[index] = match.span()

            if kind in {
                "Intrinsic_Function_Reference",
                "Part_Ref",
                "Function_Reference",
            } and get_reference_name(item) in {"lbound", "ubound"}:
                self.inquiries.update(
                    str(value).lower()
                    for argument in list_actual_arguments(item)
                    if kind_of(value := get_actual_value(argument)) == "Name"
                )

            if getattr(getattr(item, "item", None), "label", None) is not None:
                self.reason = "it has a labelled statement"

            if kind == "Block_Construct":
                self.blocks.append(item)
            elif kind in {"Data_Component_Def_Stmt", "Proc_Component_Def_Stmt"}:
                # A component has no leading % where the type declares it.
                for name in list_declared_names(item):
                    if name in self.declared:
                        self.reason = (
                            f"a BLOCK in the callee declares component {name}"
                        )
            elif (inner := _find_construct_names(item)) is not None:
                self.inner_scopes.append(inner)

            if kind == "Assignment_Stmt":
                target = get_assignment_target(item)
                if kind_of(target) == "Name":
                    name = str(target).lower()
                    assigned.add(name)
                    if name in self.declared and name not in self.dummies:
                        self.local_values.update(
                            list_referenced_names(get_assignment_value(item))
                        )

            if (
                kind == "Nonlabel_Do_Stmt"
                and (variable := find_do_variable(item)) is not None
            ):
                assigned.add(variable)

            if kind == "Call_Stmt":
                # What a call changes is not visible here; the arguments could
                # be the dummies.
                passed.update(list_names_in(item.items[1]))

        assigned |= passed
        self.assigned = assigned

        scalar_dummies = {
            name
            for name in self.dummies
            if (found := self.declared.get(name)) is None
            or found.bounds is None
        }
        if self.reason is None and scalar_dummies & assigned:
            self.reason = "it changes a scalar argument"

        self.locals = {
            name: found.dtype
            for name, found in self.declared.items()
            if name not in self.dummies
        }

        if self.locals and not self.reason:
            scopes = Scopes(scope, Names(scope, modules))
            self.kept = _list_kept_locals(self.execution, scopes)

        # The bounds of an array dummy are read in the caller's names, and the
        # type spec of a local stands in the caller's declaration of it.
        declaration_names = {
            *(
                name.lower()
                for found in self.declared.values()
                for name in _BOUND_NAME.findall(found.bounds or "")
            ),
            *(
                name
                for type_spec in self.locals.values()
                for name in _list_selector_names(type_spec)
            ),
        }

        self.free = (
            {
                *list_referenced_names(self.execution),
                *declaration_names,
            }
            - set(self.dummies)
            - set(self.locals)
            - set(constructs.values())
        )


def _list_selector_names(type_spec: str) -> list[str]:
    """
    List the lower-case names in what a type spec selects, its kind, length or
    derived type: ``["rk"]`` for ``real(kind=rk)``, none for ``INTEGER``.

    A keyword is no name: ``real(kind=selected_real_kind(p=15))`` gives
    ``["selected_real_kind"]``.
    """
    _type, _, selector = type_spec.partition("(")
    return [
        name.lower()
        for name in _BOUND_NAME.findall(re.sub(r"\b\w+\s*=(?!=)", "", selector))
    ]


class _LowerBounds(NamedTuple):
    """The lower bounds of one axis in the caller's names."""

    dummy: str
    actual: str

    def needs_offset(self) -> bool:
        """Does a subscript of the dummy need adjusting in the caller?"""
        return normalize(self.dummy) != normalize(self.actual)


@dataclass
class _Placed:
    """
    Where the elements of an array dummy are: in ``base``, at its
    ``subscripts``.

    A subscript is the text the call gives, or None for a dimension that the
    dummy runs over; ``lowers`` holds, for each of those, the lower bound of
    the dummy and of the array there.

    For a dummy ``a(:)`` that gets ``u(:,j,k)``, where ``u`` is declared
    ``u(nx,ny,nz)``: ``base`` is ``u``, ``subscripts`` are
    ``[None, "j", "k"]`` and ``lowers`` is ``[("1", "1")]``.
    """

    base: str
    subscripts: list[str | None]
    lowers: list[_LowerBounds]


def _read_lower_bounds(
    name: str, declaration: Declaration, assumed: bool = False
) -> list[str] | None:
    """
    Read the lower bound of each dimension of a declared array.

    For ``a(0:n,m)`` it is ``["0", "1"]``. A lower bound that an allocatable
    or pointer array ``a(:)`` gets while the program runs is written
    ``lbound(a,1)``. Returns None for a scalar.

    With ``assumed`` the array is a dummy argument that takes its shape from
    its actual argument, such as ``a(:,0:)``: None is returned unless every
    extent is the actual's.
    """
    axes = declaration.axes
    if not axes:
        return None

    lowers: list[str] = []
    for axis, (lower, upper) in enumerate(axes, 1):
        if assumed and upper:
            return None

        if (
            not lower
            and not assumed
            and _DEFERRED_SHAPE.search(declaration.attributes)
        ):
            lower = f"lbound({name},{axis})"
        lowers.append(lower or "1")
    return lowers


def _place_dummy(
    dummy: str,
    actual: Base,
    declared: Mapping[str, Declaration],
    declaration: Declaration,
) -> _Placed:
    """
    Find where a dummy argument that takes its shape from ``actual`` has its
    elements.

    ``declared`` is what the caller's names stand for. ``declaration`` is the
    dummy's, with its bounds in the caller's names.

    Raises ``Unchanged`` where the call cannot say: where ``actual`` is
    neither a whole array nor whole lines of one, such as ``u(:,j,k)``, or
    where one of its subscripts names an array.
    """
    value = collapse_blanks(actual)
    refusal = (
        f"{value} is not a whole array declared with the bounds of {dummy}"
    )
    lowers = _read_lower_bounds(dummy, declaration, assumed=True)
    kind = kind_of(actual)
    if lowers is None or kind not in {"Name", "Part_Ref"}:
        raise Unchanged(refusal)

    base = str(actual if kind == "Name" else actual.items[0])
    mine = declared.get(base.lower())
    own = _read_lower_bounds(base, mine) if mine is not None else None
    if own is None:
        raise Unchanged(refusal)

    subscripts: list[str | None] = [None] * len(own)
    if kind == "Part_Ref":
        given = (
            list(getattr(actual.items[1], "items", (actual.items[1],)))
            if kind_of(actual.items[1]) == "Section_Subscript_List"
            else [actual.items[1]]
        )
        if len(given) != len(own):
            raise Unchanged(refusal)

        for axis, item in enumerate(given):
            if kind_of(item) == "Subscript_Triplet":
                if not is_whole_axis(item):
                    raise Unchanged(
                        f"{value} is less than whole lines of {base}"
                    )
            elif any(
                (found := declared.get(name)) is not None
                and found.bounds is not None
                for name in list_names_in(item)
            ):
                raise Unchanged(f"a subscript of {value} names an array")
            else:
                subscripts[axis] = collapse_blanks(item)

    slots = [axis for axis, item in enumerate(subscripts) if item is None]
    if len(slots) != len(lowers):
        raise Unchanged(refusal)

    return _Placed(
        base,
        subscripts,
        [
            _LowerBounds(lower, own[axis])
            for lower, axis in zip(lowers, slots, strict=True)
        ],
    )


def _find_keywords(plain: str) -> set[int]:
    """
    Find argument keywords such as the first i in ibits(i=i, pos=0, len=2).

    An I/O implied DO also has a comma before its counter in (i, i=1,n).
    Only an argument list has a name before its opening parenthesis.
    """
    keywords: set[int] = set()
    arguments: list[bool] = []
    for match in re.finditer(
        r"(?:(\w+)\s*)?\(|\)|(?<=[(,])\s*(\w+)\s*=(?![=>])", plain
    ):
        if match.group().endswith("("):
            arguments.append(match.group(1) is not None)
        elif match.group() == ")":
            arguments.pop()
        elif arguments and arguments[-1]:
            keywords.add(match.start(2))
    return keywords


def _substitute_names(
    lines: Sequence[str],
    mapping: Mapping[str, str],
    sections: Mapping[str, _Placed],
) -> list[str]:
    """Apply all edits to the callee's text so none sees another's result."""
    if not lines or not (mapping or sections):
        return list(lines)

    code = Code(lines)
    plain = code.read_plain()

    keywords = _find_keywords(plain)
    for match in NAME_NUMBER_OR_OPERATOR.finditer(plain):
        name = match.group().lower()
        if match.start() in keywords or code.follows_percent(match.start()):
            continue

        if name in mapping:
            code.change(match.start(), match.end(), mapping[name])
        elif name in sections:
            _resubscript(code, match, sections[name])
    return code.write_lines()


def _resubscript(code: Code, match: re.Match[str], placed: _Placed) -> None:
    """
    Write one reference to an array dummy as the elements it stands for.

    ``placed`` says where the elements of this dummy are. Where ``a``
    stands for ``u(:,j,k)``, ``a(i)`` becomes ``u(i, j, k)`` and ``a`` alone
    becomes ``u(:, j, k)``. Where the lower bound of ``a`` is 0 and that of
    ``u`` is 1, ``a(i)`` becomes ``u(i - (0) + (1), j, k)``.

    Raises ``Unchanged`` where a reference does not give a subscript for each
    dimension of the dummy.
    """
    dummy = match.group().lower()
    plain = match.string
    following = match.end()
    while following < len(plain) and plain[following].isspace():
        following += 1
    if plain[following : following + 1] != "(":
        subscripts = ", ".join(item or ":" for item in placed.subscripts)
        code.change(match.start(), match.end(), f"{placed.base}({subscripts})")
        return

    closing = code.find_closing(following)
    given = [
        (first + following + 1, last + following + 1)
        for first, last in find_top_level_parts(
            plain[following + 1 : closing], ","
        )
    ]
    if len(given) != len(placed.lowers):
        raise Unchanged(f"{dummy} is not given a subscript for each dimension")

    code.change(match.start(), match.end(), placed.base)
    for (first, last), bounds in zip(given, placed.lowers, strict=True):
        if not bounds.needs_offset():
            continue

        # Each bound of a section, and the subscript of an element,
        # moves with the lower bound.
        for start, stop in find_top_level_parts(plain[first:last], ":")[:2]:
            if plain[first + start : first + stop].strip():
                end = (
                    first
                    + start
                    + len(plain[first + start : first + stop].rstrip())
                )
                code.change(
                    end, end, f" - ({bounds.dummy}) + ({bounds.actual})"
                )

    # The subscripts the call gives stand where the array has them.
    order, position = 0, 0
    for item in placed.subscripts:
        if item is None:
            position += 1
            continue

        order += 1
        if position < len(given):
            code.change(
                given[position][0],
                given[position][0],
                item + ", ",
                order - len(placed.subscripts),
            )
        else:
            code.change(closing, closing, ", " + item, order)


def _list_kept_locals(execution: Base, scopes: Scopes) -> set[str]:
    """Keep assignments to locals written by READ, a call or another name."""
    changes = describe(execution, scopes).changes
    if isinstance(changes, UnknownPart):
        return set(list_names_in(execution))

    kept = set()
    for change in changes:
        name = scopes.find_standing_for(change.name, change.at).name
        if (
            name != change.name
            or change.kind is not ChangeKind.STORE
            or find_parent_of_kind(change.at, "Assignment_Stmt") is None
        ):
            kept.add(name)
    return kept


def _keeps_value(
    value: str, names: Names, dtype: str, changes: FollowedChanges
) -> bool:
    """
    Tell whether assigning ``value`` to an integer local of type ``dtype``
    leaves it as it is and the call cannot change it.

    It does when ``value`` is integer literals and scalars of the local's own
    type under + - * / and parentheses: substituted for the local, it then has
    the local's value.
    A name has the type that its declaration gives it where the callee's
    ``names`` mean it, a USE statement of the callee's module included.
    A real, a call, an element or another kind would lose the conversion of
    the assignment.
    """
    wanted = normalize(dtype)
    if not wanted.startswith("integer"):
        return False

    # A name takes the parenthesis that follows it, so that a call or an element
    # is no name the checks below find.
    for token in re.findall(r"[a-z_]\w*(?:\s*\()?|\d\w*|\S", value.lower()):
        if token[0].isdigit():
            if not token.isdigit():
                return False
        elif token[0].isalpha() or token[0] == "_":
            declared = None if token.endswith("(") else names.find(token)
            if (
                declared is None
                or declared.bounds is not None
                or normalize(declared.dtype) != wanted
                or may_change_variable(
                    changes,
                    names.find_variable(token),
                    any(names.read_aliasing([[token]])),
                )
            ):
                return False
        elif token not in "+-*/()":
            return False
    return True


def _substitute_locals(
    lines: Sequence[str],
    callee: _Callee,
    indent: str,
    names: Names,
    changes: FollowedChanges,
) -> tuple[list[str], set[str]]:
    """
    Replace locals that are assigned once, at the top, from values the
    statements leave alone.

    With the integer local ``last`` of the callee,

        last = n-1
        do i = 1, last

    becomes ``do i = 1, (n-1)``.

    Returns the lines without those assignments, indented by ``indent`` in
    place of the indentation they share, and the names of the locals
    replaced. Resolve the names of the callee against what the call
    changes, including changes by routines it calls.
    """
    code = [read_code(line) for line in lines]
    base = min(
        (len(line) - len(line.lstrip()) for line in code if line.strip()),
        default=0,
    )
    replaced: dict[str, str] = {}
    kept: list[str] = []
    depth = 0
    for index, line in enumerate(code):
        # Only a statement outside every construct runs each time; folding
        # leaves branch bodies indented.
        statement = line.strip().lower()
        closes = bool(
            re.match(r"end\s*(if|do|select|block|where|associate)\b", statement)
        )
        opens = bool(
            re.match(
                r"(\w+\s*:\s*)?(do\b|select\b|block\b|associate\b|where\s*\(.*\)\s*$)",
                statement,
            )
            or re.match(r"(\w+\s*:\s*)?if\s*\(.*\)\s*then$", statement)
        )
        depth -= closes
        match = re.match(r"\s*([A-Za-z]\w*)\s*=(?!=)\s*(.+?)\s*$", line)
        name = match.group(1).lower() if match else None
        if (
            match
            and depth == 0
            and name in callee.locals
            and name not in callee.kept
            and _keeps_value(
                match.group(2), names, callee.locals[name], changes
            )
            and sum(
                bool(compile_name_pattern(name, r"\s*=(?!=)").search(other))
                for other in code
            )
            == 1
            and not any(
                compile_name_pattern(name).search(other)
                for other in code[:index]
            )
            and not {
                item.lower()
                for item in re.findall(r"[A-Za-z]\w*", match.group(2))
            }
            & (callee.assigned | callee.kept)
        ):
            value = match.group(2)
            replaced[name] = (
                value if re.fullmatch(r"\w+", value) else f"({value})"
            )
        else:
            kept.append(lines[index])
        depth += opens

    kept = _substitute_names(kept, replaced, {})
    return [
        indent + line[base:] if line.strip() else line for line in kept
    ], set(replaced)


class _Arguments(NamedTuple):
    """
    What a call gives a callee.

    ``mapping`` is the text each dummy is written as, ``sections`` where
    the elements of a dummy are that takes its shape from its argument, and
    ``facts`` the conditions that hold of the scalar dummies which get an
    integer constant.
    """

    mapping: dict[str, str]
    sections: dict[str, _Placed]
    facts: list[str]


def _parenthesize_argument(value: str) -> str:
    """
    Write an actual argument as it may stand for its dummy in an expression:
    ``n`` and ``1.5`` as they are, ``n + 1`` as ``(n + 1)``.
    """
    return value if re.fullmatch(r"[\w.+-]+", value) else f"({value})"


def _read_argument_declarations(
    arguments: Sequence[Base], chain: Sequence[Base], modules: Modules
) -> dict[str, Declaration]:
    """Find declarations of the caller's arrays and their subscripts."""
    declared: dict[str, Declaration] = {}
    for name in set(list_names_in(arguments)):
        found = modules.resolver.find_declared(chain, name)
        if found is None:
            continue

        scope = modules.read_declaring(found)
        declaration = scope.variables.get(found.name)
        if declaration is None:
            continue

        # A bound from another module or BLOCK may name something else here.
        # Deferred bounds are known only at run time.
        if (
            (
                found.module is not None
                or kind_of(found.node) == "Block_Construct"
            )
            and declaration.bounds is not None
            and read_constant_bounds(declaration) is None
        ):
            raise Unchanged(f"the bounds of {name} are not literals")

        declared[name] = declaration
    return declared


def _check_argument_values(
    call: Base,
    arguments: Sequence[Base],
    caller: Routine,
    summaries: ChangeSummaries,
) -> FollowedChanges:
    """Check arguments and return what the call may change."""
    scopes = Scopes(caller, Names(caller, summaries.modules))
    changes = summaries.list_statement_changes(call, scopes)
    for actual in arguments:
        if kind_of(actual) == "Name":
            continue

        if summaries.list_functions(actual, scopes) != frozenset():
            raise Unchanged(
                f"the argument {collapse_blanks(actual)} may call a function"
            )

        for read, reference in list_referenced_variables(actual, scopes):
            # For an element or a section, it is the subscripts that need
            # their values at the call.
            # The array itself can change.
            if reference is actual and kind_of(actual) == "Part_Ref":
                continue
            if not isinstance(read, Change):
                if (
                    changes.stores_aliased or changes.reasons
                ) and summaries.may_return_pointer(read, scopes):
                    raise Unchanged(
                        f"the argument {collapse_blanks(actual)} may read a changed pointer target"
                    )
                continue

            # A BLOCK local with no SAVE is omitted from summaries, even
            # when the call writes it through a different argument.
            variable = find_variable_at(read.name, read.at, scopes)
            if not isinstance(variable, Variable) or may_change_variable(
                changes,
                variable,
                scopes.may_designate_pointer(reference, actual)
                or scopes.may_designate_target(reference, actual),
            ):
                raise Unchanged(
                    f"the statements change what the argument {collapse_blanks(actual)} names"
                )

    return changes


def _check_dummy_bounds(dummy: str, callee: _Callee) -> None:
    """
    Reject lower bounds that name another array dummy.

    Only scalar dummies are substituted in the bounds.
    Before comparing bounds, check the original names: idx(1) may name
    different arrays in the caller and callee.
    """
    for axis in callee.declared[dummy].axes or ():
        for word in _BOUND_NAME.findall(axis.lower):
            name = word.lower()
            if name in callee.dummies and callee.declared[name].bounds:
                raise Unchanged(
                    f"a lower bound of {dummy} names the array dummy {name}"
                )


def _bind_arguments(
    arguments: Sequence[Base],
    callee: _Callee,
    declared: Mapping[str, Declaration],
) -> _Arguments:
    """
    Find what the arguments of a call are in the callee's statements.

    ``arguments`` are the actual arguments, one for each dummy of ``callee``
    in their order, and ``declared`` is what the caller's names stand for.
    The bounds of an array dummy may name scalar dummies: they are read in
    the caller's names, with each scalar dummy as the call gives it.

    Raises ``Unchanged`` where an argument cannot stand for its dummy.
    """
    given = _Arguments({}, {}, [])
    scalars = {
        dummy: _parenthesize_argument(collapse_blanks(actual))
        for dummy, actual in zip(callee.dummies, arguments, strict=True)
        if callee.declared[dummy].bounds is None
    }
    for dummy, actual in zip(callee.dummies, arguments, strict=True):
        declaration = callee.declared[dummy]
        if declaration.bounds is not None:
            _check_dummy_bounds(dummy, callee)
            (written,) = _substitute_names([declaration.bounds], scalars, {})
            declaration = replace(declaration, bounds=written.rstrip("\n"))
        bounds = declaration.bounds
        value = collapse_blanks(actual)
        if bounds is not None:
            mine = declared.get(value.lower())
            if (
                kind_of(actual) == "Name"
                and mine is not None
                and normalize(mine.bounds or "") == normalize(bounds)
            ):
                given.mapping[dummy] = value
                continue

            placed = _place_dummy(dummy, actual, declared, declaration)
            if kind_of(actual) == "Name" and not any(
                bounds.needs_offset() for bounds in placed.lowers
            ):
                # The whole array, with the dummy's lower bounds: every
                # reference means the same.
                given.mapping[dummy] = value
            elif dummy in callee.inquiries:
                raise Unchanged(f"the bounds of {dummy} are asked for")
            else:
                given.sections[dummy] = placed
        elif kind_of(actual) == "Name" and value.lower() in callee.assigned:
            raise Unchanged(
                f"the statements change what the argument {value} names"
            )
        else:
            given.mapping[dummy] = _parenthesize_argument(value)
            if INTEGER_LITERAL.match(value):
                given.facts.append(f"{dummy} == {value}")
    return given


def _list_construct_names(text: str, others: Sequence[str]) -> Iterator[str]:
    """Yield names absent from the caller and every module a USE can name."""
    pattern = re.compile(rf"\b{Prefix.INLINED}\d+\b")
    taken: set[str] = set()
    for source in (text, *others):
        taken.update(pattern.findall(source.lower()))
        if "&" not in source:
            continue
        variants = [source]
        if "!$" in source:
            lines = source.splitlines(keepends=True)
            variants.append("".join(map(uncomment_openmp_line, lines)))
        for variant in variants:
            taken.update(pattern.findall(join_split_words(variant).lower()))

    for number in count(1):
        name = f"{Prefix.INLINED}{number}"
        if name not in taken:
            yield name


class _Taken(NamedTuple):
    """
    The statements of a callee as a caller takes them in, and the declarations
    of the locals they keep.
    """

    lines: list[str]
    declarations: list[str]


def _write_statements(
    callee: _Callee,
    given: _Arguments,
    number: int,
    constructs: Iterator[str],
    indent: str,
    lines: Sequence[str],
    constants: IntegerConstants,
    modules: Modules,
    changes: FollowedChanges,
) -> _Taken:
    """
    Write the statements of a callee for one call, the ``number``-th inlined.

    ``given`` is what the call gives the callee, ``indent`` the indentation
    of the call and ``lines`` the lines of the source. A local ``x`` that the
    statements keep is called ``fort_inl3_x`` for the number 3.
    ``constructs`` numbers construct names separately from locals.
    ``modules`` are those of the project's sources.

    Raises ``Unchanged`` where the statements cannot be written for the call,
    and ValueError where what the call's constants decide cannot be folded
    away.
    """
    execution = require_part(callee.scope.node, "Execution_Part")

    # A construct named do also has DO as a keyword on the same line.
    # Rename only the construct before folding can move or drop its lines.
    if callee.construct_positions:
        renamed = list(lines)
        replacements: dict[str, str] = {}
        for index, (start, stop) in callee.construct_positions.items():
            line = lines[index]
            name = line[start:stop].lower()
            if name not in replacements:
                replacements[name] = next(constructs)
            renamed[index] = line[:start] + replacements[name] + line[stop:]
        lines = renamed

    known = constants.find_values(callee.scope)
    if given.facts:
        folder = Folder(lines, Conditions(given.facts, known))
        body_lines = folder.fold(list(execution.content))
    else:
        start, stop = read_line_span(execution)
        body_lines = list(lines[start - 1 : stop])

    # The caller is a selected routine: what it takes in runs serially like its
    # own statements.
    serialize_openmp(body_lines, 0, len(body_lines))

    body_lines, gone = _substitute_locals(
        body_lines, callee, indent, Names(callee.scope, modules), changes
    )
    fresh = {
        name: f"{Prefix.INLINED}{number}_{name}"
        for name in callee.locals
        if name not in gone
    }
    used = {
        name
        for name in fresh
        if any(compile_name_pattern(name).search(line) for line in body_lines)
    }
    body_lines = _substitute_names(
        body_lines,
        {**fresh, **given.mapping},
        given.sections,
    )

    return _Taken(
        body_lines,
        [f"{callee.locals[name]} :: {fresh[name]}" for name in sorted(used)],
    )


def _keeps_nest_on_host(
    call: Base,
    arguments: Sequence[Actual],
    target: Routine,
    scope: Routine,
    lines: Sequence[str],
    constants: IntegerConstants,
) -> bool:
    """
    Check whether a call of ``scope`` keeps its nest on the host, so that it is
    replaced unasked.

    It does where it stands in a counted loop, calls an internal routine of
    ``scope`` or of its host, and passes a section of an array for a dummy that
    takes its shape from it, or an array of ``scope``'s whose size the run
    decides and which a loop around the call makes private.

    ``target`` is the routine called and ``arguments`` are the actual arguments
    of the call, each with its dummy argument.
    """
    if not target.is_internal() or target.node is scope.node:
        return False

    loops = [
        loop
        for node in walk_ancestors(call)
        if (loop := Loop.match(node)) is not None
    ]
    if not any(loop.variable is not None for loop in loops):
        return False

    private = {
        name
        for loop in loops
        for name in read_private_names(
            read_comment(lines[read_line_span(loop.statement)[1] - 1])
        )
    }
    dummies, own, caller_dummies = (
        read_declarations(target.node),
        read_declarations(scope.node),
        list_dummy_names(scope.node),
    )

    # A bound that names nothing but constants that the caller sees is the
    # source's.
    known = constants.find_values(scope)
    for actual, dummy in arguments:
        if dummy is None:
            continue

        kind = kind_of(actual)
        if (
            kind == "Part_Ref"
            and (declared := dummies.get(dummy)) is not None
            and _read_lower_bounds(dummy, declared, assumed=True) is not None
            and any(
                kind_of(item) == "Subscript_Triplet"
                for item in list_subscripts(actual)
            )
        ):
            return True

        name = str(actual).lower() if kind == "Name" else ""
        mine = (
            own.get(name)
            if name in private and name not in caller_dummies
            else None
        )
        if (
            mine is not None
            and mine.bounds is not None
            and not mine.attributes.replace(",", "").strip()
            and not mine.initialized
            and any(
                item.lower() not in known
                for item in _BOUND_NAME.findall(mine.bounds)
            )
        ):
            return True
    return False


class _ConstructNames(NamedTuple):
    """The names given by a construct in the statements it encloses."""

    description: str
    names: list[str]


def _find_construct_names(node: Base) -> _ConstructNames | None:
    """Find associate names and indices that have no declaration."""
    kind = kind_of(node)
    if kind in ASSOCIATION_HEADERS:
        label = kind.removesuffix("_Construct").replace("_", " ").upper()
        article = "an" if label == "ASSOCIATE" else "a"
        return _ConstructNames(
            f"{article} {label} construct", list_associate_names(node)
        )
    if kind == "Ac_Implied_Do":
        header, description = node, "an implied DO construct"
    elif kind in {"Forall_Stmt", "Forall_Construct_Stmt"}:
        header = require_part(node, "Forall_Header")
        description = "a FORALL construct"
    elif kind.endswith("Do_Construct"):
        opening = find_part(node, "Nonlabel_Do_Stmt") or find_part(
            node, "Label_Do_Stmt"
        )
        header = find_part(find_part(opening, "Loop_Control"), "Forall_Header")
        if header is None:
            return None
        description = "a DO CONCURRENT construct"
    else:
        return None

    return _ConstructNames(
        description,
        [str(index).lower() for index in read_index_scope(header).indices],
    )


def _check_construct_names(
    callee: _Callee, call: Base, arguments: Sequence[Base], resolver: Resolver
) -> None:
    """Check for capture around the call and in the copied statements."""
    # An array passed under an associate name may have other bounds than
    # the hidden array whose declaration the resolver finds.
    around = callee.free.copy()
    inside = callee.local_values.union(callee.declared)
    for dummy, actual in zip(callee.dummies, arguments, strict=True):
        names = set(list_referenced_names(actual))
        inside.update(names)
        if callee.declared[dummy].bounds is not None:
            around.update(names)

    _check_scopes(callee, call, resolver, around, inside)


def _reads_elements(bound: str, array: str, names: Names) -> bool:
    """Tell whether a bound may read values of the array's elements."""
    try:
        expression = parse_alone(Fortran2003.Expr, bound)
    except NoMatchError:
        return True

    # A change of idx(1) cannot affect size(idx) or lbound(idx, 1).
    inquiries = {
        name for name in ARRAY_INQUIRIES if names.find_meaning(name) is None
    }
    inquired = collect_inquired_arguments(expression, inquiries)
    return any(
        kind_of(item) in {"Name", "Intrinsic_Name"}
        and str(item).lower() == array
        and id(item) not in inquired
        for item in walk(expression)
    )


def _check_section_bounds(
    callee: _Callee,
    call: Base,
    given: _Arguments,
    names: Names,
    changes: FollowedChanges,
) -> None:
    """Check names in the offsets that adjust each subscript."""
    offsets: set[str] = set()
    for section in given.sections.values():
        for pair in section.lowers:
            if pair.needs_offset():
                offsets.update(pair)

    bounds = {
        name.lower() for bound in offsets for name in _BOUND_NAME.findall(bound)
    }
    if not bounds:
        return

    resolver = names.resolver

    # A caller's array can be declared outside a BLOCK around the call.
    for block in (
        node
        for node in walk_ancestors(call)
        if kind_of(node) == "Block_Construct"
    ):
        for name in sorted(bounds):
            if resolver.find_meaning([block], name) is not None:
                raise Unchanged(
                    f"a BLOCK construct around the call names {name}"
                )
    _check_scopes(callee, call, resolver, bounds, bounds)

    # A write through an ordinary assumed-shape dummy can change elements
    # of its actual argument, but cannot reallocate it or retarget it.
    assumed_shape = {
        section.base.lower()
        for dummy, section in given.sections.items()
        if not _DEFERRED_SHAPE.search(callee.declared[dummy].attributes)
    }

    # A declared bound is evaluated on entry.
    # An offset written into each subscript reads it again.
    for name in sorted(bounds):
        found = names.find_meaning(name)
        if not isinstance(found, Declared):
            continue

        # A separate POINTER or ALLOCATABLE statement also gives shape.
        scope = names.modules.read_declaring(found)
        if found.name in scope.not_variables:
            continue

        if may_change_variable(
            changes,
            names.find_variable(name),
            any(names.read_aliasing([[name]])),
        ) and (
            found.name not in scope.arrays
            or (
                name not in assumed_shape
                and found.name in scope.allocatables | scope.pointers
            )
            or any(_reads_elements(bound, name, names) for bound in offsets)
        ):
            raise Unchanged(
                f"the statements may change {name} in a lower bound"
            )


def _check_scopes(
    callee: _Callee,
    call: Base,
    resolver: Resolver,
    around: set[str],
    inside: set[str],
) -> None:
    """Check names around the call and inside the callee respectively."""
    for node in walk_ancestors(call):
        if (scope := _find_construct_names(node)) is not None:
            for name in scope.names:
                if name in around:
                    raise Unchanged(
                        f"{scope.description} around the call names {name}"
                    )

    # A construct can also hide a dummy or local itself, which text
    # substitution would rename along with the construct's own variable.
    for scope in callee.inner_scopes:
        for name in scope.names:
            if name in inside:
                raise Unchanged(
                    f"{scope.description} in the callee names {name}"
                )

    for block in callee.blocks:
        for name in sorted(inside):
            if resolver.find_meaning([block], name) is not None:
                raise Unchanged(f"a BLOCK construct in the callee names {name}")


def _check_names_keep_meaning(
    callee: _Callee, call: Base, caller: Routine, resolver: Resolver
) -> None:
    """
    Refuse a call where a name that the callee takes from where it stands
    (see ``_Callee.free``) means something else where the call stands, or
    something that the sources do not show.

    The scopes around the call that the callee does not stand in, BLOCK
    constructs, the caller and a host routine of it, may name the name:
    declare it, have it in their **Header**, write a routine of it, or bring it
    by a USE statement (see ``resolver.Resolver.find_meaning``).
    Only a USE statement that brings the entity that the callee means leaves
    the name as it is.
    A local of the callee that implicit typing declares is refused too: where
    the call stands, it would be a variable of the caller.
    In::

        module config
          integer, parameter :: flag = 2
        contains
          subroutine step(v)
            ...
            v(1) = flag
          end subroutine
          subroutine run(v)
            use unrelated, only: flag
            ...

    ``flag`` in ``run`` is the constant of ``unrelated``, not that of
    ``config`` that ``step`` means.
    """
    # The callee's hosts are its module, or a host routine and its module.
    around = [
        node
        for node in caller.list_scopes_at(call)
        if all(node is not host for host in callee.scope.hosts)
    ]

    for name in sorted(callee.free):
        # A name that no scope of the callee names and that its statements
        # change is a local that IMPLICIT typing declares.
        if (
            name in callee.assigned
            and resolver.find_meaning(callee.scope.chain, name) is None
        ):
            raise Unchanged(f"its local {name} has no type declaration")

        found = resolver.find_meaning(around, name)
        if found is None:
            continue
        if found is UNKNOWN:
            raise Unchanged(
                f"the sources do not show what {name} means in the caller"
            )
        if found.node is caller.node:
            raise Unchanged(f"the caller names {name} itself")
        if found.node is not None and kind_of(found.node) == "Block_Construct":
            raise Unchanged(f"a BLOCK construct around the call names {name}")
        if found.module is None:
            raise Unchanged(f"the caller's host names {name} itself")
        if found != resolver.find_meaning(callee.scope.chain, name):
            raise Unchanged(f"the caller brings {name} from {found.module}")


def inline_calls(
    text: str,
    callers: RoutinePatterns,
    callees: Iterable[str],
    constants: IntegerConstants = NO_CONSTANTS,
    others: Sequence[str] = (),
    *,
    summaries: ChangeSummaries | None = None,
) -> tuple[str, list[InlineRecord]]:
    """
    Replace calls to ``callees`` in the routines matching ``callers`` by the
    callees' statements.

    Both are ``module::name`` values or globs of them. A call that keeps its
    nest on the host is replaced too, named or not (see the module's
    description). ``constants`` are the integer named constants of the sources
    (see ``named_constants.collect_integer_constants``), for folding the
    branches a constant argument decides and for telling the arrays of run-time
    size. ``others`` are the texts of the project's other sources, which hold
    the modules that USE statements may bring names from.
    Pass ``summaries`` to share change summaries across the project.

    Returns the new text and one record per call: ``caller``, ``callee``,
    ``line`` and either ``inlined`` or the ``reason`` the call stays.
    """
    inlined = Selected.make(callees)
    rewrite = Rewrite.begin(text, callers)
    if rewrite is None:
        return text, []

    lines, edits = rewrite.lines, rewrite.edits
    if summaries is None:
        summaries = summarize_changes([text, *others])

    # Read the scopes that an OpenMP build sees.
    # Edit the original lines so conditional statements keep their sentinels.
    source = uncomment_openmp_lines(text)
    reading = rewrite if source == text else Rewrite(source, rewrite.selected)

    summaries = summaries.with_openmp

    # A bare USE of a module outside the sources may hide any name here.
    # Only the change summaries restrict it to the names of outside code.
    modules = Modules(Resolver(summaries.modules.find_module))
    if summaries.compiles_openmp:
        constants = IntegerConstants(modules.resolver)

    routines = {
        scope.qualified: scope for scope in list_accepted_routines(reading.tree)
    }
    looked_at: dict[str, _Callee] = {}
    records: list[InlineRecord] = []
    numbers = Numbered(Prefix.INLINED)
    constructs = _list_construct_names(text, others)
    for scope, execution in reading.list_routines():
        if scope.qualified in inlined:
            continue

        outer = scope.hosts[0] if scope.is_internal() else scope.node
        conditional = reading is not rewrite and _has_openmp_line(outer, lines)
        added: list[str] = []
        for call in walk(execution):
            if kind_of(call) != "Call_Stmt":
                continue

            written = read_called_name(call)
            if written is None:
                continue

            name = written.lower()
            target = find_local_candidate(scope, name, routines)
            if target is None:
                continue

            arguments = list_actual_arguments(call)
            pairing = pair_arguments(list_dummy_names(target.node), arguments)
            if target.qualified not in inlined and not _keeps_nest_on_host(
                call, pairing.actuals, target, scope, lines, constants
            ):
                continue

            callee = looked_at.get(target.qualified)
            if callee is None:
                callee = looked_at[target.qualified] = _Callee(
                    target, modules, lines
                )

            # A call in an IF statement stands on the lines of the IF statement.
            first, last = read_line_span(find_statement_of(call))
            record: _CallPlace = {
                "caller": scope.qualified,
                "callee": callee.scope.qualified,
                "line": first,
            }
            try:
                refusal = find_reason_in_caller(
                    scope, call, name, target, modules.resolver
                )
                if refusal is not None:
                    raise Unchanged(refusal)

                if callee.reason is not None:
                    raise Unchanged(callee.reason)

                if (
                    not re.match(r"(?i)\s*call\b", lines[first - 1])
                    or read_code(lines[last - 1]).rstrip()[-1:] != ")"
                ):
                    raise Unchanged("the call is not a statement of its own")

                if (
                    pairing.misplaced is not None
                    or pairing.missing
                    or any(get_keyword(item) is not None for item in arguments)
                ):
                    raise Unchanged(
                        "the arguments are not all given, by position"
                    )

                _check_construct_names(
                    callee, call, arguments, modules.resolver
                )
                declared = _read_argument_declarations(
                    arguments, scope.list_scopes_at(call), modules
                )
                given = _bind_arguments(arguments, callee, declared)
                changes = _check_argument_values(
                    call, arguments, scope, summaries
                )

                if given.sections:
                    _check_section_bounds(
                        callee, call, given, Names(scope, modules), changes
                    )

                _check_names_keep_meaning(callee, call, scope, modules.resolver)

                taken = _write_statements(
                    callee,
                    given,
                    numbers.next,
                    constructs,
                    read_indent(lines[first - 1]),
                    lines,
                    constants,
                    modules,
                    changes,
                )
            except (Unchanged, ValueError) as reason:
                explanation = str(reason)
                if conditional and explanation != callee.reason:
                    explanation += " (including OpenMP-only lines)"
                records.append({**record, "reason": explanation})
                continue

            numbers.take()
            added += taken.declarations
            edits.append(Edit(first, last, taken.lines))
            records.append({**record, "inlined": True})
        rewrite.declare(scope.node, added)
    return rewrite.write_result(), records
