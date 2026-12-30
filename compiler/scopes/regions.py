"""
Outline source-proven numerical loops without moving their owning storage.

This module constructs a numerical candidate, not a placement decision. The
ordinary frontend must still prove numerical legality. Allocation guards and
saved declarations remain in the original routine; only the reached loop is
borrowed through ordinary array arguments and explicit original lower bounds.
"""

from __future__ import annotations

import copy
import math
import re
from collections import ChainMap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import chain, product
from pathlib import Path
from typing import Any, NamedTuple, TypeGuard

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.driver.options import IndependentLoop
from compiler.frontend.component_bindings import (
    find_assumed_rank_reference,
    find_component_access,
    find_references,
    find_source_scope,
    is_owned_array,
)
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    KEYWORD_ARGUMENTS,
    find_parent_begun_by,
    find_part,
    get_actual_value,
    get_argument_list,
    get_first_line,
    get_item_span,
    get_reference_name,
    get_result_name,
    kind_of,
    list_actual_arguments,
    list_children,
    list_reference_parts,
    parse_alone,
    parse_fortran,
    read_base_name,
    require_part,
    walk_ancestors,
    walk_parent_pairs,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.integers import INTEGER_MAX, fits_integer
from compiler.scopes.constant_parameters import (
    ConstantParameters,
    outline_constants,
)
from compiler.scopes.helper_closure import (
    collect_helper_closure,
    is_handed_on,
    is_host_only,
    is_intrinsic_shadowed,
    read_helper_lower,
    resolve_helper_actuals,
)
from compiler.scopes.line_maps import (
    LineMap,
    carry_line_map,
    map_printed_lines,
)
from compiler.scopes.liveness import (
    collect_upward_reads,
    find_upward_reads,
    write_loop_control,
)
from compiler.scopes.numerical import (
    ARRAY_INQUIRIES,
    DEFAULT_INTEGER,
    DEFAULT_LOGICAL,
    GUARD_KIND,
    LASTING,
    LOGICAL_TYPES,
    NUMERIC_TYPES,
    REACHABLE,
    UNCERTAIN,
    DummyArgument,
    evaluate_constant_bounds,
    write_constant_shape,
)
from compiler.scopes.region_rewrite import (
    ELEMENT_REFERENCES,
    FOLDED_INTRINSICS,
    Interface,
    Rewriter,
    Valued,
    ValuedElement,
    WrittenLines,
    has_logical_words,
    is_element_count,
    is_logical_field,
    write_type_spec,
)
from compiler.scopes.resident_records import EntryNestsRecord, ResourceRecord
from compiler.scopes.resident_syntax import ARITHMETIC, GENERATED
from compiler.scopes.segments import (
    GROUP_CONSTRUCTS,
    IF_BRANCHES,
    INDEPENDENT_MARKER,
    SEQUENCE_CONSTRUCTS,
    Group,
    count_collapsed_loops,
    group_nodes,
    list_loop_body,
    read_directive,
    read_loop_iterator,
    read_private_names,
    read_statement_span,
    wrap_fortran_lines,
)

__all__ = [
    "EntryNestsExtraction",
    "ListChosenByHelper",
    "OwnerChosenInside",
    "extract_entry_nests",
    "is_host_only",
]

# The most elements of a short array that comes to an entry as values.
_VALUED_ELEMENTS = 16

# The most variables an entry captures.
_CAPTURES = 64

# The module of an entry is named by this prefix and the first digits of the
# entry nests' identity, such as ``fort_inline_0123456789ab``.
_MODULE_PREFIX = "fort_inline_"
_IDENTITY_DIGITS = 12

# The name of an entry in its module: every entry has the same.
_ENTRY = "region"

# The prefix of the name an entry has for a field of an object.
# A number follows this prefix and the next three, as in
# ``fort_region_field_3``.
_FIELD_PREFIX = "fort_region_field_"

# The prefix for an element of a short array that is given as a value.
_VALUE_PREFIX = "fort_region_value_"

# The prefix for a constant that is given as a value.
_PARAMETER_PREFIX = "fort_region_parameter_"

# The prefix for a variable whose name another one that the entry is given has,
# such as an array of one module that a USE renamed beside one of the name from
# another module.
_CAPTURE_PREFIX = "fort_region_capture_"

# The prefix for the lower bound of an axis of an array.
# The array's name in the entry and the number of the axis follow, as in
# ``fort_region_lb_a_1``.
_LOWER_BOUND_PREFIX = "fort_region_lb_"

# The prefix for the copy of a helper, which a number follows, as in
# ``fort_helper_0``.
_HELPER_PREFIX = "fort_helper_"

# The issue of a specification that entry nests can live with: the routine
# defines a derived type.
_DERIVED_TYPE_ISSUE = "specification effect unavailable: Derived_Type_Def"

# The refusal of loops that are, or may be, only a part of an OpenMP region.
_WHOLE_OPENMP_REGION = (
    "inline OpenMP association requires its complete original source region"
)

# The intrinsic functions that go through the elements of an array.
_VECTOR_REDUCTIONS = frozenset({"sum", "dot_product"})

# An association that entry nests cannot be sure of, or a dummy that holds a
# value of its own.
_UNCERTAIN_OR_VALUE = UNCERTAIN | {"value"}

# Where a name stands in a line of source, in whatever case: not inside another
# name, and not as a component.
_NAME_START = r"(?i)(?<![\w%])"
_NAME_END = r"(?!\w)"

# A line that opens a DO construct, with or without a construct name:
# ``do i = 1, n`` or ``rows: do i = 1, n``.
_DO_LINE = re.compile(r"(?i)\s*(?:[a-z]\w*\s*:\s*)?do\b")


@dataclass(frozen=True)
class EntryNestsExtraction:
    """Entry nests as an entry, and what a call of the entry needs."""

    # The first and the last source line of the loops.
    span: tuple[int, int]

    # The text of the module that holds the entry.
    source: str

    # The entry's module and its name in it, such as
    # ``fort_inline_0123456789ab::region``.
    entry: str

    # The dummy arguments of the entry, in their order.
    parameters: tuple[DummyArgument, ...]

    # What the entry is given, in the alphabetical order of the resources.
    bindings: tuple[Binding, ...]

    # The arrays that the entry writes, by resource.
    written_resources: frozenset[str]

    # The SHA-256 of what names the entry nests, in hexadecimal digits.
    source_identity: str

    # Conditions in Fortran: where one does not hold, the original statements
    # run instead of the entry.
    runtime_guards: tuple[str, ...] = ()

    # Loops without statements that leave the DO variables read after the entry
    # nests with their final values.
    final_iterators: tuple[str, ...] = ()

    # Constants the calling routine cannot name, by resource: the expressions it
    # passes for them.
    evaluated: tuple[tuple[str, str], ...] = ()

    # The arrays of modules whose values the call reads on the host and passes,
    # as the routine names them.
    valued: tuple[str, ...] = ()

    # The loops whose OpenMP directive promised that their iterations are
    # independent, by their lines in ``source``.
    independent: tuple[IndependentLoop, ...] = ()

    # Where each line of ``source`` was written from.
    line_map: LineMap = ()

    # The name of the routine that the entry or each of its **Embedded
    # helpers** stands for, by the name ``source`` gives it, such as
    # ``scale`` for ``fort_helper_0``.
    routine_names: Mapping[str, str] = field(default_factory=lambda: {})

    def write(self, directory: Path) -> Path:
        """
        Write the module to a file in ``directory`` and return the file's path.

        The file is named after the module, which is named after the entry
        nests' identity. Raises an error where the file already holds another
        text: one identity must stand for one text.
        """
        path = directory / (self.entry.split("::")[0] + ".f90")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text() != self.source:
            raise CompilationError("inline numerical artifact identity changed")

        path.write_text(self.source)
        return path

    def make_record(self) -> EntryNestsRecord:
        record: EntryNestsRecord = {
            "source_identity": self.source_identity,
            "entry": self.entry,
            "first_line": self.span[0],
            "last_line": self.span[1],
            "resources": [
                ResourceRecord(**binding.make_record())
                for binding in self.bindings
            ],
            "parameters": [
                {
                    "name": item.name,
                    "resource": item.resource,
                    "rank": item.rank,
                    "lower_bound_dimension": item.lower_bound_dimension,
                }
                for item in self.parameters
            ],
            "written_resources": sorted(self.written_resources),
            "runtime_guards": list(self.runtime_guards),
            "final_iterators": list(self.final_iterators),
        }
        if self.evaluated:
            record["evaluated"] = dict(self.evaluated)
        if self.valued:
            record["valued"] = list(self.valued)
        if self.independent:
            record["independent"] = [
                {
                    "first_line": loop.first,
                    "last_line": loop.last,
                    "loops": loop.loops,
                    "private": list(loop.private),
                }
                for loop in self.independent
            ]
        return record


def _walk_variable_names(node: Any) -> Iterator[Base]:
    """
    Yield the names in a tree, without those that are only syntax.

    Only syntax are the keyword of an argument, the name of an intrinsic
    function and the construct name of an END DO statement.
    """
    if isinstance(node, (tuple, list)):
        for child in node:
            yield from _walk_variable_names(child)
        return

    kind = kind_of(node)
    if kind == "Name":
        yield node
        return

    if kind in {
        *KEYWORD_ARGUMENTS,
        "Intrinsic_Function_Reference",
        "Nonlabel_Do_Stmt",
    }:
        children = (node.items[1],)
    elif kind in {"End_Do_Stmt", "Comment"}:
        children = ()
    else:
        children = list_children(node)
    for child in children:
        yield from _walk_variable_names(child)


def _list_element_names(routine: Routine, binding: Binding) -> list[str]:
    """
    List what an assignment names to set every element of a variable.

    A scalar and an array of rank one are set by their name. An array of rank
    two or more is set element by element: for an array declared ``w(2,2)``
    these are ``w(1,1)``, ``w(1,2)``, ``w(2,1)`` and ``w(2,2)``.
    """
    if binding.rank < 2:
        return [binding.name]
    return [
        f"{binding.name}({','.join(str(index) for index in subscript)})"
        for subscript in _list_subscripts(
            evaluate_constant_bounds(routine, binding)
        )
    ]


def list_do_line_comments(loop: Base) -> list[str]:
    """
    List the comments on the line of a loop's DO statement.

    The preparation writes the loop's ``!$fort private`` comment there where it
    removes its OpenMP directive, as in
    ``do i = 1, n !$fort private(t, w) collapse(2)``.
    """
    line = get_item_span(require_part(loop, "Nonlabel_Do_Stmt"))[0]
    return [
        str(item)
        for item in loop.content
        if kind_of(item) == "Comment"
        and getattr(item, "item", None) is not None
        and get_item_span(item)[0] == line
    ]


def _read_openmp_private(loop: Base) -> set[str]:
    """
    Read the names in the ``!$fort private`` comment of a loop's DO statement.

    For ``do i = 1, n !$fort private(t, w)`` they are ``t`` and ``w``, in lower
    case; none without the comment.
    """
    return set[str]().union(
        *(read_private_names(text) for text in list_do_line_comments(loop))
    )


def _count_collapsed_loops(loop: Base) -> int:
    """
    Count the loops that the ``!$fort private`` comment of a loop speaks of.

    They stand one directly inside the other. For
    ``do i = 1, n !$fort private(t) collapse(2)`` it is 2; it is 1 without
    ``collapse`` and without the comment.
    """
    return max(
        [
            1,
            *(
                count_collapsed_loops(text)
                for text in list_do_line_comments(loop)
            ),
        ]
    )


class Promise(NamedTuple):
    """
    What a loop's OpenMP directive promised: that the iterations of ``loops``
    loops are independent.
    """

    # The loop that has the directive counts, and so do the loops directly
    # inside it.
    loops: int

    # The names that the directive made private, in alphabetical order.
    private: tuple[str, ...]


def read_promise(loop: Base) -> Promise | None:
    """
    Read what a loop's OpenMP directive promised from the comment of its DO
    statement.

    For ``do i = 1, n !$fort private(t) !$fort independent(2)`` it is two loops
    and the private name ``t``. Returns None where the comment has no
    ``!$fort independent``: the directive promised nothing.
    """
    text = " ".join(list_do_line_comments(loop))
    found = INDEPENDENT_MARKER.search(text)
    return (
        None
        if found is None
        else Promise(
            int(found.group(1)), tuple(sorted(read_private_names(text)))
        )
    )


def _locate_promised_loops(
    source: str, promises: Sequence[Promise | None]
) -> tuple[IndependentLoop, ...]:
    """
    Locate the loops with a promise in an entry's ``source``, by their lines.

    ``promises`` stand for the loops of the entry nests in their order, which
    are the loops among the statements of the entry's routine; none are found
    where that does not hold.
    """
    routine = walk(parse_fortran(source), F.Subroutine_Subprogram)[0]
    loops = [
        node
        for node in list_children(find_part(routine, "Execution_Part"))
        if kind_of(node) == "Block_Nonlabel_Do_Construct"
    ]
    if len(loops) != len(promises):
        return ()

    return tuple(
        IndependentLoop(
            get_item_span(require_part(loop, "Nonlabel_Do_Stmt"))[0],
            get_item_span(require_part(loop, "End_Do_Stmt"))[1],
            promise.loops,
            promise.private,
        )
        for loop, promise in zip(loops, promises, strict=True)
        if promise is not None
    )


def _validate_real_varargs(node: Base | None) -> None:
    """
    Check that each MIN and MAX of more than two operands has them by position.

    The native compiler takes the operands one after another, each with the
    result so far, exactly as it takes two (GNU Fortran does at every
    optimization level, also for NaN and signed zero; the tests hold it to
    that). The entry is given that form, ``MIN(MIN(a, b), c)``, which needs
    the operands in their order: an operand with a keyword is refused.
    """
    for item in walk(node):
        if (
            kind_of(item) == "Intrinsic_Function_Reference"
            and str(item.items[0]).lower() in FOLDED_INTRINSICS
            and len(list_children(item.items[1])) > 2
            and any(
                kind_of(value) == "Actual_Arg_Spec"
                for value in list_children(item.items[1])
            )
        ):
            raise CompilationError(
                "inline MIN/MAX with more than two operands needs them by position"
            )


def _are_do_constructs(nodes: Sequence[Group]) -> TypeGuard[Sequence[Base]]:
    """Check whether each of the nodes is a DO construct."""
    return all(kind_of(item) == "Block_Nonlabel_Do_Construct" for item in nodes)


def _list_subscripts(
    bounds: Sequence[tuple[int, int]],
) -> list[tuple[int, ...]]:
    """
    List every subscript of an array with these bounds.

    The last index runs fastest: for the bounds ``(1, 2)`` and ``(0, 1)`` they
    are ``(1, 0)``, ``(1, 1)``, ``(2, 0)`` and ``(2, 1)``.
    """
    return list(product(*(range(lower, upper + 1) for lower, upper in bounds)))


class _Tile(NamedTuple):
    """
    One dimension of a tiled nest: a loop from tile to tile, and the loop
    through the cells of a tile.

    For ``do it = 1, n, 8`` around ``do i = it, min(it + 8 - 1, n)`` these are
    ``it``, ``i``, ``1`` and ``n``.
    """

    tile_iterator: str
    iterator: str

    # The bounds of the loop from tile to tile, as the source writes them.
    lower: str
    upper: str


def _untile(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    helpers: Mapping[str, Routine],
) -> tuple[Base, tuple[str, ...]]:
    """
    Replace a nest of loops over tiles by the nest through the cells alone.

    Returns the new nest and the run-time conditions under which its
    iterations are those of the tiles; where one does not hold, the original
    statements run instead of the entry. Returns the loop as it is, without
    conditions, where it is not a perfect rectangular tile nest.

    For example:

        do it = 1, n, 8
            do i = it, min(it + 8 - 1, n)
                a(i) = b(i)
            end do
        end do

    becomes, with the conditions that 8 is positive and that ``n + 8`` is no
    more than the largest INTEGER:

        do i = 1, n
            a(i) = b(i)
        end do

    Only the coordinate enumeration changes. The ordinary dependence proof
    still establishes independence after this normalization; this function
    never authorizes a stencil recurrence or an index-as-data tile coordinate.
    ``cache_forms.join_strips`` joins such loops in the source instead, where
    an OpenMP directive says that the order of the iterations is free; this
    proof needs no directive.
    """
    chain: list[Base] = []
    current = loop
    while kind_of(current) == "Block_Nonlabel_Do_Construct":
        chain.append(current)
        body = list_loop_body(current)
        if len(body) != 1 or kind_of(body[0]) != "Block_Nonlabel_Do_Construct":
            break

        current = body[0]

    if len(chain) < 2 or len(chain) % 2:
        return loop, ()

    dimensions = len(chain) // 2
    outer, inner = chain[:dimensions], chain[dimensions:]
    domains: list[_Tile] = []
    guards: list[str] = []
    for tile, cells in zip(outer, inner, strict=True):
        tile_name, tile_bounds = read_loop_iterator(tile)
        index_name, cell_bounds = read_loop_iterator(cells)
        if len(tile_bounds) != 3 or len(cell_bounds) != 2:
            return loop, ()

        lower, upper, step = tile_bounds
        for value in (lower, upper, step):
            if kind_of(value) == "Name":
                continue

            try:
                constant = routine.scope.evaluate_constant(value)
                if not fits_integer(constant):
                    return loop, ()
            except CompilationError:
                return loop, ()

        if str(cell_bounds[0]).lower() != tile_name:
            return loop, ()

        ceiling = cell_bounds[1]
        if (
            kind_of(ceiling) != "Intrinsic_Function_Reference"
            or str(ceiling.items[0]).lower() != "min"
        ):
            return loop, ()

        if is_intrinsic_shadowed(analysis, routine, "min"):
            raise CompilationError("inline tile clipping intrinsic is shadowed")

        arguments = list_children(ceiling.items[1])
        expected = {
            str(parse_alone(F.Level_2_Expr, f"{tile_name}+{step}-1")).lower(),
            str(upper).lower(),
        }
        if (
            len(arguments) != 2
            or {str(value).lower() for value in arguments} != expected
        ):
            return loop, ()

        # A bound that is not a constant of the INTEGER ABI (see above) is a
        # default INTEGER scalar, and a named constant fits the ABI as well.
        for value in (lower, upper, step):
            if kind_of(value) == "Name":
                binding = analysis._find_binding(routine.scope, value)
                if binding is None or binding.make_signature() != (
                    *DEFAULT_INTEGER,
                    0,
                ):
                    raise CompilationError(
                        "inline tile bounds require default INTEGER scalars"
                    )

                if str(value).lower() == GUARD_KIND:
                    raise CompilationError(
                        "inline tile guard INTEGER kind namespace conflicts"
                    )

                if "parameter" in binding.attributes and not fits_integer(
                    routine.scope.evaluate_constant(value)
                ):
                    raise CompilationError(
                        "inline tile bound exceeds the INTEGER ABI"
                    )

        if is_intrinsic_shadowed(analysis, routine, "int"):
            raise CompilationError(
                "inline tile guard conversion intrinsic is shadowed"
            )

        # The joined loop covers what the tiles cover while the step is positive
        # and the last tile's last point (``tile + step - 1``) is an INTEGER.
        guards += [
            f"int({step},kind={GUARD_KIND}) > 0_{GUARD_KIND}",
            f"int({upper},kind={GUARD_KIND}) + int({step},kind={GUARD_KIND}) <= {INTEGER_MAX}_{GUARD_KIND}",
        ]

        domains.append(_Tile(tile_name, index_name, str(lower), str(upper)))

    tile_names = {domain.tile_iterator for domain in domains}
    numerical_body = list_loop_body(inner[-1])
    if any(
        str(name).lower() in tile_names
        for value in (
            *numerical_body,
            *(helper.execution for helper in helpers.values()),
        )
        for name in _walk_variable_names(value)
    ):
        raise CompilationError(
            "inline tile coordinates are observed by numerical work"
        )

    # The body does not depend on a tile coordinate.
    # Drop only proved outer enumeration and restore each original logical cell
    # interval.
    result = numerical_body
    for cells, domain in reversed(tuple(zip(inner, domains, strict=True))):
        clone = copy.copy(cells)
        header = next(
            child
            for child in list_children(cells)
            if kind_of(child) == "Nonlabel_Do_Stmt"
        )
        ending = next(
            child
            for child in list_children(cells)
            if kind_of(child) == "End_Do_Stmt"
        )
        replacement = parse_alone(
            F.Nonlabel_Do_Stmt,
            f"do {domain.iterator}={domain.lower},{domain.upper}",
        )
        replacement.item = header.item
        clone.content = [replacement, *result, ending]
        result = (clone,)
    return result[0], tuple(guards)


def _list_allocated_names(node: Base) -> set[str]:
    if kind_of(node) != "Allocate_Stmt":
        return set()

    result: set[str] = set()
    for item in walk(node):
        if kind_of(item) == "Allocation":
            result.add(str(item.items[0]).lower())
    return result


def _check_allocation(
    analysis: SourceEffects,
    routine: Routine,
    binding: Binding,
    preceding: Iterable[Base],
) -> None:
    """
    Check that the routine allocates its own allocatable array ahead of the
    entry nests.

    ``preceding`` are the statements ahead of the entry nests: one of them must
    be an ALLOCATE of the array. Whether the array is allocated when the entry
    nests are reached is left to a guard.

    A conditional allocation need not execute on this invocation.  Fresh
    ALLOCATED/bounds checks at the reached point establish the actual
    descriptor; no earlier allocation address, counter or proof is reused.
    Allocation and unknown operations before this point remain outside these
    entry nests.
    """
    if binding.rank == 0 or "allocatable" not in binding.attributes:
        raise CompilationError(
            "inline local allocations require original allocatable array storage"
        )

    if binding.root != routine.qualified + "::" + binding.name:
        raise CompilationError(
            "inline allocation proof requires original routine-local storage"
        )

    if binding.attributes & ({"target", "pointer"} | UNCERTAIN):
        raise CompilationError(
            "inline local allocation may escape or have uncertain association"
        )

    if is_intrinsic_shadowed(analysis, routine, "allocated"):
        raise CompilationError("inline allocation guard intrinsic is shadowed")

    if not any(
        kind_of(item) == "Allocate_Stmt"
        and binding.name in _list_allocated_names(item)
        for node in preceding
        for item in walk(node)
    ):
        raise CompilationError(
            "inline local allocation lacks a preceding original allocation site: "
            + binding.root
        )


def _collect_present_arguments(node: Base) -> set[str]:
    """
    Collect the optional arguments that are there wherever a statement runs.

    They are those that an IF around the statement asks for. A branch that is
    taken only where ``present(name)`` holds, alone or with more conditions
    joined by ``.and.``, runs with the argument there: for a statement under
    ``if (present(mask) .and. n > 0) then`` the result is ``mask``.
    """

    def split_terms(condition: Base) -> Iterator[Base]:
        """Yield the conditions that ``.and.`` joins in ``condition``."""
        if kind_of(condition) == "Parenthesis":
            yield from split_terms(condition.items[1])
        elif (
            kind_of(condition) == "Or_Operand"
            and str(condition.items[1]).upper() == ".AND."
        ):
            yield from split_terms(condition.items[0])
            yield from split_terms(condition.items[2])
        else:
            yield condition

    names: set[str] = set()
    for inner, outer in walk_parent_pairs(node):
        if kind_of(outer) == "If_Construct":
            header = None
            for item in outer.content:
                if kind_of(item) in IF_BRANCHES:
                    header = item
                if item is inner:
                    break
            if header is not None and kind_of(header) != "Else_Stmt":
                for term in split_terms(header.items[0]):
                    found = re.fullmatch(
                        r"present\s*\(\s*(\w+)\s*\)", str(term).lower()
                    )
                    if found:
                        names.add(found[1])
    return names


def _is_own(routine: Routine, root: str) -> bool:
    """
    Check whether the routine declares the variable of ``root`` for itself.

    It may do so in its specification or in that of a BLOCK construct of its
    own.
    """
    return root.startswith(
        (routine.qualified + "::", routine.qualified + "$block:")
    )


@dataclass(frozen=True)
class _Selection:
    """The statements chosen for entry nests, and the loops they come to."""

    # The statements as they are chosen.
    raw: tuple[Base, ...]

    # Their DO constructs, without the directives and comments that stand ahead
    # of them.
    loops: tuple[Base, ...]

    @property
    def span(self) -> tuple[int, int]:
        """The first source line of the first loop and the last of the last."""
        return read_statement_span(self.loops[0])[0], read_statement_span(
            self.loops[-1]
        )[1]


def check_assumed_rank(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> None:
    """Reject Nests that use an assumed-rank dummy or its rank associate."""
    for node in nodes:
        scope = find_source_scope(analysis, node, routine.scope)
        name = find_assumed_rank_reference(analysis, scope, node)
        if name is not None:
            raise CompilationError(
                f"assumed-rank data requires host execution: {name}"
            )


def _check_routine(analysis: SourceEffects, routine: Routine) -> None:
    """
    Check that the specification of a routine says what each name of entry nests
    means.

    Raises an error for a specification with an issue other than a derived
    type it defines, for one that uses a whole module that the analysis has not
    read, and for one that holds an OpenMP directive.
    """
    # The original routine keeps its declarations and initialization.
    # Only declarations actually borrowed by these entry nests need numerical
    # support.
    # Implicit typing, interfaces and uncertain imports still cannot establish
    # an authority for an unresolved name below.
    specification_issues = [
        issue for issue in routine.issues if issue != _DERIVED_TYPE_ISSUE
    ]
    if specification_issues:
        raise CompilationError(
            "inline original specification is unsupported: "
            + "; ".join(specification_issues)
        )

    if analysis._has_unknown_exports(routine.scope):
        raise CompilationError(
            "inline intrinsic authority requires complete wildcard imports"
        )

    if any(
        read_directive(item) is not None
        for item in walk(find_part(routine.scope.node, "Specification_Part"))
    ):
        # fparser may attach opening executable directives to specifications.
        # A detached DO alone does not prove either serial participation or the
        # complete parallel region; retain the original operation in that case.
        raise CompilationError(_WHOLE_OPENMP_REGION)


def _require_whole_groups(
    sequence: Sequence[Base],
    selected_span: tuple[int, int],
    spans: Callable[[Base], tuple[int, int]],
) -> None:
    """
    Require that a selection takes each OpenMP group it touches whole.

    The groups are those of ``sequence`` and of the constructs inside it.
    ``selected_span`` is the first and the last line of the selection, and
    ``spans`` gives the lines of a node.
    """
    for group in group_nodes(sequence):
        if isinstance(group, tuple):
            first, last = spans(group[0])[0], spans(group[-1])[1]
            if (
                selected_span[0] <= last
                and first <= selected_span[1]
                and not (selected_span[0] <= first and last <= selected_span[1])
            ):
                raise CompilationError(_WHOLE_OPENMP_REGION)
        elif kind_of(group) in GROUP_CONSTRUCTS:
            first, last = spans(group)
            if selected_span[0] <= last and first <= selected_span[1]:
                _require_whole_groups(group.content, selected_span, spans)


def _are_consecutive(sequence: Sequence[Base], wanted: tuple[int, ...]) -> bool:
    """
    Check whether the nodes with the identities ``wanted`` stand one after the
    other in ``sequence`` or in a construct of it.

    Comments between them do not count, but OpenMP directives do.
    """
    effective = tuple(
        item
        for item in sequence
        if kind_of(item) != "Comment" or read_directive(item) is not None
    )
    identities = tuple(id(item) for item in effective)
    if any(
        identities[start : start + len(wanted)] == wanted
        for start in range(len(identities) - len(wanted) + 1)
    ):
        return True

    return any(
        _are_consecutive(list_children(item), wanted)
        for item in effective
        if kind_of(item) in SEQUENCE_CONSTRUCTS
    )


def _select(
    routine: Routine,
    node: tuple[Base, ...],
    spans: Callable[[Base], tuple[int, int]],
) -> _Selection:
    """
    Select the loops of the chosen statements ``node``.

    The loops must be serial counted DO loops that stand one after the other in
    the routine, with nothing but comments between them; an error is raised
    otherwise. ``spans`` gives the source lines of a node.
    """
    nodes = node
    if not nodes:
        raise CompilationError("entry nests are empty")

    selected_span = (
        min(spans(item)[0] for item in nodes),
        max(spans(item)[1] for item in nodes),
    )

    # A detached DO can be a genuine original AST node while still belonging to
    # a larger team.
    # Source identity alone must not turn it into serial work.
    _require_whole_groups(
        list_children(routine.execution), selected_span, spans
    )

    # An OpenMP group, its directives with its loop, is one operation.
    # Ordinary comments belong to the exact original selection, but are no
    # operation beside the group.
    # Keep that selection for completion authority.
    grouped = tuple(
        item
        for item in group_nodes(nodes)
        if kind_of(item) != "Comment" or read_directive(item) is not None
    )
    if len(grouped) == 1 and isinstance(grouped[0], tuple):
        nodes = grouped[0]
    elif len(grouped) == 1 or _are_do_constructs(grouped):
        nodes = grouped

    if read_directive(nodes[0]) is not None:
        # A loop under an OpenMP directive is the work of a whole team; only
        # serial loops are extracted.
        raise CompilationError(_WHOLE_OPENMP_REGION)

    if not _are_do_constructs(nodes):
        raise CompilationError("entry nests require serial counted DO loops")

    # Membership and sorted line numbers do not prove a serial group: selecting
    # two loops must not discard an intervening native call, assignment or
    # branch.
    # Require their exact consecutive siblings.
    if len(nodes) > 1 and not _are_consecutive(
        list_children(routine.execution), tuple(id(item) for item in nodes)
    ):
        raise CompilationError(
            "serial numerical group requires consecutive original sibling loops"
        )

    return _Selection(node, tuple(nodes))


def _check_origin(routine: Routine, items: Iterable[Base]) -> None:
    """Require that each of the nodes is one of the routine's own."""
    origin = {id(node) for node in walk(routine.execution)}
    if any(id(item) not in origin for item in items):
        raise CompilationError(
            "inline extraction nodes must belong to the original execution"
        )


# Statements and constructs that the loops of entry nests and the helpers they
# call may hold.
_ADMITTED = frozenset(
    {
        "Execution_Part",
        "Block_Nonlabel_Do_Construct",
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "Assignment_Stmt",
        "Call_Stmt",
        "If_Stmt",
        "If_Construct",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Comment",
        "Continue_Stmt",
    }
)


@dataclass
class _Effects:
    """What the loops of entry nests, and the helpers they call, use and
    change."""

    # The helpers the loops reach, by qualified name.
    helpers: dict[str, Routine]

    # Every body with the routine it is a part of: the loops with the entry
    # nests' routine, and the statements of each helper with the helper.
    # A helper without statements has None.
    bodies: list[tuple[Routine, Base | None]]

    # What the bodies name, by resource.
    used: dict[str, Binding]

    # For each **Owned array** among them, by resource: the variables that
    # select its element, by resource, such as ``l`` for ``phi(l)%arr``.
    element_indices: dict[str, dict[str, Binding]]

    # The arrays they write, by resource, other than the private arrays.
    writes: set[str] = field(default_factory=lambda: set())

    # The scalars they set, by resource.
    scalar_writes: set[str] = field(default_factory=lambda: set())

    # Those of the scalars that DO statements count.
    iterators: set[str] = field(default_factory=lambda: set())

    # Those of the scalars that statements assign.
    assigned_scalars: set[str] = field(default_factory=lambda: set())

    # The private arrays they name, by resource: the arrays that the routine
    # declares for itself without ALLOCATABLE, POINTER, TARGET or SAVE.
    # Their bounds are constant (see ``_check_private_arrays``), and the entry
    # declares them for itself.
    private_arrays: set[str] = field(default_factory=lambda: set())

    # Those of the private arrays that they write.
    written_private_arrays: set[str] = field(default_factory=lambda: set())


def _admit(
    analysis: SourceEffects,
    helpers: Mapping[str, Routine],
    bodies: Sequence[tuple[Routine, Base | None]],
) -> None:
    """
    Check that an entry can take everything the bodies hold.

    Raises an error for a statement or a construct other than those of
    ``_ADMITTED``, for an OpenMP directive, and where the bodies call helpers
    or reduce vectors while the sources watch the floating-point exception
    flags.
    """
    vector_reduction = any(
        kind_of(item) == "Intrinsic_Function_Reference"
        and str(item.items[0]).lower() in _VECTOR_REDUCTIONS
        for _owner, body in bodies
        for item in walk(body)
    )
    if (helpers or vector_reduction) and (
        observers := analysis.exception_observers
    ):
        raise CompilationError(
            "source-observable floating-point exception flags prevent GPU helper closure: "
            + "; ".join(observers)
        )

    for _owner, loop in bodies:
        if helpers or vector_reduction:
            _validate_real_varargs(loop)
        for item in walk(loop):
            if (
                hasattr(item, "content")
                or kind_of(item).endswith("_Stmt")
                or getattr(item, "item", None) is not None
            ) and kind_of(item) not in _ADMITTED:
                raise CompilationError(
                    "unsupported inline numerical statement: " + kind_of(item)
                )

            if read_directive(item) is not None:
                raise CompilationError(
                    "nested inline OpenMP directives require a synchronization proof"
                )


def _read_list(binding: Binding) -> Binding:
    """
    Return the **List** that a binding is or whose **Element field** it is,
    such as ``points(p)%ip`` for ``points(p)%ip%coef``.

    Returns the binding itself where it is neither.
    """
    return getattr(binding, "component_object", binding)


class ListChosenByHelper(CompilationError):
    """A helper chooses a list that the entry cannot bind once for all calls."""


class OwnerChosenInside(CompilationError):
    """
    The statements choose the element whose array they use themselves: a loop
    of theirs goes from element to element.
    """


def _chooses_element(binding: Binding, reference: Base) -> bool:
    """
    Tell whether a reference selects the element that holds a **List** or an
    **Owned array** by subscripts other than integer literals, such as
    ``points(p)%ip(k)%coef`` or ``phi(l)%arr(i, j)``.

    An entry binds the list or the array once, as the caller names it.
    A **Helper** that names it by its own variables, such as the index that a
    **Version** takes, uses another one at every call.
    """
    is_list = "list" in _read_list(binding).attributes
    if not is_list and not is_owned_array(binding):
        return False

    element, *_ = list_reference_parts(reference)
    return kind_of(element) != "Part_Ref" or any(
        kind_of(subscript) != "Int_Literal_Constant"
        for subscript in list_children(get_argument_list(element))
    )


class _UsedVariables(NamedTuple):
    """The variables that ``_collect_used`` collects (see ``_Effects``)."""

    used: dict[str, Binding]
    element_indices: dict[str, dict[str, Binding]]


def _collect_used(
    analysis: SourceEffects,
    routine: Routine,
    bodies: Sequence[tuple[Routine, Base | None]],
) -> _UsedVariables:
    """
    Collect what the bodies name, by resource, and the indices that select the
    owners of **Owned arrays**.

    The variables that are a helper's own are left out, and so is an array of
    derived type that is named only to ask for its extent. Raises an error for
    a variable whose resource does not identify it
    (``find_resource_identity_boundary``), and for an assumed-size array.
    """
    used: dict[str, Binding] = {}
    element_indices: dict[str, dict[str, Binding]] = {}
    for owner, loop in bodies:
        own = (
            {id(binding) for binding in owner.scope.bindings.values()}
            if owner is not routine
            else frozenset()
        )
        for binding, reference in find_references(analysis, owner.scope, loop):
            if (
                owner is not routine
                and "parameter" not in binding.attributes
                and id(binding) in own
            ):
                # A helper's dummy arguments and its own variables stay the
                # helper's: the entry is not given them.
                continue

            if owner is not routine and _chooses_element(binding, reference):
                if is_owned_array(binding):
                    raise CompilationError(
                        "a helper chooses which element owns the array it "
                        "uses: " + binding.name
                    )

                raise ListChosenByHelper(
                    "a helper chooses the list it uses: "
                    + _read_list(binding).name
                )

            if is_owned_array(binding):
                scope = find_source_scope(analysis, reference, owner.scope)
                element, *_ = list_reference_parts(reference)
                indices = element_indices.setdefault(binding.root, {})
                for name in walk(get_argument_list(element), F.Name):
                    index = analysis._find_binding(scope, name)

                    # Binding the array has resolved the names.
                    assert index is not None

                    indices[index.root] = index

            if is_element_count(binding, reference):
                # SIZE of an array of derived type is read from one of its
                # element fields.
                continue

            boundary = analysis.find_resource_identity_boundary(binding)
            if boundary:
                raise CompilationError(boundary)

            used[binding.root] = binding

    for binding in used.values():
        # The device copy of an array is as large as the array, and this one
        # does not say how large it is.
        if any(
            kind_of(axis) == "Assumed_Size_Spec" for axis in binding.shape_nodes
        ):
            raise CompilationError(
                "an assumed-size array has no extent to keep on the device: "
                + binding.name
            )
    return _UsedVariables(used, element_indices)


def _check_owners(effects: _Effects) -> None:
    """
    Check that one binding covers each **Owned array** that the bodies use.

    ``phi(l)%arr`` is bound as the array it is when the entry is called. The
    bodies must leave ``l`` as it is: ``OwnerChosenInside`` is raised where they
    do not. Nor may they use the ``arr`` of another element too:
    ``phi(l)%arr`` and ``phi(m)%arr`` are one array where ``l`` equals ``m``,
    and the indices are not compared.
    """
    # By component, such as ``levels::phi%arr``: the names of its arrays.
    names_by_component: dict[str, list[str]] = {}
    for root, indices in sorted(effects.element_indices.items()):
        binding = effects.used[root]
        if effects.scalar_writes & indices.keys():
            raise OwnerChosenInside(
                "the statements change which element owns the array they use: "
                + binding.name
            )

        member = root.rsplit("%", 1)[1]
        component = f"{binding.component_object.root}%{member}"
        names_by_component.setdefault(component, []).append(binding.name)

    for names in names_by_component.values():
        if len(names) > 1:
            raise CompilationError(
                "the statements use the arrays of several elements: "
                + ", ".join(names)
            )


def _record_write(
    analysis: SourceEffects,
    routine: Routine,
    effects: _Effects,
    binding: Binding | None,
    target: Base,
) -> None:
    """
    Record in ``effects`` that the entry nests write ``binding`` through
    ``target``.

    ``binding`` is a private array, another array or a scalar. ``target`` is
    what the statement names: the left side of an assignment, or the actual
    argument of a call. Raises an error for a write that an entry cannot do:
    to a constant, to an INTENT(IN) array, or to an array of an object that is
    named without subscripts.
    """
    if binding is None:
        raise CompilationError("unresolved inline assignment target")

    if "parameter" in binding.attributes:
        raise CompilationError(
            "entry nests cannot write original PARAMETER storage"
        )

    if (
        _is_own(routine, binding.root)
        and binding.rank
        and not hasattr(binding, "component_object")
        and not binding.attributes & LASTING
    ):
        effects.private_arrays.add(binding.root)
    elif binding.rank:
        if kind_of(target) not in {"Name", "Part_Ref"} and not (
            (access := find_component_access(analysis, routine.scope, target))
            is not None
            and access.indices
        ):
            raise CompilationError(
                "inline whole-array assignments require separate allocation/effect proofs"
            )

        if binding.intent == "in":
            raise CompilationError(
                "entry nests write original INTENT(IN) storage"
            )

        effects.writes.add(binding.root)
    else:
        effects.scalar_writes.add(binding.root)
        effects.assigned_scalars.add(binding.root)


def _collect_writes(
    analysis: SourceEffects, routine: Routine, effects: _Effects
) -> None:
    """
    Record in ``effects`` what the DO statements, the assignments and the calls
    of the bodies set.

    What a helper sets of its own variables is not recorded.
    """
    for owner, loop in effects.bodies:
        for item in walk(loop):
            if kind_of(item) == "Block_Nonlabel_Do_Construct":
                name, _ = read_loop_iterator(item)
                binding = analysis._find_binding(
                    find_source_scope(analysis, item, owner.scope), name
                )
                if binding is None:
                    raise CompilationError("undeclared inline loop iterator")

                if owner is not routine and binding is owner.scope.bindings.get(
                    name
                ):
                    continue

                effects.scalar_writes.add(binding.root)
                effects.iterators.add(binding.root)
            elif kind_of(item) == "Assignment_Stmt":
                target = item.items[0]
                name = (
                    target.items[0] if kind_of(target) == "Part_Ref" else target
                )
                binding = analysis._find_binding(
                    find_source_scope(analysis, target, owner.scope), name
                )
                if owner is not routine and binding is owner.scope.bindings.get(
                    str(name).lower()
                ):
                    continue

                _record_write(analysis, routine, effects, binding, target)
            elif kind_of(item) == "Call_Stmt":
                _collect_call_writes(analysis, routine, effects, owner, item)


def _collect_call_writes(
    analysis: SourceEffects,
    routine: Routine,
    effects: _Effects,
    owner: Routine,
    call: Base,
) -> None:
    """
    Record in ``effects`` what a call of a helper sets.

    The call sets the actual argument of each dummy argument that is not
    INTENT(IN). ``owner`` is the routine that holds the call. Raises an error
    for a dummy argument without an INTENT.
    """
    helper, actuals = resolve_helper_actuals(analysis, owner, call)

    # The helper closure refuses a CALL statement that names no helper.
    assert helper is not None
    for dummy, actual in zip(helper.arguments, actuals, strict=True):
        declared = helper.scope.bindings.get(dummy)
        if declared is None or declared.intent not in {"in", "out", "inout"}:
            raise CompilationError(
                "inline numerical helper requires explicit formal intents"
            )

        if declared.intent == "in":
            continue

        name = actual.items[0] if kind_of(actual) == "Part_Ref" else actual
        binding = (
            analysis._find_binding(
                find_source_scope(analysis, actual, owner.scope), name
            )
            if kind_of(name) in {"Name", "Data_Ref"}
            else None
        )
        if owner is not routine and binding is owner.scope.bindings.get(
            str(name).lower()
        ):
            continue

        # The array that the call hands whole, if it does.
        whole = (
            binding
            if binding is not None
            and binding.rank
            and kind_of(actual) == "Name"
            else None
        )
        if (
            whole is not None
            and _is_own(routine, whole.root)
            and whole.attributes & LASTING
        ):
            raise CompilationError(
                "inline helper array outputs require private storage in the original owner"
            )

        # A whole private array is a per-item output, rather than an external
        # allocation-changing array assignment.
        if whole is not None and not _is_own(routine, whole.root):
            if whole.intent == "in":
                raise CompilationError(
                    "inline helper writes original INTENT(IN) storage"
                )

            effects.writes.add(whole.root)
        else:
            _record_write(analysis, routine, effects, binding, actual)


def _check_scalar_writes(routine: Routine, effects: _Effects) -> None:
    """
    Check that the scalars the entry nests set are plain numeric or LOGICAL
    variables of the routine's own.

    A DO variable must be a default INTEGER. The scalars are asked in
    alphabetical order, so that a refusal names the same one in every run.
    """
    for root in sorted(effects.scalar_writes):
        binding = effects.used[root]
        if (
            not _is_own(routine, root)
            or "save" in binding.attributes
            or binding.rank
        ):
            raise CompilationError(
                "inline scalar effects must remain in the original owner: "
                + root
            )

        if binding.attributes & (REACHABLE | _UNCERTAIN_OR_VALUE):
            raise CompilationError(
                "inline private scalar association is uncertain: " + root
            )

        if (binding.dtype, binding.kind) not in NUMERIC_TYPES | LOGICAL_TYPES:
            raise CompilationError(
                "unsupported inline private scalar type: " + root
            )

        if (
            root in effects.iterators
            and (binding.dtype, binding.kind) != DEFAULT_INTEGER
        ):
            raise CompilationError(
                "inline loop iterators require default INTEGER: " + root
            )


def _collect_effects(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> _Effects:
    """
    Collect what the loops and the helpers they call use and change.

    Raises an error where an entry cannot take all of it.
    """
    helpers = collect_helper_closure(analysis, routine, loops)
    for helper in helpers.values():
        if helper.execution is not None:
            check_assumed_rank(analysis, helper, (helper.execution,))

    bodies = [(routine, loop) for loop in loops] + [
        (helper, helper.execution) for helper in helpers.values()
    ]
    _admit(analysis, helpers, bodies)
    variables = _collect_used(analysis, routine, bodies)
    effects = _Effects(
        helpers,
        bodies,
        used=variables.used,
        element_indices=variables.element_indices,
    )
    _collect_writes(analysis, routine, effects)
    _check_owners(effects)
    _check_scalar_writes(routine, effects)

    # Private arrays that the entry nests only read can only be used if
    # initialized inside the reached numerical work.
    # The ordinary frontend checks every scalarized element's definition before
    # use; they must not be captured as live arrays.
    effects.written_private_arrays = set(effects.private_arrays)
    effects.private_arrays |= {
        root
        for root, binding in effects.used.items()
        if _is_own(routine, root)
        and binding.rank
        and not hasattr(binding, "component_object")
        and not binding.attributes & (LASTING | {"parameter"})
    }
    return effects


@dataclass
class _Privacy:
    """
    What the loops of entry nests keep to themselves, and what is read of it
    after them.
    """

    # The names that the OpenMP directives of the loops made private.
    openmp_private: set[str]

    # For a loop, by its ``id``: the private variables that an iteration may
    # read before it sets them.
    undefined: dict[int, list[Binding]]

    # The lines of the loops without their statements, for the DO variables
    # that are read after the entry nests (see ``liveness.write_loop_control``).
    final_iterators: tuple[str, ...]


# What the message of ``IncomingScalarReads`` says before the scalars.
_INCOMING_READ_REASON = (
    "an iteration would read a value it did not set, an earlier iteration's "
    "or the one from before the loop: "
)


class IncomingScalarReads(CompilationError):
    """
    An iteration of the entry nests may read a scalar they set before it sets
    it: the value an earlier iteration left, or the one from before the loop.

    The message names each such scalar with the first statement that reads
    it, and the location is that of the first named.
    """


def _collect_undefined_scalars(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    effects: _Effects,
    private: Mapping[int, AbstractSet[str]],
) -> dict[int, list[Binding]]:
    """
    Collect, for each loop, the scalars its OpenMP directive made private that
    an iteration may read before it sets them.

    A scalar the original OpenMP directive of a loop made private has no value
    when an iteration starts: reading it before the iteration sets it reads
    nothing a previous iteration left. It is given one. Any other scalar that
    the entry nests set has to be set before it is read: an error is raised
    otherwise. ``private`` has the names each loop's directive made private,
    by the loop's ``id``; the result has the scalars by the same key.
    """
    undefined: dict[int, list[Binding]] = {}
    for loop in loops:
        for root in sorted(
            effects.scalar_writes
            & collect_upward_reads(analysis, routine, (loop,))
        ):
            if effects.used[root].name.lower() in private[id(loop)]:
                undefined.setdefault(id(loop), []).append(effects.used[root])

    given_values = {
        binding.root for items in undefined.values() for binding in items
    }
    reads = find_upward_reads(analysis, routine, loops)
    incoming = sorted(
        effects.scalar_writes & reads.keys() - given_values,
        key=lambda root: (effects.used[root].name.lower(), root),
    )
    if incoming:
        raise IncomingScalarReads(
            _INCOMING_READ_REASON
            + ", ".join(
                f"{effects.used[root].name} in "
                f"`{str(reads[root]).splitlines()[0]}`"
                for root in incoming
            ),
            _locate_statement(routine, reads[incoming[0]]),
        )

    return undefined


def _locate_statement(
    routine: Routine, statement: Base
) -> SourceLocation | None:
    """
    Locate the first source line of a statement or a construct of a routine,
    else that of the nearest node it stands in: a statement that a pass wrote
    has none of its own. None where neither has one.
    """
    for item in chain(walk(statement), walk_ancestors(statement)):
        line = get_first_line(item)
        if line is not None:
            return SourceLocation(FileLine(str(routine.scope.path), line), ())
    return None


def _check_private_arrays(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    effects: _Effects,
    privacy: _Privacy,
    private: Mapping[int, AbstractSet[str]],
    live: AbstractSet[str],
) -> None:
    """
    Check that the entry can keep the private arrays as its own, and record
    those without values.

    An array that a loop's OpenMP directive made private, and that an
    iteration may read before it sets it, is added to ``privacy.undefined``.
    ``private`` has the names each loop's directive made private, by the
    loop's ``id``. ``live`` holds the variables that what follows the entry
    nests may read. The arrays are asked in alphabetical order, so that a
    refusal names the same one in every run.
    """
    for root in sorted(effects.private_arrays):
        binding = effects.used[root]

        # Raises an error for bounds that are not constant.
        evaluate_constant_bounds(routine, binding)

        if binding.attributes & _UNCERTAIN_OR_VALUE:
            raise CompilationError(
                "inline private array association is uncertain: " + root
            )

        if (binding.dtype, binding.kind) not in NUMERIC_TYPES:
            raise CompilationError(
                "unsupported inline private array type: " + root
            )

        # What the entry nests give an array would be lost to what reads the
        # array afterwards.
        # An array they only read keeps the routine's values whatever the entry
        # nests do with their own copy.
        if (
            root in effects.written_private_arrays
            and binding.name.lower() not in privacy.openmp_private
            and root in live
        ):
            raise CompilationError(
                "inline private array is live after the entry nests"
            )

        for loop in loops:
            # An array the loop's OpenMP directive made private has no values
            # when an iteration starts either: each iteration gives it some
            # where it may be read before it is set.
            if (
                binding.name.lower() in private[id(loop)]
                and binding not in privacy.undefined.get(id(loop), ())
                and root in collect_upward_reads(analysis, routine, (loop,))
            ):
                privacy.undefined.setdefault(id(loop), []).append(binding)


def _find_result_roots(analysis: SourceEffects, routine: Routine) -> set[str]:
    """
    Find the resource of the result variable of a function, which its caller
    reads.

    For ``function f(x) result(y)`` it is that of ``y``, and without RESULT
    that of ``f``. Returns an empty set for a subroutine.
    """
    statement = find_part(routine.scope.node, "Function_Stmt")
    if statement is None:
        return set()

    binding = analysis._find_binding(routine.scope, get_result_name(statement))
    return {binding.root} if binding is not None else set()


def _is_plain_bound(
    analysis: SourceEffects, routine: Routine, node: Base
) -> bool:
    """
    Tell whether the host can read a loop bound again after the entry.

    It can read integer literals, scalars, their arithmetic, MIN and MAX, and
    inquiries about a whole array, such as ``min(n, ubound(phi(l)%arr, 1))``.
    Anything else may read an array that the device has newer values of.
    """

    def is_plain(item: Base) -> bool:
        return _is_plain_bound(analysis, routine, item)

    kind = kind_of(node)
    if kind == "Int_Literal_Constant":
        return True

    if kind == "Name":
        # The export writes ``fort_fixed_1`` for an element of an array.
        scope = find_source_scope(analysis, node, routine.scope)
        binding = analysis._find_binding(scope, node)
        return (
            binding is not None
            and not binding.rank
            and not str(node).lower().startswith(GENERATED)
        )

    if kind in ARITHMETIC:
        return all(
            is_plain(item)
            for item in list_children(node)
            if isinstance(item, Base)
        )

    if kind != "Intrinsic_Function_Reference":
        return False

    name = get_reference_name(node)
    if is_intrinsic_shadowed(analysis, routine, name):
        return False

    arguments = [get_actual_value(item) for item in list_actual_arguments(node)]
    if name in {"min", "max"}:
        return all(map(is_plain, arguments))
    if name not in ARRAY_INQUIRIES:
        return False

    # The array, perhaps a component of an element that plain bounds select.
    # The export writes ``fort_part_1`` for a part of one.
    array, *others = arguments
    *owners, whole = (
        list_reference_parts(array) if kind_of(array) == "Data_Ref" else [array]
    )
    subscripts = [
        item
        for owner in owners
        if kind_of(owner) == "Part_Ref"
        for item in list_children(get_argument_list(owner))
    ]
    return (
        kind_of(whole) == "Name"
        and not read_base_name(array).startswith(GENERATED)
        and all(map(is_plain, (*subscripts, *others)))
    )


def _check_final_bounds(
    analysis: SourceEffects,
    routine: Routine,
    loops: Iterable[Base],
    final_iterators: Iterable[str],
) -> None:
    """
    Check that the host can run the loops that give DO variables their final
    values, the lines ``final_iterators`` (see ``_is_plain_bound``).
    """
    written = {line.strip() for line in final_iterators}
    for loop in loops:
        for construct in walk(loop, F.Block_Nonlabel_Do_Construct):
            name, bounds = read_loop_iterator(construct)
            line = f"do {name} = {', '.join(map(str, bounds))}"
            if line in written and not all(
                _is_plain_bound(analysis, routine, bound) for bound in bounds
            ):
                raise CompilationError(
                    "a bound read again after the entry is more than scalars "
                    "and inquiries: " + line
                )


def _collect_privacy(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    effects: _Effects,
    following: Sequence[Base],
    cyclic_following: Sequence[Base],
) -> _Privacy:
    """
    Collect what the loops keep to themselves.

    Raises an error where something after the loops reads what the entry nests
    would have to give back: a private array that they write, or a scalar that
    they set. Only a DO variable may be read afterwards: the loops without
    their statements leave it with its final value (``final_iterators``).
    ``following`` are the statements after the entry nests, and
    ``cyclic_following`` those ahead of them in a loop around them, which run
    after the entry nests when that loop comes round again.
    """
    private = {id(loop): _read_openmp_private(loop) for loop in loops}
    undefined = _collect_undefined_scalars(
        analysis, routine, loops, effects, private
    )

    # Following native statements need a read/liveness proof, not numerical
    # eligibility.
    # Original fixed metadata fields can carry index reads here without becoming
    # captures or authorizing their own GPU computation.
    following_analysis = copy.copy(analysis)
    following_analysis._native_metadata = True

    # The result of a function is read where the function returns.
    returned = _find_result_roots(analysis, routine)
    live = (
        collect_upward_reads(following_analysis, routine, following)
        | collect_upward_reads(following_analysis, routine, cyclic_following)
        | returned
    )

    # A scalar that a loop's OpenMP directive made private has no value after
    # the loop either: what follows does not read the entry nests'.
    # That holds for a scalar that each loop which names it makes private; one
    # that a loop shares keeps the value it leaves.
    openmp_private = set[str]().union(*private.values())
    named = {
        id(loop): {str(name).lower() for name in walk(loop, F.Name)}
        for loop in loops
    }
    private_everywhere = {
        name
        for name in openmp_private
        if all(
            name in private[id(loop)]
            for loop in loops
            if name in named[id(loop)]
        )
    }
    live_scalars = live - {
        root
        for root in effects.scalar_writes
        if effects.used[root].name.lower() in private_everywhere
    }

    final_iterators: tuple[str, ...] = ()
    if effects.scalar_writes & live_scalars:
        only_counted = effects.iterators - effects.assigned_scalars
        final_iterators = write_loop_control(
            analysis,
            routine,
            loops,
            effects.scalar_writes & live_scalars,
            only_counted,
            (effects.scalar_writes - only_counted)
            | effects.writes
            | effects.written_private_arrays,
        )

    # Nests over other arrays only have always read such bounds again.
    if effects.element_indices:
        _check_final_bounds(analysis, routine, loops, final_iterators)

    privacy = _Privacy(openmp_private, undefined, final_iterators)
    _check_private_arrays(
        analysis, routine, loops, effects, privacy, private, live
    )
    return privacy


def _collect_module_values(
    analysis: SourceEffects, routine: Routine, effects: _Effects
) -> set[str]:
    """
    Collect the short arrays of modules that the entry nests only read, by
    resource.

    An entry is given the values of such an array, which has constant bounds and
    at most ``_VALUED_ELEMENTS`` elements. The array, the kinds of the six
    boundaries for one, needs no place on the device: the entry is given its
    values, and host code that reads it needs nothing back. The call names its
    elements, so the calling routine must see the array under its name.
    """
    module_values: set[str] = set()
    for root, binding in effects.used.items():
        module = root.split("::", 1)[0]
        if (
            root in effects.writes
            or root in effects.private_arrays
            or not binding.rank
            or root.count("::") != 1
            or module not in analysis.modules
            or hasattr(binding, "component_object")
            or binding.dtype not in {"real", "integer"}
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
            or binding.attributes
            & (REACHABLE | {"parameter"} | _UNCERTAIN_OR_VALUE)
            or analysis._find_binding(routine.scope, binding.name)
            is not binding
        ):
            continue

        try:
            extents = [
                max(0, upper - lower + 1)
                for lower, upper in evaluate_constant_bounds(routine, binding)
            ]
        except CompilationError:
            continue

        if 1 <= math.prod(extents) <= _VALUED_ELEMENTS:
            module_values.add(root)
    return module_values


def _collect_valued_arrays(
    routine: Routine,
    effects: _Effects,
    privacy: _Privacy,
    module_values: AbstractSet[str],
    captures: dict[str, Binding],
) -> dict[str, Valued]:
    """
    Collect the short arrays that the entry nests only read, by resource, each
    with its elements.

    They are the short arrays of modules (``module_values``) and the short
    private arrays that the entry nests only read. Such a private array holds
    the
    values the routine gave it before: they come to the entry one scalar per
    element, and each iteration puts them into its own copy of the array. Each
    element is added to ``captures`` as a scalar: the element ``w(2)`` of the
    resource ``m::p::w`` has the name ``w(2)`` and the resource ``m::p::w(2)``.
    """
    valued: dict[str, Valued] = {}
    for root in sorted(
        (effects.private_arrays - effects.written_private_arrays)
        | module_values
    ):
        binding = effects.used[root]
        bounds = evaluate_constant_bounds(routine, binding)
        count = math.prod(max(0, upper - lower + 1) for lower, upper in bounds)
        if (
            binding.name.lower() in privacy.openmp_private
            or count > _VALUED_ELEMENTS
            or binding.dtype not in {"real", "integer"}
        ):
            continue

        elements: list[ValuedElement] = []
        for subscript in _list_subscripts(bounds):
            text = ",".join(str(index) for index in subscript)
            element = replace(
                binding,
                name=f"{binding.name}({text})",
                root=f"{root}({text})",
                rank=0,
                attributes=frozenset(),
                lower_bounds=(),
                lower_bound_nodes=(),
                shape_nodes=(),
            )
            captures[element.root] = element
            elements.append(ValuedElement(element, subscript))
        valued[root] = Valued(binding, tuple(elements))
    return valued


def _check_captures(
    analysis: SourceEffects,
    routine: Routine,
    interface: Interface,
    writes: AbstractSet[str],
    present: AbstractSet[str],
    preceding: Sequence[Base],
) -> None:
    """
    Check that an entry can be given each capture.

    Also raises an error where no capture is an array, and where there are
    more than ``_CAPTURES`` of them. ``writes`` are the arrays that the entry
    nests write, by resource, ``present`` the optional arguments that are there
    wherever the entry nests run, and ``preceding`` the statements ahead of the
    entry nests.
    """
    captures = interface.captures
    for binding in captures.values():
        uncertain = binding.attributes & ({"pointer"} | _UNCERTAIN_OR_VALUE)
        if uncertain and (
            uncertain != {"optional"} or binding.name.lower() not in present
        ):
            raise CompilationError(
                "inline capture association is uncertain: " + binding.root
            )

        if is_logical_field(binding):
            # Its values come to the entry as the INTEGER words they are stored
            # in: read as whether a word is not zero, and stored as one or zero.
            if binding.rank != 1:
                raise CompilationError(
                    "a LOGICAL field of a list is a scalar in each element: "
                    + binding.root
                )
        elif has_logical_words(binding):
            # So do those of a default LOGICAL array.
            pass
        elif (
            binding.dtype,
            binding.kind,
        ) == DEFAULT_LOGICAL and not binding.rank:
            # A default LOGICAL scalar comes to the entry converted to the
            # entry's own kind, so it is only read.
            if binding.root in writes:
                raise CompilationError(
                    "a default LOGICAL scalar is only read by an entry: "
                    + binding.root
                )
        elif (binding.dtype, binding.kind) not in NUMERIC_TYPES | {
            ("logical", 1)
        }:
            raise CompilationError(
                "unsupported inline numerical capture type: " + binding.root
            )

        if "allocatable" in binding.attributes and _is_own(
            routine, binding.root
        ):
            _check_allocation(analysis, routine, binding, preceding)

    if not any(binding.rank for binding in captures.values()):
        raise CompilationError(
            "inline numerical candidate has no array resources"
        )

    if len(captures) > _CAPTURES:
        raise CompilationError("inline numerical capture budget exceeded")


def _classify_interface(
    analysis: SourceEffects,
    routine: Routine,
    selection: _Selection,
    effects: _Effects,
    privacy: _Privacy,
    preceding: Sequence[Base],
) -> Interface:
    """
    Classify what the entry nests use: what an entry keeps for itself, what it
    declares as constants and what it is given.

    The entry keeps for itself the scalars the loops set, the private arrays
    and the short arrays of modules. It is given, as captures, everything else
    that is not a constant, the constants that the caller evaluates, and the
    elements of the short arrays that it only reads. ``preceding`` are the
    statements ahead of the entry nests.
    """
    used = effects.used
    module_values = _collect_module_values(analysis, routine, effects)
    private = {
        root: used[root]
        for root in sorted(
            effects.scalar_writes | effects.private_arrays | module_values
        )
    }
    occupied = {binding.name for binding in used.values()}
    occupied.update(
        name
        for helper in effects.helpers.values()
        for name in helper.scope.bindings
    )
    constants = outline_constants(analysis, routine, used.values(), occupied)
    captures = {
        root: binding
        for root, binding in used.items()
        if root not in private and "parameter" not in binding.attributes
    }
    captures.update(
        (binding.root, binding) for binding in constants.scalar_captures
    )
    valued = _collect_valued_arrays(
        routine, effects, privacy, module_values, captures
    )
    interface = Interface(
        private, occupied, constants, captures, valued, module_values
    )
    _check_captures(
        analysis,
        routine,
        interface,
        effects.writes,
        _collect_present_arguments(selection.raw[0]),
        preceding,
    )
    return interface


def _name_captures(interface: Interface) -> None:
    """
    Give each capture its name in the entry, and each axis of a captured array a
    name for its lower bound.

    A capture keeps the name the source has for it, unless that is no name an
    entry can declare or another capture has it: a field of an object, an
    element of a short array and a constant get a prefix and a number, such as
    ``fort_region_field_3``. The lower bound of the first axis of the array
    ``a`` is named ``fort_region_lb_a_1``. Raises an error where the source
    already has one of the new names.
    """
    captures, occupied = interface.captures, interface.occupied
    elements = {
        element.binding.root
        for valued in interface.valued.values()
        for element in valued.elements
    }
    interface.capture_names = {
        root: binding.name for root, binding in captures.items()
    }
    given: set[str] = set()
    for index, (root, binding) in enumerate(sorted(captures.items())):
        prefix = (
            _FIELD_PREFIX
            if hasattr(binding, "component_object")
            else _VALUE_PREFIX
            if root in elements
            else _PARAMETER_PREFIX
            if "parameter" in binding.attributes
            else _CAPTURE_PREFIX
            if binding.name.lower() in given
            else None
        )
        if prefix is not None:
            name = prefix + str(index)
            if name in occupied:
                raise CompilationError(
                    "inline field parameter namespace conflicts"
                )

            occupied.add(name)
            interface.capture_names[root] = name
        given.add(interface.capture_names[root].lower())

    interface.arrays = {
        interface.capture_names[root]: binding
        for root, binding in captures.items()
        if binding.rank
    }
    for name, binding in interface.arrays.items():
        for axis in range(1, binding.rank + 1):
            lower = f"{_LOWER_BOUND_PREFIX}{name}_{axis}"
            if lower in occupied:
                raise CompilationError(
                    "inline lower-bound parameter namespace conflicts"
                )

            occupied.add(lower)
            interface.lowers[name, axis] = lower


def _name_helpers(
    analysis: SourceEffects,
    interface: Interface,
    helpers: Mapping[str, Routine],
) -> None:
    """
    Give each helper's copy its name, and record the lower bounds that the
    helpers declare for their array dummy arguments.

    The copies are named ``fort_helper_0``, ``fort_helper_1`` and so on. A
    helper may declare ``arr(0:)`` or ``arr(lb:)`` with a read-only dummy
    argument ``lb``. The copy declares the array from one and shifts each
    element reference. Such an array may otherwise only be handed on to
    another helper.
    """
    interface.helper_names = {
        name: _HELPER_PREFIX + str(index) for index, name in enumerate(helpers)
    }
    if any(
        name in interface.occupied for name in interface.helper_names.values()
    ):
        raise CompilationError(
            "inline helper entry namespace conflicts with original source"
        )

    for helper in helpers.values():
        for argument in helper.arguments:
            binding = helper.scope.bindings.get(argument)
            if (
                binding is None
                or not binding.rank
                or all(node is None for node in binding.lower_bound_nodes)
            ):
                continue

            interface.helper_lowers[id(binding)] = tuple(
                read_helper_lower(helper, node)
                for node in binding.lower_bound_nodes
            )

            for name in walk(helper.execution, F.Name):
                if (
                    analysis._find_binding(helper.scope, name) is binding
                    and find_parent_begun_by(name, "Part_Ref") is None
                    and not is_handed_on(analysis, helper, name, helpers)
                ):
                    raise CompilationError(ELEMENT_REFERENCES)

    interface.occupied.update(interface.helper_names.values())


def _compute_entry_nests_identity(
    analysis: SourceEffects,
    routine: Routine,
    selection: _Selection,
    helpers: Mapping[str, Routine],
    constants: ConstantParameters,
) -> str:
    """
    Compute the identity of entry nests, as hexadecimal digits.

    It is the SHA-256 of what names the entry nests: their routine's source,
    their lines and loops, their helpers' sources and their constants.
    """
    helper_identity = "\0".join(
        qualified + "\0" + analysis.sources[str(helper.scope.path)]
        for qualified, helper in sorted(helpers.items())
    )
    return sha256(
        (
            analysis.sources[str(routine.scope.path)]
            + "\0"
            + routine.qualified
            + "\0"
            + str(selection.span)
            + "\0"
            + "\n".join(map(str, selection.loops))
            + "\0"
            + helper_identity
            + ("\0" + constants.identity if constants.identity else "")
        ).encode()
    ).hexdigest()


def _declare_interface(
    routine: Routine,
    interface: Interface,
    writes: AbstractSet[str],
    readable: Callable[[DummyArgument], bool],
) -> tuple[list[DummyArgument], list[str]]:
    """
    Declare what an entry is given and what it keeps for itself.

    Returns the dummy arguments of the entry in their order, and the
    declarations of its constants, its dummy arguments and its own variables.
    For an array ``a`` that the entry nests write, a scalar ``n`` that they read
    and a scalar ``i`` that they set, the declarations are:

        real(8), intent(inout) :: a(:)
        integer, value, intent(in) :: fort_region_lb_a_1
        integer, intent(in) :: n
        integer :: i

    The lower bounds of the arrays come by VALUE: the caller evaluates them once
    it has bound the arrays. So does a scalar that the entry only reads where
    the caller can read it wherever the entry nests are reached (``readable``),
    and a constant that the caller evaluates. Any other scalar comes by
    reference, which reads it only where the original statements would.
    ``writes`` are the arrays that the entry nests write, by resource.
    """
    parameters: list[DummyArgument] = []
    declarations = list(interface.constants.declarations)
    if routine.scope.requires_external:
        declarations.insert(0, "implicit none (external)")
    evaluated = dict(interface.constants.evaluated)
    for binding in sorted(
        interface.captures.values(), key=lambda item: item.root
    ):
        name = interface.capture_names[binding.root]
        parameter = DummyArgument(name, binding.root, binding.rank)
        parameters.append(parameter)
        dtype = write_type_spec(binding)
        shape = (
            "(" + ",".join(":" for _ in range(binding.rank)) + ")"
            if binding.rank
            else ""
        )
        intent = "inout" if binding.root in writes else "in"
        by_value = (
            intent == "in"
            and not binding.rank
            and (binding.root in evaluated or readable(parameter))
        )
        declarations.append(
            f"{dtype}{', value' if by_value else ''}, intent({intent}) :: {name}{shape}"
        )
        if binding.rank:
            for axis in range(1, binding.rank + 1):
                lower = interface.lowers[name, axis]
                parameters.append(DummyArgument(lower, binding.root, 0, axis))
                declarations.append(f"integer, value, intent(in) :: {lower}")

    declarations += [
        f"{write_type_spec(binding)} :: {binding.name}"
        + (
            "(" + ",".join(write_constant_shape(routine, binding)) + ")"
            if binding.rank
            else ""
        )
        for binding in sorted(
            interface.private.values(), key=lambda item: item.name
        )
    ]
    return parameters, declarations


def _build_name_pattern(alternatives: Iterable[str]) -> re.Pattern[str]:
    """
    Build the pattern that finds one of the names where it stands as a name in
    a line.

    Each of ``alternatives`` is a name given as a pattern.
    """
    return re.compile(
        _NAME_START + "(?:" + "|".join(alternatives) + ")" + _NAME_END
    )


def _set_iteration_inputs(
    text: str,
    original: Base,
    routine: Routine,
    interface: Interface,
    undefined: Sequence[Binding],
) -> str:
    """
    Insert into the text of a rewritten loop the values that its iterations
    start with.

    ``undefined`` are the variables that the loop's OpenMP directive made
    private and that an iteration may read before it sets them: they are
    given zero. The elements of the arrays that come as values are given
    the values that come to the entry. ``original`` is the loop as the source
    has it. For a private scalar ``t`` and a short array ``w`` of two elements:

        DO i = 1, n
        t = 0
        w(1) = fort_region_value_2
        w(2) = fort_region_value_3
          !$fort private(t)
          IF (b((i) - fort_region_lb_b_1 + 1) > 0) t = 1
          b((i) - fort_region_lb_b_1 + 1) = t + w(1) * w(2)
        END DO
    """
    names = interface.capture_names

    # The short arrays whose elements this loop is given.
    # An array of a module may be named only in what the nest calls: every nest
    # is given its values.
    filled = [
        valued
        for root, valued in sorted(interface.valued.items())
        if root in interface.module_values
        or _build_name_pattern([re.escape(valued.array.name)]).search(text)
    ]

    # The assignments that give the elements their values.
    given = [
        f"{element.binding.name} = {names[element.binding.root]}"
        for valued in filled
        for element in valued.elements
    ]
    if not undefined and not given:
        return text

    lines = text.split("\n")

    # The line of the outermost DO statement.
    opening = next(
        index for index, line in enumerate(lines) if _DO_LINE.match(line)
    )

    # The assignments that give zero to what the directive made private.
    zero = {
        binding.root: ".false." if binding.dtype == "logical" else "0"
        for binding in undefined
    }
    first = [
        f"{name} = {zero[binding.root]}"
        for binding in sorted(undefined, key=lambda item: item.name)
        for name in _list_element_names(routine, binding)
    ]

    # A bound that is one element of an array, at constant subscripts, is the
    # value given for it: the loops ahead of where the values are set read that.
    # (An element that is the same for the whole nest and stands under no
    # condition is a scalar of its own there, see
    # ``resident_values.replace_with_scalars``.)
    direct = {
        re.compile(
            _NAME_START
            + re.escape(valued.array.name)
            + r"\s*\(\s*"
            + r"\s*,\s*".join(
                re.escape(str(index)) for index in element.subscript
            )
            + r"\s*\)"
        ): names[element.binding.root]
        for valued in filled
        for element in valued.elements
    }

    def substitute_given_values(line: str) -> str:
        """
        Write each element at constant subscripts in ``line`` as the value
        given for it.
        """
        for pattern, name in direct.items():
            line = pattern.sub(name, line)
        return line

    # The line of the DO statement that the assignments follow.
    inner = opening
    lines[opening] = substitute_given_values(lines[opening])
    if first:
        # What the directive made private is each iteration's own, and with
        # ``collapse`` an iteration is one of all the loops it names: the values
        # are set in the innermost of them, so that no loop between has to wait
        # for the iteration before.
        fresh = _build_name_pattern(
            re.escape(binding.name) for binding in undefined
        )
        wanted = _count_collapsed_loops(original) - 1
        for index in range(opening + 1, len(lines)):
            if (
                wanted
                and _DO_LINE.match(lines[index])
                and not fresh.search(lines[index])
            ):
                inner, wanted = index, wanted - 1
            elif (
                not wanted
                or lines[index].strip()
                and not lines[index].lstrip().startswith("!")
            ):
                break
    elif filled:
        # A statement between two loops leaves only the outer one to run its
        # iterations at once.
        # The values given never change, so where nothing else stands there the
        # innermost of the loops that follow one another sets them, as long as
        # none of those loops reads the arrays for its bounds, itself or in a
        # routine it calls.
        named = _build_name_pattern(
            [
                re.escape(_HELPER_PREFIX) + r"\d+",
                *(re.escape(valued.array.name) for valued in filled),
            ]
        )
        for index in range(opening + 1, len(lines)):
            if _DO_LINE.match(lines[index]) and not named.search(
                substitute_given_values(lines[index])
            ):
                lines[index] = substitute_given_values(lines[index])
                inner = index
            elif lines[index].strip() and not lines[index].lstrip().startswith(
                "!"
            ):
                break

    lines[inner + 1 : inner + 1] = first + given
    return "\n".join(lines)


def _write_module_source(
    module: str,
    routine: str,
    parameters: Sequence[DummyArgument],
    declarations: Sequence[str],
    body: WrittenLines,
    helper_sources: WrittenLines,
    place: FileLine,
) -> tuple[str, LineMap]:
    """
    Write the text of the module that holds an entry and its **Embedded
    helpers**, and where each of its lines was written from.

    ``routine`` is the name of the entry, ``body`` the lines of its loops
    and ``helper_sources`` the lines of the embedded helpers. A line written
    for the module itself stands at ``place``, the first line of the entry
    nests. Lines that are too long are wrapped. For one loop and one helper:

        module fort_inline_0123456789ab
        implicit none
        contains
        subroutine region(b,fort_region_lb_b_1,n)
        real(8), intent(inout) :: b(:)
        integer, value, intent(in) :: fort_region_lb_b_1
        integer, intent(in) :: n
        integer :: i
        DO i = 1, n
          b((i) - fort_region_lb_b_1 + 1) = fort_helper_0(1.0D0)
        END DO
        contains
        PURE REAL(KIND = 8) FUNCTION fort_helper_0(x)
        REAL(KIND = 8), INTENT(IN) :: x
        fort_helper_0 = x / 2
        end function
        end subroutine
        end module
    """
    written = WrittenLines()
    for text in (
        f"module {module}",
        "implicit none",
        "contains",
        f"subroutine {routine}("
        + ",".join(item.name for item in parameters)
        + ")",
        *declarations,
    ):
        written.add(text, place)
    written.extend(body)
    if helper_sources.lines:
        written.add("contains", place)
    written.extend(helper_sources)
    written.add("end subroutine", place)
    written.add("end module", place)

    # A line that is too long goes on as many as it takes, from one place.
    lines: list[str] = []
    line_map: list[FileLine] = []
    for text, origin in zip(written.lines, written.line_map, strict=True):
        wrapped = wrap_fortran_lines([text])
        lines += wrapped
        line_map += [origin] * len(wrapped)
    return "\n".join(lines) + "\n", tuple(line_map)


def extract_entry_nests(
    analysis: SourceEffects,
    routine: Routine,
    node: tuple[Base, ...],
    *,
    preceding: Sequence[Base] = (),
    following: Sequence[Base] = (),
    cyclic_following: Sequence[Base] = (),
    spans: Callable[[Base], tuple[int, int]] = read_statement_span,
    readable: Callable[[DummyArgument], bool] = lambda _parameter: False,
    check_storage: Callable[[Mapping[str, Binding], set[str]], None]
    | None = None,
) -> EntryNestsExtraction:
    """
    Extract serial counted loops of a routine as a candidate for an entry.

    ``node`` are the chosen statements: DO constructs that stand one after the
    other in the routine, with the comments between them. ``preceding`` and
    ``following`` are the statements of the routine ahead of them and after
    them, and ``cyclic_following`` those ahead of them in a loop around them,
    which run after them when that loop comes round again. ``spans`` gives the
    source lines of a node (see ``segments.Spans``), and ``readable`` whether
    the caller can read a scalar input wherever the entry nests are reached,
    which the entry then takes by VALUE. ``check_storage`` sees all uses and
    writes, including those of Helpers, before inputs become values.

    Raises an error where the loops cannot be an entry. The ordinary frontend
    still has to accept the entry that is returned.
    """
    check_assumed_rank(analysis, routine, node)
    _check_routine(analysis, routine)
    selection = _select(routine, node, spans)
    loops = selection.loops
    _check_origin(routine, (*loops, *preceding, *following, *cyclic_following))

    effects = _collect_effects(analysis, routine, loops)
    if check_storage is not None:
        # The entry is not given the indices of the owners, but a write to
        # their storage would change them.
        check_storage(
            ChainMap(effects.used, *effects.element_indices.values()),
            effects.writes
            | effects.scalar_writes
            | effects.written_private_arrays,
        )
    privacy = _collect_privacy(
        analysis, routine, loops, effects, following, cyclic_following
    )
    interface = _classify_interface(
        analysis, routine, selection, effects, privacy, preceding
    )
    _name_captures(interface)
    _name_helpers(analysis, interface, effects.helpers)

    rewriter = Rewriter(analysis, routine, effects.bodies, interface)
    identity = _compute_entry_nests_identity(
        analysis, routine, selection, effects.helpers, interface.constants
    )
    module = _MODULE_PREFIX + identity[:_IDENTITY_DIGITS]
    parameters, declarations = _declare_interface(
        routine, interface, effects.writes, readable
    )

    normalized = [
        _untile(analysis, routine, loop, effects.helpers) for loop in loops
    ]
    runtime_guards = tuple(
        dict.fromkeys(guard for _, guards in normalized for guard in guards)
    )
    path, first = str(routine.scope.path), selection.span[0]
    body = WrittenLines()
    for (loop, _), original in zip(normalized, loops, strict=True):
        rewritten = rewriter.rewrite(loop, routine)
        text = _set_iteration_inputs(
            str(rewritten),
            original,
            routine,
            interface,
            privacy.undefined.get(id(original), ()),
        )
        printed = map_printed_lines(
            rewritten, path, read_statement_span(original)[0]
        )
        body.add_lines(
            text.split("\n"), carry_line_map(str(rewritten), printed, text)
        )

    # The variables and the conditions that the rewriting added.
    declarations += [
        "integer :: " + name for name in rewriter.section_variables
    ]
    declarations += ["logical :: " + name for name in rewriter.flag_variables]
    runtime_guards = tuple(
        dict.fromkeys((*runtime_guards, *rewriter.section_guards))
    )

    helper_sources = WrittenLines()
    for qualified, helper in effects.helpers.items():
        helper_sources.extend(rewriter.write_helper_source(qualified, helper))
    source, line_map = _write_module_source(
        module,
        _ENTRY,
        parameters,
        declarations,
        body,
        helper_sources,
        FileLine(path, first),
    )

    # A tile nest made a nest through the cells is no loop of the directive's:
    # what it promised is not taken.
    promises = [
        read_promise(original) if loop is original else None
        for (loop, _), original in zip(normalized, loops, strict=True)
    ]

    return EntryNestsExtraction(
        selection.span,
        source,
        module + "::" + _ENTRY,
        tuple(parameters),
        tuple(sorted(interface.captures.values(), key=lambda item: item.root)),
        frozenset(effects.writes),
        identity,
        runtime_guards=runtime_guards,
        final_iterators=privacy.final_iterators,
        evaluated=interface.constants.evaluated,
        valued=tuple(
            sorted(effects.used[root].name for root in interface.module_values)
        ),
        independent=_locate_promised_loops(source, promises)
        if any(promises)
        else (),
        line_map=line_map,
        routine_names={
            _ENTRY: routine.qualified.rsplit("::", 1)[-1],
            **{
                interface.helper_names[qualified]: qualified.rsplit("::", 1)[-1]
                for qualified in effects.helpers
            },
        },
    )
