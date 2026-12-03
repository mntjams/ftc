"""Outline source-proven numerical loops without moving their owning storage.

This module constructs a numerical candidate, not a placement decision.  The
ordinary frontend must still prove numerical legality.  Allocation guards and
saved declarations remain in the original procedure; only the reached loop is
borrowed through ordinary array arguments and explicit original lower bounds.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple, TypeGuard

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.driver.options import IndependentLoop
from compiler.frontend.component_bindings import (
    component_access,
    references,
    source_scope_for,
)
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    children_of,
    item_span,
    kind_of,
    parse_fortran,
    part_of,
    required_part,
)
from compiler.ir import CompilationError
from compiler.ir.integers import INTEGER_MAX, fits_integer
from compiler.scopes.constant_parameters import (
    ConstantParameters,
    outline_constants,
)
from compiler.scopes.helper_closure import (
    handed_on,
    helper_actuals,
    helper_closure,
    host_only,
    intrinsic_shadowed,
)
from compiler.scopes.liveness import loop_control, upward_reads
from compiler.scopes.numerical import (
    DEFAULT_INTEGER,
    DEFAULT_LOGICAL,
    GUARD_KIND,
    LASTING,
    LOGICAL_TYPES,
    NUMERIC_TYPES,
    REACHABLE,
    UNCERTAIN,
    Parameter,
    fixed_bounds,
    fixed_shape,
)
from compiler.scopes.region_rewrite import (
    ELEMENT_REFERENCES,
    FOLDED_INTRINSICS,
    Interface,
    Rewriter,
    Valued,
    ValuedElement,
    element_count,
    logical_field,
    logical_words,
    numerical_type,
)
from compiler.scopes.resident_records import RegionRecord
from compiler.scopes.segments import (
    GROUP_CONSTRUCTS,
    IF_BRANCHES,
    INDEPENDENT_MARKER,
    SEQUENCE_CONSTRUCTS,
    Group,
    collapsed_loops,
    directive,
    fortran_lines,
    grouped_nodes,
    loop_body,
    loop_iterator,
    private_names,
    statement_span,
)

__all__ = ["RegionExtraction", "extract_region", "host_only"]

# The elements of a local array that comes to an entry as values, and the most variables an entry captures.
_VALUED_ELEMENTS = 16
_CAPTURES = 64

# The module of an entry is named by the first digits of the region's identity; its procedure has one name.
_MODULE_PREFIX = "fort_inline_"
_IDENTITY_DIGITS = 12
_ENTRY = "region"
# The names an entry has for a field of an object, an element given as a value, a constant given as a value,
# the lower bound of an axis of an array, and the copy of a helper. A number follows each.
_FIELD_PREFIX = "fort_region_field_"
_VALUE_PREFIX = "fort_region_value_"
_PARAMETER_PREFIX = "fort_region_parameter_"
# What an entry calls a variable whose name another one it is given has, such as an array of one module that a
# USE renamed beside one of the name from another module.
_CAPTURE_PREFIX = "fort_region_capture_"
_LOWER_BOUND_PREFIX = "fort_region_lb_"
_HELPER_PREFIX = "fort_helper_"

# The issue of a specification that a region can live with: the procedure defines a derived type.
_DERIVED_TYPE_ISSUE = "specification effect unavailable: Derived_Type_Def"
_WHOLE_OPENMP_REGION = (
    "inline OpenMP association requires its complete original source region"
)
# The intrinsic functions that go through the elements of an array.
_VECTOR_REDUCTIONS = frozenset({"sum", "dot_product"})
# An association that a region cannot be sure of, or a dummy that holds a value of its own.
_UNCERTAIN_OR_VALUE = UNCERTAIN | {"value"}

# Where a name stands in a line of source, in whatever case: not inside another name, and not as a component.
_NAME_START = r"(?i)(?<![\w%])"
_NAME_END = r"(?!\w)"
_DO_LINE = re.compile(r"(?i)\s*(?:[a-z]\w*\s*:\s*)?do\b")


@dataclass(frozen=True)
class RegionExtraction:
    span: tuple[int, int]
    source: str
    entry: str
    parameters: tuple[Parameter, ...]
    bindings: tuple[Binding, ...]
    written_resources: frozenset[str]
    source_identity: str
    runtime_guards: tuple[str, ...] = ()
    # Loops without statements that leave the DO variables read after the region with their final values.
    final_iterators: tuple[str, ...] = ()
    # Constants the calling procedure cannot name, by resource: the expressions it passes for them.
    evaluated: tuple[tuple[str, str], ...] = ()
    # The arrays of modules whose values the call reads on the host and passes, as the procedure names them.
    valued: tuple[str, ...] = ()
    # The loops whose OpenMP directive promised that their iterations are independent, by their lines in ``source``.
    independent: tuple[IndependentLoop, ...] = ()

    def write(self, directory: Path) -> Path:
        """Publish once, rejecting an accidental identity/content collision."""
        path = directory / (self.entry.split("::")[0] + ".f90")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text() != self.source:
            raise CompilationError("inline numerical artifact identity changed")
        path.write_text(self.source)
        return path

    def public(self) -> RegionRecord:
        record: RegionRecord = {
            "source_identity": self.source_identity,
            "entry": self.entry,
            "first_line": self.span[0],
            "last_line": self.span[1],
            "resources": [binding.public() for binding in self.bindings],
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


def _variable_names(node: Any) -> Iterator[Base]:
    """Skip syntax names such as intrinsic keywords and DO construct labels."""
    if isinstance(node, (tuple, list)):
        for child in node:
            yield from _variable_names(child)
        return
    kind = kind_of(node)
    if kind == "Name":
        yield node
        return
    if kind in {
        "Actual_Arg_Spec",
        "Intrinsic_Function_Reference",
        "Nonlabel_Do_Stmt",
    }:
        children = (node.items[1],)
    elif kind in {"End_Do_Stmt", "Comment"}:
        children = ()
    else:
        children = children_of(node)
    for child in children:
        yield from _variable_names(child)


def _element_names(routine: Routine, binding: Binding) -> list[str]:
    """The variable, or for an array of rank two or more each of its elements, as assignment targets."""
    if binding.rank < 2:
        return [binding.name]
    return [
        f"{binding.name}({','.join(str(index) for index in subscript)})"
        for subscript in _subscripts(fixed_bounds(routine, binding))
    ]


def _do_line_comments(loop: Base) -> list[str]:
    """The comments on the line of a loop's DO statement.

    The preparation writes the loop's ``!$fort private`` comment there where it removes its OpenMP directive.
    """
    line = item_span(required_part(loop, "Nonlabel_Do_Stmt"))[0]
    return [
        str(item)
        for item in loop.content
        if kind_of(item) == "Comment"
        and getattr(item, "item", None) is not None
        and item_span(item)[0] == line
    ]


def _openmp_private(loop: Base) -> set[str]:
    """The scalars that the ``!$fort private`` comment of the loop's DO statement names."""
    return set[str]().union(
        *(private_names(text) for text in _do_line_comments(loop))
    )


def _openmp_collapsed(loop: Base) -> int:
    """How many loops, one directly inside the other, the ``!$fort private`` comment of the loop speaks of."""
    return max(
        [1, *(collapsed_loops(text) for text in _do_line_comments(loop))]
    )


class _Promise(NamedTuple):
    """What a loop's OpenMP directive promised: that the iterations of ``loops`` loops are independent."""

    loops: int
    # The names it made private.
    private: tuple[str, ...]


def _promise(loop: Base) -> _Promise | None:
    """What the comment of the loop's DO statement says its OpenMP directive promised; None where it promised
    nothing."""
    text = " ".join(_do_line_comments(loop))
    found = INDEPENDENT_MARKER.search(text)
    return (
        None
        if found is None
        else _Promise(int(found.group(1)), tuple(sorted(private_names(text))))
    )


def _promised_loops(
    source: str, promises: Sequence[_Promise | None]
) -> tuple[IndependentLoop, ...]:
    """The loops of an entry's ``source`` that come with a promise, each where it stands there.

    ``promises`` stand for the loops of the region in their order, which are
    the loops among the statements of the entry's procedure; none are found
    where that does not hold.
    """
    procedure = walk(parse_fortran(source), F.Subroutine_Subprogram)[0]
    loops = [
        node
        for node in children_of(part_of(procedure, "Execution_Part"))
        if kind_of(node) == "Block_Nonlabel_Do_Construct"
    ]
    if len(loops) != len(promises):
        return ()
    return tuple(
        IndependentLoop(
            item_span(required_part(loop, "Nonlabel_Do_Stmt"))[0],
            item_span(required_part(loop, "End_Do_Stmt"))[1],
            promise.loops,
            promise.private,
        )
        for loop, promise in zip(loops, promises, strict=True)
        if promise is not None
    )


def _validate_real_varargs(node: Base | None) -> None:
    """MIN and MAX of more than two operands need their operands by position.

    The native compiler takes the operands one after another, each with the
    result so far, exactly as it takes two (GNU Fortran does at every
    optimization level, also for NaN and signed zero; the tests hold it to
    that). The entry is given that form, ``MIN(MIN(a, b), c)``, which needs
    the operands in their order.
    """
    for item in walk(node):
        if (
            kind_of(item) == "Intrinsic_Function_Reference"
            and str(item.items[0]).lower() in FOLDED_INTRINSICS
            and len(children_of(item.items[1])) > 2
            and any(
                kind_of(value) == "Actual_Arg_Spec"
                for value in children_of(item.items[1])
            )
        ):
            raise CompilationError(
                "inline MIN/MAX with more than two operands needs them by position"
            )


def _do_constructs(nodes: Sequence[Group]) -> TypeGuard[Sequence[Base]]:
    """Whether each of the nodes is a DO construct."""
    return all(kind_of(item) == "Block_Nonlabel_Do_Construct" for item in nodes)


def _subscripts(bounds: Sequence[tuple[int, int]]) -> list[tuple[int, ...]]:
    """Every subscript of an array with these bounds, the last one running fastest."""
    return list(product(*(range(lower, upper + 1) for lower, upper in bounds)))


class _Tile(NamedTuple):
    """One dimension of a tiled nest: a loop from tile to tile, and the loop through the cells of a tile."""

    tile_iterator: str
    iterator: str
    lower: str
    upper: str


def _untile(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    helpers: Mapping[str, Routine],
) -> tuple[Base, tuple[str, ...]]:
    """Prove a perfect rectangular tile nest, with the run-time conditions under which its tiles cover the cells.

    Only the coordinate enumeration changes. The ordinary dependence proof
    still establishes independence after this normalization; this function
    never authorizes a stencil recurrence or an index-as-data tile coordinate.
    Returns the nest through the cells alone with the conditions (where one
    does not hold, the original statements run instead of the entry), or the
    loop as it is where it is no such nest. ``cache_forms.join_strips`` joins
    such loops in the source instead, where an OpenMP directive says that the
    order of the iterations is free; this proof needs no directive.
    """
    chain: list[Base] = []
    current = loop
    while kind_of(current) == "Block_Nonlabel_Do_Construct":
        chain.append(current)
        body = loop_body(current)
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
        tile_name, tile_bounds = loop_iterator(tile)
        index_name, cell_bounds = loop_iterator(cells)
        if len(tile_bounds) != 3 or len(cell_bounds) != 2:
            return loop, ()
        lower, upper, step = tile_bounds
        for value in (lower, upper, step):
            if kind_of(value) == "Name":
                continue
            try:
                constant = routine.scope.constant(value)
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
        if intrinsic_shadowed(analysis, routine, "min"):
            raise CompilationError("inline tile clipping intrinsic is shadowed")
        arguments = children_of(ceiling.items[1])
        expected = {
            str(F.Level_2_Expr(f"{tile_name}+{step}-1")).lower(),
            str(upper).lower(),
        }
        if (
            len(arguments) != 2
            or {str(value).lower() for value in arguments} != expected
        ):
            return loop, ()
        # A bound that is not a constant of the INTEGER ABI (see above) is a default INTEGER scalar, and a named
        # constant fits the ABI as well.
        for value in (lower, upper, step):
            if kind_of(value) == "Name":
                binding = analysis._binding(routine.scope, value)
                if binding is None or binding.signature() != (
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
                    routine.scope.constant(value)
                ):
                    raise CompilationError(
                        "inline tile bound exceeds the INTEGER ABI"
                    )
        if intrinsic_shadowed(analysis, routine, "int"):
            raise CompilationError(
                "inline tile guard conversion intrinsic is shadowed"
            )
        # The joined loop covers what the tiles cover while the step is positive and the last tile's last
        # point (``tile + step - 1``) is an INTEGER.
        guards += [
            f"int({step},kind={GUARD_KIND}) > 0_{GUARD_KIND}",
            f"int({upper},kind={GUARD_KIND}) + int({step},kind={GUARD_KIND}) <= {INTEGER_MAX}_{GUARD_KIND}",
        ]
        domains.append(_Tile(tile_name, index_name, str(lower), str(upper)))
    tile_names = {domain.tile_iterator for domain in domains}
    numerical_body = loop_body(inner[-1])
    if any(
        str(name).lower() in tile_names
        for value in (
            *numerical_body,
            *(helper.execution for helper in helpers.values()),
        )
        for name in _variable_names(value)
    ):
        raise CompilationError(
            "inline tile coordinates are observed by numerical work"
        )
    # The flattened body has no tile-coordinate dependency. Drop only proved
    # outer enumeration and restore each original logical cell interval.
    result = numerical_body
    for cells, domain in reversed(tuple(zip(inner, domains, strict=True))):
        clone = copy.copy(cells)
        header = next(
            child
            for child in children_of(cells)
            if kind_of(child) == "Nonlabel_Do_Stmt"
        )
        ending = next(
            child
            for child in children_of(cells)
            if kind_of(child) == "End_Do_Stmt"
        )
        replacement = F.Nonlabel_Do_Stmt(
            f"do {domain.iterator}={domain.lower},{domain.upper}"
        )
        replacement.item = header.item
        clone.content = [replacement, *result, ending]
        result = (clone,)
    return result[0], tuple(guards)


def _allocated_names(node: Base) -> set[str]:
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
    """Require an original allocation site of a local array before the region, leaving its existence to a guard.

    A conditional allocation need not execute on this invocation.  Fresh
    ALLOCATED/bounds checks at the reached point establish the actual descriptor;
    no earlier allocation address, counter or proof is reused.  Allocation and
    unknown operations before this point remain outside this owning region.
    """
    if binding.rank == 0 or "allocatable" not in binding.attributes:
        raise CompilationError(
            "inline local allocations require original allocatable array storage"
        )
    if binding.root != routine.qualified + "::" + binding.name:
        raise CompilationError(
            "inline allocation proof requires original procedure-local storage"
        )
    if binding.attributes & ({"target", "pointer"} | UNCERTAIN):
        raise CompilationError(
            "inline local allocation may escape or have uncertain association"
        )
    if intrinsic_shadowed(analysis, routine, "allocated"):
        raise CompilationError("inline allocation guard intrinsic is shadowed")
    if not any(
        kind_of(item) == "Allocate_Stmt"
        and binding.name in _allocated_names(item)
        for node in preceding
        for item in walk(node)
    ):
        raise CompilationError(
            "inline local allocation lacks a preceding original allocation site: "
            + binding.root
        )


def _present_at(node: Base) -> set[str]:
    """The optional arguments that are there wherever a statement runs: those an IF around it asks for.

    A branch that is taken only where ``present(name)`` holds, alone or with
    more conditions joined by ``.and.``, runs with the argument there.
    """

    def terms(condition: Base) -> Iterator[Base]:
        if kind_of(condition) == "Parenthesis":
            yield from terms(condition.items[1])
        elif (
            kind_of(condition) == "Or_Operand"
            and str(condition.items[1]).upper() == ".AND."
        ):
            yield from terms(condition.items[0])
            yield from terms(condition.items[2])
        else:
            yield condition

    names: set[str] = set()
    inner, outer = node, getattr(node, "parent", None)
    while outer is not None:
        if kind_of(outer) == "If_Construct":
            header = None
            for item in outer.content:
                if kind_of(item) in IF_BRANCHES:
                    header = item
                if item is inner:
                    break
            if header is not None and kind_of(header) != "Else_Stmt":
                for term in terms(header.items[0]):
                    found = re.fullmatch(
                        r"present\s*\(\s*(\w+)\s*\)", str(term).lower()
                    )
                    if found:
                        names.add(found[1])
        inner, outer = outer, getattr(outer, "parent", None)
    return names


def _own(routine: Routine, root: str) -> bool:
    """Whether the variable of a root is one that the procedure declares for itself, in its specification or in
    that of a BLOCK construct of its own."""
    return root.startswith(
        (routine.qualified + "::", routine.qualified + "$block:")
    )


@dataclass(frozen=True)
class _Selection:
    """The statements chosen for a region, and the loops they come to."""

    # The statements as they are chosen.
    raw: tuple[Base, ...]
    # Their DO constructs, without the directives and comments that stand ahead of them.
    loops: tuple[Base, ...]

    @property
    def span(self) -> tuple[int, int]:
        """The source lines from the first loop to the last."""
        return statement_span(self.loops[0])[0], statement_span(self.loops[-1])[
            1
        ]


def _check_routine(analysis: SourceEffects, routine: Routine) -> None:
    """Refuse a procedure whose specification leaves the names of a region without an authority."""
    # The original procedure keeps its declarations and initialization. Only
    # declarations actually borrowed by this region need numerical support.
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
    if analysis._unknown_exports(routine.scope):
        raise CompilationError(
            "inline intrinsic authority requires complete wildcard imports"
        )
    if any(
        directive(item) is not None
        for item in walk(part_of(routine.scope.node, "Specification_Part"))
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
    """Refuse a selection that takes a part of an OpenMP group of ``sequence``, or of one inside its constructs."""
    for group in grouped_nodes(sequence):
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


def _consecutive(sequence: Sequence[Base], wanted: tuple[int, ...]) -> bool:
    """Whether the nodes with the identities ``wanted`` stand one after the other in ``sequence`` or a construct of it."""
    effective = tuple(
        item
        for item in sequence
        if kind_of(item) != "Comment" or directive(item) is not None
    )
    identities = tuple(id(item) for item in effective)
    if any(
        identities[start : start + len(wanted)] == wanted
        for start in range(len(identities) - len(wanted) + 1)
    ):
        return True
    return any(
        _consecutive(children_of(item), wanted)
        for item in effective
        if kind_of(item) in SEQUENCE_CONSTRUCTS
    )


def _select(
    routine: Routine,
    node: tuple[Base, ...],
    spans: Callable[[Base], tuple[int, int]],
) -> _Selection:
    """The serial counted loops of the chosen statements, which stand one after the other in the procedure."""
    nodes = node
    if not nodes:
        raise CompilationError("inline numerical region is empty")
    selected_span = (
        min(spans(item)[0] for item in nodes),
        max(spans(item)[1] for item in nodes),
    )
    # A detached DO can be a genuine original AST node while still belonging
    # to a larger team. Source identity alone must not turn it into serial work.
    _require_whole_groups(children_of(routine.execution), selected_span, spans)
    # An OpenMP group, its directives with its loop, is one operation. Ordinary comments belong to the exact
    # original selection, but are no operation beside the group. Keep that selection for completion authority.
    grouped = tuple(
        item
        for item in grouped_nodes(nodes)
        if kind_of(item) != "Comment" or directive(item) is not None
    )
    if len(grouped) == 1 and isinstance(grouped[0], tuple):
        nodes = grouped[0]
    elif len(grouped) == 1 or _do_constructs(grouped):
        nodes = grouped
    if directive(nodes[0]) is not None:
        # A loop under an OpenMP directive is the work of a whole team; only serial loops are extracted.
        raise CompilationError(_WHOLE_OPENMP_REGION)
    if not _do_constructs(nodes):
        raise CompilationError(
            "inline numerical region requires serial counted DO loops"
        )
    # Membership and sorted line numbers do not prove a serial group:
    # selecting two loops must not discard an intervening native call,
    # assignment or branch. Require their exact consecutive siblings.
    if len(nodes) > 1 and not _consecutive(
        children_of(routine.execution), tuple(id(item) for item in nodes)
    ):
        raise CompilationError(
            "serial numerical group requires consecutive original sibling loops"
        )
    return _Selection(node, tuple(nodes))


def _check_origin(routine: Routine, items: Iterable[Base]) -> None:
    """Require that each of the nodes is one of the procedure's own."""
    origin = {id(node) for node in walk(routine.execution)}
    if any(id(item) not in origin for item in items):
        raise CompilationError(
            "inline extraction nodes must belong to the original execution"
        )


# Statements and constructs that the loops of a region and the helpers they call may hold.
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
    """What the loops of a region, and the helpers they call, use and change."""

    # The helpers the loops reach, by qualified name, and every body with the procedure it is a part of.
    helpers: dict[str, Routine]
    bodies: list[tuple[Routine, Base]]
    # What the bodies name, by resource.
    used: dict[str, Binding]
    # The arrays they write, other than the procedure's own fixed arrays.
    writes: set[str] = field(default_factory=lambda: set())
    # The scalars they set; those of them that DO statements count, and those that statements assign.
    scalar_writes: set[str] = field(default_factory=lambda: set())
    iterators: set[str] = field(default_factory=lambda: set())
    assigned_scalars: set[str] = field(default_factory=lambda: set())
    # The procedure's own fixed arrays that they name, and those of them that they write.
    local_arrays: set[str] = field(default_factory=lambda: set())
    written_locals: set[str] = field(default_factory=lambda: set())


def _admit(
    analysis: SourceEffects,
    helpers: Mapping[str, Routine],
    bodies: Sequence[tuple[Routine, Base]],
) -> None:
    """Refuse bodies that hold what an entry cannot take, or that the sources watch the exception flags of."""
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
            if directive(item) is not None:
                raise CompilationError(
                    "nested inline OpenMP directives require a synchronization proof"
                )


def _used(
    analysis: SourceEffects,
    routine: Routine,
    bodies: Sequence[tuple[Routine, Base]],
) -> dict[str, Binding]:
    """What the bodies name, by resource: all but the variables that are a helper's own."""
    used: dict[str, Binding] = {}
    for owner, loop in bodies:
        own = (
            {id(binding) for binding in owner.scope.bindings.values()}
            if owner is not routine
            else frozenset()
        )
        for binding, reference in references(analysis, owner.scope, loop):
            if (
                owner is not routine
                and "parameter" not in binding.attributes
                and id(binding) in own
            ):
                continue  # Helper dummies/private storage belong to its worker.
            if element_count(binding, reference):
                continue  # SIZE of an array of derived type is read from one of its element fields.
            boundary = analysis.resource_identity_boundary(binding)
            if boundary:
                raise CompilationError(boundary)
            used[binding.root] = binding
    for binding in used.values():
        # The device copy of an array is as large as the array, and this one does not say how large it is.
        if any(
            kind_of(axis) == "Assumed_Size_Spec" for axis in binding.shape_nodes
        ):
            raise CompilationError(
                "an assumed-size array has no extent to keep on the device: "
                + binding.name
            )
    return used


def _record_write(
    analysis: SourceEffects,
    routine: Routine,
    effects: _Effects,
    binding: Binding | None,
    target: Base,
) -> None:
    """Note that the region writes ``binding`` through ``target``: a fixed array of its own, another array or a scalar."""
    if binding is None:
        raise CompilationError("unresolved inline assignment target")
    if "parameter" in binding.attributes:
        raise CompilationError(
            "inline region cannot write original PARAMETER storage"
        )
    if (
        _own(routine, binding.root)
        and binding.rank
        and not hasattr(binding, "component_object")
        and not binding.attributes & LASTING
    ):
        effects.local_arrays.add(binding.root)
    elif binding.rank:
        if kind_of(target) not in {"Name", "Part_Ref"} and not (
            kind_of(target) == "Data_Ref"
            and component_access(analysis, routine.scope, target).indices
        ):
            raise CompilationError(
                "inline whole-array assignments require separate allocation/effect proofs"
            )
        if binding.intent == "in":
            raise CompilationError(
                "inline region writes original INTENT(IN) storage"
            )
        effects.writes.add(binding.root)
    else:
        effects.scalar_writes.add(binding.root)
        effects.assigned_scalars.add(binding.root)


def _collect_writes(
    analysis: SourceEffects, routine: Routine, effects: _Effects
) -> None:
    """Note what the DO statements, the assignments and the calls of the bodies set."""
    for owner, loop in effects.bodies:
        for item in walk(loop):
            if kind_of(item) == "Block_Nonlabel_Do_Construct":
                name, _ = loop_iterator(item)
                binding = analysis._binding(
                    source_scope_for(analysis, item, owner.scope), name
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
                binding = analysis._binding(
                    source_scope_for(analysis, target, owner.scope), name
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
    """Note what a call of a helper sets through the dummies that are not INTENT(IN)."""
    helper, actuals = helper_actuals(analysis, owner, call)
    for formal, actual in zip(helper.arguments, actuals, strict=True):
        parameter = helper.scope.bindings.get(formal)
        if parameter is None or parameter.intent not in {"in", "out", "inout"}:
            raise CompilationError(
                "inline numerical helper requires explicit formal intents"
            )
        if parameter.intent == "in":
            continue
        name = actual.items[0] if kind_of(actual) == "Part_Ref" else actual
        binding = (
            analysis._binding(
                source_scope_for(analysis, actual, owner.scope), name
            )
            if kind_of(name) in {"Name", "Data_Ref"}
            else None
        )
        if owner is not routine and binding is owner.scope.bindings.get(
            str(name).lower()
        ):
            continue
        whole = (
            binding is not None and binding.rank and kind_of(actual) == "Name"
        )
        if (
            whole
            and _own(routine, binding.root)
            and binding.attributes & LASTING
        ):
            raise CompilationError(
                "inline helper array outputs require private storage in the original owner"
            )
        # A whole private fixed array is a per-item output, rather
        # than an external allocation-changing array assignment.
        if whole and not _own(routine, binding.root):
            if binding.intent == "in":
                raise CompilationError(
                    "inline helper writes original INTENT(IN) storage"
                )
            effects.writes.add(binding.root)
        else:
            _record_write(analysis, routine, effects, binding, actual)


def _check_scalar_writes(routine: Routine, effects: _Effects) -> None:
    """Require that the scalars the region sets are plain numeric or LOGICAL variables of the procedure's own.

    The scalars are asked in alphabetical order, so that a refusal names the same one in every run.
    """
    for root in sorted(effects.scalar_writes):
        binding = effects.used[root]
        if (
            not _own(routine, root)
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
    """What the loops and the helpers they call use and change, where an entry can take all of it."""
    helpers = helper_closure(analysis, routine, loops)
    bodies = [(routine, loop) for loop in loops] + [
        (helper, helper.execution) for helper in helpers.values()
    ]
    _admit(analysis, helpers, bodies)
    effects = _Effects(helpers, bodies, _used(analysis, routine, bodies))
    _collect_writes(analysis, routine, effects)
    _check_scalar_writes(routine, effects)
    # Read-only local fixed arrays can only be used if initialized inside the
    # reached numerical work. The ordinary frontend checks every scalarized
    # element's definition before use; they must not be captured as live arrays.
    effects.written_locals = set(effects.local_arrays)
    effects.local_arrays |= {
        root
        for root, binding in effects.used.items()
        if _own(routine, root)
        and binding.rank
        and not hasattr(binding, "component_object")
        and not binding.attributes & (LASTING | {"parameter"})
    }
    return effects


@dataclass
class _Privacy:
    """What the loops of a region keep to themselves, and what is read of it after them."""

    # The names that the OpenMP directives of the loops made private.
    openmp_private: set[str]
    # For a loop, by its identity: the private variables that an iteration may read before it sets them.
    undefined: dict[int, list[Binding]]
    # The loops without their statements, for the DO variables that are read after the region.
    final_iterators: tuple[str, ...]


def _undefined_scalars(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    effects: _Effects,
    private: Mapping[int, AbstractSet[str]],
) -> dict[int, list[Binding]]:
    """For each loop, the scalars its OpenMP directive made private that an iteration may read before it sets them.

    A scalar the original OpenMP directive of a loop made private has no value
    when an iteration starts: reading it before the iteration sets it reads
    nothing a previous iteration left. It is given one. Any other scalar that
    the region sets has to be set before it is read. ``private`` has the
    names each loop's directive made private, by the loop's identity.
    """
    undefined: dict[int, list[Binding]] = {}
    for loop in loops:
        for root in sorted(
            effects.scalar_writes & upward_reads(analysis, routine, (loop,))
        ):
            if effects.used[root].name.lower() in private[id(loop)]:
                undefined.setdefault(id(loop), []).append(effects.used[root])
    if effects.scalar_writes & upward_reads(analysis, routine, loops) - {
        binding.root for items in undefined.values() for binding in items
    }:
        raise CompilationError(
            "inline private scalar reads require a definition inside the region"
        )
    return undefined


def _check_local_arrays(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    effects: _Effects,
    privacy: _Privacy,
    private: Mapping[int, AbstractSet[str]],
    live: AbstractSet[str],
) -> None:
    """Require that the region can keep the procedure's fixed arrays as its own, and note those without values.

    ``live`` holds the variables that what follows the region may read. The arrays are asked in alphabetical
    order, so that a refusal names the same one in every run.
    """
    for root in sorted(effects.local_arrays):
        binding = effects.used[root]
        fixed_bounds(routine, binding)
        if binding.attributes & _UNCERTAIN_OR_VALUE:
            raise CompilationError(
                "inline private array association is uncertain: " + root
            )
        if (binding.dtype, binding.kind) not in NUMERIC_TYPES:
            raise CompilationError(
                "unsupported inline private array type: " + root
            )
        # What the region gives an array would be lost to what reads the array afterwards. An array it only
        # reads keeps the procedure's values whatever the region does with its own copy.
        if (
            root in effects.written_locals
            and binding.name.lower() not in privacy.openmp_private
            and root in live
        ):
            raise CompilationError(
                "inline private array is live after the region"
            )
        for loop in loops:
            # An array the loop's OpenMP directive made private has no values when an iteration starts either:
            # each iteration gives it some where it may be read before it is set.
            if (
                binding.name.lower() in private[id(loop)]
                and binding not in privacy.undefined.get(id(loop), ())
                and root in upward_reads(analysis, routine, (loop,))
            ):
                privacy.undefined.setdefault(id(loop), []).append(binding)


def _result_roots(analysis: SourceEffects, routine: Routine) -> set[str]:
    """The root of the result variable of a function, which its caller reads; none for a subroutine."""
    statement = part_of(routine.scope.node, "Function_Stmt")
    if statement is None:
        return set()
    suffix = statement.items[3]
    result = (
        next((item for item in walk(suffix, F.Name)), None)
        if suffix is not None
        else None
    )
    binding = analysis._binding(
        routine.scope, result if result is not None else statement.items[1]
    )
    return {binding.root} if binding is not None else set()


def _privacy(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    effects: _Effects,
    following: Sequence[Base],
    cyclic_following: Sequence[Base],
) -> _Privacy:
    """What the loops keep to themselves, where nothing after them reads what the region would have to give back."""
    private = {id(loop): _openmp_private(loop) for loop in loops}
    undefined = _undefined_scalars(analysis, routine, loops, effects, private)
    # Following native statements need a read/liveness proof, not numerical
    # eligibility. Original fixed metadata fields can carry index reads here
    # without becoming captures or authorizing their own GPU computation.
    following_analysis = copy.copy(analysis)
    following_analysis._native_metadata = True
    # The result of a function is read where the function returns.
    returned = _result_roots(analysis, routine)
    live = (
        upward_reads(following_analysis, routine, following)
        | upward_reads(following_analysis, routine, cyclic_following)
        | returned
    )
    # Nor has such a scalar a value after its loop: what follows does not read the region's. That holds for a
    # scalar that each loop which names it makes private; one that a loop shares keeps the value it leaves.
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
        final_iterators = loop_control(
            analysis,
            routine,
            loops,
            effects.scalar_writes & live_scalars,
            only_counted,
            (effects.scalar_writes - only_counted)
            | effects.writes
            | effects.written_locals,
        )
    privacy = _Privacy(openmp_private, undefined, final_iterators)
    _check_local_arrays(
        analysis, routine, loops, effects, privacy, private, live
    )
    return privacy


def _module_values(
    analysis: SourceEffects, routine: Routine, effects: _Effects
) -> set[str]:
    """The short arrays of modules that the region only reads, which an entry is given the values of.

    Such an array, the kinds of the six boundaries for one, needs no place on the
    device: the entry is given its values, and host code that reads it needs
    nothing back. The call names its elements, so the calling procedure must
    see the array under its name.
    """
    module_values: set[str] = set()
    for root, binding in effects.used.items():
        module = root.split("::", 1)[0]
        if (
            root in effects.writes
            or root in effects.local_arrays
            or not binding.rank
            or root.count("::") != 1
            or module not in analysis.modules
            or hasattr(binding, "component_object")
            or binding.dtype not in {"real", "integer"}
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
            or binding.attributes
            & (REACHABLE | {"parameter"} | _UNCERTAIN_OR_VALUE)
            or analysis._binding(routine.scope, binding.name) is not binding
        ):
            continue
        try:
            extents = [
                max(0, upper - lower + 1)
                for lower, upper in fixed_bounds(routine, binding)
            ]
        except CompilationError:
            continue
        if 1 <= math.prod(extents) <= _VALUED_ELEMENTS:
            module_values.add(root)
    return module_values


def _valued_arrays(
    routine: Routine,
    effects: _Effects,
    privacy: _Privacy,
    module_values: AbstractSet[str],
    captures: dict[str, Binding],
) -> dict[str, Valued]:
    """The short arrays that the region only reads, each with its elements, which become captures.

    A short local array that the region only reads holds the values the
    procedure gave it before: they come to the entry one scalar per element,
    and each iteration puts them into its own copy of the array.
    """
    valued: dict[str, Valued] = {}
    for root in sorted(
        (effects.local_arrays - effects.written_locals) | module_values
    ):
        binding = effects.used[root]
        bounds = fixed_bounds(routine, binding)
        count = math.prod(max(0, upper - lower + 1) for lower, upper in bounds)
        if (
            binding.name.lower() in privacy.openmp_private
            or count > _VALUED_ELEMENTS
            or binding.dtype not in {"real", "integer"}
        ):
            continue
        elements: list[ValuedElement] = []
        for subscript in _subscripts(bounds):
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
    """Require that an entry can be given each capture, and that there is an array and not too much among them.

    ``present`` are the optional arguments that are there wherever the region runs.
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
        if logical_field(binding):
            # Its values come to the entry as the INTEGER words they are stored in: read as whether a word is
            # not zero, and stored as one or zero.
            if binding.rank != 1:
                raise CompilationError(
                    "a LOGICAL field of a list is a scalar in each element: "
                    + binding.root
                )
        elif logical_words(binding):
            pass  # So do those of a default LOGICAL array.
        elif (
            binding.dtype,
            binding.kind,
        ) == DEFAULT_LOGICAL and not binding.rank:
            # A default LOGICAL scalar comes to the entry converted to the entry's own kind, so it is only read.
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
        if "allocatable" in binding.attributes and _own(routine, binding.root):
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
    """What of the things the region uses an entry keeps for itself, declares as constants or is given."""
    used = effects.used
    module_values = _module_values(analysis, routine, effects)
    private = {
        root: used[root]
        for root in sorted(
            effects.scalar_writes | effects.local_arrays | module_values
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
    valued = _valued_arrays(routine, effects, privacy, module_values, captures)
    interface = Interface(
        private, occupied, constants, captures, valued, module_values
    )
    _check_captures(
        analysis,
        routine,
        interface,
        effects.writes,
        _present_at(selection.raw[0]),
        preceding,
    )
    return interface


def _name_captures(interface: Interface) -> None:
    """Give each capture its name in the entry, and each axis of a captured array a name for its lower bound."""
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
    """Give each helper's copy its name, and note the lower bounds that the helpers declare for their array dummies.

    A helper may declare its array dummies with constant lower bounds. The
    copied helper declares them from one and shifts each element reference,
    which addresses the same element of the actual argument.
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
            try:
                interface.helper_lowers[id(binding)] = tuple(
                    1 if node is None else helper.scope.constant(node)
                    for node in binding.lower_bound_nodes
                )
            except CompilationError as error:
                raise CompilationError(
                    "inline helper array lower bounds must be constant"
                ) from error
            for name in walk(helper.execution, F.Name):
                if (
                    analysis._binding(helper.scope, name) is binding
                    and not (
                        kind_of(name.parent) == "Part_Ref"
                        and name.parent.items[0] is name
                    )
                    and not handed_on(analysis, helper, name, helpers)
                ):
                    raise CompilationError(ELEMENT_REFERENCES)
    interface.occupied.update(interface.helper_names.values())


def _region_identity(
    analysis: SourceEffects,
    routine: Routine,
    selection: _Selection,
    helpers: Mapping[str, Routine],
    constants: ConstantParameters,
) -> str:
    """What names a region: its procedure's source, its lines and loops, its helpers' sources and its constants."""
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


def _interface_declarations(
    routine: Routine,
    interface: Interface,
    writes: AbstractSet[str],
    readable: Callable[[Parameter], bool],
) -> tuple[list[Parameter], list[str]]:
    """The parameters of an entry, and the declarations of its constants, its parameters and its own variables.

    The lower bounds of the arrays come by VALUE: the caller evaluates them once it has bound the arrays. So does
    a scalar that the entry only reads where the caller can read it wherever the region is reached
    (``readable``), and a constant that the caller evaluates. Any other scalar comes by reference, which reads it
    only where the original statements would.
    """
    parameters: list[Parameter] = []
    declarations = list(interface.constants.declarations)
    evaluated = dict(interface.constants.evaluated)
    for binding in sorted(
        interface.captures.values(), key=lambda item: item.root
    ):
        name = interface.capture_names[binding.root]
        parameter = Parameter(name, binding.root, binding.rank)
        parameters.append(parameter)
        dtype = numerical_type(binding)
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
                parameters.append(Parameter(lower, binding.root, 0, axis))
                declarations.append(f"integer, value, intent(in) :: {lower}")
    declarations += [
        f"{numerical_type(binding)} :: {binding.name}"
        + (
            "(" + ",".join(fixed_shape(routine, binding)) + ")"
            if binding.rank
            else ""
        )
        for binding in sorted(
            interface.private.values(), key=lambda item: item.name
        )
    ]
    return parameters, declarations


def _named(alternatives: Iterable[str]) -> re.Pattern[str]:
    """What finds one of the names, each given as a pattern, where it stands as a name in a line."""
    return re.compile(
        _NAME_START + "(?:" + "|".join(alternatives) + ")" + _NAME_END
    )


def _with_initial_values(
    text: str,
    original: Base,
    routine: Routine,
    interface: Interface,
    undefined: Sequence[Binding],
) -> str:
    """The text of a rewritten loop with the values its iterations start with.

    ``undefined`` are the variables that the loop's OpenMP directive made
    private and that an iteration may read before it sets them: they are
    given zero. The elements of the arrays that come as values are given
    the values that come to the entry.
    """
    names = interface.capture_names
    # An array of a module may be named only in what the nest calls: every nest is given its values.
    filled = [
        valued
        for root, valued in sorted(interface.valued.items())
        if root in interface.module_values
        or _named([re.escape(valued.array.name)]).search(text)
    ]
    given = [
        f"{element.binding.name} = {names[element.binding.root]}"
        for valued in filled
        for element in valued.elements
    ]
    if not undefined and not given:
        return text
    lines = text.split("\n")
    opening = next(
        index for index, line in enumerate(lines) if _DO_LINE.match(line)
    )
    zero = {
        binding.root: ".false." if binding.dtype == "logical" else "0"
        for binding in undefined
    }
    first = [
        f"{name} = {zero[binding.root]}"
        for binding in sorted(undefined, key=lambda item: item.name)
        for name in _element_names(routine, binding)
    ]
    # A statement between two loops leaves only the outer one to run its iterations at once. The values
    # given never change, so where nothing else stands there the innermost of the loops that follow one
    # another sets them, as long as none of those loops reads the arrays for its bounds, itself or in
    # a procedure it calls. A bound that is one element of an array, at constant subscripts, is the
    # value given for it: the loops ahead of where the values are set read that. (An element that is
    # the same for the whole nest and stands under no condition is a scalar of its own there, see
    # ``_as_values``.)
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

    def given_values(line: str) -> str:
        for pattern, name in direct.items():
            line = pattern.sub(name, line)
        return line

    inner = opening
    lines[opening] = given_values(lines[opening])
    if first:
        # What the directive made private is each iteration's own, and with ``collapse`` an
        # iteration is one of all the loops it names: the values are set in the innermost of them,
        # so that no loop between has to wait for the iteration before.
        fresh = _named(re.escape(binding.name) for binding in undefined)
        wanted = _openmp_collapsed(original) - 1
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
        named = _named(
            [
                re.escape(_HELPER_PREFIX) + r"\d+",
                *(re.escape(valued.array.name) for valued in filled),
            ]
        )
        for index in range(opening + 1, len(lines)):
            if _DO_LINE.match(lines[index]) and not named.search(
                given_values(lines[index])
            ):
                lines[index] = given_values(lines[index])
                inner = index
            elif lines[index].strip() and not lines[index].lstrip().startswith(
                "!"
            ):
                break
    lines[inner + 1 : inner + 1] = first + given
    return "\n".join(lines)


def _module_source(
    module: str,
    procedure: str,
    parameters: Sequence[Parameter],
    declarations: Sequence[str],
    body: Sequence[str],
    helper_sources: Sequence[str],
) -> str:
    """The text of the module that holds an entry and the copies of its helpers."""
    return (
        "\n".join(
            fortran_lines(
                [
                    f"module {module}",
                    "implicit none",
                    "contains",
                    f"subroutine {procedure}("
                    + ",".join(item.name for item in parameters)
                    + ")",
                    *declarations,
                    *"\n".join(body).splitlines(),
                    *(
                        ["contains", *"\n".join(helper_sources).splitlines()]
                        if helper_sources
                        else []
                    ),
                    "end subroutine",
                    "end module",
                ]
            )
        )
        + "\n"
    )


def extract_region(
    analysis: SourceEffects,
    routine: Routine,
    node: tuple[Base, ...],
    *,
    preceding: Sequence[Base] = (),
    following: Sequence[Base] = (),
    cyclic_following: Sequence[Base] = (),
    spans: Callable[[Base], tuple[int, int]] = statement_span,
    readable: Callable[[Parameter], bool] = lambda _parameter: False,
) -> RegionExtraction:
    """Construct a bounded candidate from serial counted loops of the original procedure.

    ``spans`` gives the source lines of a node (see ``segments.Spans``), and ``readable`` whether the caller can
    read a scalar input wherever the region is reached, which the entry then takes by VALUE.
    """
    _check_routine(analysis, routine)
    selection = _select(routine, node, spans)
    loops = selection.loops
    _check_origin(routine, (*loops, *preceding, *following, *cyclic_following))
    effects = _collect_effects(analysis, routine, loops)
    privacy = _privacy(
        analysis, routine, loops, effects, following, cyclic_following
    )
    interface = _classify_interface(
        analysis, routine, selection, effects, privacy, preceding
    )
    _name_captures(interface)
    _name_helpers(analysis, interface, effects.helpers)
    rewriter = Rewriter(analysis, routine, effects.bodies, interface)
    identity = _region_identity(
        analysis, routine, selection, effects.helpers, interface.constants
    )
    module = _MODULE_PREFIX + identity[:_IDENTITY_DIGITS]
    parameters, declarations = _interface_declarations(
        routine, interface, effects.writes, readable
    )
    normalized = [
        _untile(analysis, routine, loop, effects.helpers) for loop in loops
    ]
    runtime_guards = tuple(
        dict.fromkeys(guard for _, guards in normalized for guard in guards)
    )
    body: list[str] = []
    for (loop, _), original in zip(normalized, loops, strict=True):
        body.append(
            _with_initial_values(
                str(rewriter.rewrite(loop, routine)),
                original,
                routine,
                interface,
                privacy.undefined.get(id(original), ()),
            )
        )
    declarations += [
        "integer :: " + name for name in rewriter.section_variables
    ]
    declarations += ["logical :: " + name for name in rewriter.flag_variables]
    runtime_guards = tuple(
        dict.fromkeys((*runtime_guards, *rewriter.section_guards))
    )
    helper_sources = [
        line
        for qualified, helper in effects.helpers.items()
        for line in rewriter.helper_source(qualified, helper)
    ]
    source = _module_source(
        module, _ENTRY, parameters, declarations, body, helper_sources
    )
    # A tile nest made a nest through the cells is no loop of the directive's: what it promised is not taken.
    promises = [
        _promise(original) if loop is original else None
        for (loop, _), original in zip(normalized, loops, strict=True)
    ]
    return RegionExtraction(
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
        independent=_promised_loops(source, promises) if any(promises) else (),
    )
