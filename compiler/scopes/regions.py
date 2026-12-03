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
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeGuard, overload

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import (
    component_access,
    references,
    source_scope_for,
)
from compiler.frontend.lowering import SCALARIZED_ELEMENTS
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    children_of,
    item_span,
    kind_of,
    part_of,
    required_part,
)
from compiler.ir import CompilationError
from compiler.ir.integers import INTEGER_MAX, fits_integer, integer_text
from compiler.scopes.constant_parameters import (
    integer_constant,
    outline_constants,
)
from compiler.scopes.numerical import LOGICAL_TYPES, NUMERIC_TYPES, Parameter
from compiler.scopes.segments import (
    Group,
    directive,
    fortran_lines,
    grouped_nodes,
    private_names,
    statement_span,
)

# The elements of a local array that comes to an entry as values, and the most variables an entry captures.
_VALUED_ELEMENTS = 16
_CAPTURES = 64


class _Text:
    """Statements written as they are, in place of one statement of a tree that is only written out."""

    def __init__(self, text: str):
        self.text = text

    def tofortran(self, tab: str = "", isfix: bool | None = None) -> str:
        return "\n".join(tab + line for line in self.text.split("\n"))

    def __str__(self) -> str:
        return self.text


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

    def write(self, directory: Path) -> Path:
        """Publish once, rejecting an accidental identity/content collision."""
        path = directory / (self.entry.split("::")[0] + ".f90")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text() != self.source:
            raise CompilationError("inline numerical artifact identity changed")
        path.write_text(self.source)
        return path

    def public(self) -> dict[str, Any]:
        return {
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
            **({"evaluated": dict(self.evaluated)} if self.evaluated else {}),
            **({"valued": list(self.valued)} if self.valued else {}),
        }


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


def _named(
    analysis: SourceEffects, routine: Routine, node: Base, arrays: bool
) -> set[str]:
    """Roots of the scalars, or of the arrays, that ``node`` may read.

    Where the statement uses something its references cannot be resolved for
    (an object whose association is uncertain, say), every name in it counts:
    more than it reads, which is the safe side for liveness.
    """
    try:
        return {
            binding.root
            for binding, _ in references(analysis, routine.scope, node)
            if bool(binding.rank) == arrays
        }
    except CompilationError:
        found = (
            analysis._binding(routine.scope, name)
            for name in walk(node, F.Name)
        )
        return {
            binding.root
            for binding in found
            if binding is not None and bool(binding.rank) == arrays
        }


def _scalar_reads(
    analysis: SourceEffects, routine: Routine, node: Base
) -> set[str]:
    result = _named(analysis, routine, node, False)
    # Passing a lexical procedure to a native call may expose its captures even
    # though no scalar occurs in the actual argument text.
    for name in walk(node, F.Name):
        helper = _helper(analysis, routine, name)
        if helper is not None:
            result.update(_host_associated_reads(analysis, routine, helper))
    return result


def _host_associated_reads(
    analysis: SourceEffects,
    routine: Routine,
    helper: Routine,
    active: frozenset[str] = frozenset(),
) -> set[str]:
    """Conservative lexical captures, including callbacks and entry bounds.

    This is liveness only. It neither executes a callee nor grants an effect or
    numerical proof. Potential hidden writes are conservatively live too.
    """
    owner = helper.scope.parent
    while owner is not None and owner is not routine.scope:
        owner = owner.parent
    if owner is None:
        return set()
    if helper.qualified in active or len(active) >= analysis.depth_limit:
        raise CompilationError(
            "inline scalar liveness needs a bounded nonrecursive lexical closure"
        )
    active = active | {helper.qualified}
    roots = {
        binding.root
        for binding in routine.scope.bindings.values()
        if not binding.rank
    }
    found: set[str] = set()
    children: dict[str, Routine] = {}
    for part in (
        part_of(helper.scope.node, "Specification_Part"),
        helper.execution,
    ):
        if part is None:
            continue
        try:
            found.update(
                [
                    binding.root
                    for binding, _ in references(analysis, helper.scope, part)
                    if binding.root in roots
                ]
            )
        except CompilationError:
            # Something in it cannot be resolved: every name of the host that it mentions counts as read.
            named = (
                analysis._binding(helper.scope, name)
                for name in walk(part, F.Name)
            )
            found.update(
                binding.root
                for binding in named
                if binding is not None and binding.root in roots
            )
        for name in walk(part, F.Name):
            child = _helper(analysis, helper, name)
            if child is not None:
                children[child.qualified] = child
    for child in children.values():
        found.update(_host_associated_reads(analysis, routine, child, active))
    return found


def _element_names(routine: Routine, binding: Binding) -> list[str]:
    """The variable, or for an array of rank two or more each of its elements, as assignment targets."""
    if binding.rank < 2:
        return [binding.name]
    return [
        f"{binding.name}({','.join(str(index) for index in subscript)})"
        for subscript in _subscripts(_fixed_bounds(routine, binding))
    ]


def _openmp_private(loop: Base) -> set[str]:
    """The scalars that the ``!$fort private`` comment of the loop's DO statement names.

    The preparation writes it there where it removes the loop's OpenMP directive.
    """
    opening = next(
        item for item in loop.content if kind_of(item) == "Nonlabel_Do_Stmt"
    )
    names: set[str] = set()
    for item in loop.content:
        if (
            kind_of(item) == "Comment"
            and getattr(item, "item", None) is not None
            and item_span(item)[0] == item_span(opening)[0]
        ):
            names |= private_names(str(item))
    return names


def _logical_field(binding: Binding) -> bool:
    """A default LOGICAL field of the elements of a list: the entry reads the words it is stored in."""
    return "element_field" in binding.attributes and binding.dtype == "logical"


def _helper(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Routine | None:
    candidates = analysis._candidates(routine.scope, name)
    if len(candidates) != 1:
        return None
    return analysis.numerical_helpers.get(candidates[0])


# Statements a PURE procedure may not hold, or that act on storage beyond the procedure's own.
_IMPURE = frozenset(
    {
        "Write_Stmt",
        "Print_Stmt",
        "Read_Stmt",
        "Open_Stmt",
        "Close_Stmt",
        "Inquire_Stmt",
        "Backspace_Stmt",
        "Rewind_Stmt",
        "Endfile_Stmt",
        "Flush_Stmt",
        "Wait_Stmt",
        "Stop_Stmt",
        "Error_Stop_Stmt",
        "Pointer_Assignment_Stmt",
        "Allocate_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Entry_Stmt",
        "Data_Stmt",
        "Goto_Stmt",
        "Computed_Goto_Stmt",
    }
)


def _declared_pure(helper: Routine) -> bool:
    statement = part_of(helper.scope.node, "Subroutine_Stmt") or required_part(
        helper.scope.node, "Function_Stmt"
    )
    prefixes = [
        str(prefix).lower() for prefix in children_of(statement.items[0])
    ]
    if "impure" in prefixes:
        return False
    return any(prefix in {"pure", "elemental"} for prefix in prefixes)


def _pure(
    analysis: SourceEffects, helper: Routine, visiting: tuple[str, ...] = ()
) -> bool:
    """Whether a helper does what a PURE procedure may, whether or not it says so.

    It changes nothing but its own locals and its dummies that have INTENT(OUT)
    or INTENT(INOUT), keeps nothing from one call to the next, does no input
    or output, does not stop the program, and calls only procedures that are
    pure in the same sense or intrinsic. Every dummy has an INTENT, as in a
    PURE procedure. Such a helper can be inlined like one declared PURE.
    """
    if _declared_pure(helper):
        return True
    if helper.qualified in visiting or len(visiting) >= analysis.depth_limit:
        return False
    visiting = (*visiting, helper.qualified)
    own = helper.qualified + "::"
    for name, binding in helper.scope.bindings.items():
        if name in helper.arguments:
            if binding.intent is None and not binding.attributes & {"value"}:
                return False
        elif binding.root.startswith(own) and binding.attributes & {
            "save",
            "pointer",
            "target",
            "allocatable",
        }:
            return False
    specification = part_of(helper.scope.node, "Specification_Part")
    for declaration in (
        walk(specification, F.Entity_Decl) if specification is not None else ()
    ):
        name = str(declaration.items[0]).lower()
        binding = helper.scope.bindings.get(name)
        # An initialized local keeps its value from one call to the next.
        if (
            declaration.items[3] is not None
            and binding is not None
            and "parameter" not in binding.attributes
        ):
            return False
    if any(kind_of(node) in _IMPURE for node in walk(helper.execution)):
        return False
    for statement in walk(helper.execution, F.Assignment_Stmt):
        target = statement.items[0]
        while kind_of(target) in {"Part_Ref", "Data_Ref"}:
            target = target.items[0]
        binding = (
            analysis._binding(helper.scope, target)
            if kind_of(target) == "Name"
            else None
        )
        if binding is None:
            return False
        if binding.root.startswith("argument::"):
            if binding.intent not in {"out", "inout"}:
                return False
        elif not binding.root.startswith(own):
            return False
    for node in walk(helper.execution):
        if (
            kind_of(node) not in {"Call_Stmt", "Part_Ref", "Function_Reference"}
            or kind_of(node.items[0]) != "Name"
        ):
            continue
        child = _helper(analysis, helper, node.items[0])
        if child is not None:
            if not _pure(analysis, child, visiting):
                return False
        elif kind_of(node) == "Call_Stmt":
            return False
    return True


def _helper_actuals(
    analysis: SourceEffects,
    routine: Routine,
    node: Base,
    *,
    allow_omitted_optional: bool = False,
) -> tuple[Routine | None, tuple[Any, ...]]:
    """Resolve ordinary numerical calls without evaluating their actuals."""
    if kind_of(node) == "Call_Stmt":
        name, arguments = node.items
    elif kind_of(node) in {
        "Part_Ref",
        "Function_Reference",
        "Structure_Constructor",
    }:
        name, arguments = node.items[:2]
    else:
        return None, ()
    if kind_of(name) != "Name":
        return None, ()
    helper = _helper(analysis, routine, name)
    if helper is None:
        return None, ()
    actuals: dict[str, Any] = {}
    seen: set[str] = set()
    positional = 0
    for value in children_of(arguments):
        keyword = kind_of(value) == "Actual_Arg_Spec"
        if keyword:
            formal, value = str(value.items[0]).lower(), value.items[1]
        else:
            if seen or positional >= len(helper.arguments):
                raise CompilationError(
                    "inline numerical helper argument association is unsupported"
                )
            formal = helper.arguments[positional]
            positional += 1
        if formal not in helper.arguments or formal in actuals:
            raise CompilationError(
                "inline numerical helper argument association is ambiguous"
            )
        actuals[formal] = value
        if keyword:
            seen.add(formal)
    missing = set(helper.arguments) - set(actuals)
    if missing:
        if not allow_omitted_optional or any(
            name not in helper.scope.bindings
            or "optional" not in helper.scope.bindings[name].attributes
            for name in missing
        ):
            raise CompilationError(
                "inline numerical helper requires all original arguments"
            )
        actuals.update((name, None) for name in missing)
    return helper, tuple(actuals[name] for name in helper.arguments)


def _element_count(binding: Binding, reference: Base) -> bool:
    """Whether ``reference`` names an array of derived type only to ask for its SIZE."""
    parent = getattr(getattr(reference, "parent", None), "parent", None)
    return (
        binding.rank == 1
        and str(binding.dtype).lower().startswith("type")
        and kind_of(reference) == "Name"
        and kind_of(parent) == "Intrinsic_Function_Reference"
        and str(parent.items[0]).lower() == "size"
        and len(children_of(parent.items[1])) == 1
    )


def _helper_closure(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> dict[str, Routine]:
    """Borrow only reached, explicitly pure source helpers and their captures."""
    result: dict[str, Routine] = {}
    active: list[str] = []

    def visit(owner: Routine, body: Base | None) -> None:
        # A field subscript is syntactically a Part_Ref too. Its component
        # name must not resolve as a same-spelling lexical procedure.
        component_selectors = {
            id(part)
            for reference in walk(body, F.Data_Ref)
            for part in reference.items
        }
        for item in walk(body):
            if id(item) in component_selectors:
                continue
            if kind_of(item) not in {
                "Call_Stmt",
                "Part_Ref",
                "Function_Reference",
                "Structure_Constructor",
            }:
                continue
            helper, _ = _helper_actuals(analysis, owner, item)
            if helper is None:
                if kind_of(item) == "Call_Stmt":
                    raise CompilationError(
                        "unsupported inline numerical statement: unresolved source helper"
                    )
                continue
            if helper.qualified in active:
                raise CompilationError(
                    "recursive inline numerical helper closure is unsupported"
                )
            if helper.qualified in result:
                continue
            if not _pure(analysis, helper):
                raise CompilationError(
                    "inline numerical helper changes or keeps more than its own arguments and locals"
                )
            if (
                len(active) + 1 >= analysis.depth_limit
                or len(result) >= analysis.procedure_limit
            ):
                raise CompilationError(
                    "inline numerical helper closure budget exceeded"
                )
            result[helper.qualified] = helper
            active.append(helper.qualified)
            visit(helper, helper.execution)
            active.pop()

    for loop in loops:
        visit(routine, loop)
    return result


def _validate_real_varargs(
    analysis: SourceEffects, routine: Routine, node: Base | None
) -> None:
    """The supported native contract proves unordered two-operand MIN/MAX.

    Longer real expressions can be reassociated by the native compiler. Until
    that ordering is characterized, new source closures retain native execution
    unless every operand is an explicitly finite numeric literal.
    """

    def dtype(value: Base) -> str | None:
        kind = kind_of(value)
        if kind == "Real_Literal_Constant":
            return "real"
        if kind == "Int_Literal_Constant":
            return "integer"
        if kind in {"Name", "Part_Ref"}:
            binding = analysis._binding(
                routine.scope, value if kind == "Name" else value.items[0]
            )
            return binding.dtype if binding is not None else None
        if kind == "Intrinsic_Function_Reference":
            name = str(value.items[0]).lower()
            if name in {
                "size",
                "lbound",
                "ubound",
                "int",
                "nint",
                "ceiling",
                "floor",
                "kind",
            }:
                return "integer"
            if name in {"real", "sqrt", "sin", "cos", "acos", "exp", "log"}:
                return "real"
            children = children_of(value.items[1])
        else:
            children = children_of(value)
        types = {
            dtype(child)
            for child in children
            if not isinstance(child, (str, int))
        }
        return (
            "real"
            if "real" in types
            else "integer"
            if types == {"integer"}
            else None
        )

    def finite_literal(value: Base) -> bool:
        kind = kind_of(value)
        if kind in {"Real_Literal_Constant", "Int_Literal_Constant"}:
            return math.isfinite(
                float(value.items[0].lower().replace("d", "e"))
            )
        items = getattr(value, "items", ())
        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            return finite_literal(items[1])
        if kind == "Parenthesis":
            return finite_literal(items[1])
        return False

    for item in walk(node):
        if kind_of(item) != "Intrinsic_Function_Reference" or str(
            item.items[0]
        ).lower() not in {"min", "max"}:
            continue
        arguments = tuple(
            value.items[1] if kind_of(value) == "Actual_Arg_Spec" else value
            for value in children_of(item.items[1])
        )
        if (
            len(arguments) > 2
            and any(dtype(value) != "integer" for value in arguments)
            and not all(finite_literal(value) for value in arguments)
        ):
            raise CompilationError(
                "inline real MIN/MAX with more than two operands needs proven finite values or a supported native ordering contract"
            )


def _intrinsic_shadowed(
    analysis: SourceEffects, routine: Routine, name: str
) -> bool:
    scope: Scope | None = routine.scope
    while scope is not None:
        if name in scope.externals or name in scope.procedure_arguments:
            return True
        scope = scope.parent
    return bool(
        analysis._binding(routine.scope, name)
        or analysis._candidates(routine.scope, F.Name(name))
    )


def _do_constructs(nodes: Sequence[Group]) -> TypeGuard[Sequence[Base]]:
    """Whether each of the nodes is a DO construct."""
    return all(kind_of(item) == "Block_Nonlabel_Do_Construct" for item in nodes)


def _iterator(node: Base) -> tuple[str, tuple[Base, ...]]:
    header = next(
        (
            item
            for item in children_of(node)
            if kind_of(item) == "Nonlabel_Do_Stmt"
        ),
        None,
    )
    control = header.items[1] if header is not None else None
    counted = (
        control.items[1]
        if control is not None and kind_of(control) == "Loop_Control"
        else None
    )
    if not counted or len(counted) != 2 or kind_of(counted[0]) != "Name":
        raise CompilationError(
            "inline numerical regions require counted DO loops"
        )
    return str(counted[0]).lower(), tuple(counted[1])


def _loop_control(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    live: AbstractSet[str],
    iterators: AbstractSet[str],
    changed: AbstractSet[str],
) -> tuple[str, ...]:
    """The loops of a region without their statements, for the DO variables that are read after it.

    A counted loop leaves its variable with a value that only its bounds
    decide, so the loops alone, run on the host after the entry, leave the
    variables as the region would. That holds for a variable that only DO
    statements set (``iterators``), whose loops are not under a condition, and
    whose bounds read nothing the region changes (``changed``). Loops that
    hold no such variable are left out. Returns the lines, or raises when a
    variable in ``live`` is not of that kind.
    """
    refusal = CompilationError(
        "inline loop-written scalar is live after the region"
    )
    if live - iterators:
        raise refusal

    def variable(loop: Base) -> str:
        return analysis._binding(
            source_scope_for(analysis, loop, routine.scope), _iterator(loop)[0]
        ).root

    def control(loop: Base, enclosing: frozenset[str], depth: int) -> list[str]:
        name, bounds = _iterator(loop)
        root = variable(loop)
        inner: list[str] = []
        for child in children_of(loop):
            if kind_of(child) == "Block_Nonlabel_Do_Construct":
                inner += control(child, enclosing | {root}, depth + 1)
            elif any(
                variable(item) in live
                for item in walk(child, F.Block_Nonlabel_Do_Construct)
            ):
                raise refusal  # Whether that loop runs is decided by the statements left out.
        if not inner and root not in live:
            return []
        read = {
            binding.root
            for bound in bounds
            for binding, _ in references(analysis, routine.scope, bound)
        }
        if read & (changed | (iterators - enclosing)):
            raise refusal
        margin = "  " * depth
        return [
            f"{margin}do {name} = {', '.join(str(bound) for bound in bounds)}",
            *inner,
            f"{margin}end do",
        ]

    return tuple(
        line for loop in loops for line in control(loop, frozenset(), 0)
    )


def _fixed_bounds(
    routine: Routine, binding: Binding
) -> tuple[tuple[int, int], ...]:
    """The constant bounds of a local array, ``(lower, upper)`` per axis, within the element budget."""
    if not binding.rank or len(binding.shape_nodes) != binding.rank:
        raise CompilationError(
            "inline private arrays require constant explicit bounds"
        )
    result: list[tuple[int, int]] = []
    elements = 1
    scope = binding.declaring_scope or routine.scope
    for axis in binding.shape_nodes:
        if kind_of(axis) != "Explicit_Shape_Spec" or axis.items[1] is None:
            raise CompilationError(
                "inline private arrays require constant explicit bounds"
            )
        try:
            lower = (
                scope.constant(axis.items[0])
                if axis.items[0] is not None
                else 1
            )
            upper = scope.constant(axis.items[1])
        except CompilationError as error:
            raise CompilationError(
                "inline private arrays require constant explicit bounds"
            ) from error
        if not fits_integer(lower) or not fits_integer(upper):
            raise CompilationError(
                "inline private array bounds exceed the INTEGER ABI"
            )
        elements *= max(0, upper - lower + 1)
        result.append((lower, upper))
    if elements > SCALARIZED_ELEMENTS:
        raise CompilationError(
            "inline private array exceeds the bounded element budget"
        )
    return tuple(result)


def _fixed_shape(routine: Routine, binding: Binding) -> tuple[str, ...]:
    """The shape of a local array with constant bounds, as its declaration writes it."""
    return tuple(
        f"{integer_text(lower)}:{integer_text(upper)}"
        for lower, upper in _fixed_bounds(routine, binding)
    )


def _subscripts(bounds: Sequence[tuple[int, int]]) -> list[tuple[int, ...]]:
    """Every subscript of an array with these bounds, in array element order."""
    subscripts: list[tuple[int, ...]] = [()]
    for lower, upper in reversed(bounds):
        subscripts = [
            (index, *rest)
            for index in range(lower, upper + 1)
            for rest in subscripts
        ]
    return subscripts


def _untile(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    helpers: Mapping[str, Routine],
) -> tuple[Base, tuple[str, ...], tuple[dict[str, str], ...]]:
    """Prove a perfect rectangular tile nest, with reached-point runtime guards.

    Only the coordinate enumeration changes. The ordinary dependence proof
    still establishes independence after this normalization; this function
    never authorizes a stencil recurrence or an index-as-data tile coordinate.
    """
    chain: list[Base] = []
    current = loop
    while kind_of(current) == "Block_Nonlabel_Do_Construct":
        chain.append(current)
        body = tuple(
            child
            for child in children_of(current)
            if kind_of(child)
            not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}
        )
        if len(body) != 1 or kind_of(body[0]) != "Block_Nonlabel_Do_Construct":
            break
        current = body[0]
    if len(chain) < 2 or len(chain) % 2:
        return loop, (), ()
    dimensions = len(chain) // 2
    outer, inner = chain[:dimensions], chain[dimensions:]
    domains: list[dict[str, str]] = []
    guards: list[str] = []

    def check(value: Base) -> None:
        """A bound that is not a variable is a constant of the INTEGER ABI."""
        binding = (
            analysis._binding(routine.scope, value)
            if kind_of(value) == "Name"
            else None
        )
        if binding is not None and "parameter" not in binding.attributes:
            return
        constant = routine.scope.constant(value)
        if not fits_integer(constant):
            raise CompilationError("inline tile bound exceeds the INTEGER ABI")

    for tile, cells in zip(outer, inner, strict=True):
        tile_name, tile_bounds = _iterator(tile)
        index_name, cell_bounds = _iterator(cells)
        if len(tile_bounds) != 3 or len(cell_bounds) != 2:
            return loop, (), ()
        lower, upper, step = tile_bounds
        for value in (lower, upper, step):
            if kind_of(value) == "Name":
                continue
            try:
                constant = routine.scope.constant(value)
                if not fits_integer(constant):
                    return loop, (), ()
            except CompilationError:
                return loop, (), ()
        if str(cell_bounds[0]).lower() != tile_name:
            return loop, (), ()
        ceiling = cell_bounds[1]
        if (
            kind_of(ceiling) != "Intrinsic_Function_Reference"
            or str(ceiling.items[0]).lower() != "min"
        ):
            return loop, (), ()
        if _intrinsic_shadowed(analysis, routine, "min"):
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
            return loop, (), ()
        for value in (lower, upper, step):
            if kind_of(value) == "Name":
                binding = analysis._binding(routine.scope, value)
                if binding is None or binding.signature() != ("integer", 4, 0):
                    raise CompilationError(
                        "inline tile bounds require default INTEGER scalars"
                    )
                if str(value).lower() == "c_int64_t":
                    raise CompilationError(
                        "inline tile guard INTEGER kind namespace conflicts"
                    )
        if _intrinsic_shadowed(analysis, routine, "int"):
            raise CompilationError(
                "inline tile guard conversion intrinsic is shadowed"
            )
        predicates = [
            f"int({step},kind=c_int64_t) > 0_c_int64_t",
            f"int({upper},kind=c_int64_t) + int({step},kind=c_int64_t) <= {INTEGER_MAX}_c_int64_t",
        ]
        guards += predicates
        for value in (step, upper, lower):
            check(value)
        domains.append(
            {
                "tile_iterator": tile_name,
                "iterator": index_name,
                "lower": str(lower),
                "upper": str(upper),
            }
        )
    tile_names = {domain["tile_iterator"] for domain in domains}
    numerical_body = tuple(
        child
        for child in children_of(inner[-1])
        if kind_of(child) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}
    )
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
            f"do {domain['iterator']}={domain['lower']},{domain['upper']}"
        )
        replacement.item = header.item
        clone.content = [replacement, *result, ending]
        result = (clone,)
    return result[0], tuple(guards), tuple(domains)


def _upward_reads(
    analysis: SourceEffects, routine: Routine, nodes: Iterable[Base]
) -> set[str]:
    """Conservative scalar liveness, including original DO final values."""
    return _exposed_reads(analysis, routine, nodes)[0]


def _exposed_reads(
    analysis: SourceEffects, routine: Routine, nodes: Iterable[Base]
) -> tuple[set[str], set[str]]:
    """The scalars statements may read before they set them, and those they set whichever way they run."""
    defined: set[str] = set()
    reads: set[str] = set()
    for node in nodes:
        kind = kind_of(node)
        if kind == "Comment":
            continue
        if kind == "Assignment_Stmt":
            target, _, value = node.items
            own = _scalar_reads(analysis, routine, value)
            if kind_of(target) != "Name":
                own |= _scalar_reads(analysis, routine, target)
            reads |= own - defined
            binding = (
                analysis._binding(routine.scope, target)
                if kind_of(target) == "Name"
                else None
            )
            if binding and not binding.rank:
                defined.add(binding.root)
        elif kind == "Block_Nonlabel_Do_Construct":
            name, bounds = _iterator(node)
            reads |= (
                set[str]().union(
                    *(
                        _scalar_reads(analysis, routine, bound)
                        for bound in bounds
                    )
                )
                - defined
            )
            index = analysis._binding(routine.scope, name)
            if index:
                defined.add(index.root)
            body: Sequence[Base] = tuple(
                item
                for item in children_of(node)
                if kind_of(item)
                not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}
            )
            reads |= _upward_reads(analysis, routine, body) - defined
        elif kind == "Call_Stmt":
            helper, actuals = _helper_actuals(
                analysis, routine, node, allow_omitted_optional=True
            )
            if helper is None:
                reads |= _scalar_reads(analysis, routine, node) - defined
                continue
            reads |= _host_associated_reads(analysis, routine, helper) - defined
            outputs: set[str] = set()
            for formal, actual in zip(helper.arguments, actuals, strict=True):
                if actual is None:
                    continue  # An absent optional has no caller storage to observe or define.
                binding = helper.scope.bindings.get(formal)
                if binding is None:
                    # Native continuations can take procedure arguments. This
                    # is liveness, not a numerical-callee proof: retain every
                    # possible actual/callback capture and infer no definition.
                    reads |= _scalar_reads(analysis, routine, actual) - defined
                    if (
                        kind_of(actual) != "Name"
                        or _helper(analysis, routine, actual) is None
                    ):
                        # A dynamic callback may capture any original local;
                        # a later coherent native fallback cannot reconstruct
                        # a loop iterator discarded by an earlier GPU worker.
                        reads |= {
                            value.root
                            for value in routine.scope.bindings.values()
                            if not value.rank
                        } - defined
                    continue
                target = (
                    analysis._binding(routine.scope, actual)
                    if kind_of(actual) == "Name"
                    else None
                )
                if binding.intent != "out":
                    reads |= _scalar_reads(analysis, routine, actual) - defined
                if (
                    binding.intent in {"out", "inout"}
                    and target
                    and not target.rank
                ):
                    outputs.add(target.root)
            defined |= outputs
        elif kind == "If_Construct":
            body = []
            branches: list[set[str]] = []
            for child in children_of(node):
                if kind_of(child) in {
                    "If_Then_Stmt",
                    "Else_If_Stmt",
                    "Else_Stmt",
                    "End_If_Stmt",
                }:
                    if kind_of(child) != "If_Then_Stmt":
                        exposed, known = _exposed_reads(analysis, routine, body)
                        reads |= exposed - defined
                        branches.append(known)
                    body = []
                    reads |= _scalar_reads(analysis, routine, child) - defined
                else:
                    body.append(child)
            # What one branch sets is set after the IF only where one of the branches always runs and each
            # of them sets it.
            if any(
                kind_of(child) == "Else_Stmt" for child in children_of(node)
            ):
                defined |= set.intersection(*branches)
        else:
            # Unknown calls can read any referenced scalar; their conditional
            # writes do not establish a subsequent definition.
            reads |= _scalar_reads(analysis, routine, node) - defined
    return reads, defined


def _upward_array_reads(
    analysis: SourceEffects, routine: Routine, nodes: Iterable[Base]
) -> set[str]:
    """Whole-private-array liveness across original following operations.

    A helper INTENT(OUT) defines a new private value before its later reads.
    Element writes alone do not establish a complete array definition here.
    The numerical frontend separately proves every used output element.
    """

    def reads(node: Base) -> set[str]:
        return _named(analysis, routine, node, True)

    defined: set[str] = set()
    incoming: set[str] = set()
    for node in nodes:
        kind = kind_of(node)
        if kind == "Comment":
            continue
        if kind == "Call_Stmt":
            helper, actuals = _helper_actuals(
                analysis, routine, node, allow_omitted_optional=True
            )
            if helper is None:
                incoming |= reads(node) - defined
                continue
            outputs: set[str] = set()
            for formal, actual in zip(helper.arguments, actuals, strict=True):
                if actual is None:
                    continue
                parameter = helper.scope.bindings.get(formal)
                binding = (
                    analysis._binding(routine.scope, actual)
                    if kind_of(actual) == "Name"
                    else None
                )
                if parameter is None or parameter.intent != "out":
                    incoming |= reads(actual) - defined
                if (
                    parameter
                    and parameter.intent == "out"
                    and binding
                    and binding.rank
                ):
                    outputs.add(binding.root)
            defined |= outputs
        elif kind == "Assignment_Stmt":
            target, _, value = node.items
            incoming |= reads(value) - defined
            if kind_of(target) == "Name":
                binding = analysis._binding(routine.scope, target)
                if binding and binding.rank:
                    defined.add(binding.root)
        elif kind == "Block_Nonlabel_Do_Construct":
            _, bounds = _iterator(node)
            incoming |= (
                set[str]().union(*(reads(bound) for bound in bounds)) - defined
            )
            body = tuple(
                child
                for child in children_of(node)
                if kind_of(child)
                not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}
            )
            incoming |= _upward_array_reads(analysis, routine, body) - defined
        elif kind == "If_Construct":
            branch: list[Base] = []
            for child in children_of(node):
                if kind_of(child) in {
                    "If_Then_Stmt",
                    "Else_If_Stmt",
                    "Else_Stmt",
                    "End_If_Stmt",
                }:
                    incoming |= (
                        _upward_array_reads(analysis, routine, branch) - defined
                    )
                    branch = []
                    incoming |= reads(child) - defined
                else:
                    branch.append(child)
            incoming |= _upward_array_reads(analysis, routine, branch) - defined
        else:
            incoming |= reads(node) - defined
    return incoming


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
    if binding.attributes & {
        "target",
        "pointer",
        "optional",
        "volatile",
        "asynchronous",
    }:
        raise CompilationError(
            "inline local allocation may escape or have uncertain association"
        )
    if _intrinsic_shadowed(analysis, routine, "allocated"):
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


def extract_region(
    analysis: SourceEffects,
    routine: Routine,
    node: tuple[Base, ...],
    *,
    preceding: Sequence[Base] = (),
    following: Sequence[Base] = (),
    cyclic_following: Sequence[Base] = (),
    spans: Callable[[Base], tuple[int, int]] = statement_span,
) -> RegionExtraction:
    """Construct a bounded candidate from serial counted loops of the original procedure.

    ``spans`` gives the source lines of a node (see ``segments.Spans``).
    """
    # The original procedure keeps its declarations and initialization. Only
    # declarations actually borrowed by this region need numerical support.
    # Implicit typing, interfaces and uncertain imports still cannot establish
    # an authority for an unresolved name below.
    specification_issues = [
        issue
        for issue in routine.issues
        if issue != "specification effect unavailable: Derived_Type_Def"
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
        raise CompilationError(
            "inline OpenMP association requires its complete original source region"
        )
    nodes = node
    if not nodes:
        raise CompilationError("inline numerical region is empty")
    selected_span = (
        min(statement_span(item)[0] for item in nodes),
        max(statement_span(item)[1] for item in nodes),
    )

    def complete_original_groups(sequence: Sequence[Base]) -> None:
        for group in grouped_nodes(sequence):
            if isinstance(group, tuple):
                first, last = spans(group[0])[0], spans(group[-1])[1]
                if (
                    selected_span[0] <= last
                    and first <= selected_span[1]
                    and not (
                        selected_span[0] <= first and last <= selected_span[1]
                    )
                ):
                    raise CompilationError(
                        "inline OpenMP association requires its complete original source region"
                    )
            elif kind_of(group) in {"If_Construct", "Associate_Construct"}:
                first, last = spans(group)
                if selected_span[0] <= last and first <= selected_span[1]:
                    complete_original_groups(group.content)

    # A detached DO can be a genuine original AST node while still belonging
    # to a larger team. Source identity alone must not turn it into serial work.
    complete_original_groups(children_of(routine.execution))
    # fparser attaches an associated !$OMP DO prefix to its DO construct.
    # Peel only that original structural prefix; do not authorize a projected
    # routine or arbitrary foreign AST as source-backed numerical work.
    # Ordinary comments can precede an attached OpenMP prefix. They belong to
    # the exact original selection, but do not create an execution operation
    # beside the joined group. Keep that selection for completion authority.
    grouped = tuple(
        item
        for item in grouped_nodes(nodes)
        if kind_of(item) != "Comment" or directive(item) is not None
    )
    if len(grouped) == 1 and isinstance(grouped[0], tuple):
        nodes = grouped[0]
    elif len(grouped) == 1 or all(
        kind_of(item) == "Block_Nonlabel_Do_Construct" for item in grouped
    ):
        nodes = grouped
    if directive(nodes[0]) is not None:
        # A loop under an OpenMP directive is the work of a whole team; only serial loops are extracted.
        raise CompilationError(
            "inline OpenMP association requires its complete original source region"
        )
    if not _do_constructs(nodes):
        raise CompilationError(
            "inline numerical region requires serial counted DO loops"
        )
    if len(nodes) > 1:
        # Membership and sorted line numbers do not prove a serial group:
        # selecting two loops must not discard an intervening native call,
        # assignment or branch. Require their exact consecutive siblings.
        wanted = tuple(id(item) for item in nodes)

        def consecutive(sequence: Sequence[Base]) -> bool:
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
                consecutive(children_of(item))
                for item in effective
                if kind_of(item)
                in {
                    "If_Construct",
                    "Associate_Construct",
                    "Block_Construct",
                    "Block_Nonlabel_Do_Construct",
                }
            )

        if not consecutive(children_of(routine.execution)):
            raise CompilationError(
                "serial numerical group requires consecutive original sibling loops"
            )
    loops = nodes
    original_nodes = {id(item) for item in walk(routine.execution)}
    for item in (*nodes, *preceding, *following, *cyclic_following):
        if id(item) in original_nodes:
            continue
        related = False
        if kind_of(item) == "Block_Nonlabel_Do_Construct":
            for original in walk(
                routine.execution, F.Block_Nonlabel_Do_Construct
            ):
                children = list(original.content)
                while children and kind_of(children[0]) == "Comment":
                    children.pop(0)
                if len(children) == len(item.content) and all(
                    left is right
                    for left, right in zip(children, item.content, strict=True)
                ):
                    related = True
                    break
        if not related:
            raise CompilationError(
                "inline extraction nodes must belong to the original execution"
            )
    helpers = _helper_closure(analysis, routine, loops)
    bodies = [(routine, loop) for loop in loops] + [
        (helper, helper.execution) for helper in helpers.values()
    ]
    vector_reduction = any(
        kind_of(item) == "Intrinsic_Function_Reference"
        and str(item.items[0]).lower() in {"sum", "dot_product"}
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
    admitted = {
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
    for owner, loop in bodies:
        if helpers or vector_reduction:
            _validate_real_varargs(analysis, owner, loop)
        for item in walk(loop):
            if (
                hasattr(item, "content")
                or kind_of(item).endswith("_Stmt")
                or getattr(item, "item", None) is not None
            ) and kind_of(item) not in admitted:
                raise CompilationError(
                    "unsupported inline numerical statement: " + kind_of(item)
                )
            if directive(item) is not None:
                raise CompilationError(
                    "nested inline OpenMP directives require a synchronization proof"
                )

    used: dict[str, Binding] = {}
    for owner, loop in bodies:
        for binding, _reference in references(analysis, owner.scope, loop):
            if (
                owner is not routine
                and "parameter" not in binding.attributes
                and any(binding is own for own in owner.scope.bindings.values())
            ):
                continue  # Helper dummies/private storage belong to its worker.
            if _element_count(binding, _reference):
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
    writes: set[str] = set()
    scalar_writes: set[str] = set()
    iterators: set[str] = set()
    local_arrays: set[str] = set()
    assigned_scalars: set[str] = set()

    def write(binding: Binding | None, target: Base) -> None:
        if binding is None:
            raise CompilationError("unresolved inline assignment target")
        if "parameter" in binding.attributes:
            raise CompilationError(
                "inline region cannot write original PARAMETER storage"
            )
        if (
            binding.root.startswith(routine.qualified + "::")
            and binding.rank
            and not hasattr(binding, "component_object")
            and not binding.attributes
            & {"save", "allocatable", "pointer", "target"}
        ):
            local_arrays.add(binding.root)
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
            writes.add(binding.root)
        else:
            scalar_writes.add(binding.root)
            assigned_scalars.add(binding.root)

    for owner, loop in bodies:
        for item in walk(loop):
            if kind_of(item) == "Block_Nonlabel_Do_Construct":
                name, _ = _iterator(item)
                binding = analysis._binding(
                    source_scope_for(analysis, item, owner.scope), name
                )
                if binding is None:
                    raise CompilationError("undeclared inline loop iterator")
                if owner is not routine and binding is owner.scope.bindings.get(
                    name
                ):
                    continue
                scalar_writes.add(binding.root)
                iterators.add(binding.root)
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
                write(binding, target)
            elif kind_of(item) == "Call_Stmt":
                helper, actuals = _helper_actuals(analysis, owner, item)
                for formal, actual in zip(
                    helper.arguments, actuals, strict=True
                ):
                    parameter = helper.scope.bindings.get(formal)
                    if parameter is None or parameter.intent not in {
                        "in",
                        "out",
                        "inout",
                    }:
                        raise CompilationError(
                            "inline numerical helper requires explicit formal intents"
                        )
                    if parameter.intent == "in":
                        continue
                    name = (
                        actual.items[0]
                        if kind_of(actual) == "Part_Ref"
                        else actual
                    )
                    binding = (
                        analysis._binding(
                            source_scope_for(analysis, actual, owner.scope),
                            name,
                        )
                        if kind_of(name) in {"Name", "Data_Ref"}
                        else None
                    )
                    if (
                        owner is not routine
                        and binding
                        is owner.scope.bindings.get(str(name).lower())
                    ):
                        continue
                    if (
                        binding is not None
                        and binding.rank
                        and kind_of(actual) == "Name"
                        and binding.root.startswith(routine.qualified + "::")
                        and binding.attributes
                        & {"save", "allocatable", "pointer", "target"}
                    ):
                        raise CompilationError(
                            "inline helper array outputs require private storage in the original owner"
                        )
                    # A whole private fixed array is a per-item output, rather
                    # than an external allocation-changing array assignment.
                    if (
                        binding is not None
                        and binding.rank
                        and kind_of(actual) == "Name"
                        and not binding.root.startswith(
                            routine.qualified + "::"
                        )
                    ):
                        if binding.intent == "in":
                            raise CompilationError(
                                "inline helper writes original INTENT(IN) storage"
                            )
                        writes.add(binding.root)
                    else:
                        write(binding, actual)
    for root in scalar_writes:
        binding = used[root]
        if (
            not root.startswith(routine.qualified + "::")
            or "save" in binding.attributes
            or binding.rank
        ):
            raise CompilationError(
                "inline scalar effects must remain in the original owner: "
                + root
            )
        if binding.attributes & {
            "target",
            "pointer",
            "allocatable",
            "optional",
            "volatile",
            "asynchronous",
            "value",
        }:
            raise CompilationError(
                "inline private scalar association is uncertain: " + root
            )
        if (binding.dtype, binding.kind) not in NUMERIC_TYPES | LOGICAL_TYPES:
            raise CompilationError(
                "unsupported inline private scalar type: " + root
            )
        if root in iterators and (binding.dtype, binding.kind) != (
            "integer",
            4,
        ):
            raise CompilationError(
                "inline loop iterators require default INTEGER: " + root
            )
    # A scalar the original OpenMP directive of a loop made private has no value when an iteration starts:
    # reading it before the iteration sets it reads nothing a previous iteration left. It is given one.
    undefined: dict[int, list[Binding]] = {}
    for loop in loops:
        named = _openmp_private(loop)
        for root in scalar_writes & _upward_reads(analysis, routine, (loop,)):
            if used[root].name.lower() in named:
                undefined.setdefault(id(loop), []).append(used[root])
    if scalar_writes & _upward_reads(analysis, routine, loops) - {
        binding.root for items in undefined.values() for binding in items
    }:
        raise CompilationError(
            "inline private scalar reads require a definition inside the region"
        )
    # Following native statements need a read/liveness proof, not numerical
    # eligibility. Original fixed metadata fields can carry index reads here
    # without becoming captures or authorizing their own GPU computation.
    following_analysis = copy.copy(analysis)
    following_analysis._native_metadata = True
    live_scalars = _upward_reads(
        following_analysis, routine, following
    ) | _upward_reads(following_analysis, routine, cyclic_following)
    # Nor has such a scalar a value after its loop: what follows does not read the region's.
    private_names = set[str]().union(*(_openmp_private(loop) for loop in loops))
    live_scalars -= {
        root
        for root in scalar_writes
        if used[root].name.lower() in private_names
    }
    final_iterators: tuple[str, ...] = ()
    if scalar_writes & live_scalars:
        only_counted = iterators - assigned_scalars
        final_iterators = _loop_control(
            analysis,
            routine,
            loops,
            scalar_writes & live_scalars,
            only_counted,
            (scalar_writes - only_counted) | writes | local_arrays,
        )
    # Read-only local fixed arrays can only be used if initialized inside the
    # reached numerical work. The ordinary frontend checks every scalarized
    # element's definition before use; they must not be captured as live arrays.
    written_locals = set(local_arrays)
    local_arrays |= {
        root
        for root, binding in used.items()
        if root.startswith(routine.qualified + "::")
        and binding.rank
        and not hasattr(binding, "component_object")
        and not binding.attributes
        & {"save", "allocatable", "pointer", "target", "parameter"}
    }
    for root in local_arrays:
        binding = used[root]
        _fixed_bounds(routine, binding)
        if binding.attributes & {
            "optional",
            "volatile",
            "asynchronous",
            "value",
        }:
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
            root in written_locals
            and binding.name.lower() not in private_names
            and root
            in (
                _upward_array_reads(following_analysis, routine, following)
                | _upward_array_reads(
                    following_analysis, routine, cyclic_following
                )
            )
        ):
            raise CompilationError(
                "inline private array is live after the region"
            )
        for loop in loops:
            # An array the loop's OpenMP directive made private has no values when an iteration starts either:
            # each iteration gives it some where it may be read before it is set.
            if (
                binding.name.lower() in _openmp_private(loop)
                and binding not in undefined.get(id(loop), ())
                and root in _upward_array_reads(analysis, routine, (loop,))
            ):
                undefined.setdefault(id(loop), []).append(binding)
    # A short array of a module that the region only reads, such as the kinds of the six boundaries, needs no
    # place on the device either: the entry is given its values, and host code that reads it needs nothing back.
    # The call names its elements, so the calling procedure must see the array under its name.
    module_values: set[str] = set()
    for root, binding in used.items():
        module = root.split("::", 1)[0]
        if (
            root in writes
            or root in local_arrays
            or not binding.rank
            or root.count("::") != 1
            or module not in analysis.modules
            or hasattr(binding, "component_object")
            or binding.dtype not in {"real", "integer"}
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
            or binding.attributes
            & {
                "allocatable",
                "pointer",
                "target",
                "parameter",
                "optional",
                "volatile",
                "asynchronous",
                "value",
            }
            or analysis._binding(routine.scope, binding.name) is not binding
        ):
            continue
        try:
            extents = [
                max(0, upper - lower + 1)
                for lower, upper in _fixed_bounds(routine, binding)
            ]
        except CompilationError:
            continue
        if 1 <= math.prod(extents) <= _VALUED_ELEMENTS:
            module_values.add(root)
    private = {
        root: used[root]
        for root in sorted(scalar_writes | local_arrays | module_values)
    }
    occupied = {binding.name for binding in used.values()}
    occupied.update(
        name for helper in helpers.values() for name in helper.scope.bindings
    )
    constants = outline_constants(
        analysis, routine, used.values(), occupied, _fixed_shape
    )
    captures = {
        root: binding
        for root, binding in used.items()
        if root not in private and "parameter" not in binding.attributes
    }
    captures.update(
        (binding.root, binding) for binding in constants.scalar_captures
    )
    # A short local array that the region only reads holds the values the procedure gave it before: they come
    # to the entry one scalar per element, and each iteration puts them into its own copy of the array.
    valued: dict[str, tuple[Binding, list[Binding]]] = {}
    for root in sorted((local_arrays - written_locals) | module_values):
        binding = used[root]
        bounds = _fixed_bounds(routine, binding)
        count = math.prod(max(0, upper - lower + 1) for lower, upper in bounds)
        if (
            binding.name.lower() in private_names
            or count > _VALUED_ELEMENTS
            or binding.dtype not in {"real", "integer"}
        ):
            continue
        values: list[Binding] = []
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
            values.append(element)
        valued[root] = (binding, values)
    for binding in captures.values():
        if binding.attributes & {
            "pointer",
            "optional",
            "volatile",
            "asynchronous",
            "value",
        }:
            raise CompilationError(
                "inline capture association is uncertain: " + binding.root
            )
        if _logical_field(binding):
            # Its values come to the entry as the INTEGER words they are stored in: read as whether a word is
            # not zero, and stored as one or zero.
            if binding.rank != 1:
                raise CompilationError(
                    "a LOGICAL field of a list is a scalar in each element: "
                    + binding.root
                )
        elif (binding.dtype, binding.kind, binding.rank) == ("logical", 4, 0):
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
        if "allocatable" in binding.attributes and binding.root.startswith(
            routine.qualified + "::"
        ):
            _check_allocation(analysis, routine, binding, preceding)
    if not any(binding.rank for binding in captures.values()):
        raise CompilationError(
            "inline numerical candidate has no array resources"
        )
    if len(captures) > _CAPTURES:
        raise CompilationError("inline numerical capture budget exceeded")
    capture_names = {root: binding.name for root, binding in captures.items()}
    for index, (root, binding) in enumerate(sorted(captures.items())):
        if (
            hasattr(binding, "component_object")
            or "parameter" in binding.attributes
            or root.endswith(")")
        ):
            name = (
                "fort_region_field_"
                if hasattr(binding, "component_object")
                else "fort_region_value_"
                if root.endswith(")")
                else "fort_region_parameter_"
            ) + str(index)
            if name in occupied:
                raise CompilationError(
                    "inline field parameter namespace conflicts"
                )
            occupied.add(name)
            capture_names[root] = name
    arrays = {
        capture_names[root]: binding
        for root, binding in captures.items()
        if binding.rank
    }
    lowers: dict[tuple[str, int], str] = {}
    for name, binding in arrays.items():
        for axis in range(1, binding.rank + 1):
            lower = f"fort_region_lb_{name}_{axis}"
            if lower in occupied:
                raise CompilationError(
                    "inline lower-bound parameter namespace conflicts"
                )
            occupied.add(lower)
            lowers[name, axis] = lower

    helper_names = {
        name: "fort_helper_" + str(index) for index, name in enumerate(helpers)
    }
    if any(name in occupied for name in helper_names.values()):
        raise CompilationError(
            "inline helper entry namespace conflicts with original source"
        )
    # A helper may declare its array dummies with constant lower bounds. The
    # copied helper declares them from one and shifts each element reference,
    # which addresses the same element of the actual argument.
    helper_lowers: dict[int, tuple[int, ...]] = {}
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
                helper_lowers[id(binding)] = tuple(
                    1 if node is None else helper.scope.constant(node)
                    for node in binding.lower_bound_nodes
                )
            except CompilationError as error:
                raise CompilationError(
                    "inline helper array lower bounds must be constant"
                ) from error
            for name in walk(helper.execution, F.Name):
                if analysis._binding(helper.scope, name) is binding and not (
                    kind_of(name.parent) == "Part_Ref"
                    and name.parent.items[0] is name
                ):
                    raise CompilationError(
                        "inline helper arrays with lower bounds require element references"
                    )
    occupied.update(helper_names.values())
    section_variables: list[str] = []
    # Flags that stand for LOGICAL fields in calls that may change them.
    flag_variables: list[str] = []
    section_guards: list[str] = []

    def normalized_indices(
        name: str, indices: Sequence[Any], owner: Routine
    ) -> list[str]:
        if len(indices) != arrays[name].rank:
            raise CompilationError(
                "inline numerical array accesses require rank-preserving indices"
            )
        rendered: list[str] = []
        for axis, index in enumerate(indices, 1):
            lower = lowers[name, axis]

            if kind_of(index) != "Subscript_Triplet":
                rendered.append(f"({transformed(index, owner)}) - {lower} + 1")
                continue
            start, stop, step = index.items
            try:
                stride = 1 if step is None else owner.scope.constant(step)
            except CompilationError as error:
                raise CompilationError(
                    "inline array slices require a constant nonzero stride"
                ) from error
            if not fits_integer(stride) or not stride:
                raise CompilationError(
                    "inline array slices require a constant nonzero INTEGER stride"
                )
            original_lower = F.Name(lower)
            original_upper = F.Level_2_Expr(
                f"({lower} + (SIZE({name},{axis}) - 1))"
            )
            # Fortran uses declared bounds for omitted endpoints regardless of
            # stride. In particular, a(::-1) need not denote a reversed array.
            start = original_lower if start is None else start
            stop = original_upper if stop is None else stop
            # Omitted endpoints above already use normalized descriptor names;
            # transform only original expressions, never synthetic source names.
            first = (
                str(start)
                if start is original_lower or start is original_upper
                else str(transformed(start, owner))
            )
            last = (
                str(stop)
                if stop is original_lower or stop is original_upper
                else str(transformed(stop, owner))
            )
            rendered.append(
                f"({first}) - {lower} + 1 : ({last}) - {lower} + 1 : {stride}"
            )
        return rendered

    def stored_word(value: Base, owner: Routine) -> str | None:
        """The word a LOGICAL field of one element of a list is stored in, as the entry names it; None otherwise."""
        if kind_of(value) != "Data_Ref":
            return None
        try:
            access = component_access(
                analysis, source_scope_for(analysis, value, owner.scope), value
            )
        except CompilationError:
            return None
        if (
            not _logical_field(access.binding)
            or access.binding.root not in captures
            or not access.indices
        ):
            return None
        name = capture_names[access.binding.root]
        return (
            name
            + "("
            + ",".join(normalized_indices(name, access.indices, owner))
            + ")"
        )

    @overload
    def transformed(
        value: Sequence[Any], owner: Routine = ...
    ) -> Sequence[Any]: ...

    @overload
    def transformed(value: object, owner: Routine = ...) -> object: ...

    def transformed(value: object, owner: Routine = routine) -> object:
        if isinstance(value, (tuple, list)):
            return type(value)(transformed(child, owner) for child in value)
        if not isinstance(value, Base):
            return value
        kind = kind_of(value)
        if (
            kind == "Assignment_Stmt"
            and (word := stored_word(value.items[0], owner)) is not None
        ):
            # A LOGICAL field is stored as the word that is true or false.
            return _Text(
                f"IF ({transformed(value.items[2], owner)}) THEN\n  {word} = 1\nELSE\n  {word} = 0\nEND IF"
            )
        if kind == "If_Stmt":
            # An action that takes several statements needs the construct.
            action = transformed(value.items[1], owner)
            if isinstance(action, _Text):
                return _Text(
                    f"IF ({transformed(value.items[0], owner)}) THEN\n{action.tofortran('  ')}\nEND IF"
                )
            result = copy.copy(value)
            result.items = (transformed(value.items[0], owner), action)
            return result
        if kind == "Call_Stmt":
            helper, actuals = _helper_actuals(analysis, owner, value)
            flags: dict[int, tuple[str, str, str]] = {}
            for formal, actual in zip(
                helper.arguments if helper is not None else (),
                actuals,
                strict=False,
            ):
                word = (
                    stored_word(actual, owner) if actual is not None else None
                )
                declared = (
                    helper.scope.bindings.get(formal)
                    if helper is not None
                    else None
                )
                if word is not None and (
                    declared is None or declared.intent != "in"
                ):
                    flags[id(actual)] = (
                        f"fort_region_flag_{len(flag_variables)}",
                        word,
                        declared.intent
                        if declared is not None and declared.intent
                        else "inout",
                    )
                    flag_variables.append(flags[id(actual)][0])
            if flags:
                # The call may change a LOGICAL field: it is given a flag of its own, which holds the field's
                # value before the call unless the call only sets it, and whose value the field takes after.
                arguments = copy.copy(value.items[1])
                arguments.items = tuple(
                    F.Name(flags[id(item)][0])
                    if id(item) in flags
                    else transformed(item, owner)
                    for item in value.items[1].items
                )
                call = copy.copy(value)
                call.items = (
                    F.Name(helper_names[helper.qualified]),
                    arguments,
                    *value.items[2:],
                )
                return _Text(
                    "\n".join(
                        [
                            *(
                                f"{flag} = ({word} /= 0)"
                                for flag, word, intent in flags.values()
                                if intent != "out"
                            ),
                            str(call),
                            *(
                                f"IF ({flag}) THEN\n  {word} = 1\nELSE\n  {word} = 0\nEND IF"
                                for flag, word, _ in flags.values()
                            ),
                        ]
                    )
                )
        if kind == "Assignment_Stmt" and owner is routine:
            target = value.items[0]
            base = target.items[0] if kind_of(target) == "Part_Ref" else target
            target_binding = analysis._binding(owner.scope, base)
            bounded = kind_of(target) == "Part_Ref" and any(
                kind_of(index) == "Subscript_Triplet"
                and any(child is not None for child in index.items)
                for index in children_of(target.items[1])
            )
            if not bounded and not (
                target_binding and target_binding.root in private
            ):
                from compiler.scopes.section_operations import (
                    expand_full_sections,
                )

                expanded = expand_full_sections(
                    analysis, routine, value, section_variables, section_guards
                )
                if expanded is not None:
                    return transformed(expanded, owner)
        if kind == "Data_Ref":
            access = component_access(
                analysis, source_scope_for(analysis, value, owner.scope), value
            )
            binding = access.binding
            if binding.root not in captures:
                raise CompilationError(
                    "inline field is not a proved original capture"
                )
            name = capture_names[binding.root]
            if not access.indices:
                return F.Name(name)
            rendered = normalized_indices(name, access.indices, owner)
            if _logical_field(binding):
                return F.Parenthesis(
                    "(" + name + "(" + ",".join(rendered) + ") /= 0)"
                )
            return F.Part_Ref(name + "(" + ",".join(rendered) + ")")
        if kind == "Comment":
            return value
        if kind == "Actual_Arg_Spec":
            result = copy.copy(value)
            result.items = (value.items[0], transformed(value.items[1], owner))
            return result
        if kind == "End_Do_Stmt":
            return copy.copy(value)
        if kind == "Nonlabel_Do_Stmt":
            result = copy.copy(value)
            result.items = (value.items[0], transformed(value.items[1], owner))
            return result
        if kind == "Intrinsic_Function_Reference":
            intrinsic = str(value.items[0]).lower()
            if _intrinsic_shadowed(analysis, owner, intrinsic):
                raise CompilationError(
                    "inline numerical intrinsic is shadowed: " + intrinsic
                )
        helper, _ = _helper_actuals(analysis, owner, value)
        if helper is not None:
            result = copy.copy(value)
            result.items = (
                F.Name(helper_names[helper.qualified]),
                transformed(value.items[1], owner),
                *value.items[2:],
            )
            return result
        binding = (
            analysis._binding(owner.scope, value.items[0])
            if kind == "Part_Ref"
            else None
        )
        captured_array = (
            binding is not None and binding.root in captures and binding.rank
        )
        private_array = (
            binding is not None
            and binding.rank
            and (
                binding.root in private
                or binding.root in constants.names
                or binding is owner.scope.bindings.get(binding.name)
            )
        )
        if kind == "Part_Ref" and not captured_array and not private_array:
            name = str(value.items[0]).lower()
            found = (
                analysis._candidates(
                    source_scope_for(analysis, value, owner.scope),
                    value.items[0],
                )
                if name == "ieee_is_nan"
                and len(children_of(value.items[1])) == 1
                else ()
            )
            if found and all(
                item.removeprefix("$intrinsic::").startswith(
                    "ieee_arithmetic::"
                )
                for item in found
            ):
                # IEEE_IS_NAN of IEEE_ARITHMETIC, the intrinsic module or a source module that stands in
                # for it where the compiler has none: the comparison that only a NaN fails.
                operand = str(
                    transformed(children_of(value.items[1])[0], owner)
                )
                return F.Expr(f"(({operand}) /= ({operand}))")
            if _intrinsic_shadowed(analysis, owner, name):
                raise CompilationError(
                    "inline numerical intrinsic is shadowed: " + name
                )
        if kind == "Part_Ref" and captured_array:
            name = capture_names[binding.root]
            indices = children_of(value.items[1])
            rendered = normalized_indices(name, indices, owner)
            return F.Part_Ref(name + "(" + ",".join(rendered) + ")")
        if (
            kind == "Part_Ref"
            and binding is not None
            and id(binding) in helper_lowers
        ):
            indices = children_of(value.items[1])
            if len(indices) != binding.rank or any(
                kind_of(index) == "Subscript_Triplet" for index in indices
            ):
                raise CompilationError(
                    "inline helper arrays with lower bounds require element references"
                )
            rendered = [
                f"({transformed(index, owner)}) - ({lower}) + 1"
                for index, lower in zip(
                    indices, helper_lowers[id(binding)], strict=True
                )
            ]
            return F.Part_Ref(
                str(value.items[0]) + "(" + ",".join(rendered) + ")"
            )
        if kind == "Intrinsic_Function_Reference" and str(
            value.items[0]
        ).lower() in {"lbound", "ubound", "size"}:
            intrinsic = str(value.items[0]).lower()
            if _intrinsic_shadowed(analysis, owner, intrinsic):
                raise CompilationError(
                    "inline array inquiry intrinsic is shadowed"
                )
            arguments = children_of(value.items[1])
            original_array = (
                analysis._binding(
                    source_scope_for(analysis, arguments[0], owner.scope),
                    arguments[0],
                )
                if arguments and kind_of(arguments[0]) in {"Name", "Data_Ref"}
                else None
            )
            if original_array is not None and _element_count(
                original_array, arguments[0]
            ):
                # Every element field has the extent of its array of derived type, along its last axis: a
                # vector field has its own axis ahead of it.
                fields = sorted(
                    (name, captures[root].rank)
                    for root, name in capture_names.items()
                    if getattr(captures[root], "component_object", None)
                    is not None
                    and captures[root].component_object.root
                    == original_array.root
                    and "element_field" in captures[root].attributes
                )
                if not fields:
                    raise CompilationError(
                        "SIZE of an array of derived type needs one of its fields in the region"
                    )
                name, rank = fields[0]
                return F.Intrinsic_Function_Reference(
                    f"SIZE({name})" if rank == 1 else f"SIZE({name},{rank})"
                )
            if (
                original_array is None
                or original_array.root not in captures
                or not original_array.rank
            ):
                raise CompilationError(
                    "inline array inquiry requires an original array descriptor"
                )
            name = capture_names[original_array.root]
            if intrinsic == "size":
                # Full-layout shape is unchanged by coordinate rebasing.
                result = copy.copy(value)
                actuals = copy.copy(value.items[1])
                actuals.items = (
                    F.Name(name),
                    *transformed(arguments[1:], owner),
                )
                result.items = (value.items[0], actuals)
                return result
            else:
                if (
                    len(arguments) != 2
                    or kind_of(arguments[1]) != "Int_Literal_Constant"
                ):
                    raise CompilationError(
                        "inline bounds inquiries require a constant scalar DIM"
                    )
                axis = int(str(arguments[1]).split("_")[0])
                if (name, axis) not in lowers:
                    raise CompilationError(
                        "inline bounds inquiry DIM is outside the original rank"
                    )
                if intrinsic == "lbound":
                    return F.Name(lowers[name, axis])
                return F.Level_2_Expr(
                    f"({lowers[name, axis]} + (SIZE({name},{axis}) - 1))"
                )
        if kind == "Name":
            statement = part_of(owner.scope.node, "Function_Stmt")
            if (
                statement is not None
                and statement.items[3] is None
                and str(value).lower() == str(statement.items[1]).lower()
            ):
                return F.Name(helper_names[owner.qualified])
            binding = analysis._binding(owner.scope, value)
            if binding and "parameter" in binding.attributes:
                if binding.root in constants.names:
                    return F.Name(constants.names[binding.root])
                if binding.root in captures:
                    return F.Name(capture_names[binding.root])
                if (
                    owner is not routine
                    and binding is owner.scope.bindings.get(binding.name)
                ) or binding.dtype == "real":
                    return copy.copy(value)
                # Resolve kinds/constants in the original lexical scope; a new
                # module cannot silently acquire a same-spelling imported value.
                if binding.dtype != "integer" or binding.kind != 4:
                    raise CompilationError(
                        "inline numerical constants currently require default INTEGER"
                    )
                return integer_constant(owner.scope, value)
        if (
            kind in {"Real_Literal_Constant", "Int_Literal_Constant"}
            and value.items[1] is not None
        ):
            selector = owner.scope.constant(value.items[1])
            result = copy.copy(value)
            result.items = (value.items[0], str(selector))
            return result
        result = copy.copy(value)
        for attribute in ("content", "items"):
            if hasattr(value, attribute):
                setattr(
                    result,
                    attribute,
                    transformed(getattr(value, attribute), owner),
                )
        return result

    span = (statement_span(nodes[0])[0], statement_span(nodes[-1])[1])
    helper_identity = "\0".join(
        qualified + "\0" + analysis.sources[str(helper.scope.path)]
        for qualified, helper in sorted(helpers.items())
    )
    identity = sha256(
        (
            analysis.sources[str(routine.scope.path)]
            + "\0"
            + routine.qualified
            + "\0"
            + str(span)
            + "\0"
            + "\n".join(map(str, nodes))
            + "\0"
            + helper_identity
            + ("\0" + constants.identity if constants.identity else "")
        ).encode()
    ).hexdigest()
    module, procedure = "fort_inline_" + identity[:12], "region"
    parameters: list[Parameter] = []
    declarations = list(constants.declarations)

    def numerical_type(binding: Binding) -> str:
        # The numerical ABI uses default INTEGER and its C-bool LOGICAL model.
        # Their original kinds were checked above. Real temporaries must retain
        # their precision as well as the array/scalar captures.
        if _logical_field(binding):
            return "integer"
        return (
            binding.dtype
            if binding.dtype in {"integer", "logical"}
            else f"{binding.dtype}({binding.kind})"
        )

    for binding in sorted(captures.values(), key=lambda item: item.root):
        name = capture_names[binding.root]
        parameters.append(Parameter(name, binding.root, binding.rank))
        dtype = numerical_type(binding)
        shape = (
            "(" + ",".join(":" for _ in range(binding.rank)) + ")"
            if binding.rank
            else ""
        )
        intent = "inout" if binding.root in writes else "in"
        declarations.append(f"{dtype}, intent({intent}) :: {name}{shape}")
        if binding.rank:
            for axis in range(1, binding.rank + 1):
                lower = lowers[name, axis]
                parameters.append(Parameter(lower, binding.root, 0, axis))
                declarations.append(f"integer, intent(in) :: {lower}")
    declarations += [
        f"{numerical_type(binding)} :: {binding.name}"
        + (
            "(" + ",".join(_fixed_shape(routine, binding)) + ")"
            if binding.rank
            else ""
        )
        for binding in sorted(private.values(), key=lambda item: item.name)
    ]
    normalized = [_untile(analysis, routine, loop, helpers) for loop in loops]
    runtime_guards = tuple(
        dict.fromkeys(guard for _, guards, _ in normalized for guard in guards)
    )
    body: list[str] = []
    for (loop, _, _), original in zip(normalized, loops, strict=True):
        text = str(transformed(loop))
        # An array of a module may be named only in what the nest calls: every nest is given its values.
        filled = [
            (array, values)
            for root, (array, values) in sorted(valued.items())
            if root in module_values
            or re.search(rf"(?i)(?<![\w%]){re.escape(array.name)}(?!\w)", text)
        ]
        given = [
            f"{element.name} = {capture_names[element.root]}"
            for _array, values in filled
            for element in values
        ]
        if id(original) in undefined or given:
            lines = text.split("\n")
            opening = next(
                index
                for index, line in enumerate(lines)
                if re.match(r"(?i)\s*do\b", line)
            )
            zero = {
                binding.root: ".false." if binding.dtype == "logical" else "0"
                for binding in undefined.get(id(original), ())
            }
            first = [
                f"{name} = {zero[binding.root]}"
                for binding in sorted(
                    undefined.get(id(original), ()), key=lambda item: item.name
                )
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
                    r"(?i)(?<![\w%])"
                    + re.escape(array.name)
                    + r"\s*\(\s*"
                    + r"\s*,\s*".join(
                        re.escape(index)
                        for index in element.name[
                            len(array.name) + 1 : -1
                        ].split(",")
                    )
                    + r"\s*\)"
                ): capture_names[element.root]
                for array, values in filled
                for element in values
            }

            def given_values(
                line: str, direct: Mapping[re.Pattern[str], str] = direct
            ) -> str:
                for pattern, name in direct.items():
                    line = pattern.sub(name, line)
                return line

            inner = opening
            lines[opening] = given_values(lines[opening])
            named = (
                re.compile(
                    "(?i)(?<![\\w%])(?:fort_helper_\\d+|"
                    + "|".join(re.escape(array.name) for array, _ in filled)
                    + ")(?!\\w)"
                )
                if filled
                else None
            )
            if not first and named is not None:
                for index in range(opening + 1, len(lines)):
                    if re.match(
                        r"(?i)\s*do\b", lines[index]
                    ) and not named.search(given_values(lines[index])):
                        lines[index] = given_values(lines[index])
                        inner = index
                    elif lines[index].strip() and not lines[
                        index
                    ].lstrip().startswith("!"):
                        break
            lines[inner + 1 : inner + 1] = first + given
            text = "\n".join(lines)
        body.append(text)
    declarations += ["integer :: " + name for name in section_variables]
    declarations += ["logical :: " + name for name in flag_variables]
    runtime_guards = tuple(dict.fromkeys((*runtime_guards, *section_guards)))
    helper_sources: list[str] = []
    for qualified, helper in helpers.items():
        statement = part_of(
            helper.scope.node, "Subroutine_Stmt"
        ) or required_part(helper.scope.node, "Function_Stmt")
        function = kind_of(statement) == "Function_Stmt"
        header = copy.copy(statement)
        prefix = transformed(statement.items[0], helper)
        if not _declared_pure(helper):
            # The analysis found it pure; the entry's own copy says so.
            prefix = F.Prefix(
                ("pure " + str(prefix)) if prefix is not None else "pure"
            )
        header.items = (
            prefix,
            F.Name(helper_names[qualified]),
            *statement.items[2:],
        )
        local_declarations: list[str] = []
        for declaration in children_of(
            part_of(helper.scope.node, "Specification_Part")
        ):
            if kind_of(declaration) in {"Implicit_Part", "Comment", "Use_Stmt"}:
                # Original imported constants are resolved below. An unused
                # intrinsic IEEE import does not move its caller's guards.
                continue
            if kind_of(declaration) != "Type_Declaration_Stmt":
                raise CompilationError(
                    "unsupported inline numerical helper specification: "
                    + kind_of(declaration)
                )
            dtype, attributes, entities = declaration.items
            # A constant that the entry declares or is given is no longer the helper's own.
            retained = [
                entity
                for entity in children_of(entities)
                if (
                    root := helper.scope.bindings[
                        str(entity.items[0]).lower()
                    ].root
                )
                not in constants.names
                and not (
                    root in captures
                    and "parameter" in captures[root].attributes
                )
            ]
            if not retained:
                continue
            entities = copy.copy(entities)
            entities.items = tuple(retained)
            own = [
                helper.scope.bindings[str(entity.items[0]).lower()]
                for entity in children_of(entities)
            ]
            if any(id(binding) in helper_lowers for binding in own):
                # A DIMENSION attribute gives its shape to each entity, which then says it itself.
                shared = (
                    next(
                        (
                            item
                            for item in children_of(attributes)
                            if kind_of(item) == "Dimension_Attr_Spec"
                        ),
                        None,
                    )
                    if attributes is not None
                    else None
                )
                rebased: list[Base] = []
                for entity, binding in zip(retained, own, strict=True):
                    if id(binding) in helper_lowers:
                        entity = copy.copy(entity)
                        entity.items = (
                            entity.items[0],
                            F.Array_Spec(",".join(":" * binding.rank)),
                            *entity.items[2:],
                        )
                    elif entity.items[1] is None and shared is not None:
                        entity = copy.copy(entity)
                        entity.items = (
                            entity.items[0],
                            shared.items[1],
                            *entity.items[2:],
                        )
                    elif entity.items[1] is None and binding.rank:
                        raise CompilationError(
                            "inline helper array declaration is not understood"
                        )
                    rebased.append(entity)
                entities.items = tuple(rebased)
                if shared is not None:
                    kept = [
                        item
                        for item in children_of(attributes)
                        if item is not shared
                    ]
                    attributes = (
                        F.Attr_Spec_List(", ".join(str(item) for item in kept))
                        if kept
                        else None
                    )
            if any(
                binding.attributes
                & {
                    "save",
                    "allocatable",
                    "pointer",
                    "optional",
                    "target",
                    "volatile",
                    "asynchronous",
                }
                for binding in own
            ):
                raise CompilationError(
                    "inline numerical helper storage association is unsupported"
                )
            # A helper's own variables are not passed to the entry: a LOGICAL of any kind is a flag in it.
            if any(
                (binding.dtype, binding.kind)
                not in NUMERIC_TYPES | LOGICAL_TYPES
                for binding in own
            ):
                raise CompilationError(
                    "unsupported inline numerical helper declaration type"
                )
            if any(
                binding.signature()[:2] != own[0].signature()[:2]
                for binding in own
            ):
                raise CompilationError(
                    "inline numerical helper declaration has inconsistent type"
                )
            updated = copy.copy(declaration)
            updated.items = (
                F.Intrinsic_Type_Spec(numerical_type(own[0])),
                transformed(attributes, helper),
                transformed(entities, helper),
            )
            local_declarations.append(str(updated))
        ending = "end function" if function else "end subroutine"
        helper_sources += [
            str(header),
            *local_declarations,
            str(transformed(helper.execution, helper)),
            ending,
        ]
    source = (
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
    return RegionExtraction(
        span,
        source,
        module + "::" + procedure,
        tuple(parameters),
        tuple(sorted(captures.values(), key=lambda item: item.root)),
        frozenset(writes),
        identity,
        runtime_guards=runtime_guards,
        final_iterators=final_iterators,
        evaluated=constants.evaluated,
        valued=tuple(sorted(used[root].name for root in module_values)),
    )
