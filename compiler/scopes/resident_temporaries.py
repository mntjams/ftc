"""The temporary arrays of a procedure: locals that it allocates and deallocates in pairs, in every call."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Allocation,
    Call_Stmt,
    Deallocate_Stmt,
    Intrinsic_Function_Reference,
    Name,
    Part_Ref,
    Type_Declaration_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.call_bindings import resolve_original_call
from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.syntax import children_of, index_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.reach import closure
from compiler.scopes.resident_records import Temporary
from compiler.scopes.resident_syntax import DO_CONSTRUCT
from compiler.scopes.segments import statement_span

# What the domain lends storage for: arrays of this rank and of these types and kinds.
_LENT_RANK = 3
_LENT_TYPES = frozenset({("real", 4), ("real", 8), ("integer", 4)})
# The statements by which control leaves a procedure, or goes on elsewhere in it, past a DEALLOCATE.
_JUMPS = frozenset({"Return_Stmt", "Goto_Stmt", "Computed_Goto_Stmt"})
# The inquiries that a pointer answers as the allocatable array it stands for does.
_SHAPE_INQUIRIES = frozenset({"lbound", "ubound", "size", "shape"})
# Statements that divide the statements of one construct into branches.
_BRANCHES = frozenset(
    {
        "Else_If_Stmt",
        "Else_Stmt",
        "Case_Stmt",
        "Type_Guard_Stmt",
        "Masked_Elsewhere_Stmt",
        "Elsewhere_Stmt",
    }
)


def _leaves(nodes: Iterable[Base]) -> bool:
    """Whether an EXIT or CYCLE in the statements may go on outside them."""

    def left(node: object, loops: int) -> bool:
        kind = kind_of(node)
        if kind in {"Exit_Stmt", "Cycle_Stmt"}:
            return not loops or children_of(node)[1] is not None
        loops += kind == DO_CONSTRUCT or kind == "Block_Label_Do_Construct"
        return any(
            left(item, loops)
            for item in children_of(node)
            if isinstance(item, Base)
        )

    return any(left(node, 0) for node in nodes)


def _paired(allocations: Sequence[Base], deallocations: Sequence[Base]) -> bool:
    """Whether each ALLOCATE has its DEALLOCATE: later among the same statements, and reached whenever it is.

    The two stand in one list of statements, in one branch where the list
    has branches, and nothing between them leaves it. A pair is through
    before the next one begins.
    """
    if not allocations or len(allocations) != len(deallocations):
        return False
    ordered = sorted(
        [*allocations, *deallocations], key=lambda item: statement_span(item)[0]
    )
    for first, second in zip(ordered[::2], ordered[1::2], strict=True):
        if (
            kind_of(first) != "Allocate_Stmt"
            or kind_of(second) != "Deallocate_Stmt"
            or first.parent is not second.parent
        ):
            return False
        siblings = children_of(first.parent)
        between = siblings[
            index_of(siblings, first) + 1 : index_of(siblings, second)
        ]
        if any(kind_of(item) in _BRANCHES for item in between) or _leaves(
            between
        ):
            return False
    return True


def _temporaries(
    analysis: SourceEffects, routine: Routine, procedure: str
) -> list[Temporary]:
    """The temporary arrays of a procedure: locals that its own statements allocate and deallocate in pairs.

    Between the two statements of a pair such an array belongs to one call,
    and its values are dead before and after. That is all the domain needs to
    know to lend storage that stays from call to call (see
    ``compiler.resident.storage.lend_storage``), which takes a pointer in
    place of the allocatable. The exchange is exact only where the array is
    used like any array: by its elements and sections, by its bounds, or
    passed whole to a procedure that takes an ordinary array. Listed are REAL
    and default INTEGER arrays of rank three, what the domain lends, each with
    the lines of its ALLOCATE and DEALLOCATE statements. A procedure with a RETURN gets
    none, nor does a temporary that an internal procedure names or that is
    used in any other way.
    """
    node = routine.scope.node
    execution = routine.execution
    if any(kind_of(item) in _JUMPS for item in walk(execution)):
        return []
    # What the internal procedures name of this one's: not what they declare themselves.
    inner: set[str] = set()
    for part in (
        item
        for item in children_of(node)
        if kind_of(item) == "Internal_Subprogram_Part"
    ):
        for internal in children_of(part):
            own = {
                str(entity.items[0]).lower()
                for statement in walk(internal, Type_Declaration_Stmt)
                for entity in children_of(statement.items[2])
            }
            inner |= {str(name).lower() for name in walk(internal, Name)} - own
    candidates = {
        name: binding
        for name, binding in routine.scope.bindings.items()
        if binding.rank == _LENT_RANK
        and (binding.dtype, binding.kind) in _LENT_TYPES
        and binding.intent is None
        and "allocatable" in binding.attributes
        and not binding.attributes
        & {"save", "pointer", "target", "optional", "parameter"}
        and name not in routine.arguments
        and name not in inner
    }
    if not candidates:
        return []
    statements: dict[str, dict[str, list[Base]]] = {
        "Allocate_Stmt": {},
        "Deallocate_Stmt": {},
    }
    allowed: set[int] = set()
    refused: set[str] = set()
    for statement in walk(execution, (Allocate_Stmt, Deallocate_Stmt)):
        kind = kind_of(statement)
        if kind == "Allocate_Stmt":
            objects = [item for item in walk(statement, Allocation)]
            named = [str(item.items[0]).lower() for item in objects]
            plain = (
                statement.items[0] is None
                and statement.items[2] is None
                and all(
                    item.items[1] is not None
                    and len(children_of(item.items[1])) == _LENT_RANK
                    for item in objects
                )
            )
        else:
            listed = statement.items[0]
            parts = (
                [listed]
                if kind_of(listed) == "Name"
                else list(children_of(listed))
            )
            named = [str(item).lower() for item in parts]
            plain = statement.items[1] is None and all(
                kind_of(item) == "Name" for item in parts
            )
        mine = [name for name in named if name in candidates]
        if not mine:
            continue
        # One statement allocates or deallocates temporaries only.
        if not plain or len(mine) != len(named):
            refused.update(mine)
            continue
        for name in mine:
            statements[kind].setdefault(name, []).append(statement)
        allowed.update(id(item) for item in walk(statement, Name))
    for reference in walk(execution, Part_Ref):
        allowed.add(id(reference.items[0]))
    for reference in walk(execution, Intrinsic_Function_Reference):
        if (
            str(reference.items[0]).lower() in _SHAPE_INQUIRIES
            and reference.items[1] is not None
        ):
            allowed.update(
                id(item) for item in children_of(reference.items[1])[:1]
            )
    for call in walk(execution, Call_Stmt):
        try:
            callee = resolve_original_call(analysis, routine.scope, call)
        except CompilationError:
            callee = None
        for position, argument in enumerate(
            children_of(call.items[1]) if call.items[1] is not None else ()
        ):
            formal = (
                callee.arguments[position]
                if callee is not None and position < len(callee.arguments)
                else None
            )
            binding = (
                callee.scope.bindings.get(formal)
                if callee is not None and formal is not None
                else None
            )
            if (
                kind_of(argument) == "Name"
                and binding is not None
                and binding.rank
                and not binding.attributes & {"allocatable", "pointer"}
            ):
                allowed.add(id(argument))
    for name in walk(execution, Name):
        if str(name).lower() in candidates and id(name) not in allowed:
            refused.add(str(name).lower())
    found: list[Temporary] = []
    for name, binding in sorted(candidates.items()):
        allocations = statements["Allocate_Stmt"].get(name, [])
        deallocations = statements["Deallocate_Stmt"].get(name, [])
        if name in refused or not _paired(allocations, deallocations):
            continue
        found.append(
            {
                "procedure": procedure,
                "source": str(routine.scope.path),
                "name": binding.name,
                "resource": binding.root,
                "kind": binding.kind,
                "allocate": [
                    list(statement_span(item)) for item in allocations
                ],
                "deallocate": [
                    list(statement_span(item)) for item in deallocations
                ],
            }
        )
    # Arrays that share a statement go together or not at all, through any chain of shared statements.
    kept = {item["name"].lower() for item in found}

    def partners(name: str) -> list[str]:
        """The arrays that share an ALLOCATE or a DEALLOCATE statement with an array, the array among them."""
        return [
            other
            for listed in statements.values()
            for other, theirs in listed.items()
            if any(
                one is another
                for one in listed.get(name, ())
                for another in theirs
            )
        ]

    return [
        item
        for item in found
        if set(closure([item["name"].lower()], partners)) <= kept
    ]
