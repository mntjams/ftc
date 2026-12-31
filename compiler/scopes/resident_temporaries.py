"""
The temporary arrays of a routine: locals that it allocates and deallocates in
pairs, in every call.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from itertools import takewhile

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
from compiler.frontend.syntax import (
    find_index_of,
    get_keyword,
    get_parent,
    kind_of,
    list_actual_arguments,
    list_children,
)
from compiler.ir import CompilationError
from compiler.scopes.resident_calls import bind_actuals
from compiler.scopes.resident_records import Temporary
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.segments import read_statement_span
from compiler.source_analysis.syntax_queries import DO_CONSTRUCT

# What the domain lends storage for: arrays of this rank.
_LENT_RANK = 3

# And of these types and kinds.
_LENT_TYPES = frozenset({("real", 4), ("real", 8), ("integer", 4)})

# The inquiries that a pointer answers as the allocatable array it stands for
# does.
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
    """
    Tell whether an EXIT or CYCLE in the statements may go on outside them.

    One does that is in no loop of the statements, or that names a construct.
    """

    def may_leave(node: Base, loops: int) -> bool:
        kind = kind_of(node)
        if kind in {"Exit_Stmt", "Cycle_Stmt"}:
            return not loops or list_children(node)[1] is not None

        loops += kind == DO_CONSTRUCT or kind == "Block_Label_Do_Construct"
        return any(
            may_leave(item, loops)
            for item in list_children(node)
            if isinstance(item, Base)
        )

    return any(may_leave(node, 0) for node in nodes)


def _are_paired(
    allocations: Sequence[Base],
    deallocations: Sequence[Base],
    exits: Collection[int] = (),
) -> bool:
    """
    Tell whether each ALLOCATE has its DEALLOCATE.

    The DEALLOCATE comes later among the same statements, and is reached
    whenever the ALLOCATE is. The two stand in one list of statements, in one
    branch where the list has branches. Nothing between them leaves the list
    or ends the epoch. A pair is through before the next one begins.
    """
    if not allocations or len(allocations) != len(deallocations):
        return False

    # The action of a one-line IF stands alone and has no source lines.
    if any(
        kind_of(get_parent(item)) == "If_Stmt"
        for item in (*allocations, *deallocations)
    ):
        return False

    ordered = sorted(
        [*allocations, *deallocations],
        key=lambda item: read_statement_span(item)[0],
    )
    for first, second in zip(ordered[::2], ordered[1::2], strict=True):
        parent = get_parent(first)
        if (
            kind_of(first) != "Allocate_Stmt"
            or kind_of(second) != "Deallocate_Stmt"
            or parent is not get_parent(second)
        ):
            return False

        start = read_statement_span(first)[1]
        end = read_statement_span(second)[0]
        if any(start < line < end for line in exits):
            return False

        siblings = list_children(parent)
        between = siblings[
            find_index_of(siblings, first) + 1 : find_index_of(siblings, second)
        ]
        if any(kind_of(item) in _BRANCHES for item in between) or _leaves(
            between
        ):
            return False
    return True


def _list_temporaries(
    analysis: SourceEffects,
    routine: Routine,
    exits: Collection[int] = (),
) -> list[Temporary]:
    """
    List the temporary arrays of a routine.

    They are locals that its own statements allocate and deallocate in pairs.
    Between the two statements of a pair such an array belongs to one call, and
    its values are dead before and after. That is all the domain needs to know
    to lend storage that stays from call to call (see
    ``compiler.resident.storage.lend_storage``), which takes a pointer in place
    of the allocatable. The exchange is exact only where the array is used like
    any array: by its elements and sections, by its bounds, or passed whole to a
    routine that takes an ordinary array. Listed are REAL and default INTEGER
    arrays of rank three, what the domain lends, each with the lines of its
    ALLOCATE and DEALLOCATE statements. A routine with a RETURN gets none, nor
    does a temporary that an internal routine names or that is used in any other
    way.
    """
    node = routine.scope.node
    execution = routine.execution
    if any(kind_of(item) == "Return_Stmt" for item in walk(execution)):
        return []

    # What the internal routines name of this one's: not what they declare
    # themselves.
    inner: set[str] = set()
    for part in (
        item
        for item in list_children(node)
        if kind_of(item) == "Internal_Subprogram_Part"
    ):
        for internal in list_children(part):
            own = {
                str(entity.items[0]).lower()
                for statement in walk(internal, Type_Declaration_Stmt)
                for entity in list_children(statement.items[2])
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
                    and len(list_children(item.items[1])) == _LENT_RANK
                    for item in objects
                )
            )
        else:
            listed = statement.items[0]
            parts = (
                [listed]
                if kind_of(listed) == "Name"
                else list(list_children(listed))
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

    # The uses of a temporary as an ordinary array are allowed.
    for reference in walk(execution, Part_Ref):
        allowed.add(id(reference.items[0]))
    for reference in walk(execution, Intrinsic_Function_Reference):
        if (
            str(reference.items[0]).lower() in _SHAPE_INQUIRIES
            and reference.items[1] is not None
        ):
            allowed.update(
                id(item) for item in list_children(reference.items[1])[:1]
            )
    for call in walk(execution, Call_Stmt):
        try:
            callee = resolve_original_call(analysis, routine.scope, call)
        except CompilationError:
            continue

        # Only an ordinary positional argument permits lent storage.
        positional = takewhile(
            lambda item: get_keyword(item) is None, list_actual_arguments(call)
        )
        for actual in bind_actuals(callee, positional):
            argument, binding = actual.value, actual.dummy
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
        if name in refused or not _are_paired(
            allocations, deallocations, exits
        ):
            continue

        found.append(
            {
                "routine": routine.qualified,
                "source": str(routine.scope.path),
                "name": binding.name,
                "resource": binding.root,
                "kind": binding.kind,
                "allocate": [
                    list(read_statement_span(item)) for item in allocations
                ],
                "deallocate": [
                    list(read_statement_span(item)) for item in deallocations
                ],
            }
        )

    # Arrays that share a statement go together or not at all, through any chain
    # of shared statements.
    kept = {item["name"].lower() for item in found}

    def list_partners(name: str) -> list[str]:
        """
        List the arrays that share an ALLOCATE or a DEALLOCATE statement with
        an array, the array among them.
        """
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
        if set(compute_closure([item["name"].lower()], list_partners)) <= kept
    ]
