"""
The arrays whose storage ends when control leaves a routine or a BLOCK.

An **Entry** that binds such an array leaves it registered with the domain under
an address that the program uses again. Queued work would read freed storage, or
write values of the device over what stands there next. So the domain forgets
the array before each statement that ends it:

    if (resident%active) call resident%release(v)
    return
"""

from __future__ import annotations

from collections.abc import Iterator

from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import (
    find_source_scope,
    list_array_components,
)
from compiler.frontend.source_effects import Binding, Routine, Scope
from compiler.frontend.syntax import (
    find_header,
    find_part,
    get_result_name,
    kind_of,
    list_children,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_temporaries import _list_temporaries
from compiler.source_analysis.syntax_queries import (
    DERIVED_TYPE,
    JUMPING,
    is_dummy_resource,
    leaves_inner_construct,
)


def find_fallthrough(node: Base) -> Base:
    """Find the statement before which the routine finishes executing."""
    internal = find_part(node, "Internal_Subprogram_Part")
    if internal is not None:
        return list_children(internal)[0]
    return list_children(node)[-1]


def list_host_nodes(facts: ExportFacts, routine: Routine) -> tuple[Base, ...]:
    """List a routine's statements, with its fallthrough if it ends an array."""
    nodes = tuple(list_children(routine.execution))
    end = find_fallthrough(routine.scope.node)
    return (*nodes, end) if id(end) in facts.ending_arrays else nodes


def collect_ending_arrays(facts: ExportFacts) -> dict[int, list[Binding]]:
    """
    Collect the arrays that end at each statement, by its identity.

    Whether an Entry may bind one shows once the entries are compiled (see
    ``project.HostAudit``). An array that is left out here gets no release, nor
    does the epoch end for it: the domain keeps it after its storage ended.
    """
    found: dict[int, list[Binding]] = {}
    for routine in facts.analysis.routines.values():
        # Each call of the routine deallocates these on its own.
        freed = {
            item["resource"]
            for item in _list_temporaries(facts.analysis, routine)
        }
        for scope, exits in _list_scopes(facts, routine):
            arrays = [
                binding
                for binding in _list_own_arrays(facts, scope)
                if binding.root not in freed
            ]
            for item in exits if arrays else ():
                found.setdefault(id(item), []).extend(arrays)
    return found


def _list_scopes(
    facts: ExportFacts, routine: Routine
) -> Iterator[tuple[Scope, list[Base]]]:
    """List a routine's scope and those of its BLOCKs with what leaves each."""
    returns = [
        node
        for node in walk(routine.execution)
        if kind_of(node) == "Return_Stmt"
    ]
    yield routine.scope, [*returns, find_fallthrough(routine.scope.node)]

    for node in walk(routine.execution):
        if kind_of(node) != "Block_Construct":
            continue
        declarations = find_part(node, "Specification_Part")
        if declarations is not None:
            scope = find_source_scope(
                facts.analysis, declarations, routine.scope
            )
            yield scope, list(_list_block_exits(node))


def _list_block_exits(block: Base) -> Iterator[Base]:
    """
    List the statements of a BLOCK that leave it, and its END BLOCK.

    Nothing gets the storage of an array after a STOP, and ``stop code(1)`` may
    still read it.
    """
    for node in walk(block):
        kind = kind_of(node)
        if kind in JUMPING and not (
            kind in {"Exit_Stmt", "Cycle_Stmt"}
            and leaves_inner_construct(node, block)
        ):
            yield node
    yield list_children(block)[-1]


def _list_own_arrays(facts: ExportFacts, scope: Scope) -> Iterator[Binding]:
    """
    List the arrays that a scope declares and that end with it.

    Left out though they end: an array with an attribute in a statement of its
    own, such as ``allocatable :: v``, one without a type declaration, and those
    in allocatable objects or in elements such as ``boxes(1)%w``.
    """
    declared = facts.get_call_model().modules.read_scope(scope.node)
    header = find_header(scope.node)
    result = (
        get_result_name(header)
        if header is not None and kind_of(header) == "Function_Stmt"
        else None
    )
    for name, binding in scope.bindings.items():
        if (
            # The caller reads it after the call, and nothing releases it then.
            name == result
            or "pointer" in binding.attributes
            or is_dummy_resource(binding.root)
            or declared.find_one_call_local(name) is None
        ):
            continue
        if binding.rank:
            yield binding
        elif DERIVED_TYPE.fullmatch(binding.dtype):
            # ``box%w`` of a local object.
            yield from list_array_components(
                facts.analysis, scope, binding, scope
            )
