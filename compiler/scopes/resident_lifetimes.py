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

from collections.abc import Collection, Iterator

from fparser.two.utils import Base, walk

from compiler.frontend.control_flow import (
    JumpKind,
    UnknownPart,
    list_leaving_jumps,
)
from compiler.frontend.syntax import (
    NodeOrSequence,
    find_header,
    find_part,
    get_result_name,
    kind_of,
    list_children,
)
from compiler.ir import CompilationError
from compiler.scopes.resident_facts import Ending, ExportFacts
from compiler.scopes.resident_references import has_attribute, read_variable
from compiler.scopes.resident_temporaries import _list_temporaries
from compiler.source_analysis.component_bindings import find_source_scope
from compiler.source_analysis.names import declaration_keeps_value
from compiler.source_analysis.source_effects import Binding, Routine, Scope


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


def collect_ending_arrays(facts: ExportFacts) -> dict[int, Ending]:
    """
    Collect the arrays that end at each statement, by its identity.

    Whether an Entry may keep one shows once the entries are compiled (see
    ``host_access.HostAudit``).
    """
    found: dict[int, Ending] = {}
    for name, routine in facts.analysis.routines.items():
        # One with a refused form gets no Host access, and its branches to
        # labels leave at places that are not listed.
        if name in facts.analysis.refused:
            continue

        # Each call of the routine deallocates these on its own.
        freed = {item["resource"] for item in _list_temporaries(facts, routine)}
        for scope, exits in _list_scopes(facts, routine):
            ending = _find_own_arrays(facts, scope, freed)
            if not (ending.arrays or ending.inside):
                continue
            for item in exits:
                # RETURN leaves the routine and the BLOCK around it.
                other = found.get(id(item), Ending())
                found[id(item)] = Ending(
                    other.arrays + ending.arrays,
                    other.needed | ending.needed,
                    other.inside | ending.inside,
                )
    return found


def _list_scopes(
    facts: ExportFacts, routine: Routine
) -> Iterator[tuple[Scope, list[Base]]]:
    """List a routine's scope and those of its BLOCKs with what leaves each."""
    yield (
        routine.scope,
        [
            *_list_exits(list_children(routine.execution)),
            find_fallthrough(routine.scope.node),
        ],
    )

    for node in walk(routine.execution):
        if kind_of(node) != "Block_Construct":
            continue
        declarations = find_part(node, "Specification_Part")
        if declarations is not None:
            scope = find_source_scope(
                facts.analysis, declarations, routine.scope
            )
            # An EXIT that names the BLOCK goes past its END BLOCK too.
            _, *body = list_children(node)
            yield scope, [*_list_exits(body), body[-1]]


def _list_exits(nodes: NodeOrSequence) -> list[Base]:
    """
    List the statements through which control leaves ``nodes`` for others.

    Nothing gets the storage of an array after a STOP, and ``stop code(1)`` may
    still read it.
    Raises where they are not known, which no accepted form causes.
    """
    jumps = list_leaving_jumps(nodes)
    if isinstance(jumps, UnknownPart):
        raise CompilationError(
            f"control may leave at an unknown place: {jumps}"
        )
    return [jump.statement for jump in jumps if jump.kind is not JumpKind.STOP]


def _find_own_arrays(
    facts: ExportFacts, scope: Scope, freed: Collection[str]
) -> Ending:
    """
    Find the arrays of a scope's own that end with it, but those in ``freed``.

    The host takes one whose values may still be needed, rather than releasing
    it: the result of a function, and an array that may have SAVE by a statement
    of its own.
    """
    # The variables of a main program last as long as the run.
    if kind_of(scope.node) == "Main_Program":
        return Ending()

    declared = facts.get_call_model().modules.read_scope(scope.node)
    header = find_header(scope.node)
    result = (
        get_result_name(header)
        if header is not None and kind_of(header) == "Function_Stmt"
        else None
    )
    arrays: list[Binding] = []
    needed: set[str] = set()
    inside: set[str] = set()
    for name, binding in scope.bindings.items():
        declaration = declared.declarations.get(name)
        if (
            binding.root.rpartition("::")[0] != scope.qualified
            # The target of a pointer has a name or an end of its own.
            or has_attribute(facts, binding, "pointer")
            or binding.root in freed
            or (
                declaration is not None
                and declaration_keeps_value(declaration, query="variable")
            )
        ):
            continue

        found = read_variable(facts, scope, binding)
        arrays += found.arrays
        inside |= found.fields.inside | found.fields.apart
        if name == result or declared.find_one_call_local(name) is None:
            needed |= {array.root for array in found.arrays}
    return Ending(tuple(arrays), frozenset(needed), frozenset(inside))
