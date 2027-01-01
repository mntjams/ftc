"""
Arrays that a thread may still use while a **Nest** runs beside it.

    call start_thread(c_funloc(save), c_loc(d))

hands ``d`` to a thread, and Host access for its arrays stands at this call
alone (see ``resident_addresses``). FTC trusts the program to join the thread
before it uses them again.

An **Entry** binds each array that its Nests name, and the bound device copy
counts as current from then on. In ``if (flag) a(i) = d%u(i)`` no iteration may
use ``d%u``, so the program need not have joined the thread, which can still
change the host copy. A Nest that may leave such an array alone cannot bind it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from fparser.two.Fortran2003 import Data_Ref, Proc_Component_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.control_flow import list_leaving_jumps
from compiler.frontend.syntax import (
    find_do_counter,
    find_part,
    get_assignment_target,
    get_assignment_value,
    get_condition,
    get_designator,
    get_reference_name,
    kind_of,
    list_children,
    list_reference_parts,
)
from compiler.scopes.numerical import find_known_access
from compiler.scopes.resident_addresses import (
    Reached,
    follow_use,
    get_address_proof,
    walk_addresses,
)
from compiler.scopes.resident_calls import list_sites
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.associations import Scopes, TypedPath
from compiler.source_analysis.component_bindings import (
    ComponentAccess,
    find_component_declaration,
)
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.segments import IF_PARTS
from compiler.source_analysis.source_effects import Routine, SourceEffects
from compiler.source_analysis.source_scopes import Binding
from compiler.source_analysis.source_types import (
    ObjectType,
    OwnedComponent,
    SourceType,
)
from compiler.source_analysis.statement_effects import read_call_kind
from compiler.source_analysis.syntax_queries import (
    DERIVED_TYPE,
    DO_CONSTRUCT,
    INQUIRIES,
    list_subscripts_of,
)

# The subscripts in a resource such as ``m::faces(i, j)%points%flux``.
_SUBSCRIPTS = re.compile(r"\([^()]*\)")

# The expressions that may leave an operand without evaluating it, besides a
# call.
_CHOOSING = frozenset({"And_Operand", "Or_Operand", "Ac_Implied_Do"})


class ThreadArrays(NamedTuple):
    """The arrays of the objects that calls hand to threads."""

    # The definitions, by identity, of the types of these objects and of those
    # that they extend or hold.
    definitions: frozenset[int] = frozenset()

    # The other names that may stand for such an array.
    # None among them stands for any Dummy argument and any pointer.
    names: frozenset[Reached | None] = frozenset()

    def may_hold(
        self,
        analysis: SourceEffects,
        routine: Routine,
        record: Mapping[str, Any],
    ) -> bool:
        """Tell whether a resource that an Entry binds may be one of them."""
        if not self.definitions or not record["rank"]:
            return False

        resource = record["resource"]
        if "%" in resource:
            return self._declares_part_of(analysis, routine, resource)
        if None in self.names and (
            resource.startswith("argument::")
            or "pointer" in record["attributes"]
        ):
            return True

        # An internal Routine sees the names of its host.
        name = resource.rsplit("::", 1)[-1]
        return any(
            reached is not None
            and reached.name == name
            and f"{routine.qualified}::".startswith(f"{reached.routine}::")
            for reached in self.names
        )

    def _declares_part_of(
        self, analysis: SourceEffects, routine: Routine, resource: str
    ) -> bool:
        """
        Tell whether one of the types declares a component on a path.

        ``frame`` does so in ``m::runs(i)%last%u`` and ``argument::d%u``. True
        as well where the sources do not show a type.
        """
        root, *path = _SUBSCRIPTS.sub("", resource).split("%")
        qualifier, _, name = root.rpartition("::")
        module = analysis.modules.get(qualifier)
        owner = (
            module.bindings.get(name)
            if module is not None
            else analysis.find_variable(routine.scope, name)
        )
        if not isinstance(owner, Binding):
            return True

        dtype, scope = owner.dtype, owner.declaring_scope or routine.scope
        for component in path:
            typename = DERIVED_TYPE.fullmatch(dtype.lower())
            declared = find_component_declaration(
                analysis,
                scope,
                typename[1] if typename is not None else None,
                component,
            )
            if (
                not isinstance(declared, OwnedComponent)
                or id(declared.owner.derived.definition) in self.definitions
            ):
                return True
            dtype = declared.read_dtype()
            scope = analysis.get_defining_scope(declared.owner)
        return False


def get_thread_arrays(facts: ExportFacts) -> ThreadArrays:
    """Find the arrays that calls hand to threads, once per export."""
    return facts.answers(
        "thread arrays", (), lambda: _find_thread_arrays(facts)
    )


def _find_thread_arrays(facts: ExportFacts) -> ThreadArrays:
    """Collect the types, then the names that may get their arrays."""
    proof = get_address_proof(facts)
    source_types = facts.get_call_model().routines.types

    def list_held(found: SourceType) -> Iterator[SourceType]:
        """List the types that one extends, and those of its components."""
        yield from found.list_chain()
        for component in found.derived.components.values():
            held = source_types.read_object_type(component.dtype, found.lookup)
            if isinstance(held, ObjectType):
                yield from held.type.list_family()

    types = compute_closure(
        (
            pointer.type
            for callee in proof.handed
            for pointer in proof.pointers[callee].values()
        ),
        list_held,
    )
    if not types:
        return ThreadArrays()

    return ThreadArrays(
        frozenset(id(found.derived.definition) for found in types),
        frozenset(walk_addresses(facts, _list_names_given(facts, types))),
    )


def _list_names_given(
    facts: ExportFacts, types: Collection[SourceType]
) -> Iterator[Reached | None]:
    """List the names that get an array of an object where one is named."""
    arrays = {
        name
        for found in types
        for name, component in found.derived.components.items()
        if component.bounds is not None
    }

    for name, scopes in facts.get_call_model().scopes.items():
        # The parser gives ``d%u`` in the argument ``x=d%u`` a node kind of
        # its own.
        # An internal Routine has its own turn.
        references = [
            reference
            for reference in walk(
                find_part(scopes.routine.node, "Execution_Part"),
                (Data_Ref, Proc_Component_Ref),
            )
            if not arrays.isdisjoint(_read_names(reference))
            and _may_name_array(facts, scopes, reference, types)
        ]
        if references:
            sites = list(list_sites(facts, name))
            for reference in references:
                yield from follow_use(facts, scopes, sites, reference)


def _read_names(reference: Base) -> list[str]:
    """Read ``["d", "u"]`` of ``d%u(1)``."""
    return [
        str(
            get_designator(part) if kind_of(part) == "Part_Ref" else part
        ).lower()
        for part in list_children(reference)
        if part != "%"
    ]


def _may_name_array(
    facts: ExportFacts,
    scopes: Scopes,
    reference: Base,
    types: Collection[SourceType],
) -> bool:
    """
    Tell whether a reference may go through an array that such types declare.

    It may as well where the sources do not show a type.
    """
    start = scopes.locate_receiver(_read_names(reference), reference)
    if not isinstance(start, TypedPath):
        return True

    source_types = facts.get_call_model().routines.types
    found = source_types.read_object_type(start.type_spec, start.lookup)
    for name in start.components:
        if not isinstance(found, ObjectType):
            return True
        if any(
            owner in types
            and (component := owner.derived.find_component(name)) is not None
            and component.bounds is not None
            for owner in found.type.list_chain()
        ):
            return True
        found = source_types.select_component(found, name)
    return False


def find_used_arrays(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    scopes: Scopes,
) -> set[str]:
    """
    Find the arrays whose elements a sequence of statements uses in any case.

    Each loop counts as one with iterations. A use counts where no condition,
    call or statement such as CYCLE may leave it out. Returns the resources.
    ``scopes`` are those of the routine.
    """
    used: set[str] = set()
    for node in nodes:
        kind = kind_of(node)
        if kind == "Assignment_Stmt":
            used |= _find_evaluated_arrays(
                analysis,
                routine,
                (get_assignment_target(node), get_assignment_value(node)),
                scopes,
            )
        elif kind == "If_Stmt":
            used |= _find_evaluated_arrays(
                analysis, routine, (get_condition(node),), scopes
            )
        elif kind == "If_Construct":
            used |= _find_arrays_used_by_branches(
                analysis, routine, list_children(node), scopes
            )
        elif kind == DO_CONSTRUCT and find_do_counter(node) is not None:
            used |= find_used_arrays(
                analysis, routine, list_children(node), scopes
            )

        if list_leaving_jumps(node):
            break
    return used


def _find_arrays_used_by_branches(
    analysis: SourceEffects,
    routine: Routine,
    parts: Sequence[Base],
    scopes: Scopes,
) -> set[str]:
    """
    Find what the parts of an IF construct use, from one condition on.

    ``if (a(i) > 0) then; b(i) = d%u(i); else; c(i) = d%u(i); end if`` uses
    ``a`` and ``d%u``.
    """
    opening, *rest = parts
    if kind_of(opening) == "End_If_Stmt":
        return set()

    end = next(
        index for index, part in enumerate(rest) if kind_of(part) in IF_PARTS
    )
    branch = find_used_arrays(analysis, routine, rest[:end], scopes)
    if kind_of(opening) == "Else_Stmt":
        return branch

    return _find_evaluated_arrays(
        analysis, routine, (get_condition(opening),), scopes
    ) | (
        branch
        & _find_arrays_used_by_branches(analysis, routine, rest[end:], scopes)
    )


def _find_evaluated_arrays(
    analysis: SourceEffects,
    routine: Routine,
    parts: Iterable[Base],
    scopes: Scopes,
) -> set[str]:
    """
    Find the arrays of which expressions evaluate or assign elements.

    ``size(d%u)``, ``merge(d%u(i), x, flag)`` and ``flag .and. d%u(i) > 0`` may
    use none.
    """
    used: set[str] = set()
    pending = list(parts)
    while pending:
        node = pending.pop()
        kind = kind_of(node)
        if (
            kind in _CHOOSING
            or read_call_kind(node, scopes) is not None
            or (
                kind == "Intrinsic_Function_Reference"
                and get_reference_name(node) in INQUIRIES | {"merge"}
            )
        ):
            continue

        if kind in {"Name", "Part_Ref", "Data_Ref"}:
            access = find_known_access(analysis, routine.scope, node)
            name = get_designator(node) if kind == "Part_Ref" else node
            binding = (
                access.binding
                if isinstance(access, ComponentAccess)
                else analysis.find_variable(routine.scope, name)
                if kind != "Data_Ref"
                else None
            )
            if not isinstance(binding, Binding) or (
                kind == "Part_Ref" and not binding.rank
            ):
                continue

            used.add(binding.root)
            pending += [
                subscript
                for part in (
                    list_reference_parts(node) if kind == "Data_Ref" else [node]
                )
                if kind_of(part) == "Part_Ref"
                for subscript in list_subscripts_of(part)
            ]
            continue

        pending += [item for item in list_children(node) if item is not None]
    return used
