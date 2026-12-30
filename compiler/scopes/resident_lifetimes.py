"""
Which arrays stay allocated until a statement with **Host access** frees them.

Fortran frees other arrays without a statement: a local array where its scope
ends, and the temporary copy of an **Actual argument** after the call. What the
device keeps of such an array stays registered at an address that another array
may get next.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Deallocate_Stmt,
    Name,
)
from fparser.two.utils import Base, walk

from compiler.frontend.changed_references import (
    ChangeKind,
    list_changed_references,
)
from compiler.frontend.component_bindings import (
    find_source_scope,
    follow_members,
    is_fixed_index,
    list_type_hierarchy,
    may_hold_allocations,
    names_several_objects,
)
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    get_designator,
    get_label,
    get_parent,
    get_result_name,
    kind_of,
    list_reference_parts,
    require_header,
    walk_ancestors,
)
from compiler.resident.callees import Callee
from compiler.scopes.associate_names import find_leading_name, find_stand_in
from compiler.scopes.reach import compute_closure
from compiler.scopes.resident_calls import (
    bind_actuals,
    collect_moved_allocations,
    find_routine,
    list_call_sites,
    list_direct_sites,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_parts import is_one_index
from compiler.scopes.resident_syntax import (
    DERIVED_TYPE,
    is_dummy_resource,
    list_subscripts_of,
)
from compiler.scopes.resident_temporaries import (
    _JUMPS,
    _are_paired,
)
from compiler.scopes.resident_uses import (
    _has_storage_attribute,
    _takes_sections,
)
from compiler.scopes.segments import read_statement_span

# A **Dummy argument**: its routine by the identity of the scope, and its name.
_DummyKey = tuple[int, str]

# Where the name of a routine only declares, imports or ends it, or gives its
# interface to another, as in ``procedure(update), pointer :: f``.
_DECLARING = frozenset(
    {
        "Procedure_Declaration_Stmt",
        "Proc_Component_Def_Stmt",
        "Subroutine_Stmt",
        "End_Subroutine_Stmt",
        "Function_Stmt",
        "End_Function_Stmt",
        "Access_Stmt",
        "Use_Stmt",
        "Only_List",
        "Access_Id_List",
        "Procedure_Stmt",
        "Procedure_Name_List",
    }
)

# Where a type names the routines that its objects call.
_TYPE_BINDINGS = frozenset(
    {
        "Specific_Binding",
        "Generic_Binding",
        "Binding_Name_List",
        "Final_Binding",
        "Final_Subroutine_Name_List",
    }
)


def _list_pairs(routine: Routine, name: str) -> list[tuple[Base, Base]]:
    """
    List each ALLOCATE of a local array with its DEALLOCATE (see
    ``_are_paired``); none where one has none or a jump may pass it.
    """
    changed: dict[ChangeKind, list[Base]] = {
        ChangeKind.ALLOCATE: [],
        ChangeKind.DEALLOCATE: [],
    }
    if any(kind_of(item) in _JUMPS for item in walk(routine.execution)):
        return []

    for statement in walk(routine.execution, (Allocate_Stmt, Deallocate_Stmt)):
        for reference in list_changed_references(statement):
            if (
                reference.kind in changed
                and str(reference.node).lower() == name.lower()
            ):
                # The action of a one-line IF runs under its condition.
                if kind_of(get_parent(statement)) == "If_Stmt":
                    return []
                changed[reference.kind].append(statement)

    allocations = changed[ChangeKind.ALLOCATE]
    deallocations = changed[ChangeKind.DEALLOCATE]
    if not _are_paired(allocations, deallocations):
        return []
    return list(zip(allocations, deallocations, strict=True))


def _pairs_allocations(routine: Routine, name: str) -> bool:
    """
    Tell whether a routine frees a local array by a statement wherever it
    allocates it, and so never at its end.

    Nothing jumps past the DEALLOCATE, and no statement outside of a pair may
    allocate the array again.
    """
    execution = routine.execution
    spans = [
        (read_statement_span(first)[0], read_statement_span(last)[1])
        for first, last in _list_pairs(routine, name)
    ]
    if not spans or any(
        get_label(item) is not None for item in walk(execution)
    ):
        return False

    internal = find_part(routine.scope.node, "Internal_Subprogram_Part")
    return all(
        any(first <= line <= last for first, last in spans)
        for part in (execution, internal)
        for item in walk(part, Name)
        if str(item).lower() == name.lower()
        for line in read_statement_span(find_statement_of(item))
    )


def _may_reach_pointer(
    facts: ExportFacts, scope: Scope, owner: Binding, members: Collection[str]
) -> bool:
    """Tell whether ``owner%member`` may be what a pointer points at."""
    return _has_storage_attribute(facts, owner, "pointer") or any(
        member is None or "pointer" in member.flags
        for member in follow_members(facts.analysis, owner, scope, members)
    )


def _find_object(binding: Binding) -> Binding:
    """Find the variable that a component belongs to, or is itself."""
    return getattr(binding, "component_object", binding)


def _list_members(binding: Binding) -> list[str]:
    """List the components in the name of a binding: ``a, b`` for ``o%a%b``."""
    return re.findall(r"%\s*(\w+)", binding.name.lower())


class _ResetTypes(NamedTuple):
    """
    The types of the objects whose arrays Fortran frees at a call, by the
    identity of their nodes.

    That is what an INTENT(OUT) **Dummy argument** does to them.
    """

    declared: frozenset[int]
    ancestors: frozenset[int]


def _collect_reset_types(facts: ExportFacts) -> _ResetTypes:
    analysis = facts.analysis
    resolve = analysis.derived_types.resolve
    declared: set[int] = set()
    ancestors: set[int] = set()
    for routine in (
        *analysis.routines.values(),
        *analysis.numerical_helpers.values(),
    ):
        for site in list_call_sites(facts, routine):
            for target in site.call.callees.routines:
                callee = find_routine(analysis, target.routine)
                if callee is None:
                    continue
                for name in callee.arguments:
                    dummy = callee.scope.bindings.get(name)
                    if dummy is None or dummy.intent != "out":
                        continue
                    derived = DERIVED_TYPE.fullmatch(dummy.dtype.lower())
                    schema = derived and resolve(callee.scope, derived[1])
                    if schema:
                        declared.add(id(schema.node))
                        ancestors.update(
                            id(item.node)
                            for item in list_type_hierarchy(schema, resolve)
                        )
    return _ResetTypes(frozenset(declared), frozenset(ancestors))


def _may_be_reset(facts: ExportFacts, scope: Scope, dtype: str) -> bool:
    """Tell whether a call may free the arrays of an object of a type."""
    reset = facts.answers(
        "reset types", (), lambda: _collect_reset_types(facts)
    )
    derived = DERIVED_TYPE.fullmatch(dtype.lower())
    if derived is None or not reset.declared:
        return False

    # An object of a CLASS may be of any type that extends it.
    resolve = facts.analysis.derived_types.resolve
    schema = resolve(scope, derived[1])
    return (
        schema is None
        or schema.reason is not None
        or dtype.lower().startswith("class")
        or id(schema.node) in reset.ancestors
        or any(
            id(item.node) in reset.declared
            for item in list_type_hierarchy(schema, resolve)
        )
    )


def _may_lose_allocation(
    facts: ExportFacts,
    routine: Routine,
    owner: Binding,
    members: Sequence[str],
) -> bool:
    """
    Tell whether a call may free a variable or its component, or hand the
    allocation on, without a statement that has Host access.

    Where an object loses its arrays, a component goes with them if it is
    ALLOCATABLE or stands in one that is.
    """
    moved = collect_moved_allocations(facts)
    if owner.root in moved or not moved.isdisjoint(members):
        return True

    scope = owner.declaring_scope or routine.scope
    steps = list(follow_members(facts.analysis, owner, scope, members))
    if None in steps:
        return True

    # The objects on the way, and whether what follows each is ALLOCATABLE.
    # A call may hand on an object for any array that it holds.
    objects = [(scope, str(owner.dtype))]
    allocatable: list[bool] = []
    for member in filter(None, steps):
        objects.append((member.scope, member.dtype))
        allocatable.append("allocatable" in member.flags)
    allocatable.append(may_hold_allocations(facts.analysis, *objects[-1]))
    return any(
        any(allocatable[position:]) and _may_be_reset(facts, *item)
        for position, item in enumerate(objects)
    )


def _lasts(
    facts: ExportFacts,
    routine: Routine,
    owner: Binding,
    members: Sequence[str],
    asking: Collection[str],
) -> bool:
    """
    Tell whether only a statement with Host access can free a variable or its
    component, ``owner%member``.

    ``owner`` is no Dummy argument. Neither it nor a member is a pointer.
    """
    if _may_lose_allocation(facts, routine, owner, members):
        return False
    if "save" in owner.attributes or any(
        owner.declaring_scope is module
        for module in facts.analysis.modules.values()
    ):
        return True
    return (
        routine.qualified in asking
        and not members
        and "allocatable" in owner.attributes
        and owner.declaring_scope is routine.scope
        and _pairs_allocations(routine, owner.name)
    )


def _collect_open_routines(facts: ExportFacts) -> set[str]:
    """
    Collect the unqualified names of the routines that a call may run which no
    source shows to run them, as ``call f(work)`` may after ``f => update``.

    Every use of the name counts that is no call, declaration or import.
    """
    model = facts.get_call_model()
    names = {name.rsplit("::", 1)[-1] for name in model.scopes}
    sites = [
        site for name in model.scopes for site in list_direct_sites(facts, name)
    ]
    designators = {
        id(name)
        for site in sites
        if not site.call.implicit_binding
        for name in walk(get_designator(site.node), Name)
    }
    closed = _DECLARING
    if not any(
        site.call.callees.reason
        and (site.call.binding is not None or site.call.implicit_binding)
        for site in sites
    ):
        # Every type-bound call shows all routines that it may run.
        closed |= _TYPE_BINDINGS

    def is_result(node: Base) -> bool:
        """Tell whether a function's own name is its result there."""
        for above in walk_ancestors(node):
            if kind_of(above) == "Function_Subprogram":
                result = get_result_name(require_header(above))
                if result.lower() == str(node).lower():
                    return True
        return False

    return {
        str(node).lower()
        for unit in model.units.values()
        for node in walk(unit, Name)
        if str(node).lower() in names
        and id(node) not in designators
        and kind_of(get_parent(node)) not in closed
        and not is_result(node)
    }


def _is_section_of_computed_object(
    analysis: SourceEffects, scope: Scope, parts: Sequence[Base]
) -> bool:
    """Tell whether a reference is one like ``phi(k + 1)%arr(1:n)``."""
    *objects, last = parts
    return (
        kind_of(last) == "Part_Ref"
        and any(
            kind_of(item) == "Subscript_Triplet"
            for item in list_subscripts_of(last)
        )
        and not all(
            is_fixed_index(analysis, scope, index)
            for part in objects
            if kind_of(part) == "Part_Ref"
            for index in list_subscripts_of(part)
        )
    )


def _find_giver(
    facts: ExportFacts,
    routine: Routine,
    value: Base,
    dummy: Binding,
    asking: Collection[str],
) -> _DummyKey | bool:
    """
    Find whether what an actual argument gives a Dummy argument lasts.

    Where that depends on a Dummy argument of ``routine``, it is named. False
    for anything but a variable, a component or a section, such as ``a + 1``.
    """
    analysis = facts.analysis
    scope = find_source_scope(analysis, value, routine.scope)
    if kind_of(value) not in {"Name", "Part_Ref", "Data_Ref"}:
        return False

    stand_in = find_stand_in(analysis, routine, value)
    if stand_in is not None:
        if stand_in.hidden or stand_in.temporary or not stand_in.whole:
            return False
        value, scope = stand_in.reference, stand_in.scope

    first, *rest = (
        list_reference_parts(value) if kind_of(value) == "Data_Ref" else [value]
    )
    owner = analysis._find_binding(scope, find_leading_name(first))
    if owner is None or kind_of(first) == "Part_Ref" and not owner.rank:
        return False

    # A vector subscript, as in ``a(cells)``, gives a temporary copy.
    parts = [first, *rest]
    if any(
        kind_of(part) not in {"Name", "Part_Ref"}
        or kind_of(part) == "Part_Ref"
        and not all(
            kind_of(item) == "Subscript_Triplet"
            or is_one_index(analysis, scope, item)
            for item in list_subscripts_of(part)
        )
        for part in parts
    ):
        return False

    members = [str(find_leading_name(part)).lower() for part in rest]
    if _may_reach_pointer(facts, scope, owner, members):
        return False

    # So may a section for a Dummy argument that takes only contiguous arrays.
    # ``resident_copies`` sees to one that Host access can name.
    if (
        dummy.rank
        and not _takes_sections(dummy)
        and (
            names_several_objects(analysis, scope, owner, parts)
            or _is_section_of_computed_object(analysis, scope, parts)
        )
    ):
        return False

    if is_dummy_resource(owner.root):
        return id(owner.declaring_scope), owner.name
    return _lasts(facts, routine, owner, members, asking)


def _list_given(
    callee: Routine, target: Callee, site: CallSite
) -> Iterator[tuple[Binding, Base | None]]:
    """
    List the Dummy arguments of a callee that may hold arrays, each with what
    the call gives it; None where that is not known.
    """
    values = {
        dummy.name: value
        for value, dummy, _ in bind_actuals(
            callee, site.list_written_arguments(), target
        )
        if dummy is not None
    }
    if target.passed is not None and site.call.receiver is not None:
        values[target.passed] = site.call.receiver

    for name in callee.arguments:
        dummy = callee.scope.bindings.get(name)
        if dummy is None or not (
            dummy.rank or DERIVED_TYPE.fullmatch(dummy.dtype)
        ):
            continue
        if dummy.name in values or "optional" not in dummy.attributes:
            yield dummy, values.get(dummy.name)


def _find_vanishing_dummies(
    facts: ExportFacts, asking: Collection[str]
) -> set[_DummyKey]:
    """
    Find the Dummy arguments that may hold an array which Fortran frees without
    a statement, also through other Dummy arguments.
    """
    analysis = facts.analysis
    routines = {
        id(routine.scope): routine
        for routine in (
            *analysis.routines.values(),
            *analysis.numerical_helpers.values(),
        )
    }
    opened = _collect_open_routines(facts)
    found = {
        (identity, name)
        for identity, routine in routines.items()
        if routine.qualified.rsplit("::", 1)[-1] in opened
        for name in routine.arguments
    }
    given: dict[_DummyKey, set[_DummyKey]] = {}
    for routine in routines.values():
        for site in list_call_sites(facts, routine):
            for target in site.call.callees.routines:
                callee = find_routine(analysis, target.routine)
                if callee is None:
                    continue

                for dummy, value in _list_given(callee, target, site):
                    key = id(callee.scope), dummy.name
                    giver = value is not None and _find_giver(
                        facts, routine, value, dummy, asking
                    )
                    if isinstance(giver, tuple):
                        given.setdefault(giver, set()).add(key)
                    elif not giver:
                        found.add(key)
    return set(compute_closure(found, lambda key: given.get(key, ())))


def may_vanish(
    facts: ExportFacts,
    routine: Routine,
    binding: Binding,
    asking: Collection[str],
) -> bool:
    """
    Tell whether Fortran may free an array that an entry binds without a
    statement that has Host access.

    That is so unless the sources prove otherwise. ``asking`` are the routines
    whose statements get Host access.
    """
    owner, members = _find_object(binding), _list_members(binding)
    if "pointer" in binding.attributes or _may_reach_pointer(
        facts, routine.scope, owner, members
    ):
        return True

    if is_dummy_resource(owner.root):
        vanishing = facts.answers(
            "vanishing dummies",
            (),
            lambda: _find_vanishing_dummies(facts, asking),
        )
        return (id(owner.declaring_scope), owner.name) in vanishing
    return not _lasts(facts, routine, owner, members, asking)
