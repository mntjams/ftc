"""
Which storage host code uses itself, and which it only hands on in calls.

**Host access** stands before the code that needs it. Where the code launches an
**Entry** and then reads what that Entry changed, no Host access stands between
the two. The records made here let the audit find such reads through calls (see
``compiler.resident.call_effects``).

Storage goes by its variable and components without subscripts. ``()`` stands
after an array of objects of which the code names an object or its component:

    levels::phi()%arr    phi(l)%arr(i,j)
    levels::phi()        phi(l)
    levels::phi          phi
    argument::a          a(1), where a is a Dummy argument
"""

from __future__ import annotations

from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Sequence,
)
from functools import partial
from typing import NamedTuple

from fparser.two.Fortran2003 import Data_Ref, Name, Part_Ref
from fparser.two.utils import Base

from compiler.frontend.component_bindings import (
    find_member,
    find_source_scope,
    is_parent_component,
)
from compiler.frontend.source_effects import Binding, Routine
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    collect_other_names,
    find_do_counter,
    find_part,
    get_condition,
    get_conditional_statement,
    kind_of,
    list_associations,
    list_children,
    list_prefix_specs,
    list_reference_parts,
    require_header,
    walk_nodes,
)
from compiler.scopes.associate_names import find_leading_name, find_stand_in
from compiler.scopes.reach import compute_closure, invert_edges
from compiler.scopes.resident_calls import (
    bind_actuals,
    find_routine,
    list_call_sites,
    list_called,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_finalization import list_host_nodes
from compiler.scopes.resident_parts import is_one_index, is_whole_part
from compiler.scopes.resident_records import (
    Pass,
    RoutineStorage,
)
from compiler.scopes.resident_syntax import (
    DERIVED_TYPE,
    UNRESOLVED,
    collect_allocation_shapes,
    collect_inquired_arguments,
    collect_pointer_objects,
    is_dummy_resource,
    list_subscripts_of,
    read_resource_owner,
)
from compiler.scopes.resident_uses import (
    _is_array_or_pointer,
    _is_section_in_place,
    _takes_sections,
    list_entry_expressions,
)

_REFERENCES = (Data_Ref, Part_Ref, Name)


class StorageUses(NamedTuple):
    """What statements do with storage, by its names."""

    # What they read or write themselves.
    uses: frozenset[str]

    # What Dummy arguments get, also of storage that is used too.
    passes: frozenset[Pass]


def write_storage_name(resource: str) -> str:
    """Name ``levels::phi()%arr`` for the resource ``levels::phi(k(1))%arr``."""
    kept, depth = [], 0
    for character in resource:
        depth -= character == ")"
        if not depth:
            kept.append(character)
        depth += character == "("
    return "".join(kept)


def overlaps(name: str, storage: Iterable[str]) -> bool:
    """
    Tell whether two names may stand for storage with a part in common.

    An object holds its components: ``levels::phi`` and ``levels::phi()%arr``.
    The elements of an array count as one.
    """
    name = name.replace("()", "")
    return any(
        name == other
        or name.startswith(other + "%")
        or other.startswith(name + "%")
        for other in (item.replace("()", "") for item in storage)
    )


def name_storage(
    facts: ExportFacts, routine: Routine, reference: Base
) -> str | None:
    """Name the storage of a reference; None for a scalar of its own."""
    analysis = facts.analysis
    scope = find_source_scope(analysis, reference, routine.scope)
    stand_in = find_stand_in(analysis, routine, reference)
    if stand_in is not None:
        reference, scope = stand_in.reference, stand_in.scope

    first, *rest = (
        list_reference_parts(reference)
        if kind_of(reference) == "Data_Ref"
        else [reference]
    )
    binding = analysis._find_binding(scope, find_leading_name(first))
    if binding is None:
        return None

    dtype, rank = str(binding.dtype), binding.rank
    if not (rank or rest or DERIVED_TYPE.fullmatch(dtype.lower())):
        return None

    scope = binding.declaring_scope or scope
    found, last = binding.root, first
    for last in rest:
        found += "()" if rank else ""
        name = str(find_leading_name(last)).lower()

        # ``ext%base%b`` is ``ext%b``, as Entries name it.
        if not is_parent_component(analysis, scope, dtype, name):
            found += "%" + name
        member = find_member(analysis, scope, dtype, name)
        if member is None:
            dtype, rank = "", 0
        else:
            dtype, rank, scope = member.dtype, member.rank, member.scope
    if (
        rank
        and kind_of(last) == "Part_Ref"
        and DERIVED_TYPE.fullmatch(dtype.lower())
    ):
        found += "()"
    return found


def _list_references(node: Base) -> Iterator[Base]:
    """
    List the references to variables in ``node``, each as a whole.

    ``phi(l)%arr(i)`` comes as one, and ``l`` and ``i`` as others.
    """
    inside: set[int] = set()
    for item in walk_nodes(node, _REFERENCES):
        if id(item) in inside:
            continue
        for part in (
            list_reference_parts(item) if kind_of(item) == "Data_Ref" else ()
        ):
            inside.update((id(part), id(find_leading_name(part))))
        if kind_of(item) == "Part_Ref":
            inside.add(id(find_leading_name(item)))
        yield item


def _stays_in_place(
    facts: ExportFacts, routine: Routine, value: Base, dummy: Binding
) -> bool:
    """
    Tell whether a Dummy argument gets the storage of ``value`` itself.

    It may get a copy instead, which the caller makes and writes back.
    """
    if "value" in dummy.attributes:
        return False

    analysis = facts.analysis
    stand_in = find_stand_in(analysis, routine, value)
    if stand_in is not None and (
        stand_in.temporary or dummy.rank and not stand_in.whole
    ):
        return False

    scope = find_source_scope(analysis, value, routine.scope)
    parts = (
        list_reference_parts(value) if kind_of(value) == "Data_Ref" else [value]
    )
    sections = [
        part
        for part in parts
        if kind_of(part) == "Part_Ref"
        and not all(
            is_one_index(analysis, scope, index)
            for index in list_subscripts_of(part)
        )
    ]
    if not sections:
        return True
    if _takes_sections(dummy):
        return all(
            _is_section_in_place(analysis, scope, part) for part in sections
        )
    return kind_of(value) == "Part_Ref" and is_whole_part(
        analysis,
        scope,
        analysis._find_binding(scope, find_leading_name(value)),
        value,
    )


def _list_passes(
    facts: ExportFacts, routine: Routine, site: CallSite
) -> Iterator[tuple[Base, Pass | None, bool]]:
    """
    List the actual arguments and the receiver that a call hands on.

    Each comes with what it hands on and with whether the storage stays in
    place. The value of an array element for a scalar is used at the call. A
    whole array for a scalar comes with None: the call cannot mean that Routine
    of a generic name, unless it is ELEMENTAL.
    """
    for target in site.call.callees.routines:
        callee = find_routine(facts.analysis, target.routine)
        if callee is None:
            continue

        given = [
            (value, dummy)
            for value, dummy, _ in bind_actuals(
                callee, site.list_written_arguments(), target
            )
        ]
        if target.passed is not None and site.call.receiver is not None:
            passed = callee.scope.bindings.get(target.passed)
            given.append((site.call.receiver, passed))
        prefixes = list_prefix_specs(require_header(callee.scope.node))
        for value, dummy in given:
            if dummy is None or not isinstance(value, _REFERENCES):
                continue
            if not (
                _is_array_or_pointer(dummy)
                or DERIVED_TYPE.fullmatch(dummy.dtype.lower())
            ):
                if kind_of(value) == "Name" and "elemental" not in prefixes:
                    binding = facts.analysis._find_binding(routine.scope, value)
                    if binding is not None and binding.rank:
                        yield value, None, True
                continue
            name = name_storage(facts, routine, value)
            if name is not None:
                yield (
                    value,
                    (name, target.routine, dummy.name),
                    _stays_in_place(facts, routine, value, dummy),
                )


def _collect_declaration_uses(facts: ExportFacts, routine: Routine) -> set[str]:
    """Collect the storage that the bounds in a Routine's declarations read."""
    storage = collect_storage_uses(
        facts, routine, list_entry_expressions(routine.scope.node)
    )
    return {*storage.uses, *(name for name, _, _ in storage.passes)}


def _list_uses_on_entry(
    facts: ExportFacts, site: CallSite, handed: Collection[Pass]
) -> Iterator[str]:
    """
    List the storage that the declarations of called Routines read, by the names
    of the caller.

    They come before any Host access that such a Routine asks for.
    """
    for target in site.call.callees.routines:
        callee = find_routine(facts.analysis, target.routine)
        if callee is None:
            continue
        names = facts.answers(
            "declaration storage",
            (callee.scope.node,),
            lambda callee=callee: _collect_declaration_uses(facts, callee),
        )
        for name in names:
            if not is_dummy_resource(name):
                yield name
                continue
            owner = read_resource_owner(name).replace("()", "")
            inside = name.removeprefix("argument::" + owner)
            for actual, routine, dummy in handed:
                if (routine, dummy) == (target.routine, owner):
                    yield actual + inside


def collect_storage_uses(
    facts: ExportFacts, routine: Routine, nodes: Sequence[Base]
) -> StorageUses:
    """
    Collect the storage that statements of a routine use and hand on.

    What a call may hand to a Routine that is not known, or as a copy, counts
    as used too. An inquiry such as ``size(a)`` uses nothing.
    """
    uses: set[str] = set()
    passes: set[Pass] = set()
    for node in nodes:
        scope = find_source_scope(facts.analysis, node, routine.scope)
        unused = (
            collect_other_names(node)
            | collect_inquired_arguments(
                node,
                find_binding=partial(facts.analysis._find_binding, scope),
            )
            | collect_allocation_shapes(node)
            | collect_pointer_objects(node)
        )
        # An associate name for a variable only names it.
        unused.update(
            id(selector)
            for item in walk_nodes(node)
            if kind_of(item) in ASSOCIATION_HEADERS.values()
            for _name, selector in list_associations(item)
            if isinstance(selector, _REFERENCES)
        )

        for site in list_call_sites(facts, routine, node):
            in_place: Counter[int] = Counter()
            handed: set[Pass] = set()
            for value, item, stays in _list_passes(facts, routine, site):
                if item is not None:
                    handed.add(item)
                in_place[id(value)] += stays
            passes |= handed
            uses.update(_list_uses_on_entry(facts, site, handed))

            # Only the object of ``call obj%grow()`` stands in the designator.
            if site.call.receiver is not None:
                unused.add(id(site.call.receiver))
            callees = site.call.callees
            if not (
                callees.reason or callees.outside or site.call.implicit_binding
            ):
                unused.update(
                    value
                    for value, count in in_place.items()
                    if count == len(callees.routines)
                )

        for reference in _list_references(node):
            if id(reference) not in unused:
                name = name_storage(facts, routine, reference)
                if name is not None:
                    uses.add(name)
    return StorageUses(frozenset(uses), frozenset(passes))


def _counts_iterations(statement: Base) -> bool:
    """Tell whether a DO statement counts iterations, unlike a DO WHILE."""
    control = find_part(statement, "Loop_Control")
    return control is not None and find_do_counter(control) is not None


# The statements whose first part may launch an Entry that changes what the
# statement in them reads.
_CONDITIONAL_STATEMENTS = frozenset({"If_Stmt", "Where_Stmt", "Forall_Stmt"})


# The statements that may go back to an earlier one.
_BRANCHES = frozenset({"Goto_Stmt", "Computed_Goto_Stmt", "Arithmetic_If_Stmt"})


def list_nodes_after_launch(
    nodes: Sequence[Base], launches: Callable[[Base], bool]
) -> list[Base]:
    """
    List the parts of host code that may run after an Entry which another part
    launches.

    ``launches`` tells whether an Entry may run in the calls of a node. Within
    any other statement than those in ``_CONDITIONAL_STATEMENTS``, Fortran
    forbids a function to change what the rest of the statement uses. A counted
    DO reads its bounds once.
    """
    if any(kind_of(item) in _BRANCHES for item in walk_nodes(nodes)):
        # Earlier statements may run again.
        return list(nodes) if any(map(launches, nodes)) else []

    for position, node in enumerate(nodes):
        if not launches(node):
            continue

        following = list(nodes[position + 1 :])
        kind = kind_of(node)
        if kind in _CONDITIONAL_STATEMENTS:
            condition, action = (
                (get_condition(node), get_conditional_statement(node))
                if kind == "If_Stmt"
                else list_children(node)[:2]
            )
            if launches(condition):
                return [action, *following]
            return [*list_nodes_after_launch([action], launches), *following]
        if kind.endswith("_Do_Construct"):
            header, *body = (
                item
                for item in list_children(node)
                if kind_of(item) != "Comment"
            )
            if _counts_iterations(header):
                return [*body, *following]
        if not kind.endswith("_Stmt"):
            return [node, *following]
        return following
    return []


def may_launch(calls: Collection[str], launching: Collection[str]) -> bool:
    """Tell whether an Entry may run in calls, also in one of an unknown."""
    return UNRESOLVED in calls or any(name in launching for name in calls)


def _list_calls(
    facts: ExportFacts, routine: Routine, nodes: Sequence[Base]
) -> set[str]:
    found: set[str] = set()
    for node in nodes:
        for site in list_call_sites(facts, routine, node):
            found.update(site.list_source_targets())
            found.update(facts.callbacks.get(id(site.node), ()))
            if site.call.callees.reason:
                found.add(UNRESOLVED)
    return found


def describe_routines(
    facts: ExportFacts,
    names: Collection[str],
    asking: Collection[str],
    launching: Collection[str],
) -> dict[str, RoutineStorage]:
    """
    Describe what Routines do with storage, by their names.

    Those in ``asking`` have Host access for what they use themselves.
    """
    calls = {name: sorted(set(list_called(facts, name))) for name in names}
    callers = invert_edges(calls)
    reaching = set(
        compute_closure(
            sorted(launching), lambda name: sorted(callers.get(name, ()))
        )
    )
    found: dict[str, RoutineStorage] = {}
    for name in sorted(names):
        routine = find_routine(facts.analysis, name)
        if routine is None or routine.execution is None:
            continue

        nodes = list_host_nodes(facts, routine)
        storage = collect_storage_uses(facts, routine, nodes)
        found[name] = {
            "arguments": list(routine.arguments),
            "calls": calls[name],
            "passes": sorted(storage.passes),
        }
        if name in asking:
            continue

        found[name]["uses"] = sorted(storage.uses)
        later = list_nodes_after_launch(
            nodes,
            lambda node, routine=routine: may_launch(
                _list_calls(facts, routine, [node]), reaching
            ),
        )
        if later:
            found[name]["after_launch"] = {
                "uses": sorted(
                    collect_storage_uses(facts, routine, later).uses
                ),
                "calls": sorted(_list_calls(facts, routine, later)),
            }
    return found
