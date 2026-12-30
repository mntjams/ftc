"""
Which routines of the sources a call may reach.

A call names its routine, goes through a binding of a derived type, or through a
dummy routine. Each is resolved as far as the sources say, and never to less
than the call reaches.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import (
    MisplacedArgument,
    match_actuals_to_dummies,
    pair_actuals,
)
from compiler.frontend.call_bindings import (
    has_separate_shape,
    matches_generic_arguments,
)
from compiler.frontend.component_bindings import (
    find_assumed_rank_reference,
    find_member,
    find_source_scope,
)
from compiler.frontend.resolver import list_listed_names
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    find_part,
    get_designator,
    get_parent,
    get_result_name,
    get_routine_interface,
    is_declared_pure,
    kind_of,
    list_attributes,
    list_children,
    list_declared_names,
    list_reference_parts,
    require_header,
    walk_nodes,
)
from compiler.resident.associations import calls_function
from compiler.resident.callees import (
    INTRINSIC,
    INTRINSIC_ROUTINES,
    Call,
    Callee,
    Callees,
    DummyRoutine,
    find_declared_interface,
    join_callees,
    list_calls,
    list_changed_dummies,
    list_hidden_calls,
    pair_call_arguments,
    resolve_name_at,
)
from compiler.resident.calls import find_reason_in_caller
from compiler.resident.names import VisibleNames
from compiler.resident.routines import list_dummy_names, normalize
from compiler.scopes.reach import compute_closure, invert_edges
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_records import CallbackTest
from compiler.scopes.resident_syntax import (
    DERIVED_TYPE,
    SPECIFICATION_EXPRESSIONS,
)


def list_scope_nodes(scope: Scope) -> Iterator[Base]:
    """List the scopes for name resolution, innermost first."""
    yield scope.node
    while scope.parent is not None:
        scope = scope.parent
        yield scope.node


class DeclaredType(NamedTuple):
    """A data declaration, with its local type name for a derived type."""

    name: str | None
    scope: Scope
    dtype: str


def find_declared_type(
    analysis: SourceEffects, routine: Routine, designator: Base
) -> DeclaredType | None:
    """Find the declared type of a variable, element or data component."""
    parts = (
        list_reference_parts(designator)
        if kind_of(designator) == "Data_Ref"
        else [designator]
    )
    parts = [
        get_designator(part) if kind_of(part) == "Part_Ref" else part
        for part in parts
    ]
    if any(kind_of(part) != "Name" for part in parts):
        return None

    scope = find_source_scope(analysis, designator, routine.scope)
    declared = analysis._find_binding(scope, parts[0])
    if declared is None:
        return None

    scope, dtype = (
        declared.declaring_scope or scope,
        (declared.dtype or "").replace(" ", ""),
    )
    for part in parts[1:]:
        found = DERIVED_TYPE.fullmatch(dtype)
        member = (
            find_member(analysis, scope, f"type({found[1]})", str(part).lower())
            if found
            else None
        )
        if member is None:
            return None

        dtype, scope = member.dtype.replace(" ", ""), member.scope

    return read_declared_type(scope, dtype)


def read_declared_type(scope: Scope, dtype: str) -> DeclaredType:
    """
    Read a type as a scope writes it, lower case and without blanks:
    ``type(token)`` names ``token``.
    """
    found = DERIVED_TYPE.fullmatch(dtype)
    return DeclaredType(found[1] if found else None, scope, dtype)


def find_routine(analysis: SourceEffects, name: str | None) -> Routine | None:
    """
    Find the routine of the sources that a qualified name names.

    Returns None where it names none, and for no name.
    """
    return (
        analysis.routines.get(name) or analysis.numerical_helpers.get(name)
        if name is not None
        else None
    )


def _find_callback_declaration(
    analysis: SourceEffects, routine: Routine, site: CallSite
) -> Base | None:
    """Find the PROCEDURE declaration of a local non-pointer callback."""
    if not site.call.callees.dummies or site.call.implicit_binding:
        return None

    call = site.node
    scope = find_source_scope(analysis, call, routine.scope)
    name = str(get_designator(call)).lower()
    if scope is not routine.scope or name not in routine.arguments:
        return None

    for statement in list_children(find_part(scope.node, "Specification_Part")):
        if (
            kind_of(statement) == "Procedure_Declaration_Stmt"
            and not list_attributes(statement)
            and name in list_declared_names(statement)
        ):
            return statement
    return None


def find_callback_interface(
    analysis: SourceEffects, routine: Routine, site: CallSite
) -> str | None:
    """Find the explicit interface of a local non-pointer callback."""
    declaration = _find_callback_declaration(analysis, routine, site)
    return (
        get_routine_interface(declaration) if declaration is not None else None
    )


def _look_at(facts: ExportFacts, routine: Routine, node: Base) -> VisibleNames:
    """Look up names where a node of a routine stands."""
    return facts.get_call_model().scopes[routine.qualified].names.look_at(node)


def _find_callback_interface_node(
    facts: ExportFacts, routine: Routine, site: CallSite
) -> Base | None:
    """
    Find the interface that a local non-pointer callback declares: an
    interface body or a routine of the sources.
    """
    declaration = _find_callback_declaration(facts.analysis, routine, site)
    return (
        find_declared_interface(
            declaration, _look_at(facts, routine, site.node)
        )
        if declaration is not None
        else None
    )


def _names_safe_callback(
    facts: ExportFacts, caller: str, node: Base, name: str, target: str
) -> bool:
    """Check that the name denotes this specific subroutine at the call."""
    model = facts.get_call_model()
    callee = model.scopes.get(target)
    body = facts.analysis.routines.get(target)
    if (
        callee is None
        or body is None
        or kind_of(callee.routine.node) != "Subroutine_Subprogram"
    ):
        return False

    # In particular, an ALLOCATABLE INTENT(OUT) dummy can deallocate
    # the caller's array before the callee can ask for Host access.
    for argument in body.arguments:
        dummy = body.scope.bindings.get(argument)
        if dummy is None or dummy.intent not in {"in", "inout"}:
            return False

    return (
        find_reason_in_caller(
            model.scopes[caller].routine,
            node,
            name,
            callee.routine,
            model.modules.resolver,
        )
        is None
    )


# What lets a variable's storage change apart from its name.
_POINTER_OR_ALLOCATABLE = re.compile(r"\b(?:allocatable|pointer)\b")


def _is_scalar_input(
    facts: ExportFacts,
    routine: Routine,
    value: Base,
    position: int,
    targets: Sequence[str],
) -> bool:
    """
    Tell whether a scalar variable needs no copy or evaluation, and no target
    can change it through its dummy at ``position``.
    """
    names = facts.get_call_model().scopes[routine.qualified].names
    name = str(value).lower()
    declared = names.find(name)
    # No declaration is known where a separate statement shapes or stores
    # the variable.
    # VOLATILE and ASYNCHRONOUS expose it, however given.
    if (
        declared is None
        or _POINTER_OR_ALLOCATABLE.search(normalize(declared.attributes))
        or names.look_at(value).find_exposure(name) is not None
    ):
        return False

    for target in targets:
        callee = facts.analysis.routines.get(target)
        if (
            callee is None
            or position >= len(callee.arguments)
            or may_change_actual(
                facts,
                callee,
                callee.scope.bindings.get(callee.arguments[position]),
            )
        ):
            return False
    return True


def _passes_plain_arguments(
    facts: ExportFacts, routine: Routine, site: CallSite, targets: Sequence[str]
) -> bool:
    """
    Tell whether a callback call passes only whole arrays and scalar inputs
    that need no copy or evaluation, by position or by the keywords of its
    declared interface.

    The interface and each of ``targets`` must only read a scalar input.
    """
    interface = (
        _find_callback_interface_node(facts, routine, site)
        if kind_of(site.node) == "Call_Stmt"
        else None
    )
    if interface is None:
        return False

    dummies = list_dummy_names(interface)
    try:
        paired = match_actuals_to_dummies(dummies, site.call.actuals)
    except MisplacedArgument:
        return False
    changed = list_changed_dummies(interface, facts.get_call_model().modules)
    for dummy, value in paired.items():
        if kind_of(value) != "Name":
            return False
        binding = facts.analysis._find_binding(routine.scope, value)
        if binding is None or binding.dtype.startswith(("type", "class")):
            return False
        if binding.rank:
            if not binding.contiguous:
                return False
        elif dummy in changed or not _is_scalar_input(
            facts, routine, value, dummies.index(dummy), targets
        ):
            return False
    return True


def _find_target_name(
    facts: ExportFacts, routine: Routine, node: Base, target: str
) -> str | None:
    """
    Find the one name that denotes a specific routine where a call stands.

    The routine's own name comes first. Otherwise exactly one name that USE
    statements give may denote it, even through a generic interface, and that
    one must denote it alone.
    """
    short = target.rsplit("::", 1)[-1]
    if _names_safe_callback(facts, routine.qualified, node, short, target):
        return short

    lookup = _look_at(facts, routine, node)
    scope = find_source_scope(facts.analysis, node, routine.scope)
    denoting = {
        local
        for unit in lookup.list_scopes()
        for local in list_listed_names(lookup.modules.read_scope(unit).imports)
        if target in facts.analysis._list_candidates(scope, local)
    }
    if len(denoting) != 1:
        return None
    (local,) = denoting
    return (
        local
        if _names_safe_callback(facts, routine.qualified, node, local, target)
        else None
    )


def find_testable_callback(
    facts: ExportFacts, routine: Routine, node: Base
) -> CallbackTest | None:
    """Find a callback whose known targets can be tested at dispatch."""
    if (
        kind_of(node) != "Call_Stmt"
        or id(node) in facts.finalizations
        or id(node) in facts.callbacks
    ):
        return None

    sites = list(list_call_sites(facts, routine, node))
    if len(sites) != 1 or sites[0].node is not node:
        return None
    site = sites[0]
    known = site.list_source_targets()
    if not _passes_plain_arguments(facts, routine, site, known):
        return None

    # Only use names that denote the same specific module routine here.
    reserved = {"resident", "associated", "fort_callback"}
    name = str(get_designator(node)).lower()
    if name in reserved:
        return None
    targets: dict[str, str] = {}
    for target in known:
        callee = facts.analysis.routines.get(target)
        local = (
            _find_target_name(facts, routine, node, target)
            if callee is not None and callee.source_kind == "module"
            else None
        )
        if local is None or local in reserved:
            return None
        targets[target] = local
    return CallbackTest(name=name, targets=targets) if targets else None


def calls_pure_scalar_function(
    analysis: SourceEffects, routine: Routine, site: CallSite
) -> bool:
    """Tell whether a Dummy argument can only call a PURE scalar function."""
    # A PURE function cannot call the resident runtime.
    interface = find_callback_interface(analysis, routine, site)
    if interface is None or kind_of(site.node) == "Call_Stmt":
        return False

    candidates = analysis._list_candidates(routine.scope, interface)
    if len(candidates) != 1:
        return False

    target = find_routine(analysis, candidates[0])
    if (
        target is None
        or kind_of(target.scope.node) != "Function_Subprogram"
        or not is_declared_pure(target.scope.node)
    ):
        return False

    # A derived result can be finalized by the caller.
    result = get_result_name(require_header(target.scope.node))
    for item in (*target.arguments, result):
        binding = target.scope.bindings.get(item)
        if (
            binding is None
            or binding.rank
            or has_separate_shape(target.scope, item)
        ):
            return False
        if item == result and binding.dtype.startswith(("type", "class")):
            return False
    return True


class BoundActual(NamedTuple):
    """An actual argument and what its corresponding dummy declares."""

    value: Base
    dummy: Binding | None
    assumed_rank: bool


def bind_actuals(
    callee: Routine | None,
    actuals: Iterable[Base],
    target: Callee | None = None,
) -> Iterator[BoundActual]:
    """Look up each actual argument's dummy binding, including unknown calls."""
    dummies = callee.arguments if callee is not None else ()
    for value, name in pair_call_arguments(dummies, actuals, target):
        if callee is None or name is None:
            yield BoundActual(value, None, False)
        else:
            yield BoundActual(
                value,
                callee.scope.bindings.get(name),
                name in callee.scope.assumed_rank,
            )


def _list_moved_actuals(facts: ExportFacts, site: CallSite) -> Iterator[Base]:
    """
    Yield the actual arguments whose allocation a call may free or hand on.

    They are FROM of MOVE_ALLOC and what an ALLOCATABLE **Dummy argument**
    gets, unless it is INTENT(IN).
    """
    written = site.list_written_arguments()
    for target in site.call.callees.routines:
        if target.routine == INTRINSIC + "move_alloc":
            dummies = INTRINSIC_ROUTINES["move_alloc"].dummies
            for value, name in pair_actuals(dummies, written):
                if name == "from":
                    yield value
            continue

        callee = find_routine(facts.analysis, target.routine)
        for value, dummy, _ in bind_actuals(callee, written, target):
            if (
                dummy is not None
                and "allocatable" in dummy.attributes
                and dummy.intent != "in"
            ):
                yield value


def collect_moved_allocations(facts: ExportFacts) -> set[str]:
    """
    Collect the arrays whose allocation a call of the sources may free or hand
    on under another name.

    A component comes as its name and a variable as its resource: ``arr`` and
    ``levels::phi`` for

        call move_alloc(phi(l)%arr, t)
        call resize(phi)
    """

    def collect() -> set[str]:
        analysis = facts.analysis
        moved: set[str] = set()
        for routine in (
            *analysis.routines.values(),
            *analysis.numerical_helpers.values(),
        ):
            for site in list_call_sites(facts, routine):
                for value in _list_moved_actuals(facts, site):
                    *_, name = str(value).lower().replace(" ", "").split("%")
                    scope = find_source_scope(analysis, value, routine.scope)
                    binding = (
                        analysis._find_binding(scope, value)
                        if kind_of(value) == "Name"
                        else None
                    )
                    moved.add(binding.root if binding is not None else name)
        return moved

    return facts.answers("moved allocations", (), collect)


def may_change_actual(
    facts: ExportFacts, callee: Routine | None, dummy: Binding | None
) -> bool:
    """
    Tell whether a routine may change what a call gives a **Dummy argument**.

    It may as ``callees.list_changed_dummies`` tells, and where the routine or
    the dummy argument is not known.
    """
    if callee is None or dummy is None:
        return True

    node = callee.scope.node
    return dummy.name in facts.answers(
        "changed dummies",
        (node,),
        lambda: list_changed_dummies(node, facts.get_call_model().modules),
    )


def list_writable_actuals(
    facts: ExportFacts, callee: Routine | None, actuals: Iterable[Base]
) -> Iterator[Base]:
    """Yield actual arguments the callee may change, including unknown calls."""
    for actual in bind_actuals(callee, actuals):
        if may_change_actual(facts, callee, actual.dummy):
            yield actual.value


def _list_calls(facts: ExportFacts, name: str, node: Base) -> list[CallSite]:
    """Resolve this node in its own lexical scope, including implicit calls."""
    model = facts.get_call_model()
    scopes = model.scopes[name]
    kind = kind_of(node)
    calls: list[Call] = []
    if kind == "Call_Stmt" or calls_function(node, node, scopes):
        calls.extend(list_calls(node, scopes, model.routines))
    if kind.endswith("_Stmt") or kind in SPECIFICATION_EXPRESSIONS:
        calls.extend(
            list_hidden_calls(
                node, [node], scopes, model.routines, operations_only=True
            )
        )
    return [
        CallSite(call.operation if call.operation is not None else node, call)
        for call in calls
        if call.callees.routines or call.callees.reason or call.callees.outside
    ]


def list_direct_sites(facts: ExportFacts, name: str) -> list[CallSite]:
    """Read each routine's statements once, before following any callbacks."""
    if name not in facts.direct_sites:
        execution = find_part(
            facts.get_call_model().scopes[name].routine.node, "Execution_Part"
        )
        facts.direct_sites[name] = (
            [
                site
                for node in walk_nodes(execution)
                for site in _list_calls(facts, name, node)
            ]
            if execution is not None
            else []
        )
    return facts.direct_sites[name]


def _has_only_direct_calls(
    facts: ExportFacts, name: str, designators: set[int]
) -> bool:
    """Check every reference in the internal routine's lexical host."""
    routine = facts.get_call_model().scopes[name].routine
    short = name.rsplit("::", 1)[-1]
    for node in walk_nodes(routine.hosts[0]):
        kind = kind_of(node)
        if kind in {"Entry_Stmt", "Include_Stmt"}:
            return False
        if kind == "Comment" and str(node).lstrip().startswith(("!$ ", "!$\t")):
            return False
        if kind != "Name" or str(node).lower() != short:
            continue
        parent = get_parent(node)
        if (
            kind_of(parent) in {"Subroutine_Stmt", "End_Subroutine_Stmt"}
            and get_parent(parent) is routine.node
        ):
            continue
        # A pointer assignment, passing the routine on, or even one call
        # with an unknown actual leaves the set of targets open.
        if id(node) not in designators:
            return False
    return True


def _collect_given(facts: ExportFacts) -> dict[DummyRoutine, Callees]:
    """A caller can supply targets without proving completeness."""
    supplied: dict[DummyRoutine, list[Callees]] = {}
    # The direct calls of internal routines that pass a proven specific
    # routine, or another **Dummy argument**, by their designators.
    proven: dict[DummyRoutine, set[int]] = {}
    # Each forwarding call's source dummy, by the call's designator.
    forwarded: dict[DummyRoutine, dict[int, DummyRoutine]] = {}
    model = facts.get_call_model()
    for name, scopes in model.scopes.items():
        for site in list_direct_sites(facts, name):
            for target in site.call.callees.routines:
                dummies = model.routines.dummy_names[target.routine]
                for value, dummy in pair_call_arguments(
                    dummies, site.call.actuals, target
                ):
                    if dummy is None or kind_of(value) != "Name":
                        continue
                    given = resolve_name_at(
                        str(value).lower(), value, scopes, model.routines
                    )
                    if given is None:
                        continue
                    key = DummyRoutine(target.routine, dummy)
                    supplied.setdefault(key, []).append(given)
                    if not (
                        kind_of(site.node) == "Call_Stmt"
                        and site.call.callees == Callees((Callee(key.routine),))
                        and key.routine in model.scopes
                        and model.scopes[key.routine].routine.is_internal()
                    ):
                        continue
                    designator = id(get_designator(site.node))
                    if len(given.dummies) == 1 and given == Callees(
                        unresolved=given.unresolved, dummies=given.dummies
                    ):
                        forwarded.setdefault(key, {})[designator] = (
                            given.dummies[0]
                        )
                    elif (
                        len(given.routines) == 1
                        and given == Callees(given.routines)
                        and _names_safe_callback(
                            facts,
                            name,
                            site.node,
                            str(value).lower(),
                            given.routines[0].routine,
                        )
                    ):
                        proven.setdefault(key, set()).add(designator)

    # Every reference must be a call that passes a proven routine or forwards
    # a dummy.
    # Then drop each dummy that a dropped one forwards to, until none is left:
    # a cycle stays complete only where every call into it is proven.
    complete = {
        key
        for key in proven.keys() | forwarded.keys()
        if _has_only_direct_calls(
            facts,
            key.routine,
            proven.get(key, set()) | forwarded.get(key, {}).keys(),
        )
    }
    while dropped := {
        key
        for key in complete
        if any(
            source not in complete for source in forwarded.get(key, {}).values()
        )
    }:
        complete -= dropped
    facts.complete_callbacks = complete

    def list_forwarded(key: DummyRoutine) -> Iterator[DummyRoutine]:
        for given in supplied.get(key, ()):
            yield from given.dummies

    # A dummy can pass through several routines, even around a cycle.
    # Retain the reason the original call was opaque.
    return {
        key: join_callees(
            given
            for source in compute_closure([key], list_forwarded)
            for given in supplied.get(source, ())
        )
        for key in supplied
    }


def _get_given(facts: ExportFacts) -> dict[DummyRoutine, Callees]:
    """Collect all known callbacks once per export."""
    if facts.given is None:
        facts.given = _collect_given(facts)
    return facts.given


def list_given_routines(
    facts: ExportFacts, routine: str, name: str
) -> list[str]:
    """Collect known callback targets without assuming all callers are known."""
    return [
        target.routine
        for target in _get_given(facts)
        .get(DummyRoutine(routine, name), Callees())
        .routines
    ]


def _resolve_site_arguments(
    facts: ExportFacts, routine: Routine, site: CallSite
) -> CallSite:
    """Include known callback targets and check ordinary generic arguments."""
    call = site.call
    found = call.callees
    if found.dummies:
        given = _get_given(facts)
        key = DummyRoutine(
            routine.qualified, str(get_designator(site.node)).lower()
        )
        if (
            key in facts.complete_callbacks
            and found.dummies == (key,)
            and _passes_plain_arguments(
                facts,
                routine,
                site,
                [target.routine for target in given[key].routines],
            )
        ):
            # Every dummy that forwards to this one is complete as well, and
            # its targets are among these.
            found = given[key]._replace(dummies=(), unresolved=None)
        else:
            found = join_callees(
                [
                    found,
                    *(
                        given[dummy]
                        for dummy in found.dummies
                        if dummy in given
                    ),
                ]
            )
    elif (
        kind_of(site.node) == "Call_Stmt"
        and call.receiver is None
        and len(found.routines) > 1
    ):
        scope = find_source_scope(facts.analysis, site.node, routine.scope)
        matches = tuple(
            target
            for target in found.routines
            if (callee := find_routine(facts.analysis, target.routine)) is None
            or target.interface_dummies is not None
            or matches_generic_arguments(
                facts.analysis, scope, callee, call.actuals
            )
        )
        if matches:
            found = found._replace(routines=matches)
    # Some source bodies (e.g. external functions) have no array analysis.
    # Preserve the edge, but never assume such a body has no effects.
    if found.reason is None and any(
        find_routine(facts.analysis, name) is None
        for name in site.list_source_targets()
    ):
        found = found._replace(unresolved="source body unavailable to export")
    return CallSite(site.node, call._replace(callees=found))


def list_call_sites(
    facts: ExportFacts, routine: Routine, part: Base | None = None
) -> Iterator[CallSite]:
    """Yield each call of this routine or part, in statement order."""
    name = routine.qualified

    # The cached sites cover executable statements only.
    if part is not None and kind_of(part) in SPECIFICATION_EXPRESSIONS:
        for node in walk_nodes(part):
            for site in _list_calls(facts, name, node):
                yield _resolve_site_arguments(facts, routine, site)
        return

    if name not in facts.resolved_sites:
        facts.resolved_sites[name] = [
            _resolve_site_arguments(facts, routine, site)
            for site in list_direct_sites(facts, name)
        ]
    sites = facts.resolved_sites[name]
    if part is None:
        yield from sites
    elif sites:
        nodes = {id(node) for node in walk_nodes(part)}
        yield from (site for site in sites if id(site.node) in nodes)


def find_expression_call(
    facts: ExportFacts, routine: Routine, expression: Base
) -> CallSite | None:
    """Find a call on this expression without searching its operands."""

    def index_sites() -> dict[int, CallSite]:
        sites: dict[int, CallSite] = {}
        for site in list_call_sites(facts, routine):
            sites.setdefault(id(site.node), site)
        return sites

    by_node = facts.answers(
        "expression calls", (routine.scope.node,), index_sites
    )
    return by_node.get(id(expression))


def list_callees(
    facts: ExportFacts, routine: Routine, part: Base | None = None
) -> Iterator[str]:
    """Yield the known source targets of calls in a Routine or part of it."""
    for site in list_call_sites(facts, routine, part):
        yield from site.list_source_targets()


def list_called(facts: ExportFacts, name: str) -> list[str]:
    """
    List what a routine calls or references, by whatever call.

    The result is in the order of its statements, and empty for a name
    without statements of the sources.
    """
    routine = facts.analysis.routines.get(name)
    if routine is None or routine.execution is None:
        return []
    return list(list_callees(facts, routine))


def find_rank_dependent_routines(facts: ExportFacts) -> set[str]:
    """Find Routines that use assumed rank directly or through calls."""
    analysis = facts.analysis
    routines = analysis.numerical_helpers
    direct = [
        name
        for name, routine in routines.items()
        if routine.scope.assumed_rank
        or (
            routine.execution is not None
            and find_assumed_rank_reference(
                analysis, routine.scope, routine.execution
            )
            is not None
        )
    ]
    if not direct:
        return set()

    # Functions as well as subroutines can forward the dependency.
    callers = invert_edges(
        {
            name: list_callees(facts, routine)
            for name, routine in routines.items()
            if routine.execution is not None
        }
    )
    return set(compute_closure(direct, lambda name: callers.get(name, ())))


def is_followable(analysis: SourceEffects, name: str) -> bool:
    """
    Tell whether the statements of a routine that selected code calls can be
    looked at where they stand.

    They can in a routine of a module or inside one, with statements, that may
    call the residency domain, including IMPURE ELEMENTAL Routines.
    """
    routine = analysis.routines.get(name)
    if (
        routine is None
        or routine.execution is None
        or routine.source_kind == "external"
        or name.startswith("$")
    ):
        return False

    return not is_declared_pure(routine.scope.node)
