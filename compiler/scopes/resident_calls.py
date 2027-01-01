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
    pair_arguments,
)
from compiler.frontend.resolver import list_listed_names
from compiler.frontend.syntax import (
    find_part,
    get_assignment_value,
    get_designator,
    get_parent,
    get_result_name,
    get_routine_interface,
    is_declared_pure,
    kind_of,
    list_attributes,
    list_children,
    list_declared_names,
    list_operands,
    list_reference_parts,
    require_header,
    walk_nodes,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_records import CallbackTest
from compiler.source_analysis.callees import (
    Call,
    Callee,
    Callees,
    DummyRoutine,
    find_declared_interface,
    find_only_routine,
    join_callees,
    list_calls,
    list_changed_dummies,
    list_hidden_calls,
    match_calls,
    pair_call_arguments,
    resolve_name_at,
    takes_arguments,
    use_interface,
)
from compiler.source_analysis.calls import find_reason_in_caller
from compiler.source_analysis.component_bindings import (
    Member,
    find_member,
    find_source_scope,
)
from compiler.source_analysis.editing import OPENMP_ONLY_LINE
from compiler.source_analysis.evaluations import Between
from compiler.source_analysis.names import VisibleNames
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.routines import (
    Declaration,
    list_dummy_names,
    normalize,
)
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.source_analysis.source_scopes import INTERNAL_FUNCTION
from compiler.source_analysis.statement_effects import is_explicit_call
from compiler.source_analysis.syntax_queries import (
    DERIVED_TYPE,
    SPECIFICATION_EXPRESSIONS,
)
from compiler.source_analysis.value_types import ValueType, match_type


def list_scope_nodes(scope: Scope) -> Iterator[Base]:
    """List the scopes for name resolution, innermost first."""
    return scope.list_nodes()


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
    declared = analysis.find_variable(scope, parts[0])
    if not isinstance(declared, Binding):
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
        if not isinstance(member, Member):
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
        if dummy is None or not dummy.passing.may_read():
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
    # ASYNCHRONOUS exposes it, however given.
    if (
        not isinstance(declared, Declaration)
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
                callee.scope.bindings.get(callee.arguments[position])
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
        paired = pair_arguments(dummies, site.call.actuals).require_matched()
    except MisplacedArgument:
        return False
    changed = list_changed_dummies(interface)
    for dummy, value in paired.items():
        if kind_of(value) != "Name":
            return False
        binding = facts.analysis.find_variable(routine.scope, value)
        if not isinstance(binding, Binding) or binding.dtype.startswith(
            ("type", "class")
        ):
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
        if (found := facts.analysis.resolve_routine(scope, local)) is not None
        and target in {callee.routine for callee in found.routines}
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
    if kind_of(node) != "Call_Stmt" or id(node) in facts.callbacks:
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

    found = find_only_routine(
        analysis.resolve_routine(routine.scope, interface)
    )
    target = None if found is None else find_routine(analysis, found)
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
        if binding is None or binding.rank:
            return False
        if item == result and binding.dtype.startswith(("type", "class")):
            return False
    return True


class BoundActual(NamedTuple):
    """An actual argument and what its corresponding dummy declares."""

    value: Base
    dummy: Binding | None


def bind_actuals(
    callee: Routine | None,
    actuals: Iterable[Base],
    target: Callee | None = None,
) -> Iterator[BoundActual]:
    """
    Look up each actual argument's dummy binding, including unknown calls.

    Where one argument is misplaced, no dummy is known.
    """
    dummies = callee.arguments if callee is not None else ()
    pairing = pair_call_arguments(dummies, actuals, target)
    for value, name in pairing.actuals:
        yield BoundActual(
            value,
            None
            if callee is None or name is None or pairing.misplaced is not None
            else callee.scope.bindings.get(name),
        )


def may_change_actual(dummy: Binding | None) -> bool:
    """
    Tell whether a routine may change what a call gives a **Dummy argument**.

    It may as ``dummies.Passing`` tells, and where the dummy argument is
    not known.
    """
    return dummy is None or dummy.passing.may_change()


def follow_nests(
    facts: ExportFacts, routine: Routine, nests: Sequence[Base]
) -> Between:
    """
    Tell what may change while an **Entry** of ``nests`` runs.

    It calls only **Helpers**: any other call keeps the nests on the host.
    """
    return Between(
        nests,
        facts.get_routine_scopes(routine),
        helpers=facts.get_call_model().routines,
    )


def list_sites_at(facts: ExportFacts, name: str, node: Base) -> list[CallSite]:
    """Resolve this node in its own lexical scope, including implicit calls."""
    model = facts.get_call_model()
    scopes = model.scopes[name]
    kind = kind_of(node)
    calls: list[Call] = []
    if is_explicit_call(node, scopes):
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


def _matches_assignment(
    facts: ExportFacts, item: Callee, left: ValueType, right: ValueType
) -> bool | None:
    """
    Tell whether a routine of a defined assignment takes both sides.

    Returns None where the sources do not tell.
    """
    known = facts.get_call_model().routines
    signature = known.signatures.get(item.routine)
    if signature is None or len(signature.dummies) != 2:
        return None

    matches: list[bool | None] = []
    for given, (name, dummy) in zip(
        (left, right), signature.dummies.items(), strict=True
    ):
        matches.append(
            match_type(given, dummy, known.types, elemental=signature.elemental)
        )
        if (
            item.assignment is not None
            and item.assignment.dummy == name
            and given.derived is not None
            and given.derived.definition is not None
        ):
            # A child can introduce an assignment generic for a Routine
            # inherited from its parent.
            # The parent's objects still lack that generic.
            matches.append(
                known.types.has_ancestor(
                    given.derived.definition, item.assignment.owner
                )
            )
    if False in matches:
        return False
    return None if None in matches else True


def resolve_assignment(
    facts: ExportFacts, routine: Routine, site: CallSite
) -> CallSite | None:
    """
    Read the types of an assignment that may be a defined one.

    Returns the call with both sides as its arguments where the assignment is
    sure to be one, None for intrinsic assignment alone, and ``site`` where the
    sources do not tell.
    """
    found = site.call.callees
    operands = list_operands(site.node)
    values = facts.make_value_types(routine)
    left, right = map(values.read_type, operands)
    applicable = {
        item: _matches_assignment(facts, item, left, right)
        for item in found.routines
    }

    defined = True in applicable.values()
    uncertain = None in applicable.values()
    if uncertain and not defined:
        # Intrinsic assignment to a scalar object needs a scalar of the same
        # type.
        # If an overload takes that pair too, only defined assignment is
        # possible even for an unknown result.
        defined = values.excludes_scalar_object(
            get_assignment_value(site.node)
        ) or any(
            _matches_assignment(facts, item, left, left)
            for item in found.routines
        )
    if defined:
        fitting = found._replace(
            routines=tuple(
                item for item, match in applicable.items() if match is not False
            )
        )
        return CallSite(
            site.node, site.call._replace(actuals=operands, callees=fitting)
        )

    # Intrinsic assignment of an enclosing object can still call a component's
    # type-bound assignment.
    types = facts.get_call_model().routines.types
    possible = (
        uncertain
        or found.reason
        or found.outside
        or left.derived is not None
        and (
            left.derived.definition is None
            or types.may_assign_parts(
                left.derived.definition, facts.analysis.assignment_owners
            )
        )
    )
    return site if possible else None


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
                for site in list_sites_at(facts, name, node)
            ]
            if execution is not None
            else []
        )
    return facts.direct_sites[name]


def hides_statement(node: Base) -> bool:
    """
    Tell whether only OpenMP compiles a line, such as ``!$ call save(p)``.

    The parser shows it as a comment.
    """
    return (
        kind_of(node) == "Comment"
        and OPENMP_ONLY_LINE.match(str(node)) is not None
    )


def _has_only_direct_calls(
    facts: ExportFacts, name: str, designators: set[int]
) -> bool:
    """Check every reference in the internal routine's lexical host."""
    routine = facts.get_call_model().scopes[name].routine
    short = name.rsplit("::", 1)[-1]
    for node in walk_nodes(routine.hosts[0]):
        kind = kind_of(node)
        if hides_statement(node):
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
                ).actuals:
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
            # The call's keywords are those of the interface that it declares.
            interface = _find_callback_interface_node(facts, routine, site)
            assert interface is not None
            found = use_interface(
                given[key]._replace(dummies=(), unresolved=None),
                list_dummy_names(interface),
                facts.get_call_model().routines,
            )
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
        model = facts.get_call_model()
        matches = tuple(
            match.callee
            for match in match_calls(call, model.routines)
            if takes_arguments(
                match.callee.routine,
                match.arguments,
                site.node,
                model.scopes[routine.qualified],
                model.routines,
            )
            is not False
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
            for site in list_sites_at(facts, name, node):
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


def find_called_routine(
    facts: ExportFacts, routine: Routine, call: Base
) -> Routine | None:
    """
    Find the one routine that a CALL statement of ``routine`` runs.

    None where it may run several or one that the sources do not show.
    """
    found = [
        site.call.callees
        for site in list_call_sites(facts, routine, call)
        if site.node is call
    ]
    if (
        len(found) != 1
        or found[0].reason is not None
        or found[0].outside
        or len(found[0].routines) != 1
    ):
        return None
    return find_routine(facts.analysis, found[0].routines[0].routine)


def list_sites(facts: ExportFacts, name: str) -> Iterable[CallSite]:
    """List the calls of a routine, also of one without array analysis."""
    routine = facts.analysis.routines.get(name)
    return (
        list_call_sites(facts, routine)
        if routine is not None
        else list_direct_sites(facts, name)
    )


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


def is_followable(analysis: SourceEffects, name: str) -> bool:
    """
    Tell whether the statements of a routine that selected code calls can be
    looked at where they stand.

    They can in an accepted routine of a module or inside one, with statements,
    that may call the residency domain, including IMPURE ELEMENTAL Routines.
    """
    routine = analysis.routines.get(name)
    if (
        routine is None
        or routine.execution is None
        or routine.source_kind in {"external", INTERNAL_FUNCTION}
        or name.startswith("$")
        or name in analysis.refused
    ):
        return False

    return not is_declared_pure(routine.scope.node)
