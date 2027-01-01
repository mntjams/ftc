"""
The Routines that calls hand to C.

C may keep such a Routine, call it later and run it on a thread of its own.
Each of these statements hands ``touch`` over, the last one where ``register``
has BIND(C):

    kept = c_funloc(touch)
    kept = address(note)
    call register(touch)

USE statements can rename C_FUNLOC and the Routine. A Dummy argument and a
**Procedure pointer** may stand for any Routine given to them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import groupby
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.changed_references import list_reassociated_objects
from compiler.frontend.resolver import Declared, list_constructs_at
from compiler.frontend.syntax import (
    find_header,
    find_part,
    find_statement_of,
    get_actual_value,
    get_designator,
    get_header_binding,
    get_initial_target,
    get_parent,
    get_pointer_target,
    kind_of,
    list_children,
    list_reference_parts,
    require_part,
    unwrap_parentheses,
    walk_ancestors,
)
from compiler.scopes.resident_calls import (
    find_declared_type,
    find_routine,
    list_given_routines,
    list_scope_nodes,
    list_sites_at,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import (
    INTRINSIC,
    Callee,
    OutsideCode,
    may_mean_intrinsic,
    read_receiver_type_name,
    resolve_name_in,
)
from compiler.source_analysis.component_bindings import find_source_scope
from compiler.source_analysis.editing import (
    OPENMP_ONLY_LINE,
    read_code,
    uncomment_openmp_line,
)
from compiler.source_analysis.names import VisibleNames, read_path
from compiler.source_analysis.routines import Declaration
from compiler.source_analysis.source_effects import Routine, Scope
from compiler.source_analysis.syntax_queries import DO_CONSTRUCT, REENTRANT

_C_FUNLOC = Callee(INTRINSIC + "c_funloc")

# What may stand in the middle of a name that goes on in the next line.
_BETWEEN_PARTS = re.compile(r"[&\s]")

# A name or component in the place of an **Actual argument**, without blanks.
_ARGUMENT = re.compile(r"(?<=[(,=])[a-z][\w%]*(?=[,)])")


class HandedRoutine(NamedTuple):
    """An **Actual argument** by which a call hands a Routine to C."""

    # ``touch`` in ``c_funloc(touch)``.
    argument: Base

    # The Routines of the sources that it may be, by their qualified names.
    # REENTRANT stands for any other.
    routines: set[str]


def list_handed_routines(
    facts: ExportFacts, scopes: Scopes, site: CallSite
) -> Iterator[HandedRoutine]:
    """
    List the Routines that a call hands to C.

    It takes the address of one, or runs **Outside code** with BIND(C). Any
    other library that the sources do not show runs the Routines it gets while
    it is called.
    """
    takes_address = _C_FUNLOC in site.call.callees.routines
    if not (
        takes_address
        or _may_take_address(scopes, site)
        or any(map(_binds_to_c, site.call.callees.outside))
    ):
        return

    for item in site.call.actuals:
        argument = unwrap_parentheses(get_actual_value(item))
        routines = read_routine_argument(facts, scopes, argument)
        if not routines and takes_address:
            routines = _read_unknown_routine(facts, scopes, argument)
        if routines or takes_address:
            yield HandedRoutine(argument, routines)


def _binds_to_c(code: OutsideCode) -> bool:
    """Tell whether an interface of the sources gives a Routine BIND(C)."""
    header = None if code.interface is None else find_header(code.interface)
    return header is not None and get_header_binding(header) is not None


def _may_take_address(scopes: Scopes, site: CallSite) -> bool:
    """
    Tell whether a function may be C_FUNLOC by a name of unknown meaning.

    A module that no source holds may bring it.
    """
    name = get_designator(site.node)
    if (
        kind_of(site.node) == "Call_Stmt"
        or kind_of(name) not in {"Name", "Type_Name"}
        or len(site.call.actuals) != 1
    ):
        return False

    origins = scopes.names.look_at(site.node).find_origins(str(name).lower())
    return origins is None or bool(origins.outside)


def read_hidden_routines(facts: ExportFacts, scopes: Scopes) -> set[str]:
    """
    Read which Routines a Routine may hand to C where only OpenMP compiles it.

    The parser takes ``!$ call register(c_funloc(touch))`` for a comment.
    Each name in the place of an **Actual argument** counts here.
    """
    comments = [
        node
        for part in list_children(scopes.routine.node)
        if kind_of(part) != "Internal_Subprogram_Part"
        for node in walk(part)
        if kind_of(node) == "Comment" and OPENMP_ONLY_LINE.match(str(node))
    ]
    components = _get_pointer_components(facts)
    routines: set[str] = set()
    # A BLOCK can rename what the lines in it name.
    for _, group in groupby(
        comments, lambda line: [*map(id, list_constructs_at(line))]
    ):
        lines = list(group)
        lookup = scopes.names.look_at(lines[0])
        code = "".join(
            read_code(uncomment_openmp_line(str(line))) for line in lines
        )
        for name in _ARGUMENT.findall(_BETWEEN_PARTS.sub("", code.lower())):
            _, is_component, component = name.rpartition("%")
            if not is_component:
                routines |= _read_named_routine(facts, lookup, name)
            elif component in components:
                routines |= components[component] | {REENTRANT}
    return routines


def read_routine_address(
    facts: ExportFacts, scopes: Scopes, value: Base
) -> HandedRoutine | None:
    """Read an **Actual argument** that is ``c_funloc(touch)``."""
    for site in list_sites_at(
        facts, scopes.routine.qualified, unwrap_parentheses(value)
    ):
        callees = site.call.callees
        if callees.routines == (_C_FUNLOC,) and not callees.reason:
            return next(list_handed_routines(facts, scopes, site), None)
    return None


def read_routine_argument(
    facts: ExportFacts, scopes: Scopes, value: Base
) -> set[str]:
    """
    Read which Routines an **Actual argument** may stand for.

    They are several for a Dummy argument or a pointer such as ``obj%cb``, with
    REENTRANT where there may be others. The result is empty for data.
    """
    analysis = facts.analysis
    value = unwrap_parentheses(value)
    kind = kind_of(value)
    if kind not in {"Name", "Part_Ref", "Data_Ref"}:
        return set()

    # INTEGER, EXTERNAL :: f types a function, not a variable.
    if kind == "Name" and (
        targets := _read_named_routine(
            facts, scopes.names.look_at(value), str(value).lower()
        )
    ):
        if REENTRANT in targets:
            targets |= _get_pointer_targets(facts).get(
                str(value).lower(), set()
            )
        return targets

    # A data component can share a name with a pointer to a routine
    # in an unrelated type.
    if is_function_pointer(facts, scopes, value) is not None:
        return set()

    routine = analysis.routines.get(scopes.routine.qualified)
    if kind == "Name" and routine is not None:
        scope = find_source_scope(analysis, value, routine.scope)
        name = str(value).lower()
        if name in routine.arguments or name in facts.routine_pointers:
            return _find_targets(facts, scope, value, routine)
        return set()

    if kind == "Data_Ref":
        component = str(list_reference_parts(value)[-1]).lower()
        targets = _get_pointer_components(facts).get(component)
        if targets is not None:
            is_known = routine is not None and _is_set_locally(routine, value)
            return targets if targets and is_known else targets | {REENTRANT}
    return set()


def _read_unknown_routine(
    facts: ExportFacts, scopes: Scopes, argument: Base
) -> set[str]:
    """Tell what ``f`` in ``c_funloc(f)`` may be if no source defines it."""
    given = (
        resolve_name_in(
            str(argument).lower(),
            scopes.names.look_at(argument),
            facts.get_call_model().routines,
        )
        if kind_of(argument) == "Name"
        else None
    )
    is_outside = given is not None and bool(given.outside)
    return set() if is_outside else {REENTRANT}


def is_function_pointer(
    facts: ExportFacts, scopes: Scopes, value: Base
) -> bool | None:
    """
    Tell whether a variable or data component is a C_FUNPTR.

    None where no declaration of data is found.
    """
    analysis = facts.analysis
    routine = analysis.routines.get(scopes.routine.qualified)
    if routine is None:
        type_name = read_receiver_type_name(value, value, scopes)
        if type_name and may_mean_intrinsic(
            scopes.names.resolver,
            scopes.routine.list_scopes_at(value),
            type_name,
            "c_funptr",
        ):
            return True
        if (
            kind_of(value) == "Data_Ref"
            and (path := read_path(value))
            and isinstance(
                scopes.find_selected_declaration(path, value), Declaration
            )
        ):
            return False
        return None

    declared = find_declared_type(analysis, routine, value)
    if declared is None:
        return None
    return declared.name is not None and may_mean_intrinsic(
        analysis.resolver,
        list_scope_nodes(declared.scope),
        declared.name,
        "c_funptr",
    )


def _read_named_routine(
    facts: ExportFacts, lookup: VisibleNames, name: str
) -> set[str]:
    """Resolve a Routine's name in its lexical scope."""
    given = resolve_name_in(name, lookup, facts.get_call_model().routines)
    if given is None:
        return set()
    targets = {target.routine for target in given.routines}
    if given.reason:
        # An internal Routine may name a Dummy argument of its host.
        # No construct declares one.
        found = lookup.find_meaning(name)
        if isinstance(found, Declared) and not found.is_in_construct():
            holder = lookup.read_scope_name(found)
            targets.update(list_given_routines(facts, holder, name))
        targets.add(REENTRANT)
    return targets


def _find_targets(
    facts: ExportFacts,
    scope: Scope,
    target: Base,
    routine: Routine,
) -> set[str]:
    """Keep known routines alongside the possibility of another target."""
    analysis = facts.analysis
    found = analysis.resolve_routine(scope, target)
    names = {
        callee.routine if find_routine(analysis, callee.routine) else REENTRANT
        for callee in (found.routines if found is not None else ())
    }
    if found is not None and (found.reason is not None or found.outside):
        names.add(REENTRANT)
    names.update(
        list_given_routines(facts, routine.qualified, str(target).lower())
    )
    return names or {REENTRANT}


def _get_pointer_components(facts: ExportFacts) -> dict[str, set[str]]:
    """Collect the targets of the pointer components once per export."""
    return facts.answers(
        "pointer components", (), lambda: _collect_components(facts)
    )


def _get_pointer_targets(facts: ExportFacts) -> dict[str, set[str]]:
    """Collect what ``run => save`` gives pointers of each name, once."""

    def collect_targets() -> dict[str, set[str]]:
        targets: dict[str, set[str]] = {}
        for pointer, routines in _list_pointer_assignments(facts):
            if kind_of(pointer) == "Name":
                name = str(pointer).lower()
                targets.setdefault(name, set()).update(routines)
        return targets

    return facts.answers("pointer targets", (), collect_targets)


def _list_pointer_assignments(
    facts: ExportFacts,
) -> Iterator[tuple[Base, set[str]]]:
    """
    List each pointer that a statement assigns, with the Routines it gets.

    None are listed for data, and for a target that no source shows.
    """
    for scopes in facts.get_call_model().scopes.values():
        for node in walk(find_part(scopes.routine.node, "Execution_Part")):
            if kind_of(node) != "Pointer_Assignment_Stmt":
                continue
            routines = _read_named_routine(
                facts,
                scopes.names.look_at(node),
                str(get_pointer_target(node)).lower(),
            )
            for pointer in list_reassociated_objects(node):
                yield pointer, routines


def _collect_components(facts: ExportFacts) -> dict[str, set[str]]:
    """Collect all targets assigned to each pointer component by name."""
    model = facts.get_call_model()
    components: dict[str, set[str]] = {
        name: set() for name in model.routines.pointer_components
    }
    if not components:
        return {}

    for source_type in model.routines.types:
        for declaration in walk(source_type.derived.definition):
            if kind_of(declaration) != "Proc_Decl":
                continue
            target = get_initial_target(declaration)
            if kind_of(target) == "Name":
                component = str(require_part(declaration, "Name")).lower()
                components[component].update(
                    _read_named_routine(
                        facts, source_type.lookup, str(target).lower()
                    )
                    or {REENTRANT}
                )

    for pointer, routines in _list_pointer_assignments(facts):
        if kind_of(pointer) != "Data_Pointer_Object":
            continue
        component = str(list_reference_parts(pointer)[-1]).lower()
        if component in components:
            components[component].update(routines or {REENTRANT})
    return components


def _is_set_locally(routine: Routine, value: Base) -> bool:
    """Prove that a local object's component has a direct pointer assignment."""
    parts = list_reference_parts(value)
    if len(parts) != 2 or kind_of(parts[0]) != "Name":
        return False

    owner = str(parts[0]).lower()
    binding = routine.scope.bindings.get(owner)
    if (
        binding is None
        or owner in routine.arguments
        or binding.attributes & {"pointer", "target"}
    ):
        return False

    # An internal routine can replace the object by host association
    # without taking it as an actual argument.
    internal = find_part(routine.scope.node, "Internal_Subprogram_Part")
    if any(
        kind_of(node) == "Name" and str(node).lower() == owner
        for node in walk(internal)
    ):
        return False

    # An assignment to the whole object or a call taking it can supply
    # another target.
    # Only accept direct, unconditional pointer assignments.
    assigned = False
    for node in walk(routine.execution):
        if node is value:
            # A later statement in a loop can change the next registration.
            return assigned and not any(
                kind_of(parent) in {DO_CONSTRUCT, "Block_Label_Do_Construct"}
                for parent in walk_ancestors(value)
            )
        if kind_of(node) != "Name" or str(node).lower() != owner:
            continue
        obj = get_parent(node)
        if kind_of(obj) != "Data_Pointer_Object":
            return False
        statement = find_statement_of(node)
        if (
            get_parent(statement) is not routine.execution
            or str(obj).lower() != str(value).lower()
        ):
            return False
        assigned = True
    return False
