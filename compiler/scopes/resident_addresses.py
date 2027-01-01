"""
Objects that calls hand over by their C address, such as ``c_loc(frame)``.

A callee makes a pointer of the address and reaches the object's arrays through
it. The callers cannot name such a pointer, so FTC would keep those arrays on
the host. Where every call provably hands over one object of the pointer's
type, the call counts as passing the object itself:

    call save(c_loc(d))                       ! like call save_frame(d)
    call start_thread(c_funloc(save), c_loc(d))

    subroutine save(p) bind(c)
      type(c_ptr), value :: p
      type(frame), pointer :: d
      call c_f_pointer(p, d)
      print *, d%u
    end subroutine

Only the forms recognized here count.
Any other use of the callee, its argument or its pointer drops the proof.
"""

from __future__ import annotations

import re
from collections.abc import (
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import replace
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.control_flow import TRANSFERRING
from compiler.frontend.resolver import list_specification_statements
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    collect_other_names,
    find_parent_begun_by,
    find_parent_of_kind,
    find_parent_past,
    find_statement_of,
    get_actual_value,
    get_assignment_target,
    get_declared_binding,
    get_designator,
    get_header_binding,
    get_pointer_target,
    get_reference_name,
    get_routine_name,
    is_header,
    kind_of,
    list_associations,
    list_declared_names,
    list_operands,
    unwrap_parentheses,
    walk_ancestors,
    walk_parent_pairs,
    walk_variable_names,
)
from compiler.frontend.uses import read_use_statement
from compiler.scopes.resident_calls import (
    hides_statement,
    list_call_sites,
    list_sites,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_handed_routines import read_routine_address
from compiler.source_analysis.associations import Scopes, TypedPath
from compiler.source_analysis.callees import (
    INTRINSIC,
    INTRINSIC_ROUTINES,
    Callee,
    list_calls,
    list_value_dummies,
    match_arguments,
    may_mean_intrinsic,
    resolve_c_binding,
    resolve_name_in,
)
from compiler.source_analysis.names import (
    DERIVED_TYPE,
    ELEMENTWISE_OPERATIONS,
    Component,
    VisibleNames,
    is_interoperable_pointer,
)
from compiler.source_analysis.reach import compute_closure, walk_closure
from compiler.source_analysis.routines import (
    Declaration,
    collect_escaping_names,
    list_interface_bodies,
    normalize,
)
from compiler.source_analysis.source_effects import Routine
from compiler.source_analysis.source_types import ObjectType, SourceType
from compiler.source_analysis.statement_effects import is_explicit_call

# How the parser reads a reference with arguments.
# A keyword argument makes one look like a constructor of a type.
_REFERENCES = frozenset(
    {"Part_Ref", "Function_Reference", "Structure_Constructor"}
)

# What can name a Routine or a variable.
_NAMES = frozenset({"Name", "Type_Name", "Intrinsic_Name"})

# A directive of any kind, and a line that only OpenMP compiles.
_DIRECTIVE = re.compile(r"\s*!\$")

# What of such a line may stand in the middle of a name that goes on.
_BETWEEN_PARTS = re.compile(r"!\$\w*|&|\s")

# What designates a part of the variable it begins with.
_DESIGNATORS = frozenset(
    {
        *("Data_Ref", "Part_Ref", "Array_Section", "Substring"),
        *("Data_Pointer_Object", "Proc_Component_Ref"),
    }
)

# The expressions that use the values of their operands and no addresses.
_USING_VALUES = ELEMENTWISE_OPERATIONS | {
    *("Level_3_Expr", "Array_Constructor", "Subscript_Triplet"),
    "Intrinsic_Function_Reference",
}

# The statements that do so outside calls and pointer assignments.
# Own statement list: a proof about addresses, any other fails it.
_STATEMENTS_USING_VALUES = TRANSFERRING | {
    *("Assignment_Stmt", "Allocate_Stmt", "Deallocate_Stmt", "Nullify_Stmt"),
    *("Open_Stmt", "Close_Stmt", "Inquire_Stmt"),
    *("If_Stmt", "If_Then_Stmt", "Else_If_Stmt", "Select_Case_Stmt"),
    *("Nonlabel_Do_Stmt", "Where_Stmt", "Where_Construct_Stmt"),
}

# The intrinsic Routines that keep no address of their arguments.
_KEEPING_NOTHING = frozenset(
    {INTRINSIC + "c_f_pointer", INTRINSIC + "move_alloc"}
)


class ObjectPointer(NamedTuple):
    """The pointer that a Routine makes of an address it is handed."""

    # The pointer: ``d`` after ``call c_f_pointer(p, d)``.
    name: str

    # Its name in that call, which reads no value of the object.
    association: Base

    # The type of the pointer, by its definition.
    type: SourceType


class AddressedObject(NamedTuple):
    """An object that a call hands over by its address."""

    callee: str
    dummy: str
    type: SourceType


class AddressProof(NamedTuple):
    """The callees whose calls hand over objects by their addresses."""

    # By Routine and Dummy argument: ``{"m::save": {"p": ObjectPointer(...)}}``.
    pointers: dict[str, dict[str, ObjectPointer]] = {}

    # Those of them that C may run, on a thread of its own.
    handed: frozenset[str] = frozenset()

    # The objects by the identity of what names them: ``d`` in ``c_loc(d)``.
    objects: dict[int, AddressedObject] = {}

    def leave_out(self, callees: Collection[str]) -> AddressProof:
        """Leave out the callees that ask for the arrays themselves."""
        return AddressProof(
            {
                name: found
                for name, found in self.pointers.items()
                if name not in callees
            },
            self.handed.difference(callees),
            {
                node: found
                for node, found in self.objects.items()
                if found.callee not in callees
            },
        )


def get_address_proof(facts: ExportFacts) -> AddressProof:
    """Find the callees that are proven to take objects, once per export."""
    if facts.address_proof is None:
        facts.address_proof = _prove_addresses(facts)
    return facts.address_proof


@contextmanager
def bind_objects(facts: ExportFacts, routine: Routine) -> Generator[None]:
    """
    Treat each proven pointer of a Routine as the object it is handed.

    The arrays of the object are then the business of the calls, as those of a
    Dummy argument ``type(frame) :: d`` are.
    """
    pointers = get_address_proof(facts).pointers.get(routine.qualified, {})
    bindings = routine.scope.bindings
    original = {each.name: bindings[each.name] for each in pointers.values()}
    bindings.update(
        {
            name: replace(binding, attributes=binding.attributes - {"pointer"})
            for name, binding in original.items()
        }
    )
    facts.associated_names = {
        id(each.association) for each in pointers.values()
    }
    try:
        yield
    finally:
        bindings.update(original)
        facts.associated_names = set()


def _prove_addresses(facts: ExportFacts) -> AddressProof:
    """
    Check every call and every other mention of the possible callees.

    A callee without a proof stays out, whatever its other calls hand over.
    """
    model = facts.get_call_model()
    pointers = {
        name: found
        for name, scopes in model.scopes.items()
        if (found := _read_object_pointers(facts, name, scopes))
    }
    if not pointers or _may_hide_references(facts):
        return AddressProof()

    # The names that calls checked here give a callee, by identity.
    checked: set[int] = set()
    handed: set[str] = set()
    addressed: dict[int, AddressedObject] = {}
    for caller, scopes in model.scopes.items():
        for site in list_sites(facts, caller):
            for target in site.call.callees.routines:
                if target.routine not in pointers:
                    continue
                if not site.call.implicit_binding:
                    checked.add(id(get_designator(site.node)))
                found = _find_addressed_objects(
                    facts, scopes, site, target, pointers[target.routine]
                )
                addressed.update(found)
                _keep_dummies(pointers[target.routine], found.values())

            for name, callee in _list_handed_callees(facts, scopes, site):
                if callee not in pointers:
                    continue
                checked.add(id(name))
                handed.add(callee)
                found = _find_handed_object(
                    facts, scopes, site, callee, pointers[callee]
                )
                addressed.update(found)
                _keep_dummies(pointers[callee], found.values())

    for name in list_other_references(facts, pointers, checked):
        pointers[name].clear()

    proven = {name: found for name, found in pointers.items() if found}
    return AddressProof(
        proven,
        frozenset(handed & proven.keys()),
        {
            node: each
            for node, each in addressed.items()
            if each.dummy in proven.get(each.callee, {})
        },
    )


def _keep_dummies(
    pointers: dict[str, ObjectPointer], addressed: Iterable[AddressedObject]
) -> None:
    """Drop the pointers of the Dummy arguments that get no object."""
    for dummy in pointers.keys() - {each.dummy for each in addressed}:
        del pointers[dummy]


def _read_object_pointers(
    facts: ExportFacts, name: str, scopes: Scopes
) -> dict[str, ObjectPointer]:
    """
    Read which addresses a Routine only turns into a pointer at one object.

    For ``call c_f_pointer(p, d)`` the result has ``d`` under ``p``.
    """
    routine = scopes.routine
    own = scopes.names.own_scope
    addresses = [
        dummy
        for dummy in list_value_dummies(routine.node)
        if _has_plain_declaration(scopes, dummy)
        and _is_plain_address(own.declarations[dummy], scopes.names)
    ]
    analyzed = facts.analysis.routines.get(name)
    if (
        not addresses
        or analyzed is None
        or analyzed.execution is None
        or not routine.hosts
        # A line that only OpenMP compiles may use the address too.
        or any(map(hides_statement, walk(routine.node)))
    ):
        return {}

    associated = Callee(INTRINSIC + "c_f_pointer")
    sites = list(list_call_sites(facts, analyzed))
    found: dict[str, ObjectPointer] = {}
    for site in sites:
        callees = site.call.callees
        if (
            callees.routines != (associated,)
            or callees.reason
            or callees.outside
        ):
            continue
        given = match_arguments(
            site.call, INTRINSIC_ROUTINES["c_f_pointer"].dummies, associated
        )
        # With SHAPE the pointer is an array of objects.
        if given is None or given.keys() != {"cptr", "fptr"}:
            continue

        address, pointer = unwrap_parentheses(given["cptr"]), given["fptr"]
        dummy, target = str(address).lower(), str(pointer).lower()
        if (
            kind_of(address) != "Name"
            or kind_of(pointer) != "Name"
            or dummy not in addresses
            or _list_later_uses(scopes, dummy) != [address]
            or scopes.is_associate_name(dummy, address)
        ):
            continue

        type_ = _read_pointer_type(facts, scopes, target)
        if (
            type_ is not None
            and target in analyzed.scope.bindings
            and all(
                use is pointer or _keeps_association(facts, use, sites)
                for use in _list_later_uses(scopes, target)
            )
            and not _may_keep_address(facts, Reached(name, target))
        ):
            found[dummy] = ObjectPointer(target, pointer, type_)
    return found


def _has_plain_declaration(scopes: Scopes, name: str) -> bool:
    """
    Tell whether a type declaration says all of a Routine's own variable.

    No other statement gives it an attribute or storage, and no BLOCK or
    internal Routine declares the name again.
    """
    own = scopes.names.own_scope
    return (
        name in own.declarations
        and name
        not in own.attributed
        | own.separate_bounds.keys()
        | own.exposures.keys()
        and sum(
            kind_of(node) == "Entity_Decl"
            and str(get_designator(node)).lower() == name
            for node in walk(scopes.routine.node)
        )
        == 1
    )


def _is_plain_address(declared: Declaration, lookup: VisibleNames) -> bool:
    """Accept a dummy ``type(c_ptr), value``, also with INTENT(IN)."""
    named = DERIVED_TYPE.fullmatch(normalize(declared.dtype))
    if (
        named is None
        or declared.bounds is not None
        or not _list_attributes(declared) <= {"value", "intent(in)"}
    ):
        return False

    origins = lookup.find_origins(named[1], type_name=True)
    return (
        origins is not None
        and is_interoperable_pointer(origins)
        and origins.intrinsic == {"c_ptr"}
    )


def _list_attributes(declared: Declaration) -> set[str]:
    """List the attributes of a type declaration, in normalized text."""
    return set(filter(None, normalize(declared.attributes).split(",")))


def _list_later_uses(scopes: Scopes, name: str) -> list[Base]:
    """List a variable's uses besides the **Header** and the declaration."""
    return [
        node
        for node in walk_variable_names(scopes.routine.node)
        if str(node).lower() == name
        and find_parent_begun_by(node, "Entity_Decl") is None
        and not is_header(find_statement_of(node))
    ]


def _is_own_pointer(scopes: Scopes, name: str) -> bool:
    """Tell whether a variable is a pointer that ends with each call."""
    own = scopes.names.own_scope
    if not _has_plain_declaration(scopes, name):
        return False

    declared = own.declarations[name]
    return (
        "pointer" in _list_attributes(declared)
        and not own.keeps_value(declared)
        and name not in collect_escaping_names(scopes.routine.node)
    )


def _read_pointer_type(
    facts: ExportFacts, scopes: Scopes, name: str
) -> SourceType | None:
    """
    Read the type of a local ``type(frame), pointer :: d``.

    None for a pointer that keeps its target between calls, CLASS and arrays.
    """
    if not _is_own_pointer(scopes, name):
        return None

    declared = scopes.names.own_scope.declarations[name]
    if declared.bounds is not None or _list_attributes(declared) != {"pointer"}:
        return None

    found = facts.get_call_model().routines.types.read_object_type(
        declared.dtype, scopes.names
    )
    return (
        None
        if not isinstance(found, ObjectType) or found.polymorphic
        else found.type
    )


def _keeps_association(
    facts: ExportFacts, name: Base, sites: Sequence[CallSite]
) -> bool:
    """
    Tell whether a use of a pointer surely leaves its target as it is.

    It does in ``d%u``, ``associated(d)`` and as an Actual argument of a
    Dummy argument that is no pointer. ``d => other`` and ``deallocate(d)``
    do not.
    """
    # ``d%q => x`` gives a component another target.
    if any(
        find_parent_begun_by(name, kind) is not None
        for kind in ("Data_Ref", "Procedure_Designator", "Data_Pointer_Object")
    ):
        return True

    scopes = facts.get_call_model().scopes
    for site in sites:
        if _hands_on(site, name):
            for dummy in _list_dummies_given(facts, site, name):
                if dummy is None:
                    return False
                own = scopes[dummy.routine].names.own_scope
                if (
                    dummy.name not in own.declarations
                    or dummy.name in own.pointers | own.allocatables
                ):
                    return False
            return True

    reference = find_parent_past(name, {"Actual_Arg_Spec_List"})
    return (
        reference is not None
        and kind_of(reference) == "Intrinsic_Function_Reference"
        and get_reference_name(reference) == "associated"
    )


class Reached(NamedTuple):
    """A name by which a Routine reaches an object or a part of it."""

    # Its qualified name.
    routine: str

    name: str


def _may_keep_address(facts: ExportFacts, reached: Reached) -> bool:
    """
    Tell whether a part of what a name reaches may be reached after the call.

    With ``d%u`` it may after ``kept => d%u`` and ``kept = c_loc(d%u)`` for a
    ``kept`` of a module, and where **Outside code** gets the array.
    """
    return None in walk_addresses(facts, [reached])


def walk_addresses(
    facts: ExportFacts, seeds: Iterable[Reached | None]
) -> Iterator[Reached | None]:
    """
    Yield the names that get the address of what ``seeds`` reach.

    They are the seeds, **Dummy arguments**, associate names and pointers that
    end with their call, as after ``part => d%u``.
    None stands for any other place, which may keep the address.
    """

    def list_next(reached: Reached | None) -> Iterable[Reached | None]:
        """List the names that get the address from one of them."""
        if reached is None:
            return []

        scopes = facts.get_call_model().scopes.get(reached.routine)
        if scopes is None or any(
            map(hides_statement, walk(scopes.routine.node))
        ):
            return [None]

        sites = list(list_sites(facts, reached.routine))
        return [
            following
            for use in _list_later_uses(scopes, reached.name)
            for following in follow_use(facts, scopes, sites, use)
        ]

    return walk_closure(seeds, list_next)


def follow_use(
    facts: ExportFacts, scopes: Scopes, sites: Sequence[CallSite], use: Base
) -> Iterator[Reached | None]:
    """
    List the names that get the address of what a use designates.

    None stands for any place not recognized here, which may keep it.
    """
    # The whole designator: ``d%u(1)`` for ``d`` or ``d%u``.
    reference = use
    for above in walk_ancestors(use):
        if (
            kind_of(above) not in _DESIGNATORS
            or get_designator(above) is not reference
        ):
            break
        reference = above

    handing = [
        site
        for site in sites
        if site.node is reference or _hands_on(site, reference)
    ]
    for site in handing:
        yield from _list_dummies_given(facts, site, reference)
    if handing:
        return

    routines = facts.get_call_model().routines
    for below, above in walk_parent_pairs(reference):
        kind = kind_of(above)
        if kind in _USING_VALUES:
            return

        if kind in _REFERENCES:
            # A constructor such as ``view(d%u)`` looks like a reference.
            # An element such as ``v(d%u)`` only uses the value.
            # A part after ``%`` is looked at with the whole path.
            path = find_parent_of_kind(above, "Data_Ref") or above
            if kind != "Part_Ref" or is_explicit_call(path, scopes):
                yield None
            return

        if kind == "Pointer_Assignment_Stmt":
            if below is get_pointer_target(above):
                pointer = str(get_assignment_target(above)).lower()
                yield (
                    Reached(scopes.routine.qualified, pointer)
                    if _is_own_pointer(scopes, pointer)
                    else None
                )
            return

        if kind in ASSOCIATION_HEADERS.values():
            for name, selector in list_associations(above):
                if selector is reference:
                    yield Reached(scopes.routine.qualified, str(name).lower())
            return

        if kind.endswith("_Stmt"):
            if kind not in _STATEMENTS_USING_VALUES or (
                kind in TRANSFERRING and routines.defines_io
            ):
                yield None
            return


def _hands_on(site: CallSite, reference: Base) -> bool:
    """Tell whether a call has a designator among its Actual arguments."""
    return any(
        value is reference
        for value in site.list_argument_values(include_receiver=True)
    )


def _list_dummies_given(
    facts: ExportFacts, site: CallSite, reference: Base
) -> Iterator[Reached | None]:
    """
    List the Dummy arguments that a call gives a designator.

    None stands for what the sources do not show and for an intrinsic
    Routine such as ``c_loc``, whose result can be kept.
    """
    callees = site.call.callees
    if callees.reason or callees.outside or not callees.routines:
        yield None
        return

    model = facts.get_call_model()
    for target in callees.routines:
        if target.routine in _KEEPING_NOTHING:
            continue
        if target.routine not in model.scopes:
            yield None
            continue

        # A defined operation or assignment gives its operands in order.
        dummies = model.routines.dummy_names[target.routine]
        given = (
            dict(zip(dummies, list_operands(site.node), strict=False))
            if site.call.implicit_binding
            else match_arguments(site.call, dummies, target)
        )
        if given is None:
            yield None
            continue

        # ``d%area(1)`` is the call and names the object that it passes.
        for dummy, value in given.items():
            if value is reference or (
                site.node is reference and dummy == target.passed
            ):
                yield Reached(target.routine, dummy)


def _find_addressed_objects(
    facts: ExportFacts,
    scopes: Scopes,
    site: CallSite,
    target: Callee,
    pointers: dict[str, ObjectPointer],
) -> dict[int, AddressedObject]:
    """List the objects of the pointers' types that a direct call passes."""
    # An interface of its own can name the arguments differently.
    if target.interface_dummies is not None or target.unknown_interface:
        return {}

    routines = facts.get_call_model().routines
    given = match_arguments(
        site.call, routines.dummy_names[target.routine], target
    )
    return {
        id(designator): AddressedObject(target.routine, dummy, pointer.type)
        for dummy, pointer in pointers.items()
        if given is not None
        and dummy in given
        and (
            designator := _find_object(
                facts, scopes, given[dummy], pointer.type
            )
        )
        is not None
    }


class _HandedCallee(NamedTuple):
    """A Routine whose address a call hands to **Outside code**."""

    # Its name in ``c_funloc(save)``.
    name: Base

    # Its qualified name.
    routine: str


def _list_handed_callees(
    facts: ExportFacts, scopes: Scopes, site: CallSite
) -> Iterator[_HandedCallee]:
    """List the Routines that a call hands over by ``c_funloc``."""
    if not site.call.callees.outside:
        return

    for value in site.call.actuals:
        address = read_routine_address(facts, scopes, get_actual_value(value))
        if (
            address is not None
            and kind_of(address.argument) == "Name"
            and len(address.routines) == 1
        ):
            (routine,) = address.routines
            yield _HandedCallee(address.argument, routine)


def _find_handed_object(
    facts: ExportFacts,
    scopes: Scopes,
    site: CallSite,
    callee: str,
    pointers: dict[str, ObjectPointer],
) -> dict[int, AddressedObject]:
    """
    Find the one object that a call hands to C with the callee to run on it.

    ``call start(c_funloc(save), c_loc(d))`` hands ``d``. With another address
    or another Routine beside them, FTC cannot tell which belong together.
    """
    callees = site.call.callees
    dummies = facts.get_call_model().routines.dummy_names[callee]
    if (
        callees.routines
        or callees.reason
        or len(dummies) != 1
        or pointers.keys() != set(dummies)
        or any(
            len(_list_references_of(facts, scopes, site, name)) != 1
            for name in ("c_funloc", "c_loc")
        )
    ):
        return {}

    ((dummy, pointer),) = pointers.items()
    return {
        id(designator): AddressedObject(callee, dummy, pointer.type)
        for value in site.call.actuals
        if (designator := _find_object(facts, scopes, value, pointer.type))
        is not None
    }


def _list_references_of(
    facts: ExportFacts, scopes: Scopes, site: CallSite, name: str
) -> list[Base]:
    """List what may refer to an intrinsic anywhere in a call's arguments."""
    resolver = facts.get_call_model().modules.resolver
    return [
        node
        for value in site.call.actuals
        for node in walk(value)
        if kind_of(node) in _REFERENCES
        and may_mean_intrinsic(
            resolver,
            scopes.routine.list_scopes_at(node),
            get_reference_name(node),
            name,
        )
    ]


def _read_located_object(
    facts: ExportFacts, scopes: Scopes, value: Base
) -> Base | None:
    """Read ``x`` of an Actual argument that is surely ``c_loc(x)``."""
    reference = unwrap_parentheses(get_actual_value(value))
    if kind_of(reference) not in _REFERENCES:
        return None

    calls = list_calls(reference, scopes, facts.get_call_model().routines)
    if len(calls) != 1:
        return None
    (call,) = calls
    if (
        call.callees.routines != (Callee(INTRINSIC + "c_loc"),)
        or call.callees.outside
        or call.callees.reason
        or len(call.actuals) != 1
    ):
        return None
    return get_actual_value(call.actuals[0])


def _find_object(
    facts: ExportFacts, scopes: Scopes, value: Base, type_: SourceType
) -> Base | None:
    """
    Find what names the one object, of exactly the given type, in ``c_loc``.

    None for an array or its element, and for CLASS, which may hold an
    extension of the type.
    """
    designator = _read_located_object(facts, scopes, value)
    located = (
        scopes.locate_object(designator, designator)
        if designator is not None
        else None
    )
    if not isinstance(located, TypedPath):
        return None

    type_spec, lookup, components = located
    for name in components:
        component = lookup.select_component(type_spec, name)
        if (
            not isinstance(component, Component)
            or component.declaration.bounds is not None
        ):
            return None
        type_spec, lookup = component.declaration.dtype, component.owner

    types = facts.get_call_model().routines.types
    found = types.read_object_type(type_spec, lookup)
    if (
        not isinstance(found, ObjectType)
        or found.polymorphic
        or found.type is not type_
    ):
        return None
    return designator


def _may_hide_references(facts: ExportFacts) -> bool:
    """
    Tell whether a line may name Routines that the parser does not show.

    A statement of which only OpenMP compiles some lines may.
    """
    return any(
        hides_statement(node) and "&" in str(node)
        for tree in facts.analysis.trees
        for node in walk(tree)
    )


def list_other_references(
    facts: ExportFacts, callees: Collection[str], checked: Collection[int]
) -> set[str]:
    """
    Find the callees that something besides the checked names may refer to.

    It may be ``f = c_funloc(save)``, ``p => save``, a type-bound ``save`` or
    an interface with its binding label. USE statements, generic interfaces
    and PUBLIC lists run nothing by themselves.
    """
    found = _list_labelled(facts, callees)
    named = _map_local_names(facts, callees)
    name_scopes = _map_name_scopes(facts)
    directives: list[str] = []
    for tree in facts.analysis.trees:
        for node in walk(tree):
            if kind_of(node) == "Comment":
                if _DIRECTIVE.match(str(node)):
                    directives.append(str(node).lower())
            elif (
                kind_of(node) in _NAMES
                and (name := str(node).lower()) in named
                and id(node) not in checked
                and not _is_mention(node)
            ):
                meant = _find_routines_named(facts, name_scopes, node)
                found |= named[name] if meant is None else meant

    # A name may go on in the next line of a directive.
    text = _BETWEEN_PARTS.sub("", "".join(directives))
    for name, meant in named.items():
        if name in text:
            found |= meant
    return found & set(callees)


class _NameScope(NamedTuple):
    """What names mean in a unit or a Routine."""

    lookup: VisibleNames

    # None in the specifications of a module.
    scopes: Scopes | None


def _map_name_scopes(facts: ExportFacts) -> dict[int, _NameScope]:
    """Map the units and Routines of the sources by the identity of a node."""
    model = facts.get_call_model()
    return {
        id(lookup.innermost): _NameScope(lookup, None)
        for lookup in model.lookups
        if not lookup.blocks
    } | {
        id(scopes.routine.node): _NameScope(scopes.names, scopes)
        for scopes in model.scopes.values()
    }


def _find_routines_named(
    facts: ExportFacts, name_scopes: Mapping[int, _NameScope], name: Base
) -> set[str] | None:
    """
    Find the Routines that a name may mean where it stands.

    The result is empty for a variable of the same name, and None where the
    sources do not show the meaning.
    """
    found = next(
        (
            name_scopes[id(above)]
            for above in walk_ancestors(name)
            if id(above) in name_scopes
        ),
        None,
    )
    if found is None:
        return None

    text, lookup = str(name).lower(), found.lookup
    if found.scopes is not None:
        if found.scopes.is_associate_name(text, name):
            return set()
        lookup = found.scopes.names.look_at(name)

    given = resolve_name_in(text, lookup, facts.get_call_model().routines)
    if lookup.find_origins(text) is None or (
        given is not None and given.reason
    ):
        return None
    return {target.routine for target in given.routines} if given else set()


def _is_mention(name: Base) -> bool:
    """
    Tell whether a name runs nothing and hands no address where it is.

    A function without RESULT sets its result by ``save = 0``.
    """
    statement = find_statement_of(name)
    kind = kind_of(statement)
    return (
        kind in {"Use_Stmt", "Access_Stmt"}
        or (
            kind == "Procedure_Stmt"
            and find_parent_of_kind(statement, "Interface_Block") is not None
        )
        or (
            is_header(statement)
            and get_routine_name(statement) == str(name).lower()
        )
        or (
            kind == "Assignment_Stmt"
            and get_assignment_target(statement) is name
        )
        or id(name) in collect_other_names(statement)
    )


def _map_local_names(
    facts: ExportFacts, callees: Collection[str]
) -> dict[str, set[str]]:
    """List the callees that each name may mean in some scope."""
    renames: dict[str, set[str]] = {}
    for tree in facts.analysis.trees:
        for node in walk(tree):
            if kind_of(node) == "Use_Stmt":
                for item in read_use_statement(node).items:
                    if item.renamed:
                        renames.setdefault(item.remote, set()).add(item.local)

    # A module can pass a renamed Routine on under another name.
    named: dict[str, set[str]] = {}
    for callee in callees:
        for name in compute_closure(
            [callee.rsplit("::", 1)[-1]], lambda each: renames.get(each, ())
        ):
            named.setdefault(name, set()).add(callee)
    return named


def _list_labelled(facts: ExportFacts, callees: Collection[str]) -> set[str]:
    """Find the callees that an interface with BIND(C) may stand for."""
    model = facts.get_call_model()
    found: set[str] = set()
    for lookup in model.lookups:
        bindings = [
            (get_header_binding(header), get_routine_name(header))
            for _, header in list_interface_bodies(
                lookup.innermost, abstract=False
            )
        ] + [
            (get_declared_binding(statement), name)
            for statement in list_specification_statements(lookup.innermost)
            if kind_of(statement) == "Procedure_Declaration_Stmt"
            for name in list_declared_names(statement)
        ]
        for binding, name in bindings:
            if binding is None:
                continue
            definitions = resolve_c_binding(
                binding, name, lookup, model.routines
            )
            found.update(
                model.routines.bound_to_c
                if definitions is None
                else definitions
            )
    return found & set(callees)
