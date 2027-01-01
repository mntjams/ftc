"""Find arrays that need TARGET for a residency domain across sources."""

from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.arguments import find_sole_actual, pair_arguments
from compiler.frontend.resolver import (
    Declared,
    Resolver,
    Unknown,
    list_scope_statements,
    list_specification_statements,
)
from compiler.frontend.syntax import (
    HeaderBinding,
    declares_routine_pointers,
    find_header,
    find_result_type_spec,
    find_statement_of,
    get_actual_value,
    get_argument_list,
    get_array_specs,
    get_assignment_target,
    get_declared_binding,
    get_designator,
    get_entry_name,
    get_header_binding,
    get_initial_target,
    get_item_span,
    get_keyword,
    get_pointer_target,
    get_reference_name,
    get_result_name,
    get_routine_interface,
    get_routine_name,
    kind_of,
    list_actual_arguments,
    list_attributes,
    list_declared_names,
    list_operands,
    list_parts,
    list_reference_parts,
    read_base_name,
    walk_ancestors,
)
from compiler.resident.storage import (
    collect_dummy_names,
    collect_dummy_targets,
    read_scope_span,
)
from compiler.scopes.resident_splice import ARRAY_BINDINGS
from compiler.source_analysis.associations import (
    Change,
    ReceiverExpression,
    Scopes,
)
from compiler.source_analysis.call_model import CallModel, read_call_model
from compiler.source_analysis.callees import (
    INTRINSIC,
    Call,
    Callee,
    MatchedCall,
    MissingBody,
    find_declared_interface,
    find_passed_dummy,
    list_calls,
    list_hidden_calls,
    make_value_types,
    match_arguments,
    match_calls,
    qualify_external,
    read_receiver_type_name,
    resolve_c_binding,
    takes_arguments,
)
from compiler.source_analysis.change_summaries import list_explicit_calls
from compiler.source_analysis.names import (
    DEFINED_OPERATIONS,
    DerivedType,
    Names,
    ScopedName,
    VisibleNames,
    declaration_keeps_value,
    list_entry_specifications,
    list_path_parts,
    read_derived_type_name,
)
from compiler.source_analysis.routines import (
    Routine,
    list_dummy_names,
    list_interface_bodies,
    normalize,
    read_header,
)
from compiler.source_analysis.source_types import ObjectType, SourceType
from compiler.source_analysis.value_types import (
    match_arguments_by_type,
    means_intrinsic,
    read_routine_types,
)


class TargetSource(NamedTuple):
    """Expanded source and its original line locations."""

    text: str
    tree: Base
    name_line: Callable[[int], str]
    ordinary: "TargetSource | None" = None


def _requires_array_address(call: Call, node: Base, scopes: Scopes) -> bool:
    """Distinguish runtime functions from user bindings with the same name."""
    # A list gather identifies a dummy table by its own address.
    # A pointer component can have a target independent of its parent.
    if any(
        callee.routine == INTRINSIC + "c_loc"
        for callee in call.callees.routines
    ):
        value = get_actual_value(call.actuals[0])
        return kind_of(value) == "Name" and not scopes.is_associate_name(
            str(value).lower(), node
        )

    if (
        kind_of(node) == "Call_Stmt"
        or call.receiver is None
        or call.binding not in ARRAY_BINDINGS
    ):
        return False

    receiver = read_receiver_type_name(call.receiver, node, scopes)
    return receiver in {None, "resident_domain"} or not call.callees.routines


class _Binding(NamedTuple):
    description: str
    header: Base


class _Conflict(NamedTuple):
    reason: str
    statement: Base


class _Match(NamedTuple):
    left: Base
    right: Base


class _Interface(NamedTuple):
    """A routine interface with its body or None for an implicit one."""

    body: Base | None
    passed: str | None = None
    pointer: bool = False


class _Signature(NamedTuple):
    """The names and declaring scope of a routine."""

    name: str
    dummies: Sequence[str]
    scope: Base


class _Initializer(NamedTuple):
    lookup: VisibleNames
    statement: Base
    interface: Base | None


class _Candidates(NamedTuple):
    matches: list[MatchedCall]
    overloaded: bool


class _Targets:
    """
    Propagate TARGET from each binding to declarations that must agree.

    Edges between corresponding dummy arguments go both ways. A call adds
    a one-way edge from the callee's dummy to the caller's actual argument.
    A caller can pass a bound array to a routine that never binds it.
    """

    def __init__(self, model: CallModel):
        self.model = model

        # The project's outside-code patterns limit the call graph.
        # They do not prove that a missing module lacks an interface.
        self.imports = Resolver(model.modules.find_module)
        self.required: dict[ScopedName, _Binding] = {}

        # Own arrays whose address generated code takes, and whether the
        # domain forgets all that it knows by these addresses in time.
        self.addressed: dict[ScopedName, bool] = {}
        self.dummies: dict[int, set[str]] = {}
        self.eligible: dict[int, set[str]] = {}
        self.external_interfaces: dict[str, Base] = {}
        self.implicit_interfaces: dict[ScopedName, str | None] = {}
        self.types = model.routines.types
        self.unavailable_interfaces: set[ScopedName] = set()

        # The names that ENTRY statements give refused routines of a module.
        self.entries: set[ScopedName] = set()
        self.conflicts: dict[ScopedName, _Conflict] = {}
        self.edges: dict[ScopedName, set[ScopedName]] = defaultdict(set)
        self.matches: deque[_Match] = deque()
        self.interfaces: dict[ScopedName, Base] = {}
        self.constructors: dict[SourceType, list[str]] = {}
        self.bindings: dict[SourceType, dict[str, _Interface]] = defaultdict(
            dict
        )
        self.scopes: dict[int, VisibleNames] = {}

    def read_signature(self, body: Base) -> _Signature:
        return _Signature(
            get_routine_name(read_header(body)), list_dummy_names(body), body
        )

    def queue_match(self, left: Base, right: Base) -> None:
        """Both interfaces must agree by position, even with different names."""
        self.matches.append(_Match(left, right))

    def connect_interfaces(self) -> None:
        """Connect matching dummies once all callbacks are known."""
        seen: set[frozenset[int]] = set()
        while self.matches:
            left, right = self.matches.popleft()
            pair = frozenset((id(left), id(right)))
            if pair in seen or left is right:
                continue
            seen.add(pair)
            first_result = self.find_result(left)
            second_result = self.find_result(right)
            if (
                first_result
                and second_result
                and first_result.body is not None
                and second_result.body is not None
            ):
                self.queue_match(first_result.body, second_result.body)
            left_signature = self.read_signature(left)
            right_signature = self.read_signature(right)
            for left_name, right_name in zip(
                left_signature.dummies, right_signature.dummies, strict=False
            ):
                left_dummy = ScopedName(id(left_signature.scope), left_name)
                right_dummy = ScopedName(id(right_signature.scope), right_name)
                if (
                    left_dummy in self.interfaces
                    and right_dummy in self.interfaces
                ):
                    self.queue_match(
                        self.interfaces[left_dummy],
                        self.interfaces[right_dummy],
                    )
                else:
                    self.connect_dummies(left_dummy, right_dummy)

    def connect_dummies(self, left: ScopedName, right: ScopedName) -> None:
        """A requirement on either declaration applies to both."""
        self.edges[left].add(right)
        self.edges[right].add(left)

    def record_target_conflict(
        self, body: Base, node: Base, reason: str
    ) -> None:
        interface = self.read_signature(body)
        scope = id(interface.scope)
        if scope not in self.eligible:
            self.eligible[scope] = collect_dummy_targets(interface.scope)
        for dummy in self.eligible[scope].intersection(interface.dummies):
            self.conflicts[ScopedName(id(interface.scope), dummy)] = _Conflict(
                f"{interface.name}({dummy}) cannot have TARGET because {reason}",
                node,
            )

    def index_scope(self, lookup: VisibleNames) -> None:
        scope = lookup.innermost
        self.scopes[id(scope)] = lookup
        for body, header in list_interface_bodies(scope):
            name = get_routine_name(header)
            self.interfaces[ScopedName(id(scope), name)] = body
            self.index_scope(
                VisibleNames(
                    (body, *lookup.list_scopes()), name, lookup.modules
                )
            )

        self.dummies[id(scope)] = collect_dummy_names(scope)
        local = (
            self.dummies[id(scope)]
            | self.model.modules.read_scope(scope).pointers
        )
        for body, header in list_interface_bodies(scope, abstract=False):
            name = get_routine_name(header)
            if name in local:
                continue
            self.match_external(
                name, body, header, get_header_binding(header), lookup
            )

        for statement in list_specification_statements(scope):
            kind = kind_of(statement)
            if (
                kind == "External_Stmt"
                or (
                    kind == "Type_Declaration_Stmt"
                    and "external"
                    in {attr.lower() for attr in list_attributes(statement)}
                )
                or (
                    kind == "Procedure_Declaration_Stmt"
                    and get_routine_interface(statement) is None
                )
            ):
                for name in list_declared_names(statement):
                    self.implicit_interfaces[ScopedName(id(scope), name)] = (
                        None if name in local else name
                    )

    def index_routines(self) -> None:
        for scopes in self.model.scopes.values():
            routine = scopes.routine
            self.index_routine(routine)
            if (
                routine.hosts
                and routine.qualified in self.model.routines.refused
            ):
                self.entries.update(
                    ScopedName(id(routine.hosts[0]), get_entry_name(statement))
                    for statement in list_scope_statements(routine.node)
                    if kind_of(statement) == "Entry_Stmt"
                )

    def index_routine(self, routine: Routine) -> None:
        """Link separate implementations to their declared interfaces."""
        if not routine.hosts:
            header = find_header(routine.node)
            if header is not None:
                key = ScopedName(id(routine.node), get_routine_name(header))
                self.interfaces[key] = routine.node
            return

        header = read_header(routine.node)
        name = get_routine_name(header)
        self.interfaces[ScopedName(id(routine.hosts[0]), name)] = routine.node

    def match_external(
        self,
        name: str,
        body: Base,
        declaration: Base,
        binding: HeaderBinding | None,
        lookup: VisibleNames,
    ) -> None:
        """Match definitions by external name or C label."""
        if binding is None:
            # Even without a definition, declarations of the same external
            # routine must agree across scopes.
            other = self.external_interfaces.setdefault(name, body)
            if other is not body:
                self.queue_match(other, body)
                return
            implementations = (qualify_external(name),)
        else:
            definitions = resolve_c_binding(
                binding, name, lookup, self.model.routines
            )
            if not definitions:
                self.record_target_conflict(
                    body,
                    declaration,
                    "its external BIND(C) interface must stay unchanged"
                    if definitions is not None
                    else "FTC cannot identify a local definition for its BIND(C) label",
                )
                return
            implementations = definitions
        for implementation in implementations:
            if scopes := self.model.scopes.get(implementation):
                self.queue_match(body, scopes.routine.node)

    def read_declared_interface(
        self, node: Base, lookup: VisibleNames
    ) -> _Interface | None:
        """Distinguish an implicit interface from an unavailable named one."""
        name = get_routine_interface(node)
        if name is None:
            return _Interface(None)
        body = find_declared_interface(node, lookup)
        if body is None:
            body = self.find_explicit_body(lookup, name)
        return _Interface(body) if body is not None else None

    def read_declarations(self) -> None:
        """Resolve initializers once their targets are known."""
        initializers: list[_Initializer] = []
        for lookup in self.scopes.values():
            scope = lookup.innermost
            for statement in list_specification_statements(scope):
                if kind_of(statement) != "Procedure_Declaration_Stmt":
                    continue
                declared = self.read_declared_interface(statement, lookup)
                if declared is None:
                    self.unavailable_interfaces.update(
                        ScopedName(id(scope), name)
                        for name in list_declared_names(statement)
                    )
                    continue
                interface = declared.body
                if declares_routine_pointers(statement):
                    initializers.append(
                        _Initializer(lookup, statement, interface)
                    )
                if interface is None:
                    continue
                pointers = self.model.modules.read_scope(scope).pointers
                for name in list_declared_names(statement):
                    self.interfaces[ScopedName(id(scope), name)] = interface
                    if (
                        name not in pointers
                        and name not in self.dummies[id(scope)]
                    ):
                        self.match_external(
                            name,
                            interface,
                            statement,
                            get_declared_binding(statement),
                            lookup,
                        )

        for initializer in initializers:
            self.read_initial_targets(*initializer)

    def read_initial_targets(
        self, lookup: VisibleNames, statement: Base, interface: Base | None
    ) -> None:
        for item in walk(statement):
            if kind_of(item) == "Proc_Decl":
                self.associate(
                    lookup, interface, get_initial_target(item), statement
                )

    def index_type(self, lookup: VisibleNames, derived: DerivedType) -> None:
        """Index components and bindings in the scope that defines a type."""
        key = self.types.read_definition(derived.definition, lookup)
        fields = self.constructors[key] = []
        for node in walk(derived.definition):
            kind = kind_of(node)
            if kind in {"Data_Component_Def_Stmt", "Proc_Component_Def_Stmt"}:
                fields.extend(list_declared_names(node))
            if kind != "Proc_Component_Def_Stmt":
                continue
            declared = self.read_declared_interface(node, lookup)
            if declared is None:
                continue
            interface = declared.body
            passed = None
            if interface is not None:
                passed = find_passed_dummy(
                    [normalize(attr) for attr in list_attributes(node)],
                    self.read_signature(interface).dummies,
                )
            for component in list_declared_names(node):
                self.bindings[key][component] = _Interface(
                    interface, passed, pointer=True
                )
            self.read_initial_targets(lookup, node, interface)
        for specific in key.specifics.values():
            binding = specific.syntax
            body = self.find_explicit_body(lookup, binding.routine)
            if body is not None:
                passed = find_passed_dummy(
                    binding.attributes, self.read_signature(body).dummies
                )
                self.bindings[key][binding.name] = _Interface(body, passed)

    def match_overrides(self) -> None:
        """Match a binding to the nearest ancestor that declares it."""
        for lookup in self.scopes.values():
            scope = lookup.innermost
            for derived in self.model.modules.read_scope(scope).types.values():
                self.index_type(lookup, derived)

        for owner, bindings in self.bindings.items():
            for name, method in bindings.items():
                ancestor = self.find_binding(owner.parent, name)
                if (
                    ancestor
                    and ancestor.body is not None
                    and method.body is not None
                ):
                    self.queue_match(ancestor.body, method.body)

    def find_binding(
        self, key: SourceType | None, name: str
    ) -> _Interface | None:
        if key is None:
            return None
        for owner in key.list_chain():
            if method := self.bindings.get(owner, {}).get(name):
                return method
        return None

    def resolve(self, lookup: VisibleNames, name: str) -> ScopedName | None:
        resolver = self.model.modules.resolver
        found = lookup.find_meaning(name)
        if isinstance(found, Unknown):
            return None
        if found is None:
            # An external routine has an explicit interface in its own
            # body and in scopes that inherit its name.
            external = self.model.scopes.get(qualify_external(name))
            if external and any(
                scope is external.routine.node for scope in lookup.list_scopes()
            ):
                return ScopedName(id(external.routine.node), name)
            return None
        owner = resolver.find_declaring_node(found)
        return ScopedName(id(owner), found.name)

    def find_explicit_body(
        self, lookup: VisibleNames, name: str
    ) -> Base | None:
        key = self.resolve(lookup, name)
        return self.interfaces.get(key) if key else None

    def find_receiver(
        self, scopes: Scopes, parts: Sequence[Base], node: Base
    ) -> SourceType | None:
        """Follow the receiver of a binding through nested components."""
        start = scopes.locate_receiver(
            [read_base_name(part) for part in parts], node
        )
        if start is None or isinstance(start, Unknown):
            return None
        if isinstance(start, ReceiverExpression):
            key = self.find_expression_type(start, scopes)
            receiver = ObjectType(key, polymorphic=False) if key else None
        else:
            receiver = self.types.read_object_type(
                start.type_spec, start.lookup
            )
        receiver = self.types.follow_components(receiver, start.components)
        return receiver.type if isinstance(receiver, ObjectType) else None

    def find_expression_type(
        self, start: ReceiverExpression, scopes: Scopes
    ) -> SourceType | None:
        """Find the declared result type or the type being constructed."""
        selector = start.selector
        name = get_reference_name(selector)
        body = self.find_explicit_body(start.lookup, name)
        if body is not None:
            return self.find_result_type(body)

        results = {
            self.find_result_type(callee.routine.node)
            for call in list_calls(selector, scopes, self.model.routines)
            for target, _ in self.match_implementations(
                scopes, selector, call
            ).matches
            if (callee := self.model.scopes.get(target.routine)) is not None
        }
        if results:
            return results.pop() if len(results) == 1 else None
        found = self.types.find_type(name, start.lookup)
        return found if isinstance(found, SourceType) else None

    def find_result_type(self, body: Base) -> SourceType | None:
        """Read a function result from its explicit interface or definition."""
        result = self.find_result_name(body)
        if result is None:
            return None
        lookup = self.scopes[result.scope].look_at_header(result.name)
        declared = self.model.modules.read_scope(lookup.innermost)
        dtype = declared.type_specs.get(result.name)
        if dtype is None:
            dtype = str(find_result_type_spec(read_header(lookup.innermost)))
        name = read_derived_type_name(dtype)
        found = self.types.find_type(name, lookup) if name else None
        return found if isinstance(found, SourceType) else None

    def find_result_name(self, body: Base) -> ScopedName | None:
        """Find the result variable of a function."""
        header = read_header(body)
        if kind_of(header) != "Function_Stmt":
            return None
        return ScopedName(id(body), get_result_name(header))

    def find_result(self, body: Base) -> _Interface | None:
        """Find the interface of a function's procedure pointer result."""
        return self.lookup_interface(self.find_result_name(body))

    def lookup_interface(self, key: ScopedName | None) -> _Interface | None:
        if key is not None and (
            key in self.interfaces or key in self.implicit_interfaces
        ):
            return _Interface(self.interfaces.get(key))
        return None

    def resolve_designator(
        self,
        lookup: VisibleNames,
        value: Base,
        node: Base,
        scopes: Scopes | None,
    ) -> _Interface | None:
        """Resolve a routine, a pointer component or a function result."""
        called = kind_of(value) in {
            "Part_Ref",
            "Structure_Constructor",
            "Function_Reference",
            "Intrinsic_Function_Reference",
        }
        if (
            called
            and get_reference_name(value) == "null"
            and (
                means_intrinsic("null", node, scopes)
                if scopes
                else lookup.find_meaning("null") is None
            )
        ):
            mold = find_sole_actual(get_argument_list(value), "mold")
            return (
                None
                if mold is None
                else self.resolve_designator(lookup, mold, node, scopes)
            )
        reference = get_designator(value) if called else value
        kind = kind_of(reference)
        if scopes and kind in {
            "Data_Pointer_Object",
            "Data_Ref",
            "Procedure_Designator",
        }:
            parts = list_reference_parts(reference)

            # A pointer assignment groups the receiver on the left.
            # On the right each part of a data reference stands alone.
            receiver = (
                parts[:-1] if kind == "Data_Ref" else list_path_parts(parts[0])
            )
            key = self.find_receiver(scopes, receiver, node)
            called = called or kind_of(parts[-1]) == "Part_Ref"
            interface = self.find_binding(key, read_base_name(parts[-1]))
        else:
            declared = self.resolve(lookup, str(reference).lower())
            interface = self.lookup_interface(declared)
            if interface and interface.body is None and declared is not None:
                external = self.implicit_interfaces.get(declared)
                if external is not None:
                    implementation = self.model.scopes.get(
                        qualify_external(external)
                    )
                    body = (
                        implementation.routine.node
                        if implementation
                        else self.external_interfaces.get(external)
                    )
                    if body is not None:
                        self.record_target_conflict(
                            body,
                            node,
                            f"{node} requires an explicit interface for {reference}",
                        )
        if called:
            if interface is not None and interface.body is not None:
                return self.find_result(interface.body)
            if scopes is None:
                return None

            # A generic can return a procedure pointer through a specific.
            result = None
            for call in list_calls(value, scopes, self.model.routines):
                candidates = self.match_implementations(scopes, node, call)
                for target, _ in candidates.matches:
                    callee = self.model.scopes.get(target.routine)
                    if callee is None:
                        continue
                    found = self.find_result(callee.routine.node)
                    if found is not None:
                        if (
                            result
                            and result.body is not None
                            and found.body is not None
                        ):
                            self.queue_match(result.body, found.body)
                        result = found
            return result
        return interface

    def read_initial_constructors(self) -> None:
        """Match pointer components in module, local and default values."""
        if not self.bindings:
            return
        for lookup in self.scopes.values():
            scope = lookup.innermost
            for statement in list_specification_statements(scope):
                if kind_of(statement) not in {
                    "Type_Declaration_Stmt",
                    "Derived_Type_Def",
                }:
                    continue
                for item in walk(statement):
                    if kind_of(item) not in {
                        "Initialization",
                        "Component_Initialization",
                    }:
                        continue
                    for node in walk(item):
                        if kind_of(node) in {
                            "Part_Ref",
                            "Structure_Constructor",
                        }:
                            self.read_constructor(
                                lookup, node, list_actual_arguments(node)
                            )

    def read_constructor(
        self,
        lookup: VisibleNames,
        node: Base,
        actuals: Sequence[Base],
        scopes: Scopes | None = None,
    ) -> None:
        if not actuals:
            return
        key = self.types.find_type(get_reference_name(node), lookup)
        if not isinstance(key, SourceType) or key not in self.constructors:
            return

        # An extension can take a whole parent, including a function
        # result of that type, or the parent's individual components.
        # Keep each possible argument list when the first type is unknown.
        first = get_actual_value(actuals[0])
        parent = (
            read_receiver_type_name(first, node, scopes) if scopes else None
        )
        if not parent and kind_of(first) in {
            "Part_Ref",
            "Structure_Constructor",
        }:
            parent = get_reference_name(first)
        supplied = self.types.find_type(parent, lookup) if parent else None
        if (
            not isinstance(supplied, SourceType)
            or supplied not in self.constructors
        ):
            supplied = None
        fields: list[str] = []
        for owner in key.list_chain():
            fields = [*self.constructors.get(owner, ()), *fields]
            ancestor = owner.parent
            if ancestor and supplied and ancestor is not supplied:
                continue
            component = owner.derived.parent
            names = [component, *fields] if ancestor and component else fields
            pairs = list(pair_arguments(names, actuals).actuals)
            if all(pair.dummy is not None for pair in pairs):
                for value, name in pairs:
                    if name and (method := self.find_binding(key, name)):
                        self.associate(lookup, method.body, value, node, scopes)
            if ancestor and ancestor is supplied:
                break

    def read_assignment(self, scopes: Scopes, node: Base) -> None:
        lookup = scopes.names.look_at(node)
        left = get_assignment_target(node)
        pointer = self.resolve_designator(lookup, left, node, scopes)
        if pointer is not None:
            self.associate(
                lookup, pointer.body, get_pointer_target(node), node, scopes
            )

    def is_implicit(self, lookup: VisibleNames, name: str) -> bool:
        """Tell whether a reference proves an implicit external interface."""
        key = self.resolve(lookup, name)
        if key is not None:
            if key in self.interfaces or key in self.unavailable_interfaces:
                return False
            if key in self.implicit_interfaces:
                return self.implicit_interfaces[key] == name

        # A type declaration alone gives a referenced external function
        # its result type.
        # An unseen USE may supply an explicit interface.
        chain = lookup.list_scopes()
        origin = self.imports.find_meaning(chain, name)
        if isinstance(origin, Declared):
            return (
                origin.name
                in self.model.modules.read_declaring(origin).declarations
            )
        origins = self.imports.find_origins(chain, name)
        return origins is not None and origins.is_empty()

    def check_implicit_call(
        self, lookup: VisibleNames, node: Base, body: Base
    ) -> None:
        """Check a call against a known definition or an interface elsewhere."""
        name = get_reference_name(node)
        if self.is_implicit(lookup, name):
            self.record_target_conflict(
                body, node, f"{node} needs an explicit interface for {name}"
            )

    def associate(
        self,
        lookup: VisibleNames,
        pointer: Base | None,
        value: Base,
        node: Base,
        scopes: Scopes | None = None,
    ) -> None:
        """A missing pointer interface here means a known implicit one."""
        target = self.resolve_designator(lookup, value, node, scopes)
        if (
            target is None
            and pointer is not None
            and kind_of(value) == "Name"
            and self.resolve(lookup, str(value).lower()) in self.entries
        ):
            self.record_target_conflict(
                pointer,
                node,
                f"{node} names an ENTRY statement, which FTC does not accept",
            )
            return

        if target is None:
            # CALL can establish an external target without EXTERNAL.
            if kind_of(value) != "Name" or not self.is_implicit(
                lookup, str(value).lower()
            ):
                return
            target = _Interface(None)

        if target.body is None:
            if pointer is not None:
                self.record_target_conflict(
                    pointer,
                    node,
                    f"{node} would require an explicit interface for {value}",
                )
        elif pointer is None:
            self.record_target_conflict(
                target.body,
                node,
                f"{node} requires an explicit interface for the procedure pointer",
            )
        else:
            self.queue_match(pointer, target.body)

    def find_dummy(
        self, scopes: Scopes, value: Base, at: Base
    ) -> ScopedName | None:
        """Follow a section or an associate name to its dummy argument."""
        found = self.find_variable(scopes, value, at)
        if found is None or found.name not in self.dummies.get(
            id(found.node), ()
        ):
            return None
        return ScopedName(id(found.node), found.name)

    def find_variable(
        self, scopes: Scopes, value: Base, at: Base
    ) -> Declared | None:
        """
        Follow a section or an associate name to a variable that is no module's.
        """
        if kind_of(value) not in {"Name", "Part_Ref", "Data_Ref"}:
            return None
        if scopes.goes_through_pointer_component(value, at):
            return None
        reference = scopes.find_reference(read_base_name(value), at)
        if not isinstance(reference, Change):
            return None

        found = scopes.find_declaration(reference.name, reference.at)
        return (
            found
            if isinstance(found, Declared) and found.node is not None
            else None
        )

    def forward(
        self,
        scopes: Scopes,
        node: Base,
        body: Base,
        arguments: Mapping[str, Base],
    ) -> None:
        for name, value in arguments.items():
            dummy = ScopedName(id(body), name)
            interface = self.interfaces.get(dummy)
            if interface is not None:
                self.associate(
                    scopes.names.look_at(node), interface, value, node, scopes
                )
            elif actual := self.find_dummy(scopes, value, node):
                self.edges[dummy].add(actual)

    def require(self, scopes: Scopes, value: Base, node: Base) -> None:
        dummy = self.find_dummy(scopes, get_actual_value(value), node)
        if dummy:
            owner = self.scopes[dummy.scope]
            self.required[dummy] = _Binding(
                f"{owner.qualified}({dummy.name})",
                read_header(owner.innermost),
            )

    def require_address(self, scopes: Scopes, value: Base, node: Base) -> None:
        """Require TARGET for the array that generated code gives C_LOC."""
        if self.find_dummy(scopes, value, node):
            self.require(scopes, value, node)
            return

        found = self.find_variable(scopes, value, node)
        if found is not None and found.node is not None:
            variable = ScopedName(id(found.node), found.name)
            self.addressed[variable] = self.addressed.get(
                variable, True
            ) and self.is_forgotten_in_time(found.node, found.name, value)

    def is_forgotten_in_time(
        self, scope: Base, name: str, address: Base
    ) -> bool:
        """
        Tell whether the domain forgets an own array before its storage ends.

        ``resident_lifetimes`` leaves out function results, arrays without a
        type declaration or beside a separate SAVE statement, and lists of
        elements, such as ``points(1)%ip(1)%coef``.
        With TARGET, such a program could use freed storage.
        Without it, the build stops.
        """
        names = self.model.modules.read_scope(scope)
        declared = names.declarations.get(name)
        if declared is not None and declaration_keeps_value(
            declared, query="variable"
        ):
            return True

        header = find_header(scope)
        is_result = (
            header is not None
            and kind_of(header) == "Function_Stmt"
            and get_result_name(header) == name
        )
        _, *components = list_path_parts(address)
        return (
            names.find_one_call_local(name) is not None
            and not is_result
            and all(kind_of(part) == "Name" for part in components)
        )

    def forward_interface(
        self,
        scopes: Scopes,
        node: Base,
        call: Call,
        body: Base,
        passed: str | None = None,
        *,
        overloaded: bool = False,
        indirect: bool = True,
    ) -> bool:
        """Forward a call if the visible interface can accept it."""
        signature = self.read_signature(body)
        callee = Callee(signature.name, passed)
        arguments = match_arguments(call, signature.dummies, callee)
        if arguments is None or (
            overloaded
            and match_arguments_by_type(
                arguments,
                node,
                read_routine_types(self.scopes[id(signature.scope)]),
                make_value_types(scopes, self.model.routines),
                self.model.routines.types,
            )
            is False
        ):
            return False
        self.forward(scopes, node, signature.scope, arguments)

        # An unseen callback can retain an explicitly targeted argument.
        if indirect or kind_of(signature.scope) in {
            "Function_Body",
            "Subroutine_Body",
        }:
            declared = self.model.modules.read_scope(signature.scope)
            for name in declared.targets & declared.arrays & arguments.keys():
                self.require(scopes, arguments[name], node)
        return True

    def forward_binding(
        self, scopes: Scopes, node: Base, call: Call, method: str
    ) -> bool:
        """Follow declared specifics, including those without an override."""
        if call.receiver is None:
            return False
        key = self.find_receiver(scopes, list_path_parts(call.receiver), node)
        if key is None:
            return False
        names = key.list_specific_names(method) or [method]
        known = True
        for name in names:
            binding = self.find_binding(key, name)
            if binding is None or binding.body is None:
                known = False
                continue
            self.forward_interface(
                scopes,
                node,
                call,
                binding.body,
                binding.passed,
                overloaded=len(names) > 1,
                indirect=binding.pointer,
            )
        return known

    def match_implementations(
        self, scopes: Scopes, node: Base, call: Call
    ) -> _Candidates:
        """Filter generic calls by argument names, positions and types."""
        matches = list(match_calls(call, self.model.routines))
        overloaded = (
            len(matches) + len(call.callees.outside) + len(call.callees.missing)
            > 1
        )
        if overloaded:
            taken = [
                takes_arguments(
                    match.callee.routine,
                    match.arguments,
                    node,
                    scopes,
                    self.model.routines,
                )
                for match in matches
            ]

            # One specific routine of a generic interface can accept the
            # argument types.
            # Keep the remaining candidates if an exact match is unknown.
            matches = [
                match
                for match, takes in zip(matches, taken, strict=True)
                if (takes if True in taken else takes is not False)
            ]
        return _Candidates(matches, overloaded)

    def read_call(self, scopes: Scopes, node: Base, call: Call) -> None:
        if not call.actuals:
            return

        method = call.binding
        if method:
            if self.forward_binding(scopes, node, call, method):
                return
        elif not call.callees.routines and kind_of(node) in {
            "Part_Ref",
            "Structure_Constructor",
        }:
            self.read_constructor(
                scopes.names.look_at(node), node, call.actuals, scopes
            )

        if method in {"bind_field", "observe_field", "host_objects"}:
            # The domain receives the address of the first element.
            # Taking a pointer component's address elsewhere tells us
            # nothing about registration of the containing array.
            for actual in call.actuals:
                address = get_actual_value(actual)
                if (
                    kind_of(address)
                    in {
                        "Part_Ref",
                        "Function_Reference",
                        "Intrinsic_Function_Reference",
                    }
                    and get_reference_name(address) == "c_loc"
                ):
                    value = find_sole_actual(get_argument_list(address), "x")
                    if value is not None:
                        self.require_address(scopes, value, node)
        elif _requires_array_address(call, node, scopes):
            values = next(
                (
                    arg
                    for arg in call.actuals
                    if (get_keyword(arg) or "").lower() == "values"
                ),
                call.actuals[0],
            )
            self.require(scopes, values, node)
            return

        # A missing interface can rename even a keyword that happens to
        # match a dummy in the implementation.
        if any(
            callee.unknown_interface for callee in call.callees.routines
        ) and any(get_keyword(actual) for actual in call.actuals):
            for actual in call.actuals:
                self.require(scopes, actual, node)

        matches, overloaded = self.match_implementations(scopes, node, call)
        for target, arguments in matches:
            callee = self.model.scopes.get(target.routine)
            if callee:
                if target.unknown_interface and method is None:
                    self.check_implicit_call(
                        scopes.names.look_at(node), node, callee.routine.node
                    )
                self.forward(scopes, node, callee.routine.node, arguments)

        # A generic name can still select a visible callback interface
        # when its specific implementation is outside the sources.
        matched_missing_body = False
        for candidate in (*call.callees.missing, *call.callees.outside):
            if candidate.interface is None:
                continue
            accepted = self.forward_interface(
                scopes,
                node,
                call,
                candidate.interface,
                candidate.passed,
                overloaded=overloaded,
            )
            if accepted and isinstance(candidate, MissingBody):
                matched_missing_body = True

        # A generated call to resident%held only checks an address.
        # An imported routine with no visible interface may forward it.
        held = False
        if method == "held" and call.receiver is not None:
            receiver = read_base_name(call.receiver)
            origins = scopes.names.look_at(node).find_origins(receiver)
            held = (
                origins is not None
                and "fort_resident_application" in origins.outside
            )
        opaque = not held and any(
            code.interface is None
            and not code.described
            and not code.defines_operation
            for code in call.callees.outside
        )
        if (
            opaque
            or matched_missing_body
            or call.callees.unresolved
            or call.callees.dummies
        ):
            if (
                not matched_missing_body
                and not call.implicit_binding
                and method is None
                and kind_of(node) != "Data_Ref"
            ):
                name = get_reference_name(node)
                lookup = scopes.names.look_at(node)
                interface = self.find_explicit_body(lookup, name)
                if interface is not None:
                    self.forward_interface(scopes, node, call, interface)
                    return
                external = self.external_interfaces.get(name)
                if external is not None:
                    self.check_implicit_call(lookup, node, external)

            # An opaque call may forward any of its actual arguments.
            for value in call.actuals:
                self.require(scopes, value, node)

    def read_operation(self, scopes: Scopes, node: Base, call: Call) -> None:
        self.read_call(scopes, node, call._replace(actuals=list_operands(node)))

    def read_body(self, scopes: Scopes) -> None:
        for part in list_entry_specifications(scopes.routine.node):
            self.read_calls(scopes, part)
        for execution in list_parts(scopes.routine.node, "Execution_Part"):
            self.read_execution(scopes, execution)

    def read_execution(self, scopes: Scopes, execution: Base) -> None:
        for node in walk(execution):
            if kind_of(node) == "Pointer_Assignment_Stmt":
                self.read_assignment(scopes, node)
            if self.model.routines.operators and kind_of(node).endswith(
                "_Stmt"
            ):
                for call in list_hidden_calls(
                    node,
                    [node],
                    scopes,
                    self.model.routines,
                    operations_only=True,
                ):
                    if call.operation is not None:
                        self.read_operation(scopes, call.operation, call)

        self.read_calls(scopes, execution)

    def read_calls(self, scopes: Scopes, part: Base) -> None:
        """Follow actual arguments in declarations and executable statements."""
        for node in list_explicit_calls(part, scopes):
            for call in list_calls(node, scopes, self.model.routines):
                if kind_of(node) in DEFINED_OPERATIONS:
                    self.read_operation(scopes, node, call)
                else:
                    self.read_call(scopes, node, call)

    def include_alternative(
        self,
        other: "_Targets",
        sources: Sequence[TargetSource],
        ordinary: Sequence[TargetSource],
    ) -> None:
        """Keep both sets of edges when OpenMP changes name resolution."""
        self.required.update(other.required)
        for variable, forgotten in other.addressed.items():
            self.addressed[variable] = forgotten
        self.conflicts.update(other.conflicts)
        for key, edges in other.edges.items():
            self.edges[key].update(edges)

        # Replacing the sentinel with blanks preserves header line spans.
        for active, plain in zip(sources, ordinary, strict=True):
            if active.tree is plain.tree:
                continue
            original = other.index_headers(plain.tree)
            for span, scope in self.index_headers(active.tree).items():
                before = original.get(span)
                if before is None:
                    continue
                self.record_pointer_conflicts(
                    self.scopes[scope].innermost,
                    other.scopes[before].innermost,
                )
                for name in self.dummies[scope] & other.dummies[before]:
                    self.connect_dummies(
                        ScopedName(scope, name), ScopedName(before, name)
                    )

    def record_pointer_conflicts(self, body: Base, normal: Base) -> None:
        """A TARGET required in ordinary code must also be legal with OpenMP."""
        pointers = self.model.modules.read_scope(body).pointers
        if not pointers:
            return
        incompatible = pointers & collect_dummy_targets(normal)
        for statement in list_specification_statements(body):
            kind = kind_of(statement)
            if kind == "Pointer_Stmt":
                names = list(get_array_specs(statement))
            elif kind == "Type_Declaration_Stmt" and "pointer" in {
                attr.lower() for attr in list_attributes(statement)
            }:
                names = list_declared_names(statement)
            else:
                continue
            for name in incompatible.intersection(names):
                self.conflicts[ScopedName(id(body), name)] = _Conflict(
                    f"OpenMP declares {name} as a POINTER", statement
                )

    def index_headers(self, tree: Base) -> dict[tuple[int, int], int]:
        """Index scopes with dummy arguments by their header lines."""
        return {
            read_scope_span(body): id(body)
            for body in walk(tree)
            if self.dummies.get(id(body))
        }

    def collect(self, locate: Callable[[Base], str]) -> dict[int, set[str]]:
        pending = deque(self.required)
        required: dict[int, set[str]] = defaultdict(set)
        for variable, forgotten in self.addressed.items():
            if forgotten:
                required[variable.scope].add(variable.name)
        while pending:
            dummy = pending.popleft()
            if conflict := self.conflicts.get(dummy):
                binding = self.required[dummy]
                raise ValueError(
                    f"Binding {binding.description} at {locate(binding.header)} requires TARGET, "
                    f"but {conflict.reason} at {locate(conflict.statement)}"
                )
            required[dummy.scope].add(dummy.name)
            for other in self.edges.get(dummy, ()):
                if other not in self.required:
                    self.required[other] = self.required[dummy]
                    pending.append(other)
        return required


def _read_targets(
    sources: Sequence[TargetSource], outside_code: Sequence[str]
) -> _Targets:
    trees = [source.tree for source in sources]
    model = read_call_model(
        [source.text for source in sources], trees, outside_code
    )
    targets = _Targets(model)
    for lookup in model.lookups:
        targets.index_scope(lookup)

    targets.index_routines()
    targets.read_declarations()
    targets.match_overrides()
    targets.read_initial_constructors()
    for scopes in model.scopes.values():
        targets.read_body(scopes)

    # Interface bodies can evaluate specification expressions as well.
    for lookup in targets.scopes.values():
        body, *hosts = lookup.list_scopes()
        if kind_of(body) in {"Subroutine_Body", "Function_Body"}:
            interface = Routine(lookup.qualified, body, tuple(hosts))
            targets.read_body(
                Scopes(interface, Names(interface, model.modules))
            )

    targets.connect_interfaces()
    return targets


def find_required_targets(
    sources: Sequence[TargetSource],
    outside_code: Sequence[str],
) -> dict[int, set[str]]:
    """
    Find arrays that need TARGET by scope identity in the expanded sources.

    They are dummy arguments, and own arrays whose address generated code takes.

    Keep the trees alive through writing. Equal nodes in different scopes
    can describe different dummy arguments.
    """
    targets = _read_targets(sources, outside_code)
    original = [source.ordinary or source for source in sources]
    if any(source.ordinary for source in sources):
        other = _read_targets(original, outside_code)
        targets.include_alternative(other, sources, original)

    by_tree = {id(source.tree): source for source in (*sources, *original)}

    def locate(statement: Base) -> str:
        root = next(
            node
            for node in walk_ancestors(statement)
            if kind_of(node) == "Program"
        )
        source = by_tree[id(root)]
        line, _ = get_item_span(find_statement_of(statement))
        return source.name_line(line)

    return targets.collect(locate)
