"""
What statements do with arrays: which they name, read, change, release and hand
to routines.

The export asks this of nests, to bind what an entry needs, and of host
statements, to say which arrays the host must hold current values of.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Literal, NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Assignment_Stmt,
    Data_Ref,
    Name,
    Read_Stmt,
    Type_Declaration_Stmt,
    Write_Stmt,
)
from fparser.two.Fortran2008.intrinsics_f08 import Intrinsic_Name
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_actuals
from compiler.frontend.call_bindings import (
    OriginalActualType,
    find_operand_type,
    has_separate_shape,
    matches_assignment,
)
from compiler.frontend.changed_references import (
    ChangeKind,
    list_changed_references,
)
from compiler.frontend.component_bindings import (
    ComponentAccess,
    Member,
    bind_component,
    find_component_access,
    find_component_declaration,
    find_declaring_type,
    find_member,
    find_source_scope,
    holds_unlisted_array,
    list_array_components,
    list_type_hierarchy,
    may_call_component_assignment,
)
from compiler.frontend.control_flow import JumpKind, read_jump_kind
from compiler.frontend.resolver import Declared, Origins, Unknown
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.source_scopes import ComponentSchema
from compiler.frontend.syntax import (
    collect_other_names,
    find_declared_length,
    find_parent_begun_by,
    find_parent_of_kind,
    find_parent_past,
    find_part,
    get_assignment_target,
    get_assignment_value,
    get_namelist_group,
    get_result_name,
    get_specifier,
    kind_of,
    list_actual_arguments,
    list_associations,
    list_children,
    list_names_given_values,
    list_operands,
    list_prefix_specs,
    list_reference_parts,
    require_header,
    unwrap_parentheses,
    unwrap_substring,
    walk_nodes,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import find_known_access
from compiler.scopes.resident_addresses import (
    AddressedObject,
    get_address_proof,
)
from compiler.scopes.resident_calls import (
    bind_actuals,
    calls_pure_scalar_function,
    find_expression_call,
    find_routine,
    list_call_sites,
    list_scope_nodes,
    may_change_actual,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_parts import is_one_index, is_whole_part
from compiler.scopes.resident_records import (
    ArrayItem,
    CharacterUse,
    StatementForm,
    TableField,
)
from compiler.source_analysis.associate_names import (
    StandIn,
    find_leading_name,
    find_stand_in,
    means_same_ahead,
)
from compiler.source_analysis.callees import (
    INTRINSIC,
    INTRINSIC_ROUTINES,
    Callee,
    OperandRanks,
    means_intrinsic,
)
from compiler.source_analysis.names import (
    Variable,
    is_interoperable_pointer,
    list_entry_specifications,
)
from compiler.source_analysis.routines import (
    list_type_declarations,
    read_entity_name,
)
from compiler.source_analysis.syntax_queries import (
    ABSENT,
    CONSTRUCT_HEADERS,
    DERIVED_TYPE,
    DO_STATEMENT,
    EXISTS,
    GENERATED,
    HOST_IMPORTS,
    OPAQUE,
    REENTRANT,
    SPECIFICATION_EXPRESSIONS,
    SUBSCRIPTS,
    UNRESOLVED,
    collect_allocation_shapes,
    collect_assigned_names,
    collect_inquired_arguments,
    collect_pointer_objects,
    find_allocation_test,
    is_dummy_resource,
    list_subscripts_of,
    read_resource_owner,
    write_text_of,
)

# With a plain USE, fparser can read an imported array element such as
# all(1) as an intrinsic function reference.
# Resolve either name in scope.
_REFERENCE_NAMES = (Name, Intrinsic_Name)

# The types of a field of elements that statements reach through the lists of a
# table.
_LIST_FIELD = re.compile(r"(real|integer|logical|double)")

# The types of a numeric component.
_NUMERIC_COMPONENT = re.compile(r"(real|integer|logical|double|complex)")


def _takes_sections(dummy: Binding) -> bool:
    """
    Tell whether a dummy argument takes an array section where it stands.

    It does when it is of assumed shape, such as ``real :: a(:, :)``, and need
    not be contiguous: it is not declared CONTIGUOUS, POINTER or ALLOCATABLE.
    """
    return (
        bool(dummy.rank)
        and not dummy.attributes & {"contiguous", "pointer", "allocatable"}
        and all(
            kind_of(axis) == "Assumed_Shape_Spec" for axis in dummy.shape_nodes
        )
    )


def _is_section_in_place(
    analysis: SourceEffects, scope: Scope, reference: Base
) -> bool:
    """
    Tell whether a reference is a section that stands in memory as it is.

    Its subscripts are triplets and single indices only, as in ``a(2:n, k)``. A
    vector subscript, as in ``a(cells, k)``, makes a copy.
    """
    subscripts = list_subscripts_of(reference)
    return any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts
    ) and all(
        kind_of(item) == "Subscript_Triplet"
        or is_one_index(analysis, scope, item)
        for item in subscripts
    )


def build_statement_form(
    facts: ExportFacts,
    routine: Routine,
    nodes: Sequence[Base],
    *,
    conditional_access: bool,
) -> StatementForm:
    """
    Build the record of the shape of host statements.

    Generated host access around the statements has to know it. ``kind`` is the
    kind of a single statement, ``group`` for the statements that open the parts
    of one construct, and ``statements`` for several whole statements. A
    one-line IF comes with its ``condition``, the names in it and its
    ``action``, so that the access can go inside the condition. ``leaves`` says
    that they are a single RETURN, EXIT or CYCLE. With conditional access
    disabled the whole IF must follow the access.

    For ``if (n > 0) return``:

        {
            "kind": "If_Stmt",
            "leaves": False,
            "condition": "n > 0",
            "action": "RETURN",
            "condition_names": ["n"],
        }
    """
    several = (
        "group"
        if any(kind_of(node) in CONSTRUCT_HEADERS for node in nodes)
        else "statements"
    )
    jump = read_jump_kind(nodes[0]) if len(nodes) == 1 else None
    form: StatementForm = {
        "kind": kind_of(nodes[0]) if len(nodes) == 1 else several,
        "leaves": jump not in {None, JumpKind.STOP},
    }
    if conditional_access and form["kind"] == "If_Stmt":
        condition, action = nodes[0].items[0], nodes[0].items[1]

        # USE and ASSOCIATE can give one array several names.
        # Include the selector and action spellings of a condition's alias.
        names: set[str] = set()
        for name in walk_nodes(condition, _REFERENCE_NAMES):
            names.add(str(name).lower())
            stand_in = find_stand_in(facts.analysis, routine, name)
            if stand_in is not None:
                names.add(str(find_leading_name(stand_in.reference)).lower())

        scope = find_source_scope(facts.analysis, condition, routine.scope)
        roots = {
            binding.root
            for name in names
            if (binding := facts.analysis._find_binding(scope, name))
            is not None
        }
        if roots:
            for name in walk_nodes(action, _REFERENCE_NAMES):
                binding = facts.analysis._find_binding(scope, name)
                if binding is not None and binding.root in roots:
                    names.add(str(name).lower())
        form.update(
            condition=write_text_of(condition),
            action=write_text_of(action),
            condition_names=sorted(names),
        )

        argument = find_allocation_test(condition)
        if argument is not None and means_intrinsic(
            "allocated",
            condition,
            facts.get_routine_scopes(routine),
        ):
            if kind_of(argument) == "Data_Ref":
                access = find_known_access(facts.analysis, scope, argument)
                tested = access.binding if access is not None else None
            else:
                tested = facts.analysis._find_binding(scope, argument)
            if tested is not None:
                form["allocation_test"] = tested.root
    return form


def collect_structure_fields(
    analysis: SourceEffects, scope: Scope, node: Base | Sequence[Base]
) -> dict[str, ComponentAccess]:
    """
    Collect the element fields that ``node`` reads or writes, by resource.

    An element field is a component of the elements of an array of derived type,
    such as ``flux`` in ``points(k)%flux``.
    """
    fields: dict[str, ComponentAccess] = {}
    for reference in walk_nodes(node, Data_Ref):
        access = find_known_access(analysis, scope, reference)
        if access is not None and "element_field" in access.binding.attributes:
            fields[access.binding.root] = access
    return fields


class ListChosenInside(CompilationError):
    """
    The statements choose the list they use themselves: a loop of theirs goes
    from list to list.
    """


def check_lists_as_bound(
    fields: Mapping[str, ComponentAccess],
    nodes: Sequence[Base],
    written: Collection[str],
) -> None:
    """
    Check that one binding covers each list of a table's element the nests use.

    ``fields`` are the element fields that the nests ``nodes`` use
    (``collect_structure_fields``), and ``written`` the resources they write.
    ``table(i, j)%list`` is bound as the array it is when the entry is called.
    The nests must leave ``i`` and ``j`` as they are, or they would go on to
    another list: ``ListChosenInside`` is raised where they do not. And the list
    may be an array that is also known by a name of its own, or the list of
    another element: a field that the nests write could be one they also use
    under another of these names, so where they use a field through a list and
    the same field of the same type in another way, they write neither. A
    ``CompilationError`` is raised where they write one.
    """
    lists = {
        resource: access
        for resource, access in fields.items()
        if "list" in access.root_binding.attributes
    }
    if not lists:
        return

    # What the nests may change: the variables of their loops, the names they
    # assign, and every name in a CALL statement.
    changed = collect_assigned_names(
        nodes,
        loops=DO_STATEMENT,
        passed=lambda call: (str(name).lower() for name in walk(call, Name)),
    )

    for _resource, access in sorted(lists.items()):
        subscripts = {
            str(name).lower()
            for name in walk(access.selector.items[0].items[1], Name)
        }
        if subscripts & changed:
            raise ListChosenInside(
                "the statements change which list they use: "
                + access.root_binding.name
            )

    # The fields that may be one field: those of one type and one path.
    same: dict[tuple[str, tuple[str, ...]], set[str]] = {}
    for resource, access in fields.items():
        same.setdefault(
            (str(access.root_binding.dtype).replace(" ", ""), access.path),
            set(),
        ).add(resource)

    for group in same.values():
        if len(group) > 1 and group & set(lists) and group & set(written):
            raise CompilationError(
                "a field that the statements write may be one they use through a list: "
                + ", ".join(
                    sorted(fields[resource].binding.name for resource in group)
                )
            )


class ArrayUses(NamedTuple):
    """What statements do with arrays (see ``collect_array_uses``)."""

    # The arrays the statements name, by resource, each under the name the
    # source gives it there.
    arrays: dict[str, Binding]

    # The routines they call; ``OPAQUE`` and ``UNRESOLVED`` stand among them for
    # what is not known.
    calls: set[str]

    # The arrays that are used outside a call: other than as a whole array
    # handed to a routine.
    elsewhere: set[str]

    # What the statements may change or release, even conditionally.
    # Callers need both facts regardless of the local Host access.
    written: set[str]
    released: set[str]

    # The references that the statements store into, and the actual arguments
    # that a routine may change, by identity: ``points(k)%ip(2)%c`` of
    # ``read (10, *) points(k)%ip(2)%c``.
    changed: set[int]

    # The arrays handed to a routine as a section that a dummy of assumed shape
    # takes where it stands: only a routine with entries sees to such a part (a
    # followed one asks for its dummy, which is no array it keeps).
    sections: set[str]

    # The arrays that the statements name by an associate name of the whole
    # array, by resource: the name of the array the associate name stands for,
    # as its selector writes it.
    # Whether the array exists is asked of that name (``ArrayItem.object``):
    # an associate name is no ALLOCATABLE or POINTER array.
    objects: dict[str, str]

    # The pointers that supply scalar values, that statements write through,
    # or that READ or a namelist names (see ``may_point_at_kept``): ``p``
    # for ``p(1) = 0`` and for ``read (10, *) x(p(2))``.
    through: set[str]

    # The pointers that can be asked where they point, by resource (see
    # ``is_askable_pointer``).
    pointers: set[str]

    # Nonlocal arrays read by declarations before a called body runs.
    declarations: dict[str, Binding]

    # A scalar or a view of another type may overlap a kept array.
    uses_shared_storage: bool = False

    # An allocation that Host access cannot name, such as a component
    # of an element of an array of objects.
    indirect_allocation: bool = False

    # Element fields of arrays copied with a whole object.
    copied_fields: frozenset[str] = frozenset()

    # The arrays of objects that proven calls hand over by address (see
    # ``resident_addresses``).
    addressed: frozenset[str] = frozenset()

    # Actual arguments read in declarations and the calls that read them.
    declaration_arguments: frozenset[str] = frozenset()
    declaration_sites: frozenset[int] = frozenset()

    # Expressions evaluated before replacement and objects that can
    # survive failure of a multi-object DEALLOCATE with STAT.
    before_release: tuple[Base, ...] = ()


class _ArrayUses:
    """
    The uses of arrays in statements of one routine, gathered statement by
    statement.
    """

    def __init__(
        self,
        facts: ExportFacts,
        routine: Routine,
        *,
        checking_reads: bool = False,
        asking: Collection[str] = (),
    ) -> None:
        self.asking = asking
        self.checking_reads = checking_reads
        self.before_release: list[Base] = []
        self.declarations: dict[str, Binding] = {}
        self.declaration_arguments: set[str] = set()
        self.declaration_sites: set[int] = set()
        self.facts, self.analysis, self.routine = facts, facts.analysis, routine
        self.arrays: dict[str, Binding] = {}
        self.calls: set[str] = set()
        self.elsewhere: set[str] = set()
        self.written: set[str] = set()
        self.released: set[str] = set()
        self.changed: set[int] = set()
        self.uses_shared_storage = False
        self.indirect_allocation = False
        self.copied_fields: set[str] = set()

        # The names that are whole arrays handed to a routine, by identity.
        self.passed: set[int] = set()

        # A whole List passed in place to a Routine with Host access.
        self.handed_lists: set[int] = set()

        # A scalar overload can require the same argument in the caller.
        self.scalar_arguments: set[int] = set()

        # Of those, the names of arrays handed as sections (see
        # ``note_arguments``).
        self.sectioned: set[int] = set()

        # The resources of the arrays handed as sections.
        self.sections: set[str] = set()

        # See ``ArrayUses``.
        self.objects: dict[str, str] = {}
        self.through: set[str] = set()
        self.addressed: set[str] = set()

        # Associate names for the original targets of scalar pointers.
        self.captured_owners: dict[str, str] = {}

        # The names of the statement at hand that are components or keywords: a
        # component or a keyword may be written like an array of the scope; it
        # is not that array.
        self.others: set[int] = set()

        # The names that are no use of the array they name, by identity.
        self.moved: set[int] = set()

        # Array components by whole object reference in this scan.
        self.held_arrays: dict[int, list[Binding]] = {}

        # Targets of defined assignments handled as calls.
        self.defined_assignment_targets: set[int] = set()

    def find_binding(self, name: Base) -> Binding | None:
        """
        Find what a name of the routine stands for.

        An associate name stands for what its selector names, under the name
        the selector gives it (see ``associate_names.find_stand_in``): the array
        of an element or a section, an array component, or an element field.
        It does so also where a variable of the routine has its name. None for
        a name that the routine does not know.
        """
        stand_in = (
            find_stand_in(self.analysis, self.routine, name)
            if kind_of(name) == "Name"
            else None
        )
        if stand_in is None:
            scope = find_source_scope(self.analysis, name, self.routine.scope)
            return self.analysis._find_binding(scope, name)

        reference = stand_in.reference
        if kind_of(reference) == "Data_Ref":
            access = self.find_access(reference)
            return access.binding if access is not None else None

        scope = find_source_scope(self.analysis, reference, self.routine.scope)
        binding = self.analysis._find_binding(scope, reference)
        return (
            rename_binding_as_written(binding, reference)
            if binding is not None
            else None
        )

    def _note_selector(self, stand_in: StandIn) -> bool:
        """Include copied fields and flag any lost owner for publication."""
        if kind_of(stand_in.reference) != "Data_Ref":
            return False
        use = find_host_component(
            self.analysis, stand_in.scope, stand_in.reference
        )
        # A captured List field can lack the Table reference that
        # normally provides its Host access.
        if use.elements is not None:
            self._note_list_copy(stand_in.scope, use.elements)
        elif (
            use.access is not None
            and "list" in use.access.root_binding.attributes
        ):
            self._note_list_copy(stand_in.scope, use.access.root_binding)

        # A Stand-in represents the whole array even for g(k).
        # Each g(k)%s can have its own allocation and k may have
        # changed since ASSOCIATE.
        return use.unsafe or (
            not stand_in.whole
            and use.access is not None
            and "dynamic_owner" in use.access.binding.attributes
            and bool(_list_owner_indices(stand_in.reference))
        )

    def note_associate_names(self, node: Base) -> None:
        """Keep captured targets and publish for hidden or lost owners."""
        for reference in walk_nodes(node, (Name, Data_Ref)):
            if id(reference) in self.others:
                continue

            stand_in = find_stand_in(self.analysis, self.routine, reference)
            if stand_in is None:
                continue
            if stand_in.hidden or self._note_selector(stand_in):
                self.calls.add(OPAQUE)
                continue
            if kind_of(reference) != "Name":
                continue

            # ASSOCIATE captures the target, even if a call later
            # redirects the pointer or a statement nullifies it.
            # Only a whole scalar owner can replace the original pointer
            # in every component and allocation check below.
            if self.is_through_pointer_component(stand_in.reference):
                self.calls.add(OPAQUE)
                continue

            owner = self.analysis._find_binding(
                stand_in.scope, find_leading_name(stand_in.reference)
            )
            if (
                owner is None
                or not DERIVED_TYPE.fullmatch(owner.dtype)
                or not _has_storage_attribute(self.facts, owner, "pointer")
            ):
                continue
            alias = str(reference).lower()
            if (
                not stand_in.names_whole_variable
                or owner.rank
                or "pointer" not in owner.attributes
                or kind_of(node).endswith("_Construct")
                or alias in HOST_IMPORTS
                or alias.startswith(GENERATED)
            ):
                self.calls.add(OPAQUE)
            else:
                self.captured_owners[owner.root] = alias

    def _name_captured_owners(self) -> dict[str, Binding]:
        """Name pointer targets by their associate names for Host access."""
        if not self.captured_owners:
            return self.arrays

        arrays = self.arrays.copy()
        for root, array in arrays.items():
            owner = getattr(array, "component_object", array)
            alias = self.captured_owners.get(owner.root)
            if alias is None:
                continue
            captured = replace(
                owner, name=alias, attributes=owner.attributes - ABSENT
            )
            if array is owner:
                arrays[root] = captured
            else:
                name = alias + array.name[len(owner.name) :]
                arrays[root] = replace(array, name=name)
                arrays[root].component_object = captured
        return arrays

    def find_access(self, reference: Base) -> ComponentAccess | None:
        """
        Find what a component reference accesses.

        One that begins with an associate name accesses what its stand-in does
        (see ``associate_names.find_stand_in``). An element field named whole,
        as in
        ``points%left``, counts, under the name its array has where it is
        named. None for any other reference.
        """
        if kind_of(reference) != "Data_Ref":
            return None

        stand_in = find_stand_in(self.analysis, self.routine, reference)
        if stand_in is not None:
            reference = stand_in.reference

        access = _find_component_use(
            self.analysis, self.routine, reference
        ).access
        if access is None or "element_field" not in access.binding.attributes:
            return access

        return replace(
            access,
            binding=rename_field_as_written(
                access.binding, find_leading_name(reference)
            ),
        )

    def list_held_arrays(self, name: Base) -> list[Binding]:
        """
        List the arrays of the object of derived type that ``name`` names whole.

        ``call average%add(current, weight)`` hands every array of ``current``
        on, and ``current = other`` sets them all. A name that only says whose
        component is meant, as in ``current%energy(k)``, names that component:
        the list is empty for it. It is empty too for the object that a
        type-bound routine is called through, ``average`` above (see
        ``note_handed_object``).
        """
        part = find_parent_begun_by(name, "Part_Ref")
        if (
            id(name) in self.others
            or find_parent_begun_by(part or name, "Data_Ref") is not None
            or find_parent_of_kind(part or name, "Procedure_Designator")
            is not None
        ):
            return []
        arrays = self.held_arrays.get(id(name))
        if arrays is None:
            arrays = self._list_object_arrays(name)
            if arrays:
                self.held_arrays[id(name)] = arrays
        return arrays

    def find_object(self, name: Base) -> Binding | None:
        """Find the object that a name, a component or an element denotes."""
        if kind_of(name) == "Data_Ref":
            access = self.find_access(name)
            return access.binding if access is not None else None
        if kind_of(name) == "Name":
            return self.find_binding(name)
        if kind_of(name) == "Part_Ref":
            return self.find_binding(find_leading_name(name))
        return None

    def _list_object_arrays(
        self, name: Base, *, outside: bool = False
    ) -> list[Binding]:
        """
        Resolve a whole object, including a type-bound call receiver.

        Outside code may access targets behind pointers as well. If it can
        follow a pointer that Host access cannot name, publish before the call.
        """
        scope = find_source_scope(self.analysis, name, self.routine.scope)
        binding = self.find_object(name)
        if (
            binding is None
            or (dtype := DERIVED_TYPE.fullmatch(binding.dtype.lower())) is None
        ):
            return []
        # The call model includes the runtime interface.
        # Its access descriptor holds only scalars and C pointers.
        # Publishing before device access would invalidate its handles.
        resolver = self.facts.get_call_model().modules.resolver
        origins = resolver.find_origins(
            list_scope_nodes(binding.declaring_scope or scope),
            dtype[1],
            type_name=True,
        )
        if is_interoperable_pointer(origins) or (
            "fort_scoped_memory" not in self.analysis.modules
            and origins
            == Origins((Declared("fort_scoped_memory", "fort_scope_access"),))
        ):
            return []
        if (
            kind_of(name) == "Name"
            and find_stand_in(self.analysis, self.routine, name) is None
        ):
            binding = rename_binding_as_written(binding, name)
        # A scalar pointer or allocatable owner can be checked before
        # asking about its components, just as when naming p%s directly.
        dynamic = bool(binding.attributes & ABSENT)
        owner = (
            replace(binding, attributes=binding.attributes - ABSENT)
            if dynamic
            else binding
        )
        arrays = list_array_components(
            self.analysis, scope, owner, scope, host_pointers=outside
        )
        if dynamic:
            for array in arrays:
                array.attributes |= {"dynamic_owner"}
                array.component_object = binding
        listed = {array.root for array in arrays}
        if outside and holds_unlisted_array(
            self.analysis, scope, binding, listed, check="pointers"
        ):
            self.calls.add(OPAQUE)
        elif id(name) not in get_address_proof(self.facts).objects and (
            holds_unlisted_array(
                self.analysis, scope, binding, listed, check="copies"
            )
        ):
            self.indirect_allocation = True
            self._note_copied_fields(binding.declaring_scope or scope, dtype[1])
        return arrays

    def _note_list_copy(self, scope: Scope, elements: Binding) -> None:
        """A List, section or element copy reaches every Element field."""
        typename = DERIVED_TYPE.fullmatch(elements.dtype)
        if typename is None:
            self.calls.add(OPAQUE)
            return
        self._note_copied_fields(
            elements.declaring_scope or scope, typename[1], elements=True
        )

    def _note_copied_fields(
        self, scope: Scope, typename: str, *, elements: bool = False
    ) -> None:
        """
        Include Element fields copied with an object.

        If an Entry keeps points%v through a Dummy argument, copying the
        Table holding those points must also read that field.
        """
        resolve = self.analysis.derived_types.resolve
        pending = [(resolve(scope, typename), elements)]
        seen: set[int] = set()
        while pending:
            schema, array = pending.pop()
            if schema is None or schema.reason:
                self.calls.add(OPAQUE)
                continue
            if array:
                self.copied_fields.update(
                    write_field_origin(schema, name)
                    for parent in list_type_hierarchy(schema, resolve)
                    for name in parent.members
                )
            if id(schema.node) in seen:
                continue
            seen.add(id(schema.node))
            for current in list_type_hierarchy(schema, resolve):
                for member in current.members.values():
                    match = DERIVED_TYPE.fullmatch(str(member.dtype).lower())
                    if not match or "pointer" in member.flags:
                        continue
                    nested = resolve(current.scope, match[1])
                    pending.append((nested, bool(member.axes)))

    def collect_named_arrays(self, node: Base) -> set[str]:
        """
        Collect the resources of the arrays that the names in ``node`` name or
        hold, and of the pointers it names.
        """
        found = (
            self.find_binding(name)
            for name in walk_nodes(node, _REFERENCE_NAMES)
            if id(name) not in self.others
        )
        return {
            binding.root
            for binding in found
            if binding is not None and _is_array_or_pointer(binding)
        } | {
            binding.root
            for name in walk_nodes(node, (Name, Data_Ref))
            for binding in self.list_held_arrays(name)
        }

    def find_component_array(self, reference: Base) -> set[str]:
        """
        Find the component array that a reference such as ``flow%u(i)`` names.

        An element field named whole, as in ``points%left``, counts as one.
        Returns its resource, as a set of at most one.
        """
        access = self.find_access(reference)
        return (
            {access.binding.root}
            if access is not None and access.binding.rank
            else set()
        )

    def note_arguments(
        self,
        site: CallSite,
        target: Callee | None = None,
    ) -> None:
        """
        Note the arrays a call may change and those handed over in place.

        Those are whole arrays, parts that stand in memory as arrays, and
        sections that a dummy of assumed shape takes where they stand: with no
        copy made at the call, the callee sees to them as it sees to an array
        (an entry binds them, or the domain gives them back first). An array
        component of an object (``profiles%flux``) stands in memory as an array
        does, and counts as one.
        """
        analysis = self.analysis
        callee = find_routine(analysis, target.routine) if target else None
        arguments = site.list_written_arguments()
        for actual in bind_actuals(callee, arguments, target):
            value, dummy = actual.value, actual.dummy
            scalar = (
                dummy is not None
                and not _is_array_or_pointer(dummy)
                and not DERIVED_TYPE.fullmatch(dummy.dtype)
            )
            # A scalar Dummy argument sees only the value of an element
            # or a pointer target.
            # Its caller must request the array.
            if scalar:
                self._note_pointers_in(value)

            # Operands of a possible defined operation or assignment
            # count as local uses until the call is resolved.
            if not site.call.actuals:
                continue
            if may_change_actual(self.facts, callee, dummy):
                self._note_written_argument(value)
            if scalar:
                named = (
                    find_leading_name(value)
                    if kind_of(value) == "Part_Ref"
                    else value
                )
                self.scalar_arguments.add(id(named))
                continue
            if kind_of(value) == "Data_Ref":
                if (
                    target is not None
                    and target.routine in self.asking
                    and len(site.call.callees.routines) == 1
                    and dummy is not None
                    and _takes_sections(dummy)
                    and dummy.intent != "out"
                    and "value" not in dummy.attributes
                    and (access := self.find_access(value)) is not None
                    and "list" in access.binding.attributes
                ):
                    self.handed_lists.add(id(value))
                if self.list_held_arrays(value):
                    self.passed.add(id(value))
                    continue
            if kind_of(value) == "Name":
                # An associate name hands over all of an array only where it
                # stands for all of it.
                stand_in = find_stand_in(self.analysis, self.routine, value)
                if stand_in is None or (
                    stand_in.whole and self._is_whole_array(stand_in.reference)
                ):
                    self.passed.add(id(value))
                continue

            # The node that names the array, and the part of it the argument is,
            # if it is one.
            if (
                kind_of(value) == "Part_Ref"
                and kind_of(value.items[0]) == "Name"
            ):
                named, part, binding = (
                    value.items[0],
                    value,
                    analysis._find_binding(self.routine.scope, value.items[0]),
                )
            elif (
                kind_of(value) == "Data_Ref"
                and (binding := self._find_held_array(value)) is not None
            ):
                named, part = (
                    value,
                    value.items[-1]
                    if kind_of(value.items[-1]) == "Part_Ref"
                    else None,
                )
            else:
                continue

            if part is None:
                self.passed.add(id(named))
                continue

            if is_whole_part(analysis, self.routine.scope, binding, part):
                self.passed.add(id(named))
            elif (
                binding is not None
                and binding.rank
                and dummy is not None
                and _takes_sections(dummy)
                and _is_section_in_place(analysis, self.routine.scope, part)
            ):
                self.passed.add(id(named))
                self.sectioned.add(id(named))

    def _note_written_argument(self, value: Base) -> set[str]:
        """Record and return the arrays this argument may change."""
        self.changed.add(id(value))
        arrays = self.collect_named_arrays(value) | self.find_component_array(
            value
        )
        self.written.update(arrays)
        return arrays

    def _find_held_array(self, reference: Base) -> Binding | None:
        """
        Find the array component of one object that a reference names.

        ``profiles%flux(2:n)`` names ``flux``. None where the reference names no
        array, or a component of an array of objects.
        """
        access = self.find_access(reference)
        if (
            access is None
            or not access.binding.rank
            or getattr(access.root_binding, "rank", 0)
        ):
            return None
        return access.binding

    def _moves_allocation(self, call: Base) -> bool:
        """
        Tell whether a CALL is the intrinsic ``MOVE_ALLOC`` of two whole arrays.

        Such a call, ``call move_alloc(from, to)``, is noted here (see
        ``collect_array_uses``). Either array may be an array component of an
        object, named whole.
        """
        given = {
            name: value
            for value, name in pair_actuals(
                INTRINSIC_ROUTINES["move_alloc"].dummies,
                list_actual_arguments(call),
            )
            if name is not None
        }
        if not (
            self._is_whole_array(given.get("from"))
            and self._is_whole_array(given.get("to"))
        ):
            return False

        for name in ("stat", "errmsg"):
            if name in given:
                self._note_written_argument(given[name])
                self.before_release.append(given[name])

        self.moved.add(id(given["from"]))
        self.released.update(
            self.collect_named_arrays(given["to"])
            | self.find_component_array(given["to"])
        )
        return True

    def _is_whole_array(self, node: Base | None) -> bool:
        """
        Tell whether a node names an array whole.

        It does so by the array's name, or as a component of one object
        (``faces%flux``).
        """
        return kind_of(node) == "Name" or (
            node is not None
            and kind_of(node) == "Data_Ref"
            and kind_of(node.items[-1]) == "Name"
            and self._find_held_array(node) is not None
        )

    def _find_operand_type(self, value: Base) -> OriginalActualType | None:
        """Resolve a function result before matching assignment operands."""
        value = unwrap_parentheses(value)
        site = find_expression_call(self.facts, self.routine, value)
        if site is not None:
            targets = site.list_source_targets()
            if len(targets) != 1:
                return None
            function = find_routine(self.analysis, targets[0])
            if (
                function is None
                or kind_of(function.scope.node) != "Function_Subprogram"
            ):
                return None
            header = require_header(function.scope.node)
            binding = function.scope.bindings.get(get_result_name(header))
            if binding is None:
                return None
            result = find_operand_type(self.analysis, function.scope, binding)
            if result is None or "elemental" not in list_prefix_specs(header):
                return result

            # An elemental function declares a scalar result even for a
            # call on an array.
            arguments = site.list_argument_values(include_receiver=True)
            rank = self._get_operand_ranks().infer_elemental_rank(arguments)
            return replace(result, rank=rank.minimum) if rank.exact else None

        scope = find_source_scope(self.analysis, value, self.routine.scope)
        return find_operand_type(self.analysis, scope, value)

    def _get_operand_ranks(self) -> OperandRanks:
        return OperandRanks(
            self.facts.get_routine_scopes(self.routine),
            self._find_operand_type,
        )

    def _resolve_assignment(self, site: CallSite) -> CallSite | None:
        """Return the possible call, or None for intrinsic assignment alone."""
        target = get_assignment_target(site.node)
        if not self.list_held_arrays(target):
            return site

        found = site.call.callees
        operands = list_operands(site.node)
        left, right = (self._find_operand_type(value) for value in operands)
        routines = {
            item: find_routine(self.analysis, item.routine)
            for item in found.routines
        }

        def matches(
            item: Callee, rhs: OriginalActualType | None
        ) -> bool | None:
            """Check both operands against one assignment Routine."""
            return matches_assignment(
                self.analysis, routines[item], (left, rhs), item.assignment
            )

        applicable = {item: matches(item, right) for item in routines}

        defined = True in applicable.values()
        uncertain = None in applicable.values()
        if uncertain and not defined:
            # Intrinsic assignment to a scalar object needs a scalar of
            # the same type.
            # If an overload takes that pair too, only defined assignment
            # is possible even for an unknown result.
            value = unwrap_parentheses(get_assignment_value(site.node))
            defined = self._get_operand_ranks().excludes_scalar_object(
                value
            ) or any(matches(item, left) for item in routines)

        if not defined:
            # Intrinsic assignment of an enclosing object can still call
            # a component's type-bound assignment.
            if (
                uncertain
                or found.reason
                or found.outside
                or (
                    left is not None
                    and left.schema is not None
                    and may_call_component_assignment(
                        self.analysis, left.schema
                    )
                )
            ):
                self.before_release.append(target)
                return site
            return None

        self.defined_assignment_targets.add(id(target))

        found = found._replace(
            routines=tuple(
                item for item, match in applicable.items() if match is not False
            )
        )
        return CallSite(
            site.node, site.call._replace(actuals=operands, callees=found)
        )

    def _note_call(self, site: CallSite) -> None:
        """Note the effects of every possible target, including unknown ones."""
        if kind_of(site.node) == "Assignment_Stmt":
            assignment = self._resolve_assignment(site)
            if assignment is None:
                return
            site = assignment
        call = site.call
        found = call.callees
        if (
            found.routines == (Callee(INTRINSIC + "move_alloc"),)
            and not found.reason
            and not found.outside
            and self._moves_allocation(site.node)
        ):
            return
        self.calls.update(self.facts.callbacks.get(id(site.node), ()))
        self.calls.update(site.list_source_targets())
        if found.reason:
            # Even a PURE callback can read module data.
            self.calls.add(OPAQUE)

            # An unknown target can run an Entry and then read its result.
            # Publishing alone would leave that Entry active.
            if call.receiver is not None or (
                self.facts.unguarded_reentry
                and not calls_pure_scalar_function(
                    self.analysis, self.routine, site
                )
            ):
                self.calls.add(REENTRANT)
        if found.outside:
            values = site.list_argument_values()
            if call.receiver is not None:
                values.append(call.receiver)
            for value in values:
                for array in self._list_object_arrays(
                    unwrap_parentheses(value), outside=True
                ):
                    if "pointer" in array.attributes:
                        self.arrays[array.root] = array
                        self.written.add(array.root)
        if found.reason or found.outside:
            self.calls.add(UNRESOLVED)
            self.note_arguments(site)
            if call.receiver is not None:
                self.written.update(self.note_handed_object(call.receiver))

        for target in found.routines:
            if target.routine.startswith(INTRINSIC):
                for actual in bind_actuals(None, call.actuals):
                    self._note_written_argument(actual.value)
                continue
            self.note_arguments(site, target)
            if not self.checking_reads:
                self._note_declarations(site, target)
            if target.passed and call.receiver is not None:
                callee = find_routine(self.analysis, target.routine)
                dummy = (
                    callee.scope.bindings.get(target.passed) if callee else None
                )
                # Passing one element as the Receiver does not copy its
                # allocations.
                # The callee asks for them when it uses them.
                # Declaration reads were checked separately above.
                if (
                    target.routine in self.asking
                    and kind_of(call.receiver) == "Part_Ref"
                    and dummy is not None
                    and dummy.intent in {"in", "inout"}
                    and "value" not in dummy.attributes
                    and all(
                        is_one_index(self.analysis, self.routine.scope, index)
                        for index in list_subscripts_of(call.receiver)
                    )
                ):
                    continue
                held = self.note_handed_object(call.receiver)
                if may_change_actual(self.facts, callee, dummy):
                    self.written.update(held)

    def _note_declarations(self, site: CallSite, target: Callee) -> None:
        """A called Routine cannot request Host access before its bounds."""
        owner = find_routine(self.analysis, target.routine)
        if owner is None:
            return

        reads = self.facts.answers(
            "declaration reads",
            (owner.scope.node,),
            lambda: _collect_declaration_reads(self.facts, owner),
        )
        if reads == {}:
            return

        self.declaration_sites.add(id(site.node))
        if reads is None:
            self.calls.add(OPAQUE)
            return

        dummies: dict[str, set[str]] = {}
        for root, binding in reads.items():
            if is_dummy_resource(root):
                name = read_resource_owner(root)
                if name not in owner.arguments:
                    self.calls.add(OPAQUE)
                dummies.setdefault(name, set()).add(root.partition("%")[2])
            else:
                self.declarations[root] = binding

        if not dummies:
            return

        def note_actual(name: str, arrays: set[str]) -> None:
            for field in dummies[name]:
                if not field:
                    self.declaration_arguments.update(arrays)
                elif held := {
                    root for root in arrays if root.endswith("%" + field)
                }:
                    self.declaration_arguments.update(held)
                else:
                    # An element such as g(2) can hide the allocation of
                    # the component the declaration reads through it.
                    self.calls.add(OPAQUE)

        call = site.call
        if target.passed in dummies and call.receiver is not None:
            note_actual(target.passed, self.note_handed_object(call.receiver))
        for actual in bind_actuals(owner, call.actuals, target):
            if actual.dummy is not None and actual.dummy.name in dummies:
                note_actual(
                    actual.dummy.name,
                    self.collect_named_arrays(actual.value)
                    | self.find_component_array(actual.value),
                )

    def note_handed_object(self, name: Base) -> set[str]:
        """
        Note the arrays of the object a type-bound routine is called through.

        The call hands them to the routine. Returns their resources.
        """
        held = self._list_object_arrays(name)
        for array in held:
            self.arrays.setdefault(array.root, array)
        return {array.root for array in held}

    def is_through_pointer_component(self, reference: Base) -> bool:
        """
        Tell whether a component reference goes through a pointer component
        that may point at values entries keep, as ``holder%a(5)`` does where
        ``a`` is ``integer, pointer :: a(:)``.

        A structure constructor can associate a component without any
        pointer assignment in the sources.
        """
        if kind_of(reference) != "Data_Ref":
            return False

        first, *rest = list_reference_parts(reference)
        binding = self.find_binding(find_leading_name(first))
        dtype = binding.dtype if binding is not None else None
        scope = binding.declaring_scope if binding is not None else None
        for part in rest:
            member = (
                find_member(
                    self.analysis,
                    scope or self.routine.scope,
                    dtype,
                    str(find_leading_name(part)).lower(),
                )
                if dtype is not None
                else None
            )
            if member is None:
                return False

            if "pointer" in member.flags and not member.dtype.startswith(
                "character"
            ):
                return True

            dtype, scope = member.dtype, member.scope
        return False

    def _note_pointer(self, binding: Binding) -> None:
        """
        Note a variable for ``ArrayUses.through``, where it is a pointer that
        may point at values entries keep.

        Another read through a pointer, such as ``print *, p(2)``, is not
        noted: it gets an access only where ``is_askable_pointer`` holds.
        Noting every read would add a ``publish`` to programs such as ELMM, at
        its ``CALL Output(...)``.
        Handing a pointer to a routine, which may associate it anew, is no
        write through it.
        """
        if may_point_at_kept(
            binding, binding.name, self.facts.assigned_pointers
        ):
            self.through.add(binding.root)

    def _note_pointers_in(self, node: Base) -> None:
        """Note the pointers that ``node`` names (see ``_note_pointer``)."""
        for name in walk_nodes(node, _REFERENCE_NAMES):
            binding = (
                self.find_binding(name) if id(name) not in self.others else None
            )
            if binding is not None:
                self._note_pointer(binding)

    def note_writes_in(self, node: Base) -> None:
        """
        Note what the statements in ``node`` change besides what their calls
        do: what they store into or deallocate, and the components they give
        storage.
        """
        for reference, kind in list_changed_references(node):
            if kind is ChangeKind.STORE:
                # The unit of a WRITE is a number, which is read, or an
                # internal file: no entry keeps characters.
                if id(reference) in self.defined_assignment_targets or _is_unit(
                    reference
                ):
                    continue
                self._note_store(unwrap_substring(reference))
                option = find_parent_of_kind(reference, "Dealloc_Opt")
                if option is not None:
                    self.before_release.append(reference)

                    # With STAT, failure on another object can leave this
                    # allocation in use after the statement.
                    if get_specifier(option).keyword == "STAT":
                        statement = find_parent_past(
                            option, {"Dealloc_Opt_List"}
                        )
                        objects = list_children(
                            find_part(statement, "Allocate_Object_List")
                        )
                        if len(objects) > 1:
                            self.before_release.extend(objects)
            elif kind is ChangeKind.DEALLOCATE:
                self._note_deallocation(reference)
            elif kind is ChangeKind.ALLOCATE:
                self._note_holder(reference)
            # A pointer that gets another target changes no array.

    def _note_store(self, reference: Base) -> None:
        """
        Note that a statement gives a variable a value.

        Publish for a store through a pointer component without a known
        array binding.
        """
        self.changed.add(id(reference))
        if self.is_through_pointer_component(reference):
            array = self._find_held_array(reference)
            if array is None or "pointer" not in array.attributes:
                self.calls.update((UNRESOLVED, OPAQUE))

        name = find_leading_name(reference)
        self.written.update(
            self.find_component_array(reference)
            | self.collect_named_arrays(name)
        )
        if kind_of(reference) == "Data_Ref":
            self.written.update(
                binding.root for binding in self.list_held_arrays(reference)
            )
        self._note_pointers_in(name)

    def _note_deallocation(self, reference: Base) -> None:
        """
        Note that a statement deallocates a variable: an array, a pointer or a
        component.

        The host takes a component instead of releasing it. A release discards
        the values before the statements run, which may read them first or not
        deallocate it: ``if (o%c(1) > 3) deallocate(o%c)``.

        The array that holds the component, ``pts`` for ``pts(k)%ip``, counts as
        released, so that a host loop that calls the routine of the statement
        ends the stay. To take ``pts`` would not cover the memory of
        ``pts(k)%ip``: the domain would keep its copy of what is freed.
        """
        self.before_release.extend(
            item for item in walk(reference) if kind_of(item) == SUBSCRIPTS
        )
        if (
            self.is_through_pointer_component(reference)
            and self._find_held_array(reference) is None
        ):
            # A pointer can free only an allocation.
            # Check whether an Entry could bind it and visit every subscript.
            self.indirect_allocation = True
            self.moved.add(id(reference))
        self.written.update(self.find_component_array(reference))
        self.released.update(
            self.collect_named_arrays(find_leading_name(reference))
        )

    def _note_holder(self, reference: Base) -> None:
        """
        Note that a statement changes the elements of the array that holds a
        component which it allocates: those of ``tab`` for ``tab(k)%p``.
        """
        if kind_of(reference) == "Data_Ref":
            self.written.update(
                self.collect_named_arrays(find_leading_name(reference))
            )

    def note_namelists_in(self, node: Base) -> None:
        """
        Note the variables of the namelist groups that ``node`` reads or
        writes, which its statements do not name: ``units`` for
        ``read (10, nml=grp)`` after ``namelist /grp/ units``.

        What is reached may not be known (see ``_list_group_arrays``).
        """
        scopes = self.facts.get_routine_scopes(self.routine)
        for statement in walk(node, (Read_Stmt, Write_Stmt)):
            group = get_namelist_group(statement)
            if group is None:
                continue

            names = scopes.list_namelist_objects(group, statement)
            if names is None:
                self.calls.add(OPAQUE)
                continue

            for variable in scopes.list_namelist_variables(group, statement):
                arrays = self._list_group_arrays(variable, names, statement)
                if arrays is None:
                    self.calls.add(OPAQUE)
                    continue

                for array in arrays:
                    self.arrays.setdefault(array.root, array)
                    self.elsewhere.add(array.root)
                    self._note_pointer(array)
                    if isinstance(statement, Read_Stmt):
                        self.written.add(array.root)

    def _list_group_arrays(
        self,
        variable: Variable | Unknown | None,
        names: Collection[str],
        statement: Base,
    ) -> list[Binding] | None:
        """
        List the arrays of a variable of a namelist group, under the name that
        ``statement`` can give it: the variable itself, where it is an array or
        a pointer, or those that the object holds.

        ``names`` are those by which the routine sees the group's variables.
        Returns None where:

        - the sources do not show the variable;
        - a separate statement gives its bounds, such as ``dimension v(10)``,
          which its binding leaves out;
        - it has arrays but none of ``names`` means it at the statement;
        - it may hold an array that this does not list: ``flow%u`` of an
          allocatable ``flow``, or ``tab(2)%u``, which an access to ``tab``
          does not cover.
        """
        if not isinstance(variable, Variable):
            return None

        module = self.analysis.modules.get(variable.scope)
        routine = find_routine(self.analysis, variable.scope)
        declaring = module or (routine.scope if routine is not None else None)
        if declaring is None or has_separate_shape(declaring, variable.name):
            return None

        binding = declaring.bindings.get(variable.name)
        if binding is None:
            return None
        if self.facts.shares_storage(binding):
            self.uses_shared_storage = True

        scope = find_source_scope(self.analysis, statement, self.routine.scope)
        name = next(
            (
                name
                for name in sorted(names)
                if self.analysis._find_binding(scope, name) is binding
            ),
            None,
        )
        named = replace(binding, name=name or binding.name)
        arrays = (
            [named]
            if _is_array_or_pointer(binding)
            else list_array_components(self.analysis, scope, named, scope)
        )
        if (arrays and name is None) or holds_unlisted_array(
            self.analysis, scope, binding, {array.root for array in arrays}
        ):
            return None
        return arrays

    def _may_change_owner(self, node: Base, target: Base) -> bool:
        """Can the statement select a different object after Host access?"""
        if kind_of(node).endswith("_Construct"):
            return True

        # An array constructor has a local index.
        # An I/O list can read a new index or change it in an implied DO.
        indices = _list_owner_indices(target)
        if any(id(index) in self.others for index in indices):
            return True
        roots = set()
        for index in indices:
            if kind_of(index) != "Name":
                continue
            binding = self.find_binding(index)
            if binding is None:
                return True
            roots.add(binding.root)

        if not roots or not self.changed:
            return False

        # A READ can assign the index through a USE rename or an
        # associate name.
        # Only a distinct known variable is safe.
        for item in walk_nodes(node):
            if item is target or id(item) not in self.changed:
                continue
            if kind_of(item) != "Name":
                if isinstance(node, Read_Stmt):
                    return True
                continue
            changed = self.find_binding(item)
            if (
                changed is None
                or changed.root in roots
                or _has_storage_attribute(self.facts, changed, "pointer")
            ):
                return True
        return False

    def note_components_in(self, node: Base, inquired: Collection[int]) -> None:
        """
        Note the arrays that ``node`` names as components, other than to ask
        about them.

        ``inquired`` are the nodes that only ask about an array or allocate it,
        by identity.
        """
        for ref in walk_nodes(node, Data_Ref):
            if id(ref) in inquired or id(ref) in self.moved:
                continue

            # A reference through an associate name, as the selector writes it.
            stand_in = find_stand_in(self.analysis, self.routine, ref)
            target = stand_in.reference if stand_in is not None else ref

            use = _find_component_use(self.analysis, self.routine, target)
            if use.elements is not None and (
                id(ref) not in self.handed_lists or self.declaration_sites
            ):
                self._note_list_copy(self.routine.scope, use.elements)

            # A List has its own Host access.
            # An unnameable target or read before replacement can alias
            # any array.
            if (
                use.unsafe
                or (
                    (self.checking_reads or use.access is None)
                    and self.is_through_pointer_component(target)
                )
            ) and (
                self.checking_reads
                or id(ref)
                not in find_table_uses(
                    self.analysis, self.routine, [ref], self.changed
                ).references
            ):
                self.calls.add(OPAQUE)
            if use.whole_field:
                self.moved.add(id(find_leading_name(ref)))
            access = use.access
            if (
                access is not None
                and access.binding.rank
                and getattr(access.root_binding, "rank", 0) == 0
            ):
                self.arrays[access.binding.root] = access.binding
                if "dynamic_owner" in access.binding.attributes:
                    if self._may_change_owner(node, target):
                        self.calls.add(OPAQUE)
                    self.moved.add(id(find_leading_name(ref)))
                if id(ref) not in self.passed:
                    self.elsewhere.add(access.binding.root)
                elif id(ref) in self.sectioned:
                    self.sections.add(access.binding.root)
            elif (
                access is not None
                and "element_field" in access.binding.attributes
                and "list" in access.root_binding.attributes
            ):
                # Which list it is, the statements decide as they run: see
                # ``find_table_uses``.
                continue
            elif (
                access is not None
                and "element_field" in access.binding.attributes
            ):
                # One field of the elements of an array of derived type: that
                # field, not the whole array.
                self.arrays[access.binding.root] = rename_field_as_written(
                    access.binding, find_leading_name(target)
                )
                self.elsewhere.add(access.binding.root)
                self.moved.add(id(find_leading_name(ref)))

    def note_name_as_written(
        self, binding: Binding, name: Base, node: Base
    ) -> Binding:
        """
        Return the binding of an array that ``name`` names in ``node``, under
        the name the access to the array writes it with.

        That is the name the source gives the array here, also an associate
        name of the whole array (see ``ArrayUses.objects``). An associate name
        of a part of an array, or of a field, is no array of its own: the
        access names the array or the field as the selector does. So it does
        where a construct in ``node`` gives the name, since it stands ahead.
        """
        stand_in = find_stand_in(self.analysis, self.routine, name)
        if stand_in is None:
            return rename_binding_as_written(binding, name)

        if stand_in.names_whole_variable:
            self.objects[binding.root] = str(stand_in.reference)
            if means_same_ahead(self.analysis, name, node):
                return rename_binding_as_written(binding, name)

        return binding

    def _shares_storage(self, name: Base, binding: Binding | None) -> bool:
        """Include implicit scalars without a binding."""
        if binding is not None:
            return self.facts.shares_storage(binding)

        scopes = self.facts.get_routine_scopes(self.routine)
        found = scopes.find_declaration(str(name).lower(), name)
        if found is None:
            return False

        declaring = scopes.names.modules.read_declaring(found)
        return found.name in declaring.equivalenced

    def _note_addressed_object(
        self, name: Base, addressed: AddressedObject, arrays: Sequence[Binding]
    ) -> None:
        """
        Note the arrays of an object that a proven call hands over by address.

        ``c_loc`` counts as a change of them. Publish where they have no names
        here, such as PRIVATE ones of another module and those of ``f%frame``
        where ``type is (sframe)`` gives ``f`` its type.
        """
        roots = {array.root for array in arrays}
        self.addressed |= roots

        found = self.find_object(name)
        typename = (
            DERIVED_TYPE.fullmatch(found.dtype.lower())
            if found is not None
            else None
        )
        if found is not None and typename is not None:
            scope = find_source_scope(self.analysis, name, self.routine.scope)
            schema = self.analysis.derived_types.resolve(
                found.declaring_scope or scope, typename[1]
            )
            if (
                schema is not None
                and schema.node is addressed.type.derived.definition
                and not addressed.type.extends_unknown()
                and not _leaves_out_array(
                    self.analysis, schema, found.root, roots
                )
            ):
                return
        self.calls.add(OPAQUE)

    def note_names_in(self, node: Base, inquired: Collection[int]) -> None:
        """
        Note the arrays and the pointers that ``node`` names, and the arrays of
        the objects it names or assigns whole.

        ``inquired`` is as in ``note_components_in``.
        """
        skipped = {*inquired, *self.moved}
        for name in walk_nodes(node, _REFERENCE_NAMES):
            if id(name) in self.others:
                continue

            binding = self.find_binding(name)

            # One resource cannot stand for both a%s and p%s when
            # ASSOCIATE captured p before its target changed.
            if binding is not None and self.captured_owners:
                alias = self.captured_owners.get(binding.root)
                if alias is not None and alias != str(name).lower():
                    self.calls.add(OPAQUE)

            # Include scalars and the owners of fields recorded above.
            if id(name) not in inquired and self._shares_storage(name, binding):
                self.uses_shared_storage = True

            if binding is None or id(name) in skipped:
                continue

            # POINTER :: p(:) can supply both the pointer attribute and
            # the rank missing from the type declaration.
            if self.checking_reads and _has_storage_attribute(
                self.facts, binding, "pointer"
            ):
                self.calls.add(OPAQUE)
            if _is_array_or_pointer(binding):
                self.arrays[binding.root] = self.note_name_as_written(
                    binding, name, node
                )
                if id(name) not in self.passed:
                    self.elsewhere.add(binding.root)
                elif id(name) in self.sectioned:
                    self.sections.add(binding.root)

        objects = get_address_proof(self.facts).objects
        for name in walk_nodes(node, (Name, Data_Ref)):
            if id(name) in skipped:
                continue
            arrays = self.list_held_arrays(name)
            for held in arrays:
                self.arrays.setdefault(held.root, held)
                if id(name) not in self.passed:
                    self.elsewhere.add(held.root)
            if id(name) in objects:
                self._note_addressed_object(name, objects[id(name)], arrays)

        for statement in walk(node, Assignment_Stmt):
            target = get_assignment_target(statement)
            if id(target) in self.defined_assignment_targets:
                continue
            held = self.list_held_arrays(target)
            if held:
                self.released.update(binding.root for binding in held)
                self.before_release.append(get_assignment_value(statement))

    def scan(self, node: Base) -> None:
        """
        Note what one statement, or one construct with all it holds, does with
        arrays.
        """
        self.others = collect_other_names(node) | self.facts.associated_names
        self.note_associate_names(node)
        for item in walk(node):
            for binding in self.facts.ending_arrays.get(id(item), ()):
                self.arrays[binding.root] = binding
                self.elsewhere.add(binding.root)
                self.released.add(binding.root)
        for site in list_call_sites(self.facts, self.routine, node):
            self._note_call(site)
        self.passed.difference_update(self.scalar_arguments)
        self.note_writes_in(node)
        for statement in walk(node, Read_Stmt):
            self._note_pointers_in(statement)
        self.note_namelists_in(node)
        inquired = (
            collect_inquired_arguments(node, find_binding=self.find_binding)
            | collect_allocation_shapes(node)
            | collect_pointer_objects(node)
        )
        if kind_of(node) == "Select_Type_Stmt":
            # The selector supplies only its type.
            # Count uses through the associate name where they occur.
            inquired.update(
                id(item.selector) for item in list_associations(node)
            )
        self.note_components_in(node, inquired)
        self.note_names_in(node, inquired)

    def build_uses(self) -> ArrayUses:
        named = set(self.arrays)

        # What a pointer that cannot be asked where it points reaches is not
        # known.
        unknown = any(
            not is_askable_pointer(
                self.arrays[root], self.facts.assigned_pointers
            )
            for root in self.through & named
        )
        return ArrayUses(
            arrays=self._name_captured_owners(),
            uses_shared_storage=self.uses_shared_storage,
            indirect_allocation=self.indirect_allocation,
            copied_fields=frozenset(self.copied_fields),
            before_release=tuple(self.before_release),
            declarations=self.declarations,
            declaration_arguments=frozenset(self.declaration_arguments),
            declaration_sites=frozenset(self.declaration_sites),
            calls=self.calls | ({OPAQUE} if unknown else set()),
            elsewhere=self.elsewhere,
            written=self.written & named,
            released=self.released & named,
            changed=self.changed,
            sections=self.sections & named,
            objects={
                root: name
                for root, name in self.objects.items()
                if root in named
            },
            through=self.through & named,
            addressed=frozenset(self.addressed & named),
            pointers={
                root
                for root, binding in self.arrays.items()
                if is_askable_pointer(
                    _find_owner(binding), self.facts.assigned_pointers
                )
            },
        )


def _leaves_out_array(
    analysis: SourceEffects,
    schema: ComponentSchema,
    resource: str,
    listed: Collection[str],
) -> bool:
    """
    Tell whether ``listed`` leaves out an array that an object itself holds.

    With only ``d%u`` listed, ``d%box%w`` is left out. What a pointer, an
    allocatable object or an array of objects leads to does not count: a
    reference to it names no array of ``d`` (see ``list_fields_inside``).
    """
    resolve = analysis.derived_types.resolve
    for current in list_type_hierarchy(schema, resolve):
        scopes = list(list_scope_nodes(current.scope))
        for name, component in current.members.items():
            member = f"{resource}%{name}"
            dtype = str(component.dtype).lower()
            if (
                member in listed
                or "pointer" in component.flags
                or dtype.startswith(("character", "complex"))
            ):
                continue

            typename = DERIVED_TYPE.fullmatch(dtype)
            if typename is None:
                if component.axes:
                    return True
                continue
            if (
                component.axes
                or "allocatable" in component.flags
                or is_interoperable_pointer(
                    analysis.resolver.find_origins(
                        scopes, typename[1], type_name=True
                    )
                )
            ):
                continue

            nested = resolve(current.scope, typename[1])
            if (
                nested is None
                or nested.reason
                or _leaves_out_array(analysis, nested, member, listed)
            ):
                return True
    return False


def _is_unit(reference: Base) -> bool:
    """
    Tell whether a reference that a WRITE statement holds is its unit:
    ``units(2)`` of ``write(units(2), *) n``.
    """
    specifier = find_parent_of_kind(reference, "Io_Control_Spec")
    return specifier is not None and get_specifier(specifier).keyword in {
        None,
        "UNIT",
    }


def _find_owner(binding: Binding) -> Binding:
    """
    Find the variable whose attributes say whether an array is there: of an
    element field, the array of derived type that has it.
    """
    return (
        binding.component_object
        if "element_field" in binding.attributes
        else binding
    )


def _is_array_or_pointer(binding: Binding) -> bool:
    """
    Tell whether a variable is an array or a pointer.

    A scalar pointer may point at an element of an array, or at one value of
    an element field.
    """
    return bool(binding.rank) or "pointer" in binding.attributes


def may_point_at_kept(
    binding: Binding | Member, name: str, assigned: Collection[str]
) -> bool:
    """
    Tell whether a variable or a component ``name`` is a pointer that may point
    at values that entries keep.

    It is one of any type but CHARACTER that a pointer assignment of the
    sources associates (``ExportFacts.assigned_pointers``), or a dummy
    argument, which the caller associates.
    """
    flags = (
        binding.attributes if isinstance(binding, Binding) else binding.flags
    )
    return (
        "pointer" in flags
        and not binding.dtype.replace(" ", "").lower().startswith("character")
        and (
            name.rsplit("%", 1)[-1].lower() in assigned
            or isinstance(binding, Binding)
            and (
                is_dummy_resource(binding.root)
                or binding.root.rsplit("::", 1)[-1].rsplit("%", 1)[-1]
                in assigned
            )
        )
    )


def classify_characters(binding: Binding) -> CharacterUse | None:
    """
    Tell what an array of characters may hold of the values that entries keep.

    C_F_POINTER makes single characters of the bytes of any array, and a call
    can hand them on. A dummy argument of assumed or deferred shape takes only
    characters of its own length, so one of another length holds text.

    Returns None where the domain can be asked. GNU Fortran compiles the
    question for ``character(*)`` and ``character(:)`` only.
    """
    scope = binding.declaring_scope
    if (
        scope is None
        or not binding.dtype.startswith("character")
        or not is_dummy_resource(binding.root)
        or "%" in binding.root
    ):
        return None

    name = binding.root.rsplit("::", 1)[-1]
    lengths = [
        find_declared_length(declaration.statement, entity)
        for declaration in list_type_declarations(scope.node)
        for entity in declaration.entities
        if read_entity_name(entity) == name
    ]
    if not lengths:
        # An IMPLICIT statement gives the type.
        return "bytes"

    (length,) = lengths
    if str(length).strip("()") in {"*", ":"}:
        return None

    try:
        single = length is None or scope.evaluate_constant(length) == 1
    except CompilationError:
        return "bytes"
    takes_own_length = all(
        kind_of(axis) in {"Assumed_Shape_Spec", "Deferred_Shape_Spec"}
        for axis in binding.shape_nodes
    )
    return "text" if takes_own_length and not single else "bytes"


def is_askable_pointer(binding: Binding, assigned: Collection[str]) -> bool:
    """
    Tell whether a pointer may point at values that entries keep, and can be
    asked where it points wherever host code names it.

    It can where it is a dummy argument that is not INTENT(OUT), or where its
    declaration associates it, as ``p => null()`` does. Any other may be
    undefined: ``associated`` cannot be asked of it.
    """
    # Only initialized pointers get component bindings for Host access.
    if "pointer" in binding.attributes and hasattr(binding, "component_object"):
        return True

    scope = binding.declaring_scope
    return may_point_at_kept(binding, binding.name, assigned) and (
        (is_dummy_resource(binding.root) and binding.intent != "out")
        or (
            scope is not None
            and binding.root.rsplit("::", 1)[-1]
            in {
                name
                for statement in walk(
                    find_part(scope.node, "Specification_Part"),
                    Type_Declaration_Stmt,
                )
                for name in list_names_given_values(statement)
            }
        )
    )


def _has_storage_attribute(
    facts: ExportFacts,
    binding: Binding,
    attribute: Literal["pointer", "target"],
) -> bool:
    """Check inline and separate attributes on the declaring variable."""
    owner = getattr(binding, "component_object", binding)
    if attribute in binding.attributes or attribute in owner.attributes:
        return True
    scope = owner.declaring_scope
    if scope is None:
        return False

    # A USE rename changes the local spelling only.
    declared = facts.get_call_model().modules.read_scope(scope.node)
    names = declared.pointers if attribute == "pointer" else declared.targets
    return read_resource_owner(owner.root) in names


def list_entry_expressions(scope: Base) -> list[Base]:
    """Bounds and lengths evaluated on entry to a Routine or BLOCK."""
    return [
        item
        for part in list_entry_specifications(scope)
        for item in walk_nodes(part)
        if kind_of(item) in SPECIFICATION_EXPRESSIONS
    ]


def _list_expression_reads(
    facts: ExportFacts, routine: Routine, nodes: Sequence[Base]
) -> Iterator[ArrayUses]:
    """Include every function body a bound or replacement may evaluate."""

    def scan_body(owner: Routine) -> ArrayUses:
        nodes = list_entry_expressions(owner.scope.node)
        if owner.execution is not None:
            nodes.append(owner.execution)
        return collect_array_uses(facts, owner, nodes, checking_reads=True)

    def read_body(owner: Routine) -> ArrayUses:
        return facts.answers(
            "function reads",
            (owner.scope.node,),
            lambda: scan_body(owner),
        )

    seen: set[str] = set()
    pending = [collect_array_uses(facts, routine, nodes, checking_reads=True)]
    while pending:
        reads = pending.pop()
        yield reads
        for name in reads.calls - seen:
            seen.add(name)
            callee = find_routine(facts.analysis, name)
            if callee is not None:
                pending.append(read_body(callee))


def _collect_declaration_reads(
    facts: ExportFacts, owner: Routine
) -> dict[str, Binding] | None:
    """Find the arrays a call must supply, or None to publish."""
    arrays: dict[str, Binding] = {}
    nodes = list_entry_expressions(owner.scope.node)
    for index, reads in enumerate(_list_expression_reads(facts, owner, nodes)):
        if OPAQUE in reads.calls or reads.uses_shared_storage:
            return None
        for root, binding in reads.arrays.items():
            # The caller cannot repeat the callee's choice of element
            # or name the fields of an object array such as first_of(g(2)).
            if "dynamic_owner" in binding.attributes or DERIVED_TYPE.fullmatch(
                str(binding.dtype).lower()
            ):
                return None

            # A specification function's Actual arguments are already
            # counted where the function is called.
            if index and is_dummy_resource(root):
                continue
            if not root.startswith(owner.qualified + "::"):
                arrays[root] = binding
    return arrays


def find_arrays_to_preserve(
    facts: ExportFacts, routine: Routine, uses: ArrayUses
) -> set[str]:
    """
    Find arrays that may be read before replacement or survive a failure.

    A function can read a module array even when no argument names it.
    Include followed routines here since their own Host access comes too
    late to recover a discarded value.
    """
    if not uses.released or not uses.before_release:
        return set()

    # A TARGET dummy and the module object passed to it can name the
    # same storage even when the function reads only the module name.
    targets = {
        root
        for root in uses.released
        if _has_storage_attribute(facts, uses.arrays[root], "target")
    }
    dummy_targets = {root for root in targets if is_dummy_resource(root)}
    needed: set[str] = set()
    for reads in _list_expression_reads(facts, routine, uses.before_release):
        if OPAQUE in reads.calls or any(
            _has_storage_attribute(facts, binding, "pointer")
            for binding in reads.arrays.values()
        ):
            return uses.released
        needed.update(reads.arrays)
        if targets:
            for root, binding in reads.arrays.items():
                if _has_storage_attribute(facts, binding, "target"):
                    needed.update(
                        targets if is_dummy_resource(root) else dummy_targets
                    )
    return needed


def collect_array_uses(
    facts: ExportFacts,
    routine: Routine,
    nodes: Sequence[Base],
    *,
    checking_reads: bool = False,
    asking: Collection[str] = (),
) -> ArrayUses:
    """
    Collect what the statements ``nodes`` of a routine do with arrays.

    With ``checking_reads``, a pointer component can hide a read of any
    old value before a replacement. Routines in ``asking`` request their
    own Host access when they use the Receiver.

    The result has the arrays they name, the routines they call, and the arrays
    that are used outside a call. A whole array handed to an array Dummy
    argument is the callee's business, and so is a part that stands in memory
    as an array of its own (see ``is_whole_part``). Any other section or an
    expression of it is evaluated here, so it counts as a use, like any other
    mention. Asking for an array's bounds or allocation, or allocating it, reads
    none of its values.

    The arrays the statements may change are:

    - those that they store into (see ``list_changed_references``);
    - the variables of a namelist group that they read;
    - an argument of a routine that may change it (see ``may_change_actual``);
    - a component that they deallocate, such as ``flow%u``;
    - ``tab`` where they allocate ``tab(k)%p``.

    The arrays that they may release are:

    - an array that they deallocate and that is no component;
    - ``tab`` where they deallocate ``tab(k)%p``;
    - what ``to`` of ``MOVE_ALLOC(from, to)`` held, also a component such as
      ``flow%u``;
    - those of an object that they assign whole by intrinsic assignment.

    ``MOVE_ALLOC(from, to)`` transfers the allocation of ``from`` without
    reading its values. What ``to`` held before is deallocated.
    """
    uses = _ArrayUses(
        facts, routine, checking_reads=checking_reads, asking=asking
    )
    for node in nodes:
        uses.scan(node)
    return uses.build_uses()


def list_addressed_fields(
    analysis: SourceEffects, scope: Scope, uses: ArrayUses
) -> list[str]:
    """
    Name the arrays that calls hand over by the types that declare them.

    For ``c_loc(d)`` with ``type(frame) :: d``: ``frame%u`` and its defining
    name, as Entries record what they keep (see ``records.list_field_names``).
    """
    found: set[str] = set()
    for root in uses.addressed:
        owner = uses.arrays[root].component_object
        member = root.rsplit("%", 1)[-1]
        typename = DERIVED_TYPE.fullmatch(owner.dtype.lower())
        declared = find_component_declaration(
            analysis,
            owner.declaring_scope or scope,
            typename[1] if typename is not None else None,
            member,
        )
        if declared is not None:
            found.add(f"{declared.schema.name}%{member}")
            found.add(write_field_origin(declared.schema, member))
    return sorted(found)


def can_name_resource(
    analysis: SourceEffects, scope: Scope, name: str, resource: str
) -> bool:
    """Tell whether Host access can use the same owner as the reference."""
    visible = analysis._find_binding(scope, name.split("%", 1)[0])
    return visible is not None and visible.root == resource.split("%", 1)[0]


class _TableFieldKey(NamedTuple):
    """The names, in lower case, that tell one field of a table from another."""

    table: str
    component: str
    field: str


class TableUses(NamedTuple):
    """What ``find_table_uses`` finds."""

    # One record per field, in the order of table, component and field.
    fields: list[TableField]

    # Whether the statements may change one of the fields.
    changed: bool

    # The references themselves, by identity.
    references: set[int]


def find_table_uses(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    changed: Collection[int],
) -> TableUses:
    """
    Find the fields that statements reach through the lists of a table.

    A table is an array of derived type, and a list an array component of one of
    its elements. ``faces(i, j)%points(k)%flux``: each element of ``faces`` has
    a list of points of its own, which a pointer associates with an array or
    which is allocated for it. Such a list is an array of derived type like any
    other, and an entry elsewhere may keep its fields on the device under the
    name of the array it is. ``faces(i, j)%points%flux`` reaches the field of
    every point of the list. Each field's record has the array, its rank, the
    component and whether that is associated or allocated:

        {
            "table": "faces",
            "rank": 2,
            "component": "points",
            "field": "flux",
            "exists": "associated",
        }

    No hand-over of a single array covers a change of such a field.
    ``changed`` are the references that the statements may change (see
    ``ArrayUses.changed``).
    """
    found: dict[_TableFieldKey, TableField] = {}
    references: set[int] = set()
    for node in nodes:
        for reference in walk_nodes(node, Data_Ref):
            parts = reference.items
            if (
                len(parts) != 3
                or kind_of(parts[0]) != "Part_Ref"
                or kind_of(parts[0].items[0]) != "Name"
                or kind_of(parts[2]) != "Name"
            ):
                continue

            # One point of the list, or all of them.
            listed = (
                parts[1].items[0]
                if kind_of(parts[1]) == "Part_Ref"
                else parts[1]
            )
            if kind_of(listed) != "Name":
                continue

            scope = find_source_scope(analysis, reference, routine.scope)
            name = str(find_leading_name(reference))
            table = analysis._find_binding(scope, name)
            if table is None or not table.rank:
                continue

            # A BLOCK bound or an unsplit loop can use a local Table.
            # Leave hidden references to list_fields_inside before grouping
            # fields with the same name.
            access_scope = find_source_scope(analysis, nodes[0], routine.scope)
            if scope is not access_scope and not can_name_resource(
                analysis, access_scope, name, table.root
            ):
                continue

            component = find_member(
                analysis,
                table.declaring_scope or scope,
                table.dtype,
                str(listed).lower(),
            )
            if component is None:
                continue

            list_type, flags, list_rank, defining = component
            if list_rank != 1 or not flags & {"pointer", "allocatable"}:
                continue

            field = find_member(
                analysis, defining, list_type, str(parts[2]).lower()
            )
            if (
                field is None
                or field.rank
                or not _LIST_FIELD.match(field.dtype)
            ):
                continue

            key = _TableFieldKey(
                name.lower(),
                str(listed).lower(),
                str(parts[2]).lower(),
            )
            found[key] = {
                "table": name,
                "rank": table.rank,
                "component": key.component,
                "field": key.field,
                "exists": "associated" if "pointer" in flags else "allocated",
            }
            references.add(id(reference))
    return TableUses(
        [found[key] for key in sorted(found)],
        not references.isdisjoint(changed),
        references,
    )


def write_field_origin(schema: ComponentSchema, field: str) -> str:
    """Name an Element field by its type before any USE rename."""
    return f"{schema.scope.module}::{schema.name}%{field}"


def list_fields_inside(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    covered: Collection[int] = frozenset(),
    *,
    named: Collection[str] = (),
    copied: Collection[str] = (),
) -> list[str]:
    """
    List the fields that statements reach in a way no array item records.

    They are fields of elements of arrays of derived type, as in
    ``box%points(k)%flux``, ``grid(i, j)%flux`` and
    ``faces(i)%points(k)%normal(m)``: the elements stand in an array that the
    statements do not name as one, or not as a rank-one array of a name of its
    own. No access to one array covers such a reference. Each field comes as
    ``type%field``, such as ``point%flux``, for whoever knows which fields
    entries keep on the device: under whatever name an entry binds a field of
    that type, the statements may reach it. The references in ``covered`` do not
    count: those through the lists of a table (``find_table_uses``), where the
    statements get their access to them generated where they stand.
    """
    found = set(copied)
    for node in nodes:
        for reference in walk_nodes(node, Data_Ref):
            if id(reference) in covered:
                continue

            access = _find_component_use(analysis, routine, reference).access
            if (
                access is not None
                and "element_field" in access.binding.attributes
                and "list" not in access.root_binding.attributes
            ):
                # An array item says it.
                continue
            if (
                access is not None
                and access.binding.rank
                and "element_field" not in access.binding.attributes
                and "list" not in access.binding.attributes
                # A scalar owner's allocation can be checked in place.
                # A caller cannot repeat that lookup in a host Routine.
                and (
                    "dynamic_owner" not in access.binding.attributes
                    or (
                        access.binding.root in named
                        and not access.binding.component_object.rank
                    )
                )
            ):
                # So it does for an array that is a component of one object.
                continue

            found.update(
                name
                for name, _whole in list_fields_reached(
                    analysis, routine, reference
                )
            )
    return sorted(found)


def list_fields_reached(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> list[tuple[str, bool]]:
    """
    List the numeric components that a reference goes through or ends in.

    Each comes as ``type%component``, with whether it is an array that one
    object holds (``flow%u``), and not a field of the elements of an array of
    objects (``points(k)%flux``). The type of an array that one object holds is
    the one that declares the component, so that a reference through an object
    of a type that extends it says the same; a field of elements goes by the
    type of the elements.

    For ``faces(i, j)%points(k)%flux``, where the points are of ``type(point)``:
    include ``("point%flux", False)`` and its defining name after a rename.
    """
    found: list[tuple[str, bool]] = []
    parts = [
        part.items[0] if kind_of(part) == "Part_Ref" else part
        for part in reference.items
    ]
    scope = find_source_scope(analysis, reference, routine.scope)
    owner = (
        analysis._find_binding(scope, parts[0])
        if kind_of(parts[0]) == "Name"
        else None
    )
    if owner is None:
        return found

    dtype, rank, scope = (
        str(owner.dtype),
        owner.rank,
        owner.declaring_scope or scope,
    )
    for part in parts[1:]:
        member = (
            find_member(analysis, scope, dtype, str(part).lower())
            if kind_of(part) == "Name"
            else None
        )
        if member is None:
            break

        member_type, _flags, member_rank, member_scope = member
        if (rank or member_rank) and _NUMERIC_COMPONENT.match(member_type):
            typename = DERIVED_TYPE.fullmatch(dtype.lower())

            # A field of elements goes by the type of the elements, as the
            # entries that bind one say it.
            declared = (
                typename[1]
                if rank and typename
                else find_declaring_type(
                    analysis, scope, dtype, str(part).lower()
                )
            )
            if declared is not None and typename:
                field = str(part).lower()
                found.append((f"{declared}%{field}", not rank))
                if rank:
                    schema = analysis.derived_types.resolve(scope, declared)
                    if schema is not None:
                        found.append((write_field_origin(schema, field), False))

        dtype, rank, scope = member_type, rank or member_rank, member_scope
    return found


def list_same_fields(
    analysis: SourceEffects, access: ComponentAccess
) -> list[str]:
    """
    List the fields that the field of a list may be.

    They come as the resources an entry or host code names them by. A list is an
    array that a pointer of an element of a table is associated with, and that
    may have a name of its own: any array of the list's type, of any routine or
    module. What host code does with one of them it may do with the list an
    entry keeps.
    """
    dtype = str(access.root_binding.dtype).replace(" ", "")
    scopes = [
        *analysis.modules.values(),
        *(routine.scope for routine in analysis.routines.values()),
        *(routine.scope for routine in analysis.numerical_helpers.values()),
    ]
    return sorted(
        {
            binding.root + "%" + "%".join(access.path)
            for scope in scopes
            for binding in scope.bindings.values()
            if binding.rank
            and str(binding.dtype).replace(" ", "") == dtype
            and not hasattr(binding, "component_object")
        }
    )


class _ComponentUse(NamedTuple):
    """The access and whether it names a field of every element."""

    access: ComponentAccess | None
    whole_field: bool
    unsafe: bool = False

    # A whole List or any part of it that includes complete elements.
    elements: Binding | None = None


def _find_component_use(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> _ComponentUse:
    """Resolve a component in its own scope, including a BLOCK import."""
    scope = find_source_scope(analysis, reference, routine.scope)
    return find_host_component(analysis, scope, reference)


def _is_repeatable_index(
    analysis: SourceEffects, scope: Scope, index: Base
) -> bool:
    """Can Host access use this index again before the statement?"""
    if kind_of(index) == "Int_Literal_Constant":
        return True
    if kind_of(index) != "Name":
        return False

    binding = analysis._find_binding(scope, index)
    return (
        binding is not None
        and not binding.rank
        and not binding.attributes & (ABSENT | {"asynchronous"})
        and str(index).lower() not in HOST_IMPORTS
        and not str(index).lower().startswith(GENERATED)
    )


def find_host_component(
    analysis: SourceEffects, scope: Scope, reference: Base
) -> _ComponentUse:
    """
    Resolve a component for Host access and calls that may copy it.

    Beyond what an Entry can name, a host statement can ask for an array
    of one element, pointer or allocatable object. Keep g(i)%s and g(j)%s
    distinct so the runtime checks each allocation.
    """
    try:
        access = find_component_access(
            analysis, scope, reference, host_pointer=True
        )
    except CompilationError:
        access = None
    if access is not None:
        return _ComponentUse(
            access,
            whole_field=False,
            elements=access.binding
            if "list" in access.binding.attributes
            else None,
        )

    missing = _ComponentUse(None, whole_field=False)
    unsafe = _ComponentUse(None, whole_field=False, unsafe=True)
    parts = list_reference_parts(reference)
    base = find_leading_name(parts[0])
    owner = analysis._find_binding(scope, base)
    if owner is None:
        # The runtime's own handles and context are not application
        # arrays.
        # Publishing during device access invalidates these handles.
        origins = analysis.resolver.find_origins(
            list_scope_nodes(scope), str(base).lower()
        )
        if (
            origins
            and not origins.declared
            and any(
                item.module == "fort_resident_application"
                and item.original_name == "resident"
                for item in origins.outside_names
            )
        ):
            return missing
        return unsafe
    if not (owner.rank or owner.attributes & ABSENT or len(parts) > 2):
        member = find_member(
            analysis,
            owner.declaring_scope or scope,
            owner.dtype,
            str(find_leading_name(parts[-1])).lower(),
        )
        if member and (
            member.rank
            and _NUMERIC_COMPONENT.match(member.dtype)
            or DERIVED_TYPE.fullmatch(member.dtype)
        ):
            return unsafe
        return missing

    # Resolve each owner before selecting its component.
    # Keep subscripts on the resource and omit implicit parents,
    # just as for fixed objects.
    current = owner
    defining = owner.declaring_scope or scope
    path = []
    for part, field in pairwise(parts):
        indices = (
            list_subscripts_of(part) if kind_of(part) == "Part_Ref" else ()
        )
        if current.rank != len(indices):
            # A field of all elements needs no individual subscript.
            whole = _find_whole_field(analysis, scope, reference)
            return _ComponentUse(whole, whole_field=True) if whole else unsafe
        name = str(part).lower()
        scalar = replace(
            current,
            name=name,
            root=current.root + name[len(str(find_leading_name(part))) :],
            rank=0,
            attributes=current.attributes - ABSENT,
        )
        member = str(find_leading_name(field)).lower()
        path.append(member)
        try:
            current, defining = bind_component(
                analysis,
                defining,
                scalar,
                member,
                reference,
                consumer_scope=scope,
                allocated=field is parts[-1],
            )
        except CompilationError:
            # A Table can cover its List even when binding the component fails.
            # Check what the elements hold in either case.
            declared = find_member(analysis, defining, scalar.dtype, member)
            if not (
                field is parts[-1]
                and declared
                and declared.rank
                and DERIVED_TYPE.fullmatch(declared.dtype)
            ):
                return unsafe
            current = replace(
                scalar,
                dtype=declared.dtype,
                declaring_scope=declared.scope,
                rank=declared.rank,
            )

    if DERIVED_TYPE.fullmatch(current.dtype):
        # A whole object can hold allocations separate from its own storage.
        # A check of the enclosing array would miss them.
        if holds_unlisted_array(analysis, scope, current, ()):
            return unsafe
        if current.rank:
            return _ComponentUse(None, whole_field=False, elements=current)
        return missing
    if not current.rank:
        return missing
    if owner.attributes & {"asynchronous"} or any(
        not _is_repeatable_index(analysis, scope, i)
        for i in _list_owner_indices(reference)
    ):
        return unsafe

    current.name = "%".join(
        [str(part).lower() for part in parts[:-1]] + [path[-1]]
    )
    current.attributes |= {"dynamic_owner"}
    current.component_object = replace(owner, name=str(base).lower())
    return _ComponentUse(
        ComponentAccess(
            current, replace(owner, rank=0), reference, tuple(path)
        ),
        whole_field=False,
    )


def _list_owner_indices(reference: Base) -> list[Base]:
    """List each subscript selecting an owner in b(i)%g(j)%s."""
    return [
        index
        for part in list_reference_parts(reference)[:-1]
        if kind_of(part) == "Part_Ref"
        for index in list_subscripts_of(part)
    ]


def _find_whole_field(
    analysis: SourceEffects, scope: Scope, reference: Base
) -> ComponentAccess | None:
    """
    Find what ``objects%field`` accesses.

    ``objects`` is an array of derived type and ``field`` a field of its
    elements. None for any other reference.
    """
    if kind_of(reference) != "Data_Ref" or [
        kind_of(part) for part in list_reference_parts(reference)
    ] != ["Name", "Name"]:
        return None

    objects, field = list_reference_parts(reference)
    binding = analysis._find_binding(scope, objects)
    if binding is None or binding.rank < 1:
        return None

    subscripts = ",".join("1" * binding.rank)
    return find_known_access(
        analysis,
        scope,
        Data_Ref(f"{objects}({subscripts}) % {field}"),
    )


def rename_binding_as_written(binding: Binding, name: Base) -> Binding:
    """
    Return the binding of an array under the name the source gives it here.

    A USE may have renamed the array: for the binding of ``velocity`` and the
    name ``u``, as after ``use flow, only: u => velocity``, the result is that
    binding named ``u``. The binding of a component is returned as it is.
    """
    if binding.name.lower() == str(name).lower() or hasattr(
        binding, "component_object"
    ):
        return binding
    return replace(binding, name=str(name))


def rename_field_as_written(binding: Binding, owner: Base) -> Binding:
    """
    Return an element field's binding under the name its array has here.

    The field is one of the elements of an array of derived type, and a USE may
    have renamed that array. ``owner`` is what the reference to the field begins
    with.
    """
    array = binding.component_object
    if (
        kind_of(owner) != "Name"
        or "%" in array.name
        or array.name.lower() == str(owner).lower()
    ):
        return binding

    renamed = replace(
        binding, name=str(owner) + binding.name[len(array.name) :]
    )
    renamed.component_object = replace(array, name=str(owner))
    return renamed


class _OptionalArrayKeys(TypedDict, total=False):
    """
    The keys of an ``ArrayItem`` that some arrays have and others do not.

    ``list_touched_arrays`` spreads them between the keys every array has, so
    that each keeps its place in the written records.
    """

    section: bool
    object: str
    object_rank: int
    pointer: bool
    addressed: bool
    owner_checks: list[str]
    characters: CharacterUse


def list_touched_arrays(
    uses: ArrayUses, needed: Collection[str]
) -> list[ArrayItem]:
    """
    List the records of the arrays that host code touches, sorted by resource.

    A replacement that may read old values (``needed``) needs a write.
    The position of the access can also prevent a release (see
    ``write_host_access_block``).

    For a dummy argument ``real(8) :: a(n)`` that the statements assign:

        {
            "name": "a",
            "resource": "argument::a",
            "type": "real",
            "kind": 8,
            "rank": 1,
            "field": False,
            "handed": False,
            "exists": [],
            "access": "write",
        }
    """
    return [
        {
            "name": binding.name,
            "resource": root,
            "type": binding.dtype,
            "kind": binding.kind,
            # A field of the elements of an array of derived type stands strided
            # through that array.
            # An array that is a component of one object stands as any array
            # does.
            "rank": binding.rank,
            "field": "element_field" in binding.attributes,
            # All the code does with the array is pass it whole to routines.
            "handed": root not in uses.elsewhere,
            # Handed as a section: only a routine with entries sees to it.
            **(
                _OptionalArrayKeys(section=True)
                if root in uses.sections and root not in uses.elsewhere
                else _OptionalArrayKeys()
            ),
            # What must hold for the array to exist when the statements start:
            # for a field of the elements of an array of derived type, of that
            # array, and through an associate name, of the array it stands for.
            **(
                _OptionalArrayKeys(object=binding.component_object.name)
                if "element_field" in binding.attributes
                else _OptionalArrayKeys(object=uses.objects[root])
                if root in uses.objects
                else _OptionalArrayKeys()
            ),
            **(
                _OptionalArrayKeys(object_rank=binding.component_object.rank)
                if "element_field" in binding.attributes
                and binding.component_object.rank > 1
                else _OptionalArrayKeys()
            ),
            **(
                _OptionalArrayKeys(
                    owner_checks=[
                        f"{inquiry}({binding.component_object.name})"
                        for attr, inquiry in reversed(EXISTS.items())
                        if attr in binding.component_object.attributes
                    ]
                )
                if "dynamic_owner" in binding.attributes
                else _OptionalArrayKeys()
            ),
            "exists": sorted(
                EXISTS[name]
                for name in _find_owner(binding).attributes
                if name in EXISTS
            ),
            **(
                _OptionalArrayKeys(pointer=True)
                if root in uses.pointers
                else _OptionalArrayKeys()
            ),
            **(
                _OptionalArrayKeys(addressed=True)
                if root in uses.addressed
                else _OptionalArrayKeys()
            ),
            **(
                _OptionalArrayKeys(characters=characters)
                if (characters := classify_characters(binding))
                else _OptionalArrayKeys()
            ),
            "access": "release"
            if root in uses.released and root not in needed
            else "write"
            if root in uses.written or root in uses.released
            else "read",
        }
        for root, binding in sorted(uses.arrays.items())
    ]
