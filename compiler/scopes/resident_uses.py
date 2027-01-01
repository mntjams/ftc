"""
What statements do with arrays: which they name, read, change, release and hand
to routines.

The export asks this of nests, to bind what an entry needs, and of host
statements, to say which arrays the host must hold current values of.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Data_Ref,
    Name,
    Pointer_Assignment_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_arguments
from compiler.frontend.changed_references import ChangeKind
from compiler.frontend.control_flow import (
    INPUT_OUTPUT_STATEMENTS,
    Answer,
    UnknownPart,
)
from compiler.frontend.resolver import Declared
from compiler.frontend.syntax import (
    find_part,
    get_assignment_target,
    get_condition,
    get_conditional_statement,
    get_parent,
    get_pointer_target,
    kind_of,
    list_actual_arguments,
    list_associations,
    list_reference_parts,
    unwrap_substring,
    walk_ancestors,
    walk_nodes,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import find_known_access
from compiler.scopes.resident_arguments import stands_in_place
from compiler.scopes.resident_calls import (
    bind_actuals,
    calls_pure_scalar_function,
    find_routine,
    list_call_sites,
    may_change_actual,
    resolve_assignment,
)
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_parts import is_one_index
from compiler.scopes.resident_records import (
    ArrayItem,
    StatementForm,
    TableField,
)
from compiler.scopes.resident_references import (
    ANY_TYPE,
    FieldUse,
    Reference,
    find_origin,
    has_attribute,
    is_kept_type,
    read_reference,
    read_type_fields,
    read_variable,
)
from compiler.source_analysis.associate_names import (
    find_leading_name,
)
from compiler.source_analysis.callees import (
    INTRINSIC,
    INTRINSIC_ROUTINES,
    Callee,
)
from compiler.source_analysis.component_bindings import (
    ComponentAccess,
    Member,
    find_member,
    find_source_scope,
)
from compiler.source_analysis.evaluations import Between
from compiler.source_analysis.names import list_entry_specifications
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.source_analysis.statement_effects import (
    ReadKind,
    VariableChange,
    VariableRead,
    describe,
)
from compiler.source_analysis.syntax_queries import (
    CONSTRUCT_HEADERS,
    DERIVED_TYPE,
    EXISTS,
    OPAQUE,
    REENTRANT,
    SPECIFICATION_EXPRESSIONS,
    UNRESOLVED,
    is_dummy_resource,
    list_subscripts_of,
    write_text_of,
)

# The types of a field of elements that statements reach through the lists of a
# table.
_LIST_FIELD = re.compile(r"(real|integer|logical|double)")

# What names a variable, or a part of one.
_DESIGNATORS = frozenset(
    {
        "Array_Section",
        "Data_Pointer_Object",
        "Data_Ref",
        "Intrinsic_Function_Reference",
        "Intrinsic_Name",
        "Name",
        "Part_Ref",
        "Proc_Component_Ref",
        "Substring",
    }
)


# Own statement list: ADR 0003 counts output among the plain statements.
_TRANSFERS = INPUT_OUTPUT_STATEMENTS - {"Write_Stmt", "Print_Stmt"}


def build_statement_form(nodes: Sequence[Base]) -> StatementForm:
    """
    Build the record of the shape of host statements.

    Generated host access around the statements has to know it. ``kind`` is the
    kind of a single statement, ``group`` for the statements that open the parts
    of one construct, and ``statements`` for several whole statements. A
    one-line IF comes with its ``condition`` and its ``action``, so that the
    access for the action can go inside the condition.

    For ``if (n > 0) return``:

        {"kind": "If_Stmt", "condition": "n > 0", "action": "RETURN"}
    """
    if len(nodes) > 1:
        opens = any(kind_of(node) in CONSTRUCT_HEADERS for node in nodes)
        return {"kind": "group" if opens else "statements"}

    (node,) = nodes
    if kind_of(node) != "If_Stmt":
        return {"kind": kind_of(node)}
    return {
        "kind": "If_Stmt",
        "condition": write_text_of(get_condition(node)),
        "action": write_text_of(get_conditional_statement(node)),
    }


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
        if (
            isinstance(access, ComponentAccess)
            and "element_field" in access.binding.attributes
        ):
            fields[access.binding.root] = access
    return fields


class ListChosenInside(CompilationError):
    """
    The statements choose the list they use themselves: a loop of theirs goes
    from list to list.
    """


def check_lists_as_bound(
    fields: Mapping[str, ComponentAccess],
    nests: Between,
    written: Collection[str],
) -> None:
    """
    Check that one binding covers each list of a table's element the nests use.

    ``fields`` are the element fields that the nests use
    (``collect_structure_fields``), ``nests`` tells what they change, and
    ``written`` are the resources they write.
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

    changed = {change.name for change in nests.list_changes()}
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

    # Those of which a call gets storage, whole or in part, such as ``w`` and
    # ``a`` of ``call fill(w, a(2), 2 * b)``: an Entry may keep it then.
    given: set[str]

    # What the statements may change or free, even conditionally, and what they
    # may change other than by handing it to a routine.
    written: set[str]
    written_here: set[str]
    released: set[str]

    # The references that the statements store into, and the actual arguments
    # that a routine may change, by identity: ``points(k)%ip(2)%c`` of
    # ``read (10, *) points(k)%ip(2)%c``.
    changed: set[int]

    # Those that an associate name stands for, which a block ahead of the
    # construct may not know.
    renamed: set[str]

    # What they reach beside the arrays, and what the objects hold beside them
    # that they only hand to a routine.
    fields: FieldUse
    handed_fields: FieldUse

    # The components of which a call gets storage, by the types that declare
    # them, as with ``call fill(cells(k)%w)``.
    given_fields: set[str]

    # Whether a call may run a routine that the sources do not show.
    unseen: bool = False

    # Whether such a routine may run an Entry.
    may_launch: bool = False

    # Whether the statements read or change what a pointer component points at.
    points: bool = False

    # Whether the statements use an array that the sources do not show, or that
    # the bounds of a called routine read under the name of a dummy argument.
    reads_unnamed: bool = False

    # Whether the statements themselves change what no array names.
    changes_unnamed: bool = False

    # Whether a call gets storage through a pointer component.
    given_points: bool = False

    # A scalar or a view of another type may overlap a kept array.
    uses_shared_storage: bool = False

    # Arrays that the bounds of called routines read, by resource.
    on_entry: Mapping[str, Binding] = MappingProxyType({})

    # MOVE_ALLOC statements: the array that gives its storage, and the other.
    moves: tuple[tuple[str, str], ...] = ()

    # Whether one that reads input, or opens, asks or places a file, names an
    # array.
    # WRITE and PRINT are plain statements, and these are not (see ADR 0003).
    transfers: bool = False


def _acts_before_routine(dummy: Binding | None) -> bool:
    """
    Tell whether a call uses an argument before the routine can ask for it.

    VALUE makes a copy, and INTENT(OUT) deallocates an allocatable array or
    component.
    """
    if dummy is None:
        return False
    passing = dummy.passing
    return passing.is_value or (
        not passing.may_read()
        and (
            "allocatable" in dummy.attributes
            or DERIVED_TYPE.fullmatch(dummy.dtype) is not None
        )
    )


class _ArrayUses:
    """
    The uses of arrays in statements of one routine, as the shared answer about
    statements lists them (see ``statement_effects``).
    """

    def __init__(
        self,
        facts: ExportFacts,
        routine: Routine,
        nodes: Sequence[Base],
    ) -> None:
        self.facts, self.analysis, self.routine = facts, facts.analysis, routine
        self.nodes = nodes
        self.arrays: dict[str, Binding] = {}
        self.calls: set[str] = set()
        self.elsewhere: set[str] = set()
        self.given: set[str] = set()
        self.written: set[str] = set()
        self.written_here: set[str] = set()
        self.released: set[str] = set()
        self.changed: set[int] = set()
        self.renamed: set[str] = set()
        self.fields = self.handed_fields = FieldUse()
        self.given_fields: set[str] = set()
        self.on_entry: dict[str, Binding] = {}
        self.moves: list[tuple[str, str]] = []
        self.unseen = self.may_launch = self.uses_shared_storage = False
        self.points = self.given_points = False
        self.reads_unnamed = self.changes_unnamed = False
        self.transfers = False

        # The fields that statements reach through the lists of a table, which
        # get their access where the statements stand.
        self.listed = find_table_uses(
            self.analysis, routine, nodes, ()
        ).references

        # The actual arguments that every possible target sees to itself, and
        # those that no value of is read.
        self.passed: set[int] = set()
        self.moved: set[int] = set()

        # The references and operations that run a routine.
        self.called: set[int] = set()

        # Targets of defined assignments handled as calls.
        self.defined_assignment_targets: set[int] = set()

    def note_reference(
        self,
        reference: Base,
        *,
        passed: bool = False,
        written: bool = False,
        given: bool = False,
        released: bool = False,
    ) -> Reference:
        """Note the arrays that a reference names, and what becomes of them."""
        if written:
            self.changed.add(id(reference))
        if id(reference) in self.listed:
            # The table is read for its list, whatever becomes of the field.
            reference, written = find_leading_name(reference), False
            found = read_reference(self.facts, self.routine, reference)
            found = found._replace(fields=FieldUse())
        else:
            found = read_reference(self.facts, self.routine, reference)

        self._add_reference(found, passed=passed, written=written)
        roots = {array.root for array in found.arrays}
        if roots:
            self._note_transfer(reference)
        if released:
            self.released |= roots
        if given:
            self.given |= roots
            self.given_points = self.given_points or found.points_at_array
            self.given_fields |= {found.origin} if found.origin else set()
        return found

    def _add_reference(
        self, found: Reference, *, passed: bool, written: bool
    ) -> None:
        """Add what a reference names to what the statements use."""
        roots = {array.root for array in found.arrays}
        self.arrays |= {array.root: array for array in found.arrays}
        self.uses_shared_storage = self.uses_shared_storage or found.shared
        if found.renamed:
            self.renamed |= roots
        if written:
            self.written |= roots
            if not passed:
                self.written_here |= roots
        if passed:
            # A callee has no name for what an object shares with the elements
            # of an array, where the object may be one.
            shared = FieldUse(spread=found.fields.spread)
            self.handed_fields = self.handed_fields.join(
                found.fields._replace(spread=frozenset())
            )
            self.fields = self.fields.join(shared)
            if written and shared != FieldUse():
                self.changes_unnamed = True
            return
        self.elsewhere |= roots
        self.fields = self.fields.join(found.fields)
        self.points = self.points or found.points
        self.reads_unnamed = self.reads_unnamed or found.unknown
        if written and (
            found.fields != FieldUse() or found.points or found.unknown
        ):
            self.changes_unnamed = True

    def _note_transfer(self, name: Base) -> None:
        """Note a name in a statement that is no plain one."""
        self.transfers = self.transfers or any(
            kind_of(node) in _TRANSFERS
            for node in (name, *walk_ancestors(name))
        )

    def _is_element(self, value: Base, found: Reference) -> bool:
        """Tell whether an argument is one element of an array of objects."""
        return (
            kind_of(value) == "Part_Ref"
            and len(found.arrays) == 1
            and bool(DERIVED_TYPE.fullmatch(found.arrays[0].dtype))
            and all(
                is_one_index(self.facts, self.routine, index)
                for index in list_subscripts_of(value)
            )
        )

    def _note_argument(
        self, value: Base, dummies: list[Binding | None], *, seen: bool
    ) -> None:
        """
        Note what the possible targets of a call do with an argument.

        A routine with Host access of its own sees to the arrays that it is
        handed whole. ``dummies`` has None for a target that is not known.
        """
        found = read_reference(self.facts, self.routine, value)
        seen = seen and not any(map(_acts_before_routine, dummies))
        if seen and self._is_element(value, found):
            # The routine asks for the arrays that the element holds.
            # It does not find a copy that an Entry has of a field of all
            # elements.
            for array in found.arrays:
                self.arrays[array.root] = array
                self.elsewhere.add(array.root)
                if any(map(may_change_actual, dummies)):
                    self.written.add(array.root)
                    self.written_here.add(array.root)
            self.handed_fields = self.handed_fields.join(found.fields)
            self.passed.add(id(value))
            return

        # No Entry keeps the arrays of a view of another type, and the routine
        # asks for nothing under one.
        views = any(
            "pointer" in array.attributes and not is_kept_type(array.dtype)
            for array in found.arrays
        ) or any(
            dummy is not None
            and dummy.rank
            and dummy.dtype != ANY_TYPE
            and not is_kept_type(dummy.dtype)
            for dummy in dummies
        )

        # A scalar Dummy argument sees only the value of an element.
        scalar = [
            dummy is not None
            and not (
                dummy.rank
                or "pointer" in dummy.attributes
                or DERIVED_TYPE.fullmatch(dummy.dtype)
                or dummy.dtype == ANY_TYPE
            )
            for dummy in dummies
        ]
        if (
            seen
            and not (any(scalar) or views)
            and all(
                stands_in_place(self.facts, self.routine, value, dummy)
                for dummy in dummies
            )
        ):
            self.passed.add(id(value))
        self.note_reference(
            value,
            passed=id(value) in self.passed,
            written=any(map(may_change_actual, dummies)),
            # A copy of its own, such as of ``points%x``, is no storage of it.
            given=any(
                dummy is None
                or not single
                and stands_in_place(self.facts, self.routine, value, dummy)
                for dummy, single in zip(dummies, scalar, strict=True)
            ),
        )

    def _note_move(self, call: Base) -> bool:
        """
        Note the intrinsic ``MOVE_ALLOC(from, to)``, False for another form.

        It hands over the allocation of ``from`` without reading its values,
        and frees what ``to`` held.
        """
        given = {
            name: value
            for value, name in pair_arguments(
                INTRINSIC_ROUTINES["move_alloc"].dummies,
                list_actual_arguments(call),
            ).actuals
            if name is not None
        }
        source, target = given.get("from"), given.get("to")
        if source is None or target is None:
            return False

        self.moved |= {id(source), id(target)}

        # With STAT, a failure can leave ``to`` in use.
        reports = [given[name] for name in ("stat", "errmsg") if name in given]
        kept = bool(reports)
        for report in reports:
            self.note_reference(report, written=True)
        freed = self.note_reference(target, written=kept, released=not kept)
        moved = read_reference(self.facts, self.routine, source)
        self.given_fields |= {moved.origin} if moved.origin else set()
        self.moves += [
            (array.root, each.root)
            for array in moved.arrays
            for each in freed.arrays
        ]
        return True

    def _note_call(self, site: CallSite) -> None:
        """Note the effects of every possible target, including unknown ones."""
        if kind_of(site.node) == "Assignment_Stmt":
            assignment = resolve_assignment(self.facts, self.routine, site)
            if assignment is None:
                return
            site = assignment
            if site.call.actuals:
                self.defined_assignment_targets.add(
                    id(get_assignment_target(site.node))
                )
        call = site.call
        found = call.callees
        if (
            found.routines == (Callee(INTRINSIC + "move_alloc"),)
            and not found.reason
            and not found.outside
            and self._note_move(site.node)
        ):
            return

        self.calls.update(self.facts.callbacks.get(id(site.node), ()))
        self.calls.update(site.list_source_targets())
        if found.reason:
            # Even a PURE callback can read module data.
            self.unseen = True
            launches = not calls_pure_scalar_function(
                self.analysis, self.routine, site
            )
            self.may_launch = self.may_launch or launches

            # An unknown target can run an Entry and then read its result.
            # Publishing alone would leave that Entry active.
            if call.receiver is not None or (
                self.facts.unguarded_reentry and launches
            ):
                self.calls.add(REENTRANT)
        if found.reason or found.outside:
            self.calls.add(UNRESOLVED)

        self._note_arguments(site)

    def _note_arguments(self, site: CallSite) -> None:
        """Note what the possible targets do with the arguments of a call."""
        call, found = site.call, site.call.callees
        given: dict[int, list[Binding | None]] = {}
        values: dict[int, Base] = {}

        def note(value: Base, dummy: Binding | None) -> None:
            values[id(value)] = value
            given.setdefault(id(value), []).append(dummy)

        # An unknown target may be a **Dummy argument** or a pointer, whose own
        # interface gives the keywords.
        unseen = bool(found.reason or found.outside)
        keywords = unseen and any(
            kind_of(item) == "Actual_Arg_Spec"
            for item in site.list_written_arguments()
        )
        for target in (*((None,) if unseen else ()), *found.routines):
            callee = None
            if target is not None and not target.routine.startswith(INTRINSIC):
                callee = find_routine(self.analysis, target.routine)
                if callee is not None:
                    reads = read_entry_reads(self.facts, callee)
                    self.calls |= reads.calls
                    self.on_entry |= reads.arrays
                    self.reads_unnamed = self.reads_unnamed or reads.unknown
            for actual in bind_actuals(
                callee, site.list_written_arguments(), target
            ):
                note(actual.value, None if keywords else actual.dummy)
            if call.receiver is not None and (
                target is None or target.passed is not None
            ):
                note(
                    call.receiver,
                    callee.scope.bindings.get(target.passed)
                    if callee is not None
                    and target is not None
                    and target.passed is not None
                    else None,
                )

        # An intrinsic routine has no Host access of its own.
        seen = not any(
            target.routine.startswith(INTRINSIC) for target in found.routines
        )
        for key, value in values.items():
            if (
                kind_of(unwrap_substring(value)) not in _DESIGNATORS
                or id(value) in self.called
            ):
                continue
            if (
                not call.actuals
                and call.receiver is not value
                or kind_of(value) == "Intrinsic_Function_Reference"
            ):
                # The operands of an operation that may be a defined one, and
                # elements of an array that is named like an intrinsic.
                self.note_reference(
                    value,
                    given=True,
                    written=any(map(may_change_actual, given[key])),
                )
                continue
            self._note_argument(value, given[key], seen=seen)
            if found.outside:
                # **Outside code** can follow the pointers of an object.
                handed = read_reference(self.facts, self.routine, value)
                self.points = self.points or handed.holds_pointers

    def _note_change(self, change: VariableChange) -> None:
        """Note a variable that the statements themselves change."""
        reference, kind = change.at, change.kind
        if id(reference) in self.moved:
            return
        if kind is ChangeKind.HAND:
            # An assignment may be the intrinsic one after all.
            statement = get_parent(reference)
            if kind_of(statement) != "Assignment_Stmt" or (
                get_assignment_target(statement) is not reference
            ):
                return
            kind = ChangeKind.STORE
        if kind_of(reference) not in _DESIGNATORS:
            self._note_group_object(change, written=True)
            return
        if kind is ChangeKind.STORE:
            if id(reference) not in self.defined_assignment_targets:
                self.note_reference(reference, written=True)
                self._note_shared_scalar(change.name, reference, written=True)
            return
        if kind is ChangeKind.ASSOCIATE:
            # A pointer that gets another target changes no array.
            return

        if kind is ChangeKind.DEALLOCATE:
            # With STAT, a failure can leave the array in use.
            at = get_parent(reference)
            while kind_of(at) != "Deallocate_Stmt":
                at = get_parent(at)
            released = (
                kind_of(reference) == "Name"
                and find_part(at, "Dealloc_Opt_List") is None
            )
            self.note_reference(
                reference, written=not released, released=released
            )

        # The elements of ``tab`` change where ``tab(k)%p`` gets storage, or
        # loses it.
        if kind_of(reference) == "Data_Ref":
            lead = find_leading_name(reference)
            first = list_reference_parts(reference)[0]
            if kind_of(first) == "Part_Ref":
                self.note_reference(lead, written=True)

    def scan(self) -> None:
        """Note what the statements do with arrays."""
        for node in walk_nodes(self.nodes):
            ending = self.facts.ending_arrays.get(id(node))
            if ending is not None:
                roots = {array.root for array in ending.arrays}
                self.arrays |= {array.root: array for array in ending.arrays}
                self.elsewhere |= roots
                self.released |= roots
                self.written |= ending.needed
                self.written_here |= ending.needed
                self.fields = self.fields.join(FieldUse(ending.inside))

        # Control only passes the last statement of a routine.
        nodes = [node for node in self.nodes if not _ends_routine(node)]
        if not nodes:
            return

        effects = describe(nodes, self.facts.get_routine_scopes(self.routine))
        if isinstance(effects.calls, UnknownPart):
            self.calls |= {OPAQUE, REENTRANT}
            self.may_launch = True
            return
        if isinstance(effects.reads, UnknownPart) or isinstance(
            effects.changes, UnknownPart
        ):
            self.calls.add(OPAQUE)

        sites = [
            site
            for node in nodes
            for site in list_call_sites(self.facts, self.routine, node)
        ]
        self.called = {id(site.node) for site in sites}
        for site in sites:
            self._note_call(site)
        for change in _list_known(effects.changes):
            self._note_change(change)

        # A variable is read where a statement uses the associate name or the
        # pointer that stands for it.
        named = {
            id(item.selector)
            for node in walk_nodes(nodes)
            if kind_of(node) in {"Associate_Stmt", "Select_Type_Stmt"}
            for item in list_associations(node)
        } | {
            id(get_pointer_target(node))
            for node in walk_nodes(nodes, Pointer_Assignment_Stmt)
        }
        for read in _list_known(effects.reads):
            if (
                read.kind is ReadKind.VALUE
                and not {id(read.at), id(unwrap_substring(read.at))}
                & (self.passed | self.moved | self.called | named)
                and not self.facts.associated_names & {id(read.at)}
            ):
                self._note_read(read)

    def _note_read(self, read: VariableRead) -> None:
        """Note a variable whose value the statements may read."""
        if kind_of(read.at) not in _DESIGNATORS:
            self._note_group_object(read, written=False)
            return

        self.note_reference(read.at)
        self._note_shared_scalar(read.name, read.at, written=False)

    def _note_group_object(
        self, found: VariableRead | VariableChange, *, written: bool
    ) -> None:
        """Note an object of a namelist group, which only the group names."""
        scope = find_source_scope(self.analysis, found.at, self.routine.scope)
        binding = self.analysis.find_variable(scope, found.name)
        if not isinstance(binding, Binding):
            self.calls.add(OPAQUE)
            return
        self._add_reference(
            read_variable(self.facts, scope, binding),
            passed=False,
            written=written,
        )

        # Only READ changes the objects of a group.
        self.transfers = self.transfers or written

    def _note_shared_scalar(
        self, name: str, at: Base, *, written: bool
    ) -> None:
        """
        Note a variable that an EQUIVALENCE statement gives other storage, also
        an implicitly typed one, which has no binding.
        """
        scopes = self.facts.get_routine_scopes(self.routine)
        found = scopes.find_declaration(name, at)
        if isinstance(found, Declared) and (
            found.name
            in scopes.names.modules.read_declaring(found).equivalenced
        ):
            self.uses_shared_storage = True
            self.changes_unnamed = self.changes_unnamed or written

    def build_uses(self) -> ArrayUses:
        named = set(self.arrays)
        return ArrayUses(
            arrays=self.arrays,
            calls=self.calls,
            elsewhere=self.elsewhere,
            given=self.given,
            written=self.written & named,
            written_here=self.written_here & named,
            released=self.released & named,
            changed=self.changed,
            renamed=self.renamed,
            fields=self.fields,
            handed_fields=self.handed_fields,
            given_fields=self.given_fields,
            points=self.points,
            given_points=self.given_points,
            reads_unnamed=self.reads_unnamed,
            changes_unnamed=self.changes_unnamed,
            unseen=self.unseen,
            may_launch=self.may_launch,
            uses_shared_storage=self.uses_shared_storage,
            on_entry=self.on_entry,
            moves=tuple(self.moves),
            transfers=self.transfers,
        )


def _ends_routine(node: Base) -> bool:
    """Tell whether a routine finishes executing before a node, or passes it."""
    kind = kind_of(node)
    return kind == "Contains_Stmt" or kind.startswith("End_")


def _list_known[T](answer: Answer[T]) -> tuple[T, ...]:
    """List what an answer tells, nothing where it is unknown."""
    return () if isinstance(answer, UnknownPart) else answer


def list_entry_expressions(scope: Base) -> list[Base]:
    """Bounds and lengths evaluated on entry to a Routine or BLOCK."""
    return [
        item
        for part in list_entry_specifications(scope)
        for item in walk_nodes(part)
        if kind_of(item) in SPECIFICATION_EXPRESSIONS
    ]


class EntryReads(NamedTuple):
    """What the bounds of a routine read before it can ask for an array."""

    # Module arrays, and those of a host routine, by resource.
    arrays: dict[str, Binding]

    # The functions that the bounds call.
    calls: frozenset[str]

    # Whether they read what only the caller can name, such as ``w`` of
    # ``real :: t(int(w(1)))`` for a **Dummy argument** ``w``.
    unknown: bool


def read_entry_reads(facts: ExportFacts, callee: Routine) -> EntryReads:
    """Read what the bounds of a routine need, which its caller has to ask."""

    def find_reads() -> EntryReads:
        nodes = list_entry_expressions(callee.scope.node)
        effects = describe(nodes, facts.get_routine_scopes(callee))
        sites = [
            site
            for node in nodes
            for site in list_call_sites(facts, callee, node)
        ]
        arrays: dict[str, Binding] = {}
        unknown = isinstance(effects.reads, UnknownPart) or any(
            site.call.callees.reason for site in sites
        )
        for read in _list_known(effects.reads):
            if read.kind is ReadKind.INQUIRY:
                continue
            found = read_reference(facts, callee, read.at)
            unknown = (
                unknown
                or found._replace(arrays=(), origin=None) != Reference()
                or any(is_dummy_resource(each.root) for each in found.arrays)
            )
            arrays |= {
                each.root: each
                for each in found.arrays
                if not is_dummy_resource(each.root)
            }
        calls = [name for site in sites for name in site.list_source_targets()]
        return EntryReads(arrays, frozenset(calls), unknown)

    return facts.answers("entry reads", (callee.scope.node,), find_reads)


def collect_array_uses(
    facts: ExportFacts,
    routine: Routine,
    nodes: Sequence[Base],
) -> ArrayUses:
    """
    Collect what the statements ``nodes`` of a routine do with arrays.

    The result has the arrays they name, the routines they call, and the arrays
    that are used outside a call. A whole array handed to an array Dummy
    argument is the callee's business, and so is a part that stands in memory
    as an array of its own (see ``is_whole_part``). Any other section or an
    expression of it is evaluated here, so it counts as a use, like any other
    mention. Asking for an array's bounds or allocation, or allocating it, reads
    none of its values.

    The arrays the statements may change are:

    - those that they store into (see ``statement_effects.describe``);
    - an argument of a routine that may change it (see ``may_change_actual``);
    - a component that they deallocate, such as ``flow%u``;
    - ``tab`` where they allocate ``tab(k)%p``.

    Those they release are an array named whole in a DEALLOCATE without STAT,
    what ``to`` of ``MOVE_ALLOC(from, to)`` held, and arrays that end with the
    routine.
    """
    uses = _ArrayUses(facts, routine, nodes)
    uses.scan()
    return uses.build_uses()


def can_name_resource(
    analysis: SourceEffects, scope: Scope, name: str, resource: str
) -> bool:
    """Tell whether Host access can use the same owner as the reference."""
    visible = analysis.find_variable(scope, name.split("%", 1)[0])
    return (
        isinstance(visible, Binding)
        and visible.root == resource.split("%", 1)[0]
    )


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
            table = analysis.find_variable(scope, name)
            if not isinstance(table, Binding) or not table.rank:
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
            if not isinstance(component, Member):
                continue

            list_type, flags, list_rank, defining = component
            if list_rank != 1 or not flags & {"pointer", "allocatable"}:
                continue

            field = find_member(
                analysis, defining, list_type, str(parts[2]).lower()
            )
            if (
                not isinstance(field, Member)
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


class _OptionalArrayKeys(TypedDict, total=False):
    """
    The keys of an ``ArrayItem`` that some arrays have and others do not.
    """

    object: str
    object_rank: int
    origin: str
    fields: list[str]
    given: bool
    read_here: bool
    hidden: bool
    pointer: bool
    target: bool


def describe_array(facts: ExportFacts, binding: Binding) -> _OptionalArrayKeys:
    """Describe what sets an array apart from a plain one."""
    keys = _OptionalArrayKeys()
    if "element_field" in binding.attributes:
        keys["object"] = binding.component_object.name
        if binding.component_object.rank > 1:
            keys["object_rank"] = binding.component_object.rank
    if (origin := find_origin(facts, binding)) is not None:
        keys["origin"] = origin
    elif DERIVED_TYPE.fullmatch(binding.dtype) and binding.declaring_scope:
        fields = read_type_fields(facts, binding.declaring_scope, binding.dtype)
        keys["fields"] = sorted(fields.scalars | fields.arrays)
    if "element_field" not in binding.attributes and has_attribute(
        facts, binding, "pointer"
    ):
        keys["pointer"] = True
    elif has_attribute(facts, binding, "target"):
        keys["target"] = True
    return keys


def list_existence_tests(facts: ExportFacts, binding: Binding) -> list[str]:
    """
    List the inquiries that say whether an array is there, such as
    ``allocated``: of an element field, those of the array that has it.
    """
    owner = (
        binding.component_object
        if "element_field" in binding.attributes
        else binding
    )
    found = {
        inquiry
        for attribute, inquiry in EXISTS.items()
        if attribute in owner.attributes
    }
    if not hasattr(owner, "component_object"):
        # A statement of its own can give the attribute.
        found |= {
            EXISTS[attribute]
            for attribute in ("allocatable", "pointer")
            if has_attribute(facts, owner, attribute)
        }
    return sorted(found)


def list_touched_arrays(
    facts: ExportFacts, uses: ArrayUses, *, single: bool
) -> list[ArrayItem]:
    """
    List the records of the arrays that host code touches, sorted by resource.

    Only a ``single`` statement releases an array: several may still read it.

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
    found: list[ArrayItem] = []
    for root, binding in sorted(uses.arrays.items()):
        keys = describe_array(facts, binding)
        if root in uses.given:
            keys["given"] = True
        if root in uses.renamed:
            keys["hidden"] = True
        if root in uses.written - uses.written_here:
            keys["read_here"] = True
        found.append(
            {
                "name": binding.name,
                "resource": root,
                "type": binding.dtype,
                "kind": binding.kind,
                # A field of the elements of an array of derived type stands
                # strided through that array.
                # An array that is a component of one object stands as any array
                # does.
                "rank": binding.rank,
                "field": "element_field" in binding.attributes,
                # All the code does with the array is pass it whole to routines.
                "handed": root not in uses.elsewhere,
                "exists": list_existence_tests(facts, binding),
                "access": "release"
                if single and root in uses.released and root not in uses.written
                else "write"
                if root in uses.written or root in uses.released
                else "read",
                **keys,
            }
        )
    return found
