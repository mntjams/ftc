"""What statements do with arrays: which they name, read, change, release and hand to procedures.

The export asks this of nests, to bind what an entry needs, and of host
statements, to say which arrays the host must hold current values of.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Assignment_Stmt,
    Association,
    Call_Stmt,
    Data_Ref,
    Deallocate_Stmt,
    Function_Reference,
    Name,
    Nonlabel_Do_Stmt,
    Part_Ref,
    Read_Stmt,
    Structure_Constructor,
)
from fparser.two.utils import Base, walk

from compiler.frontend.call_bindings import called_procedure
from compiler.frontend.component_bindings import (
    ComponentAccess,
    array_components,
    declaring_type,
    member_of,
)
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import ancestors, children_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.numerical import known_access
from compiler.scopes.resident_calls import (
    bound_targets,
    given_procedures,
    may_be_ours,
    object_type,
    procedure_of,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_parts import one_index, whole_part
from compiler.scopes.resident_records import (
    ArrayItem,
    StatementForm,
    TableField,
)
from compiler.scopes.resident_syntax import (
    CONSTRUCT_HEADERS,
    DERIVED_TYPE,
    EXISTS,
    FUNCTION_NAMES,
    LEAVING,
    OPAQUE,
    UNRESOLVED,
    allocation_shapes,
    inquired_arguments,
    other_names,
    subscripts_of,
    text_of,
)

# The types of a field of elements that statements reach through the lists of a table, and of a numeric component.
_LIST_FIELD = re.compile(r"(real|integer|logical|double)")
_NUMERIC_COMPONENT = re.compile(r"(real|integer|logical|double|complex)")


def _takes_sections(dummy: Binding) -> bool:
    """Whether a dummy takes an array section where it stands: one of assumed shape that need not be contiguous."""
    return (
        bool(dummy.rank)
        and not dummy.attributes & {"contiguous", "pointer", "allocatable"}
        and all(
            kind_of(axis) == "Assumed_Shape_Spec" for axis in dummy.shape_nodes
        )
    )


def _section(analysis: SourceEffects, scope: Scope, reference: Base) -> bool:
    """Whether a reference is a section that stands in memory as it is: of triplets and single indices only.

    A vector subscript makes a copy.
    """
    subscripts = subscripts_of(reference)
    return any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts
    ) and all(
        kind_of(item) == "Subscript_Triplet" or one_index(analysis, scope, item)
        for item in subscripts
    )


def statement_form(nodes: Sequence[Base]) -> StatementForm:
    """What generated host access around host statements has to know about their shape.

    ``kind`` is the kind of a single statement, ``group`` for the statements
    that open the parts of one construct, and ``statements`` for several
    whole statements. A one-line IF comes with its ``condition``, the names
    in it and its ``action``, so that the access can go inside the condition.
    ``leaves`` says that control can leave from inside (RETURN, GOTO, EXIT
    ...), past whatever follows.
    """
    several = (
        "group"
        if any(kind_of(node) in CONSTRUCT_HEADERS for node in nodes)
        else "statements"
    )
    form: StatementForm = {
        "kind": kind_of(nodes[0]) if len(nodes) == 1 else several,
        "leaves": any(
            kind_of(item) in LEAVING for node in nodes for item in walk(node)
        ),
    }
    if form["kind"] == "If_Stmt":
        condition, action = nodes[0].items[0], nodes[0].items[1]
        form.update(
            condition=text_of(condition),
            action=text_of(action),
            condition_names=sorted(
                {str(name).lower() for name in walk(condition, Name)}
            ),
        )
    return form


def structure_fields(
    analysis: SourceEffects, scope: Scope, node: Base | Sequence[Base]
) -> dict[str, ComponentAccess]:
    """The element fields of arrays of derived type that ``node`` reads or writes, by resource."""
    fields: dict[str, ComponentAccess] = {}
    for reference in walk(node, Data_Ref):
        access = known_access(analysis, scope, reference)
        if access is not None and "element_field" in access.binding.attributes:
            fields[access.binding.root] = access
    return fields


class ListChosenInside(CompilationError):
    """The statements choose the list they use themselves: a loop of theirs goes from list to list."""


def lists_as_bound(
    fields: Mapping[str, ComponentAccess],
    nodes: Sequence[Base],
    written: Collection[str],
) -> None:
    """Refuse nests that use the list of a table's element in a way one binding of the list does not cover.

    ``fields`` are the element fields that the nests use (``structure_fields``).
    ``table(i, j)%list`` is bound as the array it is when the entry is
    called. The nests must leave ``i`` and ``j`` as they are, or they would go
    on to another list. And the list may be an array that is also known by a
    name of its own, or the list of another element: a field that the nests
    write could be one they also use under another of these names, so where
    they use a field through a list and the same field of the same type in
    another way, they write neither.
    """
    lists = {
        resource: access
        for resource, access in fields.items()
        if "list" in access.root_binding.attributes
    }
    if not lists:
        return
    changed = {
        str(statement.items[1].items[1][0]).lower()
        for node in nodes
        for statement in walk(node, Nonlabel_Do_Stmt)
        if statement.items[1] is not None
        and statement.items[1].items[1] is not None
    }
    changed |= {
        str(statement.items[0]).lower()
        for node in nodes
        for statement in walk(node, Assignment_Stmt)
        if kind_of(statement.items[0]) == "Name"
    }
    changed |= {
        str(name).lower()
        for node in nodes
        for call in walk(node, Call_Stmt)
        for name in walk(call, Name)
    }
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
    """What statements do with arrays (see ``array_uses``)."""

    # The arrays the statements name, by resource, each under the name the source gives it there.
    arrays: dict[str, Binding]
    # The procedures they call; ``OPAQUE`` and ``UNRESOLVED`` stand among them for what is not known.
    calls: set[str]
    # The arrays that are used outside a call: other than as a whole array handed to a procedure.
    elsewhere: set[str]
    # The arrays the statements may change, and those they deallocate.
    written: set[str]
    released: set[str]
    # The arrays handed to a procedure as a section that a dummy of assumed shape takes where it stands: only a
    # procedure with entries sees to such a part (a followed one asks for its dummy, which is no array it keeps).
    sections: set[str]


class _ArrayUses:
    """The uses of arrays in statements of one procedure, gathered statement by statement."""

    def __init__(self, facts: ExportFacts, routine: Routine) -> None:
        self.facts, self.analysis, self.routine = facts, facts.analysis, routine
        self.arrays: dict[str, Binding] = {}
        self.calls: set[str] = set()
        self.elsewhere: set[str] = set()
        self.written: set[str] = set()
        self.released: set[str] = set()
        # The names that are whole arrays handed to a procedure, by identity.
        self.passed: set[int] = set()
        # Of those, the names of arrays handed as sections (see ``whole_arguments``).
        self.sectioned: set[int] = set()
        self.sections: set[str] = set()
        # The names of the statement at hand that are components or keywords: a component or a keyword may be
        # spelled like an array of the scope; it is not that array.
        self.others: set[int] = set()
        # The names that are no use of the array they name, by identity.
        self.moved: set[int] = set()

    def binding_of(self, name: Base) -> Binding | None:
        """What a name of the procedure stands for, an associate name for the array it is associated with."""
        binding = self.analysis._binding(self.routine.scope, name)
        if (
            binding is None
            and kind_of(name) == "Name"
            and (array := associated_array(self.analysis, self.routine, name))
            is not None
        ):
            return spelled_binding(array, name)
        return binding

    def held_by(self, name: Base) -> list[Binding]:
        """The arrays that an object of derived type holds, where ``name`` names the object as a whole.

        ``call average%add(current, weight)`` hands every array of
        ``current`` on, and ``current = other`` sets them all. A name that
        only says whose component is meant, as in ``current%energy(k)``,
        names that component.
        """
        scope = self.routine.scope
        binding = self.binding_of(name) if id(name) not in self.others else None
        parent = getattr(name, "parent", None)
        if (
            binding is None
            or binding.rank
            or DERIVED_TYPE.fullmatch(str(binding.dtype).lower()) is None
            or kind_of(parent) == "Data_Ref"
            and parent.items[0] is name
            or kind_of(parent) == "Procedure_Designator"
        ):
            return []
        return array_components(self.analysis, scope, binding, scope)

    def named(self, node: Base) -> set[str]:
        """The arrays that the names in ``node`` name or hold."""
        found = (
            self.binding_of(name)
            for name in walk(node, Name)
            if id(name) not in self.others
        )
        return {
            binding.root
            for binding in found
            if binding is not None and binding.rank
        } | {
            binding.root
            for name in walk(node, Name)
            for binding in self.held_by(name)
        }

    def component(self, reference: Base) -> set[str]:
        """The component array that a reference such as ``flow%u(i)`` names, as a set of at most one root."""
        access = known_access(self.analysis, self.routine.scope, reference)
        return (
            {access.binding.root}
            if access is not None and access.binding.rank
            else set()
        )

    def may_write(
        self, procedure: str | None, arguments: Base | None, first: int = 0
    ) -> None:
        """Note the arrays among the actual arguments that the called procedure may change.

        ``first`` is the position of the first actual argument among the dummies: one
        where the object of a type-bound call is passed ahead of them.
        """
        for value, dummy in _associated(
            procedure_of(self.analysis, procedure), arguments, first
        ):
            if dummy is None or dummy.intent != "in":
                self.written.update(self.named(value) | self.component(value))

    def whole_arguments(
        self, arguments: Base | None, procedure: str | None = None
    ) -> None:
        """Note the actual arguments that ``procedure`` is handed as they stand in memory.

        Those are whole arrays, parts that stand in memory as arrays, and
        sections that a dummy of assumed shape takes where they stand: with
        no copy made at the call, the procedure sees to them as it sees to an
        array (an entry binds them, or the domain gives them back first). An
        array component of an object (``profiles%flux``) stands in memory as
        an array does, and counts as one.
        """
        analysis = self.analysis
        for value, dummy in _associated(
            procedure_of(analysis, procedure), arguments
        ):
            if kind_of(value) == "Name":
                self.passed.add(id(value))
                continue
            # The node that names the array, and the part of it the argument is, if it is one.
            if (
                kind_of(value) == "Part_Ref"
                and kind_of(value.items[0]) == "Name"
            ):
                named, part, binding = (
                    value.items[0],
                    value,
                    analysis._binding(self.routine.scope, value.items[0]),
                )
            elif (
                kind_of(value) == "Data_Ref"
                and (binding := self._held_array(value)) is not None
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
            if whole_part(analysis, self.routine.scope, binding, part):
                self.passed.add(id(named))
            elif (
                binding is not None
                and binding.rank
                and dummy is not None
                and _takes_sections(dummy)
                and _section(analysis, self.routine.scope, part)
            ):
                self.passed.add(id(named))
                self.sectioned.add(id(named))

    def _held_array(self, reference: Base) -> Binding | None:
        """The array component of one object that a reference such as ``profiles%flux(2:n)`` names, if it does."""
        access = known_access(self.analysis, self.routine.scope, reference)
        if (
            access is None
            or not access.binding.rank
            or getattr(access.root_binding, "rank", 0)
        ):
            return None
        return access.binding

    def _moves_allocation(self, call: Base) -> bool:
        """Whether a CALL is the intrinsic ``MOVE_ALLOC(from, to)`` of two whole arrays, which it then notes.

        Either may be an array component of an object, named whole.
        """
        if str(
            call.items[0]
        ).lower() != "move_alloc" or self.analysis._candidates(
            self.routine.scope, call.items[0]
        ):
            return False
        given = {
            (
                str(item.items[0]).lower()
                if kind_of(item) == "Actual_Arg_Spec"
                else ("from", "to")[place]
            ): (item.items[1] if kind_of(item) == "Actual_Arg_Spec" else item)
            for place, item in enumerate(children_of(call.items[1])[:2])
        }
        if not (
            self._whole(given.get("from")) and self._whole(given.get("to"))
        ):
            return False
        self.moved.add(id(given["from"]))
        self.released.update(
            self.named(given["to"]) | self.component(given["to"])
        )
        return True

    def _whole(self, node: Base | None) -> bool:
        """Whether a node names an array whole: by its name, or as a component of one object (``faces%flux``)."""
        return (
            kind_of(node) == "Name"
            or kind_of(node) == "Data_Ref"
            and kind_of(node.items[-1]) == "Name"
            and self._held_array(node) is not None
        )

    def _call_in(self, call: Base) -> None:
        """Note what one CALL statement reaches and may change."""
        analysis, routine = self.analysis, self.routine
        if self._moves_allocation(call):
            return
        if kind_of(call.items[0]) == "Procedure_Designator":
            self.whole_arguments(call.items[1])
            self._bound_call(call.items[0], call.items[1])
            return
        try:
            procedure = called_procedure(
                analysis, routine.scope, call
            ).qualified
            self.calls.add(procedure)
        except CompilationError:
            procedure = None
        self.whole_arguments(call.items[1], procedure)
        if procedure is None:
            candidates = analysis._candidates(routine.scope, call.items[0])
            given = given_procedures(
                self.facts, routine, str(call.items[0]).lower()
            )
            if given:
                # Through a dummy procedure: each procedure that a call of this one gives it.
                self.calls.update(given)
                for item in given:
                    self.may_write(item, call.items[1])
                return
            self.calls.update(candidates or (UNRESOLVED,))
            if not candidates and may_be_ours(
                self.facts, routine, str(call.items[0]).lower()
            ):
                self.calls.add(OPAQUE)
        self.may_write(procedure, call.items[1])

    def _bound_call(self, designator: Base, arguments: Base | None) -> None:
        """Note what a call through a type-bound procedure reaches and may change.

        It may reach every procedure bound under the name, if they are known.
        The object is handed to the procedure with all the arrays it holds,
        ahead of the actual arguments, unless the binding passes nothing.
        """
        analysis, routine = self.analysis, self.routine
        targets = bound_targets(
            self.facts,
            object_type(analysis, routine, designator.items[0]),
            str(designator.items[2]).lower(),
        )
        held = self.handed_object(designator.items[0])
        if not targets:
            self.calls.update((UNRESOLVED, OPAQUE))
            self.may_write(None, arguments)
            self.written.update(held)
        for procedure, object_first in targets or ():
            self.calls.add(procedure)
            self.may_write(procedure, arguments, int(object_first))
            callee = procedure_of(analysis, procedure)
            first = (
                callee.scope.bindings.get(callee.arguments[0])
                if callee is not None and callee.arguments
                else None
            )
            if object_first and (first is None or first.intent != "in"):
                self.written.update(held)

    def handed_object(self, name: Base) -> set[str]:
        """The arrays of an object that a type-bound procedure is called through, which it hands to the procedure."""
        binding = (
            self.analysis._binding(self.routine.scope, name)
            if kind_of(name) == "Name"
            else None
        )
        if (
            binding is None
            or binding.rank
            or DERIVED_TYPE.fullmatch(str(binding.dtype).lower()) is None
        ):
            return set()
        held = array_components(
            self.analysis, self.routine.scope, binding, self.routine.scope
        )
        for array in held:
            self.arrays.setdefault(array.root, array)
        return {array.root for array in held}

    def calls_in(self, node: Base) -> None:
        """Note the procedures that the CALL statements and function references of ``node`` reach."""
        analysis, scope = self.analysis, self.routine.scope
        for call in walk(node, Call_Stmt):
            self._call_in(call)
        for reference in walk(node, Function_Reference):
            if kind_of(reference.items[0]) == "Procedure_Designator":
                self.whole_arguments(reference.items[1])
                self._bound_call(reference.items[0], reference.items[1])
        # A reference with arguments reads as an element of an array, one without as the constructor of a type.
        for reference in walk(
            node, (Part_Ref, Function_Reference, Structure_Constructor)
        ):
            if kind_of(reference.items[0]) not in FUNCTION_NAMES:
                continue
            candidates = analysis._candidates(scope, reference.items[0]) or ()
            if (
                len(candidates) == 1
                and candidates[0] in analysis.functions
                and analysis._binding(scope, reference.items[0]) is None
            ):
                self.calls.add(candidates[0])
                self.whole_arguments(reference.items[1], candidates[0])
                self.may_write(candidates[0], reference.items[1])

    def writes_in(self, node: Base) -> None:
        """Note the arrays that ``node`` assigns, reads into and deallocates."""
        for statement in walk(node, Assignment_Stmt):
            target = statement.items[0]
            self.written.update(self.component(target))
            while kind_of(target) in {"Part_Ref", "Data_Ref"}:
                target = target.items[0]
            self.written.update(self.named(target))
        for statement in walk(node, Read_Stmt):
            self.written.update(self.named(statement))
            for reference in walk(statement, Data_Ref):
                self.written.update(self.component(reference))
        for statement in walk(node, Deallocate_Stmt):
            self.released.update(self.named(statement))

    def components_in(self, node: Base, inquired: Collection[int]) -> None:
        """Note the arrays that ``node`` names as components, other than to ask about them."""
        for ref in walk(node, Data_Ref):
            if id(ref) in inquired or id(ref) in self.moved:
                continue
            access = known_access(self.analysis, self.routine.scope, ref)
            if access is None:
                # ``objects%field``: the field of every element, which is the same array as that of one.
                access = _whole_field(self.analysis, self.routine, ref)
                if access is not None:
                    self.moved.add(id(ref.items[0]))
            if (
                access is not None
                and access.binding.rank
                and getattr(access.root_binding, "rank", 0) == 0
            ):
                self.arrays[access.binding.root] = access.binding
                if id(ref) not in self.passed:
                    self.elsewhere.add(access.binding.root)
                elif id(ref) in self.sectioned:
                    self.sections.add(access.binding.root)
            elif (
                access is not None
                and "element_field" in access.binding.attributes
                and "list" in access.root_binding.attributes
            ):
                # Which list it is, the statements decide as they run: see ``through_tables``.
                continue
            elif (
                access is not None
                and "element_field" in access.binding.attributes
            ):
                # One field of the elements of an array of derived type: that field, not the whole array.
                first = ref.items[0]
                owner = (
                    first.items[0] if kind_of(first) == "Part_Ref" else first
                )
                self.arrays[access.binding.root] = spelled_field(
                    access.binding, owner
                )
                self.elsewhere.add(access.binding.root)
                self.moved.add(id(owner))

    def names_in(self, node: Base, inquired: Collection[int]) -> None:
        """Note the arrays that ``node`` names, and those of the objects it names or assigns whole."""
        skipped = {*inquired, *self.moved}
        for name in walk(node, Name):
            binding = self.binding_of(name)
            if (
                binding is not None
                and binding.rank
                and id(name) not in skipped
                and id(name) not in self.others
            ):
                self.arrays[binding.root] = spelled_binding(binding, name)
                if id(name) not in self.passed:
                    self.elsewhere.add(binding.root)
                elif id(name) in self.sectioned:
                    self.sections.add(binding.root)
            for held in self.held_by(name) if id(name) not in skipped else ():
                self.arrays.setdefault(held.root, held)
                if id(name) not in self.passed:
                    self.elsewhere.add(held.root)
        for statement in walk(node, Assignment_Stmt):
            if kind_of(statement.items[0]) == "Name":
                # An object that is assigned whole gets its arrays anew, with whatever shapes the other has.
                self.released.update(
                    binding.root for binding in self.held_by(statement.items[0])
                )

    def scan(self, node: Base) -> None:
        """Note what one statement, or one construct with all it holds, does with arrays."""
        self.others = other_names(node)
        self.calls_in(node)
        self.writes_in(node)
        inquired = inquired_arguments(node) | allocation_shapes(node)
        self.components_in(node, inquired)
        self.names_in(node, inquired)

    def found(self) -> ArrayUses:
        named = set(self.arrays)
        return ArrayUses(
            self.arrays,
            self.calls,
            self.elsewhere,
            self.written & named,
            self.released & named,
            self.sections & named,
        )


def _associated(
    callee: Routine | None, arguments: Base | None, first: int = 0
) -> Iterator[tuple[Base, Binding | None]]:
    """Each actual argument without its keyword, and the dummy of ``callee`` it is associated with where known.

    ``first`` is the position of the first actual argument among the dummies.
    """
    for position, argument in enumerate(children_of(arguments), first):
        if kind_of(argument) == "Actual_Arg_Spec":
            formal, value = str(argument.items[0]).lower(), argument.items[1]
        else:
            formal = (
                callee.arguments[position]
                if callee is not None and position < len(callee.arguments)
                else None
            )
            value = argument
        yield (
            value,
            callee.scope.bindings.get(formal)
            if callee is not None and formal is not None
            else None,
        )


def associated_array(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Binding | None:
    """The array that a name of a procedure stands for as an associate name where it stands; None for another.

    An associate name whose selector is an array, named whole, stands for
    that array in the construct: what the statements there do through the
    name, they do to the array. The innermost construct that associates the
    name is the one it means; its selector may be an associate name itself.
    """
    spelled = str(name).lower()
    inner = name
    for construct in ancestors(name):
        if (
            kind_of(construct) == "Associate_Construct"
            and inner is not construct.content[0]
        ):
            for association in walk(construct.content[0], Association):
                local, _arrow, selector = association.items
                if str(local).lower() != spelled:
                    continue
                if kind_of(selector) != "Name":
                    return None
                binding = analysis._binding(
                    routine.scope, selector
                ) or associated_array(analysis, routine, selector)
                return binding if binding is not None and binding.rank else None
        inner = construct
    return None


def array_uses(
    facts: ExportFacts, routine: Routine, nodes: Sequence[Base]
) -> ArrayUses:
    """The arrays ``nodes`` name, the procedures they call, and the arrays that are used outside a call.

    A whole array that is an actual argument is the called procedure's
    business, and so is a part of one that stands in memory as an array of
    its own (see ``whole_part``). Any other section or an expression of it is
    evaluated here, so it counts as a use, like any other mention. Asking for
    an array's bounds or allocation, or allocating it, reads none of its
    values. The arrays the statements may change are an assignment target,
    input, and an argument of a procedure that does not take it INTENT(IN).

    ``MOVE_ALLOC(from, to)`` touches no value. The allocation of ``from``
    goes on under the other name, with whatever is kept of it, so ``from``
    is no use at all; what ``to`` held before is deallocated.
    """
    uses = _ArrayUses(facts, routine)
    for node in nodes:
        uses.scan(node)
    return uses.found()


class TableUses(NamedTuple):
    """What ``through_tables`` finds."""

    # One record per field, in the order of table, component and field.
    fields: list[TableField]
    # Whether the statements assign one of the fields.
    assigned: bool
    # The references themselves, by identity.
    references: set[int]


def through_tables(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> TableUses:
    """The fields that statements reach through an array component of an element of an array of derived type.

    ``faces(i, j)%points(k)%flux``: each element of ``faces`` has a list of
    points of its own, which a pointer associates with an array or which is
    allocated for it. Such a list is an array of derived type like any
    other, and an entry elsewhere may keep its fields on the device under the
    name of the array it is. ``faces(i, j)%points%flux`` reaches the field of
    every point of the list. Each field's record has the array, its rank, the
    component and whether that is associated or allocated. No hand-over of a
    single array covers an assignment to such a field.
    """
    found: dict[tuple[str, str, str], TableField] = {}
    assigned = False
    references: set[int] = set()
    for node in nodes:
        targets = {
            id(statement.items[0]) for statement in walk(node, Assignment_Stmt)
        }
        for reference in walk(node, Data_Ref):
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
            table = analysis._binding(routine.scope, parts[0].items[0])
            if table is None or not table.rank:
                continue
            component = member_of(
                analysis,
                table.declaring_scope or routine.scope,
                table.dtype,
                str(listed).lower(),
            )
            if component is None:
                continue
            list_type, flags, list_rank, defining = component
            if list_rank != 1 or not flags & {"pointer", "allocatable"}:
                continue
            field = member_of(
                analysis, defining, list_type, str(parts[2]).lower()
            )
            if field is None or field[2] or not _LIST_FIELD.match(field[0]):
                continue
            key = (
                str(parts[0].items[0]).lower(),
                str(listed).lower(),
                str(parts[2]).lower(),
            )
            found[key] = {
                "table": str(parts[0].items[0]),
                "rank": table.rank,
                "component": key[1],
                "field": key[2],
                "exists": "associated" if "pointer" in flags else "allocated",
            }
            assigned = assigned or id(reference) in targets
            references.add(id(reference))
    return TableUses(
        [found[key] for key in sorted(found)], assigned, references
    )


def fields_inside(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    covered: Collection[int] = frozenset(),
) -> list[str]:
    """The fields of elements of arrays of derived type that statements reach in a way no array item records.

    ``box%points(k)%flux``, ``grid(i, j)%flux``, ``faces(i)%points(k)%normal(m)``:
    the elements stand in an array that the statements do not name as one, or
    not as a rank-one array of a name of its own. No access to one array
    covers such a reference. Each field comes as ``type%field``, for whoever
    knows which fields entries keep on the device: under whatever name an
    entry binds a field of that type, the statements may reach it. The
    references in ``covered`` do not count: those through the lists of a
    table (``through_tables``), where the statements get their access to
    them generated where they stand.
    """
    found: set[str] = set()
    for node in nodes:
        for reference in walk(node, Data_Ref):
            if id(reference) in covered:
                continue
            access = known_access(analysis, routine.scope, reference)
            if access is None:
                access = _whole_field(analysis, routine, reference)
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
            ):
                # So it does for an array that is a component of one object.
                continue
            found.update(
                name
                for name, _whole in fields_reached(analysis, routine, reference)
            )
    return sorted(found)


def fields_reached(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> list[tuple[str, bool]]:
    """The numeric components that a reference goes through or ends in, each as ``type%component``.

    With each comes whether it is an array that one object holds
    (``flow%u``), and not a field of the elements of an array of objects
    (``points(k)%flux``). The type of an array that one object holds is the
    one that declares the component, so that a reference through an object
    of a type that extends it says the same; a field of elements goes by the
    type of the elements.
    """
    found: list[tuple[str, bool]] = []
    parts = [
        part.items[0] if kind_of(part) == "Part_Ref" else part
        for part in reference.items
    ]
    owner = (
        analysis._binding(routine.scope, parts[0])
        if kind_of(parts[0]) == "Name"
        else None
    )
    if owner is None:
        return found
    dtype, rank, scope = (
        str(owner.dtype),
        owner.rank,
        owner.declaring_scope or routine.scope,
    )
    for part in parts[1:]:
        member = (
            member_of(analysis, scope, dtype, str(part).lower())
            if kind_of(part) == "Name"
            else None
        )
        if member is None:
            break
        member_type, _flags, member_rank, member_scope = member
        if (rank or member_rank) and _NUMERIC_COMPONENT.match(member_type):
            typename = DERIVED_TYPE.fullmatch(dtype.lower())
            # A field of elements goes by the type of the elements, as the entries that bind one say it.
            declared = (
                typename[1]
                if rank and typename
                else declaring_type(analysis, scope, dtype, str(part).lower())
            )
            if declared is not None and typename:
                found.append((f"{declared}%{str(part).lower()}", not rank))
        dtype, rank, scope = member_type, rank or member_rank, member_scope
    return found


def same_fields(analysis: SourceEffects, access: ComponentAccess) -> list[str]:
    """The fields that the field of a list may be, as the resources an entry or host code names them by.

    A list is an array that a pointer of an element of a table is
    associated with, and that may have a name of its own: any array of the
    list's type, of any procedure or module. What host code does with one of
    them it may do with the list an entry keeps.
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


def _whole_field(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> ComponentAccess | None:
    """What ``objects%field`` accesses, for a rank-one array of derived type and a field of its elements."""
    if len(reference.items) != 2 or any(
        kind_of(item) != "Name" for item in reference.items
    ):
        return None
    binding = analysis._binding(routine.scope, reference.items[0])
    if binding is None or binding.rank != 1:
        return None
    return known_access(
        analysis,
        routine.scope,
        Data_Ref(f"{reference.items[0]}(1) % {reference.items[1]}"),
    )


def spelled_binding(binding: Binding, name: Base) -> Binding:
    """The binding under the name the source gives the array here: a USE may have renamed it."""
    if binding.name.lower() == str(name).lower() or hasattr(
        binding, "component_object"
    ):
        return binding
    return replace(binding, name=str(name))


def spelled_field(binding: Binding, owner: Base) -> Binding:
    """The binding of a field of the elements of an array of derived type, under the name the source gives that
    array here: a USE may have renamed it. ``owner`` is what the reference to the field begins with."""
    array = binding.component_object
    if (
        kind_of(owner) != "Name"
        or "%" in array.name
        or array.name.lower() == str(owner).lower()
    ):
        return binding
    spelled = replace(
        binding, name=str(owner) + binding.name[len(array.name) :]
    )
    spelled.component_object = replace(array, name=str(owner))
    return spelled


def touched_arrays(
    arrays: Mapping[str, Binding],
    written: Collection[str],
    released: Collection[str],
    elsewhere: Collection[str],
    sections: Collection[str] = (),
) -> list[ArrayItem]:
    """The record of each array that host code touches, in the order of the resources."""
    return [
        {
            "name": binding.name,
            "resource": root,
            "type": binding.dtype,
            "kind": binding.kind,
            # A field of the elements of an array of derived type stands strided through that array. An
            # array that is a component of one object stands as any array does.
            "rank": binding.rank,
            "field": "element_field" in binding.attributes,
            # All the code does with the array is pass it whole to procedures.
            "handed": root not in elsewhere,
            # Handed as a section: only a procedure with entries sees to it.
            **(
                {"section": True}
                if root in sections and root not in elsewhere
                else {}
            ),
            # What must hold for the array to exist when the statements start: for a field of the
            # elements of an array of derived type, of that array.
            **(
                {"object": binding.component_object.name}
                if "element_field" in binding.attributes
                else {}
            ),
            "exists": sorted(
                EXISTS[name]
                for name in (
                    binding.component_object
                    if "element_field" in binding.attributes
                    else binding
                ).attributes
                if name in EXISTS
            ),
            "access": "release"
            if root in released
            else "write"
            if root in written
            else "read",
        }
        for root, binding in sorted(arrays.items())
    ]
