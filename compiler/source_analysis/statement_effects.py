"""
What a statement or an expression reads, changes and calls, and where control
goes from it.

``describe`` answers for any part of a **Routine**: an expression, a statement,
a construct, or several statements.

    call step(a(k), pick(n))

reads ``a``, ``k`` and ``n``, may change ``a`` and ``n``, and calls ``step`` and
``pick``. Each answer lists all that *may* happen. Where the sources or FTC do
not tell, it is an ``UnknownPart``, which is no empty list: it counts as true
and cannot be iterated over, so that whoever asks has to say what it means.

A directive is no statement: ``StatementEffects.directives`` lists those that
the answers leave out. Nor do the answers say what a called **Routine** does to
variables that the statement does not hand it. ``callees.list_calls`` and
``callees.list_hidden_calls`` find the Routines that a call may run.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Comment,
    Intrinsic_Function_Reference,
    Read_Stmt,
    Write_Stmt,
)
from fparser.two.utils import Base

from compiler.frontend.changed_references import (
    ChangeKind,
    get_unit,
    list_changed_references,
    list_reassociated_objects,
)
from compiler.frontend.control_flow import (
    INPUT_OUTPUT_STATEMENTS,
    TRANSFERRING,
    Answer,
    Jump,
    JumpKind,
    UnknownPart,
    list_jumps,
    list_leaving_jumps,
    read_jump_kind,
)
from compiler.frontend.syntax import (
    NodeOrSequence,
    collect_other_names,
    get_actual_value,
    get_call_receiver,
    get_designator,
    get_namelist_group,
    get_parent,
    get_reference_name,
    get_specifier,
    kind_of,
    list_actual_arguments,
    list_children,
    list_reference_parts,
    require_part,
    walk_ancestors,
    walk_nodes,
    walk_parent_pairs,
)
from compiler.source_analysis.associations import Change, Scopes
from compiler.source_analysis.callees import (
    is_internal_file,
    may_finalize,
    may_run_defined_assignment,
    may_run_defined_io,
    may_run_redefined_operator,
)
from compiler.source_analysis.names import CALL_REFERENCES, DEFINED_OPERATIONS
from compiler.source_analysis.syntax_queries import (
    FUNCTION_NAMES,
    collect_allocation_shapes,
    collect_inquired_arguments,
)
from compiler.source_analysis.value_types import (
    ValueTypes,
    means_ieee_function,
    means_intrinsic,
)


class CallKind(Enum):
    """How a part of a statement may run a **Routine**."""

    CALL = "CALL"

    # A reference such as ``f(x)`` or ``o%f(x)`` whose name is no array.
    FUNCTION = "function"

    # A defined operator: ``.twice. k``.
    OPERATOR = "operator"

    # An intrinsic operator or an assignment that an interface gives a Routine:
    # ``f == g`` for a derived type.
    REDEFINITION = "redefinition"

    # An input or output statement whose items may have a derived type, which
    # can give the statement a Routine.
    INPUT_OUTPUT = "input or output"

    # What frees an object whose type may come from a module that the sources
    # do not hold, and may have a finalizer.
    FINALIZATION = "finalization"


class CallPlace(NamedTuple):
    """A part of a statement that may run a **Routine**."""

    # The CALL, reference or operation itself, or the statement.
    node: Base

    kind: CallKind


class ReadKind(Enum):
    """What a statement asks of a variable that it reads."""

    VALUE = "value"

    # Its bounds, kind or status, and no value: ``a`` of ``size(a)``.
    INQUIRY = "inquiry"


class VariableRead(NamedTuple):
    """A variable whose value or properties a statement may read."""

    # In lower case.
    name: str

    # The whole reference, as ``a(i)%x``.
    # Its scopes say what the name means: a name of an ASSOCIATE stands for its
    # selector, and ``f`` of ``f(x)`` may be a function's.
    # For an object of a namelist group, the part that declares the group.
    at: Base

    kind: ReadKind


class VariableChange(NamedTuple):
    """A variable that a statement may change."""

    # As those of a ``VariableRead``.
    name: str
    at: Base

    kind: ChangeKind


# A directive for another tool than FTC.
_DIRECTIVE = re.compile(r"(?i)\s*!\$(?!fort\b)")

# The nodes that may call a Routine by a plain name.
_CALLING_BY_NAME = CALL_REFERENCES | {"Call_Stmt", "Part_Ref"}

# The parts of an expression that take more than the value of a name, besides a
# call.
_SELECTING = frozenset(
    {
        "Part_Ref",
        "Data_Ref",
        "Intrinsic_Function_Reference",
        "Structure_Constructor",
        "Array_Constructor",
    }
)

# What a designator may be the first part of and still name one variable.
_DESIGNATORS = frozenset(
    {
        "Array_Section",
        "Data_Pointer_Object",
        "Data_Ref",
        "Intrinsic_Function_Reference",
        "Part_Ref",
        "Proc_Component_Ref",
        "Substring",
    }
)


def read_called_name(node: object) -> str | None:
    """
    Read the name that a node may call a **Routine** by, as written.

    ``Step`` for ``call Step(x)`` and for ``Step(x)``; None for
    ``call o%step(x)``, for an operator and for a node that calls nothing.
    A reference with arguments may name an array too, and a node without a name
    may still call: ``read_call_kind`` tells.
    """
    if not isinstance(node, Base) or kind_of(node) not in _CALLING_BY_NAME:
        return None
    designator = get_designator(node)
    return str(designator) if kind_of(designator) in FUNCTION_NAMES else None


def read_call_kind(
    node: Base, scopes: Scopes, at: Base | None = None
) -> CallKind | None:
    """
    Read how a node itself may run a **Routine**, None where it cannot.

    What its parts may run is not looked at. ``at`` stands for the node where
    it is no part of the Routine's tree: its scopes give the names a meaning.
    """
    at = node if at is None else at
    explicit = _read_explicit_kind(node, scopes, at)
    if explicit is CallKind.FUNCTION and _runs_none(node, scopes, at):
        return None
    if explicit is not None:
        return explicit

    kind = kind_of(node)
    if may_run_redefined_operator(node, at, scopes) or (
        kind == "Assignment_Stmt" and may_run_defined_assignment(node, scopes)
    ):
        return CallKind.REDEFINITION
    if kind in TRANSFERRING and may_run_defined_io(node, scopes):
        return CallKind.INPUT_OUTPUT
    if may_finalize(node, scopes):
        return CallKind.FINALIZATION
    return None


def _read_explicit_kind(
    node: Base, scopes: Scopes, at: Base
) -> CallKind | None:
    """Read how a node may run a **Routine** that its own text names."""
    kind = kind_of(node)
    if kind == "Call_Stmt":
        return CallKind.CALL
    if kind in DEFINED_OPERATIONS:
        return CallKind.OPERATOR
    return CallKind.FUNCTION if scopes.may_name_function(node, at) else None


def _runs_none(reference: Base, scopes: Scopes, at: Base) -> bool:
    """
    Tell whether what looks like a function reference surely runs no **Routine**
    of the program: a constructor of a derived type, a function of an intrinsic
    IEEE module such as ``ieee_is_nan``, or an intrinsic function that an
    INTRINSIC statement names.
    """
    if kind_of(reference) == "Intrinsic_Function_Reference":
        return means_intrinsic(get_reference_name(reference), at, scopes)
    name = read_called_name(reference)
    return (
        name is not None and means_ieee_function(name.lower(), at, scopes)
    ) or ValueTypes(scopes).find_constructed_type(reference, at) is not None


def is_explicit_call(
    node: Base, scopes: Scopes, at: Base | None = None
) -> bool:
    """
    Tell whether a node is a CALL statement, a function reference or a defined
    operation, whose **Routines** ``callees.list_calls`` finds.

    So is a constructor of a derived type, for which that finds none.
    ``callees.list_hidden_calls`` finds what else a statement runs. ``at`` is as
    in ``read_call_kind``.
    """
    at = node if at is None else at
    return _read_explicit_kind(node, scopes, at) is not None


def list_explicit_calls(
    nodes: NodeOrSequence, scopes: Scopes
) -> Iterator[Base]:
    """
    List the nodes for which ``is_explicit_call`` holds.

    A form that is not known may hold more. ``describe`` tells.
    """
    return (
        node for node in walk_nodes(nodes) if is_explicit_call(node, scopes)
    )


@dataclass(frozen=True)
class StatementEffects:
    """
    What ``nodes`` of the **Routine** of ``scopes`` may do.

    The tree must not change while the answers are in use.
    """

    nodes: NodeOrSequence
    scopes: Scopes

    @cached_property
    def jumps(self) -> Answer[Jump]:
        """
        The statements through which control may go on outside of ``nodes``.
        """
        return list_leaving_jumps(self.nodes)

    @cached_property
    def calls(self) -> Answer[CallPlace]:
        """The parts that may run a **Routine**, in the order of the source."""
        jumps = list_jumps(self.nodes)
        if isinstance(jumps, UnknownPart):
            return jumps
        return tuple(
            CallPlace(node, kind)
            for node in walk_nodes(self.nodes)
            if (kind := read_call_kind(node, self.scopes)) is not None
        )

    @cached_property
    def changes(self) -> Answer[VariableChange]:
        """
        The variables that ``nodes`` name and may change.

        An **Actual argument** is one, whatever its **Dummy argument** says.
        """
        if isinstance(self.calls, UnknownPart):
            return self.calls

        # A routine for the assignment may change the left side in part, or
        # leave it alone.
        defining = {
            id(call.node)
            for call in self.calls
            if kind_of(call.node) == "Assignment_Stmt"
        }
        units = self._map_units()
        found = [
            VariableChange(
                _read_name(reference),
                reference,
                ChangeKind.HAND
                if id(get_parent(reference)) in defining
                else kind,
            )
            for reference, kind in list_changed_references(self.nodes)
            if units.get(id(reference)) is not False
        ]
        for statement in walk_nodes(self.nodes, Read_Stmt):
            objects = self._list_objects(statement)
            if isinstance(objects, UnknownPart):
                return objects
            found += [
                VariableChange(name, at, ChangeKind.STORE)
                for name, at in objects
            ]
        found += [
            VariableChange(_read_name(value), value, ChangeKind.HAND)
            for call in self.calls
            if call.kind in {CallKind.CALL, CallKind.FUNCTION}
            for value in _list_handed(call.node, self.scopes)
        ]
        return tuple(found)

    @cached_property
    def directives(self) -> tuple[Base, ...]:
        """
        The comments that are directives of OpenMP or another tool.

        No other answer holds what they do. ``change_summaries`` reads those of
        OpenMP.
        """
        return tuple(
            comment
            for comment in walk_nodes(self.nodes, Comment)
            if _DIRECTIVE.match(str(comment))
        )

    @cached_property
    def unknown(self) -> tuple[UnknownPart, ...]:
        """All that keeps one of the answers from telling everything."""
        answers = (self.reads, self.changes, self.calls, self.jumps)
        found = {
            id(answer.node): answer
            for answer in answers
            if isinstance(answer, UnknownPart)
        }
        return (
            *found.values(),
            *(UnknownPart(node, "has a directive") for node in self.directives),
        )

    @cached_property
    def reads(self) -> Answer[VariableRead]:
        """
        The variables that ``nodes`` name and whose value or properties they may
        read, in the order of the source.

        A variable that they only give a value is none of them.
        """
        if isinstance(self.calls, UnknownPart):
            return self.calls

        # What a statement only changes.
        # A routine that it runs for a derived type may read it too.
        running = {
            id(call.node)
            for call in self.calls
            if call.kind in {CallKind.REDEFINITION, CallKind.INPUT_OUTPUT}
        }
        units = self._map_units()
        excluded = {
            id(reference)
            for reference, _ in list_changed_references(self.nodes)
            if running.isdisjoint(map(id, walk_ancestors(reference)))
            and units.get(id(reference), True) is True
        }

        # The names of routines and of namelist groups.
        excluded |= {
            id(get_designator(call.node))
            for call in self.calls
            if call.kind is CallKind.CALL
        }
        excluded |= {
            id(value)
            for statement in walk_nodes(self.nodes, (Read_Stmt, Write_Stmt))
            if (group := get_namelist_group(statement)) is not None
            for _, value in map(
                get_specifier,
                list_children(require_part(statement, "Io_Control_Spec_List")),
            )
            if kind_of(value) == "Name" and str(value).lower() == group
        }
        inquired = self._collect_inquired()
        others = collect_other_names(self.nodes)

        found: list[VariableRead] = []
        for node in walk_nodes(self.nodes):
            kind = kind_of(node)
            if kind == "Write_Stmt":
                objects = self._list_objects(node)
                if isinstance(objects, UnknownPart):
                    return objects
                found += [
                    VariableRead(name, at, ReadKind.VALUE)
                    for name, at in objects
                ]

            if (
                kind not in {"Name", "Intrinsic_Name"}
                or id(node) in others
                or (
                    kind == "Intrinsic_Name"
                    and means_intrinsic(str(node).lower(), node, self.scopes)
                )
            ):
                continue

            reference = _widen_to_reference(node)
            if id(reference) in excluded:
                continue
            found.append(
                VariableRead(
                    str(node).lower(),
                    reference,
                    ReadKind.INQUIRY
                    if id(reference) in inquired
                    else ReadKind.VALUE,
                )
            )
        return tuple(found)

    def _map_units(self) -> dict[int, bool | None]:
        """
        Map the unit of each WRITE statement to whether it holds the file, None
        where that is not known.
        """
        return {
            id(unit): is_internal_file(unit, self.scopes)
            for statement in walk_nodes(self.nodes, Write_Stmt)
            for unit in [get_unit(statement)]
        }

    def _list_objects(self, statement: Base) -> Answer[Change]:
        """
        List the objects of the namelist group that a READ or WRITE statement
        transfers, none for any other statement.
        """
        group = get_namelist_group(statement)
        if group is None:
            return ()

        objects = self.scopes.list_namelist_objects(group, statement)
        if objects is None:
            verb = "reads" if kind_of(statement) == "Read_Stmt" else "writes"
            return UnknownPart(
                statement,
                f"{verb} the namelist group {group}, whose objects the sources"
                " do not show",
            )
        at = self.scopes.find_declaring_part(group, statement)
        return tuple(Change(name, at) for name in sorted(objects))

    def _collect_inquired(self) -> set[int]:
        """Collect the ids of the references of which no value is read."""
        inquired = collect_inquired_arguments(self.nodes)
        for statement in walk_nodes(self.nodes, Allocate_Stmt):
            inquired |= collect_allocation_shapes(statement)

        # Where a scope gives the name another meaning, it asks nothing.
        for reference in walk_nodes(self.nodes, Intrinsic_Function_Reference):
            if not means_intrinsic(
                get_reference_name(reference), reference, self.scopes
            ):
                inquired.difference_update(
                    map(id, _list_actual_values(reference))
                )
        return inquired


def is_impure(statement: Base) -> bool:
    """
    Tell whether a routine with the statement is no PURE one, whatever the
    variables and the routines that it names.

    It does input or output, ends the program, or gives a variable other
    storage or a value that lasts.
    """
    return (
        kind_of(statement) in INPUT_OUTPUT_STATEMENTS | {"Data_Stmt"}
        or read_jump_kind(statement) is JumpKind.STOP
        or bool(list_reassociated_objects(statement))
    )


def describe(nodes: NodeOrSequence, scopes: Scopes) -> StatementEffects:
    """
    Describe what parts of the **Routine** of ``scopes`` read, change and call,
    and where control goes from them.

    Each answer is worked out when it is asked for.
    """
    return StatementEffects(nodes, scopes)


def may_call(nodes: NodeOrSequence, scopes: Scopes) -> bool:
    """
    Tell whether parts of the **Routine** of ``scopes`` may run another one.

    They may where they are not known.
    """
    return bool(describe(nodes, scopes).calls)


def reads_only_names(condition: Base, scopes: Scopes) -> bool:
    """
    Tell whether a condition asks only for the values of names: ``n > 1`` does,
    and ``a(i) > 1``, ``size(a) > 1`` and ``ask(n)`` do not.
    """
    return not any(
        kind_of(item) in _SELECTING for item in walk_nodes(condition)
    ) and not may_call(condition, scopes)


def _read_name(reference: Base) -> str:
    """Read the lower-case name that a reference begins with."""
    return str(
        next(
            node
            for node in walk_nodes(reference)
            if kind_of(node) in {"Name", "Intrinsic_Name"}
        )
    ).lower()


def _widen_to_reference(name: Base) -> Base:
    """Widen ``a`` to the whole ``a(i)%x`` that begins with it."""
    reference = name
    for child, parent in walk_parent_pairs(name):
        if kind_of(parent) not in _DESIGNATORS or (
            get_designator(parent) is not child
        ):
            break
        reference = parent
    return reference


def _list_actual_values(reference: Base) -> list[Base]:
    """List the values of the **Actual arguments**, without their keywords."""
    return [get_actual_value(item) for item in list_actual_arguments(reference)]


def _list_handed(call: Base, scopes: Scopes) -> Iterator[Base]:
    """
    List the variables, and the parts of variables, that a CALL or a function
    reference hands its **Routine**, and the object of a type-bound one.

    A value such as ``k + 1`` is none, and neither is ``i`` of ``a(i)``.
    """
    parts = [call]
    if kind_of(call) == "Data_Ref":
        # ``o%f(x)`` without a function's syntax: each part may be the call.
        first, *_ = parts = list_reference_parts(call)
        yield get_designator(first) if kind_of(first) == "Part_Ref" else first
        parts = [part for part in parts if kind_of(part) == "Part_Ref"]
    elif (receiver := get_call_receiver(get_designator(call))) is not None:
        yield receiver

    for part in parts:
        for value in _list_actual_values(part):
            kind = kind_of(value)
            if kind == "Name" or (
                kind in _DESIGNATORS
                and not (
                    kind == "Intrinsic_Function_Reference"
                    and means_intrinsic(
                        get_reference_name(value), value, scopes
                    )
                )
            ):
                yield value
