"""
What one export works out once about the sources and then asks for again and
again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from importlib.resources import files
from typing import TYPE_CHECKING, NamedTuple, cast

from fparser.two.utils import Base, walk

from compiler.frontend.resolver import read_scope_names
from compiler.frontend.syntax import (
    find_parent_past,
    find_part,
    get_actual_value,
    get_array_specs,
    get_module_name,
    get_parent,
    kind_of,
    list_attributes,
    list_children,
    list_declared_names,
    list_operands,
    parse_fortran,
)
from compiler.frontend.uses import read_use_statement
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import (
    INTRINSIC,
    Call,
    Callees,
    DummyRoutine,
    make_value_types,
)
from compiler.source_analysis.change_summaries import CallModel, read_call_model
from compiler.source_analysis.names import list_specific_names
from compiler.source_analysis.source_effects import SourceEffects
from compiler.source_analysis.syntax_queries import (
    DERIVED_TYPE,
    read_resource_owner,
)
from compiler.source_analysis.value_types import ValueTypes

if TYPE_CHECKING:
    from compiler.scopes.resident_addresses import AddressProof
    from compiler.source_analysis.source_effects import Binding, Routine


class CallSite(NamedTuple):
    """A call with its syntax, possible targets and argument association."""

    node: Base
    call: Call

    def list_written_arguments(self) -> Sequence[Base]:
        """Keep argument keywords for binding to the target's dummies."""
        if self.call.implicit_binding:
            return list_operands(self.node)
        return self.call.actuals

    def list_argument_values(
        self, *, include_receiver: bool = False
    ) -> list[Base]:
        """Include the receiver when a target passes it."""
        values = [
            get_actual_value(item) for item in self.list_written_arguments()
        ]
        if (
            include_receiver
            and self.call.receiver is not None
            and any(
                target.passed is not None
                for target in self.call.callees.routines
            )
        ):
            values.append(self.call.receiver)
        return values

    def list_source_targets(self) -> list[str]:
        """List source targets, even where other targets are unknown."""
        return [
            target.routine
            for target in self.call.callees.routines
            if not target.routine.startswith(INTRINSIC)
        ]


class NodeAnswers:
    """
    Answers to questions about nodes of a parse tree, each worked out once.

    The nodes are kept beside the answer about them: an identity is only the
    node's own while the node lives.
    """

    def __init__(self) -> None:
        self._known: dict[
            tuple[str, tuple[int, ...]], tuple[tuple[Base, ...], object]
        ] = {}

    def __call__[T](
        self, question: str, nodes: Sequence[Base], answer: Callable[[], T]
    ) -> T:
        """
        Answer ``question`` about ``nodes``.

        ``answer`` works the answer out and is called the first time only.
        """
        key = question, tuple(id(node) for node in nodes)
        if key not in self._known:
            self._known[key] = (tuple(nodes), answer())
        return cast(T, self._known[key][1])


@dataclass
class ExportFacts:
    """
    The analysis of the sources of one export, with the answers that are kept
    once they are worked out.

    Each answer is filled in by the function that works it out.
    """

    analysis: SourceEffects

    outside_code: Sequence[str] = ()

    # An Opaque call may reach an unguarded caller of an Entry.
    unguarded_reentry: bool = False

    # By statement identity, the arrays whose storage ends there.
    ending_arrays: dict[int, list[Binding]] = field(default_factory=dict)

    # By call identity, callbacks that Outside code may run.
    callbacks: dict[int, set[str]] = field(default_factory=dict)

    # By outermost routine: the arrays of which it hands parts on
    # (``resident_parts.find_handed_parts``).
    handed_parts: dict[str, set[str]] = field(default_factory=dict)

    # Callback collection uses direct sites to avoid recursive resolution.
    direct_sites: dict[str, list[CallSite]] = field(default_factory=dict)

    # Sites after adding known callback targets and checking generic calls.
    resolved_sites: dict[str, list[CallSite]] = field(default_factory=dict)

    # The callees that calls provably hand objects by their C addresses.
    # See ``resident_addresses.get_address_proof``.
    address_proof: AddressProof | None = None

    # The names in C_F_POINTER calls of the pointers that stand for those
    # objects (``resident_addresses.bind_objects``).
    associated_names: set[int] = field(default_factory=set)

    given: dict[DummyRoutine, Callees] | None = None
    complete_callbacks: set[DummyRoutine] = field(default_factory=set)

    # What a call may reach (``resident_calls.list_callees``) and what a loop is
    # (``resident_loops``).
    answers: NodeAnswers = field(default_factory=NodeAnswers)

    _model: CallModel | None = field(default=None, init=False)

    def get_call_model(self) -> CallModel:
        """Read the scopes and call targets of the prepared sources once."""
        if self._model is not None:
            return self._model
        texts, trees = self.analysis.texts, self.analysis.trees
        # Direct device clients import the runtime's types and C interfaces.
        # An erroneous publication here would invalidate live device handles.
        if "fort_scoped_memory" not in self.analysis.modules and any(
            read_use_statement(node).module == "fort_scoped_memory"
            for tree in trees
            for node in walk(tree)
            if kind_of(node) == "Use_Stmt"
        ):
            interface = (
                files("compiler.runtime")
                .joinpath("scoped_memory.f90")
                .read_text()
            )
            texts = (*texts, interface)
            trees = [*trees, parse_fortran(interface)]
        self._model = read_call_model(texts, trees, self.outside_code)
        return self._model

    def get_routine_scopes(self, routine: Routine) -> Scopes:
        """Look up the scopes of a source Routine in the call model."""
        return self.get_call_model().scopes[routine.qualified]

    def make_value_types(self, routine: Routine) -> ValueTypes:
        """Make the inference of value types in a source Routine."""
        return make_value_types(
            self.get_routine_scopes(routine), self.get_call_model().routines
        )

    def shares_storage(self, binding: Binding) -> bool:
        """Tell whether an EQUIVALENCE statement lists a variable."""
        owner = getattr(binding, "component_object", binding)
        scope = owner.declaring_scope
        if scope is None:
            return False

        declared = self.get_call_model().modules.read_scope(scope.node)
        return read_resource_owner(owner.root) in declared.equivalenced

    @cached_property
    def may_assign_integer(self) -> bool:
        """Tell whether a defined assignment can take INTEGER on its right."""
        # A reference like obj%f(i) can be a function or an array element.
        # Rule out an INTEGER operand only when every assignment in the
        # sources excludes it, across all scopes and USE associations.
        for spec in self.analysis.assignment_specs:
            names = _list_assignment_routines(spec)
            if not names:
                return True

            for name in names:
                routine = self.analysis.routines.get(name)
                if routine is None or len(routine.arguments) != 2:
                    return True

                _, rhs = routine.arguments
                dummy = routine.scope.bindings.get(rhs)
                if dummy is None:
                    return True
                if dummy.dtype in {"real", "complex", "logical", "character"}:
                    continue

                derived = DERIVED_TYPE.fullmatch(dummy.dtype)
                if not derived or not self.analysis.derived_types.resolve(
                    routine.scope, derived[1]
                ):
                    return True
        return not self.analysis.assignment_specs

    @cached_property
    def assigned_pointers(self) -> set[str]:
        """
        List the last names of the pointers that pointer assignments of the
        sources associate (``_collect_assigned_pointers``).
        """
        return _collect_assigned_pointers(self.analysis)

    @cached_property
    def routine_pointers(self) -> set[str]:
        """
        List the names of the pointers at routines of the sources
        (``_collect_routine_pointers``).
        """
        return _collect_routine_pointers(self.analysis)


def _collect_assigned_pointers(analysis: SourceEffects) -> set[str]:
    """
    Collect the last names of the pointers that pointer assignments of the
    sources associate: ``a`` for ``hp%a => xis``, ``p`` for ``p => xis``.

    A pointer that no pointer assignment names is associated only by ALLOCATE
    or by ``c_f_pointer``: it points at storage of its own or at C memory, not
    into an array that entries keep.
    """
    return {
        str(
            [
                part
                for part in (
                    statement.items[0].items
                    if kind_of(statement.items[0]) == "Data_Pointer_Object"
                    else (statement.items[0],)
                )
                if kind_of(part) == "Name"
            ][-1]
        ).lower()
        for scope in (
            *analysis.modules.values(),
            *(routine.scope for routine in analysis.routines.values()),
        )
        for statement in walk(scope.node)
        if kind_of(statement) == "Pointer_Assignment_Stmt"
    }


def list_routine_pointers(analysis: SourceEffects, node: Base) -> set[str]:
    """Find names declared both callable and POINTER in one scope."""
    pointers: set[str] = set()
    external: set[str] = set()
    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Pointer_Stmt":
            pointers.update(get_array_specs(statement))
        elif kind in {"Procedure_Declaration_Stmt", "Type_Declaration_Stmt"}:
            attributes = {item.lower() for item in list_attributes(statement)}
            if "pointer" in attributes:
                pointers.update(list_declared_names(statement))
            if "external" in attributes:
                external.update(list_declared_names(statement))

    if not pointers:
        return set()

    # The resolver recognizes routines named in separate statements
    # and interface bodies.
    names = read_scope_names(node)
    return pointers & (external | names.not_variables)


def _collect_routine_pointers(analysis: SourceEffects) -> set[str]:
    """Collect pointers at routines including those declared inside BLOCKs."""
    return {
        name
        for scope in (
            *analysis.modules.values(),
            *(routine.scope for routine in analysis.routines.values()),
        )
        for part in walk(scope.node)
        if kind_of(part) == "Specification_Part"
        for name in list_routine_pointers(analysis, get_parent(part))
    }


def _list_assignment_routines(spec: Base) -> list[str]:
    """List assignment Routines of one module, or none if unresolved."""
    statement = get_parent(spec)
    if kind_of(statement) != "Interface_Stmt":
        return []

    block = get_parent(statement)
    owner = find_parent_past(block, {"Specification_Part"})
    if owner is None or kind_of(owner) != "Module":
        return []

    # An interface body can name an external Routine or another module's
    # binding, even when the name matches a Routine in this module.
    if any(
        kind_of(item)
        not in {
            "Interface_Stmt",
            "End_Interface_Stmt",
            "Procedure_Stmt",
            "Comment",
        }
        for item in list_children(block)
    ):
        return []

    module = get_module_name(owner)
    return [f"{module}::{name}" for name in list_specific_names(block)]
