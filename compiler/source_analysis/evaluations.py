"""
Whether a pass may evaluate an expression again, or at another place.

A pass that writes out an expression in each iteration, moves it ahead of a
loop or copies it into another **Nest** needs the value that the source's own
evaluation gives. ``Evaluation`` answers that as four questions, each by a name
of its own, since a pass may need only some of them:

- ``find_effect`` -- Does evaluating it do more than give a value?
- ``find_failure`` -- May it fail where the source does not evaluate it?
- ``find_change`` -- May what it reads have changed in between?
- ``find_other_meaning`` -- Do its names mean something else at the new place?

For the condition of

    do i = 1, size(x)
      if (m > 0) then
        if (pick(n) / m > 1) x(i) = 0
      end if
      n = n + 1
    end do

written before the loop, ``pick(n)`` is an effect unless ``pick`` is known to
have none, the division may fail where ``m`` is zero, and the loop changes
``n``.

Each answer is the first ``Obstacle`` found, with its place and its reason, and
None only where the sources show that there is none. What runs in between is a
``Between``, worked out once for many expressions.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.changed_references import ChangeKind
from compiler.frontend.control_flow import UnknownPart
from compiler.frontend.syntax import (
    NodeOrSequence,
    get_actual_value,
    get_operator,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_operands,
    unwrap_parentheses,
    walk_nodes,
)
from compiler.ir.intrinsics import ARRAY_INQUIRIES, MODEL_INQUIRIES
from compiler.source_analysis.associations import Change, Scopes
from compiler.source_analysis.change_summaries import (
    ChangeSummaries,
    FollowedChanges,
    FunctionSummaries,
    find_variable_at,
)
from compiler.source_analysis.names import (
    ELEMENTAL,
    ELEMENTWISE_OPERATIONS,
    Named,
    Reach,
    Variable,
    list_path_parts,
    list_subscripts,
)
from compiler.source_analysis.routines import (
    is_module,
    list_dummy_names,
    list_referenced_names,
)
from compiler.source_analysis.statement_effects import (
    ReadKind,
    VariableChange,
    VariableRead,
    describe,
    may_call,
)
from compiler.source_analysis.syntax_queries import (
    ABSENT,
    Reachable,
    may_share_storage,
    read_storage_family,
)
from compiler.source_analysis.value_types import ValueTypes, means_intrinsic


class Obstacle(NamedTuple):
    """Why an expression may not be evaluated again."""

    # The part of the expression that is in the way.
    node: Base

    # What it does: ``calls a function``.
    reason: str

    def __str__(self) -> str:
        return f"{self.reason}: {self.node}"


@dataclass(frozen=True)
class Evaluation:
    """
    An expression that a pass evaluates once more, or at another place.

    ``scopes`` are those of the **Routine** whose names it has. It may be
    parsed on its own: its names are then the routine's.
    """

    expression: Base
    scopes: Scopes

    # What tells of the functions that the expression calls.
    # Without it, each of them counts as an effect.
    summaries: FunctionSummaries | None = None

    def find_effect(self) -> Obstacle | None:
        """
        Find what evaluating the expression does besides giving a value, or may
        do.

        A function that only computes its result does nothing else. It may read
        what changes in between: ``find_change`` tells.
        """
        calls = describe(self.expression, self.scopes).calls
        if isinstance(calls, UnknownPart):
            return Obstacle(calls.node, calls.reason)
        if not calls or self._functions is not None:
            return None
        return Obstacle(calls[0].node, "may call a function")

    @cached_property
    def _functions(self) -> frozenset[str] | None:
        """The functions called, None where one may do more than compute."""
        if self.summaries is None:
            return None
        return self.summaries.list_repeatable_functions(
            self.expression, self.scopes
        )

    def find_failure(self) -> Obstacle | None:
        """
        Find what may fail where the source does not evaluate the expression.

        An IF or a loop without iterations may keep the source from evaluating
        ``n / m``, ``idx(i)`` or a variable that is not there. What is listed
        here works everywhere: constants, variables that always exist, their
        bounds, and operations on those without a division of integers.
        """
        return self._find_failing(self.expression)

    def _find_failing(self, node: Base) -> Obstacle | None:
        """Find what may fail in a part of the expression."""
        node = unwrap_parentheses(node)
        kind = kind_of(node)
        if kind.endswith("_Literal_Constant") or kind.startswith("Signed_"):
            return None

        if kind in {"Name", "Data_Ref", "Part_Ref"}:
            return self._find_missing(node)

        parts: Iterable[Base]
        if kind in ELEMENTWISE_OPERATIONS or kind == "Level_3_Expr":
            parts = list_operands(node)
            if get_operator(node) in {"/", "**"}:
                # The divisor or the exponent.
                _, last = parts
                if self._may_trap(get_operator(node), last):
                    return Obstacle(node, "may divide by zero")
        elif kind == "Intrinsic_Function_Reference" and means_intrinsic(
            name := get_reference_name(node), node, self.scopes
        ):
            values = list(map(get_actual_value, list_actual_arguments(node)))
            if name in MODEL_INQUIRIES or name in {"present", "allocated"}:
                # They ask for no value, and a variable need not be there.
                return None
            if name not in ELEMENTAL | ARRAY_INQUIRIES:
                return Obstacle(node, "may not work for other values")
            if name in {"mod", "modulo"} and (
                len(values) < 2 or self._may_trap("/", values[1])
            ):
                return Obstacle(node, "may divide by zero")
            parts = values
        else:
            return Obstacle(node, "may not work at another place")
        return next(filter(None, map(self._find_failing, parts)), None)

    def _may_trap(self, operator: str, last: Base) -> bool:
        """
        Tell whether a division by ``last``, or a power of it, may stop the
        program: one of integers by zero does.
        """
        types = ValueTypes(self.scopes)
        found = types.read_type(last, self.expression).intrinsic
        if found is not None and found.base in {"real", "complex"}:
            return False
        value = self.scopes.find_constant_value(last, self.expression)
        return value is None or (value < 0 if operator == "**" else value == 0)

    def _find_missing(self, reference: Base) -> Obstacle | None:
        """
        Find what keeps a reference from naming a variable that always exists.

        Each subscript has to be a constant.
        """
        at, scopes = self.expression, self.scopes
        path = scopes.read_variable_path(reference, at)
        if path is None or scopes.may_name_function(reference, at):
            return Obstacle(reference, "is no variable")

        for part in list_path_parts(reference):
            for subscript in (
                list_subscripts(part) if kind_of(part) == "Part_Ref" else ()
            ):
                if scopes.find_constant_value(subscript, at) is None:
                    return Obstacle(reference, "may be no element of its array")

        found = scopes.find(path[0], at)
        if isinstance(found, Named):
            attributes = (
                None
                if found.located is None
                else found.located.declaration.attributes
            )
            if attributes is None or any(item in attributes for item in ABSENT):
                return Obstacle(reference, "may not be there")
        for end in range(2, len(path) + 1):
            component = scopes.find_component(path[:end], at)
            if component is None or any(
                item in component.attributes for item in ABSENT
            ):
                return Obstacle(reference, "may not be there")
        return None

    def find_change(self, between: Between) -> Obstacle | None:
        """
        Find something that the expression reads and that may have changed,
        itself or through a function that it calls.
        """
        effects = describe(self.expression, self.scopes)
        if isinstance(effects.reads, UnknownPart):
            return Obstacle(effects.reads.node, effects.reads.reason)
        if isinstance(effects.calls, UnknownPart):
            return Obstacle(effects.calls.node, effects.calls.reason)

        # The name of a function is no variable.
        called = {id(call.node) for call in effects.calls}
        for read in effects.reads:
            if id(read.at) in called:
                continue
            reason = between.find_change_of(read, self.scopes)
            if reason is not None:
                return Obstacle(read.at, reason)

        if not effects.calls:
            return None
        first, *_ = effects.calls
        if self._functions is None or self.summaries is None:
            return Obstacle(first.node, "may call a function that reads more")
        reason = between.find_change_seen_by(
            self._functions, self.scopes, self.summaries
        )
        return None if reason is None else Obstacle(first.node, reason)

    def find_other_meaning(self, at: Base) -> Obstacle | None:
        """
        Find a name of the expression that means something else at ``at``.

        ``at`` is the routine's node for a place outside of each construct that
        gives names.
        """
        reads = describe(self.expression, self.scopes).reads
        if isinstance(reads, UnknownPart):
            return Obstacle(reads.node, reads.reason)
        for name, reference, _ in reads:
            if _find_meaning(name, reference, self.scopes) != _find_meaning(
                name, at, self.scopes
            ):
                return Obstacle(reference, "has another meaning there")
        return None


def _find_meaning(name: str, at: Base, scopes: Scopes) -> Hashable:
    """Find what tells apart the variables that a name stands for."""
    associated = scopes.find_associate_name(name, at)
    if associated is not None:
        return id(associated.construct)
    return id(scopes.find_declaring_part(name, at))


class _Sharing(NamedTuple):
    """How other names may stand for the storage that a reference designates."""

    reachable: Reachable
    is_pointer: bool

    # See ``syntax_queries.read_storage_family``.
    # None also where the sources do not show the type.
    family: str | None

    def may_meet(self, other: _Sharing) -> bool:
        """Tell whether both may designate one part of storage."""
        families = {self.family, other.family}
        if len(families) == 2 and None not in families:
            return False
        if self.is_pointer or other.is_pointer:
            return all(
                one.is_pointer or one.reachable.is_target
                for one in (self, other)
            )
        return may_share_storage(self.reachable, other.reachable)


class Between:
    """
    What may change between two evaluations of an expression.

    ``nodes``, a part of the **Routine** of ``scopes``, run in between. A call
    in them may change what it is handed, and any variable that it can reach.
    Two things narrow that:

    - With ``summaries``, the calls are followed.
    - With ``only_helpers``, each call runs a **Helper**, which changes nothing
      but what it is handed. An **Entry** has no other calls.

    ``may_change`` tells whether the call around an **Actual argument** may
    change it. Without it, each call may.
    """

    def __init__(
        self,
        nodes: NodeOrSequence,
        scopes: Scopes,
        *,
        summaries: ChangeSummaries | None = None,
        only_helpers: bool = False,
        may_change: Callable[[Base], bool] | None = None,
    ) -> None:
        self._nodes = nodes
        self._scopes = scopes
        self._summaries = summaries
        self._only_helpers = only_helpers
        self._may_change = may_change

    @cached_property
    def _followed(self) -> FollowedChanges | None:
        """What the nodes may change, their calls followed."""
        if self._summaries is None:
            return None
        found = [
            self._summaries.list_statement_changes(node, self._scopes)
            for node in walk_nodes(self._nodes)
            if kind_of(node).endswith("_Stmt") or kind_of(node) == "Comment"
        ]
        return FollowedChanges(
            frozenset().union(*(each.variables for each in found)),
            any(each.stores_aliased for each in found),
            frozenset().union(*(each.reasons for each in found)),
        )

    @cached_property
    def _runs_unknown(self) -> bool:
        """Whether a call may change what the nodes do not name."""
        if self._followed is not None:
            return bool(self._followed.reasons)
        return not self._only_helpers and may_call(self._nodes, self._scopes)

    @cached_property
    def _changes(self) -> Mapping[Hashable, list[VariableChange]] | UnknownPart:
        """The changes of the variables that the nodes name."""
        changes = describe(self._nodes, self._scopes).changes
        if isinstance(changes, UnknownPart):
            return changes

        found: dict[Hashable, list[VariableChange]] = {}
        for change in changes:
            variable = _identify(
                self._scopes.find_standing_for(change.name, change.at),
                self._scopes,
            )
            if change.kind is ChangeKind.HAND and not (
                # The summaries leave out a variable that ends with its BLOCK.
                self._runs_unknown or not isinstance(variable, Variable)
                if self._followed is not None
                else self._may_change is None or self._may_change(change.at)
            ):
                continue
            found.setdefault(variable, []).append(change)
        return found

    @cached_property
    def _shared(self) -> list[_Sharing]:
        """What the nodes change and another name may stand for."""
        if isinstance(self._changes, UnknownPart):
            return []
        return [
            sharing
            for changes in self._changes.values()
            for change in changes
            if (sharing := _read_sharing(change.at, self._scopes)) is not None
        ]

    @cached_property
    def _inside(self) -> frozenset[int]:
        """The ids of the nodes, and of those in them."""
        return frozenset(map(id, walk_nodes(self._nodes)))

    def find_change_of(self, read: VariableRead, scopes: Scopes) -> str | None:
        """
        Find why a variable that an expression in the routine of ``scopes``
        reads may have changed.
        """
        if self._gives_anew(read.name, read.at, scopes):
            return "stands for something else in between"

        meant = scopes.find_reference(read.name, read.at)
        if not isinstance(meant, Change):
            # The construct around the name took the value of an expression, but
            # a function may have given it a pointer.
            return (
                "may be changed through a pointer"
                if may_call(meant, scopes) and self._may_store()
                else None
            )
        if _is_constant(meant, scopes):
            return None
        if isinstance(self._changes, UnknownPart):
            return f"may change in a statement that {self._changes.reason}"
        if scopes.names.look_at(meant.at).find_exposure(meant.name) is not None:
            return "may change at any time"
        if read.kind is ReadKind.INQUIRY and _has_fixed_bounds(read.at, scopes):
            return None

        variable = _identify(meant, scopes)
        if (
            self._followed is not None
            and variable in self._followed.variables
            or any(
                read.kind is ReadKind.VALUE or _may_resize(change, self._scopes)
                for change in self._changes.get(variable, ())
            )
        ):
            return "changes in between"

        if self._runs_unknown and (
            not isinstance(variable, Variable)
            or scopes.names.find_reach(meant.name) is not Reach.NOTHING
        ):
            return "may be changed by a call"

        sharing = _read_sharing(read.at, scopes)
        if sharing is not None and (
            self._followed.stores_aliased
            if self._followed is not None
            else any(map(sharing.may_meet, self._shared))
        ):
            return "may be changed by another name"
        return None

    def _gives_anew(self, name: str, at: Base, scopes: Scopes) -> bool:
        """Tell whether a construct in between gives a name its meaning."""
        associated = scopes.find_associate_name(name, at)
        giving = (
            scopes.find_declaring_part(name, at)
            if associated is None
            else associated.construct
        )
        return id(giving) in self._inside

    def _may_store(self) -> bool:
        """Tell whether something may change at all."""
        return bool(
            self._runs_unknown
            or self._changes
            or (self._followed is not None and self._followed.variables)
        )

    def find_change_seen_by(
        self,
        functions: Collection[str],
        scopes: Scopes,
        summaries: FunctionSummaries,
    ) -> str | None:
        """
        Find why ``functions``, which an expression of the routine of ``scopes``
        calls, may read something that has changed and that they aren't handed.

        They only compute their results. Each may read any variable of a module
        or a host, and an internal one those of the routine that it names.
        """
        if isinstance(self._changes, UnknownPart):
            return f"may read a change by what {self._changes.reason}"

        routine = scopes.routine.qualified
        changed = set(self._changes)
        if self._followed is not None:
            changed |= self._followed.variables
        if (
            self._runs_unknown
            or self._shared
            or (self._followed is not None and self._followed.stores_aliased)
            or any(
                isinstance(variable, Variable) and variable.scope != routine
                for variable in changed
            )
        ):
            return "calls a function that may read what changes in between"

        own = {
            variable.name
            for variable in changed
            if isinstance(variable, Variable)
        }
        if any(
            called.routine.qualified.startswith(f"{routine}::")
            and not own.isdisjoint(list_referenced_names(called.routine.node))
            for called in summaries.walk_called_scopes(functions)
        ):
            return "calls a function that reads what changes in between"
        return None


def _identify(meant: Change, scopes: Scopes) -> Hashable:
    """
    Identify a variable, whatever names a USE statement gives it.

    A variable that ends with its BLOCK, or that the sources do not show, is
    known by its name there.
    """
    found = find_variable_at(meant.name, meant.at, scopes)
    return (
        found
        if isinstance(found, Variable)
        else (id(scopes.find_declaring_part(*meant)), meant.name)
    )


def _is_constant(meant: Change, scopes: Scopes) -> bool:
    """Tell whether a name is a **Named constant**."""
    found = scopes.find_declaration(*meant)
    if found is None:
        return False
    declared = scopes.names.modules.read_declaring(found).declarations.get(
        found.name
    )
    return declared is not None and "parameter" in declared.attributes


def _has_fixed_bounds(reference: Base, scopes: Scopes) -> bool:
    """
    Tell whether what a reference designates has the same bounds and status
    while its variable exists, as what is neither allocatable nor a pointer.
    """
    path = scopes.read_variable_path(reference, reference)
    if path is None:
        return False
    found = scopes.find(*scopes.find_standing_for(path[0], reference))
    return (
        isinstance(found, Named)
        and found.located is not None
        and all(
            declared is not None
            and not re.search(r"\b(allocatable|pointer)\b", declared.attributes)
            for declared in (
                found.located.declaration,
                *(
                    scopes.find_component(path[:end], reference)
                    for end in range(2, len(path) + 1)
                ),
            )
        )
    )


def _may_resize(change: VariableChange, scopes: Scopes) -> bool:
    """
    Tell whether a change may give a variable other bounds or another status.

    A new value of an element does not, unless it is an object with components
    of its own.
    """
    if change.kind not in {ChangeKind.STORE, ChangeKind.HAND}:
        return True

    found = scopes.find(change.name, change.at)
    return (
        kind_of(change.at) != "Part_Ref"
        or not isinstance(found, Named)
        or found.type_spec is None
        or read_storage_family(found.type_spec) is None
    )


def _read_sharing(reference: Base, scopes: Scopes) -> _Sharing | None:
    """
    Read which other names may stand for what a reference designates.

    None where none can.
    """
    is_pointer = scopes.may_designate_pointer(reference, reference)
    is_target = scopes.may_designate_target(reference, reference)
    if not is_pointer and not is_target:
        return None

    path = scopes.read_variable_path(reference, reference)
    if path is None:
        return _Sharing(Reachable(True, True, True), True, None)

    meant = scopes.find_standing_for(path[0], reference)
    names = scopes.names
    declared = scopes.find_declaration(*meant)
    if len(path) > 1:
        component = scopes.find_component(path, reference)
        type_spec = None if component is None else component.dtype
    else:
        found = scopes.find(*meant)
        type_spec = found.type_spec if isinstance(found, Named) else None
    return _Sharing(
        Reachable(
            is_target,
            is_dummy=declared is None
            or declared.node is None
            or (
                not is_module(declared.node)
                and declared.name in list_dummy_names(declared.node)
            ),
            outlives_call=meant.name not in names.own
            or meant.name in names.dummies
            or names.keeps_value(names.own[meant.name]),
        ),
        is_pointer,
        None if type_spec is None else read_storage_family(type_spec),
    )
