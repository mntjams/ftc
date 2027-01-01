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
from collections.abc import (
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Forall_Construct_Stmt,
    Forall_Header,
    Label_Do_Stmt,
    Nonlabel_Do_Stmt,
)
from fparser.two.utils import Base

from compiler.frontend.changed_references import ChangeKind
from compiler.frontend.control_flow import UnknownPart
from compiler.frontend.resolver import Declared
from compiler.frontend.syntax import (
    NodeOrSequence,
    get_actual_value,
    get_operator,
    get_parent,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_children,
    list_operands,
    read_index_scope,
    unwrap_parentheses,
    walk_nodes,
    walk_parent_pairs,
)
from compiler.ir.intrinsics import ARRAY_INQUIRIES, MODEL_INQUIRIES
from compiler.source_analysis.associations import (
    Change,
    DeclaredStart,
    Scopes,
    list_loop_variables,
)
from compiler.source_analysis.callees import (
    SourceRoutines,
    find_pure_routine,
    may_change_argument,
)
from compiler.source_analysis.change_summaries import (
    ChangeSummaries,
    FollowedChanges,
    FunctionSummaries,
    find_read_reference,
    find_variable_at,
)
from compiler.source_analysis.names import (
    ELEMENTAL,
    ELEMENTWISE_OPERATIONS,
    Located,
    Named,
    Reach,
    Variable,
    list_path_parts,
)
from compiler.source_analysis.routines import (
    Declaration,
    is_module,
    list_dummy_names,
    list_referenced_names,
)
from compiler.source_analysis.statement_effects import (
    CallPlace,
    ReadKind,
    StatementEffects,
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

# What may hold the header of a FORALL or a DO CONCURRENT, which names indices.
_OPENING_INDICES = (
    Forall_Header,
    Forall_Construct_Stmt,
    Label_Do_Stmt,
    Nonlabel_Do_Stmt,
)


# The reason for a variable that the nodes in between change by its own name.
CHANGED = "changes in between"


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
    # Without it, only one declared PURE is known to have no effect.
    summaries: FunctionSummaries | None = None

    @cached_property
    def _effects(self) -> StatementEffects:
        return describe(self.expression, self.scopes)

    def is_constant(self) -> bool:
        """Tell whether the expression names nothing but constants."""
        effects = self._effects
        return (
            not isinstance(effects.reads, UnknownPart)
            and not effects.calls
            and all(
                _is_constant(Change(read.name, read.at), self.scopes)
                for read in effects.reads
            )
        )

    def reads_only_names(self) -> bool:
        """
        Tell whether the expression asks for the values of names alone: ``n >
        1`` does, and ``a(1) > 1``, ``c%n > 1`` and ``size(a) > 1`` do not.
        """
        reads = self._effects.reads
        return not isinstance(reads, UnknownPart) and all(
            read.kind is ReadKind.VALUE and kind_of(read.at) == "Name"
            for read in reads
        )

    def find_effect(self) -> Obstacle | None:
        """
        Find what evaluating the expression does besides giving a value, or may
        do.

        A function that only computes its result does nothing else, as one
        declared PURE. It may read what changes in between: ``find_change``
        tells.
        """
        calls = self._effects.calls
        if isinstance(calls, UnknownPart):
            return Obstacle(calls.node, calls.reason)
        if self.functions is not None:
            return None
        return next(
            (
                Obstacle(call.node, "may call a function")
                for call in calls
                if not self._runs_pure(call)
            ),
            None,
        )

    def _runs_pure(self, call: CallPlace) -> bool:
        """Tell whether a call surely runs a routine declared PURE."""
        return (
            find_pure_routine(call.node, self.scopes, self.expression)
            is not None
        )

    @cached_property
    def functions(self) -> frozenset[str] | None:
        """
        The functions that the expression calls, and that only compute their
        results.

        None where one may do more.
        """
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
        bounds, and operations on those without a division of integers. A
        function that ``functions`` lists is taken to work where its arguments
        do.
        """
        return self._find_failing(self.expression)

    @cached_property
    def _called(self) -> frozenset[int]:
        """The ids of the parts that call a function."""
        calls = self._effects.calls
        return frozenset(
            ()
            if isinstance(calls, UnknownPart)
            else (id(call.node) for call in calls)
        )

    def _find_failing(self, node: Base) -> Obstacle | None:
        """Find what may fail in a part of the expression."""
        node = unwrap_parentheses(node)
        kind = kind_of(node)
        if kind.endswith("_Literal_Constant") or kind.startswith("Signed_"):
            return None

        if id(node) in self._called:
            # It is known to only compute its result.
            if not self.functions:
                return Obstacle(node, "may call a function that fails")
            values = map(get_actual_value, list_actual_arguments(node))
            return next(filter(None, map(self._find_failing, values)), None)

        if kind in {"Name", "Data_Ref", "Part_Ref"} or (
            kind == "Intrinsic_Function_Reference"
            and not means_intrinsic(get_reference_name(node), node, self.scopes)
        ):
            return self._find_missing(node)

        parts: Iterable[Base]
        if kind in ELEMENTWISE_OPERATIONS or kind == "Level_3_Expr":
            parts = list_operands(node)
            if get_operator(node) in {"/", "**"}:
                # The divisor or the exponent.
                _, last = parts
                if self._may_trap(get_operator(node), last):
                    return Obstacle(node, "may divide by zero")
        elif kind == "Intrinsic_Function_Reference":
            name = get_reference_name(node)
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
        if path is None:
            return Obstacle(reference, "may be no variable")

        if any(
            scopes.find_constant_value(subscript, at) is None
            for part in list_path_parts(reference)
            if kind_of(part) != "Name"
            for subscript in map(get_actual_value, list_actual_arguments(part))
        ):
            return Obstacle(reference, "may be no element of its array")

        # A construct around an associate name has found its variable.
        first = scopes.is_associate_name(path[0], at) or _always_exists(
            path[0], at, scopes
        )
        if not first or not all(
            isinstance(component, Declaration)
            and ABSENT.isdisjoint(re.findall(r"\w+", component.attributes))
            for end in range(2, len(path) + 1)
            for component in (scopes.find_component(path[:end], at),)
        ):
            return Obstacle(reference, "may not be there")
        return None

    def find_change(self, between: Between) -> Obstacle | None:
        """
        Find something that the expression reads and that may have changed,
        itself or through a function that it calls.
        """
        effects = self._effects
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

        return self.find_change_by_functions(between)

    def find_change_by_functions(self, between: Between) -> Obstacle | None:
        """
        Find a function that may read something that has changed and that the
        expression does not hand it.
        """
        calls = self._effects.calls
        if isinstance(calls, UnknownPart):
            return Obstacle(calls.node, calls.reason)
        if not calls:
            return None
        first, *_ = calls
        if self.functions is not None and self.summaries is not None:
            reason = between.find_change_seen_by(
                self.functions, self.scopes, self.summaries
            )
        elif all(map(self._runs_pure, calls)):
            reason = between.find_change_seen_elsewhere()
        else:
            reason = "may call a function that reads more"
        return None if reason is None else Obstacle(first.node, reason)

    def find_other_meaning(self, at: Base) -> Obstacle | None:
        """
        Find a name of the expression that means something else at ``at``.

        ``at`` is the routine's node for a place outside of each construct that
        gives names.
        """
        reads = self._effects.reads
        if isinstance(reads, UnknownPart):
            return Obstacle(reads.node, reads.reason)
        for name, reference, _ in reads:
            if _find_meaning(name, reference, self.scopes) != _find_meaning(
                name, at, self.scopes
            ):
                return Obstacle(reference, "has another meaning there")
        return None

    def find_obstacle_before(self, between: Between) -> Obstacle | None:
        """
        Find what keeps a pass from evaluating the expression once, just before
        ``between`` instead of in it.

        That asks all four questions: a name that a construct in between gives
        anew counts as changed.
        """
        return (
            self.find_effect()
            or self.find_failure()
            or self.find_change(between)
        )


class _Meaning(NamedTuple):
    """What a name stands for at one place."""

    # The ``id`` of what gives the name: a scope, an ASSOCIATE or another
    # construct with names of its own, or an implied DO.
    giving: int

    # Its name there.
    name: str


def _find_meaning(name: str, at: Base, scopes: Scopes) -> _Meaning:
    """
    Find what ``name`` stands for at ``at``.

    The associate name of a whole variable stands for that variable.
    """
    associated = scopes.find_associate_name(name, at)
    giving = (
        scopes.find_declaring_part(name, at)
        if associated is None
        else associated.construct
    )
    for child, above in walk_parent_pairs(at):
        if above is giving or above is get_parent(giving):
            break

        # The bounds of an index read the names around it.
        headers = (
            [(above.items[1], above)]
            if kind_of(above) == "Ac_Implied_Do"
            else [
                (opening, header)
                for opening in list_children(above)
                if isinstance(opening, _OPENING_INDICES)
                for header in walk_nodes(opening, Forall_Header)
            ]
        )
        for opening, header in headers:
            indices = map(str, read_index_scope(header).indices)
            if opening is not child and name in map(str.lower, indices):
                return _Meaning(id(above), name)

    declared = scopes.find_declaration(name, at)
    if not isinstance(declared, Declared):
        return _Meaning(id(giving), name)
    resolver = scopes.names.modules.resolver
    return _Meaning(id(resolver.find_declaring_node(declared)), declared.name)


class _Sharing(NamedTuple):
    """How other names may stand for the storage that a reference designates."""

    # See ``_identify``.
    variable: Hashable

    # Whether it goes through a component that is a pointer.
    by_component: bool

    reachable: Reachable
    is_pointer: bool

    # See ``syntax_queries.read_storage_family``.
    # None also where the sources do not show the type.
    family: str | None

    def may_meet(self, other: _Sharing) -> bool:
        """Tell whether both may designate one part of storage."""
        # ``_may_affect`` tells apart the components of one variable.
        if self.variable == other.variable and not (
            self.by_component or other.by_component
        ):
            return False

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
    That of a routine declared PURE changes only what its INTENT says. One of
    these narrows other calls:

    - With ``summaries``, the calls are followed.
    - With ``pure``, each calls a function that changes nothing.
    - With ``helpers``, the routines of the sources, each call runs a
      **Helper**. It changes nothing but what it is handed and may change by
      its INTENT. An **Entry** has no other calls.
    """

    def __init__(
        self,
        nodes: NodeOrSequence,
        scopes: Scopes,
        *,
        summaries: ChangeSummaries | None = None,
        helpers: SourceRoutines | None = None,
        pure: bool = False,
    ) -> None:
        self._nodes = nodes
        self._scopes = scopes
        self._summaries = summaries
        self._helpers = helpers
        self._pure = pure

    @cached_property
    def _followed(self) -> FollowedChanges | None:
        """What the nodes may change, their calls followed."""
        return self._follow(
            node
            for node in walk_nodes(self._nodes)
            if kind_of(node).endswith("_Stmt") or kind_of(node) == "Comment"
        )

    @cached_property
    def _followed_calls(self) -> FollowedChanges | None:
        """What may change by a call, or by a directive."""
        return self._follow(
            node
            for node in walk_nodes(self._nodes)
            if kind_of(node) == "Comment"
            or kind_of(node).endswith("_Stmt")
            and may_call(node, self._scopes)
        )

    def _follow(self, statements: Iterable[Base]) -> FollowedChanges | None:
        """Join what the summaries say of statements."""
        if self._summaries is None:
            return None
        found = [
            self._summaries.list_statement_changes(statement, self._scopes)
            for statement in statements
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
        if self._helpers is not None or self._pure:
            return False
        calls = describe(self._nodes, self._scopes).calls
        return isinstance(calls, UnknownPart) or any(
            find_pure_routine(call.node, self._scopes) is None for call in calls
        )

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
            if change.kind is ChangeKind.HAND and not self._may_hand_back(
                change, variable
            ):
                continue
            found.setdefault(variable, []).append(change)
        return found

    def _may_hand_back(
        self, change: VariableChange, variable: Hashable
    ) -> bool:
        """Tell whether a call may change a variable that it is handed."""
        if self._followed is not None:
            # The summaries leave out a variable that ends with its BLOCK.
            return self._runs_unknown or not isinstance(variable, Variable)
        return not self._pure and may_change_argument(
            change.at, self._scopes, self._helpers
        )

    @cached_property
    def _shared(self) -> list[_Sharing]:
        """What the nodes change and another name may stand for."""
        if isinstance(self._changes, UnknownPart):
            return []
        return [
            sharing
            for changes in self._changes.values()
            for change in changes
            if (sharing := _read_sharing(change.at, self._scopes, change.at))
            is not None
        ]

    def list_changes(self) -> list[VariableChange]:
        """
        List the variables that the nodes name and may change, without an
        **Actual argument** that its call leaves alone.

        Raises ``ValueError`` where the nodes do not tell.
        """
        if isinstance(self._changes, UnknownPart):
            raise ValueError(f"a statement {self._changes}")
        return [change for group in self._changes.values() for change in group]

    @cached_property
    def _counting(self) -> set[Hashable]:
        """
        The variables of the loops around the nodes, which nothing may change
        while the loops run.
        """
        scopes = self._scopes
        first = next(walk_nodes(self._nodes), None)
        counted = (
            []
            if first is None
            else list_loop_variables(first, scopes.routine.node)
        )
        return {
            _identify(scopes.find_standing_for(str(name).lower(), name), scopes)
            for name in counted
        }

    @cached_property
    def _inside(self) -> frozenset[int]:
        """The ids of the nodes, and of those in them."""
        return frozenset(map(id, walk_nodes(self._nodes)))

    @cached_property
    def _stores_aliased(self) -> bool:
        """Whether the nodes may change what a pointer may reach."""
        if self._followed is not None:
            return self._followed.stores_aliased
        return bool(self._shared)

    def find_change_of(
        self, read: VariableRead, scopes: Scopes, at: Base | None = None
    ) -> str | None:
        """
        Find why a variable that an expression in the routine of ``scopes``
        reads may have changed.

        ``at`` stands for the place of an expression that was parsed on its own.
        """
        at = read.at if at is None else at
        if _find_meaning(read.name, at, scopes).giving in self._inside:
            return "stands for something else in between"

        meant = find_read_reference(read.name, at, scopes)
        if meant is None:
            return None
        if not isinstance(meant, Change):
            return (
                "may be changed through a pointer"
                if (self._stores_aliased or self._runs_unknown)
                and (
                    self._summaries is None
                    or self._summaries.may_return_pointer(meant, scopes)
                )
                else None
            )
        variable = _identify(meant, scopes)
        if _is_constant(meant, scopes) or variable in self._counting:
            return None
        if isinstance(self._changes, UnknownPart):
            return f"may change in a statement that {self._changes.reason}"
        if scopes.names.look_at(meant.at).find_exposure(meant.name) is not None:
            return "may change at any time"
        if read.kind is ReadKind.INQUIRY and _has_fixed_bounds(
            read.at, scopes, at
        ):
            return None

        components = _read_components(read.at, scopes, at)
        if (
            self._followed_calls is not None
            and variable in self._followed_calls.variables
            or any(
                _may_affect(change, self._scopes, components, read.kind)
                for change in self._changes.get(variable, ())
            )
        ):
            return CHANGED

        if self._runs_unknown and (
            not isinstance(variable, Variable)
            or scopes.names.find_reach(meant.name) is not Reach.NOTHING
        ):
            return "may be changed by a call"

        sharing = _read_sharing(read.at, scopes, at)
        if sharing is not None and (
            self._stores_aliased
            if self._followed is not None
            else any(map(sharing.may_meet, self._shared))
        ):
            return "may be changed by another name"
        return None

    def find_change_seen_elsewhere(self) -> str | None:
        """
        Find why another routine may see something change that it isn't handed.

        None where only variables of the routine's own may, which no other
        routine reaches.
        """
        if isinstance(self._changes, UnknownPart):
            return f"may read a change by what {self._changes.reason}"
        names = self._scopes.names
        if (
            self._runs_unknown
            or self._stores_aliased
            or any(
                not isinstance(variable, Variable)
                or variable.scope != self._scopes.routine.qualified
                or names.find_reach(variable.name) is not Reach.NOTHING
                for variable in (
                    *self._changes,
                    *(self._followed.variables if self._followed else ()),
                )
            )
        ):
            return "calls a function that may read what changes in between"
        return None

    def find_change_seen_by(
        self,
        functions: Collection[str],
        scopes: Scopes,
        summaries: FunctionSummaries,
    ) -> str | None:
        """
        Find why ``functions``, which an expression of the routine of ``scopes``
        calls, may read something that has changed and that they aren't handed.

        They only compute their results, from what they and the functions that
        they call in turn name, or reach by a pointer.
        """
        if (
            isinstance(self._changes, UnknownPart)
            or self._runs_unknown
            or self._stores_aliased
        ):
            return self.find_change_seen_elsewhere()

        changed = set(self._changes)
        if self._followed is not None:
            changed |= self._followed.variables
        if any(
            called.names.find_variable(name) in changed
            for called in summaries.walk_called_scopes(functions)
            for name in list_referenced_names(called.routine.node)
        ):
            return "calls a function that reads what changes in between"
        return None


def decides_ahead(condition: Base, scopes: Scopes, nests: Between) -> bool:
    """
    Tell whether the host can ask a condition once, before ``nests`` run.

    An **Entry** of them can then leave out the branch that it decides. The
    condition reads the values of names alone: the host's copy of an array may
    be old.
    """
    asked = Evaluation(condition, scopes)
    return (
        asked.find_obstacle_before(nests) is None and asked.reads_only_names()
    )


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


def _always_exists(name: str, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether a variable is there wherever its name is: the sources show its
    declaration, and it is no allocatable, pointer or optional one.
    """
    found = scopes.find_declaration(name, at)
    if not isinstance(found, Declared):
        # A name that no scope names is an implicitly typed variable of the
        # routine.
        return found is None

    scope = scopes.names.modules.read_declaring(found)
    declared = scope.declarations.get(found.name)
    return (
        declared is not None
        and found.name not in scope.pointers | scope.allocatables
        and "optional" not in declared.attributes
        # An OPTIONAL statement may list it.
        and found.name not in scope.attributed - scope.targets
    )


def _is_constant(meant: Change, scopes: Scopes) -> bool:
    """Tell whether a name is a **Named constant**."""
    found = scopes.find_declaration(*meant)
    if not isinstance(found, Declared):
        return False
    declared = scopes.names.modules.read_declaring(found).declarations.get(
        found.name
    )
    return declared is not None and "parameter" in declared.attributes


def _has_fixed_bounds(reference: Base, scopes: Scopes, at: Base) -> bool:
    """
    Tell whether what a reference designates has the same bounds and status
    while its variable exists, as what is neither allocatable nor a pointer.
    """
    path = scopes.read_variable_path(reference, at)
    if path is None:
        return False
    found = scopes.find(*scopes.find_standing_for(path[0], at))
    return (
        isinstance(found, Named)
        and found.located is not None
        and all(
            isinstance(declared, Declaration)
            and not re.search(r"\b(allocatable|pointer)\b", declared.attributes)
            for declared in (
                found.located.declaration,
                *(
                    scopes.find_component(path[:end], at)
                    for end in range(2, len(path) + 1)
                ),
            )
        )
    )


def _read_components(
    reference: Base, scopes: Scopes, at: Base
) -> tuple[str, ...] | None:
    """
    Read which component of its variable a reference selects: ``("in", "u")``
    for ``d%in%u``, and none for ``a(i)``.

    Parent components are left out. None where the sources do not show it.
    """
    path = scopes.read_variable_path(reference, at)
    start = None if path is None else scopes.find_start(path, at)
    if path is None or not isinstance(start, DeclaredStart):
        return None
    if not start.components:
        return ()

    name = scopes.find_standing_for(path[0], at).name
    selected = [name, *start.components]
    names = scopes.names
    if kind_of(start.origin.node) == "Block_Construct" or not isinstance(
        names.locate_component(selected), Located
    ):
        return None
    _, *components = names.drop_parent_components(selected)
    return tuple(components)


def _may_affect(
    change: VariableChange,
    scopes: Scopes,
    read: Sequence[str] | None,
    kind: ReadKind,
) -> bool:
    """
    Tell whether a change of a variable may change what is ``read`` of it: a
    component, or all of it.

    ``b%n = 0`` leaves ``b%v`` alone and ``b = c`` does not. An inquiry such as
    ``size(b%v)`` sees none of ``b%v(1) = 0`` either.
    """
    changed = _read_components(change.at, scopes, change.at)
    if read is None or changed is None:
        return True
    shared = min(len(read), len(changed))
    if tuple(read[:shared]) != changed[:shared]:
        return False
    if kind is ReadKind.VALUE or len(changed) < len(read):
        return True

    *_, last = list_path_parts(change.at)
    return len(changed) == len(read) and (
        kind_of(last) != "Part_Ref"
        or change.kind not in {ChangeKind.STORE, ChangeKind.HAND}
    )


def _read_sharing(reference: Base, scopes: Scopes, at: Base) -> _Sharing | None:
    """
    Read which other names may stand for what a reference designates.

    None where none can.
    """
    is_pointer = scopes.may_designate_pointer(reference, at)
    is_target = scopes.may_designate_target(reference, at)
    if not is_pointer and not is_target:
        return None

    path = scopes.read_variable_path(reference, at)
    if path is None:
        return _Sharing(None, True, Reachable(True, True, True), True, None)

    meant = scopes.find_standing_for(path[0], at)
    names = scopes.names
    declared = scopes.find_declaration(*meant)
    if len(path) > 1:
        component = scopes.find_component(path, at)
        type_spec = (
            component.dtype if isinstance(component, Declaration) else None
        )
    else:
        found = scopes.find(*meant)
        type_spec = found.type_spec if isinstance(found, Named) else None
    return _Sharing(
        _identify(meant, scopes),
        scopes.goes_through_pointer_component(reference, at),
        Reachable(
            is_target,
            is_dummy=not isinstance(declared, Declared)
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
