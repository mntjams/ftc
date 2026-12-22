"""
What each **Routine** of the sources may change, following its calls.

A routine's summary names the variables that it may change and that outlive
its call: those of modules, of its hosts, and its own that keep their value.
For::

    module settings
      integer :: mode = 1
    contains
      subroutine set()
        mode = 2
      end subroutine
      subroutine reset()
        call set()
      end subroutine
    end module

the summaries of ``settings::set`` and ``settings::reset`` both name
``Variable("settings", "mode")``.
**Specialization** reads them to tell whether a call may change what
its conditions test.

The summary counts a change wherever the routine's body has it.
A call counts what each routine that it may run changes (see
``callees.list_calls``).
**Outside code** changes the **Actual arguments** of its calls, and may keep
them: ``ChangeSummaries.handed`` lists what the sources hand it, which it may
change during any later call.
Where the routine may change what the summary cannot name, the summary gives a
reason and is unknown.

The summaries read the sources as a compiler without OpenMP does, a line that
only OpenMP compiles a comment: ``!$ mode = 2`` changes nothing.
``ChangeSummaries.with_openmp`` reads them as a compiler with OpenMP does,
each such line the statement it holds (see ``write_openmp_source``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend.arguments import (
    map_actual_arguments,
)
from compiler.frontend.changed_references import (
    ChangeKind,
    list_changed_references,
    list_reassociated_objects,
)
from compiler.frontend.openmp import (
    NAME,
    DirectivePart,
    list_tokens,
    read_parts,
)
from compiler.frontend.resolver import SHAPING, Declared, Resolver
from compiler.frontend.syntax import (
    KEYWORD_ARGUMENTS,
    find_parent_begun_by,
    find_parent_of_kind,
    find_part,
    get_actual_value,
    get_array_specs,
    get_header_prefix,
    get_namelist_group,
    get_parent,
    get_pointer_target,
    get_reference_name,
    kind_of,
    list_children,
    parse_fortran,
    walk_nodes,
)
from compiler.resident.associations import (
    Change,
    Scopes,
    calls_function,
    list_changed_names,
)
from compiler.resident.callees import (
    DESCRIBED_OUTSIDE,
    INTRINSIC,
    INTRINSIC_ROUTINES,
    OUTSIDE,
    TRANSFERRING,
    Call,
    Callee,
    Callees,
    IntrinsicRoutine,
    OutsideCode,
    SourceRoutines,
    is_block_local,
    list_calls,
    list_changed_dummies,
    list_hidden_calls,
    list_value_dummies,
    pair_call_arguments,
    read_redefinitions,
    read_source_routines,
    resolve_call,
    resolve_end,
    resolve_name_at,
    takes_arguments,
)
from compiler.resident.directives import read_active_variable
from compiler.resident.element_versions import OPENMP_ONLY_LINE
from compiler.resident.names import (
    DEFINED_OPERATIONS,
    Modules,
    Names,
    Redefinitions,
    Variable,
    read_generic_specs,
)
from compiler.resident.openmp_directives import read_directive
from compiler.resident.routines import (
    INPUT_OUTPUT_STATEMENTS,
    Routine,
    collapse_blanks,
    collect_escaping_names,
    is_unit,
    list_names_in,
    list_routines,
    map_units,
    normalize,
)
from compiler.scopes.reach import walk_closure

# The statements that the summary recognizes: those whose changes
# ``associations.list_changed_names`` lists, and those that change nothing.
_KNOWN_STATEMENTS = frozenset(
    {
        # Changing.
        "Allocate_Stmt",
        "Assignment_Stmt",
        "Backspace_Stmt",
        "Call_Stmt",
        "Close_Stmt",
        "Deallocate_Stmt",
        "Endfile_Stmt",
        "Flush_Stmt",
        "Inquire_Stmt",
        "Label_Do_Stmt",
        "Nonlabel_Do_Stmt",
        "Nullify_Stmt",
        "Open_Stmt",
        "Pointer_Assignment_Stmt",
        "Read_Stmt",
        "Rewind_Stmt",
        "Wait_Stmt",
        "Write_Stmt",
        # Changing nothing.
        "Continue_Stmt",
        "Cycle_Stmt",
        "Error_Stop_Stmt",
        "Exit_Stmt",
        "Print_Stmt",
        "Return_Stmt",
        "Stop_Stmt",
        # Holding another statement, which counts for itself (see
        # ``_HOLDING``).
        "Forall_Stmt",
        "If_Stmt",
        "Where_Stmt",
        # Opening, dividing and closing a construct, whose body counts for
        # itself.
        "Associate_Stmt",
        "Block_Stmt",
        "Case_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "Elsewhere_Stmt",
        "End_Associate_Stmt",
        "End_Block_Stmt",
        "End_Do_Stmt",
        "End_Forall_Stmt",
        "End_If_Stmt",
        "End_Select_Stmt",
        "End_Select_Type_Stmt",
        "End_Where_Stmt",
        "Forall_Construct_Stmt",
        "If_Then_Stmt",
        "Masked_Elsewhere_Stmt",
        "Select_Case_Stmt",
        "Select_Type_Stmt",
        "Type_Guard_Stmt",
        "Where_Construct_Stmt",
        # The specifications of a BLOCK construct, whose variables are its own.
        "Type_Declaration_Stmt",
        "Use_Stmt",
    }
)

# The statements that hold another statement, which counts for itself:
# ``if (k > 0) call set()`` makes the calls of ``k > 0`` alone.
_HOLDING = frozenset({"If_Stmt", "Where_Stmt", "Forall_Stmt"})

# The parts of a scope that hold the routines it writes.
_ROUTINE_PARTS = frozenset(
    {"Internal_Subprogram_Part", "Module_Subprogram_Part"}
)

# A directive that declares a reduction (see
# ``SourceRoutines.declares_reductions``).
_DECLARING_REDUCTION = re.compile(r"(?i)\s*declare\s*reduction\b")

# An intrinsic operator, which a generic interface may give a routine:
# ``==`` or ``.eq.``.
_OPERATOR = re.compile(r"(?i)[-+*/<>=]+|\.[a-z]+\.")

# The clauses that reduce, and the identifiers of the reductions that OpenMP
# defines.
_REDUCING = frozenset({"reduction", "in_reduction", "task_reduction"})
_INTRINSIC_REDUCTIONS = frozenset(
    {
        *("+", "-", "*", ".and.", ".or.", ".eqv.", ".neqv."),
        *("max", "min", "iand", "ior", "ieor"),
    }
)

# The directives of a specification part that change nothing on the host,
# whatever their clauses: they tell what a device or a SIMD loop may run, or
# what the program needs of the implementation.
# ``declare variant`` is none: it may run another routine in place of one.
_DECLARING = frozenset({"declare target", "declare simd", "requires"})

# The OpenMP constructs whose directives change nothing by themselves, by the
# words of their names, and the other directives that change nothing but
# what their clauses or arguments change (see ``_read_changed_items``).
_OPENMP_CONSTRUCTS = frozenset(
    {
        *("parallel", "do", "simd", "do simd", "parallel do"),
        *("parallel do simd", "sections", "parallel sections", "single"),
        *("workshare", "parallel workshare", "master", "masked", "critical"),
        *("taskgroup", "task", "taskloop", "taskloop simd", "atomic"),
        *("ordered", "scope", "loop", "parallel loop"),
    }
)
_OPENMP_DIRECTIVES = frozenset(
    {
        *_OPENMP_CONSTRUCTS,
        *(f"end {construct}" for construct in _OPENMP_CONSTRUCTS),
        *("section", "barrier", "taskwait", "taskyield", "flush", "scan"),
        *("depobj", "threadprivate"),
        *_DECLARING,
    }
)

# The constructs that a DO loop makes, which may go without an end
# directive.
_LOOP_CONSTRUCTS = frozenset(
    {
        *("do", "parallel do", "do simd", "parallel do simd", "simd"),
        *("taskloop", "taskloop simd", "loop", "parallel loop"),
    }
)

# The statements that open a DO loop.
_OPENING_LOOPS = frozenset({"Nonlabel_Do_Stmt", "Label_Do_Stmt"})

# A line of a directive whose sentinel is neither OpenMP's nor that of this
# compiler's own directives, ``!$fort``: ``!$acc kernels``.
_OTHER_DIRECTIVE = re.compile(r"(?i)\s*!\$(?!omp\b|fort\b)[a-z]")

# The directives whose names take an argument: ``critical (update)``.
# ``depobj(o)`` changes ``o``.
_TAKING_ARGUMENT = frozenset(
    {
        *("critical", "end critical", "flush", "depobj", "threadprivate"),
        *("declare target", "declare simd"),
    }
)


class _Listing(Enum):
    """
    Where the list items that a clause changes stand in its arguments, if it
    changes any.
    """

    # It changes nothing: ``schedule(static)``.
    NONE = "none"

    # After the first ``:``: ``reduction(+: s)``.
    AFTER_COLON = "after colon"

    # Before the first ``:``, or all: ``linear(k: 2)``.
    BEFORE_COLON = "before colon"

    # After the first ``:``, or all: ``lastprivate(conditional: s)``.
    AFTER_ANY_COLON = "after any colon"

    # All of them: ``private(s)``.
    ALL = "all"


# The clauses that the summary knows, by where their list items stand.
# ``default`` changes nothing as ``default(shared)``, ``default(none)`` or
# ``default(firstprivate)``, whose copies start as the originals.
_CLAUSES = {
    **dict.fromkeys(
        (
            *("shared", "firstprivate", "copyin", "if", "num_threads"),
            *("schedule", "collapse", "nowait", "depend", "proc_bind"),
            *("ordered", "untied", "mergeable", "final", "priority"),
            *("grainsize", "num_tasks", "nogroup", "safelen", "simdlen"),
            *("aligned", "nontemporal", "order", "bind", "filter", "hint"),
            *("allocate", "affinity", "inclusive", "exclusive", "destroy"),
            *("read", "write", "update", "capture", "compare", "weak"),
            *("fail", "seq_cst", "acq_rel", "release", "acquire", "relaxed"),
            *("threads", "simd"),
        ),
        _Listing.NONE,
    ),
    **dict.fromkeys(
        ("reduction", "in_reduction", "task_reduction"), _Listing.AFTER_COLON
    ),
    "linear": _Listing.BEFORE_COLON,
    "lastprivate": _Listing.AFTER_ANY_COLON,
    **dict.fromkeys(("private", "copyprivate", "detach"), _Listing.ALL),
}
_INERT_DEFAULTS = frozenset({"shared", "none", "firstprivate"})

# The clauses whose list items keep their values in the construct, which
# ``default(private)`` leaves shared or copies.
_KEEPING = frozenset({"shared", "firstprivate"})


class ReasonKind(Enum):
    """Why a summary may not name all that its routine may change."""

    # A call that may run what the sources do not show, such as a routine
    # that no source defines, a dummy routine or a FINAL binding.
    UNRESOLVED_CALL = "unresolved call"

    # A statement, or a line that a compiler may read as one, that the summary
    # does not recognize.
    UNRECOGNIZED_STATEMENT = "unrecognized statement"

    # A change of a variable that the sources do not show.
    UNSEEN_VARIABLE = "unseen variable"

    # A call whose **Actual arguments** match no **Dummy arguments**.
    UNMATCHED_ARGUMENTS = "unmatched arguments"


class Reason(NamedTuple):
    """
    Why a summary may not name all that its routine may change.

    ``Reason("config::step", UNRESOLVED_CALL, "calls configure, which no
    source defines")``.
    """

    # The qualified name of the routine whose body has what the reason is
    # about (see ``ChangeSummaries``).
    # A caller's summary keeps the reasons of its callees as they are.
    routine: str

    kind: ReasonKind
    text: str


class Handed(NamedTuple):
    """
    What the sources hand to **Outside code**, which may keep it: change a
    variable, or run a routine, during a later call that does not name it.

    ``call mpi_irecv(buf, ...)`` hands ``buf``, which ``mpi_wait`` may change,
    and ``c_funloc(f)`` hands ``f``.
    """

    # The variables, each wherever the sources pass it on: an **Actual
    # argument** for a **Dummy argument** that is handed.
    variables: frozenset[Variable] = frozenset()

    # Whether it may hand what a pointer may reach (see
    # ``ChangeSummary.stores_aliased``).
    aliased: bool = False

    # The qualified names of the routines of the sources.
    routines: frozenset[str] = frozenset()

    # Those that it hands to the routines that the description names
    # **Outside code**, as their **Actual arguments** (see
    # ``callees.SourceRoutines.outside_code``).
    # Those routines run only these.
    described_routines: frozenset[str] = frozenset()

    # Why it may hand a routine that the sources do not show, such as a
    # dummy routine: any call of **Outside code** may run it.
    reasons: frozenset[Reason] = frozenset()

    def join(self, other: Handed) -> Handed:
        """Join what is handed here and by ``other``."""
        return Handed(
            self.variables | other.variables,
            self.aliased or other.aliased,
            self.routines | other.routines,
            self.described_routines | other.described_routines,
            self.reasons | other.reasons,
        )

    def may_keep(self, variable: Variable, aliased: bool) -> bool:
        """
        Tell whether **Outside code** may keep ``variable``.

        ``aliased`` tells whether a pointer may reach it (see
        ``ChangeSummary.may_change``).
        """
        return variable in self.variables or (aliased and self.aliased)


class ChangeSummary(NamedTuple):
    """
    What a **Routine** may change, following its calls.

    A variable in COMMON or EQUIVALENCE is named only by the name that the
    change uses: another name of its storage is not.
    """

    # The variables that it may change and that outlive its call.
    # Its **Dummy arguments**, its function result and its locals that live
    # for one call are not among them.
    variables: frozenset[Variable]

    # The lower-case names of its **Dummy arguments** through which a call
    # may change its **Actual arguments**: all but those that are VALUE, or
    # INTENT(IN) and no pointer.
    changed_dummies: frozenset[str]

    # Whether it may store into what a pointer may reach: through a pointer,
    # into a variable with TARGET, or by giving a pointer that a path goes
    # through another target.
    # The variables that a pointer may reach are those that
    # ``Names.read_aliasing`` tells.
    stores_aliased: bool

    reasons: frozenset[Reason]

    # What it hands to **Outside code**, following its calls.
    handed: Handed = Handed()

    def is_known(self) -> bool:
        """Tell whether the summary names all that the routine may change."""
        return not self.reasons

    def changes_nothing(self) -> bool:
        """Tell whether the routine is known to change nothing."""
        return (
            self.is_known()
            and not self.variables
            and not self.changed_dummies
            and not self.stores_aliased
        )

    def may_change(self, variable: Variable, aliased: bool) -> bool:
        """
        Tell whether the routine may change ``variable``.

        ``aliased`` tells whether a pointer may reach it: whether it has
        TARGET or POINTER, as ``Names.read_aliasing`` tells.
        """
        return (
            variable in self.variables
            or (aliased and self.stores_aliased)
            or not self.is_known()
        )


class FollowedChanges(NamedTuple):
    """What a statement may change, its calls followed."""

    # Each variable that it may change, those of its routine's own among
    # them.
    variables: frozenset[Variable]

    # As ``ChangeSummary.stores_aliased``.
    stores_aliased: bool

    reasons: frozenset[Reason]


class _Sought(NamedTuple):
    """A change or a variable handed to **Outside code** that a trace seeks."""

    is_sought: Callable[[_Changes | ChangeSummary], bool]

    # The **Dummy argument** whose change it is, keyed as a variable of its
    # routine, or None for the change that the trace started with.
    variable: Variable | None = None

    # Follow the arguments handed to **Outside code** instead of changes.
    handing: bool = False

    def list_calls(self, read: _Changes) -> list[_Call]:
        """List the calls to trace from this statement."""
        if not self.handing:
            return read.calls

        # Any call of **Outside code** may run any callback it has kept.
        # Trace through the statement that hands it the callback.
        calls = [call for call in read.calls if not call.calls_outside()]
        callbacks = read.handed.routines | read.handed.described_routines
        calls.extend(_Call(name, {}) for name in callbacks)
        return sorted(calls, key=lambda call: call.callee)

    def follow_argument(
        self, variable: Variable, actual: _Actual, summary: ChangeSummary
    ) -> _Sought | None:
        """Find what to trace through this dummy argument, if anything."""
        passed = _Changes()
        if self.handing:
            if variable not in summary.handed.variables:
                return None
            passed.hand(actual)
            follow = _hands_variable
        else:
            if variable.name not in summary.changed_dummies:
                return None
            passed.change(actual)
            follow = _changes_variable

        if not self.is_sought(passed):
            return None

        return _Sought(partial(follow, variable), variable, self.handing)

    def follows_callee(self, summary: ChangeSummary) -> bool:
        """Tell whether to follow the call apart from its arguments."""
        # Start where the variable is named, even when the caller
        # inherits what its callee hands to **Outside code**.
        if self.handing and self.variable is None:
            return False

        return self.is_sought(summary)


class ChangeStep(NamedTuple):
    """
    A statement on the way from a statement to a change, through the calls
    it makes: ``ChangeStep("settings::set", "mode = 2")``.
    """

    # The qualified name of the routine whose statement it is (see
    # ``ChangeSummaries``).
    routine: str

    # Its text, its blanks collapsed.
    statement: str


class _Actual(NamedTuple):
    """What an **Actual argument** of a call designates."""

    # The variable it designates.
    # None for an expression, for a variable that no one outside a BLOCK
    # construct sees, and for one that the sources do not show.
    variable: Variable | None

    # Whether a change of it may store into what a pointer may reach (see
    # ``ChangeSummary.stores_aliased``).
    aliased: bool

    # Why a change of it changes what the summary cannot name: it designates
    # a variable that the sources do not show.
    unseen: Reason | None = None

    # The routines of the sources that it names: ``f`` of ``call apply(f)``.
    routines: frozenset[str] = frozenset()

    # Why handing it to **Outside code** may run what the summary cannot
    # name. It names a dummy routine or a pointer to a routine.
    unresolved: Reason | None = None

    # Whether it designates what only modules that no source holds bring:
    # **Outside code**'s own, which handing it gives nothing of the sources.
    outside: bool = False


class _Call(NamedTuple):
    """A call of a routine's body, by the routine it runs."""

    # The qualified name of the routine (see ``ChangeSummaries``).
    callee: str

    # Each **Actual argument**, by the **Dummy argument** it is for.
    actuals: Mapping[str, _Actual]

    def calls_outside(self) -> bool:
        """Tell whether this call runs **Outside code**."""
        return self.callee in {OUTSIDE, DESCRIBED_OUTSIDE}


@dataclass
class _Changes:
    """What statements may change by themselves, and the calls they make."""

    # Each variable that they may change, those of their routine's own among
    # them.
    variables: set[Variable] = field(default_factory=set)

    # As ``ChangeSummary.stores_aliased``.
    stores_aliased: bool = False

    reasons: set[Reason] = field(default_factory=set)
    calls: list[_Call] = field(default_factory=list)

    may_access_external_state: bool = False

    # What they hand to **Outside code**.
    handed: Handed = Handed()

    def has_unknown_or_external_effects(self) -> bool:
        """Tell whether calls may reach outside code or have unknown effects."""
        return (
            bool(self.reasons)
            or self.may_access_external_state
            or any(call.calls_outside() for call in self.calls)
        )

    def add(self, other: _Changes) -> None:
        """Add what ``other`` changes."""
        self.variables |= other.variables
        self.stores_aliased |= other.stores_aliased
        self.reasons |= other.reasons
        self.calls += other.calls
        self.may_access_external_state |= other.may_access_external_state
        self.handed = self.handed.join(other.handed)

    def change(self, actual: _Actual) -> None:
        """Add a change of what an **Actual argument** designates."""
        self.stores_aliased |= actual.aliased
        if actual.variable is not None:
            self.variables.add(actual.variable)
        if actual.unseen is not None:
            self.reasons.add(actual.unseen)

    def hand(self, actual: _Actual, described: bool = False) -> None:
        """
        Add an **Actual argument** handed to **Outside code**, which the
        description may name (see ``Handed.described_routines``).
        """
        if actual.outside:
            return

        unresolved = frozenset(
            [] if actual.unresolved is None else [actual.unresolved]
        )
        self.reasons |= unresolved
        self.handed = self.handed.join(
            Handed(
                variables=frozenset(
                    [] if actual.variable is None else [actual.variable]
                ),
                aliased=actual.aliased,
                routines=frozenset() if described else actual.routines,
                described_routines=actual.routines
                if described
                else frozenset(),
                reasons=unresolved,
            )
        )


class _Routine(NamedTuple):
    """A routine of the sources, with what its own body changes."""

    # See ``ChangeSummaries``.
    qualified: str

    # See ``ChangeSummary.changed_dummies``.
    changed_dummies: frozenset[str]

    # Its **Dummy arguments** and its function result, which no caller sees
    # by these names.
    escaping: frozenset[str]

    # Its own variables that may keep their value from one call to the next:
    # by SAVE, an initializer in their declaration, or another statement
    # such as COMMON or DATA.
    outliving: frozenset[str]

    # Whether every variable of its own keeps its value: in a main program,
    # or by a SAVE statement.
    saves_all: bool

    # What its own statements may change, before its calls are followed.
    own_changes: _Changes


class CallModel(NamedTuple):
    """The scopes and routines needed for call resolution, before summaries."""

    modules: Modules
    scopes: dict[str, Scopes]
    routines: SourceRoutines


def read_call_model(
    texts: Sequence[str], trees: Sequence[Base], outside_code: Sequence[str]
) -> CallModel:
    """Read call targets from the same trees that the caller will walk."""
    units = map_units(trees)
    modules = Modules(Resolver(units.get, outside_code))
    named = [
        Scopes(routine, Names(routine, modules))
        for tree in trees
        for routine in list_routines(tree, units)
    ]
    repeated = sorted(
        qualified
        for qualified, count in Counter(
            scopes.routine.qualified for scopes in named
        ).items()
        if count > 1
    )
    if repeated:
        raise ValueError(
            "Expected one routine of each qualified name, found more of "
            + ", ".join(repeated)
        )
    return CallModel(
        modules,
        {scopes.routine.qualified: scopes for scopes in named},
        read_source_routines(texts, trees, units, named, modules, outside_code),
    )


class FunctionSummaries:
    """
    Summarize calls in expressions using all the sources for resolution.

    Splits ask about few functions. Read bodies only as calls reach them.
    ``ChangeSummaries`` reads all bodies up front for queries that can
    cross into **Outside code** and back through callbacks.
    """

    def __init__(
        self,
        texts: Sequence[str],
        outside_code: Sequence[str] = (),
        compiles_openmp: bool = False,
    ):
        self.compiles_openmp = compiles_openmp

        self.modules, self._scopes, self.routines = read_call_model(
            texts, list(map(parse_fortran, texts)), outside_code
        )
        self._specification_calls: dict[str, _Changes] = {}
        self._called: dict[str, frozenset[str]] = {}
        self._accessing_external_state: set[str] = set()
        self._summaries: dict[str, ChangeSummary] = {}

    def _read_body(self, qualified: str) -> _Routine:
        """Read one routine and record which routines it can call."""
        routine = _read_routine(
            self._scopes[qualified], self.routines, self.compiles_openmp
        )
        calls = routine.own_changes.calls
        self._called[qualified] = frozenset(
            call.callee for call in calls if call.callee in self._scopes
        )
        if routine.own_changes.may_access_external_state or any(
            call.calls_outside() for call in calls
        ):
            self._accessing_external_state.add(qualified)
        return routine

    def list_called_routines(self, qualified: str) -> frozenset[str]:
        """
        List the routines called, including specification functions.

        For lazy summaries, pass a name from ``list_repeatable_functions``
        or a routine reached from one of those functions.
        """
        return self._called[qualified].union(
            call.callee
            for call in self._read_specification_calls(qualified).calls
            if call.callee in self._scopes
        )

    def _read_specification_calls(self, qualified: str) -> _Changes:
        """Read calls on entry separately from changes for Specialization."""
        if qualified not in self._specification_calls:
            scopes = self._scopes[qualified]
            calls = _Changes()
            for part in _list_specifications(scopes.routine.node):
                _add_calls(part, [part], scopes, self.routines, calls)
            self._specification_calls[qualified] = calls
        return self._specification_calls[qualified]

    def _summarize_functions(self, functions: frozenset[str]) -> bool:
        """Follow just the calls of these functions, refusing outside calls."""
        if functions.issubset(self._summaries):
            return True

        # Stop on any call to outside code.
        # Then no callback from elsewhere can affect these summaries.
        bodies: list[_Routine] = []
        for name in walk_closure(functions, self.list_called_routines):
            if name not in self._scopes:
                return False
            body = self._read_body(name)
            if (
                body.own_changes.reasons
                or name in self._accessing_external_state
            ):
                return False
            bodies.append(body)

        followed = _follow_calls(frozenset(), bodies, None)
        for body in bodies:
            self._summaries[body.qualified] = followed[body.qualified]
        return True

    def may_access_external_state(self, qualified: str) -> bool:
        """
        Tell whether a routine may stop, do I/O or access external state,
        including exposed storage, synchronization, clocks and IEEE flags.

        For lazy summaries, pass a name from ``list_repeatable_functions``
        or a routine reached from one of those functions.

        A specification function can have an unknown summary even when
        the caller's variable changes are known.
        """
        for routine in walk_closure([qualified], self.list_called_routines):
            if not self._summaries[routine].is_known():
                return True

            specification = self._read_specification_calls(routine)
            if specification.has_unknown_or_external_effects():
                return True

            scopes = self._scopes[routine]
            if any(
                may_access_exposed_storage(part, scopes)
                for part in _list_specifications(scopes.routine.node)
            ):
                return True

            if routine in self._accessing_external_state or any(
                kind_of(statement)
                in INPUT_OUTPUT_STATEMENTS | {"Stop_Stmt", "Error_Stop_Stmt"}
                or may_access_exposed_storage(statement, scopes)
                for statement in list_own_statements(scopes.routine)
            ):
                return True
        return False

    def list_functions(
        self, expression: Base, scopes: Scopes
    ) -> frozenset[str] | None:
        """
        List the non-intrinsic functions an expression may call.

        Return None if a call has unknown targets or external effects.
        """
        found = _Changes()
        _add_calls(expression, [expression], scopes, self.routines, found)
        if found.has_unknown_or_external_effects():
            return None
        return frozenset(
            call.callee
            for call in found.calls
            if not call.callee.startswith(INTRINSIC)
        )

    def list_repeatable_functions(
        self, expression: Base, scopes: Scopes
    ) -> frozenset[str] | None:
        """
        List the functions that may run again or at another time.

        Return None if any target is unknown, may change something, stop,
        do I/O or access external state. Callers must also protect what the
        functions read.
        """
        functions = self.list_functions(expression, scopes)
        if functions is None or not self._summarize_functions(functions):
            return None
        if any(
            not self._summaries[function].changes_nothing()
            or self.may_access_external_state(function)
            for function in functions
        ):
            return None
        return functions

    def walk_called_scopes(self, functions: Iterable[str]) -> Iterator[Scopes]:
        """
        Yield the scopes of these functions and each routine they reach.

        For lazy summaries, pass names from ``list_repeatable_functions``.
        """
        for called in walk_closure(functions, self.list_called_routines):
            yield self._scopes[called]


class ChangeSummaries(FunctionSummaries, Mapping[str, ChangeSummary]):
    """
    The summary of each routine of the sources, by its qualified name as
    ``Routine.qualified`` writes it: ``config::step``, ``$external::f``.

    With ``compiles_openmp``, the summaries read each source as
    ``write_openmp_source`` writes it.
    """

    def __init__(
        self,
        texts: Iterable[str],
        outside_code: Iterable[str] = (),
        compiles_openmp: bool = False,
    ):
        texts = list(texts)
        outside_code = tuple(outside_code)

        # The first line that only OpenMP compiles of each source that does
        # not parse with these lines as statements.
        # Its lines stay comments, which give reasons, but what its modules
        # bring with them is not seen.
        self.unreadable_lines: list[str] = []

        openmp_texts = [write_openmp_source(text) for text in texts]
        if compiles_openmp:
            for text, source in zip(texts, openmp_texts, strict=True):
                if source is None:
                    self.unreadable_lines.append(
                        next(
                            line.strip()
                            for line in text.splitlines()
                            if OPENMP_ONLY_LINE.match(line)
                        )
                    )
            texts = [
                text if source is None else source
                for text, source in zip(texts, openmp_texts, strict=True)
            ]

        super().__init__(texts, outside_code, compiles_openmp)
        routines = [self._read_body(name) for name in self._scopes]

        # The summaries of the routines of the sources, of intrinsic routines
        # and of **Outside code**, which calls may run.
        # **Outside code** may call a routine with BIND(C) by its label, one
        # that a procedure pointer handed to it points to, and a binding of
        # an object of a type that extends one of its own.
        self._callees = _follow_calls(
            self.routines.bound_variables,
            routines,
            self.routines.bound_to_c
            | self.routines.pointer_targets
            | self.routines.outside_overrides,
        )
        self._summaries = {
            routine.qualified: self._callees[routine.qualified]
            for routine in routines
        }

        # What all the routines of the sources hand to **Outside code**.
        self.handed = Handed(variables=self.routines.bound_variables)
        for summary in self.values():
            self.handed = self.handed.join(summary.handed)

        # The summaries of the sources as a compiler with OpenMP reads them:
        # these where no source has a line that only OpenMP compiles.
        self.with_openmp = (
            self
            if compiles_openmp or openmp_texts == texts
            else ChangeSummaries(texts, outside_code, compiles_openmp=True)
        )

    def __getitem__(self, qualified: str) -> ChangeSummary:
        return self._summaries[qualified]

    def __iter__(self) -> Iterator[str]:
        return iter(self._summaries)

    def __len__(self) -> int:
        return len(self._summaries)

    def find_common_block(self, variable: Variable) -> str | None:
        """Find the COMMON block of a variable, empty for blank COMMON."""
        scopes = self._scopes.get(variable.scope)
        node = (
            scopes.routine.node
            if scopes is not None
            else self.modules.find_module(variable.scope)
        )
        if node is None:
            return None

        return self.modules.read_scope(node).common_blocks.get(variable.name)

    def is_module_or_common(self, variable: Variable) -> bool:
        """Tell whether a variable belongs to a module or stands in COMMON."""
        return (
            variable.scope not in self._scopes
            or self.find_common_block(variable) is not None
        )

    def may_return_pointer(self, selector: Base, scopes: Scopes) -> bool:
        """Tell whether a selector call may designate a pointer target."""
        callees = resolve_call(selector, scopes, self.routines)
        return (
            callees.reason is not None
            or bool(callees.outside)
            or _has_pointer_result(callees, self.routines)
        )

    def list_statement_changes(
        self, statement: Base, scopes: Scopes
    ) -> FollowedChanges:
        """
        List what a statement of the routine of ``scopes`` may change,
        following its calls to the routines of the sources.

        A statement that holds another counts only its own parts (see
        ``_HOLDING``): ask about each statement of a body, and about each
        comment, which may be a line that only OpenMP compiles.
        """
        return _freeze(
            _apply_calls(
                _read_statement(
                    statement, scopes, self.routines, self.compiles_openmp
                ),
                self._callees,
            )
        )

    def trace_handed(self, variable: Variable | None) -> tuple[ChangeStep, ...]:
        """
        Trace ``variable`` from a statement that names it to **Outside code**.

        With None, trace any pointer handed to **Outside code**.
        Where several routines hand it, try them in order of qualified name.
        """
        sought = _Sought(partial(_hands_variable, variable), handing=True)
        entered: set[tuple[str, Variable | None]] = set()
        for qualified in sorted(self):
            if sought.is_sought(self[qualified]):
                traced = self._enter(self._scopes[qualified], sought, entered)
                if traced is not None:
                    return traced
        return ()

    def trace_statement_changes(
        self,
        statement: Base,
        scopes: Scopes,
        is_sought: Callable[[FollowedChanges], bool],
    ) -> tuple[ChangeStep, ...]:
        """
        List the statements from ``statement`` to a change that ``is_sought``
        tells, through the calls on the way.

        ``statement`` is one of the routine of ``scopes`` (see
        ``list_statement_changes``).
        For ``CALL reset``, where ``settings::reset`` calls ``set``, which
        does ``mode = 2``, and ``is_sought`` tells a change of
        ``Variable("settings", "mode")``, the steps are ``CALL reset``,
        ``CALL set`` and ``mode = 2``.
        A change of an **Actual argument** is traced into the callee as a
        change of its **Dummy argument**.
        The steps end at a call of what the sources hold no statements of,
        such as **Outside code**.
        Returns the statement alone where no statement shows the change.
        """
        sought = _Sought(lambda changes: is_sought(_freeze(changes)))
        traced = self._trace(statement, scopes, sought, set())
        return traced or (_write_step(statement, scopes),)

    def _trace(
        self,
        statement: Base,
        scopes: Scopes,
        sought: _Sought,
        entered: set[tuple[str, Variable | None]],
    ) -> tuple[ChangeStep, ...] | None:
        """
        Trace as ``trace_statement_changes`` does, into no routine that
        ``entered`` holds for the same sought change, and add each routine
        entered to it.

        Returns None where the statement makes no such change, or makes it
        only through a routine entered before.
        """
        read = _read_statement(
            statement, scopes, self.routines, self.compiles_openmp
        )
        if not sought.is_sought(_apply_calls(read, self._callees)):
            return None

        step = _write_step(statement, scopes)
        if sought.is_sought(read):
            return (step,)

        for call in sought.list_calls(read):
            summary = self._callees[call.callee]
            callee = self._scopes.get(call.callee)

            # Follow an **Actual argument** as its **Dummy argument**.
            for dummy, actual in call.actuals.items():
                variable = Variable(call.callee, dummy)
                follow = sought.follow_argument(variable, actual, summary)
                if follow is None:
                    continue

                if callee is None:
                    return (step,)

                inner = self._enter(callee, follow, entered)
                if inner is not None:
                    return (step, *inner)

            if not sought.follows_callee(summary):
                continue

            if callee is None:
                return (step,)

            inner = self._enter(callee, sought, entered)
            if inner is not None:
                return (step, *inner)
        return None

    def _enter(
        self,
        scopes: Scopes,
        sought: _Sought,
        entered: set[tuple[str, Variable | None]],
    ) -> tuple[ChangeStep, ...] | None:
        """
        Trace a change from the first statement of the routine of ``scopes``
        that makes it (see ``_trace``), unless the routine was entered for it
        before.
        """
        key = (scopes.routine.qualified, sought.variable)
        if key in entered:
            return None

        entered.add(key)
        for statement in list_own_statements(scopes.routine):
            traced = self._trace(statement, scopes, sought, entered)
            if traced is not None:
                return traced
        return None


def summarize_changes(
    texts: Iterable[str], outside_code: Iterable[str] = ()
) -> ChangeSummaries:
    """
    Summarize what each routine of the sources ``texts`` may change, following
    its calls (see ``ChangeSummaries``).

    ``outside_code`` names routines that are **Outside code** where the
    sources give them no body, by name or pattern: ``MPI_*``.
    A module that no source holds brings only names that it matches, and
    none where it names none: no other name of such a module hides one of
    the sources, and a call of a name that no source declares, beside such
    a module, calls a routine that no source defines.
    """
    return ChangeSummaries(texts, outside_code)


def uncomment_openmp_line(line: str) -> str:
    """
    Write a line as a compiler with OpenMP reads it.

    A line that only OpenMP compiles loses its sentinel, its columns kept:
    ``!$ tid = 0`` becomes ``   tid = 0``.
    Any other line stays as it is.
    """
    if OPENMP_ONLY_LINE.match(line):
        return line.replace("!$", "  ", 1)
    return line


def write_openmp_source(text: str) -> str | None:
    """
    Write a source as a compiler with OpenMP reads it, each of its lines as
    ``uncomment_openmp_line`` writes it.

    Returns the text itself where it has no line that only OpenMP compiles,
    and None where it does not parse so.
    """
    source = "".join(map(uncomment_openmp_line, text.splitlines(keepends=True)))
    if source == text:
        return text

    try:
        parse_fortran(source)
    except FortranSyntaxError:
        return None
    return source


def _read_routine(
    scopes: Scopes, routines: SourceRoutines, compiles_openmp: bool
) -> _Routine:
    """
    Read what a routine's own body changes, and which variables it keeps.

    ``compiles_openmp`` is as ``ChangeSummaries.compiles_openmp``.
    """
    names = scopes.names
    escaping = frozenset(collect_escaping_names(names.node))

    # A variable of a BLOCK construct that keeps its value counts as the
    # routine's own (see ``find_variable_at``).
    blocks = {
        name
        for block in walk(find_part(names.node, "Execution_Part"))
        if kind_of(block) == "Block_Construct"
        for name in names.resolver.find_scope_names(block).named
        if names.modules.read_scope(block).find_one_call_local(name) is None
    }

    # Specialization omits dummy arguments and results from changed variables.
    # This can hide writes to a saved BLOCK variable with the same name.
    changes = _collect_own_changes(scopes, routines, compiles_openmp)
    if blocks & escaping:
        changes.may_access_external_state = True

    return _Routine(
        qualified=scopes.routine.qualified,
        changed_dummies=list_changed_dummies(names.node, names.modules),
        escaping=escaping,
        outliving=frozenset(
            {
                name
                for name, declared in names.own.items()
                if names.keeps_value(declared)
            }
            | names.scopes[0].attributed
            | blocks
        )
        - escaping,
        saves_all=names.scopes[0].saves_all,
        own_changes=changes,
    )


def _collect_own_changes(
    scopes: Scopes, routines: SourceRoutines, compiles_openmp: bool
) -> _Changes:
    """
    Collect what a routine's own statements may change, and the calls they
    make.

    ``compiles_openmp`` is as ``ChangeSummaries.compiles_openmp``.
    """
    routine = scopes.routine
    direct = _Changes()

    # The end of the routine, or of a BLOCK construct, may finalize its
    # objects.
    _add_call(
        resolve_end(scopes, routines),
        routine.node,
        scopes,
        routines,
        direct,
    )

    for statement in list_own_statements(routine):
        direct.add(
            _read_statement(statement, scopes, routines, compiles_openmp)
        )

    # The file of an INCLUDE line in the specification part may hold
    # executable statements, which then start the execution part.
    for line in walk(find_part(routine.node, "Specification_Part")):
        if kind_of(line) == "Include_Stmt":
            direct.reasons.add(
                Reason(
                    routine.qualified,
                    ReasonKind.UNRECOGNIZED_STATEMENT,
                    "has an INCLUDE line in its specification part: "
                    + collapse_blanks(line),
                )
            )
    return direct


def _list_specifications(node: Base) -> Iterator[Base]:
    """Yield parts that can evaluate bounds or lengths on routine entry."""
    header = find_part(node, "Function_Stmt")
    if header is not None:
        prefix = get_header_prefix(header)
        if prefix is not None:
            yield prefix

    for statement in list_children(find_part(node, "Specification_Part")):
        kind = kind_of(statement)
        if kind == "Type_Declaration_Stmt":
            yield statement
        elif kind in SHAPING:
            # fparser's walk skips the list of DIMENSION bounds.
            for shape in get_array_specs(statement).values():
                if shape is not None:
                    yield shape


def may_access_exposed_storage(part: Base, scopes: Scopes) -> bool:
    """Tell whether a reference may see changes from outside the routine."""
    return any(
        scopes.names.look_at(ref.at).find_exposure(ref.name) is not None
        for ref, _ in list_referenced_variables(part, scopes)
        if isinstance(ref, Change)
    )


class VariableReference(NamedTuple):
    """The variable a reference stands for and its path in the source."""

    # A variable in its defining scope, or a call that may return a pointer.
    variable: Change | Base
    reference: Base


def list_referenced_variables(
    part: Base, scopes: Scopes
) -> Iterator[VariableReference]:
    """Yield references to resolve, including arrays parsed as intrinsics."""
    # A USE inside a BLOCK introduces names without reading their values.
    if kind_of(part) == "Use_Stmt":
        return

    for node in walk_nodes(part):
        if kind_of(node) not in {"Name", "Intrinsic_Name"}:
            continue

        # In size(work, dim=dim), only the second dim names a variable.
        if any(
            find_parent_begun_by(node, kind) is not None
            for kind in KEYWORD_ARGUMENTS | {"Entity_Decl", "Association"}
        ):
            continue

        # In obj%field(i), resolve obj and i in this scope.
        reference = (
            find_parent_begun_by(node, "Part_Ref")
            or find_parent_begun_by(node, "Intrinsic_Function_Reference")
            or node
        )
        path = find_parent_of_kind(reference, "Data_Ref")
        if (
            path is not None
            and find_parent_begun_by(reference, "Data_Ref") is None
        ):
            continue

        variable = _find_read_reference(str(node).lower(), part, scopes)
        if variable is not None:
            yield VariableReference(variable, path or reference)


def _find_read_reference(
    name: str, at: Base, scopes: Scopes
) -> Change | Base | None:
    """Follow a read to a variable or a possible pointer result."""
    selector = scopes.find_reference(name, at)
    if isinstance(selector, Change):
        return selector

    # A separate VOLATILE statement may hide the array binding of size(1).
    # Look up its exposure where the selector was written.
    if kind_of(selector) == "Intrinsic_Function_Reference":
        path = [get_reference_name(selector)]
    else:
        path = scopes.read_variable_path(selector, selector)
    if (
        path
        and scopes.names.look_at(selector).find_exposure(path[0]) is not None
    ):
        return Change(path[0], selector)

    # A selector expression has a fixed value unless the call itself
    # designates a pointer target.
    if kind_of(selector) not in DEFINED_OPERATIONS and calls_function(
        selector, selector, scopes
    ):
        return selector
    return None


def list_own_statements(routine: Routine) -> Iterator[Base]:
    """
    List the statements and comments whose changes a routine's summary
    counts as its own: those of its execution part, and its comments anywhere
    but in its internal routines.

    A comment of a host counts too, but in the host's statements and
    routines: a line that only OpenMP compiles may give a name a meaning.
    For ``subroutine step(v)`` with the body ``v = 1``, it lists ``v = 1``.
    """
    for scope in routine.chain:
        for part in list_children(scope):
            kind = kind_of(part)
            if kind in _ROUTINE_PARTS or (
                scope is not routine.node and kind == "Execution_Part"
            ):
                continue

            for node in walk(part):
                if kind_of(node) == "Comment" or (
                    kind == "Execution_Part" and kind_of(node).endswith("_Stmt")
                ):
                    yield node


def _read_statement(
    statement: Base,
    scopes: Scopes,
    routines: SourceRoutines,
    compiles_openmp: bool,
) -> _Changes:
    """
    Read what a statement, or a comment, may change by itself, and the calls
    it makes.

    A comment changes nothing, unless it is a directive (see
    ``_read_comment``, and ``ChangeSummaries.compiles_openmp`` for
    ``compiles_openmp``).
    """
    qualified = scopes.routine.qualified
    kind = kind_of(statement)
    if kind == "Comment":
        return _read_comment(statement, scopes, routines, compiles_openmp)

    changes = _Changes()

    if kind not in _KNOWN_STATEMENTS:
        changes.reasons.add(
            Reason(
                qualified,
                ReasonKind.UNRECOGNIZED_STATEMENT,
                "has a statement that the summary does not recognize: "
                + collapse_blanks(statement),
            )
        )
        return changes

    if kind == "Pointer_Assignment_Stmt":
        # A routine that a procedure pointer points to may be handed to
        # **Outside code** with it.
        # A pointer of **Outside code** hands it its target.
        target = _read_actual(
            get_pointer_target(statement), statement, scopes, routines
        )
        changes.handed = changes.handed.join(Handed(routines=target.routines))
        if any(
            _is_outside_variable(list_names_in(item)[0], statement, scopes)
            for item in list_reassociated_objects(statement)
        ):
            changes.hand(target)

    if routines.defines_io and kind in TRANSFERRING:
        changes.reasons.add(
            Reason(
                qualified,
                ReasonKind.UNRESOLVED_CALL,
                "may run a routine of defined input or output: "
                + collapse_blanks(statement),
            )
        )

    parts = (
        [
            part
            for part in list_children(statement)
            if isinstance(part, Base) and not kind_of(part).endswith("_Stmt")
        ]
        if kind in _HOLDING
        else [statement]
    )
    _add_calls(statement, parts, scopes, routines, changes)

    if kind in _HOLDING:
        return changes

    found = list_changed_names(statement, scopes)
    unknown = found.describe_unknown_groups()
    if unknown is not None:
        changes.reasons.add(
            Reason(qualified, ReasonKind.UNSEEN_VARIABLE, unknown)
        )

    # A call changes what its callee changes.
    changed = found.named if kind != "Call_Stmt" else []
    for change in [
        *(
            scopes.find_standing_for(change.name, change.at)
            for change in changed
        ),
        *(scopes.find_standing_for(name, statement) for name in found.objects),
    ]:
        _add_change(change, scopes, changes)

    # A namelist READ changes the objects of its group also where the
    # routine sees them by another name or by none.
    for variable in found.object_variables:
        if isinstance(variable, Variable):
            changes.variables.add(variable)
        elif variable is not None:
            changes.reasons.add(
                Reason(
                    qualified,
                    ReasonKind.UNSEEN_VARIABLE,
                    "reads a namelist group of an object that the sources"
                    " do not show: " + collapse_blanks(statement),
                )
            )

    # A namelist READ may store into any object of its group.
    if (
        kind == "Read_Stmt" and get_namelist_group(statement) is not None
    ) or any(
        scopes.may_designate_pointer(node, node)
        or scopes.may_designate_target(node, node)
        if change_kind is ChangeKind.STORE
        else scopes.may_go_through_pointer_to(node, node)
        for node, change_kind in list_changed_references(statement)
    ):
        changes.stores_aliased = True
    return changes


def _read_comment(
    comment: Base,
    scopes: Scopes,
    routines: SourceRoutines,
    compiles_openmp: bool,
) -> _Changes:
    """
    Read what a comment of the routine of ``scopes`` may change.

    ``!$fort active(s%on)`` changes ``s`` as an assignment to ``s%on`` does.
    An OpenMP directive changes the list items of its clauses with no
    statement doing it (see ``_read_changed_items``):
    ``!$omp parallel do linear(k)`` changes ``k``.
    With ``default(private)``, it changes each variable that the statements
    of its construct name and that no clause keeps.
    Without ``compiles_openmp`` (see ``ChangeSummaries.compiles_openmp``), a
    line that only OpenMP compiles changes nothing; with it, the summary
    does not recognize such a line.
    Either way it does not recognize a directive of another sentinel, such
    as ``!$acc update self(mode)``, nor an OpenMP directive that may run a
    routine (see ``_may_run_routine``), whose last line goes on, or whose
    clauses it does not know.
    The line that opens a directive tells for the lines that continue it.
    """
    changes = _Changes()
    qualified = scopes.routine.qualified

    def add_reason(text: str) -> _Changes:
        changes.reasons.add(
            Reason(qualified, ReasonKind.UNRECOGNIZED_STATEMENT, text)
        )
        return changes

    def add_item(designator: str, at: Base) -> None:
        reference = Fortran2003.Data_Ref(designator)
        name = list_names_in(reference)[0]
        _add_change(scopes.find_standing_for(name, at), scopes, changes)
        if scopes.may_designate_pointer(
            reference, at
        ) or scopes.may_designate_target(reference, at):
            changes.stores_aliased = True

    try:
        active = read_active_variable(comment)
    except ValueError:
        return add_reason(
            "has a residency directive that the summary does not recognize: "
            + collapse_blanks(comment)
        )

    if active is not None:
        add_item(active, comment)
        return changes

    if _OTHER_DIRECTIVE.match(str(comment)):
        return add_reason(
            "has a directive that is not OpenMP's: " + collapse_blanks(comment)
        )

    if OPENMP_ONLY_LINE.match(str(comment)):
        if not compiles_openmp:
            return changes
        return add_reason(
            "has a line that only OpenMP compiles: " + collapse_blanks(comment)
        )

    directive = read_directive(comment)
    if directive is None:
        return add_reason(
            "has an OpenMP directive that does not end: "
            + collapse_blanks(comment)
        )
    if not directive:
        return changes

    written = "!$omp " + collapse_blanks(directive)
    redefinitions = read_redefinitions(
        scopes, scopes.routine.list_blocks_at(comment), routines
    )
    if _may_run_routine(directive, redefinitions, routines.declares_reductions):
        return add_reason(
            "has an OpenMP directive that may run a routine: " + written
        )

    read = _read_changed_items(directive)
    if read is None:
        return add_reason(
            "has an OpenMP directive that the summary does not recognize: "
            + written
        )

    # Executable directives can synchronize threads even when they
    # change no variables, as with a barrier.
    changes.may_access_external_state = read.name not in _DECLARING | {
        "threadprivate"
    }

    named = [(item, comment) for item in read.items]
    if read.kept is not None:
        statements = _list_construct_statements(comment, read.name, scopes)
        if statements is None:
            return add_reason(
                "has an OpenMP construct whose end the summary does not"
                " find: " + written
            )
        named += [
            (name, statement)
            for statement in statements
            for name in list_names_in(statement)
            if name not in read.kept
            and _may_name_variable(name, statement, scopes)
        ]

    for name, at in named:
        add_item(name, at)
    return changes


def _may_name_variable(name: str, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether ``name`` at the node ``at`` of a routine may stand for a
    variable: not where the scope that names it makes it a routine, a
    namelist group or an enumerator.
    A procedure pointer counts, as a PRIVATE clause that lists it does.
    """
    found = scopes.names.look_at(at).find_meaning(name)
    if not isinstance(found, Declared):
        return True

    scope = scopes.names.modules.read_declaring(found)
    return found.name not in scope.not_variables or found.name in scope.pointers


class _ChangedItems(NamedTuple):
    """
    What an OpenMP directive changes by itself (see ``_read_changed_items``).
    """

    # The words of its name: ``parallel do``.
    name: str

    # The lower-case names that its clauses change.
    items: list[str]

    # With ``default(private)``, the lower-case names that its clauses keep
    # (see ``_KEEPING``); None without it.
    kept: frozenset[str] | None


def _read_changed_items(directive: str) -> _ChangedItems | None:
    """
    Read the lower-case names that an OpenMP directive changes, its lines
    joined (see ``openmp_directives.read_directive``).

    ``parallel do private(k) reduction(+: s) schedule(static)`` changes ``k``
    and ``s``: in the construct, they name copies that start undefined or at
    the identity of the reduction, and ``s`` gets its result after it.
    ``default(private)`` makes such a copy of each other name that the
    construct names, but those that ``shared`` or ``firstprivate`` list.
    A directive of ``_DECLARING`` changes nothing: ``declare target(table)``.
    Returns None where the summary does not know the directive or one of its
    clauses (see ``_OPENMP_DIRECTIVES`` and ``_CLAUSES``), and where a list
    item is no name.
    """
    named = _split_directive_name(directive)
    if named is None:
        return None
    if named.name in _DECLARING:
        return _ChangedItems(named.name, [], None)

    items = (
        list(named.last.arguments)
        if named.last.word == "depobj" and named.last.arguments is not None
        else []
    )
    privatizing = False
    for clause in named.clauses:
        if clause.word == "default":
            arguments = [
                argument.lower() for argument in clause.arguments or ()
            ]
            if arguments == ["private"]:
                privatizing = True
            elif len(arguments) != 1 or arguments[0] not in _INERT_DEFAULTS:
                return None
            continue

        listed = _read_list(clause)
        if listed is None:
            return None
        items += listed

    if not all(NAME.fullmatch(item) for item in items):
        return None
    kept = frozenset(
        item.lower()
        for clause in named.clauses
        if clause.word in _KEEPING
        for item in _split_items(clause.arguments or ()) or ()
    )
    return _ChangedItems(
        named.name,
        [item.lower() for item in items],
        kept if privatizing else None,
    )


class _NamedDirective(NamedTuple):
    """An OpenMP directive split into its name and its clauses."""

    # The words of its name: ``critical``.
    name: str

    # The last word of its name, with its argument: ``critical (update)``.
    last: DirectivePart

    clauses: list[DirectivePart]


def _split_directive_name(directive: str) -> _NamedDirective | None:
    """
    Split an OpenMP directive, its lines joined, into its name and clauses.

    Returns None where the summary knows no directive of its first words
    (see ``_OPENMP_DIRECTIVES``).
    """
    parts = read_parts(directive)
    if not parts:
        return None

    length = next(
        (
            length
            for length in range(len(parts), 0, -1)
            if _is_directive_name(parts[:length])
        ),
        None,
    )
    if length is None:
        return None
    return _NamedDirective(
        " ".join(part.word for part in parts[:length]),
        parts[length - 1],
        parts[length:],
    )


def _list_construct_statements(
    opening: Base, name: str, scopes: Scopes
) -> list[Base] | None:
    """
    List the statements of the construct that the OpenMP directive
    ``opening``, of the name ``name``, opens in the routine of ``scopes``:
    those up to its end directive, or the DO loop after a loop directive.

    ``!$omp parallel``, ``k = mode`` and ``!$omp end parallel`` give
    ``k = mode``.
    Returns None where no end directive follows, or no DO loop follows a
    directive of ``_LOOP_CONSTRUCTS``.
    """
    nodes = [
        node
        for part in list_children(scopes.routine.node)
        if kind_of(part) not in _ROUTINE_PARTS
        for node in walk(part)
    ]
    place = next(
        (place for place, node in enumerate(nodes) if node is opening), None
    )
    if place is None:
        return None

    after = nodes[place + 1 :]
    if name in _LOOP_CONSTRUCTS:
        loop = next(
            (node for node in after if kind_of(node).endswith("_Stmt")), None
        )
        if loop is None or kind_of(loop) not in _OPENING_LOOPS:
            return None
        return [
            node
            for node in walk(get_parent(loop))
            if kind_of(node).endswith("_Stmt")
        ]

    # A construct of the same name may nest in it.
    depth = 0
    statements = []
    for node in after:
        if kind_of(node).endswith("_Stmt"):
            statements.append(node)
            continue
        if kind_of(node) != "Comment":
            continue

        directive = read_directive(node)
        named = _split_directive_name(directive) if directive else None
        if named is not None and named.name == name:
            depth += 1
        elif named is not None and named.name == "end " + name:
            if depth == 0:
                return statements
            depth -= 1
    return None


def _is_directive_name(parts: Sequence[DirectivePart]) -> bool:
    """
    Tell whether the first parts of a directive name one that
    ``_OPENMP_DIRECTIVES`` holds.

    The last part may hold the argument of the name: ``critical (update)``.
    """
    name = " ".join(part.word for part in parts)
    return (
        name in _OPENMP_DIRECTIVES
        and all(part.arguments is None for part in parts[:-1])
        and (parts[-1].arguments is None or name in _TAKING_ARGUMENT)
    )


def _read_list(clause: DirectivePart) -> list[str] | None:
    """
    Read the list items that a clause changes, one token each:
    ``["s", "t"]`` of ``reduction(max: s, t)``, none of ``nowait``.

    Returns None for a clause that ``_CLAUSES`` does not hold, and where an
    item is more than one token.
    """
    listing = _CLAUSES.get(clause.word)
    if listing is _Listing.NONE:
        return []

    arguments = clause.arguments or ()
    colon = arguments.index(":") if ":" in arguments else None
    if listing is _Listing.AFTER_COLON and colon is not None:
        listed = arguments[colon + 1 :]
    elif listing is _Listing.BEFORE_COLON:
        listed = arguments[:colon]
    elif listing is _Listing.AFTER_ANY_COLON:
        listed = arguments if colon is None else arguments[colon + 1 :]
    elif listing is _Listing.ALL:
        listed = arguments
    else:
        return None

    return _split_items(listed)


def _split_items(listed: Sequence[str]) -> list[str] | None:
    """
    Split the tokens of a list into its items, one token each: ``["s", "t"]``
    of ``s, t``.

    Returns None where an item is more than one token.
    """
    if len(listed) % 2 == 0 or any(token != "," for token in listed[1::2]):
        return None
    return list(listed[::2])


def _may_run_routine(
    directive: str, redefinitions: Redefinitions, declares_reductions: bool
) -> bool:
    """
    Tell whether an OpenMP directive may run a routine, the text of its lines
    joined (see ``openmp_directives.read_directive``).

    It may not where the arguments of each of its clauses hold only the tokens
    of ``openmp.list_tokens``, no operator that ``redefinitions``
    give a routine of the sources, and each reduction is one that OpenMP
    defines:
    ``parallel do schedule(dynamic, 1000) reduction(+:s)`` runs none.
    Where ``declares_reductions``, a source declares a reduction, which may
    give ``+`` of a type a combiner of its own: then any reduction may.
    A directive that declares a reduction may: its combiner runs where a
    clause names it.
    """
    if _DECLARING_REDUCTION.match(directive):
        return True

    tokens = list_tokens(directive)
    if tokens is None:
        return True

    # Whether the token stands before the ``:`` that ends the reduction
    # identifier of its clause: ``+`` of ``reduction(task, +: s)``.
    awaiting_identifier = False
    depth = 0
    for place, token in enumerate(tokens):
        if token == "(":
            # In the arguments of a clause, a name followed by ``(`` may be a
            # function reference.
            if depth > 0 and NAME.fullmatch(tokens[place - 1]):
                return True
            if depth == 0:
                awaiting_identifier = (
                    place > 0 and tokens[place - 1].lower() in _REDUCING
                )
                if awaiting_identifier and declares_reductions:
                    return True
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0 or (depth == 0 and awaiting_identifier):
                return True
        elif depth == 1 and token == ":" and awaiting_identifier:
            if tokens[place - 1].lower() not in _INTRINSIC_REDUCTIONS:
                return True
            awaiting_identifier = False
        elif (
            depth > 0
            and not awaiting_identifier
            and _OPERATOR.fullmatch(token)
            and _may_redefine(token, redefinitions)
        ):
            return True
    return depth != 0


def _may_redefine(operator: str, redefinitions: Redefinitions) -> bool:
    """
    Tell whether ``redefinitions`` give an intrinsic operator a routine of the
    sources.
    """
    return bool(
        read_generic_specs(f"operator({operator})") & redefinitions.specs
    )


def list_explicit_calls(part: Base, scopes: Scopes) -> Iterator[Base]:
    """Yield CALL statements and function references in a syntax tree."""
    for node in walk_nodes(part):
        if kind_of(node) == "Call_Stmt" or calls_function(node, node, scopes):
            yield node


def _add_calls(
    node_at: Base,
    parts: Sequence[Base],
    scopes: Scopes,
    routines: SourceRoutines,
    changes: _Changes,
) -> None:
    """Add the calls of a statement or expression, looking in its parts."""
    for part in parts:
        for node in list_explicit_calls(part, scopes):
            for call in list_calls(node, scopes, routines):
                _add_call(call, node, scopes, routines, changes)

    for call in list_hidden_calls(node_at, parts, scopes, routines):
        _add_call(call, node_at, scopes, routines, changes)


def _add_call(
    call: Call,
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
    changes: _Changes,
) -> None:
    """
    Add a call at the node ``at`` to what a statement changes.

    It runs its routines, with what their **Actual arguments** designate, or
    gives the reason why it may run another.

    A routine whose **Dummy arguments** the actual arguments cannot match,
    by their number or their keywords, is none that the call runs: a
    generic interface may have such specific routines.
    Where a routine of the sources takes the actual arguments by their
    types, no **Outside code** that the name may also bring runs (see
    ``callees.takes_arguments``).
    """
    qualified = scopes.routine.qualified
    callees = call.callees
    changes.may_access_external_state |= (
        call.implicit_binding or callees.external_state
    )
    if call.binding is not None and (
        call.receiver is None
        or not callees.routines
        or not scopes.has_fixed_binding(call.receiver, call.binding, at)
    ):
        changes.may_access_external_state = True

    if callees.reason is not None:
        changes.reasons.add(
            Reason(qualified, ReasonKind.UNRESOLVED_CALL, callees.reason)
        )

    matched: list[tuple[Callee, dict[str, Base]]] = []
    for callee in callees.routines:
        dummies = routines.dummy_names[callee.routine]
        associated: dict[str, Base] = {}
        for value, name in pair_call_arguments(dummies, call.actuals, callee):
            if name is None:
                break
            associated[name] = value
        else:
            if callee.passed is not None and call.receiver is not None:
                associated[callee.passed] = call.receiver
            matched.append((callee, associated))

    outside = [
        (code, found)
        for code in callees.outside
        if (
            found := _match_actuals(
                code.list_written_dummies(),
                call.actuals,
            )
        )
        is not None
    ]
    if call.receiver is None and any(
        takes_arguments(callee.routine, found, at, scopes, routines)
        for callee, found in matched
    ):
        # The routines of one generic interface take no call together.
        outside = []
    if call.receiver is not None:
        # The object of a type-bound call of **Outside code** goes to it.
        for code, found in outside:
            if code.interface is None:
                found["passed object"] = call.receiver
            elif code.passed is not None:
                found[code.passed] = call.receiver
    if (callees.routines or callees.outside) and not (matched or outside):
        changes.reasons.add(
            Reason(
                qualified,
                ReasonKind.UNMATCHED_ARGUMENTS,
                "calls a routine whose dummy arguments its arguments do not"
                " match: " + collapse_blanks(at),
            )
        )

    for callee, found in matched:
        changes.calls.append(
            _Call(
                callee.routine,
                {
                    dummy: _read_actual(actual, at, scopes, routines)
                    for dummy, actual in found.items()
                },
            )
        )
    for code, found in outside:
        _add_outside_call(code, found, at, scopes, routines, changes)


def _match_actuals(
    dummies: Sequence[str] | None, actuals: Sequence[Base]
) -> dict[str, Base] | None:
    """
    Match the **Actual arguments** of a call to the **Dummy arguments**
    ``dummies`` (see ``arguments.match_actuals_to_dummies``).

    Without ``dummies``, each actual argument is for one of its own, by its
    place.
    Returns None where they do not match.
    """
    if dummies is None:
        return {
            str(place): get_actual_value(actual)
            for place, actual in enumerate(actuals)
        }
    return map_actual_arguments(dummies, actuals)


def _add_outside_call(
    code: OutsideCode,
    matched: Mapping[str, Base],
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
    changes: _Changes,
) -> None:
    """
    Add a call at the node ``at`` of **Outside code**, with its **Actual
    arguments** by their **Dummy arguments**, to what a statement changes.

    It changes each actual argument whose dummy argument its interface gives
    neither INTENT(IN) nor VALUE, all where none tells, and keeps each but
    for a VALUE one.
    The routine of a defined operation changes no operand, and keeps one
    only through a pointer: once it returns, a pointer to a dummy argument
    is undefined unless the actual argument has TARGET.
    It may run each routine of the sources that it was handed.
    """
    changes.calls.append(
        _Call(
            DESCRIBED_OUTSIDE if code.described else OUTSIDE,
            {},
        )
    )
    interface = code.interface
    if interface is not None:
        changed = list_changed_dummies(interface, scopes.names.modules)
    else:
        changed = frozenset() if code.defines_operation else matched.keys()
    copied = frozenset() if interface is None else list_value_dummies(interface)
    for dummy, actual in matched.items():
        read = _read_actual(actual, at, scopes, routines)

        # It may store through a pointer component of what it is given.
        if read.variable is not None and scopes.may_hold_pointer(actual, at):
            read = read._replace(aliased=True)
        if dummy in changed:
            changes.change(read)
        if code.defines_operation:
            read = read._replace(variable=None)
        if dummy not in copied:
            changes.hand(read, code.described)


def _has_pointer_result(callees: Callees, routines: SourceRoutines) -> bool:
    """Tell whether a known callee returns a pointer."""
    return any(
        callee.routine in routines.pointer_results
        for callee in callees.routines
    )


def _read_actual(
    actual: Base, at: Base, scopes: Scopes, routines: SourceRoutines
) -> _Actual:
    """
    Read what an **Actual argument** of a call at the node ``at`` designates:
    the variable it starts from, and whether it may go through a pointer, or
    the routine that it names.

    ``a`` for ``a(i)%b``; nothing for ``k + 1`` or ``f(k)``.
    A reference to a function whose result is a pointer designates its
    target: it goes through a pointer.
    """
    kind = kind_of(actual)
    if calls_function(actual, at, scopes):
        return _Actual(
            None,
            kind not in DEFINED_OPERATIONS
            and _has_pointer_result(
                resolve_call(actual, scopes, routines), routines
            ),
        )

    if kind == "Name":
        callees = resolve_name_at(str(actual).lower(), at, scopes, routines)
        if callees is not None:
            unresolved = (
                None
                if callees.reason is None
                else Reason(
                    scopes.routine.qualified,
                    ReasonKind.UNRESOLVED_CALL,
                    f"hands outside code {actual}, and outside code then "
                    + callees.reason,
                )
            )
            return _Actual(
                None,
                False,
                routines=frozenset(
                    callee.routine
                    for callee in callees.routines
                    if not callee.routine.startswith(INTRINSIC)
                ),
                unresolved=unresolved,
            )

    path = scopes.read_variable_path(actual, at)
    if path is None:
        return _Actual(None, False)

    standing = scopes.find_reference(path[0], at)
    if not isinstance(standing, Change):
        # A selector such as get() may designate a pointer target.
        return _read_actual(standing, standing, scopes, routines)

    variable = find_variable_at(standing.name, standing.at, scopes)
    aliased = scopes.may_designate_pointer(
        actual, at
    ) or scopes.may_designate_target(actual, at)
    outside = _is_outside_variable(standing.name, standing.at, scopes)
    if isinstance(variable, Reason):
        return _Actual(None, aliased, variable, outside=outside)
    return _Actual(variable, aliased, outside=outside)


def _add_change(change: Change, scopes: Scopes, changes: _Changes) -> None:
    """
    Add the change of the variable that a name stands for (see
    ``Scopes.find_standing_for``), or why the sources do not show it.
    """
    variable = find_variable_at(change.name, change.at, scopes)
    if isinstance(variable, Reason):
        changes.reasons.add(variable)
    elif variable is not None:
        changes.variables.add(variable)


def find_variable_at(
    name: str, at: Base, scopes: Scopes
) -> Variable | Reason | None:
    """
    Find the variable that ``name`` stands for at the node ``at`` of a
    routine.

    A variable of a BLOCK construct that keeps its value counts as one of the
    routine's own.
    A name that no scope names is an implicit variable of the routine.
    Returns a reason where the sources do not show what the name means, and
    where it may be an implicit variable of a host.
    Returns None for a variable of a BLOCK construct that ends with it.
    """
    routine = scopes.routine
    lookup = scopes.names.look_at(at)
    found = lookup.find_meaning(name)
    unseen = Reason(
        routine.qualified,
        ReasonKind.UNSEEN_VARIABLE,
        f"changes {name}, which the sources do not show",
    )
    if found is None:
        return (
            unseen
            if _may_be_host_implicit(name, scopes)
            else Variable(routine.qualified, name)
        )
    if not isinstance(found, Declared):
        # A valid program has no two variables of one name at hand: where
        # the sources show one, a module that they do not hold has none.
        # Where they show none, the name is that module's or an implicit
        # variable, which is the routine's own or may be a host's.
        origins = lookup.find_origins(name)
        if origins is None or len(origins.declared) > 1:
            return unseen
        if not origins.declared:
            return (
                unseen
                if _may_be_host_implicit(name, scopes)
                else Variable(routine.qualified, name)
            )
        found = origins.declared[0]
    if is_block_local(found):
        block = scopes.names.modules.read_declaring(found)
        if block.find_one_call_local(found.name) is None:
            return Variable(routine.qualified, name)
        return None
    return Variable(scopes.names.read_scope_name(found), found.name)


def _may_be_host_implicit(name: str, scopes: Scopes) -> bool:
    """
    Tell whether a name that no scope of a routine declares may be an
    implicit variable of a host routine: one whose own statements name it,
    where no IMPLICIT NONE of it or around it rules implicit variables out.
    """
    hosts = scopes.routine.hosts
    for host in hosts:
        implicit = [
            normalize(statement)
            for statement in walk(find_part(host, "Specification_Part"))
            if kind_of(statement) == "Implicit_Stmt"
        ]
        if implicit:
            if implicit[0] == "implicitnone":
                return False
            break
    return any(
        name in list_names_in(find_part(host, part))
        for host in hosts
        if not is_unit(host)
        for part in ("Specification_Part", "Execution_Part")
    )


def _is_outside_variable(name: str, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether ``name`` at the node ``at`` of a routine is a variable of
    **Outside code**: only modules that no source holds may bring it.
    """
    lookup = scopes.names.look_at(at)
    if isinstance(lookup.find_meaning(name), Declared):
        return False

    origins = lookup.find_origins(name)
    return (
        origins is not None
        and not origins.declared
        and bool(origins.outside or origins.intrinsic)
    )


def _write_step(statement: Base, scopes: Scopes) -> ChangeStep:
    """Write a statement of the routine of ``scopes`` as a ``ChangeStep``."""
    return ChangeStep(scopes.routine.qualified, collapse_blanks(statement))


def _hands_variable(
    variable: Variable | None, changes: _Changes | ChangeSummary
) -> bool:
    """Tell whether statements hand a variable, or any pointer for None."""
    if variable is None:
        return changes.handed.aliased
    return variable in changes.handed.variables


def _changes_variable(
    variable: Variable, changes: _Changes | ChangeSummary
) -> bool:
    """Tell whether ``changes`` name a change of ``variable``."""
    return variable in changes.variables


def _freeze(changes: _Changes | ChangeSummary) -> FollowedChanges:
    """
    Freeze what statements change, their calls applied, or what a summary
    names.
    """
    return FollowedChanges(
        frozenset(changes.variables),
        changes.stores_aliased,
        frozenset(changes.reasons),
    )


def _apply_calls(
    changes: _Changes, summaries: Mapping[str, ChangeSummary]
) -> _Changes:
    """
    Add to what statements change by themselves what their calls change, as
    the summaries of their callees tell.

    A call changes what its callee changes, and each **Actual argument** for
    a **Dummy argument** through which the callee may change it.
    It hands **Outside code** what its callee hands, and each actual argument
    for a dummy argument that the callee hands.
    """
    applied = _Changes(
        variables=set(changes.variables),
        stores_aliased=changes.stores_aliased,
        reasons=set(changes.reasons),
    )
    applied.handed = changes.handed
    for call in changes.calls:
        summary = summaries[call.callee]
        applied.variables |= summary.variables
        applied.stores_aliased |= summary.stores_aliased
        applied.reasons |= summary.reasons

        # The callee's own variables reach the caller as its arguments.
        handed = summary.handed
        applied.handed = applied.handed.join(
            handed._replace(
                variables=frozenset(
                    variable
                    for variable in handed.variables
                    if variable.scope != call.callee
                )
            )
        )
        for dummy, actual in call.actuals.items():
            if dummy in summary.changed_dummies:
                applied.change(actual)
            if Variable(call.callee, dummy) in handed.variables:
                applied.hand(actual)
    return applied


def _summarize(changes: _Changes, routine: _Routine) -> ChangeSummary:
    """
    Summarize what a routine changes from what its statements and their calls
    change.

    Its own variables are left out but those that outlive its call.
    """
    return ChangeSummary(
        variables=frozenset(
            variable
            for variable in changes.variables
            if variable.scope != routine.qualified
            or (
                variable.name not in routine.escaping
                and (routine.saves_all or variable.name in routine.outliving)
            )
        ),
        changed_dummies=routine.changed_dummies,
        stores_aliased=changes.stores_aliased,
        reasons=frozenset(changes.reasons),
        handed=changes.handed,
    )


def _model_intrinsic_routine(
    name: str, intrinsic: IntrinsicRoutine
) -> _Routine:
    """Model an intrinsic routine as one of the sources."""
    qualified = INTRINSIC + name
    return _Routine(
        qualified=qualified,
        changed_dummies=intrinsic.changed,
        escaping=frozenset(intrinsic.dummies),
        outliving=frozenset(),
        saves_all=False,
        own_changes=_Changes(
            handed=Handed(
                frozenset(
                    Variable(qualified, dummy) for dummy in intrinsic.handed
                )
            )
        ),
    )


def _model_outside_routine(qualified: str, routines: Iterable[str]) -> _Routine:
    """
    Model **Outside code** as a routine of the sources: it calls each routine
    of the sources that it was handed.
    """
    return _Routine(
        qualified=qualified,
        changed_dummies=frozenset(),
        escaping=frozenset(),
        outliving=frozenset(),
        saves_all=False,
        own_changes=_Changes(
            calls=[_Call(each, {}) for each in sorted(routines)]
        ),
    )


def _follow_calls(
    bound_variables: frozenset[Variable],
    routines: Iterable[_Routine],
    called_from_outside: frozenset[str] | None,
) -> dict[str, ChangeSummary]:
    """
    Summarize each routine, following its calls, and the intrinsic routines
    and **Outside code** that they may call.

    **Outside code** runs the routines ``called_from_outside`` and those that
    the routines hand it, and may change the variables ``bound_variables``
    by their names; that which the description names runs only the routines
    handed to it.
    A routine that the sources do not show, handed to it, gives each a reason.
    With None, no call can reach outside code. Taking the address of a
    routine, as in ``c_funloc(cb)``, does not require its body.

    Routines that call each other are summarized together: each summary
    grows from what the routine changes by itself until no summary grows.
    """
    routines = list(routines)
    intrinsic = [
        _model_intrinsic_routine(name, routine)
        for name, routine in INTRINSIC_ROUTINES.items()
    ]
    summaries = {
        routine.qualified: _summarize(_Changes(), routine)
        for routine in [*routines, *intrinsic]
    }
    growing = True
    while growing:
        growing = False
        outside = []
        if called_from_outside is not None:
            handed = Handed(routines=called_from_outside)
            for routine in routines:
                handed = handed.join(summaries[routine.qualified].handed)
            unrestricted = _model_outside_routine(
                OUTSIDE, handed.routines | handed.described_routines
            )
            unrestricted.own_changes.variables.update(bound_variables)
            outside = [
                unrestricted,
                _model_outside_routine(
                    DESCRIBED_OUTSIDE, handed.described_routines
                ),
            ]
            for model in outside:
                model.own_changes.reasons.update(handed.reasons)
                summaries.setdefault(
                    model.qualified, _summarize(_Changes(), model)
                )
        for routine in [*routines, *intrinsic, *outside]:
            summary = _summarize(
                _apply_calls(routine.own_changes, summaries), routine
            )
            if summary != summaries[routine.qualified]:
                summaries[routine.qualified] = summary
                growing = True
    return summaries
