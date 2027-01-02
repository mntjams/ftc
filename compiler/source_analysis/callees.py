"""
The **Routines** that a call of the sources may run.

``resolve_call`` takes a call of a routine's body to every routine that it may
run: the specific routines of a generic interface or of an operator that take
its arguments, each possible binding, an intrinsic subroutine, or
**Outside code**. ``list_hidden_calls`` does so for what no name shows, such as
a defined assignment.
Where a call may run what the sources do not show, it gives the reason.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fnmatch import fnmatchcase
from itertools import compress
from typing import NamedTuple

from fparser.two.Fortran2003 import Data_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.accepted_forms import Refusal, find_refusals
from compiler.frontend.arguments import (
    Pairing,
    pair_arguments,
)
from compiler.frontend.changed_references import (
    list_reassociated_objects,
    list_transferred_items,
)
from compiler.frontend.control_flow import TRANSFERRING
from compiler.frontend.dummies import read_passing
from compiler.frontend.openmp import list_directives
from compiler.frontend.resolver import (
    Declared,
    Origins,
    Resolver,
    is_operation,
    list_constructs_at,
    list_specification_statements,
    read_scope_names,
)
from compiler.frontend.syntax import (
    INTRINSIC_FUNCTIONS,
    KEYWORD_ARGUMENTS,
    HeaderBinding,
    declares_routine_pointers,
    find_declared_length,
    find_header,
    find_parent_past,
    find_part,
    find_result_type_spec,
    get_actual_value,
    get_assignment_target,
    get_assignment_value,
    get_bound_name,
    get_call_receiver,
    get_declared_binding,
    get_designator,
    get_generic_name,
    get_header_binding,
    get_initial_target,
    get_keyword,
    get_namelist_group,
    get_operator,
    get_parent,
    get_reference_name,
    get_result_name,
    get_routine_interface,
    get_routine_name,
    is_declared_pure,
    is_header,
    kind_of,
    list_actual_arguments,
    list_declared_names,
    list_entity_names,
    list_operands,
    list_parts,
    list_reference_parts,
    list_written_in,
    parse_alone,
    read_base_name,
    read_binding_label,
    read_character_literal,
    read_constant_definitions,
    read_generic_specs,
    require_part,
    unwrap_parentheses,
    walk_ancestors,
    walk_nodes,
)
from compiler.frontend.uses import OPENMP_MODULE, read_use_statement
from compiler.source_analysis.associations import (
    DeclaredStart,
    Scopes,
)
from compiler.source_analysis.names import (
    ASSIGNMENT,
    CALL_REFERENCES,
    DEFINED_OPERATIONS,
    DERIVED_TYPE,
    Modules,
    Named,
    Names,
    Redefinitions,
    ScopedName,
    Variable,
    VisibleNames,
    declaration_keeps_value,
    list_specific_names,
    list_subscripts,
    read_derived_type_name,
    read_path,
)
from compiler.source_analysis.openmp_directives import read_directive
from compiler.source_analysis.routines import (
    Declaration,
    collapse_blanks,
    find_entity_initializer,
    is_module,
    list_dummy_names,
    list_interface_bodies,
    list_names_in,
    list_type_declarations,
    normalize,
    read_declarations,
    read_entity_name,
    read_header,
    read_routine_name,
)
from compiler.source_analysis.source_types import (
    ObjectType,
    SourceType,
    SourceTypes,
    TypeBinding,
    read_source_types,
)
from compiler.source_analysis.value_types import (
    INTRINSIC_OPERATIONS,
    Category,
    RoutineTypes,
    ValueType,
    ValueTypes,
    combine_matches,
    declares_intrinsic,
    join_types,
    match_arguments_by_type,
    match_derived,
    match_type,
    may_be_redefined,
    read_routine_types,
    read_type_spec,
)

# The qualified name that stands for all **Outside code**.
# It calls each routine of the sources that the sources hand it.
OUTSIDE = "$outside"

# The one that stands for the routines that the description names **Outside
# code** (see ``SourceRoutines.outside_code``).
# It calls each routine of the sources that the sources hand to them.
DESCRIBED_OUTSIDE = "$outside::described"

# The prefix of the qualified names that stand for intrinsic routines:
# ``$intrinsic::move_alloc``.
INTRINSIC = "$intrinsic::"

# The routines that a scope writes.
_ROUTINES = frozenset({"Subroutine_Subprogram", "Function_Subprogram"})

# An intrinsic type spec, in normalized text: ``real(8)``, ``character(*)``.
_INTRINSIC_TYPE = re.compile(
    r"(?:integer|real|doubleprecision|complex|doublecomplex|logical"
    r"|character)(?![a-z0-9_])"
)

# An IMPLICIT statement, in normalized text, that may give a name a derived
# type: ``implicittype(grid)(g)``.
_IMPLICIT_DERIVED = re.compile(r"(?:type|class)\(")

# A line that only OpenMP compiles, a comment here, and that may declare or
# rename a type, a binding or a **Receiver**: ``!$ procedure :: fill``.
# ``!$ use omp_lib`` is common and does not.
_OPENMP_DECLARATION = re.compile(
    r"(?im)^[ \t]*!\$[ \t]+(?:(?:type|class|procedure|generic|private"
    r"|associate|select|block)\b|use\b(?![^\n]*\bomp_lib\b))"
)

# Operations whose operands a Routine can receive as Actual arguments.
OPERATIONS = DEFINED_OPERATIONS | INTRINSIC_OPERATIONS | {"Assignment_Stmt"}

# The nodes that hold the **Actual arguments** of a call by name.
_CALLING = CALL_REFERENCES | {
    "Call_Stmt",
    "Intrinsic_Function_Reference",
    "Part_Ref",
}

# What gives a derived type a routine of defined input or output:
# ``generic :: write(formatted) => write_point`` or
# ``interface read(unformatted)``.
_DEFINED_IO = re.compile(r"(?i)\b(?:read|write)\s*\(\s*(?:un)?formatted\s*\)")


def _declares_reduction(text: str) -> bool:
    """Tell whether a directive may give a reduction its own combiner."""
    try:
        return any(
            re.match(r"(?i)declare\s*reduction\b", directive.text)
            for directive in list_directives(text.splitlines())
        )
    except ValueError:
        # The statement analysis reports the unreadable directive.
        return True


class IntrinsicRoutine(NamedTuple):
    """An intrinsic subroutine, or a function of an intrinsic module."""

    # The names of its **Dummy arguments**, in order.
    dummies: tuple[str, ...]

    # Those through which it may change its **Actual arguments**: those that
    # the standard gives INTENT(OUT) or INTENT(INOUT).
    changed: frozenset[str]

    # Those whose **Actual arguments** it hands to **Outside code**:
    # ``c_loc(x)`` hands it ``x``.
    handed: frozenset[str] = frozenset()

    # Set False only when all effects are confined to the arguments.
    # A collective, for example, synchronizes even with a local result.
    external_state: bool = True


def _declare_intrinsic(
    dummies: str,
    changed: str,
    handed: str = "",
    *,
    external_state: bool = True,
) -> IntrinsicRoutine:
    """
    Declare an intrinsic routine by its dummy arguments, each list in one
    string: ``_declare_intrinsic("cptr fptr", "fptr")`` for
    ``c_f_procpointer``.
    """
    return IntrinsicRoutine(
        tuple(dummies.split()),
        frozenset(changed.split()),
        frozenset(handed.split()),
        external_state,
    )


_ATOMIC = _declare_intrinsic("atom value stat", "atom stat")
_FETCHING = _declare_intrinsic("atom value old stat", "atom old stat")
_COLLECTIVE = _declare_intrinsic("a result_image stat errmsg", "a stat errmsg")

# The intrinsic subroutines of the standard (Fortran 2023, 16.9).
_STANDARD_SUBROUTINES = {
    "atomic_add": _ATOMIC,
    "atomic_and": _ATOMIC,
    "atomic_cas": _declare_intrinsic(
        "atom old compare new stat", "atom old stat"
    ),
    "atomic_define": _ATOMIC,
    "atomic_fetch_add": _FETCHING,
    "atomic_fetch_and": _FETCHING,
    "atomic_fetch_or": _FETCHING,
    "atomic_fetch_xor": _FETCHING,
    "atomic_or": _ATOMIC,
    "atomic_ref": _declare_intrinsic("value atom stat", "value stat"),
    "atomic_xor": _ATOMIC,
    "co_broadcast": _declare_intrinsic(
        "a source_image stat errmsg", "a stat errmsg"
    ),
    "co_max": _COLLECTIVE,
    "co_min": _COLLECTIVE,
    "co_reduce": _declare_intrinsic(
        "a operation result_image stat errmsg", "a stat errmsg"
    ),
    "co_sum": _COLLECTIVE,
    "cpu_time": _declare_intrinsic("time", "time"),
    "date_and_time": _declare_intrinsic(
        "date time zone values", "date time zone values"
    ),
    "event_query": _declare_intrinsic("event count stat", "count stat"),
    "execute_command_line": _declare_intrinsic(
        "command wait exitstat cmdstat cmdmsg",
        "exitstat cmdstat cmdmsg",
    ),
    "fail_image": _declare_intrinsic("", ""),
    "get_command": _declare_intrinsic(
        "command length status errmsg", "command length status errmsg"
    ),
    "get_command_argument": _declare_intrinsic(
        "number value length status errmsg", "value length status errmsg"
    ),
    "get_environment_variable": _declare_intrinsic(
        "name value length status trim_name errmsg",
        "value length status errmsg",
    ),
    "move_alloc": _declare_intrinsic(
        "from to stat errmsg", "from to stat errmsg"
    ),
    "mvbits": _declare_intrinsic(
        "from frompos len to topos", "to", external_state=False
    ),
    "random_init": _declare_intrinsic("repeatable image_distinct", ""),
    "random_number": _declare_intrinsic("harvest", "harvest"),
    "random_seed": _declare_intrinsic("size put get", "size get"),
    "split": _declare_intrinsic(
        "string set pos back", "pos", external_state=False
    ),
    "system_clock": _declare_intrinsic(
        "count count_rate count_max",
        "count count_rate count_max",
    ),
    # Both forms: ``tokens`` and ``separator``, or ``first`` and ``last``.
    "tokenize": _declare_intrinsic(
        "string set tokens separator first last",
        "tokens separator first last",
        external_state=False,
    ),
}

# The routines of ``iso_c_binding`` that change their arguments or hand them
# to **Outside code**.
_ISO_C_BINDING_ROUTINES = {
    "c_f_pointer": _declare_intrinsic("cptr fptr shape lower", "fptr"),
    "c_f_procpointer": _declare_intrinsic("cptr fptr", "fptr"),
    "c_f_strpointer": _declare_intrinsic("cstrarray fstrptr nchars", "fstrptr"),
    "c_funloc": _declare_intrinsic("x", "", "x", external_state=False),
    "c_loc": _declare_intrinsic("x", "", "x"),
}

# The subroutines of ``ieee_arithmetic`` and ``ieee_exceptions``.
_IEEE_SUBROUTINES = {
    "ieee_get_flag": _declare_intrinsic("flag flag_value", "flag_value"),
    "ieee_get_halting_mode": _declare_intrinsic("flag halting", "halting"),
    "ieee_get_modes": _declare_intrinsic("modes", "modes"),
    "ieee_get_rounding_mode": _declare_intrinsic(
        "round_value radix", "round_value"
    ),
    "ieee_get_status": _declare_intrinsic("status_value", "status_value"),
    "ieee_get_underflow_mode": _declare_intrinsic("gradual", "gradual"),
    "ieee_set_flag": _declare_intrinsic("flag flag_value", ""),
    "ieee_set_halting_mode": _declare_intrinsic("flag halting", ""),
    "ieee_set_modes": _declare_intrinsic("modes", ""),
    "ieee_set_rounding_mode": _declare_intrinsic("round_value radix", ""),
    "ieee_set_status": _declare_intrinsic("status_value", ""),
    "ieee_set_underflow_mode": _declare_intrinsic("gradual", ""),
}

# The intrinsic routines that change their arguments or hand them to
# **Outside code**, and the other intrinsic subroutines.
INTRINSIC_ROUTINES: Mapping[str, IntrinsicRoutine] = {
    **_STANDARD_SUBROUTINES,
    **_ISO_C_BINDING_ROUTINES,
    **_IEEE_SUBROUTINES,
}


# The intrinsic functions of the standard that the parser does not know
# (Fortran 2023, 16.7).
_LATER_INTRINSIC_FUNCTIONS = frozenset(
    {
        "acosd",
        "acospi",
        "asind",
        "asinpi",
        "atan2d",
        "atan2pi",
        "atand",
        "atanpi",
        "cosd",
        "coshape",
        "cospi",
        "failed_images",
        "get_team",
        "image_index",
        "image_status",
        "is_contiguous",
        "lcobound",
        "num_images",
        "out_of_range",
        "rank",
        "reduce",
        "selected_logical_kind",
        "sind",
        "sinpi",
        "stopped_images",
        "tand",
        "tanpi",
        "team_number",
        "this_image",
        "ucobound",
    }
)


class Callee(NamedTuple):
    """A routine that a call may run."""

    # Its qualified name (see ``routines.Routine``), or one that
    # ``INTRINSIC`` starts.
    routine: str

    # The **Dummy argument** that the object of a type-bound call is for:
    # ``self`` for ``obj%grow(n)`` of ``procedure, pass(self) :: grow``.
    # None where the call passes no object.
    passed: str | None = None

    # A caller uses the names of the interface body.
    # Associate those with the implementation by position.
    interface_dummies: tuple[str, ...] | None = None

    # A declaration names an interface the sources do not show.
    # The implementation alone cannot tell which keywords are valid.
    unknown_interface: bool = False


def pair_call_arguments(
    dummies: Sequence[str], actuals: Iterable[Base], target: Callee | None
) -> Pairing:
    """
    Pair the written arguments of a call with the **Dummy arguments** of a
    routine that it may run.

    The object that PASS passes is not written. A caller's own interface gives
    the keywords, and its dummy arguments are the routine's by position.
    """
    if target is None:
        return pair_arguments(dummies, actuals)

    visible = target.interface_dummies or dummies
    mapped = dict(zip(visible, dummies, strict=False))
    pairing = pair_arguments(
        # Every alternate return occupies a position, even though all map to *.
        [name for name in visible if mapped.get(name) != target.passed],
        actuals,
    )
    return pairing.rename(mapped)


class OutsideCode(NamedTuple):
    """**Outside code** that a call may run."""

    # Its interface body in the sources, which may give its **Dummy
    # arguments** INTENT or VALUE.
    # None where no interface of the sources tells them.
    interface: Base | None = None

    # Whether the description names it (see ``SourceRoutines.outside_code``).
    described: bool = False

    # Whether it is the routine of a defined operation or assignment, which
    # the operation runs with no interface that the sources show.
    # It changes none of its operands, and keeps one only through a pointer
    # (see ``change_summaries``).
    # Other outside code changes its **Actual arguments** where no interface
    # tells.
    defines_operation: bool = False

    # The passed object in the visible interface of a binding.
    passed: str | None = None

    def list_written_dummies(self) -> list[str] | None:
        """List dummy arguments the caller can supply, if known."""
        if self.interface is None:
            return None
        return [
            name
            for name in list_dummy_names(self.interface)
            if name != self.passed
        ]


class OutsideCall(NamedTuple):
    """What remains known about a call of Outside code after rewriting."""

    described: bool
    dummies: tuple[str, ...]
    c_funptrs: frozenset[str]


def may_mean_intrinsic(
    resolver: Resolver, chain: Iterable[Base], name: str, intrinsic: str
) -> bool:
    """Follow USE renames and re-exports of an intrinsic module name."""
    origins = resolver.find_origins(chain, name)
    return (
        name == intrinsic if origins is None else intrinsic in origins.intrinsic
    )


def _list_interface_scopes(node: Base, name: str) -> Iterator[Base]:
    """Look in the interface body, then in its hosts where IMPORT allows."""
    yield node
    for statement in list_specification_statements(node):
        if kind_of(statement) != "Import_Stmt":
            continue
        names = list_names_in(statement)
        if not names or name in names:
            yield from (
                host
                for host in walk_ancestors(node)
                if is_module(host)
                or kind_of(host)
                in {*_ROUTINES, "Main_Program", "Block_Construct"}
            )
            return


def read_outside_call(code: OutsideCode, modules: Modules) -> OutsideCall:
    """Keep the dummy arguments that accept a C function pointer."""
    node = code.interface
    if node is None:
        return OutsideCall(code.described, (), frozenset())

    dummies = list_dummy_names(node)
    pointers: set[str] = set()
    for name, declaration in read_declarations(node).items():
        derived = DERIVED_TYPE.fullmatch(normalize(declaration.dtype))
        if derived is None or name not in dummies:
            continue
        chain = _list_interface_scopes(node, derived[1])
        if may_mean_intrinsic(modules.resolver, chain, derived[1], "c_funptr"):
            pointers.add(name)
    return OutsideCall(code.described, dummies, frozenset(pointers))


class DummyRoutine(NamedTuple):
    """The routine and dummy name that identify a callback argument."""

    routine: str
    name: str


class MissingBody(NamedTuple):
    """A visible interface whose implementation the sources do not show."""

    reason: str
    interface: Base
    passed: str | None = None


class Callees(NamedTuple):
    """The routines that a call may run, or why it may run another."""

    routines: tuple[Callee, ...] = ()
    outside: tuple[OutsideCode, ...] = ()

    # Why the call may run a routine besides these, such as ``calls
    # configure, which no source defines``.
    # Reasons with known interfaces are kept separately in missing.
    unresolved: str | None = None

    # An intrinsic can depend on external state even when its arguments
    # never change, as IMAGE_STATUS does.
    external_state: bool = False

    # A known caller can supply a target without proving completeness.
    dummies: tuple[DummyRoutine, ...] = ()

    # Keep these reasons separate until the call supplies its keywords.
    missing: tuple[MissingBody, ...] = ()

    # Whether the reference may run no routine of the sources at all: a
    # structure constructor, an intrinsic function or an intrinsic operation.
    may_run_none: bool = False

    @property
    def reason(self) -> str | None:
        """Explain why the possible targets are incomplete."""
        if not self.missing:
            return self.unresolved
        reasons = [self.unresolved] if self.unresolved else []
        reasons.extend(item.reason for item in self.missing)
        return "; ".join(dict.fromkeys(reasons))


def join_callees(found: Iterable[Callees]) -> Callees:
    """Join the routines that one call may run by each of several meanings."""
    found = list(found)
    reasons = [item.unresolved for item in found if item.unresolved]
    return Callees(
        tuple(
            dict.fromkeys(
                callee for callees in found for callee in callees.routines
            )
        ),
        # Bindings of one interface can pass the object differently.
        # Use identity because parser nodes are unhashable.
        tuple(
            {
                (id(code.interface), code.passed): code
                for callees in found
                for code in callees.outside
            }.values()
        ),
        "; ".join(dict.fromkeys(reasons)) if reasons else None,
        external_state=any(callees.external_state for callees in found),
        dummies=tuple(dummy for callees in found for dummy in callees.dummies),
        missing=tuple(body for callees in found for body in callees.missing),
        may_run_none=any(callees.may_run_none for callees in found),
    )


# A routine that a module that no source holds may add to a generic interface.
_UNSEEN_SPECIFIC = Callees(outside=(OutsideCode(),))

# What a call may run.
Target = Callee | OutsideCode | MissingBody


def _list_known_targets(found: Callees) -> list[Target]:
    """List the targets that the sources show at least an interface of."""
    return [*found.routines, *found.outside, *found.missing]


def _select_targets(found: Callees, kept: Iterable[Target]) -> Callees:
    """Keep only these targets, and the reason why a call may run another."""
    kept = list(kept)
    return found._replace(
        routines=tuple(t for t in kept if isinstance(t, Callee)),
        outside=tuple(t for t in kept if isinstance(t, OutsideCode)),
        missing=tuple(t for t in kept if isinstance(t, MissingBody)),
    )


# What each specific name of one generic interface runs: a routine, or the
# routines of a binding and its overrides.
# One that ``may_run_none`` stands for another meaning of the name, such as a
# structure constructor.
Specifics = tuple[Callees, ...]


class _Candidates(NamedTuple):
    """What a name may run, before the arguments of a call choose."""

    # What it runs whatever the arguments are.
    fixed: Callees = Callees()

    # The generic interfaces that give it specific routines.
    generics: tuple[Specifics, ...] = ()

    # Whether the first interface is the nearest scope's: a call that fits one
    # of its routines runs none of the scopes around.
    nearest_first: bool = False

    def join(self) -> Callees:
        """Join the routines of a name without arguments."""
        return join_callees(
            [
                self.fixed,
                *(found for specifics in self.generics for found in specifics),
            ]
        )._replace(may_run_none=False)


class SourceRoutines(NamedTuple):
    """
    What a call needs to know of the routines of the sources, each by its
    qualified name (see ``routines.Routine``).
    """

    # The lower-case names of the **Dummy arguments** of each routine, in
    # order, and of each of ``INTRINSIC_ROUTINES`` by its ``INTRINSIC`` name.
    dummy_names: Mapping[str, tuple[str, ...]]

    # The functions whose result is a pointer.
    pointer_results: frozenset[str]

    # The types that each routine of the sources declares.
    signatures: Mapping[str, RoutineTypes]

    # Whether a source gives a derived type a routine of defined input or
    # output, which a READ, WRITE or PRINT statement may run.
    defines_io: bool

    # The routines with a form that is not accepted, each with that form (see
    # ``accepted_forms``).
    # What their bodies do is unknown.
    refused: Mapping[str, str] = {}

    # Whether a source may declare a reduction for OpenMP, whose combiner a
    # reduction clause may run (see ``_declares_reduction``).
    declares_reductions: bool = False

    # The routines with BIND(C), which **Outside code** may call, and those
    # with a form that is not accepted, which may have it.
    bound_to_c: frozenset[str] = frozenset()

    # The variables of modules with BIND(C), which **Outside code** may
    # change by their names.
    bound_variables: frozenset[Variable] = frozenset()

    # Those whose binding labels the sources give, by their labels:
    # ``{"step": ("config::step",)}`` for ``subroutine step() bind(c)``.
    labels: Mapping[str, tuple[str, ...]] = {}

    # The routines that a procedure pointer points to as its declaration
    # makes it, ``procedure(f), pointer :: pp => f`` or
    # ``type(solver) :: s = solver(f)``.
    # **Outside code** that is handed the pointer may call them.
    pointer_targets: frozenset[str] = frozenset()

    # What the specific bindings of each name run.
    bindings: Mapping[str, Callees] = {}

    # The names of the procedure pointer components of those types.
    pointer_components: frozenset[str] = frozenset()

    # Whether a module that no source holds may define derived types, whose
    # bindings are **Outside code**.
    outside_types: bool = False

    # The derived types of the sources, by which a **Receiver** excludes
    # bindings.
    types: SourceTypes = SourceTypes()

    # What each binding with a routine runs.
    bound: Mapping[TypeBinding, Callees] = {}

    # The routines that the bindings of the types of the sources run, where
    # the type extends one that no source defines: **Outside code** may call
    # them on such an object.
    outside_overrides: frozenset[str] = frozenset()

    # Whether OpenMP may compile declarations that these texts do not show
    # (see ``_OPENMP_DECLARATION``).
    hides_declarations: bool = False

    # The routines that an application's description names **Outside code**,
    # by lower-case names or patterns such as ``mpi_*``.
    # One that the sources give no body follows the rule of outside code,
    # also where an interface without BIND(C) declares it.
    outside_code: tuple[str, ...] = ()

    # What each interface block in the sources gives an operator or assignment,
    # by its generic spec (see ``syntax.read_generic_specs``) and its node.
    operators: Mapping[str, Mapping[int, Specifics]] = {}

    # The types that list bindings for each generic name, operator or
    # assignment.
    generic_types: Mapping[str, tuple[SourceType, ...]] = {}

    # The types that each interface body declares, by its node.
    interface_types: Mapping[int, RoutineTypes] = {}


def read_source_routines(
    texts: Sequence[str],
    trees: Sequence[Base],
    units: Mapping[str, Base],
    routines: Sequence[Scopes],
    modules: Modules,
    lookups: Sequence[VisibleNames],
    outside_code: Iterable[str] = (),
) -> SourceRoutines:
    """
    Read what calls need to know of the routines ``routines`` of the sources
    ``texts`` (see ``SourceRoutines``).

    ``units`` maps the modules of the sources by name (see
    ``routines.map_modules``).
    ``outside_code`` names routines that are **Outside code** (see
    ``SourceRoutines.outside_code``).
    """
    refusals: dict[int, Refusal] = {}
    for tree in trees:
        refusals.update(find_refusals(tree).routines)
    refused = {
        scopes.routine.qualified: refusals[id(scopes.routine.node)].form
        for scopes in routines
        if id(scopes.routine.node) in refusals
    }
    known = SourceRoutines(
        refused=refused,
        dummy_names={
            **{
                INTRINSIC + name: routine.dummies
                for name, routine in INTRINSIC_ROUTINES.items()
            },
            **{
                scopes.routine.qualified: list_dummy_names(scopes.routine.node)
                for scopes in routines
            },
        },
        pointer_results=frozenset(
            scopes.routine.qualified
            for scopes in routines
            if _has_pointer_result(scopes.names)
        ),
        signatures={
            scopes.routine.qualified: read_routine_types(scopes.names)
            for scopes in routines
        },
        defines_io=any(_DEFINED_IO.search(text) for text in texts),
        declares_reductions=any(_declares_reduction(text) for text in texts),
        # An ENTRY statement of a refused routine may give a binding label.
        # Without that label here, a label that is not found stays unknown.
        bound_to_c=frozenset(
            scopes.routine.qualified
            for scopes in routines
            if scopes.routine.qualified in refused
            or _binds_to_c(read_header(scopes.routine.node))
        ),
        labels=_collect_labels(routines),
        bound_variables=frozenset(
            variable
            for name, unit in units.items()
            for variable in _list_bound_variables(name, unit)
        ),
        outside_types=any(
            modules.resolver.may_bring_any_name(read_use_statement(statement))
            for tree in trees
            for statement in walk(tree)
            if kind_of(statement) == "Use_Stmt"
        ),
        hides_declarations=any(map(_OPENMP_DECLARATION.search, texts)),
        outside_code=tuple(pattern.lower() for pattern in outside_code),
    )
    return _read_derived_types(known, lookups)


def list_scope_lookups(
    units: Mapping[str, Base], routines: Sequence[Scopes], modules: Modules
) -> list[VisibleNames]:
    """Look up names in units, routine bodies and BLOCK specifications."""
    return [
        *(VisibleNames((unit,), name, modules) for name, unit in units.items()),
        *(scopes.names for scopes in routines),
        *(
            scopes.names.look_at(part)
            for scopes in routines
            for execution in list_parts(scopes.routine.node, "Execution_Part")
            for block in walk(execution)
            if kind_of(block) == "Block_Construct"
            if (part := find_part(block, "Specification_Part")) is not None
        ),
    ]


def _pass_operands(callees: Callees) -> Callees:
    """Pass the operands of an operation by position, even for PASS."""
    return callees._replace(
        routines=tuple(
            callee._replace(passed=None) for callee in callees.routines
        ),
        outside=tuple(code._replace(passed=None) for code in callees.outside),
        missing=tuple(body._replace(passed=None) for body in callees.missing),
    )


def _read_derived_types(
    known: SourceRoutines, lookups: Sequence[VisibleNames]
) -> SourceRoutines:
    """
    Read what the derived types, the interfaces of operators and assignment,
    and the procedure pointers that the scopes of ``lookups`` declare run.
    """
    types = read_source_types(lookups)
    bound = {
        binding: _bind(
            _resolve_name(binding.syntax.routine, each.lookup, known),
            binding.syntax.attributes,
            known,
        )
        for each in types
        for binding in each.specifics.values()
        if not binding.deferred
    }
    by_name: dict[str, list[Callees]] = {}
    for binding, found in bound.items():
        by_name.setdefault(binding.syntax.name, []).append(found)

    generic_types: dict[str, list[SourceType]] = {}
    operators: dict[str, dict[int, Specifics]] = {}
    pointer_components: set[str] = set()
    pointer_targets: set[str] = set()

    for each in types:
        for name in each.generics:
            generic_types.setdefault(name, []).append(each)

    for lookup in lookups:
        owner = lookup.innermost
        parts = list_parts(owner, "Specification_Part")
        for item in walk(list(parts)):
            kind = kind_of(item)
            if kind == "Proc_Component_Def_Stmt":
                pointer_components.update(list_declared_names(item))
            elif kind in {"Proc_Decl", "Part_Ref", "Structure_Constructor"}:
                # ``solver(f)`` may parse as an array element.
                given = (
                    [get_initial_target(item)]
                    if kind == "Proc_Decl"
                    else map(get_actual_value, list_actual_arguments(item))
                )
                pointer_targets.update(
                    callee.routine
                    for target in given
                    if kind_of(target) == "Name"
                    for callee in _find_candidates(
                        str(target).lower(), lookup, known
                    )
                    .join()
                    .routines
                    if not callee.routine.startswith(INTRINSIC)
                )
            elif kind == "Interface_Block":
                for spec in read_generic_specs(
                    str(require_part(item, "Interface_Stmt"))
                ):
                    operators.setdefault(spec, {})[id(item)] = tuple(
                        _resolve_name(name, lookup, known)
                        for name in list_specific_names(item)
                    )

    return known._replace(
        pointer_targets=frozenset(pointer_targets),
        bindings={name: join_callees(found) for name, found in by_name.items()},
        pointer_components=frozenset(pointer_components),
        types=types,
        bound=bound,
        outside_overrides=frozenset(
            callee.routine
            for binding, found in bound.items()
            if binding.owner.extends_unknown()
            for callee in found.routines
        ),
        operators=operators,
        generic_types={
            name: tuple(owners) for name, owners in generic_types.items()
        },
        interface_types={
            id(body): read_routine_types(
                VisibleNames(
                    (body, *lookup.list_scopes()),
                    get_routine_name(header),
                    lookup.modules,
                )
            )
            for lookup in lookups
            for body, header in list_interface_bodies(lookup.innermost)
        },
    )


def _list_bound_variables(name: str, unit: Base) -> Iterator[Variable]:
    """
    List the variables of the module ``name`` that BIND(C) gives a binding
    label, by an attribute or by a BIND statement.
    """
    for variable, declared in read_declarations(unit).items():
        if "bind(" in normalize(declared.attributes):
            yield Variable(name, variable)
    for statement in list_specification_statements(unit):
        if kind_of(statement) == "Bind_Stmt":
            for variable in list_entity_names(statement):
                if not variable.startswith("/"):
                    yield Variable(name, variable)


def _binds_to_c(header: Base) -> bool:
    """Tell whether a **Header** has a BIND clause; a main program's none."""
    return is_header(header) and get_header_binding(header) is not None


def _has_pointer_result(names: Names) -> bool:
    """Tell whether a routine is a function whose result is a pointer."""
    header = read_header(names.node)
    return (
        kind_of(header) == "Function_Stmt"
        and get_result_name(header) in names.scopes[0].pointers
    )


def resolve_c_binding(
    binding: HeaderBinding,
    name: str,
    lookup: VisibleNames,
    routines: SourceRoutines,
) -> tuple[str, ...] | None:
    """Return local definitions, () for outside code or None when unknown."""
    if not routines.bound_to_c:
        return ()
    label = _read_source_label(binding, name, lookup)
    if label is None:
        return None
    if not label:
        # NAME='' has no C label.
        # Only an external of the same Fortran name can implement it.
        external = qualify_external(name)
        return (external,) if external in routines.dummy_names else ()
    if label in routines.labels:
        return routines.labels[label]
    if len(routines.bound_to_c) != sum(map(len, routines.labels.values())):
        return None
    return ()


class _CharacterValue(NamedTuple):
    initializer: Base
    length: str


def _find_label_value(owner: Base, name: str) -> _CharacterValue | None:
    """Read a character named constant and its declared length."""
    for declaration in list_type_declarations(owner):
        for entity in declaration.entities:
            if read_entity_name(entity) != name:
                continue
            length = find_declared_length(declaration.statement, entity)
            declared = "1" if length is None else str(length)
            initial = find_entity_initializer(entity)
            if initial is None:
                for statement in list_specification_statements(owner):
                    if kind_of(statement) == "Parameter_Stmt":
                        initial = read_constant_definitions(statement).get(name)
                        if initial is not None:
                            break
            if initial is not None:
                return _CharacterValue(initial, declared)
    return None


# Avoid materializing huge CHARACTER objects while evaluating a label.
_MAX_LABEL_LENGTH = 65536


def _read_source_label(
    binding: HeaderBinding, name: str, lookup: VisibleNames
) -> str | None:
    """Read a C label including named constants and concatenations."""

    constants: dict[ScopedName, str | None] = {}

    def evaluate(value: Base, visible: VisibleNames) -> str | None:
        value = unwrap_parentheses(value)
        if kind_of(value) == "Name":
            origin = visible.find_meaning(str(value).lower())
            if not isinstance(origin, Declared):
                return None
            declared = visible.enter_declaring(origin)
            owner = declared.innermost
            key = ScopedName(id(owner), origin.name)
            if key not in constants:
                # A cycle leaves the name unknown while it is evaluated.
                constants[key] = None
                initial = _find_label_value(owner, origin.name)
                if initial is not None:
                    text = evaluate(initial.initializer, declared)
                    if text is not None and initial.length != "*":
                        length = declared.find_constant_value(initial.length)
                        if length is None or length > _MAX_LABEL_LENGTH:
                            return None
                        text = text[: max(0, length)].ljust(length)
                    constants[key] = text
            return constants[key]
        if kind_of(value) == "Intrinsic_Function_Reference":
            function = get_reference_name(value)
            actuals = list_actual_arguments(value)
            if function in {"achar", "char"}:
                arguments = pair_arguments(
                    ("i", "kind"), actuals
                ).find_matched()
                if not arguments or "i" not in arguments:
                    return None
                code = visible.find_constant_value(str(arguments["i"]))

                # The supported compilers use ASCII for C label characters.
                return (
                    chr(code) if code is not None and 0 <= code < 128 else None
                )
            arguments = pair_arguments(
                ("string", "ncopies"), actuals
            ).find_matched()
            if not arguments or "string" not in arguments:
                return None
            text = evaluate(arguments["string"], visible)
            if text is None:
                return None
            if function == "trim":
                return text.rstrip(" ")
            if function == "adjustl":
                return text.lstrip(" ").ljust(len(text))
            if function == "adjustr":
                return text.rstrip(" ").rjust(len(text))
            if function == "repeat" and "ncopies" in arguments:
                count = visible.find_constant_value(str(arguments["ncopies"]))
                if (
                    count is not None
                    and 0 <= count <= _MAX_LABEL_LENGTH
                    and len(text) * count <= _MAX_LABEL_LENGTH
                ):
                    return text * count
            return None
        if kind_of(value) == "Level_3_Expr" and get_operator(value) == "//":
            parts = []
            for part in list_operands(value):
                text = evaluate(part, visible)
                if text is None:
                    return None
                parts.append(text)
            if sum(map(len, parts)) > _MAX_LABEL_LENGTH:
                return None
            return "".join(parts)
        return read_character_literal(value)

    return read_binding_label(
        binding, name, lambda value: evaluate(value, lookup)
    )


def _collect_labels(
    routines: Sequence[Scopes],
) -> dict[str, tuple[str, ...]]:
    """
    Collect the routines with BIND(C) whose binding labels the sources give,
    by their labels.
    """
    labels: dict[str, tuple[str, ...]] = {}
    for scopes in routines:
        routine = scopes.routine
        header = read_header(routine.node)
        binding = get_header_binding(header) if is_header(header) else None
        if binding is None:
            continue

        # Names in the header precede declarations in the body.
        lookup = (
            scopes.names.enter(routine.hosts[0])
            if routine.hosts
            else scopes.names
        )
        label = _read_source_label(binding, get_routine_name(header), lookup)
        if label is not None:
            labels[label] = (*labels.get(label, ()), routine.qualified)
    return labels


def find_passed_dummy(
    attributes: Sequence[str], dummies: Sequence[str]
) -> str | None:
    """Find the dummy supplied by a receiver, or None for NOPASS."""
    if "nopass" in attributes:
        return None
    named = next(
        (
            attribute.removeprefix("pass(").removesuffix(")")
            for attribute in attributes
            if attribute.startswith("pass(")
        ),
        None,
    )

    return named or next(iter(dummies), None)


def _bind(
    callees: Callees, attributes: Sequence[str], routines: SourceRoutines
) -> Callees:
    """
    Give the routines of a binding the **Dummy argument** that the object of
    a type-bound call is for: the one that PASS names, else the first.
    """
    if "nopass" in attributes:
        return callees

    def bind_object(callee: Callee) -> Callee:
        dummies = routines.dummy_names[callee.routine]
        written = callee.interface_dummies or dummies
        passed = find_passed_dummy(attributes, written)
        if passed is not None and callee.interface_dummies is not None:
            passed = dict(zip(written, dummies, strict=False)).get(passed)
        return callee._replace(passed=passed)

    return callees._replace(
        routines=tuple(bind_object(callee) for callee in callees.routines),
        outside=tuple(
            code._replace(
                passed=find_passed_dummy(
                    attributes, list_dummy_names(code.interface)
                )
            )
            if code.interface is not None
            else code
            for code in callees.outside
        ),
        missing=tuple(
            body._replace(
                passed=find_passed_dummy(
                    attributes, list_dummy_names(body.interface)
                )
            )
            for body in callees.missing
        ),
    )


class Call(NamedTuple):
    """One call that a node of a routine's body makes."""

    callees: Callees

    # Its **Actual arguments**.
    # An operation starts with none.
    # Once the export identifies a defined assignment it supplies both
    # operands by position, including the receiver of a type-bound call.
    actuals: Sequence[Base]

    # The object that a type-bound call passes (see ``Callee.passed``).
    receiver: Base | None = None
    binding: str | None = None

    # An operation, assignment or finalization may run a binding
    # without identifying its receiver.
    implicit_binding: bool = False

    # For copy protection the exporter needs each operation's own operands.
    operation: Base | None = None


class MatchedCall(NamedTuple):
    """One routine that accepts the argument positions and keywords."""

    callee: Callee
    arguments: dict[str, Base]


def match_arguments(
    call: Call, dummies: Sequence[str], callee: Callee
) -> dict[str, Base] | None:
    """
    Match a call to one interface by position, keyword and receiver.

    Returns None where an argument is misplaced.
    """
    matched = pair_call_arguments(dummies, call.actuals, callee).find_matched()
    if (
        matched is not None
        and callee.passed is not None
        and call.receiver is not None
    ):
        matched[callee.passed] = call.receiver
    return matched


def match_calls(call: Call, routines: SourceRoutines) -> Iterator[MatchedCall]:
    """
    Pair a call's arguments with each routine they can name.

    Where the arguments fit none, the call has a reason why it may run another
    routine (see ``_keep_fitting_targets``).
    """
    for callee in call.callees.routines:
        dummies = routines.dummy_names[callee.routine]
        arguments = match_arguments(call, dummies, callee)
        if arguments is not None:
            yield MatchedCall(callee, arguments)


def _describe_misfit(
    call: Call,
    target: Callee | OutsideCode | MissingBody,
    routines: SourceRoutines,
) -> str | None:
    """
    Describe why the arguments of a call cannot be for the **Dummy arguments**
    of a target: ``unknown keyword n in call to flow::scale``.

    Returns None where they can, and where the sources do not show the dummy
    arguments.
    """
    if isinstance(target, Callee):
        name = target.routine.removeprefix(INTRINSIC)
        signature = routines.signatures.get(target.routine)
        optional = None if signature is None else signature.optional
        pairing = pair_call_arguments(
            routines.dummy_names[target.routine], call.actuals, target
        )
    elif target.interface is None:
        return None
    else:
        name = read_routine_name(target.interface)
        optional = {
            dummy
            for dummy, passing in read_passing(target.interface).items()
            if passing.is_optional
        }
        dummies = list_dummy_names(target.interface)
        pairing = pair_arguments(
            [dummy for dummy in dummies if dummy != target.passed],
            call.actuals,
        )

    if pairing.misplaced is not None:
        return pairing.misplaced.describe(name)
    if optional is not None:
        for dummy in pairing.missing:
            if dummy not in optional:
                return f"missing argument {dummy} in call to {name}"
    return None


def _keep_fitting_targets(call: Call, routines: SourceRoutines) -> Call:
    """
    Keep the targets whose **Dummy arguments** the arguments of a call can be
    for.

    The specific routines of a generic interface, and the bindings of one name
    in several types, differ in them: the call runs none of the others.
    Where the arguments fit no target, all targets stay and the call may run
    another routine, for the reason that the first one gives. So a call never
    looks as if it ran nothing.
    The targets of a call through an interface that the sources do not show stay
    too: its keywords may be others.
    """
    found = call.callees
    targets = (*found.routines, *found.outside, *found.missing)
    misfits = [_describe_misfit(call, target, routines) for target in targets]
    hidden = [
        isinstance(target, Callee) and target.unknown_interface
        for target in targets
    ]
    fitting = [
        target
        for target, misfit, unseen in zip(targets, misfits, hidden, strict=True)
        if misfit is None or unseen
    ]
    reasons = [found.unresolved]
    if targets and not fitting:
        fitting = list(targets)
        reasons.append(misfits[0])
    elif any(hidden) and (
        any(get_keyword(actual) is not None for actual in call.actuals)
        or any(
            misfit is not None and unseen
            for misfit, unseen in zip(misfits, hidden, strict=True)
        )
    ):
        reasons.append("calls a routine through an unknown interface")

    return call._replace(
        callees=found._replace(
            routines=tuple(t for t in fitting if isinstance(t, Callee)),
            outside=tuple(t for t in fitting if isinstance(t, OutsideCode)),
            missing=tuple(t for t in fitting if isinstance(t, MissingBody)),
            unresolved="; ".join(filter(None, reasons)) or None,
        )
    )


def _choose_targets(
    call: Call,
    candidates: _Candidates,
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> Call:
    """
    Give a call at ``at`` the routines that its arguments fit (see
    ``_choose_specifics``).

    Where they fit none of a generic name, all stay, and the call may run
    another routine.
    """
    kept = [candidates.fixed]
    for specifics in candidates.generics:
        choice = _choose_specifics(
            _Alternative(call, specifics), at, values, routines
        )
        kept += choice.kept
        if choice.taken and candidates.nearest_first:
            break

    fits_none = len(kept) == 1 and kept[0] == Callees()
    if fits_none and any(candidates.generics):
        every = candidates.join()
        reason = _describe_misfit(
            call, _list_known_targets(every)[0], routines
        ) or (
            f"calls {call.binding or get_reference_name(at)}, of which no"
            " routine takes the arguments"
        )
        return call._replace(callees=every._replace(unresolved=reason))
    return _keep_fitting_targets(
        call._replace(callees=join_callees(kept)), routines
    )


class _Alternative(NamedTuple):
    """One generic interface that may give a reference its routine."""

    # The reference as this interface means it: ``a = b`` passes ``a`` as the
    # **Receiver** of a binding, and both sides to other routines.
    call: Call

    specifics: Specifics

    # Whether the sources show that the interface is one for this reference.
    # A binding of an object of unknown type may be another type's.
    certain: bool = True


class _Choice(NamedTuple):
    """The routines of one generic interface that a reference may run."""

    kept: list[Callees]

    # Whether the arguments surely fit one: the others then don't run.
    taken: bool


def _choose_specifics(
    offered: _Alternative,
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> _Choice:
    """
    Keep the specific routines that the arguments of a reference at ``at`` may
    be for.

    The sources must prove that a routine doesn't take them. Only within one
    generic interface does a routine that surely takes them rule out the
    others: Fortran requires those to differ for every call (Fortran 2018,
    15.4.3.4.5).
    A binding stays with all its overrides: one that an extension declares
    takes what the overridden one does.
    """
    kept: list[Callees] = []
    taking: list[Callees] = []
    for specific in offered.specifics:
        answers = [
            _takes_call(target, offered.call, at, values, routines)
            for target in _list_known_targets(specific)
        ]
        if True in answers:
            taking.append(specific)
        elif not answers or None in answers:
            kept.append(specific)
    return _Choice(taking or kept, bool(taking))


def _choose_alternatives(
    offered: Sequence[_Alternative],
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> _Choice:
    """
    Keep what the operands of an operation or an assignment may run.

    Where a scope sees a routine that surely takes them, no module that no
    source holds may bring it another one that does.
    """
    choices = [
        (_choose_specifics(each, at, values, routines), each.certain)
        for each in offered
    ]
    taken = any(choice.taken for choice, certain in choices if certain)
    return _Choice(
        [
            found
            for choice, certain in choices
            if certain or not taken
            for found in choice.kept
        ],
        taken,
    )


def _find_target_types(
    target: Target, routines: SourceRoutines
) -> RoutineTypes | None:
    """Find what a target declares, None where the sources do not show it."""
    if isinstance(target, Callee):
        return routines.signatures.get(target.routine)
    return routines.interface_types.get(id(target.interface))


def _takes_call(
    target: Target,
    call: Call,
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> bool | None:
    """
    Tell whether a specific routine takes the arguments of a reference at
    ``at``, by their number, keywords, types, kinds and ranks.

    The type of a **Receiver** has already chosen the binding, and an override
    declares an extension of it: here, only its rank counts.
    Returns None where the sources do not tell.
    """
    if isinstance(target, Callee) and target.unknown_interface:
        return None
    if _describe_misfit(call, target, routines) is not None:
        return False

    types = _find_target_types(target, routines)
    if types is None:
        return None
    if isinstance(target, Callee):
        dummies = routines.dummy_names[target.routine]
        pairing = pair_call_arguments(dummies, call.actuals, target)
    else:
        pairing = pair_arguments(
            [name for name in types.dummies if name != target.passed],
            call.actuals,
        )
    arguments = pairing.require_matched()

    # A name of a function is no value of the function's type.
    handed = {
        name
        for name, actual in arguments.items()
        if kind_of(actual) == "Name"
        and resolve_name_at(str(actual).lower(), at, values.scopes, routines)
        is not None
    }
    written = types.leave_out({target.passed, *handed})
    matches = [
        match_arguments_by_type(
            {
                name: actual
                for name, actual in arguments.items()
                if name not in handed
            },
            at,
            written,
            values,
            routines.types,
        ),
        None if handed else True,
    ]
    if target.passed is not None and call.receiver is not None:
        rank = values.read_type(call.receiver, at).rank
        matches.append(_takes_receiver(rank, types))
    return combine_matches(matches)


def _takes_receiver(rank: int | None, types: RoutineTypes) -> bool | None:
    """Tell whether a binding takes an object of ``rank``: a scalar one."""
    if rank == 0:
        return True
    return None if rank is None or types.elemental else False


def _list_bound_specifics(
    object_type: ObjectType,
    name: str,
    routines: SourceRoutines,
    around: Iterable[Base] | None = None,
) -> Specifics:
    """
    List what the specific bindings of a generic name run on an object.

    Each comes with the overrides that the object may have. A PRIVATE generic
    binding counts only where the module of its type is ``around`` the
    reference, and always where ``around`` is not given. GNU Fortran also runs
    it where an extension has an accessible binding of the name.
    """
    modules = None if around is None else set(map(id, around))
    accessible = modules is None
    names: dict[str, None] = {}
    for each in object_type.type.list_chain():
        if name in each.generics:
            accessible = (
                accessible
                or name not in each.private_generics
                or modules is not None
                and id(each.get_module()) in modules
            )
            if accessible:
                names |= dict.fromkeys(each.generics[name])
    found = (
        join_callees(
            routines.bound[binding]
            for binding in object_type.list_bindings(specific)
        )
        for specific in names
    )
    return tuple(each for each in found if each != Callees())


def _list_alternatives(
    spec: str,
    operands: Sequence[Base],
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> list[_Alternative]:
    """
    List the generic interfaces that an operation or an assignment at ``at``
    may run a routine of: those that it sees, and those of its operands' types.
    """
    lookup = values.scopes.names.look_at(at)
    call = Call(Callees(), operands)
    return [
        *(
            _Alternative(call, interface.specifics, interface.certain)
            for interface in _list_visible_interfaces(spec, lookup, routines)
        ),
        *_list_bound_alternatives(spec, operands, at, values, routines),
    ]


class _VisibleInterface(NamedTuple):
    """A generic interface for an operator or assignment that a scope sees."""

    specifics: Specifics

    # False where only a module that no source holds may bring it.
    certain: bool


def _list_visible_interfaces(
    spec: str, lookup: VisibleNames, routines: SourceRoutines
) -> Iterator[_VisibleInterface]:
    """
    List the interfaces for a generic spec that ``lookup`` sees: those that
    each scope writes, and those that its USE statements bring by this spec.

    ``use m, operator(.near.) => operator(.plus.)`` brings those of ``m`` for
    ``.plus.`` as ``.near.``. A module that no source holds may pass on each
    interface of the sources.
    """
    resolver = lookup.modules.resolver
    unseen: set[str] = set()
    for node in lookup.list_scopes():
        here = resolver.find_origins((node,), spec)
        if here is None:
            unseen.add(spec)
            continue

        unseen.update(brought.original_name for brought in here.outside_names)
        specifics = [
            specific
            for found in here.declared
            if resolver.is_generic(found)
            for specific in _list_specifics(
                found, lookup.enter_declaring(found), routines, None, ()
            )
        ]
        if any(each is _UNSEEN_SPECIFIC for each in specifics):
            unseen.add(spec)
        yield _VisibleInterface(
            tuple(each for each in specifics if each is not _UNSEEN_SPECIFIC),
            certain=True,
        )

    for name in sorted(unseen):
        for specifics in routines.operators.get(name, {}).values():
            yield _VisibleInterface(specifics, certain=False)


def _list_bound_alternatives(
    spec: str,
    operands: Sequence[Base],
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> Iterator[_Alternative]:
    """
    List the generic bindings that an operation or an assignment may run.

    Each operand can be the **Receiver**. GNU Fortran asks the types of the
    operands in turn, and takes a binding of one that passes the other one.
    Where the sources do not show the type of an operand, it may be any type of
    the sources.
    """
    around = values.scopes.names.look_at(at).list_scopes()

    # Whether an operand before gives the operation bindings of its own.
    asked = False
    for place, operand in enumerate(operands):
        given = values.read_type(operand, at)
        if given.intrinsic is not None or (
            given.derived is not None and given.derived.of_standard
        ):
            continue

        known = _find_object_type(given, routines)
        possible = (
            [known]
            if known is not None
            else [
                ObjectType(each, polymorphic=True)
                for each in routines.generic_types.get(spec, ())
            ]
        )
        others = [*operands[:place], *operands[place + 1 :]]
        for object_type in possible:
            specifics = _list_bound_specifics(
                object_type, spec, routines, around
            )
            passing = [
                all(
                    _may_receive(target, place, routines)
                    for target in _list_known_targets(specific)
                )
                for specific in specifics
            ]
            yield _Alternative(
                Call(Callees(), others, operand),
                tuple(compress(specifics, passing)),
                certain=known is not None,
            )
            yield _Alternative(
                Call(Callees(), operands),
                tuple(
                    _pass_operands(specific)
                    for specific, passes in zip(specifics, passing, strict=True)
                    if not (passes or asked)
                ),
                certain=known is not None,
            )
        asked = known is not None and any(
            spec in each.generics for each in known.type.list_chain()
        )


def _find_object_type(
    given: ValueType, routines: SourceRoutines
) -> ObjectType | None:
    """
    Find the type that gives an object its bindings.

    None where the sources do not show the type, or all types that it extends.
    """
    if (
        given.derived is None
        or given.derived.definition is None
        or routines.hides_declarations
    ):
        return None
    found = routines.types.get_type(given.derived.definition)
    if found is None or found.extends_unknown():
        return None
    return ObjectType(found, given.derived.polymorphic)


def _may_receive(target: Target, place: int, routines: SourceRoutines) -> bool:
    """Tell whether a binding may pass its object as the operand ``place``."""
    if isinstance(target, Callee):
        dummies = routines.dummy_names[target.routine]
    elif target.interface is None:
        return True
    else:
        dummies = list_dummy_names(target.interface)
    return target.passed not in dummies or dummies.index(target.passed) == place


def find_pure_routine(
    call: Base, scopes: Scopes, at: Base | None = None
) -> Base | None:
    """
    Find the one routine declared PURE that a call by a plain name surely runs.

    It needs no more than the names that the routine of ``scopes`` sees. ``at``
    stands for the place of a call that was parsed on its own. None for any
    other call, such as one by a generic name.
    """
    if kind_of(call) not in _CALLING or kind_of(get_designator(call)) not in {
        "Name",
        "Type_Name",
        "Intrinsic_Name",
    }:
        return None

    resolver = scopes.names.resolver
    found = resolver.find_visible_declaration(
        scopes.routine.list_scopes_at(call if at is None else at),
        get_reference_name(call),
    )
    if not isinstance(found, Declared):
        return None
    return next(
        (
            routine
            for routine in list_written_in(resolver.find_declaring_node(found))
            if read_routine_name(routine) == found.name
            and is_declared_pure(routine)
        ),
        None,
    )


def may_change_argument(
    value: Base, scopes: Scopes, routines: SourceRoutines | None = None
) -> bool:
    """
    Tell whether the call around an **Actual argument** may change it (see
    ``dummies.Passing``).

    ``value`` is a variable that a statement hands on, as
    ``statement_effects.describe`` lists it. The object of a type-bound call,
    what a defined assignment assigns and an argument of a routine that the
    sources do not show may change. Without ``routines``, so may any but that of
    a routine that ``find_pure_routine`` finds.
    """
    call = find_parent_past(
        value,
        {
            *KEYWORD_ARGUMENTS,
            "Actual_Arg_Spec_List",
            "Component_Spec_List",
            "Section_Subscript_List",
        },
    )
    if call is None or kind_of(call) not in _CALLING:
        return True
    if routines is None:
        routine = find_pure_routine(call, scopes)
        if routine is None:
            return True
        by_name = read_passing(routine)
        return any(
            dummy is None or by_name[dummy].may_change()
            for actual, dummy in pair_arguments(
                tuple(by_name), list_actual_arguments(call)
            ).actuals
            if actual is value
        )

    found = list_calls(call, scopes, routines)
    passings = [
        signature.dummies[name].passing
        if (signature := routines.signatures.get(matched.callee.routine))
        is not None
        and name in signature.dummies
        else None
        for each in found
        for matched in match_calls(each, routines)
        for name, actual in matched.arguments.items()
        if actual is value
    ]
    return (
        any(
            each.callees.reason is not None or each.callees.outside
            for each in found
        )
        or not passings
        or any(passing is None or passing.may_change() for passing in passings)
    )


def list_calls(
    node: Base, scopes: Scopes, routines: SourceRoutines
) -> list[Call]:
    """
    List the calls that a node of the body of the routine of ``scopes``
    makes, each with the routines that it may run.

    The node is a CALL statement, a reference that may call a function (see
    ``Scopes.may_name_function``), or a defined operation.
    A name resolves to the routine that the sources define under it, to
    specific routines of a generic interface, to an intrinsic routine, or to
    **Outside code**.
    Each call keeps the routines that its arguments fit, for a generic name,
    a generic binding and an operator also by their types, kinds and ranks (see
    ``_choose_targets``).
    A structure constructor of a derived type and a substring run none.
    ``f(i)%g(j)`` makes two calls where neither ``f`` nor ``g`` is an array.
    """
    return _list_calls(node, make_value_types(scopes, routines), routines)


def _list_calls(
    node: Base, values: ValueTypes, routines: SourceRoutines
) -> list[Call]:
    """List the calls of a node where ``values`` infers types."""
    if kind_of(node) in DEFINED_OPERATIONS:
        found = _resolve_operation(node, node, values, routines)
        return [Call(found.callees, [], implicit_binding=True)]
    if kind_of(node) == "Data_Ref":
        return _list_part_calls(node, values, routines)

    actuals = list_actual_arguments(node)
    designator = get_designator(node)
    if kind_of(designator) == "Procedure_Designator":
        receiver = get_call_receiver(designator)
        binding = get_bound_name(designator)
        return [
            _read_bound_call(binding, receiver, actuals, node, values, routines)
        ]
    if kind_of(designator) not in {"Name", "Type_Name", "Intrinsic_Name"}:
        found = Callees(
            unresolved="calls what the sources do not show: "
            + collapse_blanks(node)
        )
        return [Call(found, actuals)]

    candidates = _find_candidates(
        str(designator).lower(),
        values.scopes.names.look_at(node),
        routines,
        call=node,
    )
    call = Call(Callees(), actuals)
    return [_choose_targets(call, candidates, node, values, routines)]


def _list_part_calls(
    reference: Base, values: ValueTypes, routines: SourceRoutines
) -> list[Call]:
    """
    List the calls that the parts of a reference to a component make: a
    function of its first part, and a type-bound function of a later one,
    where no array has the name (see ``list_calls``).
    """
    path = read_path(reference)
    if path is None:
        found = Callees(
            unresolved="calls what the sources do not show: "
            + collapse_blanks(reference)
        )
        return [Call(found, [])]

    calls: list[Call] = []
    parts = list_reference_parts(reference)
    for place, part in enumerate(parts):
        if kind_of(part) != "Part_Ref" or values.scopes.is_array(
            path[: place + 1], reference
        ):
            continue
        if place == 0:
            calls += _list_calls(part, values, routines)
            continue

        before = parts[:place]
        receiver = (
            before[0]
            if len(before) == 1
            else parse_alone(Data_Ref, "%".join(map(str, before)))
        )
        calls.append(
            _read_bound_call(
                path[place],
                receiver,
                list_actual_arguments(part),
                reference,
                values,
                routines,
            )
        )
    return calls


class _Operation(NamedTuple):
    """What an operator runs."""

    callees: Callees

    # Whether one of these routines surely takes the operands, so that none of
    # a module that no source holds does.
    defined: bool


def _resolve_operation(
    operation: Base,
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
    *,
    outside: bool = False,
) -> _Operation:
    """
    Resolve what an operator runs on its operands at ``at``.

    Where no routine takes them, the intrinsic operation is the meaning left,
    if the operator has one for operands that may be of their types.
    ``outside`` tells that a module that no source holds may define it too.
    """
    operands = list_operands(operation)
    (spec,) = read_generic_specs(f"operator({get_operator(operation)})")
    offered = _list_alternatives(spec, operands, at, values, routines)
    kept, defined = _choose_alternatives(offered, at, values, routines)
    may_be_intrinsic = (
        not defined
        and kind_of(operation) in INTRINSIC_OPERATIONS
        and _may_be_intrinsic_operation(operation, at, values)
    )
    if kept or may_be_intrinsic or outside:
        found = _pass_operands(join_callees(kept))
        return _Operation(
            found._replace(may_run_none=may_be_intrinsic), defined
        )

    every = join_callees(found for each in offered for found in each.specifics)
    reason = (
        f"runs the operator {get_operator(operation).lower()}, which no source"
        " defines"
    )
    if every != Callees():
        reason += " for its operands"
    return _Operation(
        _pass_operands(every)._replace(unresolved=reason), defined=False
    )


def _may_be_intrinsic_operation(
    operation: Base, at: Base, values: ValueTypes
) -> bool:
    """
    Tell whether an operation may be an intrinsic one by the types of its
    operands, as far as the sources show them: none is of a derived type, and
    the types and ranks are not all known.
    """
    given = [values.read_type(each, at) for each in list_operands(operation)]
    return all(each.derived is None for each in given) and any(
        each.category is None or each.rank is None for each in given
    )


def resolve_call(
    call: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees:
    """
    Resolve all calls that a node of a routine's body makes (see
    ``list_calls``).
    """
    return _resolve_call(call, make_value_types(scopes, routines), routines)


def _resolve_call(
    call: Base, values: ValueTypes, routines: SourceRoutines
) -> Callees:
    """Resolve the calls of a node where ``values`` infers types."""
    return join_callees(
        found.callees for found in _list_calls(call, values, routines)
    )


def find_only_routine(found: Callees | None) -> str | None:
    """
    Find the one routine of the sources that a call surely runs, by its
    qualified name: ``flow::scale``.

    None where the call may run another one, and where nothing runs.
    """
    if (
        found is None
        or found.reason is not None
        or found.may_run_none
        or found.outside
        or len(found.routines) != 1
    ):
        return None
    (callee,) = found.routines
    return None if callee.routine.startswith(INTRINSIC) else callee.routine


def resolve_name_at(
    name: str, at: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees | None:
    """
    Resolve the name of a routine at the node ``at`` of a routine, as an
    **Actual argument** names one: ``f`` of ``call apply(f)``.

    Where a module that no source holds may bring the name too, it is the
    routine, or outside code's: both count.
    Returns None where the name is no routine's, such as a variable's.
    """
    return resolve_name_in(name, scopes.names.look_at(at), routines)


def resolve_name_in(
    name: str, lookup: VisibleNames, routines: SourceRoutines
) -> Callees | None:
    """
    Resolve the name of a routine in a routine or a type's declaring scope.

    Returns None where the name is no routine's (see ``resolve_name_at``). One
    that no scope names may be that of an external routine of the sources.
    """
    found = lookup.find_meaning(name)
    if found is None:
        return _resolve_external(name, routines)
    if isinstance(found, Declared):
        meanings: Sequence[Declared] = [found]
    else:
        origins = lookup.find_origins(name)
        meanings = () if origins is None else origins.declared

    for meaning in meanings:
        scope = lookup.modules.read_declaring(meaning)
        declared = scope.declarations.get(meaning.name)
        if meaning.name in scope.not_variables or (
            declared is not None
            and re.search(r"\bexternal\b", declared.attributes)
        ):
            return _find_candidates(name, lookup, routines).join()
    return None


def read_redefinitions(scopes: Scopes, blocks: Iterable[Base]) -> Redefinitions:
    """
    Read what may run, in the routine of ``scopes`` and in its BLOCK
    constructs ``blocks``, a routine that no name shows (see
    ``names.Redefinitions``).
    """
    modules = scopes.names.modules
    redefinitions = modules.read_redefinitions(scopes.routine)
    for block in blocks:
        redefinitions = redefinitions.join(modules.read_redefinitions_in(block))
    return redefinitions


def resolve_end(scopes: Scopes) -> Call:
    """
    Resolve what the ends of the routine of ``scopes`` and of its BLOCK
    constructs may run: **Outside code** that finalizes an object of a type
    from a module that the sources do not hold.

    Only an object that may be of a derived type is finalized there: not a
    dummy argument without INTENT(OUT), nor a SAVE variable.
    ``integer :: k`` finalizes nothing; ``type(handle) :: h`` may.
    """
    routine = scopes.routine
    blocks = [
        block
        for execution in list_parts(routine.node, "Execution_Part")
        for block in walk(execution)
        if kind_of(block) == "Block_Construct"
    ]

    implicit = _may_have_implicit_objects((*blocks, *routine.chain))
    finalizing = [
        block
        for block in blocks
        if implicit or any(_list_finalized(block, scopes.names.modules))
    ]
    objects = list(_list_finalized(routine.node, scopes.names.modules))
    outside = (implicit or finalizing or objects) and read_redefinitions(
        scopes, finalizing
    ).outside

    # Repeating the call also requires ruling out finalizers of extensions
    # that the sources do not hold.
    # A BLOCK can give a type name a different meaning.
    # A function result declared in the header may be finalized by the caller.
    uncertain = (
        implicit
        or bool(finalizing)
        or _has_derived_result(routine.node)
        or any(
            not scopes.names.has_trivial_finalization(item) for item in objects
        )
    )
    return Call(
        Callees(outside=(OutsideCode(),) if outside else ()),
        [],
        implicit_binding=uncertain,
    )


def _may_have_implicit_objects(chain: Iterable[Base]) -> bool:
    """An IMPLICIT statement may give an undeclared local a derived type."""
    return any(
        kind_of(statement) == "Implicit_Stmt"
        and _IMPLICIT_DERIVED.search(normalize(statement))
        for node in chain
        for statement in list_specification_statements(node)
    )


def _has_derived_result(node: Base) -> bool:
    """Tell whether a function's **Header** gives its result a derived type."""
    header = find_part(node, "Function_Stmt")
    spec = None if header is None else find_result_type_spec(header)
    return kind_of(spec) == "Declaration_Type_Spec"


def _list_finalized(scope: Base, modules: Modules) -> Iterator[Declaration]:
    """
    List the declarations of what leaving a scope may finalize.

    A variable that a statement besides its type declaration gives
    attributes, such as ``intent(out) :: h``, may be one.
    """
    dummies = read_passing(scope)
    own = modules.read_scope(scope)
    for name, declared in own.declarations.items():
        attributes = normalize(declared.attributes)
        if _INTRINSIC_TYPE.match(normalize(declared.dtype)) or (
            "parameter" in attributes
        ):
            continue

        if name in dummies:
            if dummies[name].intent == "out":
                yield declared
        elif name in own.attributed or not declaration_keeps_value(
            declared, query="finalization"
        ):
            yield declared


def list_defined_io_sites(
    scopes: Scopes, routines: SourceRoutines
) -> Iterator[Base]:
    """Yield the statements that may run defined input or output."""
    if routines.defines_io:
        for node in walk(
            list(list_parts(scopes.routine.node, "Execution_Part"))
        ):
            if kind_of(node) in TRANSFERRING:
                yield node


def _resolve_assignment(
    statement: Base,
    values: ValueTypes,
    routines: SourceRoutines,
    *,
    outside: bool,
) -> Call | None:
    """
    Resolve an assignment that Fortran alone may not give its meaning.

    The call has both sides as its arguments where one of its routines surely
    runs. It has none where the assignment may be intrinsic, or ``outside``
    tells that a module that no source holds may define it: then the routines
    are those that may run, also for a component. Returns None where none may.
    """
    operands = list_operands(statement)
    target, value = operands
    left, right = (values.read_type(side, statement) for side in operands)

    def choose(operands: Sequence[Base]) -> _Choice:
        offered = _list_alternatives(
            ASSIGNMENT, operands, statement, values, routines
        )
        return _choose_alternatives(offered, statement, values, routines)

    kept, taken = choose(operands)
    may_be_intrinsic = not taken and _may_be_intrinsic_assignment(
        left, right, routines
    )
    if (
        may_be_intrinsic
        and left.derived is not None
        and not left.derived.polymorphic
        and left.rank == 0
    ):
        # Intrinsic assignment to a scalar object needs a value of its type.
        # Where a routine takes two of that type, it runs for each such value.
        may_be_intrinsic = not (
            values.excludes_scalar_object(value)
            or choose([target, target]).taken
        )
    if may_be_intrinsic and left.intrinsic is None and right.intrinsic is None:
        # An object whose type may vary gets that of the value.
        fixed = left.derived is not None and not left.derived.polymorphic
        whole = left if fixed or right.derived is None else right
        lookup = values.scopes.names.look_at(statement)
        kept += _list_part_assignments(whole, lookup, routines)

    undecided = may_be_intrinsic or (outside and not taken)
    found = join_callees(kept)
    if not kept and undecided:
        return None
    if not kept:
        found = join_callees(
            specific
            for each in _list_alternatives(
                ASSIGNMENT, operands, statement, values, routines
            )
            for specific in each.specifics
        )._replace(
            unresolved=f"runs the assignment {collapse_blanks(statement)}, which"
            " no source defines"
        )
    return Call(
        _pass_operands(found)._replace(may_run_none=may_be_intrinsic),
        [] if undecided else operands,
        implicit_binding=True,
        operation=statement,
    )


def _may_be_intrinsic_assignment(
    left: ValueType, right: ValueType, routines: SourceRoutines
) -> bool:
    """
    Tell whether Fortran may give an assignment its meaning by the types and
    ranks of its sides, as far as the sources show them.
    """
    if left.rank is not None and right.rank not in {None, 0, left.rank}:
        return False
    if left.intrinsic is not None and right.intrinsic is not None:
        categories = {left.category, right.category}
        return (
            None in categories
            or len(categories) == 1
            or categories == {Category.NUMERIC, Category.COMPLEX}
            # GNU Fortran converts between these two.
            or {left.intrinsic.base, right.intrinsic.base}
            == {"integer", "logical"}
        )
    if left.derived is not None and right.derived is not None:
        return (
            match_derived(right.derived, left.derived, routines.types)
            is not False
        )
    return (left.intrinsic is None or right.derived is None) and (
        left.derived is None or right.intrinsic is None
    )


def _list_part_assignments(
    whole: ValueType, lookup: VisibleNames, routines: SourceRoutines
) -> Iterator[Callees]:
    """
    List the defined assignments that an intrinsic one of ``whole`` may run.

    Intrinsic assignment gives each component its value by the assignment that
    the type of the component binds, at any depth (Fortran 2018, 10.2.1.3).
    Where the type binds any, GNU Fortran also runs a routine of an interface
    that ``lookup`` sees.
    """
    if ASSIGNMENT not in routines.generic_types or (
        whole.derived is not None and whole.derived.of_standard
    ):
        return

    in_sight = [
        specific
        for interface in _list_visible_interfaces(ASSIGNMENT, lookup, routines)
        for specific in interface.specifics
    ]
    first = _find_object_type(whole, routines)
    pending = [ValueType()] if first is None else _list_parts(first)
    seen: set[tuple[int, int | None, bool]] = set()
    while pending:
        part = pending.pop()
        object_type = _find_object_type(part, routines)
        if object_type is None or part.derived is None:
            for each in routines.generic_types[ASSIGNMENT]:
                yield from _list_bound_specifics(
                    ObjectType(each, polymorphic=True), ASSIGNMENT, routines
                )
            yield from in_sight
            return

        key = id(part.derived.definition), part.rank, object_type.polymorphic
        if key in seen:
            continue
        seen.add(key)

        bound = _list_bound_specifics(object_type, ASSIGNMENT, routines)
        for specific in (*bound, *(in_sight if bound else ())):
            answers = [
                _takes_part(target, part, routines)
                for target in _list_known_targets(specific)
            ]
            if not answers or any(answer is not False for answer in answers):
                yield specific
        pending += _list_parts(object_type)


def _list_parts(whole: ObjectType) -> list[ValueType]:
    """
    List what an object holds that an assignment to it assigns: each component
    of a derived type without POINTER, and the object of the type it extends.
    """
    parts: list[ValueType] = []
    for each in whole.type.list_family() if whole.polymorphic else [whole.type]:
        if each.derived.parent is not None:
            parts.append(
                read_type_spec(f"type({each.derived.parent})", 0, each.lookup)
            )
        for declared in each.derived.components.values():
            part = read_type_spec(declared.dtype, declared.rank, each.lookup)
            if (
                part.intrinsic is not None
                or part.derived is not None
                and part.derived.of_standard
                or "pointer" in declared.attributes
            ):
                continue
            parts.append(part)
    return parts


def _takes_part(
    target: Target, part: ValueType, routines: SourceRoutines
) -> bool | None:
    """Tell whether a routine for assignment takes two values of a component."""
    types = _find_target_types(target, routines)
    if types is None:
        return None
    matches = [
        match_type(part, dummy, routines.types, elemental=types.elemental)
        for dummy in types.leave_out({target.passed}).dummies.values()
    ]
    if target.passed is not None:
        matches.append(_takes_receiver(part.rank, types))
    return combine_matches(matches)


def list_hidden_calls(
    statement: Base,
    parts: Iterable[Base],
    scopes: Scopes,
    routines: SourceRoutines,
    *,
    operations_only: bool = False,
) -> list[Call]:
    """
    List the calls of a statement that no name shows: of the routines of the
    generic interfaces of assignment and of intrinsic operators, and of
    **Outside code** (see ``read_redefinitions``).

    The operations of ``parts`` count: all of the statement but a statement
    that it holds.
    Under ``interface assignment(=)``, ``a = b + c`` calls its routines.
    """
    redefinitions = read_redefinitions(scopes, list_constructs_at(statement))
    defined = routines.operators.keys() | routines.generic_types.keys()

    def may_run(spec: str) -> bool:
        """A module that no source holds may pass on what the sources define."""
        return spec in redefinitions.specs or (
            redefinitions.outside and spec in defined
        )

    if not redefinitions.specs and not (
        redefinitions.outside and (defined or not operations_only)
    ):
        return []

    values = make_value_types(scopes, routines)

    # Only an operation that the standard gives no meaning for the types of
    # its operands may be a defined one: one with an operand of a derived
    # type, or with operands such as two LOGICAL ones for ``+``
    # (Fortran 2018, 15.4.3.4.2); so for assignment (15.4.3.4.3).
    operations = [
        node
        for part in parts
        for node in walk_nodes(part)
        if kind_of(node) in INTRINSIC_OPERATIONS
        and not values.is_intrinsic_operation(node, statement)
    ]
    calls: list[Call] = []
    for node in operations:
        (spec,) = read_generic_specs(f"operator({get_operator(node)})")
        if may_run(spec):
            found = _resolve_operation(
                node,
                statement,
                values,
                routines,
                outside=redefinitions.outside,
            ).callees
            if found._replace(may_run_none=False) != Callees():
                calls.append(
                    Call(found, [], implicit_binding=True, operation=node)
                )

    if kind_of(statement) == "Assignment_Stmt" and not _is_intrinsic_assignment(
        statement, values
    ):
        operations.append(statement)
        if may_run(ASSIGNMENT):
            call = _resolve_assignment(
                statement, values, routines, outside=redefinitions.outside
            )
            if call is not None:
                calls.append(call)

    operands = [value for node in operations for value in list_operands(node)]
    if (
        operations_only
        or not redefinitions.outside
        or not _may_redefine_or_finalize(statement, parts, operands, values)
    ):
        return calls

    # **Outside code** that the operations may run may keep their operands,
    # through pointers.
    outside = Callees(outside=(OutsideCode(defines_operation=True),))
    return [*calls, Call(outside, operands)]


def _may_redefine_or_finalize(
    statement: Base,
    parts: Iterable[Base],
    operands: Sequence[Base],
    values: ValueTypes,
) -> bool:
    """
    Tell whether a statement may run a routine of **Outside code** that no
    name shows, where ``operands`` are those of its operations that may be
    defined ones (see ``list_hidden_calls``).

    One may run where an operation or the assignment may be a defined one,
    where a DEALLOCATE statement or the result of a function reference may
    be finalized: not one of an intrinsic type, as of ``any(a > 0)``.
    ``mode = 0`` and ``if (mode <= 0) k = 1`` of INTEGER variables run none.
    """
    return (
        bool(operands)
        or kind_of(statement) == "Deallocate_Stmt"
        or any(
            (
                kind_of(node) in DEFINED_OPERATIONS
                or values.scopes.may_name_function(node, node)
            )
            and values.read_operand_type(node, statement) is None
            for part in parts
            for node in walk_nodes(part)
        )
    )


def _is_intrinsic_assignment(statement: Base, values: ValueTypes) -> bool:
    """
    Tell whether the standard surely gives an assignment of intrinsic types its
    meaning.

    It does for numeric to numeric, LOGICAL to LOGICAL and CHARACTER of the
    default kind to the same, of a scalar or of a value of the target's
    rank.
    """
    target, value = (
        get_assignment_target(statement),
        get_assignment_value(statement),
    )
    assigned = values.read_operand_type(target, statement)
    given = values.read_operand_type(value, statement)
    if (
        assigned is None
        or given is None
        or given.rank not in {0, assigned.rank}
    ):
        return False

    categories = {assigned.category, given.category}
    return (
        categories <= {Category.NUMERIC, Category.COMPLEX}
        or categories == {Category.LOGICAL}
        or categories == {Category.CHARACTER}
    )


def may_run_defined_assignment(statement: Base, scopes: Scopes) -> bool:
    """
    Tell whether an assignment statement may call a routine in place of giving
    its target a new value.

    With an interface for ``assignment(=)``, ``p = a`` may for a derived type
    ``a``. The routine may read ``p``, or leave it as it is.
    ``p = 3`` of an INTEGER ``p`` never calls one. Nor does ``p = f()`` where
    each routine takes a derived type or an array on the left side.
    """
    visible = read_redefinitions(scopes, list_constructs_at(statement))
    values = ValueTypes(scopes)
    if not (
        visible.outside or ASSIGNMENT in visible.specs
    ) or _is_intrinsic_assignment(statement, values):
        return False

    target = get_assignment_target(statement)
    assigned = values.read_operand_type(target, statement)
    return (
        visible.outside
        or assigned is None
        or not visible.assigned_ranks.isdisjoint({None, assigned.rank})
    )


def may_run_redefined_operator(node: Base, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether a node is an operation of an intrinsic operator that may run a
    function at ``at``.

    With an interface for ``operator(<)``, ``b < n`` may for a derived type
    ``b``. It never does for two INTEGER scalars.
    """
    return (
        kind_of(node) in INTRINSIC_OPERATIONS
        and may_be_redefined(node, scopes, at)
        and not ValueTypes(scopes).is_intrinsic_operation(node, at)
    )


def may_run_defined_io(statement: Base, scopes: Scopes) -> bool:
    """
    Tell whether a READ, WRITE or PRINT statement may run a routine that a
    derived type gives its input or output.

    It may where an item, or an object of a namelist group, may have such a
    type. ``print *, k`` of an INTEGER ``k`` runs none.
    """
    values = ValueTypes(scopes)
    return get_namelist_group(statement) is not None or any(
        values.read_operand_type(item) is None
        for item in list_transferred_items(statement)
    )


def is_internal_file(unit: Base, scopes: Scopes) -> bool | None:
    """
    Tell whether the unit of an input or output statement is a variable that
    holds the file, not a number. None where its type is not known.
    """
    typed = ValueTypes(scopes).read_operand_type(unit)
    return None if typed is None else typed.category is Category.CHARACTER


def may_finalize(statement: Base, scopes: Scopes) -> bool:
    """
    Tell whether a DEALLOCATE or an END BLOCK statement may run a finalizer.

    It may where it ends an object whose type may come from a module that the
    sources do not hold. Types of the sources have none.
    """
    kind = kind_of(statement)
    modules = scopes.names.modules
    if (
        kind not in {"Deallocate_Stmt", "End_Block_Stmt"}
        or not modules.read_redefinitions_at(scopes.routine, statement).outside
    ):
        return False

    if kind == "End_Block_Stmt":
        block = get_parent(statement)
        return _may_have_implicit_objects(
            (block, *scopes.routine.chain)
        ) or any(_list_finalized(block, modules))
    values = ValueTypes(scopes)
    return any(
        values.read_operand_type(item) is None
        for item in list_reassociated_objects(statement)
    )


def assigns_plain_values(assignment: Base, scopes: Scopes) -> bool:
    """
    Tell whether Fortran alone gives an assignment its meaning.

    It does for numbers assigned to numbers and for LOGICAL values assigned to
    LOGICAL variables. An interface of the program can define other
    assignments, for whole arrays too. False where a type is not known.
    """
    if any(
        may_run_redefined_operator(node, node, scopes)
        for node in walk(assignment)
    ):
        return False

    values = ValueTypes(scopes)
    categories = {
        values.find_category(side) for side in list_operands(assignment)
    }
    return categories == {Category.LOGICAL} or categories <= {
        Category.NUMERIC,
        Category.COMPLEX,
    }


def compares_by_equality(values: Iterable[Base], scopes: Scopes) -> bool:
    """
    Tell whether ``==`` compares values that all have the same type.

    It does for numbers and characters, while LOGICAL values need ``.eqv.``.
    The first value of a known type decides. False where none is known.
    """
    types = ValueTypes(scopes)
    categories = (
        types.find_category(unwrap_parentheses(value)) for value in values
    )
    known = next((found for found in categories if found is not None), None)
    return known in {Category.NUMERIC, Category.CHARACTER}


def make_value_types(scopes: Scopes, routines: SourceRoutines) -> ValueTypes:
    """
    Make the inference of value types that also knows the results of the
    functions of the sources.
    """

    def find_result(value: Base) -> ValueType | None:
        """Find the result of a call, one type for all that may run."""
        if kind_of(value) in INTRINSIC_OPERATIONS | DEFINED_OPERATIONS:
            visible = scopes.names.modules.read_redefinitions_at(
                scopes.routine, value
            )
            specs = read_generic_specs(f"operator({get_operator(value)})")
            if not specs <= visible.specs:
                return None
            found = _resolve_operation(value, value, values, routines)
            if visible.outside and not found.defined:
                return None
            return read_result(value, found.callees)
        if not scopes.may_name_function(value, value):
            return None

        calls = _list_calls(value, values, routines)
        if len(calls) != 1 or (
            kind_of(value) == "Data_Ref" and calls[0].binding is None
        ):
            return None
        return read_result(value, calls[0].callees)

    def read_result(value: Base, callees: Callees) -> ValueType | None:
        """Read the result that each routine of a call declares."""
        if callees.unresolved is not None:
            return None
        results: list[ValueType | None] = []
        for target in _list_known_targets(callees):
            types = _find_target_types(target, routines)
            result = None if types is None else types.result
            if types is not None and result is not None and types.elemental:
                result = values.apply_elemental(result, _list_given(value))
            results.append(result)
        if callees.may_run_none:
            results.append(values.find_type_without_routine(value))
        return results[0] if len(results) == 1 else join_types(results)

    values = ValueTypes(scopes, find_result)
    return values


def _list_given(value: Base) -> list[Base]:
    """
    List the written arguments of a function reference, with the object of a
    type-bound one, or the operands of an operation.
    """
    if kind_of(value) in INTRINSIC_OPERATIONS | DEFINED_OPERATIONS:
        return list_operands(value)
    if kind_of(value) == "Data_Ref":
        *objects, last = list_reference_parts(value)
        return [
            *objects,
            *map(get_actual_value, list_actual_arguments(last)),
        ]

    receiver = get_call_receiver(get_designator(value))
    given = [get_actual_value(item) for item in list_actual_arguments(value)]
    return given if receiver is None else [receiver, *given]


def _read_bound_call(
    name: str,
    receiver: Base | None,
    actuals: Sequence[Base],
    at: Base,
    values: ValueTypes,
    routines: SourceRoutines,
) -> Call:
    """Resolve a type-bound call to the bindings that take its arguments."""
    candidates = _find_bound_candidates(
        name, receiver, at, values.scopes, routines
    )
    return _choose_targets(
        Call(Callees(), actuals, receiver, name),
        candidates,
        at,
        values,
        routines,
    )


def _find_bound_candidates(
    name: str,
    receiver: Base | None,
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> _Candidates:
    """
    Find the bindings that the declared type of ``receiver`` at ``at`` allows
    a type-bound call, or else every binding of its name in the sources.

    ``type(plane)`` runs its own or an inherited binding, and
    ``class(frame)`` also the overrides of the types that extend it.
    A binding of a type that no source defines is **Outside code**: where
    no type of the sources has the name, and where a module that no source
    holds may define such types, unless the object's declaration gives it a
    type of the sources that extends none of those.
    """
    declared = (
        None
        if receiver is None
        else _read_receiver_type(receiver, at, scopes, routines)
    )
    if (
        receiver is not None
        and declared is not None
        and not routines.hides_declarations
        and name not in routines.pointer_components
        # Only a component of an associate name has a type here.
        # That type rules out Outside code, but not bindings.
        and not scopes.is_associate_name(read_base_name(receiver), at)
        and declared.list_bindings(name)
    ):
        around = scopes.names.look_at(at).list_scopes()
        return _find_bindings_of(declared, name, routines, around)

    found = _find_bindings_named(name, routines)
    others: list[Callees] = []
    if name in routines.pointer_components:
        others.append(
            Callees(unresolved=f"calls the procedure pointer component {name}")
        )
    # A type of the sources without the binding has a component of the name,
    # or defers the binding to extensions that no source defines.
    if declared is None and (
        found == _Candidates() and not others or routines.outside_types
    ):
        others.append(Callees(outside=(OutsideCode(),)))
    return found._replace(fixed=join_callees([found.fixed, *others]))


def _find_bindings_of(
    object_type: ObjectType,
    name: str,
    routines: SourceRoutines,
    around: Iterable[Base],
) -> _Candidates:
    """Find what a binding of an object of known type may run."""
    if any(name in each.generics for each in object_type.type.list_chain()):
        # No legal call names a binding that it cannot access.
        specifics = _list_bound_specifics(
            object_type, name, routines, around
        ) or _list_bound_specifics(object_type, name, routines)
        return _Candidates(generics=(specifics,))
    return _Candidates(
        join_callees(
            routines.bound[binding]
            for binding in object_type.list_bindings(name)
        )
    )


def _find_bindings_named(name: str, routines: SourceRoutines) -> _Candidates:
    """Find what a binding of any type of the sources may run."""
    return _Candidates(
        routines.bindings.get(name, Callees()),
        tuple(
            _list_bound_specifics(
                ObjectType(each, polymorphic=True), name, routines
            )
            for each in routines.generic_types.get(name, ())
        ),
    )


def resolve_bindings_named(
    name: str, routines: SourceRoutines
) -> Callees | None:
    """
    Resolve a binding by its lower-case name alone, as a clause of a directive
    gives it; None where no type of the sources has one.
    """
    found = _find_bindings_named(name, routines)
    return None if found == _Candidates() else found.join()


def resolve_operator(symbol: str, routines: SourceRoutines) -> Callees | None:
    """
    Resolve an operator without its operands, as a clause of a directive gives
    it; None where no source defines it.
    """
    (spec,) = read_generic_specs(f"operator({symbol})")
    if spec not in routines.operators and spec not in routines.generic_types:
        return None
    found = _find_bindings_named(spec, routines)
    return _pass_operands(
        found._replace(
            generics=found.generics
            + tuple(routines.operators.get(spec, {}).values())
        ).join()
    )


def read_receiver_type_name(
    reference: Base, at: Base, scopes: Scopes
) -> str | None:
    """
    Read the lower-case name of the derived type that the declaration of what
    a reference at ``at`` designates gives it: ``grid`` for ``class(grid)``.

    Returns None where no declaration tells, and for ``class(*)``.
    """
    path = read_path(reference)
    if path is None:
        return None
    if len(path) > 1:
        declared = scopes.find_selected_declaration(path, at)
        type_spec = (
            declared.dtype if isinstance(declared, Declaration) else None
        )
    else:
        found = scopes.find(path[0], at)
        type_spec = found.type_spec if isinstance(found, Named) else None
    return read_derived_type_name(type_spec)


def _read_receiver_type(
    receiver: Base, at: Base, scopes: Scopes, routines: SourceRoutines
) -> ObjectType | None:
    """
    Read the type of the sources that declarations give a **Receiver** at
    ``at``: that of ``grid`` for ``class(grid)``.

    Returns None where no declaration tells, for ``class(*)`` and an associate
    name, and for a type that extends one that no source defines.
    """
    path = read_path(receiver)
    if path is None or (
        len(path) == 1 and scopes.is_associate_name(path[0], at)
    ):
        return None

    start = scopes.find_start(path, at)
    if not isinstance(start, DeclaredStart):
        return None

    declaring = scopes.names.modules.read_declaring(start.origin)
    type_spec = declaring.type_specs.get(start.origin.name)
    if type_spec is None:
        return None

    found = routines.types.read_object_type(type_spec, start.lookup)
    found = routines.types.follow_components(found, start.components)
    return (
        found
        if isinstance(found, ObjectType) and not found.type.extends_unknown()
        else None
    )


def _find_candidates(
    name: str,
    lookup: VisibleNames,
    routines: SourceRoutines,
    *,
    call: Base | None = None,
) -> _Candidates:
    """Find what a called name, looked up in ``lookup``, may run."""
    origins = lookup.find_origins(name)
    resolver = lookup.modules.resolver
    if origins is None or not any(map(resolver.is_generic, origins.declared)):
        return _Candidates(_resolve_name(name, lookup, routines, call=call))
    return _Candidates(
        generics=tuple(_list_generic_interfaces(name, lookup, routines, call)),
        nearest_first=True,
    )


def _resolve_name(
    name: str,
    lookup: VisibleNames,
    routines: SourceRoutines,
    *,
    call: Base | None = None,
) -> Callees:
    """
    Resolve the name of one routine, looked up in ``lookup``, to what it may
    run. A generic name that it shares doesn't count.
    """
    found = lookup.find_meaning(name)
    if found is None:
        return _resolve_undeclared(name, routines, call)
    if isinstance(found, Declared):
        return _resolve_declared(found, lookup, routines, call)

    origins = lookup.find_origins(name)
    if origins is None:
        return _note_unknown_meaning(name)
    return join_callees(
        [
            *_list_meanings(origins, lookup, routines, call),
            # Where no scope names it, those modules may bring no such name:
            # it is an intrinsic or an external routine.
            # Where none of them may bring it, it is one of those alone.
            Callees()
            if origins.declared
            else _resolve_undeclared(name, routines, call)._replace(
                unresolved=None
            )
            if origins.outside or origins.intrinsic
            else _resolve_undeclared(name, routines, call),
        ]
    )


def _list_meanings(
    origins: Origins,
    lookup: VisibleNames,
    routines: SourceRoutines,
    call: Base | None,
) -> Iterator[Callees]:
    """List what each meaning that a called name may have runs."""
    resolver = lookup.modules.resolver
    for found in origins.declared:
        if resolver.is_generic(found):
            inner = lookup.enter_declaring(found)
            yield from _list_specifics(found, inner, routines, call, ())
        else:
            yield _resolve_declared(found, lookup, routines, call)
    for original in origins.intrinsic:
        yield _resolve_intrinsic(original, call, of_module=True)
    if origins.outside:
        # The OpenMP library calls back nothing, as if the description named
        # it.
        described = origins.outside == {OPENMP_MODULE}
        yield Callees(outside=(OutsideCode(described=described),))


def _resolve_undeclared(
    name: str, routines: SourceRoutines, call: Base | None
) -> Callees:
    """
    Resolve a called name that no scope names: an intrinsic routine, an
    external routine of the sources, or both.

    A compiler that does not know an intrinsic of the name calls the
    external routine.
    A CALL statement calls no intrinsic function: ``call scale(x)`` calls an
    external subroutine ``scale``.
    """
    found: list[Callees] = []
    if name in INTRINSIC_ROUTINES or (
        not _is_subroutine_call(call) and _is_intrinsic_function(name)
    ):
        found.append(_resolve_intrinsic(name, call))

    external = _resolve_external(name, routines)
    if external is not None:
        found.append(external)
    elif _is_listed_outside(name, routines):
        found.append(Callees(outside=(OutsideCode(described=True),)))
    if not found:
        return Callees(unresolved=f"calls {name}, which no source defines")
    return join_callees(found)


def _is_listed_outside(name: str, routines: SourceRoutines) -> bool:
    """
    Tell whether the description names a routine **Outside code** (see
    ``SourceRoutines.outside_code``).
    """
    return any(fnmatchcase(name, pattern) for pattern in routines.outside_code)


def qualify_external(name: str) -> str:
    """Qualify the name of an external routine."""
    return f"$external::{name}"


def _resolve_external(name: str, routines: SourceRoutines) -> Callees | None:
    """
    Resolve the name of an external routine of the sources; None where no
    source defines one.
    """
    external = qualify_external(name)
    if external in routines.dummy_names:
        return Callees((Callee(external, unknown_interface=True),))
    return None


def _is_subroutine_call(call: Base | None) -> bool:
    """Tell whether a call is a CALL statement."""
    return call is not None and kind_of(call) == "Call_Stmt"


def _is_intrinsic_function(name: str) -> bool:
    """Tell whether the standard defines an intrinsic function ``name``."""
    return name in INTRINSIC_FUNCTIONS or name in _LATER_INTRINSIC_FUNCTIONS


def _resolve_intrinsic(
    name: str, call: Base | None, *, of_module: bool = False
) -> Callees:
    """
    Resolve the name of an intrinsic routine: one of ``INTRINSIC_ROUTINES``,
    or a function of the standard, which changes nothing.

    A function of an intrinsic module, ``of_module``, changes nothing too.
    Any other gives a reason.
    """
    if name in INTRINSIC_ROUTINES:
        return Callees(
            (Callee(INTRINSIC + name),),
            external_state=INTRINSIC_ROUTINES[name].external_state,
        )
    if not _is_subroutine_call(call) and (
        of_module or _is_intrinsic_function(name)
    ):
        # A pure function may still read changing state.
        # Keep image inquiries, REDUCE (which calls its operation) and
        # functions of intrinsic modules without a model in place.
        stateful = {"failed_images", "image_status", "stopped_images", "reduce"}
        return Callees(external_state=of_module or name in stateful)
    return Callees(
        unresolved=f"calls the intrinsic {name}, which the summary does not know"
    )


def _resolve_declared(
    found: Declared,
    lookup: VisibleNames,
    routines: SourceRoutines,
    call: Base | None,
) -> Callees:
    """Resolve a called name that a scope names (see ``_resolve_name``)."""
    modules = lookup.modules
    name = found.name
    node = modules.resolver.find_declaring_node(found)
    scope = modules.read_declaring(found)
    if declares_intrinsic(found, node):
        return _resolve_intrinsic(name, call)
    if name in scope.types or (
        call is not None and _is_substring(found, modules, call)
    ):
        return Callees()
    if name in scope.pointers:
        return Callees(unresolved=f"calls the procedure pointer {name}")
    if kind_of(node) in _ROUTINES and name in list_dummy_names(node):
        return Callees(
            unresolved=f"calls the dummy routine {name}",
            dummies=(DummyRoutine(lookup.read_scope_name(found), name),),
        )

    qualified = _read_qualified_name(found, lookup)
    if qualified is not None and qualified in routines.dummy_names:
        return Callees((Callee(qualified),))

    declaration = _find_routine_declaration(node, name)
    if declaration is not None and not declares_routine_pointers(declaration):
        return _resolve_declared_routine(
            name, declaration, lookup.enter(node), routines
        )

    body = _find_interface_body(node, name)
    if body is None and not _declares_external(
        found, node, scope.variables.get(name)
    ):
        return Callees(unresolved=f"calls {name}, which no source defines")

    # A binding label takes priority over an unrelated external that
    # happens to share the local Fortran name.
    header = find_header(body) if body is not None else None
    if (header is None or get_header_binding(header) is None) and (
        resolved := _resolve_external(name, routines)
    ):
        return _with_interface(name, body, resolved, routines)
    resolved = _resolve_interface(name, body, routines, lookup.enter(node))
    return _with_interface(name, body, resolved, routines)


def use_interface(
    resolved: Callees, names: tuple[str, ...] | None, routines: SourceRoutines
) -> Callees:
    """
    Let a call give its keywords by the **Dummy arguments** ``names`` of the
    interface that it sees, None where the sources do not show it.
    """
    return resolved._replace(
        routines=tuple(
            target._replace(
                interface_dummies=(
                    names
                    if names != routines.dummy_names[target.routine]
                    else None
                ),
                unknown_interface=names is None,
            )
            for target in resolved.routines
        )
    )


def _with_interface(
    name: str, body: Base | None, resolved: Callees, routines: SourceRoutines
) -> Callees:
    """Preserve the visible keywords and any interface redirection."""
    names = list_dummy_names(body) if body is not None else None
    resolved = use_interface(resolved, names, routines)
    if (
        resolved.reason is None
        and body is not None
        and _may_redirect_call(body)
    ):
        return resolved._replace(
            unresolved=f"calls {name}, whose interface may select another routine"
            " with OpenMP"
        )
    return resolved


def _may_redirect_call(body: Base) -> bool:
    """An imported interface can redirect a call unseen by either routine."""
    for node in walk(body):
        if kind_of(node) != "Comment":
            continue

        directive = read_directive(node)
        if directive is None or re.match(r"(?i)declare\s*variant\b", directive):
            return True
    return False


def _find_routine_declaration(node: Base, name: str) -> Base | None:
    """
    Find the PROCEDURE declaration of a routine or procedure pointer.

    For example, ``procedure(work_i) :: work`` declares an external routine.
    Adding POINTER would declare a procedure pointer.
    """
    return next(
        (
            statement
            for statement in list_specification_statements(node)
            if kind_of(statement) == "Procedure_Declaration_Stmt"
            and name in list_declared_names(statement)
        ),
        None,
    )


def _resolve_declared_routine(
    name: str, declaration: Base, lookup: VisibleNames, routines: SourceRoutines
) -> Callees:
    """
    Resolve the external routine that ``declaration`` declares in ``lookup``.

    Where the description names it **Outside code**, the interface that the
    statement names tells its **Dummy arguments** (see
    ``_resolve_interface``).
    No binding label of that interface is the routine's.
    """
    body = find_declared_interface(declaration, lookup)
    binding = get_declared_binding(declaration)
    if binding is not None:
        definitions = resolve_c_binding(binding, name, lookup, routines)
        if definitions:
            resolved = Callees(tuple(Callee(each) for each in definitions))
            return _with_interface(name, body, resolved, routines)
        if definitions is not None:
            return Callees(
                outside=(
                    OutsideCode(
                        body, described=_is_listed_outside(name, routines)
                    ),
                )
            )
    elif resolved := _resolve_external(name, routines):
        return _with_interface(name, body, resolved, routines)

    if body is not None and not _is_listed_outside(name, routines):
        return _note_missing_body(
            body, f"calls {name}, which no source defines"
        )
    return _resolve_interface(name, body, routines, lookup)


def find_declared_interface(
    declaration: Base, lookup: VisibleNames
) -> Base | None:
    """
    Find the interface that a PROCEDURE declaration names, as ``lookup`` sees
    it: an interface body, also an abstract one, or a routine of the sources.

    None for ``procedure() :: work`` and where the sources do not show it.
    """
    # A declaration can name another PROCEDURE declaration, as in
    # procedure(work_i) :: ext followed by procedure(ext), pointer :: p.
    seen: set[int] = set()
    while id(declaration) not in seen:
        seen.add(id(declaration))
        interface = get_routine_interface(declaration)
        found = None if interface is None else lookup.find_meaning(interface)
        if not isinstance(found, Declared):
            return None
        owner = lookup.modules.resolver.find_declaring_node(found)
        alias = _find_routine_declaration(owner, found.name)
        if alias is None:
            return _find_interface_named(owner, found.name)
        declaration = alias
        lookup = lookup.enter(owner)
    return None


def _find_interface_named(node: Base, name: str) -> Base | None:
    """
    Find the interface ``name`` that a scope declares: an interface body, also
    an abstract one, or a routine that the scope writes.
    """
    written = (
        (routine, read_header(routine)) for routine in list_written_in(node)
    )
    return next(
        (
            body
            for body, header in (*list_interface_bodies(node), *written)
            if get_routine_name(header) == name
        ),
        None,
    )


def _note_missing_body(body: Base, reason: str) -> Callees:
    """Keep the interface for calls that can rule out this routine."""
    return Callees(missing=(MissingBody(reason, body),))


def _resolve_interface(
    name: str, body: Base | None, routines: SourceRoutines, lookup: VisibleNames
) -> Callees:
    """
    Resolve the name of an external routine that no source defines, by the
    interface body ``body`` that a scope gives it.

    An interface with BIND(C) is that of a routine of the sources with its
    binding label, or of **Outside code**.
    """
    header = None if body is None else find_header(body)
    if _is_listed_outside(name, routines):
        return Callees(
            outside=(OutsideCode(body if header else None, described=True),)
        )
    if header is None or body is None:
        return Callees(unresolved=f"calls {name}, which no source defines")
    binding = get_header_binding(header)
    if binding is None:
        return _note_missing_body(
            body,
            f"calls {name}, which has an interface but no body in the sources",
        )

    definitions = resolve_c_binding(binding, name, lookup, routines)
    if definitions is None:
        return _note_missing_body(
            body,
            f"calls {name}, whose binding label the sources do not show",
        )
    if definitions:
        return Callees(tuple(Callee(each) for each in definitions))
    return Callees(outside=(OutsideCode(body),))


def _note_unknown_meaning(name: str) -> Callees:
    """Give the reason for a name whose meaning the sources do not show."""
    return Callees(
        unresolved=f"calls {name}, whose meaning the sources do not show"
    )


def _list_specifics(
    found: Declared,
    lookup: VisibleNames,
    routines: SourceRoutines,
    call: Base | None,
    seen: tuple[Declared, ...],
) -> Iterator[Callees]:
    """
    List what the scope that makes a name generic gives it: the routines that
    its interfaces list, and those of the generic interfaces of the same name
    that its USE statements bring.

    ``lookup`` looks names up in that scope.
    """
    resolver = lookup.modules.resolver
    node = lookup.innermost
    known = routines.operators.get(found.name, {})
    for block in list_specification_statements(node):
        if (
            kind_of(block) != "Interface_Block"
            or get_generic_name(block, operations=True) != found.name
        ):
            continue
        if id(block) in known:
            yield from known[id(block)]
        else:
            for name in list_specific_names(block):
                yield _resolve_name(name, lookup, routines)

    origins = resolver.find_brought_origins(
        read_scope_names(node).imports, found.name
    )
    if origins is None:
        yield Callees(
            unresolved=f"calls the generic interface {found.name}, whose meaning"
            " the sources do not show"
        )
        return
    for brought in origins.declared:
        if brought in seen:
            continue
        inner = lookup.enter_declaring(brought)
        if resolver.is_generic(brought):
            yield from _list_specifics(
                brought, inner, routines, call, (*seen, found)
            )
        elif not is_operation(found.name):
            yield _resolve_declared(brought, inner, routines, None)
    if origins.outside:
        yield _UNSEEN_SPECIFIC
    if is_operation(found.name):
        return

    # An intrinsic routine of the name stays a candidate (Fortran 2018,
    # 15.5.5.2), and so does the structure constructor of a type of the name.
    if found.name in INTRINSIC_ROUTINES or (
        not _is_subroutine_call(call) and _is_intrinsic_function(found.name)
    ):
        intrinsic = _resolve_intrinsic(found.name, call)
        yield intrinsic._replace(may_run_none=not intrinsic.routines)
    types = lookup.find_origins(found.name, type_name=True)
    if types is None or not types.is_empty():
        yield Callees(may_run_none=True)


def _list_generic_interfaces(
    name: str,
    lookup: VisibleNames,
    routines: SourceRoutines,
    call: Base | None,
) -> Iterator[Specifics]:
    """
    List what each scope makes of a called generic name, the nearest first.

    A call whose arguments fit none of the nearer routines runs one of a scope
    around (Fortran 2018, 15.5.5.2). In::

        module steps
          interface put
            module procedure put_logical
          end interface
        contains
          subroutine gpu_step()
            use other, only: put
            call put(.true.)

    ``put`` runs ``put_logical`` where no routine of ``other`` takes a LOGICAL.
    A scope that makes the name something else than generic ends the search.
    """
    resolver = lookup.modules.resolver
    for node in lookup.list_scopes():
        here = resolver.find_origins((node,), name)
        if here is None:
            yield (_note_unknown_meaning(name),)
            return
        if here.declared and not any(map(resolver.is_generic, here.declared)):
            return
        if not here.is_empty():
            yield tuple(_list_meanings(here, lookup, routines, call))


def _read_qualified_name(found: Declared, lookup: VisibleNames) -> str | None:
    """
    Read the qualified name of the routine that a called name would be.

    The routine is one that the scope that names the name writes, or that
    scope itself, where the name is its own: ``config::step::inner`` for
    ``inner`` that ``config::step`` writes.
    Returns None for a name that a construct names.
    """
    if found.is_in_construct():
        return None

    scope = lookup.read_scope_name(found)
    if (
        found.node is not None
        and found.module is None
        and kind_of(found.node) in _ROUTINES
        and read_routine_name(found.node) == found.name
    ):
        return scope
    return f"{scope}::{found.name}"


def _declares_external(
    found: Declared, node: Base, declared: Declaration | None
) -> bool:
    """
    Tell whether the scope ``node`` that names a called name declares it an
    external routine.

    Without an interface body, it does by an EXTERNAL statement or
    attribute, or by a type declaration ``declared`` of what is no array.
    """
    if declared is not None and declared.bounds is None:
        return True

    return any(
        kind_of(statement) == "External_Stmt"
        and found.name in list_declared_names(statement)
        for statement in list_specification_statements(node)
    )


def _find_interface_body(node: Base, name: str) -> Base | None:
    """
    Find the interface body that a scope gives an external routine ``name``:
    one of an interface block that is not abstract.
    """
    return next(
        (
            body
            for body, header in list_interface_bodies(node, abstract=False)
            if get_routine_name(header) == name
        ),
        None,
    )


def _is_substring(found: Declared, modules: Modules, call: Base) -> bool:
    """
    Tell whether a reference is a substring: ``text(1:4)`` of a CHARACTER
    variable ``text``.

    ``text(1)`` is none: it calls an external function ``text``.
    The type declaration tells, also of a variable in EQUIVALENCE.
    """
    type_spec = modules.read_declaring(found).type_specs.get(found.name)
    if (
        kind_of(call) != "Part_Ref"
        or type_spec is None
        or not normalize(type_spec).startswith("character")
    ):
        return False

    subscripts = list_subscripts(call)
    return (
        len(subscripts) == 1 and kind_of(subscripts[0]) == "Subscript_Triplet"
    )


def list_changed_dummies(node: Base) -> frozenset[str]:
    """
    List the **Dummy arguments** of a routine or an interface body through
    which a call may change its **Actual arguments** (see
    ``dummies.Passing``).
    """
    return frozenset(
        name
        for name, intent in read_passing(node).items()
        if intent.may_change()
    )


def list_value_dummies(node: Base) -> frozenset[str]:
    """
    List the **Dummy arguments** of a routine or an interface body with VALUE:
    a call passes them a copy.
    """
    return frozenset(
        name for name, intent in read_passing(node).items() if intent.is_value
    )
