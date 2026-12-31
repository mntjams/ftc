"""
The **Routines** that a call of the sources may run, without matching types.

``resolve_call`` takes a call of a routine's body to every routine that it may
run: each specific routine of a generic interface, each possible binding,
the routines of a defined operation, an intrinsic subroutine, or
**Outside code**.
Where it may run what the sources do not show, it gives the reason.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from enum import Enum
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from fparser.two.Fortran2003 import Data_Ref, Expr, Intrinsic_Type_Spec
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.accepted_forms import Refusal, find_refusals
from compiler.frontend.arguments import (
    Actual,
    AssignmentReceiver,
    list_explicit_dummies,
    map_actual_arguments,
    pair_actuals,
)
from compiler.frontend.changed_references import (
    list_reassociated_objects,
    list_transferred_items,
)
from compiler.frontend.kinds import (
    KindScope,
    find_imported_kind,
    is_double_literal,
)
from compiler.frontend.openmp import list_directives
from compiler.frontend.resolver import (
    Declared,
    Resolver,
    find_implicit_types,
    list_specification_statements,
)
from compiler.frontend.syntax import (
    INTRINSIC_FUNCTIONS,
    HeaderBinding,
    declares_routine_pointers,
    find_declared_length,
    find_header,
    find_part,
    find_result_type_spec,
    get_actual_value,
    get_argument_list,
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
    get_literal_kind,
    get_namelist_group,
    get_operator,
    get_parent,
    get_reference_name,
    get_result_name,
    get_routine_interface,
    get_routine_name,
    is_header,
    kind_of,
    list_actual_arguments,
    list_attributes,
    list_children,
    list_constructor_values,
    list_declared_names,
    list_entity_names,
    list_operands,
    list_parts,
    list_prefix_specs,
    list_reference_parts,
    list_written_in,
    parse_alone,
    read_base_name,
    read_binding_label,
    read_character_literal,
    read_constant_definitions,
    read_intrinsic_selector,
    require_part,
    unwrap_parentheses,
    walk_ancestors,
    walk_nodes,
)
from compiler.frontend.uses import OPENMP_MODULE, read_use_statement
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.intrinsics import INTRINSICS
from compiler.ir.kinds import CHARACTER_KIND, DEFAULT_KIND, DOUBLE_KIND
from compiler.source_analysis.associations import (
    BOUND_INTRINSICS,
    ELEMENTAL_INTRINSICS,
    SELECTOR_REDUCTIONS,
    Scopes,
    find_dim_argument,
    is_implied_do_index,
)
from compiler.source_analysis.names import (
    ASSIGNMENT,
    DEFINED_OPERATIONS,
    DERIVED_TYPE,
    Entity,
    Modules,
    Named,
    Names,
    Redefinitions,
    ScopedName,
    Variable,
    VisibleNames,
    declaration_keeps_value,
    list_kind_names,
    list_path_parts,
    list_specific_names,
    list_subscripts,
    read_derived_type_name,
    read_generic_specs,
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
    SourceTypes,
    TypeBinding,
    read_source_types,
)

if TYPE_CHECKING:
    from compiler.frontend.call_bindings import OriginalActualType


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

# The INTENT that an attribute or an INTENT statement gives, in normalized
# text: ``intent(inout)``.
_INTENT = re.compile(r"intent\((in|out|inout)\)")

_VALUE = re.compile(r"\bvalue\b")
_POINTER = re.compile(r"\bpointer\b")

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

# The operations of intrinsic operators, which a generic interface may give
# a routine of its own.
_INTRINSIC_OPERATIONS = frozenset(
    {
        "Add_Operand",
        "And_Operand",
        "Equiv_Operand",
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Level_3_Expr",
        "Level_4_Expr",
        "Level_5_Expr",
        "Mult_Operand",
        "Or_Operand",
    }
)


# Operations whose operands a Routine can receive as Actual arguments.
OPERATIONS = DEFINED_OPERATIONS | _INTRINSIC_OPERATIONS | {"Assignment_Stmt"}


class _Category(Enum):
    """The intrinsic types, by the intrinsic operations that they take."""

    NUMERIC = "numeric"

    # Numeric, but with no ordering: ``<`` of two COMPLEX values is no
    # intrinsic operation.
    COMPLEX = "complex"

    LOGICAL = "logical"

    # Of the default kind: CHARACTER values of two kinds take no intrinsic
    # operation together.
    CHARACTER = "character"


# Each intrinsic type spec, in normalized text, by its category.
_CATEGORIES = (
    (re.compile(r"(?:complex|doublecomplex)(?![a-z0-9_])"), _Category.COMPLEX),
    (
        re.compile(r"(?:integer|real|doubleprecision)(?![a-z0-9_])"),
        _Category.NUMERIC,
    ),
    (re.compile(r"logical(?![a-z0-9_])"), _Category.LOGICAL),
    (re.compile(r"character(?![a-z0-9_])(?!.*kind)"), _Category.CHARACTER),
)

_LITERAL_TYPES = {
    "Int_Literal_Constant": "integer",
    "Real_Literal_Constant": "real",
    "Complex_Literal_Constant": "complex",
    "Logical_Literal_Constant": "logical",
    "Char_Literal_Constant": "character",
}

# Reductions whose result is a scalar where only their mask is given, no DIM:
# ``any(a > 0)``.
_REDUCED_RESULTS = {
    "all": _Category.LOGICAL,
    "any": _Category.LOGICAL,
    "count": _Category.NUMERIC,
    "parity": _Category.LOGICAL,
}

# Reductions with a scalar result in the absence of DIM.
_SCALAR_REDUCTIONS = (
    SELECTOR_REDUCTIONS
    | frozenset(_REDUCED_RESULTS)
    | {
        "iall",
        "iany",
        "iparity",
        "norm2",
    }
)

# Elemental functions that can supply an INTEGER dimension or a LOGICAL mask
# to a reduction.
_INTEGER_ELEMENTALS = frozenset(
    {
        "dshiftl",
        "dshiftr",
        "exponent",
        "iabs",
        "idim",
        "idint",
        "idnint",
        "ifix",
        "ishftc",
        "isign",
        "leadz",
        "maskl",
        "maskr",
        "max0",
        "max1",
        "merge_bits",
        "min0",
        "min1",
        "popcnt",
        "poppar",
        "shifta",
        "shiftl",
        "shiftr",
        "trailz",
    }
)
_LOGICAL_ELEMENTALS = frozenset(
    {
        "logical",
        "btest",
        "bge",
        "bgt",
        "ble",
        "blt",
        "lge",
        "lgt",
        "lle",
        "llt",
        "is_iostat_end",
        "is_iostat_eor",
    }
)
_OPERAND_ELEMENTALS = (
    ELEMENTAL_INTRINSICS | _INTEGER_ELEMENTALS | _LOGICAL_ELEMENTALS
)

# Scalar integer functions that can supply DIM irrespective of input rank.
_INTEGER_INQUIRIES = frozenset(
    {
        "bit_size",
        "command_argument_count",
        "digits",
        "maxexponent",
        "minexponent",
        "precision",
        "radix",
        "range",
        "selected_char_kind",
        "selected_int_kind",
        "selected_real_kind",
    }
)

# The MERGE arguments that supply the result type.
_MERGE_SOURCES = tuple(
    key for key in INTRINSICS["merge"].keywords if key != "mask"
)

# TRANSFER uses MOLD for the result type and optionally SIZE for its extent.
_TRANSFER_KEYWORDS = ("source", "mold", "size")

# Array transformations preserve the type and kind of this argument.
_TRANSFORM_SOURCES = {
    "cshift": "array",
    "eoshift": "array",
    "pack": "array",
    "reshape": "source",
    "spread": "source",
    "transpose": "matrix",
    "unpack": "vector",
}

# Location functions return one index per dimension when DIM is absent.
_LOCATIONS = frozenset({"findloc", "minloc", "maxloc"})

# The intrinsic functions whose result is a scalar of one category, by
# their names: ``size(a, 2)`` is a scalar INTEGER.
_SCALAR_RESULTS = {
    "allocated": _Category.LOGICAL,
    "associated": _Category.LOGICAL,
    "extends_type_of": _Category.LOGICAL,
    "is_contiguous": _Category.LOGICAL,
    "kind": _Category.NUMERIC,
    "len": _Category.NUMERIC,
    "present": _Category.LOGICAL,
    "rank": _Category.NUMERIC,
    "same_type_as": _Category.LOGICAL,
    "size": _Category.NUMERIC,
    "storage_size": _Category.NUMERIC,
}

# Scalar inquiries and reductions with an optional KIND argument.
_INQUIRY_ARGUMENTS = {
    "count": ("mask", "dim", "kind"),
    "len": ("string", "kind"),
    "size": INTRINSICS["size"].keywords,
    "storage_size": ("a", "kind"),
}

# The intrinsic operators, in lower case, by the operands they take.
_ARITHMETIC = frozenset({"+", "-", "*", "/", "**"})
_EQUALITY = frozenset({"==", "/=", ".eq.", ".ne."})
_ORDERING = frozenset({"<", "<=", ">", ">=", ".lt.", ".le.", ".gt.", ".ge."})
_LOGICAL_OPERATORS = frozenset({".not.", ".and.", ".or.", ".eqv.", ".neqv."})

# An intrinsic type spec, in normalized text, with its kind: ``real(kind=rp)``.
_TYPE_AND_KIND = re.compile(
    r"(integer|real|complex|logical|doubleprecision)(?:\((?:kind=)?(\w+)\))?"
)

_OPTIONAL = re.compile(r"\boptional\b")

# The attributes that make two **Dummy arguments** of one type, kind and rank
# distinguishable.
_POINTER_OR_ALLOCATABLE = re.compile(r"\b(?:pointer|allocatable)\b")

# The statements that may run a routine of defined input or output.
TRANSFERRING = frozenset({"Read_Stmt", "Write_Stmt", "Print_Stmt"})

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

    # Both operands of a defined assignment are explicit.
    # The receiver still determines which generic applies.
    assignment: AssignmentReceiver | None = None


def pair_call_arguments(
    dummies: Sequence[str], actuals: Iterable[Base], target: Callee | None
) -> Iterator[Actual[str]]:
    """Associate written arguments through PASS and interface keywords."""
    if target is None:
        yield from pair_actuals(dummies, actuals)
        return
    if target.interface_dummies is None:
        yield from pair_actuals(
            list_explicit_dummies(dummies, target.passed), actuals
        )
        return
    mapped = dict(zip(target.interface_dummies, dummies, strict=False))

    # Every alternate return occupies a position, even though all map to *.
    written = [
        key
        for key in target.interface_dummies
        if mapped.get(key) != target.passed
    ]
    for value, name in pair_actuals(written, actuals):
        yield Actual(value, mapped.get(name) if name else None)


class ArgumentType(NamedTuple):
    """
    The intrinsic type, kind and rank of an argument, by which a reference
    of a generic interface takes a routine of it.

    ``ArgumentType("real(kinds::rp)", 1)`` for ``real(rp) :: to(:)``, where
    ``rp`` is the constant of the module ``kinds``.
    """

    # The type with its kind, a named kind as ``module::name``.
    type_and_kind: str

    rank: int


class DummyType(NamedTuple):
    """What a **Dummy argument** takes of an **Actual argument**."""

    # None where the sources do not show it, for a type other than an
    # intrinsic one, and for a POINTER or ALLOCATABLE one, which another
    # routine of one generic interface may differ from by that alone.
    argument: ArgumentType | None

    optional: bool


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
        return list_explicit_dummies(
            list_dummy_names(self.interface), self.passed
        )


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

    def list_written_dummies(self) -> list[str]:
        """List arguments the caller can supply by name or position."""
        return list_explicit_dummies(
            list_dummy_names(self.interface), self.passed
        )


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
    )


def _join_callee_groups[K](
    groups: Mapping[K, list[Callees]],
) -> dict[K, Callees]:
    """Combine the alternatives of each generic spec or declaring scope."""
    return {key: join_callees(group) for key, group in groups.items()}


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

    # Whether a source gives a derived type a routine of defined input or
    # output, which a READ, WRITE or PRINT statement may run.
    defines_io: bool

    # The type of each **Dummy argument** of each routine of the sources, by
    # its name.
    dummy_types: Mapping[str, Mapping[str, DummyType]] = {}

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

    # Candidates by binding name, before checking a call's keywords.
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

    # What each operator and assignment runs, by its generic spec (see
    # ``names.read_generic_specs``): the routines of all its interfaces and
    # generic bindings in the sources.
    operators: Mapping[str, Callees] = {}

    # Assignment interfaces by declaring scope, subject to USE association.
    assignments: Mapping[int, Callees] = {}

    # Private assignment bindings by declaring scope.
    # Public ones travel with the object and are listed under None.
    type_assignments: Mapping[int | None, Callees] = {}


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
        dummy_types={
            scopes.routine.qualified: {
                dummy: _read_dummy_type(dummy, scopes.names)
                for dummy in list_dummy_names(scopes.routine.node)
            }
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


def _bind_operation(
    callees: Callees, *, assignment_owner: int | None = None
) -> Callees:
    """Pass the operands of an operation by position, even for PASS."""
    return callees._replace(
        routines=tuple(
            callee._replace(
                passed=None,
                assignment=AssignmentReceiver(assignment_owner, callee.passed)
                if assignment_owner is not None and callee.passed is not None
                else None,
            )
            for callee in callees.routines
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
            _resolve_name(
                binding.syntax.routine, each.lookup, known, specific=True
            ),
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

    generic: dict[str, set[str]] = {}
    operators: dict[str, list[Callees]] = {}
    assignments: dict[int, list[Callees]] = {}
    type_assignments: dict[int | None, list[Callees]] = {}
    pointer_components: set[str] = set()
    pointer_targets: set[str] = set()

    for each in types:
        for name, listed in each.generics.items():
            for spec in read_generic_specs(name) or {name}:
                generic.setdefault(spec, set()).update(listed)
                if spec != ASSIGNMENT:
                    continue

                # A child can override a specific binding without repeating
                # the generic.
                # Keep the overrides until export matches the receiver.
                possible = join_callees(
                    bound[binding]
                    for child in each.list_family()
                    for specific in listed
                    for binding in child.find_bindings(specific)
                    if not binding.deferred
                )
                scope = (
                    id(each.lookup.innermost)
                    if name in each.private_generics
                    else None
                )
                type_assignments.setdefault(scope, []).append(
                    _bind_operation(
                        possible, assignment_owner=id(each.derived.definition)
                    )
                )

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
                    for callee in _resolve_name(
                        str(target).lower(), lookup, known
                    ).routines
                    if not callee.routine.startswith(INTRINSIC)
                )
            elif kind == "Interface_Block":
                for spec in read_generic_specs(
                    str(require_part(item, "Interface_Stmt"))
                ):
                    targets = join_callees(
                        _resolve_name(name, lookup, known, specific=True)
                        for name in list_specific_names(item)
                    )
                    operators.setdefault(spec, []).append(targets)
                    if spec == ASSIGNMENT:
                        assignments.setdefault(id(owner), []).append(targets)

    bindings = _join_callee_groups(by_name)
    for name, listed in generic.items():
        found = [bindings[each] for each in listed if each in bindings]
        if read_generic_specs(name):
            operators.setdefault(name, []).append(
                _bind_operation(join_callees(found))
            )
        else:
            bindings[name] = join_callees(
                [bindings.get(name, Callees()), *found]
            )
    return known._replace(
        pointer_targets=frozenset(pointer_targets),
        bindings=bindings,
        pointer_components=frozenset(pointer_components),
        types=types,
        bound=bound,
        outside_overrides=frozenset(
            callee.routine
            for binding, found in bound.items()
            if binding.owner.extends_unknown()
            for callee in found.routines
        ),
        operators=_join_callee_groups(operators),
        assignments=_join_callee_groups(assignments),
        type_assignments=_join_callee_groups(type_assignments),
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


def _evaluate_selector(text: str, lookup: VisibleNames | None) -> int | None:
    """Evaluate an integer expression in its declaring scope."""
    if text.isdigit():
        return int(text)
    if lookup is None:
        return None

    location = SourceLocation(FileLine(lookup.qualified), ())
    try:
        expression = parse_alone(Expr, text)
        kinds = KindScope(integer_literal=True)
        for name in set(list_kind_names(expression)):
            origin = find_imported_kind(
                lookup.find_origins(name), integer_literal=True
            )
            if isinstance(origin, int):
                kinds.values[name] = origin
            elif isinstance(origin, Declared):
                owner = lookup.modules.resolver.find_declaring_node(origin)
                declaring = KindScope(
                    list(list_specification_statements(owner)),
                    integer_literal=True,
                )
                kinds.values[name] = declaring.evaluate_constant(
                    origin.name, location
                )
            else:
                return None
        return kinds.evaluate_constant(expression, location)
    except (CompilationError, NoMatchError):
        return None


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
                        length = _evaluate_selector(initial.length, declared)
                        if length is None or length > _MAX_LABEL_LENGTH:
                            return None
                        text = text[: max(0, length)].ljust(length)
                    constants[key] = text
            return constants[key]
        if kind_of(value) == "Intrinsic_Function_Reference":
            function = get_reference_name(value)
            actuals = list_actual_arguments(value)
            if function in {"achar", "char"}:
                arguments = map_actual_arguments(("i", "kind"), actuals)
                if not arguments or "i" not in arguments:
                    return None
                code = _evaluate_selector(str(arguments["i"]), visible)

                # The supported compilers use ASCII for C label characters.
                return (
                    chr(code) if code is not None and 0 <= code < 128 else None
                )
            arguments = map_actual_arguments(("string", "ncopies"), actuals)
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
                count = _evaluate_selector(str(arguments["ncopies"]), visible)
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
    """Match a call to one interface by position, keyword and receiver."""
    associated: dict[str, Base] = {}
    for value, name in pair_call_arguments(dummies, call.actuals, callee):
        if name is None:
            return None
        associated[name] = value
    if callee.passed is not None and call.receiver is not None:
        associated[callee.passed] = call.receiver
    return associated


def match_calls(call: Call, routines: SourceRoutines) -> Iterator[MatchedCall]:
    """Pair a call's arguments with each routine they can name."""
    for callee in call.callees.routines:
        dummies = routines.dummy_names[callee.routine]
        arguments = match_arguments(call, dummies, callee)
        if arguments is not None:
            yield MatchedCall(callee, arguments)


def list_calls(
    node: Base, scopes: Scopes, routines: SourceRoutines
) -> list[Call]:
    """
    List the calls that a node of the body of the routine of ``scopes``
    makes, each with the routines that it may run.

    The node is a CALL statement, a reference that may call a function (see
    ``Scopes.may_name_function``), or a defined operation.
    A name resolves to the routine that the sources define under it, to each
    specific routine of a generic interface, to an intrinsic routine, or to
    **Outside code**.
    A type-bound call keeps every binding its keywords allow.
    A defined operation runs every routine of its interfaces.
    A structure constructor of a derived type and a substring run none.
    ``f(i)%g(j)`` makes two calls where neither ``f`` nor ``g`` is an array.
    """
    kind = kind_of(node)
    if kind in DEFINED_OPERATIONS:
        operator = get_operator(node)
        (spec,) = read_generic_specs(f"operator({operator})")
        found = routines.operators.get(spec) or Callees(
            unresolved=f"runs the operator {operator.lower()}, which no source"
            " defines"
        )
        return [Call(found, [], implicit_binding=True)]
    if kind == "Data_Ref":
        return _list_part_calls(node, scopes, routines)

    actuals = list_actual_arguments(node)
    designator = get_designator(node)
    if kind_of(designator) == "Procedure_Designator":
        receiver = get_call_receiver(designator)
        binding = get_bound_name(designator)
        return [
            _read_bound_call(binding, receiver, actuals, node, scopes, routines)
        ]
    if kind_of(designator) not in {"Name", "Type_Name", "Intrinsic_Name"}:
        found = Callees(
            unresolved="calls what the sources do not show: "
            + collapse_blanks(node)
        )
        return [Call(found, actuals)]

    found = _resolve_name(
        str(designator).lower(),
        scopes.names.look_at(node),
        routines,
        call=node,
    )
    return [Call(found, actuals)]


def _list_part_calls(
    reference: Base, scopes: Scopes, routines: SourceRoutines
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
        if kind_of(part) != "Part_Ref" or scopes.is_array(
            path[: place + 1], reference
        ):
            continue
        if place == 0:
            calls += list_calls(part, scopes, routines)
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
                scopes,
                routines,
            )
        )
    return calls


def resolve_call(
    call: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees:
    """
    Resolve all calls that a node of a routine's body makes (see
    ``list_calls``).
    """
    return join_callees(
        found.callees for found in list_calls(call, scopes, routines)
    )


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
    """Resolve a callback name in a routine or a type's declaring scope."""
    found = lookup.find_meaning(name)
    if isinstance(found, Declared):
        meanings: Sequence[Declared] = [found]
    else:
        origins = lookup.find_origins(name) if found is not None else None
        meanings = () if origins is None else origins.declared

    for meaning in meanings:
        scope = lookup.modules.read_declaring(meaning)
        declared = scope.declarations.get(meaning.name)
        if meaning.name in scope.not_variables or (
            declared is not None
            and re.search(r"\bexternal\b", declared.attributes)
        ):
            return _resolve_name(name, lookup, routines)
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
    dummies = (
        set(list_dummy_names(scope))
        if find_header(scope) is not None
        else set()
    )
    own = modules.read_scope(scope)
    for name, declared in own.declarations.items():
        attributes = normalize(declared.attributes)
        if _INTRINSIC_TYPE.match(normalize(declared.dtype)) or (
            "parameter" in attributes
        ):
            continue
        if name in own.attributed:
            yield declared
            continue

        intent = _INTENT.search(attributes)
        if name in dummies:
            if intent is not None and intent[1] == "out":
                yield declared
        elif not declaration_keeps_value(declared, query="finalization"):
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


def _resolve_visible_assignments(
    statement: Base, scopes: Scopes, routines: SourceRoutines
) -> Callees:
    """Collect assignment generics in scope, including USE associations."""
    # A match from an unrelated module cannot rule out intrinsic assignment.
    visible = scopes.names.look_at(statement)
    resolver = visible.modules.resolver
    pending = list(visible.list_scopes())
    seen: set[int] = set()
    targets = [routines.type_assignments.get(None, Callees())]
    targets.extend(
        routines.type_assignments[id(owner)]
        for owner in pending
        if id(owner) in routines.type_assignments
    )
    while pending:
        owner = pending.pop()
        if id(owner) in seen:
            continue
        seen.add(id(owner))
        if id(owner) in routines.assignments:
            targets.append(routines.assignments[id(owner)])
        for item in list_children(find_part(owner, "Specification_Part")):
            if kind_of(item) != "Use_Stmt":
                continue
            used = read_use_statement(item)
            if used.only and not any(
                entry.local == ASSIGNMENT for entry in used.items
            ):
                continue
            module = resolver.find_used(used)
            if module is not None and resolver.is_exported(
                used.module, ASSIGNMENT
            ):
                pending.append(module)
    return join_callees(targets)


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
    redefinitions = read_redefinitions(
        scopes, scopes.routine.list_blocks_at(statement)
    )

    if operations_only:
        redefinitions = Redefinitions(specs=redefinitions.specs)
    if not redefinitions.may_run():
        return []

    # Only an operation that the standard gives no meaning for the types of
    # its operands may be a defined one: one with an operand of a derived
    # type, or with operands such as two LOGICAL ones for ``+``
    # (Fortran 2018, 15.4.3.4.2); so for assignment (15.4.3.4.3).
    defined = [
        node
        for part in parts
        for node in walk_nodes(part)
        if kind_of(node) in _INTRINSIC_OPERATIONS
        and _read_operation_type(node, statement, scopes) is None
    ]
    operations = [
        (node, read_generic_specs(f"operator({get_operator(node)})"))
        for node in defined
    ]
    if kind_of(statement) == "Assignment_Stmt":
        target = get_assignment_target(statement)
        value = get_assignment_value(statement)
        if not _is_intrinsic_assignment(target, value, statement, scopes):
            operations.append((statement, frozenset({ASSIGNMENT})))

    def resolve_operations(specs: Iterable[str]) -> Callees:
        return join_callees(
            routines.operators[spec]
            for spec in sorted(specs)
            if spec in routines.operators
        )

    if operations_only:
        return [
            Call(
                _resolve_visible_assignments(statement, scopes, routines)
                if ASSIGNMENT in applicable
                else resolve_operations(applicable),
                [],
                implicit_binding=True,
                operation=node,
            )
            for node, specs in operations
            if (applicable := specs & redefinitions.specs)
        ]

    operands = [
        value for node, _ in operations for value in list_operands(node)
    ]
    possible = {
        spec for _, specs in operations for spec in specs
    } & redefinitions.specs
    call = Call(
        resolve_operations(possible), [], implicit_binding=bool(possible)
    )
    if not redefinitions.outside or not _may_redefine_or_finalize(
        statement, parts, operands, scopes
    ):
        return [call]

    # **Outside code** that the operations may run may keep their operands,
    # through pointers.
    outside = Callees(outside=(OutsideCode(defines_operation=True),))
    return [call, Call(outside, operands)]


def _may_redefine_or_finalize(
    statement: Base,
    parts: Iterable[Base],
    operands: Sequence[Base],
    scopes: Scopes,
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
                or scopes.may_name_function(node, node)
            )
            and _read_operand_type(node, statement, scopes) is None
            for part in parts
            for node in walk_nodes(part)
        )
    )


def _is_intrinsic_assignment(
    target: Base, value: Base, at: Base, scopes: Scopes
) -> bool:
    """
    Tell whether the standard gives the assignment of ``value`` to
    ``target`` at ``at`` its meaning by their types and ranks.

    It does for numeric to numeric, LOGICAL to LOGICAL and CHARACTER of the
    default kind to the same, of a scalar or of a value of the target's
    rank.
    """
    assigned = _read_operand_type(target, at, scopes)
    given = _read_operand_type(value, at, scopes)
    if (
        assigned is None
        or given is None
        or given.rank not in {0, assigned.rank}
    ):
        return False

    categories = {assigned.category, given.category}
    return (
        categories <= {_Category.NUMERIC, _Category.COMPLEX}
        or categories == {_Category.LOGICAL}
        or categories == {_Category.CHARACTER}
    )


class _OperandType(NamedTuple):
    """
    The intrinsic type and rank of an operand: ``_OperandType(NUMERIC, 1)``
    for ``k(:)`` of an INTEGER array ``k``.
    """

    category: _Category
    rank: int


def _may_be_redefined(operation: Base, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether an interface that ``operation`` sees at ``at`` may redefine its
    intrinsic operator. A module that no source holds may bring one.
    """
    visible = read_redefinitions(scopes, scopes.routine.list_blocks_at(at))
    specs = read_generic_specs(f"operator({get_operator(operation)})")
    return visible.outside or bool(specs & visible.specs)


def may_run_defined_assignment(statement: Base, scopes: Scopes) -> bool:
    """
    Tell whether an assignment statement may call a routine in place of giving
    its target a new value.

    With an interface for ``assignment(=)``, ``p = a`` may for a derived type
    ``a``. The routine may read ``p``, or leave it as it is.
    ``p = 3`` of an INTEGER ``p`` never calls one. Nor does ``p = f()`` where
    each routine takes a derived type or an array on the left side.
    """
    visible = read_redefinitions(
        scopes, scopes.routine.list_blocks_at(statement)
    )
    target = get_assignment_target(statement)
    if not (
        visible.outside or ASSIGNMENT in visible.specs
    ) or _is_intrinsic_assignment(
        target, get_assignment_value(statement), statement, scopes
    ):
        return False

    assigned = _read_operand_type(target, statement, scopes)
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
        kind_of(node) in _INTRINSIC_OPERATIONS
        and _may_be_redefined(node, at, scopes)
        and _read_operation_type(node, at, scopes) is None
    )


def may_run_defined_io(statement: Base, scopes: Scopes) -> bool:
    """
    Tell whether a READ, WRITE or PRINT statement may run a routine that a
    derived type gives its input or output.

    It may where an item, or an object of a namelist group, may have such a
    type. ``print *, k`` of an INTEGER ``k`` runs none.
    """
    return get_namelist_group(statement) is not None or any(
        _read_operand_type(item, item, scopes) is None
        for item in list_transferred_items(statement)
    )


def is_internal_file(unit: Base, scopes: Scopes) -> bool | None:
    """
    Tell whether the unit of an input or output statement is a variable that
    holds the file, not a number. None where its type is not known.
    """
    typed = _read_operand_type(unit, unit, scopes)
    return None if typed is None else typed.category is _Category.CHARACTER


def may_finalize(statement: Base, scopes: Scopes) -> bool:
    """
    Tell whether a DEALLOCATE or an END BLOCK statement may run a finalizer.

    It may where it ends an object whose type may come from a module that the
    sources do not hold. Types of the sources have none.
    """
    kind = kind_of(statement)
    if (
        kind not in {"Deallocate_Stmt", "End_Block_Stmt"}
        or not read_redefinitions(
            scopes, scopes.routine.list_blocks_at(statement)
        ).outside
    ):
        return False

    if kind == "End_Block_Stmt":
        block = get_parent(statement)
        return _may_have_implicit_objects(
            (block, *scopes.routine.chain)
        ) or any(_list_finalized(block, scopes.names.modules))
    return any(
        _read_operand_type(item, statement, scopes) is None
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

    ranks = OperandRanks(scopes)
    categories = {
        ranks.find_category(unwrap_parentheses(side))
        for side in list_operands(assignment)
    }
    return categories == {_Category.LOGICAL} or categories <= {
        _Category.NUMERIC,
        _Category.COMPLEX,
    }


def _read_operation_type(
    operation: Base, at: Base, scopes: Scopes
) -> _OperandType | None:
    """
    Read the type of the result of an operation at ``at`` that the standard
    gives its meaning by the types and ranks of its operands.

    Returns None where it does not, or where those are not known: the
    operation may then be a defined one.
    Operands of two ranks have no intrinsic meaning unless one is a scalar.
    """
    operands = [
        _read_operand_type(operand, at, scopes)
        for operand in list_operands(operation)
    ]
    return _combine_operand_types(operation, operands)


def _combine_operand_types(
    operation: Base, operands: Sequence[_OperandType | None]
) -> _OperandType | None:
    """Apply the intrinsic operator rules once its operands are known."""
    if None in operands:
        return None

    ranks = {operand.rank for operand in operands if operand} - {0}
    if len(ranks) > 1:
        return None

    category = _read_result_category(
        get_operator(operation).lower(),
        {operand.category for operand in operands if operand},
    )
    return (
        None
        if category is None
        else _OperandType(category, max(ranks, default=0))
    )


def _read_result_category(
    operator: str, categories: set[_Category]
) -> _Category | None:
    """
    Read the category of the result of the intrinsic ``operator`` on
    operands of ``categories``: LOGICAL for ``<`` of numeric operands.

    Returns None where the operator is no intrinsic one of them.
    """
    numeric = {_Category.NUMERIC, _Category.COMPLEX}
    if operator in _ARITHMETIC and categories <= numeric:
        return (
            _Category.COMPLEX
            if _Category.COMPLEX in categories
            else _Category.NUMERIC
        )
    if operator == "//" and categories == {_Category.CHARACTER}:
        return _Category.CHARACTER
    if operator in _EQUALITY and (
        categories <= numeric or categories == {_Category.CHARACTER}
    ):
        return _Category.LOGICAL
    if operator in _ORDERING and categories in (
        {_Category.NUMERIC},
        {_Category.CHARACTER},
    ):
        return _Category.LOGICAL
    if operator in _LOGICAL_OPERATORS and categories == {_Category.LOGICAL}:
        return _Category.LOGICAL
    return None


class OperandRank(NamedTuple):
    """Known rank or a lower bound when some dimensions are uncertain."""

    minimum: int
    exact: bool = True

    def is_scalar(self) -> bool:
        return self.exact and self.minimum == 0

    def read_exact(self) -> int | None:
        """Return the rank only if every dimension is known."""
        return self.minimum if self.exact else None


_UNKNOWN_RANK = OperandRank(0, exact=False)


def _infer_subscript_rank(
    subscripts: Sequence[Base], infer_rank: Callable[[Base], OperandRank]
) -> OperandRank:
    """A triplet or vector keeps an axis. A scalar removes it."""
    count = 0
    exact = True
    for part in subscripts:
        if kind_of(part) == "Subscript_Triplet":
            count += 1
            continue

        rank = infer_rank(part)
        if rank.minimum > 1:
            return _UNKNOWN_RANK
        count += rank.minimum
        exact = exact and rank.exact
    return OperandRank(count, exact)


def _list_type_sources(name: str, actuals: Sequence[Base]) -> Iterator[Base]:
    """List the arguments that determine an intrinsic result's type."""
    if name == "merge":
        keywords = INTRINSICS[name].keywords
        sources = _MERGE_SOURCES
    elif name == "transfer":
        keywords = _TRANSFER_KEYWORDS
        sources = ("mold",)
    elif name == "dot_product":
        keywords = sources = ("vector_a", "vector_b")
    else:
        keywords = sources = (_TRANSFORM_SOURCES[name],)
    for value, key in pair_actuals(keywords, actuals):
        if key in sources:
            yield value


def _find_rank_argument(
    actuals: Sequence[Base], dummies: Sequence[str], wanted: str
) -> Base | None:
    """Find the argument that determines rank, by position or keyword."""
    return next(
        (
            value
            for value, key in pair_actuals(dummies, actuals)
            if key == wanted
        ),
        None,
    )


def _skip_source_lookup(value: Base) -> None:
    """Before export, resolved function results are unavailable."""
    return None


class OperandRanks(NamedTuple):
    """Infer operand ranks with the current source bindings."""

    scopes: Scopes
    find_source_type: Callable[[Base], OriginalActualType | None] = (
        _skip_source_lookup
    )

    def infer_elemental_rank(self, arguments: Iterable[Base]) -> OperandRank:
        """All nonscalar operands of an elemental operation conform."""
        minimum = 0
        exact = True
        for rank in map(self.infer_rank, arguments):
            if rank.exact and rank.minimum:
                return rank
            if not rank.exact:
                exact = False
                minimum = max(minimum, rank.minimum)
        return OperandRank(minimum, exact)

    def _has_intrinsic_operator(self, expression: Base) -> bool:
        """Rule out a defined operation."""
        if kind_of(expression) not in _INTRINSIC_OPERATIONS:
            return False
        return not _may_be_redefined(expression, expression, self.scopes)

    def find_category(self, value: Base) -> _Category | None:
        """Find the intrinsic type of a value. None where it is not known."""
        typed = _read_operand_type(value, value, self.scopes)
        if typed is not None:
            return typed.category
        if self._has_intrinsic_operator(value):
            operator = get_operator(value).lower()
            if operator in _ARITHMETIC:
                return _Category.NUMERIC
            if operator in _LOGICAL_OPERATORS | _EQUALITY | _ORDERING:
                return _Category.LOGICAL
        if kind_of(value) == "Intrinsic_Function_Reference":
            name = get_reference_name(value)
            if means_intrinsic(name, value, self.scopes):
                return self._find_intrinsic_category(
                    name, list_actual_arguments(value)
                )
        actual = self.find_source_type(value)
        return _categorize(actual.dtype) if actual is not None else None

    def _find_intrinsic_category(
        self, name: str, actuals: Sequence[Base]
    ) -> _Category | None:
        """Distinguish INTEGER and LOGICAL intrinsic results for DIM or MASK."""
        if name in _REDUCED_RESULTS:
            return _REDUCED_RESULTS[name]
        if name in _LOGICAL_ELEMENTALS:
            return _Category.LOGICAL
        if name in {"merge", "transfer", "dot_product"}:
            for value in _list_type_sources(name, actuals):
                category = self.find_category(unwrap_parentheses(value))
                if category is not None:
                    return category
            return None
        if (
            name in _SCALAR_REDUCTIONS
            or name in _LOCATIONS
            or name in _OPERAND_ELEMENTALS
            or name in _INTEGER_INQUIRIES
            or name in INTRINSICS
        ):
            return _Category.NUMERIC
        return None

    def _infer_reduction_rank(
        self,
        name: str,
        actuals: Sequence[Base],
    ) -> OperandRank:
        """DIM removes one axis. A positional MASK can occupy its place."""
        position = 2 if name == "findloc" else 1
        without_dim = OperandRank(int(name in _LOCATIONS))
        candidate = find_dim_argument(actuals, position)
        if candidate is None:
            return without_dim

        source_dummy = "mask" if name in _REDUCED_RESULTS else "array"
        source = _find_rank_argument(actuals, (source_dummy,), source_dummy)
        rank = self.infer_rank(source) if source is not None else _UNKNOWN_RANK
        with_dim = OperandRank(max(0, rank.minimum - 1), rank.exact)
        if (
            get_keyword(candidate) is not None
            or source_dummy == "mask"
            or name == "norm2"
        ):
            return with_dim

        # Only an integer scalar can supply DIM.
        category = self.find_category(unwrap_parentheses(candidate))
        if category == _Category.LOGICAL:
            return without_dim
        if category == _Category.NUMERIC:
            return with_dim
        if self.infer_rank(candidate).minimum:
            return without_dim
        if without_dim == with_dim:
            return without_dim
        return OperandRank(
            min(without_dim.minimum, with_dim.minimum), exact=False
        )

    def _infer_reshape_rank(self, value: Base) -> OperandRank:
        """The size of the SHAPE vector gives the rank of the result."""
        shape = unwrap_parentheses(value)
        if kind_of(shape) == "Array_Constructor":
            axes = list_constructor_values(shape, ignore_conversion=True)

            # Each scalar contributes an extent.
            # An array may be empty.
            count = sum(self.infer_rank(axis).is_scalar() for axis in axes)
            return OperandRank(max(1, count), exact=count == len(axes))

        if (
            kind_of(shape) == "Intrinsic_Function_Reference"
            and get_reference_name(shape) == "shape"
            and means_intrinsic("shape", shape, self.scopes)
        ):
            source = _find_rank_argument(
                list_actual_arguments(shape), ("source", "kind"), "source"
            )
            if source is not None:
                return self.infer_rank(source)
        return OperandRank(1, exact=False)

    def _infer_selection_rank(self, value: Base) -> OperandRank:
        """A nonscalar selection determines the rank of the whole path."""
        path = read_path(value)
        if path is not None:
            for place, part in enumerate(list_path_parts(value), start=1):
                if kind_of(part) != "Part_Ref" or not self.scopes.is_array(
                    path[:place], value
                ):
                    continue
                rank = _infer_subscript_rank(
                    list_subscripts(part), self.infer_rank
                )
                if rank.minimum:
                    return rank
        return _UNKNOWN_RANK

    def infer_rank(self, argument: Base) -> OperandRank:
        """Infer the rank, or a lower bound when some axes are unknown."""
        argument = unwrap_parentheses(argument)
        kind = kind_of(argument)
        if kind != "Intrinsic_Function_Reference":
            typed = _read_operand_type(argument, argument, self.scopes)
            if typed is not None:
                return OperandRank(typed.rank)
        if kind == "Array_Constructor":
            return OperandRank(1)
        if self._has_intrinsic_operator(argument):
            return self.infer_elemental_rank(list_operands(argument))
        if kind != "Intrinsic_Function_Reference" or not means_intrinsic(
            get_reference_name(argument), argument, self.scopes
        ):
            actual = self.find_source_type(argument)
            if actual is not None:
                return OperandRank(actual.rank)
            return self._infer_selection_rank(argument)

        name = get_reference_name(argument)
        if name in _SCALAR_RESULTS or name == "dot_product":
            return OperandRank(0)
        actuals = list_actual_arguments(argument)
        if name in BOUND_INTRINSICS:
            return OperandRank(int(find_dim_argument(actuals) is None))
        if name in _LOCATIONS or name in _SCALAR_REDUCTIONS:
            return self._infer_reduction_rank(name, actuals)
        if name in {"shape", "pack"}:
            return OperandRank(1)
        if name == "transpose":
            return OperandRank(2)
        if name == "matmul":
            ranks = [self.infer_rank(get_actual_value(arg)) for arg in actuals]
            if any(rank.exact and rank.minimum == 1 for rank in ranks):
                return OperandRank(1)
            if all(rank.minimum == 2 for rank in ranks):
                return OperandRank(2)
            return OperandRank(1, exact=False)
        if name == "reshape":
            shape = _find_rank_argument(actuals, ("source", "shape"), "shape")
            if shape is not None:
                return self._infer_reshape_rank(shape)
            return OperandRank(1, exact=False)
        if name in {"cshift", "eoshift", "spread", "unpack"}:
            if name == "unpack":
                source = _find_rank_argument(
                    actuals, ("vector", "mask"), "mask"
                )
            elif name == "spread":
                source = _find_rank_argument(actuals, ("source",), "source")
            else:
                source = _find_rank_argument(actuals, ("array",), "array")
            if source is None:
                return OperandRank(1, exact=False)
            rank = self.infer_rank(source)
            if name == "spread":
                return OperandRank(rank.minimum + 1, rank.exact)
            return OperandRank(max(1, rank.minimum), rank.exact)
        if name == "transfer":
            mold = _UNKNOWN_RANK
            for value, dummy in pair_actuals(_TRANSFER_KEYWORDS, actuals):
                if dummy == "size":
                    return OperandRank(1)
                if dummy == "mold":
                    mold = self.infer_rank(value)
            if mold.minimum:
                return OperandRank(1)
            return mold
        if name in _INTEGER_INQUIRIES:
            return OperandRank(0)
        if name in _OPERAND_ELEMENTALS:
            return self.infer_elemental_rank(
                get_actual_value(item) for item in actuals
            )
        return (
            OperandRank(0)
            if self.scopes.is_scalar(argument, argument)
            else _UNKNOWN_RANK
        )

    def excludes_scalar_object(self, operand: Base) -> bool:
        """Tell whether the value cannot be a scalar of derived type."""
        value = unwrap_parentheses(operand)
        if kind_of(
            value
        ) == "Array_Constructor" or self._has_intrinsic_operator(value):
            return True
        if _read_operand_type(value, value, self.scopes) is not None:
            return True
        if read_path(value) is not None:
            return bool(self.infer_rank(value).minimum)
        if kind_of(value) != "Intrinsic_Function_Reference":
            return False

        name = get_reference_name(value)
        if name not in INTRINSIC_FUNCTIONS or not means_intrinsic(
            name, value, self.scopes
        ):
            return False

        # Of the parser's intrinsics, only MERGE, TRANSFER and NULL can
        # produce a scalar of derived type.
        if name == "merge":
            return any(
                self.infer_rank(argument).minimum
                or (
                    dummy in _MERGE_SOURCES
                    and self.excludes_scalar_object(argument)
                )
                for argument, dummy in pair_actuals(
                    INTRINSICS[name].keywords, list_actual_arguments(value)
                )
            )
        if name == "transfer":
            return bool(self.infer_rank(value).minimum)
        return name != "null"


def _read_operand_type(
    operand: Base, at: Base, scopes: Scopes
) -> _OperandType | None:
    """
    Read the intrinsic type and rank of an operand at ``at``: a literal, an
    intrinsic operation, or a variable, its element, its section by
    triplets, or its component.

    Returns None for a derived type, a CHARACTER of another kind than the
    default, and where the sources do not show the type or the rank.
    """
    operand = unwrap_parentheses(operand)
    kind = kind_of(operand)
    if kind == "Name" and is_implied_do_index(operand):
        return _OperandType(_Category.NUMERIC, 0)
    if kind in _INTRINSIC_OPERATIONS:
        return _read_operation_type(operand, at, scopes)
    if kind == "Intrinsic_Function_Reference":
        result = _read_intrinsic_result(operand, at, scopes)
        if result is None:
            return None
        rank = result.rank.read_exact()
        return _OperandType(result.category, rank) if rank is not None else None
    if base := _LITERAL_TYPES.get(kind):
        if kind == "Char_Literal_Constant" and get_literal_kind(operand):
            return None
        category = _categorize(base)
        return _OperandType(category, 0) if category else None

    reference = _read_reference_type(operand, at, scopes)
    if reference is None or reference.rank is None:
        return None
    category = _categorize(reference.dtype)
    return None if category is None else _OperandType(category, reference.rank)


class _ReferenceType(NamedTuple):
    dtype: str
    rank: int | None
    owner: VisibleNames


def _read_reference_type(
    operand: Base, at: Base, scopes: Scopes
) -> _ReferenceType | None:
    """Read the selected type and rank of a variable or part of it."""
    kind = kind_of(operand)
    path = read_path(operand)
    if path is None or kind not in {"Name", "Part_Ref", "Data_Ref"}:
        return None

    found = _find_declaration(path[0], at, scopes)
    if found is None:
        return None

    declared = found.declaration
    lookup = scopes.names.look_at(at)
    owner = lookup.enter_declaration(found.origin)
    rank: int | None = 0
    for place, part in enumerate(list_path_parts(operand)):
        if place:
            component = owner.select_component(declared.dtype, path[place])
            if component is None:
                return None
            declared = component.declaration
            owner = component.owner
        axes = _read_rank(declared)
        if kind_of(part) == "Part_Ref":
            if not axes:
                return None
            axes = _read_selected_rank(part, axes, scopes)
        # A subscript can select a scalar or a vector of the same element type.
        rank = None if rank is None or axes is None else rank + axes
    return _ReferenceType(declared.dtype, rank, owner)


class _IntrinsicResult(NamedTuple):
    category: _Category
    rank: OperandRank


def _read_intrinsic_result(
    reference: Base, at: Base, scopes: Scopes
) -> _IntrinsicResult | None:
    """
    Read the type and rank of the result of a reference at ``at`` to an
    intrinsic function whose result has a fixed type: LOGICAL for
    ``any(a > 0)``.

    Returns None for another function, and where a scope of the sources, or
    a module that no source holds, may give the name another meaning.
    """
    name = get_reference_name(reference)
    category = _SCALAR_RESULTS.get(name) or _REDUCED_RESULTS.get(name)
    if category is None or not means_intrinsic(name, at, scopes):
        return None
    if name in _SCALAR_RESULTS:
        return _IntrinsicResult(category, OperandRank(0))
    return _IntrinsicResult(
        category, OperandRanks(scopes).infer_rank(reference)
    )


def means_intrinsic(name: str, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether ``name`` at ``at`` can only mean the intrinsic routine of
    the name: where no scope names it but by an INTRINSIC statement, and no
    module that no source holds may bring it.
    """
    if scopes.is_associate_name(name, at):
        return False

    lookup = scopes.names.look_at(at)
    found = lookup.find_meaning(name)
    if found is None:
        return True
    if isinstance(found, Declared):
        node = scopes.names.modules.resolver.find_declaring_node(found)
        return found.name == name and _declares_intrinsic(found, node)

    origins = lookup.find_origins(name)
    return origins is not None and origins.is_empty()


def is_constructor(reference: Base, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether a reference at ``at`` surely makes an object of a derived type:
    ``point(1, 2)`` where ``point`` is a type and no generic name.
    """
    designator = get_designator(reference)
    if kind_of(designator) not in {"Name", "Type_Name"}:
        return False

    name = str(designator).lower()
    modules = scopes.names.modules
    found = scopes.names.look_at(at).find_meaning(name)
    return (
        isinstance(found, Declared)
        and not scopes.is_associate_name(name, at)
        and not modules.resolver.is_generic(found)
        and found.name in modules.read_declaring(found).types
    )


def _read_selected_rank(
    reference: Base, rank: int, scopes: Scopes
) -> int | None:
    """
    Read the rank of what subscripts select of an array of ``rank``: 0 for
    ``a(i, j)``, 1 for ``a(1:n, j)`` and for ``a(v, j)`` with an array
    ``v``.

    Returns None where the rank is not known, as for a function reference.
    """
    subscripts = get_argument_list(reference)
    if subscripts is None:
        return None

    parts = list_children(subscripts)
    if len(parts) != rank:
        return None

    ranks = OperandRanks(scopes)
    selected = _infer_subscript_rank(parts, ranks.infer_rank)
    return selected.read_exact()


def _categorize(type_spec: str) -> _Category | None:
    """
    Read the category of a **Type spec**: NUMERIC for ``real(8)``, None for
    ``type(grid)`` and for ``character(kind=ucs4)``.
    """
    normalized = normalize(type_spec)
    for pattern, category in _CATEGORIES:
        if pattern.match(normalized):
            return category
    return None


class _FoundDeclaration(NamedTuple):
    """A variable and its declaration in the scope that defines it."""

    origin: Declared
    declaration: Declaration


def _find_declaration(
    name: str, at: Base, scopes: Scopes
) -> _FoundDeclaration | None:
    """Read the visible declaration of a variable, retaining its scope."""
    origin = scopes.find_declaration(name, at)
    if origin is None:
        return None

    scope = scopes.names.modules.read_declaring(origin)
    declared = scope.find_type_and_shape(origin.name)
    return None if declared is None else _FoundDeclaration(origin, declared)


class _IntrinsicType(NamedTuple):
    base: str
    kind: int | None


class _TypeSelector(NamedTuple):
    base: str
    kind: int | str


@lru_cache(maxsize=256)
def _parse_type_selector(dtype: str) -> _TypeSelector | None:
    """Cache only the written type, since kind names depend on scope."""
    try:
        spec = parse_alone(Intrinsic_Type_Spec, dtype)
    except NoMatchError:
        return None
    base, selector = read_intrinsic_selector(spec)
    if isinstance(selector, int):
        return _TypeSelector(base, selector)

    return _TypeSelector(base, str(selector))


def _read_intrinsic_type(
    dtype: str, lookup: VisibleNames | None
) -> _IntrinsicType | None:
    """Keep the intrinsic type even where its kind is unknown."""
    written = _parse_type_selector(dtype)
    if written is None:
        return None
    kind = written.kind
    if isinstance(kind, str):
        kind = _evaluate_selector(kind, lookup)
    return _IntrinsicType(written.base, kind)


class _ActualType(NamedTuple):
    """An actual argument can have a known element type but unknown rank."""

    rank: int | None
    intrinsic: _IntrinsicType | None
    derived: str | None = None
    owner: VisibleNames | None = None


def _read_arithmetic_type(operands: Sequence[_IntrinsicType]) -> _IntrinsicType:
    """Promote real and complex operands independently of integer kinds."""
    floating = [item for item in operands if item.base in {"real", "complex"}]
    kinds = [item.kind for item in floating or operands]
    base = operands[0].base
    if floating:
        base = (
            "complex"
            if any(item.base == "complex" for item in floating)
            else "real"
        )
    if None in kinds:
        return _IntrinsicType(base, None)
    return _IntrinsicType(base, max(kind for kind in kinds if kind is not None))


def _read_result_kind(
    arguments: Mapping[str, Base], lookup: VisibleNames
) -> int | None:
    """Read an intrinsic function's optional KIND argument."""
    if "kind" not in arguments:
        return DEFAULT_KIND
    return _evaluate_selector(str(arguments["kind"]), lookup)


def _read_intrinsic_actual(
    value: Base, at: Base, scopes: Scopes
) -> _ActualType | None:
    """Read an intrinsic result's element type and rank where known."""
    name = get_reference_name(value)
    result = _read_intrinsic_result(value, at, scopes)
    if result is not None:
        category, rank = result
        base = "logical" if category == _Category.LOGICAL else "integer"
        kind = DEFAULT_KIND
        if _REDUCED_RESULTS.get(name) == _Category.LOGICAL:
            mask = _find_rank_argument(
                list_actual_arguments(value), ("mask",), "mask"
            )
            argument = (
                _read_actual_type(mask, at, scopes)
                if mask is not None
                else None
            )
            kind = (
                argument.intrinsic.kind
                if argument and argument.intrinsic
                else None
            )
        elif dummies := _INQUIRY_ARGUMENTS.get(name):
            arguments = map_actual_arguments(
                dummies, list_actual_arguments(value)
            )
            kind = (
                _read_result_kind(arguments, scopes.names.look_at(at))
                if arguments
                else None
            )
        return _ActualType(rank.read_exact(), _IntrinsicType(base, kind))

    if name in _TRANSFORM_SOURCES or name in {"merge", "transfer"}:
        rank = OperandRanks(scopes).infer_rank(value)
        for item in _list_type_sources(name, list_actual_arguments(value)):
            actual = _read_actual_type(item, at, scopes)
            if actual is not None and actual.intrinsic is not None:
                return actual._replace(rank=rank.read_exact())
        return None

    if name in _LOGICAL_ELEMENTALS and name != "logical":
        rank = OperandRanks(scopes).infer_rank(value)
        return _ActualType(
            rank.read_exact(),
            _IntrinsicType("logical", DEFAULT_KIND),
        )

    if name in {"matmul", "dot_product"}:
        # Products combine two numeric or two logical operands.
        factors = []
        for item in list_actual_arguments(value):
            factor = _read_actual_type(get_actual_value(item), at, scopes)
            if factor is None or factor.intrinsic is None:
                return None
            factors.append(factor.intrinsic)
        if len(factors) != 2:
            return None
        rank = OperandRanks(scopes).infer_rank(value)
        product = _read_arithmetic_type(factors)
        # GNU Fortran returns default LOGICAL for a logical MATMUL.
        # DOT_PRODUCT takes the kind of the logical operation instead.
        if name == "matmul" and product.base == "logical":
            product = _IntrinsicType("logical", DEFAULT_KIND)
        return _ActualType(rank.read_exact(), product)

    if name not in {"int", "real", "logical"}:
        return None

    dummies = ("l", "kind") if name == "logical" else INTRINSICS[name].keywords
    source = dummies[0]
    arguments = map_actual_arguments(dummies, list_actual_arguments(value))
    if not arguments or source not in arguments:
        return None
    operand = _read_actual_type(arguments[source], at, scopes)
    if operand is None:
        return None

    kind = _read_result_kind(arguments, scopes.names.look_at(at))
    if name == "real" and "kind" not in arguments:
        # REAL of a complex value preserves the kind of its real part.
        if operand.intrinsic is None:
            kind = None
        elif operand.intrinsic.base == "complex":
            kind = operand.intrinsic.kind
    base = "integer" if name == "int" else name
    return _ActualType(operand.rank, _IntrinsicType(base, kind))


def _read_actual_type(
    value: Base, at: Base, scopes: Scopes
) -> _ActualType | None:
    """Keep exact rank even when the argument type is unknown."""
    value = unwrap_parentheses(value)
    known = _read_known_type(value, at, scopes)
    if known is not None:
        return known
    rank = OperandRanks(scopes).infer_rank(value).read_exact()
    return _ActualType(rank, None) if rank is not None else None


def _find_index_kind(value: Base, scopes: Scopes) -> int | None:
    """Resolve an implicitly typed index where its IMPLICIT statement stands."""
    lookup = scopes.names.look_at(value)
    name = str(value).lower()
    if lookup.find_meaning(name) is not None:
        return None

    implicit = find_implicit_types(lookup.innermost).get(name[0])
    if implicit is None:
        return None
    owner = lookup.enter(implicit.scope) if implicit.scope is not None else None
    declared = _read_intrinsic_type(implicit.dtype, owner)
    if declared is None or declared.base != "integer":
        return None
    return declared.kind


def _read_known_type(
    value: Base, at: Base, scopes: Scopes
) -> _ActualType | None:
    """Read the type and rank of an actual argument where known."""
    if kind_of(value) in {"Array_Constructor", "Ac_Implied_Do"}:
        # Without a Type spec all elements have the same type and kind.
        items = (
            list_constructor_values(value)
            if kind_of(value) == "Array_Constructor"
            else list_children(require_part(value, "Ac_Value_List"))
        )
        for item in items:
            if kind_of(item) == "Ac_Spec":
                spec = find_part(item, "Intrinsic_Type_Spec")
                if spec is None:
                    return None
                intrinsic = _read_intrinsic_type(
                    str(spec), scopes.names.look_at(at)
                )
                return _ActualType(1, intrinsic)
            element = _read_actual_type(item, at, scopes)
            if element is not None and element.intrinsic is not None:
                return element._replace(rank=1)
        return None

    if kind_of(value) in _INTRINSIC_OPERATIONS:
        operands = []
        known = []
        unknown_rank = False
        for part in list_operands(value):
            arg = _read_actual_type(part, at, scopes)
            if arg is None or arg.intrinsic is None:
                return None
            category = _categorize(arg.intrinsic.base)
            if category is None or (
                category == _Category.CHARACTER
                and arg.intrinsic.kind != CHARACTER_KIND
            ):
                return None
            # A unary operator or a scalar partner preserves an unknown rank.
            # Two arrays might need a defined operator when ranks differ.
            if arg.rank is None:
                if unknown_rank:
                    return None
                unknown_rank = True
            operands.append(_OperandType(category, arg.rank or 0))
            known.append(arg.intrinsic)

        result = _combine_operand_types(value, operands)
        if result is None or (unknown_rank and result.rank):
            return None
        rank = None if unknown_rank else result.rank
        operator = get_operator(value)
        if operator in _ARITHMETIC:
            return _ActualType(rank, _read_arithmetic_type(known))
        if operator == "//":
            return _ActualType(rank, known[0])
        if result.category == _Category.LOGICAL:
            kind = DEFAULT_KIND
            if operator.lower() in _LOGICAL_OPERATORS:
                kind = _read_arithmetic_type(known).kind
            return _ActualType(rank, _IntrinsicType("logical", kind))
        return None
    if kind_of(value) in {"Intrinsic_Function_Reference", "Part_Ref"}:
        name = get_reference_name(value)
        if (
            kind_of(value) == "Intrinsic_Function_Reference"
            or name in _SCALAR_RESULTS
        ) and means_intrinsic(name, at, scopes):
            return _read_intrinsic_actual(value, at, scopes)

    base = _LITERAL_TYPES.get(kind_of(value).removeprefix("Signed_"))
    if base is None:
        reference = _read_reference_type(value, at, scopes)
        if (
            reference is None
            and kind_of(value) == "Name"
            and is_implied_do_index(value)
        ):
            kind = _find_index_kind(value, scopes)
            return _ActualType(0, _IntrinsicType("integer", kind))
        if reference is None:
            return None
        return _ActualType(
            reference.rank,
            _read_intrinsic_type(reference.dtype, reference.owner),
            read_derived_type_name(reference.dtype),
            reference.owner,
        )
    selector = get_literal_kind(value)
    if selector is not None:
        kind = _evaluate_selector(selector, scopes.names.look_at(at))
    elif base == "real" and is_double_literal(str(value)):
        kind = DOUBLE_KIND
    elif base == "character":
        kind = CHARACTER_KIND
    elif base == "complex":
        # Only the real parts select the kind, defaulting when both
        # parts are integers.
        real_kinds = []
        for part in list_children(value):
            component = _read_actual_type(part, at, scopes)
            if component is None or component.intrinsic is None:
                return _ActualType(0, _IntrinsicType("complex", None))
            if component.intrinsic.base == "real":
                if component.intrinsic.kind is None:
                    return _ActualType(0, _IntrinsicType("complex", None))
                real_kinds.append(component.intrinsic.kind)
        kind = max(real_kinds, default=DEFAULT_KIND)
    else:
        kind = DEFAULT_KIND
    return _ActualType(0, _IntrinsicType(base, kind))


def _list_optional_names(body: Base) -> Iterator[str]:
    """Include attributes on data and callback declarations alike."""
    for statement in list_specification_statements(body):
        if kind_of(statement) == "Optional_Stmt":
            yield from list_entity_names(statement)
        elif kind_of(statement) in {
            "Type_Declaration_Stmt",
            "Procedure_Declaration_Stmt",
        } and "optional" in map(str.lower, list_attributes(statement)):
            yield from list_declared_names(statement)


def _find_declared_type(lookup: VisibleNames, name: str) -> Base | None:
    origin = lookup.modules.resolver.find_declared(
        lookup.list_scopes(), name, type_name=True
    )
    if origin is None:
        return None
    derived = lookup.modules.read_declaring(origin).types.get(origin.name)
    return None if derived is None else derived.definition


def _may_be_same_type(left: Base, right: Base) -> bool:
    """Separate definitions can denote the same SEQUENCE or BIND(C) type."""
    if left is right:
        return True

    first = require_part(left, "Derived_Type_Stmt")
    second = require_part(right, "Derived_Type_Stmt")
    if list_declared_names(first) != list_declared_names(second):
        return False

    def binds(header: Base) -> bool:
        return "bind(c)" in map(normalize, list_attributes(header))

    return (binds(first) and binds(second)) or (
        find_part(left, "Sequence_Stmt") is not None
        and find_part(right, "Sequence_Stmt") is not None
    )


def _is_input_pointer(
    body: Base, name: str, declaration: Declaration | None
) -> bool:
    """An INTENT(IN) pointer can also take a valid pointer target."""
    if declaration and "intent(in)" in normalize(declaration.attributes):
        return True
    return any(
        kind_of(statement) == "Intent_Stmt"
        and name in list_entity_names(statement)
        and normalize(statement).startswith("intent(in)")
        for statement in list_specification_statements(body)
    )


def has_type_mismatch(
    arguments: Mapping[str, Base],
    at: Base,
    scopes: Scopes,
    callee: VisibleNames,
    dummies: Sequence[str],
    types: SourceTypes,
) -> bool:
    """
    Rule out an overload even when some argument types are unknown.

    An INTEGER flag excludes a REAL overload, even when both accept a
    callback whose characteristics are unknown. Kinds can be aliases.
    """
    callee = callee.look_at_header()
    body = callee.innermost
    declared = callee.modules.read_scope(body)
    missing = set(dummies) - arguments.keys()
    if missing and missing.difference(_list_optional_names(body)):
        return True

    elemental = "elemental" in list_prefix_specs(read_header(body))
    for name, actual in arguments.items():
        value = get_actual_value(actual)
        if kind_of(value) == "Name" and (
            name in declared.allocatables or name in declared.pointers
        ):
            origin = scopes.find_declaration(str(value).lower(), at)
            if origin is not None:
                source = scopes.names.modules.read_declaring(origin)
                if (
                    name in declared.allocatables
                    and origin.name in source.pointers
                ):
                    return True
                if (
                    name in declared.pointers
                    and origin.name in source.allocatables
                    and not _is_input_pointer(
                        body, name, declared.declarations.get(name)
                    )
                ):
                    return True
        dummy = declared.find_type_and_shape(name)
        if dummy is None:
            continue
        given = _read_actual_type(value, at, scopes)
        if given is None:
            continue
        if (
            not elemental
            and given.rank is not None
            and _read_rank(dummy) not in {None, given.rank}
        ):
            return True

        wanted = _read_intrinsic_type(dummy.dtype, callee)
        supplied = given.intrinsic
        if wanted and supplied:
            if supplied.base != wanted.base or (
                supplied.kind is not None
                and wanted.kind is not None
                and supplied.kind != wanted.kind
            ):
                return True
            continue

        expected_type = read_derived_type_name(dummy.dtype)
        actual_type = given.derived
        if (expected_type and supplied) or (actual_type and wanted):
            return True
        if expected_type and actual_type and given.owner is not None:
            expected = _find_declared_type(callee, expected_type)
            received = _find_declared_type(given.owner, actual_type)
            if (
                expected is not None
                and received is not None
                and not _may_be_same_type(received, expected)
                and not (
                    normalize(dummy.dtype).startswith("class(")
                    and types.may_extend(received, expected)
                )
            ):
                return True
    return False


def takes_arguments(
    routine: str,
    matched: Mapping[str, Base],
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> bool:
    """
    Tell whether a routine of the sources takes the **Actual arguments**
    ``matched`` of a call at ``at``, by its **Dummy arguments**.

    It does where each has the type, kind and rank of its dummy argument,
    and each dummy argument that none is for is OPTIONAL.
    The routines of one generic interface must differ so that no call may
    take two: a call that a routine of the sources takes runs it, and no
    routine that a module that no source holds adds to the interface.
    Tells False where the sources do not show a type, kind or rank, and
    where such a module may bring the called name in a scope inside the one
    that declares it.
    """
    types = routines.dummy_types.get(routine)
    called = next(iter(list_names_in(at)), None)
    if types is None or called is None or not matched.keys() <= types.keys():
        return False

    origins = scopes.names.look_at(at).find_origins(called)
    if origins is not None and origins.hidden:
        return False

    for dummy, wanted in types.items():
        actual = matched.get(dummy)
        if actual is None:
            if not wanted.optional:
                return False
            continue

        if (
            wanted.argument is None
            or _read_argument_type(actual, at, scopes) != wanted.argument
        ):
            return False
    return True


def _read_rank(declared: Declaration) -> int | None:
    """Treat bounds containing ``..`` as unknown for calls and operations."""
    if declared.bounds is not None and ".." in declared.bounds:
        return None
    return declared.rank


def _read_dummy_type(dummy: str, names: Names) -> DummyType:
    """Read what a **Dummy argument** of a routine takes (see ``DummyType``)."""
    declared = names.own.get(dummy)
    if declared is None:
        return DummyType(None, optional=False)

    optional = _OPTIONAL.search(declared.attributes) is not None
    if _POINTER_OR_ALLOCATABLE.search(declared.attributes):
        return DummyType(None, optional)

    type_and_kind = _read_type_and_kind(
        declared.dtype, names.look_at_header().find_visible_module_variable
    )
    rank = _read_rank(declared)
    if type_and_kind is None or rank is None:
        return DummyType(None, optional)
    return DummyType(ArgumentType(type_and_kind, rank), optional)


def _read_argument_type(
    actual: Base, at: Base, scopes: Scopes
) -> ArgumentType | None:
    """
    Read the type, kind and rank of an **Actual argument** at ``at`` that
    names a whole variable (see ``ArgumentType``).

    Returns None for any other actual argument, and where the sources do
    not show the variable's declaration or its kind.
    """
    value = get_actual_value(actual)
    if kind_of(value) != "Name":
        return None

    name = str(value).lower()
    found = _find_declaration(name, at, scopes)
    if found is None:
        return None

    lookup = scopes.names.look_at(at)
    declaring = lookup.enter_declaration(found.origin)
    type_and_kind = _read_type_and_kind(
        found.declaration.dtype, declaring.find_visible_module_variable
    )
    rank = _read_rank(found.declaration)
    if type_and_kind is None or rank is None:
        return None
    return ArgumentType(type_and_kind, rank)


def _read_type_and_kind(
    type_spec: str, resolve: Callable[[str], Entity | None]
) -> str | None:
    """
    Read the intrinsic type and kind of a **Type spec**, a named kind by the
    module constant that ``resolve`` finds for it: ``real(kinds::rp)`` for
    ``real(rp)``, ``integer(8)`` for ``integer(kind=8)``.

    Returns None for another type, and for a kind that ``resolve`` does not
    find.
    """
    found = _TYPE_AND_KIND.fullmatch(normalize(type_spec))
    if found is None:
        return None

    base, kind = found[1], found[2]
    if kind is None or kind.isdigit():
        return base if kind is None else f"{base}({kind})"

    entity = resolve(kind)
    if entity is None or entity.module is None:
        return None
    return f"{base}({entity.module}::{entity.name})"


def _accepts_keywords(
    actuals: Sequence[Base],
    dummies: Sequence[str],
    target: Callee | None = None,
) -> bool:
    """Reject only a written keyword with no matching dummy argument."""
    pairs = pair_call_arguments(dummies, actuals, target)
    return all(
        pair.dummy is not None or get_keyword(actual) is None
        for actual, pair in zip(actuals, pairs, strict=True)
    )


def _read_bound_call(
    name: str,
    receiver: Base | None,
    actuals: Sequence[Base],
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> Call:
    """Keep bindings whose visible interfaces allow the written keywords."""
    found = _resolve_binding(name, receiver, at, scopes, routines)
    if any(get_keyword(arg) for arg in actuals):
        found = found._replace(
            routines=tuple(
                target
                for target in found.routines
                if target.unknown_interface
                or _accepts_keywords(
                    actuals, routines.dummy_names[target.routine], target
                )
            ),
            missing=tuple(
                body
                for body in found.missing
                if _accepts_keywords(actuals, body.list_written_dummies())
            ),
            outside=tuple(
                code
                for code in found.outside
                if (dummies := code.list_written_dummies()) is None
                or _accepts_keywords(actuals, dummies)
            ),
        )
        if any(target.unknown_interface for target in found.routines):
            found = found._replace(
                unresolved=found.unresolved
                or f"calls {name} through an unknown interface"
            )

    return Call(found, actuals, receiver, name)


def _resolve_binding(
    name: str,
    receiver: Base | None,
    at: Base,
    scopes: Scopes,
    routines: SourceRoutines,
) -> Callees:
    """
    Resolve a type-bound call of ``receiver`` at ``at`` to the bindings that
    its declared type allows, or else to every binding of its name in the
    sources.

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
    ):
        possible = declared.list_bindings(name)
        if possible:
            return join_callees(routines.bound[each] for each in possible)

    found = routines.bindings.get(name)
    if name in routines.pointer_components:
        found = join_callees(
            [
                found or Callees(),
                Callees(
                    unresolved=f"calls the procedure pointer component {name}"
                ),
            ]
        )

    if declared is not None:
        # A type of the sources without the binding has a component of the
        # name, or defers the binding to extensions that no source defines.
        return found or Callees()
    if found is None or routines.outside_types:
        return join_callees(
            [found or Callees(), Callees(outside=(OutsideCode(),))]
        )
    return found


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
        type_spec = None if declared is None else declared.dtype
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
    if start is None:
        return None

    declaring = scopes.names.modules.read_declaring(start.origin)
    type_spec = declaring.type_specs.get(start.origin.name)
    if type_spec is None:
        return None

    found = routines.types.read_object_type(type_spec, start.lookup)
    found = routines.types.follow_components(found, start.components)
    return None if found is None or found.type.extends_unknown() else found


def _resolve_name(
    name: str,
    lookup: VisibleNames,
    routines: SourceRoutines,
    *,
    call: Base | None = None,
    specific: bool = False,
) -> Callees:
    """
    Resolve a called name, looked up in ``lookup``, to the routines that it
    may run.

    A ``specific`` name is one that a generic interface lists, which a
    generic name may share.
    """
    found = lookup.find_meaning(name)
    if found is None:
        return _resolve_undeclared(name, routines, call)
    if isinstance(found, Declared):
        return _resolve_declared(found, lookup, routines, call, specific)

    origins = lookup.find_origins(name)
    if origins is None:
        return Callees(
            unresolved=f"calls {name}, whose meaning the sources do not show"
        )
    return join_callees(
        [
            *(
                _resolve_declared(each, lookup, routines, call, specific)
                for each in origins.declared
            ),
            *(
                _resolve_intrinsic(original, call, of_module=True)
                for original in origins.intrinsic
            ),
            # The OpenMP library calls back nothing, as if the description
            # named it.
            Callees(
                outside=(
                    OutsideCode(described=origins.outside == {OPENMP_MODULE}),
                )
            )
            if origins.outside
            else Callees(),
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
    specific: bool,
) -> Callees:
    """Resolve a called name that a scope names (see ``_resolve_name``)."""
    modules = lookup.modules
    name = found.name
    node = modules.resolver.find_declaring_node(found)
    scope = modules.read_declaring(found)
    if _declares_intrinsic(found, node):
        return _resolve_intrinsic(name, call)
    if not specific and modules.resolver.is_generic(found):
        return _resolve_generic(found, lookup.enter(node), routines, ())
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


def _with_interface(
    name: str, body: Base | None, resolved: Callees, routines: SourceRoutines
) -> Callees:
    """Preserve the visible keywords and any interface redirection."""
    if resolved.routines:
        names = list_dummy_names(body) if body is not None else None
        resolved = resolved._replace(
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


def _resolve_generic(
    found: Declared,
    lookup: VisibleNames,
    routines: SourceRoutines,
    seen: tuple[Declared, ...],
) -> Callees:
    """
    Resolve a generic name to each of its specific routines: those that the
    interfaces of the scope that names it list, and those of the generic
    interfaces of the same name that its USE statements bring.

    ``lookup`` looks names up in that scope.
    """
    resolver = lookup.modules.resolver
    node = lookup.innermost
    found_here = [
        _resolve_name(name, lookup, routines, specific=True)
        for block in list_specification_statements(node)
        if kind_of(block) == "Interface_Block"
        and get_generic_name(block) == found.name
        for name in list_specific_names(block)
    ]

    origins = resolver.find_brought_origins(
        resolver.find_scope_names(node).imports, found.name
    )
    if origins is None:
        return Callees(
            unresolved=f"calls the generic interface {found.name}, whose meaning"
            " the sources do not show"
        )
    for brought in origins.declared:
        if brought in seen:
            continue
        inner = lookup.enter_declaring(brought)
        found_here.append(
            _resolve_generic(brought, inner, routines, (*seen, found))
            if resolver.is_generic(brought)
            else _resolve_declared(brought, inner, routines, None, True)
        )
    if origins.outside:
        found_here.append(Callees(outside=(OutsideCode(),)))

    # A generic interface of a host's, or an intrinsic routine of the name,
    # stays a candidate (Fortran 2018, 15.5.5.2).
    outer = resolver.find_origins(lookup.list_scopes()[1:], found.name)
    for around in () if outer is None else outer.declared:
        if around not in seen and resolver.is_generic(around):
            inner = lookup.enter_declaring(around)
            found_here.append(
                _resolve_generic(around, inner, routines, (*seen, found))
            )
    if found.name in INTRINSIC_ROUTINES:
        found_here.append(_resolve_intrinsic(found.name, None))
    return join_callees(found_here)


def _declares_intrinsic(found: Declared, node: Base) -> bool:
    """Tell whether an INTRINSIC statement of a scope names a name."""
    return any(
        kind_of(statement) == "Intrinsic_Stmt"
        and found.name in list_declared_names(statement)
        for statement in list_specification_statements(node)
    )


def _read_qualified_name(found: Declared, lookup: VisibleNames) -> str | None:
    """
    Read the qualified name of the routine that a called name would be.

    The routine is one that the scope that names the name writes, or that
    scope itself, where the name is its own: ``config::step::inner`` for
    ``inner`` that ``config::step`` writes.
    Returns None for a name that a BLOCK construct names.
    """
    if is_block_local(found):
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


def list_changed_dummies(node: Base, modules: Modules) -> frozenset[str]:
    """
    List the **Dummy arguments** of a routine or an interface body through
    which a call may change its **Actual arguments**: all but those that are
    VALUE, or INTENT(IN) and no pointer.

    A dummy argument whose attributes a statement besides its type declaration
    gives, such as ``intent(in) :: x``, is among them.
    """
    dummies = list_dummy_names(node)
    own = read_declarations(node)
    attributed = modules.resolver.find_scope_names(node).attributed
    kept: set[str] = set()
    for dummy in dummies:
        declared = own.get(dummy)
        if declared is None or dummy in attributed:
            continue

        attributes = normalize(declared.attributes)
        intent = _INTENT.search(attributes)
        if _VALUE.search(attributes) or (
            intent is not None
            and intent[1] == "in"
            and not _POINTER.search(attributes)
        ):
            kept.add(dummy)
    return frozenset(dummies) - kept


def list_value_dummies(node: Base) -> frozenset[str]:
    """
    List the **Dummy arguments** of a routine or an interface body that
    their type declarations give VALUE: a call passes them a copy.
    """
    own = read_declarations(node)
    return frozenset(
        dummy
        for dummy in list_dummy_names(node)
        if dummy in own and _VALUE.search(normalize(own[dummy].attributes))
    )


def is_block_local(found: Declared) -> bool:
    """Tell whether a BLOCK construct declares a name that it names."""
    return found.module is None and kind_of(found.node) == "Block_Construct"
