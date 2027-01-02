"""
The type, kind and rank of values, as far as the sources show them.

``ValueTypes`` is the one inference: whether a call can take its **Actual
arguments**, whether an operation is an intrinsic one, and whether a subscript
is a scalar all follow from it.
What it cannot tell stays apart from what does not match. A type, a kind or a
rank that the sources do not show is None, and ``match_arguments_by_type``
answers None where it can neither prove that a routine takes the arguments nor
that it does not.
"""

from __future__ import annotations

import re
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from fparser.two.Fortran2003 import Intrinsic_Type_Spec
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.arguments import pair_arguments
from compiler.frontend.dummies import Passing, read_passing
from compiler.frontend.kinds import is_double_literal
from compiler.frontend.resolver import (
    Declared,
    find_implicit_types,
    list_specification_statements,
)
from compiler.frontend.syntax import (
    INTRINSIC_FUNCTIONS,
    find_header,
    find_part,
    find_result_type_spec,
    get_actual_value,
    get_keyword,
    get_keyword_argument,
    get_literal_kind,
    get_operator,
    get_reference_name,
    get_result_name,
    kind_of,
    list_actual_arguments,
    list_attributes,
    list_children,
    list_constructor_values,
    list_declared_names,
    list_operands,
    list_prefix_specs,
    parse_alone,
    read_generic_specs,
    read_index_scope,
    read_intrinsic_selector,
    require_part,
    unwrap_parentheses,
    walk_parent_pairs,
)
from compiler.frontend.uses import IEEE_MODULES, IEEE_NAMES
from compiler.ir.intrinsics import INTRINSICS, REAL_MATH
from compiler.ir.kinds import CHARACTER_KIND, DEFAULT_KIND, DOUBLE_KIND
from compiler.source_analysis.names import (
    ELEMENTAL,
    Component,
    Entity,
    VisibleNames,
    list_path_parts,
    list_subscripts,
    read_derived_type_name,
    read_path,
)
from compiler.source_analysis.routines import (
    Declaration,
    normalize,
    read_header,
)
from compiler.source_analysis.source_types import SourceTypes

if TYPE_CHECKING:
    from compiler.source_analysis.associations import Scopes

# The operations of intrinsic operators, which a generic interface may give
# a routine of its own.
INTRINSIC_OPERATIONS = frozenset(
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


class Category(Enum):
    """The intrinsic types, by the intrinsic operations that they take."""

    NUMERIC = "numeric"

    # Numeric, but with no ordering: ``<`` of two COMPLEX values is no
    # intrinsic operation.
    COMPLEX = "complex"

    LOGICAL = "logical"

    # Of the default kind: CHARACTER values of two kinds take no intrinsic
    # operation together.
    CHARACTER = "character"


_CATEGORIES = {
    "integer": Category.NUMERIC,
    "real": Category.NUMERIC,
    "complex": Category.COMPLEX,
    "logical": Category.LOGICAL,
    "character": Category.CHARACTER,
}

_LITERAL_TYPES = {
    "Int_Literal_Constant": "integer",
    "Real_Literal_Constant": "real",
    "Complex_Literal_Constant": "complex",
    "Logical_Literal_Constant": "logical",
    "Char_Literal_Constant": "character",
}

# The intrinsic functions whose result for arrays is the function of each
# element.
_ELEMENTAL_INTRINSICS = ELEMENTAL | {
    "len_trim",
    "ichar",
    "iachar",
    "index",
    "scan",
    "verify",
}

# The intrinsic functions that give the scalar bound of one dimension where
# they are given it: ``lbound(a, 1)`` and ``lbound(a, dim=1)``, but not
# ``lbound(a)``.
_BOUND_INTRINSICS = frozenset({"lbound", "ubound"})

# Reductions whose result is a scalar where only their mask is given, no DIM:
# ``any(a > 0)``.
_REDUCED_RESULTS = {
    "all": Category.LOGICAL,
    "any": Category.LOGICAL,
    "count": Category.NUMERIC,
    "parity": Category.LOGICAL,
}

# Reductions of numbers, whose result has the type of the array.
_NUMBER_REDUCTIONS = frozenset(
    {
        "iall",
        "iany",
        "iparity",
        "maxval",
        "minval",
        "norm2",
        "product",
        "sum",
    }
)

# Reductions with a scalar result in the absence of DIM.
REDUCTIONS = _NUMBER_REDUCTIONS | frozenset(_REDUCED_RESULTS)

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
    _ELEMENTAL_INTRINSICS | _INTEGER_ELEMENTALS | _LOGICAL_ELEMENTALS
)

# The elemental functions of numbers whose result has the one type and kind
# that all their arguments have: ``max(k, 1)``.
_SAME_TYPE_ELEMENTALS = (
    frozenset({"max", "min", "mod", "modulo", "sign", "dim", "atan2"})
    | REAL_MATH
)

# Elemental functions with an INTEGER result and an optional KIND argument.
_ROUNDINGS = frozenset({"int", "nint", "floor", "ceiling"})

# Scalar integer functions that can supply DIM irrespective of input rank.
_INTEGER_INQUIRIES = frozenset(
    {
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

# Scalar functions of the type and kind of their argument.
_MODEL_INQUIRIES = frozenset({"bit_size", "epsilon", "huge", "tiny"})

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
    "allocated": Category.LOGICAL,
    "associated": Category.LOGICAL,
    "extends_type_of": Category.LOGICAL,
    "is_contiguous": Category.LOGICAL,
    "kind": Category.NUMERIC,
    "len": Category.NUMERIC,
    "present": Category.LOGICAL,
    "rank": Category.NUMERIC,
    "same_type_as": Category.LOGICAL,
    "size": Category.NUMERIC,
    "storage_size": Category.NUMERIC,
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


class IntrinsicType(NamedTuple):
    """
    An intrinsic type and kind: ``IntrinsicType("real", 8)`` for
    ``double precision`` and for ``real(rp)`` where ``rp`` is 8.
    """

    base: str

    # The named constant that gives the kind where the sources show it, but not
    # its value.
    # None where they show neither.
    kind: int | Entity | None

    @property
    def category(self) -> Category | None:
        """None for a CHARACTER of another kind than the default."""
        if self.base == "character" and self.kind != CHARACTER_KIND:
            return None
        return _CATEGORIES[self.base]


class DerivedUse(NamedTuple):
    """The derived type that a declaration gives a value."""

    name: str

    # None where the sources do not show it.
    definition: Base | None

    # Whether the object may be of an extension: CLASS, not TYPE.
    polymorphic: bool

    # Whether an intrinsic module defines it, such as ``type(c_ptr)``.
    of_standard: bool = False


class ValueType(NamedTuple):
    """
    What the sources show of the type, kind and rank of a value.

    Without an intrinsic and a derived type, the type is not known.
    """

    # None where it is not known.
    rank: int | None = None

    intrinsic: IntrinsicType | None = None
    derived: DerivedUse | None = None

    @property
    def category(self) -> Category | None:
        """The category of an intrinsic type, else None."""
        return None if self.intrinsic is None else self.intrinsic.category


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


@lru_cache(maxsize=256)
def _parse_type_selector(dtype: str) -> tuple[str, int | str] | None:
    """Cache only the written type, since kind names depend on scope."""
    try:
        base, selector = read_intrinsic_selector(
            parse_alone(Intrinsic_Type_Spec, dtype)
        )
    except NoMatchError:
        return None
    return base, selector if isinstance(selector, int) else str(selector)


def _read_kind(
    selector: str, lookup: VisibleNames | None
) -> int | Entity | None:
    """Evaluate a kind where it is written, or find the constant it names."""
    if selector.isdigit():
        return int(selector)
    if lookup is None:
        return None

    value = lookup.find_constant_value(selector)
    if value is not None or not selector.isidentifier():
        return value
    found = lookup.find_visible_module_variable(selector.lower())
    return found if isinstance(found, Entity) else None


def read_type_spec(
    dtype: str, rank: int | None, lookup: VisibleNames | None
) -> ValueType:
    """Read a **Type spec** as the scope of ``lookup`` means it."""
    written = _parse_type_selector(dtype)
    if written is not None:
        base, kind = written
        if isinstance(kind, str):
            kind = _read_kind(kind, lookup)
        return ValueType(rank, IntrinsicType(base, kind))

    name = read_derived_type_name(dtype)
    if name is None or lookup is None:
        return ValueType(rank)
    definition = _find_definition(name, lookup)
    origins = (
        lookup.find_origins(name, type_name=True)
        if definition is None
        else None
    )
    return ValueType(
        rank,
        derived=DerivedUse(
            name,
            definition,
            normalize(dtype).startswith("class("),
            of_standard=origins is not None and origins.is_intrinsic(),
        ),
    )


def _find_definition(name: str, lookup: VisibleNames) -> Base | None:
    """Find the definition that a type name means to a scope."""
    origin = lookup.modules.resolver.find_meaning(
        lookup.list_scopes(), name, type_name=True
    )
    if not isinstance(origin, Declared):
        return None
    derived = lookup.modules.read_declaring(origin).types.get(origin.name)
    return None if derived is None else derived.definition


def _read_rank(declared: Declaration) -> int | None:
    """Treat bounds containing ``..`` as unknown for calls and operations."""
    if declared.bounds is not None and ".." in declared.bounds:
        return None
    return declared.rank


class _Reference(NamedTuple):
    """The declared type and the rank of a variable or a part of one."""

    dtype: str
    rank: int | None

    # Looks names up where ``dtype`` is written.
    owner: VisibleNames


def _find_declared(name: str, owner: VisibleNames) -> _Reference | None:
    """
    Find the type and the rank that the innermost scope of ``owner`` gives a
    variable, also those of a function's result in its **Header**.
    """
    body = owner.innermost
    scope = owner.modules.read_scope(body)
    declared = scope.find_type_and_shape(name)
    if declared is not None:
        return _Reference(declared.dtype, _read_rank(declared), owner)

    header = find_header(body)
    if (
        header is None
        or name in scope.declarations
        or kind_of(header) != "Function_Stmt"
        or name != get_result_name(header)
    ):
        return None
    spec = find_result_type_spec(header)
    return (
        None
        if spec is None
        else _Reference(
            str(spec), None if name in scope.separate_bounds else 0, owner
        )
    )


def find_dim_argument(
    arguments: Sequence[Base], position: int = 1
) -> Base | None:
    """Find DIM by keyword or position, where a MASK may also fit."""
    for place, argument in enumerate(arguments):
        keyword = get_keyword_argument(argument)
        if keyword is not None:
            if keyword.name == "dim":
                return argument
        elif place == position:
            return argument
    return None


def is_implied_do_index(reference: Base) -> bool:
    """An implied DO gives its index to the values inside its loop."""
    name = str(reference).lower()
    for child, parent in walk_parent_pairs(reference):
        kind = kind_of(parent)
        if kind.endswith("_Stmt"):
            break
        if kind == "Ac_Implied_Do":
            scope = read_index_scope(parent)
            if child is scope.body[0] and name == str(scope.indices[0]).lower():
                return True
    return False


def declares_intrinsic(found: Declared, node: Base) -> bool:
    """Tell whether an INTRINSIC statement of a scope names a name."""
    return any(
        kind_of(statement) == "Intrinsic_Stmt"
        and found.name in list_declared_names(statement)
        for statement in list_specification_statements(node)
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
        return found.name == name and declares_intrinsic(found, node)

    origins = lookup.find_origins(name)
    return origins is not None and origins.is_empty()


def means_ieee_function(name: str, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether a function reference ``name`` at ``at`` can only be one to a
    function of an intrinsic IEEE module, which are all PURE.

    ``ieee_is_nan`` is after ``use, intrinsic :: ieee_arithmetic``. A scope may
    use a module that no source holds beside it: if that brought the name too,
    no reference to it would be legal.
    """
    if scopes.is_associate_name(name, at):
        return False

    lookup = scopes.names.look_at(at)
    for node in lookup.list_scopes():
        origins = lookup.modules.resolver.find_origins((node,), name)
        if origins is not None and origins.is_empty() and not origins.cyclic:
            continue

        # The innermost scope that may name it decides.
        return (
            origins is not None
            and bool(origins.intrinsic_names)
            and not (origins.declared or origins.cyclic)
            and not any(item.listed for item in origins.outside_names)
            and all(
                item.module in IEEE_MODULES and item.original_name in IEEE_NAMES
                for item in origins.intrinsic_names
            )
        )
    return False


def may_be_redefined(
    operation: Base, scopes: Scopes, at: Base | None = None
) -> bool:
    """
    Tell whether an interface that ``operation`` sees may redefine its
    intrinsic operator. A module that no source holds may bring one.

    ``at`` stands for the operation where it is no part of the routine's tree.
    """
    visible = scopes.names.modules.read_redefinitions_at(
        scopes.routine, operation if at is None else at
    )
    specs = read_generic_specs(f"operator({get_operator(operation)})")
    return visible.outside or bool(specs & visible.specs)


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


def _list_type_sources(name: str, actuals: Sequence[Base]) -> list[Base]:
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
    return [
        value
        for value, key in pair_arguments(keywords, actuals).actuals
        if key in sources
    ]


def _find_argument(
    actuals: Sequence[Base], dummies: Sequence[str], wanted: str
) -> Base | None:
    """Find one argument of an intrinsic function, by position or keyword."""
    return next(
        (
            value
            for value, key in pair_arguments(dummies, actuals).actuals
            if key == wanted
        ),
        None,
    )


def _list_dummies(name: str) -> tuple[str, ...]:
    """List the keywords of an elemental intrinsic function, if known."""
    if name == "logical":
        return ("l", "kind")
    return INTRINSICS[name].keywords if name in INTRINSICS else ()


def _list_elements(name: str, actuals: Sequence[Base]) -> list[Base]:
    """
    List the arguments of an elemental intrinsic function but for KIND, which
    only selects the kind of the result.
    """
    kind = _find_argument(actuals, _list_dummies(name), "kind")
    return [
        value
        for item in actuals
        if (value := get_actual_value(item)) is not kind
        and (get_keyword(item) or "").lower() != "kind"
    ]


def _combine_ranks(ranks: Iterable[OperandRank]) -> OperandRank:
    """All nonscalar operands of an elemental operation conform."""
    minimum = 0
    exact = True
    for rank in ranks:
        if rank.exact and rank.minimum:
            return rank
        if not rank.exact:
            exact = False
            minimum = max(minimum, rank.minimum)
    return OperandRank(minimum, exact)


def _read_arithmetic_type(operands: Sequence[IntrinsicType]) -> IntrinsicType:
    """Promote real and complex operands independently of integer kinds."""
    floating = [item for item in operands if item.base in {"real", "complex"}]
    base = operands[0].base
    if floating:
        base = (
            "complex"
            if any(item.base == "complex" for item in floating)
            else "real"
        )

    kinds = {item.kind for item in floating or operands}
    if len(kinds) == 1:
        return IntrinsicType(base, kinds.pop())
    known = [kind for kind in kinds if isinstance(kind, int)]
    return IntrinsicType(base, max(known) if len(known) == len(kinds) else None)


def _read_result_category(
    operator: str, categories: set[Category]
) -> Category | None:
    """
    Read the category of the result of the intrinsic ``operator`` on
    operands of ``categories``: LOGICAL for ``<`` of numeric operands.

    Returns None where the operator is no intrinsic one of them.
    """
    numeric = {Category.NUMERIC, Category.COMPLEX}
    if operator in _ARITHMETIC and categories <= numeric:
        return (
            Category.COMPLEX
            if Category.COMPLEX in categories
            else Category.NUMERIC
        )
    if operator == "//" and categories == {Category.CHARACTER}:
        return Category.CHARACTER
    if operator in _EQUALITY and (
        categories <= numeric or categories == {Category.CHARACTER}
    ):
        return Category.LOGICAL
    if operator in _ORDERING and categories in (
        {Category.NUMERIC},
        {Category.CHARACTER},
    ):
        return Category.LOGICAL
    if operator in _LOGICAL_OPERATORS and categories == {Category.LOGICAL}:
        return Category.LOGICAL
    return None


def _skip_calls(value: Base) -> None:
    """Without resolved calls, the results of functions are not known."""
    return None


class _Known(NamedTuple):
    """The type of a value, with the nodes whose identities stand for it."""

    nodes: tuple[Base, Base]
    found: ValueType | None


@dataclass(frozen=True)
class ValueTypes:
    """
    Infers the type, kind and rank of values in a routine.

    The names of a value mean what the scopes around ``at`` make them, those
    around the value itself where ``at`` is not given.
    The routine must not change while it is in use.
    """

    scopes: Scopes

    # Finds the type of a call's result, None where the value is no call or the
    # call may run more than one routine.
    find_result: Callable[[Base], ValueType | None] = _skip_calls

    # An operand may be asked about once for each routine that an operation
    # around it may run, which would double the work at each level.
    _known: dict[tuple[int, int], _Known] = field(
        default_factory=dict[tuple[int, int], _Known]
    )

    def read_type(self, value: Base, at: Base | None = None) -> ValueType:
        """
        Read what the sources show of a value: ``real`` of kind 8 and rank 1
        for ``2 * a(:, 1)`` of a double precision array ``a``.
        """
        value = unwrap_parentheses(value)
        at = value if at is None else at
        return self._find_type(value, at) or ValueType(
            self._infer_untyped_rank(value, at).read_exact()
        )

    def read_operand_type(
        self, operand: Base, at: Base | None = None
    ) -> ValueType | None:
        """
        Read the type of an operand of an intrinsic operation.

        Returns None for a derived type, a CHARACTER of another kind than the
        default, and where the sources do not show the type or the rank.
        """
        found = self.read_type(operand, at)
        return None if found.category is None or found.rank is None else found

    def is_intrinsic_operation(
        self, operation: Base, at: Base | None = None
    ) -> bool:
        """
        Tell whether the standard surely gives an operation of an intrinsic
        operator its meaning, by the types and ranks of its operands.
        """
        found = self._find_operation_type(
            operation, operation if at is None else at
        )
        return found is not None and found.rank is not None

    def find_category(
        self, value: Base, at: Base | None = None
    ) -> Category | None:
        """Find the intrinsic type of a value. None where it is not known."""
        value = unwrap_parentheses(value)
        at = value if at is None else at
        known = self._find_type(value, at)
        if known is not None and (known.intrinsic or known.derived):
            return known.category
        if self._has_intrinsic_operator(value):
            operator = get_operator(value).lower()
            if operator in _ARITHMETIC:
                return Category.NUMERIC
            if operator in _LOGICAL_OPERATORS | _EQUALITY | _ORDERING:
                return Category.LOGICAL
        if kind_of(value) == "Intrinsic_Function_Reference":
            name = get_reference_name(value)
            if means_intrinsic(name, at, self.scopes):
                return self._find_intrinsic_category(
                    name, list_actual_arguments(value), at
                )
        return None

    def _find_intrinsic_category(
        self, name: str, actuals: Sequence[Base], at: Base
    ) -> Category | None:
        """Distinguish INTEGER and LOGICAL intrinsic results for DIM or MASK."""
        if name in _REDUCED_RESULTS:
            return _REDUCED_RESULTS[name]
        if name in _LOGICAL_ELEMENTALS:
            return Category.LOGICAL
        if name in {"merge", "transfer", "dot_product"}:
            for value in _list_type_sources(name, actuals):
                category = self.find_category(value, at)
                if category is not None:
                    return category
            return None
        if (
            name in REDUCTIONS
            or name in _LOCATIONS
            or name in _OPERAND_ELEMENTALS
            or name in _INTEGER_INQUIRIES
            or name in _MODEL_INQUIRIES
            or name in INTRINSICS
        ):
            return Category.NUMERIC
        return None

    def _has_intrinsic_operator(self, expression: Base) -> bool:
        """Rule out a defined operation."""
        return kind_of(
            expression
        ) in INTRINSIC_OPERATIONS and not may_be_redefined(
            expression, self.scopes
        )

    def _find_type(self, value: Base, at: Base) -> ValueType | None:
        """
        Find the type of a value, None where the sources do not show it.

        Its rank may still be unknown.
        """
        key = id(value), id(at)
        if key not in self._known:
            found = self._infer_type(value, at)
            self._known[key] = _Known((value, at), found)
        return self._known[key].found

    def _infer_type(self, value: Base, at: Base) -> ValueType | None:
        """Infer the type that ``_find_type`` finds."""
        kind = kind_of(value)
        if kind in {"Array_Constructor", "Ac_Implied_Do"}:
            return self._find_constructor_type(value, at)
        if kind in INTRINSIC_OPERATIONS:
            return self._find_operation_type(value, at) or self.find_result(
                value
            )
        if kind in {"Intrinsic_Function_Reference", "Part_Ref"}:
            name = get_reference_name(value)
            if (
                kind == "Intrinsic_Function_Reference"
                or name in _SCALAR_RESULTS
            ) and means_intrinsic(name, at, self.scopes):
                return self._find_intrinsic_type(value, name, at)
        if kind.removeprefix("Signed_") in _LITERAL_TYPES:
            return self._read_literal_type(value, at)
        if kind == "Name" and is_implied_do_index(value):
            return self._read_index_type(value, at)

        reference = self._find_reference(value, at)
        if reference is not None:
            return read_type_spec(
                reference.dtype, reference.rank, reference.owner
            )
        if kind == "Name":
            alias = self.scopes.find_associate_name(str(value).lower(), at)
            if alias is not None:
                found = self.read_type(alias.selector, alias.construct)
                if alias.is_guarded:
                    return ValueType(found.rank)
                if (
                    found.category is Category.LOGICAL
                    and kind_of(unwrap_parentheses(alias.selector))
                    in INTRINSIC_OPERATIONS
                ):
                    # GNU Fortran gives the name the default kind.
                    unsure = IntrinsicType("logical", None)
                    return found._replace(intrinsic=unsure)
                return found
            return self._find_implicit_type(value, at)
        return self.find_result(value) or self.find_constructed_type(value, at)

    def _find_constructor_type(self, value: Base, at: Base) -> ValueType | None:
        """Without a **Type spec** all elements have the same type and kind."""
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
                return read_type_spec(
                    str(spec), 1, self.scopes.names.look_at(at)
                )
            element = self.read_type(item, at)
            if element.intrinsic or element.derived:
                return element._replace(rank=1)
        return None

    def find_constructed_type(self, value: Base, at: Base) -> ValueType | None:
        """
        Find the type of a structure constructor: ``type(box)`` for
        ``box(1, 2)``, where no generic interface shares the name.
        """
        if kind_of(value) not in {"Part_Ref", "Structure_Constructor"}:
            return None

        name = get_reference_name(value)
        lookup = self.scopes.names.look_at(at)
        found = lookup.find_meaning(name)
        if (
            self.scopes.is_associate_name(name, at)
            or not isinstance(found, Declared)
            or lookup.modules.resolver.is_generic(found)
        ):
            return None
        return self._read_constructed_type(name, lookup)

    def _read_constructed_type(
        self, name: str, lookup: VisibleNames
    ) -> ValueType | None:
        """Read the type of an object that a type of this name constructs."""
        definition = _find_definition(name, lookup)
        return (
            None
            if definition is None
            else ValueType(
                0, derived=DerivedUse(name, definition, polymorphic=False)
            )
        )

    def find_type_without_routine(self, value: Base) -> ValueType | None:
        """
        Find the type of a reference by a generic name that runs none of its
        routines: of a structure constructor, or of an intrinsic function.

        None where the sources do not show it, and for an operation.
        """
        kind = kind_of(value)
        if kind == "Intrinsic_Function_Reference":
            name = get_reference_name(value)
            return self._find_intrinsic_type(value, name, value)
        if kind not in {"Part_Ref", "Structure_Constructor"}:
            return None
        name = get_reference_name(value)
        return self._read_constructed_type(
            name, self.scopes.names.look_at(value)
        )

    def _find_operation_type(self, value: Base, at: Base) -> ValueType | None:
        """
        Find the type of the result of an operation that the standard gives its
        meaning by the types and ranks of its operands.

        Returns None where it does not, or where those are not known: the
        operation may then be a defined one.
        Operands of two ranks have no intrinsic meaning unless one is a scalar.
        """
        operands: list[IntrinsicType] = []
        ranks: list[int | None] = []
        categories: set[Category] = set()
        for part in list_operands(value):
            # Asking for the rank alone too would double the work at each level.
            operand = self._find_type(unwrap_parentheses(part), at)
            if (
                operand is None
                or operand.intrinsic is None
                or operand.category is None
            ):
                return None
            operands.append(operand.intrinsic)
            ranks.append(operand.rank)
            categories.add(operand.category)

        operator = get_operator(value).lower()
        category = _read_result_category(operator, categories)
        shapes = set(ranks) - {0}
        if category is None or len(shapes) > 1:
            return None

        # A unary operator or a scalar partner preserves an unknown rank.
        # Two arrays might need a defined operator when ranks differ.
        rank = shapes.pop() if shapes else 0
        if ranks.count(None) > 1:
            return None
        if operator in _ARITHMETIC:
            return ValueType(rank, _read_arithmetic_type(operands))
        if operator == "//":
            return ValueType(rank, operands[0])
        return ValueType(
            rank,
            IntrinsicType(
                "logical",
                _read_arithmetic_type(operands).kind
                if operator in _LOGICAL_OPERATORS
                else DEFAULT_KIND,
            ),
        )

    def _read_literal_type(self, value: Base, at: Base) -> ValueType:
        """Read the type of a literal constant such as ``1.0_rp``."""
        base = _LITERAL_TYPES[kind_of(value).removeprefix("Signed_")]
        selector = get_literal_kind(value)
        kind: int | Entity | None = DEFAULT_KIND
        if selector is not None:
            kind = _read_kind(selector, self.scopes.names.look_at(at))
        elif base == "real" and is_double_literal(str(value)):
            kind = DOUBLE_KIND
        elif base == "character":
            kind = CHARACTER_KIND
        elif base == "complex":
            # Only the real parts select the kind, defaulting when both
            # parts are integers.
            parts = [
                self.read_type(part, at).intrinsic
                for part in list_children(value)
            ]
            known = [part for part in parts if part is not None]
            reals = [part for part in known if part.base == "real"]
            if len(known) != len(parts):
                kind = None
            elif reals:
                kind = _read_arithmetic_type(reals).kind
        return ValueType(0, IntrinsicType(base, kind))

    def _read_index_type(self, value: Base, at: Base) -> ValueType:
        """
        Read the type of the index of an implied DO.

        The index has the kind of a variable of its name, but not its shape.
        """
        named = self._find_reference(value, at)
        found = (
            self._find_implicit_type(value, at)
            if named is None
            else read_type_spec(named.dtype, 0, named.owner)
        )
        if found is None or found.intrinsic is None:
            return ValueType(0, IntrinsicType("integer", None))
        return found._replace(rank=0)

    def _find_implicit_type(self, value: Base, at: Base) -> ValueType | None:
        """
        Find the type of an implicitly typed scalar, which no scope declares.

        A kind counts where the IMPLICIT statement stands.
        """
        lookup = self.scopes.names.look_at(at)
        name = str(value).lower()
        if lookup.find_meaning(name) is not None:
            return None

        implicit = find_implicit_types(lookup.innermost).get(name[0])
        if implicit is None:
            return None
        return read_type_spec(
            implicit.dtype,
            0,
            lookup.enter(implicit.scope) if implicit.scope else None,
        )

    def find_product_type(
        self, factors: Sequence[Base]
    ) -> IntrinsicType | None:
        """
        Find the type of the product of values, or of the one value.

        Returns None where the sources do not show the type of each.
        """
        types = [self.read_type(factor).intrinsic for factor in factors]
        known = [found for found in types if found is not None]
        if not known or len(known) != len(types):
            return None
        return _read_arithmetic_type(known)

    def _find_reference(self, value: Base, at: Base) -> _Reference | None:
        """
        Find the declared type and the rank of a variable, its element, its
        section, or its component, following associate names.
        """
        path = read_path(value)
        if path is None or kind_of(value) not in {
            "Name",
            "Part_Ref",
            "Data_Ref",
        }:
            return None

        base = self._find_variable(path[0], at)
        if base is None:
            return None

        dtype, rank, owner = base
        for place, part in enumerate(list_path_parts(value)):
            axes = rank if place == 0 else 0
            if place:
                component = owner.select_component(dtype, path[place])
                if not isinstance(component, Component):
                    return None
                dtype, owner = component.declaration.dtype, component.owner
                axes = _read_rank(component.declaration)
            if kind_of(part) == "Part_Ref":
                if not axes:
                    return None
                axes = self._read_selected_rank(part, axes, at)

            # A subscript can select a scalar or a vector of the same type.
            if place == 0:
                rank = axes
            else:
                rank = None if rank is None or axes is None else rank + axes
        return _Reference(dtype, rank, owner)

    def _find_variable(self, name: str, at: Base) -> _Reference | None:
        """Find a whole variable, or what an associate name selects."""
        alias = self.scopes.find_associate_name(name, at)
        if alias is not None:
            return (
                None
                if alias.is_guarded
                else self._find_reference(
                    unwrap_parentheses(alias.selector), alias.construct
                )
            )

        origin = self.scopes.find_declaration(name, at)
        if not isinstance(origin, Declared):
            return None
        owner = self.scopes.names.look_at(at).enter_declaration(origin)
        return _find_declared(origin.name, owner)

    def _read_selected_rank(
        self, reference: Base, rank: int, at: Base
    ) -> int | None:
        """
        Read the rank of what subscripts select of an array of ``rank``: 0 for
        ``a(i, j)``, 1 for ``a(1:n, j)`` and for ``a(v, j)`` with an array
        ``v``.

        Returns None where the rank is not known, as for a function reference.
        """
        parts = list_subscripts(reference)
        if len(parts) != rank:
            return None
        return _infer_subscript_rank(
            parts, lambda part: self.infer_rank(part, at)
        ).read_exact()

    def _find_intrinsic_type(
        self, value: Base, name: str, at: Base
    ) -> ValueType | None:
        """Find the type and rank of an intrinsic function's result."""
        actuals = list_actual_arguments(value)
        result = self._find_intrinsic_result(name, actuals, at)
        return (
            None
            if result is None
            else result._replace(
                rank=self._infer_intrinsic_rank(name, actuals, at).read_exact()
            )
        )

    def _find_intrinsic_result(
        self, name: str, actuals: Sequence[Base], at: Base
    ) -> ValueType | None:
        """Find the type of an intrinsic function's result, not its rank."""

        def read_kind(dummies: Sequence[str]) -> int | Entity | None:
            """Read the optional KIND argument."""
            arguments = pair_arguments(dummies, actuals).find_matched()
            if arguments is None:
                return None
            if "kind" not in arguments:
                return DEFAULT_KIND
            return _read_kind(
                str(arguments["kind"]), self.scopes.names.look_at(at)
            )

        def make(base: str, kind: int | Entity | None) -> ValueType:
            return ValueType(None, IntrinsicType(base, kind))

        category = _SCALAR_RESULTS.get(name) or _REDUCED_RESULTS.get(name)
        if name in _REDUCED_RESULTS and category is Category.LOGICAL:
            mask = _find_argument(actuals, ("mask",), "mask")
            given = None if mask is None else self.read_type(mask, at).intrinsic
            return make("logical", None if given is None else given.kind)
        if category is not None:
            return make(
                "logical" if category is Category.LOGICAL else "integer",
                read_kind(_INQUIRY_ARGUMENTS[name])
                if name in _INQUIRY_ARGUMENTS
                else DEFAULT_KIND,
            )

        if name in _TRANSFORM_SOURCES or name in {"merge", "transfer"}:
            for item in _list_type_sources(name, actuals):
                found = self.read_type(item, at)
                if found.intrinsic is not None:
                    return found
            return None

        if name in _LOGICAL_ELEMENTALS - {"logical"}:
            return make("logical", DEFAULT_KIND)
        if name in _BOUND_INTRINSICS:
            return make("integer", read_kind(INTRINSICS[name].keywords))
        if name in _INTEGER_INQUIRIES:
            return make("integer", DEFAULT_KIND)

        dummies = _list_dummies(name)
        kind = _find_argument(actuals, dummies, "kind")
        given = [
            self.read_type(value, at).intrinsic
            for value in _list_elements(name, actuals)
        ]
        known = [item for item in given if item is not None]
        if not known or len(known) != len(given):
            if name in _ROUNDINGS:
                return make("integer", read_kind(dummies))
            if name in {"real", "logical"} and kind is not None:
                return make(name, read_kind(dummies))
            return None

        if name in {"matmul", "dot_product"}:
            # Products combine two numeric or two logical operands.
            if len(known) != 2:
                return None
            product = _read_arithmetic_type(known)

            # GNU Fortran returns default LOGICAL for a logical MATMUL.
            # DOT_PRODUCT takes the kind of the logical operation instead.
            if name == "matmul" and product.base == "logical":
                product = IntrinsicType("logical", DEFAULT_KIND)
            return ValueType(None, product)

        first = known[0]
        if name in _SAME_TYPE_ELEMENTALS:
            return ValueType(None, first) if len(set(known)) == 1 else None
        if name in _NUMBER_REDUCTIONS | _MODEL_INQUIRIES:
            return ValueType(None, first)
        if name == "abs":
            return make(
                "real" if first.base == "complex" else first.base, first.kind
            )
        if name == "dble":
            return make("real", DOUBLE_KIND)
        if name in _ROUNDINGS:
            return make("integer", read_kind(dummies))
        if name in {"real", "logical"}:
            # REAL of a complex value preserves the kind of its real part.
            preserves = (
                name == "real" and first.base == "complex" and kind is None
            )
            return make(name, first.kind if preserves else read_kind(dummies))
        return None

    def _infer_reduction_rank(
        self, name: str, actuals: Sequence[Base], at: Base
    ) -> OperandRank:
        """DIM removes one axis. A positional MASK can occupy its place."""
        position = 2 if name == "findloc" else 1
        without_dim = OperandRank(int(name in _LOCATIONS))
        candidate = find_dim_argument(actuals, position)
        if candidate is None:
            return without_dim

        source_dummy = "mask" if name in _REDUCED_RESULTS else "array"
        source = _find_argument(actuals, (source_dummy,), source_dummy)
        rank = (
            self.infer_rank(source, at) if source is not None else _UNKNOWN_RANK
        )
        with_dim = OperandRank(max(0, rank.minimum - 1), rank.exact)
        if (
            get_keyword(candidate) is not None
            or source_dummy == "mask"
            or name == "norm2"
        ):
            return with_dim

        # Only an integer scalar can supply DIM.
        category = self.find_category(candidate, at)
        if category == Category.LOGICAL:
            return without_dim
        if category == Category.NUMERIC:
            return with_dim
        if self.infer_rank(candidate, at).minimum:
            return without_dim
        if without_dim == with_dim:
            return without_dim
        return OperandRank(
            min(without_dim.minimum, with_dim.minimum), exact=False
        )

    def _infer_reshape_rank(self, value: Base, at: Base) -> OperandRank:
        """The size of the SHAPE vector gives the rank of the result."""
        shape = unwrap_parentheses(value)
        if kind_of(shape) == "Array_Constructor":
            axes = list_constructor_values(shape, ignore_conversion=True)

            # Each scalar contributes an extent.
            # An array may be empty.
            count = sum(self.infer_rank(axis, at).is_scalar() for axis in axes)
            return OperandRank(max(1, count), exact=count == len(axes))

        if (
            kind_of(shape) == "Intrinsic_Function_Reference"
            and get_reference_name(shape) == "shape"
            and means_intrinsic("shape", at, self.scopes)
        ):
            source = _find_argument(
                list_actual_arguments(shape), ("source", "kind"), "source"
            )
            if source is not None:
                return self.infer_rank(source, at)
        return OperandRank(1, exact=False)

    def _infer_selection_rank(self, value: Base, at: Base) -> OperandRank:
        """A nonscalar selection determines the rank of the whole path."""
        path = read_path(value)
        if path is not None:
            for place, part in enumerate(list_path_parts(value), start=1):
                if kind_of(part) != "Part_Ref" or not self.scopes.is_array(
                    path[:place], at
                ):
                    continue
                rank = _infer_subscript_rank(
                    list_subscripts(part),
                    lambda item: self.infer_rank(item, at),
                )
                if rank.minimum:
                    return rank
        return _UNKNOWN_RANK

    def infer_rank(self, value: Base, at: Base | None = None) -> OperandRank:
        """Infer the rank, or a lower bound when some axes are unknown."""
        value = unwrap_parentheses(value)
        at = value if at is None else at
        if kind_of(value) != "Intrinsic_Function_Reference":
            typed = self._find_type(value, at)
            if typed is not None and typed.rank is not None:
                return OperandRank(typed.rank)
        return self._infer_untyped_rank(value, at)

    def _infer_untyped_rank(self, value: Base, at: Base) -> OperandRank:
        """Infer the rank of a value whose type does not give it."""
        kind = kind_of(value)
        if kind == "Array_Constructor":
            return OperandRank(1)
        if self._has_intrinsic_operator(value):
            return _combine_ranks(
                self.infer_rank(item, at) for item in list_operands(value)
            )
        if kind == "Intrinsic_Function_Reference":
            name = get_reference_name(value)
            if means_intrinsic(name, at, self.scopes):
                return self._infer_intrinsic_rank(
                    name, list_actual_arguments(value), at
                )

            # A scope can give the name to an array or a routine.
            typed = self._find_type(value, at)
            if typed is not None and typed.rank is not None:
                return OperandRank(typed.rank)
        return self._infer_selection_rank(value, at)

    def _infer_intrinsic_rank(
        self, name: str, actuals: Sequence[Base], at: Base
    ) -> OperandRank:
        """Infer the rank of an intrinsic function's result."""
        if (
            name in _SCALAR_RESULTS
            or name in _INTEGER_INQUIRIES
            or name in _MODEL_INQUIRIES
            or name == "dot_product"
        ):
            return OperandRank(0)
        if name in _BOUND_INTRINSICS:
            return OperandRank(int(find_dim_argument(actuals) is None))
        if name in _LOCATIONS or name in REDUCTIONS:
            return self._infer_reduction_rank(name, actuals, at)
        if name in {"shape", "pack"}:
            return OperandRank(1)
        if name == "transpose":
            return OperandRank(2)
        if name == "matmul":
            ranks = [
                self.infer_rank(get_actual_value(arg), at) for arg in actuals
            ]
            if any(rank.exact and rank.minimum == 1 for rank in ranks):
                return OperandRank(1)
            if all(rank.minimum == 2 for rank in ranks):
                return OperandRank(2)
            return OperandRank(1, exact=False)
        if name == "reshape":
            shape = _find_argument(actuals, ("source", "shape"), "shape")
            if shape is not None:
                return self._infer_reshape_rank(shape, at)
            return OperandRank(1, exact=False)
        if name in {"cshift", "eoshift", "spread", "unpack"}:
            if name == "unpack":
                source = _find_argument(actuals, ("vector", "mask"), "mask")
            elif name == "spread":
                source = _find_argument(actuals, ("source",), "source")
            else:
                source = _find_argument(actuals, ("array",), "array")
            if source is None:
                return OperandRank(1, exact=False)
            rank = self.infer_rank(source, at)
            if name == "spread":
                return OperandRank(rank.minimum + 1, rank.exact)
            return OperandRank(max(1, rank.minimum), rank.exact)
        if name == "transfer":
            mold = _UNKNOWN_RANK
            for value, dummy in pair_arguments(
                _TRANSFER_KEYWORDS, actuals
            ).actuals:
                if dummy == "size":
                    return OperandRank(1)
                if dummy == "mold":
                    mold = self.infer_rank(value, at)
            if mold.minimum:
                return OperandRank(1)
            return mold
        if name in _OPERAND_ELEMENTALS:
            return _combine_ranks(
                self.infer_rank(value, at)
                for value in _list_elements(name, actuals)
            )
        return _UNKNOWN_RANK

    def apply_elemental(
        self, result: ValueType, arguments: Iterable[Base]
    ) -> ValueType:
        """
        Give the result of an ELEMENTAL function the rank of its arguments.

        The function declares a scalar result even for a call on an array.
        """
        rank = _combine_ranks(map(self.infer_rank, arguments))
        return result._replace(rank=rank.read_exact())

    def excludes_scalar_object(self, operand: Base) -> bool:
        """Tell whether the value cannot be a scalar of derived type."""
        value = unwrap_parentheses(operand)
        if kind_of(
            value
        ) == "Array_Constructor" or self._has_intrinsic_operator(value):
            return True

        known = self.read_type(value)
        if known.intrinsic is not None:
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
                for argument, dummy in pair_arguments(
                    INTRINSICS[name].keywords, list_actual_arguments(value)
                ).actuals
            )
        if name == "transfer":
            return bool(self.infer_rank(value).minimum)
        return name != "null"


class DummyType(NamedTuple):
    """What a **Dummy argument** takes of an **Actual argument**."""

    value: ValueType
    passing: Passing

    # Whether it takes a value of any type: CLASS(*) or TYPE(*).
    takes_any: bool = False


def join_types(found: Sequence[ValueType | None]) -> ValueType | None:
    """
    Join what a value may be: its type and rank where all are the same, None
    where they differ or one is not known.
    """
    first = found[0] if found else None
    if first is None:
        return None
    return first if all(_is_same(first, each) for each in found) else None


def _is_same(first: ValueType, other: ValueType | None) -> bool:
    """Tell whether two values surely have one type, kind and rank."""
    if other is None or first.rank is None or first.rank != other.rank:
        return False
    if first.derived is not None and other.derived is not None:
        # Equal definitions of two scopes are two types.
        return (
            first.derived.definition is not None
            and first.derived.definition is other.derived.definition
            and first.derived.polymorphic == other.derived.polymorphic
        )
    return (
        first.intrinsic is not None
        and first.intrinsic.kind is not None
        and first.intrinsic == other.intrinsic
    )


class RoutineTypes(NamedTuple):
    """The types of a routine's **Dummy arguments** and of its result."""

    # In the order of the **Header**.
    dummies: Mapping[str, DummyType]

    # None for a subroutine.
    result: ValueType | None

    elemental: bool

    @property
    def optional(self) -> frozenset[str]:
        """The OPTIONAL dummy arguments."""
        return frozenset(
            name
            for name, dummy in self.dummies.items()
            if dummy.passing.is_optional
        )

    def leave_out(self, dummies: Collection[str | None]) -> RoutineTypes:
        """Leave out the dummy arguments that have no value to compare."""
        return self._replace(
            dummies={
                name: found
                for name, found in self.dummies.items()
                if name not in dummies
            }
        )


# A directive that lets a compiler pass arguments of other types or ranks:
# ``!GCC$ ATTRIBUTES NO_ARG_CHECK :: buffer``, ``!DIR$ IGNORE_TKR buffer``.
_IGNORES_TYPES = re.compile(r"(?i)[!c*]\w*\$.*\b(?:no_arg_check|ignore_tkr)\b")


def read_routine_types(lookup: VisibleNames) -> RoutineTypes:
    """
    Read the types that a routine or an interface body declares.

    ``lookup`` looks names up in it. Nothing is told of its dummy arguments
    where a directive lets a compiler ignore their types.
    """
    lookup = lookup.look_at_header()
    body = lookup.innermost
    declared = lookup.modules.read_scope(body)
    header = read_header(body)
    ignores_types = any(
        kind_of(item) == "Comment" and _IGNORES_TYPES.match(str(item).strip())
        for item in walk(find_part(body, "Specification_Part"))
    )

    def read_declared(name: str) -> ValueType:
        found = _find_declared(name, lookup)
        return (
            ValueType()
            if found is None
            else read_type_spec(found.dtype, found.rank, lookup)
        )

    result = None
    if kind_of(header) == "Function_Stmt":
        result = read_declared(get_result_name(header))

    return RoutineTypes(
        {
            name: DummyType(
                ValueType() if ignores_types else read_declared(name),
                passing,
                normalize(declared.type_specs.get(name, ""))
                in {"class(*)", "type(*)"},
            )
            for name, passing in read_passing(body).items()
        },
        result,
        "elemental" in list_prefix_specs(header)
        if result is not None or kind_of(header) == "Subroutine_Stmt"
        else False,
    )


def combine_matches(matches: Iterable[bool | None]) -> bool | None:
    """
    Combine what the arguments tell about a routine: False where one is not for
    it, None where the sources do not tell about all.
    """
    matches = list(matches)
    if False in matches:
        return False
    return None if None in matches else True


def _match_kinds(
    given: int | Entity | None, wanted: int | Entity | None
) -> bool | None:
    """Compare kinds by value, or by the constant that names both."""
    if isinstance(given, int) and isinstance(wanted, int):
        return given == wanted
    return True if given is not None and given == wanted else None


def _may_be_same_type(left: Base, right: Base) -> bool:
    """Separate definitions can denote the same SEQUENCE or BIND(C) type."""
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


def match_derived(
    given: DerivedUse, wanted: DerivedUse, types: SourceTypes
) -> bool | None:
    """Match the declared type of an object, or for CLASS one it extends."""
    if given.definition is None or wanted.definition is None:
        # No source defines a type of the standard.
        known = given.definition or wanted.definition
        return (
            False
            if known is not None and (given.of_standard or wanted.of_standard)
            else None
        )
    if given.definition is wanted.definition:
        return True
    if _may_be_same_type(given.definition, wanted.definition):
        return None
    return wanted.polymorphic and types.has_ancestor(
        given.definition, id(wanted.definition)
    )


def match_type(
    given: ValueType, dummy: DummyType, types: SourceTypes, *, elemental: bool
) -> bool | None:
    """
    Tell whether a **Dummy argument** takes a value, by type, kind and rank.

    Returns None where the sources do not tell.
    An array for a scalar of an ELEMENTAL routine gives None too: the
    non-elemental routine of a generic interface comes first for it.
    """
    wanted = dummy.value
    matches: list[bool | None] = []
    if given.rank is None or wanted.rank is None:
        matches.append(None)
    elif given.rank != wanted.rank:
        matches.append(None if elemental else False)

    if not dummy.takes_any:
        if given.intrinsic and wanted.intrinsic:
            matches.append(given.intrinsic.base == wanted.intrinsic.base)
            matches.append(
                _match_kinds(given.intrinsic.kind, wanted.intrinsic.kind)
            )
        elif given.derived and wanted.derived:
            matches.append(match_derived(given.derived, wanted.derived, types))
        elif (given.intrinsic or given.derived) and (
            wanted.intrinsic or wanted.derived
        ):
            matches.append(False)
        else:
            matches.append(None)

    return combine_matches(matches)


def _match_storage(
    value: Base, at: Base, dummy: DummyType, scopes: Scopes
) -> bool | None:
    """
    Tell whether an ALLOCATABLE or POINTER dummy argument takes a variable.

    Another specific routine of one generic interface may differ by that
    alone.
    """
    passing = dummy.passing
    if not (passing.is_allocatable or passing.is_pointer):
        return True

    value = get_actual_value(value)
    origin = (
        scopes.find_declaration(str(value).lower(), at)
        if kind_of(value) == "Name"
        else None
    )
    if isinstance(origin, Declared):
        source = scopes.names.modules.read_declaring(origin)
        if passing.is_allocatable and origin.name in source.pointers:
            return False

        # An INTENT(IN) pointer also takes a valid pointer target.
        if (
            passing.is_pointer
            and passing.intent != "in"
            and origin.name in source.allocatables
        ):
            return False
    return None


def match_arguments_by_type(
    arguments: Mapping[str, Base],
    at: Base,
    routine: RoutineTypes,
    values: ValueTypes,
    types: SourceTypes,
) -> bool | None:
    """
    Tell whether a routine takes the **Actual arguments** of a call at ``at``,
    by the types, kinds and ranks of its **Dummy arguments**.

    ``arguments`` gives the actual argument of each dummy argument.
    Returns False where one cannot match or a required one is missing, and
    None where the sources do not tell. An INTEGER flag rules out a routine
    with a REAL one, even when both take a callback of an unknown interface.
    """
    if routine.dummies.keys() - arguments.keys() - routine.optional - {"*"}:
        return False

    matches: list[bool | None] = []
    for name, actual in arguments.items():
        dummy = routine.dummies.get(name)
        if dummy is None:
            matches.append(None)
            continue
        matches.append(_match_storage(actual, at, dummy, values.scopes))
        matches.append(
            match_type(
                values.read_type(get_actual_value(actual), at),
                dummy,
                types,
                elemental=routine.elemental,
            )
        )
    return combine_matches(matches)
