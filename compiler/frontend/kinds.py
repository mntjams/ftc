"""
The INTEGER constants of a scope and the kinds they select, under the supported
ABI model.

``ConstantEvaluator`` is the one evaluator of INTEGER constant expressions: a
bound, a step or a kind has one value for every pass that asks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import find_sole_actual, pair_arguments
from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    NodeCache,
    Origins,
    Resolver,
    Unknown,
    list_specification_statements,
)
from compiler.frontend.syntax import (
    find_dimension,
    find_entity_initializer,
    find_index_of,
    find_kind_selector,
    get_array_specs,
    get_intrinsic_type_spec,
    kind_of,
    list_children,
    read_constant_definitions,
)
from compiler.frontend.uses import (
    IEEE_ARITHMETIC_NAMES,
    IEEE_EXCEPTIONS_NAMES,
    IEEE_FEATURES_NAMES,
    ISO_FORTRAN_ENV_NAMES,
)
from compiler.ir import (
    Binary,
    CompilationError,
    FileLine,
    ScalarType,
    SourceLocation,
    Unary,
)
from compiler.ir.integers import (
    INTEGER_MAX,
    evaluate_integer,
    fits_integer,
    make_integer,
)
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND, REAL_OF_KIND

# INTEGER decimal ranges of the GNU Fortran LP64 toolchain, smallest first.
_INTEGER_RANGES = {1: 2, 2: 4, 4: 9, 8: 18, 16: 38}


class _RealKind(NamedTuple):
    kind: int
    precision: int
    decimal_range: int


# GNU Fortran selects the least precise REAL kind meeting both requests.
_REAL_KINDS = (
    _RealKind(DEFAULT_KIND, 6, 37),
    _RealKind(DOUBLE_KIND, 15, 307),
    _RealKind(10, 18, 4931),
    _RealKind(16, 33, 4931),
)


# The INTEGER constants that the intrinsic modules export, by module.
INTRINSIC_CONSTANTS = {
    "iso_fortran_env": {
        "int32": 4,
        "int64": 8,
        "real32": 4,
        "real64": 8,
        "int8": 1,
        "int16": 2,
        "logical8": 1,
        "logical16": 2,
        "logical32": 4,
        "logical64": 8,
        "character_storage_size": 8,
        "file_storage_size": 8,
        "numeric_storage_size": 32,
        "atomic_int_kind": 4,
        "atomic_logical_kind": 4,
        "current_team": 2,
        "parent_team": 1,
        "stat_locked": 1,
        "stat_locked_other_image": 2,
        "real128": 16,
    },
    "iso_c_binding": {
        "c_float": 4,
        "c_double": 8,
        "c_signed_char": 1,
        "c_short": 2,
        "c_int": 4,
        "c_long": 8,
        "c_long_long": 8,
        "c_intmax_t": 8,
        "c_intptr_t": 8,
        "c_ptrdiff_t": 8,
        "c_size_t": 8,
        "c_bool": 1,
        "c_char": 1,
        "c_long_double": 10,
        "c_float128": 16,
        "c_float_complex": 4,
        "c_double_complex": 8,
        "c_long_double_complex": 10,
        "c_float128_complex": 16,
        **{
            f"c_int{suffix}{kind * 8}_t": kind
            for suffix in ("", "_least")
            for kind in _INTEGER_RANGES
        },
        "c_int_fast8_t": 1,
        "c_int_fast16_t": 8,
        "c_int_fast32_t": 8,
        "c_int_fast64_t": 8,
        "c_int_fast128_t": 16,
    },
}

# GNU Fortran 16.2 omits some standard names from its intrinsic modules.
_INTRINSIC_EXPORTS = {
    "iso_fortran_env": ISO_FORTRAN_ENV_NAMES
    - {"notify_type", "stat_unlocked_failed_image"},
    "iso_c_binding": frozenset(
        {
            *INTRINSIC_CONSTANTS["iso_c_binding"],
            "c_alert",
            "c_associated",
            "c_backspace",
            "c_carriage_return",
            "c_f_pointer",
            "c_f_procpointer",
            "c_form_feed",
            "c_funloc",
            "c_funptr",
            "c_horizontal_tab",
            "c_loc",
            "c_new_line",
            "c_null_char",
            "c_null_funptr",
            "c_null_ptr",
            "c_ptr",
            "c_sizeof",
            "c_vertical_tab",
            "f_c_string",
        }
    ),
    "ieee_exceptions": IEEE_EXCEPTIONS_NAMES,
    "ieee_arithmetic": IEEE_ARITHMETIC_NAMES
    - {
        "ieee_int",
        "ieee_max",
        "ieee_max_mag",
        "ieee_min",
        "ieee_min_mag",
        "ieee_next_down",
        "ieee_next_up",
        "ieee_real",
    },
    "ieee_features": IEEE_FEATURES_NAMES,
}

# The scalar types of INTEGER and LOGICAL declarations, by type and kind: those
# of the default kind.
_SCALAR_TYPES = {
    ("integer", DEFAULT_KIND): ScalarType.INTEGER,
    ("logical", DEFAULT_KIND): ScalarType.LOGICAL,
}

# The names of the types of numbers and truth values, as the bindings of the
# sources have them.
PLAIN_TYPES = frozenset({"real", "integer", "logical"})

# The types an entry takes as arrays and scalar values, each with its kind: REAL
# of either kind and default INTEGER.
NUMERIC_TYPES = frozenset(
    {("real", DEFAULT_KIND), ("real", DOUBLE_KIND), ("integer", DEFAULT_KIND)}
)

# The syntax of literal constants of numbers and truth values.
_LITERALS = frozenset(
    {
        "Real_Literal_Constant",
        "Int_Literal_Constant",
        "Logical_Literal_Constant",
    }
)

# What a kind or other INTEGER constant expression can be given as: its syntax,
# a name or a value.
KindValue = Base | str | int

# The named constants whose values an evaluation needs, each by the identity of
# the scope that declares it and its name there.
_Active = frozenset[tuple[int, str]]


def is_double_literal(text: str) -> bool:
    """
    Tell whether a REAL literal constant without a kind is of double precision.

    It is when its exponent letter is D, as in ``1.0d0``.
    """
    return "d" in text.lower()


def make_kind_resolver(resolver: Resolver) -> Resolver:
    """Let known intrinsic exports hide host kinds, even if unsupported."""

    def exports_name(module: str, name: str) -> bool:
        return name in _INTRINSIC_EXPORTS[module]

    return resolver.copy_with_lookup_rules(may_bring_intrinsic=exports_name)


def _find_one_meaning(
    origins: Origins | None,
) -> Declared | int | Unknown | None:
    """
    Find the one declaration or constant of an intrinsic module that a name of
    one scope means.

    Only None permits lookup in the host. UNKNOWN hides any host value.
    """
    if origins is None or origins.cyclic:
        return UNKNOWN

    # A whole USE of an outside module may bring no such name.
    # An explicit import from it always leaves the value unknown.
    if any(item.listed for item in origins.outside_names):
        return UNKNOWN
    if origins.declared:
        if len(origins.declared) != 1 or origins.intrinsic_names:
            return UNKNOWN
        return origins.declared[0]

    if not origins.intrinsic_names:
        return UNKNOWN if origins.outside_names else None

    # A whole USE and an ONLY list may bring the same named constant.
    sources = {
        (item.module, item.original_name) for item in origins.intrinsic_names
    }
    if len(sources) != 1:
        return UNKNOWN

    ((module, remote),) = sources
    return INTRINSIC_CONSTANTS.get(module, {}).get(remote, UNKNOWN)


class _NamedInteger(NamedTuple):
    """The declaration of a scalar INTEGER named constant."""

    initializer: Base

    # None for a default INTEGER without a selector.
    kind_selector: Base | None


class _DeclaredConstants(NamedTuple):
    """The scalar INTEGER named constants of a scope, and their values."""

    declarations: dict[str, _NamedInteger]

    # The values found so far.
    values: dict[str, int]


def _read_constants(node: Base) -> _DeclaredConstants:
    """
    Read the scalar INTEGER named constants that a scope declares, by a type
    declaration or by a PARAMETER statement.
    """
    integers: dict[str, Base | None] = {}
    initializers: dict[str, Base] = {}
    shaped: set[str] = set()
    for statement in list_specification_statements(node):
        kind = kind_of(statement)
        if kind == "Dimension_Stmt":
            shaped.update(get_array_specs(statement))
        elif kind == "Parameter_Stmt":
            initializers |= read_constant_definitions(statement)
        elif kind == "Type_Declaration_Stmt":
            dtype, attributes, entities = statement.items
            if (
                kind_of(dtype) != "Intrinsic_Type_Spec"
                or dtype.items[0] != "INTEGER"
                or find_dimension(attributes) is not None
            ):
                continue

            parameter = any(
                str(item).upper() == "PARAMETER"
                for item in list_children(attributes)
            )
            for entity in entities.items:
                written, dimensions, length, _ = entity.items
                if dimensions is not None or length is not None:
                    continue

                name = str(written).lower()
                integers[name] = find_kind_selector(dtype)
                initializer = find_entity_initializer(entity)
                if parameter and initializer is not None:
                    initializers[name] = initializer
    return _DeclaredConstants(
        {
            name: _NamedInteger(initializers[name], selector)
            for name, selector in integers.items()
            if name in initializers and name not in shaped
        },
        {},
    )


class _Constant(NamedTuple):
    """A named constant and the scopes that its initializer sees."""

    name: str
    declaration: _NamedInteger
    chain: Sequence[Base]


class ConstantEvaluator:
    """
    Evaluates INTEGER constant expressions in the scopes of the sources.

    The names of an expression mean what the first scope of ``chain`` makes
    them, which the scopes after it hold (see ``Resolver.find_meaning``). Each
    initializer is evaluated where it is declared.
    """

    def __init__(self, resolver: Resolver):
        self._resolver = make_kind_resolver(resolver)
        self._constants = NodeCache(_read_constants)

    def find_meaning(
        self, name: str, chain: Sequence[Base]
    ) -> Declared | int | None:
        """
        Find the declaration that the lower-case ``name`` means, or the value
        of a constant of an intrinsic module.

        Returns None where no scope names it, and where the sources do not show
        what it means.
        """
        for node in chain:
            found = _find_one_meaning(
                self._resolver.find_origins((node,), name)
            )
            if found is not None:
                return None if isinstance(found, Unknown) else found
        return None

    def _find_constant(
        self, name: str, chain: Sequence[Base]
    ) -> _Constant | int | None:
        """
        Find the INTEGER named constant that a name means, or the value of one
        of an intrinsic module.
        """
        found = self.find_meaning(name, chain)
        if not isinstance(found, Declared):
            return found

        node = self._resolver.find_declaring_node(found)
        declaration = self._constants.read(node).declarations.get(found.name)
        if declaration is None:
            return None

        # A module's constant sees that module alone.
        visible = (
            (node,)
            if found.module is not None
            else chain[find_index_of(chain, node) :]
        )
        return _Constant(found.name, declaration, visible)

    def names_default_integer(self, name: str, chain: Sequence[Base]) -> bool:
        """
        Tell whether a lower-case name means a default INTEGER named constant.

        The kinds of an intrinsic module are such constants.
        """
        found = self._find_constant(name, chain)
        if not isinstance(found, _Constant):
            return found is not None

        selector = found.declaration.kind_selector
        return (
            selector is None
            or self.find_value(selector, found.chain) == DEFAULT_KIND
        )

    def find_value(
        self, expression: KindValue, chain: Sequence[Base]
    ) -> int | None:
        """Evaluate an expression, None where ``evaluate`` raises."""
        # The error is dropped, so it needs no place in a source.
        try:
            return self.evaluate(
                expression, chain, SourceLocation(FileLine(""), ())
            )
        except CompilationError:
            return None

    def evaluate(
        self,
        node: KindValue,
        chain: Sequence[Base],
        location: SourceLocation,
        active: _Active = frozenset(),
    ) -> int:
        """
        Evaluate an INTEGER constant expression, such as ``2 * wp`` or
        ``kind(1.0d0)``.

        ``node`` is its syntax, the name of a constant or the value itself.
        ``active`` are the named constants whose values need this one.
        Raises ``CompilationError`` at ``location`` for an expression that is
        no constant, one whose value the sources do not show, and one of a form
        that is not accepted, such as ``max(2, 3)``.
        """
        if isinstance(node, int):
            return node

        kind = kind_of(node)
        if kind == "Name" or isinstance(node, str):
            return self._evaluate_name(
                str(node).lower(), chain, location, active
            )
        if kind == "Int_Literal_Constant":
            digits, selector = node.items
            if selector is not None:
                self.require_integer_kind(selector, chain, location, active)
            return int(digits)
        if kind == "Parenthesis":
            return self.evaluate(node.items[1], chain, location, active)

        value = None
        items = getattr(node, "items", ())
        if kind == "Intrinsic_Function_Reference":
            value = self._evaluate_intrinsic(node, chain, location, active)
        elif len(items) == 2 and str(items[0]) in {"+", "-"}:
            operand = self.evaluate(items[1], chain, location, active)
            value = evaluate_integer(
                Unary(str(items[0]), make_integer(operand)), location
            )
        elif len(items) == 3 and str(items[1]) in {"+", "-", "*", "/", "**"}:
            left, right = (
                self.evaluate(item, chain, location, active)
                for item in (items[0], items[2])
            )
            value = (
                _raise_to_power(left, right)
                if items[1] == "**"
                else evaluate_integer(
                    Binary(
                        str(items[1]), make_integer(left), make_integer(right)
                    ),
                    location,
                )
            )
        if value is None:
            raise CompilationError(
                f"unsupported INTEGER kind constant {node}", location
            )
        return value

    def _evaluate_name(
        self,
        name: str,
        chain: Sequence[Base],
        location: SourceLocation,
        active: _Active,
    ) -> int:
        """Evaluate a name, or the digits of a kind."""
        if name.isdigit():
            return int(name)

        found = self._find_constant(name, chain)
        if isinstance(found, int):
            return found
        if found is None:
            raise CompilationError(
                f"unresolved INTEGER kind parameter {name}", location
            )

        # Two modules can declare different constants with the same name.
        key = id(found.chain[0]), found.name
        if key in active:
            raise CompilationError(f"cyclic kind parameter {name}", location)

        values = self._constants.read(found.chain[0]).values
        if found.name not in values:
            active |= {key}
            initializer, selector = found.declaration
            if selector is not None:
                self.require_integer_kind(
                    selector, found.chain, location, active
                )
            values[found.name] = self.evaluate(
                initializer, found.chain, location, active
            )
        return values[found.name]

    def _is_intrinsic(self, name: str, chain: Sequence[Base]) -> bool:
        """
        Tell whether a reference that the parser takes for one to an intrinsic
        function is one: a scope can give the name to an array or a routine.
        """
        origins = self._resolver.find_origins(chain, name)
        return origins is not None and origins.is_empty()

    def _evaluate_intrinsic(
        self,
        node: Base,
        chain: Sequence[Base],
        location: SourceLocation,
        active: _Active,
    ) -> int | None:
        """
        Evaluate KIND of a literal, SELECTED_INT_KIND or SELECTED_REAL_KIND.

        Returns None for any other reference.
        """
        written, arguments = node.items
        name = str(written).lower()
        if name not in {
            "kind",
            "selected_int_kind",
            "selected_real_kind",
        } or not self._is_intrinsic(name, chain):
            return None

        if name == "selected_int_kind":
            argument = find_sole_actual(arguments, "r")
            if argument is None:
                return None
            requested = self.evaluate(argument, chain, location, active)
            for kind, maximum in _INTEGER_RANGES.items():
                if requested <= maximum:
                    return kind
            return -1

        if name == "selected_real_kind":
            actuals = pair_arguments(
                ("p", "r"), list_children(arguments)
            ).find_matched()
            if not actuals:
                return None

            precision, decimal_range = (
                self.evaluate(actuals.get(key, 0), chain, location, active)
                for key in ("p", "r")
            )
            return _select_real_kind(precision, decimal_range)

        argument = find_sole_actual(arguments, "x")
        if argument is None or kind_of(argument) not in _LITERALS:
            return None

        value, selector = argument.items
        if selector is not None:
            if kind_of(argument) == "Int_Literal_Constant":
                return self.require_integer_kind(
                    selector, chain, location, active
                )
            return self.evaluate(selector, chain, location, active)
        return (
            DOUBLE_KIND
            if kind_of(argument) == "Real_Literal_Constant"
            and is_double_literal(value)
            else DEFAULT_KIND
        )

    def require_integer_kind(
        self,
        selector: KindValue,
        chain: Sequence[Base],
        location: SourceLocation,
        active: _Active = frozenset(),
    ) -> int:
        """Evaluate a selector to an INTEGER kind that GNU Fortran has."""
        value = self.evaluate(selector, chain, location, active)
        if value not in _INTEGER_RANGES:
            raise CompilationError(
                f"unsupported INTEGER kind {value}", location
            )
        return value


def _raise_to_power(base: int, exponent: int) -> int | None:
    """Raise a default INTEGER to a power, None where the result is none."""
    # Larger powers of |base| >= 2 overflow default INTEGER.
    if not fits_integer(base) or not (
        0 <= exponent <= INTEGER_MAX.bit_length()
    ):
        return None

    value = base**exponent
    return value if fits_integer(value) else None


def _select_real_kind(precision: int, decimal_range: int) -> int:
    """Select a REAL kind as SELECTED_REAL_KIND of GNU Fortran does."""
    for real in _REAL_KINDS:
        if precision <= real.precision and decimal_range <= real.decimal_range:
            return real.kind

    largest = _REAL_KINDS[-1]
    if precision > largest.precision:
        return -3 if decimal_range > largest.decimal_range else -1
    return -2


class KindScope:
    """
    The INTEGER constants that a scope of the sources sees.

    ``chain`` is the scope and then those that hold it. Without a scope, only
    literals have a value.
    """

    def __init__(
        self,
        evaluator: ConstantEvaluator | None = None,
        chain: Sequence[Base] = (),
    ):
        self._evaluator = evaluator or _NO_SOURCES
        self._chain = tuple(chain)

    def enter(self, node: Base) -> KindScope:
        """Read the constants of a scope that this one holds."""
        return KindScope(self._evaluator, (node, *self._chain))

    def names_default_integer(self, name: str) -> bool:
        """Tell whether a name means a default INTEGER named constant here."""
        return self._evaluator.names_default_integer(name, self._chain)

    def evaluate_constant(
        self, node: KindValue, location: SourceLocation
    ) -> int:
        """Evaluate an expression here (see ``ConstantEvaluator.evaluate``)."""
        return self._evaluator.evaluate(node, self._chain, location)

    def check_integer_literal_kind(
        self, selector: KindValue, location: SourceLocation
    ) -> None:
        """Require an INTEGER literal kind available in GNU Fortran."""
        self._evaluator.require_integer_kind(selector, self._chain, location)

    def resolve_real_type(
        self, selector: KindValue, location: SourceLocation
    ) -> ScalarType:
        """
        Resolve a kind selector to the REAL type of that kind.

        For ``8``, or a constant whose value is 8, it is ``ScalarType.REAL``. A
        kind other than 4 and 8 raises ``CompilationError`` at ``location``.
        """
        value = self.evaluate_constant(selector, location)
        if value not in REAL_OF_KIND:
            raise CompilationError(
                f"unsupported REAL kind {value}; supported kinds are 4 and 8",
                location,
            )
        return REAL_OF_KIND[value]


# Evaluates the constants of scopes without sources.
_NO_SOURCES = ConstantEvaluator(Resolver(lambda module: None))


def convert_intrinsic_type_spec(
    spec: Base, kinds: KindScope, location: SourceLocation
) -> ScalarType | None:
    """
    Convert an ``Intrinsic_Type_Spec`` into the scalar type it declares.

    ``real(8)`` and ``double precision`` give ``ScalarType.REAL``. Returns None
    where lowering has no scalar type for it, as for ``complex`` and
    ``integer(8)``.

    The kind selector is evaluated by ``kinds``; one that cannot be evaluated,
    or a REAL kind that is not a supported one, raises ``CompilationError`` at
    ``location``. INTEGER and LOGICAL are supported in the default kind, with
    or without a selector that says so.
    """
    dtype, kind = get_intrinsic_type_spec(spec, kinds, location)
    return (
        kinds.resolve_real_type(kind, location)
        if dtype == "real"
        else _SCALAR_TYPES.get((dtype, kind))
    )
