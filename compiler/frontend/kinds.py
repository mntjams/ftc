"""
The INTEGER constants of a scope and the kinds they select, under the supported
ABI model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import find_sole_actual, map_actual_arguments
from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    Origins,
    Resolver,
    Unknown,
)
from compiler.frontend.syntax import (
    NodeOrSequence,
    find_dimension,
    find_entity_initializer,
    find_kind_selector,
    find_part,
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
    read_use_statement,
)
from compiler.ir import (
    Binary,
    CompilationError,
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

# The kind constants that the intrinsic modules export, by module.
INTRINSIC_KINDS = {
    "iso_fortran_env": {"int32": 4, "int64": 8, "real32": 4, "real64": 8},
    "iso_c_binding": {"c_float": 4, "c_double": 8},
}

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


# These additional names only select kinds for INTEGER literals.
# No new scalar type is needed because the literal converts to REAL.
_LITERAL_KINDS = {
    "iso_fortran_env": {
        **INTRINSIC_KINDS["iso_fortran_env"],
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
        **INTRINSIC_KINDS["iso_c_binding"],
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
            *_LITERAL_KINDS["iso_c_binding"],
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

# The names that a USE of ISO_C_BINDING without ONLY brings.
ISO_C_BINDING_NAMES = _INTRINSIC_EXPORTS["iso_c_binding"]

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

# Two modules can declare different named constants with the same name.
type _Active = frozenset[tuple[KindScope, str]]

type _LiteralImport = Callable[[str], int | Unknown | None]


class DirectKinds(NamedTuple):
    """Where direct lowering looks for imported named constants."""

    node: Base
    resolver: Resolver
    scopes: Mapping[str, KindScope]


class IntrinsicKind(NamedTuple):
    """
    A kind constant of an intrinsic module: the module, the name it exports and
    the kind.
    """

    module: str
    name: str
    kind: int


def is_double_literal(text: str) -> bool:
    """
    Tell whether a REAL literal constant without a kind is of double precision.

    It is when its exponent letter is D, as in ``1.0d0``.
    """
    return "d" in text.lower()


def read_intrinsic_kind_imports(node: Base) -> dict[str, IntrinsicKind]:
    """
    Read the kind constants that a USE statement takes from an intrinsic module.

    Each comes by the name the scope has for it, as the constant that the
    module exports: ``use iso_fortran_env, only: wp => real64`` gives
    ``{"wp": IntrinsicKind("iso_fortran_env", "real64", 8)}``.

    Empty for any other statement, for a module that exports no kind constant
    and for a module that the statement says is ``non_intrinsic``. ``node`` is
    a statement of the original source, unchanged.
    """
    if kind_of(node) != "Use_Stmt":
        return {}

    use = read_use_statement(node)
    available = INTRINSIC_KINDS.get(use.module, {})
    if not available or use.nature == "non_intrinsic":
        return {}

    imports: dict[str, IntrinsicKind] = {}
    if not use.only:
        renamed = {item.remote for item in use.items if item.renamed}
        for name, value in available.items():
            if name not in renamed:
                imports[name] = IntrinsicKind(use.module, name, value)

    for item in use.items:
        if item.remote in available:
            imports[item.local] = IntrinsicKind(
                use.module, item.remote, available[item.remote]
            )
    return imports


def make_kind_resolver(resolver: Resolver) -> Resolver:
    """Let known intrinsic exports hide host kinds, even if unsupported."""

    def exports_name(module: str, name: str) -> bool:
        return name in _INTRINSIC_EXPORTS[module]

    return resolver.copy_with_lookup_rules(may_bring_intrinsic=exports_name)


def find_imported_kind(
    origins: Origins | None,
    *,
    integer_literal: bool = False,
) -> Declared | int | Unknown | None:
    """
    Find one declaration or intrinsic kind visible here.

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
    table = _LITERAL_KINDS if integer_literal else INTRINSIC_KINDS
    return table.get(module, {}).get(remote, UNKNOWN)


class KindScope:
    """
    The INTEGER constants of a scope under the supported ABI model, each
    evaluated when it is asked for.

    ``parent`` is the ``KindScope`` of the scope around: it gives the names
    that this one neither imports nor declares.

    Unsupported, unrelated module declarations must not make a selected routine
    fail. In particular, an arbitrary variable named ``knd`` is never assumed to
    mean double precision.
    """

    def __init__(
        self,
        specification: NodeOrSequence | None = None,
        parent: KindScope | None = None,
        *,
        direct: DirectKinds | None = None,
        integer_literal: bool = False,
    ):
        self.parent = parent
        self._direct = direct
        self._literal_import: _LiteralImport | None = None
        self._specification = specification
        self._integer_literal = integer_literal
        self._supports_computed_selectors = (
            direct is not None and parent is None
        ) or integer_literal

        # A non-default INTEGER can select a kind without becoming a default
        # INTEGER operand in lower_name.
        self._selectors: dict[str, Base] = {}
        self._scalar_integers: dict[str, Base | None] = {}
        statements = list_children(specification)
        arrays = {
            name
            for statement in statements
            if self._supports_computed_selectors
            and kind_of(statement) == "Dimension_Stmt"
            for name in get_array_specs(statement)
        }

        # The names a specification imports or declares, each with its value or
        # expression if it is a default INTEGER constant, else None.
        self.values: dict[str, KindValue | None] = {}
        for node in statements:
            if direct is None and kind_of(node) == "Use_Stmt":
                self.values.update(
                    (name, item.kind)
                    for name, item in read_intrinsic_kind_imports(node).items()
                )
            elif kind_of(node) == "Type_Declaration_Stmt":
                dtype, attributes, entities = node.items
                parameter = any(
                    str(item).upper() == "PARAMETER"
                    for item in getattr(attributes, "items", ())
                )
                base, selector = (
                    dtype.items
                    if kind_of(dtype) == "Intrinsic_Type_Spec"
                    else (None, None)
                )
                default_integer = base == "INTEGER" and selector is None
                scalar_integer = (
                    self._supports_computed_selectors
                    and base == "INTEGER"
                    and find_dimension(attributes) is None
                )

                for entity in entities.items:
                    written, dimensions, length, _ = entity.items
                    name = str(written).lower()
                    self.values[name] = None
                    if (
                        dimensions is not None
                        or length is not None
                        or name in arrays
                    ):
                        continue

                    if scalar_integer:
                        self._scalar_integers[name] = find_kind_selector(dtype)
                    elif self._supports_computed_selectors:
                        continue
                    if parameter and (default_integer or scalar_integer):
                        initializer = find_entity_initializer(entity)
                        if default_integer:
                            self.values[name] = initializer
                        elif initializer is not None:
                            self._selectors[name] = initializer
            elif (
                self._supports_computed_selectors
                and kind_of(node) == "Implicit_Part"
            ):
                for statement in list_children(node):
                    if kind_of(statement) == "Parameter_Stmt":
                        self._read_named_constants(statement)

    def _read_named_constants(self, statement: Base) -> None:
        """Read a PARAMETER statement for declared INTEGER scalars."""
        for name, value in read_constant_definitions(statement).items():
            if name in self._scalar_integers:
                self._selectors[name] = value

    def read_routine_kinds(self, node: Base) -> KindScope:
        """Read a routine within this direct compilation scope."""
        assert self._direct is not None
        return KindScope(
            find_part(node, "Specification_Part"),
            self,
            direct=self._direct._replace(node=node),
        )

    def copy_with_literal_imports(
        self,
        parent: KindScope,
        resolver: Resolver,
        node: Base,
    ) -> KindScope:
        """Check imports before using host values in an Entry literal."""

        def find_import(name: str) -> int | Unknown | None:
            # Preserve the set of names source analysis can substitute.
            # Only a host value needs a check for local shadowing.
            if not parent.has_constant(name):
                return None

            imported = find_imported_kind(
                resolver.find_origins((node,), name), integer_literal=True
            )
            return UNKNOWN if isinstance(imported, Declared) else imported

        scope = copy(self)
        scope.parent = parent
        scope._literal_import = find_import
        return scope

    def _find_import(self, name: str) -> Declared | int | Unknown | None:
        if self._literal_import is not None:
            return self._literal_import(name)
        if self._direct is None:
            return None
        return find_imported_kind(
            self._direct.resolver.find_origins((self._direct.node,), name),
            integer_literal=self._integer_literal,
        )

    def find_integer_initializer(self, name: str) -> KindValue | None:
        """Read a local integer constant before resolving names in its scope."""
        return self._selectors.get(name, self.values.get(name))

    def has_constant(self, name: str) -> bool:
        if name in self.values:
            return self.values[name] is not None
        imported = self._find_import(name)
        if imported is not None:
            return isinstance(imported, int)
        return self.parent is not None and self.parent.has_constant(name)

    def evaluate_constant(
        self,
        node: KindValue,
        location: SourceLocation,
        active: _Active = frozenset(),
    ) -> int:
        """
        Evaluate an INTEGER constant expression, such as ``2 * wp`` or
        ``kind(1.0d0)``.

        ``node`` is its syntax, the name of a constant or the value itself.
        ``active`` tracks each name in its defining scope to catch cycles.
        Unsupported expressions raise ``CompilationError`` at ``location``.
        """
        kind = kind_of(node)
        if isinstance(node, int):
            return node
        if kind == "Name" or isinstance(node, str):
            return self._evaluate_named(str(node).lower(), location, active)
        if kind == "Int_Literal_Constant":
            digits, selector = node.items
            if selector is None:
                return int(digits)
            if self._integer_literal:
                self._require_integer_kind(selector, location, active)
                return int(digits)
        if kind == "Parenthesis":
            return self.evaluate_constant(node.items[1], location, active)
        if kind == "Intrinsic_Function_Reference":
            value = self._evaluate_intrinsic_kind(node, location, active)
            if value is not None:
                return value
        items = getattr(node, "items", ())
        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            operand = make_integer(
                self.evaluate_constant(items[1], location, active)
            )
            value = evaluate_integer(Unary(str(items[0]), operand), location)
            if value is not None:
                return value
        if self._supports_computed_selectors and kind == "Mult_Operand":
            left, operator, right = node.items
            if operator == "**":
                base = self.evaluate_constant(left, location, active)
                exponent = self.evaluate_constant(right, location, active)

                # Larger powers of |base| >= 2 overflow default INTEGER.
                if (
                    fits_integer(base)
                    and 0 <= exponent <= INTEGER_MAX.bit_length()
                ):
                    value = base**exponent
                    if fits_integer(value):
                        return value

        if len(items) == 3 and str(items[1]) in {"+", "-", "*", "/"}:
            left = make_integer(
                self.evaluate_constant(items[0], location, active)
            )
            right = make_integer(
                self.evaluate_constant(items[2], location, active)
            )
            value = evaluate_integer(
                Binary(str(items[1]), left, right), location
            )
            if value is not None:
                return value
        raise CompilationError(
            f"unsupported INTEGER kind constant {node}", location
        )

    def _evaluate_named(
        self, name: str, location: SourceLocation, active: _Active
    ) -> int:
        """
        Evaluate a name: digits, or a constant of this scope or of one around
        it.
        """
        if name.isdigit():
            return int(name)

        if (self, name) in active:
            raise CompilationError(f"cyclic kind parameter {name}", location)

        if name in self.values:
            value = self.find_integer_initializer(name)
            if value is not None:
                active = active | {(self, name)}
                selector = self._scalar_integers.get(name)
                if selector is not None:
                    self._require_integer_kind(selector, location, active)
                return self.evaluate_constant(value, location, active)
        else:
            imported = self._find_import(name)
            if isinstance(imported, int):
                return imported
            if isinstance(imported, Declared) and imported.module is not None:
                assert self._direct is not None
                owner = self._direct.scopes[imported.module]
                if self._integer_literal:
                    owner = owner._get_literal_scope
                return owner.evaluate_constant(imported.name, location, active)
            if imported is None and self.parent is not None:
                return self.parent.evaluate_constant(name, location, active)

        raise CompilationError(
            f"unresolved INTEGER kind parameter {name}", location
        )

    def _evaluate_intrinsic_kind(
        self, node: Base, location: SourceLocation, active: _Active
    ) -> int | None:
        """
        Evaluate KIND of a literal, SELECTED_INT_KIND or SELECTED_REAL_KIND.

        Returns None for any other intrinsic reference.
        """
        name, arguments = node.items
        if self._integer_literal and str(name).upper() == "SELECTED_INT_KIND":
            argument = find_sole_actual(arguments, "r")
            if argument is None:
                return None
            requested = self.evaluate_constant(argument, location, active)
            for kind, maximum in _INTEGER_RANGES.items():
                if requested <= maximum:
                    return kind
            return -1

        if (
            self._supports_computed_selectors
            and str(name).upper() == "SELECTED_REAL_KIND"
        ):
            actuals = map_actual_arguments(("p", "r"), list_children(arguments))
            if not actuals:
                return None

            precision = self.evaluate_constant(
                actuals.get("p", 0), location, active
            )
            decimal_range = self.evaluate_constant(
                actuals.get("r", 0), location, active
            )
            for real in _REAL_KINDS:
                if (
                    precision <= real.precision
                    and decimal_range <= real.decimal_range
                ):
                    return real.kind

            largest = _REAL_KINDS[-1]
            if precision > largest.precision:
                return -3 if decimal_range > largest.decimal_range else -1
            return -2

        argument = find_sole_actual(arguments, "x")
        if (
            argument is None
            or str(name).upper() != "KIND"
            or kind_of(argument) not in _LITERALS
        ):
            return None

        value, selector = argument.items
        if selector is not None:
            if kind_of(argument) == "Int_Literal_Constant":
                return self._require_integer_kind(selector, location, active)
            return self.evaluate_constant(selector, location, active)
        return (
            DOUBLE_KIND
            if kind_of(argument) == "Real_Literal_Constant"
            and is_double_literal(value)
            else DEFAULT_KIND
        )

    @cached_property
    def _get_literal_scope(self) -> KindScope:
        """Keep extra INTEGER literal selectors local to this conversion."""
        return KindScope(
            self._specification,
            self.parent._get_literal_scope if self.parent else None,
            direct=self._direct,
            integer_literal=True,
        )

    def check_integer_literal_kind(
        self, selector: KindValue, location: SourceLocation
    ) -> None:
        """Require an INTEGER literal kind available in GNU Fortran."""
        scope = self._get_literal_scope
        scope._require_integer_kind(selector, location, frozenset())

    def _require_integer_kind(
        self, selector: KindValue, location: SourceLocation, active: _Active
    ) -> int:
        value = self.evaluate_constant(selector, location, active)
        if value not in _INTEGER_RANGES:
            raise CompilationError(
                f"unsupported INTEGER kind {value}", location
            )
        return value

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
