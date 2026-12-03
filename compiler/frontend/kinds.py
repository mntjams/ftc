"""The INTEGER constants of a scope and the kinds they select, under the supported ABI model."""

from __future__ import annotations

from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.arguments import sole_actual
from compiler.frontend.syntax import declared_type, kind_of
from compiler.frontend.uses import use_statement
from compiler.ir import (
    Binary,
    CompilationError,
    ScalarType,
    SourceLocation,
    Unary,
)
from compiler.ir.integers import constant_integer, integer_of
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND, REAL_OF_KIND

# The kind constants that the intrinsic modules export, by module.
INTRINSIC_KINDS = {
    "iso_fortran_env": {"int32": 4, "int64": 8, "real32": 4, "real64": 8},
    "iso_c_binding": {"c_float": 4, "c_double": 8},
}
# The scalar types of INTEGER and LOGICAL declarations, by type and kind: those of the default kind.
_SCALAR_TYPES = {
    ("integer", DEFAULT_KIND): ScalarType.INTEGER,
    ("logical", DEFAULT_KIND): ScalarType.LOGICAL,
}
# The names of the types of numbers and truth values, as the bindings of the sources have them.
PLAIN_TYPES = frozenset({"real", "integer", "logical"})
# The types an entry takes as arrays and scalar values, each with its kind: REAL of either kind and default INTEGER.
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
# What a kind or other INTEGER constant expression can be given as: its syntax, a name or a value.
KindValue = Base | str | int


class IntrinsicKind(NamedTuple):
    """A kind constant of an intrinsic module: the module, the name it exports and the kind."""

    module: str
    name: str
    kind: int


def is_double_literal(text: str) -> bool:
    """Whether a REAL literal constant without a kind is of double precision: its exponent letter is D."""
    return "d" in text.lower()


def intrinsic_kind_imports(node: Base) -> dict[str, IntrinsicKind]:
    """Canonical standard kind exports of one unchanged original USE."""
    if kind_of(node) != "Use_Stmt":
        return {}
    use = use_statement(node)
    available = INTRINSIC_KINDS.get(use.module, {})
    if not available or use.nature == "non_intrinsic":
        return {}
    # Without ONLY every name of the module comes, a renamed one only under its new name; with ONLY, the names
    # listed, so that ``only: real64, wp => real64`` brings both.
    renamed = {item.remote for item in use.items if item.renamed}
    selected = (
        {}
        if use.only
        else {name: name for name in available if name not in renamed}
    )
    selected.update(
        (item.local, item.remote)
        for item in use.items
        if item.remote in available
    )
    return {
        local: IntrinsicKind(use.module, remote, available[remote])
        for local, remote in selected.items()
    }


class KindScope:
    """Resolve declared INTEGER constants lazily under the supported ABI model.

    Unsupported, unrelated module declarations must not make a selected routine
    fail. In particular, an arbitrary variable named ``knd`` is never assumed to
    mean double precision.
    """

    def __init__(
        self, specification: Base | None = None, parent: KindScope | None = None
    ):
        self.parent = parent
        # The names a specification imports or declares, each with its value or expression if it is a default
        # INTEGER constant, else None.
        self.values: dict[str, KindValue | None] = {}
        for node in getattr(specification, "content", ()):
            if kind_of(node) == "Use_Stmt":
                self.values.update(
                    (name, item.kind)
                    for name, item in intrinsic_kind_imports(node).items()
                )
            elif kind_of(node) == "Type_Declaration_Stmt":
                dtype, attributes, entities = node.items
                parameter = any(
                    str(item).upper() == "PARAMETER"
                    for item in getattr(attributes, "items", ())
                )
                default_integer = kind_of(
                    dtype
                ) == "Intrinsic_Type_Spec" and dtype.items == ("INTEGER", None)
                for entity in entities.items:
                    name, dimensions, length, initializer = entity.items
                    value = None
                    if (
                        parameter
                        and default_integer
                        and dimensions is None
                        and length is None
                        and initializer
                    ):
                        value = initializer.items[1]
                    self.values[str(name).lower()] = value

    def has_constant(self, name: str) -> bool:
        if name in self.values:
            return self.values[name] is not None
        return self.parent is not None and self.parent.has_constant(name)

    def integer(
        self,
        node: KindValue,
        location: SourceLocation,
        active: frozenset[str] = frozenset(),
    ) -> int:
        kind = kind_of(node)
        if isinstance(node, int):
            return node
        if kind == "Name" or isinstance(node, str):
            return self._named(str(node).lower(), location, active)
        if kind == "Int_Literal_Constant" and node.items[1] is None:
            return int(node.items[0])
        if kind == "Parenthesis":
            return self.integer(node.items[1], location, active)
        if kind == "Intrinsic_Function_Reference":
            value = self._literal_kind(node, location, active)
            if value is not None:
                return value
        items = getattr(node, "items", ())
        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            operand = integer_of(self.integer(items[1], location, active))
            value = constant_integer(Unary(str(items[0]), operand), location)
            if value is not None:
                return value
        if len(items) == 3 and str(items[1]) in {"+", "-", "*", "/"}:
            left = integer_of(self.integer(items[0], location, active))
            right = integer_of(self.integer(items[2], location, active))
            value = constant_integer(
                Binary(str(items[1]), left, right), location
            )
            if value is not None:
                return value
        raise CompilationError(
            f"unsupported INTEGER kind constant {node}", location
        )

    def _named(
        self, name: str, location: SourceLocation, active: frozenset[str]
    ) -> int:
        """The value of a name: digits, or a constant of this scope or of one around it."""
        if name.isdigit():
            return int(name)
        if name in active:
            raise CompilationError(f"cyclic kind parameter {name}", location)
        if name in self.values:
            value = self.values[name]
            if value is not None:
                return self.integer(value, location, active | {name})
        elif self.parent is not None:
            return self.parent.integer(name, location, active)
        raise CompilationError(
            f"unresolved INTEGER kind parameter {name}", location
        )

    def _literal_kind(
        self, node: Base, location: SourceLocation, active: frozenset[str]
    ) -> int | None:
        """The value of ``KIND(literal)``; None for any other intrinsic reference."""
        name, arguments = node.items
        argument = sole_actual(arguments, "x")
        if (
            argument is None
            or str(name).upper() != "KIND"
            or kind_of(argument) not in _LITERALS
        ):
            return None
        value, selector = argument.items
        if selector is not None:
            return self.integer(selector, location, active)
        return (
            DOUBLE_KIND
            if kind_of(argument) == "Real_Literal_Constant"
            and is_double_literal(value)
            else DEFAULT_KIND
        )

    def real_type(
        self, selector: KindValue, location: SourceLocation
    ) -> ScalarType:
        value = self.integer(selector, location)
        if value not in REAL_OF_KIND:
            raise CompilationError(
                f"unsupported REAL kind {value}; supported kinds are 4 and 8",
                location,
            )
        return REAL_OF_KIND[value]


def scalar_type(
    spec: Base, kinds: KindScope, location: SourceLocation
) -> ScalarType | None:
    """The scalar type that an ``Intrinsic_Type_Spec`` declares, or None where lowering has none for it.

    The kind selector is evaluated by ``kinds``; one that cannot be evaluated,
    or a REAL kind that is not a supported one, raises ``CompilationError`` at
    ``location``. INTEGER and LOGICAL are supported in the default kind, with
    or without a selector that says so.
    """
    dtype, kind = declared_type(spec, kinds, location)
    return (
        kinds.real_type(kind, location)
        if dtype == "real"
        else _SCALAR_TYPES.get((dtype, kind))
    )
