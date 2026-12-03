"""Render scalar types, expressions, and statements shared by C++ and CUDA."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from compiler.analysis.semantics import expression_type
from compiler.emission.common.abi import AbiArgument, dimension_name
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    CompilationError,
    Expr,
    IntrinsicCall,
    Literal,
    Reference,
    ScalarType,
    Size,
    Symbol,
    Unary,
    referenced_symbols,
)
from compiler.ir.integers import integer_literal, integer_text
from compiler.ir.intrinsics import REAL_MATH

if TYPE_CHECKING:
    from compiler.ir import RegionAddressing


class TypeNames(NamedTuple):
    """What a scalar type is called in C++, by the runtime and in a Fortran interface to C."""

    cpp: str
    runtime: str
    fortran: str


TYPE_NAMES = {
    ScalarType.INTEGER: TypeNames(
        "int", "FORT_SCOPE_INTEGER32", "integer(c_int)"
    ),
    ScalarType.REAL: TypeNames("double", "FORT_SCOPE_REAL64", "real(c_double)"),
    ScalarType.REAL32: TypeNames("float", "FORT_SCOPE_REAL32", "real(c_float)"),
    ScalarType.LOGICAL: TypeNames(
        "bool", "FORT_SCOPE_LOGICAL", "logical(c_bool)"
    ),
}


def cpp_type(symbol: Symbol) -> str:
    return TYPE_NAMES[symbol.dtype].cpp


def cpp_declaration(argument: AbiArgument) -> str:
    """The parameter of a kernel or a host worker that takes the argument."""
    if argument.dimension is not None:
        return f"std::size_t {argument.name}"
    if argument.symbol.rank:
        const = "const " if argument.symbol.intent == "in" else ""
        return (
            f"{const}{cpp_type(argument.symbol)}* __restrict__ {argument.name}"
        )
    return f"{cpp_type(argument.symbol)} {argument.name}"


def wide_iterator_name(symbol: Symbol) -> str:
    return f"fort_internal_wide{symbol.id}"


# The C operators of the Fortran ones that C spells differently, and the binary operators of C++ code.
C_OPERATORS = {
    ".and.": "&&",
    ".or.": "||",
    ".eqv.": "==",
    ".neqv.": "!=",
    "/=": "!=",
}
_C_BINARY = frozenset(
    {"+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=", "&&", "||"}
)
# The intrinsics that ``runtime/numeric.hpp`` implements; NOT is its ``complement``, as C++ reserves the word.
_NUMERIC_HELPERS = frozenset(
    {
        "min",
        "max",
        "mod",
        "modulo",
        "sign",
        "dim",
        "merge",
        "nint",
        "floor",
        "ceiling",
        "btest",
        "ibset",
        "ibclr",
        "iand",
        "ior",
        "ieor",
        "not",
        "ishft",
    }
)


def _wide_literal(value: str) -> str:
    """An INTEGER literal as a ``long long``. Signed literals can occur in manually constructed IR: parentheses keep
    a surrounding unary minus from becoming C++ decrement."""
    number = integer_literal(value)
    return f"({number}LL)" if number < 0 else f"{number}LL"


def render_wide_condition(expression: Expr) -> str:
    """Render an integer/boolean assumption expression with 64-bit signed arithmetic to avoid 32-bit overflow."""
    if isinstance(expression, Literal):
        if expression.dtype is ScalarType.INTEGER:
            return _wide_literal(expression.value)
        return render_expression(expression)
    if isinstance(expression, (Reference, Size, ArrayAccess)):
        return f"static_cast<long long>({render_expression(expression)})"
    if isinstance(expression, Unary):
        operator = (
            "!" if expression.operator == ".not." else expression.operator
        )
        return f"({operator}({render_wide_condition(expression.operand)}))"
    if isinstance(expression, Binary):
        operator = C_OPERATORS.get(expression.operator, expression.operator)
        if operator in _C_BINARY:
            return f"({render_wide_condition(expression.left)} {operator} {render_wide_condition(expression.right)})"
    return f"static_cast<long long>({render_expression(expression)})"


def query_expression(expression: Expr) -> str:
    """Exact integer arithmetic for the bounds of a section that the footprints hold (``offload::Wide``)."""
    if isinstance(expression, Literal):
        return f"offload::Wide({integer_literal(expression.value)}LL)"
    if isinstance(expression, Reference):
        return f"offload::Wide({expression.symbol.cpp_name})"
    if isinstance(expression, Size):
        return f"offload::Wide({dimension_name(expression.symbol, expression.dimension)})"
    if isinstance(expression, Unary):
        return f"({expression.operator}{query_expression(expression.operand)})"
    if isinstance(expression, Binary):
        left, right = (
            query_expression(expression.left),
            query_expression(expression.right),
        )
        if expression.operator == "/":
            return f"offload::quotient({left}, {right})"
        return f"({left} {expression.operator} {right})"
    if isinstance(expression, IntrinsicCall) and expression.name.lower() in {
        "min",
        "max",
    }:
        name = (
            "offload::least"
            if expression.name.lower() == "min"
            else "offload::greatest"
        )
        return f"{name}({{{', '.join(query_expression(v) for v in expression.arguments)}}})"
    raise ValueError(f"Unsafe cost expression: {expression!r}")


def _wide_expression(expression: Expr, addressing: RegionAddressing) -> str:
    """Render a proved subscript in one signed wide type, preserving its tree."""
    if (
        isinstance(expression, Literal)
        and expression.dtype is ScalarType.INTEGER
    ):
        return _wide_literal(expression.value)
    if (
        isinstance(expression, Reference)
        and expression.symbol in addressing.wide_iterators
    ):
        return wide_iterator_name(expression.symbol)
    if isinstance(expression, (Reference, Size, ArrayAccess)):
        # SIZE conversions and integer loads retain their source value type.
        # Nested array subscripts can independently consume their own decisions.
        return f"static_cast<long long>({render_expression(expression, addressing=addressing)})"
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        return f"({expression.operator}{_wide_expression(expression.operand, addressing)})"
    if isinstance(expression, Binary) and expression.operator in {
        "+",
        "-",
        "*",
        "/",
    }:
        left = _wide_expression(expression.left, addressing)
        right = _wide_expression(expression.right, addressing)
        return f"({left} {expression.operator} {right})"
    if (
        isinstance(expression, IntrinsicCall)
        and expression.dtype is ScalarType.INTEGER
    ):
        names = {"min": "minimum", "max": "maximum", "abs": "absolute"}
        name = names.get(expression.name.lower())
        if name is not None:
            arguments = ", ".join(
                _wide_expression(argument, addressing)
                for argument in expression.arguments
            )
            return f"::generated_kernels::numeric::{name}({arguments})"
    raise TypeError(
        f"Unsupported proved-wide subscript: {type(expression).__name__}"
    )


def _render_subscript(
    expression: Expr, addressing: RegionAddressing | None
) -> str:
    if addressing is not None and any(
        decision.expression == expression and decision.mode == "wide"
        for decision in addressing.decisions
    ):
        return _wide_expression(expression, addressing)
    return render_expression(expression, addressing=addressing)


def render_expression(
    expression: Expr, *, addressing: RegionAddressing | None = None
) -> str:
    if isinstance(expression, Literal):
        if expression.dtype is ScalarType.LOGICAL:
            return (
                "true"
                if expression.value.lower() in {".true.", "true"}
                else "false"
            )
        if expression.dtype is ScalarType.INTEGER:
            # Fortran integer literals are decimal even with leading zeros.
            value = integer_literal(expression.value)
            return integer_text(value)
        # The frontend normalizes literals; accepting Fortran exponent spelling
        # here also makes standalone construction of the public IR convenient.
        value = (
            expression.value.split("_", 1)[0]
            .replace("d", "e")
            .replace("D", "e")
        )
        return value + "f" if expression.dtype is ScalarType.REAL32 else value
    if isinstance(expression, Reference):
        return expression.symbol.cpp_name
    if isinstance(expression, Size):
        return f"static_cast<int>({dimension_name(expression.symbol, expression.dimension)})"
    if isinstance(expression, ArrayAccess):
        values = [
            _render_subscript(index, addressing) for index in expression.indices
        ]
        values.extend(
            dimension_name(expression.symbol, dim)
            for dim in range(1, expression.symbol.rank + 1)
        )
        return f"{expression.symbol.cpp_name}[F_IDX({', '.join(values)})]"
    if isinstance(expression, IntrinsicCall):
        intrinsic = expression.name.lower()
        arguments = [
            render_expression(arg, addressing=addressing)
            for arg in expression.arguments
        ]
        if intrinsic in {"real", "int", "dble"}:
            return f"static_cast<{TYPE_NAMES[expression.dtype].cpp}>({arguments[0]})"
        if intrinsic in _NUMERIC_HELPERS:
            name = {
                "min": "minimum",
                "max": "maximum",
                "not": "complement",
            }.get(intrinsic, intrinsic)
            first = expression.arguments[0]
            while isinstance(first, Unary) and first.operator in {"+", "-"}:
                first = first.operand
            if (
                intrinsic in {"min", "max"}
                and len(expression.arguments) == 2
                and expression.dtype in {ScalarType.REAL, ScalarType.REAL32}
                and isinstance(first, Literal)
            ):
                name += "_constant_first"
            if intrinsic in {"nint", "floor", "ceiling"}:
                arguments = arguments[:1]
            return (
                f"::generated_kernels::numeric::{name}({', '.join(arguments)})"
            )
        if intrinsic == "abs":
            name = "abs" if expression.dtype is ScalarType.INTEGER else "fabs"
        elif intrinsic in REAL_MATH or intrinsic in {"atan2", "pow", "hypot"}:
            name = intrinsic
        else:
            raise CompilationError(
                f"unsupported emission intrinsic: {intrinsic}"
            )
        if expression.dtype is ScalarType.REAL32:
            name += "f"
        return f"::{name}({', '.join(arguments)})"
    if isinstance(expression, Unary):
        operator = (
            "!" if expression.operator == ".not." else expression.operator
        )
        return f"({operator}({render_expression(expression.operand, addressing=addressing)}))"
    if isinstance(expression, Binary):
        operator = C_OPERATORS.get(expression.operator, expression.operator)
        if operator not in _C_BINARY:
            raise CompilationError(
                f"unsupported emission operator: {expression.operator}"
            )
        divide = (
            operator == "/"
            and referenced_symbols(expression.right)
            and expression_type(expression, None)
            in {ScalarType.REAL, ScalarType.REAL32}
        )
        left = render_expression(expression.left, addressing=addressing)
        right = render_expression(expression.right, addressing=addressing)
        return (
            f"::generated_kernels::numeric::divide({left}, {right})"
            if divide
            else f"({left} {operator} {right})"
        )
    raise CompilationError(
        f"unsupported IR expression: {type(expression).__name__}"
    )


def render_assignment(
    assignment: Assignment, *, addressing: RegionAddressing | None = None
) -> str:
    return (
        f"{render_expression(assignment.target, addressing=addressing)} = "
        f"{render_expression(assignment.value, addressing=addressing)};"
    )


def indent(lines: Sequence[str], depth: int = 1) -> list[str]:
    return ["    " * depth + line if line else "" for line in lines]
