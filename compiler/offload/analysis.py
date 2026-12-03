"""Physical footprints of the regions of an already-proved plan.

This module never uses dependence-report coordinates as memory addresses: the
dependence proof may replace nonlinear subscripts with injective surrogates.
Unknown physical accesses select whole-array transfers, not a legality failure.

Boxes have inclusive *logical* indices: the elements that the region's loops
reach. Emitters must check that those loops have iterations before evaluating a
box, preserve elements in every downloaded write box, and check arithmetic and
actual array bounds before using a section. Conditional stores give
conservative boxes: uploading the write boxes preserves holes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import NamedTuple

from compiler.analysis.dependence import (
    Affine,
    affine_expression,
    resolve_definitions,
    size_name,
    value_name,
)
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    Expr,
    If,
    IntrinsicCall,
    Literal,
    Loop,
    ParallelRegion,
    Reference,
    ScalarType,
    Size,
    Statement,
    Symbol,
    Unary,
    block_writes,
    referenced_symbols,
    walk_expr,
)
from compiler.ir.integers import constant_integer, integer_of
from compiler.ir.nodes import read_expressions, walk_statements


@dataclass(frozen=True)
class Box:
    lower: tuple[Expr, ...]
    upper: tuple[Expr, ...]


@dataclass(frozen=True)
class Footprint:
    symbol: Symbol
    reads: tuple[Box, ...] = ()
    writes: tuple[Box, ...] = ()
    full_read: bool = False
    full_write: bool = False
    exact: bool = True


@dataclass(frozen=True)
class Unit:
    region: ParallelRegion
    footprints: tuple[Footprint, ...]


def _constant(expression: Expr) -> int | None:
    try:
        return constant_integer(expression)
    except CompilationError:
        return None


def _add(left: Expr, right: Expr) -> Expr:
    a, b = _constant(left), _constant(right)
    if a is not None and b is not None:
        return integer_of(a + b)
    if a == 0:
        return right
    if b == 0:
        return left
    return Binary("+", left, right)


def _scale(expression: Expr, value: int) -> Expr:
    constant = _constant(expression)
    if constant is not None:
        return integer_of(constant * value)
    if value == 0:
        return integer_of(0)
    if value == 1:
        return expression
    if value == -1:
        return Unary("-", expression)
    return Binary("*", integer_of(value), expression)


def _safe_query(expression: Expr, parameters: frozenset[Symbol]) -> bool:
    """Total arithmetic after descriptor guards; emitter checks numeric range.

    Division requires a positive INTEGER constant denominator. Array accesses, local scalar
    state, and model inquiries with unevaluated operands are not hoisted.
    """
    if isinstance(expression, Literal):
        return (
            expression.dtype is ScalarType.INTEGER
            and _constant(expression) is not None
        )
    if isinstance(expression, Reference):
        symbol = expression.symbol
        return (
            symbol in parameters
            and not symbol.rank
            and symbol.dtype is ScalarType.INTEGER
        )
    if isinstance(expression, Size):
        return (
            expression.symbol in parameters
            and 1 <= expression.dimension <= expression.symbol.rank
        )
    if isinstance(expression, Unary):
        return expression.operator in {"+", "-"} and _safe_query(
            expression.operand, parameters
        )
    if isinstance(expression, Binary):
        if expression.operator == "/":
            denominator = _constant(expression.right)
            return (
                denominator is not None
                and denominator > 0
                and _safe_query(expression.left, parameters)
            )
        return expression.operator in {"+", "-", "*"} and all(
            _safe_query(value, parameters)
            for value in (expression.left, expression.right)
        )
    return (
        isinstance(expression, IntrinsicCall)
        and expression.name.lower() in {"min", "max"}
        and expression.dtype is ScalarType.INTEGER
        and all(
            _safe_query(value, parameters) for value in expression.arguments
        )
    )


def _canonical(expression: Expr, parameters: frozenset[Symbol]) -> Expr:
    """Reuse compiler affine arithmetic to compare invariant offsets reliably."""
    environment = {
        symbol: Affine.variable(value_name(symbol))
        for symbol in parameters
        if not symbol.rank and symbol.dtype is ScalarType.INTEGER
    }
    atoms: dict[str, Expr] = {
        value_name(symbol): Reference(symbol) for symbol in environment
    }
    for symbol in parameters:
        for dimension in range(1, symbol.rank + 1):
            atoms[size_name(symbol, dimension)] = Size(symbol, dimension)
    value = affine_expression(expression, environment, {})
    if value is None:
        return expression
    result: Expr = integer_of(value.constant)
    for name, coefficient in value.terms:
        result = _add(result, _scale(atoms[name], coefficient))
    return result


class _IndexTerms(NamedTuple):
    """A subscript as a sum of loop variables with integer coefficients and an offset that no loop changes."""

    # The coefficient of each loop variable, by the number of its loop.
    coefficients: dict[int, int]
    offset: Expr


def _index_terms(
    expression: Expr,
    iterators: Mapping[Symbol, int],
    parameters: frozenset[Symbol],
) -> _IndexTerms | None:
    """Extract physical iterator coefficients, retaining invariant offsets."""
    if _safe_query(expression, parameters):
        return _IndexTerms({}, _canonical(expression, parameters))
    if isinstance(expression, Reference) and expression.symbol in iterators:
        return _IndexTerms({iterators[expression.symbol]: 1}, integer_of(0))
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        value = _index_terms(expression.operand, iterators, parameters)
        if value is not None:
            sign = -1 if expression.operator == "-" else 1
            return _IndexTerms(
                {
                    axis: sign * coefficient
                    for axis, coefficient in value.coefficients.items()
                },
                _scale(value.offset, sign),
            )
    if isinstance(expression, Binary) and expression.operator in {
        "+",
        "-",
        "*",
    }:
        left = _index_terms(expression.left, iterators, parameters)
        right = _index_terms(expression.right, iterators, parameters)
        if left is None or right is None:
            return None
        if expression.operator == "*":
            for scalar, value in (
                (expression.left, right),
                (expression.right, left),
            ):
                factor = _constant(scalar)
                if factor is not None:
                    return _IndexTerms(
                        {
                            axis: factor * coefficient
                            for axis, coefficient in value.coefficients.items()
                            if factor * coefficient
                        },
                        _scale(value.offset, factor),
                    )
            return None
        sign = -1 if expression.operator == "-" else 1
        coefficients = dict(left.coefficients)
        for axis, coefficient in right.coefficients.items():
            coefficients[axis] = coefficients.get(axis, 0) + sign * coefficient
        return _IndexTerms(
            {
                axis: coefficient
                for axis, coefficient in coefficients.items()
                if coefficient
            },
            _canonical(
                _add(left.offset, _scale(right.offset, sign)), parameters
            ),
        )
    return None


def _access_box(
    access: ArrayAccess, loops: Sequence[Loop], parameters: frozenset[Symbol]
) -> Box | None:
    iterators = {loop.iterator: axis for axis, loop in enumerate(loops)}
    lower, upper, used_axes = list[Expr](), list[Expr](), set[int]()
    for expression in access.indices:
        value = _index_terms(expression, iterators, parameters)
        if value is None or len(value.coefficients) > 1:
            return None
        coefficients, offset = value
        if not coefficients:
            lo = hi = offset
        else:
            ((axis, coefficient),) = coefficients.items()
            if abs(coefficient) != 1 or axis in used_axes:
                return None
            used_axes.add(axis)
            loop = loops[axis]
            stride = _constant(loop.step_expression())
            if stride not in {-1, 1}:
                return None
            first, last = (
                (loop.lower, loop.upper)
                if stride == 1
                else (loop.upper, loop.lower)
            )
            if not (
                _safe_query(first, parameters) and _safe_query(last, parameters)
            ):
                return None
            lo, hi = (first, last) if coefficient == 1 else (last, first)
            lo = _canonical(_add(_scale(lo, coefficient), offset), parameters)
            hi = _canonical(_add(_scale(hi, coefficient), offset), parameters)
            if not (
                _safe_query(lo, parameters) and _safe_query(hi, parameters)
            ):
                return None
        lower.append(lo)
        upper.append(hi)
    return Box(tuple(lower), tuple(upper))


def _merge_footprints(footprints: Iterable[Footprint]) -> tuple[Footprint, ...]:
    """One footprint for each array, in the order of the arrays' ids; boxes of the same bounds are one."""
    by_symbol: dict[Symbol, list[Footprint]] = {}
    for footprint in footprints:
        by_symbol.setdefault(footprint.symbol, []).append(footprint)
    return tuple(
        Footprint(
            symbol,
            tuple(
                dict.fromkeys(box for value in values for box in value.reads)
            ),
            tuple(
                dict.fromkeys(box for value in values for box in value.writes)
            ),
            any(value.full_read for value in values),
            any(value.full_write for value in values),
            all(value.exact for value in values),
        )
        for symbol, values in sorted(
            by_symbol.items(), key=lambda value: value[0].id
        )
    )


def _unit_footprints(
    region: ParallelRegion, parameters: frozenset[Symbol]
) -> Unit:
    """The region with the footprints of the arrays it reads and writes."""
    accesses: list[Footprint] = []
    # A same-point read after an unconditional assignment in this iteration
    # consumes the value just produced by the kernel, not an incoming replica.
    # Keep exact expressions, not bounding boxes: reversed/shifted accesses can
    # cover the same rectangle while reading different iteration values.
    defined_points: list[ArrayAccess] = []

    def record(
        access: ArrayAccess,
        kind: str,
        definitions: Mapping[Symbol, Expr],
        conditional: bool,
        unknown: bool,
    ) -> None:
        access = resolve_definitions(access, definitions)
        box = None if unknown else _access_box(access, region.loops, parameters)
        is_read = kind == "read"
        if (
            is_read
            and not conditional
            and not unknown
            and box
            and access in defined_points
        ):
            return
        accesses.append(
            Footprint(
                symbol=access.symbol,
                reads=(box,) if is_read and box else (),
                writes=(box,) if not is_read and box else (),
                full_read=is_read and box is None,
                full_write=not is_read and box is None,
                exact=box is not None and not conditional,
            )
        )
        if (
            not is_read
            and not conditional
            and not unknown
            and box
            and access not in defined_points
        ):
            defined_points.append(access)

    def reads(
        expression: Expr,
        definitions: Mapping[Symbol, Expr],
        conditional: bool,
        unknown: bool,
    ) -> None:
        for node in walk_expr(expression):
            if isinstance(node, ArrayAccess):
                record(node, "read", definitions, conditional, unknown)

    def visit(
        block: Block,
        definitions: Mapping[Symbol, Expr],
        conditional: bool = False,
        unknown: bool = False,
    ) -> dict[Symbol, Expr]:
        definitions = dict(definitions)
        for statement in block.statements:
            if isinstance(statement, Assignment):
                reads(statement.value, definitions, conditional, unknown)
                if isinstance(statement.target, ArrayAccess):
                    for expression in statement.target.indices:
                        reads(expression, definitions, conditional, unknown)
                    record(
                        statement.target,
                        "write",
                        definitions,
                        conditional,
                        unknown,
                    )
                else:
                    symbol = statement.target.symbol
                    # Retire only points whose resolved coordinates depend on
                    # the changed scalar. Unrelated numerical temporaries do
                    # not erase an earlier same-iteration array definition.
                    defined_points[:] = [
                        point
                        for point in defined_points
                        if symbol not in referenced_symbols(point)
                    ]
                    value = resolve_definitions(statement.value, definitions)
                    # Only scalar integer expressions can affect physical maps.
                    if (
                        symbol.dtype is ScalarType.INTEGER
                        and _index_terms(
                            value,
                            {
                                loop.iterator: axis
                                for axis, loop in enumerate(region.loops)
                            },
                            parameters,
                        )
                        is not None
                    ):
                        definitions[symbol] = value
                    else:
                        definitions.pop(symbol, None)
            elif isinstance(statement, If):
                defined_points.clear()
                reads(statement.condition, definitions, conditional, unknown)
                visit(statement.then_body, definitions, True, unknown)
                visit(statement.else_body, definitions, True, unknown)
                for symbol in block_writes(statement.then_body) | block_writes(
                    statement.else_body
                ):
                    definitions.pop(symbol, None)
                defined_points.clear()
            else:
                defined_points.clear()
                for expression in statement.header_expressions():
                    reads(expression, definitions, conditional, True)
                visit(statement.body, definitions, conditional, True)
                for symbol in block_writes(Block((statement,))):
                    definitions.pop(symbol, None)
                defined_points.clear()
        return definitions

    visit(region.body, {})
    return Unit(region, _merge_footprints(accesses))


def protected_scalar_inputs(
    region: ParallelRegion, parameters: frozenset[Symbol]
) -> set[Symbol]:
    """Find inputs the numerical value ABI would read before native control.

    Positive queries imply an active mapped domain, so its headers and straight
    body statements must already require their inputs. IF branches and retained
    loop bodies may never execute; their exclusive inputs must remain behind the
    original native guards. This intentionally avoids reasoning about predicates
    or proving that a retained loop executes at least once.
    """

    def inputs(statements: Iterable[Statement]) -> set[Symbol]:
        return {
            node.symbol
            for statement in statements
            for expression in read_expressions(statement)
            for node in walk_expr(expression)
            if isinstance(node, Reference)
            and node.symbol in parameters
            and not node.symbol.rank
        }

    top = region.body.statements
    # The statements inside the IF branches and loops of the top level: each walk starts at its top statement.
    nested = [
        inner
        for statement in top
        for inner in islice(walk_statements(Block((statement,))), 1, None)
    ]
    return {
        symbol
        for symbol in inputs(nested) - inputs((*region.loops, *top))
        if not symbol.by_value
    }
