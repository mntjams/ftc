"""Deterministic locality schedules for already-proved parallel regions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

from compiler.analysis.dependence import Affine, affine_expression, value_name
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    If,
    Loop,
    ParallelRegion,
    Reference,
    RegionSchedule,
    Unary,
    referenced_symbols,
    walk_expr,
)
from compiler.ir.integers import constant_integer
from compiler.ir.nodes import read_expressions, walk_statements

if TYPE_CHECKING:
    from collections.abc import Mapping

    from compiler.driver.options import CompilerOptions
    from compiler.ir import Block, ExecutionPlan, Expr, Symbol


def _coefficient(expression: Expr, iterator: Symbol) -> int | None:
    """Return a known affine coefficient, withholding credit for unknown accesses."""
    if iterator not in referenced_symbols(expression):
        return 0
    if isinstance(expression, Reference):
        return 1
    if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
        operand = _coefficient(expression.operand, iterator)
        return (
            None
            if operand is None
            else operand * (1 if expression.operator == "+" else -1)
        )
    if isinstance(expression, Binary):
        if expression.operator in {"+", "-"}:
            left, right = (
                _coefficient(expression.left, iterator),
                _coefficient(expression.right, iterator),
            )
            if left is not None and right is not None:
                return (
                    left + right if expression.operator == "+" else left - right
                )
        if expression.operator == "*":
            for constant, value in (
                (expression.left, expression.right),
                (expression.right, expression.left),
            ):
                factor = constant_integer(constant)
                coefficient = _coefficient(value, iterator)
                if factor is not None and coefficient is not None:
                    return factor * coefficient
        if expression.operator == "/":
            denominator = constant_integer(expression.right)
            numerator = _coefficient(expression.left, iterator)
            if denominator in {-1, 1} and numerator is not None:
                return numerator * denominator
    return None


def _accesses(block: Block) -> Iterator[tuple[ArrayAccess, int]]:
    """Every array access of the block with its weight: a written element counts twice, a read one once."""
    for statement in walk_statements(block):
        if isinstance(statement, Assignment) and isinstance(
            statement.target, ArrayAccess
        ):
            yield statement.target, 2
        yield from (
            (node, 1)
            for expression in read_expressions(statement)
            for node in walk_expr(expression)
            if isinstance(node, ArrayAccess)
        )


def _axis_scores(region: ParallelRegion) -> tuple[tuple[int, ...], ...]:
    accesses = tuple(_accesses(region.body))
    rank = max((access.symbol.rank for access, _ in accesses), default=0)
    scores: list[tuple[int, ...]] = []
    for loop in region.loops:
        score = [0] * rank
        stride = constant_integer(loop.step_expression())
        if stride in {-1, 1}:
            for access, weight in accesses:
                coefficients = tuple(
                    _coefficient(index, loop.iterator)
                    for index in access.indices
                )
                varying = [
                    index
                    for index, coefficient in enumerate(coefficients)
                    if coefficient != 0
                ]
                if len(varying) == 1 and coefficients[varying[0]] in {-1, 1}:
                    score[varying[0]] += weight
        scores.append(tuple(score))
    return tuple(scores)


# How far a compact stencil reaches along a loop, at most: the four elements between the ends of a fourth-order
# difference. What an iteration shares with its neighbours along such a loop is at hand in whatever order the
# loops run; ELMM's kernels of that kind ran 2% slower with that loop moved up (RTX 3060 Ti, planes of 256x256).
_COMPACT_REACH = 4


class _Span(NamedTuple):
    """A subscript as the loops and the values of the start give it: what it adds up, but for a whole number
    that lies between two bounds."""

    terms: tuple[tuple[str, int], ...]
    lowest: int
    highest: int


def _reaches(region: ParallelRegion) -> tuple[int, ...]:
    """How far apart along each loop the elements of one array lie that one iteration uses, at most.

    ``u(i, j, k-3)`` and ``u(i, j, k+3)`` are six apart along the loop over
    ``k``, and so are the elements that a loop inside the iteration reads from
    ``k-3`` to ``k+3``. An iteration uses again what the iterations before it
    along such a loop brought in, if those ran shortly before.
    """
    axes = {loop.iterator: f"a{axis}" for axis, loop in enumerate(region.loops)}
    found: dict[tuple[object, ...], list[int]] = {}

    def span(expression: Expr, inner: Mapping[Symbol, _Span]) -> _Span | None:
        symbols = referenced_symbols(expression)
        form = affine_expression(
            expression,
            {symbol: Affine.variable(value_name(symbol)) for symbol in symbols},
            {
                symbol: Affine.variable(axes.get(symbol, f"s{symbol.id}"))
                for symbol in symbols
                if symbol in axes or symbol in inner
            },
        )
        if form is None:
            return None
        value = Affine(0, form.terms)
        lowest = highest = form.constant
        for symbol, counted in inner.items():
            coefficient = dict(form.terms).get(f"s{symbol.id}", 0)
            if coefficient not in {-1, 0, 1}:
                return None
            if coefficient:
                value = value.add(
                    Affine(0, ((f"s{symbol.id}", -coefficient),))
                ).add(Affine(0, counted.terms).scale(coefficient))
                lowest += (
                    counted.lowest if coefficient > 0 else -counted.highest
                )
                highest += (
                    counted.highest if coefficient > 0 else -counted.lowest
                )
        return _Span(value.terms, lowest, highest)

    def note(expression: Expr, inner: Mapping[Symbol, _Span]) -> None:
        for node in walk_expr(expression):
            for dimension, index in enumerate(
                node.indices if isinstance(node, ArrayAccess) else ()
            ):
                value = span(index, inner)
                for name, coefficient in (
                    value.terms if value is not None else ()
                ):
                    if name in axes.values() and coefficient in {-1, 1}:
                        assert value is not None
                        rest = tuple(
                            term for term in value.terms if term[0] != name
                        )
                        ends = found.setdefault(
                            (node.symbol, dimension, name, coefficient, rest),
                            [value.lowest, value.highest],
                        )
                        ends[0], ends[1] = (
                            min(ends[0], value.lowest),
                            max(ends[1], value.highest),
                        )

    def visit(block: Block, inner: Mapping[Symbol, _Span]) -> None:
        for statement in block.statements:
            if isinstance(statement, Assignment):
                note(statement.target, inner)
                note(statement.value, inner)
            elif isinstance(statement, If):
                note(statement.condition, inner)
                visit(statement.then_body, inner)
                visit(statement.else_body, inner)
            elif isinstance(statement, Loop):
                for expression in statement.header_expressions():
                    note(expression, inner)
                first, last = (
                    span(statement.lower, inner),
                    span(statement.upper, inner),
                )
                counted = dict(inner)
                counted.pop(statement.iterator, None)
                # A loop inside the iteration that counts by one between bounds that differ by a number.
                if (
                    first is not None
                    and last is not None
                    and first.terms == last.terms
                    and constant_integer(statement.step_expression()) == 1
                ):
                    counted[statement.iterator] = _Span(
                        first.terms, first.lowest, last.highest
                    )
                visit(statement.body, counted)

    visit(region.body, {})
    return tuple(
        max(
            (
                ends[1] - ends[0]
                for key, ends in found.items()
                if key[2] == name
            ),
            default=0,
        )
        for name in axes.values()
    )


def schedule_plan(
    plan: ExecutionPlan, *, options: CompilerOptions
) -> ExecutionPlan:
    """Attach schedules without changing source loops or their bound evaluation order.

    The loop that walks the arrays along their first dimension runs fastest,
    so that threads next to each other use elements next to each other. The
    others keep the order of the dimensions they walk, unless an iteration
    reaches further along one of them than a compact stencil does: that loop
    comes first of them, the furthest-reaching before the others. What an
    iteration shares with its neighbours along such a loop is many planes of
    the arrays in the order of the dimensions, more than stay at hand, and a
    few lines in this one.
    """

    def schedule(region: ParallelRegion) -> tuple[ParallelRegion, tuple[str]]:
        scores = _axis_scores(region)
        reaches = _reaches(region)
        axes = tuple(reversed(range(len(region.loops))))
        if options.resolved_schedule == "auto":
            axes = tuple(
                sorted(
                    axes, key=lambda axis: (scores[axis], axis), reverse=True
                )
            )
            axes = (
                *axes[:1],
                *sorted(
                    axes[1:],
                    key=lambda axis: max(reaches[axis], _COMPACT_REACH),
                    reverse=True,
                ),
            )
        order = ",".join(region.loops[axis].iterator.name for axis in axes)
        report = (
            f"region {region.id}: {options.resolved_schedule} schedule fastest-first [{order}], "
            f"locality scores={scores}, reaches={reaches}, tiles=none"
        )
        return replace(region, schedule=RegionSchedule(axes)), (report,)

    return plan.map_regions(schedule)
