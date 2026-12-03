"""Deterministic locality schedules for already-proved parallel regions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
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


def schedule_plan(
    plan: ExecutionPlan, *, options: CompilerOptions
) -> ExecutionPlan:
    """Attach schedules without changing source loops or their bound evaluation order."""

    def schedule(region: ParallelRegion) -> tuple[ParallelRegion, tuple[str]]:
        scores = _axis_scores(region)
        axes = tuple(reversed(range(len(region.loops))))
        if options.resolved_schedule == "auto":
            axes = tuple(
                sorted(
                    axes, key=lambda axis: (scores[axis], axis), reverse=True
                )
            )
        order = ",".join(region.loops[axis].iterator.name for axis in axes)
        report = (
            f"region {region.id}: {options.resolved_schedule} schedule fastest-first [{order}], "
            f"locality scores={scores}, tiles=none"
        )
        return replace(region, schedule=RegionSchedule(axes)), (report,)

    return plan.map_regions(schedule)
