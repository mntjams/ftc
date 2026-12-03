"""Attach checked addressing decisions without modifying source expressions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from operator import attrgetter
from typing import TYPE_CHECKING

from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    Expr,
    If,
    IntrinsicCall,
    ParallelRegion,
    Reference,
    RegionAddressing,
    SubscriptDecision,
    Symbol,
    Unary,
    walk_expr,
)
from compiler.ir.nodes import format_expr, walk_statements

from .ranges import iterator_range, prove_range

if TYPE_CHECKING:
    from compiler.driver.options import CompilerOptions
    from compiler.ir import ExecutionPlan

# How the reports write a symbol: by its name in the source.
_SOURCE_NAME = attrgetter("name")


def _body_subscripts(block: Block) -> Iterator[Expr]:
    """The subscripts of the block's array accesses in source order: those of targets, values and conditions.
    Sequential loop headers keep their source lowering, accesses included, and give none."""
    for statement in walk_statements(block):
        if isinstance(statement, Assignment):
            expressions: tuple[Expr, ...] = (statement.target, statement.value)
        else:
            expressions = (
                (statement.condition,) if isinstance(statement, If) else ()
            )
        for expression in expressions:
            for node in walk_expr(expression):
                if isinstance(node, ArrayAccess):
                    yield from node.indices


def _mapped_references(expression: Expr, mapped: set[Symbol]) -> set[Symbol]:
    if isinstance(expression, Reference):
        return {expression.symbol} & mapped
    if isinstance(expression, Unary):
        return _mapped_references(expression.operand, mapped)
    if isinstance(expression, Binary):
        return _mapped_references(expression.left, mapped) | _mapped_references(
            expression.right, mapped
        )
    if isinstance(expression, IntrinsicCall):
        return set[Symbol]().union(
            *(
                _mapped_references(argument, mapped)
                for argument in expression.arguments
            )
        )
    # An array load is one source-width value. Its subscripts are separate sites.
    return set()


def _region_addressing(
    region: ParallelRegion, *, enabled: bool
) -> RegionAddressing:
    ranges = tuple(
        (loop.iterator, iterator_range(loop)) for loop in region.loops
    )
    environment = dict(ranges)
    mapped = set(environment)
    body = region.body
    # Facts are uniform across a region: only mapped iterators are refined. Equal
    # expressions can share decisions without conflating scalar lifetimes.
    occurrences = Counter(_body_subscripts(body))
    decisions: list[SubscriptDecision] = []
    wide_iterators: set[Symbol] = set()
    for expression, count in occurrences.items():
        proof = prove_range(expression, environment)
        references = _mapped_references(expression, mapped)
        mode = "source"
        reason = proof.reason
        if not enabled:
            reason = "source indexing requested"
        elif not references:
            reason = "no mapped iterator in subscript arithmetic"
        elif proof.interval is not None:
            mode = "wide"
            wide_iterators.update(references)
        decisions.append(
            SubscriptDecision(expression, mode, proof.interval, reason, count)
        )
    return RegionAddressing(
        tuple(decisions),
        ranges,
        tuple(
            loop.iterator
            for loop in region.loops
            if loop.iterator in wide_iterators
        ),
    )


def plan_addressing(
    plan: ExecutionPlan, *, options: CompilerOptions
) -> ExecutionPlan:
    """Select wide-safe subscripts after scheduling, retaining all source IR."""

    def address(region: ParallelRegion) -> tuple[ParallelRegion, list[str]]:
        addressing = _region_addressing(
            region, enabled=options.resolved_indexing == "auto"
        )
        total = sum(decision.occurrences for decision in addressing.decisions)
        wide = sum(
            decision.occurrences
            for decision in addressing.decisions
            if decision.mode == "wide"
        )
        reports = [
            f"region {region.id}: {options.resolved_indexing} indexing, {wide}/{total} subscripts widened"
        ]
        for decision in addressing.decisions:
            interval = decision.interval
            bounds = (
                f" [{interval.lower}, {interval.upper}]"
                if interval is not None
                else ""
            )
            reports.append(
                f"  {format_expr(decision.expression, _SOURCE_NAME)}: {decision.mode}{bounds}; {decision.reason} "
                f"({decision.occurrences} occurrence(s))"
            )
        return replace(region, addressing=addressing), reports

    return plan.map_regions(address)
