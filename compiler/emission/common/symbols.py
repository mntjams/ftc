"""Identify host storage and device captures in an execution plan."""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.ir import (
    ConditionalRegion,
    FunctionIR,
    HostBlock,
    ParallelRegion,
    Symbol,
    block_reads,
    block_writes,
    referenced_symbols,
)

if TYPE_CHECKING:
    from compiler.ir import ExecutionPlan


def host_symbols(
    function: FunctionIR, plan: ExecutionPlan
) -> tuple[Symbol, ...]:
    """Only locals used by host blocks or captured by a launch need host storage."""
    used: set[Symbol] = set()
    for step in plan.steps:
        if isinstance(step, ParallelRegion):
            for loop in step.loops:
                for expression in loop.header_expressions():
                    used.update(referenced_symbols(expression))
            used.update(
                symbol for symbol in step.captured_symbols if not symbol.rank
            )
        elif isinstance(step, ConditionalRegion):
            used.update(referenced_symbols(step.condition))
            used.update(host_symbols(function, step.then_plan))
            used.update(host_symbols(function, step.else_plan))
        elif isinstance(step, HostBlock):
            for assignment in step.assignments:
                used.update(referenced_symbols(assignment.value))
                used.update(referenced_symbols(assignment.target))
        else:
            raise TypeError(f"Unknown execution step: {type(step).__name__}")
    return tuple(
        symbol
        for symbol in function.symbols
        if symbol in used and not symbol.parameter
    )


def region_symbols(region: ParallelRegion) -> tuple[Symbol, ...]:
    """What the region's kernel takes: every symbol its body names that is not its own."""
    used = (
        set(region.captured_symbols)
        | block_reads(region.body)
        | block_writes(region.body)
    )
    # Mapped bounds and strides are captured as separate scalar snapshots. Their
    # source expressions need not be evaluated again in the device kernel.
    used.difference_update(region.private_symbols)
    used.difference_update(loop.iterator for loop in region.loops)
    return tuple(sorted(used, key=lambda symbol: symbol.id))
