"""Check schedule selection and execute emitted coordinate maps without a GPU."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from compiler.driver.options import CompilerOptions
from compiler.emission.common.resources import read_common_header
from compiler.emission.common.schedules import checked_product
from compiler.emission.cuda.kernels import generate_kernel, generate_launch
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    ConditionalRegion,
    ExecutionPlan,
    FunctionIR,
    Literal,
    Loop,
    ParallelRegion,
    Reference,
    RegionReport,
    ScalarType,
    SourceLocation,
    Symbol,
)
from compiler.scheduling import schedule_plan

LOCATION = SourceLocation("schedules.f90", 8)


def _integer(value: int) -> Literal:
    return Literal(str(value), ScalarType.INTEGER)


def _example(
    rank: int = 2, bounds: tuple[tuple[int, int, int], ...] | None = None
) -> tuple[FunctionIR, ExecutionPlan]:
    array = Symbol(0, "a", ScalarType.INTEGER, rank, "inout", True)
    iterators = tuple(
        Symbol(axis + 1, f"i{axis}", ScalarType.INTEGER) for axis in range(rank)
    )
    value = _integer(0)
    for axis, iterator in enumerate(iterators):
        value = Binary(
            "+", value, Binary("*", _integer(10**axis), Reference(iterator))
        )
    assignment = Assignment(
        ArrayAccess(
            array, tuple(Reference(iterator) for iterator in iterators)
        ),
        value,
        LOCATION,
    )
    body = Block((assignment,))
    loops = []
    bounds = bounds or tuple((1, 3, 1) for _ in iterators)
    for iterator, (lower, upper, stride) in reversed(
        tuple(zip(iterators, bounds, strict=True))
    ):
        loop = Loop(
            iterator, _integer(lower), _integer(upper), body, LOCATION, stride
        )
        loops.insert(0, loop)
        body = Block((loop,))
    function = FunctionIR(
        "example",
        "test_schedule",
        (array,),
        (array, *iterators),
        body,
        "schedules.f90",
    )
    region = ParallelRegion(
        0,
        tuple(loops),
        (assignment,),
        (),
        (array,),
        RegionReport("", "", "", "", "", "", ""),
        Block((assignment,)),
    )
    return function, ExecutionPlan((region,))


def _launch(region: ParallelRegion) -> list[str]:
    return generate_launch(
        region,
        stream="stream",
        error_check="check();",
        launch_record="record();",
    )


def _scheduled(rank: int = 2, **kwargs) -> tuple[FunctionIR, ExecutionPlan]:
    function, plan = _example(rank)
    return function, schedule_plan(plan, options=CompilerOptions(**kwargs))


def test_auto_schedule_favors_fortran_contiguity_and_source_option_preserves_order() -> (
    None
):
    _, auto = _scheduled()
    _, source = _scheduled(schedule="source")
    _, level_zero = _scheduled(opt_level=0)
    _, explicit_auto = _scheduled(opt_level=0, schedule="auto")
    assert auto.regions[0].schedule.axis_order == (0, 1)
    assert source.regions[0].schedule.axis_order == (1, 0)
    assert level_zero.regions[0].schedule == source.regions[0].schedule
    assert explicit_auto.regions[0].schedule == auto.regions[0].schedule
    assert auto.regions[0].loops == source.regions[0].loops
    assert "fastest-first [i0,i1]" in auto.reports[0]


def test_unscheduled_plan_api_keeps_source_order() -> None:
    _, plan = _example()
    scheduled = schedule_plan(plan, options=CompilerOptions(schedule="source"))
    # The shared package records explicit plan provenance. Compare the actual
    # coordinate mapping and launch policy, independently of that metadata.
    assert generate_kernel(plan.regions[0]) == generate_kernel(
        scheduled.regions[0]
    )
    assert _launch(plan.regions[0]) == _launch(scheduled.regions[0])


def test_writes_have_twice_the_locality_weight_of_reads() -> None:
    _, plan = _example()
    region = plan.regions[0]
    assignment = region.assignments[0]
    transposed = ArrayAccess(
        assignment.target.symbol, tuple(reversed(assignment.target.indices))
    )
    assignment = replace(assignment, value=transposed)
    region = replace(
        region, assignments=(assignment,), body=Block((assignment,))
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert scheduled.regions[0].schedule.axis_order == (0, 1)
    assert "((2, 1), (1, 2))" in scheduled.reports[0]


def test_unknown_accesses_and_runtime_strides_receive_no_locality_credit() -> (
    None
):
    _, plan = _example()
    region = plan.regions[0]
    assignment = region.assignments[0]
    i, j = assignment.target.indices
    indirect = replace(assignment.target, indices=(Binary("*", i, i), j))
    assignment = replace(assignment, target=indirect)
    region = replace(
        region, assignments=(assignment,), body=Block((assignment,))
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert scheduled.regions[0].schedule.axis_order == (1, 0)
    stride = Symbol(99, "stride", ScalarType.INTEGER, parameter=True)
    region = replace(
        plan.regions[0],
        loops=tuple(
            replace(loop, step=Reference(stride)) for loop in region.loops
        ),
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert scheduled.regions[0].schedule.axis_order == (1, 0)


def test_the_loop_along_which_an_iteration_reaches_furthest_follows_the_fastest_one() -> (
    None
):
    _, plan = _example(3)
    region = plan.regions[0]
    array = region.assignments[0].target.symbol
    first, second, third = (Reference(loop.iterator) for loop in region.loops)
    other = Symbol(50, "b", ScalarType.INTEGER, 3, "in", True)
    lower = Symbol(51, "lb", ScalarType.INTEGER)

    def body(*values: ArrayAccess) -> ParallelRegion:
        value = values[0]
        for more in values[1:]:
            value = Binary("+", value, more)
        assignment = replace(region.assignments[0], value=value)
        return replace(
            region, assignments=(assignment,), body=Block((assignment,))
        )

    def order(changed: ParallelRegion) -> tuple[int, ...]:
        return (
            schedule_plan(ExecutionPlan((changed,)), options=CompilerOptions())
            .regions[0]
            .schedule.axis_order
        )

    def shifted(index: Reference, by: int) -> Binary:
        # A subscript as an entry has it: counted from the lower bound that the array was bound with.
        return Binary(
            "+",
            Binary("-", Binary("+", index, _integer(by)), Reference(lower)),
            _integer(1),
        )

    # Elements three to either side along the last loop: that loop comes right after the fastest one.
    reaching = body(
        ArrayAccess(other, (first, second, shifted(third, -3))),
        ArrayAccess(other, (first, second, shifted(third, 3))),
    )
    assert order(region) == (0, 1, 2)
    assert order(reaching) == (0, 2, 1)
    assert (
        "reaches=(0, 0, 6)"
        in schedule_plan(
            ExecutionPlan((reaching,)), options=CompilerOptions()
        ).reports[0]
    )
    # A loop inside the iteration that reads them one after another reaches as far.
    counter = Symbol(52, "kk", ScalarType.INTEGER)
    summed = Assignment(
        region.assignments[0].target,
        ArrayAccess(other, (first, second, Reference(counter))),
        LOCATION,
    )
    inner = Loop(
        counter,
        Binary("-", third, _integer(3)),
        Binary("+", third, _integer(3)),
        Block((summed,)),
        LOCATION,
    )
    looped = replace(region, body=Block((inner,)))
    assert order(looped) == (0, 2, 1)
    # A loop along which an iteration reaches no further than a compact stencil keeps the order of the
    # dimensions, and so do loops that reach equally far.
    assert order(
        body(
            ArrayAccess(other, (first, second, shifted(third, -2))),
            ArrayAccess(other, (first, second, shifted(third, 2))),
        )
    ) == (0, 1, 2)
    assert order(
        body(
            ArrayAccess(
                other, (first, shifted(second, -3), shifted(third, -3))
            ),
            ArrayAccess(other, (first, shifted(second, 3), shifted(third, 3))),
        )
    ) == (0, 1, 2)
    assert order(
        body(
            ArrayAccess(other, (shifted(first, -4), second, third)),
            ArrayAccess(other, (shifted(first, 4), second, third)),
        )
    ) == (0, 1, 2)
    assert order(body(ArrayAccess(array, (first, second, third)))) == (0, 1, 2)


def test_schedule_handles_conditional_branches_and_mixed_ranks() -> None:
    _, plan = _example(3)
    _, branch = _example(1)
    conditional = ConditionalRegion(
        _integer(1), branch, ExecutionPlan(()), LOCATION
    )
    nested = ExecutionPlan((*plan.steps, conditional))
    scheduled = schedule_plan(nested, options=CompilerOptions())
    assert len(scheduled.regions) == 2
    assert scheduled.regions[1].schedule.axis_order == (0,)


def test_cuda_launch_is_bounded_and_products_are_checked() -> None:
    _, plan = _scheduled()
    launch = "\n".join(_launch(plan.regions[0]))
    kernel = "\n".join(generate_kernel(plan.regions[0]))
    assert "fort_internal_needed_blocks > 65535 ? 65535" in launch
    assert "overflows size_t" in "\n".join(
        checked_product("fort_internal_total", ("extent0", "extent1"))
    )
    assert "while (fort_internal_" in kernel
    assert "gridDim.x" in kernel


def _compile_shared(
    tmp_path: Path, source: str, *, openmp: bool = False
) -> ctypes.CDLL:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Native capability unavailable: g++ is not installed")
    (tmp_path / "support.cuh").write_text(read_common_header())
    (tmp_path / "test.cpp").write_text(source)
    library = tmp_path / "test.so"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-shared",
            "-fPIC",
            *("-fopenmp",) * openmp,
            "test.cpp",
            "-o",
            str(library),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    return ctypes.CDLL(str(library))


def test_constant_integer_division_stride_receives_locality_credit() -> None:
    _, plan = _example()
    region = plan.regions[0]
    region = replace(
        region,
        loops=tuple(
            replace(loop, step=Binary("/", _integer(4), _integer(4)))
            for loop in region.loops
        ),
    )
    scheduled = schedule_plan(
        ExecutionPlan((region,)), options=CompilerOptions()
    )
    assert scheduled.regions[0].schedule.axis_order == (0, 1)
    assert "((2, 0), (0, 2))" in scheduled.reports[0]
