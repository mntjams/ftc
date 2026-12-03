"""Emit CUDA kernels and launches from explicit arbitrary-rank schedules."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

from compiler.emission.common.abi import abi_arguments
from compiler.emission.common.c_family import cpp_declaration, cpp_type, indent
from compiler.emission.common.loops import mapped_coordinates, sequential_block
from compiler.emission.common.names import (
    device_name,
    extent_name,
    lower_name,
    ordinal_name,
    stride_name,
)
from compiler.emission.common.schedules import region_schedule
from compiler.emission.common.symbols import region_symbols

if TYPE_CHECKING:
    from compiler.ir import ParallelRegion, Symbol


def kernel_name(region: ParallelRegion) -> str:
    return f"kernel_region_{region.id}_device"


def points_name(region: ParallelRegion) -> str:
    return f"kernel_region_{region.id}_points"


def group_kernel_name(regions: Sequence[ParallelRegion]) -> str:
    return (
        "kernel_group_"
        + "_".join(str(region.id) for region in regions)
        + "_device"
    )


def _point_body(
    region: ParallelRegion, depth: int, *, device: bool
) -> list[str]:
    """One iteration of the region: its loop variables from their ordinals, its private scalars, its body."""
    lines = indent(mapped_coordinates(region), depth)
    lines.extend(
        indent(
            [
                f"{cpp_type(symbol)} {symbol.cpp_name};"
                for symbol in region.private_symbols
            ],
            depth,
        )
    )
    lines.extend(
        sequential_block(
            region.body, depth, [0], device=device, addressing=region.addressing
        )
    )
    return lines


def _ordinals(region: ParallelRegion, flat: str) -> list[str]:
    """Take the ordinal of each loop from the point number in ``flat``, the fastest loop first."""
    axis_order = region_schedule(region).axis_order
    lines: list[str] = []
    for position, axis in enumerate(axis_order):
        if position + 1 == len(axis_order):
            # The checked product and point < total prove that the remaining
            # quotient is already below this final extent. Its modulo is the
            # identity, and the subsequent division would be unused.
            lines.append(f"const std::size_t {ordinal_name(axis)} = {flat};")
            continue
        lines.append(
            f"const std::size_t {ordinal_name(axis)} = {flat} % {extent_name(axis)};"
        )
        lines.append(f"{flat} /= {extent_name(axis)};")
    return lines


def _kernel_body(region: ParallelRegion) -> list[str]:
    return [*_THREAD_POINT, *_point_loop(region)]


# The declarations that open a kernel: how far apart the points of one thread are, and its first point.
_THREAD_POINT = (
    "    const std::size_t fort_internal_grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
    "    std::size_t fort_internal_point = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
)


def _point_loop(region: ParallelRegion) -> list[str]:
    """The loop in which a thread runs every point of the region that is its own, from ``fort_internal_point``."""
    return [
        "    while (fort_internal_point < fort_internal_total) {",
        "        std::size_t fort_internal_index = fort_internal_point;",
        *indent(_ordinals(region, "fort_internal_index"), 2),
        *_point_body(region, 2, device=True),
        "        if (fort_internal_total - fort_internal_point <= fort_internal_grid_stride) break;",
        "        fort_internal_point += fort_internal_grid_stride;",
        "    }",
    ]


# The largest number of blocks a launch has: blocks beyond it take more points each.
MAX_GRID_BLOCKS = 65535


def needed_blocks(points: str, threads: str | int) -> str:
    """The blocks of ``threads`` threads that give every one of ``points`` points a thread, as a C++ expression."""
    return f"({points} - 1) / {threads} + 1"


def grid_blocks(blocks: str) -> str:
    """The blocks of a launch that needs ``blocks``, at most ``MAX_GRID_BLOCKS``, as a C++ expression."""
    return f"{blocks} > {MAX_GRID_BLOCKS} ? {MAX_GRID_BLOCKS} : {blocks}"


def _work_parameters(region: ParallelRegion) -> Iterator[tuple[str, str]]:
    """``(C++ type, name)`` of what follows the arrays and scalars of a kernel: each loop's lower bound,
    stride and extent, and the number of points."""
    for axis in range(len(region.loops)):
        yield "int", lower_name(axis)
        yield "int", stride_name(axis)
        yield "std::size_t", extent_name(axis)
    yield "std::size_t", "fort_internal_total"


class KernelArgument(NamedTuple):
    """One value a launch of a region's kernel passes."""

    ctype: str
    value: str
    # The symbol whose device pointer the value is, or None.
    array: Symbol | None


def kernel_arguments(region: ParallelRegion) -> list[KernelArgument]:
    """What a launch of the region's kernel passes, in order."""
    arguments: list[KernelArgument] = []
    for argument in abi_arguments(region_symbols(region)):
        pointer = argument.dimension is None and argument.symbol.rank
        value = device_name(argument.symbol) if pointer else argument.name
        arguments.append(
            KernelArgument(
                f"std::decay_t<decltype({value})>",
                value,
                argument.symbol if pointer else None,
            )
        )
    return [
        *arguments,
        *(
            KernelArgument(ctype, name, None)
            for ctype, name in _work_parameters(region)
        ),
    ]


def _kernel_parameters(region: ParallelRegion) -> list[str]:
    return [
        *(
            cpp_declaration(argument)
            for argument in abi_arguments(region_symbols(region))
        ),
        *(f"{ctype} {name}" for ctype, name in _work_parameters(region)),
    ]


def _signature(prefix: str, parameters: Sequence[str]) -> list[str]:
    lines = [prefix + "("]
    lines.extend(
        indent(
            [
                parameter + ("," if index < len(parameters) - 1 else "")
                for index, parameter in enumerate(parameters)
            ]
        )
    )
    lines.append(") {")
    return lines


def generate_kernel(region: ParallelRegion) -> list[str]:
    lines = _signature(
        f"static __global__ void {kernel_name(region)}",
        _kernel_parameters(region),
    )
    lines.extend(_kernel_body(region))
    lines.extend(["}", ""])
    return lines


def generate_group_kernel(regions: Sequence[ParallelRegion]) -> list[str]:
    """One kernel that runs several regions, for regions that do not depend on each other.

    Every thread takes its share of the points of each member in turn, so the
    members interleave across threads exactly as independent launches could.
    The parameters are those of the members' own kernels, one member after
    another; a member with no points is passed a zero total.
    """
    lines: list[str] = []
    parameters, calls = list[str](), list[str]()
    for position, region in enumerate(regions):
        own = _kernel_parameters(region)
        lines.extend(
            _signature(
                f"static __device__ __forceinline__ void {points_name(region)}",
                [
                    *own,
                    "const std::size_t fort_internal_grid_stride",
                    "std::size_t fort_internal_point",
                ],
            )
        )
        # The region's point loop: the parameters stand for the declarations that open a kernel.
        lines.extend(_point_loop(region))
        lines.extend(["}", ""])
        names: list[str] = []
        for index, parameter in enumerate(own):
            declared_type, _, _name = parameter.rpartition(" ")
            names.append(f"fort_member{position}_{index}")
            parameters.append(f"{declared_type} {names[-1]}")
        calls.append(
            f"    {points_name(region)}({', '.join(names)}, fort_internal_grid_stride, fort_internal_point);"
        )
    lines.extend(
        _signature(
            f"static __global__ void {group_kernel_name(regions)}", parameters
        )
    )
    lines.extend(
        [
            "    const std::size_t fort_internal_grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
            "    const std::size_t fort_internal_point = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            *calls,
            "}",
            "",
        ]
    )
    return lines


def generate_launch(
    region: ParallelRegion, *, stream: str, error_check: str, launch_record: str
) -> list[str]:
    """Launch the region's kernel on ``stream`` for the ``fort_internal_total`` points its bounds count; then
    ``error_check`` and ``launch_record``."""
    schedule = region_schedule(region)
    blocks = needed_blocks("fort_internal_total", "fort_internal_threads")
    arguments = [argument.value for argument in kernel_arguments(region)]
    return [
        "{",
        f"    // Scheduled parallel region {region.id}.",
        "    if (fort_internal_total > 0) {",
        f"        constexpr unsigned int fort_internal_threads = {schedule.cuda_threads};",
        f"        const std::size_t fort_internal_needed_blocks = {blocks};",
        "        const unsigned int fort_internal_blocks = static_cast<unsigned int>(",
        f"            {grid_blocks('fort_internal_needed_blocks')});",
        f"            {kernel_name(region)}<<<fort_internal_blocks, fort_internal_threads, 0, {stream}>>>(",
        *indent(
            [
                argument + ("," if index < len(arguments) - 1 else "")
                for index, argument in enumerate(arguments)
            ],
            4,
        ),
        "            );",
        "        " + error_check,
        "        " + launch_record,
        "    }",
        "}",
    ]


def generate_cpu_worker(
    region: ParallelRegion, signature: str, name: str
) -> list[str]:
    """The host worker of a region: thread ``tid`` of a team of ``team`` runs its share of the points."""
    bound_params = ", ".join(
        f"int {lower_name(a)}, int {stride_name(a)}, std::size_t {extent_name(a)}"
        for a in range(len(region.loops))
    )
    extra = (
        f", {bound_params}, std::size_t fort_internal_total"
        if bound_params
        else ", std::size_t fort_internal_total"
    )
    return [
        f"static void {name}({signature}{extra}, int tid, int team) {{",
        "    const std::size_t chunk = (fort_internal_total + static_cast<std::size_t>(team) - 1) / static_cast<std::size_t>(team);",
        "    const std::size_t start = static_cast<std::size_t>(tid) * chunk;",
        "    const std::size_t stop = start < fort_internal_total ? (fort_internal_total - start < chunk ? fort_internal_total : start + chunk) : start;",
        "    for (std::size_t flat = start; flat < stop; ++flat) {",
        "        std::size_t remainder = flat;",
        *indent(_ordinals(region, "remainder"), 2),
        *_point_body(region, 2, device=False),
        "    }",
        "}",
    ]
