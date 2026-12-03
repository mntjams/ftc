"""Queue checked device tasks with the runtime, one kernel for a region or one for a group of regions.

Effects remain per task: the runtime derives external reads in execution order,
so an internal producer can define storage consumed by a later kernel. No
combined INTENT-based overwrite promise is manufactured by emission.

An attempt to queue declares stable storage for the arguments and the effects
of its launches. A rejected attempt falls through to the code that follows it;
errors after the launches are queued are terminal runtime errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from typing import NamedTuple, Protocol

from compiler.emission.common.c_family import cpp_type, indent
from compiler.emission.common.names import device_name, handle_name
from compiler.emission.common.schedules import region_schedule
from compiler.emission.cuda.kernels import (
    KernelArgument,
    grid_blocks,
    group_kernel_name,
    kernel_arguments,
    kernel_name,
    needed_blocks,
)
from compiler.ir import ArrayAccess, ParallelRegion, Symbol, walk_expr


class EffectNames(NamedTuple):
    """What the declarations of a task's effects are called."""

    # The access batch that collects the effects.
    access: str
    # What comes before an array's name in the name of its effect.
    effect: str
    # The flag that says the arithmetic of every section stayed in range.
    valid: str


class EffectLine(NamedTuple):
    """One line of the code that declares a task's effects."""

    text: str
    # Whether the line declares storage that must outlive the block which computes the effects.
    declaration: bool


# The names of the effects of a region that is launched where its effects are computed.
DIRECT_EFFECTS = EffectNames("fort_access", "fort_effect_", "fort_valid")


class LaunchSite(Protocol):
    """The entry into which a launch is written."""

    arrays: tuple[Symbol, ...]
    # The most arrays a task binds.
    capacity: int

    def bounds(self, region: ParallelRegion) -> list[str]:
        """Evaluate the bounds of the region's loops and count its points, as ``fort_internal_total``."""
        ...

    def descriptors(
        self, region: ParallelRegion, names: EffectNames
    ) -> list[EffectLine]:
        """Declare the region's effects on its arrays under the names."""
        ...


def graph_group_eligible(
    region: ParallelRegion, protected: Mapping[int, Set[Symbol]]
) -> bool:
    """Whether the region's launch may be queued: host-dependent launch geometry stays at its original
    execution point."""
    if protected[region.id]:
        return False
    return not any(
        isinstance(node, ArrayAccess)
        for loop in region.loops
        for expression in loop.header_expressions()
        for node in walk_expr(expression)
    )


def _task_storage(
    prefix: str,
    capacity: int,
    arguments: Sequence[KernelArgument],
    *,
    sizes: bool,
) -> list[str]:
    """Declare what one task hands the runtime: its bindings, and its arguments with pointers to them.

    With ``sizes`` the sizes of the arguments are declared too.
    """
    values = [
        f"{prefix}_values.value_{index}" for index in range(len(arguments))
    ]
    lines = [
        f"fort_scope_plan_binding {prefix}_bindings[{capacity}]{{}};",
        f"std::size_t {prefix}_binding_count = 0;",
        f"bool {prefix}_active = false;",
        f"struct {prefix}_arguments {{",
        *(
            f"    {argument.ctype} value_{index}{{}};"
            for index, argument in enumerate(arguments)
        ),
        f"}} {prefix}_values;",
        f"void *{prefix}_parameters[] = {{"
        + ", ".join("&" + value for value in values)
        + "};",
    ]
    if sizes:
        lines.append(
            f"const std::size_t {prefix}_argument_sizes[] = {{"
            + ", ".join(f"sizeof({value})" for value in values)
            + "};"
        )
    return lines


class _Arguments:
    """The assignments that give the arguments of the tasks of one attempt their values.

    The pointer to an array on the device is known only once the runtime has
    reserved the array, which the attempt asks for after every task is
    prepared; the other values are assigned where the task is prepared.
    """

    def __init__(self, arrays: Sequence[Symbol]) -> None:
        # Per array of the entry, the flags of the tasks that pass its device pointer.
        self.active: dict[Symbol, list[str]] = {symbol: [] for symbol in arrays}
        # The assignments of the device pointers.
        self.updates: list[str] = []

    def assign(
        self, prefix: str, arguments: Sequence[KernelArgument]
    ) -> list[str]:
        """Note the device pointers that the task passes; return the assignments of its other arguments."""
        immediate: list[str] = []
        for index, argument in enumerate(arguments):
            assignment = f"{prefix}_values.value_{index} = {argument.value};"
            if argument.array is None:
                immediate.append(assignment)
            else:
                self.updates.append(f"if ({prefix}_active) {assignment}")
                self.active[argument.array].append(prefix + "_active")
        return immediate

    def reserve(self) -> list[str]:
        """Reserve the arrays that an active task passes, then give the tasks their device pointers."""
        requested = [
            (symbol, active) for symbol, active in self.active.items() if active
        ]
        if not requested:
            return list(self.updates)
        reserves = [
            f"fort_buffer_t fort_graph_handles[{len(requested)}]{{}};",
            f"void *fort_graph_pointers[{len(requested)}]{{}};",
            "std::size_t fort_graph_reserve_count = 0;",
        ]
        pointers: list[str] = []
        for symbol, active in requested:
            slot = "fort_graph_slot_" + str(symbol.id)
            active_condition = " || ".join(dict.fromkeys(active))
            reserves += [
                f"std::size_t {slot} = 0;",
                f"if ({active_condition}) {{",
                f"    {slot} = fort_graph_reserve_count;",
                f"    fort_graph_handles[fort_graph_reserve_count++] = {handle_name(symbol)};",
                "}",
            ]
            value = f"static_cast<{cpp_type(symbol)} *>(fort_graph_pointers[{slot}])"
            pointers += [
                f"if ({active_condition}) {device_name(symbol)} = {value};"
            ]
        return [
            *reserves,
            "FORT_SHARED_CHECK(fort_scope_device_reserve_many_v1("
            "fort_context, fort_graph_handles, fort_graph_reserve_count, fort_graph_pointers));",
            *pointers,
            *self.updates,
        ]


def _kernel_descriptor(
    kernel: str,
    function: str,
    *,
    blocks: str,
    points: str,
    threads: int,
    parameters: str,
    count: int,
) -> list[str]:
    """Fill the launch descriptor ``kernel``: ``function`` with the ``count`` arguments of ``parameters``, on
    enough blocks of ``threads`` threads for ``points`` points, counted in ``blocks``."""
    return [
        f"{kernel}.version = FORT_SCOPE_GRAPH_ABI_VERSION;",
        f"{kernel}.function = reinterpret_cast<const void *>({function});",
        f"const std::size_t {blocks} = {needed_blocks(points, threads)};",
        f"{kernel}.grid[0] = static_cast<unsigned int>({grid_blocks(blocks)});",
        f"{kernel}.grid[1] = {kernel}.grid[2] = 1;",
        f"{kernel}.block[0] = {threads};",
        f"{kernel}.block[1] = {kernel}.block[2] = 1;",
        f"{kernel}.arguments = {parameters};",
        f"{kernel}.argument_count = {count};",
    ]


def _attempt(
    attempt: Sequence[str],
    *,
    condition: str,
    accepted: Sequence[str],
    fallback: Sequence[str],
    queued_flag: bool,
) -> list[str]:
    """Run ``attempt`` where ``condition`` holds, then ``accepted`` if the runtime took it and ``fallback`` if
    it refused for want of a resource or at a boundary; any other refusal is the entry's error.

    With ``queued_flag``, ``accepted`` runs only if the attempt set ``fort_graph_queued``.
    """
    if queued_flag:
        accepted = ["if (fort_graph_queued) {", *indent(accepted), "}"]
    return [
        "{",
        "    bool fort_graph_done = false;",
        *(["    bool fort_graph_queued = false;"] if queued_flag else []),
        f"    if ({condition}) {{",
        "        const int fort_graph_status = [&]() -> int {",
        *indent(attempt, 3),
        "        }();",
        "        if (!fort_graph_status) {",
        "            fort_graph_done = true;",
        *indent(accepted, 3),
        "        }",
        "        else if (fort_graph_status != FORT_SCOPE_RESOURCE && fort_graph_status != FORT_SCOPE_BOUNDARY)",
        "            return fort_graph_status;",
        "    }",
        "    if (!fort_graph_done) {",
        *indent(fallback, 2),
        "    }",
        "}",
    ]


def generate_queued_task(
    region: ParallelRegion,
    *,
    arrays: Sequence[Symbol],
    capacity: int,
    access: str,
    group_key: int,
    accepted: Sequence[str],
) -> list[str]:
    """Emit an attempt to queue the launch of the region's kernel, where ``fort_gpu`` holds.

    ``access`` names the access batch that the enclosing scope has filled with
    the region's effects, next to the bounds of its loops: the attempt exports
    those effects and computes neither again. ``accepted`` runs if the runtime
    took the task.
    """
    prefix = "fort_graph_0"
    arguments = kernel_arguments(region)
    values = _Arguments(arrays)
    code = [
        "if (fort_internal_total) {",
        f"    FORT_SHARED_CHECK({access}.export_bindings({prefix}_bindings, {capacity}, &{prefix}_binding_count));",
        f"    {prefix}_active = true;",
        f"    auto &{prefix}_task = fort_graph_tasks[fort_graph_count++];",
        f"    {prefix}_task.bindings = {prefix}_bindings;",
        f"    {prefix}_task.binding_count = {prefix}_binding_count;",
        *indent(
            _kernel_descriptor(
                f"{prefix}_task.kernel",
                kernel_name(region),
                blocks=f"{prefix}_blocks",
                points="fort_internal_total",
                threads=region_schedule(region).cuda_threads,
                parameters=f"{prefix}_parameters",
                count=len(arguments),
            )
        ),
        *indent(values.assign(prefix, arguments)),
    ]
    attempt = [
        "fort_scope_graph_task_v1 fort_graph_tasks[1]{};",
        "std::size_t fort_graph_count = 0;",
        *_task_storage(prefix, capacity, arguments, sizes=True),
        "{",
        *indent(code),
        "    }",
        "}",
        *values.reserve(),
        "if (!fort_graph_count) return FORT_SCOPE_OK;",
        f"return fort_scope_graph_enqueue_v1(fort_context, {group_key}ULL, fort_graph_tasks, {prefix}_argument_sizes);",
    ]
    return _attempt(
        attempt,
        condition="fort_gpu",
        accepted=accepted,
        fallback=(),
        queued_flag=False,
    )


def generate_merged_launch(
    regions: Sequence[ParallelRegion],
    *,
    site: LaunchSite,
    group_key: int,
    fallback: Sequence[str],
    accepted: Sequence[str],
    prologue: Sequence[str],
) -> list[str]:
    """Emit an attempt to queue the regions as the members of one launch of their group kernel, where the
    device is asked for.

    Each member's bounds and effects are computed in the attempt. The runtime
    accepts it only when the members' actual sections are independent;
    ``accepted`` then runs only if something was queued, since members without
    a point are left out. ``fallback`` runs where the runtime refused, and the
    lines of ``prologue`` open the attempt.
    """
    threads = {region_schedule(region).cuda_threads for region in regions}
    if len(regions) < 2 or len(threads) != 1:
        raise ValueError(
            "A merged launch queues several regions with one block size"
        )
    declarations = [
        *prologue,
        f"fort_scope_graph_member_v1 fort_graph_members[{len(regions)}]{{}};",
        "std::size_t fort_graph_count = 0, fort_graph_points = 0;",
    ]
    all_arguments: list[str] = []
    preparations: list[str] = []
    values = _Arguments(site.arrays)
    for ordinal, region in enumerate(regions):
        prefix = f"fort_graph_{ordinal}"
        names = EffectNames(
            prefix + "_access", prefix + "_effect_", prefix + "_valid"
        )
        effects = site.descriptors(region, names)
        arguments = kernel_arguments(region)
        declarations += [line.text for line in effects if line.declaration]
        declarations += _task_storage(
            prefix, site.capacity, arguments, sizes=False
        )
        all_arguments += [
            f"{prefix}_values.value_{index}" for index in range(len(arguments))
        ]
        code = [
            *site.bounds(region),
            "if (fort_internal_total) {",
            *indent([line.text for line in effects if not line.declaration]),
            f"    FORT_SHARED_CHECK({names.access}.export_bindings("
            f"{prefix}_bindings, {site.capacity}, &{prefix}_binding_count));",
            f"    {prefix}_active = true;",
            f"    fort_graph_members[fort_graph_count++] = {{{prefix}_bindings, {prefix}_binding_count}};",
            "    if (fort_internal_total > fort_graph_points) fort_graph_points = fort_internal_total;",
            *indent(values.assign(prefix, arguments)),
        ]
        preparations += ["{", *indent(code), "    }", "}"]
    (block,) = threads
    attempt = [
        *declarations,
        *preparations,
        *values.reserve(),
        "if (!fort_graph_count) return FORT_SCOPE_OK;",
        "void *fort_graph_parameters[] = {"
        + ", ".join("&" + value for value in all_arguments)
        + "};",
        "const std::size_t fort_graph_argument_sizes[] = {"
        + ", ".join(f"sizeof({value})" for value in all_arguments)
        + "};",
        "fort_scope_kernel_v1 fort_graph_kernel{};",
        # Every thread strides through each member, so the largest member sizes the grid.
        *_kernel_descriptor(
            "fort_graph_kernel",
            group_kernel_name(regions),
            blocks="fort_graph_blocks",
            points="fort_graph_points",
            threads=block,
            parameters="fort_graph_parameters",
            count=len(all_arguments),
        ),
        f"FORT_SHARED_CHECK(fort_scope_graph_enqueue_members_v1(fort_context, {group_key}ULL, &fort_graph_kernel, "
        "fort_graph_argument_sizes, fort_graph_members, fort_graph_count));",
        "fort_graph_queued = true;",
        "return FORT_SCOPE_OK;",
    ]
    return _attempt(
        attempt,
        condition="fort_gpu_requested",
        accepted=accepted,
        fallback=fallback,
        queued_flag=True,
    )
