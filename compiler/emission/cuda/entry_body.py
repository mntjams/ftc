"""The statements of an entry: host blocks, branches and the launches of its regions, in the plan's order."""

from __future__ import annotations

from collections.abc import Iterable, Sequence, Set
from typing import NamedTuple, TypedDict

from compiler.emission.common.abi import abi_arguments, dimension_name
from compiler.emission.common.c_family import (
    cpp_type,
    indent,
    query_expression,
    render_assignment,
    render_expression,
)
from compiler.emission.common.loops import loop_snapshot
from compiler.emission.common.names import (
    device_name,
    extent_name,
    handle_name,
    lower_name,
    stride_name,
    worker_name,
)
from compiler.emission.common.schedules import checked_product, region_schedule
from compiler.emission.cuda.entry_analysis import EntryAnalysis, EntryIdentity
from compiler.emission.cuda.graphs import (
    DIRECT_EFFECTS,
    EffectLine,
    EffectNames,
    generate_merged_launch,
    generate_queued_task,
    graph_group_eligible,
)
from compiler.emission.cuda.kernels import generate_launch
from compiler.ir import (
    ArrayAccess,
    ConditionalRegion,
    ExecutionPlan,
    Expr,
    FunctionIR,
    HostBlock,
    IntrinsicCall,
    Literal,
    ParallelRegion,
    Reference,
    ScalarType,
    Symbol,
    walk_expr,
)
from compiler.offload.analysis import Box, Footprint
from compiler.offload.config import OffloadConfig


class GraphLaunchGroup(TypedDict):
    key: int
    regions: list[int]


class _AccessKind(NamedTuple):
    """One of the two things a task does to an array."""

    label: str
    # The runtime's flag for the whole array, by name and by value.
    whole: str
    bit: int


_READ = _AccessKind("read", "FORT_SCOPE_READ_ALL", 1)
_WRITE = _AccessKind("write", "FORT_SCOPE_WRITE_ALL", 2)

# The types of the scalars whose assignment on the host neither touches storage nor computes in floating point.
_SETUP_TYPES = frozenset({ScalarType.INTEGER, ScalarType.LOGICAL})

_INVALID_FOOTPRINT = 'return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "invalid physical entry footprint");'


def _declared(*texts: str) -> list[EffectLine]:
    return [EffectLine(text, True) for text in texts]


def _computed(*texts: str) -> list[EffectLine]:
    return [EffectLine(text, False) for text in texts]


def _whole_flags(reads: bool, writes: bool) -> int:
    """The runtime's flags for an array that is read or written as a whole."""
    return (_READ.bit if reads else 0) | (_WRITE.bit if writes else 0)


def _expression_reads(expressions: Iterable[Expr]) -> set[Symbol]:
    return {
        node.symbol
        for expression in expressions
        for node in walk_expr(expression)
        if isinstance(node, ArrayAccess)
    }


def _exact_section(
    base: str, axis: int, lower: Expr, upper: Expr, extent: str, valid: str
) -> list[str]:
    """Take one dimension of a section that the task touches entirely: it must lie inside the array."""
    return [
        "{",
        f"    const auto lo = offload::index({query_expression(lower)}, {valid});",
        f"    const auto hi = offload::index({query_expression(upper)}, {valid});",
        f"    if (!{valid} || lo < 1 || hi < lo || static_cast<unsigned long long>(hi) > {extent})",
        "        " + _INVALID_FOOTPRINT,
        f"    {base}_lower[{axis}] = static_cast<std::size_t>(lo-1);",
        f"    {base}_upper[{axis}] = static_cast<std::size_t>(hi);",
        "}",
    ]


def _bounding_section(
    base: str,
    axis: int,
    lower: Expr,
    upper: Expr,
    extent: str,
    valid: str,
    fallback: str,
) -> list[str]:
    """Take one dimension of a section that bounds what the task may touch: it is cut to the array, and
    ``fallback`` is set where nothing of it is left or its arithmetic left the range."""
    return [
        "{",
        f"    const auto lo = offload::index({query_expression(lower)}, {valid});",
        f"    const auto hi = offload::index({query_expression(upper)}, {valid});",
        f"    const auto dim = {extent};",
        f"    if (!{valid} || dim == 0 || hi < 1 || static_cast<unsigned long long>(lo > 0 ? lo : 1) > dim || hi < lo) {{",
        f"        {fallback} = true;",
        "    } else {",
        "        const auto lo_c = lo < 1 ? 1LL : static_cast<long long>(lo);",
        "        const auto hi_c = static_cast<unsigned long long>(hi) > dim ? static_cast<long long>(dim) : static_cast<long long>(hi);",
        f"        {base}_lower[{axis}] = static_cast<std::size_t>(lo_c - 1);",
        f"        {base}_upper[{axis}] = static_cast<std::size_t>(hi_c);",
        "    }",
        "}",
    ]


def _sections(
    effect: str,
    kind: _AccessKind,
    footprint: Footprint,
    boxes: Sequence[Box],
    valid: str,
) -> list[EffectLine]:
    """Declare the sections of an array that the task reads or writes, and hand them to the array's effect.

    Sections of a footprint that is not exact are upper bounds: where one of
    them cannot be stated, the whole array stands for them.
    """
    symbol, label = footprint.symbol, kind.label
    fallback = f"{effect}_{label}_fallback"
    result = [] if footprint.exact else _declared(f"bool {fallback} = false;")
    for index, box in enumerate(boxes):
        base = f"{effect}_{label}_{index}"
        result += _declared(
            f"std::size_t {base}_lower[{symbol.rank}]{{}}, {base}_upper[{symbol.rank}]{{}};"
        )
        for axis, (lower, upper) in enumerate(
            zip(box.lower, box.upper, strict=True)
        ):
            extent = dimension_name(symbol, axis + 1)
            result += _computed(
                *(
                    _exact_section(base, axis, lower, upper, extent, valid)
                    if footprint.exact
                    else _bounding_section(
                        base, axis, lower, upper, extent, valid, fallback
                    )
                )
            )
    items = ", ".join(
        f"{{{effect}_{label}_{index}_lower, {effect}_{label}_{index}_upper}}"
        for index in range(len(boxes))
    )
    result += _declared(
        f"fort_scope_section {effect}_{label}s[] = {{{items}}};"
    )
    given = f"{effect}.{label}_count = {len(boxes)}; {effect}.{label}s = {effect}_{label}s;"
    if not footprint.exact:
        return [
            *result,
            *_computed(
                f"if ({fallback}) {{ {effect}.flags |= {kind.whole}; }} else {{ {given} }}"
            ),
        ]
    result += _computed(given)
    if kind is _WRITE:
        result += _computed(
            f"{effect}.overwrite_count = {len(boxes)}; {effect}.overwrites = {effect}_writes;"
        )
    return result


class EntryBody:
    """Writes the statements of one entry.

    It is the site of the entry's merged launches, and it records the key of
    every launch it queues for the entry's report.
    """

    def __init__(
        self,
        function: FunctionIR,
        config: OffloadConfig,
        identity: EntryIdentity,
        analysis: EntryAnalysis,
    ) -> None:
        self.function, self.config, self.identity, self.analysis = (
            function,
            config,
            identity,
            analysis,
        )
        self.arrays = analysis.arrays
        self.capacity = max(len(analysis.arrays), 1)
        self.launches: dict[int, GraphLaunchGroup] = {}
        self._worker_arguments = ", ".join(
            argument.name for argument in abi_arguments(function.parameters)
        )
        self._group_first = {
            group[0].id: group for group in analysis.merged_launches
        }
        self._group_last = {
            group[-1].id: group for group in analysis.merged_launches
        }

    def prefetch(self, symbols: Set[Symbol]) -> list[str]:
        """Bring the host's copies of the arrays up to date, for host code that reads their elements."""
        ordered = [symbol for symbol in self.arrays if symbol in symbols]
        if not ordered:
            return []
        result = [
            "{",
            f"    fort_scoped::AccessBatch<{self.capacity}> fort_metadata(fort_context);",
            "    fort_scope_access fort_read{}; fort_read.flags = FORT_SCOPE_READ_ALL;",
        ]
        for symbol in ordered:
            result += [
                f"    FORT_SHARED_CHECK(fort_metadata.add({handle_name(symbol)}, fort_read));"
            ]
        return [
            *result,
            "    FORT_SHARED_CHECK(fort_metadata.begin(false));",
            "    FORT_SHARED_CHECK(fort_metadata.finish());",
            "}",
        ]

    def bounds(self, region: ParallelRegion) -> list[str]:
        """Evaluate the bounds of the region's loops and count its points, as ``fort_internal_total``."""
        result: list[str] = []
        for axis, loop in enumerate(region.loops):
            active = " && ".join(f"{extent_name(k)} > 0" for k in range(axis))
            reads = self.prefetch(_expression_reads(loop.header_expressions()))
            if reads:
                result += [f"if ({active or 'true'}) {{", *indent(reads), "}"]
            result += loop_snapshot(loop, str(axis), active or None)
        factors = tuple(
            extent_name(a) for a in region_schedule(region).axis_order
        )
        return [*result, *checked_product("fort_internal_total", factors)]

    def descriptors(
        self, region: ParallelRegion, names: EffectNames = DIRECT_EFFECTS
    ) -> list[EffectLine]:
        """Declare the region's effects on its arrays under the names, and collect them in an access batch."""
        unit = self.analysis.units[region.id]
        result = _declared(
            f"fort_scoped::AccessBatch<{self.capacity}> {names.access}(fort_context);",
            f"bool {names.valid} = true;",
        )
        for footprint in unit.footprints:
            effect = names.effect + footprint.symbol.cpp_name
            result += _declared(f"fort_scope_access {effect}{{}};")
            if self.analysis.protected_footprints[region.id]:
                # Evaluating a section's affine offset can itself read the
                # protected scalar. Conservative native effects need no such
                # evaluation; preserve the payload and its original IF guard.
                flags = _whole_flags(
                    bool(footprint.reads or footprint.full_read),
                    bool(footprint.writes or footprint.full_write),
                )
                result += _computed(f"{effect}.flags = {flags};")
            else:
                for kind, boxes, whole in (
                    (_READ, footprint.reads, footprint.full_read),
                    (_WRITE, footprint.writes, footprint.full_write),
                ):
                    if whole:
                        result += _computed(f"{effect}.flags |= {kind.whole};")
                    elif boxes:
                        result += _sections(
                            effect, kind, footprint, boxes, names.valid
                        )
            result += _computed(
                f"FORT_SHARED_CHECK({names.access}.add({handle_name(footprint.symbol)}, {effect}));"
            )
        return result

    def host(self, step: HostBlock) -> list[str]:
        """Run the block's assignments, inside an access to the arrays they touch."""
        executable = [
            render_assignment(assignment) for assignment in step.assignments
        ]
        touched = set(step.read_symbols) | set(step.write_symbols)
        if self._local_setup(step, touched):
            return ["fort_entry_work_started=true;", *executable]
        result = [
            "{",
            f"    fort_scoped::AccessBatch<{self.capacity}> fort_host(fort_context);",
        ]
        for symbol in self.arrays:
            if symbol in touched:
                flags = _whole_flags(
                    symbol in step.read_symbols, symbol in step.write_symbols
                )
                effect = f"fort_effect_{symbol.id}"
                result += [
                    f"    fort_scope_access {effect}{{}}; {effect}.flags = {flags};",
                    f"    FORT_SHARED_CHECK(fort_host.add({handle_name(symbol)}, {effect}));",
                ]
        return [
            *result,
            "    FORT_SHARED_CHECK(fort_host.begin(false));",
            "    fort_host.executing();",
            "    fort_entry_work_started=true;",
            *indent(executable),
            "    FORT_SHARED_CHECK(fort_host.finish());",
            "}",
        ]

    def _local_setup(self, step: HostBlock, touched: Set[Symbol]) -> bool:
        """Whether the block only gives local integers and logicals values made of such.

        Layout acquisition has already checked this array-bearing entry's
        context. Pure local integer/logical setup has no coherent storage
        access or floating-point effect to publish. In particular,
        loop-header snapshots must not open empty host transactions.
        """
        if not self.arrays or touched.intersection(self.arrays):
            return False
        for assignment in step.assignments:
            target = assignment.target
            if (
                not isinstance(target, Reference)
                or target.symbol.parameter
                or target.symbol.dtype not in _SETUP_TYPES
            ):
                return False
            if any(
                (
                    isinstance(node, Reference)
                    and node.symbol.dtype not in _SETUP_TYPES
                )
                or (
                    isinstance(node, (Literal, IntrinsicCall))
                    and node.dtype not in _SETUP_TYPES
                )
                for node in walk_expr(assignment.value)
            ):
                return False
        return True

    def queued_task(
        self, step: ParallelRegion, *, accepted: Sequence[str]
    ) -> list[str]:
        """The attempt to queue the region's launch, or nothing where the launch must not wait."""
        if not graph_group_eligible(step, self.analysis.protected):
            return []
        key = self.identity.graph_key("graph", (step,))
        self.launches[key] = {"key": key, "regions": [step.id]}
        return generate_queued_task(
            step,
            arrays=self.arrays,
            capacity=self.capacity,
            access=DIRECT_EFFECTS.access,
            group_key=key,
            accepted=accepted,
        )

    def merged_launch(
        self, group: Sequence[ParallelRegion], fallback: Sequence[str]
    ) -> list[str]:
        """The attempt to queue the group as one launch, around the members' own code as its fallback."""
        key = self.identity.graph_key("group", group)
        self.launches[key] = {
            "key": key,
            "regions": [region.id for region in group],
        }
        return generate_merged_launch(
            group,
            site=self,
            group_key=key,
            fallback=fallback,
            accepted=("fort_entry_work_started = true;",),
            prologue=(self.identity.trace_device(group[0]),),
        )

    def _cpu_call(self, step: ParallelRegion) -> list[str]:
        """Run the region's host worker, on a team of threads unless one is running already."""
        bounds = (
            "".join(
                f", {lower_name(a)}, {stride_name(a)}, {extent_name(a)}"
                for a in range(len(step.loops))
            )
            + ", fort_internal_total"
        )
        captures = "".join(
            f", {symbol.cpp_name}" for symbol in self.analysis.captures[step.id]
        )
        arguments = self._worker_arguments + captures + bounds
        return [
            "#ifdef _OPENMP",
            "if (omp_in_parallel()) {",
            f"    {worker_name(step)}({arguments}, 0, 1);",
            "} else {",
            f"    #pragma omp parallel num_threads({self.config.host_threads})",
            "    {",
            f"        {worker_name(step)}({arguments}, omp_get_thread_num(), omp_get_num_threads());",
            "    }",
            "}",
            "#else",
            f"{worker_name(step)}({arguments}, 0, 1);",
            "#endif",
        ]

    def _direct(self, step: ParallelRegion) -> list[str]:
        """Take the access the region's effects ask for and run it now: its kernel, or its host worker where
        the device or the access to it cannot be had."""
        body = [
            "int fort_status = fort_access.begin(fort_gpu);",
            "if (fort_gpu && (fort_status == FORT_SCOPE_RESOURCE || fort_status == FORT_SCOPE_BOUNDARY)) {",
            "    fort_gpu = false;",
            "    " + self.identity.trace_cpu(step),
            "    fort_status = fort_access.begin(false);",
            "}",
            "FORT_SHARED_CHECK(fort_status);",
            "fort_scoped::GPUCall fort_gpu_call(fort_context);",
            "if (fort_gpu) {",
            "    fort_status = fort_gpu_call.begin();",
            "    if (fort_status == FORT_SCOPE_RESOURCE) {",
            "        fort_access.cancel(); fort_gpu = false;",
            "        " + self.identity.trace_cpu(step),
            "        fort_status = fort_access.begin(false);",
            "    }",
            "    FORT_SHARED_CHECK(fort_status);",
            "}",
        ]
        for symbol in self.arrays:
            pointer = f"static_cast<{cpp_type(symbol)} *>(fort_access.device({handle_name(symbol)}))"
            body += [f"if (fort_gpu) {device_name(symbol)} = {pointer};"]
        launch = generate_launch(
            step,
            stream="static_cast<cudaStream_t>(fort_gpu_call.stream)",
            error_check="if (const auto error = cudaGetLastError(); error != cudaSuccess) return fort_scope_execution_error(fort_context, cudaGetErrorString(error));",
            launch_record="FORT_SHARED_CHECK(fort_scope_note_launch(fort_context));",
        )
        return [
            *body,
            "fort_access.executing();",
            "fort_entry_work_started=true;",
            "if (fort_gpu) {",
            *indent(launch),
            "} else {",
            *indent(self._cpu_call(step)),
            "}",
            "FORT_SHARED_CHECK(fort_access.finish());",
        ]

    def region(self, step: ParallelRegion) -> list[str]:
        """Run the region where it has a point: queue its launch, or failing that run it now."""
        result = [
            "{",
            *indent(self.bounds(step)),
            "    if (fort_internal_total) {",
        ]
        # A CUDA launch captures scalar values before its kernel body.
        # References preserve CPU guards, but cannot make that capture
        # lazy. Keep only the affected worker native; subsequent safe
        # workers can still use the same coherent device allocations.
        protected = self.analysis.protected[step.id]
        body = [
            *(line.text for line in self.descriptors(step)),
            f"bool fort_gpu = {'false' if protected else 'fort_gpu_requested'};",
            self.identity.trace_worker(step),
        ]
        enqueue = self.queued_task(
            step,
            accepted=(
                "fort_task_queued = true;",
                "fort_entry_work_started = true;",
            ),
        )
        if enqueue:
            body += [
                "bool fort_task_queued = false;",
                *enqueue,
                "if (!fort_task_queued) {",
            ]
        body += self._direct(step)
        if enqueue:
            body += ["}"]
        return [*result, *indent(body, 2), "    }", "}"]

    def execution(self, plan: ExecutionPlan) -> list[str]:
        """The statements of the plan, in its order."""
        result: list[str] = []
        group_start = 0
        for step in plan.steps:
            if isinstance(step, ConditionalRegion):
                result += self.prefetch(_expression_reads((step.condition,)))
                result += [
                    f"if ({render_expression(step.condition)}) {{",
                    *indent(self.execution(step.then_plan)),
                    "} else {",
                    *indent(self.execution(step.else_plan)),
                    "}",
                ]
            elif isinstance(step, HostBlock):
                result += self.host(step)
            elif isinstance(step, ParallelRegion):
                if step.id in self._group_first:
                    group_start = len(result)
                result += self.region(step)
                if step.id in self._group_last:
                    # The members' own code, emitted just above, is the fallback.
                    result[group_start:] = self.merged_launch(
                        self._group_last[step.id], result[group_start:]
                    )
            else:
                raise TypeError(step)
        return result
