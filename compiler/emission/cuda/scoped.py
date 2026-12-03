"""Numerical entries borrowing common buffers through the versioned public ABI."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence, Set
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, TypedDict

from compiler.analysis.effects import all_loops
from compiler.analysis.sections import must_overlap
from compiler.emission.c.declarations import cpp_declaration
from compiler.emission.common.abi import abi_arguments, dimension_name
from compiler.emission.common.c_family import (
    cpp_type,
    indent,
    render_assignment,
    render_expression,
    render_wide_condition,
)
from compiler.emission.common.loops import _loop_snapshot
from compiler.emission.common.resources import RuntimeManifest
from compiler.emission.common.schedules import checked_product, region_schedule
from compiler.emission.common.symbols import host_symbols, region_symbols
from compiler.emission.cuda.graphs import (
    generate_graph_group,
    graph_group_eligible,
)
from compiler.emission.cuda.kernels import (
    generate_group_kernel,
    generate_kernel,
    generate_launch,
    kernel_arguments,
)
from compiler.emission.cuda.offload import _cpu_worker
from compiler.emission.cuda.structured import _query_expression
from compiler.emission.fortran.formatting import _fortran_list
from compiler.emission.numerical_contract import (
    NumericalContract,
    numerical_build_contract,
    numerical_source_prologue,
)
from compiler.ir import (
    ArrayAccess,
    CompilationError,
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
    block_writes,
    referenced_symbols,
    walk_expr,
)
from compiler.offload.analysis import (
    Unit,
    _protected_scalar_inputs,
    _unit_footprints,
)
from compiler.offload.codegen import query_expression
from compiler.offload.config import OffloadConfig


class ArrayParameter(TypedDict):
    name: str
    rank: int
    dtype: str
    written: bool


class ScalarParameter(TypedDict):
    name: str
    dtype: str
    passing: str


class NumericalEnvironment(TypedDict):
    required: bool
    check: str


class RegionExecution(TypedDict):
    region: int
    gpu_available: bool
    protected_scalars: list[str]
    native_footprints: str
    reason: str | None


class GraphLaunchGroup(TypedDict):
    key: int
    regions: list[int]


class GraphExecution(TypedDict):
    abi_version: int
    runtime_api: str
    groups: list[GraphLaunchGroup]


class ScopedReport(TypedDict):
    """The public description of a shared numerical entry: its ABI, parameters and regions."""

    schema_version: int
    abi_version: int
    entry_abi_version: int
    numerical_contract: NumericalContract
    entry: str
    fortran_module: str
    fortran_procedure: str
    cuda_source: str
    fortran_source: str
    array_parameters: list[ArrayParameter]
    scalar_parameters: list[ScalarParameter]
    argument_order: list[str]
    modes: dict[str, int]
    conditions: list[str]
    numerical_environment: NumericalEnvironment
    runtime_provenance: dict[str, Any]
    host_threads: int
    definition_changes: list[str]
    parallel_regions: int
    source: str
    region_execution: list[RegionExecution]
    graph_execution: GraphExecution


class ScopedSourcesReport(ScopedReport):
    """The entry's report with the manifest of the runtime it links."""

    runtime: RuntimeManifest


@dataclass(frozen=True)
class ScopedEmission:
    cuda: str
    fortran: str
    report: ScopedReport


TYPES = {
    ScalarType.REAL: ("FORT_SCOPE_REAL64", "real(c_double)"),
    ScalarType.REAL32: ("FORT_SCOPE_REAL32", "real(c_float)"),
    ScalarType.INTEGER: ("FORT_SCOPE_INTEGER32", "integer(c_int)"),
    ScalarType.LOGICAL: ("FORT_SCOPE_LOGICAL", "logical(c_bool)"),
}

ENTRY_ABI_VERSION = 3


# One launch passes every member's arguments, at most eight bytes each, and CUDA takes 4096 bytes of them:
# this many leave a quarter free.
_MERGED_ARGUMENTS = 384


def generate_scoped(
    function: FunctionIR,
    plan: ExecutionPlan,
    config: OffloadConfig,
    common_header: str,
) -> ScopedEmission:
    arrays = tuple(s for s in function.parameters if s.rank)
    scalars = tuple(s for s in function.parameters if not s.rank)
    if any(s.intent != "in" for s in scalars):
        raise CompilationError(
            "shared numerical entries require read-only scalar parameters"
        )
    identity = f"entry-abi:{ENTRY_ABI_VERSION}:{function.module.lower()}::{function.name.lower()}:{plan!r}"
    identity += ":dependency-task-graph-v1"
    if function.requires_numerical_environment:
        identity += ":numerical-environment:nearest-nontrapping-v1"
    digest = sha256(identity.encode()).hexdigest()[:12]
    name = "fort_shared_" + digest
    c_name = "cpp_" + name
    from compiler.scopes.provenance import Provenance

    provenance = Provenance()
    procedure_id = provenance.add(
        "procedure",
        procedure=f"{function.module.lower()}::{function.name.lower()}",
        source=function.source,
        numerical_identity=sha256(identity.encode()).hexdigest(),
    )
    implementation_ids = {
        (region.id, backend): provenance.add(
            "implementation",
            procedure_id=procedure_id,
            procedure=f"{function.module.lower()}::{function.name.lower()}",
            source=function.source,
            region=region.id,
            backend=backend,
            numerical_identity=sha256(identity.encode()).hexdigest(),
        )
        for region in plan.regions
        for backend in ("cuda", "generated_cpu")
    }

    def trace_worker(region: ParallelRegion) -> str:
        return (
            f'fort_scoped::TracePosition fort_worker_trace(fort_context, "{procedure_id}", '
            f'fort_gpu ? "{implementation_ids[region.id, "cuda"]}" : "{implementation_ids[region.id, "generated_cpu"]}");'
        )

    def trace_cpu(region: ParallelRegion) -> str:
        return f'fort_worker_trace.implementation("{implementation_ids[region.id, "generated_cpu"]}");'

    scalar_signature = [
        (
            f"const {cpp_type(s)} fort_value_{s.cpp_name}"
            if s.by_value
            else f"const {cpp_type(s)} *fort_scalar_{s.cpp_name}"
        )
        for s in scalars
    ]

    def array_argument(symbol: Symbol) -> str:
        return symbol.cpp_name + "_handle"

    signature = [
        "fort_scope_t fort_context",
        "int fort_mode",
        *[f"fort_buffer_t {array_argument(s)}" for s in arrays],
        *scalar_signature,
    ]
    abi = abi_arguments(function.parameters)
    worker_arguments = ", ".join(a.name for a in abi)
    capacity = max(len(arrays), 1)
    lines = [
        "#include <cuda_runtime.h>",
        "#ifdef _OPENMP",
        "#include <omp.h>",
        "#endif",
        "#define FORT_OFFLOAD_ENABLED 1",
        f'#include "{common_header}"',
        '#include "scoped_entry.hpp"',
        "#define FORT_SHARED_CHECK(expr) do { int fort_check_result = (expr); if (fort_check_result) return fort_check_result; } while (false)",
        f"namespace generated_kernels::{name} {{",
        "using namespace indexing;",
    ]
    lines.insert(0, "#include <type_traits>")
    region_invariants: dict[int, frozenset[Symbol]] = {}

    def collect(
        current: ExecutionPlan, available: Iterable[Symbol]
    ) -> set[Symbol]:
        scoped = set(available)
        for step in current.steps:
            if isinstance(step, HostBlock):
                for assignment in step.assignments:
                    if isinstance(assignment.target, Reference):
                        if assignment.target.symbol.dtype is ScalarType.INTEGER:
                            scoped.add(assignment.target.symbol)
                        else:
                            scoped.discard(assignment.target.symbol)
            elif isinstance(step, ParallelRegion):
                # The region's own loop variables change in it too, whatever the host gave them before. An array
                # keeps its extents whatever the region gives its elements.
                written = {
                    symbol
                    for symbol in (
                        set(step.private_symbols)
                        | block_writes(step.body)
                        | {loop.iterator for loop in step.loops}
                    )
                    if not symbol.rank
                }
                region_invariants[step.id] = frozenset(scoped - written)
                scoped -= written
            elif isinstance(step, ConditionalRegion):
                then_inv = collect(step.then_plan, scoped)
                else_inv = collect(step.else_plan, scoped)
                scoped = then_inv & else_inv
        return scoped

    collect(plan, function.parameters)
    units = {
        r.id: _unit_footprints(Unit(i, r, ()), region_invariants[r.id])
        for i, r in enumerate(plan.regions)
    }
    protected = {
        r.id: _protected_scalar_inputs(r, frozenset(function.parameters))[0]
        for r in plan.regions
    }
    protected_footprints = {
        r.id: any(
            referenced_symbols(e) & protected[r.id]
            for fp in units[r.id].footprints
            for box in (*fp.reads, *fp.writes)
            for e in (*box.lower, *box.upper)
        )
        for r in plan.regions
    }
    captures: dict[int, tuple[Symbol, ...]] = {}
    locals_ = host_symbols(function, plan)
    for region in plan.regions:
        used = set(region_symbols(region))
        for loop in region.loops:
            for expression in loop.header_expressions():
                used.update(referenced_symbols(expression))
        captures[region.id] = tuple(s for s in locals_ if s in used)
        extra_signature = "".join(
            f", const {cpp_type(s)} &{s.cpp_name}" for s in captures[region.id]
        )
        # An ordinary nonvolatile reference allows the host optimizer to hoist
        # a guarded invariant load. Protected inputs need observable reads at
        # their original use sites, including in outlined OpenMP workers.
        worker_signature = ", ".join(
            cpp_declaration(a)
            if a.symbol.rank
            else f"const {'volatile ' if a.symbol in protected[region.id] else ''}{cpp_type(a.symbol)} &{a.name}"
            for a in abi
        )
        lines.extend(generate_kernel(region))
        lines.extend(
            _cpu_worker(
                units[region.id],
                worker_signature + extra_signature,
                f"cpu_{region.id}",
            )
        )

    def launch_groups(
        current: ExecutionPlan,
    ) -> list[tuple[ParallelRegion, ...]]:
        """Runs of adjacent regions that one launch can execute concurrently.

        Members write no shared scalar, and where one writes an array that
        another touches, their sections are not known to meet: the two ghost
        layers of opposite faces, say. Sections that meet whatever the bounds
        are keep their regions apart. Anything short of that is left to the
        runtime, which rechecks the actual sections; the entry keeps its
        one-kernel-per-region path for a launch the runtime refuses.
        """
        groups, run = list[tuple[ParallelRegion, ...]](), list[ParallelRegion]()

        def arrays_of(
            region: ParallelRegion,
        ) -> tuple[set[Symbol], set[Symbol]]:
            footprints = units[region.id].footprints
            return (
                {fp.symbol for fp in footprints if fp.reads or fp.full_read},
                {fp.symbol for fp in footprints if fp.writes or fp.full_write},
            )

        def groupable(region: ParallelRegion) -> bool:
            return graph_group_eligible(
                (region,), units, protected
            ) and not any(
                not symbol.rank and symbol not in region.private_symbols
                for symbol in region.write_symbols
            )

        def independent(first: ParallelRegion, second: ParallelRegion) -> bool:
            if (
                region_schedule(first).cuda_threads
                != region_schedule(second).cuda_threads
            ):
                return False
            first_reads, first_writes = arrays_of(first)
            second_reads, second_writes = arrays_of(second)
            shared = (first_writes & (second_reads | second_writes)) | (
                second_writes & first_reads
            )
            if not shared:
                return True
            # Both members run, so each of their loops has an iteration.
            running = [
                (loop.lower, loop.upper)
                for region in (first, second)
                for loop in region.loops
                if loop.step == 1
            ]
            for mine in units[first.id].footprints:
                for theirs in units[second.id].footprints:
                    if (
                        mine.symbol is not theirs.symbol
                        or mine.symbol not in shared
                    ):
                        continue
                    # An access under a condition has its section as an upper bound, which serves here:
                    # sections that do not meet as bounds do not meet as accessed either.
                    if (
                        mine.full_read
                        or mine.full_write
                        or theirs.full_read
                        or theirs.full_write
                    ):
                        return False
                    pairs = [
                        (written, other)
                        for written in mine.writes
                        for other in (*theirs.reads, *theirs.writes)
                    ]
                    pairs += [
                        (read, written)
                        for read in mine.reads
                        for written in theirs.writes
                    ]
                    if any(
                        must_overlap(one, other, running)
                        for one, other in pairs
                    ):
                        return False
            return True

        def close() -> None:
            if len(run) > 1:
                groups.append(tuple(run))
            run.clear()

        for step in current.steps:
            if isinstance(step, ConditionalRegion):
                close()
                groups.extend(launch_groups(step.then_plan))
                groups.extend(launch_groups(step.else_plan))
                continue
            if isinstance(step, HostBlock):
                close()
                continue
            member = groupable(step)
            if (
                member
                and all(independent(earlier, step) for earlier in run)
                and sum(
                    len(kernel_arguments(region)) for region in (*run, step)
                )
                <= _MERGED_ARGUMENTS
            ):
                run.append(step)
                continue
            close()
            if member:
                run.append(step)
        close()
        return groups

    merged_launches = launch_groups(plan)
    for group in merged_launches:
        lines.extend(generate_group_kernel(group))
    lines += [
        f'extern "C" int {c_name}({", ".join(signature)}) {{',
        f'    fort_scoped::TracePosition fort_entry_trace(fort_context, "{procedure_id}", "");',
        *(
            [
                "    bool fort_entry_work_started=false;",
                "    const int fort_entry_result=[&]() -> int {",
            ]
        ),
        "    if (fort_scope_abi_version() != FORT_SCOPE_ABI_VERSION)",
        '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "incompatible shared runtime ABI");',
        "    if (fort_mode < 0 || fort_mode > 1)",
        '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "unknown shared execution mode");',
    ]
    if function.requires_numerical_environment:
        lines += [
            "    if (!fort_runtime::numerical_environment_supported())",
            '        return fort_scope_report_error(FORT_SCOPE_BOUNDARY, "unsupported numerical environment for real short reduction");',
        ]
    setup: list[str] = []
    for s in scalars:
        if s.by_value:
            setup += [
                f"    const {cpp_type(s)} &{s.cpp_name} = fort_value_{s.cpp_name};"
            ]
            continue
        setup += [
            f"    if (!fort_scalar_{s.cpp_name})",
            '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "null shared scalar argument");',
            f"    const {cpp_type(s)} &{s.cpp_name} = *fort_scalar_{s.cpp_name};",
        ]
    writes: set[Symbol] = set()

    def written(current: ExecutionPlan) -> None:
        for step in current.steps:
            writes.update(step.write_symbols)
            if isinstance(step, ConditionalRegion):
                written(step.then_plan)
                written(step.else_plan)

    written(plan)
    layout_setup: list[str] = []
    for i, a in enumerate(arrays):
        for b in arrays[:i]:
            if a in writes or b in writes:
                lines += [
                    f"    if ({a.cpp_name}_handle == {b.cpp_name}_handle)",
                    '        return fort_scope_report_error(FORT_SCOPE_ALIAS, "writable entry arguments alias");',
                ]
        field = a.cpp_name + "_layout"
        layout_setup += [
            f"    fort_scope_layout {field}{{}};",
            f"    FORT_SHARED_CHECK(fort_scope_layout_get(fort_context, {a.cpp_name}_handle, &{field}));",
            f"    if ({field}.rank != {a.rank} || {field}.type != {TYPES[a.dtype][0]} ||",
            f"        {field}.element_bytes != sizeof({cpp_type(a)}))",
            '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "entry layout/type mismatch");',
            f"    auto *{a.cpp_name} = static_cast<{cpp_type(a)} *>({field}.host);",
            f"    {cpp_type(a)} *{a.cpp_name}_device = nullptr;",
        ]
        layout_setup += [
            f"    const std::size_t {dimension_name(a, k + 1)} = {field}.extents[{k}];"
            for k in range(a.rank)
        ]
    setup += layout_setup
    lines += setup
    # A region may be independent only for some values of the entry's scalars. For others the entry does
    # nothing and says so; its caller still has the original statements.
    assumptions = [
        expression
        for region in plan.regions
        for expression in region.assumptions
    ]
    lines += [
        f"    if (!{render_wide_condition(expression)}) return FORT_SCOPE_DECLINED;"
        for expression in assumptions
    ]
    lines += [
        f"    {cpp_type(s)} {s.cpp_name};" for s in host_symbols(function, plan)
    ]
    for s in arrays:
        if s.intent == "out":
            lines += [
                f"    FORT_SHARED_CHECK(fort_scope_forget_definition(fort_context, {s.cpp_name}_handle));"
            ]
    lines += ["    const bool fort_gpu_requested = fort_mode == 1;"]

    def prefetch(symbols: Set[Symbol]) -> list[str]:
        ordered = [s for s in arrays if s in symbols]
        if not ordered:
            return []
        result = [
            "{",
            f"    fort_scoped::AccessBatch<{capacity}> fort_metadata(fort_context);",
            "    fort_scope_access fort_read{}; fort_read.flags = FORT_SCOPE_READ_ALL;",
        ]
        for s in ordered:
            result += [
                f"    FORT_SHARED_CHECK(fort_metadata.add({array_argument(s)}, fort_read));"
            ]
        return [
            *result,
            "    FORT_SHARED_CHECK(fort_metadata.begin(false));",
            "    FORT_SHARED_CHECK(fort_metadata.finish());",
            "}",
        ]

    def expression_reads(expressions: Iterable[Expr]) -> set[Symbol]:
        return {
            n.symbol
            for e in expressions
            for n in walk_expr(e)
            if isinstance(n, ArrayAccess)
        }

    def bounds(region: ParallelRegion) -> list[str]:
        result: list[str] = []
        for axis, loop in enumerate(region.loops):
            active = " && ".join(
                f"fort_internal_extent{k} > 0" for k in range(axis)
            )
            expressions = loop.header_expressions()
            reads = prefetch(expression_reads(expressions))
            if reads:
                result += [f"if ({active or 'true'}) {{", *indent(reads), "}"]
            result += _loop_snapshot(loop, str(axis), active or None)
        factors = tuple(
            f"fort_internal_extent{a}"
            for a in region_schedule(region).axis_order
        )
        return [*result, *checked_product("fort_internal_total", factors)]

    def descriptors(unit: Unit) -> list[str]:
        result = [
            f"fort_scoped::AccessBatch<{capacity}> fort_access(fort_context);",
            "bool fort_valid = true;",
        ]
        checked = any(
            isinstance(node, ArrayAccess)
            for fp in unit.footprints
            for box in (*fp.reads, *fp.writes)
            for expression in (*box.lower, *box.upper)
            for node in walk_expr(expression)
        )
        if checked:
            result += ["offload::Data d;"]
        value: Callable[[Expr], str] = (
            (lambda expression: _query_expression(expression, {}))
            if checked
            else query_expression
        )
        invalid = 'return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "invalid physical entry footprint");'

        for fp in unit.footprints:
            s = fp.symbol
            prefix = "fort_effect_" + s.cpp_name
            result += [f"fort_scope_access {prefix}{{}};"]
            if protected_footprints[unit.region.id]:
                # Evaluating a section's affine offset can itself read the
                # protected scalar. Conservative native effects need no such
                # evaluation; preserve the payload and its original IF guard.
                flags = (1 if fp.reads or fp.full_read else 0) | (
                    2 if fp.writes or fp.full_write else 0
                )
                result += [
                    f"{prefix}.flags = {flags};",
                    f"FORT_SHARED_CHECK(fort_access.add({array_argument(s)}, {prefix}));",
                ]
                continue
            for label, boxes, full, flag in (
                ("read", fp.reads, fp.full_read, "FORT_SCOPE_READ_ALL"),
                ("write", fp.writes, fp.full_write, "FORT_SCOPE_WRITE_ALL"),
            ):
                if full:
                    result += [f"{prefix}.flags |= {flag};"]
                    continue
                if not boxes:
                    continue
                fallback_var = f"{prefix}_{label}_fallback"
                if not fp.exact:
                    result += [f"bool {fallback_var} = false;"]
                for i, box in enumerate(boxes):
                    base = f"{prefix}_{label}_{i}"
                    result += [
                        f"std::size_t {base}_lower[{s.rank}]{{}}, {base}_upper[{s.rank}]{{}};"
                    ]
                    for axis, (lo, hi) in enumerate(
                        zip(box.lower, box.upper, strict=True)
                    ):
                        if fp.exact:
                            result += [
                                "{",
                                f"    const auto lo = offload::index({value(lo)}, fort_valid);",
                                f"    const auto hi = offload::index({value(hi)}, fort_valid);",
                                f"    if ({'!d.valid || ' if checked else ''}!fort_valid || lo < 1 || hi < lo || static_cast<unsigned long long>(hi) > {dimension_name(s, axis + 1)})",
                                "        " + invalid,
                                f"    {base}_lower[{axis}] = static_cast<std::size_t>(lo-1);",
                                f"    {base}_upper[{axis}] = static_cast<std::size_t>(hi);",
                                "}",
                            ]
                        else:
                            result += [
                                "{",
                                f"    const auto lo = offload::index({value(lo)}, fort_valid);",
                                f"    const auto hi = offload::index({value(hi)}, fort_valid);",
                                f"    const auto dim = {dimension_name(s, axis + 1)};",
                                f"    if ({'!d.valid || ' if checked else ''}!fort_valid || dim == 0 || hi < 1 || static_cast<unsigned long long>(lo > 0 ? lo : 1) > dim || hi < lo) {{",
                                f"        {fallback_var} = true;",
                                "    } else {",
                                "        const auto lo_c = lo < 1 ? 1LL : static_cast<long long>(lo);",
                                "        const auto hi_c = static_cast<unsigned long long>(hi) > dim ? static_cast<long long>(dim) : static_cast<long long>(hi);",
                                f"        {base}_lower[{axis}] = static_cast<std::size_t>(lo_c - 1);",
                                f"        {base}_upper[{axis}] = static_cast<std::size_t>(hi_c);",
                                "    }",
                                "}",
                            ]
                items = ", ".join(
                    f"{{{prefix}_{label}_{i}_lower, {prefix}_{label}_{i}_upper}}"
                    for i in range(len(boxes))
                )
                result += [
                    f"fort_scope_section {prefix}_{label}s[] = {{{items}}};"
                ]
                if fp.exact:
                    result += [
                        f"{prefix}.{label}_count = {len(boxes)}; {prefix}.{label}s = {prefix}_{label}s;"
                    ]
                    if label == "write":
                        result += [
                            f"{prefix}.overwrite_count = {len(boxes)}; {prefix}.overwrites = {prefix}_writes;"
                        ]
                else:
                    result += [
                        f"if ({fallback_var}) {{ {prefix}.flags |= {flag}; }} else {{ "
                        f"{prefix}.{label}_count = {len(boxes)}; {prefix}.{label}s = {prefix}_{label}s; }}"
                    ]
            result += [
                f"FORT_SHARED_CHECK(fort_access.add({array_argument(s)}, {prefix}));"
            ]
        return result

    def host(step: HostBlock, executable: Sequence[str]) -> list[str]:
        touched = set(step.read_symbols) | set(step.write_symbols)
        # Layout acquisition above has already checked this array-bearing
        # entry's context. Pure local integer/logical setup has no coherent
        # storage access or floating-point effect to publish. In particular,
        # loop-header snapshots must not open empty host transactions.
        local_setup = arrays and not touched.intersection(arrays)
        if local_setup:
            for assignment in step.assignments:
                if (
                    not isinstance(assignment.target, Reference)
                    or assignment.target.symbol.parameter
                    or assignment.target.symbol.dtype
                    not in {ScalarType.INTEGER, ScalarType.LOGICAL}
                ):
                    local_setup = False
                    break
                if any(
                    (
                        isinstance(node, Reference)
                        and node.symbol.dtype
                        not in {ScalarType.INTEGER, ScalarType.LOGICAL}
                    )
                    or (
                        isinstance(node, (Literal, IntrinsicCall))
                        and node.dtype
                        not in {ScalarType.INTEGER, ScalarType.LOGICAL}
                    )
                    for node in walk_expr(assignment.value)
                ):
                    local_setup = False
                    break
        if local_setup:
            return ["fort_entry_work_started=true;", *executable]
        result = [
            "{",
            f"    fort_scoped::AccessBatch<{capacity}> fort_host(fort_context);",
        ]
        for s in arrays:
            if s in touched:
                flags = (1 if s in step.read_symbols else 0) | (
                    2 if s in step.write_symbols else 0
                )
                result += [
                    f"    fort_scope_access fort_effect_{s.id}{{}}; fort_effect_{s.id}.flags = {flags};",
                    f"    FORT_SHARED_CHECK(fort_host.add({array_argument(s)}, fort_effect_{s.id}));",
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

    graph_launch_groups: dict[int, GraphLaunchGroup] = {}

    def queued_task(
        step: ParallelRegion, *, accepted: Sequence[str]
    ) -> list[str]:
        if not graph_group_eligible((step,), units, protected):
            return []
        key = int(
            sha256(f"{name}:graph:{step.id}".encode()).hexdigest()[:16], 16
        )
        graph_launch_groups[key] = {"key": key, "regions": [step.id]}
        return generate_graph_group(
            (step,),
            units=units,
            arrays=arrays,
            capacity=capacity,
            bounds=bounds,
            descriptors=descriptors,
            group_key=key,
            fallback=(),
            accepted=accepted,
            condition="fort_gpu",
            prepared_access="fort_access",
        )

    def merged_launch(
        group: Sequence[ParallelRegion], fallback: Sequence[str]
    ) -> list[str]:
        key = int(
            sha256(
                f"{name}:group:{'-'.join(str(region.id) for region in group)}".encode()
            ).hexdigest()[:16],
            16,
        )
        graph_launch_groups[key] = {
            "key": key,
            "regions": [region.id for region in group],
        }
        position = (
            f'fort_scoped::TracePosition fort_worker_trace(fort_context, "{procedure_id}", '
            f'"{implementation_ids[group[0].id, "cuda"]}");'
        )
        return generate_graph_group(
            group,
            units=units,
            arrays=arrays,
            capacity=capacity,
            bounds=bounds,
            descriptors=descriptors,
            group_key=key,
            fallback=fallback,
            accepted=("fort_entry_work_started = true;",),
            condition="fort_gpu_requested",
            merged=True,
            prologue=(position,),
        )

    group_first = {group[0].id: group for group in merged_launches}
    group_last = {group[-1].id: group for group in merged_launches}

    def execution(current: ExecutionPlan) -> list[str]:
        result: list[str] = []
        group_start = None
        for step in current.steps:
            if isinstance(step, ConditionalRegion):
                result += prefetch(expression_reads((step.condition,)))
                result += [
                    f"if ({render_expression(step.condition)}) {{",
                    *indent(execution(step.then_plan)),
                    "} else {",
                    *indent(execution(step.else_plan)),
                    "}",
                ]
            elif isinstance(step, HostBlock):
                result += host(
                    step, [render_assignment(a) for a in step.assignments]
                )
            elif isinstance(step, ParallelRegion):
                unit = units[step.id]
                if step.id in group_first:
                    group_start = len(result)
                result += [
                    "{",
                    *indent(bounds(step)),
                    "    if (fort_internal_total) {",
                ]
                # A CUDA launch captures scalar values before its kernel body.
                # References preserve CPU guards, but cannot make that capture
                # lazy. Keep only the affected worker native; subsequent safe
                # workers can still use the same coherent device allocations.
                gpu_choice = (
                    "false" if protected[step.id] else "fort_gpu_requested"
                )
                body = [*descriptors(unit), f"bool fort_gpu = {gpu_choice};"]
                if protected[step.id]:
                    body += [
                        f'if (fort_gpu_requested) offload::decision_trace("{function.name}", "native-scoped-protected-scalar", 0, 1);'
                    ]
                body += [trace_worker(step)]
                enqueue = queued_task(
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
                body += [
                    "int fort_status = fort_access.begin(fort_gpu);",
                    "if (fort_gpu && (fort_status == FORT_SCOPE_RESOURCE || fort_status == FORT_SCOPE_BOUNDARY)) {",
                    f'    offload::decision_trace("{function.name}", fort_status == FORT_SCOPE_RESOURCE ? "native-scoped-resource" : "native-scoped-boundary", 0, 1);',
                    "    fort_gpu = false;",
                    "    " + trace_cpu(step),
                    "    fort_status = fort_access.begin(false);",
                    "}",
                    "FORT_SHARED_CHECK(fort_status);",
                    "fort_scoped::GPUCall fort_gpu_call(fort_context);",
                    "if (fort_gpu) {",
                    "    fort_status = fort_gpu_call.begin();",
                    "    if (fort_status == FORT_SCOPE_RESOURCE) {",
                    "        fort_access.cancel(); fort_gpu = false;",
                    "        " + trace_cpu(step),
                    f'        offload::decision_trace("{function.name}", "native-scoped-gpu-setup", 0, 1);',
                    "        fort_status = fort_access.begin(false);",
                    "    }",
                    "    FORT_SHARED_CHECK(fort_status);",
                    "}",
                ]
                for s in arrays:
                    pointer = f"static_cast<{cpp_type(s)} *>(fort_access.device({s.cpp_name}_handle))"
                    body += [f"if (fort_gpu) {s.cpp_name}_device = {pointer};"]
                body += [
                    "fort_access.executing();",
                    *(["fort_entry_work_started=true;"]),
                    "if (fort_gpu) {",
                    *indent(
                        generate_launch(
                            step,
                            stream="static_cast<cudaStream_t>(fort_gpu_call.stream)",
                            prepared_bounds=True,
                            error_check="if (const auto error = cudaGetLastError(); error != cudaSuccess) return fort_scope_execution_error(fort_context, cudaGetErrorString(error));",
                            launch_record="FORT_SHARED_CHECK(fort_scope_note_launch(fort_context));",
                        )
                    ),
                    "} else {",
                ]
                bound_args = (
                    "".join(
                        f", fort_internal_lower{a}, fort_internal_stride{a}, fort_internal_extent{a}"
                        for a in range(len(step.loops))
                    )
                    + ", fort_internal_total"
                )
                arguments = (
                    worker_arguments
                    + "".join(f", {s.cpp_name}" for s in captures[step.id])
                    + bound_args
                )
                cpu = [
                    "#ifdef _OPENMP",
                    "if (omp_in_parallel()) {",
                    f"    cpu_{step.id}({arguments}, 0, 1);",
                    "} else {",
                    f"    #pragma omp parallel num_threads({config.host_threads})",
                    "    {",
                    f"        cpu_{step.id}({arguments}, omp_get_thread_num(), omp_get_num_threads());",
                    "    }",
                    "}",
                    "#else",
                    f"cpu_{step.id}({arguments}, 0, 1);",
                    "#endif",
                ]
                body += [
                    *indent(cpu),
                    "}",
                    "FORT_SHARED_CHECK(fort_access.finish());",
                ]
                if enqueue:
                    body += ["}"]
                result += [*indent(body, 2), "    }", "}"]
                if step.id in group_last:
                    # The members' own code, emitted just above, is the fallback.
                    result[group_start:] = merged_launch(
                        group_last[step.id], result[group_start:]
                    )
            else:
                raise TypeError(step)
        return result

    lines += [
        *indent(execution(plan)),
        "    return FORT_SCOPE_OK;",
        *(
            [
                "    }();",
                "    if (fort_entry_result && fort_entry_work_started)",
                '        return fort_scope_execution_error(fort_context, "borrowed numerical entry failed after execution started; unsafe replay prohibited");',
                "    return fort_entry_result;",
            ]
        ),
        "}",
    ]
    lines += ["}", "#undef FORT_SHARED_CHECK", ""]
    parameters = [
        "fort_context",
        "fort_mode",
        *[array_argument(s) for s in arrays],
        *[s.cpp_name for s in scalars],
    ]
    fortran = [
        f"module {name}",
        "  use iso_c_binding",
        "  implicit none",
        "  private",
        "  public :: run",
        "  interface",
    ]
    fortran += _fortran_list(
        "function run(",
        parameters,
        f") bind(C, name='{c_name}') result(fort_status)",
        4,
    )
    fortran += [
        "      import :: c_int, c_int64_t, c_double, c_float, c_bool",
        "      integer(c_int) :: fort_status",
        "      integer(c_int64_t), value :: fort_context",
        "      integer(c_int), value :: fort_mode",
    ]
    fortran += [
        f"      integer(c_int64_t), value :: {s.cpp_name}_handle"
        for s in arrays
    ]
    fortran += [
        f"      {TYPES[s.dtype][1]}, intent(in)"
        + (", value" if s.by_value else "")
        + f" :: {s.cpp_name}"
        for s in scalars
    ]
    fortran += ["    end function"]
    fortran += ["  end interface", f"end module {name}", ""]
    report: ScopedReport = {
        "schema_version": 1,
        "abi_version": 1,
        "entry_abi_version": ENTRY_ABI_VERSION,
        "numerical_contract": numerical_build_contract(),
        "entry": c_name,
        "fortran_module": name,
        "fortran_procedure": "run",
        "cuda_source": "shared_entry.cu",
        "fortran_source": "shared_interface.f90",
        "array_parameters": [
            {
                "name": s.name,
                "rank": s.rank,
                "dtype": s.dtype.value,
                "written": s in writes,
            }
            for s in arrays
        ],
        "scalar_parameters": [
            {
                "name": s.name,
                "dtype": s.dtype.value,
                "passing": "value" if s.by_value else "reference",
            }
            for s in scalars
        ],
        "argument_order": [
            "context",
            "mode",
            *[s.name for s in arrays],
            *[s.name for s in scalars],
        ],
        "modes": {"native": 0, "gpu": 1},
        # With conditions, the entry returns FORT_SCOPE_DECLINED where one does not hold.
        "conditions": [
            render_wide_condition(expression) for expression in assumptions
        ],
        "numerical_environment": {
            "required": function.requires_numerical_environment,
            "check": "fort_runtime::numerical_environment_supported",
        },
        "runtime_provenance": provenance.public(),
        "host_threads": config.host_threads,
        "definition_changes": [s.name for s in arrays if s.intent == "out"],
        "parallel_regions": len(plan.regions),
        "source": function.source,
        "region_execution": [
            {
                "region": r.id,
                "gpu_available": not protected[r.id],
                "protected_scalars": [
                    s.name for s in sorted(protected[r.id], key=lambda s: s.id)
                ],
                "native_footprints": "whole-resource"
                if protected_footprints[r.id]
                else "physical-sections",
                "reason": "CUDA value capture would evaluate a protected scalar"
                if protected[r.id]
                else None,
                # The loops whose iterations run at the same time, and those inside them that run one
                # iteration after another.
                "parallel_loops": len(r.loops),
                "sequential_loops": sum(1 for _ in all_loops(r.body)),
            }
            for r in plan.regions
        ],
        "graph_execution": {
            "abi_version": 1,
            "runtime_api": "fort_scope_graph_enqueue_v1",
            "groups": list(graph_launch_groups.values()),
        },
    }
    return ScopedEmission(
        numerical_source_prologue() + "\n".join(lines),
        "\n".join(fortran),
        report,
    )
