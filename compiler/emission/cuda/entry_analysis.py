"""What an entry is called and what its plan says of its regions, worked out before any of its code is written."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
from pathlib import Path

from compiler.emission.common.schedules import region_schedule
from compiler.emission.common.symbols import host_symbols, region_symbols
from compiler.emission.cuda.graphs import graph_group_eligible
from compiler.emission.cuda.kernels import kernel_arguments
from compiler.ir import (
    CompilationError,
    ConditionalRegion,
    ExecutionPlan,
    Expr,
    FunctionIR,
    HostBlock,
    ParallelRegion,
    Reference,
    ScalarType,
    Symbol,
    block_writes,
    referenced_symbols,
)
from compiler.offload.analysis import (
    Unit,
    _unit_footprints,
    protected_scalar_inputs,
)
from compiler.offload.sections import must_overlap
from compiler.scopes.provenance import Provenance

ENTRY_ABI_VERSION = 3

# The hexadecimal digits of an entry's identity that name its module and its C function.
_NAME_DIGITS = 12
# The hexadecimal digits of the hash that is the key of a queued launch: sixty-four bits.
_KEY_DIGITS = 16

# The implementations of a region that the provenance of an entry records.
_BACKENDS = ("cuda", "generated_cpu")

# CUDA takes this many bytes of the arguments of one launch, and a launch of several regions passes every
# member's arguments, at most ``_ARGUMENT_BYTES`` each: the members may have as many as leave a quarter free.
_LAUNCH_ARGUMENT_BYTES = 4096
_ARGUMENT_BYTES = 8
_MERGED_ARGUMENTS = _LAUNCH_ARGUMENT_BYTES * 3 // 4 // _ARGUMENT_BYTES


# The parts of a plan that only report on it: its reports, the dependence report of a region and why an
# index was widened. They do not change what the entry runs.
_REPORTS = frozenset({"reports", "report", "reason"})


def _canonical(value: object, root: str) -> str:
    """A plan, or part of one, as text without its reports and with ``root``, the directory of its source, as one
    placeholder."""
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__
            + "("
            + ", ".join(
                f"{item.name}={_canonical(getattr(value, item.name), root)}"
                for item in fields(value)
                if item.name not in _REPORTS
            )
            + ")"
        )
    if isinstance(value, tuple | list):
        return "(" + ", ".join(_canonical(item, root) for item in value) + ")"
    if isinstance(value, set | frozenset):
        return (
            "{"
            + ", ".join(sorted(_canonical(item, root) for item in value))
            + "}"
        )
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(
                f"{_canonical(key, root)}: {_canonical(item, root)}"
                for key, item in value.items()
            )
            + "}"
        )
    return repr(value).replace(root, "<source>")


@dataclass(frozen=True)
class EntryIdentity:
    """The names an entry is known by and the records of what it runs."""

    # The Fortran module of the entry's interface, and the C function it binds.
    name: str
    c_name: str
    procedure_id: str
    # The record of each region's implementation, by the region's id and the backend.
    implementations: Mapping[tuple[int, str], str]
    provenance: Provenance

    @classmethod
    def of(cls, function: FunctionIR, plan: ExecutionPlan) -> EntryIdentity:
        procedure = f"{function.module.lower()}::{function.name.lower()}"
        # What the entry is, not where it was compiled nor what its reports say: the same entry has the same
        # names in a preparation of the same sources anywhere.
        identity = f"entry-abi:{ENTRY_ABI_VERSION}:{procedure}:{_canonical(plan, str(Path(function.source).parent))}"
        identity += ":dependency-task-graph-v1"
        if function.requires_numerical_environment:
            identity += ":numerical-environment:nearest-nontrapping-v1"
        numerical = sha256(identity.encode()).hexdigest()
        name = "fort_shared_" + numerical[:_NAME_DIGITS]
        # The trace ids name the source by its file name: like the entry's name, they do not depend on where
        # it was compiled.
        provenance = Provenance()
        source = Path(function.source).name
        procedure_id = provenance.add(
            "procedure",
            procedure=procedure,
            source=source,
            numerical_identity=numerical,
        )
        implementations = {
            (region.id, backend): provenance.add(
                "implementation",
                procedure_id=procedure_id,
                procedure=procedure,
                source=source,
                region=region.id,
                backend=backend,
                numerical_identity=numerical,
            )
            for region in plan.regions
            for backend in _BACKENDS
        }
        return cls(
            name, "cpp_" + name, procedure_id, implementations, provenance
        )

    def graph_key(self, kind: str, regions: Sequence[ParallelRegion]) -> int:
        """The key under which the runtime keeps the launch of the regions; ``kind`` tells a group from a task."""
        members = "-".join(str(region.id) for region in regions)
        return int(
            sha256(f"{self.name}:{kind}:{members}".encode()).hexdigest()[
                :_KEY_DIGITS
            ],
            16,
        )

    def trace_device(self, region: ParallelRegion) -> str:
        """The statement that marks what follows as the region's kernel."""
        return (
            f'fort_scoped::TracePosition fort_worker_trace(fort_context, "{self.procedure_id}", '
            f'"{self.implementations[region.id, "cuda"]}");'
        )

    def trace_worker(self, region: ParallelRegion) -> str:
        """The statement that marks what follows as the region's kernel or its host worker, as ``fort_gpu`` says."""
        return (
            f'fort_scoped::TracePosition fort_worker_trace(fort_context, "{self.procedure_id}", '
            f'fort_gpu ? "{self.implementations[region.id, "cuda"]}" : '
            f'"{self.implementations[region.id, "generated_cpu"]}");'
        )

    def trace_cpu(self, region: ParallelRegion) -> str:
        """The statement that marks what follows as the region's host worker after all."""
        return f'fort_worker_trace.implementation("{self.implementations[region.id, "generated_cpu"]}");'


@dataclass(frozen=True)
class EntryAnalysis:
    """What the emitters of an entry need to know of its parameters and regions."""

    arrays: tuple[Symbol, ...]
    scalars: tuple[Symbol, ...]
    # The locals that host code or a launch reads.
    host_locals: tuple[Symbol, ...]
    # Per region: its footprints, the scalar inputs a launch must not read early, whether a footprint reads one
    # of them, and the host locals its host worker takes.
    units: Mapping[int, Unit]
    protected: Mapping[int, Set[Symbol]]
    protected_footprints: Mapping[int, bool]
    captures: Mapping[int, tuple[Symbol, ...]]
    # The arrays some step of the plan writes.
    written: frozenset[Symbol]
    # The conditions on the entry's scalars under which every region is independent.
    assumptions: tuple[Expr, ...]
    # The runs of adjacent regions that one launch can execute.
    merged_launches: tuple[tuple[ParallelRegion, ...], ...]

    @classmethod
    def of(cls, function: FunctionIR, plan: ExecutionPlan) -> EntryAnalysis:
        arrays = tuple(symbol for symbol in function.parameters if symbol.rank)
        scalars = tuple(
            symbol for symbol in function.parameters if not symbol.rank
        )
        if any(symbol.intent != "in" for symbol in scalars):
            raise CompilationError(
                "shared numerical entries require read-only scalar parameters"
            )
        invariants: dict[int, frozenset[Symbol]] = {}
        _collect_invariants(plan, function.parameters, invariants)
        units = {
            region.id: _unit_footprints(region, invariants[region.id])
            for region in plan.regions
        }
        protected = {
            region.id: protected_scalar_inputs(
                region, frozenset(function.parameters)
            )
            for region in plan.regions
        }
        protected_footprints = {
            region.id: any(
                referenced_symbols(expression) & protected[region.id]
                for footprint in units[region.id].footprints
                for box in (*footprint.reads, *footprint.writes)
                for expression in (*box.lower, *box.upper)
            )
            for region in plan.regions
        }
        host_locals = host_symbols(function, plan)
        return cls(
            arrays,
            scalars,
            host_locals,
            units,
            protected,
            protected_footprints,
            {
                region.id: _captures(region, host_locals)
                for region in plan.regions
            },
            frozenset(_written_arrays(plan)),
            tuple(
                expression
                for region in plan.regions
                for expression in region.assumptions
            ),
            tuple(_launch_groups(plan, units, protected)),
        )


def _collect_invariants(
    plan: ExecutionPlan,
    available: Iterable[Symbol],
    invariants: dict[int, frozenset[Symbol]],
) -> set[Symbol]:
    """Record per region the symbols whose values the host holds when the region starts and the region keeps.

    Returns those that the host holds after the plan.
    """
    scoped = set(available)
    for step in plan.steps:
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
            invariants[step.id] = frozenset(scoped - written)
            scoped -= written
        elif isinstance(step, ConditionalRegion):
            scoped = _collect_invariants(
                step.then_plan, scoped, invariants
            ) & _collect_invariants(step.else_plan, scoped, invariants)
    return scoped


def _captures(
    region: ParallelRegion, host_locals: Iterable[Symbol]
) -> tuple[Symbol, ...]:
    """The host locals that the region's body or the headers of its loops name."""
    used = set(region_symbols(region))
    for loop in region.loops:
        for expression in loop.header_expressions():
            used.update(referenced_symbols(expression))
    return tuple(symbol for symbol in host_locals if symbol in used)


def _written_arrays(plan: ExecutionPlan) -> set[Symbol]:
    writes: set[Symbol] = set()
    for step in plan.steps:
        writes.update(step.write_symbols)
        if isinstance(step, ConditionalRegion):
            writes |= _written_arrays(step.then_plan) | _written_arrays(
                step.else_plan
            )
    return writes


def _launch_groups(
    plan: ExecutionPlan,
    units: Mapping[int, Unit],
    protected: Mapping[int, Set[Symbol]],
) -> list[tuple[ParallelRegion, ...]]:
    """Runs of adjacent regions that one launch can execute concurrently.

    Where one member writes an array that another touches, their sections are
    not known to meet: the two ghost layers of opposite faces, say. Sections
    that meet whatever the bounds are keep their regions apart. Anything short
    of that is left to the runtime, which rechecks the actual sections; the
    entry keeps its one-kernel-per-region path for a launch the runtime refuses.
    """
    groups, run = list[tuple[ParallelRegion, ...]](), list[ParallelRegion]()
    for step in plan.steps:
        if isinstance(step, ConditionalRegion):
            _close(groups, run)
            groups.extend(_launch_groups(step.then_plan, units, protected))
            groups.extend(_launch_groups(step.else_plan, units, protected))
            continue
        if isinstance(step, HostBlock):
            _close(groups, run)
            continue
        member = graph_group_eligible(step, protected)
        if (
            member
            and all(
                _independent(units[earlier.id], units[step.id])
                for earlier in run
            )
            and sum(len(kernel_arguments(region)) for region in (*run, step))
            <= _MERGED_ARGUMENTS
        ):
            run.append(step)
            continue
        _close(groups, run)
        if member:
            run.append(step)
    _close(groups, run)
    return groups


def _close(
    groups: list[tuple[ParallelRegion, ...]], run: list[ParallelRegion]
) -> None:
    """End a run of adjacent regions: it is a group where it has more than one."""
    if len(run) > 1:
        groups.append(tuple(run))
    run.clear()


def _arrays_read(unit: Unit) -> set[Symbol]:
    return {
        footprint.symbol
        for footprint in unit.footprints
        if footprint.reads or footprint.full_read
    }


def _arrays_written(unit: Unit) -> set[Symbol]:
    return {
        footprint.symbol
        for footprint in unit.footprints
        if footprint.writes or footprint.full_write
    }


def _independent(first: Unit, second: Unit) -> bool:
    """Whether one launch may run both regions: nothing says that one touches what the other writes."""
    if (
        region_schedule(first.region).cuda_threads
        != region_schedule(second.region).cuda_threads
    ):
        return False
    shared = (
        _arrays_written(first)
        & (_arrays_read(second) | _arrays_written(second))
    ) | (_arrays_written(second) & _arrays_read(first))
    if not shared:
        return True
    # Both members run, so each of their loops has an iteration.
    running = [
        (loop.lower, loop.upper)
        for unit in (first, second)
        for loop in unit.region.loops
        if loop.step == 1
    ]
    for mine in first.footprints:
        for theirs in second.footprints:
            if mine.symbol is not theirs.symbol or mine.symbol not in shared:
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
            if any(must_overlap(one, other, running) for one, other in pairs):
                return False
    return True
