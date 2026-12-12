#!/usr/bin/env python3
"""Build and compare the current resident ELMM and its native reference."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

import source_cache
from application_basis import application_paths, digest, prepare_application_basis
from configuration import parse_domain_size_spec, parse_grid_spec, prepare_config
from elmm_cases import compare_outputs, read_outputs, select_configuration
from fields import Field, compare_fields, fields
from validation import VTK, compare_vtk, read_vtk, validate_log
from workflow import COMPILER, doctor, plot_experiment, source_identity

# ELMM's resident build: a description, read by python -m compiler.resident, pins the source trees too. There
# is one of ELMM's master branch, which a comparison takes unless it is told otherwise, and one of the head of
# its development branch.
APPLICATION = COMPILER / "benchmarks/elmm"
DESCRIPTIONS = {name: APPLICATION / (name + ".toml") for name in ("master", "dev")}
REQUIRED_FIELDS = {
    "fields-" + name + ".bin"
    for name in ["U", "V", "W", "Pr", "Viscosity", "U2", "V2", "W2", "Ustar", "Vstar", "Wstar"]
}


class FieldPolicy(TypedDict):
    """How the dumped fields of two runs are read and compared."""

    dtype: str
    atol: float
    rtol: float
    metadata_format: str


FIELD_POLICY: FieldPolicy = {
    "dtype": "float64",
    "atol": 1e-6,
    "rtol": 1e-5,
    "metadata_format": "storage-shape-bounds-v1",
}
NATURAL_CHANNEL_FIELDS = {
    "fields-" + name + ".bin"
    for name in [
        "Moisture",
        "Pr",
        "Pr_avg",
        "Scalar",
        "Scalar_avg",
        "TDiff",
        "Temperature",
        "U",
        "U2",
        "U_avg",
        "Ustar",
        "V",
        "V2",
        "V_avg",
        "Viscosity",
        "Vstar",
        "W",
        "W2",
        "W_avg",
        "Wstar",
    ]
}
NATURAL_CHANNEL_OUTPUTS = {
    "out.vtk",
    "avg.vtk",
    "U.vtk",
    "V.vtk",
    "W.vtk",
    "Uavg.vtk",
    "Vavg.vtk",
    "Wavg.vtk",
    "Retau.unf",
    "times.unf",
    "frame-y-times.txt",
    "frame-z-times.txt",
} | {f"frame-{axis}-{index}.vtk" for axis in ("y", "z") for index in range(51)}
PHASE_KEYS = (
    ("initialization", "initialization_seconds"),
    ("loop", "loop_seconds"),
    ("finalization", "finalization_seconds"),
)
NSYS_STATS_REPORTS = (
    "cuda_gpu_kern_sum",
    "cuda_api_sum",
    "cuda_gpu_mem_time_sum",
    "cuda_gpu_mem_size_sum",
)
# The result of one long-run comparison: whether it passed, and the errors it found.
Check: TypeAlias = dict[str, bool | int | float | str | None]


def find_nsys(nvcc: Path | None = None) -> tuple[str, str]:
    candidates: list[Path] = []
    found = shutil.which("nsys")
    if found:
        candidates.append(Path(found))
    if nvcc:
        sibling = nvcc.resolve().parent / "nsys"
        if sibling.is_file() and os.access(sibling, os.X_OK) and sibling not in candidates:
            candidates.append(sibling)
    errors: list[str] = []
    for candidate in candidates:
        probe = subprocess.run([str(candidate), "--version"], text=True, capture_output=True, check=False)
        if probe.returncode == 0:
            return str(candidate), probe.stdout.strip()
        detail = (probe.stderr or probe.stdout).strip()
        errors.append(f"{candidate}: {detail or f'exit status {probe.returncode}'}")
    if errors:
        raise RuntimeError("nsys is unavailable (" + "; ".join(errors) + ")")
    raise RuntimeError("nsys executable not found in PATH or alongside nvcc")


def run_nsys_profile(
    nsys_bin: str,
    binary: str,
    config: Path,
    configuration: Mapping[str, Any],
    directory: Path,
    env: Mapping[str, str],
    timeout: float,
    *,
    steps_cap: int | None = None,
) -> dict[str, Any]:
    run_dir = directory / "run"
    tmp_dir = directory / "tmp"
    directory.mkdir(parents=True, exist_ok=False)
    tmp_dir.mkdir(mode=0o700)
    shutil.copytree(config, run_dir, ignore=shutil.ignore_patterns("output"))
    profile_base = directory / "resident"
    argv = [
        str(nsys_bin),
        "profile",
        "--force-overwrite=true",
        "--trace=cuda,nvtx",
        # The generated kernels run as nodes of CUDA graphs. Traced per graph, a launch is one
        # event and its kernels are missing from every kernel report; trace the nodes instead.
        "--cuda-graph-trace=node",
        "--cuda-memory-usage=false",
        "--sample=none",
        "-o",
        str(profile_base),
        str(binary),
        *configuration["runtime_arguments"],
    ]
    profile_env = {**env, "TMPDIR": str(tmp_dir)}
    log_path = directory / "application.log"
    elapsed = command(argv, cwd=run_dir, env=profile_env, log=log_path, timeout=timeout)
    log = log_path.read_text(errors="replace")
    timing = validate_log(log, configuration["expected_max_steps"])
    report_file = profile_base.with_suffix(".nsys-rep")
    if not report_file.is_file():
        matches = sorted(directory.glob("resident*.nsys-rep"))
        if not matches:
            raise RuntimeError(f"nsys completed without producing a .nsys-rep file in {directory}")
        report_file = matches[0]
    stats_file = directory / "stats.txt"
    csv_files: dict[str, str] = {}
    stats_error: str | None = None
    stats_argv = [str(nsys_bin), "stats", "--force-export=true"]
    for report_name in NSYS_STATS_REPORTS:
        stats_argv.extend(["--report", report_name])
    stats_argv.append(str(report_file))
    try:
        command(stats_argv, cwd=directory, env=profile_env, log=stats_file, timeout=min(timeout, 300))
        csv_prefix = directory / "csv"
        csv_argv = [str(nsys_bin), "stats", "--format", "csv", "--output", str(csv_prefix)]
        for report_name in NSYS_STATS_REPORTS:
            csv_argv.extend(["--report", report_name])
        # The first call exported the profile, and this one reads that export. Given the report again, nsys
        # compares the times of the two files and stops where the export looks the older one, as it did on
        # the node's shared file system.
        exported = report_file.with_suffix(".sqlite")
        csv_argv.append(str(exported if exported.is_file() else report_file))
        csv_log = directory / "stats-csv.log"
        command(csv_argv, cwd=directory, env=profile_env, log=csv_log, timeout=min(timeout, 300))
        for report_name in NSYS_STATS_REPORTS:
            candidate = directory / f"csv_{report_name}.csv"
            if candidate.is_file():
                csv_files[report_name] = str(candidate)
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
        stats_error = str(error)
    return {
        "executable": str(nsys_bin),
        "directory": str(directory),
        "report_file": str(report_file),
        "stats_file": str(stats_file) if stats_file.is_file() else None,
        "csv_files": csv_files,
        "log": str(log_path),
        "argv": argv,
        "steps_cap": steps_cap,
        "wall_seconds": elapsed,
        "application_timing": timing,
        "reports": list(NSYS_STATS_REPORTS),
        "stats_error": stats_error,
    }


def summarize_phases(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[float] | float]] | None:
    timings: list[Mapping[str, Any]] = [row.get("application_timing") or {} for row in rows]
    present = [any(timing.get(key) is not None for _phase, key in PHASE_KEYS) for timing in timings]
    if not any(present):
        return None
    phases: dict[str, dict[str, list[float] | float]] = {}
    for phase, key in PHASE_KEYS:
        values: list[Any] = [timing.get(key) for timing in timings]
        if any(value is None or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"incomplete or invalid application phase timing: {key}")
        samples = [float(value) for value in values]
        phases[phase] = {"samples_seconds": samples, "median_seconds": statistics.median(samples)}
    return phases


def write(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def solver_identity(root: Path) -> dict[str, str | list[str]]:
    root = root.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "CMakeLists.txt",
            "dependencies.lock.json",
            "src",
            "include",
            "cmake",
            "docs",
        ],
        text=True,
    )
    return {"root": str(root), "revision": revision, "source_status": status.splitlines()}


def prepare_dependencies(
    directory: Path,
    *,
    description: Path,
    application: bool,
    vkfft: bool,
    solver: bool = False,
    cache: Path | None = None,
) -> Path:
    """Check the inputs that ``description`` pins out under ``directory``, from the source cache ``cache`` if one
    is given.

    ``application`` asks for ELMM and PoisFFT, ``vkfft`` for VkFFT and ``solver`` for the device Poisson solver.
    """
    directory.mkdir(parents=True, exist_ok=False)
    pins = tomllib.loads(description.read_text())["inputs"]
    names = (["elmm", "PoisFFT"] if application else []) + (["VkFFT"] if vkfft else []) + (["solver"] if solver else [])
    for name in names:
        spec = pins[name]
        destination = directory / name
        print("Preparing pinned dependency:", name, spec["revision"], flush=True)
        commit = source_cache.checkout(spec["url"], spec["revision"], destination, cache)
        if commit != spec["revision"]:
            print("Pinned dependency", name, spec["revision"], "is commit", commit, flush=True)
        revision = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", str(destination), "status", "--porcelain"], text=True)
        if revision != commit or status:
            raise ValueError("Pinned dependency checkout is not clean: " + str(destination))
    return directory


def command(argv: Sequence[str | Path], *, cwd: Path, env: Mapping[str, str], log: Path, timeout: float) -> float:
    started = time.monotonic()
    process = None
    try:
        with log.open("x", encoding="utf-8") as output:
            process = subprocess.Popen(
                [str(value) for value in argv],
                cwd=cwd,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            code = process.wait(timeout=timeout)
        if code:
            raise RuntimeError(f"Command failed with status {code}; see {log}")
        return time.monotonic() - started
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def verify_resident_execution(
    packages: Iterable[Mapping[str, Any]], trace: str, required_procedures: Iterable[str]
) -> dict[str, dict[str, int] | str]:
    """Require submitted GPU kernels, and reject observed generated-CPU work.

    A generated CUDA file or a GPU placement request does not establish actual
    execution. Match the runtime ledger to compiler-issued implementation IDs.
    This check is for traced milestones, outside untraced performance runs.
    """
    implementations: dict[str, tuple[str, str]] = {}
    for package in packages:
        for entry in package["entries"]:
            for record in entry["entry"]["runtime_provenance"]["records"]:
                if record["kind"] == "implementation":
                    implementations[record["id"]] = (entry["region"]["procedure"], record["backend"])
    kernels: Counter[str]
    native: Counter[str]
    kernels, native = Counter(), Counter()
    for line in trace.splitlines():
        event = re.match(r"FORT_SCOPED (\w+)", line)
        identity = re.search(r" implementation=([a-f0-9]{64})\b", line)
        if event is None or identity is None or identity[1] not in implementations:
            continue
        procedure, backend = implementations[identity[1]]
        if backend == "generated_cpu":
            native[procedure] += 1
        elif backend == "cuda" and event[1] in {"launch", "graph_kernel"}:
            kernels[procedure] += 1
    if native:
        raise ValueError("Resident entries executed on CPU: " + repr(dict(native)))
    missing = sorted(set(required_procedures) - kernels.keys())
    if missing:
        raise ValueError("No GPU kernel execution recorded for: " + ", ".join(missing))
    return {
        "gpu_kernels_by_procedure": dict(sorted(kernels.items())),
        "generated_cpu_events": dict(native),
        "evidence": "runtime launch/graph-kernel ledger matched to compiler implementation identities",
    }


def verify_residency(trace: str, steps: int) -> dict[str, int | str]:
    """Require that a traced run of ``steps`` time steps stayed on the device and solved its pressure there.

    A build can pass every comparison and still hand its fields back in each
    stage of each step: host code that the time step reaches ends the stay
    on the device, and the pressure solve then runs on the host, or a host
    statement takes the fields it uses and gives them back. The runtime
    counts the stays as storage generations, each device solve commits what
    the solver wrote from outside the entries, and each array that comes
    back is a download.
    """
    generations = [int(value) for value in re.findall(r"^FORT_SCOPED .*? generation=(\d+)\b", trace, re.MULTILINE)]
    epochs = max(generations, default=0)
    solves = len(re.findall(r"^FORT_SCOPED external_commit\b", trace, re.MULTILINE))
    if solves < steps:
        raise ValueError(f"The device solved the pressure {solves} times in {steps} time steps")
    if epochs > max(2, steps // 4):
        raise ValueError(f"The fields left the device and came back {epochs} times in {steps} time steps")
    # A host statement may also take a field for itself in every stage without ending the stay. A field is
    # an array at least half as large as the largest on the device. Each may come back once when the stay
    # ends and once for an output; beyond that, one a step is far below what a statement of the step costs.
    largest = max(
        (int(size) for size in re.findall(r"^FORT_SCOPED allocate .*? bytes=(\d+)\b", trace, re.MULTILINE)), default=0
    )
    downloads = [
        handle
        for size, handle in re.findall(
            r"^FORT_SCOPED download .*? bytes=(\d+)\b.*? buffer_handle=(\d+)\b", trace, re.MULTILINE
        )
        if largest and 2 * int(size) >= largest
    ]
    if len(downloads) > 2 * len(set(downloads)) + steps:
        raise ValueError(
            f"Fields came back from the device {len(downloads)} times in {steps} time steps, "
            f"{len(set(downloads))} different ones"
        )
    return {
        "epochs": epochs,
        "device_pressure_solves": solves,
        "field_downloads": len(downloads),
        "evidence": "storage generations, external commits and downloads of the runtime ledger",
    }


def application_environment(
    threads: int,
    gpu: str,
    cache: Path | None,
    *,
    traced: bool,
    resident_threads: int | None = None,
    device_budget: str | None = None,
    repeatable: bool = False,
) -> dict[str, str]:
    """The environment of one application run.

    ``threads`` is the OpenMP count the application starts with, the same for the native and the GPU
    run: ELMM's initial state depends on it. Each thread stays on a core of its own, next to the
    others' (``OMP_PROC_BIND=close``, ``OMP_PLACES=cores``): threads that move between cores lose
    their caches, which costs the native run time and makes it differ from one run to the next.
    ``resident_threads`` narrows the GPU run's team for the time its fields are on the device.
    ``device_budget`` states the device memory the GPU run may hold; without it the run takes what
    the device has free.

    ELMM leaves the schedule of its loops to ``OMP_SCHEDULE`` (``schedule(runtime)``). A run has none,
    as a plain run of ELMM has: the loops then take the OpenMP runtime's own schedule, which hands
    iterations out as threads ask for them, and sums that threads add up in parts differ in rounding
    from one run to the next. ``repeatable`` gives the loops the static schedule instead, under which
    a native run repeats itself: for a comparison that needs two runs to take the same steps. It is
    the slower of the two (by an eighth to a fifth of the time-stepping loop on six cores).
    """
    # No inherited application, runtime or solver switches.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("ELMM_", "FORT_", "POISSON_", "VKFFT_"))
        and name not in {"CUDA_LAUNCH_BLOCKING", "LD_PRELOAD", "OMP_SCHEDULE"}
    }
    env.update(
        OMP_NUM_THREADS=str(threads),
        OMP_DYNAMIC="FALSE",
        OMP_PROC_BIND="close",
        OMP_PLACES="cores",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if repeatable:
        env["OMP_SCHEDULE"] = "static"
    if traced:
        env["FORT_RUNTIME_TRACE"] = "1"
    if resident_threads is not None:
        env["FORT_RESIDENT_HOST_THREADS"] = str(resident_threads)
    if device_budget is not None:
        env["FORT_RESIDENT_DEVICE_BUDGET"] = device_budget
    env["CUDA_VISIBLE_DEVICES"] = gpu
    if cache is not None:
        env["POISSON_SOLVER_KERNEL_CACHE_DIR"] = str(cache)
    return env


def run_application(
    binary: str,
    config: Path,
    configuration: Mapping[str, Any],
    directory: Path,
    env: Mapping[str, str],
    timeout: float,
    expected_steps: int | None = None,
) -> tuple[dict[str, Any], dict[str, VTK], str]:
    shutil.copytree(config, directory, ignore=shutil.ignore_patterns("output"))
    argv = [str(binary), *configuration["runtime_arguments"]]
    elapsed = command(argv, cwd=directory, env=env, log=directory / "application.log", timeout=timeout)
    log = (directory / "application.log").read_text(errors="replace")
    timing = validate_log(log, configuration["expected_max_steps"], expected_completed_steps=expected_steps)
    vtk = read_outputs(directory / "output", read_vtk)
    return {"directory": str(directory), "argv": argv, "wall_seconds": elapsed, "application_timing": timing}, vtk, log


def compare_vtks(reference: Mapping[str, VTK], actual: Mapping[str, VTK], *, precision: str = "dp") -> dict[str, Any]:
    if precision == "sp":
        result = compare_outputs(
            reference,
            actual,
            lambda expected, observed, **_kw: compare_vtk(expected, observed, atol=5e-3, rtol=5e-3),
        )
    else:
        result = compare_outputs(reference, actual, compare_vtk)
    if not result["passed"]:
        raise ValueError("Final or averaged VTK comparison failed")
    return result


def field_policy(precision: str = "dp") -> FieldPolicy:
    if precision == "sp":
        return {**FIELD_POLICY, "dtype": "float32", "atol": 1.0, "rtol": 1e-2}
    return {**FIELD_POLICY, "dtype": "float64"}


def read_fields(
    directory: Path, expected_count: int | None = None, *, policy: FieldPolicy = FIELD_POLICY
) -> dict[str, Field]:
    paths = {path.name for path in directory.glob("fields-*.bin")}
    if not REQUIRED_FIELDS.issubset(paths):
        raise ValueError("Missing required full-precision diagnostic fields")
    active_policy = dict(policy)
    active_policy["field_count"] = len(paths) if expected_count is None else expected_count
    return fields(directory, active_policy)


def compare_long_vectors(
    reference: npt.NDArray[Any] | Sequence[float],
    actual: npt.NDArray[Any] | Sequence[float],
    *,
    criterion: str = "relative_l2",
) -> Check:
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if reference.shape != actual.shape:
        raise ValueError("Long-run comparison shape mismatch")
    if criterion not in {"relative_l2", "pointwise", "exact"}:
        raise ValueError("Unknown long-run comparison criterion")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(actual)):
        return {
            "passed": False,
            "values": int(reference.size),
            "criterion": criterion,
            "relative_l2": None,
            "max_absolute_error": None,
            "reason": "nonfinite input",
        }
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        error = actual - reference
        maximum = float(np.max(np.abs(error), initial=0))
        peak = float(np.max(np.abs(reference), initial=0))
    if not math.isfinite(maximum):
        return {
            "passed": False,
            "values": int(reference.size),
            "criterion": criterion,
            "relative_l2": None,
            "max_absolute_error": None,
            "reason": "nonfinite error",
        }
    relative = peak_relative = None
    if peak:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            peak_ratio = float(np.divide(maximum, peak))
            relative_ratio = (
                (peak_ratio * float(np.linalg.norm(error / maximum)) / float(np.linalg.norm(reference / peak)))
                if maximum
                else 0.0
            )
        peak_relative = peak_ratio if math.isfinite(peak_ratio) else None
        relative = relative_ratio if math.isfinite(relative_ratio) else None
    if criterion == "exact":
        passed = np.array_equal(reference, actual)
    elif criterion == "pointwise":
        passed = np.all(np.isclose(actual, reference, atol=FIELD_POLICY["atol"], rtol=FIELD_POLICY["rtol"]))
    else:
        passed = relative is not None and relative <= 0.01 if peak else maximum <= FIELD_POLICY["atol"]
    return {
        "passed": bool(passed),
        "values": int(reference.size),
        "criterion": criterion,
        "relative_l2": relative,
        "max_absolute_error": maximum,
        "max_error_relative_to_reference_peak": peak_relative,
    }


def compare_long_fields(actual: Mapping[str, Field], reference: Mapping[str, Field]) -> dict[str, dict[str, Any]]:
    pointwise = compare_fields(actual, reference, FIELD_POLICY)
    return {
        name: {**compare_long_vectors(reference[name][0], values), "pointwise": pointwise[name]}
        for name, (values, _layout) in actual.items()
    }


def compare_long_vtk(reference: VTK, actual: VTK) -> dict[str, Check]:
    shape, expected = reference
    actual_shape, observed = actual
    if shape != actual_shape or list(expected) != list(observed):
        raise ValueError("Long-run VTK dimensions or field labels differ")
    result: dict[str, Check] = {}
    count = math.prod(shape)
    for name, values in expected.items():
        candidate = observed[name]
        if values.typecode != candidate.typecode:
            raise ValueError("Long-run VTK field precision differs: " + name)
        exact = name.endswith("_COORDINATES") or name == "ptype"
        if not exact and len(values) == 3 * count:
            original = np.asarray(values).reshape(-1, 3)
            changed = np.asarray(candidate).reshape(-1, 3)
            for component in range(3):
                result[f"{name}[{component}]"] = compare_long_vectors(original[:, component], changed[:, component])
        else:
            result[name] = compare_long_vectors(values, candidate, criterion="exact" if exact else "relative_l2")
    return result


def compare_long_outputs(reference: Path, actual: Path) -> dict[str, Any]:
    expected = {str(path.relative_to(reference)): path for path in reference.rglob("*") if path.is_file()}
    observed = {str(path.relative_to(actual)): path for path in actual.rglob("*") if path.is_file()}
    if expected.keys() != observed.keys():
        missing = sorted(expected.keys() - observed.keys())
        extra = sorted(observed.keys() - expected.keys())
        raise ValueError(f"Long-run output inventory differs: missing={missing[:3]}, extra={extra[:3]}")
    results: dict[str, dict[str, Check]] = {}
    for name, path in sorted(expected.items()):
        candidate = observed[name]
        if path.suffix == ".vtk":
            final = name in {"out.vtk", "avg.vtk"}
            results[name] = compare_long_vtk(
                read_vtk(path, require_flow_fields=final), read_vtk(candidate, require_flow_fields=final)
            )
        elif name in {"Retau.unf", "times.unf"}:
            if path.stat().st_size % 8 or candidate.stat().st_size % 8:
                raise ValueError("Incomplete long-run output: " + name)
            original = np.fromfile(path, dtype="<f8")
            changed = np.fromfile(candidate, dtype="<f8")
            if name == "Retau.unf":
                if original.size % 2 or changed.size % 2:
                    raise ValueError("Incomplete long-run output: " + name)
                original, changed = original.reshape(-1, 2), changed.reshape(-1, 2)
                results[name] = {
                    field: compare_long_vectors(original[:, component], changed[:, component])
                    for component, field in enumerate(("Retau", "friction_velocity"))
                }
            else:
                results[name] = {"time": compare_long_vectors(original, changed, criterion="pointwise")}
        elif path.suffix == ".txt":
            original, changed = np.loadtxt(path, ndmin=2), np.loadtxt(candidate, ndmin=2)
            if original.shape != changed.shape:
                raise ValueError("Long-run output shape differs: " + name)
            results[name] = {"frame_index": compare_long_vectors(original[:, 0], changed[:, 0], criterion="exact")}
            for component in range(1, original.shape[1]):
                results[name][f"column{component}"] = compare_long_vectors(
                    original[:, component], changed[:, component], criterion="pointwise"
                )
        else:
            results[name] = {"bytes": {"passed": path.read_bytes() == candidate.read_bytes(), "criterion": "exact"}}
    return {
        "passed": all(row["passed"] for components in results.values() for row in components.values()),
        "output_count": len(results),
        "files": results,
    }


class FieldComparisonError(ValueError):
    def __init__(self, comparison: dict[str, dict[str, Any]], *, label: str | None = None) -> None:
        self.comparison = comparison
        failed = sorted((name, row) for name, row in comparison.items() if not row["passed"])
        details: list[str] = []
        for name, row in failed[:3]:
            maximum = row["max_absolute_error"]
            error = f"{maximum:.6g}" if maximum is not None else "nonfinite"
            details.append(f"{name} ({row['failed_values']}/{row['values']}, max_abs={error})")
        if len(failed) > 3:
            details.append(f"+{len(failed) - 3} more fields")
        prefix = f"{label}: " if label else ""
        super().__init__(prefix + "Full-precision field comparison failed: " + ", ".join(details))


def checked_fields(
    actual: Mapping[str, Field], reference: Mapping[str, Field], *, policy: FieldPolicy = FIELD_POLICY
) -> dict[str, dict[str, Any]]:
    result = compare_fields(actual, reference, policy)
    if not all(row["passed"] for row in result.values()):
        raise FieldComparisonError(result)
    return result


def inspect_diagnostics(directory: Path) -> None:
    shape_file = directory / "native-reference/fields-U.shape"
    precision = "sp" if shape_file.is_file() and shape_file.read_text().split()[0] == "32" else "dp"
    policy = field_policy(precision)
    reference = read_fields(directory / "native-reference", policy=policy)
    comparisons: dict[str, dict[str, object]] = {}
    for name in ("native-repeat", "resident"):
        candidate = directory / name
        if not candidate.is_dir():
            continue
        result = compare_fields(read_fields(candidate, len(reference), policy=policy), reference, policy)
        failed = {field: row for field, row in result.items() if not row["passed"]}
        comparisons[name] = {"passed": not failed, "failed_fields": failed}
    if not comparisons:
        raise ValueError("No native-repeat or resident diagnostic directory found")
    print(
        json.dumps(
            {"reference": str(directory / "native-reference"), "comparisons": comparisons}, indent=2, allow_nan=False
        )
    )
    if not all(row["passed"] for row in comparisons.values()):
        raise SystemExit(1)


def uses_natural_channel_policy(
    case: str,
    config: Path | None,
    steps: int | None,
    *,
    precision: str = "dp",
    overrides: Mapping[str, object] | bool | None = None,
) -> bool:
    return case == "channel" and config is None and steps is None and precision == "dp" and not overrides


def require_natural_channel(row: Mapping[str, Any], log: str, expected_steps: int | None = None) -> None:
    timing = row["application_timing"]
    steps = timing["completed_steps"]
    if steps < 1 or "Time limit reached." not in log:
        raise ValueError("The approved 1% rule requires natural channel completion at the time limit")
    if expected_steps is not None and steps != expected_steps:
        raise ValueError(
            f"The approved 1% rule requires matching natural channel completion ({steps} != {expected_steps} steps)"
        )


def require_long_comparison(row: Mapping[str, Any], label: str) -> None:
    failures = [name for name, result in row.get("fields", {}).items() if not result["passed"]]
    failures += [
        f"{name}:{component}"
        for name, components in row["outputs"]["files"].items()
        for component, result in components.items()
        if not result["passed"]
    ]
    if failures:
        details = ", ".join(failures[:3])
        if len(failures) > 3:
            details += f", +{len(failures) - 3} more"
        raise ValueError(f"{label}: natural channel 1% comparison failed: {details}")


def run(args: argparse.Namespace) -> None:
    precision = getattr(args, "precision", "dp")
    policy = field_policy(precision)
    output = args.output_dir.resolve() / "resident"
    work = args.work_dir.resolve() / "resident"
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report: dict[str, Any]
    report = {
        "schema_version": 1,
        "status": "running",
        "release_qualified": False,
        "diagnostics": [],
        "runs": [],
        "work": str(work),
    }
    write(report_path, report)
    try:
        work.mkdir(parents=True, exist_ok=False)
        hardware = doctor(args, require_gpu=True, fortran=args.fortran)
        gpu = hardware["gpu"]
        architecture = gpu["compute_capability"].replace(".", "")
        fortran = Path(shutil.which(args.fortran) or args.fortran).resolve(strict=True)
        cxx = Path(hardware["toolchain"]["cuda_host_cxx"]).resolve(strict=True)
        nvcc = Path(hardware["toolchain"]["nvcc"]).resolve(strict=True)
        nsys_steps = getattr(args, "nsys_steps", None)
        nsys_enabled = bool(getattr(args, "nsys", False) or nsys_steps is not None)
        nsys_bin = nsys_version = None
        if nsys_enabled:
            nsys_bin, nsys_version = find_nsys(nvcc)
        elmm = getattr(args, "elmm", "master")
        description = DESCRIPTIONS[elmm]
        dependencies = None
        if args.app_root is None or args.vkfft is None or args.solver is None:
            dependencies = prepare_dependencies(
                work / "dependencies",
                description=description,
                application=args.app_root is None,
                vkfft=args.vkfft is None,
                solver=args.solver is None,
                cache=getattr(args, "cache", None),
            )
        app_root = args.app_root if args.app_root is not None else dependencies
        vkfft = args.vkfft if args.vkfft is not None else dependencies / "VkFFT"
        solver = args.solver if args.solver is not None else dependencies / "solver"
        basis = prepare_application_basis(app_root, work / "application-basis", description=description)
        application = application_paths(basis)
        source = select_configuration(application, args.case, args.config)
        advection = getattr(args, "advection", None)
        configuration = prepare_config(
            source,
            work / "config",
            steps=args.steps,
            advection=advection,
            grid=getattr(args, "grid", None),
            domain_size=getattr(args, "domain_size", None),
            end_time=getattr(args, "end_time", None),
            cfl=getattr(args, "cfl", None),
            re_number=getattr(args, "re", None),
        )
        natural_channel = uses_natural_channel_policy(
            args.case,
            args.config,
            args.steps,
            precision=precision,
            overrides=configuration.get("overrides"),
        )
        fast_fp = bool(getattr(args, "fast_fp", False))
        # Between kernels the GPU run's host code is serial; a larger team only adds wake-up cost.
        # The run still starts with args.threads, like the native one, and narrows its team later.
        gpu_threads = min(getattr(args, "gpu_threads", 1), args.threads)
        report.update(
            hardware=hardware,
            configuration=configuration,
            elmm=elmm,
            case=args.case,
            precision=precision,
            strict_fp=not fast_fp,
            dependencies={
                "application_root": str(app_root),
                "vkfft": str(vkfft),
                "solver": str(solver),
                "source_cache": str(args.cache) if getattr(args, "cache", None) else None,
            },
            source_identities={
                "compiler": source_identity(COMPILER / "compiler"),
                "application": source_identity(APPLICATION),
                "config": source_identity(work / "config"),
                "solver": solver_identity(solver),
                "runner_sha256": digest(__file__),
            },
            threads=args.threads,
            gpu_threads=gpu_threads,
            gpu_budget=getattr(args, "gpu_budget", None) or "free device memory",
            build_jobs=args.jobs,
            warmups=args.warmups,
            repeats=args.repeats,
            cache_policy=("separate initially empty diagnostic and timing caches; warmups populate timing cache"),
            timing_scope=("complete process including startup, cache lookup or compilation, output and teardown"),
            validation_policy=(
                "natural-channel-componentwise-relative-l2-1-percent"
                if natural_channel
                else ("pointwise-1e-6-1e-5" if precision == "dp" else "pointwise-sp-1.0-1e-2")
            ),
            validation_scope=(
                "all full-precision fields, bounds and outputs; original time checks"
                if natural_channel
                else "full-precision allocated fields and bounds; final and available averaged VTK"
            ),
            poisson_execution_verified=False,
        )
        build = work / "build"
        build_command = [
            sys.executable,
            "-m",
            "compiler.resident",
            description,
            "--input",
            f"elmm={application['elmm']}",
            "--input",
            f"PoisFFT={application['PoisFFT']}",
            "--input",
            f"solver={solver}",
            "--input",
            f"VkFFT={vkfft}",
            "--output",
            build,
            "--fortran",
            fortran,
            "--cxx",
            cxx,
            "--nvcc",
            nvcc,
            "--architecture",
            architecture,
            "--jobs",
            str(args.jobs),
            "--variant",
            precision,
        ]
        if fast_fp:
            build_command.append("--fast-fp")
        report["build_command"] = list(map(str, build_command))
        write(report_path, report)
        build_env = dict(os.environ)
        build_env.pop("LD_PRELOAD", None)
        build_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(COMPILER), build_env.get("PYTHONPATH"))))
        report["build_seconds"] = command(
            build_command, cwd=work, env=build_env, log=output / "build.log", timeout=args.build_timeout
        )
        sources = (("compiler", COMPILER / "compiler"), ("application", APPLICATION), ("config", work / "config"))
        for name, root in sources:
            if source_identity(root) != report["source_identities"][name]:
                raise ValueError(name + " source changed during build")
        if solver_identity(solver) != report["source_identities"]["solver"]:
            raise ValueError("Solver checkout changed during build")
        if digest(__file__) != report["source_identities"]["runner_sha256"]:
            raise ValueError("Comparison runner changed during build")
        built = json.loads((build / "built.json").read_text())
        if built["status"] != "PASS":
            raise RuntimeError("Resident build did not pass")
        report["build"] = built
        # The natural channel's rule compares runs that took the same steps: its runs repeat themselves.
        runtime_env = application_environment(args.threads, gpu["uuid"], None, traced=False, repeatable=natural_channel)
        report["runtime_environment"] = {
            key: value
            for key, value in runtime_env.items()
            if key.startswith(("OMP_", "GOMP_", "KMP_", "OPENBLAS_", "MKL_"))
            or key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
        }
        binaries = built["binaries"]
        identities = [*binaries.values(), *built["libraries"].values()]

        def verify_binaries() -> None:
            if any(digest(row["path"]) != row["sha256"] for row in identities):
                raise ValueError("Built executable or library changed during comparison")

        caches: dict[str, Path] = {}
        for name in ("diagnostic", "timing"):
            caches[name] = work / (name + "-cache")
            caches[name].mkdir(mode=0o700)
        packages = json.loads((build / "packages.json").read_text())
        reference_fields = reference_vtk = None
        reference_directory = None
        expected_steps = None
        for name, mode in (("native-reference", "native"), ("native-repeat", "native"), ("resident", "resident")):
            verify_binaries()
            print("Starting diagnostic:", name, flush=True)
            is_gpu = mode == "resident"
            env = application_environment(
                args.threads,
                gpu["uuid"],
                caches["diagnostic"] if is_gpu else None,
                traced=is_gpu,
                resident_threads=gpu_threads if is_gpu else None,
                device_budget=getattr(args, "gpu_budget", None) if is_gpu else None,
                repeatable=natural_channel,
            )
            binary = binaries["ELMM-full20" if is_gpu else "ELMM-native-full20"]["path"]
            row, vtk, log = run_application(
                binary, work / "config", configuration, output / "diagnostics" / name, env, args.timeout, expected_steps
            )
            row.update(mode=mode, traced=is_gpu, timing_sample=False)
            report["diagnostics"].append(row)
            if natural_channel:
                require_natural_channel(row, log, expected_steps)
            field_count = None if reference_fields is None else len(reference_fields)
            actual_fields = (
                read_fields(Path(row["directory"]), field_count)
                if precision == "dp"
                else read_fields(Path(row["directory"]), field_count, policy=policy)
            )
            row["field_count"] = len(actual_fields)
            if reference_fields is None:
                reference_fields, reference_vtk = actual_fields, vtk
                reference_directory = Path(row["directory"])
                expected_steps = row["application_timing"]["completed_steps"]
                if natural_channel:
                    outputs = {
                        str(path.relative_to(reference_directory / "output"))
                        for path in (reference_directory / "output").rglob("*")
                        if path.is_file()
                    }
                    if set(reference_fields) != NATURAL_CHANNEL_FIELDS or outputs != NATURAL_CHANNEL_OUTPUTS:
                        raise ValueError("Natural channel reference is missing approved fields or outputs")
            elif natural_channel:
                if reference_directory is None:
                    raise RuntimeError("Natural channel reference directory is missing")
                assert reference_vtk is not None
                row["fields"] = compare_long_fields(actual_fields, reference_fields)
                row["vtk_pointwise"] = compare_outputs(reference_vtk, vtk, compare_vtk)
                row["outputs"] = compare_long_outputs(reference_directory / "output", Path(row["directory"]) / "output")
                require_long_comparison(row, name)
            else:
                assert reference_vtk is not None
                try:
                    row["fields"] = (
                        checked_fields(actual_fields, reference_fields)
                        if precision == "dp"
                        else checked_fields(actual_fields, reference_fields, policy=policy)
                    )
                except FieldComparisonError as error:
                    row["fields"] = error.comparison
                    raise FieldComparisonError(error.comparison, label=name) from None
                row["vtk"] = (
                    compare_vtks(reference_vtk, vtk)
                    if precision == "dp"
                    else compare_vtks(reference_vtk, vtk, precision=precision)
                )
            if is_gpu:
                row["gpu_activity"] = verify_resident_execution(
                    packages, log, ["subgrid::sgs_sigma_uniform", "dynamics::convection"]
                )
                row["residency"] = verify_residency(log, row["application_timing"]["completed_steps"])
            write(report_path, report)
            print("Completed diagnostic:", name, "steps", row["application_timing"]["completed_steps"], flush=True)
        assert reference_vtk is not None
        for round_number in range(args.warmups + args.repeats):
            order = ("native", "resident") if round_number % 2 == 0 else ("resident", "native")
            for mode in order:
                verify_binaries()
                is_gpu = mode == "resident"
                env = application_environment(
                    args.threads,
                    gpu["uuid"],
                    caches["timing"] if is_gpu else None,
                    traced=False,
                    resident_threads=gpu_threads if is_gpu else None,
                    device_budget=getattr(args, "gpu_budget", None) if is_gpu else None,
                    repeatable=natural_channel,
                )
                binary = binaries["ELMM" if is_gpu else "ELMM-native"]["path"]
                directory = output / "runs" / f"round-{round_number:02}" / mode
                print("Starting", mode, "round", round_number, flush=True)
                row, vtk, log = run_application(
                    binary, work / "config", configuration, directory, env, args.timeout, expected_steps
                )
                row.update(mode=mode, round=round_number, warmup=round_number < args.warmups, traced=False)
                report["runs"].append(row)
                if natural_channel:
                    if reference_directory is None:
                        raise RuntimeError("Natural channel reference directory is missing")
                    require_natural_channel(row, log, expected_steps)
                    row["vtk_pointwise"] = compare_outputs(reference_vtk, vtk, compare_vtk)
                    row["outputs"] = compare_long_outputs(reference_directory / "output", directory / "output")
                    require_long_comparison(row, f"round {round_number} {mode}")
                else:
                    row["vtk"] = (
                        compare_vtks(reference_vtk, vtk)
                        if precision == "dp"
                        else compare_vtks(reference_vtk, vtk, precision=precision)
                    )
                write(report_path, report)
                timing: Mapping[str, Any] = row.get("application_timing") or {}
                if all(timing.get(key) is not None for _phase, key in PHASE_KEYS):
                    print(
                        mode,
                        "round",
                        round_number,
                        "seconds",
                        round(row["wall_seconds"], 3),
                        f"(init={timing['initialization_seconds']:.3f}s",
                        f"loop={timing['loop_seconds']:.3f}s",
                        f"fin={timing['finalization_seconds']:.3f}s)",
                        flush=True,
                    )
                else:
                    print(mode, "round", round_number, "seconds", round(row["wall_seconds"], 3), flush=True)
        verify_binaries()
        summary: dict[str, Any] = {}
        for mode in ("native", "resident"):
            mode_rows = [row for row in report["runs"] if row["mode"] == mode and not row["warmup"]]
            samples = [row["wall_seconds"] for row in mode_rows]
            entry: dict[str, Any] = {"samples_seconds": samples, "median_seconds": statistics.median(samples)}
            phases = summarize_phases(mode_rows)
            if phases is not None:
                entry["phases"] = phases
            summary[mode] = entry
        if ("phases" in summary["native"]) != ("phases" in summary["resident"]):
            raise ValueError("both modes must report phase timings together")
        summary["speedup"] = summary["native"]["median_seconds"] / summary["resident"]["median_seconds"]
        if "phases" in summary["native"] and summary["resident"]["phases"]["loop"]["median_seconds"] > 0:
            summary["loop_speedup"] = (
                summary["native"]["phases"]["loop"]["median_seconds"]
                / summary["resident"]["phases"]["loop"]["median_seconds"]
            )
        report.update(status="passed", summary=summary, figures=str(output / "figures"))
        if nsys_enabled:
            assert nsys_bin is not None
            verify_binaries()
            if nsys_steps is not None:
                nsys_config_dir = work / "nsys-config"
                nsys_configuration = prepare_config(
                    source,
                    nsys_config_dir,
                    steps=nsys_steps,
                    advection=advection,
                    grid=getattr(args, "grid", None),
                    domain_size=getattr(args, "domain_size", None),
                    end_time=getattr(args, "end_time", None),
                    cfl=getattr(args, "cfl", None),
                    re_number=getattr(args, "re", None),
                )
            else:
                nsys_config_dir = work / "config"
                nsys_configuration = configuration
            nsys_env = application_environment(
                args.threads,
                gpu["uuid"],
                caches["timing"],
                traced=False,
                resident_threads=gpu_threads,
                device_budget=getattr(args, "gpu_budget", None),
                repeatable=natural_channel,
            )
            print(
                "Starting Nsight Systems profile (resident)",
                f"steps<={nsys_steps}" if nsys_steps is not None else "full case",
                flush=True,
            )
            # The comparison above stands on its own: a profile that fails is reported, not fatal.
            try:
                nsys_result = run_nsys_profile(
                    nsys_bin,
                    binaries["ELMM"]["path"],
                    nsys_config_dir,
                    nsys_configuration,
                    output / "nsys",
                    nsys_env,
                    args.timeout,
                    steps_cap=nsys_steps,
                )
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                report["nsys"] = {
                    "executable": str(nsys_bin),
                    "version": nsys_version,
                    "steps_cap": nsys_steps,
                    "error": f"{type(error).__name__}: {error}",
                }
                print("Nsight Systems profile failed:", error, flush=True)
            else:
                nsys_result["version"] = nsys_version
                report["nsys"] = nsys_result
                print("Nsight Systems report:", nsys_result["report_file"], flush=True)
                if nsys_result.get("stats_file"):
                    print("Nsight Systems stats:", nsys_result["stats_file"], flush=True)
        write(report_path, report)
        plot_experiment(report_path, output / "figures")
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        write(report_path, report)
    print("Report:", report_path, flush=True)
    print("Figures:", output / "figures", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    deps = Path(os.environ["DEPS_ROOT"]) if os.environ.get("DEPS_ROOT") else None
    parser.add_argument("--app-root", type=Path, default=deps)
    parser.add_argument("--vkfft", type=Path, default=deps / "VkFFT" if deps is not None else None)
    cache = Path(os.environ["CACHE_ROOT"]) if os.environ.get("CACHE_ROOT") else None
    parser.add_argument(
        "--cache",
        type=Path,
        default=cache,
        help="Source cache that outlives the run (CACHE_ROOT): the pinned inputs are cloned from "
        "its copies, which are fetched from upstream only when they lack the pinned commit",
    )
    solver = Path(os.environ["SOLVER_ROOT"]) if os.environ.get("SOLVER_ROOT") else None
    parser.add_argument(
        "--solver",
        type=Path,
        default=solver,
        help="A checkout of the device Poisson solver (SOLVER_ROOT) in place of the revision that the description pins",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "out")))
    work = Path(os.environ["WORK_DIR"]) if "WORK_DIR" in os.environ else None
    parser.add_argument("--work-dir", type=Path, default=work)
    parser.add_argument(
        "--elmm",
        choices=tuple(DESCRIPTIONS),
        default="master",
        help="Which ELMM is built and run: that of its master branch (the default) or the head of "
        "its development branch; each has its description in benchmarks/elmm",
    )
    parser.add_argument("--case", choices=("channel-simple", "channel"), default="channel-simple")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--precision",
        choices=("dp", "sp"),
        default="dp",
        help="Floating-point precision: dp (double, default) or sp (single)",
    )
    parser.add_argument(
        "--fast-fp",
        action="store_true",
        help="Opt in to FMA contraction and fast CUDA div/sqrt instead of strict no-FMA flags, "
        "and to a native control compiled as the application's own release build",
    )
    parser.add_argument(
        "--nsys",
        action="store_true",
        help="Run an isolated Nsight Systems (nsys) profile of the resident GPU binary after timing runs",
    )
    parser.add_argument(
        "--nsys-steps",
        type=int,
        metavar="N",
        help="Cap timesteps for the isolated Nsight Systems profile (implies --nsys)",
    )
    parser.add_argument("--grid", help="Override grid cell counts as NXxNYxNZ or NX,NY,NZ")
    parser.add_argument("--domain-size", help="Override domain lengths as LXxLYxLZ or LX,LY,LZ")
    parser.add_argument("--end-time", type=float, help="Override time_stepping.conf end_time")
    parser.add_argument("--cfl", type=float, help="Override time_stepping.conf CFL")
    parser.add_argument("--advection", type=int, choices=(2, 4, 5, 6), help="Override main.conf advection method")
    parser.add_argument("--re", type=float, help="Override main.conf Reynolds number Re")
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="OpenMP threads both runs start with (the initial state depends on the count)",
    )
    parser.add_argument(
        "--gpu-threads",
        type=int,
        default=1,
        help="OpenMP threads of the GPU run while its fields are on the device; its host code "
        "is serial between kernels, and a larger team only adds wake-up cost",
    )
    parser.add_argument(
        "--gpu-budget",
        metavar="BYTES",
        help="Device memory the GPU run may hold: bytes, or a count with K, M or G "
        "(default: what the device has free, less a reserve)",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--build-timeout", type=int, default=3600)
    fortran = os.environ.get("FC") or ("gfortran-15" if shutil.which("gfortran-15") else "gfortran")
    cuda_host = os.environ.get("CUDAHOSTCXX") or os.environ.get("CUDA_HOST_CXX") or os.environ.get("CXX")
    parser.add_argument("--fortran", default=fortran)
    parser.add_argument("--cuda-host", default=cuda_host)
    parser.add_argument("--nvcc", default=os.environ.get("NVCC"))
    parser.add_argument("--arch", default="auto")
    parser.add_argument("--gpu")
    parser.add_argument(
        "--inspect-diagnostics",
        type=Path,
        metavar="DIR",
        help="compare saved diagnostic dumps without rerunning the application",
    )
    args = parser.parse_args(argv)
    if args.inspect_diagnostics is not None:
        inspect_diagnostics(args.inspect_diagnostics)
        return
    if args.work_dir is None:
        args.work_dir = args.output_dir / "work"
    if args.grid is not None:
        try:
            parse_grid_spec(args.grid)
        except ValueError as error:
            parser.error(str(error))
    if args.domain_size is not None:
        try:
            parse_domain_size_spec(args.domain_size)
        except ValueError as error:
            parser.error(str(error))
    for flag, value in (("--end-time", args.end_time), ("--cfl", args.cfl), ("--re", args.re)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be a positive finite number")
    if args.timeout is None:
        has_overrides = (
            any(getattr(args, key) is not None for key in ("grid", "domain_size", "end_time", "cfl", "advection", "re"))
            or args.precision != "dp"
        )
        args.timeout = (
            3600
            if uses_natural_channel_policy(
                args.case, args.config, args.steps, precision=args.precision, overrides=has_overrides
            )
            else 900
        )
    if (
        min(args.threads, args.gpu_threads, args.jobs, args.repeats, args.timeout, args.build_timeout) < 1
        or args.warmups < 0
    ):
        parser.error("threads, jobs, repeats and timeouts must be positive; warmups must be nonnegative")
    if args.gpu_budget is not None and not re.fullmatch(r"[1-9][0-9]*[KkMmGg]?", args.gpu_budget):
        parser.error("gpu-budget must be a positive count of bytes, optionally with K, M or G")
    if args.steps is not None and args.steps < 1:
        parser.error("steps must be positive")
    if args.nsys_steps is not None:
        if args.nsys_steps < 1:
            parser.error("nsys-steps must be positive")
        args.nsys = True
    run(args)


if __name__ == "__main__":
    main()
