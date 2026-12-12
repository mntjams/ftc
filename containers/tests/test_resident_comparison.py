"""Resident comparison preserves diagnostic and timing evidence boundaries."""

import argparse
import importlib.util
import json
import subprocess
import sys
import tomllib
from array import array
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
spec = importlib.util.spec_from_file_location("resident_comparison", HERE / "resident_comparison.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    ("application", "vkfft", "solver", "names"),
    [
        (True, True, True, ("elmm", "PoisFFT", "VkFFT", "solver")),
        (True, False, False, ("elmm", "PoisFFT")),
        (False, True, False, ("VkFFT",)),
        (False, False, True, ("solver",)),
    ],
)
def test_prepare_dependencies_uses_exact_pins_without_replacing_existing_paths(
    tmp_path, monkeypatch, application, vkfft, solver, names, cached
):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "content").write_text("pinned\n")
    subprocess.run(["git", "-C", str(source), "add", "content"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "pinned",
        ],
        check=True,
    )
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    description = tmp_path / "application.toml"
    description.write_text(
        "".join(
            f'[inputs.{name}]\nurl = "{source}"\nrevision = "{revision}"\n'
            for name in ("elmm", "PoisFFT", "VkFFT", "solver")
        )
    )
    destination = tmp_path / "dependencies"
    cache = tmp_path / "cache" if cached else None
    runner.prepare_dependencies(
        destination, description=description, application=application, vkfft=vkfft, solver=solver, cache=cache
    )
    assert {path.name for path in destination.iterdir()} == set(names)
    for name in names:
        assert (destination / name / "content").read_text() == "pinned\n"
        assert (
            subprocess.check_output(["git", "-C", str(destination / name), "rev-parse", "HEAD"], text=True).strip()
            == revision
        )
    with pytest.raises(FileExistsError):
        runner.prepare_dependencies(
            destination, description=description, application=application, vkfft=vkfft, solver=solver, cache=cache
        )


def test_application_environment_strips_external_controls(monkeypatch, tmp_path):
    monkeypatch.setenv("FORT_RUNTIME_TRACE", "1")
    monkeypatch.setenv("POISSON_SOLVER_KERNEL_CACHE_DIR", "/uncontrolled")
    monkeypatch.setenv("ELMM_OTHER", "override")
    monkeypatch.setenv("LD_PRELOAD", "/uncontrolled")
    env = runner.application_environment(4, "GPU-id", tmp_path, traced=False)
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-id"
    assert env["POISSON_SOLVER_KERNEL_CACHE_DIR"] == str(tmp_path)
    assert "FORT_RUNTIME_TRACE" not in env and "ELMM_OTHER" not in env and "LD_PRELOAD" not in env
    assert runner.application_environment(4, "GPU-id", None, traced=True)["FORT_RUNTIME_TRACE"] == "1"
    # A stated budget reaches the GPU run; an inherited one never does.
    monkeypatch.setenv("FORT_RESIDENT_DEVICE_BUDGET", "1G")
    assert "FORT_RESIDENT_DEVICE_BUDGET" not in runner.application_environment(4, "GPU-id", None, traced=False)
    stated = runner.application_environment(4, "GPU-id", None, traced=False, device_budget="16G")
    assert stated["FORT_RESIDENT_DEVICE_BUDGET"] == "16G"


def test_field_failure_exposes_comparison_details():
    reference = {"fields-U.bin": (np.array([1.0, 2.0, 3.0]), None)}
    actual = {"fields-U.bin": (np.array([1.0, 4.0, 3.0]), None)}

    with pytest.raises(ValueError) as failure:
        runner.checked_fields(actual, reference)

    assert "fields-U.bin" in str(failure.value)
    assert "1/3" in str(failure.value)
    comparison = failure.value.comparison["fields-U.bin"]
    assert comparison["failed_values"] == 1
    assert comparison["max_absolute_error"] == 2.0
    assert comparison["failed_flat_indices"] == [1]


def test_natural_channel_l2_comparison_is_componentwise_and_checks_zero_reference():
    reference = np.array([100.0, 0.0])
    within_limit = runner.compare_long_vectors(reference, np.array([100.9, 0.0]))
    outside_limit = runner.compare_long_vectors(reference, np.array([101.1, 0.0]))
    zero_reference = runner.compare_long_vectors(np.zeros(2), np.array([0.0, 2e-6]))

    assert within_limit["passed"] and within_limit["relative_l2"] == pytest.approx(0.009)
    assert not outside_limit["passed"]
    assert not zero_reference["passed"] and zero_reference["relative_l2"] is None
    assert zero_reference["max_absolute_error"] == pytest.approx(2e-6)


def test_long_run_norm_handles_tiny_and_large_nonzero_references():
    tiny = runner.compare_long_vectors(np.array([1e-200]), np.array([2e-200]))
    large = runner.compare_long_vectors(np.array([1e200]), np.array([1.005e200]))
    assert not tiny["passed"] and tiny["relative_l2"] == pytest.approx(1.0)
    assert large["passed"] and large["relative_l2"] == pytest.approx(0.005)
    smallest = np.array([np.nextafter(0.0, 1.0)])
    excessive = runner.compare_long_vectors(smallest, np.array([1.0]))
    pointwise = runner.compare_long_vectors(smallest, np.array([1e-7]), criterion="pointwise")
    assert not excessive["passed"] and excessive["relative_l2"] is None
    assert pointwise["passed"]
    json.dumps([excessive, pointwise], allow_nan=False)


@pytest.mark.parametrize(
    ("case", "config", "steps", "expected"),
    [
        ("channel", None, None, True),
        ("channel", None, 300, False),
        ("channel", Path("custom"), None, False),
        ("channel-simple", None, None, False),
    ],
)
def test_long_run_policy_only_applies_to_default_natural_channel(case, config, steps, expected):
    assert runner.uses_natural_channel_policy(case, config, steps) is expected


def test_long_run_requires_the_approved_natural_endpoint():
    with pytest.raises(ValueError, match="time limit"):
        runner.require_natural_channel({"application_timing": {"completed_steps": 0}}, "Time limit reached.")
    with pytest.raises(ValueError, match="time limit"):
        runner.require_natural_channel({"application_timing": {"completed_steps": 2458}}, "Steady state reached.")
    with pytest.raises(ValueError, match="2513 != 2514"):
        runner.require_natural_channel({"application_timing": {"completed_steps": 2513}}, "Time limit reached.", 2514)
    runner.require_natural_channel({"application_timing": {"completed_steps": 2458}}, "Time limit reached.")
    runner.require_natural_channel({"application_timing": {"completed_steps": 2514}}, "Time limit reached.", 2514)


def test_long_run_fields_retain_strict_failure_and_require_matching_bounds():
    layout = {"bits": 64, "shape": [2], "lower_bounds": [1], "upper_bounds": [2]}
    reference = {"fields-U.bin": (np.array([100.0, 0.0]), layout)}
    actual = {"fields-U.bin": (np.array([100.9, 0.0]), layout)}
    result = runner.compare_long_fields(actual, reference)["fields-U.bin"]
    assert result["passed"] and not result["pointwise"]["passed"]
    actual["fields-U.bin"] = (actual["fields-U.bin"][0], {**layout, "lower_bounds": [0]})
    with pytest.raises(ValueError, match="bounds mismatch"):
        runner.compare_long_fields(actual, reference)


def test_long_run_vtk_checks_vector_components_and_exact_coordinates():
    expected = (
        (2, 1, 1),
        {
            "X_COORDINATES": array("f", [0, 1]),
            "Y_COORDINATES": array("f", [0]),
            "Z_COORDINATES": array("f", [0]),
            "u": array("f", [100, 1, 0, 100, 1, 0]),
        },
    )
    actual = (expected[0], {**expected[1], "u": array("f", [100.5, 1.2, 0, 100.5, 1.2, 0])})
    result = runner.compare_long_vtk(expected, actual)
    assert result["u[0]"]["passed"] and not result["u[1]"]["passed"]
    shifted = (actual[0], {**actual[1], "X_COORDINATES": array("f", [0, 1.00001])})
    assert not runner.compare_long_vtk(expected, shifted)["X_COORDINATES"]["passed"]
    changed_precision = (actual[0], {**actual[1], "u": array("d", [100, 1, 0, 100, 1, 0])})
    with pytest.raises(ValueError, match="precision differs"):
        runner.compare_long_vtk(expected, changed_precision)


def test_long_run_outputs_check_inventory_and_time_columns(tmp_path):
    reference, actual = tmp_path / "reference", tmp_path / "actual"
    reference.mkdir()
    actual.mkdir()
    for directory, time_value in ((reference, 2.0), (actual, 2.0001)):
        np.array([1.0, time_value], dtype="<f8").tofile(directory / "times.unf")
        np.array([100.0, 100.0], dtype="<f8").tofile(directory / "Retau.unf")
        (directory / "frame-y-times.txt").write_text("0 0.0\n1 1.0\n")
    result = runner.compare_long_outputs(reference, actual)
    assert not result["passed"]
    assert not result["files"]["times.unf"]["time"]["passed"]
    assert result["files"]["Retau.unf"]["Retau"]["passed"]
    (actual / "frame-y-times.txt").unlink()
    with pytest.raises(ValueError, match="output inventory"):
        runner.compare_long_outputs(reference, actual)


def test_long_run_outputs_check_wall_components_and_frame_indices(tmp_path):
    reference, actual = tmp_path / "reference", tmp_path / "actual"
    reference.mkdir()
    actual.mkdir()
    np.array([1000.0, 1.0, 1000.0, 1.0], dtype="<f8").tofile(reference / "Retau.unf")
    np.array([1000.0, 1.02, 1000.0, 1.02], dtype="<f8").tofile(actual / "Retau.unf")
    (reference / "frame-y-times.txt").write_text("0 0.0\n1 1.0\n")
    (actual / "frame-y-times.txt").write_text("0 0.0\n2 1.0\n")
    result = runner.compare_long_outputs(reference, actual)
    assert result["files"]["Retau.unf"]["Retau"]["passed"]
    assert not result["files"]["Retau.unf"]["friction_velocity"]["passed"]
    assert not result["files"]["frame-y-times.txt"]["frame_index"]["passed"]
    assert not result["passed"]


def test_long_run_failure_identifies_output_component():
    row = {
        "fields": {"fields-U.bin": {"passed": True}},
        "outputs": {"files": {"frame-y-49.vtk": {"p": {"passed": False}}}},
    }
    with pytest.raises(ValueError, match="resident:.*frame-y-49.vtk:p"):
        runner.require_long_comparison(row, "resident")


def test_field_failure_summary_handles_nonfinite_and_many_fields():
    reference = {f"fields-{name}.bin": (np.array([1.0]), None) for name in "ABCDE"}
    actual = {name: (np.array([np.nan]), None) for name in reference}

    with pytest.raises(runner.FieldComparisonError) as failure:
        runner.checked_fields(actual, reference)

    assert "max_abs=nonfinite" in str(failure.value)
    assert "+2 more fields" in str(failure.value)
    assert failure.value.comparison["fields-A.bin"]["candidate_nonfinite_values"] == 1
    assert failure.value.comparison["fields-A.bin"]["max_absolute_error"] is None
    assert len(failure.value.comparison) == 5


def test_inspect_saved_diagnostics_reports_each_failed_field(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "REQUIRED_FIELDS", {"fields-U.bin"})
    for name, values in (
        ("native-reference", [1.0, 2.0, 3.0]),
        ("native-repeat", [1.0, 2.0, 3.0]),
        ("resident", [1.0, 4.0, 3.0]),
    ):
        directory = tmp_path / name
        directory.mkdir()
        np.array(values, dtype="float64").tofile(directory / "fields-U.bin")
        (directory / "fields-U.shape").write_text("64 3 1 3\n")

    with pytest.raises(SystemExit) as failure:
        runner.main(["--inspect-diagnostics", str(tmp_path)])
    assert failure.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["comparisons"]["native-repeat"]["passed"]
    failed = result["comparisons"]["resident"]["failed_fields"]["fields-U.bin"]
    assert failed["failed_values"] == 1
    assert failed["max_absolute_error"] == 2.0
    assert failed["failed_flat_indices"] == [1]


def test_resident_timing_plots_keep_validation_policy(tmp_path):
    import plot_experiment

    fields = {"fields-U.bin": {"passed": True, "pointwise": {"passed": False}}}
    diagnostics = [
        {"mode": "native"},
        {"mode": "native", "fields": fields, "outputs": {"passed": True}},
        {
            "mode": "resident",
            "fields": fields,
            "outputs": {"passed": True},
            "gpu_activity": {"gpu_kernels_by_procedure": {"dynamics::convection": 1, "subgrid::sgs_sigma_uniform": 1}},
        },
    ]
    runs = [
        {"mode": mode, "warmup": False, "traced": False, "wall_seconds": seconds, "outputs": {"passed": True}}
        for mode, seconds in (("native", 10.0), ("resident", 4.0))
    ]
    value = {
        "status": "passed",
        "case": "channel",
        "release_qualified": False,
        "validation_policy": "natural-channel-componentwise-relative-l2-1-percent",
        "threads": 4,
        "warmups": 0,
        "diagnostics": diagnostics,
        "runs": runs,
        "summary": {
            "native": {"samples_seconds": [10.0], "median_seconds": 10.0},
            "resident": {"samples_seconds": [4.0], "median_seconds": 4.0},
            "speedup": 2.5,
        },
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps(value))
    output = tmp_path / "figures"
    plot_experiment.plot_experiment(report, output)
    assert "1% componentwise L2" in (output / "complete-wall-relative.svg").read_text()
    assert (output / "complete-wall-absolute.png").is_file()
    assert (output / "source.json").is_file()
    value["runs"][0]["outputs"]["passed"] = False
    report.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="untraced and validated"):
        plot_experiment.plot_experiment(report, tmp_path / "invalid")


def test_a_single_precision_report_is_plotted_under_its_own_policy(tmp_path):
    import plot_experiment

    fields = {"fields-U.bin": {"passed": True}}
    diagnostics = [
        {"mode": "native"},
        {"mode": "native", "fields": fields, "vtk": {"passed": True}},
        {
            "mode": "resident",
            "fields": fields,
            "vtk": {"passed": True},
            "gpu_activity": {"gpu_kernels_by_procedure": {"dynamics::convection": 1, "subgrid::sgs_sigma_uniform": 1}},
        },
    ]
    runs = [
        {"mode": mode, "warmup": False, "traced": False, "wall_seconds": seconds, "vtk": {"passed": True}}
        for mode, seconds in (("native", 10.0), ("resident", 4.0))
    ]
    value = {
        "status": "passed",
        "case": "channel",
        "release_qualified": False,
        "validation_policy": "pointwise-sp-1.0-1e-2",
        "threads": 32,
        "warmups": 0,
        "diagnostics": diagnostics,
        "runs": runs,
        "summary": {
            "native": {"samples_seconds": [10.0], "median_seconds": 10.0},
            "resident": {"samples_seconds": [4.0], "median_seconds": 4.0},
            "speedup": 2.5,
        },
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps(value))
    plot_experiment.plot_experiment(report, tmp_path / "figures")
    assert "Single precision" in (tmp_path / "figures/complete-wall-relative.svg").read_text()
    value["validation_policy"] = "pointwise-unknown"
    report.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="unsupported resident validation policy"):
        plot_experiment.plot_experiment(report, tmp_path / "unknown")


def test_resident_timing_plots_stack_initialization_loop_and_finalization(tmp_path):
    import plot_experiment

    fields = {"fields-U.bin": {"passed": True}}
    diagnostics = [
        {"mode": "native"},
        {"mode": "native", "fields": fields, "vtk": {"passed": True}},
        {
            "mode": "resident",
            "fields": fields,
            "vtk": {"passed": True},
            "gpu_activity": {"gpu_kernels_by_procedure": {"dynamics::convection": 1, "subgrid::sgs_sigma_uniform": 1}},
        },
    ]
    runs = [
        {
            "mode": "native",
            "warmup": False,
            "traced": False,
            "wall_seconds": 10.0,
            "vtk": {"passed": True},
            "application_timing": {
                "completed_steps": 10,
                "initialization_seconds": 1.0,
                "loop_seconds": 8.0,
                "finalization_seconds": 0.9,
            },
        },
        {
            "mode": "resident",
            "warmup": False,
            "traced": False,
            "wall_seconds": 4.0,
            "vtk": {"passed": True},
            "application_timing": {
                "completed_steps": 10,
                "initialization_seconds": 1.2,
                "loop_seconds": 2.0,
                "finalization_seconds": 0.7,
            },
        },
    ]
    summary = {
        "native": {
            "samples_seconds": [10.0],
            "median_seconds": 10.0,
            "phases": {
                "initialization": {"samples_seconds": [1.0], "median_seconds": 1.0},
                "loop": {"samples_seconds": [8.0], "median_seconds": 8.0},
                "finalization": {"samples_seconds": [0.9], "median_seconds": 0.9},
            },
        },
        "resident": {
            "samples_seconds": [4.0],
            "median_seconds": 4.0,
            "phases": {
                "initialization": {"samples_seconds": [1.2], "median_seconds": 1.2},
                "loop": {"samples_seconds": [2.0], "median_seconds": 2.0},
                "finalization": {"samples_seconds": [0.7], "median_seconds": 0.7},
            },
        },
        "speedup": 2.5,
        "loop_speedup": 4.0,
    }
    assert runner.summarize_phases([runs[0]]) == summary["native"]["phases"]
    assert runner.summarize_phases([runs[1]]) == summary["resident"]["phases"]
    assert runner.summarize_phases([{"application_timing": {"completed_steps": 10}}]) is None
    value = {
        "status": "passed",
        "case": "channel-simple",
        "release_qualified": False,
        "validation_policy": "pointwise-1e-6-1e-5",
        "threads": 4,
        "warmups": 1,
        "diagnostics": diagnostics,
        "runs": runs,
        "summary": summary,
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps(value))
    output = tmp_path / "figures"
    plot_experiment.plot_experiment(report, output)
    svg = (output / "complete-wall-absolute.svg").read_text()
    for label in ("Initialization", "Loop", "Finalization", "4.00x loop"):
        assert label in svg
    assert (output / "complete-wall-relative.png").is_file()

    # Tampered phase medians must fail verification.
    value["summary"]["resident"]["phases"]["loop"]["median_seconds"] = 1.0
    report.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="does not match samples"):
        plot_experiment.plot_experiment(report, tmp_path / "tampered")


def test_default_work_directory_follows_output(monkeypatch, tmp_path):
    monkeypatch.delenv("WORK_DIR", raising=False)
    monkeypatch.delenv("DEPS_ROOT", raising=False)
    arguments = []
    monkeypatch.setattr(runner, "run", arguments.append)
    runner.main(["--output-dir", str(tmp_path / "output")])
    assert arguments[0].work_dir == tmp_path / "output/work"
    assert arguments[0].app_root is None and arguments[0].vkfft is None


@pytest.mark.parametrize(
    ("argv", "timeout"),
    [
        ([], 900),
        (["--case", "channel"], 3600),
        (["--case", "channel", "--steps", "300"], 900),
        (["--case", "channel", "--precision", "sp"], 900),
        (["--case", "channel", "--grid", "64x32x32"], 900),
        (["--case", "channel", "--end-time", "5"], 900),
        (["--case", "channel", "--timeout", "1200"], 1200),
    ],
)
def test_case_specific_default_timeout(monkeypatch, tmp_path, argv, timeout):
    arguments = []
    monkeypatch.setattr(runner, "run", arguments.append)
    runner.main(["--output-dir", str(tmp_path), *argv])
    assert arguments[0].timeout == timeout


def test_resident_accepts_single_precision_and_rejects_invalid_grid(tmp_path, monkeypatch):
    arguments = []
    monkeypatch.setattr(runner, "run", arguments.append)
    runner.main(["--output-dir", str(tmp_path), "--precision", "sp"])
    assert arguments[0].precision == "sp"
    with pytest.raises(SystemExit):
        runner.main(["--output-dir", str(tmp_path), "--grid", "64x32"])


def test_doctor_checks_explicit_fortran_not_ambient_fc(monkeypatch):
    import gpu_toolchain
    import workflow

    monkeypatch.setenv("FC", "missing-ambient-compiler")
    monkeypatch.setattr(workflow, "selected_gpu", lambda _requested: {"uuid": "GPU-id", "compute_capability": "8.6"})
    monkeypatch.setattr(workflow.shutil, "which", lambda name: None if name == "missing-ambient-compiler" else name)
    monkeypatch.setattr(workflow.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout="sm_86"))
    monkeypatch.setattr(gpu_toolchain, "discover_toolchain", lambda **_kwargs: {"nvcc": "nvcc"})
    args = argparse.Namespace(nvcc="nvcc", cuda_host="g++-14", arch="auto", gpu=None)
    result = workflow.doctor(args, require_gpu=True, fortran="explicit-fortran")
    assert result["tools"]["explicit-fortran"]["path"] == "explicit-fortran"


@pytest.mark.parametrize("provision", [False, True])
@pytest.mark.parametrize("failed_diagnostic", [None, "native-repeat", "resident"])
@pytest.mark.parametrize("natural_steps", [None, 2458, 2514])
def test_fresh_comparison_excludes_diagnostics_and_rotates_samples(
    tmp_path, monkeypatch, provision, failed_diagnostic, natural_steps
):
    natural = natural_steps is not None
    args = SimpleNamespace(
        output_dir=tmp_path / "output",
        work_dir=tmp_path / "work",
        app_root=None if provision else tmp_path,
        solver=None if provision else tmp_path,
        vkfft=None if provision else tmp_path,
        case="channel" if natural else "channel-simple",
        config=None,
        steps=None if natural else 2,
        threads=4,
        jobs=2,
        repeats=2,
        warmups=1,
        timeout=30,
        build_timeout=30,
        fortran=sys.executable,
        cuda_host=None,
        nvcc=None,
    )
    monkeypatch.setattr(
        runner,
        "doctor",
        lambda *_args, **_kwargs: {
            "gpu": {"uuid": "GPU-id", "compute_capability": "8.6"},
            "toolchain": {"cuda_host_cxx": sys.executable, "nvcc": sys.executable},
        },
    )
    monkeypatch.setattr(runner, "prepare_application_basis", lambda *_args, **_kwargs: tmp_path)
    monkeypatch.setattr(runner, "application_paths", lambda _root: {"elmm": tmp_path, "PoisFFT": tmp_path})
    monkeypatch.setattr(runner, "select_configuration", lambda *_args: tmp_path)
    monkeypatch.setattr(runner, "source_identity", lambda _root: {"files": {}})
    monkeypatch.setattr(runner, "solver_identity", lambda _root: {"revision": "test"})
    provisioned = []

    def dependencies(directory, *, description, application, vkfft, solver=False, cache=None):
        # Without a word on which ELMM, the pins are those of its master branch.
        assert description == runner.DESCRIPTIONS["master"]
        provisioned.append((directory, application, vkfft, solver))
        directory.mkdir()
        return directory

    monkeypatch.setattr(runner, "prepare_dependencies", dependencies)

    def prepare(_source, destination, **_kwargs):
        destination.mkdir()
        return {"runtime_arguments": [], "expected_max_steps": 2}

    def build(argv, *, cwd, env, log, timeout):
        directory = Path(argv[argv.index("--output") + 1])
        directory.mkdir()
        binaries = {}
        for name in ("ELMM", "ELMM-native", "ELMM-full20", "ELMM-native-full20"):
            path = directory / name
            path.write_text(name)
            binaries[name] = {"path": str(path), "sha256": runner.digest(path)}
        library = directory / "libpoisson-solver.so"
        library.write_text("library")
        (directory / "built.json").write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "binaries": binaries,
                    "libraries": {library.name: {"path": str(library), "sha256": runner.digest(library)}},
                }
            )
        )
        (directory / "packages.json").write_text("[]")
        return 12.0

    calls = []

    def application(binary, config, configuration, directory, env, timeout, expected_steps=None):
        calls.append(
            (
                Path(binary).name,
                env.get("FORT_RUNTIME_TRACE"),
                env.get("POISSON_SOLVER_KERNEL_CACHE_DIR"),
                env["OMP_NUM_THREADS"],
                env.get("FORT_RESIDENT_HOST_THREADS"),
                env.get("FORT_RESIDENT_DEVICE_BUDGET"),
            )
        )
        directory.mkdir(parents=True)
        return (
            {
                "directory": str(directory),
                "wall_seconds": 2.0 if "native" in binary else 1.0,
                "application_timing": {"completed_steps": natural_steps if natural else 2},
            },
            "vtk",
            "Time limit reached.",
        )

    monkeypatch.setattr(runner, "prepare_config", prepare)
    monkeypatch.setattr(runner, "command", build)
    monkeypatch.setattr(runner, "run_application", application)
    monkeypatch.setattr(runner, "read_fields", lambda *_args: {"fields-U.bin": "values"})
    monkeypatch.setattr(runner, "NATURAL_CHANNEL_FIELDS", {"fields-U.bin"})
    monkeypatch.setattr(runner, "NATURAL_CHANNEL_OUTPUTS", set())

    def check_fields(*_args):
        if failed_diagnostic and len(calls) == {"native-repeat": 2, "resident": 3}[failed_diagnostic]:
            raise runner.FieldComparisonError(
                {
                    "fields-U.bin": {
                        "passed": False,
                        "values": 2,
                        "failed_values": 1,
                        "max_absolute_error": 2.0,
                        "failed_flat_indices": [1],
                    }
                }
            )
        return {"passed": True}

    monkeypatch.setattr(runner, "checked_fields", check_fields)
    monkeypatch.setattr(runner, "compare_vtks", lambda *_args: {"passed": True})
    monkeypatch.setattr(runner, "compare_outputs", lambda *_args: {"passed": False})
    monkeypatch.setattr(runner, "compare_long_outputs", lambda *_args: {"passed": True, "files": {}})

    def check_long_fields(*_args):
        failed = failed_diagnostic and len(calls) == {"native-repeat": 2, "resident": 3}[failed_diagnostic]
        return {
            "fields-U.bin": {
                "passed": not failed,
                "pointwise": {"passed": False},
                "failed_flat_indices": [1],
                "max_absolute_error": 2.0,
            }
        }

    monkeypatch.setattr(runner, "compare_long_fields", check_long_fields)
    monkeypatch.setattr(runner, "verify_resident_execution", lambda *_args: {"verified": True})
    monkeypatch.setattr(runner, "verify_residency", lambda *_args: {"epochs": 1})
    plots = []
    monkeypatch.setattr(runner, "plot_experiment", lambda report, output: plots.append((report, output)))
    if failed_diagnostic:
        with pytest.raises(ValueError, match=failed_diagnostic):
            runner.run(args)
        report = json.loads((args.output_dir / "resident/report.json").read_text())
        assert report["status"] == "failed"
        assert failed_diagnostic in report["error"]["message"]
        diagnostic = report["diagnostics"][-1]
        assert diagnostic["directory"].endswith(failed_diagnostic)
        assert diagnostic["fields"]["fields-U.bin"]["failed_flat_indices"] == [1]
        assert diagnostic["fields"]["fields-U.bin"]["max_absolute_error"] == 2.0
        return
    runner.run(args)
    report = json.loads((args.output_dir / "resident/report.json").read_text())
    assert report["status"] == "passed" and report["release_qualified"] is False
    assert plots == [(args.output_dir / "resident/report.json", args.output_dir / "resident/figures")]
    assert report["validation_policy"] == (
        "natural-channel-componentwise-relative-l2-1-percent" if natural else "pointwise-1e-6-1e-5"
    )
    if natural:
        assert not report["diagnostics"][1]["fields"]["fields-U.bin"]["pointwise"]["passed"]
        assert report["diagnostics"][1]["outputs"]["passed"]
    assert len(provisioned) == int(provision)
    if provision:
        assert provisioned[0][1:] == (True, True, True)
        assert report["dependencies"]["vkfft"].endswith("dependencies/VkFFT")
        assert report["dependencies"]["solver"].endswith("dependencies/solver")
    assert len(report["diagnostics"]) == 3 and len(report["runs"]) == 6
    assert report["summary"]["native"]["samples_seconds"] == [2.0, 2.0]
    assert report["summary"]["resident"]["samples_seconds"] == [1.0, 1.0]
    assert report["summary"]["speedup"] == 2.0
    assert [row["mode"] for row in report["runs"]] == ["native", "resident", "resident", "native", "native", "resident"]
    assert calls[2][1] == "1" and all(call[1] is None for call in calls[3:])
    assert calls[2][2] != calls[4][2]
    # Both runs start with --threads, because the initial state depends on the count. The GPU run
    # narrows its team, to one thread unless asked otherwise, only while its fields are on the device.
    assert report["threads"] == 4 and report["gpu_threads"] == 1
    assert all(call[3] == "4" for call in calls)
    assert all(call[4] == (None if "native" in call[0] else "1") for call in calls)
    # No budget is stated, so the GPU run takes what the device has free.
    assert report["gpu_budget"] == "free device memory" and all(call[5] is None for call in calls)
    with pytest.raises(FileExistsError):
        runner.run(args)


def test_fast_fp_is_opt_in_across_cli_cmake_and_resident_build(tmp_path, monkeypatch):
    from compiler.resident import build as resident_build_cmake

    # Default CLI keeps strict FP enabled.
    parsed = []
    with monkeypatch.context() as cli_patch:
        cli_patch.setattr(runner, "run", parsed.append)
        runner.main(["--output-dir", str(tmp_path)])
        runner.main(["--output-dir", str(tmp_path), "--fast-fp"])
    assert parsed[0].fast_fp is False
    assert parsed[1].fast_fp is True

    # CMake generation keeps strict FP by default and relaxes only when strict_fp=False.
    lib = (resident_build_cmake.ObjectLibrary("app", (tmp_path / "a.f90",)),)
    default_cmake = resident_build_cmake.cmake_lists("app", lib, ())
    assert "-ffp-contract=off" in default_cmake
    assert "--fmad=false" in default_cmake
    assert "--prec-div=true" in default_cmake
    assert "--prec-sqrt=true" in default_cmake

    fast_cmake = resident_build_cmake.cmake_lists("app", lib, (), strict_fp=False)
    assert "-ffp-contract=off" not in fast_cmake
    assert "--fmad=false" not in fast_cmake
    assert "--fmad=true" in fast_cmake
    assert "--prec-div=false" in fast_cmake
    assert "--prec-sqrt=false" in fast_cmake

    # resident_comparison.run forwards --fast-fp to the resident build only when opted in.
    for fast_fp in (False, True):
        out = tmp_path / f"out-{fast_fp}"
        args = SimpleNamespace(
            output_dir=out,
            work_dir=tmp_path / f"work-{fast_fp}",
            app_root=tmp_path,
            solver=tmp_path,
            vkfft=tmp_path,
            case="channel-simple",
            config=None,
            steps=2,
            threads=4,
            jobs=2,
            repeats=1,
            warmups=0,
            timeout=30,
            build_timeout=30,
            fortran=sys.executable,
            cuda_host=None,
            nvcc=None,
            fast_fp=fast_fp,
            **({"elmm": "dev"} if fast_fp else {}),
        )
        monkeypatch.setattr(
            runner,
            "doctor",
            lambda *_args, **_kwargs: {
                "gpu": {"uuid": "GPU-id", "compute_capability": "8.6"},
                "toolchain": {"cuda_host_cxx": sys.executable, "nvcc": sys.executable},
            },
        )
        monkeypatch.setattr(runner, "prepare_application_basis", lambda *_args, **_kwargs: tmp_path)
        monkeypatch.setattr(runner, "application_paths", lambda _root: {"elmm": tmp_path, "PoisFFT": tmp_path})
        monkeypatch.setattr(runner, "select_configuration", lambda *_args: tmp_path)
        monkeypatch.setattr(runner, "source_identity", lambda _root: {"files": {}})
        monkeypatch.setattr(runner, "solver_identity", lambda _root: {"revision": "test"})
        monkeypatch.setattr(
            runner,
            "prepare_config",
            lambda _src, dst, **_kw: (dst.mkdir(), {"runtime_arguments": [], "expected_max_steps": 2})[1],
        )
        build_argvs = []

        def fake_build(argv, *, cwd, env, log, timeout):
            build_argvs.append(list(argv))
            directory = Path(argv[argv.index("--output") + 1])
            directory.mkdir()
            binaries = {}
            for name in ("ELMM", "ELMM-native", "ELMM-full20", "ELMM-native-full20"):
                path = directory / name
                path.write_text(name)
                binaries[name] = {"path": str(path), "sha256": runner.digest(path)}
            library = directory / "libpoisson-solver.so"
            library.write_text("library")
            (directory / "built.json").write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "strict_fp": not fast_fp,
                        "binaries": binaries,
                        "libraries": {library.name: {"path": str(library), "sha256": runner.digest(library)}},
                    }
                )
            )
            (directory / "packages.json").write_text("[]")
            return 1.0

        def fake_app(binary, config, configuration, directory, env, timeout, expected_steps=None):
            directory.mkdir(parents=True)
            return (
                {"directory": str(directory), "wall_seconds": 1.0, "application_timing": {"completed_steps": 2}},
                "vtk",
                "Time limit reached.",
            )

        monkeypatch.setattr(runner, "command", fake_build)
        monkeypatch.setattr(runner, "run_application", fake_app)
        monkeypatch.setattr(runner, "read_fields", lambda *_args: {"fields-U.bin": "values"})
        monkeypatch.setattr(runner, "checked_fields", lambda *_args: {"passed": True})
        monkeypatch.setattr(runner, "compare_vtks", lambda *_args: {"passed": True})
        monkeypatch.setattr(runner, "compare_outputs", lambda *_args: {"passed": True})
        monkeypatch.setattr(runner, "verify_resident_execution", lambda *_args: {"verified": True})
        monkeypatch.setattr(runner, "verify_residency", lambda *_args: {"epochs": 1})
        monkeypatch.setattr(runner, "plot_experiment", lambda *_args: None)

        runner.run(args)
        assert ("--fast-fp" in build_argvs[0]) is fast_fp
        # The build is given every source tree ELMM's description names.
        given = {value.split("=", 1)[0] for flag, value in zip(build_argvs[0], build_argvs[0][1:]) if flag == "--input"}
        # The description is that of ELMM's master branch unless the run asks for the development branch.
        elmm = "dev" if fast_fp else "master"
        description = Path(build_argvs[0][build_argvs[0].index("compiler.resident") + 1])
        assert description == runner.DESCRIPTIONS[elmm] == runner.APPLICATION / (elmm + ".toml")
        assert given == set(tomllib.loads(description.read_text())["inputs"])
        report = json.loads((out / "resident/report.json").read_text())
        assert report["strict_fp"] is (not fast_fp)
        assert report["elmm"] == elmm


def test_nsys_options_and_isolated_profile_run(tmp_path, monkeypatch):
    # CLI parsing: default off, --nsys-steps implies --nsys, non-positive rejected.
    parsed = []
    with monkeypatch.context() as cli_patch:
        cli_patch.setattr(runner, "run", parsed.append)
        runner.main(["--output-dir", str(tmp_path)])
        runner.main(["--output-dir", str(tmp_path), "--nsys"])
        runner.main(["--output-dir", str(tmp_path), "--nsys-steps", "25"])
    assert parsed[0].nsys is False and parsed[0].nsys_steps is None
    assert parsed[1].nsys is True and parsed[1].nsys_steps is None
    assert parsed[2].nsys is True and parsed[2].nsys_steps == 25
    with pytest.raises(SystemExit):
        runner.main(["--output-dir", str(tmp_path), "--nsys-steps", "0"])

    # find_nsys rejects broken stubs (e.g., CUDA toolkit stub printing an error).
    broken_nsys = tmp_path / "broken-nsys"
    broken_nsys.write_text("#!/bin/sh\necho 'Nsight Systems not installed' >&2\nexit 1\n")
    broken_nsys.chmod(0o755)
    with monkeypatch.context() as probe_patch:
        probe_patch.setattr(runner.shutil, "which", lambda name: str(broken_nsys) if name == "nsys" else None)
        with pytest.raises(RuntimeError, match="nsys is unavailable"):
            runner.find_nsys(None)

    # Full run with a stubbed working nsys executable.
    fake_nsys = tmp_path / "nsys"
    fake_nsys.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('NVIDIA Nsight Systems version 2026.1.0')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'profile':\n"
        "    out = Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "    out.with_suffix('.nsys-rep').write_text('fake-rep')\n"
        "    print('tstep: 1\\ntstep: 20\\nTotal wall clock time for time steps: 0.42\\n')\n"
        "    print('Wall clock time for initialization: 0.100000')\n"
        "    print('Wall clock time for loop: 0.420000')\n"
        "    print('Wall clock time for finalization: 0.050000')\n"
        "    print('saved.')\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'stats':\n"
        "    if '--output' in sys.argv:\n"
        "        prefix = sys.argv[sys.argv.index('--output') + 1]\n"
        "        Path(prefix + '_cuda_gpu_kern_sum.csv').write_text('Time (%),Name\\n50.0,kernel\\n')\n"
        "    else:\n"
        "        print('CUDA GPU Kernel Summary')\n"
        "    sys.exit(0)\n"
        "sys.exit(2)\n"
    )
    fake_nsys.chmod(0o755)

    out = tmp_path / "out-nsys"
    args = SimpleNamespace(
        output_dir=out,
        work_dir=tmp_path / "work-nsys",
        app_root=tmp_path,
        solver=tmp_path,
        vkfft=tmp_path,
        case="channel-simple",
        config=None,
        steps=2,
        threads=4,
        jobs=2,
        repeats=1,
        warmups=0,
        timeout=30,
        build_timeout=30,
        fortran=sys.executable,
        cuda_host=None,
        nvcc=None,
        nsys=True,
        nsys_steps=20,
    )
    monkeypatch.setattr(runner.shutil, "which", lambda name: str(fake_nsys) if name == "nsys" else name)
    monkeypatch.setattr(
        runner,
        "doctor",
        lambda *_args, **_kwargs: {
            "gpu": {"uuid": "GPU-id", "compute_capability": "8.6"},
            "toolchain": {"cuda_host_cxx": sys.executable, "nvcc": sys.executable},
        },
    )
    monkeypatch.setattr(runner, "prepare_application_basis", lambda *_args, **_kwargs: tmp_path)
    monkeypatch.setattr(runner, "application_paths", lambda _root: {"elmm": tmp_path, "PoisFFT": tmp_path})
    monkeypatch.setattr(runner, "select_configuration", lambda *_args: tmp_path)
    monkeypatch.setattr(runner, "source_identity", lambda _root: {"files": {}})
    monkeypatch.setattr(runner, "solver_identity", lambda _root: {"revision": "test"})
    prepared_configs = []

    def fake_prepare(_source, destination, **kwargs):
        prepared_configs.append((destination.name, kwargs.get("steps")))
        destination.mkdir()
        (destination / "main.conf").write_text("")
        return {"runtime_arguments": [], "expected_max_steps": kwargs.get("steps") or 2}

    real_command = runner.command
    nsys_commands = []

    def fake_command(argv, *, cwd, env, log, timeout):
        if str(argv[0]) == str(fake_nsys):
            nsys_commands.append((list(map(str, argv)), dict(env)))
            return real_command(argv, cwd=cwd, env=env, log=log, timeout=timeout)
        directory = Path(argv[argv.index("--output") + 1])
        directory.mkdir()
        binaries = {}
        for name in ("ELMM", "ELMM-native", "ELMM-full20", "ELMM-native-full20"):
            path = directory / name
            path.write_text(name)
            binaries[name] = {"path": str(path), "sha256": runner.digest(path)}
        library = directory / "libpoisson-solver.so"
        library.write_text("library")
        (directory / "built.json").write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "binaries": binaries,
                    "libraries": {library.name: {"path": str(library), "sha256": runner.digest(library)}},
                }
            )
        )
        (directory / "packages.json").write_text("[]")
        return 1.0

    def fake_app(binary, config, configuration, directory, env, timeout, expected_steps=None):
        directory.mkdir(parents=True)
        return (
            {"directory": str(directory), "wall_seconds": 1.0, "application_timing": {"completed_steps": 2}},
            "vtk",
            "Time limit reached.",
        )

    monkeypatch.setattr(runner, "prepare_config", fake_prepare)
    monkeypatch.setattr(runner, "command", fake_command)
    monkeypatch.setattr(runner, "run_application", fake_app)
    monkeypatch.setattr(runner, "read_fields", lambda *_args: {"fields-U.bin": "values"})
    monkeypatch.setattr(runner, "checked_fields", lambda *_args: {"passed": True})
    monkeypatch.setattr(runner, "compare_vtks", lambda *_args: {"passed": True})
    monkeypatch.setattr(runner, "compare_outputs", lambda *_args: {"passed": True})
    monkeypatch.setattr(runner, "verify_resident_execution", lambda *_args: {"verified": True})
    monkeypatch.setattr(runner, "verify_residency", lambda *_args: {"epochs": 1})
    monkeypatch.setattr(runner, "plot_experiment", lambda *_args: None)

    runner.run(args)
    report = json.loads((out / "resident/report.json").read_text())
    assert prepared_configs == [("config", 2), ("nsys-config", 20)]
    assert len(report["runs"]) == 2
    assert report["nsys"]["steps_cap"] == 20
    assert report["nsys"]["stats_error"] is None
    assert Path(report["nsys"]["report_file"]).is_file()
    assert Path(report["nsys"]["stats_file"]).is_file()
    assert "CUDA GPU Kernel Summary" in Path(report["nsys"]["stats_file"]).read_text()
    assert "cuda_gpu_kern_sum" in report["nsys"]["csv_files"]
    assert nsys_commands[0][1]["POISSON_SOLVER_KERNEL_CACHE_DIR"].endswith("timing-cache")
    # Kernels inside CUDA graphs only show up when the graph's nodes are traced.
    assert "--trace=cuda,nvtx" in nsys_commands[0][0] and "--cuda-graph-trace=node" in nsys_commands[0][0]

    # A profile that fails leaves the comparison passed and says what went wrong.
    fake_nsys.write_text(
        fake_nsys.read_text().replace(
            "if sys.argv[1] == 'profile':\n", "if sys.argv[1] == 'profile':\n    sys.exit(3)\n"
        )
    )
    args.output_dir, args.work_dir = tmp_path / "out-failed", tmp_path / "work-failed"
    prepared_configs.clear()
    runner.run(args)
    failed = json.loads((tmp_path / "out-failed/resident/report.json").read_text())
    assert failed["status"] == "passed" and len(failed["runs"]) == 2
    assert "error" in failed["nsys"] and failed["nsys"]["steps_cap"] == 20


def test_an_application_run_inherits_no_application_or_runtime_switches(monkeypatch):
    for name, value in {
        "ELMM_INPUTDIR": "elsewhere/",
        "FORT_RUNTIME_TRACE": "1",
        "OMP_NUM_THREADS": "200",
        "OPENBLAS_NUM_THREADS": "200",
        "OMP_PROC_BIND": "false",
        "OMP_PLACES": "threads",
    }.items():
        monkeypatch.setenv(name, value)
    environment = runner.application_environment(3, "0", None, traced=False)
    assert not any(key.startswith(("ELMM_", "FORT_")) for key in environment)
    assert (environment["OMP_NUM_THREADS"], environment["OMP_DYNAMIC"], environment["OPENBLAS_NUM_THREADS"]) == (
        "3",
        "FALSE",
        "1",
    )
    # Its threads stay where they start, whatever the caller's shell binds.
    assert (environment["OMP_PROC_BIND"], environment["OMP_PLACES"]) == ("close", "cores")


def test_a_run_has_the_loop_schedule_of_a_plain_run_unless_it_must_repeat_itself(monkeypatch):
    monkeypatch.setenv("OMP_SCHEDULE", "guided")
    assert "OMP_SCHEDULE" not in runner.application_environment(3, "0", None, traced=False)
    assert runner.application_environment(3, "0", None, traced=False, repeatable=True)["OMP_SCHEDULE"] == "static"


def test_a_traced_run_must_stay_on_the_device_and_solve_its_pressure_there():
    def trace(epochs, solves, downloads=()):
        # Three fields and a small array on the device; ``downloads`` are the handles that come back.
        return (
            "".join(
                f"FORT_SCOPED device_commit buffer=1 generation={number} bytes=0\n" for number in range(1, epochs + 1)
            )
            + "FORT_SCOPED external_commit bytes=2\n" * solves
            + "".join(
                f"FORT_SCOPED allocate buffer=1 generation=1 bytes={size} context=2 buffer_handle={handle} x\n"
                for handle, size in ((1, 4000), (2, 4096), (3, 3000), (4, 64))
            )
            + "".join(
                f"FORT_SCOPED download buffer=1 generation=1 bytes={4000 if handle < 4 else 64} context=2 "
                f"buffer_handle={handle} owner=unknown\n"
                for handle in downloads
            )
            + " Wall clock time for loop: 1.0\nFORT_SCOPED close bytes=0\n"
        )

    # One stay for the pressure of the initial state and one for the time steps; three solves a step and one.
    # The fields come back when the stay ends and for an output, a small array as often as the host asks.
    assert runner.verify_residency(trace(2, 61, [1, 2, 3, 1, 2, 3] + [4] * 500), 20) == {
        "epochs": 2,
        "device_pressure_solves": 61,
        "field_downloads": 6,
        "evidence": "storage generations, external commits and downloads of the runtime ledger",
    }
    assert runner.verify_residency(trace(2, 61), 20)["field_downloads"] == 0
    # A host statement that takes two fields in each of the three stages of a step does not end the stay.
    with pytest.raises(ValueError, match="Fields came back from the device 126 times in 20 time steps, 3 different"):
        runner.verify_residency(trace(2, 61, [1, 2, 3, 1, 2, 3] + [1, 2] * 60), 20)
    assert runner.verify_residency(trace(2, 4), 1)["epochs"] == 2
    with pytest.raises(ValueError, match="left the device and came back 121 times in 20 time steps"):
        runner.verify_residency(trace(121, 61), 20)
    with pytest.raises(ValueError, match="solved the pressure 0 times in 20 time steps"):
        runner.verify_residency(trace(2, 0), 20)
