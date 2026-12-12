"""Exercise wrapper command boundaries without Docker, SLURM, or a GPU."""

from __future__ import annotations

import json
import os
import pty
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CONTAINERS = Path(__file__).resolve().parents[1]


@pytest.fixture
def sandbox(tmp_path):
    commands = tmp_path / "commands"
    commands.mkdir()
    # Deliberately omit real container and scheduler executables from PATH.
    for name in ("bash", "basename", "cat", "chmod", "date", "dirname", "env", "id", "mkdir", "realpath"):
        (commands / name).symlink_to(shutil.which(name))
    (commands / "python3.12").symlink_to(sys.executable)
    capture = tmp_path / "capture.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "WORKSPACE_ROOT",
            "COMPILER_ROOT",
            "SOLVER_ROOT",
            "DEPS_ROOT",
            "CACHE_ROOT",
            "OUTPUT_DIR",
            "WORK_DIR",
            "SIF_FILE",
            "IMAGE_TAG",
            "GPU_DEVICES",
            "CUDA_VISIBLE_DEVICES",
        }
        and not key.startswith(("APPTAINER", "SINGULARITY", "SLURM_"))
    }
    env.update(PATH=str(commands), CAPTURE=str(capture), OUTPUT_DIR=str(tmp_path / "output"))

    def stub(name, *, directory=commands):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "if sys.argv[1:] == ['--version']:\n"
            "    print(os.environ.get('STUB_VERSION', 'Docker version 28.0.0'))\n"
            "    sys.exit(0)\n"
            "Path(os.environ['CAPTURE']).write_text(json.dumps({'executable':sys.argv[0], 'argv':sys.argv[1:], 'env':dict(os.environ)}))\n"
            "print(os.environ.get('STUB_STDOUT', ''))\n"
            "sys.exit(int(os.environ.get('STUB_EXIT', '0')))\n"
        )
        path.chmod(0o755)
        return path

    def invoke(script, *args, overrides=None):
        selected = {**env, **(overrides or {})}
        return subprocess.run(
            ["/bin/bash", str(CONTAINERS / script), *map(str, args)],
            cwd=tmp_path,
            env=selected,
            text=True,
            capture_output=True,
            timeout=10,
        )

    return tmp_path, env, capture, stub, invoke


def values(argv, flag):
    return [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == flag]


def fake_workspace(sandbox):
    tmp, env, _, stub, _ = sandbox
    workspace = tmp / "workspace & literal$"
    stub("entrypoint.sh", directory=workspace / "containers")
    stub("run-apptainer.sh", directory=workspace / "containers")
    env["WORKSPACE_ROOT"] = str(workspace)
    return workspace


def execute_payload(sandbox, node="hopper01"):
    _, env, _, _, _ = sandbox
    script = Path(env["OUTPUT_DIR"]) / f"submit-{node}.sh"
    return subprocess.run(["/bin/bash", str(script)], env=env, text=True, capture_output=True, timeout=10)


def batch_request(sandbox, node="hopper01"):
    script = Path(sandbox[1]["OUTPUT_DIR"]) / f"submit-{node}.sh"
    return dict(
        shlex.split(line.removeprefix("#SBATCH "))[0].removeprefix("--").split("=", 1)
        for line in script.read_text().splitlines()
        if line.startswith("#SBATCH ")
    )


def fake_resident_sources(deps, solver):
    for relative in ("elmm/src/SConstruct", "PoisFFT/src/SConstruct", "VkFFT/vkFFT/vkFFT.h"):
        path = deps / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    for relative in (
        "CMakeLists.txt",
        "dependencies.lock.json",
        "src/device_api.cpp",
        "include/poisson-solver/device_api.h",
    ):
        path = solver / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")


def test_node_default_submission_and_full_case(sandbox):
    _, env, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("sbatch")
    result = invoke("run_node.sh", "hopper01")
    assert result.returncode == 0, result.stderr
    submission = json.loads(capture.read_text())["argv"]
    assert "--parsable" in submission and "--wait" in submission
    request = batch_request(sandbox)
    assert request["partition"] == "gpu-ffa-gpulab"
    assert request["cpus-per-task"] == "8"
    assert request["mem"] == "32G" and request["gpus"] == "1"
    assert request["time"] == "01:30:00"
    assert not any(
        arg.startswith(("--partition", "--cpus-per-task", "--mem", "--gpus", "--time")) for arg in submission
    )
    assert execute_payload(sandbox).returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    assert argv[0] == "resident"
    assert values(argv, "--elmm") == ["master"]  # unstated: ELMM of its master branch
    assert values(argv, "--case") == ["channel-simple"]
    assert values(argv, "--threads") == ["4"]
    assert values(argv, "--gpu-threads") == ["1"]
    assert "--gpu-budget" not in argv  # unstated: the run takes what the device has free
    assert values(argv, "--jobs") == ["8"]
    assert values(argv, "--repeats") == ["7"]
    assert values(argv, "--warmups") == ["1"]
    assert values(argv, "--arch") == ["auto"]
    assert "--steps" not in argv
    assert values(argv, "--output-dir") == [env["OUTPUT_DIR"]]


@pytest.mark.parametrize(
    ("options", "name"),
    [
        ((), "-channel-simple-dp"),
        (("--case", "channel", "--precision", "sp", "--steps", "300", "--fast-fp"), "-sp-s300-fast"),
        (("--case", "channel", "--grid", "256,256,64", "--steps", "300"), "-dp-256x256x64-s300"),
        # ELMM's development branch is in the name; its master branch, which a run takes unasked, is not.
        (("--elmm", "dev", "--case", "channel", "--precision", "sp"), "-dev-sp"),
        (("--elmm", "master", "--case", "channel", "--precision", "sp"), "-sp"),
    ],
)
def test_node_names_a_result_directory_after_what_the_run_is(sandbox, options, name):
    _, _, _, _, invoke = sandbox
    workspace = fake_workspace(sandbox)
    result = invoke("run_node.sh", "bw01", "--dry-run", *options, overrides={"OUTPUT_DIR": ""})
    assert result.returncode == 0, result.stderr
    (directory,) = (workspace / "results" / "runs").iterdir()
    stamp = directory.name.removeprefix("bw01-").removesuffix(name)
    assert directory.name == f"bw01-{stamp}{name}"
    assert (
        len(stamp) == 16
        and stamp[8] == "T"
        and stamp.endswith("Z")
        and stamp.replace("T", "").removesuffix("Z").isdigit()
    )
    assert f"Output directory: {directory}" in result.stdout


def test_node_runs_the_development_branch_of_elmm_where_asked_and_no_third(sandbox):
    _, _, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("sbatch")
    result = invoke("run_node.sh", "hopper01", "--elmm", "dev")
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox).returncode == 0
    assert values(json.loads(capture.read_text())["argv"], "--elmm") == ["dev"]
    result = invoke("run_node.sh", "hopper01", "--elmm", "compact-filters")
    assert result.returncode == 2
    assert "elmm must be master or dev" in result.stderr
    result = invoke("run_node.sh", "hopper01", "--", "--elmm", "dev")
    assert result.returncode == 2
    assert "use --elmm before --" in result.stderr


@pytest.mark.parametrize(
    ("sinfo", "options", "cpus", "threads"),
    [
        ("48 1 48 1", ("--cpus", "all", "--threads", "all"), "48", "48"),
        # Slurm counts hardware threads there: a thread for each core.
        ("96 1 48 2", ("--cpus", "all", "--threads", "all"), "96", "48"),
        ("48 1 48 1", ("--cpus", "all"), "48", "4"),
        ("48 1 48 1", ("--cpus", "32", "--threads", "all"), "32", "32"),
    ],
)
def test_node_requests_the_whole_node_where_asked(sandbox, sinfo, options, cpus, threads):
    _, _, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("sinfo")
    result = invoke("run_node.sh", "bw01", "--dry-run", *options, overrides={"STUB_STDOUT": sinfo})
    assert result.returncode == 0, result.stderr
    assert batch_request(sandbox, "bw01")["cpus-per-task"] == cpus
    assert execute_payload(sandbox, "bw01").returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    assert values(argv, "--threads") == [threads] and values(argv, "--jobs") == [cpus]


def test_node_cannot_request_a_whole_node_it_does_not_know(sandbox):
    _, _, _, _, invoke = sandbox
    fake_workspace(sandbox)
    result = invoke("run_node.sh", "bw01", "--dry-run", "--cpus", "all")
    assert result.returncode != 0 and "give --cpus N" in result.stderr


def test_node_keeps_downloads_in_a_cache_between_runs(sandbox):
    tmp, env, capture, stub, invoke = sandbox
    workspace = fake_workspace(sandbox)
    stub("sbatch")
    result = invoke("run_node.sh", "hopper01")
    assert result.returncode == 0, result.stderr
    # The sandbox has no git: the job fetches what the submission could not.
    assert "Source cache not filled before submission" in result.stdout
    assert execute_payload(sandbox).returncode == 0
    assert json.loads(capture.read_text())["env"]["CACHE_ROOT"] == str(workspace / ".cache")
    assert (workspace / ".cache").is_dir()

    env["OUTPUT_DIR"] = str(tmp / "second")
    result = invoke("run_node.sh", "hopper01", "--dry-run", "--cache", tmp / "shared cache")
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox).returncode == 0
    assert json.loads(capture.read_text())["env"]["CACHE_ROOT"] == str(tmp / "shared cache")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (("--case", "channel"), "02:00:00"),
        (("--case", "channel", "--steps", "2"), "01:30:00"),
        (("--case", "channel", "--grid", "64x32x32"), "01:30:00"),
        (("--case", "channel", "--time", "08:00:00"), "08:00:00"),
    ],
)
def test_node_natural_channel_time_limit(sandbox, options, expected):
    fake_workspace(sandbox)
    result = sandbox[4]("run_node.sh", "hopper01", "--dry-run", *options)
    assert result.returncode == 0, result.stderr
    assert batch_request(sandbox)["time"] == expected


def test_node_forwards_simple_config_overrides(sandbox):
    fake_workspace(sandbox)
    stub = sandbox[3]
    stub("sbatch")
    result = sandbox[4](
        "run_node.sh",
        "hopper01",
        "--case",
        "channel-simple",
        "--grid",
        "64x32x32",
        "--domain-size",
        "6,2,1",
        "--end-time",
        "1.0",
        "--cfl",
        "0.25",
        "--advection",
        "4",
        "--re",
        "10000",
        "--timeout",
        "1200",
        "--build-timeout",
        "1800",
    )
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox).returncode == 0
    argv = json.loads(sandbox[2].read_text())["argv"]
    assert values(argv, "--grid") == ["64x32x32"]
    assert values(argv, "--domain-size") == ["6,2,1"]
    assert values(argv, "--end-time") == ["1.0"]
    assert values(argv, "--cfl") == ["0.25"]
    assert values(argv, "--advection") == ["4"]
    assert values(argv, "--re") == ["10000"]
    assert values(argv, "--timeout") == ["1200"]
    assert values(argv, "--build-timeout") == ["1800"]
    assert "--fast-fp" not in argv


def test_node_forwards_opt_in_fast_fp(sandbox):
    fake_workspace(sandbox)
    result = sandbox[4]("run_node.sh", "hopper01", "--dry-run", "--fast-fp")
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox).returncode == 0
    argv = json.loads(sandbox[2].read_text())["argv"]
    assert "--fast-fp" in argv
    assert "--nsys" not in argv


def test_node_forwards_opt_in_nsys_and_steps(sandbox):
    fake_workspace(sandbox)
    result = sandbox[4]("run_node.sh", "hopper01", "--dry-run", "--nsys-steps", "25")
    assert result.returncode == 0, result.stderr
    assert "Nsight Systems:" in result.stdout and "/resident/nsys" in result.stdout
    assert "load_module nsight-systems" in result.stdout
    assert execute_payload(sandbox).returncode == 0
    argv = json.loads(sandbox[2].read_text())["argv"]
    assert "--nsys" in argv
    assert values(argv, "--nsys-steps") == ["25"]


def test_node_resident_mode_forwards_sources_and_resources(sandbox):
    tmp, _, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    deps, solver = tmp / "pinned dependencies", tmp / "solver checkout"
    deps.mkdir()
    solver.mkdir()
    fake_resident_sources(deps, solver)
    result = invoke(
        "run_node.sh",
        "hopper01",
        "--dry-run",
        "--runtime",
        "native",
        "--experiment",
        "resident",
        "--deps",
        deps,
        "--solver",
        solver,
        "--steps",
        "2",
        "--repeats",
        "1",
    )
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox).returncode == 0
    record = json.loads(capture.read_text())
    assert record["argv"][0] == "resident"
    assert values(record["argv"], "--steps") == ["2"]
    assert record["env"]["DEPS_ROOT"] == str(deps)
    assert record["env"]["SOLVER_ROOT"] == str(solver)
    assert "/resident/report.json" in result.stdout
    assert "/resident/build.log" in result.stdout


def test_node_rejects_any_other_experiment_before_submission(sandbox):
    _, env, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("sbatch")
    result = invoke("run_node.sh", "hopper01", "--experiment", "sgs")
    assert result.returncode != 0 and "experiment must be resident" in result.stderr
    assert not capture.exists()
    assert not Path(env["OUTPUT_DIR"]).exists()


def test_native_resident_bootstraps_missing_tools_in_work_directory(sandbox):
    tmp, env, capture, _, invoke = sandbox
    workspace = fake_workspace(sandbox)
    python = tmp / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, shutil, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:2] == ['-c']:\n    sys.exit(1)\n"
        "if sys.argv[1:3] == ['-m', 'venv']:\n"
        "    target = Path(sys.argv[3]) / 'bin/python'\n"
        "    target.parent.mkdir(parents=True)\n    shutil.copy2(sys.argv[0], target)\n    sys.exit(0)\n"
        "with Path(os.environ['CAPTURE']).open('a') as output:\n"
        "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    python.chmod(0o755)
    env.update(PYTHON=str(python), WORK_DIR=str(tmp / "work"))
    result = invoke("entrypoint.sh", "resident", "--steps", "2")
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    # The first call updates pip, which must know dependency groups for the second.
    assert calls[0][:3] == ["-m", "pip", "install"] and calls[0][-2:] == ["--upgrade", "pip>=25.1"]
    assert calls[1][:3] == ["-m", "pip", "install"]
    assert values(calls[1], "--group") == [f"{workspace}/pyproject.toml:experiments"]
    assert calls[2][-3:] == [str(CONTAINERS / "resident_comparison.py"), "--steps", "2"]
    assert (tmp / "work/resident-python/bin/python").exists()


def test_native_resident_keeps_its_tools_in_the_cache(sandbox):
    tmp, env, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    for name in ("flock", "rm", "sha256sum"):
        (tmp / "commands" / name).symlink_to(shutil.which(name))
    python = tmp / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, shutil, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:2] == ['-c']:\n    print('3.12.0', sys.argv[0])\n"
        "    sys.exit(0 if 'sys.version' in sys.argv[2] else 1)\n"
        "if sys.argv[1:3] == ['-m', 'venv']:\n"
        "    target = Path(sys.argv[3]) / 'bin/python'\n"
        "    target.parent.mkdir(parents=True)\n    shutil.copy2(sys.argv[0], target)\n    sys.exit(0)\n"
        "with Path(os.environ['CAPTURE']).open('a') as output:\n"
        "    output.write(json.dumps([sys.argv[1:], os.environ.get('PIP_CACHE_DIR')]) + '\\n')\n"
    )
    python.chmod(0o755)
    cache = tmp / "cache"
    project = Path(env["WORKSPACE_ROOT"]) / "pyproject.toml"
    project.write_text('experiments = ["fparser==0.2.5"]\n')
    env.update(PYTHON=str(python), CACHE_ROOT=str(cache))

    def installs():
        result = invoke("entrypoint.sh", "resident", "--steps", "2")
        assert result.returncode == 0, result.stderr
        calls = [json.loads(line) for line in capture.read_text().splitlines()]
        capture.unlink()
        return [call for call in calls if call[0][:2] == ["-m", "pip"]], result.stdout

    first, _ = installs()
    # One call updates pip, the other installs the dependency group.
    assert len(first) == 2 and all(call[1] == str(cache / "pip") for call in first)
    # The second run takes the environment the first left.
    again, output = installs()
    assert again == [] and "Using the cached resident Python" in output
    # Other dependencies are another environment.
    project.write_text('experiments = ["fparser==0.2.6"]\n')
    updated, _ = installs()
    assert len(updated) == 2
    environments = [path for path in (cache / "python").iterdir() if path.is_dir()]
    assert len(environments) == 2 and all((path / ".complete").exists() for path in environments)


def test_node_resident_apptainer_receives_checkout_paths(sandbox):
    tmp, env, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    deps, solver = tmp / "deps", tmp / "solver"
    deps.mkdir()
    solver.mkdir()
    fake_resident_sources(deps, solver)
    env["SIF_FILE"] = str(tmp / "image.sif")
    result = invoke(
        "run_node.sh",
        "hopper01",
        "--dry-run",
        "--runtime",
        "apptainer",
        "--experiment",
        "resident",
        "--deps",
        deps,
        "--solver",
        solver,
    )
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox).returncode == 0
    record = json.loads(capture.read_text())
    assert Path(record["executable"]).name == "run-apptainer.sh"
    assert record["argv"][0] == "resident"
    assert record["env"]["DEPS_ROOT"] == str(deps)
    assert record["env"]["SOLVER_ROOT"] == str(solver)
    assert values(record["argv"], "--output-dir") == ["/output"]


@pytest.mark.parametrize("missing", ["elmm/src/SConstruct", "PoisFFT/src/SConstruct", "VkFFT/vkFFT/vkFFT.h"])
def test_node_resident_missing_dependency_fails_before_submission(sandbox, missing):
    tmp, _, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    deps, solver = tmp / "deps", tmp / "solver"
    fake_resident_sources(deps, solver)
    (deps / missing).unlink()
    stub("sbatch")
    result = invoke("run_node.sh", "bw01", "--experiment", "resident", "--deps", deps, "--solver", solver)
    assert result.returncode != 0 and "dependency checkout is missing" in result.stderr
    assert not capture.exists()


def test_node_resident_missing_solver_source_fails_before_submission(sandbox):
    tmp, _, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    deps, solver = tmp / "deps", tmp / "solver"
    fake_resident_sources(deps, solver)
    (solver / "src/device_api.cpp").unlink()
    stub("sbatch")
    result = invoke("run_node.sh", "bw01", "--experiment", "resident", "--deps", deps, "--solver", solver)
    assert result.returncode != 0 and "Poisson solver checkout is incomplete" in result.stderr
    assert not capture.exists()


@pytest.mark.parametrize("case_name", ["channel-simple", "channel"])
def test_root_launcher_forwards_each_named_preset_without_a_step_cap(sandbox, case_name):
    _, _, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    result = invoke(
        "../run_on_node.sh",
        "-p",
        "gpu-short",
        "-A",
        "kdss",
        "bw01",
        "--dry-run",
        "--case",
        case_name,
        "--runtime",
        "native",
    )
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox, "bw01").returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    assert values(argv, "--case") == [case_name]
    assert "--steps" not in argv


def test_node_dry_run_quotes_and_forwards_every_option(sandbox):
    tmp, env, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    config = tmp / "config & spaces"
    config.mkdir()
    marker = tmp / "must-not-exist"
    literal = f"$(touch {marker})"
    result = invoke(
        "run_node.sh",
        "bw01",
        "--dry-run",
        "--runtime",
        "native",
        "--case",
        "channel",
        "--config",
        config,
        "--steps",
        "50",
        "--threads",
        "6",
        "--gpu-threads",
        "2",
        "--gpu-budget",
        "16G",
        "--jobs",
        "10",
        "--cpus",
        "10",
        "--repeats",
        "5",
        "--warmups",
        "0",
        "--arch",
        "sm_120",
        "--",
        "--target-reduction",
        "0.20",
        "--label",
        literal,
    )
    assert result.returncode == 0, result.stderr
    assert not capture.exists() and not marker.exists()
    assert execute_payload(sandbox, "bw01").returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    for option, expected in {
        "--case": "channel",
        "--config": str(config),
        "--steps": "50",
        "--threads": "6",
        "--gpu-threads": "2",
        "--gpu-budget": "16G",
        "--jobs": "10",
        "--repeats": "5",
        "--warmups": "0",
        "--arch": "sm_120",
        "--label": literal,
    }.items():
        assert values(argv, option) == [expected]
    assert not marker.exists()


def test_node_missing_scheduler_never_runs_locally(sandbox):
    _, _, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    result = invoke("run_node.sh", "hopper01")
    assert result.returncode != 0 and "sbatch is unavailable" in result.stderr
    assert not capture.exists()


def test_node_job_script_is_immutable(sandbox):
    _, env, _, _, invoke = sandbox
    fake_workspace(sandbox)
    assert invoke("run_node.sh", "hopper01", "--dry-run").returncode == 0
    script = Path(env["OUTPUT_DIR"]) / "submit-hopper01.sh"
    before = script.read_bytes()
    result = invoke("run_node.sh", "hopper01", "--dry-run", "--case", "channel")
    assert result.returncode != 0 and "immutable" in result.stderr
    assert script.read_bytes() == before


@pytest.mark.parametrize(
    "args",
    [
        ["--cpus", "3"],
        ["--threads", "9"],
        ["--gpu-threads", "9"],
        ["--gpu-threads", "0"],
        ["--gpu-budget", "lots"],
        ["--gpu-budget", "0"],
        ["--jobs", "9"],
        ["--warmups", "-1"],
        ["--repeats", "0"],
        ["--case", "wrong"],
        ["--case", "second-order"],
        ["--runtime", "wrong"],
        ["--steps"],
        ["--nsys-steps", "0"],
    ],
)
def test_node_rejects_invalid_resources_before_dispatch(sandbox, args):
    _, _, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    result = invoke("run_node.sh", "hopper01", *args)
    assert result.returncode != 0 and not capture.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--threads", "99"],
        ["--jobs=99"],
        ["--config", "/host/config"],
        ["--output-dir=/host/results"],
        ["--work-dir", "/host/work"],
        ["--arch", "100"],
        ["--case", "channel"],
        ["--steps", "10"],
        ["--fast-fp"],
        ["--nsys"],
        ["--nsys-steps", "25"],
    ],
)
def test_node_extra_arguments_cannot_override_checked_options(sandbox, args):
    _, _, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    result = invoke("run_node.sh", "hopper01", "--dry-run", "--", *args)
    assert result.returncode != 0 and "before --" in result.stderr
    assert not capture.exists()


def test_node_scheduler_status_and_no_wait(sandbox):
    _, _, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("sbatch")
    result = invoke("run_node.sh", "bw01", "--no-wait", "--account", "account & literal", overrides={"STUB_EXIT": "37"})
    assert result.returncode == 37
    argv = json.loads(capture.read_text())["argv"]
    assert "--parsable" in argv and "--wait" not in argv
    assert batch_request(sandbox, "bw01")["account"] == "account & literal"


def test_original_top_level_command_preserves_site_defaults_and_prints_paths(sandbox):
    _, env, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("sbatch")
    result = invoke(
        "../run_on_node.sh",
        "-p",
        "gpu-short",
        "-A",
        "kdss",
        "bw01",
        overrides={
            "STUB_STDOUT": "12345;cluster",
            "SBATCH_MEM_PER_NODE": "16000",
            "SBATCH_CPUS_PER_TASK": "4",
        },
    )
    assert result.returncode == 0, result.stderr
    request = batch_request(sandbox, "bw01")
    assert {key: request[key] for key in ("partition", "account", "nodelist")} == {
        "partition": "gpu-short",
        "account": "kdss",
        "nodelist": "bw01",
    }
    record = json.loads(capture.read_text())
    # Slurm retains its original environment-over-directive precedence.
    assert record["env"]["SBATCH_MEM_PER_NODE"] == "16000"
    assert record["env"]["SBATCH_CPUS_PER_TASK"] == "4"
    assert record["argv"] == ["--parsable", "--wait", str(Path(env["OUTPUT_DIR"]) / "submit-bw01.sh")]
    for expected in (
        env["OUTPUT_DIR"],
        "resident/report.json",
        "resident/build.log",
        "Job ID: 12345",
        "slurm-12345.out",
        "slurm-12345.err",
        "squeue -j 12345",
        "scancel 12345",
    ):
        assert expected in result.stdout
    assert execute_payload(sandbox, "bw01").returncode == 0
    payload = json.loads(capture.read_text())
    assert payload["argv"][0] == "resident"
    # Without --solver the run checks out the solver's pinned revision, as it does ELMM's.
    assert "SOLVER_ROOT" not in payload["env"]
    assert "DEPS_ROOT" not in payload["env"]


def test_reduced_cpu_request_defaults_build_jobs_to_that_budget(sandbox):
    _, _, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    result = invoke("run_node.sh", "bw01", "--dry-run", "-c", "4")
    assert result.returncode == 0, result.stderr
    assert batch_request(sandbox, "bw01")["cpus-per-task"] == "4"
    assert execute_payload(sandbox, "bw01").returncode == 0
    assert values(json.loads(capture.read_text())["argv"], "--jobs") == ["4"]


def test_site_reduced_cpu_allocation_caps_default_build_jobs(sandbox):
    _, env, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    env["SLURM_CPUS_PER_TASK"] = "4"
    assert invoke("run_node.sh", "bw01", "--dry-run").returncode == 0
    result = execute_payload(sandbox, "bw01")
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert values(argv, "--jobs") == ["4"]
    assert values(argv, "--threads") == ["4"]


def test_modules_are_loaded_before_automatic_apptainer_selection(sandbox):
    tmp, env, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    module_bin = tmp / "module-tools"
    stub("apptainer", directory=module_bin)
    sif = tmp / "image.sif"
    sif.touch()
    module_log = tmp / "modules.log"
    env.update(SIF_FILE=str(sif), MODULE_BIN=str(module_bin), MODULE_LOG=str(module_log))
    env["BASH_FUNC_module%%"] = """() { printf '%s\\n' "$*" >> "$MODULE_LOG";
if [[ "$*" == "load apptainer" ]]; then export PATH="$MODULE_BIN:$PATH"; fi
}"""
    result = invoke("run_node.sh", "bw01", "--dry-run")
    assert result.returncode == 0, result.stderr
    result = execute_payload(sandbox, "bw01")
    assert result.returncode == 0, result.stderr
    assert module_log.read_text().splitlines() == ["load apptainer", "load cuda", "load gcc", "load python3.12", "list"]
    record = json.loads(capture.read_text())
    assert Path(record["executable"]).name == "run-apptainer.sh"
    assert "Results and logs:" in result.stdout


def test_missing_optional_modules_are_logged_and_cuda_environment_is_retained(sandbox):
    _, env, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    env["BASH_FUNC_module%%"] = """() {
case "$*" in
 "load cuda") export CUDA_HOME=/usr/local/cuda-13.4; export LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64; return 0 ;;
 "load python/3.12") return 0 ;;
 "list") printf 'Loaded: cuda, python/3.12\\n'; return 0 ;;
 *) printf 'Lmod error: unknown module %s\\n' "$*" >&2; return 1 ;;
esac
}"""
    assert invoke("run_node.sh", "bw01", "--dry-run").returncode == 0
    result = execute_payload(sandbox, "bw01")
    assert result.returncode == 0, result.stderr
    log = Path(env["OUTPUT_DIR"]) / "modules.log"
    for module in ("apptainer", "gcc", "python3.12"):
        assert f"Lmod error: unknown module load {module}" in log.read_text()
    assert "Loaded: cuda, python/3.12" in log.read_text()
    assert "Lmod error" not in result.stderr
    assert f"Module setup log: {log}" in result.stdout
    assert "Loaded module: cuda" in result.stdout
    selected = json.loads(capture.read_text())["env"]
    assert selected["CUDA_HOME"] == "/usr/local/cuda-13.4"
    assert selected["LD_LIBRARY_PATH"] == "/usr/local/cuda-13.4/lib64"


def test_worker_reports_failure_and_retains_status(sandbox):
    _, env, _, _, invoke = sandbox
    fake_workspace(sandbox)
    env["STUB_EXIT"] = "37"
    assert invoke("run_node.sh", "bw01", "--dry-run").returncode == 0
    result = execute_payload(sandbox, "bw01")
    assert result.returncode == 37
    assert "Job exit status: 37" in result.stdout
    assert env["OUTPUT_DIR"] in result.stdout


def test_native_uses_newer_python_without_replacing_plot_python(sandbox):
    _, env, capture, _, invoke = sandbox
    fake_workspace(sandbox)
    env["PLOT_PYTHON"] = "/system/python3.9-with-plots"
    assert invoke("run_node.sh", "bw01", "--dry-run", "--runtime", "native").returncode == 0
    result = execute_payload(sandbox, "bw01")
    assert result.returncode == 0, result.stderr
    selected = json.loads(capture.read_text())["env"]
    assert selected["PYTHON"] == "python3.12"
    assert selected["PLOT_PYTHON"] == env["PLOT_PYTHON"]
    assert "compiler Python: python3.12" in result.stdout


def test_native_preserves_original_gfortran_preference(sandbox):
    _, env, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("gfortran-15")
    env.pop("FC", None)
    assert invoke("run_node.sh", "bw01", "--dry-run", "--runtime", "native").returncode == 0
    result = execute_payload(sandbox, "bw01")
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text())["env"]["FC"] == "gfortran-15"


def test_original_interactive_launch_preserves_account_and_resources(sandbox):
    _, _, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("srun")
    result = invoke("run_node.sh", "-p", "gpu-short", "-A", "kdss", "bw01", "--interactive")
    assert result.returncode == 0, result.stderr
    record = json.loads(capture.read_text())
    assert Path(record["executable"]).name == "srun"
    assert "--partition=gpu-short" in record["argv"]
    assert "--account=kdss" in record["argv"]
    assert "--cpus-per-task=8" in record["argv"]
    assert record["argv"][-2] == "bash"


def test_node_container_maps_external_config_and_scratch(sandbox):
    tmp, env, capture, stub, invoke = sandbox
    fake_workspace(sandbox)
    stub("apptainer")
    sif = tmp / "image with spaces.sif"
    sif.touch()
    env.update(SIF_FILE=str(sif), CUDA_VISIBLE_DEVICES="GPU-selected")
    config = tmp / "outside config"
    config.mkdir()
    scratch = tmp / "outside scratch"
    result = invoke("run_node.sh", "bw01", "--dry-run", "--config", config, "--work-dir", scratch)
    assert result.returncode == 0, result.stderr
    assert execute_payload(sandbox, "bw01").returncode == 0
    record = json.loads(capture.read_text())
    assert values(record["argv"], "--output-dir") == ["/output"]
    assert values(record["argv"], "--work-dir") == ["/work"]
    assert values(record["argv"], "--config") == ["/container-config/outside config"]
    assert f"{scratch}:/work" in record["env"]["APPTAINER_BINDPATH"]
    assert f"{config}:/container-config/outside config:ro" in record["env"]["APPTAINER_BINDPATH"]
    assert record["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-selected"


def test_node_payload_reaches_actual_apptainer_wrapper(sandbox):
    tmp, env, capture, stub, invoke = sandbox
    workspace = fake_workspace(sandbox)
    shutil.copy2(CONTAINERS / "run-apptainer.sh", workspace / "containers" / "run-apptainer.sh")
    stub("apptainer")
    sif = tmp / "image.sif"
    sif.touch()
    env["SIF_FILE"] = str(sif)
    config = tmp / "external config"
    config.mkdir()
    result = invoke("run_node.sh", "hopper01", "--dry-run", "--config", config)
    assert result.returncode == 0, result.stderr
    result = execute_payload(sandbox)
    assert result.returncode == 0, result.stderr
    record = json.loads(capture.read_text())
    argv = record["argv"]
    command = argv[argv.index(str(sif)) + 1 :]
    assert values(command, "--output-dir") == ["/output"]
    assert values(command, "--work-dir") == ["/output/work"]
    assert values(command, "--config") == ["/container-config/external config"]
    assert f"{env['OUTPUT_DIR']}:/output" in values(argv, "--bind")
    assert f"{workspace}:/workspace:ro" in values(argv, "--bind")
    assert f"{config}:/container-config/external config:ro" in record["env"]["APPTAINER_BINDPATH"]


def test_docker_cpu_command_has_writable_output_without_tty(sandbox):
    tmp, env, capture, stub, invoke = sandbox
    stub("docker")
    marker = tmp / "must-not-run"
    command = ["doctor", "--label", f"literal & $(touch {marker})"]
    result = invoke("run-docker.sh", *command)
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert not any(flag in argv for flag in ("-it", "-t", "--tty", "--gpus"))
    assert values(argv, "--volume") == [f"{env['OUTPUT_DIR']}:/output"]
    assert "WORK_DIR=/output/work" in values(argv, "--env")
    assert "NVIDIA_VISIBLE_DEVICES=void" in values(argv, "--env")
    assert argv[-len(command) :] == command
    assert "Container runtime: docker (docker)" in result.stdout
    assert "Image: fortran-abomination:latest" in result.stdout
    assert f"Output directory: {env['OUTPUT_DIR']} -> /output" in result.stdout
    assert f"User ID: {os.getuid()}:{os.getgid()}" in result.stdout
    announced = next(
        line.removeprefix("Command:") for line in result.stdout.splitlines() if line.startswith("Command:")
    )
    assert shlex.split(announced) == command
    assert not marker.exists()


def test_docker_sources_are_explicit_read_only_overrides(sandbox):
    tmp, _, capture, stub, invoke = sandbox
    stub("docker")
    overrides = {}
    for name in ("WORKSPACE_ROOT", "COMPILER_ROOT"):
        path = tmp / f"{name} & spaces"
        path.mkdir()
        overrides[name] = str(path)
    result = invoke("run-docker.sh", "doctor", "--label", "literal & value", overrides=overrides)
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    mounts = values(argv, "--volume")
    for name, target in {"WORKSPACE_ROOT": "/workspace", "COMPILER_ROOT": "/compiler-source"}.items():
        assert f"{overrides[name]}:{target}:ro" in mounts
    assert "--gpus" not in argv
    assert argv[-3:] == ["doctor", "--label", "literal & value"]


@pytest.mark.parametrize("selection,expected", [("2,4", '"device=2,4"'), ("GPU-selected", '"device=GPU-selected"')])
def test_docker_preserves_scheduler_gpu_selection(sandbox, selection, expected):
    _, _, capture, stub, invoke = sandbox
    stub("docker")
    result = invoke("run-docker.sh", "resident", overrides={"CUDA_VISIBLE_DEVICES": selection})
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert values(argv, "--gpus") == [expected]
    assert f"NVIDIA_VISIBLE_DEVICES={selection}" in values(argv, "--env")
    assert not any(value.startswith("CUDA_VISIBLE_DEVICES=") for value in values(argv, "--env"))


def test_docker_explicit_gpu_override_and_disable(sandbox):
    _, _, capture, stub, invoke = sandbox
    stub("docker")
    overrides = {"CUDA_VISIBLE_DEVICES": "1", "GPU_DEVICES": "GPU-selected"}
    assert invoke("run-docker.sh", "resident", overrides=overrides).returncode == 0
    assert values(json.loads(capture.read_text())["argv"], "--gpus") == ['"device=GPU-selected"']
    overrides["GPU_DEVICES"] = ""
    assert invoke("run-docker.sh", "resident", overrides=overrides).returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    assert "--gpus" not in argv and "CUDA_VISIBLE_DEVICES=" in values(argv, "--env")


def test_podman_uses_cdi_selected_devices(sandbox):
    _, _, capture, stub, invoke = sandbox
    stub("podman")
    result = invoke("run-docker.sh", "resident", overrides={"GPU_DEVICES": "0,2"})
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert values(argv, "--device") == ["nvidia.com/gpu=0", "nvidia.com/gpu=2"]
    assert values(argv, "--unsetenv") == ["NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
    assert values(argv, "--userns") == (["keep-id"] if os.getuid() else [])
    assert values(argv, "--user") == [f"{os.getuid()}:{os.getgid()}"]


def test_podman_cpu_command_disables_image_default_gpu_visibility(sandbox):
    _, _, capture, stub, invoke = sandbox
    stub("podman")
    result = invoke("run-docker.sh", "doctor")
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert "--device" not in argv
    assert "NVIDIA_VISIBLE_DEVICES=void" in values(argv, "--env")


def test_docker_compatibility_command_uses_podman_flags(sandbox):
    _, _, capture, stub, invoke = sandbox
    stub("docker")
    stub("podman")
    result = invoke(
        "run-docker.sh",
        "resident",
        overrides={
            "STUB_VERSION": "podman version 5.4.0",
            "CUDA_VISIBLE_DEVICES": "GPU-one,GPU-two",
            "SLURM_JOB_ID": "123",
        },
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(capture.read_text())
    assert Path(record["executable"]).name == "docker"
    assert "--gpus" not in record["argv"]
    assert values(record["argv"], "--device") == ["nvidia.com/gpu=GPU-one", "nvidia.com/gpu=GPU-two"]
    assert values(record["argv"], "--unsetenv") == ["NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
    assert values(record["argv"], "--userns") == (["keep-id"] if os.getuid() else [])


@pytest.mark.parametrize(
    "engine,version",
    [
        ("docker", "Docker version 28.0.0"),
        ("podman", "podman version 5.4.0"),
        ("docker", "podman version 5.4.0"),
    ],
)
@pytest.mark.parametrize("stdin_tty,stdout_tty", [(True, True), (True, False), (False, True), (False, False)])
def test_interactive_flags_require_both_input_and_output_terminals(sandbox, engine, version, stdin_tty, stdout_tty):
    tmp, env, capture, stub, _ = sandbox
    stub(engine)
    master, slave = pty.openpty()
    try:
        result = subprocess.run(
            ["/bin/bash", str(CONTAINERS / "run-docker.sh"), "bash"],
            cwd=tmp,
            env={**env, "STUB_VERSION": version},
            stdin=slave if stdin_tty else subprocess.DEVNULL,
            stdout=slave if stdout_tty else subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    finally:
        os.close(slave)
        os.close(master)
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert ("-it" in argv) == (stdin_tty and stdout_tty)
    assert (values(argv, "--userns") == ["keep-id"]) == ("podman" in version and os.getuid() != 0)


def test_rootful_podman_keeps_existing_user_namespace_behavior(sandbox):
    tmp, _, capture, stub, invoke = sandbox
    stub("podman")
    identity = tmp / "commands" / "id"
    identity.unlink()
    identity.write_text("#!/bin/bash\nprintf '0\\n'\n")
    identity.chmod(0o755)
    result = invoke("run-docker.sh", "doctor")
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert values(argv, "--user") == ["0:0"]
    assert "--userns" not in argv


@pytest.mark.parametrize(
    "engine,version",
    [
        ("docker", "Docker version 28.0.0"),
        ("podman", "podman version 5.4.0"),
        ("docker", "podman version 5.4.0"),
    ],
)
@pytest.mark.parametrize(
    "job_variable,selection",
    [
        ("SLURM_JOB_ID", "0"),
        ("SLURM_JOBID", "0,1"),
        ("SLURM_JOB_ID", "GPU-selected,1"),
    ],
)
def test_container_engine_rejects_ambiguous_slurm_gpu_ordinals(sandbox, engine, version, job_variable, selection):
    _, _, capture, stub, invoke = sandbox
    stub(engine)
    result = invoke(
        "run-docker.sh",
        "resident",
        overrides={
            job_variable: "123",
            "CUDA_VISIBLE_DEVICES": selection,
            "STUB_VERSION": version,
        },
    )
    assert result.returncode != 0 and "GPU_DEVICES=GPU-UUID" in result.stderr
    assert not capture.exists()


@pytest.mark.parametrize(
    "engine,version",
    [
        ("docker", "Docker version 28.0.0"),
        ("podman", "podman version 5.4.0"),
        ("docker", "podman version 5.4.0"),
    ],
)
def test_container_engine_slurm_accepts_explicit_gpu_uuid(sandbox, engine, version):
    _, _, capture, stub, invoke = sandbox
    stub(engine)
    result = invoke(
        "run-docker.sh",
        "resident",
        overrides={
            "SLURM_JOB_ID": "123",
            "CUDA_VISIBLE_DEVICES": "0",
            "GPU_DEVICES": "GPU-selected",
            "STUB_VERSION": version,
        },
    )
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    if "podman" in version:
        assert values(argv, "--device") == ["nvidia.com/gpu=GPU-selected"]
        assert "--gpus" not in argv
    else:
        assert values(argv, "--gpus") == ['"device=GPU-selected"']


def test_build_preserves_docker_compatibility_launcher(sandbox):
    _, _, capture, stub, invoke = sandbox
    stub("docker")
    stub("podman")
    result = invoke(
        "build-docker.sh",
        "--tag",
        "local-image:test",
        "--no-cache",
        overrides={
            "STUB_VERSION": "podman version 5.4.0",
        },
    )
    assert result.returncode == 0, result.stderr
    assert "Engine:     docker (podman)" in result.stdout
    record = json.loads(capture.read_text())
    assert Path(record["executable"]).name == "docker"
    assert record["argv"][0] == "build"
    assert values(record["argv"], "-t") == ["local-image:test"]
    assert "--no-cache" in record["argv"]


@pytest.fixture
def sif_env(sandbox):
    tmp, env, _, _, _ = sandbox
    path = tmp / "image with spaces.sif"
    path.touch()
    env["SIF_FILE"] = str(path)
    return path


def test_apptainer_cpu_command_and_environment_isolation(sandbox, sif_env):
    _, env, capture, stub, invoke = sandbox
    stub("apptainer")
    result = invoke(
        "run-apptainer.sh", "doctor", overrides={"APPTAINERENV_LD_PRELOAD": "/bad", "SINGULARITYENV_WORK_DIR": "/bad"}
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(capture.read_text())
    argv = record["argv"]
    assert all(flag in argv for flag in ("--cleanenv", "--no-home")) and "--nv" not in argv
    assert f"{env['OUTPUT_DIR']}:/output" in values(argv, "--bind")
    assert argv[-2:] == [str(sif_env), "doctor"]
    assert not any(name.startswith(("APPTAINERENV_", "SINGULARITYENV_")) for name in record["env"])


def test_apptainer_gpu_visibility_and_existing_bind_plan(sandbox, sif_env):
    _, _, capture, stub, invoke = sandbox
    stub("apptainer")
    result = invoke(
        "run-apptainer.sh",
        "resident",
        "--arch",
        "120",
        overrides={"CUDA_VISIBLE_DEVICES": "GPU-selected", "APPTAINER_BINDPATH": "/scratch:/work"},
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(capture.read_text())
    assert "--nv" in record["argv"]
    assert "CUDA_VISIBLE_DEVICES=GPU-selected" in values(record["argv"], "--env")
    assert record["env"]["APPTAINER_BINDPATH"] == "/scratch:/work"
    assert record["argv"][-3:] == ["resident", "--arch", "120"]


def test_apptainer_binds_explicit_solver_checkout_read_only(sandbox, sif_env):
    tmp, _, capture, stub, invoke = sandbox
    stub("apptainer")
    solver = tmp / "solver checkout"
    solver.mkdir()
    result = invoke("run-apptainer.sh", "doctor", overrides={"SOLVER_ROOT": str(solver)})
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert f"{solver}:/solver-source:ro" in values(argv, "--bind")
    assert "SOLVER_ROOT=/solver-source" in values(argv, "--env")


def test_apptainer_keeps_a_solver_inside_the_workspace_at_its_path_there(sandbox, sif_env):
    tmp, _, capture, stub, invoke = sandbox
    stub("apptainer")
    workspace = tmp / "workspace"
    solver = workspace / "poisson-solver"
    solver.mkdir(parents=True)
    result = invoke(
        "run-apptainer.sh", "resident", overrides={"WORKSPACE_ROOT": str(workspace), "SOLVER_ROOT": str(solver)}
    )
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert f"{workspace}:/workspace:ro" in values(argv, "--bind")
    assert f"{solver}:/solver-source:ro" not in values(argv, "--bind")
    assert "SOLVER_ROOT=/workspace/poisson-solver" in values(argv, "--env")


def test_apptainer_resident_binds_dependencies_and_enables_gpu(sandbox, sif_env):
    tmp, _, capture, stub, invoke = sandbox
    stub("apptainer")
    deps = tmp / "dependency checkouts"
    deps.mkdir()
    result = invoke("run-apptainer.sh", "resident", overrides={"DEPS_ROOT": str(deps)})
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert f"{deps}:/dependencies:ro" in values(argv, "--bind")
    assert "DEPS_ROOT=/dependencies" in values(argv, "--env")
    assert "--nv" in argv


def test_apptainer_binds_the_cache_writable(sandbox, sif_env):
    tmp, _, capture, stub, invoke = sandbox
    stub("apptainer")
    cache = tmp / "download cache"
    result = invoke("run-apptainer.sh", "resident", overrides={"CACHE_ROOT": str(cache)})
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert f"{cache}:/cache" in values(argv, "--bind")
    assert "CACHE_ROOT=/cache" in values(argv, "--env")
    assert cache.is_dir()


@pytest.mark.parametrize("script,engine", [("run-docker.sh", "docker"), ("run-apptainer.sh", "apptainer")])
def test_container_failure_status_is_preserved(sandbox, sif_env, script, engine):
    _, _, _, stub, invoke = sandbox
    stub(engine)
    result = invoke(script, "doctor", overrides={"STUB_EXIT": "41"})
    assert result.returncode == 41


@pytest.mark.parametrize("command", ["resident"])
def test_apptainer_gpu_commands_request_gpu_by_default(sandbox, command):
    tmp, _, capture, stub, invoke = sandbox
    stub("apptainer")
    sif = tmp / "compiler.sif"
    sif.write_text("fake image\n")
    result = invoke("run-apptainer.sh", command, overrides={"SIF_FILE": str(sif)})
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text())["argv"]
    assert "--nv" in argv
    assert argv[-1] == command
