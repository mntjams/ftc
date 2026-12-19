"""
`scripts/check_elmm.py`: its comparison on records written here, and the whole
command on small temporary repositories that hold the compiler and
`benchmarks/cdu`.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from compiler.resident.yields import compute_yield
from compiler.tests.resident_application_support import find_fortran_compiler
from scripts.check_elmm import (
    CANNOT_COMPARE,
    OTHER_ENTRIES,
    SAME,
    WORSE,
    SetupError,
    Side,
    compare_preparations,
    read_preparation,
)

ROOT = Path(__file__).resolve().parents[2]
# The command, relative to a repository.
CHECK_SCRIPT = Path("scripts/check_elmm.py")
CDU = "benchmarks/cdu/cdu.toml"

# The tests that prepare run the compiler's preprocessing.
needs_fortran = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


def make_entry(procedure, *spans, directory="/out", sequential=0):
    """
    Make an entry of `packages.json` whose **Entry nests** have `spans`.

    Its paths lie in `directory`.
    """
    return {
        "entry_nests": {
            "procedure": procedure,
            "source": f"{directory}/configured/step.f90",
            "source_loop_spans": [list(span) for span in spans],
        },
        "directory": f"{directory}/entries/a1",
        "entry": {"region_execution": [{"sequential_loops": sequential}]},
    }


def write_preparation(folder, entries, rejected=(), audit=(), yields=None):
    """
    Write the records of a preparation of `entries` into `folder`, where
    `rejected` are the procedures of **Nests** that stay on the host.

    Returns the side whose preparation it is.
    """
    side = Side(folder.name, "0" * 40, folder)
    packages = [{"entries": entries}]
    selection = {
        "rejected": [
            {"procedure": procedure, "reason": "Cannot parallelize"}
            for procedure in rejected
        ]
    }
    audit_list = list(audit)
    computed = (
        yields
        if yields is not None
        else compute_yield(packages, selection, audit_list)
    )
    records = {
        "prepared.json": {
            "yields": computed,
            "packages": str(side.preparation / "packages.json"),
        },
        "packages.json": packages,
        "resident/prepared.json": {"selection": selection, "audit": audit_list},
        "host-accesses.json": audit_list,
    }
    for path, record in records.items():
        file = side.preparation / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(record))
    return side


def compare_sides(base: Side, head: Side) -> int:
    """Compare two fixture preparations and return the exit status."""
    return compare_preparations(
        base.label, read_preparation(base), head.label, read_preparation(head)
    )


ENTRIES = [
    make_entry("m::step", (10, 20)),
    make_entry("m::walls", (5, 8), (9, 12)),
]


def test_same_entries_and_yield_exit_0(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::walls", (5, 8), (9, 12), directory="/other"),
            make_entry("m::step", (10, 20), directory="/other"),
        ],
    )

    assert compare_sides(base, head) == SAME
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 2 entries covering 3 nests\n"
        "head yields what base does, with the same entries.\n"
    )


def test_same_counts_in_other_entries_exit_2(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::step", (10, 20)),
            make_entry("m::walls", (5, 8)),
            make_entry("m::walls", (9, 12)),
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 3 entries covering 3 nests\n"
        "Entries added (2):\n"
        "  m::walls, lines 5-8\n"
        "  m::walls, lines 9-12\n"
        "Entries removed (1):\n"
        "  m::walls, lines 5-8, 9-12\n"
        "head yields no less than base, with other entries.\n"
    )


def test_worse_yield_exits_1_and_lists_entries_too(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", ENTRIES)
    head = write_preparation(
        tmp_path / "head", ENTRIES[1:], rejected=["m::step"]
    )

    assert compare_sides(base, head) == WORSE
    assert capsys.readouterr().out == (
        "base: 2 entries covering 3 nests\n"
        "head: 1 entries covering 2 nests\n"
        "Worse than base:\n"
        "  step: 1 loop nests stay on the host, 0 before (Cannot parallelize)\n"
        "Entries removed (1):\n"
        "  m::step, lines 10-20\n"
        "head yields less than base.\n"
    )

    # The other way round, the yield is better and the entry added.
    assert compare_sides(head, base) == OTHER_ENTRIES
    assert "Better than head:\n  step: 0 loop nests stay on the host" in (
        capsys.readouterr().out
    )


def test_added_entry_with_sequential_loops_and_gather_exits_2(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4))], rejected=["m::ib"]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::ib", (1, 4)),
            make_entry("m::ib", (10, 14), sequential=1),
            make_entry("m::ib", (20, 24), sequential=2),
        ],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            },
            {
                "procedure": "m::ib::fort_gath1_count",
                "text": "t = size(p(e)%ip)",
                "access": "read",
            },
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    out = capsys.readouterr().out
    assert "Worse than base:" not in out
    assert (
        "Better than base:\n  ib: 0 loop nests stay on the host, 1 before\n"
        in out
    )
    assert (
        "Gather cost:\n"
        "  ib: gather runs 2 host statements taking arrays from the device, "
        "0 before\n" in out
    )
    assert (
        "Entries added (2):\n"
        "  m::ib, lines 10-14 (1 sequential loop)\n"
        "  m::ib, lines 20-24 (2 sequential loops)\n" in out
    )
    assert "head yields no less than base, with other entries.\n" in out


def test_older_base_without_gather_accesses_and_with_region_key_exits_2(
    tmp_path, capsys
):
    legacy_entry = {
        "region": {
            "procedure": "m::ib",
            "source_loop_spans": [[1, 4]],
        },
        "entry": {"region_execution": [{"sequential_loops": 0}]},
    }
    older_yield = {
        "compiled": {"ib": 1},
        "host": {},
        "sequential": {},
        "accesses": {"ib::fort_gath1": 1},
        "leaves": [],
        "publishes": [],
    }
    base = write_preparation(
        tmp_path / "base", [legacy_entry], yields=older_yield
    )
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4)), make_entry("m::ib", (10, 14))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            },
            {
                "procedure": "m::ib::fort_gath1_count",
                "text": "t = size(p(e)%ip)",
                "access": "read",
            },
        ],
    )

    assert compare_sides(base, head) == OTHER_ENTRIES
    out = capsys.readouterr().out
    assert "Worse than base:" not in out
    assert (
        "Gather cost:\n"
        "  ib: gather runs 2 host statements taking arrays from the device, "
        "1 before\n" in out
    )


def test_matched_entry_sequential_increase_exits_1_beside_added_entry(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4), sequential=0)]
    )
    head = write_preparation(
        tmp_path / "head",
        [
            make_entry("m::ib", (1, 4), sequential=1),
            make_entry("m::ib", (10, 14), sequential=1),
        ],
    )

    assert compare_sides(base, head) == WORSE
    out = capsys.readouterr().out
    assert (
        "Worse than base:\n"
        "  ib: entries run 1 loops one iteration after another, 0 before\n"
        in out
    )


def test_removed_and_added_entry_with_sequential_increase_exits_1(
    tmp_path, capsys
):
    base = write_preparation(
        tmp_path / "base", [make_entry("m::ib", (1, 4), sequential=0)]
    )
    head = write_preparation(
        tmp_path / "head", [make_entry("m::ib", (2, 5), sequential=1)]
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  ib: entries run 1 loops one iteration after another, 0 before\n"
        in capsys.readouterr().out
    )


def test_gather_increase_without_added_entry_exits_1_with_statements(
    tmp_path, capsys
):
    base = write_preparation(tmp_path / "base", [make_entry("m::ib", (1, 4))])
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "Worse than base:\n"
        "  ib: gather runs 1 host statements taking arrays from the device, "
        "0 before\n"
        "      c(n) = p(e)%c\n" in capsys.readouterr().out
    )


def test_gather_decrease_reports_as_better(tmp_path, capsys):
    base = write_preparation(
        tmp_path / "base",
        [make_entry("m::ib", (1, 4))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "c(n) = p(e)%c",
                "access": "arrays",
            }
        ],
    )
    head = write_preparation(tmp_path / "head", [make_entry("m::ib", (1, 4))])

    assert compare_sides(base, head) == SAME
    assert (
        "Better than base:\n"
        "  ib: gather runs 0 host statements taking arrays from the device, "
        "1 before\n" in capsys.readouterr().out
    )


def test_leave_in_gather_routine_exits_1(tmp_path, capsys):
    base = write_preparation(tmp_path / "base", [make_entry("m::ib", (1, 4))])
    head = write_preparation(
        tmp_path / "head",
        [make_entry("m::ib", (1, 4)), make_entry("m::ib", (10, 14))],
        audit=[
            {
                "procedure": "m::ib::fort_gath1",
                "text": "CALL bad(a)",
                "access": "leave",
            }
        ],
    )

    assert compare_sides(base, head) == WORSE
    assert (
        "ib::fort_gath1: 1 host statements end the stay on the device, "
        "0 before" in capsys.readouterr().out
    )


def test_incomplete_preparation_names_revision_and_report(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    record = base.preparation / "prepared.json"

    record.write_text(json.dumps({"packages": "packages.json"}))
    with pytest.raises(SetupError) as error:
        read_preparation(base)
    assert str(error.value) == (
        f"the preparation of base ({'0' * 40}) is incomplete: {record} does "
        "not say what the preparation yields, as the record of an older "
        f"compiler does not; its report is in {base.folder}"
    )

    record.unlink()
    with pytest.raises(SetupError, match=f"{record} is missing"):
        read_preparation(base)


def test_entry_without_spans_is_incomplete_preparation(tmp_path):
    base = write_preparation(tmp_path / "base", ENTRIES)
    packages = base.preparation / "packages.json"
    packages.write_text(json.dumps([{"entries": [{"entry_nests": {}}]}]))

    with pytest.raises(
        SetupError, match="is incomplete: a record lacks 'procedure'"
    ):
        read_preparation(base)


def read_environment() -> dict[str, str]:
    """
    Read this process's environment without git's variables.

    The suite may run inside the pre-push hook, where GIT_DIR names another
    repository.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_")
    }


class Repository:
    """A repository with the compiler and the descriptions of benchmarks."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return what it printed."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
            env=read_environment(),
        ).stdout.strip()

    def replace(self, path: str, old: str, new: str) -> None:
        """Replace `old`, which the file at `path` holds, with `new`."""
        file = self.folder / path
        assert old in file.read_text()
        file.write_text(file.read_text().replace(old, new, 1))

    def commit(self, message: str) -> str:
        """Commit every file and return the commit's id."""
        self.run_git("add", "--all")
        self.run_git("commit", "-q", "-m", message)
        return self.run_git("rev-parse", "HEAD")

    def run_check(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run the command in the repository with `arguments`."""
        return subprocess.run(
            [sys.executable, str(self.folder / CHECK_SCRIPT), *arguments],
            cwd=self.folder,
            capture_output=True,
            text=True,
            check=False,
            env=read_environment(),
        )


def init_repository(folder: Path) -> Repository:
    """Set up a Git repository with its own commit identity."""
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(folder)],
        check=True,
        env=read_environment(),
    )

    repository = Repository(folder)
    repository.run_git("config", "user.name", "Test")
    repository.run_git("config", "user.email", "test@example.com")
    repository.run_git("config", "commit.gpgsign", "false")
    return repository


def make_repository(folder: Path) -> Repository:
    """
    Make a repository whose one commit holds the compiler, the benchmarks and
    the command.
    """
    repository = init_repository(folder)
    shutil.copytree(
        ROOT / "compiler",
        folder / "compiler",
        ignore=shutil.ignore_patterns("tests", "_local", "__pycache__"),
    )
    for benchmark in ("cdu", "elmm"):
        shutil.copytree(
            ROOT / "benchmarks" / benchmark, folder / "benchmarks" / benchmark
        )
    (folder / CHECK_SCRIPT).parent.mkdir()
    shutil.copy(ROOT / CHECK_SCRIPT, folder / CHECK_SCRIPT)
    repository.commit("base")
    return repository


@pytest.fixture
def repository(tmp_path: Path, monkeypatch) -> Repository:
    for name in ("CPATH", "GCC_EXEC_PREFIX", "COMPILER_PATH"):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return make_repository(tmp_path / "repository")


@needs_fortran
def test_commit_with_itself_exits_0_and_working_folder_stays(
    repository, tmp_path
):
    commit = repository.run_git("rev-parse", "HEAD")

    # Changes that are not committed do not count: one that would cost a nest
    # its parallel loop, and one to the compiler's comparison.
    repository.replace(
        "benchmarks/cdu/src/cdu.f90",
        "          arr(i,j,k) = val\n",
        "          arr(i,j,k) = val + 0 * arr(i-1,j,k)\n",
    )
    with (repository.folder / "compiler/resident/yields.py").open("a") as file:
        file.write(
            "\n\n_compare = compare\n\n\n"
            "def compare(*arguments, **keywords):\n"
            "    found = _compare(*arguments, **keywords)\n"
            "    return found._replace(worse=[*found.worse, 'uncommitted'])\n"
        )
    (repository.folder / "notes.txt").write_text("not added\n")
    status = repository.run_git("status", "--porcelain")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        "main",
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(report),
    )

    assert result.returncode == SAME, result.stdout + result.stderr
    assert result.stdout.startswith(
        f"Base main: {commit}\nHEAD: {commit}\nReport: {report}\n"
    )
    assert "HEAD yields what base main does, with the same entries." in (
        result.stdout
    )
    assert repository.run_git("status", "--porcelain") == status
    for side in ("base", "head"):
        assert (report / side / "preparation" / "prepared.json").is_file()


@needs_fortran
def test_selected_head_with_moved_nests_exits_2_with_entries_listed(
    repository, tmp_path
):
    repository.replace(
        "benchmarks/cdu/src/cdu.f90", "\n", "\n! One line more.\n"
    )
    base = repository.run_git("rev-parse", "HEAD")
    head = repository.commit("Move the nests one line down")

    # Neither the later commit nor local compiler changes may participate.
    repository.replace(
        "compiler/resident/application.py",
        "def load(",
        "raise RuntimeError()\n\ndef load(",
    )
    repository.commit("Break input validation")
    (repository.folder / "compiler/resident/yields.py").write_text(
        "raise RuntimeError()\n"
    )

    result = repository.run_check(
        "--base",
        base,
        "--head",
        head,
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(tmp_path / "report"),
    )

    assert result.returncode == OTHER_ENTRIES, result.stdout + result.stderr
    assert f"Base {base}: {base}\nHead {head}: {head}\n" in result.stdout
    assert "Entries added (4):\n" in result.stdout
    assert "\n  momentumadvection::set, lines 22-28\n" in result.stdout
    assert "Entries removed (4):\n" in result.stdout
    assert "\n  momentumadvection::set, lines 21-27\n" in result.stdout


@needs_fortran
def test_failed_preparation_exits_3_naming_revision(repository, tmp_path):
    repository.replace(
        "compiler/resident/__main__.py",
        "def main(",
        "raise SystemExit(5)\n\n\ndef main(",
    )
    base = repository.commit("Fail every preparation")
    repository.run_git("revert", "--no-edit", "HEAD")

    report = tmp_path / "report"
    result = repository.run_check(
        "--base",
        base,
        "--description",
        CDU,
        "--variant",
        "default",
        "--report",
        str(report),
    )

    assert result.returncode == CANNOT_COMPARE, result.stdout + result.stderr
    assert result.stderr.startswith(
        f"check_elmm: the preparation of base {base} ({base}) failed with "
        f"exit status 5; its report is in {report / 'base'}"
    )
    assert not (report / "head" / "preparation").exists()


def make_empty_folder(folder: Path) -> Path:
    """Make an empty folder, which is no git checkout."""
    folder.mkdir()
    return folder


def make_other_checkout(folder: Path) -> Path:
    """Make a git checkout that no pinned revision is in."""
    repository = init_repository(folder)
    repository.run_git("commit", "-q", "--allow-empty", "-m", "other")
    return folder


@pytest.mark.parametrize(
    ("make_input", "message"),
    [
        (None, "Missing --input PoisFFT=PATH, the path of a checkout of "),
        (
            make_empty_folder,
            "Input PoisFFT must be a git checkout",
        ),
        (make_other_checkout, "Input PoisFFT must be based on "),
    ],
    ids=["missing", "no checkout", "other checkout"],
)
def test_wrong_input_exits_3_before_preparing(
    repository, tmp_path, make_input, message
):
    inputs = []
    if make_input is not None:
        path = make_input(tmp_path / "input")
        for name in ("elmm", "PoisFFT", "VkFFT", "solver"):
            inputs += ["--input", f"{name}={path}"]

    report = tmp_path / "report"
    result = repository.run_check(
        "--base", "main", "--report", str(report), *inputs
    )

    assert result.returncode == CANNOT_COMPARE, result.stdout + result.stderr
    assert result.stderr.startswith(f"check_elmm: {message}")
    assert not (report / "base" / "preparation").exists()


def test_wrong_command_line_exits_3(repository):
    result = repository.run_check("--variant", "dp")

    assert result.returncode == CANNOT_COMPARE
    assert "--base" in result.stderr


@pytest.mark.parametrize("option", ["--base", "--head"])
def test_unknown_revision_exits_3_before_preparing(repository, option):
    base = "no-such-branch" if option == "--base" else "main"
    head = "no-such-branch" if option == "--head" else "HEAD"
    result = repository.run_check("--base", base, "--head", head)
    assert "Preparing" not in result.stdout

    assert result.returncode == CANNOT_COMPARE
    assert "this repository has no commit `no-such-branch`" in result.stderr


def check_cdu(
    repository,
    report,
    *options,
    base="main",
    description=CDU,
    variant="default",
    status=SAME,
):
    """Run the gate with CDU defaults and check its exit status."""
    result = repository.run_check(
        "--base",
        base,
        "--description",
        description,
        "--variant",
        variant,
        "--jobs",
        "1",
        "--report",
        str(report),
        *options,
    )
    assert result.returncode == status, result.stdout + result.stderr
    return result.stdout


@needs_fortran
def test_next_head_reuses_only_base_in_place(repository, tmp_path, monkeypatch):
    base = repository.run_git("rev-parse", "HEAD")
    source = "benchmarks/cdu/src/cdu.f90"
    repository.replace(source, "\n", "\n! Move the nests.\n")
    repository.commit("Move the nests")
    first = tmp_path / "first"
    check_cdu(repository, first, base=base, status=OTHER_ENTRIES)
    original = (first / "base/preparation").resolve()
    assert (
        Path(json.loads((original / "prepared.json").read_text())["packages"])
        == original / "packages.json"
    )
    shutil.rmtree(first)
    assert Path(
        json.loads((original / "prepared.json").read_text())["program"]
    ).is_file()

    repository.replace(source, "\n", "\n! Move again.\n")
    repository.commit("Move again")
    second = tmp_path / "second"
    out = check_cdu(repository, second, base=base, status=OTHER_ENTRIES)
    assert "Reusing base" in out
    assert "Preparing base" not in out
    assert "Preparing HEAD" in out
    assert (second / "base/preparation").resolve() == original
    assert (second / "base/preparation.log").is_file()
    assert (second / "base/export" / source).is_file()

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty"))
    fresh = check_cdu(
        repository, tmp_path / "fresh", base=base, status=OTHER_ENTRIES
    )
    totals = f"base {base}:"
    assert out[out.index(totals) :] == fresh[fresh.index(totals) :]


def add_cdu_input(repository, source):
    """Point the CDU description at a separate checkout of the module."""
    checkout = Repository(make_other_checkout(source))
    shutil.copytree(repository.folder / "benchmarks/cdu/src", source / "src")
    pin = checkout.commit("Add CDU")

    repository.replace(CDU, '"src/', '"input:src/')
    with (repository.folder / CDU).open("a") as file:
        file.write(f'\n[inputs.input]\nrevision = "{pin}"\ncopy = ["src"]\n')
    return checkout


@needs_fortran
def test_reuse_checks_input_revision_and_local_sources(repository, tmp_path):
    source = tmp_path / "input"
    checkout = add_cdu_input(repository, source)
    pin = checkout.run_git("rev-parse", "HEAD")
    repository.commit("Take CDU from a checkout")
    options = ("--input", f"input={source}")

    check_cdu(repository, tmp_path / "first", *options)
    again = check_cdu(repository, tmp_path / "again", *options)
    assert "Reusing base" in again
    assert "Reusing HEAD" in again

    checkout.run_git("commit", "--allow-empty", "-m", "Descendant")
    changed = check_cdu(repository, tmp_path / "descendant", *options)
    assert "Preparing base" in changed

    checkout.replace("src/cdu.f90", "\n", "\n! Local edit.\n")
    edited = check_cdu(repository, tmp_path / "edited", *options)
    assert "Preparing base" in edited
    snapshot = tmp_path / "edited/base/preparation/application/input/src"
    assert "! Local edit." in (snapshot / "cdu.f90").read_text()

    checkout.run_git("checkout", "-f", f"{pin}~1")
    invalid = repository.run_check(
        "--base", "main", "--description", CDU, "--variant", "default", *options
    )
    assert invalid.returncode == CANNOT_COMPARE
    assert "must be based on" in invalid.stderr
    assert "Reusing" not in invalid.stdout


@needs_fortran
def test_changed_preprocessor_at_same_path_prevents_reuse(repository, tmp_path):
    wrapper = tmp_path / "fortran"
    wrapper.write_text('#!/bin/sh\nexec gfortran "$@"\n')
    wrapper.chmod(0o755)
    options = ("--fortran", str(wrapper))
    check_cdu(repository, tmp_path / "first", *options)

    wrapper.write_text("#!/bin/sh\nexit 1\n")
    out = check_cdu(
        repository, tmp_path / "again", *options, status=CANNOT_COMPARE
    )
    assert "Preparing base" in out
    assert "Reusing" not in out


@needs_fortran
def test_incomplete_cached_output_is_prepared_again(repository, tmp_path):
    first = tmp_path / "first"
    check_cdu(repository, first)
    original = (first / "base/preparation").resolve()

    # Leave all four comparison records readable.
    source = next((original / "resident/configured").glob("*_cdu.f90"))
    source.unlink()

    second = tmp_path / "second"
    out = check_cdu(repository, second)
    assert "Preparing base" in out
    assert (second / "base/preparation").resolve() != original
    assert list(
        (second / "base/preparation/resident/configured").glob("*_cdu.f90")
    )


@needs_fortran
def test_description_and_variant_each_select_new_preparation(
    repository, tmp_path
):
    with (repository.folder / CDU).open("a") as file:
        file.write("\n[variants.other]\ndefines = []\n")
    other = "benchmarks/cdu/other.toml"
    shutil.copyfile(repository.folder / CDU, repository.folder / other)
    repository.commit("Offer two descriptions and variants")

    check_cdu(repository, tmp_path / "first")
    changed = check_cdu(repository, tmp_path / "description", description=other)
    assert "Preparing base" in changed
    variant = check_cdu(repository, tmp_path / "variant", variant="other")
    assert "Preparing base" in variant


@needs_fortran
def test_interrupted_preparation_with_records_is_never_reused(
    repository, tmp_path
):
    repository.replace(
        "compiler/resident/__main__.py",
        "    main()\n",
        "    main()\n    raise KeyboardInterrupt\n",
    )
    repository.commit("Interrupt after writing all the records")
    for name in ("first", "retry"):
        report = tmp_path / name
        out = check_cdu(repository, report, status=CANNOT_COMPARE)
        assert "Preparing base" in out
        assert (report / "base/preparation/prepared.json").exists()
        assert (
            "KeyboardInterrupt" in (report / "base/preparation.log").read_text()
        )


@needs_fortran
def test_unavailable_cache_keeps_output_in_report(repository, tmp_path):
    (tmp_path / "cache").write_text("Not a directory")
    report = tmp_path / "report"
    out = check_cdu(repository, report)
    assert "Reusing" not in out
    assert (report / "base/preparation/prepared.json").is_file()


@needs_fortran
def test_changed_external_header_prevents_reuse(
    repository, tmp_path, monkeypatch
):
    header = tmp_path / "options.h"
    header.touch()
    monkeypatch.setenv("CPATH", str(tmp_path))
    repository.replace(
        "benchmarks/cdu/src/cdu.f90", "\n", "\n#include <options.h>\n"
    )
    repository.commit("Include an external header")
    check_cdu(repository, tmp_path / "first")
    header.write_text("#error invalid options\n")
    check_cdu(repository, tmp_path / "second", status=CANNOT_COMPARE)


@needs_fortran
def test_cached_base_still_requires_clean_input(repository, tmp_path):
    source = tmp_path / "input"
    checkout = add_cdu_input(repository, source)
    with (repository.folder / CDU).open("a") as file:
        file.write("clean = true\n")
    base = repository.commit("Require a clean checkout")
    repository.replace(CDU, "clean = true", "clean = false")
    repository.commit("Allow local edits")
    options = ("--input", f"input={source}")
    check_cdu(repository, tmp_path / "first", *options, base=base)

    # Same commit and working files, but the index is dirty.
    checkout.replace("src/cdu.f90", "\n", "\n! Staged edit\n")
    checkout.run_git("add", "src/cdu.f90")
    checkout.run_git("restore", "--source=HEAD", "src/cdu.f90")
    check_cdu(
        repository,
        tmp_path / "second",
        *options,
        base=base,
        status=CANNOT_COMPARE,
    )


@needs_fortran
def test_head_without_comparison_helpers_exits_3(repository, tmp_path):
    with (repository.folder / "compiler/resident/yields.py").open("a") as file:
        file.write("\ndel collect_gather_statements\n")
    head = repository.commit("Omit a comparison helper")
    repository.run_git("revert", "--no-edit", "HEAD")
    result = repository.run_check(
        "--base",
        "main",
        "--head",
        head,
        "--description",
        CDU,
        "--variant",
        "default",
        "--jobs",
        "1",
        "--report",
        str(tmp_path / "report"),
    )
    assert result.returncode == CANNOT_COMPARE
    assert head in result.stderr
    assert "collect_gather_statements" in result.stderr
