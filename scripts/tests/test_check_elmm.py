"""
`scripts/check_elmm.py` on small temporary repositories that hold the compiler
and a tiny application.
"""

import fcntl
import shutil
import subprocess
import sys
import time
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import find_fortran_compiler
from scripts.check_elmm import (
    CANNOT_COMPARE,
    OTHER_ENTRIES,
    SAME,
    WORSE,
    Options,
    identify_preparation,
    mask_hashes,
)
from scripts.tests.git_support import ROOT, read_environment
from scripts.tests.git_support import Repository as GitRepository

# Relative to a repository.
CHECK_SCRIPT = Path("scripts/check_elmm.py")
TINY = "tiny/tiny.toml"
TINY_SOURCE = "tiny/src/tiny.f90"

# The **Nest** of the tiny application ends here.
NEST_END = "    !$omp end parallel do\n"
MODULE_END = "end module Tiny\n"

# Seconds to wait for another process.
TIMEOUT = 60

# The tests that prepare run the compiler's preprocessing.
needs_fortran = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


class Repository(GitRepository):
    def replace(self, path: str, old: str, new: str) -> None:
        """Replace the first `old` in the file at `path` with `new`."""
        file = self.folder / path
        assert old in file.read_text()
        file.write_text(file.read_text().replace(old, new, 1))

    def write_command(self, *options: str) -> list[str]:
        """Write the command that compares the tiny application."""
        return [
            sys.executable,
            str(self.folder / CHECK_SCRIPT),
            *("--description", TINY, "--variant", "default"),
            *options,
        ]

    def check(self, *options: str, status: int = SAME) -> str:
        """Run the comparison, check its exit status and return its output."""
        result = self.run_script(*self.write_command(*options))
        output = result.stdout + result.stderr
        assert result.returncode == status, output
        return output


@pytest.fixture
def repository(tmp_path: Path, monkeypatch) -> Repository:
    """Make a repository whose `origin/main` holds the tiny application."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    repository = Repository(tmp_path / "repository")
    repository.init()
    shutil.copytree(
        ROOT / "compiler",
        repository.folder / "compiler",
        ignore=shutil.ignore_patterns("tests", "_local", "__pycache__"),
    )
    shutil.copytree(
        ROOT / "scripts/tests/tiny", repository.folder / Path(TINY).parent
    )
    repository.write("compiler/tests/test_any.py", "")
    for path in (CHECK_SCRIPT, Path("scripts/git_tools.py")):
        repository.write(str(path), (ROOT / path).read_text())
    repository.commit_all("base")
    repository.run_git("update-ref", "refs/remotes/origin/main", "HEAD")
    return repository


def list_kept(tmp_path: Path) -> list[Path]:
    """List the folders of complete preparations."""
    return [
        marker.parent
        for marker in (tmp_path / "cache/ftc/check-elmm").glob("*/complete")
    ]


@needs_fortran
def test_kept_base_leaves_only_head_to_prepare(repository, tmp_path):
    repository.replace(TINY_SOURCE, "\n", "\n! One line more.\n")
    repository.commit_all("Move the nest")
    out = repository.check()
    assert "Preparing head" in out
    assert "Preparing base" in out
    assert "Entries moved (1):\n  tiny::scale, lines 13-15 -> 14-16\n" in out
    assert "with the same entries" in out

    # The comparison sees no file that its key leaves out.
    for folder in list_kept(tmp_path):
        exported = {path.name for path in (folder / "export").iterdir()}
        assert exported == {"compiler", "tiny"}
        assert not (folder / "export/compiler/tests").exists()

    repository.replace(TINY_SOURCE, "\n", "\n! Another line.\n")
    repository.commit_all("Move the nest again")

    # An edit that is not committed does not count.
    repository.replace("compiler/resident/yields.py", '"""', "broken")
    out = repository.check()
    assert "Preparing head" in out
    assert "Reusing base" in out
    assert "lines 13-15 -> 15-17" in out
    assert "Preparing" not in repository.check()


@needs_fortran
@pytest.mark.parametrize(
    ("old", "new", "loss"),
    [
        (
            NEST_END,
            f"{NEST_END}    call other(a)\n",
            "scale: 1 host statements bring every value back, 0 before",
        ),
        (
            MODULE_END,
            dedent("""\
                subroutine odd(b, n)
                  integer, intent(in) :: n
                  real, intent(inout) :: b(:)
                  call scale(b(::2), n)
                end subroutine odd
                """)
            + MODULE_END,
            "odd: 1 host statements end the stay on the device, 0 before",
        ),
        (
            NEST_END,
            NEST_END
            + dedent("""\
                print *, n
                do i = 1, n
                  a(i) = a(i) + 1
                  print *, i
                end do
                """),
            "scale: 1 loop nests stay on the host, 0 before",
        ),
        (
            NEST_END,
            f"{NEST_END}    a(1) = 0\n",
            "scale: 1 host statements take arrays from the device, 0 before",
        ),
    ],
    ids=["publish", "epoch exit", "host nest", "array access"],
)
def test_added_cost_fails_comparison(repository, old, new, loss):
    repository.replace(TINY_SOURCE, old, new)
    repository.commit_all("Add a cost")

    out = repository.check(status=WORSE)
    assert f"Worse than base:\n  {loss}" in out
    assert "The head yields less than the base." in out


@needs_fortran
def test_added_sequential_loop_fails_comparison(repository):
    loop = dedent("""\
        do i = 1, n
          a(i) = a(i) + 1
        end do
        """)
    nested = dedent("""\
        do i = 1, n
          do j = 1, 3
            a(i) = a(i) + a(i) / j
          end do
        end do
        """)
    repository.replace(TINY_SOURCE, "integer :: i\n", "integer :: i, j\n")
    repository.replace(TINY_SOURCE, NEST_END, NEST_END + loop)
    base = repository.commit_all("Add a nest")
    repository.replace(TINY_SOURCE, loop, nested)
    repository.commit_all("Add a loop to the nest")

    out = repository.check("--base", base, status=WORSE)
    loss = "scale: entries run 1 loops one iteration after another, 0 before"
    assert f"Worse than base:\n  {loss}" in out


@needs_fortran
def test_changed_and_added_files_are_listed_with_their_entry(repository):
    # Every Entry of the head computes with another constant.
    repository.replace(
        "compiler/emission/driver.py",
        "shared.cuda,",
        'shared.cuda.replace("(2 *", "(2.000000000001 *"),',
    )
    base = repository.commit_all("Edit the emitter")
    out = repository.check()
    assert "8 equal, 1 only in the base, 1 only in the head" in out
    for side in ("base", "head"):
        (line,) = (
            line for line in out.splitlines() if line.startswith(f"  {side}: ")
        )
        assert line.endswith("/shared_entry.cu (tiny::scale, lines 13-15)")

    repository.replace(
        TINY_SOURCE,
        NEST_END,
        NEST_END
        + dedent("""\
            print *, n
            do i = 1, n
              a(i) = a(i) + 1
            end do
            """),
    )
    repository.commit_all("Add a nest")
    out = repository.check("--base", base, status=OTHER_ENTRIES)
    assert "Entries added (1):\n  tiny::scale, lines" in out
    assert "with other entries" in out


def write_input(folder: Path) -> Repository:
    """Make a checkout that an input of a description can name."""
    checkout = Repository(folder)
    checkout.init()
    checkout.write(".gitignore", "*.o\n")
    checkout.write("src/flow.f90", "end\n")
    checkout.commit_all("Add a source")
    return checkout


def test_changed_input_of_preparation_changes_its_key(repository, tmp_path):
    checkout = write_input(tmp_path / "input")
    wrapper = tmp_path / "fortran"
    wrapper.write_text("#!/bin/sh\necho 15.1\n")
    wrapper.chmod(0o755)
    options = Options(
        repository.folder,
        Path(TINY),
        "default",
        {"input": checkout.folder},
        str(wrapper),
        jobs=2,
    )

    def identify(options: Options = options) -> str:
        """Identify the preparation of what is committed now."""
        commit = repository.run_git("rev-parse", "HEAD")
        return identify_preparation(commit, options)

    kept = {identify()}

    # A preparation reads none of these.
    for path in ("README.md", "scripts/any.py", "compiler/tests/test_any.py"):
        repository.commit_file(path, "# Changed\n")
        assert {identify()} == kept, path

    for path in (
        "compiler/resident/yields.py",
        "compiler/runtime/scoped_runtime.h",
        TINY,
        TINY_SOURCE,
        "tiny/any.inc",
    ):
        repository.commit_file(path, "# Changed\n")
        assert identify() not in kept, path
        kept.add(identify())

    checkout.commit_file("src/flow.f90", "stop\nend\n")
    assert identify() not in kept
    kept.add(identify())

    wrapper.write_text("#!/bin/sh\necho 15.2\n")
    assert identify() not in kept
    kept.add(identify())

    assert identify(options._replace(variant="sp")) not in kept


@pytest.mark.parametrize(
    "path", ["src/flow.f90", "src/new.f90", "src/ignored.o"]
)
def test_input_with_local_changes_is_refused(repository, tmp_path, path):
    checkout = write_input(tmp_path / "input")

    # A user can hide untracked files from `git status`.
    checkout.run_git("config", "status.showUntrackedFiles", "no")
    checkout.write(path, "stop\nend\n")

    out = repository.check(
        "--input", f"input={checkout.folder}", status=CANNOT_COMPARE
    )
    assert "input input has files that are not committed" in out
    assert "Preparing" not in out


def test_input_with_symbolic_link_is_refused(repository, tmp_path):
    checkout = write_input(tmp_path / "input")
    (tmp_path / "body.inc").write_text("stop\n")
    (checkout.folder / "src/body.inc").symlink_to(tmp_path / "body.inc")
    checkout.commit_all("Link to a file outside")

    out = repository.check(
        "--input", f"input={checkout.folder}", status=CANNOT_COMPARE
    )
    assert "input input holds a symbolic link, src/body.inc" in out
    assert "Preparing" not in out


@needs_fortran
def test_preparation_runs_without_outside_search_paths(
    repository, tmp_path, monkeypatch
):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/extra.h").write_text("integer :: extra\n")
    monkeypatch.setenv("CPATH", str(tmp_path / "outside"))
    repository.replace(
        TINY_SOURCE, "implicit none\n", "implicit none\n#include <extra.h>\n"
    )
    repository.commit_all("Include a file from outside")

    out = repository.check(status=CANNOT_COMPARE)
    assert "extra.h" in out


@needs_fortran
def test_damaged_record_cannot_be_compared(repository, tmp_path):
    repository.check()
    for folder in list_kept(tmp_path):
        (folder / "preparation/packages.json").write_text("{")

    out = repository.check(status=CANNOT_COMPARE)
    assert "cannot compare" in out
    assert "Traceback" not in out


@needs_fortran
def test_input_that_changes_meanwhile_leaves_nothing_to_reuse(
    repository, tmp_path
):
    checkout = write_input(tmp_path / "input")
    wrapper = tmp_path / "fortran"
    wrapper.write_text(
        dedent(f"""\
            #!/bin/sh
            [ "$1" = --version ] || touch "{checkout.folder}/src/new.f90"
            exec gfortran "$@"
            """)
    )
    wrapper.chmod(0o755)
    pin = checkout.run_git("rev-parse", "HEAD")
    with (repository.folder / TINY).open("a") as file:
        file.write(f'\n[inputs.input]\nrevision = "{pin}"\n')
    repository.commit_all("Name an input")

    options = ("--fortran", str(wrapper), "--input", f"input={checkout.folder}")
    out = repository.check(*options, status=CANNOT_COMPARE)
    assert "Preparing head" in out
    assert "input input has files that are not committed" in out
    assert not list_kept(tmp_path)


def wait_for(found, process: subprocess.Popen) -> None:
    """Wait until `found()` is true while `process` runs."""
    deadline = time.monotonic() + TIMEOUT
    while not found():
        assert time.monotonic() < deadline
        assert process.poll() is None
        time.sleep(0.05)


@needs_fortran
def test_interrupted_preparation_is_prepared_again(repository, tmp_path):
    # The first comparison stops in preprocessing until the gate opens.
    gate = tmp_path / "gate"
    started = tmp_path / "started"
    wrapper = tmp_path / "fortran"
    wrapper.write_text(
        dedent(f"""\
            #!/bin/sh
            [ "$1" = --version ] && exec gfortran --version
            touch "{started}"
            exec flock -s "{gate}" gfortran "$@"
            """)
    )
    wrapper.chmod(0o755)
    command = repository.write_command("--fortran", str(wrapper))
    environment = read_environment()
    output = tmp_path / "second.txt"
    with gate.open("w") as hold, output.open("w") as log:
        fcntl.flock(hold, fcntl.LOCK_EX)
        first = subprocess.Popen(
            command, cwd=repository.folder, env=environment
        )
        wait_for(started.exists, first)

        # The compiler outlives the comparison and keeps the lock.
        first.kill()
        first.wait(TIMEOUT)
        second = subprocess.Popen(
            command,
            cwd=repository.folder,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        wait_for(lambda: "Waiting for" in output.read_text(), second)
        assert "Preparing" not in output.read_text()

    assert second.wait(TIMEOUT) == SAME, output.read_text()
    assert "Preparing head" in output.read_text()

    # Without a change since the base, one preparation serves both sides.
    assert "Reusing base" in output.read_text()
    assert len(list_kept(tmp_path)) == 1


@needs_fortran
def test_failed_preparation_shows_its_log_and_is_not_kept(repository, tmp_path):
    repository.replace(TINY, "minimum_nests = 1", "minimum_nests = 2")
    repository.commit_all("Require two nests")

    for _ in range(2):
        out = repository.check(status=CANNOT_COMPARE)
        assert "Preparing head" in out
        assert "failed with exit status 1" in out
        assert "at least 2 are required" in out
    assert not list_kept(tmp_path)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--unknown"], "unrecognized arguments"),
        (["--base", "no-such-branch"], "no commit `no-such-branch`"),
        (["--input", "elmm"], "an input is NAME=PATH: elmm"),
        (["--fortran", "no-such-compiler"], "there is no no-such-compiler"),
        (["--input", "elmm=/no/such/folder"], "input elmm is no Git checkout"),
    ],
)
def test_wrong_command_line_exits_3(repository, options, message):
    out = repository.check(*options, status=CANNOT_COMPARE)
    assert message in out
    assert "Preparing" not in out


ONE, TWO = "0f3a91c2b7d4", "77aa91c2b7d4"


@pytest.mark.parametrize(
    "text",
    [
        "use fort_shared_{}, only: fort_device_run => run",
        "extern int cpp_fort_shared_{}(fort_scope_t c)",
        "module fort_inline_{}",
        "use flow, only: fort_{}0011 => long_name",
        "preparation/resident/entries/{}0011/runtime.hpp",
        "resident/configured/{}_flow.f90",
        "// Compiler numerical build contract: separate-v1 {0}{0}{0}{0}{0}0011",
        'TracePosition fort_entry_trace(c, "{0}{0}{0}{0}{0}0011", "");',
    ],
)
def test_hash_in_generated_text_does_not_count(text):
    masked = mask_hashes(text.format(ONE))
    assert "*" in masked
    assert mask_hashes(text.format(TWO)) == masked


def test_graph_id_does_not_count_beside_other_arguments():
    launch = "fort_scope_graph_enqueue_members_v1(c, {}ULL, &kernel, {})"
    masked = mask_hashes(launch.format(5338653481534593679, 3))
    assert mask_hashes(launch.format(12, 3)) == masked
    assert mask_hashes(launch.format(12, 4)) != masked


@pytest.mark.parametrize(
    "constant",
    [
        "0x1.0f3a91c2b7d4p+1",
        "0x0f3a91c2b7d40011ULL",
        "1234567890123456",
        "fort_scale",
    ],
)
def test_constant_counts(constant):
    assert mask_hashes(constant) == constant
