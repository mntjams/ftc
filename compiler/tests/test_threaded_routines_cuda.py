"""
OpenMP threads that call a selected routine, at run time: they get the values
of the native program while other routines keep the arrays on the device.
"""

import re
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    ProgramGroup,
    Run,
    build_programs,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_threaded_routines import (
    ARRAY_COLUMNS,
    ARRAY_SWEEPS,
    COLUMNS,
    CONSTRUCTS,
    MAIN,
    PLAIN,
    PRINTING,
    REFUSAL,
    SHARED,
    SUMMING,
    TEAM_MAIN,
    TEAM_SELECTION,
    TEAM_SOURCES,
    TEAMS,
    WORK,
    write_opaque_sweep,
    write_sweep,
    write_threading_main,
)

pytestmark = pytest.mark.cuda

THREADS = 8

# Main programs sweep 400 columns three times.
SWEEPS = 3 * 400


class ThreadCase(NamedTuple):
    """An application of the group, with modules of its own."""

    modules: str

    # Without the suffix that tells its modules from those of other cases.
    routines: tuple[str, ...] = ("columns::column",)

    launches: int = 0

    main: str = MAIN.read_text()

    # More modules, in a source of their own.
    beside: str = ""


BOTH = ("columns::column", "sweeps::sweep")

CASES = {
    **{
        name.replace(" ", "_"): ThreadCase(COLUMNS + write_sweep(construct))
        for name, construct in CONSTRUCTS.items()
        if name != "serial"
    },
    # The threads of the main program itself call `column`.
    **{
        f"main_{name.replace(' ', '_')}": ThreadCase(
            COLUMNS, main=write_threading_main(name)
        )
        for name in ("parallel do", "task", "sections")
    },
    "plain": ThreadCase(PLAIN + write_sweep(CONSTRUCTS["parallel do"])),
    "shared": ThreadCase(SHARED + write_sweep(TEAMS)),
    "serial": ThreadCase(
        COLUMNS + write_sweep(CONSTRUCTS["serial"]), launches=SWEEPS
    ),
    "both": ThreadCase(
        COLUMNS + write_sweep(CONSTRUCTS["parallel do"]), BOTH, SWEEPS
    ),
    "both_shared": ThreadCase(SHARED + write_sweep(TEAMS), BOTH, SWEEPS),
    "both_apart": ThreadCase(
        ARRAY_COLUMNS,
        BOTH,
        SWEEPS,
        MAIN.read_text()
        .replace("q(:,:), expected", "expected")
        .replace("sweep(q, m, n)", "sweep(m)"),
        beside=ARRAY_SWEEPS,
    ),
    # The loop of `driver` launches once for each column.
    "followed": ThreadCase(
        PLAIN + WORK.read_text(),
        ("work::driver",),
        400,
        (RESIDENT / "threads/working.f90").read_text(),
    ),
    "beside_entry": ThreadCase(
        COLUMNS + WORK.read_text(),
        ("work::driver", "columns::column"),
        400,
        (RESIDENT / "threads/working.f90").read_text(),
    ),
}

# Threads call `column` through a pointer.
# That ends an epoch, so nothing launches there; `serial` has such threads in a
# routine that it never calls.
OPAQUE_CASES = {
    "threads": ThreadCase(COLUMNS + write_opaque_sweep("pointer")),
    # `column` has no Entry, but lost the directive by which threads share it.
    "lost": ThreadCase(
        PRINTING
        + write_sweep(
            "at => column\n" + TEAMS.replace("column", "at"),
            declared="procedure(column), pointer :: at",
        )
    ),
    # They would share the sum that `column` keeps.
    "sums": ThreadCase(
        SUMMING
        + write_sweep(
            "at => column\n" + TEAMS.replace("column", "at"),
            declared="procedure(column), pointer :: at",
        )
    ),
    "serial": ThreadCase(
        COLUMNS
        + write_sweep(CONSTRUCTS["serial"])
        + write_opaque_sweep("pointer").replace("sweep", "other"),
        launches=SWEEPS,
    ),
}


def name_modules(text: str, case: str) -> str:
    """Give the modules of a case names of its own."""
    return re.sub(r"\b(columns|sweeps|work)\b", rf"\1_{case}", text)


def write_program(case: ThreadCase, name: str, *, epoch: bool) -> str:
    """Write the main program of a case, named after it."""
    text = re.sub(r"(?m)^program \w+$", f"program {name}", case.main, count=1)
    return text if epoch else text.replace("!$fort", "!")


def write_group(cases: dict[str, ThreadCase]) -> ProgramGroup:
    """Put cases into one build: each runs in an epoch and without one."""
    return ProgramGroup(
        "".join(
            name_modules(case.modules, name) for name, case in cases.items()
        ),
        tuple(
            name_modules(routine, name)
            for name, case in cases.items()
            for routine in case.routines
        ),
        {
            program: name_modules(
                write_program(case, program, epoch=epoch), name
            )
            for name, case in cases.items()
            for program, epoch in (
                (f"epoch_{name}", True),
                (f"outside_{name}", False),
            )
        },
        beside={
            f"{name}.f90": name_modules(case.beside, name)
            for name, case in cases.items()
            if case.beside
        },
    )


PROGRAMS = write_group(CASES)
OPAQUE_PROGRAMS = write_group(OPAQUE_CASES)


def run_threads(
    binary: Path, *arguments: str, threads: int = THREADS, **variables
) -> Run:
    """Run a program whose waiting threads leave the CPU to others."""
    return run_program(
        binary,
        *arguments,
        threads=threads,
        OMP_WAIT_POLICY="passive",
        **variables,
    )


def check_runs(
    binaries, name: str, launches: int, *arguments: str, runs: int = 1
) -> str:
    """Compare a program with its native twin, and return their output."""
    native = run_threads(binaries[name + "-native"], *arguments)
    for _ in range(runs):
        device = run_threads(binaries[name], *arguments, FORT_RUNTIME_TRACE="1")
        assert device.output == native.output
        assert count_launches(device.trace) == launches
    return native.output


@pytest.mark.parametrize("name", CASES)
def test_threads_compute_values_of_native_program(resident_builder, name):
    launches = CASES[name].launches

    # Threads that share an array do not show it in every run.
    runs = 1 if launches else 3
    for program, expected in (
        (f"epoch_{name}", launches),
        (f"outside_{name}", 0),
    ):
        _, binaries = PROGRAMS.build(resident_builder, "threads", program)
        assert check_runs(binaries, program, expected, runs=runs) == "0\n"


@pytest.mark.parametrize("name", ["threads", "lost", "sums"])
@pytest.mark.parametrize("place", ["epoch", "outside"])
def test_check_stops_call_of_several_threads(resident_builder, place, name):
    program = f"{place}_{name}"
    _, binaries = OPAQUE_PROGRAMS.build(resident_builder, "checks", program)

    # A team of one thread makes one call at a time.
    assert run_threads(binaries[program], threads=1).output == "0\n"

    with pytest.raises(AssertionError) as stopped:
        run_threads(binaries[program])
    message = f"columns_{name}::column is selected for the device, but"
    assert str(stopped.value).count(message) == 1


@pytest.mark.parametrize("place", ["epoch", "outside"])
def test_check_leaves_call_of_one_thread(resident_builder, place):
    program = f"{place}_serial"
    _, binaries = OPAQUE_PROGRAMS.build(resident_builder, "checks", program)
    launches = OPAQUE_CASES["serial"].launches if place == "epoch" else 0
    assert check_runs(binaries, program, launches) == "0\n"


def test_threads_leave_domain_alone(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        TEAM_SOURCES,
        {"main": TEAM_MAIN},
        TEAM_SELECTION,
    )

    # Three Entries run in each of three rounds.
    check_runs(binaries, "main", 9, runs=3)


ADDRESSES = RESIDENT / "addresses"

# Two threads of OpenMP save objects of their own.
SAVING = """
    call fill(first%u, a, n)
    call fill(second%u, a, n)
    !$omp parallel sections
    !$omp section
    call save(c_loc(first))
    !$omp section
    call save(c_loc(second))
    !$omp end parallel sections
"""


def test_threads_of_openmp_and_c_save_objects(tmp_path, resident_builder):
    main = (
        (ADDRESSES / "main.f90")
        .read_text()
        .replace(
            "integer :: i\n",
            "integer :: i\n  type(frame), target :: first, second\n",
        )
        .replace("allocate(", "allocate(first%u(n), second%u(n), ")
        .replace("action)\n  end do", f"action)\n{SAVING}  end do")
    )
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (ADDRESSES / "m.f90",),
        {"main": main},
        ("m::step", "m::fill", "m::save"),
    )
    assert prepared["selection"]["entries"] == 4
    assert {
        item["routine"]
        for item in prepared["selection"]["rejected"]
        if REFUSAL in item["reason"]
    } == {"m::save"}

    # C starts a thread in each of three rounds, which run six Entries.
    check_runs(binaries, "main", 18, "thread", runs=3)
