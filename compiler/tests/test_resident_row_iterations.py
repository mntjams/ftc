"""
A condition is useful only where it leaves every **Mapped loop** at least two
iterations in one row, where the counters of the loops around it stay fixed.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    fit_lines,
    prepare_sources,
    read_compiler_reports,
)
from compiler.tests.resident_index_support import read_entries
from compiler.tests.source_paths import RESIDENT

MAIN = RESIDENT / "row_iterations/main.f90"

PROMISE = "!$omp parallel do private(i,j,k)"

# Bounds that visit every other point of a row, as a red-black sweep does.
# Where n is 2, each row has one such point.
COLOUR = "1+mod(j+k,2), n, 2"


class Nest(NamedTuple):
    """The body of a loop over `i` inside `j` and `k`, and how it runs."""

    body: str

    # The counters of the **Mapped loops**.
    mapped: str

    # Whether its **Entry** tests a condition before it launches.
    has_condition: bool = False

    # The bounds of the loop over `i`.
    bounds: str = COLOUR

    directive: str = ""


def write_mean(read):
    """Write a point that takes the mean of the one before it and `read`."""
    return f"x(i,j,k) = 0.5d0*(x(i-1,j,k) + {read})"


NESTS = {
    "other_colour": Nest(write_mean("x(i+1,j,k)"), "[i,j,k]"),
    "same_colour": Nest(write_mean("x(i+2,j,k)"), "[j,k]"),
    "wrap": Nest(write_mean("x(merge(n,i-1,i==1),j,k)"), "[j,k]"),
    "promise": Nest(
        write_mean("x(i,j,merge(n,k-1,k==1))"), "[i,j,k]", directive=PROMISE
    ),
    # One thread runs the iterations in order: its directive promises nothing.
    # From k = 3 on, each point reads the new value from two planes before it.
    "one_thread": Nest(
        write_mean("x(i,j,merge(n,k-2,k<=2))"),
        "[i,j]",
        directive=PROMISE + " num_threads(1)",
    ),
    # At n = 2 a row still has several points where m is larger.
    "wide_promise": Nest(
        write_mean("x(i,j,merge(n,k-1,k==1))"),
        "[i,j,k]",
        bounds="1+mod(j+k,2), m, 2",
        directive=PROMISE,
    ),
    "shift": Nest(
        "x(i,j,k) = x(i+m,j,k)", "[i,j,k]", has_condition=True, bounds="1, n"
    ),
    # A promise does not cover a conflict between known subscripts.
    "promised_shift": Nest(
        "x(i,j,k) = x(i+m,j,k)",
        "[i,j,k]",
        has_condition=True,
        bounds="1, n",
        directive=PROMISE,
    ),
    "halo": Nest(
        "x(i-2,j,k) = x(n+i-2,j,k)",
        "[i,j,k]",
        has_condition=True,
        bounds="1, 2",
    ),
    # Other ways to read point n where i is 1.
    "remainder": Nest(write_mean("x(mod(i-2+n,n)+1,j,k)"), "[j,k]"),
    "positive_remainder": Nest(write_mean("x(modulo(i-2,n)+1,j,k)"), "[j,k]"),
    "index_array": Nest(write_mean("x(im(i),j,k)"), "[j,k]"),
    "scalar": Nest(
        dedent(f"""\
            w = i - 1
            if (i == 1) w = n
            {write_mean("x(w,j,k)")}"""),
        "[j,k]",
    ),
    "branch": Nest(
        dedent(f"""\
            if (i > 1 .or. bt(1) > 9) then
              {write_mean("x(i+1,j,k)")}
            else
              x(i,j,k) = 0.5d0*(x(n,j,k) + x(i+1,j,k))
            end if"""),
        "[j,k]",
    ),
}


def write_module(nests):
    """Write a module with a routine for each nest."""
    routines = "\n".join(
        dedent(f"""\
            subroutine {name}(x, n, m, im, bt)
              integer, intent(in) :: n, m, im(:), bt(:)
              real(8), intent(inout), contiguous :: x(-8:,0:,0:)
              integer :: i, j, k, w
              {nest.directive}
              do k = 1, n
                do j = 1, n
                  do i = {nest.bounds}
                    {fit_lines(nest.body, 20)}
                  end do
                end do
              end do
            end subroutine
            """)
        for name, nest in nests.items()
    )
    return f"module nests\nimplicit none\ncontains\n{routines}end module\n"


def check_plans(directory, project, nests):
    """
    Check the **Mapped loops** of each nest's one **Entry**, and whether it
    tests a condition.
    """
    routines = [
        entry["entry_nests"]["routine"].removeprefix("nests::")
        for entry in read_entries(directory)
    ]
    assert sorted(routines) == sorted(nests)
    for routine, report in zip(
        routines, read_compiler_reports(project), strict=True
    ):
        nest = nests[routine]
        assert f"fastest-first {nest.mapped}," in report["execution_plan"]
        conditions = report["scoped"]["conditions"]
        assert bool(conditions) == nest.has_condition, (routine, conditions)


@pytest.mark.parametrize(("name", "nest"), NESTS.items(), ids=NESTS)
def test_condition_counts_iterations_within_one_row(tmp_path, name, nest):
    nests = {name: nest}
    project, _ = prepare_sources(
        tmp_path, {"nests.f90": write_module(nests)}, ("nests::*",)
    )
    check_plans(tmp_path, project, nests)


@pytest.mark.cuda
def test_nests_match_native_at_several_sizes(tmp_path, resident_builder):
    project, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"nests.f90": write_module(NESTS)},
        {"main": MAIN},
        ("nests::*",),
    )
    check_plans(tmp_path, project, NESTS)

    def check(name, *sizes, launches, m=0):
        check_queue_modes(
            binaries, "main", tmp_path, name, m, *sizes, launches=launches
        )

    for name, nest in NESTS.items():
        if not nest.has_condition and not nest.directive:
            check(name, 8, 1, 2, 3, launches=4)

    # The loop over k stays on the host and launches once for each k.
    check("one_thread", 8, 1, 2, 3, launches=8 + 1 + 2 + 3)

    # At odd n, points of one colour read each other across the wrap in k, which
    # breaks the promise.
    check("promise", 8, 2, launches=2)
    check("wide_promise", 8, 2, launches=2, m=8)

    # Rows that the shift moves onto themselves or past their ends launch.
    # A shift by 3 moves only the row of 8 points partly onto itself.
    check("shift", 8, 3, 2, launches=3, m=0)
    check("shift", 8, 3, 2, launches=2, m=3)
    check("shift", 8, 3, 2, launches=2, m=-3)
    check("promised_shift", 8, 3, 2, launches=2, m=3)

    # Where n is 1, the first iteration reads the ghost point that the second
    # one writes.
    check("halo", 8, 2, 1, launches=2)
