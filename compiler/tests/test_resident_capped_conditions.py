"""
A condition that caps a **Mapped loop** at a constant number of iterations in
each row is not useful, unless the loop's own bounds already do.
"""

from collections.abc import Mapping
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    fit_lines,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_row_iterations import (
    COLOUR,
    PROMISE,
    check_plans,
)

MAIN = RESIDENT / "capped_conditions/main.f90"

# The launches at each size n of a nest that launches once, and of one whose
# loop over `k` stays on the host.
ONCE = {8: 1, 4: 1, 3: 1, 2: 1}
FOR_EACH_K = {8: 8, 4: 4, 3: 3, 2: 2}


class Nest(NamedTuple):
    """The body of a loop over `i` inside `j` and `k`, and how it runs."""

    body: str

    # The counters of the **Mapped loops**.
    mapped: str

    # Whether its **Entry** tests a condition before it launches.
    has_condition: bool = False

    # The bounds of the loop over `i`.
    bounds: str = "1, n"

    directive: str = ""

    # The value of `m` and the launches at each size `n`.
    m: int = 8
    launches: Mapping[int, int] = ONCE


NESTS = {
    "same_colour": Nest(
        "x(i,j,k) = 0.5d0*(x(i-1,j,k) + x(i+2,j,k))", "[j,k]", bounds=COLOUR
    ),
    "far_colour": Nest(
        "x(i,j,k) = 0.5d0*(x(i-1,j,k) + x(i+4,j,k))", "[j,k]", bounds=COLOUR
    ),
    "downward": Nest(
        "x(i,j,k) = 0.5d0*(x(i+1,j,k) + x(i-4,j,k))",
        "[j,k]",
        bounds="m-mod(j+k,2), 1, -2",
    ),
    "ahead": Nest("x(i,j,k) = x(i+3,j,k)", "[j,k]"),
    # The promise covers the wrap, not the known subscript k+s.
    # At odd n, points of one colour read each other across the wrap, which
    # breaks the promise.
    "promise": Nest(
        "x(i,j,k) = 0.5d0*(x(i,j,k+s) + x(i,j,merge(n,k-1,k==1)))",
        "[i,j]",
        bounds="1+mod(j+k,2), m, 2",
        directive=PROMISE,
        launches={8: 8, 4: 4, 2: 2},
    ),
    "up_to_m": Nest("x(i,j,k) = x(i+3,j,k)", "[j,k]", bounds="1, m"),
    "from_m": Nest("x(i,j,k) = x(i+3,j,k)", "[j,k]", bounds="m, n", m=1),
    "two_shifts": Nest("x(i,j,k) = x(i+m,j,k) + x(i+3,j,k)", "[j,k]"),
    "diagonal": Nest("x(i,j,k) = x(i+1,j+1,k+4)", "[i,j]", launches=FOR_EACH_K),
    # Only the case of small n is dropped, not that of other m.
    "choice": Nest(
        dedent("""\
            if (m == 0) then
              x(i,j,k) = x(i+3,j,k)
            else
              x(i,j,k) = 1
            end if"""),
        "[i,j,k]",
        has_condition=True,
        m=1,
    ),
    # The branch bounds what a row does, but the loop's own bounds grow.
    "short_branch": Nest(
        "if (i <= 10) x(i,j,k) = x(i+3,j,k)", "[j,k]", bounds="1, m"
    ),
    # Where m is not 0, two iterations of a row do anything, but the loop runs
    # them all.
    "other_branch": Nest(
        dedent("""\
            if (m == 0) then
              x(i,j,k) = x(i+3,j,k)
            else if (i <= 2) then
              x(i,j,k) = 1
            end if"""),
        "[i,j,k]",
        has_condition=True,
        m=1,
    ),
    # Where m <= 4*s, a row has at most four points, however far apart.
    "variable_step": Nest("x(i,j,k) = x(i+4*s,j,k)", "[j,k]", bounds="1, m, s"),
    # The loop's own bounds are constant.
    "halo": Nest(
        "x(i-4,j,k) = x(n+i-4,j,k)",
        "[i,j,k]",
        has_condition=True,
        bounds="1, 4",
        launches={8: 1, 4: 1, 3: 0, 2: 0},
    ),
}


def write_module(nests):
    """Write a module with a routine for each nest."""
    routines = "\n".join(
        dedent(f"""\
            subroutine {name}(x, n, m, s)
              integer, intent(in) :: n, m, s
              real(8), intent(inout), contiguous :: x(-8:,0:,0:)
              integer :: i, j, k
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


@pytest.mark.parametrize(("name", "nest"), NESTS.items(), ids=NESTS)
def test_condition_does_not_cap_mapped_loop(tmp_path, name, nest):
    nests = {name: nest}
    project, _ = prepare_sources(
        tmp_path, {"nests.f90": write_module(nests)}, ("nests::*",)
    )
    check_plans(tmp_path, project, nests)


@pytest.mark.cuda
def test_nests_launch_at_real_sizes_and_match_native(
    tmp_path, resident_builder
):
    project, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"nests.f90": write_module(NESTS)},
        {"main": MAIN},
        ("nests::*",),
    )
    check_plans(tmp_path, project, NESTS)

    def check(name, m, launches):
        check_queue_modes(
            binaries,
            "main",
            tmp_path,
            name,
            m,
            *launches,
            launches=sum(launches.values()),
        )

    for name, nest in NESTS.items():
        check(name, nest.m, nest.launches)

    # Where m is 0, points read others that the nest writes.
    check("choice", 0, dict.fromkeys(ONCE, 0))
