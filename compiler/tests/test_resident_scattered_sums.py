"""A nest that sums into elements that its own values choose sums into a copy of the arrays for each of many slots."""

import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.reductions import lower_scattered_sums
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

# The stresses of the wall model, each point's added to the level of the profile that the point stands at.
STRESS = """module params
implicit none
integer, parameter :: knd = 8
end module

module grid
use params
implicit none
integer :: nz = 6
real(knd), allocatable :: dz(:)
end module

module profiles
use params
implicit none
type profile_set
  real(knd), allocatable :: uwsgs(:), vwsgs(:)
end type
type(profile_set) :: current_profiles
end module

module wall
use params
implicit none
type wmpoint
  integer :: xi, yj

  ! The level of the point.
  integer :: zk
  real(knd) :: fluxp, fluxm
end type
type(wmpoint), allocatable, target :: lower(:), upper(:)
end module

module kernels
use params
use grid
use profiles, only: current_profiles
use wall, only: lower, upper
implicit none
contains
subroutine stress_profiles()
integer :: k, l
do l = 1, size(lower)
  k = lower(l)%zk
  current_profiles%uwsgs(k-1) = current_profiles%uwsgs(k-1) + lower(l)%fluxp * dz(k)
end do
do l = 1, size(upper)
  k = upper(l)%zk
  current_profiles%uwsgs(k) = current_profiles%uwsgs(k) + upper(l)%fluxm * dz(k)
end do
end subroutine
end module
"""

# A histogram of cells, and a sum of weights by cell, into dummy arrays, each in an order a directive leaves free.
HISTOGRAM = """module counts
implicit none
integer, allocatable :: cell(:)
contains
subroutine histogram(hist, weights, sums)
integer, intent(inout) :: hist(0:)
real(8), intent(in) :: weights(:)
real(8), intent(inout) :: sums(0:)
integer :: i, c
!$fort reduction(+: hist)
do i = 1, size(cell)
  c = cell(i)
  hist(c) = hist(c) + 1
end do
!$fort reduction(+: sums)
do i = 1, size(cell)
  sums(cell(i)) = sums(cell(i)) + weights(i)
end do
end subroutine
end module
"""

# The histogram alone, without a directive.
COUNTS = (
    HISTOGRAM.split("!$fort")[0]
    + HISTOGRAM.split("!$fort reduction(+: hist)\n")[1].split("!$fort")[0]
    + "end subroutine\nend module\n"
)

# A function of the module, which may read what the nest sums into.
PICK = "integer function pick(i)\ninteger, intent(in), optional :: i\npick = 0\nend function\n"

MAIN = """program main
use params
use grid
use profiles
use wall
use kernels
implicit none
integer :: l
allocate(dz(0:nz + 1))
dz = [(0.5_knd * l, l = 0, nz + 1)]
allocate(current_profiles%uwsgs(0:nz))
current_profiles%uwsgs = 1
allocate(lower(1000), upper(700))
do l = 1, size(lower)
  lower(l)%zk = 1 + mod(7 * l, nz)
  lower(l)%fluxp = 0.25_knd * mod(l, 13)
end do
do l = 1, size(upper)
  upper(l)%zk = mod(5 * l, nz)
  upper(l)%fluxm = 0.5_knd * mod(l, 11)
end do
call stress_profiles()
print '(7es25.17)', current_profiles%uwsgs
end program
"""


def test_a_sum_that_a_value_of_the_nest_chooses_the_element_of_goes_into_a_copy_of_each_slot():
    text, records = lower_scattered_sums(
        STRESS, ["kernels::stress_profiles"], unordered=["*"]
    )
    assert records == [
        {
            "procedure": "kernels::stress_profiles",
            "line": 44,
            "arrays": ["current_profiles%uwsgs"],
        },
        {
            "procedure": "kernels::stress_profiles",
            "line": 48,
            "arrays": ["current_profiles%uwsgs"],
        },
    ]
    # The copies have the type of the component, which the procedure names as the type's module does.
    assert (
        "  REAL(KIND = knd), allocatable, save :: fort_sct1_p1(:, :)\n" in text
    )
    # The nest runs as it is where it has no iterations, or the array is not allocated or has more elements than
    # the copies take; its bounds are asked for only where it is allocated.
    assert (
        "fort_sct1_on = fort_sct1_wide > 0 .and. fort_sct1_wide <= huge(fort_sct1_total)\n"
        "if (fort_sct1_on) fort_sct1_on = allocated(current_profiles%uwsgs)\n"
        "if (fort_sct1_on) fort_sct1_on = size(current_profiles%uwsgs) <= 4096\n"
        "if (fort_sct1_on) then\n"
    ) in text
    assert "else\ndo l = 1, size(lower)\n  k = lower(l)%zk\n" in text
    # Each slot takes every 256th point and sums into its copy, at the level the point chooses.
    assert (
        "  do fort_sct1_slot = 1, fort_sct1_used\n"
        "    do fort_sct1_t = fort_sct1_slot, fort_sct1_total, 256\n"
        "      fort_sct1_v_l = fort_sct1_l1 + (fort_sct1_t - 1) * fort_sct1_s1\n"
        "  fort_sct1_v_k = lower(fort_sct1_v_l)%zk\n"
        "  fort_sct1_p1(fort_sct1_v_k-1, fort_sct1_slot) = fort_sct1_p1(fort_sct1_v_k-1, fort_sct1_slot) "
        "+ lower(fort_sct1_v_l)%fluxp * dz(fort_sct1_v_k)\n"
    ) in text
    # Then each level is the sum of the copies, slot after slot.
    assert (
        "    do fort_sct1_slot = 1, fort_sct1_used\n      current_profiles%uwsgs(fort_sct1_e) = "
        "current_profiles%uwsgs(fort_sct1_e) + fort_sct1_p1(fort_sct1_e, fort_sct1_slot)\n"
    ) in text


@pytest.mark.skipif(
    fortran_compiler() is None, reason="GNU Fortran is required"
)
def test_the_sums_into_copies_give_what_the_loops_give(tmp_path):
    # Every term is a multiple of a quarter, so that every order of the sums gives the same values.
    outputs = []
    for name, text in (
        ("original", STRESS),
        (
            "copies",
            lower_scattered_sums(
                STRESS, ["kernels::stress_profiles"], unordered=["*"]
            )[0],
        ),
    ):
        (tmp_path / f"{name}.f90").write_text(text)
        (tmp_path / "main.f90").write_text(MAIN)
        subprocess.run(
            [
                required_fortran(),
                "-ffree-line-length-none",
                f"{name}.f90",
                "main.f90",
                "-o",
                name,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        outputs.append(
            subprocess.run(
                [str(tmp_path / name)],
                cwd=tmp_path,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    assert outputs[0] == outputs[1]
    assert outputs[0].split()[1] == "3.94750000000000000E+02"


# A histogram over two loops, one of them counting down, whose loop variables are read after the nest.
GRID = """module cells
implicit none
integer, allocatable :: map(:, :), hist(:)
contains
subroutine count_cells()
integer :: i, j, c
!$fort reduction(+: hist)
do j = size(map, 2), 1, -2
  do i = 2, size(map, 1)
    c = map(i, j)
    if (c > 0) hist(c) = hist(c) + i * j
  end do
end do
print '(i4, i4)', i, j
end subroutine
end module

program main
use cells
implicit none
integer :: i, j
allocate(map(7, 9), hist(10))
map = reshape([((mod(3 * i + 5 * j, 11), i = 1, 7), j = 1, 9)], [7, 9])
hist = 0
call count_cells()
print '(10i6)', hist
end program
"""


@pytest.mark.skipif(
    fortran_compiler() is None, reason="GNU Fortran is required"
)
def test_the_slots_take_the_iterations_of_all_the_loops_and_leave_the_loop_variables_as_the_loops_do(
    tmp_path,
):
    rewritten, records = lower_scattered_sums(GRID, ["cells::count_cells"])
    assert [record["arrays"] for record in records] == [["hist"]]
    outputs = []
    for name, text in (("original", GRID), ("copies", rewritten)):
        (tmp_path / f"{name}.f90").write_text(text)
        subprocess.run(
            [
                required_fortran(),
                "-ffree-line-length-none",
                f"{name}.f90",
                "-o",
                name,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        outputs.append(
            subprocess.run(
                [str(tmp_path / name)],
                cwd=tmp_path,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    assert outputs[0] == outputs[1]
    assert outputs[0].split()[:2] == ["8", "-1"]


def test_a_directive_leaves_the_order_of_a_histogram_and_of_a_sum_of_reals_free():
    text, records = lower_scattered_sums(HISTOGRAM, ["counts::histogram"])
    assert [record["arrays"] for record in records] == [["hist"], ["sums"]]
    assert "  INTEGER, allocatable, save :: fort_sct1_p1(:, :)\n" in text
    assert (
        "fort_sct2_p1(cell(fort_sct2_v_i), fort_sct2_slot) = fort_sct2_p1(cell(fort_sct2_v_i), fort_sct2_slot)"
        " + weights(fort_sct2_v_i)\n" in text
    )
    # A dummy array is there: only its size is asked for.
    assert "size(hist) <= 4096" in text
    assert "allocated(hist)" not in text
    # The directives have done their work.
    assert "!$fort reduction" not in text


def test_a_sum_in_an_order_nothing_leaves_free_stays_as_it_is():
    assert lower_scattered_sums(STRESS, ["kernels::stress_profiles"]) == (
        STRESS,
        [],
    )
    # Not even a histogram's: sums in parts may overflow where the sums in order do not.
    assert lower_scattered_sums(COUNTS, ["counts::histogram"]) == (COUNTS, [])
    unordered = lower_scattered_sums(
        COUNTS, ["counts::histogram"], unordered=["*"]
    )[1]
    assert [record["arrays"] for record in unordered] == [["hist"]]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A loop chooses the element: no value of the nest's does.
        ("  hist(c) = hist(c) + 1\n", "  hist(i) = hist(i) + 1\n"),
        # The nest reads the array otherwise as well.
        ("  hist(c) = hist(c) + 1\n", "  hist(c) = hist(c) + hist(0)\n"),
        # The array may have another name, two axes, a size the procedure does not know, or be absent.
        (":: hist(0:)\n", ", target :: hist(0:)\n"),
        (":: hist(0:)\n", ":: hist(0:, 0:)\n"),
        (
            "integer, intent(inout) :: hist(0:)\n",
            "integer, intent(inout) :: hist(0:*)\n",
        ),
        (":: hist(0:)\n", ", optional :: hist(0:)\n"),
        # What the nest computes is read after it.
        (
            "  hist(c) = hist(c) + 1\nend do\n",
            "  hist(c) = hist(c) + 1\nend do\nhist(0) = c\n",
        ),
        # One iteration reads what one before it left.
        ("  c = cell(i)\n", "  c = c + cell(i)\n"),
        # The nest calls a function, which may read the array.
        ("  c = cell(i)\n", "  c = pick(i)\n"),
        ("  c = cell(i)\n", "  c = pick()\n"),
        # The nest stands in a loop that no directive speaks of.
        (
            "do i = 1, size(cell)\n  c = cell(i)\n  hist(c) = hist(c) + 1\nend do\n",
            "do j = 1, 2\nprint *, j\ndo i = 1, size(cell)\n  c = cell(i)\n  hist(c) = hist(c) + 1\nend do\nend do\n",
        ),
    ],
)
def test_a_histogram_that_does_more_stays_as_it_is(old, new):
    assert lower_scattered_sums(COUNTS, ["counts::histogram"], unordered=["*"])[
        1
    ]
    assert COUNTS.count(old) == 1
    changed = (
        COUNTS.replace(old, new)
        .replace("integer :: i, c\n", "integer :: i, c, j\n")
        .replace("end subroutine\n", "end subroutine\n" + PICK)
    )
    assert lower_scattered_sums(
        changed, ["counts::histogram"], unordered=["*"]
    ) == (changed, [])


@pytest.mark.parametrize(
    ("old", "new", "taken"),
    [
        # The object that holds the array may be absent: no nest is taken.
        (
            "type(profile_set) :: current_profiles\n",
            "type(profile_set), allocatable :: current_profiles\n",
            [],
        ),
        # The first nest names a component that the type does not define as data: a type-bound procedure, say.
        ("lower(l)%fluxp * dz(k)", "lower(l)%flux(1) * dz(k)", [48]),
    ],
)
def test_a_sum_into_a_component_that_does_more_stays_as_it_is(old, new, taken):
    assert STRESS.count(old) == 1
    changed = STRESS.replace(old, new)
    records = lower_scattered_sums(
        changed, ["kernels::stress_profiles"], unordered=["*"]
    )[1]
    assert [record["line"] for record in records] == taken


def test_copies_of_a_type_of_a_kind_the_procedure_sees_otherwise_are_not_declared():
    # The procedure has a constant of its own under the name of the kind of the component.
    shadowed = STRESS.replace(
        "subroutine stress_profiles()\n",
        "subroutine stress_profiles()\ninteger, parameter :: knd = 4\n",
    )
    assert lower_scattered_sums(
        shadowed, ["kernels::stress_profiles"], unordered=["*"]
    ) == (shadowed, [])


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_the_loops_over_the_wall_points_become_entries(tmp_path):
    source = tmp_path / "stress.f90"
    source.write_text(STRESS)
    prepared = prepare(
        ResidentProject(
            (source,),
            Selection(("kernels::stress_profiles",), reorder_sums=("*",)),
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert [record["arrays"] for record in prepared["scattered_sums"]] == [
        ["current_profiles%uwsgs"]
    ] * 2
    # The nests of the copies are entries; the loops as they are stay on the host for an array the copies do not
    # take.
    assert prepared["selection"]["entries"] == 6
    rejected = prepared["selection"]["rejected"]
    assert len(rejected) == 2
    assert all(
        "RAW possible loop-carried conflict" in item["reason"]
        for item in rejected
    )


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_an_openmp_reduction_into_a_histogram_becomes_entries(tmp_path):
    source = tmp_path / "counts.f90"
    source.write_text(
        HISTOGRAM.replace(
            "!$fort reduction(+: hist)",
            "!$omp parallel do private(c) reduction(+:hist)",
        ).replace(
            "!$fort reduction(+: sums)", "!$omp parallel do reduction(+:sums)"
        )
    )
    prepared = prepare(
        ResidentProject((source,), Selection(("counts::histogram",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert [record["arrays"] for record in prepared["scattered_sums"]] == [
        ["hist"],
        ["sums"],
    ]
    # The three nests of each rewrite are one entry. The loops as they are are one each, which a check that their
    # cells differ sends back to the host where they do not.
    assert {
        key: prepared["selection"][key]
        for key in ("entries", "nests", "rejected")
    } == {
        "entries": 4,
        "nests": 8,
        "rejected": [],
    }
