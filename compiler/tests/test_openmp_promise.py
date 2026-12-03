"""An OpenMP PARALLEL DO promises that the iterations of its loops are independent: the dependence proof takes the
promise for the conflicts its model cannot decide, through subscripts it does not know, and for nothing else."""

import json
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran

# The temperature of a list of solid cells: each cell takes the mean of its free neighbours (ELMM's
# FillSolidTemperature). Which cells the list holds, and that no cell is the free neighbour of another, the
# model cannot know.
FILL = """module solid
implicit none
integer, allocatable :: prtype(:,:,:)
integer, allocatable :: cells(:,:)
contains
subroutine fill(temperature)
real(8), contiguous, intent(inout) :: temperature(-2:,-2:,-2:)
integer :: i, j, k, l, n
real(8) :: t
{directive}
do l = 1, size(cells, 2)
  i = cells(1,l)
  j = cells(2,l)
  k = cells(3,l)
  t = 0
  n = 0
  if (prtype(i-1,j,k) <= 0) then
    t = t + temperature(i-1,j,k)
    n = n + 1
  end if
  if (prtype(i+1,j,k) <= 0) then
    t = t + temperature(i+1,j,k)
    n = n + 1
  end if
{update}  temperature(i,j,k) = t / n
{after}end do
{closing}
end subroutine
end module
"""
DIRECTIVE = "!$omp parallel do private(i, j, k, n, t)"


def fill(
    directive=DIRECTIVE, update="", after="", closing="!$omp end parallel do"
):
    return FILL.format(
        directive=directive, update=update, after=after, closing=closing
    )


def prepared(tmp_path, source, procedure):
    path = tmp_path / "work.f90"
    path.write_text(source)
    return prepare(
        ResidentProject((path,), Selection((procedure,))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )


def plans(result):
    return [
        json.loads((Path(entry) / "compiler-report.json").read_text())[
            "execution_plan"
        ]
        for entry in result["entries"]
    ]


def reasons(result):
    return [item["reason"] for item in result["selection"]["rejected"]]


def test_a_list_loop_runs_on_the_device_on_the_promise_of_its_directive(
    tmp_path,
):
    result = prepared(tmp_path, fill(), "solid::fill")
    assert result["selection"]["entries"] == 1
    assert reasons(result) == []
    (plan,) = plans(result)
    assert "1 mapped dimensions" in plan
    assert (
        "independence: promised by the OpenMP directive of the loop at" in plan
    )


def test_the_promise_covers_what_a_pure_function_of_the_loop_reads(tmp_path):
    # As ELMM's FillSolidTemperature asks ScalarSolid whether a neighbour is solid: the frontend inlines the
    # function, whose statements stand on its own lines.
    source = (
        fill()
        .replace("prtype(i-1,j,k) <= 0", ".not. solid(i-1,j,k)")
        .replace("prtype(i+1,j,k) <= 0", ".not. solid(i+1,j,k)")
        .replace(
            "end module",
            "pure logical function solid(i, j, k)\ninteger, intent(in) :: i, j, k\n"
            "solid = prtype(i,j,k) > 0\nend function\nend module",
        )
    )
    result = prepared(tmp_path, source, "solid::fill")
    assert (result["selection"]["entries"], reasons(result)) == (1, [])
    assert (
        "independence: promised by the OpenMP directive of the loop at"
        in plans(result)[0]
    )


@pytest.mark.parametrize(
    ("directive", "update", "after"),
    [
        ("", "", ""),
        (DIRECTIVE, "  !$omp atomic write\n", ""),
        (
            "!$omp parallel do ordered private(i, j, k, n, t)",
            "  !$omp ordered\n",
            "  !$omp end ordered\n",
        ),
        ("!$omp parallel do private(i, j, k, n, t) if(n > 0)", "", ""),
    ],
    ids=["no directive", "atomic", "ordered", "if clause"],
)
def test_no_promise_without_the_directive_or_with_a_construct_that_orders_iterations(
    tmp_path, directive, update, after
):
    result = prepared(
        tmp_path,
        fill(
            directive,
            update,
            after,
            "!$omp end parallel do" if directive else "",
        ),
        "solid::fill",
    )
    assert result["selection"]["entries"] == 0
    (reason,) = reasons(result)
    assert (
        "RAW possible loop-carried conflict involving temperature; conservative dependence model"
        in reason
    )


SHIFT = """module shift
implicit none
contains
subroutine step(a, n)
integer, intent(in) :: n
real(8), intent(inout) :: a(:)
integer :: i
!$omp parallel do private(i)
do i = 1, n - 1
  a(i + 1) = a(i)
end do
!$omp end parallel do
end subroutine
end module
"""


def test_a_conflict_between_exactly_modelled_accesses_keeps_the_loop_on_the_host(
    tmp_path,
):
    result = prepared(tmp_path, SHIFT, "shift::step")
    assert result["selection"]["entries"] == 0
    (reason,) = reasons(result)
    assert (
        "Cannot parallelize: RAW loop-carried conflict involving a;" in reason
    )


# Each row takes the element after each of its elements, through an index array: the rows may run at once, the
# elements of one row one after another (the index array may well send one to the next).
ROWS = """module rows
implicit none
integer, allocatable :: chosen(:,:)
contains
subroutine add(a, n, m)
integer, intent(in) :: n, m
real(8), intent(inout) :: a(:)
integer :: i, j
!$omp parallel do private(i, j){collapse}
do i = 1, n
  do j = 1, m
    a(chosen(j, i)) = a(chosen(j, i) + 1)
  end do
end do
!$omp end parallel do
end subroutine
end module
"""


@pytest.mark.parametrize(
    ("collapse", "mapped"),
    [("", 1), (" collapse(2)", 2)],
    ids=["one loop", "collapse(2)"],
)
def test_the_promise_covers_the_loops_the_directive_covers(
    tmp_path, collapse, mapped
):
    result = prepared(tmp_path, ROWS.format(collapse=collapse), "rows::add")
    (plan,) = plans(result)
    assert f"{mapped} mapped dimensions" in plan
    assert "independence: promised by the OpenMP directive" in plan


# Two list loops: the second reads what the first wrote, at other cells. Each loop's promise speaks of its own
# iterations, not of those of the two loops joined, where an iteration of the second would read a cell before an
# iteration of the first wrote it.
PAIR = """module pair
implicit none
integer, allocatable :: cells(:)
contains
subroutine both(a, b)
real(8), intent(inout) :: a(:), b(:)
integer :: l
!$omp parallel do private(l)
do l = 1, size(cells)
  a(cells(l)) = a(cells(l) + 1) + b(cells(l))
end do
!$omp end parallel do
!$omp parallel do private(l)
do l = 1, size(cells)
  b(cells(l)) = b(cells(l) + 1) + a(cells(l) - 1)
end do
!$omp end parallel do
end subroutine
end module
"""


def test_promised_loops_are_not_joined_on_their_promises(tmp_path):
    result = prepared(tmp_path, PAIR, "pair::both")
    (plan,) = plans(result)
    assert plan.count("parallel legality PROVEN") == 2
    assert plan.count("independence: promised by the OpenMP directive") == 2


# The directive makes the scratch array each thread's own, which the entry's array is not: no promise is taken.
SCRATCH = """module scratch
implicit none
integer, allocatable :: cells(:)
real(8), allocatable :: work(:)
contains
subroutine smooth(a)
real(8), intent(inout) :: a(:)
integer :: l
!$omp parallel do private(l, work)
do l = 1, size(cells)
  work(cells(l)) = a(cells(l) + 1)
  a(cells(l)) = work(cells(l) - 1)
end do
!$omp end parallel do
end subroutine
end module
"""


def test_no_promise_where_the_directive_makes_an_array_private(tmp_path):
    result = prepared(tmp_path, SCRATCH, "scratch::smooth")
    assert result["selection"]["entries"] == 0
    (reason,) = reasons(result)
    assert "possible loop-carried conflict" in reason


def test_a_call_in_the_loop_leaves_no_promise_for_what_its_callee_may_synchronize(
    tmp_path,
):
    source = (
        fill()
        .replace(
            "  temperature(i,j,k) = t / n\n",
            "  call store(temperature, i, j, k, t / n)\n",
        )
        .replace(
            "end subroutine\nend module",
            "end subroutine\nsubroutine store(temperature, i, j, k, value)\n"
            "real(8), intent(inout) :: temperature(-2:,-2:,-2:)\ninteger, intent(in) :: i, j, k\n"
            "real(8), intent(in) :: value\n!$omp critical\ntemperature(i,j,k) = value\n!$omp end critical\n"
            "end subroutine\nend module",
        )
    )
    result = prepared(tmp_path, source, "solid::fill")
    (configured,) = (tmp_path / "prepared" / "configured").glob("*.f90")
    assert "!$fort private(i, j, k, n, t)" in configured.read_text()
    assert "!$fort independent" not in configured.read_text()
    assert result["selection"]["entries"] == 0
