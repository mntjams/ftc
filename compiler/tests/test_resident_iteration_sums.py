"""What each iteration of a loop sums into a scalar is summed in parts."""

import json
from pathlib import Path

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.reductions import lower_iteration_sums
from compiler.tests.resident_application_support import required_fortran

# The profile of a field: its sum over each plane, and with it the number of points that count.
PROFILE = """module prof
implicit none
real(8), allocatable :: profile(:), counted(:)
integer, allocatable :: kind_of(:,:,:)
integer :: nx, ny, nz
contains
subroutine planes(u)
real(8), contiguous, intent(in) :: u(:,:,:)
real(8) :: s
integer :: i, j, k, m
do k = 1, nz
  s = 0
  m = 0
  do j = 1, ny
    do i = 1, nx
      if (kind_of(i,j,k) <= 0) then
        s = s + u(i,j,k)
        m = m + 1
      end if
    end do
  end do
  profile(k) = s / max(m, 1)
  counted(k) = m
end do
end subroutine
end module
"""


def test_the_sums_of_all_iterations_go_into_arrays_that_a_nest_adds_to():
    text, records = lower_iteration_sums(
        PROFILE, ["prof::planes"], unordered=["prof::planes"]
    )
    assert records == [
        {"procedure": "prof::planes", "line": 11, "sums": ["m", "s"]}
    ]
    assert (
        "  INTEGER, allocatable, save :: fort_acc1(:)\n  REAL(KIND = 8), allocatable, save :: fort_acc2(:)\n"
        in text
    )
    body = text[
        text.index("if (.not. allocated(fort_acc2))") : text.index(
            "end subroutine"
        )
    ]
    assert (
        body
        == """if (.not. allocated(fort_acc2)) allocate(fort_acc2(min(1, nz):max(1, nz)))
do k = 1, nz
  fort_acc1(k) = 0
  fort_acc2(k) = 0
end do
!$fort reduction(+: fort_acc1, fort_acc2)
do k = 1, nz
  do j = 1, ny
    do i = 1, nx
      if (kind_of(i,j,k) <= 0) then
        fort_acc2(k) = fort_acc2(k) + u(i,j,k)
        fort_acc1(k) = fort_acc1(k) + 1
      end if
    end do
  end do
end do
do k = 1, nz
  m = fort_acc1(k)
  s = fort_acc2(k)
  profile(k) = s / max(m, 1)
  counted(k) = m
end do
"""
    )
    assert lower_iteration_sums(PROFILE, ["prof::other"], unordered=["*"]) == (
        PROFILE,
        [],
    )
    # A sum of reals is summed in parts only where the description leaves its order free.
    assert lower_iteration_sums(
        PROFILE, ["prof::planes"], unordered=["prof::other"]
    ) == (PROFILE, [])
    integers = PROFILE.replace("real(8) :: s\n", "integer :: s\n").replace(
        "s + u(i,j,k)", "s + kind_of(i,j,k)"
    )
    assert lower_iteration_sums(integers, ["prof::planes"])[1] == [
        {"procedure": "prof::planes", "line": 11, "sums": ["m", "s"]}
    ]


def test_a_loop_is_left_as_it_is_where_its_iterations_do_more_than_sum():
    def kept(old, new):
        assert PROFILE.count(old) == 1
        return (
            lower_iteration_sums(
                PROFILE.replace(old, new), ["prof::planes"], unordered=["*"]
            )[1]
            == []
        )

    # The nest sets something besides its sums, a sum has no first value before the nest, the first value
    # is one that the loop computes, or the sum is not one.
    assert kept(
        "        m = m + 1\n", "        m = m + 1\n        counted(k) = i\n"
    )
    assert kept("  m = 0\n", "")
    assert kept("  s = 0\n", "  s = m\n")
    assert kept("        s = s + u(i,j,k)\n", "        s = max(s, u(i,j,k))\n")
    # The statements after the nest change what a later iteration's nest reads: all nests would run first.
    assert kept(
        "  counted(k) = m\n", "  counted(k) = m\n  kind_of(1,1,k+1) = m\n"
    )
    assert kept(
        "  counted(k) = m\n", "  counted(k) = m\n  if (m > 0) nx = nx - 1\n"
    )
    assert kept("  counted(k) = m\n", "  counted(k) = m\n  call adjust(u)\n")
    # One loop inside has no loop to spare for running its iterations at once.
    single = PROFILE.replace("  do j = 1, ny\n", "  j = 1\n").replace(
        "    end do\n  end do\n  profile", "    end do\n  profile"
    )
    assert single != PROFILE
    assert (
        lower_iteration_sums(
            single.replace("  j = 1\n", ""), ["prof::planes"], unordered=["*"]
        )[1]
        == []
    )


def test_the_planes_of_a_profile_are_summed_by_many_threads_each(tmp_path):
    source = tmp_path / "prof.f90"
    source.write_text(PROFILE)
    result = prepare(
        ResidentProject(
            (source,),
            Selection(("prof::planes",), reorder_sums=("prof::planes",)),
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = result["selection"]
    assert summary["rejected"] == []
    assert [record["sums"] for record in result["iteration_sums"]] == [
        ["m", "s"]
    ]
    assert [record["arrays"] for record in result["element_sums"]] == [
        ["fort_acc1", "fort_acc2"]
    ]
    plans = [
        json.loads((Path(entry) / "compiler-report.json").read_text())[
            "execution_plan"
        ]
        for entry in result["entries"]
    ]
    # The terms are added by a thread for each line of each plane, where it was one for each plane.
    assert any(
        "2 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 1"
        in plan
        for plan in plans
    )
