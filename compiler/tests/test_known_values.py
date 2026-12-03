"""A nest that writes the elements where an integer mask says one thing and reads those where it says another
is independent: an element it writes is never one it reads, whatever the mask holds. Assignments whose values
nothing reads go first, with the arrays they read."""

from pathlib import Path

import pytest

from compiler.analysis import ParallelizationError
from compiler.frontend import lower_file
from compiler.ir import format_ir
from compiler.transforms import optimize_function
from compiler.transforms.dead import without_dead_assignments

NEIGHBOURS = [
    ("i-1,j,k", "i>2"),
    ("i+1,j,k", "i<nx"),
    ("i,j-1,k", "j>2"),
    ("i,j+1,k", "j<ny"),
    ("i,j,k-1", "k>2"),
    ("i,j,k+1", "k<nz"),
]


def fill(read: str = "<=0", join: str = ".and.", extra: str = "") -> str:
    """Solid cells (mask > 0) take the mean of their free neighbours; with none, a sum that nothing reads."""
    free = "".join(
        f"""          if ({condition} {join} mask({element}){read}) then
            t = t + a({element})
            n = n + 1
          end if
"""
        for element, condition in NEIGHBOURS
    )
    every = "".join(
        f"""            if ({condition}) then
              t = t + a({element})
              n = n + 1
            end if
"""
        for element, condition in NEIGHBOURS
    )
    return f"""module fill
contains
subroutine entry(a, mask, nx, ny, nz)
  real(8), intent(inout) :: a(:,:,:)
  integer, intent(inout) :: mask(:,:,:)
  integer, intent(in) :: nx, ny, nz
  integer :: i, j, k, n
  real(8) :: t
  do k = 2, nz
    do j = 2, ny
      do i = 2, nx
        if (mask(i,j,k)>0) then
{extra}          t = 0
          n = 0
{free}          if (n>0) then
            a(i,j,k) = t / n
          else
            t = 0
            n = 0
{every}          end if
        end if
      end do
    end do
  end do
end subroutine
end module
"""


def lowered(tmp_path: Path, source: str):
    path = tmp_path / "fill.f90"
    path.write_text(source)
    return lower_file(path, "entry")


def test_the_sums_that_nothing_reads_go(tmp_path: Path) -> None:
    function = lowered(tmp_path, fill())
    text = format_ir(without_dead_assignments(function))
    # What is left reads the neighbours only where they are free.
    assert text.count("fort_v0_a(") == 7
    assert "else" not in text
    unchanged = lowered(
        tmp_path,
        fill().replace("a(i,j,k) = t / n", "a(i,j,k) = t / n + mask(i,j,k)"),
    )
    assert without_dead_assignments(
        without_dead_assignments(unchanged)
    ) == without_dead_assignments(unchanged)


def test_a_nest_that_writes_where_the_mask_reads_elsewhere_is_one_region(
    tmp_path: Path,
) -> None:
    _function, plan = optimize_function(lowered(tmp_path, fill()))
    (region,) = plan.regions
    assert len(region.loops) == 3


@pytest.mark.parametrize(
    "source",
    [
        # It reads solid neighbours, which it may write.
        fill(read=">0"),
        # A neighbour is read where it is free or at the edge: that says nothing of its value.
        fill(join=".or."),
        # It writes the mask, which then says nothing of what it held before.
        fill(extra="          mask(i,j,k) = 1\n"),
    ],
)
def test_what_does_not_tell_the_elements_apart_leaves_the_nest_dependent(
    tmp_path: Path, source: str
) -> None:
    with pytest.raises(ParallelizationError, match="Cannot parallelize"):
        optimize_function(lowered(tmp_path, source))


MODULE = """module cells
implicit none
real(8), allocatable :: a(:,:,:)
integer, allocatable :: mask(:,:,:)
contains
subroutine smooth()
integer :: i, j, k, n
real(8) :: t
do k = 2, size(a, 3) - 1
  do j = 2, size(a, 2) - 1
    do i = 1, size(a, 1) - 2
      if (mask(i,j,k) > 0) then
        t = 0
        n = 0
        if (mask(i-1,j,k) <= 0) then
          t = t + a(i-1,j,k)
          n = n + 1
        end if
        if (mask(i+1,j,k) <= 0) then
          t = t + a(i+1,j,k)
          n = n + 1
        end if
        if (mask(i,j-1,k) <= 0) then
          t = t + a(i,j-1,k)
          n = n + 1
        end if
        if (mask(i,j+1,k) <= 0) then
          t = t + a(i,j+1,k)
          n = n + 1
        end if
        if (mask(i,j,k-1) <= 0) then
          t = t + a(i,j,k-1)
          n = n + 1
        end if
        if (mask(i,j,k+1) <= 0) then
          t = t + a(i,j,k+1)
          n = n + 1
        end if
        if (n > 0) then
          a(i,j,k) = t / n
        else
          t = a(i-1,j,k) + a(i+1,j,k)
        end if
      end if
    end do
  end do
end do
end subroutine
end module
"""

MAIN = """program main
use cells
implicit none
integer :: i, j, k
allocate(a(0:11, 9, 8), mask(0:11, 9, 8))  ! the first axis starts at 0
do k = 1, 8
  do j = 1, 9
    do i = 0, 11
      a(i, j, k) = sin(0.3d0 * i + 0.7d0 * j + 1.1d0 * k)
      mask(i, j, k) = mod(i * i + 3 * j + 5 * k, 4) - 1
    end do
  end do
end do
!$fort enter
call smooth()
!$fort leave
print '(es25.17)', sum(a), sum(a * a)
!$fort close
end program
"""


@pytest.mark.cuda
def test_the_device_fills_the_masked_cells_as_the_source_does(
    tmp_path: Path,
) -> None:
    import os
    import subprocess

    from compiler.resident.build import build
    from compiler.resident.project import ResidentProject, Selection, prepare
    from compiler.tests.resident_application_support import cuda_toolchain

    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "cells.f90", tmp_path / "main.f90"
    module.write_text(MODULE)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("cells::smooth",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["rejected"],
    ) == (1, [])
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **extra},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for name, extra in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    assert outputs[0].stdout == outputs[1].stdout
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in outputs[0].stderr.splitlines()
        )
        == 1
    )
