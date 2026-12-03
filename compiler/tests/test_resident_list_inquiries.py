"""A nest over a list may ask for the list's extent and bounds: SIZE, LBOUND and UBOUND along its one axis."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

SCATTER = """module points
implicit none
type pt
  integer :: xi
  real(8) :: d
end type
type(pt), allocatable, save :: pts(:)
end module
module work
implicit none
real(8), allocatable :: u(:), w(:)
contains
subroutine scatter()
use points, only: up => pts
integer :: i
do i = lbound(up, 1), ubound(up, 1)
  u(up(i)%xi) = w(i) + up(i)%d * size(up, 1)
end do
end subroutine
end module
"""

MAIN = """program main
use points
use work
implicit none
integer :: i
allocate(pts(0:29), u(40), w(0:29))
do i = 0, 29
  pts(i) = pt(mod(7 * i, 40) + 1, 0.5d0 * i)
  w(i) = sin(0.4d0 * i)
end do
u = 0
!$fort enter
call scatter()
!$fort leave
print '(es25.17)', sum(u * [(i, i = 1, 40)])
!$fort close
end program
"""


@pytest.mark.parametrize(
    "bounds", ["1, size(up)", "1, size(up, 1)", "lbound(up, 1), ubound(up, 1)"]
)
def test_a_nest_over_a_list_that_asks_for_its_bounds_is_an_entry(
    tmp_path, bounds
):
    source = tmp_path / "scatter.f90"
    source.write_text(SCATTER.replace("lbound(up, 1), ubound(up, 1)", bounds))
    result = prepare(
        ResidentProject((source,), Selection(("work::scatter",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


@pytest.mark.cuda
def test_the_bounds_of_a_list_that_starts_at_zero_reach_the_device(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "scatter.f90", tmp_path / "main.f90"
    module.write_text(SCATTER)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("work::scatter",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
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
