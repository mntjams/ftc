"""A kind that an intrinsic module gives a nest (``real32`` of ``iso_fortran_env``) reaches its entry as a value."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

FILLS = """module fills
use iso_fortran_env, only: real32
implicit none
real(8), allocatable :: field(:,:)
real(real32), allocatable :: plane(:,:)
contains
subroutine fill()
integer :: i, j
do j = 1, size(field, 2)
  do i = 1, size(field, 1)
    if (field(i, j) > 0) then
      plane(i, j) = real(field(i, j), real32)
    else
      plane(i, j) = -huge(1._real32)
    end if
  end do
end do
end subroutine
end module
"""

MAIN = """program main
use fills
implicit none
integer :: i, j
allocate(field(8, 6), plane(8, 6))
do j = 1, 6
  do i = 1, 8
    field(i, j) = sin(0.7d0 * i + 0.3d0 * j)
  end do
end do
!$fort enter
call fill()
!$fort leave
print '(es25.17)', sum(real(plane, 8), mask=plane > -1)
!$fort close
end program
"""


def test_a_nest_that_converts_to_a_kind_of_an_intrinsic_module_is_an_entry(
    tmp_path,
):
    source = tmp_path / "fills.f90"
    source.write_text(FILLS)
    result = prepare(
        ResidentProject((source,), Selection(("fills::fill",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


@pytest.mark.cuda
def test_a_conversion_to_a_kind_of_an_intrinsic_module_runs_on_the_device(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "fills.f90", tmp_path / "main.f90"
    module.write_text(FILLS)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("fills::fill",), minimum_nests=1)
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

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 1
    )
