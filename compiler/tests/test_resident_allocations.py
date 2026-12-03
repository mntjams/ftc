"""An ALLOCATE that takes its type and shape from an array the device keeps reads none of its values."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

MOLDS = """module molds
implicit none
real(8), allocatable :: a(:), b(:), c(:)
contains
subroutine step()
integer :: i
do i = 1, size(a)
  a(i) = 0.5d0 * a(i) + 1
end do
allocate(b, mold=a)
allocate(c, source=a)
do i = 1, size(b)
  b(i) = 2 * a(i) + c(i)
end do
end subroutine
end module
"""

MAIN = """program main
use molds
implicit none
integer :: i
allocate(a(32))
do i = 1, 32
  a(i) = sin(0.2d0 * i)
end do
!$fort enter
call step()
!$fort leave
print '(2es25.17)', sum(b), sum(c)
!$fort close
end program
"""


def test_an_allocation_after_the_shape_of_a_kept_array_reads_none_of_it(
    tmp_path,
):
    source = tmp_path / "molds.f90"
    source.write_text(MOLDS)
    result = prepare(
        ResidentProject((source,), Selection(("molds::step",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    # MOLD takes the type and the shape of a; SOURCE takes its values as well.
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [("ALLOCATE(c, SOURCE = a)", ["a"])]


@pytest.mark.cuda
def test_an_allocation_after_the_shape_of_a_kept_array_leaves_it_on_the_device(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "molds.f90", tmp_path / "main.f90"
    module.write_text(MOLDS)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("molds::step",), minimum_nests=2)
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
    # a comes back for SOURCE, and b, which the device computes, for the print. c the host made itself, and the
    # device only reads it.
    assert (
        sum(
            line.startswith("FORT_SCOPED download ")
            for line in trace.splitlines()
        )
        == 2
    )
