"""A nest written in tiles without an OpenMP directive becomes one entry over its points, while its tiles cover them."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

TILED = """module tiled
implicit none
integer :: tn = 8
contains
subroutine differences(u, du, n)
integer, intent(in) :: n
real(8), contiguous, intent(in) :: u(0:,0:)
real(8), contiguous, intent(inout) :: du(:,:)
integer :: i, j, bi, bj
do bj = 1, n, tn
do bi = 1, n, tn
do j = bj, min(bj+tn-1, n)
do i = bi, min(bi+tn-1, n)
du(i,j) = u(i+1,j) - u(i-1,j) + u(i,j+1)
end do
end do
end do
end do
end subroutine
end module
"""

MAIN = """program run
use tiled
implicit none
integer, parameter :: n = 30
real(8), allocatable :: u(:,:), du(:,:), dv(:,:)
integer :: i, j
allocate(u(0:n+1,0:n+1), du(n,n), dv(n,n))
do j = 0, n + 1
  do i = 0, n + 1
    u(i,j) = sin(0.1d0 * i) + cos(0.2d0 * j)
  end do
end do
du = -1
dv = -1
!$fort enter
call differences(u, du, n)
! A step that is not positive gives the tiles no iteration: the joined loop would have some.
tn = -4
call differences(u, dv, n)
!$fort leave
print '(2es25.17)', sum(du), sum(dv)
!$fort close
end program
"""


def test_a_tiled_nest_without_a_directive_is_one_entry_that_runs_only_while_its_tiles_cover_the_points(
    tmp_path,
):
    source = tmp_path / "tiled.f90"
    source.write_text(TILED)
    prepared = prepare(
        ResidentProject((source,), Selection(("tiled::differences",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    text = (tmp_path / "prepared/sources/tiled.f90").read_text()
    # A step that is not positive, or a last tile whose end is no INTEGER, leaves the nest to its original
    # statements rather than stopping a program that is right.
    assert "fort_resident = int(tn,kind=c_int64_t) > 0_c_int64_t\n" in text
    assert "error stop" not in text


@pytest.mark.cuda
def test_a_tiled_nest_runs_on_the_device_and_its_original_statements_where_the_step_is_not_positive(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "tiled.f90", tmp_path / "run.f90"
    module.write_text(TILED)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("tiled::differences",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="run",
        programs={"run": source},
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

    output, trace = run("run", FORT_RUNTIME_TRACE="1")
    assert output == run("run-native")[0]
    # The first call runs on the device; the second, with no tile to run, runs the original statements.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 1
    )
