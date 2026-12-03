"""An entry runs on the device where what it was compiled for holds when it is called, and the host runs the rest."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain

pytestmark = pytest.mark.cuda

MODULE = """module levels
integer :: n
contains
subroutine blend(u, to, from)
real(8), contiguous, intent(inout) :: u(0:,0:,:)
integer, intent(in) :: to, from
integer :: i, j
do j = 1, n
do i = 1, n
u(i,j,to) = 0.5d0 * u(i,j,to) + 0.125d0 * (u(i-1,j,from) + u(i+1,j,from) + u(i,j-1,from) + u(i,j+1,from))
enddo
enddo
end subroutine
subroutine double(v)
real(8), intent(inout) :: v(:)
integer :: i
do i = 1, size(v)
v(i) = 2 * v(i)
enddo
end subroutine
end module
"""

MAIN = """
program march
  use levels
  implicit none
  real(8), allocatable :: u(:,:,:), line(:)
  integer :: step, i, j, old, new
  n = 40
  allocate(u(0:n+1, 0:n+1, 2), line(n))
  line = 1
  do j = 0, n+1
    do i = 0, n+1
      u(i,j,1) = sin(0.2d0*i) * cos(0.1d0*j)
      u(i,j,2) = 0
    end do
  end do
  old = 1
  new = 2
  !$fort enter
  do step = 1, 6
    call blend(u, new, old)
    old = new
    new = 3 - old
  end do
  ! One level blended with itself: every point reads neighbours that the same nest changes.
  call blend(u, 1, 1)
  call blend(u, 2, 1)
  ! A whole array, every second element of it, a part of it, and nothing of it.
  call double(line)
  call double(line(1:n:2))
  call double(line(2:n-1))
  call double(line(1:0))
  ! The whole array again: what the host did to its parts is what the device goes on from.
  call double(line)
  !$fort leave
  print '(3es24.16)', sum(u(:,:,1)), sum(u(:,:,2)), sum(line)
  !$fort close
end program
"""


def test_the_entry_runs_for_the_values_it_was_compiled_for_and_the_host_for_the_others(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "levels.f90", tmp_path / "march.f90"
    module.write_text(MODULE)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("levels::*",), minimum_nests=2)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="march",
        programs={"march": source},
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

    output, trace = run("march", FORT_RUNTIME_TRACE="1")
    assert output == run("march-native")[0]
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    # Seven calls with two different levels run on the device; the one with equal levels runs on the host.
    # So does the doubling of a strided section, which the entry could only take for adjacent elements, and
    # every value comes back for it; of an empty section there is nothing to do. The array is doubled on the
    # device as a whole, then a part of it, then as a whole again.
    assert launches == 7 + 3
    # The whole array was bound while the domain kept the part: the part came back, which is said once.
    assert (
        trace.count(
            "Resident array is kept on the device anew as it is bound at levels::double::v"
        )
        == 1
    )
    assert "cannot be kept" not in trace
