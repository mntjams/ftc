"""MOVE_ALLOC moves the allocation of an array component as it moves that of an array: what is kept of it goes
with it, and what the receiving component held before is released first."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

FACES = """module faces
implicit none
type :: face
  real(8), allocatable :: flux(:), next(:)
end type
type(face) :: f
contains
subroutine smooth()
integer :: i
do i = 2, size(f % flux) - 1
  f % next(i) = 0.5d0 * (f % flux(i-1) + f % flux(i+1))
end do
end subroutine
subroutine swap()
real(8), allocatable :: tmp(:)
call move_alloc(f % flux, tmp)
call move_alloc(f % next, f % flux)
call move_alloc(from=tmp, to=f % next)
end subroutine
subroutine step()
call smooth()
call swap()
end subroutine
end module
"""

MAIN = """program main
use faces
implicit none
integer :: k, i
allocate(f % flux(48), f % next(48))
do i = 1, 48
  f % flux(i) = sin(0.3d0 * i)
end do
f % next = f % flux
!$fort enter
do k = 1, 5
  call step()
end do
!$fort leave
print '(2es25.17)', sum(f % flux), sum(f % next)
!$fort close
end program
"""


def test_moving_the_allocation_of_a_component_releases_only_what_the_receiving_one_held(
    tmp_path,
):
    source = tmp_path / "faces.f90"
    source.write_text(FACES)
    result = prepare(
        ResidentProject((source,), Selection(("faces::smooth", "faces::step"))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    text = (tmp_path / "prepared/sources/faces.f90").read_text()
    assert result["followed"] == ["faces::swap"]
    swap = text[text.index("subroutine swap") :]
    # The allocations change their names; the values on the device stay with them. What a receiving component
    # held before goes, and is released where the statement stands.
    assert "host_modify" not in swap
    assert "observe" not in swap
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [
        ("CALL move_alloc(f % next, f % flux)", ["f%flux"]),
        ("CALL move_alloc(from = tmp, to = f % next)", ["f%next"]),
    ]
    assert swap.index("call resident%release(f%flux)") < swap.index(
        "call move_alloc(f % next, f % flux)"
    )
    assert (
        "resident" not in swap[: swap.index("call move_alloc(f % flux, tmp)")]
    )


@pytest.mark.cuda
def test_moved_components_keep_their_values_on_the_device(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "faces.f90", tmp_path / "main.f90"
    module.write_text(FACES)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source),
        Selection(("faces::smooth", "faces::step"), minimum_nests=1),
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
    # Every step runs on the device: the swap hands nothing back.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 5
    )
