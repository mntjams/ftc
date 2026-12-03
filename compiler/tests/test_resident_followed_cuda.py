"""Host code that selected procedures call, at run time: it finds its arrays where its statements stand."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain

pytestmark = pytest.mark.cuda

# clear is host code that step calls with a part of the array the entries keep, and with all of it as a section.
SWEEPS = """module sweeps
implicit none
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
call relax(a)
call clear(a(1:2), 0.5d0)
call relax(a)
call clear(a(:), 1.5d0)
call relax(a)
end subroutine
subroutine clear(part, by)
real(8), intent(inout) :: part(:)
real(8), intent(in) :: by
part(1) = part(1) * by
part(size(part)) = part(size(part)) + by
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + 0.25d0 * (a(1) + a(size(a)))
enddo
end subroutine
end module
"""

MAIN = """program sweeping
use sweeps
implicit none
real(8), allocatable :: a(:)
integer :: i, n
allocate(a(64))
do i = 1, size(a)
a(i) = sin(0.3d0 * i)
end do
!$fort enter
do n = 1, 3
call step(a)
end do
!$fort leave
print '(es24.16)', sum(a), a(1), a(2), a(size(a))
!$fort close
end program
"""


def test_a_part_of_a_kept_array_that_followed_host_code_changes_is_the_hosts_for_the_call(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "sweeps.f90", tmp_path / "sweeping.f90"
    module.write_text(SWEEPS)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("sweeps::step", "sweeps::relax"))
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    # The main program runs in the stay it enters, and is looked at like a followed procedure.
    assert prepared["followed"] == ["$program::sweeping", "sweeps::clear"]
    found = {
        finding["text"]: finding["access"]
        for finding in prepared["audit"]
        if finding["procedure"] == "sweeps::step"
    }
    # The procedure asks for the array it is handed where its statements stand, so nothing can be held for the
    # host across the call that gives it a part: the array comes up to date before the call and is the host's
    # after it. All of the array, written as a section, is handed on like the array.
    assert found == {"CALL clear(a(1 : 2), 0.5D0)": "arrays"}
    binaries = build(
        prepared,
        tmp_path / "built",
        name="sweeping",
        programs={"sweeping": source},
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

    values, trace = run("sweeping", FORT_RUNTIME_TRACE="1")
    assert values == run("sweeping-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )


# A field of several components: one procedure takes a component at a time, another all of them, and host code
# reads all of them where only some may be kept.
COMPONENTS = """module components
implicit none
real(8), allocatable :: mask(:,:)
logical :: masked = .false.
contains
subroutine step(c)
real(8), contiguous, intent(inout) :: c(:,:,:)
integer :: m
do m = 1, size(c, 3)
call smooth(c(:,:,m))
end do
call scale(c)
call smooth(c(:,:,2))
call total(c)
end subroutine
subroutine smooth(a)
real(8), contiguous, intent(inout) :: a(:,:)
integer :: i, j
do j = 1, size(a, 2)
do i = 2, size(a, 1) - 1
a(i,j) = 0.5d0 * a(i,j) + 0.25d0 * (a(1,j) + a(size(a, 1),j))
end do
end do
end subroutine
subroutine scale(c)
real(8), contiguous, intent(inout) :: c(:,:,:)
integer :: i, j, m
do m = 1, size(c, 3)
do j = 1, size(c, 2)
do i = 1, size(c, 1)
c(i,j,m) = c(i,j,m) * (1 + 0.1d0 * m)
if (masked) c(i,j,m) = c(i,j,m) * mask(i,j)
end do
end do
end do
end subroutine
subroutine total(c)
real(8), intent(in) :: c(:,:,:)
print '(es24.16)', sum(c)
end subroutine
end module
"""

FIELDS = """program fields
use components
implicit none
real(8), allocatable :: c(:,:,:)
integer :: i, j, m, n
allocate(c(32, 8, 3))
do m = 1, 3
do j = 1, 8
do i = 1, 32
c(i,j,m) = sin(0.3d0 * i + j) + m
end do
end do
end do
!$fort enter
do n = 1, 2
call step(c)
end do
!$fort leave
print '(es24.16)', sum(c), c(5,5,1), c(5,5,2), c(5,5,3)
!$fort close
end program
"""


def test_an_array_that_is_bound_whole_and_part_by_part_is_kept_as_it_was_bound_last(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "components.f90", tmp_path / "fields.f90"
    module.write_text(COMPONENTS)
    source.write_text(FIELDS)
    project = ResidentProject(
        (module, source),
        Selection(
            ("components::step", "components::smooth", "components::scale")
        ),
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    summary = prepared["selection"]
    assert summary["rejected"] == []
    binaries = build(
        prepared,
        tmp_path / "built",
        name="fields",
        programs={"fields": source},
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

    values, trace = run("fields", FORT_RUNTIME_TRACE="1")
    # The sum that host code prints in every step is of all components, of which the last smoothing kept one.
    assert values == run("fields-native")[0]
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    # Every nest ran on the device: four smoothings and a scaling in each of the two steps. The mask is not
    # allocated, and one element stands for it.
    assert launches == 2 * 5
    # Each of the two places said once that it took the array from the other.
    assert (
        trace.count(
            "Resident array is kept on the device anew as it is bound at components::smooth::a"
        )
        == 1
    )
    assert (
        trace.count(
            "Resident array is kept on the device anew as it is bound at components::scale::c"
        )
        == 1
    )
    assert "cannot be kept" not in trace
