"""A host statement whose calls come to entries keeps the values on the device where all it does with the arrays
entries keep is read them, or hand them whole to procedures that see to their own."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    required_fortran,
)

FLOW = """module flow
implicit none
real(8), allocatable :: u(:), w(:)
real(8) :: beta(3) = [0.5d0, 0.25d0, 0.125d0]
contains
subroutine axpy(y, x, a)
real(8), intent(inout) :: y(:)
real(8), intent(in) :: x(:)
real(8), intent(in) :: a
integer :: i
do i = 1, size(y)
  y(i) = y(i) + a * x(i)
end do
end subroutine
subroutine grow()
integer :: i
do i = 1, 3
  beta(i) = 2 * beta(i) + 1
end do
end subroutine
real(8) function total()
integer :: i
total = 0
!$fort reduction(+: total)
do i = 1, size(w)
  total = total + w(i)
end do
end function
! Host code that reaches an entry, and reads beta after it.
subroutine peek(k)
integer, intent(in) :: k
call axpy(u, w, 1d0)
w(1) = beta(k)
end subroutine
subroutine stage(k)
integer, intent(in) :: k
call grow()
call axpy(u, w, beta(k))
call peek(k)
w(2) = total()
end subroutine
end module
"""

MAIN = """program main
use flow
implicit none
integer :: k
allocate(u(64), w(64))
u = 1
w = 0.5d0
!$fort enter
do k = 1, 3
  call stage(k)
end do
!$fort leave
print '(3es25.17)', sum(u), sum(w), sum(beta)
!$fort close
end program
"""

SELECTED = ("flow::axpy", "flow::grow", "flow::total", "flow::stage")


def _audit(tmp_path, **options):
    source = tmp_path / "flow.f90"
    source.write_text(FLOW)
    prepared = prepare(
        ResidentProject((source,), Selection(SELECTED), **options),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    return {
        (item["procedure"], item["text"]): (item["access"], item["arrays"])
        for item in prepared["audit"]
    }


def test_a_function_referenced_without_arguments_is_a_call(tmp_path):
    audit = _audit(tmp_path)
    # total's entry needs w on the device, and the statement writes w once it returns: no hand-over of w to the
    # host covers that.
    assert audit["flow::stage", "w(2) = total()"] == ("leave", ["w"])


def test_an_array_a_statement_only_reads_comes_back_before_its_calls_and_the_stay_goes_on(
    tmp_path,
):
    audit = _audit(tmp_path)
    # beta(k) is read for the argument before axpy runs; u and w are axpy's.
    assert audit["flow::stage", "CALL axpy(u, w, beta(k))"] == (
        "arrays",
        ["beta"],
    )


def test_an_array_that_host_code_behind_a_call_reads_ends_the_stay(tmp_path):
    audit = _audit(tmp_path, follow=False)
    # peek reads beta after its entry ran, where the call cannot see when.
    assert audit["flow::stage", "CALL peek(k)"][0] == "leave"


@pytest.mark.cuda
def test_the_values_a_statement_reads_before_its_calls_are_the_newest(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "flow.f90", tmp_path / "main.f90"
    module.write_text(FLOW)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(SELECTED, minimum_nests=3)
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

    def run(name):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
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
        return result.stdout

    # grow changes beta on the device in every stage; the argument of the next call reads it on the host.
    assert run("main") == run("main-native")


PARTS = """module parts
implicit none
contains
subroutine double(v)
real(8), intent(inout) :: v(:)
integer :: i
do i = 1, size(v)
  v(i) = 2 * v(i)
end do
end subroutine
subroutine triple(v, n)
integer, intent(in) :: n
real(8), intent(inout) :: v(n)
integer :: i
do i = 1, n
  v(i) = 3 * v(i)
end do
end subroutine
subroutine run(line, n)
integer, intent(in) :: n
real(8), intent(inout) :: line(:)
call double(line)
call double(line(2:n-1))
call double(line(1:n:2))
call triple(line(2:n-1), n-2)
end subroutine
end module
"""


def test_a_section_that_a_dummy_of_assumed_shape_takes_where_it_stands_is_the_procedures(
    tmp_path,
):
    source = tmp_path / "parts.f90"
    source.write_text(PARTS)
    prepared = prepare(
        ResidentProject((source,), Selection(("parts::*",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    audit = {item["text"]: item["access"] for item in prepared["audit"]}
    # double's entry binds the part, or gives the values back first and runs its loop where it cannot: the
    # stay goes on. triple's dummy of explicit shape may get a copy of the section, made from host memory.
    assert audit == {"CALL triple(line(2 : n - 1), n - 2)": "leave"}


HELD = """module held
implicit none
type :: profile
  real(8), allocatable :: flux(:), other(:)
end type
type(profile) :: current
contains
subroutine double(v)
real(8), intent(inout) :: v(:)
integer :: i
do i = 1, size(v)
  v(i) = 2 * v(i)
end do
end subroutine
subroutine triple(v, n)
integer, intent(in) :: n
real(8), intent(inout) :: v(n)
integer :: i
do i = 1, n
  v(i) = 3 * v(i)
end do
end subroutine
! An entry of its own names the components.
subroutine smooth(n)
integer, intent(in) :: n
integer :: i
do i = 1, n
  current % other(i) = current % other(i) + 0.25d0 * current % flux(i)
end do
end subroutine
subroutine run(n)
integer, intent(in) :: n
call smooth(n)
call double(current % flux)
call double(current % flux(2:n-1))
call triple(current % other(2:n-1), n-2)
end subroutine
end module
"""

HELD_MAIN = """program main
use held
implicit none
integer :: k
allocate(current % flux(40), current % other(40))
current % flux = 1
current % other = 0.5d0
!$fort enter
do k = 1, 3
  call run(40)
end do
!$fort leave
print '(2es25.17)', sum(current % flux), sum(current % other)
!$fort close
end program
"""


def test_an_array_component_handed_whole_is_the_procedures(tmp_path):
    source = tmp_path / "held.f90"
    source.write_text(HELD)
    prepared = prepare(
        ResidentProject((source,), Selection(("held::*",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    audit = {item["text"]: item["access"] for item in prepared["audit"]}
    # A component of an object stands in memory as an array does: handed whole, or as a section that a dummy of
    # assumed shape takes where it stands, it is double's, as a whole array would be.
    assert audit == {"CALL triple(current % other(2 : n - 1), n - 2)": "leave"}


@pytest.mark.cuda
def test_an_array_component_handed_whole_keeps_its_newest_values(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "held.f90", tmp_path / "main.f90"
    module.write_text(HELD)
    source.write_text(HELD_MAIN)
    project = ResidentProject(
        (module, source), Selection(("held::*",), minimum_nests=1)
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

    def run(name):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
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
        return result.stdout

    assert run("main") == run("main-native")
