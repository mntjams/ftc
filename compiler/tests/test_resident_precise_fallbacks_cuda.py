"""Host code that runs between entries, at run time: the native results, and no publication of every value.

An entry that declines every call (its index values repeat) runs its
statements on the host between entries that keep their arrays; a host
statement changes a field of the elements of an array of derived type between
entries that bind the field; a loop that control may leave changes an array
between entries that keep it. Each gets the arrays it touches and nothing
else: where nothing is let go, the device allocates no more for many steps
than for a few.
"""

import os
import subprocess
from pathlib import Path

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain

pytestmark = pytest.mark.cuda

DECLINING = """module work
  implicit none
  integer :: n
contains
  subroutine step(a, b, idx)
    real(8), contiguous, intent(inout) :: a(:), b(:)
    integer, contiguous, intent(in) :: idx(:)
    integer :: i
    do i = 1, n
      a(i) = a(i) + 1
    end do
    n = n + 0
    do i = 1, n
      b(idx(i)) = b(idx(i)) + a(i)
    end do
    n = n + 0
    do i = 1, n
      a(i) = 0.5d0 * a(i) + 0.01d0 * b(i)
    end do
  end subroutine
end module
"""

FIELDS = """module work
  implicit none
  integer :: n
  type point
    real(8) :: x, w
  end type
  type(point), allocatable :: pts(:)
contains
  subroutine step(a, b, idx)
    real(8), contiguous, intent(inout) :: a(:), b(:)
    integer, contiguous, intent(in) :: idx(:)
    integer :: i
    do i = 1, size(pts)
      pts(i)%x = pts(i)%x + pts(i)%w
    end do
    pts(2)%x = 3 * pts(2)%x
    do i = 1, size(pts)
      pts(i)%w = 0.5d0 * pts(i)%w + 0.1d0 * pts(i)%x
    end do
    a(1) = a(1) + sum(b(idx(1:1)))
  end subroutine
end module
"""

LEAVING = """module work
  implicit none
  integer :: n
contains
  subroutine step(a, b, idx)
    real(8), contiguous, intent(inout) :: a(:), b(:)
    integer, contiguous, intent(in) :: idx(:)
    integer :: i
    do i = 1, n
      a(i) = a(i) + b(i)
    end do
    n = n + 0
    do i = 1, n
      a(i) = 0.5d0 * a(i)
      if (a(i) > 1d30) stop 'too large'
    end do
    n = n + 0
    do i = 1, n
      b(i) = b(i) + 0.1d0 * a(i)
    end do
  end subroutine
end module
"""

MAIN = """program main
  use work
  implicit none
  real(8), allocatable :: a(:), b(:)
  integer, allocatable :: idx(:)
  integer :: steps, s, i
  character(32) :: argument
  call get_command_argument(1, argument)
  read(argument, *) steps
  n = 64
  allocate(a(n), b(n), idx(n))
  do i = 1, n
    a(i) = sin(0.1d0 * i)
    b(i) = cos(0.2d0 * i)
    idx(i) = 1 + mod(i, 7)
  end do
  {setup}
  !$fort enter
  do s = 1, steps
    call step(a, b, idx)
  end do
  !$fort leave
  print '(2es24.16)', sum(a), sum(b)
  {report}
  !$fort close
end program
"""

CASES = {
    "declining": (DECLINING, "", ""),
    "fields": (
        FIELDS,
        "allocate(pts(n))\n  do i = 1, n\n    pts(i)%x = i\n    pts(i)%w = 1d0 / i\n  end do",
        "print '(2es24.16)', sum(pts%x), sum(pts%w)",
    ),
    "leaving": (LEAVING, "", ""),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_host_code_between_entries_takes_what_it_touches(tmp_path, case):
    nvcc, host, fortran, architecture = cuda_toolchain()
    work, setup, report = CASES[case]
    module, source = tmp_path / "work.f90", tmp_path / "main.f90"
    module.write_text(work)
    source.write_text(
        MAIN.replace("{setup}", setup).replace("{report}", report)
    )
    prepared = prepare(
        ResidentProject((module, source), Selection(("work::step",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not any(
        "publish" in Path(row["resident"]).read_text()
        for row in prepared["sources"]
        if row["changed"]
    )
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

    def run(name, steps, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name]), str(steps)],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    def events(trace, name):
        return sum(
            line.startswith(f"FORT_SCOPED {name} ")
            for line in trace.splitlines()
        )

    few, short = run("main", 3, FORT_RUNTIME_TRACE="1")
    many, long = run("main", 12, FORT_RUNTIME_TRACE="1")
    assert few == run("main-native", 3)[0]
    assert many == run("main-native", 12)[0]
    assert events(long, "launch") + events(long, "graph_kernel") > 0
    if case != "fields":
        # Nothing is let go between the steps: the arrays keep their device storage.
        assert events(short, "allocate") == events(long, "allocate")
