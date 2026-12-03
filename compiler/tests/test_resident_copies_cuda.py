"""Arrays that calls would hand through copies, at run time: the resident build gives the native build's results.

Each step doubles an allocatable array through a procedure that hands its
dummy on to a CONTIGUOUS one (gfortran 11 copies it there even though it is
contiguous: the call finds it contiguous and hands it over through a
CONTIGUOUS pointer), doubles the columns of a section with a stride the same
way (a copy is made with any compiler: the call manages a temporary of its
own instead), and adds a section with a stride that an entry only reads (the
copy stands where the last one stood, and the domain must not take it for
that one).
"""

import os
import shutil
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain

pytestmark = pytest.mark.cuda

WORK = """module work
  implicit none
contains
  subroutine scale(x)
    real(8), contiguous, intent(inout) :: x(-1:, -1:)
    integer :: i, j
    do j = lbound(x, 2), ubound(x, 2)
      do i = lbound(x, 1), ubound(x, 1)
        x(i, j) = 2 * x(i, j)
      end do
    end do
  end subroutine
  subroutine middle(y)
    real(8), intent(inout) :: y(-1:, -1:)
    call scale(y)
  end subroutine
  subroutine strided(y)
    real(8), intent(inout) :: y(-1:, -1:)
    call scale(y)
  end subroutine
  subroutine spread(x, out)
    real(8), intent(in) :: x(6, 12)
    real(8), contiguous, intent(inout) :: out(:, :)
    integer :: i, j
    do j = 1, 12
      do i = 1, 6
        out(i, j) = out(i, j) + x(i, j)
      end do
    end do
  end subroutine
  subroutine step(a, b, c)
    real(8), contiguous, intent(inout) :: a(-1:, -1:), b(-1:, -1:), c(:, :)
    call middle(a)
    call strided(b(:, -1:10:2))
    call spread(a(-1:10:2, :), c)
  end subroutine
end module
"""

MAIN = """program main
  use work
  implicit none
  real(8), allocatable :: a(:, :), b(:, :), c(:, :)
  integer :: steps, i, j
  allocate(a(-1:10, -1:10), b(-1:10, -1:10), c(6, 12))
  do j = -1, 10
    do i = -1, 10
      a(i, j) = 1 + 0.01d0 * i + 0.001d0 * j
    end do
  end do
  b = a
  c = 0
  !$fort enter
  do steps = 1, 4
    call step(a, b, c)
  end do
  !$fort leave
  print '(3es24.16)', sum(a), sum(b), sum(c)
  !$fort close
end program
"""


@pytest.mark.parametrize(
    "compiler_name", [None, "gfortran-11"], ids=["default", "gfortran-11"]
)
def test_arrays_handed_through_copies_get_the_native_results(
    tmp_path, compiler_name
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    if compiler_name is not None:
        fortran = shutil.which(compiler_name)
        if fortran is None:
            pytest.skip(f"{compiler_name} unavailable")
    module, source = tmp_path / "work.f90", tmp_path / "main.f90"
    module.write_text(WORK)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("work::*",), minimum_nests=2)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    assert [
        (row["procedure"], row["text"], row.get("tested"))
        for row in prepared["copies"]
    ] == [
        ("work::middle", "CALL scale(y)", "is_contiguous(y)"),
        ("work::step", "CALL spread(a(- 1 : 10 : 2, :), c)", None),
        ("work::strided", "CALL scale(y)", "is_contiguous(y)"),
    ]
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
    results = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **variables},
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        for name, variables in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    assert [result.returncode for result in results] == [0, 0], results[
        0
    ].stderr[-4000:]
    assert results[0].stdout == results[1].stdout

    def events(name):
        return sum(
            line.startswith(f"FORT_SCOPED {name} ")
            for line in results[0].stderr.splitlines()
        )

    # The entries ran. Of the four steps' temporaries, the domain forgets those of the strided columns and of
    # the section, which entries bound; middle's call takes its pointer, which needs none.
    assert events("launch") + events("graph_kernel") > 0
    assert events("retire") == 2 * 4
