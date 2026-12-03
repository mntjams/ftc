"""The bit intrinsics and HYPOT: lowered as Fortran has them, and computed as GNU Fortran's code computes them."""

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.emission.common.c_family import render_expression
from compiler.frontend import lower_file
from compiler.ir import CompilationError, IntrinsicCall, ScalarType, walk_expr
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

ENTRY = """module bits
implicit none
contains
subroutine entry(a, r, d, n, m, x, y)
integer, intent(out) :: a(:)
real(4), intent(out) :: r(:)
real(8), intent(out) :: d(:)
integer, intent(in) :: n, m
real(4), intent(in) :: x
real(8), intent(in) :: y
{statement}
end subroutine
end module
"""


def call_in(tmp_path, statement):
    """The intrinsic call that the one statement of an entry lowers to."""
    source = tmp_path / "bits.f90"
    source.write_text(ENTRY.format(statement=statement))
    (assignment,) = lower_file(source, "entry").body.statements
    return next(
        node
        for node in walk_expr(assignment.value)
        if isinstance(node, IntrinsicCall) and node.name not in {"merge"}
    )


@pytest.mark.parametrize(
    ("statement", "name", "dtype"),
    [
        ("a(1) = merge(1, 0, btest(n, m))", "btest", ScalarType.LOGICAL),
        ("a(1) = merge(1, 0, btest(pos=31, i=n))", "btest", ScalarType.LOGICAL),
        ("a(1) = ibset(n, 31)", "ibset", ScalarType.INTEGER),
        ("a(1) = ibclr(n, 0)", "ibclr", ScalarType.INTEGER),
        ("a(1) = iand(n, m)", "iand", ScalarType.INTEGER),
        ("a(1) = ior(n, 12)", "ior", ScalarType.INTEGER),
        ("a(1) = ieor(n, m)", "ieor", ScalarType.INTEGER),
        ("a(1) = not(n)", "not", ScalarType.INTEGER),
        ("a(1) = ishft(n, -32)", "ishft", ScalarType.INTEGER),
        ("a(1) = ishft(n, m)", "ishft", ScalarType.INTEGER),
        ("r(1) = hypot(x, 2 * x)", "hypot", ScalarType.REAL32),
        ("d(1) = hypot(y, y)", "hypot", ScalarType.REAL),
    ],
)
def test_bit_intrinsics_and_hypot_lower_to_calls_of_their_result_type(
    tmp_path, statement, name, dtype
):
    call = call_in(tmp_path, statement)
    assert (call.name, call.dtype) == (name, dtype)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        # Fortran allows a bit of a default INTEGER at the positions 0..31, and a shift by at most 32 places.
        (
            "a(1) = merge(1, 0, btest(n, 32))",
            "BTEST bit position 32 is outside 0..31",
        ),
        ("a(1) = ibset(n, -1)", "IBSET bit position -1 is outside 0..31"),
        ("a(1) = ibclr(n, 16 * 2)", "IBCLR bit position 32 is outside 0..31"),
        ("a(1) = ishft(n, 33)", "ISHFT shift 33 is outside -32..32"),
        ("a(1) = ishft(n, -33)", "ISHFT shift -33 is outside -32..32"),
        # The bits are those of INTEGER values; HYPOT takes REAL values of one kind.
        (
            "a(1) = merge(1, 0, btest(x, 1))",
            "invalid argument types for intrinsic BTEST",
        ),
        ("a(1) = iand(n, x)", "invalid argument types for intrinsic IAND"),
        ("r(1) = hypot(x, y)", "invalid argument types for intrinsic HYPOT"),
        ("r(1) = hypot(n, n)", "invalid argument types for intrinsic HYPOT"),
        # Of the family, these are not supported.
        ("a(1) = ibits(n, 0, 2)", "unsupported intrinsic ibits"),
        ("a(1) = ishftc(n, 2)", "unsupported intrinsic ishftc"),
    ],
)
def test_what_fortran_does_not_allow_or_the_compiler_does_not_take_is_refused(
    tmp_path, statement, message
):
    source = tmp_path / "bits.f90"
    source.write_text(ENTRY.format(statement=statement))
    with pytest.raises(CompilationError, match=message):
        lower_file(source, "entry")


@pytest.mark.parametrize(
    ("statement", "rendered"),
    [
        (
            "a(1) = merge(1, 0, btest(n, m))",
            "::generated_kernels::numeric::btest(fort_v3_n, fort_v4_m)",
        ),
        (
            "a(1) = not(n)",
            "::generated_kernels::numeric::complement(fort_v3_n)",
        ),
        (
            "a(1) = ishft(n, m)",
            "::generated_kernels::numeric::ishft(fort_v3_n, fort_v4_m)",
        ),
        ("r(1) = hypot(x, x)", "::hypotf(fort_v5_x, fort_v5_x)"),
        ("d(1) = hypot(y, y)", "::hypot(fort_v6_y, fort_v6_y)"),
    ],
)
def test_the_bits_are_the_runtime_helpers_and_hypot_is_the_math_library_s(
    tmp_path, statement, rendered
):
    # HYPOT is the library's hypot, which does not overflow where the squares of the arguments would.
    assert render_expression(call_in(tmp_path, statement)) == rendered


BITS_CPP = """#include <cstdio>
#define CUDA_CALLABLE
{numeric}
int main() {{
    using namespace generated_kernels::numeric;
    int i, p;
    while (std::scanf("%d %d", &i, &p) == 2) {{
        std::printf("%d %d %d %d %d %d %d %d\\n", btest(i, p) ? 1 : 0, ibset(i, p), ibclr(i, p), ishft(i, p),
                    iand(i, p), ior(i, p), ieor(i, p), complement(i));
    }}
    const float x = 3e20f;
    const double y = 3e300;
    std::printf("%.9e %.17e\\n", ::hypotf(x, 4 * x / 3), ::hypot(y, 4 * y / 3));
}}
"""
BITS_F90 = """program bits
implicit none
integer :: i, p, status
real(4) :: x
real(8) :: y
do
  read(*, *, iostat=status) i, p
  if (status /= 0) exit
  print '(i0,7(1x,i0))', merge(1, 0, btest(i, p)), ibset(i, p), ibclr(i, p), ishft(i, p), iand(i, p), ior(i, p), &
    ieor(i, p), not(i)
end do
x = 3e20
y = 3d300
print '(es16.9e2,1x,es24.17e3)', hypot(x, 4 * x / 3), hypot(y, 4 * y / 3)
end program
"""


@pytest.mark.native
def test_the_runtime_bits_are_gnu_fortran_s_also_beyond_the_allowed_positions(
    tmp_path,
):
    compiler, fortran = shutil.which("g++"), fortran_compiler()
    if compiler is None or fortran is None:
        pytest.skip("Native capability unavailable: g++ and gfortran")
    numeric = (
        Path(__file__).parents[1] / "runtime" / "numeric.hpp"
    ).read_text()
    (tmp_path / "bits.cpp").write_text(BITS_CPP.format(numeric=numeric))
    (tmp_path / "bits.f90").write_text(BITS_F90)
    builds = (
        [compiler, "-std=c++17", "-O2", "bits.cpp", "-o", "cpp"],
        [fortran, "-O2", "bits.f90", "-o", "f90"],
    )
    for command in builds:
        built = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, timeout=120
        )
        assert built.returncode == 0, built.stdout + built.stderr
    # Positions and shifts within what Fortran allows, and beyond: GNU Fortran's code takes a bit position modulo
    # 32, and a shift of 32 places or more leaves no bit.
    values = (-5, 0, 1, 12, 2147483647, -2147483648)
    places = (0, 1, 5, 31, 32, 33, 40, 64, -1, -5, -31, -32, -33)
    pairs = "".join(
        f"{value} {place}\n" for value in values for place in places
    )
    results = [
        subprocess.run(
            [f"./{name}"],
            cwd=tmp_path,
            input=pairs,
            text=True,
            capture_output=True,
            timeout=30,
        )
        for name in ("cpp", "f90")
    ]
    assert all(result.returncode == 0 for result in results), [
        result.stderr for result in results
    ]
    cpp, f90 = (result.stdout.splitlines() for result in results)
    assert cpp[:-1] == f90[:-1]
    # HYPOT has no overflow where the squares of its arguments would have one.
    hypots = [float(value) for value in cpp[-1].split()]
    assert hypots == [float(value) for value in f90[-1].split()]
    assert hypots == pytest.approx([5e20, 5e300], rel=1e-6)


FILTERS = """module filters
  implicit none
  integer, parameter :: knd = kind(1.0)
  integer :: Btype(6) = 0
contains

  logical function OpenBoundary(b)
    integer, intent(in) :: b
    OpenBoundary = b == 1
  end function

  subroutine Filter3ord(U, Utype, dir, elig)
    real(knd), dimension(-2:,-2:,-2:), intent(inout)  :: U
    integer, dimension(-2:,-2:,-2:), intent(in)  :: Utype
    integer, intent(in) :: dir
    real(knd), dimension(-2:,-2:,-2:), intent(in), optional :: elig
    real(knd), parameter :: w1 = 9._knd/32, w3 = -1._knd/32
    integer :: i, j, k, n(3)
    logical :: open_lo, open_hi
    real(knd) :: tmp(-2:ubound(U,dir))
    logical :: act(-2:ubound(U,dir)), el(-2:ubound(U,dir))

    n = ubound(U) - 3
    open_lo = OpenBoundary(Btype(2*dir-1))
    open_hi = OpenBoundary(Btype(2*dir))
    if (dir==1) then
      !$omp parallel do private(i, j, k, tmp, act, el) schedule(runtime)
      do k = 1, n(3)
       do j = 1, n(2)
         tmp = U(:,j,k)
         act = Utype(:,j,k) <= 0
         el = .true.
         if (present(elig)) el = btest(nint(elig(:,j,k)), dir-1)
         call FilterLine(U(:,j,k), tmp, act, el)
       end do
      end do
      !$omp end parallel do
    else
      !$omp parallel do private(i, j, k, tmp, act, el) schedule(runtime)
      do j = 1, n(2)
       do i = 1, n(1)
         tmp = U(i,j,:)
         act = Utype(i,j,:) <= 0
         el = .true.
         if (present(elig)) el = btest(nint(elig(i,j,:)), dir-1)
         call FilterLine(U(i,j,:), tmp, act, el)
       end do
      end do
      !$omp end parallel do
    end if

  contains

    subroutine FilterLine(line, tmp, act, el)
      real(knd), intent(inout) :: line(-2:)
      real(knd), intent(in) :: tmp(-2:)
      logical, intent(inout) :: act(-2:)
      logical, intent(in) :: el(-2:)
      integer :: m
      real(knd) :: d

      if (.not. open_lo) act(-2:0) = .false.
      if (.not. open_hi) act(n(dir)+1:) = .false.
      do m = 1, n(dir)
        if (.not. act(m) .or. .not. el(m)) cycle
        d = 0
        if (act(m-1)) then
          if (el(m-1)) d = d + w1 * (tmp(m-1) - tmp(m))
          if (act(m-2) .and. act(m-3) .and. el(m-3)) d = d + w3 * (tmp(m-3) - tmp(m))
        end if
        if (act(m+1)) then
          if (el(m+1)) d = d + w1 * (tmp(m+1) - tmp(m))
          if (act(m+2) .and. act(m+3) .and. el(m+3)) d = d + w3 * (tmp(m+3) - tmp(m))
        end if
        line(m) = tmp(m) + d
      end do
    end subroutine FilterLine

  end subroutine Filter3ord

  subroutine FilterEligibility(E, T)
    real(knd), dimension(-2:,-2:,-2:), intent(out) :: E
    integer, dimension(-2:,-2:,-2:), intent(in) :: T
    integer :: i, j, k, d, m, c, bits, n(3), lo(3), hi(3), q(3)
    logical :: open_lo(3), open_hi(3), full

    n = ubound(E) - 3
    do d = 1, 3
      open_lo(d) = OpenBoundary(Btype(2*d-1))
      open_hi(d) = OpenBoundary(Btype(2*d))
    end do
    lo = merge(-2, 1, open_lo)
    hi = merge(n + 3, n, open_hi)

    E = 0
    !$omp parallel do private(i, j, k, d, m, c, bits, q, full) schedule(runtime)
    do k = 1, n(3)
      do j = 1, n(2)
        do i = 1, n(1)
          bits = 0
          do d = 1, 3
            full = .true.
            q = [i, j, k]
            c = q(d)
            do m = c - 3, c + 3
              q(d) = m
              if (m < lo(d) .or. m > hi(d)) then
                full = .false.
              else if (T(q(1),q(2),q(3)) > 0) then
                full = .false.
              end if
            end do
            if (full) bits = ibset(bits, d-1)
          end do
          E(i,j,k) = bits
        end do
      end do
    end do
    !$omp end parallel do
  end subroutine FilterEligibility
end module filters
"""


def test_the_nests_of_elmm_s_filter_eligibility_become_entries(tmp_path):
    # Filter3ord's lines that only filter between points of the complete stencil (BTEST of the eligibility) and
    # FilterEligibility's points (IBSET), as at ELMM's revision fb4342d.
    source = tmp_path / "filters.f90"
    source.write_text(FILTERS)
    selection = Selection(
        ("filters::filter3ord", "filters::filtereligibility"),
        inline=("Filter3ord::FilterLine",),
    )
    prepared = prepare(
        ResidentProject((source,), selection),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    entries = [
        (Path(entry) / "shared_entry.cu").read_text()
        for entry in prepared["entries"]
    ]
    assert sum("numeric::btest(" in entry for entry in entries) == 2
    assert sum("numeric::ibset(" in entry for entry in entries) == 1
    # The loop that asks which boundaries are open stays: its LOGICAL arrays are the procedure's, which the host
    # reads after it.
    assert [
        (item["procedure"], item["reason"])
        for item in prepared["selection"]["rejected"]
    ] == [
        (
            "filters::filtereligibility",
            "unsupported inline private array type: filters::filtereligibility::open_hi",
        )
    ]
