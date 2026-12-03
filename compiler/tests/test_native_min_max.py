"""What an entry is given for MIN and MAX of more than two operands rests on how the native compiler takes them."""

import subprocess

import pytest

from compiler.tests.resident_application_support import required_fortran

# Every combination of zero of either sign, finite values, NaN and the infinities.
PROGRAM = """module ops
contains
  function min3(a, b, c) result(r)
    real(8), intent(in) :: a, b, c
    real(8) :: r
    r = min(a, b, c)
  end function
  function fold3(a, b, c) result(r)
    real(8), intent(in) :: a, b, c
    real(8) :: r
    r = min(min(a, b), c)
  end function
  function max4(a, b, c, d) result(r)
    real(4), intent(in) :: a, b, c, d
    real(4) :: r
    r = max(a, b, c, d)
  end function
  function foldmax4(a, b, c, d) result(r)
    real(4), intent(in) :: a, b, c, d
    real(4) :: r
    r = max(max(max(a, b), c), d)
  end function
end module
program p
  use ops
  use, intrinsic :: ieee_arithmetic
  implicit none
  real(8) :: v(7)
  real(4) :: w(7)
  integer :: i, j, k, l, bad
  v = [0d0, -0d0, 1d0, -2.5d0, ieee_value(1d0, ieee_quiet_nan), ieee_value(1d0, ieee_positive_inf), ieee_value(1d0, ieee_negative_inf)]
  w = real(v, 4)
  bad = 0
  do i = 1, 7; do j = 1, 7; do k = 1, 7
    if (transfer(min3(v(i), v(j), v(k)), 1_8) /= transfer(fold3(v(i), v(j), v(k)), 1_8)) bad = bad + 1
    do l = 1, 7
      if (transfer(max4(w(i), w(j), w(k), w(l)), 1_4) /= transfer(foldmax4(w(i), w(j), w(k), w(l)), 1_4)) bad = bad + 1
    end do
  end do; end do; end do
  print *, 'differing', bad
end program
"""


@pytest.mark.parametrize(
    "options", [["-O0"], ["-O3"], ["-O3", "-ffp-contract=off", "-fopenmp"]]
)
def test_the_native_compiler_takes_the_operands_of_min_and_max_one_after_another(
    tmp_path, options
):
    (tmp_path / "fold.f90").write_text(PROGRAM)
    subprocess.run(
        [
            required_fortran(),
            *options,
            "-ffree-line-length-none",
            "fold.f90",
            "-o",
            "fold",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        ["./fold"], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    # MIN(a, b, c) has the bits of MIN(MIN(a, b), c), which is the form an entry computes.
    assert result.stdout.split() == ["differing", "0"]
