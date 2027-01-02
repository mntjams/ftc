module work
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
  subroutine double_columns(b)
    real(8), contiguous, intent(inout) :: b(-1:, -1:)
    call middle(b)
    call strided(b(:, -1:10:2))
  end subroutine
  subroutine add_rows(a, c)
    real(8), contiguous, intent(inout) :: a(-1:, -1:), c(:, :)
    call middle(a)
    call spread(a(-1:10:2, :), c)
  end subroutine
end module
