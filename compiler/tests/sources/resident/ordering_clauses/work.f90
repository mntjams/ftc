! One thread runs the loops of `tiles`, `scalar_sum` and `array_sum` in order,
! which each of them relies on. `free_tiles` lets its tiles run in any order.
module work
  implicit none
contains
  subroutine tiles(x, n)
    integer, intent(in) :: n
    real(8), intent(inout), contiguous :: x(0:,0:)
    integer :: i, j, bi, bj
    !$omp parallel do private(i,j,bi,bj) collapse(2) num_threads(1)
    do bj = 1, n, 4
      do bi = 1, n, 4
        do j = bj, min(bj+4-1, n)
          do i = bi, min(bi+4-1, n)
            x(i,j) = 0.5d0*(x(i,j) + x(i+1,j-1))
          end do
        end do
      end do
    end do
  end subroutine

  subroutine scalar_sum(x, y, n)
    integer, intent(in) :: n
    real(8), intent(in), contiguous :: x(0:,0:)
    real(8), intent(inout), contiguous :: y(0:,0:)
    integer :: i, j
    real(8) :: t
    !$omp parallel do private(i,j,t) num_threads(1)
    do j = 1, n
      do i = 1, n
        if (i == 1 .and. j == 1) t = 0
        t = t + x(i,j)
        y(i,j) = t
      end do
    end do
  end subroutine

  subroutine array_sum(x, y, n)
    integer, intent(in) :: n
    real(8), intent(in), contiguous :: x(0:,0:)
    real(8), intent(inout), contiguous :: y(0:,0:)
    integer :: i, j
    real(8) :: f(n)
    !$omp parallel do private(i,j,f) num_threads(1)
    do j = 1, n
      do i = 1, n
        if (i == 1 .and. j == 1) f = 0
        f(mod(i,3)+1) = f(mod(i,3)+1) + x(i,j)
        y(i,j) = f(1) + f(2) + f(3)
      end do
    end do
  end subroutine

  subroutine free_tiles(x, y, n)
    integer, intent(in) :: n
    real(8), intent(in), contiguous :: x(0:,0:)
    real(8), intent(inout), contiguous :: y(0:,0:)
    integer :: i, j, bi, bj
    !$omp parallel do private(i,j,bi,bj) collapse(2)
    do bj = 1, n, 4
      do bi = 1, n, 4
        do j = bj, min(bj+4-1, n)
          do i = bi, min(bi+4-1, n)
            y(i,j) = 0.5d0*(x(i,j) + x(i+1,j-1))
          end do
        end do
      end do
    end do
  end subroutine
end module
