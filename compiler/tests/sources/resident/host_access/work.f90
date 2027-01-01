module work
  implicit none
contains
  subroutine gpu_double(x)
    real(8), intent(inout) :: x(:)
    integer :: i
    do i = 1, size(x)
      x(i) = 2 * x(i)
    end do
  end subroutine
  subroutine gpu_scale(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(n)
    integer :: i
    do i = 1, n
      x(i) = 2 * x(i)
    end do
  end subroutine
  subroutine gpu_add(x, t)
    real(8), intent(inout) :: x(:)
    real(8), intent(in) :: t(:)
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + t(i)
    end do
  end subroutine
end module
