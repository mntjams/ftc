module lists
type cell
  real(8) :: coef
end type
type point
  integer :: n
  type(cell), allocatable :: ip(:)
end type
type(point) :: pts(10)
contains
subroutine scale(k)
  integer, intent(in) :: k
  integer :: i
  do i = 1, size(pts)
    pts(i)%n = pts(i)%n + 1
  end do
  do i = 1, size(pts(k)%ip)
    pts(k)%ip(i)%coef = pts(k)%ip(i)%coef * 2
  end do
end subroutine
subroutine drop(k)
  integer, intent(in) :: k
  deallocate(pts(k)%ip)
end subroutine
subroutine step()
  integer :: k
  call scale(2)
  do k = 1, 2
    print *, k
    call drop(k)
  end do
end subroutine
end module
