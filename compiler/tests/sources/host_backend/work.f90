! One Routine for each kind of launch, check and Host access.
module work
implicit none
contains

! A plain Nest.
subroutine raise(a)
real(8), intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
  a(i) = a(i) + 1
end do
end subroutine

! Two Nests that one launch runs.
subroutine lower(a, b)
real(8), intent(inout) :: a(:), b(:)
integer :: i
do i = 1, size(a)
  a(i) = a(i) - 3
end do
do i = 1, size(b)
  b(i) = b(i) - 4
end do
end subroutine

! A sequential loop in the kernel, which checks its step.
subroutine climb(a, step)
real(8), intent(inout) :: a(:)
integer, intent(in) :: step
integer :: i, k
do i = 1, size(a)
  do k = 1, 10, step
    a(i) = a(i) + k
  end do
end do
end subroutine

! The values of `points` must be distinct, which the host checks.
subroutine scatter(v, points)
real(8), intent(inout) :: v(:)
integer, intent(in) :: points(:)
integer :: i
do i = 1, size(points)
  v(points(i)) = i
end do
end subroutine

! Between two Entries, the host reads `a` and changes `b`.
subroutine wrap(a, b)
real(8), intent(inout) :: a(:), b(:)
integer :: i
do i = 1, size(a)
  a(i) = 2 * a(i)
  b(i) = b(i) + 1
end do
b(1) = a(size(a))
do i = 1, size(a)
  a(i) = a(i) + b(i)
end do
end subroutine

! Partial results of the kernel, which the host adds up.
subroutine total(a, s)
real(8), intent(in) :: a(:)
real(8), intent(inout) :: s
integer :: i
!$fort reduction(+: s) private(i)
do i = 1, size(a)
  s = s + a(i)
end do
end subroutine
end module
