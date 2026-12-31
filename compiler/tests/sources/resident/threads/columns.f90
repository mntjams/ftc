! Each call triples a column.
module columns
implicit none
contains
subroutine column(q, n)
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
real(8) :: f(n)
integer :: k
do k = 1, n
  f(k) = 2*q(k)
end do
do k = 1, n
  q(k) = q(k) + f(k)
end do
end subroutine
subroutine through(q, n)
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
call column(q, n)
end subroutine
end module
