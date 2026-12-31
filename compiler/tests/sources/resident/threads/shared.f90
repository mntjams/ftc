! Each call triples a column with the threads of the caller's team.
module columns
implicit none
contains
subroutine column(q, n)
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
integer :: k
!$omp do
do k = 1, n
  q(k) = 3*q(k)
end do
!$omp end do
end subroutine
end module
