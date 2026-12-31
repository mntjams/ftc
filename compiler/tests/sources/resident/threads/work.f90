! `driver` and the threads of `share` triple the columns of an array.
module work
use columns
implicit none
contains
subroutine driver(q, m, n)
integer, intent(in) :: m, n
real(8), contiguous, intent(inout) :: q(:,:)
integer :: i, j
do j = 1, m
  do i = 1, n
    q(i,j) = q(i,j) + 1
  end do
end do
call column(q(:,1), n)
end subroutine
subroutine share(q, m, n)
integer, intent(in) :: m, n
real(8), contiguous, intent(inout) :: q(:,:)
integer :: j
!$omp parallel do
do j = 1, m
  call column(q(:,j), n)
end do
end subroutine
end module
