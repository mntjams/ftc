! Threads of `apply_all` run the internal routine that `outer` hands it.
module nested
implicit none
contains
subroutine outer(q, m, n)
integer, intent(in) :: m, n
real(8), contiguous, intent(inout) :: q(:,:)
integer :: i, j
!$omp parallel do
do j = 1, m
  do i = 1, n
    q(i,j) = q(i,j) + 1
  end do
end do
call apply_all(inner, m)
contains
subroutine inner(j)
integer, intent(in) :: j
integer :: i
!$omp simd
do i = 1, n
  q(i,j) = 2*q(i,j)
end do
end subroutine
end subroutine
subroutine apply_all(work, m)
interface
subroutine work(j)
integer, intent(in) :: j
end subroutine
end interface
integer, intent(in) :: m
integer :: j
!$omp parallel do
do j = 1, m
  call work(j)
end do
end subroutine
end module
