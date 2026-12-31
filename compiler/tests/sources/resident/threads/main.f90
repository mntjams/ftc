! Prints how many elements three sweeps in an epoch did not triple each time.
program main
use sweeps
implicit none
integer, parameter :: n = 500, m = 400, calls = 3
real(8), allocatable :: q(:,:), expected(:,:)
integer :: i, j, call
allocate(q(n,m), expected(n,m))
do j = 1, m
  do i = 1, n
    q(i,j) = i + 1000*j
  end do
end do
expected = q * 3d0**calls
!$fort enter
do call = 1, calls
  call sweep(q, m, n)
end do
!$fort leave
print '(i0)', count(q /= expected)
!$fort close
end program
