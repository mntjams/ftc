! Prints how many elements `driver` and `share` did not set right in an epoch.
program working
use work
implicit none
integer, parameter :: n = 500, m = 400
real(8), allocatable :: q(:,:), expected(:,:)
integer :: i, j
allocate(q(n,m), expected(n,m))
do j = 1, m
  do i = 1, n
    q(i,j) = i + 1000*j
  end do
end do
expected = 3*(q + 1)
expected(:,1) = 3*expected(:,1)
!$fort enter
call driver(q, m, n)
call share(q, m, n)
!$fort leave
print '(i0)', count(q /= expected)
!$fort close
end program
