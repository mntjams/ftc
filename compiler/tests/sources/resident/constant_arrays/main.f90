program main
use masks, only: smooth
implicit none
integer, parameter :: n = 7, m = 9
real(8), allocatable :: u(:, :), t(:, :)
integer :: i, j, pass
allocate(u(0:m, n), t(0:m, n))
do j = 1, n
  do i = 0, m
    u(i, j) = 0.25d0 * i + j
    t(i, j) = mod(3 * i + 5 * j, 7) - 2
  end do
end do
!$fort enter
do pass = 1, 4
  call smooth(u, t, n, m, mod(pass, 2) == 1)
end do
!$fort leave
print '(5es24.16)', u
!$fort close
end program
