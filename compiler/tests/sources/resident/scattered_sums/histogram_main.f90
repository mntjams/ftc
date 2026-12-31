! Count cells that differ or, with the argument `shared`, that repeat.
! Every weight is a multiple of a quarter, so any order gives the same sums.
program histogram_main
use counts
implicit none
integer, parameter :: n = 700
integer, allocatable :: hist(:)
real(8), allocatable :: weights(:), sums(:)
character(8) :: form
integer :: i, round
call get_command_argument(1, form)
allocate(cell(n), hist(0:n - 1), weights(n), sums(0:n - 1))
cell = [(mod(3 * i, n), i = 1, n)]
if (form == 'shared') cell = mod(cell, 10)
weights = [(0.25d0 * mod(i, 13), i = 1, n)]
hist = 0
sums = 0
!$fort enter
do round = 1, 3
  call histogram(hist, weights, sums)
end do
!$fort leave
print '(10i6)', hist
print '(10f10.2)', sums
!$fort close
end program
