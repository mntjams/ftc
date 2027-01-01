program main
use work
implicit none
real(8) :: a(1000), b(1000), v(1000), s
integer :: points(1000), i
a = [(dble(i), i = 1, 1000)]
b = 0
v = 0
! Each index comes twice, 500 elements apart. The first 500 are distinct.
points = [(2 * mod(i, 500) + 1, i = 1, 1000)]
s = 1
!$fort enter
call raise(a)
call lower(a, b)
call climb(a, 3)
call scatter(v, points(:500))
call scatter(v, points)
call wrap(a, b)
call total(a, s)
!$fort leave
print '(f0.1)', sum(a), sum(b), sum(v), s
!$fort close
end program
