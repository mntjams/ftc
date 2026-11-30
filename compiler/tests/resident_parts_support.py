"""Tracers kept in one array, each handed to procedures as an array of its own: the sources of its tests."""

# A step hands each tracer and its change to procedures that take them as arrays of two dimensions, and
# an internal procedure names elements of the same parts in the arrays of all tracers: once in a nest over
# the grid, once at the points of a list. What a step records goes from tracer to tracer as well: the total
# of each, by a function that is handed the tracer, and the sums of all, in one assignment of the whole
# arrays. The mean is taken over all tracers by a procedure that hands nothing on, of the arrays as a whole.
TRACERS = """module tracers
implicit none
real(8), allocatable :: tracer(:,:,:), change(:,:,:), mean(:,:), sums(:,:,:), totals(:)
integer, allocatable :: wall_i(:), wall_j(:)
integer :: n, count
contains
subroutine advance(dt)
real(8), intent(in) :: dt
integer :: s
do s = 1, count
call tendency(change(:,:,s), tracer(:,:,s))
call sources
call add(tracer(:,:,s), change(:,:,s), dt)
end do
call record(dt)
call average
contains
subroutine sources
integer :: i, j, p
do j = 1, n
do i = 1, n
change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s
end do
end do
do p = 1, size(wall_i)
change(wall_i(p),wall_j(p),s) = change(wall_i(p),wall_j(p),s) + 0.5d0 * tracer(wall_i(p),wall_j(p),s)
end do
end subroutine
end subroutine
subroutine record(weight)
real(8), intent(in) :: weight
integer :: s
do s = 1, count
totals(s) = totals(s) + weight * volume(tracer(:,:,s))
end do
sums = sums + tracer * weight
end subroutine
real(8) function volume(t) result(res)
real(8), contiguous, intent(in) :: t(0:,0:)
integer :: i, j
res = 0
!$omp parallel do private(i,j) reduction(+:res)
do j = 1, n
do i = 1, n
res = res + t(i,j)
end do
end do
!$omp end parallel do
end function
subroutine tendency(c, t)
real(8), contiguous, intent(out) :: c(0:,0:)
real(8), contiguous, intent(in) :: t(0:,0:)
integer :: i, j
do j = 1, n
do i = 1, n
c(i,j) = t(i-1,j) + t(i+1,j) + t(i,j-1) + t(i,j+1) - 4 * t(i,j)
end do
end do
end subroutine
subroutine add(t, c, dt)
real(8), contiguous, intent(inout) :: t(0:,0:)
real(8), contiguous, intent(in) :: c(0:,0:)
real(8), intent(in) :: dt
integer :: i, j
do j = 1, n
do i = 1, n
t(i,j) = t(i,j) + dt * c(i,j)
end do
end do
end subroutine
subroutine average
integer :: i, j, s
do s = 1, count
do j = 1, n
do i = 1, n
mean(i,j) = mean(i,j) + tracer(i,j,s) / count
end do
end do
end do
end subroutine
end module
"""

PROCEDURES = (
    "tracers::advance",
    "tracers::advance::sources",
    "tracers::tendency",
    "tracers::add",
    "tracers::record",
    "tracers::volume",
    "tracers::average",
)

MAIN = """program tracing
use tracers
implicit none
integer :: i, j, s, step
n = 12
count = 3
allocate(tracer(0:n+1,0:n+1,count), change(0:n+1,0:n+1,count), mean(n,n))
allocate(wall_i(n), wall_j(n), sums(n+2,n+2,count), totals(count))
tracer = 0
change = 0
mean = 0
sums = 0
totals = 0
do s = 1, count
do j = 1, n
do i = 1, n
tracer(i,j,s) = 0.125d0 * mod(i * s + 2 * j, 9)
end do
end do
end do
do i = 1, n
wall_i(i) = i
wall_j(i) = 1 + mod(5 * i, n)
end do
!$fort enter
do step = 1, 4
call advance(0.125d0)
end do
!$fort leave
print '(a,*(1x,f0.12))', 'tracers', (sum(tracer(:,:,s)), s = 1, count)
print '(a,*(1x,f0.12))', 'changes', (sum(abs(change(:,:,s))), s = 1, count)
print '(a,1x,f0.12)', 'mean', sum(mean)
print '(a,*(1x,f0.12))', 'sums', (sum(sums(:,:,s)), s = 1, count)
print '(a,*(1x,f0.12))', 'totals', totals
!$fort close
end program
"""
