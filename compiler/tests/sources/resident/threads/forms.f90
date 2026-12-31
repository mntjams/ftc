! Routines that can be called in several ways, each with an automatic array.
module columns
implicit none
type :: field
  real(8), allocatable :: a(:)
contains
  procedure :: triple => triple_field
  procedure, nopass :: apply => column
end type
type, extends(field) :: wide
contains
  procedure :: triple => triple_wide
end type
interface scale
  module procedure column, plane
end interface
interface operator(.scaled.)
  module procedure scale_field
end interface
contains
subroutine column(q, n)
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
real(8) :: f(n)
integer :: k
do k = 1, n
  f(k) = 2*q(k)
end do
q = q + f
end subroutine
subroutine plane(q, n)
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:,:)
real(8) :: f(n)
integer :: k
do k = 1, n
  f(k) = 2*q(k,1)
end do
q(:,1) = q(:,1) + f
end subroutine
integer function count_large(q, n) result(found)
integer, intent(in) :: n
real(8), intent(in) :: q(n)
real(8) :: f(n)
integer :: k
do k = 1, n
  f(k) = 2*q(k)
end do
found = count(f > 9)
end function
subroutine triple_field(self)
class(field), intent(inout) :: self
real(8) :: f(size(self%a))
integer :: k
do k = 1, size(f)
  f(k) = 2*self%a(k)
end do
self%a = self%a + f
end subroutine
subroutine triple_wide(self)
class(wide), intent(inout) :: self
real(8) :: f(size(self%a))
integer :: k
do k = 1, size(f)
  f(k) = 2*self%a(k)
end do
self%a = self%a + f
end subroutine
function scale_field(self) result(total)
class(field), intent(in) :: self
real(8) :: total
real(8) :: f(size(self%a))
integer :: k
do k = 1, size(f)
  f(k) = 2*self%a(k)
end do
total = sum(f)
end function
subroutine set_field(self, value)
type(field), intent(inout) :: self
real(8), intent(in) :: value
real(8) :: f(size(self%a))
integer :: k
do k = 1, size(f)
  f(k) = 2*value
end do
self%a = f
end subroutine
function choose()
procedure(column), pointer :: choose
choose => column
end function
! FTC refuses this one for its GOTO.
subroutine jump(q, n)
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
if (n < 2) goto 10
q(2) = 0
10 continue
end subroutine
! Runs what it is handed, and passes it on.
subroutine run(work, q, n)
procedure(column) :: work
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
call run_next(work, q, n)
end subroutine
subroutine run_next(work, q, n)
procedure(column) :: work
integer, intent(in) :: n
real(8), contiguous, intent(inout) :: q(:)
call work(q, n)
end subroutine
end module
