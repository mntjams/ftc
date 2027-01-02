! Two definitions of a SEQUENCE type are one type, so `x = y` runs `give`.
! Intrinsic assignment would drop what an Entry left in `x%w(2:5)`.
module one
  implicit none
  type t
    sequence
    real(8) :: w(5)
  end type
  interface assignment(=)
    module procedure give
  end interface
contains
  subroutine give(a, b)
    type(t), intent(inout) :: a
    type(t), intent(in) :: b
    a%w(1) = b%w(1)
  end subroutine
end module

module two
  use one, only: assignment(=)
  implicit none
  type t
    sequence
    real(8) :: w(5)
  end type
contains
  subroutine gpu_step(x, y)
    type(t), intent(inout) :: x
    type(t), intent(in) :: y
    integer :: i
    do i = 1, 5
      x%w(i) = x%w(i) + 1
    end do
    x = y
  end subroutine
end module
