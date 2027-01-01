! PRIVATE generic bindings: no scope outside `bases` runs those of `base`,
! except through an extension with an accessible binding of the same name.
module bases
  implicit none
  integer :: g(4) = 0
  type base
    integer :: n = 0
  contains
    procedure :: set_hidden
    procedure :: put_hidden
    procedure :: add_hidden
    generic, private :: assignment(=) => set_hidden
    generic, private :: put => put_hidden
    generic, private :: operator(+) => add_hidden
  end type
contains
  subroutine set_hidden(l, r)
    class(base), intent(inout) :: l
    type(base), intent(in) :: r
    l%n = r%n + g(1)
  end subroutine
  subroutine put_hidden(self, x)
    class(base), intent(inout) :: self
    integer, intent(in) :: x
    self%n = x + 10 * g(1)
  end subroutine
  integer function add_hidden(l, r)
    class(base), intent(in) :: l
    integer, intent(in) :: r
    add_hidden = l%n + r + 100 * g(1)
  end function
  subroutine gpu_inside(x, y, n)
    type(base), intent(inout) :: x, y
    integer, intent(out) :: n
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    x = y
    do i = 1, 4
      g(i) = g(i) + i
    end do
    n = x + 1
  end subroutine
end module

module outer
  use bases
  implicit none
  type, extends(base) :: wide
  contains
    procedure :: set_flag
    procedure :: put_flag
    procedure :: add_flag
    generic :: assignment(=) => set_flag
    generic :: put => put_flag
    generic :: operator(+) => add_flag
  end type
  interface operator(+)
    module procedure add_here
  end interface
contains
  subroutine set_flag(l, r)
    class(wide), intent(inout) :: l
    logical, intent(in) :: r
    l%n = merge(1, 0, r)
  end subroutine
  subroutine put_flag(self, x)
    class(wide), intent(inout) :: self
    logical, intent(in) :: x
    self%n = merge(1, 0, x)
  end subroutine
  integer function add_flag(l, r)
    class(wide), intent(in) :: l
    logical, intent(in) :: r
    add_flag = l%n + merge(1, 0, r)
  end function
  integer function add_here(l, r)
    type(base), intent(in) :: l
    integer, intent(in) :: r
    add_here = l%n + r + 1000 * g(2)
  end function
  subroutine gpu_inherited(x, y, n)
    type(wide), intent(inout) :: x
    type(base), intent(in) :: y
    integer, intent(out) :: n
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    x = y
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call x%put(x%n)
    do i = 1, 4
      g(i) = g(i) + i
    end do
    n = x + 1
  end subroutine
  subroutine gpu_outside(x, y, n)
    type(base), intent(inout) :: x, y
    integer, intent(out) :: n
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    x = y
    n = x + 1
  end subroutine
end module
