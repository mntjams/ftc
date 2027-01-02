! References whose routine reads `g`, which an Entry changed just before.
! The other routines of each name would give another value.
module lists
  implicit none
  integer, parameter :: rp = kind(1d0)
  integer :: g(4) = 0
  type base
    integer :: n = 0
  contains
    procedure :: put_integer
    procedure, pass(self) :: put_real
    procedure :: add => add_base
    procedure, pass(r) :: both => both_base
    generic :: operator(.both.) => both
    generic :: put => put_integer, put_real
    generic :: operator(+) => add
  end type
  type, extends(base) :: wide
  contains
    procedure :: put_integer => put_wide
    procedure :: add => add_wide
    procedure, pass(r) :: both => both_wide
  end type
  interface take
    module procedure take_single, take_double, take_long
  end interface
  interface each
    module procedure each_one, each_list
  end interface
  interface keep
    module procedure keep_allocatable, keep_pointer
  end interface
  interface base
    module procedure make_base
  end interface
  interface abs
    module procedure abs_base
  end interface
  interface operator(+)
    module procedure add_bases
  end interface
  interface near
    module procedure near_here
  end interface
contains
  subroutine put_integer(self, x)
    class(base), intent(inout) :: self
    integer, intent(in) :: x
    self%n = x + g(1)
  end subroutine
  subroutine put_wide(self, x)
    class(wide), intent(inout) :: self
    integer, intent(in) :: x
    self%n = x + 10 * g(1)
  end subroutine
  subroutine put_real(x, self)
    real, intent(in) :: x
    class(base), intent(inout) :: self
    self%n = nint(x) + 100 * g(1)
  end subroutine
  integer function add_base(l, r)
    class(base), intent(in) :: l
    integer, intent(in) :: r
    add_base = l%n + r + g(2)
  end function
  integer function add_wide(l, r)
    class(wide), intent(in) :: l
    integer, intent(in) :: r
    add_wide = l%n + r + 10 * g(2)
  end function
  integer function both_base(l, r)
    class(base), intent(in) :: l, r
    both_base = l%n + r%n + g(1)
  end function
  integer function both_wide(l, r)
    class(base), intent(in) :: l
    class(wide), intent(in) :: r
    both_wide = l%n + r%n + g(1)
  end function
  integer function add_bases(l, r)
    type(base), intent(in) :: l, r
    add_bases = l%n + r%n + 100 * g(2)
  end function
  integer function take_single(x)
    real, intent(in) :: x
    take_single = nint(x) + g(3)
  end function
  integer function take_double(x)
    real(rp), intent(in) :: x
    take_double = nint(x) + 10 * g(3)
  end function
  integer function take_long(x)
    integer(8), intent(in) :: x
    take_long = int(x) + 100 * g(3)
  end function
  impure elemental subroutine each_one(x)
    integer, intent(inout) :: x
    x = g(4)
  end subroutine
  subroutine each_list(x)
    integer, intent(inout) :: x(:)
    x = 10 * g(4)
  end subroutine
  subroutine keep_allocatable(x, n)
    integer, allocatable, intent(inout) :: x(:)
    integer, intent(out) :: n
    n = g(1) + size(x)
  end subroutine
  subroutine keep_pointer(x, n)
    integer, pointer, intent(inout) :: x(:)
    integer, intent(out) :: n
    n = 10 * g(1) + size(x)
  end subroutine
  function make_base(n, m) result(made)
    integer, intent(in) :: n, m
    type(base) :: made
    made%n = n + m + g(2)
  end function
  integer function abs_base(x)
    type(base), intent(in) :: x
    abs_base = x%n + g(3)
  end function
  subroutine near_here(n)
    integer, intent(inout) :: n
    n = g(4)
  end subroutine
end module

module closer
  use lists, only: g
  implicit none
  interface near
    module procedure near_closer
  end interface
contains
  subroutine near_closer(n)
    integer, intent(inout) :: n
    n = 10 * g(4)
  end subroutine
end module

module work
  use lists
  implicit none
contains
  subroutine gpu_bindings(any, one, seen)
    class(base), intent(inout) :: any
    type(base), intent(inout) :: one
    integer, intent(out) :: seen(5)
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call any%put(1)
    seen(1) = any%n
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call any%put(1.0)
    seen(2) = any%n
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(3) = any + 1
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(4) = one + one
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(5) = one + 1
  end subroutine
  subroutine gpu_both(one, leaf, seen)
    type(base), intent(in) :: one
    type(wide), intent(in) :: leaf
    integer, intent(out) :: seen
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    ! GNU Fortran runs `both_base`, the standard `both_wide`.
    seen = one .both. leaf
  end subroutine
  subroutine gpu_kinds(seen)
    integer, intent(out) :: seen(5)
    double precision :: x
    !$ integer(8) :: long
    integer :: i
    x = 1
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(1) = take(x)
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(2) = take(real(x))
    !$ long = 2
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(3) = 0
    !$ seen(3) = take(long)
    do i = 1, 4
      g(i) = g(i) + i
    end do
    associate (y => 2 * x)
      seen(4) = take(y)
    end associate
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(5) = take(1.5_rp + i)
  end subroutine
  subroutine gpu_ranks(one, list, owned, view, seen)
    integer, intent(inout) :: one, list(:)
    integer, allocatable, intent(inout) :: owned(:)
    integer, pointer, intent(inout) :: view(:)
    integer, intent(out) :: seen(2)
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call each(one)
    call each(list(2))
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call each(list(3:))
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call keep(owned, seen(1))
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call keep(view, seen(2))
  end subroutine
  subroutine gpu_names(seen)
    integer, intent(out) :: seen(5)
    type(base) :: made
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    made = base(1, 2)
    seen(1) = made%n
    made = base(1)
    seen(2) = made%n + int(abs(-2.0))
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(3) = abs(made)
    do i = 1, 4
      g(i) = g(i) + i
    end do
    call near(seen(4))
    do i = 1, 4
      g(i) = g(i) + i
    end do
    block
      use closer, only: near
      call near(seen(5))
    end block
  end subroutine
end module
