! Assignments that run a routine which no obvious rule of types would find.
! Each routine reads `g`, which an Entry changed just before.
module shapes
  implicit none
  integer :: g(4) = 0
  type base
    integer :: n = 0
  contains
    procedure :: set => set_base
    procedure, pass(r) :: give => give_base
    generic :: assignment(=) => set, give
  end type
  type, extends(base) :: wide
  contains
    procedure :: set => set_wide
  end type
  ! Nothing assigns objects of these types but an object that holds one.
  type piece
    integer :: n = 0
  contains
    procedure :: set => set_piece
    generic :: assignment(=) => set
  end type
  type inner_holder
    type(piece) :: held
  end type
  type holder
    type(inner_holder) :: inner
  end type
  ! GNU Fortran assigns a component of this type by `set_by_name`.
  type named
    integer :: n = 0
  contains
    procedure :: from_number
    generic :: assignment(=) => from_number
  end type
  type named_holder
    type(named) :: held
  end type
  type root
    integer :: n = 0
  contains
    procedure :: set => set_root
    generic :: assignment(=) => set
  end type
  type, extends(root) :: leaf
  end type
  type flag
    integer :: n = 0
  end type
  interface assignment(=)
    module procedure each_flag, all_flags, pointed, set_by_name
  end interface
contains
  subroutine set_base(l, r)
    class(base), intent(inout) :: l
    type(base), intent(in) :: r
    l%n = r%n + 100 * g(1)
  end subroutine
  subroutine set_wide(l, r)
    class(wide), intent(inout) :: l
    type(base), intent(in) :: r
    l%n = r%n + 1000 * g(2)
  end subroutine
  subroutine set_piece(l, r)
    class(piece), intent(inout) :: l
    type(piece), intent(in) :: r
    l%n = r%n + 100 * g(1)
  end subroutine
  subroutine set_root(l, r)
    class(root), intent(inout) :: l
    type(root), intent(in) :: r
    l%n = r%n + 1000 * g(2)
  end subroutine
  subroutine from_number(l, r)
    class(named), intent(inout) :: l
    integer, intent(in) :: r
    l%n = r
  end subroutine
  subroutine set_by_name(l, r)
    type(named), intent(inout) :: l
    type(named), intent(in) :: r
    l%n = r%n + 10 * g(1)
  end subroutine
  subroutine give_base(l, r)
    integer, intent(out) :: l
    class(base), intent(in) :: r
    l = r%n + 10 * g(3)
  end subroutine
  impure elemental subroutine each_flag(l, r)
    type(flag), intent(inout) :: l
    integer, intent(in) :: r
    l%n = r + g(4)
  end subroutine
  subroutine all_flags(l, r)
    type(flag), intent(inout) :: l(:)
    integer, intent(in) :: r(:)
    l%n = r + 2 * g(4)
  end subroutine
  subroutine pointed(l, r)
    integer, pointer, intent(inout) :: l
    logical, intent(in) :: r
    if (r) l = 3 * g(4)
  end subroutine
end module

module work
  use shapes
  implicit none
contains
  subroutine gpu_bound(any, value, n)
    class(base), intent(inout) :: any
    type(base), intent(inout) :: value
    integer, intent(out) :: n
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    any = value
    do i = 1, 4
      g(i) = g(i) + i
    end do
    n = value
  end subroutine
  subroutine gpu_parts(x, y, a, b)
    type(holder), intent(inout) :: x
    type(holder), intent(in) :: y
    type(leaf), intent(inout) :: a
    type(leaf), intent(in) :: b
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    x = y
    do i = 1, 4
      g(i) = g(i) + i
    end do
    a = b
  end subroutine
  subroutine gpu_named(x, y)
    type(named_holder), intent(inout) :: x
    type(named_holder), intent(in) :: y
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    x = y
  end subroutine
  subroutine gpu_ranks(one, many, where)
    type(flag), intent(inout) :: one, many(:)
    integer, pointer, intent(inout) :: where
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    one = 1
    many = [1, 2]
    do i = 1, 4
      g(i) = g(i) + i
    end do
    many = 5
    where = .true.
  end subroutine
end module
