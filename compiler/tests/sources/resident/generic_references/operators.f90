! Operators whose routine depends on what each scope sees.
! Each routine reads `g`, which an Entry changed just before.
module vecs
  implicit none
  integer :: g(4) = 0
  type vec
    integer :: n = 0
  end type
  interface operator(+)
    module procedure add_v
  end interface
  interface operator(.EQ.)
    module procedure same_v
  end interface
  interface operator(.add.)
    module procedure add_v
  end interface
contains
  integer function add_v(l, r)
    type(vec), intent(in) :: l, r
    add_v = l%n + r%n + g(1)
  end function
  logical function same_v(l, r)
    type(vec), intent(in) :: l, r
    same_v = l%n + g(2) == r%n + 2
  end function
end module

module other
  use vecs, only: vec, g
  implicit none
  private
  public :: operator(+), operator(.add.)
  interface operator(+)
    module procedure add_w, add_n
  end interface
  interface operator(.add.)
    module procedure add_w, each_w
  end interface
  interface operator(==)
    module procedure same_w
  end interface
contains
  integer function add_w(l, r)
    type(vec), intent(in) :: l, r
    add_w = l%n + r%n + 10 * g(1)
  end function
  integer function add_n(l, r)
    type(vec), intent(in) :: l
    integer, intent(in) :: r
    add_n = l%n + r + 100 * g(1)
  end function
  impure elemental integer function each_w(l, r)
    type(vec), intent(in) :: l
    integer, intent(in) :: r
    each_w = l%n + r + 1000 * g(1)
  end function
  logical function same_w(l, r)
    type(vec), intent(in) :: l, r
    same_w = l%n == r%n
  end function
end module

module passes
  use other
end module

module work
  use vecs, only: vec, g
  implicit none
contains
  subroutine gpu_sums(u, v, seen)
    use vecs, only: operator(+), operator(.eq.)
    type(vec), intent(in) :: u, v
    integer, intent(out) :: seen(4)
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(1) = u + v
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(2) = merge(1, 0, u .eq. v)
    block
      use passes, only: operator(.plus.) => operator(.add.)
      do i = 1, 4
        g(i) = g(i) + i
      end do
      seen(3) = u .plus. v
      do i = 1, 4
        g(i) = g(i) + i
      end do
      seen(4) = sum([u, v] .plus. 1)
    end block
  end subroutine
  subroutine gpu_passed(u, v, seen)
    use passes, only: operator(.add.)
    use vecs, operator(.near.) => operator(.add.)
    type(vec), intent(in) :: u, v
    integer, intent(out) :: seen(4)
    integer :: i
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(1) = u .near. v
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(2) = u .add. v
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(3) = merge(1, 0, u .eq. v)
    do i = 1, 4
      g(i) = g(i) + i
    end do
    seen(4) = u + v
  end subroutine
end module
