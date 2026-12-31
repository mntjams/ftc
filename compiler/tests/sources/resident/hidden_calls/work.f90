! Loops and conditions that run a function which no plain reference shows.
! Each function counts its calls, so one call more shows in the output.
module work
  implicit none
  type mark
    integer :: n = 0
  end type
  interface operator(.twice.)
    module procedure twice
  end interface
  interface operator(+)
    module procedure add
  end interface
  interface operator(==)
    module procedure match
  end interface
  interface abs
    module procedure measure
  end interface
  integer :: hits = 0
contains
  integer function twice(k)
    integer, intent(in) :: k
    hits = hits + 1
    twice = 2 * k
  end function

  integer function add(a, b)
    type(mark), intent(in) :: a, b
    hits = hits + 1
    add = a%n + b%n
  end function

  logical function match(a, b)
    type(mark), intent(in) :: a, b
    hits = hits + 1
    match = a%n == b%n
  end function

  integer function measure(a)
    type(mark), intent(in) :: a
    hits = hits + 1
    measure = a%n
  end function

  subroutine count_by_operator(x)
    integer, intent(inout) :: x(:)
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 1
    end do
    do i = 1, .twice. 2
      x(i) = x(i) + hits
      print *, 'operator', x(i)
    end do
  end subroutine

  subroutine count_by_intrinsic_operator(x, a, b)
    integer, intent(inout) :: x(:)
    type(mark), intent(in) :: a, b
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 1
    end do
    do i = 1, a + b
      x(i) = x(i) + hits
      print *, 'intrinsic operator', x(i)
    end do
  end subroutine

  subroutine count_by_intrinsic_name(x, a)
    integer, intent(inout) :: x(:)
    type(mark), intent(in) :: a
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 1
    end do
    do i = 1, abs(a)
      x(i) = x(i) + hits
      print *, 'intrinsic name', x(i)
    end do
  end subroutine

  subroutine decide(x, a, b)
    integer, intent(inout) :: x(:)
    type(mark), intent(in) :: a, b
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 1
      if (a == b) print *, 'equal'
    end do
  end subroutine

  subroutine double_by_helper(x)
    integer, intent(inout) :: x(:)
    integer :: i
    do i = 1, size(x)
      call double(x(i))
    end do
  end subroutine

  subroutine double(x)
    integer, intent(inout) :: x
    x = .twice. x
  end subroutine

  subroutine bump(x)
    integer, intent(inout) :: x(:)
    integer :: i
    do i = 1, size(x)
      x(i) = 2 * x(i)
    end do
  end subroutine
end module
