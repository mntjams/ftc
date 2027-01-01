! Generic names that a USE near the call and the module around it both give.
module other
  implicit none
  interface put
    module procedure put_integer
  end interface
  interface twice
    module procedure twice_integer
  end interface
contains
  subroutine put_integer(z, q)
    integer, intent(in) :: z
    integer, intent(out) :: q
    q = 2 * z
  end subroutine
  integer function twice_integer(z)
    integer, intent(in) :: z
    twice_integer = 2 * z
  end function
end module

module steps
  implicit none
  integer :: g(5) = 1
  interface put
    module procedure put_logical
  end interface
  interface twice
    module procedure twice_logical
  end interface
contains
  subroutine put_logical(first, n)
    logical, intent(in) :: first
    integer, intent(out) :: n
    n = merge(g(2), 0, first)
  end subroutine

  integer function twice_logical(first)
    logical, intent(in) :: first
    twice_logical = merge(2 * g(2), 0, first)
  end function

  subroutine call_beside_use(x, y)
    use other
    integer, intent(in) :: x(:)
    integer, intent(out) :: y
    integer :: i
    do i = 1, 5
      g(i) = g(i) + x(i)
    end do
    call put(x(2) == 1, y)
  end subroutine

  subroutine call_in_block(x, y)
    integer, intent(in) :: x(:)
    integer, intent(out) :: y
    integer :: i
    do i = 1, 5
      g(i) = g(i) + x(i)
    end do
    block
      use other, only: put
      call put(x(2) == 1, y)
    end block
  end subroutine

  subroutine reference_beside_use(x, y)
    use other, only: twice
    integer, intent(in) :: x(:)
    integer, intent(out) :: y
    integer :: i
    do i = 1, 5
      g(i) = g(i) + x(i)
    end do
    y = twice(x(2) == 1)
  end subroutine

  subroutine reference_in_block(x, y)
    integer, intent(in) :: x(:)
    integer, intent(out) :: y
    integer :: i
    do i = 1, 5
      g(i) = g(i) + x(i)
    end do
    block
      use other
      y = twice(x(2) == 1)
    end block
  end subroutine
end module
