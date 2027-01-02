module work
  use, intrinsic :: iso_c_binding, only: c_int
  implicit none
  integer, parameter :: rp = kind(1.0d0)
  integer, parameter :: width = 2**1, offset = 1_8
  real(rp), allocatable :: x(:)
  integer(c_int), allocatable :: marks(:)
contains
  ! INTENT in two words, and VALUE without INTENT.
  pure subroutine shift(v, by, times)
    real(rp), intent(in out) :: v
    real(rp), value :: by
    integer, value :: times
    v = v + by * times
  end subroutine

  subroutine advance(n)
    integer, intent(in) :: n
    real(rp), dimension(width) :: w
    integer :: i, k
    do i = 1, n
      do k = 1, width
        w(k) = x(i) + k
      end do
      x(i) = w(1) * w(width)
      call shift(x(i), 0.5_rp, i + offset)
    end do
  end subroutine

  ! The caller's array has the kind C_INT, which is that of a default INTEGER.
  subroutine mark(a, n)
    integer, contiguous, intent(inout) :: a(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, n
      a(i) = a(i) + int(x(i)) + 1
    end do
  end subroutine

  ! INTENT in a statement of its own: the call only reads the array.
  subroutine total(a, s)
    integer :: a(:)
    integer, intent(out) :: s
    intent(in) :: a
    s = sum(a)
    if (s < 0) print *, a
  end subroutine

  subroutine step(n)
    integer, intent(in) :: n
    integer :: s
    !$fort enter
    call advance(n)
    call mark(marks, n)
    ! The host reads what the device wrote.
    marks(1) = marks(1) + marks(n)
    call mark(marks, n)
    call total(marks, s)
    print '(i0)', s
    !$fort leave
  end subroutine
end module
