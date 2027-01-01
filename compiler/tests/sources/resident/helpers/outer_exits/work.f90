! Loops without control that a statement leaves for a loop further out.
module work
  implicit none
contains
  subroutine step(x, y, n)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    integer :: j
    do j = 1, n
      call drain(x(j), y(j))
    end do
  end subroutine

  subroutine step_skipping(x, y, n)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    integer :: j
    do j = 1, n
      call skip(x(j), y(j))
    end do
  end subroutine

  subroutine step_searching(x, y, n)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    real(8), intent(out) :: y(n)
    integer :: j
    do j = 1, n
      call search(x(j), y(j))
    end do
  end subroutine

  subroutine drain(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    real(8) :: z
    integer :: i, m
    z = x
    y = 0
    outer: do m = 1, 3
      i = 0
      do
        i = i + 1
        z = z - 1
        if (z < 0) exit outer
        if (i >= 5) exit
      end do
      y = y + 100
    end do outer
  end subroutine

  subroutine skip(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    integer :: i, m
    y = 0
    outer: do m = 1, 3
      i = 0
      do
        i = i + 1
        if (x < m * i) cycle outer
        if (i >= 5) exit
      end do
      y = y + 100
    end do outer
  end subroutine

  ! The EXIT stands in a loop inside the one that it leaves.
  subroutine search(x, y)
    real(8), intent(in) :: x
    real(8), intent(out) :: y
    integer :: i, k
    y = 0
    i = 0
    counting: do
      i = i + 1
      do k = 1, 4
        if (x < k * i) exit counting
        y = y + 1
      end do
      if (i >= 3) exit
    end do counting
    y = y + 100 * i
  end subroutine
end module
