! Conditions, elements and bounds that may not be read ahead of their nest.
module work
  implicit none
contains
  ! The outer IF keeps `n / m` from dividing by zero.
  subroutine guard(x, n, m)
    integer, intent(inout) :: x(:)
    integer, intent(in) :: n, m
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + 1
      if (m > 0) then
        if (n / m > 1) print *, i
      end if
    end do
  end subroutine

  ! The CALL gives `k` another value in each iteration.
  subroutine choose(x, w)
    integer, intent(inout) :: x(:)
    integer, intent(in) :: w(3)
    integer :: i, k
    k = 1
    do i = 1, size(x)
      call move(k, i)
      x(i) = x(i) + w(k)
    end do
  end subroutine

  pure subroutine move(k, i)
    integer, intent(out) :: k
    integer, intent(in) :: i
    k = mod(i, 3) + 1
  end subroutine

  ! The CALL only reads `k` and `n`.
  subroutine keep(x, w, n)
    integer, intent(inout) :: x(:)
    integer, intent(in) :: w(3), n
    integer :: i, k
    k = 2
    do i = 1, size(x)
      call add(x(i), k + n)
      if (n > 9) print *, n
      x(i) = x(i) + w(k)
    end do
  end subroutine

  ! Only the host can run either FLUSH.
  subroutine flushing(x, n)
    integer, intent(inout) :: x(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, size(x)
      if (n > 9) flush (6)
      if (n > 8) flush (7)
      x(i) = x(i) + 1
    end do
  end subroutine

  ! `line` cannot be allocated for both loops, since `k` may be zero with `m`.
  subroutine mirror(u, n, m, k)
    integer, intent(in) :: n, m, k
    integer, intent(inout) :: u(n, n, m)
    integer :: line(n), i, j, l
    !$omp parallel do private(i, j, line)
    do l = 1, m
      do j = 1, n / k
        do i = 1, n
          line(i) = u(i, j, l)
        end do
        do i = 1, n
          u(i, j, l) = line(n + 1 - i)
        end do
      end do
    end do
  end subroutine

  pure subroutine add(x, k)
    integer, intent(inout) :: x
    integer, intent(in) :: k
    x = x + k
  end subroutine
end module
