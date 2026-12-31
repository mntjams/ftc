program main
  use work
  implicit none
  real(8), allocatable :: a(:, :), b(:, :), c(:, :)
  integer :: steps, i, j
  allocate(a(-1:10, -1:10), b(-1:10, -1:10), c(6, 12))
  do j = -1, 10
    do i = -1, 10
      a(i, j) = 1 + 0.01d0 * i + 0.001d0 * j
    end do
  end do
  b = a
  c = 0
  do steps = 1, 4
    !$fort enter
    call double_columns(b)
    !$fort leave
    !$fort enter
    call add_rows(a, c)
    !$fort leave
  end do
  print '(3es24.16)', sum(a), sum(b), sum(c)
  !$fort close
end program
