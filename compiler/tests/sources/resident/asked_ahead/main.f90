program main
  use work
  implicit none
  integer :: x(6), u(2, 2, 1)
  x = 0
  u = reshape([1, 2, 3, 4], [2, 2, 1])
  !$fort stay
  call guard(x, 1, 0)
  call choose(x, [10, 20, 30])
  call keep(x, [10, 20, 30], 1)
  call flushing(x, 1)
  call mirror(u, 2, 1, 1)
  call mirror(u(:, :, 1:0), 2, 0, 0)
  !$fort end stay
  !$fort close
  print *, x, u
end program
