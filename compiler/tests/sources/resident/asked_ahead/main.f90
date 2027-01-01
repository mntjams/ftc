program main
  use work
  implicit none
  integer :: x(6)
  x = 0
  !$fort stay
  call guard(x, 1, 0)
  call choose(x, [10, 20, 30])
  call keep(x, [10, 20, 30], 1)
  call flushing(x, 1)
  !$fort end stay
  !$fort close
  print *, x
end program
