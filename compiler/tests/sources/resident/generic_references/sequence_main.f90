program main
  use two
  implicit none
  type(t) :: x, y
  x%w = 1
  y%w = 7
  !$fort stay
  call gpu_step(x, y)
  print '(*(f6.1))', x%w
  !$fort end stay
  !$fort close
end program
