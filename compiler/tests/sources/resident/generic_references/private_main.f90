program main
  use outer
  implicit none
  type(base) :: x, y
  type(wide) :: z
  integer :: n
  y%n = 1
  !$fort stay
  call gpu_inside(x, y, n)
  print *, x%n, n
  call gpu_inherited(z, y, n)
  print *, z%n, n
  call gpu_outside(x, y, n)
  print *, x%n, n
  !$fort end stay
  !$fort close
end program
