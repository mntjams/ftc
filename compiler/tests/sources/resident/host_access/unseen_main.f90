program main
  use unseen
  implicit none
  type(frame) :: d
  real(8) :: x(4)
  allocate(d%u(4), source=1d0)
  x = [1, 2, 3, 4]
  chosen => gpu_double
  !$fort stay
  call gpu_run(d, x)
  !$fort end stay
  !$fort close
  print *, int(d%u), int(x)
end program
