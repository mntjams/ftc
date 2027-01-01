program main
  use types
  implicit none
  type(big) :: d
  allocate(d%v(4), d%w(4), source=1d0)
  !$fort stay
  call gpu_step(d)
  !$fort end stay
  !$fort close
end program
