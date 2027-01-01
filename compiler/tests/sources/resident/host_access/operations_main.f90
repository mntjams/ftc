program main
  use operations
  implicit none
  type(domain) :: d
  real(8) :: x(4), total, u(-1:8,-1:8,-1:8)
  integer :: k
  x = 1
  u = 1
  allocate(d%buffer(0:64), source=0d0)
  !$fort stay
  call gpu_run(x, total)
  !$fort end stay
  print *, int(total), int(x)
  !$fort stay
  do k = 1, 2
    call gpu_step(u)
    call gpu_fill(d, u, k)
  end do
  !$fort end stay
  !$fort close
end program
