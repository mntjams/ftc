program main
  use hidden
  implicit none
  integer :: k
  do k = 1, 2
    allocate(levels(k)%a(4), source=1d0)
  end do
  allocate(u(4), source=1d0)
  !$fort stay
  call gpu_levels(2)
  call gpu_whole()
  !$fort end stay
  u = 1
  !$fort stay
  call gpu_calls()
  !$fort end stay
  !$fort stay
  call gpu_double(u)
  call launch()
  u(3) = u(3) + 1
  call launch()
  !$fort end stay
  !$fort stay
  call gpu_double(u)
  call gpu_beside(2)
  u(2) = u(2) + 1
  call gpu_double(u)
  !$fort end stay
  !$fort close
  print *, int(u), int(levels(2)%a), int(fixed), int(total)
end program
