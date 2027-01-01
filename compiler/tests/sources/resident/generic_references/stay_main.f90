program main
  use flow, only: visc, u, read_walls, step
  implicit none
  integer :: i, n
  allocate (visc(8), u(8))
  do i = 1, 8
    u(i) = i
  end do
  call read_walls()
  do n = 1, 3
    call step()
  end do
  print '(*(f12.3))', u
  print '(*(f12.3))', visc
  !$fort close
end program
