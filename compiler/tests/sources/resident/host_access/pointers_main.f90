program main
  use pointers
  implicit none
  type(frame), target :: cells(3)
  integer :: which
  do which = 1, 9
    !$fort stay
    call gpu_view(which)
    !$fort end stay
  end do
  allocate(cells(2)%u(4), source=1d0)
  !$fort stay
  call gpu_change(cells, 2)
  !$fort end stay
  !$fort close
  print *, int(cells(2)%u)
end program
