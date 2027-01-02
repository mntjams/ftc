program main
  use loops
  implicit none
  integer :: which
  allocate(seen(3))
  do which = 1, 12
    u = 1
    seen = 0
    !$fort stay
    call gpu_run(which)
    !$fort end stay
    print *, which, int(seen)
  end do
  !$fort close
end program
