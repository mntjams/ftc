program main
  use copies
  implicit none
  real(8) :: x(4), w(4), a(5,5)
  integer :: k, which
  do which = 1, 10
    x = 0
    w = 1
    !$fort stay
    do k = 1, 3
      w = k
      call gpu_pass(x, w, which)
      call other()
    end do
    print *, which, int(x)
    !$fort end stay
  end do
  a = 1
  !$fort stay
  call gpu_raise(a(1:4,1:4))
  print *, 'section with gaps', int(a(1,1)), int(a(5,5))
  !$fort end stay
  !$fort close
end program
