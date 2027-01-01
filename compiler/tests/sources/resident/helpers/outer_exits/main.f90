program main
  use work
  implicit none
  real(8) :: x(4) = [0.5d0, 3.5d0, 7.5d0, 100d0], y(4)
  !$fort enter
  call step(x, y, 4)
  !$fort leave
  print '(4(1x,i0))', int(y)
  !$fort enter
  call step_skipping(x, y, 4)
  !$fort leave
  print '(4(1x,i0))', int(y)
  !$fort enter
  call step_searching(x, y, 4)
  !$fort leave
  print '(4(1x,i0))', int(y)
  !$fort close
end program
