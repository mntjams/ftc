program main
  use steps
  implicit none
  integer :: x(5), y
  x = 1
  !$fort stay
  call call_beside_use(x, y)
  print '(i0)', y
  call call_in_block(x, y)
  print '(i0)', y
  call reference_beside_use(x, y)
  print '(i0)', y
  call reference_in_block(x, y)
  print '(i0)', y
  !$fort end stay
  !$fort close
end program
