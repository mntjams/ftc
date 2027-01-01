program main
  use work
  implicit none
  integer :: x(8) = 0
  type(mark) :: a, b
  a%n = 2
  b%n = 1
  !$fort enter
  call count_by_operator(x)
  call count_by_intrinsic_operator(x, a, b)
  call count_by_intrinsic_name(x, a)
  call decide(x, a, b)
  call double_by_helper(x)
  call bump(x)
  !$fort leave
  print *, 'calls', hits
  print '(8(1x,i0))', x
  !$fort close
end program
