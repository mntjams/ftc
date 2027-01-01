program main
  use work
  implicit none
  type(vec) :: u, v
  integer :: seen(4)
  u%n = 1
  v%n = 3
  !$fort stay
  call gpu_sums(u, v, seen)
  print '(*(i8))', seen
  call gpu_passed(u, v, seen)
  print '(*(i8))', seen
  !$fort end stay
  !$fort close
end program
