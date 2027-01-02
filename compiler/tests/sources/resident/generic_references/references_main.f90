program main
  use work
  implicit none
  type(base) :: one, other
  type(wide) :: leaf
  integer :: seen(5), list(4) = 0, n = 0, sizes(2)
  integer, allocatable :: owned(:)
  integer, pointer :: view(:)
  allocate (owned(5), view(6))
  !$fort stay
  call gpu_bindings(other, one, seen)
  print '(*(i8))', seen
  call gpu_bindings(leaf, one, seen)
  print '(*(i8))', seen
  call gpu_both(one, leaf, n)
  print '(*(i8))', n
  n = 0
  call gpu_kinds(seen)
  print '(*(i8))', seen
  call gpu_ranks(n, list, owned, view, sizes)
  print '(*(i8))', n, list, sizes
  call gpu_names(seen)
  print '(*(i8))', seen
  !$fort end stay
  !$fort close
end program
