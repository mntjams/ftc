program main
  use work
  implicit none
  type(base) :: value, narrow
  type(wide) :: spread
  type(leaf) :: a, b
  type(holder) :: x, y
  type(named_holder) :: u, v
  type(flag) :: one, many(2)
  integer, pointer :: where
  integer :: n
  allocate (where)
  value%n = 1
  b%n = 2
  y%inner%held%n = 3
  !$fort stay
  call gpu_bound(narrow, value, n)
  print *, narrow%n, n
  call gpu_bound(spread, value, n)
  print *, spread%n, n
  call gpu_parts(x, y, a, b)
  print *, x%inner%held%n, a%n
  call gpu_named(u, v)
  print *, u%held%n
  call gpu_ranks(one, many, where)
  print *, one%n, many%n, where
  !$fort end stay
  !$fort close
end program
