program main
  use called
  implicit none
  integer, parameter :: n = 5, m = 4
  type(field) :: d
  real(knd) :: u(n + 1,m,m), w(m,m)
  integer :: i

  allocate (d%u(n + 1,m,m))
  u = reshape([(real(i, knd), i = 1, size(u))], shape(u))
  d%u = u
  w = 0

  !$fort enter
  call fill_part(u, n, m)
  print *, "fill_part", ticks, u
  call scale_part(u, n, m)
  print *, "scale_part", ticks, u
  call sum_part(u, w, n, m)
  print *, "sum_part", ticks, w
  call sum_whole(u, w, m)
  print *, "sum_whole", ticks, w
  call fill_one_loop(u, n, m)
  print *, "fill_one_loop", ticks, u
  call fill_component(d, m)
  print *, "fill_component", ticks, d%u
  call fill_constant(u, m)
  print *, "fill_constant", ticks, u
  call fill_beside(u, n)
  print *, "fill_beside", ticks, u
  call fill_whole_beside(u)
  print *, "fill_whole_beside", ticks, u
  call fill_component_beside(d)
  print *, "fill_component_beside", ticks, d%u
  call fill_array_beside(w)
  print *, "fill_array_beside", ticks, w
  call mask_beside(u, n)
  print *, "mask_beside", ticks, u
  call fill_beside_helper(u, w, n, m)
  print *, "fill_beside_helper", ticks, u, w
  call scale_beside_helper(u, w, m)
  print *, "scale_beside_helper", ticks, u, w
  !$fort leave
  !$fort close
end program
