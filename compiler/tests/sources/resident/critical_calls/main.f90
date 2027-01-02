program main
  use kernels
  implicit none
  integer, parameter :: n = 100000
  real(8) :: h(10)
  integer :: idx(n), i
  idx = [(1 + mod(i, 10), i = 1, n)]
  h = 0
  !$fort enter
  call count_split(h, idx, n)
  !$fort leave
  print '(a,10(1x,i0))', 'split', int(h)
  h = 0
  !$fort enter
  call count_split_word(h, idx, n)
  !$fort leave
  print '(a,10(1x,i0))', 'split_word', int(h)
  h = 0
  !$fort enter
  call count_through(h, idx, n)
  !$fort leave
  print '(a,10(1x,i0))', 'through', int(h)
  h = 0
  !$fort enter
  call count_by_function(h, idx, n)
  !$fort leave
  print '(a,10(1x,i0))', 'function', int(h)
  !$fort close
end program
