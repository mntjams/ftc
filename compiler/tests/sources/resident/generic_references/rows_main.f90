program main
  use rows, only: a
  use work
  implicit none
  real(8) :: x(3)
  integer :: n
  allocate (a(6), source=0d0)
  !$fort stay
  do n = 1, 2
    call gpu_call(x(1))
    call gpu_function(x(2))
    call gpu_operator(x(3))
    print '(*(f8.2))', x
  end do
  print '(*(f8.2))', a
  !$fort end stay
  !$fort close
end program
