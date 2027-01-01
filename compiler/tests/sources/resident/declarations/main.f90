program main
  use work
  implicit none
  integer :: round
  allocate (x(10), marks(10))
  x = 0
  marks = 0
  do round = 1, 3
    call step(10)
    print '(10(1x, i0))', marks
  end do
  print '(5(1x, es24.16e3))', x
end program
