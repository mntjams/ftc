program main
  use stays
  implicit none
  real(8) :: x(4)
  integer :: k
  x = 1
  !$fort stay
  call step_inside(x)
  do k = 1, 2
    call step(x)
  end do
  !$fort end stay
  do k = 1, 3
    !$fort enter
    x = k
    call gpu_double(x)
    print *, 'entered again', int(x(1))
  end do
  !$fort close
end program
