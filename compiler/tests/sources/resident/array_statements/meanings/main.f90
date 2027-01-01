program main
  use steps
  implicit none
  integer :: m(2,2), y(3)
  m(:,1) = 1
  m(:,2) = 0
  y = 0
  call gpu_step(m, 2, y)
end program
