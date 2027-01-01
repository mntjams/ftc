program main
  use boxes
  implicit none
  !$fort stay
  call gpu_run()
  !$fort end stay
  !$fort close
end program
