program main
  use functions
  implicit none
  !$fort stay
  call gpu_call()
  !$fort end stay
  !$fort stay
  call gpu_change()
  call gpu_associate()
  call gpu_look()
  !$fort end stay
  !$fort close
  print *, int(u)
end program
