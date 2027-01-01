program main
  use chosen
  implicit none
  add => gpu_add
  !$fort stay
  call gpu_by_place()
  !$fort end stay
  !$fort stay
  call gpu_by_name()
  !$fort end stay
  !$fort stay
  call gpu_beside()
  !$fort end stay
  !$fort close
  print *, int(u), int(v)
end program
