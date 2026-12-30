program main
  use levels, only: run
  implicit none
  !$fort enter
  call run()
  !$fort leave
  !$fort close
end program
