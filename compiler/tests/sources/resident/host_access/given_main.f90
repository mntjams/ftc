program main
  use given
  implicit none
  !$fort stay
  call gpu_run()
  call change()
  print *, 'by an internal subroutine', int(field)
  !$fort end stay
  !$fort close
contains
  subroutine change()
    call gpu_double(field)
  end subroutine
end program
