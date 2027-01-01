program main
  use elements
  implicit none
  integer :: which
  real(8) :: total
  do which = 1, 10
    objs = cell(1)
    !$fort stay
    call gpu_step(objs(3), which)
    !$fort end stay
  end do
  !$fort stay
  call gpu_outer(objs(3))
  call gpu_total(objs, total)
  !$fort end stay
  !$fort close
  print *, int(total), int(objs%s), int(objs(3)%w(1))
end program
