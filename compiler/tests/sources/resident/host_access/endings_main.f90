program main
  use endings
  implicit none
  integer :: k, which, n(2000), total
  real(8) :: x(4), w(4,3)
  type(point) :: r(4)
  do which = 1, 8
    x = 0
    !$fort stay
    do k = 1, 3
      call gpu_run(x, which, k)
    end do
    print *, which, int(x)
    !$fort end stay
  end do
  x = 1
  w = 1
  n = 1
  !$fort stay
  do k = 1, 3
    x = gpu_twice(x) + 1
  end do
  print *, 'result', int(x)
  do k = 1, 2
    r = gpu_make()
    print *, 'result of objects', int(r(1)%x)
  end do
  call gpu_sum(x, w)
  print *, 'freed in a loop', int(x)
  call gpu_large(n)
  call fill_stack(total)
  print *, 'in a BLOCK', total, n(1)
  !$fort end stay
  !$fort close
contains
  subroutine fill_stack(total)
    integer, intent(out) :: total
    integer :: v(6000)
    v = 1
    !$fort publish
    total = sum(v)
  end subroutine
end program
