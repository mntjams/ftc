! INTENT(OUT) frees the array that the object holds.
! The next one may stand where it stood.
module boxes
  use work
  implicit none
  type box
    real(8), allocatable :: v(:)
  end type
  type(box) :: b
  real(8), allocatable :: y(:)
contains
  subroutine gpu_step()
    integer :: i
    do i = 1, 64
      b%v(i) = b%v(i) + 7
    end do
  end subroutine
  subroutine gpu_clear(x)
    type(box), intent(out) :: x
  end subroutine
  subroutine gpu_run()
    allocate(b%v(64), source=5d0)
    call gpu_step()
    call gpu_clear(b)
    allocate(y(64), source=1d0)
    call gpu_double(y)
    print *, int(y(1))
  end subroutine
end module
