! What runs in a stay that someone else opened.
module stays
  use work
  implicit none
contains
  subroutine step_inside(x)
    real(8), intent(inout) :: x(:)
    !$fort stay
    call gpu_double(x)
    !$fort end stay
    call gpu_double(x)
    print *, 'after an inner stay', int(x(1))
  end subroutine
  subroutine step(x)
    real(8), intent(inout) :: x(:)
    call gpu_double(x)
    print *, 'called in a stay', int(x(1))
  end subroutine
end module
