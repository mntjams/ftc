! The sources do not show which Routine each call runs.
module unseen
  use work
  implicit none
  type frame
    real(8), allocatable :: u(:)
  end type
  procedure(gpu_double), pointer :: chosen
contains
  subroutine gpu_run(d, x)
    type(frame), intent(inout) :: d
    real(8), contiguous, intent(inout) :: x(:)
    real(8) :: total
    external :: show_bytes, show_pairs
    call through(d%u)
    total = sum(d%u)
    print *, 'component', int(total)
    call through(x)
    x(2) = x(1)
    call gpu_double(x)
    call show_bytes(x)
    call gpu_double(x)
    call show_pairs(x)
    call gpu_double(x)
  end subroutine
  subroutine through(x)
    real(8), contiguous, intent(inout) :: x(:)
    call chosen(x)
  end subroutine
end module
