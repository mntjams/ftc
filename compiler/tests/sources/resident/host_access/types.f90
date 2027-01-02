! Only the dynamic type has the component that the Entry keeps.
module types
  implicit none
  type cell
    real(8), allocatable :: v(:)
  end type
  type, extends(cell) :: big
    real(8), allocatable :: w(:)
  end type
contains
  subroutine gpu_step(d)
    type(big), intent(inout) :: d
    integer :: i
    do i = 1, 4
      d%w(i) = 2 * d%w(i)
    end do
    call show(d)
    do i = 1, 4
      d%w(i) = 2 * d%w(i)
    end do
    call show_copy(d)
  end subroutine
  subroutine show(d)
    class(cell), intent(inout) :: d
    print *, int(d%v(1))
    select type (d)
    type is (big)
      print *, int(sum(d%w))
      d%w(1) = 7
    end select
  end subroutine
  subroutine show_copy(d)
    class(cell), intent(in) :: d
    class(cell), allocatable :: copy
    allocate(copy, source=d)
    select type (copy)
    type is (big)
      print *, int(sum(copy%w))
    end select
  end subroutine
end module
