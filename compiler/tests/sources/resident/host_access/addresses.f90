! Each pointer is undefined until `c_f_pointer` associates it.
! Before that, the stack holds other numbers in its place.
module addresses
  use iso_c_binding
  implicit none
  type frame
    real(8), allocatable :: u(:)
  end type
  type holder
    type(frame), pointer :: d
  end type
  type(frame), target :: kept
  real(8) :: v(4) = 1
contains
  subroutine gpu_all()
    call gpu_lift()
    call use_stack()
    call first(c_loc(kept))
    call gpu_lift()
    call use_stack()
    call gpu_first(c_loc(kept))
    call use_stack()
    call gpu_maybe(c_loc(kept))
    call use_stack()
    call gpu_holder(c_loc(kept))
  end subroutine
  subroutine use_stack()
    integer :: values(2000)
    values = 3
  end subroutine
  subroutine gpu_lift()
    integer :: i
    do i = 1, 4
      kept%u(i) = kept%u(i) + 1
    end do
    do i = 1, 4
      v(i) = v(i) + 1
    end do
  end subroutine
  subroutine first(p)
    type(c_ptr), value :: p
    type(frame), pointer :: d
    call c_f_pointer(p, d)
    print *, int(sum(d%u)), int(sum(v))
  end subroutine
  subroutine gpu_first(p)
    type(c_ptr), value :: p
    type(frame), pointer :: d
    call c_f_pointer(p, d)
    print *, int(sum(d%u)), int(sum(v))
  end subroutine
  subroutine gpu_maybe(p)
    type(c_ptr), value :: p
    type(frame), pointer :: d
    if (sum(v) < 0) call c_f_pointer(p, d)
    d => kept
    print *, int(sum(d%u))
  end subroutine
  subroutine gpu_holder(p)
    type(c_ptr), value :: p
    type(holder) :: h
    call gpu_set(p, h%d)
    print *, int(sum(h%d%u))
  end subroutine
  subroutine gpu_set(p, d)
    type(c_ptr), value :: p
    type(frame), pointer, intent(out) :: d
    call c_f_pointer(p, d)
  end subroutine
end module
