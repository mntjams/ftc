! Host code reaches what the Entries keep through pointers.
module pointers
  use iso_c_binding
  use work
  implicit none
  type frame
    real(8), allocatable :: u(:)
  end type
  type(frame), target :: d
  real(8), target :: plain(4)
  real(8), pointer :: kept(:), one
  type(c_ptr) :: address
contains
  subroutine associate_kept()
    kept => plain
  end subroutine
  subroutine gpu_fill(n)
    integer, intent(in) :: n
    integer :: i
    do i = 1, n
      d%u(i) = d%u(i) + 1
    end do
    do i = 1, n
      plain(i) = plain(i) + 1
    end do
  end subroutine
  subroutine gpu_view(which)
    integer, intent(in) :: which
    real(8), pointer :: local(:), x(:)
    if (.not. allocated(d%u)) allocate(d%u(4))
    d%u = -5
    plain = -5
    select case (which)
    case (1)
      kept => d%u
      call gpu_fill(4)
      print *, 1, int(kept(1))
    case (2)
      kept => plain
      call gpu_fill(4)
      print *, 2, int(kept(1))
    case (3)
      kept => d%u(2:4)
      one => d%u(1)
      call gpu_fill(4)
      print *, 3, int(kept(1)), int(one)
    case (4)
      local => d%u
      call gpu_fill(4)
      print *, 4, int(local(1))
    case (5)
      call associate_kept()
      call gpu_fill(4)
      print *, 5, int(kept(1))
    case (6)
      nullify(kept)
      kept => d%u
      call gpu_fill(4)
      if (associated(kept)) print *, 6, int(kept(1))
    case (7)
      kept => d%u
      call gpu_fill(4)
      kept(1) = 7
      call gpu_fill(4)
      print *, 7, int(d%u(1))
    case (8)
      address = c_loc(d%u(1))
      call gpu_fill(4)
      call c_f_pointer(address, x, [4])
      print *, 8, int(x(1))
    case (9)
      address = c_loc(plain(1))
      call gpu_fill(4)
      call c_f_pointer(address, x, [4])
      x(1) = 7
      call gpu_fill(4)
      print *, 9, int(plain(1))
    end select
  end subroutine
  ! The Entry gets its array through a pointer.
  subroutine gpu_change(cells, k)
    type(frame), target, intent(inout) :: cells(:)
    integer, intent(in) :: k
    real(8), pointer, contiguous :: p(:)
    real(8), target :: x(4)
    procedure(gpu_double), pointer :: run
    p => cells(k)%u
    call gpu_double(p)
    plain(1) = sum(cells(k)%u)
    print *, 'component of an element', int(plain(1))
    call gpu_double(p)
    call show(cells(k))
    x = 1
    p => x
    call gpu_double(p)
    print *, 'variable', int(x(1))
    run => gpu_double
    call run(x)
    print *, 'Procedure pointer', int(x(1))
  end subroutine
  subroutine show(d)
    type(frame), intent(inout) :: d
    plain(2) = d%u(1)
    d%u(1) = 1
    print *, 'Dummy argument', int(plain(2))
  end subroutine
end module
