! An Entry keeps each array under the name of its Dummy argument.
module given
  use work
  implicit none
  type cell
    real(8) :: w(4) = 1
  end type
  type(cell) :: cells(3)
  real(8) :: whole(5), field(4) = 1
contains
  subroutine gpu_fill(z)
    real(8), intent(inout) :: z(4)
    integer :: i
    do i = 1, 4
      z(i) = 3 * i
    end do
  end subroutine
  subroutine gpu_run()
    real(8) :: w(5), a(4), b(4), y(4,2)
    real(8), allocatable :: from(:), to(:)
    integer :: k
    w = 1
    call gpu_add(w, 2 * w)
    print *, 'beside an expression', int(w(2))
    w = 1
    call gpu_fill(w(2:))
    print *, 'part of a local array', int(w(3))
    do k = 1, 5
      whole(k) = k
    end do
    call gpu_fill(whole(2:))
    print *, 'part of a module array', int(whole(3))
    a = 1
    call gpu_scale(a(1), 4)
    print *, 'from an element on', int(a)
    b = 4
    call gpu_scale(b, int(b(1)))
    print *, 'read in the same call', int(b)
    if (b(1) > 0) call gpu_scale(b, 4)
    print *, 'read in the condition', int(b)
    do k = 1, 3
      call gpu_double(cells(k)%w)
    end do
    print *, 'component of an element', int(cells(3)%w)
    y = 1
    associate (s => y(:,1))
      call gpu_double(s)
      print *, 'associate name', int(s(1)), int(y(2,1))
    end associate
    call gpu_double(y(4:1:-1,2))
    print *, 'reversed', int(y(1,2))
    allocate(from(4), source=1d0)
    call gpu_double(from)
    call move_alloc(from, to)
    print *, 'moved', int(to)
  end subroutine
end module
