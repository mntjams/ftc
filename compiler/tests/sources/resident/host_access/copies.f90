! The storage of each argument ends with the call.
! What stands there next must not meet what the domain kept of it.
module copies
  use work
  implicit none
  type point
    real(8) :: x = 1, y = 1
  end type
  type box
    real(8) :: v(4)
  end type
  type base
  end type
  type, extends(base) :: big
    type(point), allocatable :: points(:)
  end type
contains
  subroutine other()
    real(8) :: junk(64)
    junk = -3
    if (sum(junk) > 0) print *, junk
  end subroutine
  subroutine gpu_add_box(x, b)
    real(8), intent(inout) :: x(:)
    type(box), intent(in) :: b
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + b%v(i)
    end do
  end subroutine
  subroutine gpu_add_fixed(x, t)
    real(8), intent(inout) :: x(:)
    real(8), intent(in) :: t(4)
    integer :: i
    do i = 1, size(x)
      x(i) = x(i) + t(i)
    end do
  end subroutine
  function twice(w)
    real(8), intent(in) :: w(:)
    real(8) :: twice(size(w))
    twice = 2 * w
  end function
  subroutine gpu_raise(z)
    real(8), intent(inout) :: z(4,4)
    integer :: i, j
    do j = 1, 4
      do i = 1, 4
        z(i,j) = z(i,j) + 1
      end do
    end do
  end subroutine
  subroutine gpu_pass(x, w, which)
    real(8), intent(inout) :: x(:), w(:)
    integer, intent(in) :: which
    integer :: order(4) = [4, 3, 2, 1]
    type(point), target :: points(4)
    type(big) :: q
    real(8), pointer :: p(:)
    complex(8) :: z(4)
    select case (which)
    case (1)
      call gpu_add(x, w([4, 3, 2, 1]))
    case (2)
      call gpu_add(x, w(order))
    case (3)
      points%x = w
      p => points%x
      call gpu_add(x, p)
    case (4)
      z = w
      call gpu_add(x, z%re)
    case (5)
      call gpu_add_box(x, box(2 * w))
    case (6)
      allocate(q%points(4))
      q%points%x = w
      call hand_points(x, q)
    case (7)
      associate (t => 2 * w)
        call gpu_add(x, t)
      end associate
    case (8)
      call gpu_add(x, twice(w))
    case (9)
      call gpu_add_fixed(x, w(4:1:-1))
    case (10)
      call gpu_add(x, (w))
    end select
  end subroutine
  subroutine hand_points(x, q)
    real(8), intent(inout) :: x(:)
    class(base), intent(in) :: q
    select type (q)
    type is (big)
      call gpu_add(x, q%points%x)
    end select
  end subroutine
end module
