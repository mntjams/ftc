! Each array ends, and another one may stand in its place in the next call.
module endings
  use work
  implicit none
  type point
    real(8) :: x = 1, y = 1
  end type
  type box
    real(8) :: v(4)
  end type
contains
  subroutine gpu_run(x, which, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: which, k
    select case (which)
    case (1)
      call by_statement(x, k)
    case (2)
      call by_element(x, k)
    case (3)
      call twice(x, k)
    case (4)
      call by_pointer(x, k)
    case (5)
      call gpu_by_statement(x, k)
    case (6)
      call gpu_by_target(x, k)
    case (7)
      call gpu_implicit(x, k)
    case (8)
      call gpu_in_allocatable(x, k)
    end select
  end subroutine
  subroutine by_statement(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    real(8) :: t(:)
    allocatable :: t
    allocate(t(4))
    t = k
    call gpu_add(x, t)
  end subroutine
  subroutine by_element(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    type(box) :: b(2)
    b(2)%v = k
    call gpu_add(x, b(2)%v)
  end subroutine
  subroutine twice(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    real(8) :: t(4)
    t = k
    call gpu_add(t, 2 * t)
    x = x + t
  end subroutine
  subroutine by_pointer(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    real(8), target :: t(4)
    real(8), pointer :: p(:)
    t = k
    p => t
    call gpu_add(x, p)
  end subroutine
  subroutine gpu_by_statement(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    real(8) :: t(4)
    integer :: i, other
    save other
    do i = 1, 4
      t(i) = k
    end do
    do i = 1, 4
      x(i) = x(i) + t(i)
    end do
  end subroutine
  subroutine gpu_by_target(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    real(8) :: t(4)
    target t
    t = k
    call gpu_add(x, t)
  end subroutine
  subroutine gpu_implicit(x, k)
    implicit real(8) (t)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    dimension t(4)
    t = k
    call gpu_add(x, t)
  end subroutine
  subroutine gpu_in_allocatable(x, k)
    real(8), intent(inout) :: x(:)
    integer, intent(in) :: k
    type(box), allocatable :: b
    allocate(b)
    b%v = k
    call gpu_add(x, b%v)
  end subroutine
  function gpu_twice(x) result(y)
    real(8), intent(in) :: x(:)
    real(8) :: y(size(x))
    y = x
    call gpu_double(y)
  end function
  function gpu_make() result(a)
    type(point) :: a(4)
    integer :: i
    do i = 1, 4
      a(i)%x = 2 * a(i)%x
    end do
  end function
  subroutine gpu_sum(x, w)
    real(8), intent(inout) :: x(:)
    real(8), intent(in) :: w(:,:)
    real(8), allocatable :: t(:)
    integer :: k
    do k = 1, 3
      t = w(:,k) * k
      call gpu_add(x, t)
      deallocate(t)
    end do
  end subroutine
  subroutine gpu_large(x)
    integer, intent(inout) :: x(:)
    integer :: i
    block
      integer :: w(2000)
      target :: w
      do i = 1, 2000
        w(i) = x(i) + 1
      end do
      do i = 1, 2000
        x(i) = 2 * w(i)
      end do
    end block
  end subroutine
end module
