! The same elements go by two names, and one Entry keeps a component of all.
module elements
  implicit none
  type cell
    real(8) :: w(4)
    real(8) :: s = 3
  end type
  type(cell), target :: objs(4)
contains
  subroutine gpu_lift()
    integer :: i, k
    do k = 1, 4
      do i = 1, 4
        objs(k)%w(i) = objs(k)%w(i) + 1
      end do
    end do
    do k = 1, 4
      objs(k)%s = objs(k)%s + 1
    end do
  end subroutine
  subroutine show(d)
    type(cell), intent(in) :: d
    print *, 'show', int(d%w(1)), int(d%s)
  end subroutine
  subroutine gpu_step(d, which)
    type(cell), target, intent(inout) :: d
    integer, intent(in) :: which
    integer :: i, k
    type(cell) :: c
    type(cell), pointer :: p
    do k = 1, 4
      do i = 1, 4
        objs(k)%w(i) = objs(k)%w(i) + 1
      end do
    end do
    do k = 1, 4
      objs(k)%s = objs(k)%s + 1
    end do
    select case (which)
    case (1)
      print *, 1, int(d%w(1))
    case (2)
      print *, 2, int(sum(d%w))
    case (3)
      c = d
      print *, 3, int(c%w(1)), int(c%s)
    case (4)
      call show(d)
    case (5)
      p => objs(3)
      call gpu_lift()
      print *, 5, int(p%w(1)), int(p%s)
    case (6)
      print *, 6, int(d%s)
    case (7)
      d%w(1) = 7
      call gpu_lift()
      print *, 7, int(objs(3)%w(1))
    case (8)
      d%s = 7
      call gpu_lift()
      print *, 8, int(objs(3)%s)
    case (9)
      call show(objs(3))
    case (10)
      call poly(d)
    end select
  end subroutine
  subroutine poly(d)
    class(cell), target, intent(inout) :: d
    print *, 10, int(d%w(1)), int(d%s)
    d%w(1) = 7
    call gpu_lift()
    print *, 10, int(objs(3)%w(1))
  end subroutine
  subroutine gpu_outer(d)
    type(cell), target, intent(inout) :: d
    integer :: i
    call gpu_lift()
    print *, 'outer', int(d%w(1)), int(d%s)
    do i = 1, 4
      d%w(i) = 2 * d%w(i)
    end do
    print *, 'by the element', int(objs(3)%w(1))
    call gpu_lift()
  end subroutine
  ! A pointer at one element is handed on.
  subroutine gpu_total(cells, total)
    type(cell), target, intent(inout) :: cells(:)
    real(8), intent(out) :: total
    type(cell), pointer :: c
    integer :: i
    c => cells(2)
    do i = 1, size(cells)
      cells(i)%s = 2 * cells(i)%s
    end do
    total = 0
    call add_up(c, total)
    do i = 1, size(cells)
      cells(i)%s = 2 * cells(i)%s
    end do
    call add_up(c, total)
  end subroutine
  subroutine add_up(c, total)
    type(cell), intent(inout) :: c
    real(8), intent(inout) :: total
    total = total + c%s
    c%s = c%s + 1
  end subroutine
end module
