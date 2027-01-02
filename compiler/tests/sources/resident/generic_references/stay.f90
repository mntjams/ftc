! The assignment in `weigh` runs neither routine of `assignment(=)`.
! `flatten` holds an Entry, so a call of it would end the stay.
module points
  implicit none
  type point
    integer :: at
    real(8) :: weight
  end type
  type raw_point
    integer :: at
  end type
  interface assignment(=)
    module procedure from_raw
  end interface
  type(point), allocatable :: walls(:)
contains
  subroutine from_raw(p, r)
    type(point), intent(out) :: p
    type(raw_point), intent(in) :: r
    p%at = r%at
    p%weight = 1
  end subroutine
  pure function weigh(p, u) result(s)
    type(point), intent(in) :: p
    real(8), intent(in) :: u(:)
    real(8) :: s
    s = scaled(p%weight, u(p%at))
  end function
  pure function scaled(w, x) result(s)
    real(8), intent(in) :: w, x
    real(8) :: s
    s = w * x
  end function
end module

module frames
  implicit none
  interface assignment(=)
    module procedure flatten
  end interface
contains
  subroutine flatten(line, plane)
    real(8), contiguous, intent(out) :: line(:)
    real(8), contiguous, intent(in) :: plane(:, :)
    integer :: i, j
    !$omp parallel do
    do j = 1, size(plane, 2)
      do i = 1, size(plane, 1)
        line(i + size(plane, 1) * (j - 1)) = plane(i, j)
      end do
    end do
  end subroutine
end module

module flow
  implicit none
  real(8), allocatable :: visc(:), u(:)
contains
  subroutine read_walls()
    use points, only: walls, raw_point, assignment(=)
    integer :: i
    allocate (walls(3))
    do i = 1, 3
      walls(i) = raw_point(2 * i)
      walls(i)%weight = 0.5d0 * i * walls(i)%weight
    end do
  end subroutine
  subroutine step()
    use points, only: walls, weigh
    integer :: i
    !$fort enter
    do i = 1, size(u)
      visc(i) = 2 * u(i)
    end do
    do i = 1, size(walls)
      visc(walls(i)%at) = weigh(walls(i), visc)
    end do
    do i = 1, size(u)
      u(i) = u(i) + visc(i)
    end do
  end subroutine
end module
