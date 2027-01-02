! Array statements whose loops would mean something else.
module steps
  implicit none
  type box
    integer :: v = 1
  end type
  integer :: calls = 0
  interface assignment(=)
    module procedure set_flag, give
  end interface
contains
  subroutine gpu_step(m, n, y)
    integer, intent(inout) :: m(:,:), y(:)
    integer, intent(in) :: n
    character(3) :: words(2)
    character(:), allocatable :: names(:)
    integer, allocatable :: part(:,:)
    integer :: i, j, counts(2), total
    real(8) :: half
    type(box) :: r

    ! The loops would add up in an INTEGER.
    half = sum(m(1:n,1) * 0.5d0)
    print *, int(half)

    ! They would run before `j` is set.
    counts = [(count(m(1:n,j) > 0), j = 1, 2)]
    print *, counts
    forall (j = 1:2) counts(j) = count(m(1:n,j) > 0)
    print *, counts
    do i = 1, 1
      counts = [(count(m(1:n,j) > 0), j = 1, 2)]
    end do
    print *, counts

    ! They would call `next` for each column.
    total = sum(m(1:next(),1:2))
    print *, calls, total

    ! They would call it once more to compare the shapes.
    allocate (part(1,2))
    part = m(1:next(),:)
    print *, calls, shape(part)

    ! They would assign the values themselves.
    m(1:n,1) = .true.
    print *, m(1:n,1)
    y = r
    print *, y

    ! They would keep the length that `names` has.
    words = 'abc'
    allocate (character(1) :: names(n))
    names = words(1:n)
    print *, names
  end subroutine

  integer function next()
    calls = calls + 1
    next = calls
  end function

  subroutine set_flag(m, flag)
    integer, intent(inout) :: m(:)
    logical, intent(in) :: flag
    m = merge(5, 0, flag)
  end subroutine

  subroutine give(z, r)
    integer, intent(out) :: z(:)
    type(box), intent(in) :: r
    z = 5 * r%v
  end subroutine
end module
