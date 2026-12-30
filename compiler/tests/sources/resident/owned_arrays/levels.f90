module levels
  implicit none
  type lev
    real(8), allocatable :: arr(:,:), rhs(:,:)
  end type
  type(lev), allocatable :: phi(:)
  real(8) :: seen(7,7)
contains
  ! One Entry over the selected level. The halo stays as it is.
  subroutine smooth(l)
    integer, intent(in) :: l
    integer :: i, j
    do j = lbound(phi(l)%arr,2) + 1, ubound(phi(l)%arr,2) - 1
      do i = lbound(phi(l)%arr,1) + 1, ubound(phi(l)%arr,1) - 1
        phi(l)%arr(i,j) = 2 * phi(l)%arr(i,j) + phi(l)%rhs(i,j)
      end do
    end do
  end subroutine

  ! Another Entry, which writes the array through an associate name.
  subroutine shift(l, m)
    integer, intent(in) :: l, m
    integer :: i, j
    associate (a => phi(l)%arr)
      do j = lbound(a,2) + 1, ubound(a,2) - 1
        do i = lbound(a,1) + 1, ubound(a,1) - 1
          a(i,j) = phi(l)%arr(i,j) + m
        end do
      end do
    end associate
  end subroutine

  ! With `m` zero, `phi` need not be there nor hold `l`.
  subroutine shift_if(l, m, n)
    integer, intent(in) :: l, m, n
    integer :: i
    do i = 1, n
      if (m > 0) phi(l)%arr(i,1) = phi(l)%arr(i,1) + m
    end do
  end subroutine

  subroutine look(a)
    real(8), intent(in) :: a(:,:)
    integer :: i, j
    do j = 1, 7
      do i = 1, 7
        seen(i,j) = a(i,j)
      end do
    end do
  end subroutine

  ! Fortran frees `work` at the end. No Host access stands there.
  subroutine visit()
    real(8), allocatable :: work(:,:)
    allocate(work(7,7), source=9d0)
    call look(work)
    ! This waits until the launch has read `work`.
    print *, int(seen(1,1))
  end subroutine

  subroutine add(a, l)
    real(8), intent(in) :: a(:,:)
    integer, intent(in) :: l
    integer :: i, j
    do j = 1, 4
      do i = 1, 4
        phi(l)%arr(i,j) = phi(l)%arr(i,j) + a(i,j)
      end do
    end do
  end subroutine

  ! The host runs the loop, and only calls in it name `work`.
  subroutine correct(l, corner)
    integer, intent(in) :: l
    real(8), intent(out) :: corner(2)
    real(8), allocatable :: work(:,:)
    integer :: k
    allocate(work(7,7), source=4d0)
    do k = 1, 2
      call add(work, l)
      corner(k) = k
    end do
    deallocate(work)
  end subroutine

  subroutine create(l, low, high)
    integer, intent(in) :: l, low(2), high(2)
    integer :: i, j
    if (allocated(phi(l)%arr)) deallocate(phi(l)%arr, phi(l)%rhs)
    allocate(phi(l)%arr(low(1):high(1),low(2):high(2)), source=-5d0)
    allocate(phi(l)%rhs(low(1):high(1),low(2):high(2)))
    do j = low(2), high(2)
      do i = low(1), high(1)
        phi(l)%rhs(i,j) = i + 10 * j
      end do
    end do
  end subroutine

  subroutine show(l)
    integer, intent(in) :: l
    print *, lbound(phi(l)%arr), ubound(phi(l)%arr)
    print *, int(phi(l)%arr)
  end subroutine

  ! The host writes one element of an array that it knows by another name.
  subroutine poke(w, i, j, value)
    real(8), intent(inout) :: w(:,:)
    integer, intent(in) :: i, j, value
    w(i,j) = value
  end subroutine

  subroutine run()
    real(8) :: corner(2)
    integer :: k
    call shift_if(0, 0, 3)
    allocate(phi(2))
    call shift_if(3, 0, 3)
    call create(1, [-1, -1], [4, 3])
    call create(2, [0, 2], [3, 8])

    ! The host reads and writes between two Entries on one level.
    call smooth(1)
    print *, int(phi(1)%arr(0,0))
    phi(1)%arr(0,0) = 7
    call smooth(1)
    call show(1)
    call show(2)

    ! It writes the same array under other names.
    k = 1
    phi(k)%arr(1,1) = 100
    call smooth(1)
    call poke(phi(1)%arr, 4, 3, 200)
    call shift(1, 1)
    associate (b => phi(1))
      b%arr(3,1) = 300
    end associate
    call shift(1, 1)
    call show(1)

    ! The next Entries take the other level, then the first one again.
    call smooth(2)
    phi(2)%arr(1,3) = 11
    call smooth(2)
    call smooth(1)
    call show(1)
    call show(2)

    ! New allocations have other bounds.
    call create(1, [-2, 0], [2, 6])
    call smooth(1)
    call shift_if(1, 3, 2)
    call show(1)
    call show(2)
    phi(2) = phi(1)
    call smooth(2)
    call show(1)
    call show(2)

    ! The host reads each level after an Entry in the same loop.
    do k = 1, 2
      call smooth(k)
      print *, int(phi(k)%arr(1,3))
    end do

    ! A new table has new levels.
    deallocate(phi)
    allocate(phi(0:1))
    call create(0, [0, 2], [3, 8])
    call create(1, [-1, -1], [4, 3])
    call smooth(1)
    call show(1)

    ! A level usually gets the memory that `work` had.
    call visit()
    call create(1, [1, 1], [7, 7])
    call smooth(1)
    call show(1)

    ! Another `work` had it here.
    call create(1, [1, 1], [4, 4])
    call correct(1, corner)
    call show(1)
    call create(1, [1, 1], [7, 7])
    call smooth(1)
    call show(1)

    ! One Host access has to serve this loop, which stores a point at a time.
    do k = 1, 2
      call smooth(k - 1)
      corner(k) = phi(k - 1)%arr(1,2)
    end do
    print *, int(corner)
  end subroutine
end module
