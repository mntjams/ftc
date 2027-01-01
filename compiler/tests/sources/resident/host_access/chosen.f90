! An Entry would keep the temporary that a call hands its Routine.
! FTC does not know the Routine, or which argument each place gets.
module chosen
  use work
  implicit none
  abstract interface
    subroutine step(a, b)
      real(8), intent(inout) :: a(:)
      real(8), intent(in) :: b(:)
    end subroutine
  end interface
  procedure(step), pointer :: add => null()
  real(8), target :: u(4) = 1, v(8) = 1
contains
  subroutine gpu_by_place()
    integer :: k
    do k = 1, 3
      call add(u, k * v(1:4))
      v(k) = v(k) + k
      call add(u, v(1:8:2))
    end do
    print *, 'place', int(u), int(v)
  end subroutine
  subroutine gpu_by_name()
    integer :: k
    do k = 1, 3
      call add(b=k * v(1:4), a=u)
      v(k) = v(k) + k
      call through(gpu_add, k)
    end do
    print *, 'name', int(u), int(v)
  end subroutine
  subroutine through(add_to, k)
    procedure(step) :: add_to
    integer, intent(in) :: k
    call add_to(b=k * v(1:4), a=u)
    call add_to(b=v(1:8:2), a=u)
  end subroutine
  ! Host code changes what the Entry keeps, in the same loop.
  subroutine gpu_beside()
    integer :: k
    do k = 1, 3
      call add(u, v(1:4))
      u(k) = u(k) + k
      if (u(4) > 20) v(k) = 0
    end do
    print *, 'beside', int(u), int(v)
  end subroutine
end module
