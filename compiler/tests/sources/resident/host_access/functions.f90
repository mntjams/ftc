! Functions inside a Routine, and functions whose result is a pointer.
module functions
  use work
  implicit none
  type window
    real(8), pointer :: p(:) => null()
  end type
  type(window), target :: kept
  real(8), target :: u(4) = 1
  real(8) :: total = 0
contains
  subroutine gpu_call()
    integer :: i
    call gpu_double(u)
    total = add_own(3)
    print *, 'own', int(total)
    do i = 1, 3
      total = total + add_own(i)
      call gpu_double(u)
    end do
    print *, 'loop', int(total), int(u)
  contains
    ! The array ends with the function, and the stay goes on.
    real(8) function add_own(k)
      integer, intent(in) :: k
      real(8) :: t(4)
      t = k
      call gpu_double(t)
      add_own = sum(t)
    end function
  end subroutine
  subroutine gpu_change()
    call gpu_double(u)
    total = add_host()
    call gpu_double(u)
    print *, 'host', int(total), int(u)
  contains
    real(8) function add_host()
      add_host = sum(u)
      u(1) = 3
    end function
  end subroutine
  subroutine gpu_associate()
    call gpu_double(u)
    associate (p => view(u), q => 2 * u)
      associate (r => p, s => q)
        call gpu_double(u)
        total = p(1) + q(1)
        call gpu_double(u)
        total = total + sum(r) + sum(s)
      end associate
    end associate
    print *, 'associated', int(total), int(u)
  end subroutine
  subroutine gpu_look()
    kept%p => u
    call gpu_double(u)
    associate (v => look_at(u))
      call gpu_double(u)
      total = v%p(1)
    end associate
    associate (v => find())
      associate (q => v%p)
        call gpu_double(u)
        q(2) = total + q(1)
      end associate
    end associate
    select type (v => find())
    type is (window)
      call gpu_double(u)
      total = total + v%p(3)
    end select
    print *, 'object', int(total), int(u)
  end subroutine
  function look_at(x) result(v)
    real(8), target, intent(in) :: x(:)
    type(window) :: v
    v%p => x
  end function
  function find() result(v)
    class(window), pointer :: v
    v => kept
  end function
  function view(x) result(p)
    real(8), target, intent(in) :: x(:)
    real(8), pointer :: p(:)
    p => x
  end function
end module
