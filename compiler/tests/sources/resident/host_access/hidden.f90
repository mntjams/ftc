! A whole USE of a module that no source holds may bring any name.
! What the host and other modules declare is unknown to FTC below it.
module passes
  use openacc
  implicit none
end module
module arrays
  implicit none
  type level
    real(8), allocatable :: a(:)
  end type
  type(level) :: levels(2)
  real(8), allocatable :: u(:)
  real(8), target :: fixed(4) = 1
end module
module hidden
  use work
  use arrays
  implicit none
  real(8) :: total = 0
contains
  ! As a multigrid solver does on its coarsest level.
  subroutine solve(k)
    use openacc
    integer, intent(in) :: k
    integer :: i
    do i = 1, 4
      total = total + levels(k)%a(i)
    end do
    levels(k)%a(1) = total
  end subroutine
  subroutine add_whole()
    use openacc
    total = total + sum(u)
    u(2) = total
  end subroutine
  subroutine add_element()
    use openacc
    total = total + u(1)
  end subroutine
  subroutine add_associated(k)
    use openacc
    integer, intent(in) :: k
    associate (p => levels(k)%a, q => u(2:3))
      total = total + p(1)
      q(1) = total
    end associate
  end subroutine
  subroutine add_beside()
    use arrays
    use openacc
    total = total + sum(u)
    u(1) = total
  end subroutine
  subroutine add_passed_on()
    use passes
    total = total + sum(u)
    u(3) = total
  end subroutine
  subroutine launch()
    use openacc
    call gpu_double(u)
  end subroutine
  subroutine hand_on()
    use openacc
    call add_one(u)
  end subroutine
  subroutine add_one(x)
    real(8), intent(inout) :: x(:)
    x(1) = x(1) + 1
  end subroutine
  subroutine read_in_bound()
    use openacc
    integer :: local(int(u(1)))
    total = total + size(local)
  end subroutine
  subroutine renew()
    use openacc
    deallocate(u)
    allocate(u(4), source=3d0)
  end subroutine
  subroutine change_by_pointer()
    use openacc
    real(8), pointer :: p(:)
    p => fixed
    p(1) = 5
  end subroutine
  subroutine gpu_levels(k)
    integer, intent(in) :: k
    call gpu_double(levels(k)%a)
    call solve(k)
    call gpu_double(levels(k)%a)
    print *, 'component', int(total), int(levels(k)%a)
    call gpu_double(u)
    call gpu_double(levels(k)%a)
    call add_associated(k)
    call gpu_double(u)
    print *, 'associated', int(total), int(u)
  end subroutine
  subroutine gpu_whole()
    call gpu_double(u)
    call add_whole()
    call gpu_double(u)
    print *, 'whole', int(total), int(u)
    call gpu_double(u)
    call add_element()
    call gpu_double(u)
    call add_beside()
    call gpu_double(u)
    call add_passed_on()
    call gpu_double(u)
    print *, 'other', int(total), int(u)
  end subroutine
  subroutine gpu_calls()
    call gpu_double(u)
    call hand_on()
    call gpu_double(u)
    print *, 'handed', int(u)
    u = 1
    call gpu_double(u)
    call read_in_bound()
    print *, 'bound', int(total)
    call gpu_double(u)
    call renew()
    call gpu_double(u)
    print *, 'renewed', int(u)
    call gpu_double(fixed)
    call change_by_pointer()
    call gpu_double(fixed)
    print *, 'pointer', int(fixed)
  end subroutine
  ! The names in the selected Routine itself.
  subroutine gpu_beside(k)
    use openacc
    integer, intent(in) :: k
    call gpu_double(u)
    u(1) = u(1) + 1
    call gpu_double(u)
    total = total + sum(u)
    call gpu_double(levels(k)%a)
    levels(k)%a(1) = 7
    call gpu_double(levels(k)%a)
  end subroutine
end module
