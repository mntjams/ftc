module loops
  implicit none
  real(8) :: u(8) = 1
  real(8), allocatable :: seen(:)
contains
  subroutine gpu_step()
    integer :: i
    do i = 1, 8
      u(i) = 2 * u(i)
    end do
  end subroutine
  real(8) function gpu_relax(factor)
    real(8), intent(in) :: factor
    integer :: i
    do i = 1, 8
      u(i) = u(i) * factor
    end do
    gpu_relax = factor
  end function
  pure real(8) function pick(x)
    real(8), intent(in) :: x(:)
    pick = x(1)
  end function
  subroutine forward()
    call gpu_step()
  end subroutine
  subroutine gpu_run(which)
    integer, intent(in) :: which
    integer :: k
    select case (which)
    case (1)
      do k = 1, 3
        call gpu_step()
        seen(k) = u(1)
      end do
    case (2)
      do k = 1, 3
        seen(k) = u(1)
        call gpu_step()
      end do
    case (3)
      do k = 1, 3
        call gpu_step()
        associate (a => u(1))
          seen(k) = a
        end associate
      end do
    case (4)
      do k = 1, 3
        call gpu_step()
        block
          real(8) :: a
          a = u(1)
          seen(k) = a
        end block
      end do
    case (5)
      do k = 1, 3
        call gpu_step()
        if (u(1) > 2) seen(k) = k
      end do
    case (6)
      do k = 1, 3
        call gpu_step()
        write (*, *) int(u(1))
        seen(k) = k
      end do
    case (7)
      do 10 k = 1, 3
        call gpu_step()
        seen(k) = u(1)
10    continue
    case (8)
      do k = 1, 3
        call gpu_step()
        seen(k) = pick(u)
      end do
    case (9)
      do k = 1, 3
        call forward()
        seen(k) = u(1)
      end do
    case (10)
      if (gpu_relax(2d0) > 0) seen(1) = u(1)
    case (11)
      do k = 1, 3
        seen(k) = gpu_relax(2d0)
        seen(k) = u(1)
      end do
    case (12)
      k = 0
      do while (k < 3)
        k = k + 1
        call gpu_step()
        seen(k) = u(1)
      end do
    end select
  end subroutine
end module
