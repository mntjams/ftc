! Loops whose directive promises independent iterations, though a routine that
! they call lets the iterations take turns.
module kernels
  implicit none
contains
  subroutine put(h, k)
    real(8), intent(inout) :: h(:)
    integer, intent(in) :: k
    !$omp critical
    h(k) = h(k) + 1
    !$omp end critical
  end subroutine

  integer function add(h, k)
    real(8), intent(inout) :: h(:)
    integer, intent(in) :: k
    !$omp critical
    h(k) = h(k) + 1
    !$omp end critical
    add = k
  end function

  subroutine through(h, k)
    real(8), intent(inout) :: h(:)
    integer, intent(in) :: k
    call &
      put(h, k)
  end subroutine

  subroutine count_split(h, idx, n)
    integer, intent(in) :: n, idx(n)
    real(8), intent(inout) :: h(:)
    integer :: i
    !$omp parallel do private(i)
    do i = 1, n
      call &
        put(h, idx(i))
    end do
  end subroutine

  subroutine count_split_word(h, idx, n)
    integer, intent(in) :: n, idx(n)
    real(8), intent(inout) :: h(:)
    integer :: i
    !$omp parallel do private(i)
    do i = 1, n
      ca&
      &ll put(h, idx(i))
    end do
  end subroutine

  subroutine count_through(h, idx, n)
    integer, intent(in) :: n, idx(n)
    real(8), intent(inout) :: h(:)
    integer :: i
    !$omp parallel do private(i)
    do i = 1, n
      call through(h, idx(i))
    end do
  end subroutine

  subroutine count_by_function(h, idx, n)
    integer, intent(in) :: n
    integer, intent(inout) :: idx(n)
    real(8), intent(inout) :: h(:)
    integer :: i
    !$omp parallel do private(i)
    do i = 1, n
      idx(i) = add(h, idx(i))
    end do
  end subroutine
end module
