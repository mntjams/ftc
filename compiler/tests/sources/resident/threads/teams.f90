! Threads run routines that would ask the domain if one thread ran them.
! Those of `arrays` have an array of their own, and `step` passes values on.
module teams
  use arrays, only: early, end_allocatable, end_automatic, end_block, return_in_branch
  use values, only: points, step
  implicit none
contains
  subroutine share(p, w)
    real(8), contiguous, intent(inout) :: p(:, :)
    real(8), contiguous, intent(in) :: w(:, :)
    integer :: j
    !$omp parallel do schedule(static, 1)
    do j = 1, size(p, 2)
      select case (mod(j, 8))
      case (0)
        call end_allocatable(p(:, j), w(:, j))
      case (1)
        call end_automatic(p(:, j), w(:, j))
      case (2)
        call end_block(p(:, j), w(:, j))
      case (3)
        call return_in_branch(p(:, j), w(:, j))
      case (4)
        call step('constructor', p(:, j), w(:, j), 10d0)
      case (5)
        call step('operation', p(:, j), w(:, j), 10d0)
      case (6)
        call step('field', p(:, j), w(:, j), 10d0)
      case (7)
        call step('function', p(:, j), w(:, j), 10d0)
      end select
    end do
  end subroutine
  subroutine grow(p)
    real(8), contiguous, intent(inout) :: p(:, :)
    integer :: i, j
    do j = 1, size(p, 2)
      do i = 1, size(p, 1)
        p(i, j) = p(i, j) + i + j
      end do
    end do
  end subroutine
end module
