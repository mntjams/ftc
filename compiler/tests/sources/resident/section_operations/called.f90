module called
  implicit none
  integer, parameter :: knd = kind(1d0)
  real(knd), parameter :: factors(3) = [1, 2, 3]
  integer :: ticks = 0

  type field
    real(knd), allocatable :: u(:,:,:)
  end type

contains

  ! Host code: it counts in a module variable.
  subroutine tick(k)
    integer, intent(in) :: k
    ticks = ticks + k
  end subroutine

  subroutine fill_part(u, n, m)
    real(knd), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n, m
    integer :: i, j, k
    do k = 1, 2
      call tick(k)
      do j = 1, m
        do i = 1, m
          u(1:n,i,j) = u(1:n,i,j) + ticks
        end do
      end do
    end do
  end subroutine

  subroutine scale_part(u, n, m)
    real(knd), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n, m
    integer :: i, j, k
    do k = 1, 2
      call tick(k)
      do j = 1, m
        do i = 1, m
          u(1:n,i,j) = 2*u(1:n,i,j) + 1
        end do
      end do
    end do
  end subroutine

  subroutine sum_part(u, w, n, m)
    real(knd), intent(in) :: u(:,:,:)
    real(knd), intent(inout) :: w(:,:)
    integer, intent(in) :: n, m
    integer :: i, j, k
    do k = 1, 2
      call tick(k)
      do j = 1, m
        do i = 1, m
          w(i,j) = w(i,j) + sum(u(1:n,i,j))
        end do
      end do
    end do
  end subroutine

  subroutine sum_whole(u, w, m)
    real(knd), intent(in) :: u(:,:,:)
    real(knd), intent(inout) :: w(:,:)
    integer, intent(in) :: m
    integer :: i, j, k
    real(knd) :: s
    do k = 1, 2
      call tick(k)
      do j = 1, m
        do i = 1, m
          s = sum(u(:,i,j))
          w(i,j) = w(i,j) + s
        end do
      end do
    end do
  end subroutine

  subroutine fill_one_loop(u, n, m)
    real(knd), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n, m
    integer :: j, k
    do k = 1, 2
      call tick(k)
      do j = 1, m
        u(1:n,1,j) = k
      end do
    end do
  end subroutine

  subroutine fill_component(d, m)
    type(field), intent(inout) :: d
    integer, intent(in) :: m
    integer :: i, j, k
    do k = 1, 2
      call tick(k)
      do j = 1, m
        do i = 1, m
          d%u(:,i,j) = d%u(:,i,j) + k
        end do
      end do
    end do
  end subroutine

  ! The front end takes three elements as they stand.
  subroutine fill_constant(u, m)
    real(knd), intent(inout) :: u(:,:,:)
    integer, intent(in) :: m
    integer :: i, j, k
    do k = 1, 2
      call tick(k)
      do j = 1, m
        do i = 1, m
          u(1:3,i,j) = k
        end do
      end do
    end do
  end subroutine

  ! In the routines below, the section stands directly beside a CALL.
  subroutine fill_beside(u, n)
    real(knd), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n
    integer :: k
    do k = 1, 2
      call tick(k)
      u(1:n,1,k) = u(1:n,1,k) + ticks
      call tick(k)
    end do
  end subroutine

  subroutine fill_whole_beside(u)
    real(knd), intent(inout) :: u(:,:,:)
    integer :: k
    do k = 1, 2
      u(:,1,k) = ticks
      call tick(k)
    end do
  end subroutine

  subroutine fill_component_beside(d)
    type(field), intent(inout) :: d
    integer :: k
    do k = 1, 2
      call tick(k)
      d%u(:,1,k) = d%u(:,1,k) + ticks
    end do
  end subroutine

  subroutine fill_array_beside(w)
    real(knd), intent(inout) :: w(:,:)
    integer :: k
    do k = 1, 2
      w = w + ticks
      call tick(k)
    end do
  end subroutine

  subroutine mask_beside(u, n)
    real(knd), intent(inout) :: u(:,:,:)
    integer, intent(in) :: n
    integer :: k
    do k = 1, 2
      call tick(k)
      where (u(1:n,1,k) > ticks) u(1:n,1,k) = ticks
    end do
  end subroutine

  ! In the routines below, the call reaches a **Helper**.
  ! The whole loop is one Entry.
  subroutine halve(x)
    real(knd), intent(inout) :: x
    x = x/2
  end subroutine

  subroutine fill_beside_helper(u, w, n, m)
    real(knd), intent(inout) :: u(:,:,:), w(:,:)
    integer, intent(in) :: n, m
    integer :: j, k
    do k = 1, m
      do j = 1, m
        call halve(w(j,k))
        u(1:n,j,k) = u(1:n,j,k) + w(j,k)
        u(1:n,j,k) = u(1:n,j,k) + sum(u(:,j,k))
      end do
    end do
  end subroutine

  ! The front end takes both sections as they stand.
  subroutine scale_beside_helper(u, w, m)
    real(knd), intent(inout) :: u(:,:,:), w(:,:)
    integer, intent(in) :: m
    integer :: k
    do k = 1, m
      call halve(w(1,k))
      w(:,k) = w(:,k)*2
      u(1:3,1,k) = factors*w(1,k)
    end do
  end subroutine
end module
