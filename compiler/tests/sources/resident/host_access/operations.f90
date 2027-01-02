! Defined operations and assignments hand their operands to Entries.
module operations
  implicit none
  type domain
    integer :: lo(3) = [2, 1, 3], hi(3) = [5, 4, 6]
    real(8), allocatable :: buffer(:)
  end type
  type pair
    real(8) :: total = 0
  end type
  real(8) :: cache(4)
  interface operator(.measure.)
    module procedure gpu_measure
  end interface
  interface operator(+)
    module procedure gpu_add
  end interface
  interface assignment(=)
    module procedure gpu_assign, gpu_flatten
  end interface
contains
  function gpu_measure(x) result(t)
    real(8), intent(in) :: x(:)
    type(pair) :: t
    integer :: i
    do i = 1, size(x)
      cache(i) = 2 * x(i)
    end do
    t%total = sum(cache)
  end function
  function gpu_add(t, x) result(r)
    type(pair), intent(in) :: t
    real(8), intent(in) :: x(:)
    type(pair) :: r
    integer :: i
    do i = 1, size(x)
      cache(i) = 3 * x(i)
    end do
    r%total = t%total + sum(cache)
  end function
  subroutine gpu_assign(t, x)
    type(pair), intent(inout) :: t
    real(8), intent(in) :: x(:)
    integer :: i
    do i = 1, size(x)
      cache(i) = x(i) + 1
    end do
    t%total = t%total + sum(cache)
  end subroutine
  subroutine gpu_run(x, total)
    real(8), intent(inout) :: x(:)
    real(8), intent(out) :: total
    type(pair) :: t
    integer :: k
    total = 0
    do k = 1, 3
      x(k) = k + 1
      t = .measure. (x(:))
      total = total + t%total
      x(1) = 7 * k
      t = t + x(4:1:-1)
      total = total + t%total
      x(2) = k
      t = 2 * x
      total = total + t%total
    end do
  end subroutine
  subroutine gpu_flatten(a1, a3)
    real(8), intent(out) :: a1(1:)
    real(8), intent(in) :: a3(1:,1:,1:)
    integer :: j, k, s1, s2, off2, off3
    s1 = size(a3, 1)
    s2 = size(a3, 2)
    off3 = 0
    do k = 1, size(a3, 3)
      off2 = 0
      do j = 1, size(a3, 2)
        a1(off2+off3+1:off2+off3+s1) = a3(:,j,k)
        off2 = off2 + s1
      end do
      off3 = off3 + s1*s2
    end do
  end subroutine
  subroutine gpu_step(u)
    real(8), contiguous, intent(inout) :: u(-1:,-1:,-1:)
    integer :: i, j, k
    do k = -1, ubound(u, 3)
      do j = -1, ubound(u, 2)
        do i = -1, ubound(u, 1)
          u(i,j,k) = 2 * u(i,j,k) + i + 10 * j + 100 * k
        end do
      end do
    end do
  end subroutine
  subroutine gpu_fill(d, u, unit)
    type(domain), intent(inout) :: d
    real(8), contiguous, intent(in) :: u(-1:,-1:,-1:)
    integer, intent(in) :: unit
    integer, parameter :: offset = 1
    integer :: n
    d%buffer(0) = unit
    n = product(d%hi - d%lo + 1)
    d%buffer(offset:offset+n-1) = &
      u(d%lo(1):d%hi(1), d%lo(2):d%hi(2), d%lo(3):d%hi(3))
    print *, unit, int(sum(d%buffer)), int(d%buffer(0:5))
  end subroutine
end module
