module stores
  implicit none
  real(8) :: stored(24, 2) = 1, renamed(24, 2) = 1
end module
! Routines whose own array an Entry binds, by the way that the array ends.
module arrays
  use stores, only: stored
  implicit none
  logical :: early = .false.
  type box
    real(8), allocatable :: v(:)
  end type
  type point
    real(8) :: x = 1, y(24) = 1
  end type
contains
  subroutine divide(p, v)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: v(:)
    integer :: i
    do i = 1, size(p)
      p(i) = p(i) / v(i)
    end do
  end subroutine
  ! As ELMM's fluxes in MomentumDiffusion_4ord_5point.
  subroutine end_allocatable(p, w)
    real(8), contiguous, intent(inout) :: p(:)
    real(8), contiguous, intent(in) :: w(:)
    real(8), allocatable :: v(:)
    integer :: i
    allocate(v(0:size(w)))
    do i = 1, size(w)
      v(i) = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(i)
    end do
  end subroutine
  subroutine end_assigned(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
  end subroutine
  subroutine end_automatic(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(size(w))
    v = 2 * w
    call divide(p, v)
  end subroutine
  subroutine end_fixed(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(24)
    v = 2 * w
    call divide(p, v)
  contains
    subroutine idle()
    end subroutine
  end subroutine
  ! The loop gets each element of so short an array by value.
  subroutine end_short(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(4)
    integer :: i, k
    v = w(1:4)
    call double(v)
    do i = 1, size(p)
      do k = 1, 4
        p(i) = p(i) / v(k)
      end do
    end do
  end subroutine
  subroutine end_block(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    block
      real(8) :: v(size(w))
      v = 2 * w
      call divide(p, v)
    end block
  end subroutine
  subroutine end_exit(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    integer :: k
    do k = 1, 2
      block
        real(8) :: v(size(w))
        v = 2 * w
        call divide(p, v)
        if (early) then
          exit
        end if
      end block
    end do
  end subroutine
  ! Nothing gets the storage of the array after the program stopped.
  subroutine end_unless_stopped(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    block
      real(8) :: v(24)
      v = w
      call double(v)
      if (.not. early) then
        error stop nint(v(1))
      end if
      if (.not. early) stop nint(v(2))
      call divide(p, v)
    end block
  end subroutine
  subroutine end_object(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    type(box) :: b
    integer :: i
    allocate(b%v(size(w)))
    do i = 1, size(w)
      b%v(i) = 2 * w(i)
    end do
    call divide(p, b%v)
  end subroutine
  ! Generated code takes the address of `v`.
  subroutine end_objects(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    type(point) :: v(24)
    integer :: i
    do i = 1, size(w)
      v(i)%x = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(i)%x
    end do
  end subroutine
  subroutine end_objects_after_call(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    type(point) :: v(size(w))
    call double_points(v)
    p(1) = p(1) / v(1)%x
  end subroutine
  subroutine end_objects_in_block(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    block
      type(point) :: v(size(w))
      call double_points(v)
      p(1) = p(1) / v(1)%x
    end block
  end subroutine
  subroutine end_objects_of_host(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    type(point) :: v(24)
    call fill()
    p(1) = p(1) / v(1)%x
  contains
    subroutine fill()
      integer :: i
      do i = 1, size(w)
        v(i)%x = 2 * w(i)
      end do
    end subroutine
  end subroutine
  subroutine end_component_of_element(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    type(point) :: v(3)
    integer :: i
    do i = 1, size(w)
      v(2)%y(i) = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(2)%y(i)
    end do
  end subroutine
  subroutine double_points(points)
    type(point), intent(inout) :: points(:)
    integer :: i
    do i = 1, size(points)
      points(i)%x = 2 * points(i)%x
    end do
  end subroutine
  ! Not selected: its caller sees to the array.
  subroutine hand_on(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    allocate(v(size(w)))
    call copy(v, w)
    call divide(p, v)
  end subroutine
  subroutine copy(v, w)
    real(8), intent(out) :: v(:)
    real(8), intent(in) :: w(:)
    integer :: i
    do i = 1, size(w)
      v(i) = 2 * w(i)
    end do
  end subroutine
  subroutine return_early(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    if (early) return
    p = p + v
  end subroutine
  subroutine return_in_branch(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    if (early) then
      return
    end if
    p = p + v
  end subroutine
  subroutine return_after_read(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(size(w))
    v = 2 * w
    call double(v)
    if (v(1) > 0) return
    p = p + v
  end subroutine
  ! The name of the array means something else where control leaves.
  subroutine hide_by_associate(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(24)
    v = 2 * w
    call divide(p, v)
    associate (v => stored(:, 1))
      call double(v)
      if (early) return
    end associate
    p = p + v
  end subroutine
  subroutine hide_from_exit(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    part: block
      real(8) :: v(24)
      v = 2 * w
      call divide(p, v)
      associate (v => stored(:, 1))
        call double(v)
        if (early) exit part
      end associate
      p = p + v
    end block part
  end subroutine
  subroutine hide_by_use(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8) :: v(24)
    v = 2 * w
    call divide(p, v)
    block
      use stores, only: v => renamed
      call double(v(:, 1))
      if (early) return
    end block
    p = p + v
  end subroutine
  subroutine hide_by_declaration(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    block
      integer :: v
      v = size(w)
      if (v > 3) return
    end block
    p = p + v
  end subroutine
  subroutine hide_by_guard(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    class(*), allocatable :: any
    allocate(any, source=size(w))
    v = 2 * w
    call divide(p, v)
    select type (v => any)
    type is (integer)
      if (v > 3) return
    end select
    p = p + v
  end subroutine
  subroutine double(v)
    real(8), intent(inout) :: v(:)
    integer :: i
    do i = 1, size(v)
      v(i) = 2 * v(i)
    end do
  end subroutine
  subroutine keep_saved(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), save :: v(24)
    v = 2 * w
    call divide(p, v)
  end subroutine
  subroutine free_array(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:)
    v = 2 * w
    call divide(p, v)
    deallocate(v)
  end subroutine
  subroutine free_in_one_line(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:, :, :)
    integer :: i
    allocate(v(size(w), 1, 1))
    do i = 1, size(w)
      v(i, 1, 1) = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(i, 1, 1)
    end do
    if (early) deallocate(v)
  end subroutine
  subroutine free_paired(p, w)
    real(8), intent(inout) :: p(:)
    real(8), intent(in) :: w(:)
    real(8), allocatable :: v(:, :, :)
    integer :: i
    allocate(v(size(w), 1, 1))
    do i = 1, size(w)
      v(i, 1, 1) = 2 * w(i)
    end do
    do i = 1, size(p)
      p(i) = p(i) / v(i, 1, 1)
    end do
    deallocate(v)
  end subroutine
end module
