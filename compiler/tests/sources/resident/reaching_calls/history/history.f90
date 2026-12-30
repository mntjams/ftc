module history
implicit none
type level
  real(8) :: h = 1
  real(8), allocatable :: values(:)
end type
type(level), allocatable :: levels(:)
real(8), allocatable :: field(:,:), flat(:,:), points(:), sums(:)
contains
subroutine grow()
integer :: i, j
do j = 1, 7
  do i = 1, 7
    field(i,j) = field(i,j) + 1
  end do
end do
end subroutine
subroutine fill(a, n)
integer, intent(in) :: n
real(8), intent(inout) :: a(n,n)
integer :: i, j
do j = 1, n
  do i = 1, n
    a(i,j) = a(i,j) + i + 10 * j
  end do
end do
end subroutine
! The loops store a point at a time, and get one Host access each.
subroutine sample()
integer :: k
do k = 1, 3
  call grow()
  points(k) = field(1,1)
end do
print *, int(points)
end subroutine
subroutine pass_in_loop()
real(8), allocatable :: work(:,:)
integer :: k
allocate(work(7,7), source=0d0)
do k = 1, 3
  call fill(work, 7)
  points(k) = k
end do
print *, int(work(2,3)), int(points)
deallocate(work)
end subroutine
! No Entry names `flat`, and no call gets it whole.
subroutine pass_first_element()
real(8) :: norm
call fill(flat(1,1), 7)
print *, int(flat(2,3))
call fill(flat(1,1), 7)
norm = total(flat(1,2), 7)
print *, int(norm)
end subroutine
pure real(8) function total(a, n)
integer, intent(in) :: n
real(8), intent(in) :: a(n)
total = sum(a)
end function
subroutine gather()
integer :: l
do l = 1, 3
  sums(l) = sums(l) + levels(l)%h
end do
end subroutine
subroutine double_below(m)
integer, intent(in) :: m
integer :: l
do l = 1, m - 1
  levels(l)%h = levels(l)%h * 2
end do
end subroutine
subroutine smooth(x, m)
type(level), intent(inout) :: x
integer, intent(in) :: m
integer :: i
call double_below(m)
x%h = x%h + 1
do i = 1, 7
  x%values(i) = x%values(i) + x%h
end do
end subroutine
! An Entry behind `smooth` binds the field `h` that `smooth` changes itself.
subroutine pass_level()
call gather()
call smooth(levels(3), 3)
call gather()
print *, int(sums), int(levels%h), int(levels(3)%values)
end subroutine
end module
