program main
use history
implicit none
integer :: l
allocate(levels(3))
do l = 1, 3
  allocate(levels(l)%values(7), source=1d0)
end do
allocate(field(7,7), flat(7,7), points(3), sums(3))
field = 0
flat = 0
points = 0
sums = 0
!$fort enter
call pass_in_loop()
!$fort leave
!$fort enter
call pass_first_element()
!$fort leave
!$fort enter
call sample()
!$fort leave
!$fort enter
call pass_level()
!$fort leave
!$fort close
end program
