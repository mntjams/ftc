program main
use params
use grid
use profiles
use wall
use kernels
implicit none
integer :: l
allocate(dz(0:nz + 1))
dz = [(0.5_knd * l, l = 0, nz + 1)]
allocate(current_profiles%uwsgs(0:nz))
current_profiles%uwsgs = 1
allocate(lower(1000), upper(700))
do l = 1, size(lower)
  lower(l)%zk = 1 + mod(7 * l, nz)
  lower(l)%fluxp = 0.25_knd * mod(l, 13)
end do
do l = 1, size(upper)
  upper(l)%zk = mod(5 * l, nz)
  upper(l)%fluxm = 0.5_knd * mod(l, 11)
end do
!$fort enter
do l = 1, 3
  call stress_profiles()
end do
!$fort leave
print '(7es25.17)', current_profiles%uwsgs
!$fort close
end program
