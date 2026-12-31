program teams_main
  use teams
  implicit none
  real(8) :: p(24, 400), w(24, 400)
  integer :: round
  p = 60
  w = 1
  points%x = 3
  early = .true.
  !$fort enter
  do round = 1, 3
    call grow(p)
    call grow(w)
    call share(p, w)
    call grow(p)
  end do
  !$fort close
  print '(4es24.16)', p(24, :8), sum(p), sum(w)
end program
