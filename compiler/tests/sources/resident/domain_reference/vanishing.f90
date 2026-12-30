! `first` may be freed without a release, and another array may stand at its
! address later. `second` may not.
program vanishing
  use iso_c_binding
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  real(c_double), target :: first(4), second(4)
  integer(c_int64_t) :: one, two
  first = 1
  second = 2
  call owner%forget_vanished()
  call owner%begin_epoch(0_c_int, 1048576_c_size_t)
  one = owner%bind_real64(first, lbound(first), .true.)
  two = owner%bind_real64(second, lbound(second), .true.)
  call owner%mark_vanishing([one, 0_c_int64_t])

  ! `second` shares no memory with `first`.
  call owner%forget_vanished(owner%held(second))
  print '(2l2)', owner%kept([one]), owner%kept([two])

  ! What stands in the memory of `first` now may be another array.
  call owner%forget_vanished(owner%held(first(2:3)))
  print '(l2)', owner%kept([one])

  ! A binding without the mark stays.
  one = owner%bind_real64(first, lbound(first), .true.)
  call owner%forget_vanished(owner%held(first))
  call owner%forget_vanished()
  print '(l2)', owner%kept([one])

  ! Without handles, every marked array counts.
  call owner%mark_vanishing([one])
  call owner%forget_vanished()
  print '(l2)', owner%kept([one])
  call owner%close()
end program
