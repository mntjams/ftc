program main
  use addresses
  implicit none
  integer :: k
  allocate(kept%u(4), source=1d0)
  do k = 1, 2
    if (k == 1) then
      !$fort stay
      call gpu_all()
      !$fort end stay
    else
      call gpu_all()
    end if
  end do
  !$fort close
end program
