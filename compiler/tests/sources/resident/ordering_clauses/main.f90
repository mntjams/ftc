program main
  use work
  implicit none
  integer, parameter :: n = 9
  real(8), allocatable :: x(:,:), y(:,:)
  integer :: i, j
  allocate (x(0:n+1,0:n+1), y(0:n+1,0:n+1))
  do j = 0, n+1
    do i = 0, n+1
      x(i,j) = modulo(7*i*i + 5*i*j*j + 3*j, 101)
    end do
  end do
  y = 0

  !$fort stay
  call free_tiles(x, y, n)
  call tiles(x, n)
  !$fort end stay
  print '(9es24.16)', x(1:n,1:n), y(1:n,1:n)

  !$fort stay
  call free_tiles(x, y, n)
  call scalar_sum(x, y, n)
  !$fort end stay
  print '(9es24.16)', y(1:n,1:n)

  !$fort stay
  call free_tiles(x, y, n)
  call array_sum(x, y, n)
  !$fort end stay
  print '(9es24.16)', y(1:n,1:n)
  !$fort close
end program
