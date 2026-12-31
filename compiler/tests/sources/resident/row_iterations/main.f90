! Runs a nest on grids of several sizes.
! The arguments are the name of the nest, its argument m and each size n.
program main
  use nests
  implicit none
  character(32) :: name, text
  integer :: argument, i, j, k, m, n
  integer :: im(8), bt(1)
  real(8), allocatable :: x(:,:,:)

  call get_command_argument(1, name)
  call get_command_argument(2, text)
  read (text, *) m
  bt = 0

  do argument = 3, command_argument_count()
    call get_command_argument(argument, text)
    read (text, *) n
    im = [n, (i, i = 1, 7)]
    allocate (x(-8:n+8,0:n+1,0:n+1))
    do k = 0, n+1
      do j = 0, n+1
        do i = -8, n+8
          x(i,j,k) = modulo(7*i*i + 5*i*j*j + 3*k**3 + 11*j*k, 101)
        end do
      end do
    end do

    !$fort enter
    select case (name)
    case ("other_colour")
      call other_colour(x, n, m, im, bt)
    case ("same_colour")
      call same_colour(x, n, m, im, bt)
    case ("wrap")
      call wrap(x, n, m, im, bt)
    case ("promise")
      call promise(x, n, m, im, bt)
    case ("one_thread")
      call one_thread(x, n, m, im, bt)
    case ("wide_promise")
      call wide_promise(x, n, m, im, bt)
    case ("shift")
      call shift(x, n, m, im, bt)
    case ("promised_shift")
      call promised_shift(x, n, m, im, bt)
    case ("halo")
      call halo(x, n, m, im, bt)
    case ("remainder")
      call remainder(x, n, m, im, bt)
    case ("positive_remainder")
      call positive_remainder(x, n, m, im, bt)
    case ("index_array")
      call index_array(x, n, m, im, bt)
    case ("scalar")
      call scalar(x, n, m, im, bt)
    case ("branch")
      call branch(x, n, m, im, bt)
    case default
      error stop "unknown nest"
    end select
    !$fort leave
    print '(es24.16)', x
    deallocate (x)
  end do
end program
