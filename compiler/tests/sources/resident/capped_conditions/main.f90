! Runs a nest on grids of several sizes.
! The arguments are the name of the nest, its argument m and each size n.
program main
  use nests
  implicit none
  character(32) :: name, text
  integer :: argument, i, j, k, m, n, s
  real(8), allocatable :: x(:,:,:)

  call get_command_argument(1, name)
  call get_command_argument(2, text)
  read (text, *) m
  s = 1

  do argument = 3, command_argument_count()
    call get_command_argument(argument, text)
    read (text, *) n
    allocate (x(-8:max(m,n)+8,0:n+1,0:n+4))
    do k = 0, n+4
      do j = 0, n+1
        do i = -8, max(m,n)+8
          x(i,j,k) = modulo(7*i*i + 5*i*j*j + 3*k**3 + 11*j*k, 101)
        end do
      end do
    end do

    !$fort enter
    select case (name)
    case ("same_colour")
      call same_colour(x, n, m, s)
    case ("far_colour")
      call far_colour(x, n, m, s)
    case ("downward")
      call downward(x, n, m, s)
    case ("ahead")
      call ahead(x, n, m, s)
    case ("promise")
      call promise(x, n, m, s)
    case ("up_to_m")
      call up_to_m(x, n, m, s)
    case ("from_m")
      call from_m(x, n, m, s)
    case ("two_shifts")
      call two_shifts(x, n, m, s)
    case ("diagonal")
      call diagonal(x, n, m, s)
    case ("choice")
      call choice(x, n, m, s)
    case ("short_branch")
      call short_branch(x, n, m, s)
    case ("other_branch")
      call other_branch(x, n, m, s)
    case ("variable_step")
      call variable_step(x, n, m, s)
    case ("halo")
      call halo(x, n, m, s)
    case default
      error stop "unknown nest"
    end select
    !$fort leave
    print '(es24.16)', x
    deallocate (x)
  end do
end program
