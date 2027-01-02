! Each round allocates another array where the last local array may have stood.
program main
  use arrays
  use stores
  implicit none
  integer, parameter :: n = 24
  real(8), allocatable :: p(:), w(:), other(:)
  character(40) :: form
  integer :: round
  call get_command_argument(1, form)
  allocate(p(n), w(n))
  early = .true.
  !$fort enter
  do round = 1, 3
    w = round
    p = 60
    select case (form)
    case ('end_allocatable')
      call end_allocatable(p, w)
    case ('end_assigned')
      call end_assigned(p, w)
    case ('end_automatic')
      call end_automatic(p, w)
    case ('end_fixed')
      call end_fixed(p, w)
    case ('end_short')
      call end_short(p, w)
    case ('end_block')
      call end_block(p, w)
    case ('end_exit')
      call end_exit(p, w)
    case ('end_unless_stopped')
      call end_unless_stopped(p, w)
    case ('end_object')
      call end_object(p, w)
    case ('end_objects')
      call end_objects(p, w)
    case ('end_objects_after_call')
      call end_objects_after_call(p, w)
    case ('end_objects_in_block')
      call end_objects_in_block(p, w)
    case ('end_objects_of_host')
      call end_objects_of_host(p, w)
    case ('end_component_of_element')
      call end_component_of_element(p, w)
    case ('hand_on')
      call hand_on(p, w)
    case ('return_early')
      call return_early(p, w)
    case ('return_in_branch')
      call return_in_branch(p, w)
    case ('return_after_read')
      call return_after_read(p, w)
    case ('hide_by_associate')
      call hide_by_associate(p, w)
    case ('hide_from_exit')
      call hide_from_exit(p, w)
    case ('hide_by_use')
      call hide_by_use(p, w)
    case ('hide_by_declaration')
      call hide_by_declaration(p, w)
    case ('hide_by_guard')
      call hide_by_guard(p, w)
    case ('keep_saved')
      call keep_saved(p, w)
    case ('free_array')
      call free_array(p, w)
    case ('free_in_one_line')
      call free_in_one_line(p, w)
    case ('free_paired')
      call free_paired(p, w)
    end select
    allocate(other(0:n), source=[1d0 * round, w + round])
    call divide(p, other)
    print '(4f12.6)', p(1), p(n), other(1), other(n)
    deallocate(other)
  end do
  !$fort close
  print '(4f12.6)', stored(1, 1), stored(n, 1), renamed(1, 1), renamed(n, 1)
  deallocate(p, w)
end program
