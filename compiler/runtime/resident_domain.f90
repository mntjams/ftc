! Caller-owned storage epochs over the authoritative scoped runtime.
! This table caches allocation handles, never replica validity or completion.
module fort_resident_domain
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fort_scoped_memory
  !$ use omp_lib, only: omp_get_max_threads, omp_set_num_threads
  implicit none
  private
  public :: resident_domain, resident_require

  ! How a registration answers storage that cannot be kept as it is asked for: see register_storage.
  integer, parameter :: binding_strict=0, binding_probe=1, binding_tolerant=2
  ! How kept storage differs from what a binding asks for.
  integer, parameter :: kept_alike=0, contract_differs=1, rank_differs=2, shape_differs=3
  ! The place of a binding that names none, and the characters of a place the domain remembers.
  character(*), parameter :: unknown_origin='unknown'
  integer, parameter :: place_length=96
  ! The bytes the runtime keeps of the message of its last failure.
  integer, parameter :: message_capacity=512
  ! The names of the runtime's failures by their status, and of the types of the storage it keeps by their code.
  character(len=13), parameter :: status_names(8)=[character(len=13) :: 'ARGUMENT', 'STALE', 'ALIAS', &
    'RESOURCE', 'BOUNDARY', 'EXECUTION', 'UNINITIALIZED', 'STATE']
  character(len=9), parameter :: type_names(0:4)=[character(len=9) :: 'bytes', 'real32', 'real64', 'integer32', &
    'logical']
  ! The rank of the temporary arrays the domain lends.
  integer, parameter :: work_rank=3
  ! The bytes of a word of the storage the domain allocates for itself.
  integer(c_size_t), parameter :: word_bytes=8

  type :: registered_storage
    integer(c_int64_t) :: identity=0, handle=0
    integer(c_int) :: element_type=0
    integer(c_size_t) :: element_bytes=0
    integer(c_size_t), allocatable :: extents(:)
    character(:), allocatable :: origin
    logical :: persistent=.false.
    ! Whether Fortran may free the array while it is still kept: see mark_vanishing.
    logical :: vanishing=.false.
  end type

  ! A slot of lent storage: one allocation of one shape that a site keeps.
  ! The domain owns the allocation until it retires the slot (see retire_idle_slots) or closes.
  ! A call borrows the slot, not its storage lifetime.
  ! Replica validity and queued users remain exclusively in the scoped runtime.
  ! The storage is allocated in words, which suit the elements of every type the domain lends;
  ! the routines of each type give a view of it.
  type :: work_slot
    integer(c_int64_t) :: site=0,handle=0
    integer(c_int) :: element_type=0
    integer :: lower(work_rank)=0,upper(work_rank)=0
    integer(c_int64_t), pointer :: words(:)=>null()
    logical :: borrowed=.false.
    ! When the slot last came back, on the domain's return_clock.
    integer(c_int64_t) :: returned_at=0
  end type

  ! One numeric field of the elements of an array of derived type. Its values
  ! are strided through the structures, so the domain keeps a contiguous copy
  ! that the runtime manages like any bound array, and writes the copy back to
  ! the structures whenever the host needs them.
  type :: field_mirror
    integer(c_intptr_t) :: first=0
    integer(c_size_t) :: stride=0, count=0, bytes=0
    integer(c_size_t), allocatable :: extents(:)
    integer(c_int) :: element_type=0
    integer(c_int64_t) :: handle=0
    logical :: written=.false.
    integer(c_int64_t), pointer :: words(:)=>null()
  end type

  ! What is to run when the domain closes (see at_close).
  type :: closing_hook
    procedure(closing), pointer, nopass :: run=>null()
  end type

  type :: resident_domain
    integer(c_int64_t) :: domain=0, context=0, generation=0
    ! Advances whenever host code may have changed bound values: at every
    ! publication and host access.
    ! A caller that checked something about index values can keep its answer
    ! while generation and stamp are unchanged.
    ! It can also keep it while generation is unchanged and so is the write
    ! version of the arrays it read, which the function ``written`` gives.
    integer(c_int64_t) :: stamp=0
    ! The last stamp that may have changed a table. Refreshing the copies
    ! changes their values for index checks but cannot change other lists.
    integer(c_int64_t) :: list_stamp=0
    logical :: active=.false.
    ! The team size to give back when the epoch ends, if the epoch narrowed it.
    integer, private :: outer_threads=0
    ! How many stays for a part of the computation are open, the one that began the epoch first.
    integer, private :: stays=0
    type(closing_hook), allocatable, private :: hooks(:)
    type(registered_storage), allocatable, private :: storage(:)
    ! What the questions asked for every array at every entry read of the table, in arrays of their own: where
    ! each kept storage begins and ends, the bytes of one of its elements, and its handle (see indexed).
    integer(c_int64_t), allocatable, private :: begins(:), ends(:), element(:), handles(:)
    ! Where a tolerant binding was declined, each place once: its report was made.
    character(len=place_length), allocatable, private :: declined_origins(:)
    type(field_mirror), allocatable, private :: mirrors(:)
    ! Blocks a field copy could not use because the memory is still registered
    ! for an array its owner has freed. They stay allocated until the next
    ! publication so that neither the allocator nor that registration's
    ! download can reach anything else through them.
    type(field_mirror), allocatable, private :: avoided(:)
    type(work_slot), allocatable, private :: work_slots(:)
    ! How many times lent storage came back: the clock of the slots' returned_at.
    integer(c_int64_t), private :: return_clock=0

    ! How many idle slots a site keeps at most, read once when the domain is created.
    integer, private :: idle_shape_limit=8
  contains
    procedure :: begin_epoch
    procedure :: begin_stay
    procedure :: end_stay
    procedure :: at_close
    procedure :: unclaimed
    procedure :: register_storage
    procedure :: bind_real32
    procedure :: bind_real64
    procedure :: bind_integer32
    procedure :: bind_logical32
    generic :: bind => bind_real32, bind_real64, bind_integer32
    procedure :: bind_field
    procedure :: observe_field
    procedure :: held
    procedure :: kept
    procedure :: observe
    procedure :: written
    procedure :: host_takes
    procedure :: host_objects
    procedure :: host_gives_elements
    procedure :: release
    procedure :: mark_vanishing
    procedure :: forget_vanished
    procedure :: lent_bytes
    procedure :: work_real32_3
    procedure :: work_real64_3
    procedure :: work_integer32_3
    generic :: work => work_real32_3, work_real64_3, work_integer32_3
    procedure :: work_done_real32_3
    procedure :: work_done_real64_3
    procedure :: work_done_integer32_3
    generic :: work_done => work_done_real32_3, work_done_real64_3, work_done_integer32_3
    procedure :: publish
    procedure :: end_epoch
    procedure :: close
  end type

  abstract interface
    subroutine closing(domain)
      import :: resident_domain
      class(resident_domain), intent(inout) :: domain
    end subroutine
  end interface
contains
  subroutine resident_require(status)
    integer(c_int), intent(in) :: status
    character(len=16) :: name
    if (status /= FORT_SCOPE_OK) then
      name='UNKNOWN'
      if (status >= 1 .and. status <= size(status_names)) name=status_names(status)
      write(error_unit,'(a,a,a,i0,a)') 'Resident runtime failed: ',trim(name),' (status ',status, &
                                      '); source work will not be replayed.'
      call explain()
      error stop 'resident execution failure'
    endif
  end subroutine

  ! What the runtime said about its last failure on this thread.
  subroutine explain()
    character(kind=c_char), pointer :: text(:)
    type(c_ptr) :: message
    integer :: length
    message=fort_scope_error()
    if (.not. c_associated(message)) return
    call c_f_pointer(message,text,[message_capacity])
    length=0
    do while (length < message_capacity-1)
      if (text(length+1) == c_null_char) exit
      length=length+1
    enddo
    if (length > 0) write(error_unit,'(a,*(a1))') 'Runtime: ',text(:length)
  end subroutine

  ! keep_team is for an epoch during which the host still does its parallel
  ! work: such an epoch leaves the OpenMP team as it is (see narrow_team).
  !
  ! budget is the device memory the domain may hold, in bytes. A caller that
  ! states none gets what the device has free when the domain is created (or
  ! FORT_RESIDENT_DEVICE_BUDGET): the domain then takes memory as arrays reach
  ! the device and moves the least recently used ones back when it runs out.
  subroutine begin_epoch(self, device, budget, keep_team)
    class(resident_domain), intent(inout) :: self
    integer(c_int), intent(in) :: device
    integer(c_size_t), optional, intent(in) :: budget
    logical, optional, intent(in) :: keep_team
    integer(c_size_t) :: bytes
    if (self%active) error stop 'nested storage epoch'
    if (self%domain == 0) then
      if (present(budget)) then
        bytes=budget
      else
        call resident_require(fort_scope_device_budget_default_v1(device,bytes))
      endif
      call resident_require(fort_scope_create(device,self%context))
      ! A library that keeps state on the device claims its workspace from the domain by the same handle.
      self%domain=self%context
      call resident_require(fort_scope_set_device_budget(self%context,bytes))
      allocate(self%storage(0))
      call indexed(self)
      ! How many idle slots a site keeps at most.
      self%idle_shape_limit=read_positive_integer('FORT_RESIDENT_WORK_SHAPES',8)
    endif
    if (self%generation == huge(self%generation)) error stop 'storage generation overflow'
    self%generation = self%generation + 1
    self%active = .true.
    if (present(keep_team)) then
      if (keep_team) return
    endif
    call narrow_team(self)
  end subroutine

  ! A stay for a part of the computation: values are kept on the device from
  ! here to the matching end_stay, unless they already are, and then neither
  ! does anything. Without wanted, nothing begins here either. The host goes on
  ! with its parallel work around such a part, so its team is left as it is.
  subroutine begin_stay(self, wanted, device, budget)
    class(resident_domain), intent(inout) :: self
    logical, intent(in) :: wanted
    integer(c_int), intent(in) :: device
    integer(c_size_t), optional, intent(in) :: budget
    if (self%stays > 0) then
      self%stays = self%stays + 1
    else if (wanted .and. .not. self%active) then
      call self%begin_epoch(device,budget,keep_team=.true.)
      self%stays = 1
    endif
  end subroutine

  subroutine end_stay(self)
    class(resident_domain), intent(inout) :: self
    if (self%stays == 0) return
    self%stays = self%stays - 1
    if (self%stays == 0 .and. self%active) call self%end_epoch()
  end subroutine

  ! Device state that is not the domain's but lives on its device and within
  ! its budget, such as a library's solver, has to go before the domain does.
  ! run is called once when the domain closes, with every value back on the
  ! host and all queued work through.
  subroutine at_close(self, run)
    class(resident_domain), intent(inout) :: self
    procedure(closing) :: run
    type(closing_hook), allocatable :: hooks(:)
    integer :: i
    if (.not. allocated(self%hooks)) allocate(self%hooks(0))
    do i=1,size(self%hooks)
      if (associated(self%hooks(i)%run,run)) return
    enddo
    allocate(hooks(size(self%hooks)+1))
    hooks(:size(self%hooks))=self%hooks
    hooks(size(hooks))%run=>run
    call move_alloc(hooks,self%hooks)
  end subroutine

  ! The part of the budget that nothing claims now: the cap to give a library
  ! that sizes its own device workspace.
  function unclaimed(self) result(bytes)
    class(resident_domain), intent(in) :: self
    integer(c_size_t) :: bytes, budget
    if (self%domain == 0) error stop 'budget of a domain that has no epoch yet'
    call resident_require(fort_scope_domain_budget_get_v1(self%domain,budget,bytes))
  end function

  ! While values stay on the device the host runs serial code between kernels,
  ! and each parallel region it still enters wakes the whole team. The epoch
  ! therefore narrows the team to FORT_RESIDENT_HOST_THREADS, when that is set,
  ! and gives the application its own count back when it ends. The count the
  ! application starts with is not the place to save: it can decide results,
  ! as a parallel random initialization does.
  subroutine narrow_team(self)
    class(resident_domain), intent(inout) :: self
    integer :: wanted
    wanted=read_positive_integer('FORT_RESIDENT_HOST_THREADS',huge(wanted))
    !$ if (wanted < omp_get_max_threads()) then
    !$   self%outer_threads = omp_get_max_threads()
    !$   call omp_set_num_threads(wanted)
    !$ endif
  end subroutine

  ! The value of an environment variable that takes a positive integer, and default where it is not set.
  ! The run stops on any other value, such as an empty one, '+8', ' 8' or '8 threads'.
  function read_positive_integer(name, default) result(value)
    character(*), intent(in) :: name
    integer, intent(in) :: default
    integer :: value
    character(len=16) :: text
    integer(c_int64_t) :: number
    integer :: length, status
    value=default
    call get_environment_variable(name, text, length, status)
    ! A value longer than text has a negative status.
    if (status > 0) return
    number=0
    if (length >= 1 .and. length <= len(text)) then
      ! 16 digits always fit in number, so a value past the default integer is seen below.
      if (verify(text(:length),'0123456789') == 0) read(text(:length), *) number
    endif
    if (number < 1 .or. number > huge(value)) then
      write(error_unit,'(a,a,i0)') name,' must be a positive integer up to ',huge(value)
      error stop 'invalid environment variable'
    endif
    value=int(number)
  end function

  function storage_type_name(element_type) result(name)
    integer(c_int), intent(in) :: element_type
    character(len=12) :: name
    name='unknown'
    if (element_type >= lbound(type_names,1) .and. element_type <= ubound(type_names,1)) name=type_names(element_type)
  end function

  subroutine report_storage_conflict(self, item, extents, element_type, element_bytes, persistent, origin)
    class(resident_domain), intent(in) :: self
    type(registered_storage), intent(in) :: item
    integer(c_size_t), intent(in) :: extents(:), element_bytes
    integer(c_int), intent(in) :: element_type
    logical, intent(in) :: persistent
    character(*), optional, intent(in) :: origin
    write(error_unit,'(a,i0,a,i0,a,i0)') 'Resident storage conflict: address=',item%identity, &
                                         ' domain=',self%domain,' epoch=',self%generation
    write(error_unit,*) 'Registered: origin=',item%origin,' type=',trim(storage_type_name(item%element_type)), &
                        ' bytes=',item%element_bytes,' persistent=',item%persistent,' extents=',item%extents
    write(error_unit,*) 'Requested: origin=',origin_name(origin),' type=',trim(storage_type_name(element_type)), &
                        ' bytes=',element_bytes,' persistent=',persistent,' extents=',extents
  end subroutine

  ! The place a binding names, in full.
  pure function origin_name(origin) result(name)
    character(*), optional, intent(in) :: origin
    character(:), allocatable :: name
    name=unknown_origin
    if (present(origin)) name=origin
  end function

  ! The place a binding names, as the domain remembers places.
  pure function place_of(origin) result(place)
    character(*), optional, intent(in) :: origin
    character(len=place_length) :: place
    place=unknown_origin
    if (present(origin)) place=origin
  end function

  ! Whether nothing was reported of the place of a binding yet. The domain remembers the place: each gets one
  ! report of its kind of trouble.
  function first_report(self, origin) result(first)
    class(resident_domain), intent(inout) :: self
    character(*), optional, intent(in) :: origin
    logical :: first
    if (.not. allocated(self%declined_origins)) allocate(self%declined_origins(0))
    first=.not. any(self%declined_origins == place_of(origin))
    if (first) self%declined_origins=[self%declined_origins,place_of(origin)]
  end function

  ! The bytes of kept storage.
  pure function kept_bytes(item) result(bytes)
    type(registered_storage), intent(in) :: item
    integer(c_int64_t) :: bytes
    bytes=int(product(item%extents)*item%element_bytes,c_int64_t)
  end function

  ! Whether kept storage shares memory with a number of bytes at an address.
  pure function shares_memory(item, address, bytes) result(shares)
    type(registered_storage), intent(in) :: item
    integer(c_int64_t), intent(in) :: address, bytes
    logical :: shares
    shares=address < item%identity+kept_bytes(item) .and. item%identity < address+bytes
  end function

  ! How kept storage differs from storage of these extents and elements that a binding asks for.
  pure function kept_change(item, extents, element_type, element_bytes, persistent) result(change)
    type(registered_storage), intent(in) :: item
    integer(c_size_t), intent(in) :: extents(:), element_bytes
    integer(c_int), intent(in) :: element_type
    logical, intent(in) :: persistent
    integer :: change
    if (item%element_type /= element_type .or. item%element_bytes /= element_bytes .or. &
        (persistent .and. .not. item%persistent)) then
      change=contract_differs
    else if (size(item%extents) /= size(extents)) then
      change=rank_differs
    else if (any(item%extents /= extents)) then
      change=shape_differs
    else
      change=kept_alike
    endif
  end function

  ! Where the domain keeps the storage at an address; 0 if it keeps none there.
  pure function kept_at(self, address) result(place)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: address
    integer :: place
    place=findloc(self%begins,address,1)
  end function

  ! The table of kept storage changed: the arrays that its questions read follow it.
  subroutine indexed(self)
    class(resident_domain), intent(inout) :: self
    integer :: i
    self%begins=self%storage%identity
    self%ends=[(self%storage(i)%identity+kept_bytes(self%storage(i)), i=1,size(self%storage))]
    self%element=int(self%storage%element_bytes,c_int64_t)
    self%handles=self%storage%handle
  end subroutine

  ! The handle of the storage at host as the domain keeps it; storage that is new to the domain is registered
  ! with the runtime. mode says what the answer is where the storage cannot be kept as it is asked for.
  !
  ! binding_strict, which is also the answer without a mode: the program stops.
  !
  ! binding_probe: host is a block the caller has just allocated for itself. Storage already registered at or
  ! across it belongs to an array that no longer exists. The function then returns no handle (0), so that the
  ! caller can take another block.
  !
  ! binding_tolerant: storage that cannot be kept as it is asked for is no error: an empty array, or storage
  ! that shares memory with storage the domain lends (see make_room for other storage that stands in the
  ! way). The function returns no handle; the caller leaves its statements to the host.
  function register_storage(self, host, extents, lower, element_type, element_bytes, initialized, persistent, origin, &
                            mode) result(handle)
    class(resident_domain), intent(inout) :: self
    type(c_ptr), intent(in) :: host
    integer(c_size_t), target, intent(in) :: extents(:)
    integer(c_int64_t), target, intent(in) :: lower(:)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    logical, intent(in) :: initialized, persistent
    character(*), optional, intent(in) :: origin
    integer, optional, intent(in) :: mode
    integer(c_int64_t) :: handle, allocation_id, generation
    type(fort_scope_layout) :: layout
    type(registered_storage) :: item
    integer(c_int) :: status
    integer :: asked, kept, change
    handle=0
    asked=binding_strict
    if (present(mode)) asked=mode
    if (.not. self%active) error stop 'registration outside a storage epoch'
    if (size(extents) /= size(lower)) error stop 'invalid resident allocation'
    if (any(extents == 0) .or. .not. c_associated(host)) then
      if (asked /= binding_tolerant) error stop 'invalid or empty resident allocation'
      return
    endif
    allocation_id = transfer(host,allocation_id)
    kept=kept_at(self,allocation_id)
    change=kept_alike
    if (kept > 0) change=kept_change(self%storage(kept),extents,element_type,element_bytes,persistent)
    ! The usual case is that the array is kept as it is bound. Kept storage shares no memory, so nothing else
    ! stands in the way then.
    if (asked == binding_tolerant .and. (kept == 0 .or. change /= kept_alike)) then
      call make_room(self,allocation_id,extents,element_type,element_bytes,origin)
      kept=kept_at(self,allocation_id)
    endif
    if (kept > 0) then
      if (asked == binding_probe) return
      if (change /= kept_alike) then
        if (asked == binding_tolerant) then
          call report_declined(self,allocation_id,product(extents)*element_bytes,origin)
          return
        endif
        call report_storage_conflict(self,self%storage(kept),extents,element_type,element_bytes,persistent,origin)
        select case(change)
        case(contract_differs)
          error stop 'storage contract changed inside an epoch'
        case(rank_differs)
          error stop 'storage rank changed inside an epoch'
        case default
          error stop 'storage shape changed inside an epoch'
        end select
      endif
      ! Storage the domain keeps may be bound like any array by the code it is lent to.
      ! Complete-array dummy rebasing does not change allocation identity.
      ! Numerical entries pass their own logical origins as scalar arguments;
      ! external tasks validate the canonical layout established by the owner.
      if (present(origin)) then
        if (self%storage(kept)%origin==unknown_origin) self%storage(kept)%origin=origin
      endif
      handle = self%storage(kept)%handle
      return
    endif
    layout%rank=size(extents); layout%element_type=element_type; layout%element_bytes=element_bytes
    layout%host=host; layout%extents=c_loc(extents); layout%lower_bounds=c_loc(lower)
    generation=self%generation
    if (persistent) generation=1
    status=fort_scope_register(self%context,allocation_id,generation,layout, &
                               merge(1_c_int,0_c_int,initialized),handle)
    if (status == FORT_SCOPE_ALIAS) then
      if (asked /= binding_strict) handle=0
      if (asked == binding_probe) return
      if (asked == binding_tolerant) then
        call report_declined(self,allocation_id,product(extents)*element_bytes,origin)
        return
      endif
      call report_overlap(self,allocation_id,product(extents)*element_bytes,origin)
    endif
    call resident_require(status)
    item%identity=allocation_id; item%handle=handle; item%element_type=element_type
    item%element_bytes=element_bytes; item%extents=extents; item%persistent=persistent
    item%origin=origin_name(origin)
    self%storage=[self%storage,item]
    call indexed(self)
  end function

  ! A tolerant binding gets no for an answer. The first time a place gets it, the standard error says which
  ! storage stood in the way: the statements there run on the host from now on, which is slower.
  subroutine report_declined(self, address, count, origin)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: address
    integer(c_size_t), intent(in) :: count
    character(*), optional, intent(in) :: origin
    if (.not. first_report(self,origin)) return
    write(error_unit,'(a,a,a)') 'Resident array cannot be kept on the device as it is bound at ', &
      trim(place_of(origin)),'; the statements there run on the host.'
    call report_overlap(self,address,count,origin)
  end subroutine

  ! An array is kept as it is bound: by its first element, its extents and its
  ! type. Where an entry binds storage of which the domain keeps something in
  ! another way (a part of the array, the array that this is a part of, or the
  ! same memory under another shape), what is kept comes up to date on the
  ! host and is forgotten, and the array is kept as it is bound now. Two
  ! places that bind one array in two ways so pay for its way to the host and
  ! back each time one follows the other, and for nothing else; the first
  ! time it happens at a place, the standard error says so. Storage that the
  ! domain lends stays: a binding across it is declined.
  subroutine make_room(self, address, extents, element_type, element_bytes, origin)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: address
    integer(c_size_t), intent(in) :: extents(:)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    character(*), optional, intent(in) :: origin
    logical, allocatable :: other(:)
    integer(c_int64_t) :: bytes
    integer :: i
    if (.not. allocated(self%storage)) return
    bytes=int(product(extents)*element_bytes,c_int64_t)
    allocate(other(size(self%storage)))
    do i=1,size(self%storage)
      other(i)=shares_memory(self%storage(i),address,bytes)
      if (.not. other(i) .or. self%storage(i)%identity /= address) cycle
      ! The array as it is kept already.
      if (kept_change(self%storage(i),extents,element_type,element_bytes,.false.) == kept_alike) other(i)=.false.
    enddo
    if (.not. any(other)) return
    if (any(other .and. self%storage%persistent)) return
    if (first_report(self,origin)) then
      write(error_unit,'(a,a,a)') 'Resident array is kept on the device anew as it is bound at ', &
        trim(place_of(origin)),'; what was kept of its memory in another way came back to the host:'
      do i=1,size(self%storage)
        if (other(i)) write(error_unit,'(a,a,a,i0,a,i0)') '  kept: origin=',trim(self%storage(i)%origin), &
          ' address=',self%storage(i)%identity,' bytes=',kept_bytes(self%storage(i))
      enddo
    endif
    call forget_storage(self,other)
  end subroutine

  subroutine forget_storage(self,marked)
    class(resident_domain), intent(inout) :: self
    logical, intent(in) :: marked(:)
    integer(c_int64_t), allocatable :: handles(:)
    integer :: i
    handles=pack(self%storage%handle,marked)
    call self%observe(handles)
    do i=1,size(handles)
      call resident_require(fort_scope_unregister(self%context,handles(i)))
    enddo
    self%storage=pack(self%storage,.not. marked)
    call indexed(self)
  end subroutine

  ! Name the registered storage that overlaps count bytes at address. The
  ! runtime refuses two registrations that share host memory; without the
  ! names the refusal cannot be traced to its array.
  subroutine report_overlap(self, address, count, origin)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: address
    integer(c_size_t), intent(in) :: count
    character(*), optional, intent(in) :: origin
    integer :: i, found
    write(error_unit,'(a,a,a,i0,a,i0,a,i0,a,i0)') 'Resident storage overlap: origin=',origin_name(origin), &
      ' address=',address,' bytes=',count,' domain=',self%domain,' epoch=',self%generation
    found=0
    do i=1,size(self%storage)
      if (.not. shares_memory(self%storage(i),address,int(count,c_int64_t))) cycle
      found=found+1
      write(error_unit,'(a,a,a,i0,a,i0,a,l1)') '  registered: origin=',self%storage(i)%origin, &
        ' address=',self%storage(i)%identity,' bytes=',kept_bytes(self%storage(i)), &
        ' persistent=',self%storage(i)%persistent
    enddo
    if (found==0) write(error_unit,'(a)') '  registered: by storage this domain has no record of'
  end subroutine

  ! An array is taken by the address of its first element and its extents. The
  ! routines that take application arrays do not declare them CONTIGUOUS:
  ! for an actual argument it cannot see to be contiguous, a compiler may then
  ! hand over a packed copy, whose address is not the array's and dies with
  ! the call. Whether the array is contiguous is asked when it is bound.
  ! A tolerant binding answers with no handle (0) where the array cannot be
  ! kept as it is: see register_storage.
  function bind_real32(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    real(c_float), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent, tolerant
    character(*), optional, intent(in) :: origin
    integer(c_int64_t) :: handle
    handle=bind_values(self,values,lower,FORT_SCOPE_REAL32,4_c_size_t,initialized,persistent,origin,tolerant)
  end function

  function bind_real64(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    real(c_double), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent, tolerant
    character(*), optional, intent(in) :: origin
    integer(c_int64_t) :: handle
    handle=bind_values(self,values,lower,FORT_SCOPE_REAL64,8_c_size_t,initialized,persistent,origin,tolerant)
  end function

  function bind_integer32(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    integer(c_int), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent, tolerant
    character(*), optional, intent(in) :: origin
    integer(c_int64_t) :: handle
    handle=bind_values(self,values,lower,FORT_SCOPE_INTEGER32,4_c_size_t,initialized,persistent,origin,tolerant)
  end function

  ! A default LOGICAL array is kept as the words it is stored in: an entry
  ! reads one as whether it is not zero, and stores one or zero.
  function bind_logical32(self, values, lower, initialized, persistent, origin, tolerant) result(handle)
    class(resident_domain), intent(inout) :: self
    logical(c_int), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent, tolerant
    character(*), optional, intent(in) :: origin
    integer(c_int64_t) :: handle
    handle=bind_values(self,values,lower,FORT_SCOPE_INTEGER32,4_c_size_t,initialized,persistent,origin,tolerant)
  end function

  ! The binding of the values of any of those types, by their type code and the bytes of an element.
  function bind_values(self, values, lower, element_type, element_bytes, initialized, persistent, origin, tolerant) &
      result(handle)
    class(resident_domain), intent(inout) :: self
    type(*), target, intent(in) :: values(..)
    integer, intent(in) :: lower(:)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    logical, intent(in) :: initialized
    logical, optional, intent(in) :: persistent, tolerant
    character(*), optional, intent(in) :: origin
    integer(c_int64_t) :: handle
    handle=0
    if (bindable(size(values,kind=c_size_t)==0,is_contiguous(values),tolerant)) &
      handle=self%register_storage(c_loc(values),shape(values,kind=c_size_t),int(lower,c_int64_t), &
                                   element_type,element_bytes,initialized,chosen(persistent),origin, &
                                   merge(binding_tolerant,binding_strict,chosen(tolerant)))
  end function

  ! Whether an array that is empty or not, contiguous or not, can be bound. Nothing of an empty array or of
  ! a strided section can be kept: a tolerant binding hears so, and any other may not ask for a section.
  function bindable(empty, contiguous, tolerant)
    logical, intent(in) :: empty, contiguous
    logical, optional, intent(in) :: tolerant
    logical :: bindable
    if (chosen(tolerant)) then
      bindable=contiguous .and. .not. empty
    else if (contiguous) then
      bindable=.true.
    else
      error stop 'a strided array section cannot be kept on the device'
    endif
  end function

  ! Whether an option is given and set.
  pure function chosen(option)
    logical, optional, intent(in) :: option
    logical :: chosen
    chosen=.false.
    if (present(option)) chosen=option
  end function

  ! The handles of the kept storage that shares memory with these values:
  ! none, one, or several where the array is kept part by part. Host
  ! statements that are about to use an array ask this way: only what entries
  ! keep on the device needs anything done, and the question registers
  ! nothing. An empty array holds no values. A section, or a dummy associated
  ! with part of an array, names the whole of the storage its values are
  ! kept in.
  function held(self, values) result(handles)
    class(resident_domain), intent(in) :: self
    type(*), target, intent(in) :: values(..)
    integer(c_int64_t), allocatable :: handles(:)
    integer(c_int64_t) :: address, count
    allocate(handles(0))
    if (.not. self%active) return
    ! SHAPE keeps the final -1 of an assumed-size array even where
    ! SIZE gives zero (GNU Fortran 11). An empty dimension still gives zero.
    count=product(shape(values,kind=c_int64_t))
    if (count==0) return
    if (.not. is_contiguous(values)) then
      ! Where its elements stand cannot be told from its first: it may be of anything.
      handles=self%handles
      return
    endif
    address=transfer(c_loc(values),0_c_int64_t)
    if (count<0) then
      ! An assumed-size array may reach any kept storage from its first element onward.
      handles=pack(self%handles,address < self%ends)
    else
      handles=pack(self%handles,sharing(self,address,count))
    endif
  end function

  ! Which of the kept storage shares memory with count elements at address.
  ! An array and what is kept of its memory hold elements of one size, so
  ! the size of an element is taken from the kept storage.
  pure function sharing(self, address, count) result(shares)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: address, count
    logical, allocatable :: shares(:)
    shares=address < self%ends .and. self%begins < address+count*self%element
  end function

  ! Whether each of the handles names storage that the domain keeps now. A
  ! binding gives no handle for an array that cannot be kept, and binding one
  ! array makes the domain forget another that shares its memory (make_room).
  pure function kept(self, handles) result(all_kept)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    logical :: all_kept
    integer :: i
    all_kept=.false.
    if (any(handles == 0) .or. .not. allocated(self%storage)) return
    do i=1,size(handles)
      if (.not. any(self%handles == handles(i))) return
    enddo
    all_kept=.true.
  end function

  ! The handles that name storage, each once: a binding gives 0 for an array that
  ! is not on the device, and two names may share one array.
  pure function distinct_handles(handles) result(found)
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t), allocatable :: found(:)
    integer :: i
    allocate(found(0))
    do i=1,size(handles)
      if (handles(i)/=0 .and. .not. any(found==handles(i))) found=[found,handles(i)]
    enddo
  end function

  subroutine observe(self, handles)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t), allocatable, target :: bound(:)
    integer :: i
    bound=distinct_handles(handles)
    if (size(bound)==0) return
    call resident_require(fort_scope_observe_v1(self%context,c_loc(bound),size(bound,kind=c_size_t)))
    if (.not. allocated(self%mirrors)) return
    do i=1,size(self%mirrors)
      ! A field the device wrote reaches its structures through the copy.
      if (self%mirrors(i)%written .and. any(bound==self%mirrors(i)%handle)) &
        call copy_field(self%mirrors(i),.false.)
    enddo
  end subroutine

  ! Bring one field of an array of derived type back into its structures and
  ! keep its device copy. first is the address of the field in the first
  ! element, count the number of elements. A field that is not bound is
  ! already current on the host. The array may be known to the domain as part
  ! of another, or parts of it may be: every copy that holds values of these
  ! elements comes back.
  subroutine observe_field(self, first, count)
    class(resident_domain), intent(inout) :: self
    type(c_ptr), intent(in) :: first
    integer(c_size_t), intent(in) :: count
    integer(c_int64_t), allocatable :: handles(:)
    integer(c_intptr_t) :: address
    integer :: i
    if (.not. allocated(self%mirrors) .or. count < 1) return
    address=transfer(first,address)
    allocate(handles(0))
    do i=1,size(self%mirrors)
      associate (kept => self%mirrors(i))
        ! The same field stands a whole number of elements away.
        if (kept%first <= address+int(count-1,c_intptr_t)*int(kept%stride,c_intptr_t) &
            .and. address <= kept%first+int((kept%count-1)*kept%stride,c_intptr_t)) then
          if (modulo(kept%first-address,int(kept%stride,c_intptr_t)) == 0) handles=[handles,kept%handle]
        endif
      end associate
    enddo
    if (size(handles) > 0) call self%observe(handles)
  end subroutine

  ! A field is kept as it is bound: from its first element, for a number of
  ! elements. Where a binding takes values of which the domain keeps a copy in
  ! another way (the field of a part of the array, or of an array that this
  ! is a part of), that copy goes back into its structures and is forgotten,
  ! as make_room does for arrays: two copies of one value would go apart.
  subroutine forget_fields(self, item, origin)
    class(resident_domain), intent(inout) :: self
    type(field_mirror), intent(in) :: item
    character(*), optional, intent(in) :: origin
    logical, allocatable :: shares(:)
    integer(c_intptr_t) :: apart
    integer :: i
    allocate(shares(size(self%mirrors)))
    do i=1,size(self%mirrors)
      associate (kept => self%mirrors(i))
        shares(i)=item%first < field_end(kept) .and. kept%first < field_end(item)
        if (shares(i) .and. kept%stride == item%stride) then
          ! Elements of one size: the fields share values where they meet inside an element.
          apart=modulo(item%first-kept%first,int(item%stride,c_intptr_t))
          shares(i)=apart < int(kept%bytes,c_intptr_t) .or. int(item%stride,c_intptr_t)-apart < int(item%bytes,c_intptr_t)
        endif
      end associate
    enddo
    if (.not. any(shares)) return
    ! Two places that bind one field in two ways pay for its way to the host and back each time one
    ! follows the other: say so once.
    if (first_report(self,origin)) write(error_unit,'(a,a,a)') &
      'Resident field is kept on the device anew as it is bound at ',trim(place_of(origin)), &
      '; what was kept of its values in another way came back to the host.'
    call forget_mirrors(self,shares)
  end subroutine

  integer(c_size_t) function field_span(mirror)
    type(field_mirror), intent(in) :: mirror
    field_span=(mirror%count-1)*mirror%stride+mirror%bytes
  end function

  integer(c_intptr_t) function field_end(mirror)
    type(field_mirror), intent(in) :: mirror
    field_end=mirror%first+int(field_span(mirror),c_intptr_t)
  end function

  subroutine copy_field(mirror, gather)
    type(field_mirror), intent(in) :: mirror
    logical, intent(in) :: gather
    integer(c_int8_t), pointer :: fields(:), values(:)
    integer(c_size_t) :: i
    call c_f_pointer(transfer(mirror%first,c_null_ptr),fields,[field_span(mirror)])
    call c_f_pointer(c_loc(mirror%words),values,[mirror%count*mirror%bytes])
    do i=0,mirror%count-1
      if (gather) then
        values(i*mirror%bytes+1:(i+1)*mirror%bytes)=fields(i*mirror%stride+1:i*mirror%stride+mirror%bytes)
      else
        fields(i*mirror%stride+1:i*mirror%stride+mirror%bytes)=values(i*mirror%bytes+1:(i+1)*mirror%bytes)
      endif
    enddo
  end subroutine

  ! Bind one field of every element of an array of derived type.
  ! first is the address of the field in the first element, stride the size of
  ! one element in bytes. A field that is a vector has extent values in each
  ! element and is bound with the vector's axis first. An array of rank two or
  ! more passes its extents. The values are copied from the structures when
  ! the field is first bound and stay bound until the next publication, or
  ! until the field is bound in another way: the handle a caller holds then
  ! names nothing (see kept).
  function bind_field(self, first, stride, count, element_type, writing, origin, extent, extents) result(handle)
    class(resident_domain), intent(inout) :: self
    type(c_ptr), intent(in) :: first
    integer(c_size_t), intent(in) :: stride, count
    integer(c_int), intent(in) :: element_type
    logical, intent(in) :: writing
    character(*), optional, intent(in) :: origin
    integer(c_size_t), optional, intent(in) :: extent
    integer(c_size_t), optional, intent(in) :: extents(:)
    integer(c_int64_t) :: handle
    type(field_mirror) :: item
    ! The values of the field in one element, and the bytes of one value.
    integer(c_size_t) :: each, one
    integer(c_size_t), allocatable :: dims(:)
    ! Memory one binding may set aside while it looks for a block no registration covers.
    integer(c_size_t), parameter :: avoided_limit=1073741824_c_size_t
    integer(c_size_t) :: set_aside
    integer :: i
    if (.not. self%active) error stop 'field binding outside a storage epoch'
    each=1
    if (present(extent)) each=extent
    if (count==0 .or. each==0 .or. .not. c_associated(first)) error stop 'invalid or empty resident field'
    if (present(extents)) then
      if (size(extents)==0 .or. any(extents==0)) error stop 'invalid or empty resident field'
      if (product(extents)/=count) error stop 'invalid or empty resident field'
      if (present(extent)) then
        dims=[each,extents]
      else
        dims=extents
      endif
    else if (present(extent)) then
      dims=[each,count]
    else
      dims=[count]
    endif
    select case(element_type)
    case(FORT_SCOPE_INTEGER32, FORT_SCOPE_REAL32)
      one=4
    case(FORT_SCOPE_REAL64)
      one=8
    case default
      error stop 'unsupported resident field type'
    end select
    if (.not. allocated(self%mirrors)) allocate(self%mirrors(0))
    item%first=transfer(first,item%first)
    do i=1,size(self%mirrors)
      if (self%mirrors(i)%first/=item%first) cycle
      ! Bound in another way than before: see forget_fields.
      if (self%mirrors(i)%stride/=stride .or. self%mirrors(i)%count/=count .or. &
          self%mirrors(i)%element_type/=element_type .or. self%mirrors(i)%bytes/=one*each) cycle
      if (size(self%mirrors(i)%extents)/=size(dims)) cycle
      if (any(self%mirrors(i)%extents/=dims)) cycle
      self%mirrors(i)%written=self%mirrors(i)%written .or. writing
      handle=self%mirrors(i)%handle
      return
    enddo
    item%stride=stride; item%count=count; item%element_type=element_type; item%written=writing
    item%bytes=one*each; item%extents=dims
    call forget_fields(self,item,origin)
    if (stride<item%bytes) error stop 'invalid resident field stride'
    set_aside=0
    do
      allocate(item%words(1+(count*item%bytes-1)/word_bytes))
      call copy_field(item,.true.)
      item%handle=self%register_storage(c_loc(item%words),dims,[(1_c_int64_t, i=1,size(dims))], &
                                        element_type,one,.true.,.false.,origin,binding_probe)
      if (item%handle /= 0) exit
      ! The allocator returned memory that is still registered for an array its
      ! owner has freed. The copy is the domain's own, so it can live anywhere:
      ! keep this block out of circulation and take another.
      if (.not. allocated(self%avoided)) allocate(self%avoided(0))
      if (size(self%avoided)==0) then
        call report_overlap(self,transfer(c_loc(item%words),0_c_int64_t),count*item%bytes,origin)
        write(error_unit,'(a)') '  The field copy takes other memory; the registration above outlived its array.'
      endif
      self%avoided=[self%avoided,item]
      nullify(item%words)
      set_aside=set_aside+count*item%bytes
      if (set_aside>avoided_limit) error stop 'no host memory free of stale registrations for a resident field'
    enddo
    self%mirrors=[self%mirrors,item]
    handle=item%handle
  end function

  ! The latest write version of the arrays of these handles, which name storage the domain keeps.
  ! It is the same twice only where the runtime accepted no write to them between, by host code, by queued
  ! or launched work, or through its device access.
  ! A publication unregisters them, and their next binding has new handles.
  function written(self, handles) result(latest)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer(c_int64_t) :: latest
    integer(c_int64_t), allocatable, target :: asked(:)
    asked=handles
    call resident_require(fort_scope_write_version_v1(self%context,c_loc(asked),size(asked,kind=c_size_t),latest))
  end function

  ! Host statements are about to read and change these arrays anywhere: their
  ! values come up to date on the host, and their device copies are outdated
  ! from now on. Nothing is held while the statements run, so they may hand
  ! the arrays to routines that ask the domain for them in turn. Anywhere
  ! is what they may do, not what they do: of an array no value of which was
  ! defined yet, such as the storage the domain lends a temporary, they read
  ! nothing that comes back, and what they write defines no value for the
  ! device. A field copy among the arrays goes back into its structures and
  ! is forgotten (see host_objects). One request begins all the arrays.
  subroutine host_takes(self, handles, gathering)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    logical, optional, intent(in) :: gathering
    integer(c_int64_t), allocatable :: bound(:), forgotten(:)
    type(fort_scope_plan_binding), allocatable, target :: bindings(:)
    logical, allocatable :: copies(:)
    integer :: i
    bound=distinct_handles(handles)
    if (size(bound)==0) return
    call advance_stamp(self,gathering)
    if (allocated(self%mirrors)) then
      copies=[(any(bound==self%mirrors(i)%handle), i=1,size(self%mirrors))]
      if (any(copies)) then
        forgotten=pack(self%mirrors%handle,copies)
        call forget_mirrors(self,copies)
        bound=pack(bound,[(.not. any(forgotten==bound(i)), i=1,size(bound))])
      endif
    endif
    if (size(bound)==0) return
    allocate(bindings(size(bound)))
    do i=1,size(bound)
      bindings(i)%buffer=bound(i)
      bindings(i)%access%flags=ior(FORT_SCOPE_READ_ALL,FORT_SCOPE_WRITE_ALL)
    enddo
    call resident_require(fort_scope_original_host_begin_v1(self%context,c_loc(bindings), &
      size(bindings,kind=c_size_t)))
    do i=size(bound),1,-1
      call resident_require(fort_scope_host_end(self%context,bound(i)))
    enddo
  end subroutine

  ! Host statements are about to read the fields of the elements of arrays of
  ! derived type that stand in the bytes of memory from first, and with
  ! writing to change them: the copies the domain keeps of such fields (see
  ! bind_field) go back into their structures, and with writing they are
  ! forgotten, so that the next binding gathers them anew. Without first and
  ! bytes, every copy does: for host code that cannot name where its
  ! structures stand.
  subroutine host_objects(self, writing, first, bytes)
    class(resident_domain), intent(inout) :: self
    logical, intent(in) :: writing
    type(c_ptr), optional, intent(in) :: first
    integer(c_size_t), optional, intent(in) :: bytes
    logical, allocatable :: shares(:)
    integer(c_intptr_t) :: address
    integer :: i
    if (writing) call advance_stamp(self)
    if (.not. allocated(self%mirrors)) return
    if (size(self%mirrors)==0) return
    allocate(shares(size(self%mirrors)))
    shares=.true.
    if (present(first) .and. present(bytes)) then
      address=transfer(first,address)
      do i=1,size(self%mirrors)
        associate (kept => self%mirrors(i))
          shares(i)=kept%first < address+int(bytes,c_intptr_t) &
                    .and. address < field_end(kept)
        end associate
      enddo
    endif
    if (.not. any(shares)) return
    if (writing) then
      call forget_mirrors(self,shares)
    else
      call self%observe(pack(self%mirrors%handle,shares))
    endif
  end subroutine

  ! A host statement is about to change an array of derived type that is not
  ! allocated or associated, and may give it elements. No copy stands in them,
  ! but their lists may stand where a dead table's lists stood: list_stamp
  ! advances, so that gathered copies of those lists are not taken for theirs.
  subroutine host_gives_elements(self)
    class(resident_domain), intent(inout) :: self
    call advance_stamp(self)
  end subroutine

  subroutine advance_stamp(self,gathering)
    class(resident_domain), intent(inout) :: self
    logical, optional, intent(in) :: gathering
    self%stamp=self%stamp+1
    if (present(gathering)) then
      if (gathering) return
    endif
    self%list_stamp=self%stamp
  end subroutine

  ! The field copies marked: back into their structures, unregistered, and freed.
  subroutine forget_mirrors(self, shares)
    class(resident_domain), intent(inout) :: self
    logical, intent(in) :: shares(:)
    integer :: i
    call self%observe(pack(self%mirrors%handle,shares))
    do i=1,size(shares)
      if (.not. shares(i)) cycle
      call resident_require(fort_scope_unregister(self%context,self%mirrors(i)%handle))
      self%storage=pack(self%storage,self%storage%handle /= self%mirrors(i)%handle)
      deallocate(self%mirrors(i)%words)
    enddo
    call indexed(self)
    self%mirrors=pack(self%mirrors,.not. shares)
  end subroutine

  ! The array is about to go and its values are dead: what the domain keeps of its memory goes with it.
  subroutine release(self, values)
    class(resident_domain), intent(inout) :: self
    type(*), target, intent(in) :: values(..)
    if (.not. self%active) return
    if (size(values,kind=c_size_t)==0) return
    call retire_storage(self,transfer(c_loc(values),0_c_int64_t),size(values,kind=c_int64_t))
  end subroutine

  ! Fortran frees some arrays where no statement can release what is kept of them: a local array where its
  ! routine ends, and the copy of an actual argument after the call. An entry marks what it bound for one.
  subroutine mark_vanishing(self, handles)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: handles(:)
    integer :: i
    if (.not. allocated(self%storage)) return
    do i=1,size(self%storage)
      if (any(handles == self%storage(i)%handle)) self%storage(i)%vanishing=.true.
    enddo
  end subroutine

  ! Whether a marked array still stands where it was cannot be told: one of these handles may be of an array
  ! that is gone, and an entry is about to bind another at its address. Where one is marked, every value comes
  ! back to the host, and the entry binds its arrays anew. Without handles, any marked array counts.
  subroutine forget_vanished(self, handles)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), optional, intent(in) :: handles(:)
    integer :: i
    if (.not. allocated(self%storage)) return
    do i=1,size(self%storage)
      if (.not. self%storage(i)%vanishing) cycle
      if (present(handles)) then
        if (.not. any(handles == self%storage(i)%handle)) cycle
      endif
      call self%publish()
      return
    enddo
  end subroutine

  subroutine retire_storage(self, address, count)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: address, count
    logical, allocatable :: shares(:)
    ! The owner proves the values dead (temporary storage, not a publication).
    ! What is kept of parts of the array goes with it.
    shares=sharing(self,address,count)
    if (any(shares .and. self%storage%persistent)) error stop 'persistent storage retired through a borrowed view'
    call retire_registrations(self,shares)
  end subroutine

  ! The kept storage that retired marks goes, its values dead.
  ! The runtime waits for its queued users without downloading the dead result.
  subroutine retire_registrations(self, retired)
    class(resident_domain), intent(inout) :: self
    logical, intent(in) :: retired(:)
    integer :: i
    do i=1,size(retired)
      if (retired(i)) call resident_require(fort_scope_retire_v1(self%context,self%storage(i)%handle))
    enddo
    self%storage=pack(self%storage,.not. retired)
    call indexed(self)
  end subroutine

  ! A temporary array of a routine, in place of its ALLOCATE: lent storage while values are kept on the device,
  ! so that a call neither allocates on the device nor waits for the queue when it is through,
  ! and an ordinary allocation otherwise.
  ! The argument site tells the sites apart.
  ! Each shape asked for at a site has a slot of its own, of which the site keeps a few idle (see retire_idle_slots).
  !
  ! In place of the DEALLOCATE of such an array stands work_done: lent storage goes back to the domain with its
  ! values dead, anything else is deallocated.
  !
  ! There is one pair of routines for each type the domain lends: REAL of both kinds, and INTEGER, such as
  ! the ones and zeros a LOGICAL work array is kept as.
  subroutine work_real32_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(work_rank),upper(work_rank)
    real(c_float), pointer, contiguous, intent(out) :: values(:,:,:)
    real(c_float), pointer, contiguous :: lent(:,:,:)
    if (self%active .and. all(upper>=lower)) then
      call c_f_pointer(lent_storage(self,site,lower,upper,FORT_SCOPE_REAL32,4_c_size_t),lent,upper-lower+1)
      values(lower(1):,lower(2):,lower(3):)=>lent
    else
      allocate(values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    endif
  end subroutine

  subroutine work_done_real32_3(self,values)
    class(resident_domain), intent(inout) :: self
    real(c_float), pointer, contiguous, intent(inout) :: values(:,:,:)
    if (returned_to_slot(self,values)) then
      nullify(values)
    else
      deallocate(values)
    endif
  end subroutine

  subroutine work_real64_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(work_rank),upper(work_rank)
    real(c_double), pointer, contiguous, intent(out) :: values(:,:,:)
    real(c_double), pointer, contiguous :: lent(:,:,:)
    if (self%active .and. all(upper>=lower)) then
      call c_f_pointer(lent_storage(self,site,lower,upper,FORT_SCOPE_REAL64,8_c_size_t),lent,upper-lower+1)
      values(lower(1):,lower(2):,lower(3):)=>lent
    else
      allocate(values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    endif
  end subroutine

  subroutine work_done_real64_3(self,values)
    class(resident_domain), intent(inout) :: self
    real(c_double), pointer, contiguous, intent(inout) :: values(:,:,:)
    if (returned_to_slot(self,values)) then
      nullify(values)
    else
      deallocate(values)
    endif
  end subroutine

  subroutine work_integer32_3(self,site,lower,upper,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(work_rank),upper(work_rank)
    integer(c_int), pointer, contiguous, intent(out) :: values(:,:,:)
    integer(c_int), pointer, contiguous :: lent(:,:,:)
    if (self%active .and. all(upper>=lower)) then
      call c_f_pointer(lent_storage(self,site,lower,upper,FORT_SCOPE_INTEGER32,4_c_size_t),lent,upper-lower+1)
      values(lower(1):,lower(2):,lower(3):)=>lent
    else
      allocate(values(lower(1):upper(1),lower(2):upper(2),lower(3):upper(3)))
    endif
  end subroutine

  subroutine work_done_integer32_3(self,values)
    class(resident_domain), intent(inout) :: self
    integer(c_int), pointer, contiguous, intent(inout) :: values(:,:,:)
    if (returned_to_slot(self,values)) then
      nullify(values)
    else
      deallocate(values)
    endif
  end subroutine

  ! The storage the domain lends a site for one call: that of a slot of the site with these bounds and
  ! elements that no call has, or of a new one.
  function lent_storage(self, site, lower, upper, element_type, element_bytes) result(storage)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer, intent(in) :: lower(work_rank),upper(work_rank)
    integer(c_int), intent(in) :: element_type
    integer(c_size_t), intent(in) :: element_bytes
    type(c_ptr) :: storage
    type(work_slot) :: slot
    integer(c_size_t) :: extents(work_rank), bytes
    integer :: i
    if (.not.self%active.or.site==0) error stop 'workspace outside a checked epoch'
    if (any(upper<lower)) error stop 'empty workspace must be skipped by its reached caller'
    if (.not.allocated(self%work_slots)) allocate(self%work_slots(0))
    do i=1,size(self%work_slots)
      if (self%work_slots(i)%site/=site.or.self%work_slots(i)%element_type/=element_type) cycle
      if (any(self%work_slots(i)%lower/=lower).or.any(self%work_slots(i)%upper/=upper)) cycle
      ! Another call that is still under way, of a recursive routine, has this one.
      if (self%work_slots(i)%borrowed) cycle
      ! An earlier invocation may still read this allocation on the device. Its
      ! values are dead; they stay until this invocation's writes replace them
      ! in queue order, so that reusing a slot does not submit the queue.
      call resident_require(fort_scope_recycle_v1(self%context,self%work_slots(i)%handle))
      self%work_slots(i)%borrowed=.true.
      storage=c_loc(self%work_slots(i)%words)
      return
    enddo
    extents=int(upper,c_size_t)-int(lower,c_size_t)+1
    bytes=element_bytes
    do i=1,work_rank
      if (extents(i) > (huge(bytes)-word_bytes)/bytes) error stop 'workspace size overflows'
      bytes=bytes*extents(i)
    enddo
    slot%site=site; slot%element_type=element_type; slot%lower=lower; slot%upper=upper
    allocate(slot%words((bytes+word_bytes-1)/word_bytes))
    storage=c_loc(slot%words)
    slot%handle=self%register_storage(storage,extents,int(lower,c_int64_t),element_type,element_bytes,.false.,.true.)
    slot%borrowed=.true.
    self%work_slots=[self%work_slots,slot]
  end function

  ! The storage of a slot comes back: the slot is idle from now on.
  ! Past its site's limit, the slots idle longest go right away.
  subroutine take_back(self, slot)
    class(resident_domain), intent(inout) :: self
    integer, intent(in) :: slot
    integer(c_int64_t) :: site
    integer(c_int) :: element_type
    self%return_clock=self%return_clock+1
    self%work_slots(slot)%returned_at=self%return_clock
    self%work_slots(slot)%borrowed=.false.
    site=self%work_slots(slot)%site
    element_type=self%work_slots(slot)%element_type
    call retire_idle_slots(self,site,element_type)
  end subroutine

  ! A site keeps at most idle_shape_limit slots that no call has: the ones idle longest go.
  ! A site whose bounds change from call to call would otherwise keep a slot for each.
  ! One that comes back to a few shapes keeps them all, and waits for nothing.
  ! Slots that calls still have stay, so the calls of a recursive routine get as many as they ask for.
  ! The runtime waits for the queued users of a retired slot before its storage is freed.
  subroutine retire_idle_slots(self, site, element_type)
    class(resident_domain), intent(inout) :: self
    integer(c_int64_t), intent(in) :: site
    integer(c_int), intent(in) :: element_type
    logical, allocatable :: idle(:)
    integer :: oldest
    do
      idle=self%work_slots%site==site .and. self%work_slots%element_type==element_type .and. &
           .not. self%work_slots%borrowed
      if (count(idle) <= self%idle_shape_limit) return
      oldest=minloc(self%work_slots%returned_at,1,mask=idle)
      call retire_registrations(self,self%storage%handle==self%work_slots(oldest)%handle)
      deallocate(self%work_slots(oldest)%words)
      self%work_slots=[self%work_slots(:oldest-1),self%work_slots(oldest+1:)]
    enddo
  end subroutine

  ! The bytes of the storage that the domain keeps to lend: for the tests.
  function lent_bytes(self) result(bytes)
    class(resident_domain), intent(in) :: self
    integer(c_int64_t) :: bytes
    integer :: i
    bytes=0
    if (.not. allocated(self%work_slots)) return
    do i=1,size(self%work_slots)
      bytes=bytes+size(self%work_slots(i)%words,kind=c_int64_t)*word_bytes
    enddo
  end function

  ! A pointer from an ordinary allocation has no Slot and its caller deallocates it.
  logical function returned_to_slot(self,values)
    class(resident_domain), intent(inout) :: self
    type(*), contiguous, optional, target :: values(:,:,:)
    type(c_ptr) :: storage
    integer :: slot, extents(work_rank)
    returned_to_slot=.false.
    if (.not. allocated(self%work_slots) .or. .not. present(values)) return
    if (size(values,kind=c_size_t)==0) return
    storage=c_loc(values)
    extents=shape(values)
    do slot=1,size(self%work_slots)
      if (.not.c_associated(storage,c_loc(self%work_slots(slot)%words))) cycle
      if (any(self%work_slots(slot)%upper-self%work_slots(slot)%lower+1/=extents)) cycle
      call take_back(self,slot)
      returned_to_slot=.true.
      return
    enddo
  end function

  subroutine publish(self)
    class(resident_domain), intent(inout) :: self
    if (.not. allocated(self%storage)) return
    call advance_stamp(self)
    call forget_storage(self,.not. self%storage%persistent)
    if (allocated(self%mirrors)) then
      ! The structures hold the fields again; host code may change them freely.
      call free_mirrors(self%mirrors)
    endif
    if (allocated(self%avoided)) call free_mirrors(self%avoided)
  end subroutine

  subroutine free_mirrors(mirrors)
    type(field_mirror), allocatable, intent(inout) :: mirrors(:)
    integer :: i
    do i=1,size(mirrors)
      deallocate(mirrors(i)%words)
    enddo
    deallocate(mirrors)
  end subroutine

  subroutine end_epoch(self)
    class(resident_domain), intent(inout) :: self
    if (allocated(self%work_slots)) then
      if (any(self%work_slots%borrowed)) error stop 'unmanaged return with borrowed workspace'
    endif
    call self%publish()
    self%active=.false.
    ! However the epoch ends, the stays that it was for are over.
    self%stays=0
    !$ if (self%outer_threads > 0) call omp_set_num_threads(self%outer_threads)
    self%outer_threads = 0
  end subroutine

  subroutine close(self)
    class(resident_domain), intent(inout) :: self
    integer :: i
    if (self%domain == 0) return
    call self%end_epoch()
    if (allocated(self%hooks)) then
      call resident_require(fort_scope_wait(self%context))
      do i=1,size(self%hooks)
        call self%hooks(i)%run(self)
      enddo
      deallocate(self%hooks)
    endif
    if (allocated(self%work_slots)) then
      do i=1,size(self%work_slots)
        ! Private work values are dead, including any pending final writes.
        ! Domain close then waits for their queued users before freeing storage.
        call resident_require(fort_scope_discard_v1(self%context,self%work_slots(i)%handle))
      enddo
    endif
    call resident_require(fort_scope_close(self%context))
    if (allocated(self%work_slots)) then
      do i=1,size(self%work_slots)
        deallocate(self%work_slots(i)%words)
      enddo
      deallocate(self%work_slots)
    endif
    self%context=0; self%domain=0
    if (allocated(self%storage)) deallocate(self%storage,self%begins,self%ends,self%element,self%handles)
  end subroutine
end module
