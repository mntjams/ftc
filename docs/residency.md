# Keeping arrays on the GPU

[Resident builds](../compiler/README.md#resident-build-of-an-application) keep host and device copies
in a residency domain. The application decides when an epoch starts and ends.
FTC inserts calls for Entries and for host statements that touch their arrays.

| Task | Reference |
| --- | --- |
| Keep fields between calls | [Directives](#directives) and [TOML edits](#source-edits) |
| Diagnose transfers | [Host access](#host-access), [array copies](#array-copies) and [temporary storage](#temporary-storage) |
| Use generated Entries directly | [Caller-owned domains](#caller-owned-domains) and [buffer lifetime](#buffer-lifetime) |
| Limit GPU resources | [Memory budget](#memory-budget) and [launch queue](#launch-queue) |

## Directives

The [CDU driver](../benchmarks/cdu/cdu.toml) keeps arrays on the device across warm-up and timed calls.
A native Fortran compiler treats these directives as comments.

```fortran
!$fort enter
call warm_up()
do i = 1, steps
  call advance()
end do
!$fort leave
call report()
!$fort close
```

| Directive after `!$fort` | Effect |
| --- | --- |
| `enter [budget(<bytes>)] [if(<condition>)] [device(<n>)]` | Begin an epoch if inactive. |
| `leave` | Publish all values and end the epoch. |
| `stay` … `end stay` | Scope residency to this block. Takes the same options as `enter`. Nested stays preserve the outer epoch and host team. |
| `close` | Publish values and release device state. Call before deallocating the registered arrays. |
| `publish [if(<condition>)]` | Bring back all values and forget device copies before unknown host accesses. |
| `observe(<arrays>) [if(<condition>)]` | Refresh named arrays for host reads only. Device copies stay valid. Use `publish` if the host may write. |
| `release(<arrays>)` | Discard temporary device copies without downloading their values before deallocation. |
| `active(<logical>)` | Store whether residency is active. |
| `host` | Inside a loop, leave it entirely to host code that manages its own accesses. FTC skips extraction, descent and reporting. |
| `reduction(<op>: <scalars>) [private(<scalars>)]` | Before a Nest, permit [reordered accumulation](resident-rewrites.md#reductions). |

A directive between Nests ends their shared Entry. A directive inside a Nest keeps it on the host.
Between `SELECT CASE` and its first `CASE`, Fortran allows no statement. There, FTC refuses every directive but `host`
and `reduction`, unless it writes the construct as an [`IF`](resident-rewrites.md#helpers).

- `FORT_RESIDENT_HOST_THREADS=N` narrows the team during epochs started with `enter`.
  The original size returns at epoch end. Initialization can depend on the starting thread count.
- `domain%begin_epoch(device, keep_team=.true.)` preserves a parallel host team.

## Source edits

To keep directives out of the original sources, use `[[edit]]` in the
[application description](../compiler/resident/application.py). For example, insert a directive before a unique call.

```toml
[[edit]]
routine = "run"
call = "warm_up"
directive = "enter"
```

1. Narrow the search with `file` or `routine`.
2. Match a unique span (`at`), range (`between`), call, module or Routine end, or whole Routine.
   Text matches tolerate layout and comments.
3. Insert a template before, after or in place of the match, or generate a statement.

| Key | Generated statement |
| --- | --- |
| `directive = "enter"` | Residency directive |
| `phase = "loop"` | Start a wall-clock phase and end the preceding one |
| `report = "phases"` | End the final phase and print each duration |
| `dump = ["U", "Outputs::U_avg"]` | Write allocated arrays and shapes to files |
| `checksum = ["A"]` | Print array sums |
| `serial_reductions = ["total"]` | Run OpenMP loops summing `total` on one thread for repeatable host order. Device sums can still use partial results. |

| Scope | When the edit applies |
| --- | --- |
| `builds = ["native", "gpu"]` or `["*"]` | Both source copies before preparation |
| `[[rewrite]]` | Preprocessed GPU sources before export |
| Default or `builds = ["gpu"]` | GPU sources after Entry calls, before directive expansion |
| `option = "timing"` | Main program of each executable listing that option, native or GPU |

## Host access

Start with `audit` in `resident/prepared.json`. Each finding gives the Routine, source span,
statement, arrays and access. Look for an access repeated inside a time loop.

| Access | What moves | Common cause |
| --- | --- | --- |
| `arrays` | Only affected arrays or fields | A [plain statement](#plain-statements) or a fallback Nest |
| `publish` | All current device values return to the host | Any other code that may use a kept array |
| `leave` | All values return and the epoch ends | Host code can run an Entry and then use, change or free what it keeps, as in a call to a Routine with a [refused form](../compiler/README.md#refused-forms) |
| `release` | Nothing | [Storage ends](#deallocation), as at `DEALLOCATE` or where a Routine with a local array returns |

Host access finishes before the statement, so an early return needs no cleanup.
Reads refresh host values and keep device copies. Possible writes first refresh the host
and invalidate the corresponding device values.

- **Guards.** Access occurs inside the branch that needs it. For host loops, FTC skips access when
  it can safely determine that no iteration runs. Empty, unallocated and unregistered arrays cost no transfer.
  An Entry declined by a binding, Index check, scalar condition or branch uses the same host access rules.
- **Scope.** Selected and Followed routines get per-statement access. Other host code running during an
  epoch may need explicit directives. A directive immediately before a statement takes responsibility for it.
  Bounds and allocation inquiries do not read array values.
- **Characters.** Entries keep none. But `c_f_pointer` can make a `CHARACTER` pointer view the bytes of a kept
  array. A statement that uses such a pointer publishes. The epoch ends before a call that gets it and runs an Entry.
- **Loops.** A loop around Entries can acquire arrays on each iteration. A host write followed by a device
  use can cost two transfers per iteration. Point loops and other wholly host loops acquire once for the loop.
  Indexing a fixed stage table or selecting a whole field need not make a loop a point loop.

### Plain statements

FTC asks for single arrays only where it understands all that a statement does
([ADR 0003](adr/0003-host-access-policy.md)). That holds if both of these do:

- **Form** — The statement is an assignment, also in `WHERE` or `FORALL`, a condition, a loop, `WRITE`, `PRINT`,
  `ALLOCATE`, `DEALLOCATE`, `MOVE_ALLOC`, or a call whose Routines the sources show.
- **Names** — Each kept array that it uses is a variable such as `u`, a component of one object such as `d%u`, or a
  component of all elements such as `points%flux`.

Everything else publishes, which costs time but no values. To keep other arrays on the device, give the array a
name that Host access can use, or move the statement out of the time loop.

- **Names that the sources do not show.** `use lapack` without `ONLY` may bring any name if no source holds the module.
  FTC then does not know what the Routine means by a name of its host or of another module, so a statement or a call
  that uses one publishes. Write `use lapack, only: dgesv`.
- **Routines that the sources do not show.** A call through a procedure pointer may run an Entry. The epoch ends
  before it if it may hand over a copy, such as `2 * u`, `u(1:n:2)` or a Dummy argument `u(:)` without `CONTIGUOUS`,
  and before a loop that also uses a kept array itself.

| Code | What to write instead |
| --- | --- |
| `read (unit) u` and any other input, `OPEN` or `INQUIRE` | `read (unit) buffer`, then `u = buffer` |
| `p(1)` with a pointer `p` at `u` | `u(1)` |
| `a(1)` in `associate (a => u)` | `u(1)` |
| `cells(k)%u(1)` with an array `u` in each cell | One array with `k` as its last subscript |

A call with the epoch still open needs no access of its own if the Routine is selected or followed: that Routine
asks for what it uses. FTC publishes once before a call to a Routine that runs no Entry and is sure to publish.

### Deallocation

FTC releases an array before `DEALLOCATE` without `STAT=`, which reads no old value. With `STAT=`, another object
of the statement can fail first and leave the array in use, so the host takes it. `MOVE_ALLOC(from,to)` retires the
old target and keeps the source allocation's registration under the new name. In
`if (u(1) > 3) deallocate(u)`, the access for the condition comes first, and the release stands inside the IF.

- **Local arrays.** Entries may bind an array that a Selected or Followed routine declares for itself, also in a
  local object, as `box%w`, and the result of a function. FTC then releases it where control leaves the Routine or
  `BLOCK`, for example before `END SUBROUTINE` or `RETURN`. It publishes there instead if the name means something
  else, as inside `associate (v => grid(:,1))`, or if the array stands in an allocatable object or an element such as
  `boxes(1)%w`. An array with `SAVE` lasts and stays registered.
- **Objects.** Intrinsic assignment of a whole object, as in `current = other`, can give its arrays new storage. The
  host takes them first. A `DEALLOCATE` of an object publishes if an Entry may keep an array in it.

### Callbacks

Publishing before a callback lets it launch another Entry. Outside code may run callbacks
at registration and again later.

- **Opaque calls.** FTC ends the epoch before dispatch if a Routine without its own Host access
  can call back into guarded code and then read or deallocate an array. A temporary live
  across the exit uses ordinary allocation.
- **Pure functions.** When the declared interface guarantees a `PURE` scalar function with
  an intrinsic result, FTC can publish and keep the epoch open. The function can read
  module data but cannot call the resident runtime.
- **Subroutine arguments.** For a simple call, FTC can check the actual target with `associated`.
  The audit lists a conditional `leave` with `unless` naming the targets that handle their own arrays.
  An unfamiliar callback still ends the epoch before dispatch. An internal subroutine needs no
  check when its direct callers pass known Routines or forward their own such arguments.

A simple call through a subroutine argument meets all three conditions.

| Property | Requirement |
| --- | --- |
| Arguments | Whole contiguous arrays and `INTENT(IN)` scalar variables, by position or by the keywords of the declared interface |
| Statement | One call statement, which may span continuation lines |
| Targets | Each target is named as the calling scope sees it, including through a `USE` rename |

### Calls and derived types

Check `followed` for Routines whose host statements manage their own access. Following can extend
through wrapper calls to code that accesses nonlocal arrays. Whole-array forwarding, full slices and
contiguous leading dimensions with fixed trailing indices need no extra access at such calls.
Other expressions and sections count as uses.

FTC avoids following unknown, `PURE` and `ELEMENTAL` Routines, calls inside unsplit host loops,
[Threaded routines](#threads), incompatible OpenMP contexts and callees reached through
those paths. Their effects are handled at the call. A host OpenMP construct in a Followed routine
normally gets one access around it.

- Include module and host-associated arrays reached through callees. Generated blocks can import visible
  module arrays. Private, hidden or unresolved effects can force publication.
- A type-bound call includes all bindings of its name, even on unrelated types. A call through a
  Dummy argument stays opaque unless FTC can [account for every caller](change-analyses.md)
  of the internal subroutine. Outside code has the
  [effects declared by the application](resident-rewrites.md#specialization).
- The runtime finds overlapping registered parts by storage, even under a different name. A read of
  `faces(i,j)%points(k)%flux` may refresh only the Element field, checking each List.
  A field write, vector read or whole-array use can bring back all kept fields via `host_objects`.
  Writes invalidate them. Changes to separately stored Lists publish.
- Using a whole object such as `current` or `out%in` covers the arrays that it holds under a name, including arrays
  of constant size. Defined assignment gets the same Host access as a call to its Routine.
  An indirect path such as `runs(i)%profiles%energy` publishes if an Entry may keep that component under any name.

### Threads

**Only one thread at a time may run a Selected routine.** Threads would share its kept arrays and the
residency domain, which has no lock. FTC therefore looks for OpenMP constructs that start threads or tasks
in the prepared sources: `parallel`, `teams`, `task`, `taskloop`, their combined forms, and any directive
that FTC does not know to start none, such as `target` or `metadirective`. Preparation removes the
directives of Selected routines, so their constructs do not count.

| Threads of a construct | Effect |
| --- | --- |
| May call a Selected routine, directly or through other Routines | It is a Threaded routine and stays on the host as if it were not selected: no Entry, no kept array, and its OpenMP directives stay. |
| Make an Opaque call | Selected routines keep their Entries. The program stops if an OpenMP `parallel` construct calls one that has the run-time check, and names it. |

`selection.rejected` lists the Nests of such a Threaded routine and its array assignments that can become
Nests, or its statements as a whole if it has neither. Each reason names the Routines with the constructs.
Select all of them too, and one thread runs the calls. This does not help if an edit writes the construct,
or for a Routine with a [refused form](../compiler/README.md#refused-forms), which can't be selected.

```fortran
!$omp parallel do
do j = 1, m
  call column(q(:,j), n)
end do
```

If `column` is selected and the Routine around this loop is not, `column` stays on the host.

- **Calls** count by any name, including function references, generic names, type-bound names and calls
  from internal Routines. A Routine passed as an argument counts as called. So does one behind a name or
  an operator in a clause.
- **Callbacks.** If threads call Outside code, every Routine counts as called whose address such code can
  get: an argument of a call that the sources do not show, or of `C_FUNLOC`, the target of a pointer
  assignment, or a value in a structure constructor. So does every Routine with `BIND(C)` or a refused
  form, unless `outside_code` names the code that threads call. The OpenMP library calls nothing back.
  If such code can get a Dummy argument or a procedure pointer variable, its calls also count as Opaque calls.
- **Shared names.** A call by a generic name, an operator or assignment counts for the specific Routines
  that [may take its arguments](change-analyses.md#which-routine-does-a-generic-reference-run). If FTC can't tell the
  types of the arguments, a Selected routine can lose its Entries because threads call another Routine of
  the same generic name. To avoid this, let the threads call that one by its specific name. In a clause, such a
  name or operator counts for all its Routines.
- **Opaque calls** include those of a Routine with a refused form. Selected routines that its statements
  call stay on the host as usual. FTC also takes a construct to make an Opaque call if it stands in such a
  Routine, or if a source declares defined input or output or an OpenMP reduction. The same goes for a
  refused form in what an edit writes, and for a call to a Routine whose name only an edit gives.
- **Constructs** without an end directive count up to the end of their Routine, unless a DO loop shows
  where they end.
- **Host access** happens at the call. FTC does not follow a Threaded routine, even one that is not
  selected.
- **Helpers.** An Entry can still take in a Threaded routine, unless its own OpenMP directives go beyond
  `simd`.
- **Versions** and internal Routines of a Threaded routine stay on the host, too, even if one thread alone
  calls them.
- **The run-time check** is there only if threads make an Opaque call. Then it stands in every Selected
  routine whose statements FTC changes or whose OpenMP directives it removes, even if an edit renames it,
  and in all Versions of Selected routines. PURE Routines and main programs need none, nor does a Routine
  that only an edit changes. Host access or a call to a Version counts as a change even in a Routine without
  an Entry, so the program can stop at a call that would do no harm. Leave such a Routine out of the selection.
- **How it tells** is by `omp_in_parallel()`, so it also stops calls inside `single`, `master` and
  `critical`, where one thread runs at a time. It cannot see threads of `teams` without `parallel`.
- **One thread** has to compute the same in a Selected routine as several do: FTC removes its directives, but
  keeps statements such as `!$ id = omp_get_thread_num()`.
- **Not covered** are [threads that C code starts](#routines-handed-to-c), and a function or binding in a
  clause if it comes from a module that the sources do not show.

### Routines handed to C

C may run a Routine on a thread of its own. FTC therefore neither follows a Routine that a call hands to C, nor what
this Routine calls. They ask for no Host access, and their effects are handled at the calls of other Routines.
`reach` leaves out the Routine that is handed over, but selects what your selection calls as well. The epoch then
ends at a call that hands over a Routine that may run one of its Entries.

| Handed to C | Example |
| --- | --- |
| Its address, under any names | `kept = address(note)` after `use iso_c_binding, only: address => c_funloc` |
| The Routine itself, to Outside code with `BIND(C)` | `call register(save)` |
| The same in a line that only OpenMP compiles | `!$ call register(c_funloc(save))` |

For `c_funloc(run)` with a Dummy argument `run`, the Routines count that known calls hand over. For a procedure
pointer, those count that `run => note` gives it, in any Routine. Where FTC finds none, each Routine counts that
something besides a call names. FTC assumes that any other library runs the [callbacks](#callbacks) it gets only
during calls of that library, the first or a later one.

### Objects passed by C address

A call that hands over an address, as in `call save(c_loc(d))`, publishes if an Entry may keep an array of `d`. So
does handing C a routine with its object, as in `call start_thread(c_funloc(save), c_loc(d))`. C may run `save` on a
thread, beside later Nests. So FTC also has to prove which object the thread gets.

```fortran
subroutine save(p) bind(c)
  type(c_ptr), value :: p
  type(frame), pointer :: d
  call c_f_pointer(p, d)
  write (unit) d%u
end subroutine
```

| Part | Requirement |
| --- | --- |
| Argument | A `type(c_ptr), value` used only in one `c_f_pointer` call without `shape` |
| Pointer | A local `type(frame), pointer :: d` without `SAVE` that never gets another target |
| Arrays | No address that outlives the call, as after `kept => d%u` or `call c_routine(d%u)` |
| Every call | `c_loc(object)` for that argument, in the whole project |
| Directives | None in the project names the routine, as `!$omp declare target(save)` does |
| Handing to C | One `c_funloc(save)` and one `c_loc(object)` in the call. The routine has no other argument. |
| Object | One scalar object of the pointer's type. A parent component such as `d%frame` has the parent's type. |

An array element, a `CLASS` object outside `type is` and an address kept in a variable do not count.
If C may get the routine, Nests that fill such an object's arrays then stay on the host. The reason in `rejected`
starts with `a callback that C may run on a thread reaches components`.

**For a routine handed to C, FTC trusts the program in two ways.**

- **Address** — C runs the routine only with the address in the same call. FTC cannot notice C code or
  `extra_sources` that later pass another one.
- **Join** — The program joins the thread before it uses the object's arrays again, on the host or in a Nest.
  Host access happens only at the call that hands the routine over, and the thread asks for nothing itself.
  If C keeps the routine for later calls instead, put `!$fort publish` before each of them.

**Join the thread before any Nest that names these arrays**, even one without iterations. FTC may take their values
to the device there, and later Nests would then miss what the thread changes. A Nest that uses such an array only
under a condition, as in `if (a(i) > 0) a(i) = d%u(i)`, stays on the host. So does one over a component of an
array of objects, as in `objs(k)%w(i) = 0`, if the thread's object may be or hold such an element: the device copy
holds that component for all elements. The reason starts with `a thread may still use`.

### Dummy arrays and `TARGET`

FTC follows each Entry binding and explicit registration back to the Dummy arguments that can supply
its storage. Matching interfaces, callbacks, procedure pointers and overrides agree by argument position.
A Selected routine can have other dummy arrays that stay unchanged. Where a call may forward an array
and FTC cannot tell, preparation keeps the conservative `TARGET` choice.

For example, after `p => work`, a binding of `work(x)` also requires `TARGET` on the corresponding
argument of the interface of `p`. If `p => z` gives the same pointer an external Routine with only
an implicit interface, preparation reports the conflict. Give `z` an explicit interface that can agree.

FTC leaves external `BIND(C)` interface bodies unchanged. It can match a local implementation by its
binding label. If FTC cannot evaluate a label expression, it preserves the interface and reports a
conflict if the interface needs a new `TARGET`. A literal label makes the match explicit.

### Array copies

A noncontiguous actual passed to a `CONTIGUOUS`, explicit-shape or assumed-size dummy may be packed.
An implicit temporary can hide current device values and leave a registration after its storage is freed.
Check `copies` for calls with `leave`, before which the epoch ends. It lasts if there is a `tested` condition
and it holds, as the audit finding's `unless` says.

1. For a whole array, FTC tests `is_contiguous` where needed. A contiguous pointer or target passes
   through a `CONTIGUOUS` pointer. Otherwise the epoch ends before the call.
2. Before a call with a whole array that FTC cannot test, the epoch always ends. Examples include optional
   dummies, arrays without `TARGET` or `POINTER` and types outside REAL, INTEGER, LOGICAL and COMPLEX.
3. A simply contiguous slice of a contiguous array needs no copy. With any other section, the epoch ends
   if the callee may run an Entry.
4. A value such as `[first, w(1:n)]`, `2 * w` or `(w)` ends with the call. So does the copy that any dummy
   array takes of an Element field such as `points%x`. If the callee may run an Entry, FTC keeps the value in
   a managed temporary and unregisters it before deallocation.
   The epoch ends instead if
   - the callee may change the Element field;
   - FTC cannot tell the rank of the value;
   - a function reference takes the value, as in `s = total(2 * w)`;
   - the value is the result of a function, as in `call divide(p, add(v, w))`. The target of a pointer that a
     function returns lasts, so it goes to the callee as it stands.
5. Before any other argument that ends with the call, the epoch ends if the callee may run an Entry.
   - `z%re`, and `w(k)` with an index array `k` for a dummy such as `v(:)`
   - an associate name of a value, as in `associate (v => 2 * w)`
   - an object such as `box(2 * w)`, and a value that a defined operation or assignment takes
6. For a variable on the right side of a defined assignment, FTC relies on the compiler to hand it over as it stands.
   The standard reads `b = u(1:n)` as `call assign(b, (u(1:n)))`, which allows a copy of old host values. GNU Fortran
   11 to 17 makes none, at `-O0` and `-O3`. Reading `u` at the statement instead would bring all of it back whenever
   ELMM saves a staggered frame, where an Entry in `assign3to1` copies just the section on the device.

### Temporary storage

`temporaries` lists local rank-three REAL or default INTEGER arrays eligible for Lent storage.
Pair `ALLOCATE` and `DEALLOCATE` in the same statement sequence with no intervening exit.
The Routine must have no `RETURN` or internal reference to the array. Uses must allow a contiguous pointer
(elements, sections, bounds or whole-array arguments to ordinary dummies).

During residency, the domain lends host and device storage by Site and shape. Host guards use
`associated` for the replacement pointer. Outside residency, allocation proceeds normally.

`FORT_RESIDENT_WORK_SHAPES` sets the number of idle Slots per Site (default 8).
The value must be positive. Invalid values stop domain creation. The oldest idle Slot goes first.
Active recursive calls retain their Slots.

## Caller-owned domains

[Export the runtime](../compiler/README.md#shared-residency-runtime) once and compile each Entry separately.
Use the generated `build_sources` list, argument order, array types, execution modes and
[numerical contract](../compiler/README.md#numerical-contract). The artifact schema is version 2.
The [Entry report](../compiler/README.md#entry-report-schema-3) uses schema 3.
The Entry ABI is 3. The common runtime ABI is **2**.

Rebuild all clients, Entries, Fortran modules and the Runtime library together.
Compare `fort_scope_abi_version()` with `FORT_SCOPE_ABI_VERSION` before using the runtime.
The common version also appears in the runtime manifest and in `scoped.abi_version`.
The launch queue, external-call and trace interfaces retain their independent version 1.

| Removed ABI 1 interface | ABI 2 replacement |
| --- | --- |
| `fort_scope_stats_get` and `fort_scope_stats` | `fort_scope_stats_get_v2` and `fort_scope_stats_v2` |
| `fort_scope_completion_stats_get_v1` and `fort_scope_residency_stats_get_v1` | Read both groups of counters from `fort_scope_stats_v2`. |
| `fort_scope_host_begin` | Pass one `fort_scope_plan_binding` to `fort_scope_access_begin_v1` with `device=0`. |
| `fort_scope_device_begin` | Call `fort_scope_access_begin_v1` with one binding, `device=1` and one output pointer. |

With tracing enabled, close and disposal each emit one `statistics` evidence record per context.

The following queue operations remain available.

- `fort_scope_graph_flush_v1` submits pending work without waiting.
- `fort_scope_wait` submits pending work and waits for completion.
- `fort_scope_graph_queue_cancel_v1` cancels unsubmitted work and keeps the context open.

Direct Fortran clients can declare `bind(C)` interfaces from the C header.
See the [example client](../compiler/tests/sources/scoped_runtime/client.f90) for the new statistics and access calls.
The Fortran module also drops declarations for these C functions.

- `fort_scope_forget_definition`, `fort_scope_device_end` and `fort_scope_cancel_access`
- `fort_scope_gpu_enter` and `fort_scope_gpu_leave`
- `fort_scope_note_launch` and `fort_scope_execution_error`

A serial caller owns array handles, scalar control flow, activation and native effects.
C scalar pointers correspond to Fortran reference arguments. Binding a reference need not read it.

- **Scalar reads.** A read guarded by a conditional or a possibly empty Sequential loop can keep
  its worker native while other workers run on the GPU. See `region_execution`.
- **Offsets.** A guarded offset may require a conservative whole-buffer access.
- **Independence tests.** A scalar-dependent test runs only under its original guards,
  which must use unchanged scalar Dummy arguments.

For manual integration, link the translation units in `compiler.runtime.RESIDENT_SOURCES`.
Forced device placement rejects Entries that would leave a region on the host.

| API | Task |
| --- | --- |
| [`export_resident_entries`](../compiler/scopes/resident_entries.py) | Record source spans and bindings |
| [`compile_resident_entry` or `compile_resident_entries`](../compiler/scopes/resident_compile.py) | Write `compiler-report.json` per Entry |
| [`splice_resident_entries`](../compiler/scopes/resident_splice.py) | Insert calls and fallback blocks |
| [`make_arrays_addressable`](../compiler/resident/storage.py) | Add `TARGET` conservatively to a single source |

External device code such as ELMM's solver shares the stream and domain.
Use the [`resident_domain`](../compiler/runtime/resident_domain.f90) named `resident` in `fort_resident_application`.

| Call | Purpose |
| --- | --- |
| `domain%bind` | Bind each array |
| `fort_scope_external_execute_v1` | Declare reads and writes for the external call |
| `fort_scope_domain_workspace_reserve_v1` | Claim workspace. Use the matching `_resize_v1` and `_release_v1` calls as needed. |
| `domain%at_close(run)` | Clean up once after pending work and publication, before closing |

### Buffer lifetime

See the [C API](../compiler/runtime/scoped_runtime.h) and [Fortran interface](../compiler/runtime/scoped_memory.f90).

- Register stable contiguous host storage with an identity, generation and layout. Keep it alive until
  unregister or close. Both publish changes before returning. Independent overlapping registrations are invalid.
- Describe reads, possible writes and proven overwrites separately. Sections use zero-based physical
  coordinates and exclusive upper bounds. Exact rectangles merge only if their union is rectangular.
  Limits are 128 rectangles and 8,192 intersections. Excess fragmentation triggers reconciliation
  before coarsening or a pre-execution boundary for partial initialization.
- Access begin/end coordinates host and device validity. Writes invalidate affected sections on the
  other side. Host writes wait for conflicting work and pending DMA reads. Independent CPU work need not wait.
- `fort_scope_forget_definition` clears semantic coverage while preserving physical versions and storage.
  Exact writes define values. Retaining or registering storage does not define its contents.
  A numeric `INTENT(OUT)` declaration alone does not erase existing physical coverage in the context.
- Close publishes values and releases the stream and pool.

### After execution failure

**Never replay failed work.** A failed context still accepts the following calls.

- `fort_scope_stats_get_v2`, `fort_scope_domain_device_get_v1` and `fort_scope_domain_budget_get_v1` report state.
- `fort_scope_domain_workspace_release_v1` releases a workspace claim.
- `fort_scope_gpu_leave` restores the previous device.
- `fort_scope_execution_error` reports an execution error.
- `fort_scope_trace_set_v1` and `fort_scope_trace_restore_v1` remain best effort.
- `fort_scope_dispose_v1` frees the context without publishing. The handle becomes stale even if disposal
  cannot confirm completion of device use of host memory. In that case do not reuse that memory.

### Memory budget

Set `fort_scope_set_device_budget` before CUDA initialization. Native-only and empty accesses initialize
no CUDA resources. On first device use the context creates a non-default stream and, where supported,
a private pool retaining up to 64 MiB for reuse. Other devices use synchronous allocation.

The first epoch sets the device and budget until `close`. The first applicable limit wins.

1. Explicit `budget` clause.
2. `FORT_RESIDENT_DEVICE_BUDGET` in bytes, optionally suffixed `K`, `M` or `G`.
3. Free memory at epoch start less a reserve of one sixteenth of device capacity, at least 512 MiB.

A grouped reservation pins all required arrays. The runtime evicts older unrequested buffers,
publishing only dirty sections. Full layouts and external workspace count against the budget.
`domain%unclaimed()` gives the remaining space. If the task cannot fit **before execution**,
generated host loops can run even after previous operations have completed.

### Launch queue

Each batch launches its kernels directly in order on the context stream. A merged launch counts as one
kernel. The queue owns the argument values and section coordinates until submission or cancellation.

Tracing emits one `launch` per kernel. Read these counters from `fort_scope_stats_v2`.

| Counter | What it counts |
| --- | --- |
| `direct_kernels` | Successful queued kernel launches, including any before a failure in the same batch |
| `direct_submissions`, `queue_submissions` | Fully submitted batches |
| `launches` | Queued kernels launched plus launches recorded with `fort_scope_note_launch` |

Set the [queue variables](#environment-variables) before creating the context.
A host access drains conflicting tasks and dependencies.
An explicit flush trades batching for overlap. Cancellation only discards unsubmitted work.

### Environment variables

**Invalid environment variable values stop the run.** The diagnostic names the variable and
lists its accepted values. Omit signs, spaces and surrounding text. Empty values are invalid.

| Variable | Takes | Default | Effect | Read |
| --- | --- | --- | --- | --- |
| `FORT_SCOPE_GRAPH_QUEUE` | `0` or `1` | `1` | `0` submits each task immediately. | Context creation |
| `FORT_SCOPE_GRAPH_QUEUE_WORK` | 0 to 2⁶⁴ − 1 | 2¹⁸ | Submit at this many device threads. Zero removes the threshold. | Context creation |
| `FORT_RUNTIME_TRACE` | `0` or `1` | `0` | `1` writes a trace to standard error. | Checked at context creation |
| `FORT_RESIDENT_DEVICE_BUDGET` | Positive bytes below 2⁶⁴, optionally with `K`, `M` or `G` in either case | From free device memory | Limit the domain's device memory. | Domain creation without `budget` |
| `FORT_RESIDENT_HOST_THREADS` | 1 to 2147483647 | The application's count | Limit OpenMP host threads during an epoch. | Epoch start without `keep_team` |
| `FORT_RESIDENT_WORK_SHAPES` | 1 to 2147483647 | 8 | Keep this many idle Slots per Site of Lent storage. | Domain creation |

The two integer `FORT_RESIDENT_` variables also refuse values longer than 16 characters.
In the C API, `fort_scope_create` returns `FORT_SCOPE_ARGUMENT` for an invalid value,
as does `fort_scope_device_budget_default_v1` for the budget. `fort_scope_error` gives the message.
