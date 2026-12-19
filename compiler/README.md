# Fortran-to-CUDA compiler

The compiler turns the nests of selected Fortran routines into CUDA
kernels and keeps the arrays they use on the device for as long as the
application says. It lowers a routine into an immutable computation IR,
checks types and definite definitions, proves with `islpy` that the iterations
of a nest are independent, fuses and groups nests where that stays provable,
and emits a CUDA entry with a Fortran interface. Nothing runs on the device
that the analysis did not prove; a nest it cannot prove stays the original
Fortran.

There are two ways in:

- **A resident build of an application** (`python -m compiler.resident
  app.toml`, or `compiler.resident` from Python). A project description names
  the application's sources and the routines whose nests become entries. The preparation rewrites those sources so that each compiled
  nest is called while a residency domain is active and the original statements
  run otherwise, and builds a native and a resident executable. This is the
  production path; see "Resident build of an application".
- **One kernel entry** (`python -m compiler --input file.f90 --kernel name`).
  It compiles one routine into `shared_entry.cu` and `shared_interface.f90`
  for a caller that owns the residency domain itself.

Generated numerical code publishes a versioned `numerical_contract` in the
public JSON `build_sources` and the runtime descriptors. The
`separate-arithmetic-v1` contract requires CUDA `--fmad=false --ftz=false
--prec-div=true --prec-sqrt=true` and host C++ `-ffp-contract=off`; NVCC receives
the host requirement through `-Xcompiler`. Consumers must apply these options
and record the actual command. Original native Fortran flags remain unchanged.
The contract does not promise bitwise agreement for all arithmetic, authorize
IEEE flag observers, or change numerical tolerances.

Dynamic floating division uses a device fast path when the divisor is a normal
power of two with a normal, exactly representable reciprocal and the numerator
is finite. One multiplication then produces the same rounded result as the
original division. Other values keep ordinary division; no reciprocal
approximation or arithmetic reassociation is introduced.

```mermaid
flowchart LR
    F[Fortran sources] --> P[Preparation: preprocess, rewrite, export nests]
    P --> I[Typed numerical IR]
    I --> A[Dependence proof, fusion, launch groups]
    A --> G[CUDA entry and Fortran interface]
    P --> S[Sources with entry calls and residency directives]
    G --> R[Runtime: residency domain, coherence, queued CUDA graphs]
    S --> R
```

Proved scalar motion and loop fusion are enabled by default. Equal rectangular
loop domains fuse only when fresh dependence analysis proves the combined region
independent; inconclusive candidates keep their original passes. A rectangular
perfect prefix maps to parallel iterations; its remaining ordered body can contain
assignments, conditionals, and sequential inner loops.
`--opt-level 0` turns fusion and scalar motion off, and uses source indexing and the source schedule unless `--indexing` or `--schedule` overrides them.
Level 0 still applies distribution or interchange to a nest where that lets more of it run in parallel, and `--verbose` reports each.
Automatic axis ordering favors Fortran locality.
Parallelization is strict: a region whose independence is unproved is an
error.

## Implementation layout

```text
compiler/
├── driver/                  Command line, one-entry compilation, options
├── frontend/                Fortran parsing, lowering, and the source analysis the export uses
├── ir/                      Immutable computation nodes and execution plans
├── analysis/                Semantics, effects, dependence proofs, array sections
├── transforms/              Checked scalar motion and loop fusion
├── scheduling/              Axis ordering
├── addressing/              Static integer ranges and proved subscript widths
├── offload/                 Footprints of a region and what a launch needs prepared
├── scopes/                  Extraction of nests into entries and their calls
├── resident/                Resident build of an application: TOML descriptions, preparation, rewrites, directives, CMake
├── runtime/                 Residency domain, coherence, budgeted device memory, CUDA graphs
├── emission/                CUDA entries, kernels and launches; the Fortran interface
└── tests/                   Python, native and CUDA tests
```

The frontend and analyzer depend on the IR. Emitters consume the IR and checked
plans without importing fparser or ISL. Package entry points are
`compiler.frontend.lower_file`, `compiler.analysis.build_execution_plan`,
`compiler.emission.generate_sources` and
`compiler.driver.pipeline.prepare_function(function, *, options=CompilerOptions())`,
which returns the optimized function and its checked plan with schedules and
addressing decisions.

[What code may change](../docs/change-analyses.md) says which analysis answers
whether a statement, a routine or a call may change a variable.

## Command line

```bash
python -m compiler.resident app.toml --input NAME=PATH --output out/app \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
```

prepares and builds an application from its description (see "Resident build of
an application"); `--prepare-only` writes the resident sources and compiles
nothing, `--variant` picks one of the description's variants, `--jobs` bounds
the parallel work and `--fast-fp` relaxes the numerical options.

```bash
python -m compiler --input input.f90 --kernel advance --json --output-dir out/advance
```

writes `shared_entry.cu`, `shared_interface.f90`, the common header and the
runtime sources; compile the sources listed in `build_sources` with each one's
numerical contract and link the runtime once. The entry takes buffer handles
from its caller and always runs its regions on the device, falling back to its
generated host loops only when the device budget cannot hold a region's arrays.
`--list-candidates` reports which routines of a file compile, and
`--emit-scoped-runtime` writes the runtime alone. `--opt-level`, `--schedule`,
`--indexing`, `--host-threads`, `--verbose` and the
header options shape the entry. Output is published only after every stage
succeeded.

## Shared residency runtime

### Shared memory runtime foundation

Export the independently compiled runtime and its versioned manifest:

```bash
python -m compiler --emit-scoped-runtime --json --output-dir out/scoped
```

The output contains `scoped_runtime.h`, `scoped_entry.hpp`, `section_copy.hpp`,
`scoped_regions.hpp`, `scoped_cuda_resources.hpp`,
`scoped_runtime.cu`, `fort_scoped_memory.f90`, and `scoped-runtime.json`. Compile and link the CUDA
runtime once per executable with host OpenMP support (`-Xcompiler=-fopenmp`) and compile the common Fortran interface before its
users. The manifest identifies the ABI, source hashes, source languages, and
build ordering. No input routine is required for this operation.

A context creates its CUDA stream and memory pool when it first needs the
device, so native-only execution does not query CUDA, and destroys them when it
closes. The pool keeps up to 64 MiB of freed memory for later allocations.
At context close, stream-ordered pools queue final field downloads and field
retirement before one completion wait. Native access hooks and unregister still
publish synchronously; devices without memory-pool support retain the original
synchronous allocator path.

The public C/Fortran API provides explicit contexts, canonical buffer handles,
host/device access begin/end, completion, and close. A context is the
residency: it keeps the device copies of its buffers from create to close, and
close publishes them. Buffers borrow stable
contiguous host allocations; host storage must remain valid until unregister or
close. Registrations use explicit identities and allocation generations, validate
layouts, and reject independently registered overlapping storage. Sections use
zero-based physical coordinates with exclusive upper bounds. Access descriptors
separate reads, possible writes, and proven overwrites.
After bounded union and subtraction, adjacent rectangles merge only when their
union is itself a rectangle. This reduces copy submissions without adding cells
or filling holes. A section holds at most 128 rectangles, and at most 8,192 intersections are formed.

`fort_scope_forget_definition` clears semantic definition coverage while
retaining physical versions and device storage. Publishing already executed
writes remains possible after a semantic definition change. Exact body writes
define new values; an ordinary intrinsic numeric OUT declaration does not by
itself erase incoming physical or already established definition coverage in a
graph owner.
Neither re-registering a pointer nor keeping its allocation defines its contents.
`fort_scope_set_device_budget` limits live full-layout fields and the external
workspace claimed in the context; set it before CUDA initialization. A grouped reservation pins every buffer required
by the task, evicts older unrequested allocations as necessary, and publishes
only dirty device sections before eviction. Requested buffers must fit together;
resource exhaustion before an operation starts permits native continuation,
including after earlier completed operations.

CPU reads retain device validity. CPU writes invalidate only affected sections;
GPU writes similarly invalidate host sections. On excess fragmentation, the
runtime reconciles current pieces before coarsening. Excess fragmented partial
initialization requests a boundary before execution. Contexts initialize CUDA
lazily and use one non-default stream and private pool where supported. Host
access waits for conflicting device work and pending DMA that reads a region
before a host write. Independent CPU work does not force a device wait. All-native and empty accesses initialize no CUDA resources.
Execution failures poison the context, preventing unsafe replay; a failed
context still accepts workspace releases and statistics queries, and
`fort_scope_dispose_v1`, which frees it without publishing anything, and
nothing else.

The command queue holds launches back so that several go to the device as one
CUDA graph, which costs the host less per launch. What is held back is work the
device is not doing, and after a host read of device values the device has
nothing else to do. The queue therefore submits itself as soon as its launches
start 2^18 device threads or more: small launches are still batched, and a
launch over a whole field goes out at once. `FORT_SCOPE_GRAPH_QUEUE_WORK` sets
another thread count (0: no limit); the fields do not depend on it. A context
keeps the 1,024 launch sequences it reached last, with their graphs, and builds
again one that comes back after that; `FORT_SCOPE_GRAPH_CACHE` sets another
count. [Environment variables of the runtime](#environment-variables-of-the-runtime)
lists these two and the others.

Sections travel directly between a host array and its device copy, as the
exact rectangles an access names.

Emit a numerical entry that borrows common buffer handles:

```bash
python -m compiler --input input.f90 --kernel advance --json --output-dir out/scoped-entry
```

Scoped numerical generation publishes artifact schema 2: `shared_entry.cu`,
`shared_interface.f90`, the common header, and runtime artifacts. Its JSON lists
only the shared-entry and common-runtime build sources, including argument order,
array types and execution modes.
Consumers take the files from `build_sources` rather than by globbing the
directory.

Shared numerical entry ABI version 2 accepts scalar pointers through its C
interface, with matching Fortran reference arguments. Binding those references
does not read their values. A scalar used only behind a conditional or possibly
empty sequential loop keeps that worker native, preserving the original protection
before CUDA would capture its value. Other safe workers in the same entry can
still execute on the GPU. Public `region_execution` metadata explains each such
choice; the common memory runtime remains ABI version 1.
Protected CPU reads retain their original guards under host optimization. If a
physical section offset also uses a protected scalar, its native access uses
conservative whole-resource effects without evaluating that offset early.
A nest that is independent only for some values of the scalars has its
condition tested at the entry's start, only where the IF statements around the
nest hold. Such a nest behind an IF that reads anything but scalar dummy
arguments unchanged before it is refused, and the reason says so.

Independently generated entries link one common runtime and borrow handles
registered by their caller. They take read-only scalar parameters and are called
from one serial caller. A library that works on the context's stream, as a
device solver does, claims its own device memory in the context's budget
(`fort_scope_domain_workspace_reserve_v1`, `_resize_v1`, `_release_v1`) and runs
through `fort_scope_external_execute_v1`, which checks the effects it declares.

### Environment variables of the runtime

| Variable | Takes | Not set | Effect | Read |
|---|---|---|---|---|
| `FORT_SCOPE_GRAPH_QUEUE` | `0` or `1` | `1` | `0` submits each launch at once instead of queueing it | when a context is created |
| `FORT_SCOPE_GRAPH_QUEUE_WORK` | an integer from 0 to 2^64-1 | 2^18 | The queue submits itself once its launches start this many device threads; `0` sets no limit | when a context is created |
| `FORT_SCOPE_CUDA_GRAPHS` | `0` or `1` | `1` | `0` launches queued kernels one by one instead of as CUDA graphs | when a context is created |
| `FORT_SCOPE_GRAPH_CACHE` | an integer from 1 to 2^64-1 | 1024 | How many launch sequences a context keeps, with their graphs | when a context is created |
| `FORT_RUNTIME_TRACE` | `0` or `1` | `0` | `1` writes what the runtime does to standard error | checked when a context is created |
| `FORT_RESIDENT_DEVICE_BUDGET` | a positive count of bytes, or one followed by `K`, `M` or `G` in either case (powers of 1024), below 2^64 bytes | from the free device memory | The device memory that a resident domain may hold | when a domain is created without a `budget` |
| `FORT_RESIDENT_HOST_THREADS` | an integer from 1 to 2147483647 | the application's count | The most OpenMP threads the host uses during an epoch | when an epoch begins without `keep_team` |
| `FORT_RESIDENT_WORK_SHAPES` | an integer from 1 to 2147483647 | 8 | How many idle slots a site of lent storage keeps | when a domain is created |

Any other value stops the run with a message that names the variable and what it
takes: an empty value, blanks or text before or after the number, a sign, or a
number out of range. The domain also refuses a value of
`FORT_RESIDENT_HOST_THREADS` or `FORT_RESIDENT_WORK_SHAPES` longer than 16
characters. For a caller of the C API, `fort_scope_create` returns
`FORT_SCOPE_ARGUMENT`, as `fort_scope_device_budget_default_v1` does for the
budget, and `fort_scope_error` gives the message.

### Resident build of an application

`compiler.resident` builds a whole Fortran application so that the nests
of selected routines run on the device and their arrays stay there between
calls. The application is described, not adapted by hand:

```python
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.build import Toolchain, build

project = ResidentProject(
    sources=(
        src / "params.f90",
        src / "fields.f90",
        src / "boundaries.f90",
        src / "stepper.f90",
        src / "diagnostics.f90",
        src / "main.f90",
    ),
    selection=Selection(
        ("stepper::diffuse", "stepper::store", "boundaries::*"), minimum_nests=2
    ),
    defines=("DOUBLE",),
)
prepared = prepare(project, out / "prepared", fortran="gfortran")
build(
    prepared,
    out / "built",
    name="box",
    programs={"box": src / "main.f90"},
    toolchain=Toolchain.resolve(
        fortran="gfortran", cxx="g++-14", nvcc="nvcc", architecture="86"
    ),
)
```

The selection names routines as `module::name` or by a glob over such names.
Its `assumptions` add routines with conditions that usually hold when they
run (`Assumption(procedures, conditions)`), and its `inline` the routines
whose calls are replaced by their statements.
An internal routine is `module::host::name`, an external routine (one
that stands in no module) is `$external::name`, and a main program is
`$program::name`, given exactly; a routine inside it is
`$program::name::inner`. A name that begins with none of these stands for its
routine wherever that is: `diffuse` and `host::inner` are `*::diffuse` and
`*::host::inner`, or the routine of that name in the main program. An
application that moves its routines between modules keeps its selection
that way. The arrays of a main program live as long as
the run, like a module's. The array dummies of an external routine are bound
as they are passed: they get no `TARGET` attribute, which its callers could
not learn without an interface.

`prepare` preprocesses the sources, removes OpenMP directives inside the
selected routines (one serial caller dispatches their nests), exports and
compiles the entries, replaces each compiled nest by a call that runs while
the domain is active and keeps the original loops for when it is not, and
writes the changed sources. An entry is not called where none of its nests
has an iteration: there is then nothing to bind and nothing to launch. A nest
the compiler rejects stays host code and gets the host access to its arrays
that any host statement gets (see below). `minimum_nests` makes lost coverage an
error; an application described in TOML can record what a preparation yields,
routine by routine, and have every later one compared with the record
(`expected`, see `compiler/resident/application.py`).
`build` generates a CMake project that compiles the application twice, from
the original sources (`box-native`) and from the prepared ones with the entries
and the runtime (`box`), both with the compiler's numerical options.

What the nests cannot tell the compiler is said with residency
directives. They are comments, so the same source still builds natively:

| Directive | Effect |
|---|---|
| `!$fort enter [budget(<bytes>)] [if(<condition>)] [device(<n>)]` | Start keeping values on the device, unless that is already the case |
| `!$fort leave` | Bring every value back to the host and stop |
| `!$fort stay [budget(<bytes>)] [if(<condition>)] [device(<n>)]` … `!$fort end stay` | Keep values on the device for the part of the computation between the two, unless they already are: then neither does anything |
| `!$fort close` | Also free the device state; run it before the arrays are deallocated |
| `!$fort publish [if(<condition>)]` | Bring every value back and forget the device copies, before host code whose accesses are not known |
| `!$fort observe(<arrays>) [if(<condition>)]` | Bring the named arrays back and keep their device copies, for host code that reads them |
| `!$fort release(<arrays>)` | Retire a temporary's device copy before the temporary is deallocated |
| `!$fort active(<logical>)` | Set the variable to whether values are on the device now |
| `!$fort host` | Among the statements of a loop: the loop is host code that announces its own host access; it is neither compiled, nor looked into for nests, nor reported |
| `!$fort reduction(<op>: <scalars>) [private(<scalars>)]` | Before a nest: the scalars only accumulate there, in any order (see below) |

Without `budget` the domain may use what the device has free when the first
epoch starts, less a reserve of one sixteenth of the device (at least 512 MiB)
for what the driver and libraries allocate themselves. Arrays take device
memory when an entry first uses them; when the budget is reached the least
recently used ones move back to the host. `FORT_RESIDENT_DEVICE_BUDGET` (bytes,
or a count with `K`, `M` or `G`) replaces the derived value, for a device shared
with other work. A `budget` clause is for an application that knows its limit;
it takes precedence over both. `domain%unclaimed()` is the part of the budget
nothing claims at that moment: the cap to hand a library that sizes its own
device workspace.

A directive between two nests ends their shared entry, and a nest with a
directive inside it is left to the host. An application that cannot carry
directives in its own source passes `edit(texts)` to the project: it gets
every source after the entry calls are in place, returns the ones it changed
and may add new ones. `rewrites` applies the application's own functions to
a source before export.

Device code that is no entry, such as a library's solver, works on the same
arrays through the domain, the object `resident` of the runtime's module
`fort_resident_application`:

- it binds each array like an entry does (`domain%bind`), and runs through
  the runtime's external call (`fort_scope_external_execute_v1`) with what it
  reads and writes of each, so that the runtime brings the values there
  first and knows what changed;
- device memory of its own counts against the domain's budget as a workspace
  (`fort_scope_domain_workspace_reserve_v1`, sized within
  `domain%unclaimed()`);
- `domain%at_close(procedure)` has the domain call it once before it closes,
  with every value back on the host, to free what it holds on the device.

`src/resident_binding.f90` of the device Poisson solver that ELMM's
resident build links (its input `solver`) is such code, in Fortran alone. A part of the computation that is to stay on the
device whether or not a longer stay surrounds it stands between `!$fort stay`
and `!$fort end stay`; its host code keeps the threads it has.

The same project can be described in TOML, together with what surrounds it:

- the source trees the application is built from, pinned to git revisions,
  or archives pinned to their sha256;
- its edits, as data;
- its build: libraries, per-file options and executables, each of the
  native or of the GPU kind.

`python -m compiler.resident` reads such a description. The format is
documented in `compiler/resident/application.py`, and
[`benchmarks/`](../benchmarks/README.md) holds examples. The selections are
one list of routines (`[selection]`), and one `[[assume]]` table for each
set of assumed conditions with the routines they are for.

A description holds no code. An edit names a source and, optionally, the
routine it is confined to. It names one place:

- a piece of text found once, tolerant of layout and comments;
- two such pieces and everything between them;
- a CALL statement;
- the end of a module or of a routine;
- the whole routine.

Before, after or in place of that place it puts the text of a template file,
which belongs to the description. Or it names what the compiler writes
before or after the place, on lines of their own:

| Key | What the compiler writes |
| --- | --- |
| `directive = "enter"` | That residency directive. |
| `phase = "loop"` | The phase of that name begins: its wall clock time runs until the next phase begins. |
| `report = "phases"` | The last phase ends, and the program prints the time of each (`Wall clock time for loop: 4.151`). |
| `dump = ["U", "Outputs::U_avg"]` | Each of the arrays that is allocated is written to a file, with its shape beside it. |
| `checksum = ["A"]` | The program prints the sum of each array (`checksum a: ...`). |

The phases are kept by `runtime/phase_clock.f90`, which the build compiles
with an application whose description names one. An edit with
`serial_reductions = ["total"]`, of a source or of one routine of it, has
one thread run every OpenMP loop that sums `total`, so that two runs of the
native executable add its terms in one order; the device may still sum them
in parts.

A description names two builds of its application: `native`, the application
as its sources are, and `gpu`, the resident one. Each `[[executable]]` is of
one `kind`. An `[[edit]]` says who gets it:

| The edit has | Who gets it | When |
| --- | --- | --- |
| nothing, or `builds = ["gpu"]` | The GPU build alone. | Once the entry calls are in place: this is the `edit(texts)` hook above, and may add directives. |
| `builds = ["native", "gpu"]` (or `["*"]`) | Both builds. | On the copies of the sources, before the compiler reads them. |
| `option = "timing"` | The executables that list `timing` among their `options`, of either kind. | On the main program of each such executable. |

The names of options are the description's own. A `[[rewrite]]` is an edit of
the GPU build's preprocessed sources before export.

Forms beyond plain array loops that are supported in selected routines:

- **Loops that only accumulate scalars.** A nest such as

  ```fortran
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        p = abs(u(i,j,k)) / dx
        fastest = max(fastest, p)
        if (v(i,j,k) > 0) cells = cells + 1
      end do
    end do
  end do
  ```

  leaves nothing in any array, so it cannot be an entry as it stands. The
  preparation rewrites it (`compiler.resident.reductions`): up to 65536 device
  threads each take every 65536th iteration, in source order, and store what
  they accumulate; a second nest folds those partial results into 256 values;
  the host brings the 256 values back and folds them into the variables. Only
  those values cross to the host, the arrays stay where they are, and the
  original nest remains for the time values are not on the device. Recognized
  are `s = s + x`, `s = s - x`, `s = max(s, x)`, `s = min(s, x)`, `s = s .or. x`,
  `s = s .and. x` and the assignment of a logical constant, on scalar REAL,
  default INTEGER and default LOGICAL variables that the nest uses in no other
  way, under any conditions and inner loops; the routine may be a function
  whose result is accumulated. Maximum, minimum, integer sums and logical
  accumulation do not depend on the order, so such nests are rewritten wherever
  they are found. A sum of reals does: it is rewritten only where the source
  says the order is free, with an OpenMP `reduction` clause on the loop or with
  `!$fort reduction(+: s)` before it, or in a routine that the description's
  `reorder_sums` names. The device order is fixed, so a run repeats its sums
  exactly; they differ in rounding from a serial host sum. A nest that
  accumulates into one element of an array that none of its loops chooses
  (`flux(west) = flux(west) + u(0,j,k)`) accumulates in a scalar instead, which
  changes no value; `prepared.json` lists such nests under
  `element_accumulators`.
  A scalar the nest assigns without accumulating it is computed in a copy. It
  must therefore be local to the routine and not be named after the nest,
  or be listed in a `private` clause of the OpenMP directive or of the
  `reduction` directive. `prepared.json` lists every such nest under
  `reductions`, with `compiled` or the `reason` it stays on the host. Where
  the outer loops of a nest only choose the array that the inner loop goes
  over (`do j`, `do i`, `do k = 1, size(faces(i, j)%points)`), they stay
  the host's and the sum is rewritten for each list, under the directive of
  the whole nest. The loops are then written three times: they count the
  lists, they start the nests of every list, and, after one trip for the
  values of all the lists (`listed` in the record), they fold each list's
  values in the order of the source. The values of a list stand behind those
  of the lists before it in one array that the routine keeps. Loops whose
  bounds name what the nest assigns stay once around it, with a trip for
  each list. A nest
  that also writes array elements, calls a subroutine, has more iterations
  than a default integer counts, or whose rewritten form the compiler rejects,
  stays on the host. In the last two cases the original nest runs as host code
  like a nest that does not compile, and brings back what it reads; only the
  nest of one list among others publishes the device values first, which costs
  a full download each time it is reached.

  A value that only the device needs does not come to the host at all. The
  mean of a field that the next nest subtracts from it is such a value:
  brought to the host, divided there and handed to that nest, it would have
  the device wait for the trip. Where a nest reads what an earlier nest
  accumulated, the variable is kept as the one element of an array of the
  routine's (`kept` in the record), and three kinds of statement are
  written for the device: the fold of the final values (a nest of one
  thread, in the host's order, so the value is the same); an assignment to
  the variable from scalars, `mean = mean / count`, as a loop of one
  iteration; and an IF construct of one branch that only the value decides
  and that holds nothing but nests, whose condition goes into each
  nest. Any other statement that names the variable is host code that
  names an array and asks for it where it stands, so the rewrite is right
  whatever uses the value. The variable must be the routine's plain own:
  a scalar it declares on one line without attributes or a first value,
  no dummy, no function result, no loop variable, and named by no
  directive and no internal routine. A condition goes into its nests
  only where the loops' bounds are plain scalars, nothing in the nests
  calls or changes the value, and no loop variable is named after the
  construct.

- **Sums into array elements.** A nest may add to elements of an array that
  its outer loops choose while it does other things, as a flux loop adds each
  flux to its plane's element of a profile: `profile(k) = profile(k) + flux`
  in loops over `k`, `j` and `i`. As an entry, such a nest runs the loops over
  `j` and `i` inside each iteration of the one over `k`, since every term of
  an element comes after the one before. Where the source says the order is
  free (an OpenMP `reduction(+: profile)` clause or `!$fort reduction(+:
  profile)`), or the description does (`reorder_sums`) for a nest in no loop
  whose outer loops do not all choose the element, the preparation
  (`lower_element_sums` in
  `compiler.resident.reductions`) has the nest add each term to a partial sum
  of its iteration of all the loops but the innermost; a nest before it sets
  the partial sums to zero and one after it adds them to the elements. Only
  the innermost loop then runs inside each parallel iteration. The partial
  sums are an allocatable array that the routine saves, allocated anew only
  when the loops leave its bounds. The order of each sum is fixed and the
  same on the host; it differs in rounding from the source's. Taken are the
  arrays that the nest mentions only as `a(s) = a(s) + x`, `a(s) = x + a(s)`
  or `a(s) = a(s) - x`, with one `s` that names nothing the nest assigns and
  not the variable of the innermost loop, in a nest of at least two
  rectangular loops with nothing but assignments, IF and DO. `prepared.json`
  lists the nests under `element_sums`, each with its `arrays`.

- **Array assignments.** An assignment to an array section inside a loop is
  part of the loop's nest: each section is a further loop dimension, and a
  section of a known small extent is assigned from a snapshot of the right-hand
  side, as the statement requires. An array assignment outside every loop,
  such as `total = total + field(1:nx,1:ny,1:nz) * weight`, is written as its
  nest by the preparation (`compiler.resident.array_statements`) when the
  nest repeats it exactly: every name is declared in the same file, no array
  is a pointer, the assigned array appears on the right only as the same
  elements or as a section that shares none with the assigned one (the copy
  of the layers at one side of a field to the ghost layers at the other,
  `a(-1:0,:,:) = a(n-1:n,:,:)`: the bounds are compared when the statement
  runs, and the statement itself runs where the two sections may share an
  element), the right-hand side uses operators and elemental intrinsics, and
  an allocatable array assigned as a whole keeps its shape (an automatic
  array that the preparation made allocatable always does, see below).
  Working arrays of
  a routine (its own arrays without `ALLOCATABLE`, `SAVE` or `TARGET`) are
  left alone. `prepared.json` lists the statements
  under `array_statements`, `lowered` or with the `reason` they stay. A nest
  that does not compile runs on the host like the statement it came from,
  with the host access to its arrays that any host statement gets.

- **Array operations of run-time extent in nests.** The front end takes a
  section in a nest where its extent is a constant it knows (`sum(w(i-1:i+1))`
  is three terms). Where the run decides the extent, and for COUNT, ANY and
  ALL of any extent, the preparation (`lower_section_operations` in
  `compiler.resident.array_statements`) writes the operation as the loops it
  stands for: `rate = rate + sum(a(:,k)) * dz(k)` gets, before it, a loop that
  adds the elements of the section to a scalar in the order of the array, as
  GNU Fortran does, and an array assignment of run-time extent becomes its
  loops. SUM (also with MASK), DOT_PRODUCT, COUNT, ANY and ALL of expressions
  that combine sections element by element are taken, a SPREAD of a section
  along a constant dimension among them, in loops that call no routine.
  `prepared.json` lists the statements under `section_operations`, with the
  `loops` they became or the `reason` they stay.

- **Private arrays of run-time size.** A loop that works on a line of a field
  at a time often keeps a copy of the line in an array that its OpenMP
  directive makes private, such as `real :: tmp(-2:ubound(u,dir))`. An entry
  runs all iterations at once and needs a line for each, so the preparation
  (`compiler.resident.private_arrays`) gives the array one more dimension for
  each of the loops that stand directly inside one another, from the one the
  directive names, and allocates it around them. An array assignment that
  names the array is written as its loops, and a LOGICAL array is kept as
  INTEGER ones and zeros. The statements of the innermost of those loops then
  get the loops each for itself where that changes nothing (no scalar carries
  a value between them, and an array that one assigns is named in both by the
  same iteration's subscripts): the copy of the lines and the work on them
  become nests of their own, whose loops all run in parallel. A statement
  that then stands alone under a condition which the loops do not change (a
  scalar they give no value, or whether an optional argument is there) takes
  the condition outside them. The loops' dimensions stand after the array's
  own, unless the loop fills the array from a section of another array, one
  element for one (`tmp = u(i,:,k)`): the array is then laid out like that
  one (`tmp(i, :, k)`), so that an entry walks both in one order where it
  would otherwise walk one of them across its lines. The array stays
  as it is where it is used outside those loops, where a loop does not count
  by one or its bounds change, or where a LOGICAL array is used other than by
  its elements; `prepared.json` lists each array under `private_arrays`,
  `expanded` or with the `reason`. Arrays of constant size are held as
  scalars by the entry and are not touched. What a `parallel` construct makes
  private counts for the loops of its loop directives, where the name stands
  in those loops only.

  The change summaries follow calls in the loops. An unknown call may
  change any variable it can reach, including one passed to it. The
  allocation evaluates the bounds again. For a non-intrinsic function
  such as `width(n)`, the preparation requires a known summary with no
  changes or pointer stores, and no input, output, STOP or ERROR STOP
  in the function or anything it calls. A function internal to the routine
  may read its locals, so it rules out expansion. For other functions,
  the loops must leave every actual argument and every module and COMMON
  variable unchanged.

- **Automatic arrays.** A local array whose bounds are known only when the
  routine is called, such as `real :: az(0:nz+1)`, lives on the stack for
  one call. An entry binds an array by where it stands and keeps values of it
  on the device, and the next call has something else at that place. A REAL
  automatic array that a loop of a selected routine names, or a loop of
  one of its internal routines, therefore becomes
  an allocatable array that the routine saves (`compiler.resident.storage`):
  it is allocated with the bounds of the call, anew where they differ from
  those of the call before, after the domain has released the old one. An
  automatic array has no values when a call begins, so keeping some changes
  nothing a program may rely on. An array that an OpenMP directive makes
  private, one whose bounds are named constants, and the arrays of a
  RECURSIVE, PURE or ELEMENTAL routine stay as they are; `prepared.json`
  lists the arrays under `automatic`.

- **Nests written for a cache.** A nest that works through its points strip
  by strip (a loop with a step over the strips, and inside it a loop from the
  strip's first point to `min(first + step - 1, last)`) keeps what a strip
  needs twice in a private scratch array sized for the cache. No dimension
  for the iterations can be given to such an array, and a device has no cache
  to fit. The preparation takes both back (`compiler.resident.cache_forms`).
  A read of the scratch array becomes the expression that one perfect nest of
  assignments gave the element before, in the same pass through the block,
  where the bounds show that the nest assigned every element that is read;
  the nest then goes. The loop over the strips and the loop over a strip's
  points become one loop over the points, for as many loops as the OpenMP
  directive let run in any order (`collapse`), where nothing but the bounds
  names a strip; a step that is no positive constant is asked first, since
  no strip runs with a step below one. `prepared.json` lists the arrays under
  `private_arrays` as `forwarded`, or with the `reason` they stay, and the
  joined nests under `strips`.

- **Arrays that hold one constant.** A routine may fill an array of its own
  with one value. The version of a routine for calls that leave an optional
  argument out, for instance, keeps the default of a mask that the argument
  would have refined. On a device such an array is a field that one nest
  writes and another reads back. Where every statement that gives an
  allocatable INTEGER or LOGICAL array of the routine a value gives it the
  same constant, each read of an element becomes the constant, and the array
  goes with the statements that fill, allocate and deallocate it
  (`compiler.resident.constant_arrays`). An element that was given no value
  has none to read, so nothing a program may rely on changes. The array stays
  where anything else could give it a value or uses it whole. `prepared.json`
  lists the arrays under `constant_arrays`, each with its `constant` or with
  the `reason` it stays.

- **Arrays of any declared shape but one.** The arrays of a nest may be
  assumed-shape or explicit-shape dummies (with constant or run-time lower
  bounds), allocatable dummies, and module arrays; the entry gets their
  bounds at each call. An assumed-size array (`a(*)`) has no extent the
  device copy could take, and a pointer array may share storage with another:
  nests that use either stay on the host, with that reason. An optional
  array is an entry's in a nest that stands in a branch taken only where
  `present` of it holds (alone or joined to more conditions by `.and.`); a
  nest that trusts its caller for that stays on the host. A default LOGICAL
  array comes to an entry as the INTEGER words it is stored in
  (`bind_logical32`): an element is read as whether its word is not zero and
  stored as one or zero, which is how the host compiler stores and reads it;
  a nest that names a section of one stays on the host. An array is bound
  by its first element and its extents, and what a dummy is associated with
  is known only when the entry is called. It may be something that cannot be
  kept that way: a strided section of the caller's array or an empty array.
  The domain then gives no handle, and the original statements run with the
  host access they would have as host code (see below). It may also be memory of which the domain
  keeps something in another way: a part of an array that is kept as a whole
  (a plane of a field, say), the array that a kept part is of, or the same
  memory under another shape. What is kept then comes up to date on the host
  and is forgotten, and the array is kept as it is bound now. Two places
  that bind one array in two ways so pay for its way to the host and back
  each time one follows the other; the first time that happens at a place,
  the standard error names the place and what was kept. An allocatable
  array that the nests only read may not be allocated when they run, in a
  program that reads no element of it then: the block that calls the entry
  binds one element of its own in its place. It does the same for an array
  without an element that the nests read only in statements under an IF,
  such as a field that the configuration at hand does not carry and that a
  routine is handed all the same. That needs an entry that makes no value
  of the array's extents (a loop bound, a count): one element is not the
  extent of none, and such an entry is given the array or not called.

- **Parts handed on as arrays.** A program may keep several fields in one
  array and hand each to routines as an array of its own,
  `call advance(scalar(:,:,:,sc))`: their entries keep that part. Nests of a
  routine that hands parts on, of the routine that contains it or of one
  it contains, may name elements of one part in the array itself,
  `scalar(i,j,k,sc)`. Their entry binds the part too, as an array of one
  dimension less with the array's own lower bounds, so that the domain keeps
  it one way. That is done where every mention of the array in the nests is
  such an element, all with the same last subscript, which the nests neither
  assign nor pass to a subroutine; the nests may ask for the array's bounds
  and sizes besides. The array is one whose parts stand in memory as arrays
  (allocatable, `CONTIGUOUS` or of explicit shape). The block that calls the
  entry asks whether the array is allocated and has the part; where it does
  not, the original statements run.

  A loop that goes from part to part is the host's: one around a call or a
  function that is handed `scalar(:,:,:,sc)`, and one around nests that name
  elements of `scalar(:,:,:,sc)` only, such as the last loop of
  `average = average + scalar * weight` written as a nest. What stands in it
  binds the part of each iteration, at one launch a part. A nest that names
  more of the array (another part, its size in the last dimension), and any
  nest of a routine that hands no part on, binds the array, and pays for
  the change of binding as above.

- **Loops around nests.** A loop is either the outer loop of a nest or a
  loop that runs around nests: an iteration, a time loop, a sweep. It may be
  the second kind when its body holds a nest beside other statements, or
  one nest while its iterations may depend on each other through an array
  they assign: every iteration assigns the same elements, or the body also
  names the array at another position along the loop, as a plane that uses
  the plane before. Such a loop
  is first taken as a nest. It is one where its iterations depend on each
  other but nothing else in the nest does: an element that takes only from
  its own earlier values, or from the same element of the plane before. The
  loop then runs inside each parallel iteration (see
  [Legality](#legality-and-caller-contract)), and one launch does all its
  iterations. When it cannot be
  one (it calls a routine, carries a directive, or its iterations depend on
  each other across the other loops as well), the nests in its body are tried
  in its place. Where one of
  them compiles, the host runs the loop and they are entries, called once
  per iteration, and `prepared.json` lists the loop under the selection's
  `descended`; a loop with many short iterations then costs a launch for
  each. Where none compiles, the loop is rejected as a whole, with the
  reasons of what it holds under `inside`, and its arrays go to the host
  once. The same holds of a loop in which no nest can be an entry to begin
  with and that calls no routine whose statements ask for arrays
  themselves (a selected or a followed one), such as loops over the grid
  around a nest over a table of nine numbers, or around a function that is
  called at every point: it is one piece of host code, where the host
  running it would ask for its arrays at every point.
  Nests that share an entry are tried one by one in the same way when
  the entry does not compile: one of them may be all that stands in the way
  of the others. An array
  assignment in such a body is written as its nest like one outside every
  loop. A nest in such a body that only accumulates scalars is rewritten only
  where an OpenMP `reduction` clause or `!$fort reduction` marks it, whatever
  it accumulates: unmarked, it may be the private accumulation of each
  iteration of a nest.

- **Branches that only the host can run.** A nest may hold a statement that
  no entry can take in: a `STOP`, output, a call of a routine that is not
  pure, that calls itself, or that the sources do not give. Where it stands
  in a branch that scalars decide which the nest leaves alone, such as
  `if (viscosity <= 0) call error_stop(...)` at every point of a wall, the
  entry is made of the nest without that branch, and the block that calls it
  asks the branch's condition first: where it holds, the original
  statements run with the host access they would have as host code. A branch that the
  values of the grid decide keeps its nest with the host. What keeps a nest
  from the device may also be something that only shows when the nest is
  looked at as a whole, such as a loop inside a routine it calls. A nest
  that cannot be exported is therefore tried without each of its branches
  that scalars decide, one at a time and up to eight of them, and is an
  entry without the first that makes it one. A branch that calls what may
  come to an entry is never taken out: the host runs the loop around it.

- **Sums that each iteration of a loop takes.** A profile of a field is a sum
  over each of its planes: a loop over the levels that sets a scalar to
  zero, adds the terms of a nest to it, and stores it. The source adds the
  terms of a plane in the order of its loops, which one thread of the device
  would have to do for each plane. Such a loop is written as three: one that
  sets the sums of all its iterations, kept in an array, one nest that adds
  the terms to them, and one that does what the loop does with each sum.
  The nest is then summed like any nest that sums into the elements of an
  array (`lower_element_sums`, above): the terms of each
  innermost loop by a thread of its own, then those sums. That is another
  order than the source's, here without the source having left it free: the
  last bits of such a sum can differ from the native program's, as between
  two orders of any sum, so a sum of reals is taken only in the routines
  that the description's `reorder_sums` names. `prepared.json` lists the
  loops under `iteration_sums`. A loop is taken that holds, in this order,
  the first values of its sums, one nest of at least two loops that only adds
  to them, and whatever uses them.

- **Nests that are independent for some values of their scalars.** Whether two
  iterations of a nest touch the same element can depend on integer values
  the nest starts with: a halo copy whose two sides meet in a grid of one
  cell, a nest that reads one level of an array and writes another where the
  two levels are scalars. The dependence analysis says for which values
  iterations conflict; where that leaves values for which they do not, the
  nest is compiled for those, and its entry checks the condition before it
  does anything. Called with other values it declines, and the caller runs
  the original statements with the host access they would have as host code. A subscript
  that is not affine but does not change while the nest runs, such as
  `mod(step, 2) + 1`, counts as one such value. A condition that would only
  say that one of the nest's loops has a single iteration is not used: such
  a nest is rejected, or its outer loop is left to the host. The report of an
  entry lists its `conditions`.

- **Scalars that only a branch reads.** A scalar that only a branch of a nest
  reads may be undefined where no iteration takes the branch. An INTEGER or
  REAL variable that is always there (a local, a dummy argument, a module
  variable) is passed by value all the same: reading it at the call loads a
  value that nothing uses. An allocatable scalar may not be there, so an
  entry gets it by reference and reads it only where the original statements
  would; a nest in which only a branch reads one stays on the host.

- **Loop variables that are read after their loop.** The host variable of a
  compiled nest keeps its old value, so the entry call is followed by the
  nest's loops without their statements when a later statement reads one of
  its DO variables. A nest whose other scalars are read later stays on the
  host.

- **Fields of an array of derived type.** A nest may read and write
  `points(i, j)%field` for an array of derived type and a scalar REAL or
  default INTEGER field, and read a default LOGICAL field, which the entry
  takes as the INTEGER words it is stored in. Each field used is one array resource. Its values are
  strided through the structures, so the domain keeps a contiguous copy
  (`bind_field`), gathered when the field is first bound and written back to
  the structures at the next publication or `!$fort observe(points(:)%field)`.
  Nests over different lists get entries of their own. A list of a type that
  extends another has the components of both, and each is bound where it
  stands in an element, whichever type declares it; a type with parameters
  stays out.
  The array may be the list of one element of a table:
  `faces(i, j)%points(k)%flux`, with a rank-one pointer or allocatable
  `points` in each element of `faces`. The list is bound as the array it is
  when the entry is called. The subscripts of the table are therefore names
  or constants that the nest leaves alone. A nest of a selected routine that
  goes from element to element of a table may read REAL or default INTEGER
  fields of their rank-one allocatable lists on the device, including in
  a pure helper, of its own module or of another, in any source. The table
  may have several dimensions. The compiler gathers these fields and keeps
  the copies across calls until a host write or a new stay may have changed
  them. A device write to a gathered field rules out
  gathering. See `gathered_lists` in `prepared.json` for the decision.
  Any other loop
  that goes from list to list is the host's, and what stands in it is an
  entry per list. A list
  that is not associated, that is empty, or whose elements stand apart
  (`points => all(1:n:2)`) leaves the statements to the host. A list may be
  an array that also has a name of its own, or a part of one. A nest that
  writes a field and uses the same field of the same type under another
  such name stays on the host, and the domain keeps one copy of a value
  however it is bound: a field bound as a part of what is kept, or across
  it, brings the kept copy back first and is kept as it is bound now, which
  the standard error says once per place.
- **Arrays that one object holds.** `current%energy(k)`, for a scalar
  variable of derived type and an array of numbers that is its component,
  names an array of its own: one of fixed size inside the object, or an
  allocatable one, which is there or not and has the bounds it was
  allocated with. An entry binds it under the object's name, like any
  array, also through a dummy of the type or a polymorphic dummy, whose
  declared type has the component. A component behind a pointer, or in an
  object that is an element of an array, is not bound this way.
- **Routines that a nest calls.** A nest that calls a routine is an
  entry when the routine's statements can be inlined into it (see the
  supported subset below). A variable of the routine's module that the
  nest's own routine does not see is taken from the module by the block
  that calls the entry, under a name of the block's own; one that the module
  keeps private cannot be handed over from there, and the nest stays on the
  host. These things in the routines that the selected
  routines reach by calls or function references, in the same source or,
  through the USE statements that bring a module routine's name, in
  another, are rewritten first, in the prepared source: a pointer that the first
  statements of a loop's body point at the element the loop variable selects
  (`p => points(i)`), and that is used only for its fields, is that element
  (also in the selected routines); a SELECT CASE on a variable, or on a
  field of the element a loop is at, is an IF
  construct (also in the selected routines); an ASSOCIATE construct that
  only gives names to variables, their elements or their components, none of
  which its statements point elsewhere or allocate, is written out, each name
  as what it stands for (also in the selected routines); a call or a
  function reference that leaves out optional arguments names a
  copy of the routine without them, in which `present` of each dummy is
  the constant it is at that call and the branches this decides are gone
  (the copy of a selected routine is selected with it, so its nests
  become entries as well; a statement that refers to one function both with
  and without an argument keeps the function; the copy for a caller of
  another source is declared PUBLIC and named in a USE statement of the
  caller, and a selected routine gets none for such a caller, since the
  edits of a description name it where it stands); a
  RETURN that leaves early becomes the end of an IF branch whose ELSE holds
  what follows, or, where what follows would be needed in two branches, sets
  a flag that guards it; and a loop without control that counts its
  iterations up to a cap (an iteration to convergence that gives up after
  fifty tries, also where the cap is one side of an `.or.`) becomes a counted
  loop, after a copy of the body for the first iteration, whose body runs
  while a flag says the loop has not been left. `prepared.json` lists each
  rewrite under `helpers`, with the reason where one could not be made.
- **Scalars and arrays that a loop's OpenMP directive makes private.** The
  preparation removes the directive and writes `!$fort private(...)` at the
  end of the DO statement. Those variables have no value when an iteration
  starts or after the loop, as in OpenMP: where a branch reads one before
  setting it, the entry gives it a value at the start of each iteration, and
  what follows the loop does not need the entry's value. With `collapse`,
  an iteration is one of all the loops the directive names, and the value
  is given in the innermost of them: given further out, it would make the
  loops between run one iteration after another. That is the case of a
  small tensor set by loops over its own subscripts at every point of a
  grid, where nothing says that the loops set every element that is read.
- **Short local arrays that a nest only reads.** A local array of at most 16
  elements that the routine sets before the nest, such as a table of
  reciprocals, comes to the entry one value per element.
- **Elements that are one value for a nest.** A table of coefficients read as
  `rho(stage)`, where the nests do not change `stage`, is one number for the
  whole entry. The call reads it on the host and passes it; the array gets no
  place on the device and is not bound, so a named constant or an expression
  may be the actual argument behind it. This is done for an array of which
  the nests of an entry use nothing but such elements, each reached in every
  iteration, and which is not allocatable, a pointer or optional.
- **Writes through index values.** A nest such as
  `a(idx(i)) = a(idx(i)) + v(i)`, or the same with index fields of a list, is
  independent across iterations exactly when its subscripts name a different
  element each time. The compiler cannot know that, so the call block checks
  it on the host: it walks the nest's loops and marks each addressed element.
  If an element is named twice, the original loop runs with the host access it
  would have as host code. The answer is kept until host code, another entry
  or a device access through the runtime writes one of the index arrays, or
  until a scalar or an element passed as a value that the check reads
  changes. Writes to other arrays leave it standing. All subscript tuples an
  array is written through, in all nests of the entry, are marked in one mask,
  so the nests are also independent of each other and nests over the same
  iterations become one launch. A scalar that the iteration sets once, at the
  top of the loop's body and before it is used, from index values and other
  values the nest does not change (`xi = points(i)%xi`) stands for those
  values. A subscript the nest computes otherwise, or an element that a CALL
  statement may change without the nest assigning it, keeps the nest on the
  host. So does a check that reads anything but integer scalars, constants,
  elements and fields of arrays, and the bounds of those arrays and of the
  arrays checked, besides LOGICAL scalars, REAL scalars of 4 or 8 bytes,
  INTEGER components of scalar structures and the bounds of other arrays in
  its conditions, or one that reads a name that a BLOCK or ASSOCIATE construct
  declares; and so does a nest that changes what a check reads, or that stands
  in a loop where a check reads a scalar variable. A tuple that the nest only
  reads is checked too, under the same rules: it may name the element that
  its own iteration writes, but none that another iteration writes. The nest
  stays on the host where such a read stands in other loops than the writes
  or in a helper, and where an array or field that the checks of the nest
  read is a dummy argument or has the TARGET or POINTER attribute: the check
  does not notice host code outside the selected routines that changes it
  through a pointer, so its answer would be kept across the change. A check of written tuples alone has the
  same blind spot, and keeps its answer across such a change. A nest that
  only reads the array runs in a launch of its own. In a loop that an OpenMP
  directive calls parallel, the promise covers the reads.
  A tuple is checked only in the iterations that reach it: the check tests
  the conditions of the IF statements and constructs around it as the nest
  does, each inside the one before, and reads the tuple's index values only
  where they hold. So a point that skips an index value of 0 is not checked
  against the array, and in a loop over points each of which changes the
  velocity component that its `component` names, two points of different
  components may stand at one place. A condition follows the rules of the
  rest of the check; one that the check cannot test before the nest, or not
  where the nest tests it, keeps the nest on the host.
- **Loops that an OpenMP directive calls parallel.** A PARALLEL DO promises
  that the iterations of its loops are independent. The promise is taken
  where the compiler's own model cannot decide, through subscripts it does
  not know, and not where its clauses or its loop let iterations take turns
  (ORDERED, REDUCTION, an ATOMIC or CRITICAL construct). A loop that calls
  routines keeps the promise where each of them, and what they call, is a
  routine of the project's sources that holds no line of OpenMP; a
  conflict between accesses that the model knows exactly keeps the loop on
  the host whatever the directive says.

Branches on run-time configuration keep nests apart: each branch is an entry
of its own. When the application knows which values the configuration has
while its fields are on the device, a selection lists them in `assume`, as
comparisons `<expression> == <integer constant>`, bounds such as
`viscosity > 0` with another relation, or a LOGICAL variable or its
negation (`.not. buoyant`):

```python
Selection(
    "faces",
    ("boundaries::apply",),
    assume=("kind(west) == PERIODIC", "kind(east) == PERIODIC"),
)
```

Each routine of the selection then gets a specialization, a second body with
the branches these conditions decide folded away, in loops as well. The
routine tests the conditions once at entry, in every call, and runs the
specialization where they hold and its body as written otherwise: a run in
which they do not hold is still right, and slower. The nests that end up next
to each other share an entry, and those that write different sections of one
array, such as the ghost layers of opposite faces, share a launch. A routine is
specialized only where nothing that it runs may change a variable that the
conditions test: neither its own statements nor any routine that they may call,
its internal routines and the routines of other sources among them. The change
summaries of all sources tell, by variable and not by name, so a USE rename or
a host's variable counts as what it is, and an OpenMP clause that changes its
list items, such as `linear(k)` or `reduction(+: s)`, counts as a change of
them. A line that only OpenMP compiles, such as `!$ tid = 0`, is a comment to a
compiler without OpenMP and the statement it holds to one with OpenMP: the
routine is checked as each reads it, and is refused where either check refuses
it or where the conditions fold its body otherwise with OpenMP, as where a `!$
use` gives a named constant another value or a line `!$ else` opens a branch. A
routine is refused where a summary shows such a change, where a summary is
unknown, as for a call of a routine that no source defines or a directive of
another sentinel than OpenMP's, such as `!$acc`, and where a tested variable is
one that **Outside code** may keep; the error names the calls on the way to the
change. Refused as well are a routine that uses a tested name for an index or
for an associate name of another variable, a routine that opens an OpenMP task
(`!$omp task`, `!$omp taskloop`), whose body may run after the call returns,
conditions that decide no branch of a routine, conditions that call a function
other than an intrinsic one, and tested variables that the routine's statements
cannot speak for: one whose declaration no source shows, and one that is
VOLATILE, ASYNCHRONOUS, BIND(C), a coarray, THREADPRIVATE, or in COMMON or
EQUIVALENCE. The check assumes what the Fortran standard lets a compiler
assume: the program keeps the rules for **Actual arguments** that share
storage, and no other thread changes a tested variable during the call. It
assumes too that the bodies of the sources are the ones linked, and that
**Outside code** reaches only what the program hands it, and COMMON blocks and
BIND(C) variables by their names. A module that no source holds, such as
`mpi`, is taken to bring only names that the description's `outside_code`
patterns match, and no name where it lists none: a name of such a module that
no pattern matches would make the check unsound. Without patterns, a call of
an MPI routine beside `use mpi` is a call of a routine that no source
defines, which refuses the routines that call it. The conditions are for
values that are set before the time step, such as a configuration.

Calls keep nests apart as well: a small routine that is called once per
field, such as a halo update, gives each call its own entries. A selection
names such routines in `inline`:

```python
Selection("faces", ("boundaries::apply",), inline=("boundaries::corners",))
```

Each call to them from the selection's routines is replaced by the callee's
statements (`compiler.resident.inlining`), before the assumed conditions are
folded, so the nests of the calls stand in the caller and are grouped like its
own. The replacement is text substitution and is made only where that is
exact: caller and callee are in one module, or the callee is an internal
routine of the caller; the callee has nothing but declarations of its
dummies and plain scalar locals, and statements without RETURN; each array
dummy gets a whole array declared with the same bounds, or, where it takes
its shape from the call (`a(:)`, `a(-2:)`), a whole array or whole lines of
one, such as `u(:,j,k)`, with every subscript of the dummy written as the
element it stands for; each scalar dummy is INTENT(IN) and gets something the
statements do not change. A constant argument decides the callee's branches on it, a local that
is assigned once from unchanged values is replaced by its value, and the
callee's OpenMP directives go the way of the caller's. A call that does not
fit stays a call; `prepared.json` lists each one under `inlined`.

While an epoch lasts the host mostly runs serial code between kernels, and a
parallel region it still enters wakes the whole OpenMP team. With
`FORT_RESIDENT_HOST_THREADS=<n>` in the environment the domain narrows the
team to `n` threads when an epoch begins and restores the application's count
when it ends. The count the application starts with is left alone, because it
can decide results (a parallel random initialization does). An epoch during
which the host still does its parallel work is begun with `keep_team=.true.`.

With `FORT_RESIDENT_WORK_SHAPES=<n>` in the environment each site of lent
storage keeps at most `n` idle slots, in place of eight (see the temporary
arrays below).

`prepare` also emits the host access for the host statements of the selected
routines. A statement there that stays host code and
names an array some entry binds would read values that are newer on the
device, or change values the device then no longer has. The preparation puts
the hand-over around it:

- arrays the statement only reads are brought up to date and stay on the
  device;
- arrays it may change (an assignment target, input, an actual argument the
  called routine does not take `INTENT(IN)`) are taken by the host before
  the statement: their values come up to date there, and their device copies
  are outdated from then on. Nothing is held while the statement runs, so
  nothing is handed back after it, also where control leaves it early, after
  the opening statement of a construct, and where a routine it calls asks
  for the arrays in turn;
- an array it deallocates is released first. `MOVE_ALLOC(from, to)` touches
  no value: what is kept of an allocation stays with it under its new name,
  and only what `to` held before is released.

The generated block asks the domain which of the arrays it holds when the
statement runs. An array that is empty, not allocated, or that no entry has
used yet costs nothing, and a dummy that is part of a bound array stands for
that array, as one that spans arrays kept part by part stands for each. A statement in a branch of an IF construct or in a case of a
SELECT CASE construct takes its host access there, so a branch that is not taken
costs nothing. The host access of a one-line IF is taken inside its condition, and
that of a host loop, of several loops next to each other, or of an OpenMP
construct that holds nothing but loops, only when one of them runs at all. A field of the elements of an array of derived type
that the statement only reads comes up to date by itself, also where the
statement reaches it through the lists of a table (`faces(i, j)%points(k)%flux`,
with a pointer or an allocatable `points` in each element of `faces`): every
list of the table is asked, and the domain knows a field by where its
values stand, under whatever name an entry bound it. Where an entry binds a
field through such a list, the array may have a name of its own in host
code: every array of the list's type counts as one that entries may keep. A
statement that reaches a kept field in a way no array stands for (through a
pointer that is no element of a table) has
all device values published first, and so has one whose array of derived
type holds lists that entries may keep, which stand apart from its elements.
A statement that changes such a field, that reads a field that is a vector,
or that uses its array as a whole has what the domain keeps of the fields
of the array's elements come back into them (`host_objects`, by where the
elements stand, or every copy where they do not stand one after the other),
and where it changes them, forgotten, so that the next entry gathers them
anew. A call into host code that itself reaches selected
routines, and a loop statement that reads an array while entries run in the
loop, end the stay on the device instead: the entries in there need the arrays
where the host statement needs them too.

Where the device does not run an entry's statements after all (an array
cannot be kept as it is bound, the index check or the entry's own condition
says no, a branch the entry was made without is taken), they get what they
would get as host code that stays on the host, as the audit judges the nest:
the arrays they read come up to date, those they change are taken, and
nothing else moves. Every value comes back only where what they reach is not
known, and the stay ends where they call host code that reaches entries.

The selected routines are not all the code that is looked at. A routine
of the sources that a selected one calls is *followed*, and so is each that
it calls in turn: its statements get host access where they stand, like the host
statements of a selected routine, and a call of it needs nothing for the
arrays it is handed whole. So a routine on the way from one selected
routine to another needs no selection of its own, and a statement deep in
the calls takes the one array it uses, where otherwise the call at the top
would have ended the stay on the device for all of them. A nest of a
followed routine is host code like its other statements, and so is an
OpenMP construct with its directives: each gets its host access once, around the
whole of it.

A loop is looked into only where entries run in it. Such a loop works on no
points, and a call in it comes to a loop of a selected routine; in a
selected routine, a loop around nests is one too. A loop works on points
where its variable is a subscript of an array in it. Two uses do not count:
a subscript of a table, whose extent there is a constant of the program (the
stages of a time step with their coefficients, the three directions), and a
subscript that picks the part of an array a routine is handed (one field
of several). The host runs it, and a host statement in it takes
its arrays in each iteration, between the entries: an array that the
statement changes and an entry uses crosses twice per iteration, which the
audit shows as that statement. Every other loop is one piece of host code,
which gets its arrays once, around all its iterations.

The statements of a followed routine ask the domain. That is worth its cost
between entries and nowhere else, and one thread must run them. Not followed,
wherever else it is called, is therefore a routine that is called in a loop
that is not looked into (once for each point, at worst) or inside an OpenMP
parallel construct, a routine with OpenMP directives outside such a
construct, and whatever one of these calls in turn. Neither are `PURE` and
`ELEMENTAL` routines, routines that are not of the sources, and
routines that neither name an array other than their own locals nor reach
a routine that does. A call of a routine that is not followed is judged
where it stands, as described below. `prepared["followed"]` names the
followed routines.

Nothing is generated for a statement that a residency directive directly
precedes, or that only passes such arrays whole to routines that are
selected or followed. A wrapper that is neither and only passes its arrays
on counts as what it calls. A part of an array that stands in memory as an
array of its own (all of the leading dimensions and one index in each of the
others, of a contiguous array) is handed on like the array, and so is all
of every dimension of any array (`a(:,:,:)`); any other
section, or an expression of an array, is a use. Asking for an array's bounds
or allocation is not a read. A
call through a type-bound procedure counts as a call of every routine
bound under that name in the declared type of the object, in the types it
extends and in the types that extend it (the declared type of a component is
that of its declaration, followed through the components before it; in every
type of the sources where the sources do not say), and an array it passes is changed only if one of
them may change it. A call through a dummy procedure counts as a call of
each routine that the calls of its own routine give it: the sources are
the whole application, so all those calls are in them. An array that no entry keeps does not count, however the
statement uses it. A dummy array counts whatever it
is called, since the array it is associated with may be kept on the device
under another name; the generated block asks the domain when it runs.
A field of the elements of an array of derived type counts when an entry
keeps it, and the array as a whole when entries keep one of its fields.
An array that one object holds counts like any array, under the object's
name: the statement asks for `current%energy`, or for the same array
through the dummy it is handed. A statement that names the object as a
whole (hands it to a routine that is not looked into, reads it into
another) takes every array the object holds, and one that assigns the
object whole has the domain let go of them first, since the assignment may
allocate them anew. An array of an object that is reached in a way no
single array covers, such as `runs(i)%profiles%energy`, brings every value
back where entries keep an array of that type and name.

A host routine that is called without being followed may use arrays it is
not handed: module arrays, or variables of the calling routine where it is
internal to it. The call gets host access to those as well, through the host
routines that the called one calls in turn; an array a routine only
passes whole to selected routines is theirs. A module array that is not
visible at the call under its own name is brought in by a `USE` in the
generated block. Every value is published first where an array cannot be
named there (it is private to its module, or a local name hides it), and
where a call may reach a routine of the sources that is not known: one
through a dummy procedure that some call gives more than the name of a
routine, or whose own routine is itself handed on, or a type-bound call
whose bindings are not all found. A routine that is not of the sources, an intrinsic or a library's,
sees only what it is handed. Where a called host routine may deallocate a
kept array, the stay on the device ends.

`prepared["audit"]` lists the statements that got
host access, each with its routine, lines, text, arrays and `access` (`arrays`,
`publish` where every value comes back, or `leave` where the stay on the
device ends): every one is a place where
arrays may travel, so a statement that shows up in a hot path is worth
selecting or rewriting. The audit looks inside the selected routines and
the followed ones; host code that runs while values are kept on the device
without a selected routine calling it needs a residency directive.

An array handed whole to a dummy that is `CONTIGUOUS`, of explicit shape or
of assumed size is copied where its declaration does not make it contiguous
(a dummy of assumed shape without `CONTIGUOUS`, or a pointer): the caller
packs it into a temporary and unpacks it after the call, and gfortran 11 does
so for a `CONTIGUOUS` dummy even where the array is contiguous at run time.
A selected or followed routine, or a wrapper around them, then sees to the
copy, which the domain does not know: its statements read the copy's values
from the host, its entries keep the copy's newest values on the device, where
they are lost when the copy is unpacked, and the domain keeps a registration
at storage that is freed. Such a call asks when it runs whether the arrays
it hands whole are contiguous (`is_contiguous`). Where they are, it hands
them over through `CONTIGUOUS` pointers, which no compiler copies; that needs
each array to be a pointer or a target in the source as it is written out,
and the resident build gives the dummies with an `INTENT` the `TARGET`
attribute. Otherwise, and where an array is neither, the call manages a
temporary of its own: it brings the array back from the device, copies it
into an allocatable array that it hands over, brings that back, copies it to
the array as host code that hands the array to the host, and has the domain
forget the temporary before it is deallocated. A pointer's target is held for
the copy back. A section that such a dummy takes is a copy too, which the
audit counts as a use at the call: the array comes back first, and where the
callee may change it and runs entries, the stay on the device ends. Only a
section that a routine with entries only reads gets a temporary as well, so
that the domain forgets the copy before it is freed; a simply contiguous
section (colons, a triplet without a stride, single indices) of a contiguous
array is no copy. Where no temporary can stand in (a function reference, an
optional dummy, an array component or an array of another type than REAL,
INTEGER, LOGICAL or COMPLEX), the stay on the device ends where the test fails,
and before the statement where it cannot be asked. `prepared["copies"]` lists
the calls, each with its test (`tested`) or why it has none (`untested`);
those that manage temporaries or end the stay are findings of the audit,
which hold only `unless` the test holds.

A selected routine's temporary arrays get lent storage from the domain. An
array that the routine allocates and deallocates in each call would cost a
device allocation per call and, at its `DEALLOCATE`, a wait for everything
queued that still uses it. Where the array is a local REAL or default INTEGER
array of rank three that entries keep on the device, and each `ALLOCATE` has
its `DEALLOCATE` later among the same statements (in one branch, with nothing
between them that leaves), it becomes a contiguous pointer and the statements
ask the domain: while values are kept on the device it hands out host and
device storage that stays from call to call, one slot per site (such an
`ALLOCATE`) and shape; otherwise the array is allocated as before. A site
keeps at most eight idle slots, which no call has: when one more comes back,
the one idle longest goes, so a site whose bounds change from call to call
keeps no slot for each. Slots that calls still have stay, however many a
recursive routine asks for. The exchange is made only where a pointer behaves
like the allocatable did: the array is used by its elements, sections and
bounds, or passed whole to a routine that takes an ordinary array, the routine
has no RETURN, and no internal routine names the array. Host code that takes
such an array from the device asks whether the pointer is associated, where it
would ask of another whether it is allocated. `prepared["temporaries"]` lists
the arrays.

`compiler/tests/apps/box` is a complete small application built this way. Its
resident run writes the same bytes as its native run
(`test_resident_application_cuda.py`).

The lower-level pieces are usable on their own:

### Resident entries for a caller-owned domain

An application that keeps its fields on the device across many calls owns a
residency domain: a Fortran object of the runtime's `resident_domain` type, or
an extension of it, that binds arrays to handles and says whether it is active.
The compiler supplies the numerical entries and the calls to them in these
steps, all in `compiler.scopes`:

- `resident_entries.export_resident_entries` extracts the nests of the
  named routines into small entry modules. It decides the entry boundaries
  and records, for each entry, its source span, its parameters and the
  original variables they stand for. Spans it cannot extract are listed as
  rejections.
- `resident_entries.pass_scalars_by_value` rewrites exported entries so that
  lower-bound parameters, and scalars the caller names as defined before any
  entry runs, are `VALUE` arguments.
- `resident_entries.compile_resident_entries` compiles every exported entry
  for forced device placement, in process, and writes its sources next to a
  `compiler-report.json`. An entry the compiler rejects, or one that would
  leave a region on the host, joins the rejections with its span.
  `compile_resident_entry` does the same for one entry and is what the command
  line runs for `--kernel`.
- `resident_splice.splice_resident_entries` writes each source with its
  compiled spans replaced by a block that binds the arrays through the domain
  object and calls the entry while the domain is active, and runs the original
  statements otherwise. A rejected span stays native with the host access of a
  host statement around it; the caller can supply its own text for such a
  span instead. `storage.make_arrays_addressable` adds `TARGET` to the
  arrays a domain can bind.

The domain is the object `resident` of the runtime's module
`fort_resident_application`. The caller keeps everything the compiler cannot
know: which routines to export, when the domain is active, and the effects
of native code. `compiler.runtime.RESIDENT_SOURCES` lists the runtime
translation units such an application links, and
`compiler.emission.numerical_contract` the compile options they require.

## Supported Fortran subset

Module subroutines are selectable without annotations. A `! kernel` comment
inside a subroutine marks it for `--list-candidates`:

```fortran
! kernels
module example
  implicit none
  integer, parameter :: knd = kind(1.0d0)
contains
  ! kernel
  subroutine scale(a, factor, n)
    real(knd), intent(inout) :: a(:)
    real(knd), intent(in) :: factor
    integer, intent(in) :: n
    integer :: i
    real(knd) :: tmp
    do i = 1, n
      tmp = a(i) * factor
      a(i) = tmp
    end do
  end subroutine scale
end module example
```

- Default `integer` (signed 32-bit), default `real` (binary32), and resolved REAL kinds 4 and 8
  scalars and assumed-shape dummy arrays; INTEGER and LOGICAL may name their default kind (`integer(4)`,
  `integer(kind=int32)`, `logical(4)`). Array rank and loop nesting depth
  follow native Fortran language/compiler limits.
  Integer literal tokens must fit before applying unary signs: `-2147483648`
  rejects, while `(-2147483647-1)` is valid. Constant integer operations check
  every intermediate result, including division by zero and `ABS(INT_MIN)`.
  Unknown runtime values retain the existing arithmetic and ABI.
- Explicit `intent(in/out/inout)` arrays. Omitted array intent is conservatively
  treated as `inout`; omitted scalar intent is treated as read-only input. Scalar
  entry argument writes remain unsupported. Pure numerical helpers can write
  private scalar actuals with explicit `INTENT(OUT/INOUT)`. `contiguous` and `target` are accepted;
  pointers remain unsupported.
- `CONTINUE` statements, which do nothing.
- Counted `do` loops with positive or negative integer strides, including
  invariant runtime stride expressions. A stride whose constant value is zero
  (`2-2` as well as `0`) rejects; a runtime zero stride diagnoses at loop entry.
  Empty domains do not launch.
- Perfect and imperfect nests. The analyzer maps the loops of a rectangular
  perfect prefix whose iterations are independent, wherever they stand in it:
  all of them in most nests. Assignments, the other loops of the prefix and
  remaining inner loops execute in their original order within each parallel
  iteration. Bounds may depend on outer indices in sequential loops.
  Fusion retains the ordered body of each original mapped iteration.
- Host scalar and array element assignments before, between, or after nests.
  Private temporaries must be defined before each read in the mapped iteration
  and unused after the region. Sequential loops may carry a scalar
  initialized within that iteration; their final induction values are available
  within the iteration too.
- Grouped arithmetic `+`, `-`, `*`, `/`, unary signs, integer/real literals,
  `SIZE(array, dimension)`, and `SIZE(array)` total element counts.
  Default real literals retain single precision; `D` exponent literals use
  binary64. Explicit kind suffixes use their declared numeric precision.
  Integer constant powers from zero through sixteen lower to ordered products;
  a REAL power of a REAL is `pow`. An integer literal with a kind next to a
  REAL operand is the REAL literal of its value. `MIN` and `MAX` of REAL
  arguments of two kinds take each in the wider kind, as GNU Fortran does.
  Default LOGICAL scalars of the application are passed in the entry's kind.
- Affine access relations and constant-stride congruences are modeled exactly.
  Invariant non-affine bounds are captured as symbolic parameters. Unknown
  subscript coordinates are conservatively unconstrained, allowing read-only
  indirect gathers and writes whose other coordinates already distinguish
  parallel iterations. Identical squared affine subscripts, such as `a(i*i)`,
  receive a simple injectivity proof when every access shares that expression
  and its operand is proven nonnegative or nonpositive throughout the region.
- Calls to helpers by position or by keyword. Resident preparation can embed
  helpers from other modules. For an element of a module array of derived type,
  a version can take its index when it fits the default INTEGER kind. If the
  helper defines the type in its module and cannot see the array, the caller
  can pass the public numeric fields that the pure helper reads.
  Inlining creates fresh
  locals per call and preserves actual storage identities and case-insensitive
  Fortran name resolution. An array constructor or another fixed vector may
  be the actual for a fixed `INTENT(IN)` array dummy; it is copied into an
  array of the dummy's shape. A function may return a fixed array. A short
  private vector may be read, and one of its elements assigned, at an index
  known only when the code runs; the element is chosen by comparisons.
- Source-backed pure module/internal functions and subroutines, including lexical
  captures and scalar function results. A routine counts as pure when it is
  declared `PURE` or `ELEMENTAL`, or when it does what such a routine may:
  it changes only its own locals and its `INTENT(OUT/INOUT)` dummies, keeps
  nothing from one call to the next, does no input or output, does not stop,
  gives every dummy an intent and calls only routines that are pure in the
  same sense. Pure scalar input actuals may be
  expressions; pure function arguments require `INTENT(IN)`. An array element
  passed to a writable scalar dummy is copied in and back around the call. Helper work remains
  at its original expression evaluation point, including guarded `ELSEIF` paths.
  Recursion rejects; numerical inlining is bounded to depth eight and 128 calls.
  In exported resident entries a helper's array arguments may declare lower
  bounds as constants (`a(-2:,-2:)`) or read-only default INTEGER dummy arguments
  (`a(lb:,lb:)`), including in a DIMENSION attribute. The helper must use the
  array by element or hand it whole to another helper. The embedded helper
  counts from one and shifts subscripts by the bound supplied at each call.
  A helper that asks for the bounds or the size of
  such a dummy is taken in where every call hands it the array of that name.
- Fixed-size private numerical arrays with constant explicit bounds, including
  negative bounds, scalarize to independently defined scalar storage. Each array
  has at most 256 elements. Constant indexing loops are unrolled with a shared
  256-iteration budget, and so is a loop around a point of the loops it stands
  in, such as `do ii = i-3, i+3` with `w(ii-i)`: it has as many iterations
  wherever the point is. Unknown private subscripts remain boundaries. Array
  arguments retain Fortran element-order association and dummy-bound rebasing.
  Explicit-shape helper arrays require private fixed array actuals or read-only
  fixed `PARAMETER` vectors.
- Fixed-cardinality sections with one varying axis support elementwise
  expressions, private array assignments, short serial `SUM` and `DOT_PRODUCT`,
  and `NORM2` with GNU Fortran's scaling, in its order of operations.
  Captured-array section origins can depend on the mapped coordinates when the
  endpoint difference is provably constant. Each vector has at most 256 elements,
  with at most 4096 expanded elements per numerical closure. Nonzero constant
  strides and empty vectors retain Fortran order; omitted endpoints use declared
  lower/upper bounds regardless of stride. Right-hand-side values are captured
  before overlapping private-array writes, and scalar broadcasts evaluate once.
  Sums/products accumulate in logical element order from a typed zero under the
  supported native numerical contract; this grants no parallel reduction contract.
  Private `SIZE`, `LBOUND` and `UBOUND` inquiries
  preserve original bounds and empty-array semantics. Scalar real `PARAMETER`
  declarations and rank-one numeric `PARAMETER` vectors preserve typed initializer
  expressions. Outlined source regions retain a bounded closure of imported and
  lexical constants, original bounds and dependencies, without registering them
  as mutable captures or private arrays. Private `INTENT(OUT)`
  outputs require complete ordered definitions on every reached helper path.

An original rank-one numeric `PARAMETER` can also be forwarded unchanged to a
required fixed-shape `INTENT(IN)` module companion. This association keeps the
original argument and native ABI; it adds no `TARGET`, temporary, address or
device registration for the coefficient array. A serial reached perfect nest
may capture an invariant element as a separate typed scalar operand.
Ordered nonempty checks precede queries and operand preparation, and the value
is read from the original formal only after its original guards and a valid
index check. Empty nests execute their original source without querying or
reading dormant inner controls. Joined worksharing, uncertain indices or
activation, and unsupported associations stay native. Original array read
effects remain public, with an explicit projection for managed coherence.
When managed and immutable entities share a declaration, only the managed
entities receive `TARGET`; the original entity order and attributes are retained.

An immutable scalar `PARAMETER` whose initializer is outside the outlined
constant language can supply its original Fortran value as a read-only scalar
argument. Its canonical binding must be visible from the original numerical
owner, including through imports and renames. The compiler does not recompute
that initializer on the GPU or fold it with Python. Inaccessible helper-local
constants remain native, and array `PARAMETER` initializers still require their
complete compile-time dependency proof. Source and initializer changes invalidate
the outlined artifact identity.

Real fixed-vector work, including short `SUM` and `DOT_PRODUCT`, carries a
numerical-environment requirement: an entry diagnoses a host rounding mode
other than nearest, or enabled floating-point traps, before it does numerical
work. Source that observes IEEE exception flags stays native.

Logical arrays, writable scalar entry arguments, recursion, runtime-cardinality
slices and snapshots,
non-pure expression call arguments, other intrinsics/operators, explicit lower
dummy array bounds, and
unsupported specification statements reject with a source location.
An entry itself has no parallel reductions; a resident build rewrites loops that
only accumulate scalars before they reach this frontend (see "Resident build of
an application"). `IEEE_IS_NAN` of `IEEE_ARITHMETIC`, the intrinsic module or a
source module that stands in for it, is read as the comparison `x /= x`.
Scoped source generation has the additional proven array-operation normalization
described above; it does not make arbitrary numerical slices legal. Initialized scalar recurrences, scalar
live-outs, final induction values, and otherwise unproved regions are
rejected with the reason. General nonlinear or indirect writes
are parallelized only when conservative relations prove independence; no runtime
alias or index-uniqueness checks are introduced.

Transcendental helper tests cover both precisions, zero gradients, repeated
singular values and signed zero against native Fortran. Ill-conditioned spectral
intermediates can amplify small scalar/vector math-library rounding differences:
an independent rank-deficient diagnostic observed approximately `7.5e-9` in a
nominally zero binary64 singular value with gfortran 16.2 at `-O3` and contraction
disabled. This does not establish strict agreement for those intermediates.
Complete application field tolerances remain the acceptance criterion and are
not relaxed to admit a helper closure.

### Conditions and scalar intrinsics

Scalar `LOGICAL` values, logical literals/operators, numeric comparisons, block
and single-line `IF`, `ELSEIF`, and `ELSE` are supported. Definitions after a branch
must be valid on every path. Host branches use recursive execution plans, and
device predicates participate in conservative dependence analysis. CUDA preserves
host/device coherence when entering and leaving host branches. Logical scalar
arguments are explicitly converted to `logical(c_bool)` by the Fortran bridge.

The following intrinsics support scalar expressions in both C++ and CUDA:

- Numeric functions: `ABS`, `MIN`, `MAX`, `SQRT`, `EXP`, `LOG`, `LOG10`, `SIN`,
  `COS`, `TAN`, `ASIN`, `ACOS`, `ATAN`, `ATAN2`, `SINH`, `COSH`, `TANH`, `MOD`,
  `MODULO`, `SIGN`, and `DIM`.
- Conversions and rounding: `REAL`, `INT`, `NINT`, `FLOOR`, `CEILING`, and `DBLE`.
  `REAL` defaults to binary32 and accepts constant `KIND=4` or `KIND=8`; `DBLE`
  returns binary64. Integer results use the default signed 32-bit kind, including
  explicit `KIND=4`. `INT` truncates toward zero; `NINT` rounds ties away from zero.
- Type/model inquiries: `KIND`, `EPSILON`, `TINY`, and `HUGE`. These use the
  declared type of a scalar or whole array without reading its value. `HUGE`
  supports INTEGER and REAL; `EPSILON` and `TINY` require REAL.
- Array inquiries: `SIZE`, `LBOUND`, and `UBOUND` on whole assumed-shape dummy
  arrays, with constant or runtime INTEGER `DIM` and optional `KIND=4`. `SIZE`
  without `DIM` returns the total element count. `LBOUND` and `UBOUND` require
  `DIM` because array-valued results are unsupported. Dummy lower bounds are 1,
  and upper bounds are their extents, including 0 for an empty dimension. Runtime
  dimensions must lie within the array rank.
- Selection: `MERGE` with matching numeric or logical scalar sources and a
  logical mask.

Positional and standard keyword arguments are accepted. Numeric functions preserve
supported argument kinds and arithmetic grouping; `MIN`/`MAX` require at least
two arguments (more are taken two at a time from the left; what gfortran gives
for several arguments has the bits of that order, also with NaN and signed
zeros among them), and multi-argument numeric functions require matching types and
kinds. Transcendental functions require REAL arguments. `MOD` follows the dividend's
sign and `MODULO` follows the divisor's sign. Numeric runtime helpers evaluate each
argument once. Logical arrays, array-valued elemental calls, other result kinds,
and unlisted intrinsics remain unsupported.

Semantic validation and definite definitions live in `analysis/semantics.py`;
structural effects live in `analysis/effects.py`; `analysis/planning.py` builds
execution plans. Intrinsic signatures
live in `ir/intrinsics.py`; `runtime/numeric.hpp` is assembled into the existing
shared support header.

The optimized GNU Fortran numerical contract is checked against `gfortran-15
-O3` for both REAL kinds. Two-argument runtime `MIN`/`MAX` preserve ordered
operand selection, including signed zero. A finite leading literal uses the
separately checked constant-first form, including degenerate numerical clamps.
Unordered multi-argument forms are not covered by this contract and new helper
closures retain native execution for them. IEEE exception guards remain at
their original source locations. Scoped runtime calls save and restore the
caller thread's rounding mode, exception flags and trap mask; numerical
computation is not moved into them.

## Legality and caller contract

For each region the analyzer constructs statement iteration domains,
multidimensional read/write access maps, and the original lexical schedule. It
composes access maps to find ordered read-after-write (RAW), write-after-read
(WAR), and write-after-write (WAW) conflicts. Every conflicting pair must have
identical **mapped iteration coordinates**, including every dimension assigned
to CUDA threads. Ordered same-cell updates and recurrences inside sequential
loops are accepted within one mapped iteration. Conflicts between
mapped iterations are rejected.

A perfect rectangular prefix maps all its loops where that leaves no conflict
between mapped iterations. Otherwise it maps every loop whose iterations are
independent with the other loops inside it, whether that is an outer loop, a
middle one or the innermost: none of the headers of such a prefix reads what
the nest computes, so its loops can stand in any order. A flux loop that takes
from an element and gives to its neighbour along one direction is parallel in
the other two; a loop that sums into an element chosen by another loop is
parallel in that one. The loops that are left run inside each mapped
iteration, in their order: everything that depends on each other keeps the
order of the source. The first loop goes inside only where all the others are
mapped then. Otherwise the nest is rejected, and a resident build tries its
body in its place (see *Loops around nests*), where the loops may be
independent in more ways.

A dependence error includes source/call provenance, affected accesses, the
symbolic conflict relation, and a conflicting-iteration witness. Embedded
single-line actions inherit their enclosing source span while retaining inline
call stacks. If unknown indices, variable-stride congruences, or branch effects
without predicate constraints widen the model, successful reports and conflict
diagnostics label the dependence model conservative. A conservative conflict
witness shows why independence could not be proved, rather than promising a
collision for every caller's runtime data.
Branch-free affine models remain exact; proofs do not split paths by predicates.
`--verbose` also displays exact/conservative modeling and sequential loop counts.
Unfused regions execute in original order, honoring cross-region dependencies.

Distinct array arguments must not overlap whenever either is written. The
compiler does not perform runtime overlap checks. Repeated actual arguments in
an inlined helper retain shared identity and are analyzed as aliases. Callers
must provide valid extents and sufficient storage for every accessed index;
general bounds checking and broader Fortran semantics are outside this subset.

### Checked fusion

The pipeline first proves source regions independently. Greedy fusion then matches
equal rectangular domains with constant nonzero strides and scalar/extent-only
bounds, substituting iterator identities without regrouping expressions. Same-point
operations retain their order. Fresh analysis must prove that combining the bodies
introduces no conflicts between parallel iterations; shifted RAW, WAR, or WAW
conflicts keep the passes separate. Conservative non-affine models may prevent
fusion even when each original region is independently legal.

A temporary reused by successive passes does not prevent fusion when the
second pass's existing private-scalar proof establishes a definition before
every per-iteration read and no escaping value. The merged body is still checked
again. Carried values, live-out scalars and array dependences remain barriers.

Intervening scalar setup can move before the first pass only when its inputs are
available and unchanged and its destinations are unused by the crossed loop. Array
accesses never move. Scalar lifetimes, bound snapshots, symbol identities, and
source provenance are preserved. Fusion stays inside each host branch. Invalid
source remains a compilation error; an inconclusive optimization keeps its original
form. Verbose reports explain each applied or skipped candidate.

### Scheduling

Scheduling follows legality analysis and fusion. `RegionSchedule` records axis
order and CUDA thread count; emitters render those choices.
Automatic ordering scores unit-stride accesses in Fortran storage order, weighting
writes twice as heavily as reads. Unknown accesses receive no locality credit,
and ties keep original innermost-first order. The loop that walks the first
dimension most runs fastest; the others follow in the order of the dimensions
they walk, unless one iteration reaches further along one of them than a
compact stencil does (more than four elements of one array apart, read
directly or by a loop inside the iteration): that loop then comes right after
the fastest, so that what an iteration shares with its neighbours along it is
still at hand. `--schedule source` preserves the source's
order; either explicit schedule choice overrides the optimization-level default.

Bounds are captured in source order, with inner bounds suppressed when an outer
loop is empty. The schedule reorders ordinal coordinates and reconstructs signed
Fortran indices. Host workers and CUDA threads each take every n-th point of
the flattened domain, for any rank. Iteration products are
checked for overflow before launch, and zero factors suppress spurious overflow
errors for empty domains.

### Checked wide addressing

After scheduling, the addressing planner selects subscript arithmetic that can
use signed 64-bit loop coordinates directly. Static interval proofs must show
that every original intermediate result fits default INTEGER, including division
and integer `ABS`, `MIN`, and `MAX`. Unknown or unsafe arithmetic keeps its
existing lowering; expressions are never reassociated. This is separate from
dependence analysis and does not add runtime guards or additional kernels.

Only mapped iterator ranges are refined, using bounds and signed strides;
constant loops use their exact last executed index. Other integer values retain
the full signed 32-bit range. There is no branch-sensitive or assignment-based
refinement. Bound arithmetic without a safe range proof contributes an unknown
INTEGER snapshot. Neither array extents nor valid accesses imply tighter scalar
bounds. For example, a loop beginning at 2 with an unknown upper INTEGER bound
can use wide `i` and `i-1` subscripts, while `i+1` retains source arithmetic.

Each complete subscript is selected independently, including nested array
accesses. Shared C++/CUDA rendering consumes the plan and preserves scalar
INTEGER arithmetic, the ABI, `SIZE` conversions, and integer array-load values.
Loop-bound snapshots, sequential-loop headers, and host statements remain
unchanged. Source-order bound evaluation and empty-loop
suppression are preserved. No array bounds checks are introduced.

Use `--indexing source` and `--indexing auto` with the same optimization level
and schedule to measure addressing independently. Both choices override
the optimization-level default. Plans constructed without addressing metadata
use source indexing. Verbose reports count promoted and retained subscript
occurrences and explain decisions; accesses in unchanged loop headers are excluded.

## Development and validation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group dev

python -m pytest compiler/tests -n auto
python -m ruff check compiler
```

`pythonpath` in `pyproject.toml` puts the repository on the import path, so the
suite runs from any directory of the repository without `PYTHONPATH`. It needs
no submodule.
The complete suite
builds and runs CUDA programs; with
`-n auto` (pytest-xdist) it takes several minutes on a workstation, and the
parser/analysis subset below a few minutes. The container suite runs the same
way:

```bash
python -m pytest containers/tests
```

Tests cover lowering, source ordering, inline aliases, scalar lifetimes, ISL
relations against brute-force ordered accesses, rejection without publication,
and deterministic generation. Fusion tests cover scalar motion, shifted conflicts,
unequal domains, conservative accesses, branch boundaries, and signed-stride small
domains compared with source execution. Scheduling tests execute serial/OpenMP
and simulated CUDA coordinate maps for signed strides
and arbitrary rank; CUDA launches are also compiled with nvcc when available.
Native tests exercise both optimization
levels and compile and compare original Fortran
and generated CUDA using deterministic nonuniform inputs and
absolute tolerance `1e-10` for real values and exact comparison for integers.
Coverage includes fill/scale, non-cubic/singleton/empty domains, sentinel halos,
CDU/CDV/CDW, signed/runtime strides, rank-5 integer arrays, rank-15 bridge
compilation, imperfect nests, fresh host/device values, indirect gathers,
squared indices, and default-real arithmetic. Rejection tests cover recurrences,
scalar live-outs and conflicts between iterations, apart from invalid source.
Runtime tests also check CPU ownership, selective host/device coherence,
stale tokens and shape/size errors.
Native compiler absence skips the corresponding capability;
CUDA compilation requires `nvcc`, and execution also requires a usable device. Once
those capabilities are available, build or runtime failures fail the tests. All builds and outputs use temporary directories.

```bash
# Parser/analysis checks without native builds:
python -m pytest compiler/tests -m "not native and not cuda"

# The resident build of the small test application, without a GPU:
python -m pytest compiler/tests/test_resident_application.py
```
