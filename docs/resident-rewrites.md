# Which Nests can run on the GPU?

[Resident preparation](../compiler/README.md#resident-build-of-an-application) rewrites source
before the numerical compiler checks each Entry. A successful rewrite alone does not guarantee a GPU launch.
Check `selection` in `resident/prepared.json` and the runtime guards at the call.

| Symptom | Where to look |
| --- | --- |
| Host loop launches short GPU work repeatedly | [Loop selection](#loop-selection) |
| Indirect write or halo copy falls back at runtime | [Index checks](#index-checks) |
| Reduction stays on the host or changes low bits | [Reductions](#reductions) |
| Array assignment or scratch buffer changes shape | [Array operations](#array-operations) |
| Fields cross the device boundary repeatedly | [Array bindings](#array-bindings) and [Host access](residency.md#host-access) |
| A Routine call or configuration branch separates Entries | [Helpers](#helpers) and [Specialization](#specialization) |

## Loop selection

FTC tries the outer Nest first. For example, a sweep may read the same point of the previous plane.
When each point depends only on itself, a Sequential loop over planes can run inside each parallel point.
One launch then covers the sweep.

If that fails, FTC tries inner Nests. It also retries Nests separately when a grouped Entry fails.

- `selection.descended` identifies a loop kept on the host with an Entry inside.
  Each iteration can cost a launch. Array assignments inside can become Nests.
  Mark scalar reductions here explicitly, since an unmarked sum may be private to an iteration.
- If nothing compiles, inspect `inside` in the rejection. A wholly host loop normally acquires
  its arrays once. Calls to Selected or Followed routines can need their own accesses.
- A later read of a `DO` variable can require replaying the loop controls without their bodies
  to restore its final value. Other escaping private scalars prevent offload.

### Branches and scalar guards

An invariant scalar test can separate host-only work such as `STOP`, output, recursion or an unavailable call.
For `if (viscosity <= 0) call error_stop(...)`, the call block can choose the original Nest on error
and an Entry without the error branch otherwise. A grid-dependent decision cannot use this shortcut.
FTC tries up to eight scalar-controlled branches individually. A branch that can reach another Entry
keeps its surrounding loop on the host.

A guarded read of an ordinary INTEGER or REAL scalar with storage can pass by value.
An allocatable scalar may have no storage. A branch-only use that cannot safely pass it keeps the Nest native.
See also [protected scalar arguments](residency.md#caller-owned-domains).

`conditions` in an Entry report lists scalar tests for conditional independence, such as a halo copy
whose sides coincide for a one-cell grid. Invariant expressions such as `mod(step, 2) + 1` can serve
as parameters. A condition allowing only a single iteration is insufficient.
On a failed check the caller runs the original statements with Host access.

## Index checks

For `a(idx(i)) = a(idx(i)) + v(i)`, different iterations must address different elements.
The host checks all destination Subscript tuples for that array across the Entry.
A duplicate write or a read of another iteration's destination selects the original host loops.
A read of the same iteration's destination is allowed. A Nest that only reads the array can run separately.

- **Guards.** Only reached tuples count. If a branch skips index 0 the check must skip it too.
  Nested conditions keep their original order. A check that cannot safely evaluate a guard declines the Nest.
- **Inputs.** Use integer scalars, constants, Index arrays, Element fields and array bounds.
  Conditions can also use LOGICAL or REAL (4 or 8 byte) scalars, INTEGER components of scalar objects
  and other array bounds. A scalar set once at the top, e.g. `xi = points(i)%xi`, can stand for its inputs.
- **Limits.** Unsupported computed indices, names introduced by `BLOCK` or `ASSOCIATE`, writes to check inputs
  and unchecked changes through calls prevent reuse or offload. A check in an enclosing loop cannot depend
  on changing scalars. Reads must match the write iteration space. Supported pure Helper reads are translated
  into the caller's terms, including lower bounds and guards.
- **Cache.** Reuse lasts until an input's Write version or a captured scalar or element changes.
  Host, Entry and runtime device writes count. Unrelated writes leave the result valid.
  Writes through aliases outside tracked code can evade detection. Read checks restrict dummy, `TARGET` and
  `POINTER` inputs for this reason. Write-only checks can miss such changes.

An OpenMP `PARALLEL DO` can supply independence for unresolved subscripts, including reads.
It cannot override a proven conflict. `ORDERED`, `REDUCTION`, `ATOMIC` and `CRITICAL` can require ordering.
Called Routines and their callees must have source bodies free of OpenMP for this promise to apply.

## Reductions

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

This Nest updates scalars only. Look under `reductions` for `compiled` or a refusal `reason`.
FTC supports additions, subtractions, `MIN`, `MAX`, logical `.AND.` and `.OR.`, and constant logical assignments,
including conditional updates and function results. Accumulators must have no other use inside the Nest.

**Updates beside a reduction.** With a reduction clause or `!$fort reduction`, FTC splits a Nest that also
assigns other values into two Nests. A `split` record names the accumulated scalars.
A Nest that only accumulates, with private temporaries such as `p = abs(x(i))`, needs no split.

```fortran
!$omp parallel do reduction(max:s)
do i = 1, size(x)
  s = max(s, abs(x(i)))
  if (x(i) > 0) x(i) = x(i) + 1
end do
```

Here the accumulation runs first, since it reads `x(i)` before the update. If the update came first, so would
its Nest. The original Nest stays whole if, for example:

- **The accumulation reads another iteration's element**, such as `x(i+1)` beside a write to `x(i)`.
- **The accumulation reads both values** of an element, before and after its write.
- **An iteration may read a scalar left by an earlier one**, such as `p` after `if (x(i) > 0) p = x(i)`.

**Order matters for REAL sums.** Permit reordering with an OpenMP reduction clause,
`!$fort reduction(+: s)` or the description's `reorder_sums`. Fixed device order can still differ
from a serial host sum in the low bits. Integer sums, extrema and logical accumulations generally
need no such permission.

The ordinary long reduction divides work among up to 65,536 partial sums and folds them to 256 values.
The host can finish without downloading the original arrays. Temporaries such as `p` must be local and
unused afterward or explicitly private. Other array writes, subroutine calls, too many iterations for
a default INTEGER or a rejected generated Nest can keep the original loop on the host.

| Report field | Example and behavior |
| --- | --- |
| `element_accumulators` | `flux(west) = flux(west) + u(0,j,k)` uses one scalar when every iteration picks the same element. |
| `element_sums` | `profile(k) = profile(k) + flux` in loops over `k,j,i` can use partial sums per outer iteration and fold them in fixed order. |
| `iteration_sums` | Per-level initialization, accumulation in at least two loops, then use. REAL sums require `reorder_sums`. |
| `scattered_sums` | Several points can add to `profile(points(l)%zk)` via bounded copies and a fixed-order fold. Requires reordering permission. |
| `listed` in `reductions` | Host loops select Lists such as `faces(i,j)%points`. Independent bounds allow one combined transfer in source order. |
| `kept` in `reductions` | A one-element array holds the final fold and updates such as `mean = mean / count` for later Nests. |

Scattered sums keep the original path for empty loops and unallocated or oversized arrays.
Dependent List bounds may require one transfer per List.

`element_sums` requires at least two nested rectangular loops.
The Nest may contain only assignments, `IF` statements and counted `DO` loops.

- **Update.** Assign `a(s) + x`, `x + a(s)` or `a(s) - x` to `a(s)`.
- **Subscript.** Keep `s` independent of the innermost iterator and other assigned values.
- **Reordering.** Use an explicit clause or an eligible outermost Nest in a Routine named by `reorder_sums`.

Saved partial arrays grow when required. For reductions over Lists, fallback can force a full publication.

A kept scalar needs a plain, uninitialized local declaration without attributes. Dummy arguments,
function results, iterators and names used by directives or internal Routines do not qualify.
A single-branch `IF` decided only by that scalar can move into its Nests if the bounds are plain scalars,
the Nests make no calls or changes to it and no loop variable is needed afterward.
Other host uses acquire the value at the statement.

## Array operations

| Report field | What can change |
| --- | --- |
| `array_statements` | A whole-array or section assignment becomes a Nest when it preserves assignment semantics. See `lowered` or `reason`. |
| `section_operations` | Runtime sections and reductions become loops in array order. See `loops` or `reason`. |
| `private_arrays` | Runtime-sized OpenMP scratch arrays expand per iteration or are forwarded from earlier assignments. |
| `automatic` | Eligible REAL automatic arrays become saved allocatables, released and reallocated when bounds change. |
| `constant_arrays` | Replace element reads of a local allocatable INTEGER or LOGICAL array filled with one constant. Whole-array uses or other writes prevent removal. |
| `strips` | Cache-blocked loops can merge into one traversal. A dynamic strip step must be positive. |

### Sections and overlap

Outside loops, `total = total + field(1:nx,1:ny,1:nz) * weight` can become a Nest.
FTC needs known declarations, no pointer aliases, elemental expressions and a stable allocation shape.
Ordinary local working arrays can stay as written. A self-reference must use the same elements or
provably disjoint sections. For `a(-1:0,:,:) = a(n-1:n,:,:)`, the original assignment runs when
a runtime bounds test cannot exclude overlap.

Inside loops, a section adds a dimension. Small fixed extents can snapshot the right side.
`sum(w(i-1:i+1))` has three terms. `sum(a(:,k))` can need an explicit accumulator loop.

Supported operations include `SUM`, `MAXVAL` and `MINVAL` with optional `MASK`, `DOT_PRODUCT`, `COUNT`,
`ANY`, `ALL` and `SPREAD` along a constant dimension.
**FTC rewrites REAL `MAXVAL` and `MINVAL` only outside Nests.** Calls in the loop can prevent this rewrite.
Assignments in `WHERE` constructs and in both forms of `FORALL` stay as written, since Fortran allows
no loop there. `array_statements` gives the `reason` for each assignment that it would consider if it stood
outside the construct, unless `section_operations` already gives one.
Outside those constructs, a one-line `where (b > 0) a = b` can still become a Nest,
also as the action of a one-line `IF`.

### Scratch storage

- Constant-size [Private arrays](../compiler/README.md#private-arrays-and-fixed-vectors) use Scalarization.
  A read-only local initialized before the Nest can pass up to 16 elements individually.
- A private runtime-sized line gains a dimension per directly nested loop. For `tmp = u(i,:,k)`,
  FTC can choose `tmp(i,:,k)` to preserve traversal order. Private LOGICAL elements use integer zeros and ones.
  Use outside the loops, changing bounds, nonunit steps or whole LOGICAL array uses can prevent expansion.
- Independent copy and compute passes may split if no scalar carries a value and array uses agree by iteration.
  Invariant scalar or `PRESENT` guards can move outside. OpenMP `private` information survives as `!$fort private`.
  With `collapse`, per-iteration initialization belongs inside the innermost collapsed loop.
- Allocation evaluates bounds again. For a nonintrinsic function, [change summaries](change-analyses.md)
  must rule out changes, pointer stores, I/O, stops, clock reads and changes to external state through calls.
  Internal functions can read caller locals. Arguments, module variables and `COMMON` storage must remain stable.
- Scratch forwarding needs a previous perfect assignment Nest in the block covering every read.
  Strip joining respects OpenMP `collapse` and requires strip indices used only in bounds.
- Automatic array conversion takes bounds after the name or from a `DIMENSION` attribute. It excludes arrays that
  a directive makes private and Routines that call or name themselves or have `ENTRY`, `RECURSIVE`, `PURE` or `ELEMENTAL`.
  Constant bounds that FTC can evaluate leave the array private if it has a `DIMENSION` attribute or is
  `DOUBLE PRECISION`. Other arrays must also name nothing but constants with literal values: given
  `faces = layers + 1`, `real :: f(faces)` is converted.
  An array also stays when a remaining declaration needs it, as in `integer :: list(size(f))`, or when Fortran may
  need its size as a constant, as in `case (size(f))`.
  For explicit allocation pairs see [Lent storage](residency.md#temporary-storage).

## Array bindings

A Nest can bind assumed- or explicit-shape arrays, allocatable dummies and module arrays.
Bounds can vary by call. Assumed-size arrays lack a usable extent and pointers can alias.
Guard optional arrays with `present`, alone or in a conjunction. Default LOGICAL elements
use integer words via `bind_logical32`. Sections of LOGICAL arrays stay native.

The domain uses the first element and extents. Strided or empty actuals can force host fallback.
An unused unallocated read-only array or a guarded empty array can use a placeholder when no extent
is needed. Changing shape or alternating between whole and partial bindings can force a round trip.
The first occurrence at a site writes a diagnostic to standard error.

- **Whole fields.** Pass `scalar(:,:,:,sc)` from an allocatable, contiguous or explicit-shape array.
  Consistent element uses with the same unchanged final subscript can bind the same lower-rank part.
  The caller checks allocation and bounds. A loop over parts can cost one launch per part.
  Using multiple parts or needing the last extent can require binding the entire array.
- **One value.** A reference such as `rho(stage)` can pass as a scalar if it is always reached,
  the index is invariant and the array has no other use. Allocatable, pointer and optional arrays are excluded.
- **Array components.** `current%energy(k)` can bind a fixed or allocatable numeric array of a scalar object,
  including through a polymorphic dummy whose declared type has the component.
  This path excludes pointers.
- **[Owned arrays](../GLOSSARY.md#fortran-source).** `phi(l)%arr(i,j)` can bind the allocatable numeric array of
  element `l`, also through `associate (a => phi(l)%arr)`.
  - `phi` must be a module variable of a `TYPE`, not a `CLASS`, without `TARGET`, `POINTER`, `VOLATILE` or
    `ASYNCHRONOUS`. A caller could free the elements of a Dummy argument, and host code could read those of a
    `TARGET` through a pointer that FTC does not follow.
  - The sources must not hand on the allocation of any component named `arr`, or of `phi`: not as `FROM` of
    `MOVE_ALLOC`, nor to an `ALLOCATABLE` Dummy argument without `INTENT(IN)`.
  - Each index of `phi` must be an integer literal or a plain scalar without `TARGET` that the Nest leaves unchanged.
    If a host loop changes `l`, its inner Nests can launch once per element.
  - A Nest that uses this component of two elements, such as `phi(l)%arr` and `phi(m)%arr`, stays on the host.
    FTC does not compare the indices, and both can be one array.
  - The Nest stays on the host if Fortran could free another of its arrays unnoticed. Module and saved arrays are
    fine unless the sources hand on their allocation as described above, or free them with the object that holds them
    by passing one of its type to an `INTENT(OUT)` Dummy argument. Pointers are not. An
    [automatic array that FTC converts](#scratch-storage) is saved. Any other local array needs a `DEALLOCATE` that
    always follows its `ALLOCATE` in the same statement sequence, in a Selected or Followed routine without `RETURN`
    or labels. For a Dummy argument, this applies to the arrays of all its callers. An expression such as `a + 1` or
    a call that FTC cannot follow, such as one through a procedure pointer, keeps the Nest on the host.
  - No variable, Helper or kind of your own that the Nest uses may have a name that the generated call needs, such as
    `resident`, `c_int` or `fort_resident`. Kinds that come from `ISO_C_BINDING` are fine. Nor may the Routine see a
    variable named like an intrinsic function that the call uses, such as `size` or `ubound`.
  - A Nest that writes a `TARGET` array must not use any other `TARGET` variable, unless it binds it as an array too.
  - If later code reads a `DO` variable, the bounds that decide its final value may use only integer literals,
    plain scalar variables, their arithmetic, `MIN`, `MAX`, and `LBOUND`, `UBOUND` or `SIZE` of a whole array that
    the Nest does not write. The value of a component or an array element could be newer on the device.
  - The original loops run where `phi` is not allocated or has no element `l`, and where the Nest writes an
    unallocated `phi(l)%arr`.
  - `call restrict(phi(l)%arr, phi(l+1)%arr)` and `call restrict(phi(l), phi(l+1))` keep the epoch open, also in a
    loop over `l`, but can bring all values back to the host first. A call that may change a level ends the epoch if
    an Entry behind it binds an Element field of `phi`.
  - Host code that reads a level again after an Entry in the same loop or condition changed one can end the epoch, as
    [Host access](residency.md#host-access) describes. For this, all elements of `phi` count as one.

### Element fields and Lists

For `points(i)%field`, the domain gathers a contiguous copy of each used field via `bind_field`.
Scalar REAL and default INTEGER fields can be written. Default LOGICAL fields are read-only.
Use `!$fort observe(points(:)%field)` for that rank-one array.
For a multidimensional array such as `points(i,j)%field`, use `!$fort publish` to update all objects.
Extended types can use inherited fields. Parameterized types stay native.

For `faces(i,j)%points(k)%flux`, keep the Table indices fixed during the Nest to bind one rank-one
pointer or allocatable List. Disassociated, empty or strided Lists can prevent binding.
A Nest that writes a field through one name and uses it via a possible alias stays native.

Across Table elements, `gathered_lists` reports whether read-only REAL or default INTEGER fields of rank-one
allocatable Lists can be gathered, including through pure Helpers from other modules.
A host write or new stay can invalidate the copies. Device writes rule out gathering.
Otherwise the host may visit each List and launch separately.

## Helpers

See [direct Helper support](../compiler/README.md#helpers) for numerical inlining.
For resident export the call block can import public module variables under local names.
An inaccessible private variable can keep a Nest native.

Look in `helpers` and `associations` for rewrites or refusals.

| Source pattern | Eligible rewrite |
| --- | --- |
| `p => points(i)` at loop entry | Use the element directly when only its fields are used. |
| `SELECT CASE` on a variable or current field | `IF` construct |
| `ASSOCIATE` with simple names, elements or components | Substitute the Stand-in if the body neither rebinds nor reallocates it. |
| Omitted optional arguments | Make a Pruned copy, fold `PRESENT` and remove decided branches. |
| Early `RETURN` | Guard later statements with a branch or flag. |
| Uncontrolled `DO` with an iteration cap | Peel the first iteration, then use a guarded counted loop. |

A selected Pruned copy is selected with its original. Mixed presence in one statement can prevent rewriting.
A Routine with a converted automatic array of its own gets no Pruned copy.
An argument that a call gives can still be absent when the program runs: an optional dummy argument of the caller,
an unallocated variable, a disassociated pointer or the result of a function, unless it is intrinsic or the caller
declares it as in `real :: f`. The copy keeps it `OPTIONAL` and its `PRESENT` undecided unless an `IF` around the call
asks for `PRESENT` of the caller's argument.
A guard such as `if (.not. present(w)) return` before the call does not count.
Cross-source Versions need `PUBLIC` visibility and `USE` association. A Selected routine cannot get a new
Pruned copy for a caller in another source when description edits depend on the original location.

### Inlining before export

```python
from compiler.resident.project import Selection

selection = Selection(("boundaries::apply",), inline=("boundaries::corners",))
```

Check `inlined` for calls replaced before Specialization. Ineligible calls remain intact.

| Requirement | Eligible cases |
| --- | --- |
| Callee | Same module or internal to the caller. Only dummy and plain scalar local declarations, no `RETURN`. |
| Scalar dummies | Unchanged `INTENT(IN)` inputs |
| Array dummies | Whole arrays with identical bounds, or whole arrays and lines such as `u(:,j,k)` rebased for assumed shape |

Constant inputs can decide branches. Single-assignment locals can be substituted.

## Specialization

```python
from compiler.resident.project import Assumption, Selection

selection = Selection(
    routines=(),
    assumptions=(Assumption(("boundaries::apply",), ("west == PERIODIC",)),),
)
```

Use exact Routine names and conditions that decide branches, such as integer comparisons,
`viscosity > 0` or `.not. buoyant`. FTC tests the configuration on every call.
When it holds, the specialized body can group newly adjacent Nests. Otherwise the original body runs.

**The tested values must remain stable throughout the call.** Check diagnostics for the call chain
leading to a possible modification. Analysis follows variable identity across imports, renames, host
association and calls. Both OpenMP and non-OpenMP interpretations must agree about the rewrite.
For instance, `!$ use` might change a constant and `linear(k)` or `reduction(+:s)` can modify a tested value.

Specialization can be refused for any of the following reasons.

- Unknown effects, unsafe retained arguments, `task` or `taskloop` constructs, or unsupported directives.
- A tested name reused as an index or associate name, a nonintrinsic condition call, or no branch decided.
- Missing declarations or `VOLATILE`, `ASYNCHRONOUS`, `BIND(C)`, coarray, `THREADPRIVATE`, `COMMON` or `EQUIVALENCE` storage.

### Caller responsibilities

- Supply linked Routine bodies, respect Fortran aliasing and prevent concurrent changes to tested values.
- Allow for Outside code to access handed arguments and named `COMMON` or `BIND(C)` storage.
- **List every possible import from missing modules in `outside_code`.** Omitted names are assumed absent.
  A hidden binding can make Specialization unsound. An unlisted MPI Routine without a body can
  yield an unknown summary and block Specialization.
