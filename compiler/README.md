# Fortran-to-CUDA compiler

Choose how to integrate FTC. Run commands from the [repository root](../README.md#setup).

| Command | Goal | Result |
| --- | --- | --- |
| [`python -m compiler.resident`](#resident-build-of-an-application) | Adapt an application | Rewritten sources, a native control and a resident executable |
| [`python -m compiler`](#command-line) | Compile one module subroutine | CUDA Entry and Fortran interface for a caller that owns the residency domain |
| [`--emit-scoped-runtime`](#shared-residency-runtime) | Export only the runtime | Common runtime sources and a versioned manifest |

For a rejected loop, check [resident rewrites](../docs/resident-rewrites.md),
[direct Entry restrictions](#supported-fortran-subset) and the [caller contract](#legality-and-caller-contract).
For unexpected transfers, start with the [Host access audit](../docs/residency.md#host-access).

## Resident build of an application

Start with the [CDU example](../README.md#adapting-an-application) or adapt a
[benchmark](../benchmarks/README.md). In your [TOML description](resident/application.py),
list sources, select Routines and define builds. Supply each pinned checkout or archive with `--input NAME=PATH`.

```bash
python -m compiler.resident app/app.toml --input NAME=PATH --output out/app \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
```

Use a fresh output directory **outside the directory containing the TOML file**.
FTC also keeps up to 1 GB of [parse trees](#saved-trees) in `~/.cache/ftc`, which speed up later preparations.

| Option | Use |
| --- | --- |
| `--prepare-only` | Inspect sources without building. Only `--fortran` is needed from the toolchain. |
| `--compare out/app` | Compare with `out/app/prepared.json`. Fail if any Routine yields less. |
| `--build-prepared` | Build existing sources in the same `--output` directory. Omit `--prepare-only` and `--compare`. |
| `--variant NAME` | Select a configuration |
| `--jobs N` | Limit parallel work |
| `--fast-fp` | Relax numerical options |

FTC extracts Nests from Selected routines and groups adjacent ones into Entries.
Preparation removes OpenMP directives in Selected routines so one caller dispatches Entries
during an active epoch. Inactive epochs and rejected Nests use the original loop bodies,
which can now run serially. Empty iteration spaces need no launch.
Statements that only OpenMP compiles, such as `!$ y(1) = p`, become ordinary ones. Compile prepared sources with OpenMP.
[Directives](../docs/residency.md#directives) control when arrays stay on the GPU.
A [Threaded routine](../docs/residency.md#threads), which OpenMP threads elsewhere may call, stays on the host.

### Select routines

Select the Routines in a module by name or pattern.

```toml
[selection]
routines = ["Tiny::*"]
```

| Pattern | Matches |
| --- | --- |
| `stepper::diffuse` or `stepper::*` | One module Routine or all Routines in the module |
| `flow::outer::inner` | Internal Routine in a module |
| `$external::advance` | Routine outside a module |
| `$program::box` or `$program::box::inner` | Main program or its internal Routine, by exact name |
| `diffuse` or `outer::inner` | Match across modules, including matching names in the main program |

In the TOML description, use these keys to control coverage.

| Key | Effect |
| --- | --- |
| `routines` | Select the listed Routines and patterns |
| `reach` | Follow calls |
| `inline` | [Substitute eligible calls](../docs/resident-rewrites.md#inlining-before-export) |
| `[[assume]]` | [Specialize for a configuration](../docs/resident-rewrites.md#specialization) |
| `minimum_nests` | Fail preparation below the required Nest count |

### Refused forms

FTC refuses Fortran that is not on [its list](frontend/accepted_forms.py) before it rewrites anything.
See [why](../docs/adr/0001-supported-fortran.md).

| Form | Result |
| --- | --- |
| `FINAL` binding, submodule, separate module procedure, `INCLUDE` line, main program without a `PROGRAM` statement or module in the file of the main program | Preparation stops and names the line. |
| `COMMON`, `EQUIVALENCE`, `VOLATILE` or a coarray outside every Routine | The same |
| Code that FTC can't parse, such as `do concurrent (i = 1:n) shared(a)` or an OpenMP directive with a character constant that continues on the next line | The same |
| A fixed-form line that starts with `C$OMP`, `C$`, `*$OMP` or `*$` | The same |
| `ENTRY`, a branch to a label, `COMMON`, `VOLATILE`, a coarray, assumed rank, a statement function or `DATA` after an executable statement in a Routine | FTC doesn't select or follow the Routine and [ends the epoch](../docs/residency.md#host-access) before a call to it. |
| `num_threads`, `if` or `ordered` on an OpenMP `parallel`, `do` or `do simd` directive in a Routine | The same. The Routine keeps its directives. |

`refused` in `prepared.json` lists each refused Routine. Preparation stops if the description names one
or if a stay may be open in it.

- **Branches** — Alternate `RETURN` and `ERR=`, `END=` or `EOR=` count. A labelled `DO` or `FORMAT` without a branch is accepted.
- **Statement functions** — `f(i) = 2*i` as the first statement could also set an array element. If no
  declaration or `USE` list shows which it is, preparation stops. Declare `f` or add `IMPLICIT NONE`.
- **`DATA`** — It is accepted among the declarations of a Routine or `BLOCK`.
- **OpenMP clauses** — They count whatever their argument, also on a combined directive such as `parallel sections`.
  On any other directive, such as `!$omp task if(n > 1)`, they are accepted.
- **`EQUIVALENCE`** — It is accepted in a Routine, but a Nest that uses such storage stays on the host.
- **`BLOCK DATA`** — It is accepted with its `COMMON`, as no accepted Routine can read that.
- **`INCLUDE`** — Use `#include` instead, which FTC expands.

List the refused forms of a folder of sources without preparing them.

```bash
python -m compiler.resident.refusals path/to/src --fortran gfortran
```

### Migrate an existing description

FTC rejects the old keys. Keep the values and change the keys in each table.

| Table | Old key | New key |
| --- | --- | --- |
| `[selection]`, `[[assume]]` | `procedures` | `routines` |
| `[[edit]]`, `[[rewrite]]` | `procedure` | `routine` |
| `[[edit]]`, `[[rewrite]]` | `procedure_end` | `routine_end` |

Prepare the application again in a fresh directory, including any baseline used for comparison.
Read `entry_nests.routine` in `packages.json` and `routine` in host access and rewrite records.
Python callers import `Routine` and `list_routines` from `compiler.source_analysis.routines`.
Fortran `PROCEDURE` statements stay unchanged.

### Inspect a preparation

Open `out/app/resident/prepared.json` before changing the source.

| Question | Report field |
| --- | --- |
| What compiled? | `selection.entries`, `selection.nests`, `selection.rejected` |
| Did the host keep an outer loop? | `selection.descended` and nested rejection reasons under `inside` |
| Which statements changed? | [Rewrite records](../docs/resident-rewrites.md), including `reductions`, `array_statements` and `helpers` |
| Where can values move? | `audit`, `followed`, `copies` and `temporaries` |
| Which files should I inspect? | `sources` maps original files to build inputs. `entries` lists generated Entry directories. |
| Where did the time go? | `seconds` for each [step](#steps-of-a-preparation) |
| Which description and variant is this? | `description` and `variant` in `out/app/prepared.json` |

Every location in the report names your files:

- `source` with `line`, or with `first_line` and `last_line`: your file, or the included file the line comes from.
- A reason that begins with `file:line`, and its inlined-through chain: the statement and each call in your files.
- Code that FTC wrote for a statement: the line of that statement.

The build inputs in `sources/` have other line numbers.

### Python API

Prepare the [box application](tests/apps/box/) without CUDA. Choose a fresh `out` path.
This example changes the output file name in the prepared copy of `main.f90`.

```python
from pathlib import Path
from compiler.resident.project import ResidentProject, Selection, prepare

src = Path("compiler/tests/apps/box")
out = Path("out/box")
units = "params fields boundaries sources stepper diagnostics main".split()
main = (src / "main.f90").resolve()


def rename_output(texts):
    return {main: texts[main].replace("'field.bin'", "'box.bin'")}


project = ResidentProject(
    sources=tuple(src / f"{unit}.f90" for unit in units),
    selection=Selection(
        ("stepper::diffuse", "stepper::store", "boundaries::*"), minimum_nests=2
    ),
    defines=("DOUBLE",),
    edit=rename_output,
)
prepared = prepare(project, out / "prepared", fortran="gfortran")
print(prepared["selection"])
```

FTC applies `ResidentProject.rewrites` to preprocessed sources, then calls `edit(texts)` twice.

1. **Before export**, FTC calls `edit` on the configured texts to validate the edits
   and find Routines that open a stay.
2. **After inserting Entry calls**, FTC calls `edit` on the updated texts and applies the returned changes
   before expanding directives.

Each call receives all source texts keyed by their original, resolved paths.
Return only changed texts using those same keys. FTC rejects unknown paths and leaves input files intact.

In TOML, use [source edits](../docs/residency.md#source-edits) to change existing sources.
List additional GPU build inputs in `extra_sources` under `[build.gpu]`.

To prepare and build both executables from a TOML description, use the [CDU example](../benchmarks/cdu/cdu.toml).
Match the compiler names and architecture to your toolchain.

```python
from pathlib import Path
from compiler.resident import application
from compiler.resident.build import Toolchain

app = application.load(Path("benchmarks/cdu/cdu.toml"))
out = Path("out/cdu")
tools = Toolchain.resolve(
    fortran="gfortran", cxx="g++-14", nvcc="nvcc", architecture="86"
)
prepared = application.prepare(
    app, {}, out, variant="default", fortran=str(tools.fortran)
)
built = application.build(app, prepared, {}, out, toolchain=tools, jobs=2)
print(built["binaries"])
```

## Command line

Save this module as `input.f90` and name the Entry with `--kernel`.

```fortran
module example
  implicit none
  integer, parameter :: knd = kind(1.0d0)
contains
  subroutine scale(a, factor, n)
    real(knd), contiguous, intent(inout) :: a(:)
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

```bash
python -m compiler --input input.f90 --kernel example::scale --json --output-dir out/scale
```

Successful generation writes `shared_entry.cu`, `shared_interface.f90`, a common header
and runtime sources. Compile the files listed in `build_sources` with their numerical options.
Link the runtime once. See [ABI and ownership](../docs/residency.md#caller-owned-domains)
for argument order, buffer lifetime and native fallback.

| Option | Effect |
| --- | --- |
| `--opt-level 0` | Disable fusion and scalar motion. Default to source indexing and scheduling. Distribution and Interchange can still expose parallel work. |
| `--opt-level 1` (default) | Enable checked fusion, scalar motion, automatic indexing and scheduling |
| `--schedule source` or `auto` | Override axis ordering |
| `--indexing source` or `auto` | Override subscript arithmetic |
| `--host-threads N` | Set total host thread budget, including GPU coordination |
| `--verbose` | Inspect transformations, dependence proofs, schedules and addressing choices |

### Entry report schema 3

Read `scoped.schema_version` in CLI JSON and each resident `compiler-report.json`.
In `packages.json`, each `entries[].entry` holds the same scoped report.

Schema 3 uses `runtime_provenance` schema 2. Match a Routine to its implementations and trace by ID.

| Where to look | What to match |
| --- | --- |
| Record of kind `routine` | Record ID in `id` and qualified name in `routine` |
| Record of kind `implementation` | Same ID in `routine_record_id` and same name in `routine` |
| Runtime trace | Same ID after `routine=` |

Schema 2 removed these keys from schema 1.

| Object | Removed keys |
| --- | --- |
| Scoped report | `fortran_procedure`, `cuda_source`, `fortran_source`, `numerical_environment`, `host_threads`, `definition_changes` |
| Each `region_execution[]` | `parallel_loops` |

Use `build_sources` in the compiler report for source paths and numerical options.
The outer `artifact_schema_version` stays at 2. Entry and runtime ABI versions remain independent.

## Shared residency runtime

```bash
python -m compiler --emit-scoped-runtime --json --output-dir out/scoped
```

| File | Use |
| --- | --- |
| `scoped-runtime.json` | Check ABI, source hashes, languages and build order |
| `fort_scoped_memory.f90` | Compile before its Fortran users |
| `scoped_runtime.cu` | Compile once per executable with `-Xcompiler=-fopenmp` |

Runtime ABI 2 requires rebuilding all clients. The `fort_scoped_memory` module declares context
and buffer management, Host access, observation, Write versions, budgets, workspace and external calls.
See [caller-owned domains](../docs/residency.md#caller-owned-domains) for migration and failure handling.

The [launch queue](../docs/residency.md#launch-queue) batches work across Entries and submits
kernels directly on the context stream. The runtime keeps the version 1 enqueue interfaces.

See [runtime and memory](../docs/residency.md) for directives and resource limits,
or [caller-owned domains](../docs/residency.md#caller-owned-domains) for external device code.

### Numerical contract

Record the actual build command. For `separate-arithmetic-v1`, apply the options in
[`numerical_contract`](emission/numerical_contract.py) from `build_sources` and runtime descriptors.

| Target | Required options |
| --- | --- |
| CUDA | `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` |
| Host C++ | `-ffp-contract=off` (via `-Xcompiler` with NVCC) |

These options leave native Fortran flags unchanged. They do not guarantee bitwise agreement
or change application tolerances. For dynamic floating division, an exact reciprocal multiply
requires a finite numerator and a normal power-of-two divisor with a normal, exactly representable reciprocal.
Other cases use ordinary division.

## Supported Fortran subset

These limits apply to direct numerical Entries. Resident preparation can first
[rewrite array operations, reductions, Helpers and derived types](../docs/resident-rewrites.md).

### Arguments and loops

| Construct | Support and limits |
| --- | --- |
| Numeric types | Default signed 32-bit INTEGER, REAL kinds 4 and 8. INTEGER and LOGICAL can name their default kind. |
| Arrays | Assumed shape, including `CONTIGUOUS` and `TARGET`. Omitted intent means `INOUT`. No pointers, direct LOGICAL arrays or explicit lower bounds on Entry dummies. |
| Scalars | Read-only Entry arguments. Omitted intent means input. Helpers can update private scalars via explicit `INTENT(OUT/INOUT)`. |
| Counted `DO` | Positive or negative invariant strides. Constant zero is rejected, runtime zero diagnosed at loop entry. Empty domains launch nothing. |
| Control flow | `CONTINUE`, block and single-line `IF`, `ELSEIF`, `ELSE`, numeric comparisons |
| LOGICAL | Scalar literals and operators. The bridge converts arguments to `logical(c_bool)`. |
| Temporaries | Define before each reached read. Private values stay within a Parallel region. |
| Sequential loops | Can carry values initialized within a Mapped iteration |

Host scalar and element assignments can surround Nests. Perfect and imperfect Nests can contain
Sequential loops with outer-dependent bounds. Array rank and loop depth follow the native compiler's limits.

### Arithmetic and constants

- Grouped `+`, `-`, `*`, `/` and unary signs preserve expression order.
  Default REAL literals use binary32, `D` exponents binary64. Kinded INTEGER literals beside REAL operands
  convert to the REAL type. Constant INTEGER exponents 0–16 use ordered products. REAL powers of REAL use `pow`.
- Integer tokens must fit before the sign is applied. Use `(-2147483647-1)` for the minimum INTEGER.
  Constant expressions check every intermediate result, including division by zero and `ABS(INT_MIN)`.
- Scalar and rank-one numeric named constants retain typed initializers, dependencies and bounds.
  A visible immutable scalar whose initializer cannot be outlined can pass its original Fortran value by reference
  as a read-only argument. Array initializers require complete compile-time dependencies.
  Changing the source or initializer invalidates the generated artifact.
- A required fixed-shape `INTENT(IN)` module argument can receive an original rank-one numeric constant unchanged.
  It needs no device registration, temporary or `TARGET`. Only managed entities in mixed declarations get `TARGET`.
  Serial perfect Nests may capture an invariant element after the original nonempty, guard and index checks.
  Uncertain activation, indices or association and joined worksharing keep this path native.

### Helpers

A Helper needs an available body. Calls can use positional or keyword arguments.
**Recursion is unsupported.** Inlining is limited to depth 8 and 128 calls.

A pure module or internal Routine can capture names from its enclosing scope.
For direct compilation, declare a Helper function `PURE` or `ELEMENTAL`.

**Resident preparation** can also infer purity. It checks these conditions for a Helper
without a purity declaration.

- Each Dummy argument has an `INTENT` or the `VALUE` attribute.
- Only locals and output arguments change.
- The Routine retains no state, performs no I/O and executes no `STOP`.
- It calls only pure Routines.

#### Helper calls

- Each call gets fresh locals. Shared Actual arguments retain identity. Guarded expressions,
  including `ELSEIF` conditions, evaluate Helper work only where reached.
- Pure functions require input-only arguments. Use `INTENT(IN)` for arrays. Scalar inputs can be expressions.
- Passing an element to a writable scalar uses Copy-back. Private outputs need complete definitions on every path.
- A Private array dummy with `INTENT(IN)` can take a Fixed vector copied to its shape.
  Functions can return arrays of constant shape.
  Preserve Fortran element order when rebasing dummy bounds.
- Resident export can embed Helpers from other modules. Array lower bounds may be constants or read-only
  default INTEGER dummies, also in `DIMENSION`. Use the array by element or pass it whole.
  For bounds or size inquiries, every call must supply the array of that name.
- For a derived-type module array element, a Version may take its default INTEGER index.
  A pure Helper that can see the type but cannot access the array may take the public numeric fields it reads.

### Private arrays and Fixed vectors

| Limit | Value |
| --- | ---: |
| Elements per Private array or Fixed vector | 256 |
| Shared iteration budget for Scalarization | 256 |
| Expanded vector elements per numerical closure | 4,096 |

Private numerical arrays need constant explicit bounds, including negative bounds.
Indexing loops can have a fixed width relative to the current point, e.g. `do ii = i-3, i+3` with `w(ii-i)`.
Short private vectors also support runtime element selection and assignment by comparison.
Other unknown private subscripts can prevent Scalarization.

A section can have one varying axis, fixed extent and constant nonzero stride.
Its origin may depend on the Mapped loops. Omitted endpoints use declared bounds even with a negative stride.
Empty vectors retain Fortran semantics. Overlapping assignments snapshot the right-hand side.
Scalar broadcasts evaluate once.

Elementwise expressions, short `SUM` and `DOT_PRODUCT` and scaled `NORM2` preserve element order.
Sums and products start at typed zero. REAL vector work requires nearest rounding and disabled traps.
Code observing IEEE exception flags stays native.

### Conditions and scalar intrinsics

[Intrinsic signatures](ir/intrinsics.py) accept positional and standard keyword arguments.
Numeric helpers evaluate arguments once. Multi-argument functions generally require matching types and kinds.

| Group | Operations |
| --- | --- |
| Arithmetic | `ABS`, `MIN`, `MAX`, `MOD`, `MODULO`, `SIGN`, `DIM` |
| REAL math | `SQRT`, `EXP`, `LOG`, `LOG10`, `SIN`, `COS`, `TAN`, `ASIN`, `ACOS`, `ATAN`, `ATAN2`, `SINH`, `COSH`, `TANH`, `HYPOT` |
| Conversion | `REAL`, `INT`, `NINT`, `FLOOR`, `CEILING`, `DBLE` |
| Default INTEGER bits | `BTEST`, `IBSET`, `IBCLR`, `IAND`, `IOR`, `IEOR`, `NOT`, `ISHFT` |
| Model | `KIND`, `HUGE` (numeric), `EPSILON` and `TINY` (REAL). Inquiries use the declared type without reading the value. |
| Array | `SIZE`, `LBOUND`, `UBOUND` on whole arrays. Bounds require `DIM`. `SIZE` alone returns the element count. |
| Selection | `MERGE` with matching numeric or logical scalars and a logical mask |

- `REAL` defaults to binary32 with optional constant kind 4 or 8. `DBLE` returns binary64.
- `INT` truncates toward zero. `NINT` rounds ties away from zero.
  Integer conversions and array inquiries return kind 4.
- `MOD` follows the dividend's sign and `MODULO` the divisor's.
- Import `IEEE_IS_NAN` from `IEEE_ARITHMETIC` to test for NaN.

For array inquiries, runtime `DIM` must lie within the rank. Assumed-shape Entry dummies start at 1
with upper bounds equal to extents, including zero. Private arrays retain their own bounds and empty-array behavior.

`MIN` and `MAX` take at least two arguments. Mixed REAL kinds use the wider kind.
Multi-argument forms fold from the left. The ordered two-argument contract covers signed zero
and a separately checked finite leading literal. Unordered cases outside the contract stay native
in new Helper closures.

Scoped runtime calls restore the caller's rounding mode, exception flags and trap mask.
Small library differences can grow in ill-conditioned calculations. Check application field tolerances.

## Legality and caller contract

**Provide valid extents and storage for every index. Distinct array arguments must not overlap if either is written.**
The numerical compiler supplies no general bounds or alias checks. Repeated arguments in an inlined Helper
retain their shared identity.

Iterations may share reads. When accesses to the same location include a write,
FTC must prove they occur in the same Mapped iteration. For example, a flux between neighbors
along one axis can still run in parallel on the other two axes.

Use `--verbose` to investigate a rejection. A conflict names the source and inlined calls,
the accesses, their relation and a witness. Unknown indices, variable strides or branches
can make the proof conservative. The witness need not occur for every input.
Resident preparation can also use [Index checks and OpenMP promises](../docs/resident-rewrites.md#index-checks).

### Compare optimization choices

Change one option at a time. Keep the others fixed, including scheduling and indexing
when changing the optimization level.

| Compare | What can change |
| --- | --- |
| `--opt-level 0` vs `1` | [Fusion](transforms/) can combine loops with matching bounds and strides. A shifted dependency can keep them separate. |
| `--schedule source` vs `auto` | The [schedule](scheduling/planner.py) can favor unit strides. Empty outer loops still suppress inner bounds. |
| `--indexing source` vs `auto` | [Wide addressing](addressing/planner.py) can use signed 64-bit coordinates if every intermediate fits default INTEGER. |

Same-point operations and bound evaluation retain source order.
For `do i = 2, n`, wide addressing can apply to `i-1` while `i+1` keeps source arithmetic.

## Development and validation

| Command | Tests |
| --- | --- |
| `python -m pytest compiler/tests -m "not native and not cuda"` | Exclude native and CUDA tests |
| `python -m pytest compiler/tests/test_resident_application.py` | Resident application, including box preparation with GNU Fortran |
| `python -m pytest compiler/tests -n auto` | Full compiler suite, including native and CUDA comparisons |

Check [skips and prerequisites](../docs/verification.md#passed-or-skipped).

For compiler changes, start with the [driver](driver/pipeline.py), [analysis guide](../docs/change-analyses.md)
or [Entry generation](emission/driver.py).

### Steps of a preparation

`prepare` in [`resident/project.py`](resident/project.py) runs these steps in order.
`--jobs` helps only `configure`, `compile` and the preprocessing in `reach`.

| Step | Work | Start with |
| --- | --- | --- |
| `reach` | Follow calls from the Routines in `reach`, if the selection has any | `list_reached_routines` in [`scopes/resident_entries.py`](scopes/resident_entries.py) |
| `configure` | Preprocess the sources, apply `[[rewrite]]` edits and leave out [Threaded routines](../docs/residency.md#threads) | [`resident/configure.py`](resident/configure.py), [`scopes/threaded_routines.py`](scopes/threaded_routines.py) |
| `rewrite` | Run each source pass on the Fortran text | `rewrite_sources` in `resident/project.py` |
| `export` | Choose Nests and write their Entries as Fortran | `export_resident_entries` in `scopes/resident_entries.py` |
| `compile` | Compile Entries to CUDA and keep Nests that fail on the host | [`scopes/resident_compile.py`](scopes/resident_compile.py) |
| `host_access` | Decide where host code publishes arrays or ends the stay | `_find_host_access` in `resident/project.py` |
| `splice` | Insert the Entry calls and apply `[[edit]]` edits | [`scopes/resident_splice.py`](scopes/resident_splice.py) |
| `write` | Expand directives, add `TARGET` and write the build inputs | `_write_sources` in `resident/project.py` |

### Saved trees

Parsing takes most of a preparation's time. FTC therefore keeps the parse tree of each source text in
`$XDG_CACHE_HOME/ftc/saved-trees` (default `~/.cache/ftc/saved-trees`). Later preparations and test runs load it,
also from other worktrees.

| Topic | Behavior |
| --- | --- |
| Turn off | `FTC_SAVED_TREES=0` neither reads nor writes saved trees. CI sets it, so it parses every source. |
| Size | At most 1 GB. The trees used least recently go first. You can delete the folder at any time. |
| Parsed again | Any change to the text, to the version of Python or fparser, or to the code of [`syntax.py`](frontend/syntax.py) or [`saved_trees.py`](frontend/saved_trees.py) |
| Not used | A folder that another user owns or can write to, and a damaged file |
