# Benchmarks: applications described for the resident build

Each directory holds an application, or a suite of them, adapted to the GPU by
a description that `python -m compiler.resident` reads. The description is TOML. It names:

- the source trees;
- the sources the compiler reads;
- the procedures whose loop nests become entries;
- the edits that connect the entries to the application's own code;
- the build.

The application's sources stay as they are. The format is documented in
`compiler/resident/application.py`, and "Resident build of an application" in
[`compiler/README.md`](../compiler/README.md) explains what the preparation
does.

| Directory | Application | Source trees it needs |
| --- | --- | --- |
| `cdu/` | The zonal momentum advection kernel of ELMM (four OpenMP loop nests), with a driver that times it | none: its sources are here |
| `elmm/` | ELMM, a large-eddy simulation of the atmospheric boundary layer: 69 sources, about 420 entries | pinned ELMM, PoisFFT, VkFFT and device Poisson solver checkouts |
| `polybench/` | PolyBench/Fortran 1.0: 30 programs, one kernel each, described by a generator | the suite's archive, pinned by its sha256 |

Every build writes two executables, both compiled with the compiler's numerical
options:

- the resident one, from the prepared sources;
- the native one, from the original sources, as its control.

The compiler's tests load every description here and prepare `cdu/`
(`compiler/tests/test_resident_application_description.py`), and prepare and
build every PolyBench program (`compiler/tests/test_polybench.py`).

## The small example

```bash
python -m compiler.resident benchmarks/cdu/cdu.toml --output out/cdu \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
out/cdu/build/cdu-native
out/cdu/build/cdu
```

Without a GPU, `--prepare-only` (with only `--fortran`) writes the resident
sources to `out/cdu/resident/` and compiles nothing. The description selects
the kernel module's procedures and inserts three directives into the driver:

- `!$fort enter` before the warm-up;
- `!$fort leave` after the timed loop;
- `!$fort close` before the arrays are deallocated.

Both executables print the time per iteration and a checksum of the result,
which is the same for both.

## ELMM

ELMM has two descriptions, which share the files of `elmm/`: `elmm/master.toml`
describes ELMM as its master branch has it, and `elmm/dev.toml` as the head of
its development branch (`compact-filters`, 515 commits later) has it. They
differ in the revision of ELMM and in a few lines that follow from it: only
the later ELMM has a module that its build generates and a procedure of the
filter to inline, and only the earlier one compiles its wall models without
link-time optimization. The containers build the master branch unless they
are asked for the other (`--elmm dev`).

Each pins the revisions of ELMM, PoisFFT, VkFFT and the device
Poisson solver (`solver`, github.com/jiriklepl/poisson-solver) in its
`[inputs]`. The build is given a checkout of each:

```bash
python -m compiler.resident benchmarks/elmm/master.toml \
    --input elmm=PATH/elmm --input PoisFFT=PATH/PoisFFT \
    --input VkFFT=PATH/VkFFT --input solver=PATH/poisson-solver \
    --output out/elmm --variant dp --jobs 6 \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
```

The inputs are checked before anything is copied:

- VkFFT must be a clean checkout of its pinned revision.
- The other inputs must be checkouts of their pinned revision or of a
  descendant.

`--variant sp` builds single precision. `--fast-fp` replaces the strict
options: it allows FMA contraction and fast CUDA division and square root, and
it compiles the native executables with the options of ELMM's own release build
(`[build.native]` of the description). The build writes four
executables:

- `ELMM`, of the kind `gpu` (the resident one), and `ELMM-native`, of the
  kind `native`, its control. Both report the
  wall-clock time of initialization, of the time-stepping loop and of
  finalization.
- `ELMM-full20` and `ELMM-native-full20`, which also dump every field and
  running average in full at the end.

[`containers/README.md`](../containers/README.md) runs this build on a GPU node
and compares the executables' fields and times.

What the description contains:

- **Sources and selections.** The sources are the Fortran files of ELMM's
  source directory, without those of its MPI and CGAL builds and the files
  other sources include, followed by PoisFFT's. The selection names two
  procedures of ELMM, each by its name alone: the time step (`TMarchRK3`)
  and the outputs of a step (`OutTStep`). Each is selected with what it
  calls where its entries run: the Runge-Kutta stages, advection, the
  filter, the pressure step, the diagnostics, the forces and the scalars.
  When ELMM moves, splits or adds a procedure, the selection follows its
  calls. What the threads of an OpenMP construct the selection leaves to
  the host call stays host code, and so do procedures that ask which thread
  runs them, such as the turbulence generator, which draws its random
  numbers per thread.

  Three `[[assume]]` tables add the boundaries, the halos of the pressure
  and the wall model, each with the conditions of a channel that decide
  their branches.

  Host statements in what is selected get the arrays they use where they stand
  (see the audit in `compiler/README.md`). That is also what makes a run right
  in any configuration of ELMM. The description lists no configurations:
  whatever a configuration runs that is not selected is host code reached from
  the time step, which gets the arrays it uses where it stands. The selection
  covers what the step runs in a channel with periodic sides, with and without
  the explicit filter, the Coriolis force and the fourth-order advection;
  there nothing travels within a step. In ELMM's convective boundary layer
  example (temperature, moisture, the Vreman model, the wall model with
  buoyancy) the stages of a step stay on the device too, and so do the plane
  sums of its profile diagnostics. The device takes each plane's sum in parts,
  so the last bits of a profile can differ from the native run's. Its frames,
  and four loops of the stress profiles over wall points, read their fields on
  the host once a step. Another configuration pays for what its host code
  moves; the audit of the preparation says which statements cost it. A step
  that carries passive scalars keeps each scalar's part of the scalar arrays:
  the procedures of a stage are handed the parts, and what goes from scalar to
  scalar (the running averages, the total of each scalar) does so on the host
  and binds the part of each.

  Each preparation writes what it made of them into its `prepared.json`
  (`yields`): how many loop nests of each procedure entries cover, how many
  stay on the host, how many loops entries run one iteration after another,
  and which host statements take arrays from the device or end the stay on
  it. A change of ELMM or of the compiler can cost any of these without
  failing a build or changing a result, so prepare with
  `--compare <directory of the preparation before>` after one: it says what
  is better and stops on what is worse. A run then shows what the case
  actually pays (see the residency check in `containers/README.md`).
- **The device solver.** The solver brings its own binding for the
  runtime, `src/resident_binding.f90`, which the resident build compiles: one
  call that takes the two arrays as they are, makes the solver for their grid
  within what the domain's budget has left, runs it through the runtime's
  call for device code that is not an entry, and retires it when the domain
  closes. The only source the description adds is the stand-in for the
  module ELMM's build generates.
- **Edits.** The description holds no Fortran. Its edits name their places
  by ELMM's procedures and calls, and what the compiler writes there:
  - one edit of both builds (`builds = ["native", "gpu"]`) has one thread
    sum the reference of the pressure (`serial_reductions`), so that a
    native run repeats itself;
  - the edits of the GPU build alone, which name no builds, say with
    residency directives where values stay on the device: for the time
    step, and for a pressure correction outside of it. Two of them use the
    Fortran files in `templates/`: the call of the device solver in place of
    PoisFFT's, and the function that says where it can stand in for it;
  - the edits of the two options, `timing` and `fields`, change the main
    program of the executables that list them: `timing` names the phases
    whose wall clock time the executables print (initialization, the loop
    of time steps, finalization), and `fields` the fields the `-full20`
    executables write out.
- **The build.** `solver.cmake` adds the solver, with VkFFT, to the
  build. Besides it come the system libraries both executables link and the
  one per-file option of ELMM's own build.

## PolyBench/Fortran

`polybench/` adapts PolyBench/Fortran 1.0, the Fortran port of the
polyhedral benchmark suite PolyBench/C 3.2: 30 programs of linear algebra,
data mining and stencils. Each program has its kernel as a procedure of its
own, so each gets a description of its own. `describe.py` writes all 30 from
the suite's archive. The archive is not part of this repository: it carries
a copyright notice of The Ohio State University and no license.

```bash
curl -LO https://www.cs.colostate.edu/~pouchet/software/polybench/download/polybench-fortran-1.0.tar.gz
python benchmarks/polybench/describe.py polybench-fortran-1.0.tar.gz out/polybench
python -m compiler.resident out/polybench/gemm.toml \
    --input polybench=polybench-fortran-1.0.tar.gz --output out/polybench/gemm --variant large \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
out/polybench/gemm/build/gemm-native
out/polybench/gemm/build/gemm
```

Every description is `polybench/benchmark.toml.in` with the benchmark's
names filled in:

- **Input.** The archive, checked against its sha256 and unpacked; the
  build copies the benchmark's directory and `utilities/`, whose header every
  program includes and whose C file times the kernel.
- **Selection.** The kernel alone, by its name.
- **Edits.** The directive `enter` before the kernel's call and `leave` after
  it keep its arrays on the device for the call; `close` comes before the
  first deallocation. An edit of both builds makes both executables print a
  checksum of each array the program would print.
- **Variants.** The suite's sizes: `standard` (its default), `mini`, `small`,
  `large` and `extralarge`. Each also defines `POLYBENCH_TIME`, so both
  executables print the time of the kernel's call. For the resident one, that
  time includes starting the device and the copies to and from it.

The kernels are serial, so the native executable runs on one thread.
`compiler/tests/test_polybench.py` prepares every benchmark and pins what the
compiler takes of its kernel. With CUDA, it also builds every benchmark, runs
both executables at the `mini` size, and requires the same checksums and
kernel launches exactly where the table there says. It downloads the archive,
or takes it from `POLYBENCH_ARCHIVE`.
