# Resident benchmarks

Run from the [repository root](../README.md#setup). Each [TOML description](../compiler/resident/application.py)
selects routines, adds edits to copies of the sources and defines the native and resident builds.

| Start here | Use it for | Inputs |
| --- | --- | --- |
| [CDU](#the-small-example) | Time four OpenMP Nests from ELMM | Included |
| [ELMM](#elmm) | Compare a full simulation | Four pinned Git checkouts |
| [PolyBench/Fortran](#polybenchfortran) | Test 30 kernels | One archive verified by SHA-256 |

## The small example

[CDU](cdu/cdu.toml) computes zonal momentum advection. The driver keeps fields on the device
from warm-up through the timed loop, then retrieves results and closes before deallocation.

```bash
python -m compiler.resident benchmarks/cdu/cdu.toml --output out/cdu \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
out/cdu/build/cdu-native
out/cdu/build/cdu
```

Compare the checksum and time per iteration. For a [preview without CUDA](../README.md#adapting-an-application),
use `--prepare-only` with just the Fortran compiler. For GPU builds, replace `86` with your architecture.

## ELMM

Choose a description for the atmospheric boundary layer simulation. The node runner accepts the same names.

| Description | Runner option | ELMM branch and case |
| --- | --- | --- |
| [master.toml](elmm/master.toml) | `--elmm master` (default) | `master`, simple channel |
| [dev.toml](elmm/dev.toml) | `--elmm dev` | `compact-filters`, simple channel |
| [cut-cells.toml](elmm/cut-cells.toml) | `--elmm cut-cells` | `momentum-cut-cells`, [sphere](../containers/cases/sphere/README.md) |

For a local build, install BLAS, LAPACK, OpenSSL and both single- and double-precision FFTW with OpenMP.
`cut-cells.toml` also needs [CGAL and Boost](#cgal-for-cut-cells).
Supply ELMM, PoisFFT, VkFFT and the device Poisson solver at the revisions in `[inputs]` or their
descendants. The [GPU runner](../containers/README.md#prepare-dependencies) can fetch these automatically.

```bash
python -m compiler.resident benchmarks/elmm/master.toml \
    --input elmm=PATH/elmm --input PoisFFT=PATH/PoisFFT \
    --input VkFFT=PATH/VkFFT --input solver=PATH/poisson-solver \
    --output out/elmm --variant dp --jobs 6 \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
```

| Option | Effect |
| --- | --- |
| `--variant dp` or `sp` | Double or single precision |
| `--fast-fp` | ELMM release flags, FMA contraction and fast CUDA division and square root. Match settings when comparing times. |
| `--build-cache DIRECTORY` | Share the runtime library across compatible builds |

| Output in `out/elmm/build/` | Native | Resident |
| --- | --- | --- |
| Initialization, time loop and finalization timings | `ELMM-native` | `ELMM` |
| Timings plus final fields and running averages | `ELMM-native-full20` | `ELMM-full20` |

### CGAL for cut-cells

`cut-cells.toml` builds ELMM's CGAL module, which reads solid bodies from files.
Without the headers of CGAL and Boost, the build stops before preparation.

- **Ubuntu** — `libcgal-dev` installs both.
- **`CPATH`** — Add the absolute paths of their include directories if they are outside the system ones.
- **`--prepare-only`** — Works without them.

### What runs on the device

The selection follows calls from `TMarchRK3` and `OutTStep`. Thread-dependent work such as
per-thread random draws stays on the host. The `[[assume]]` tables specialize boundary,
pressure halo and wall model code for the case.

Check transfers for your configuration. A periodic channel can stay on device throughout a step.
In the convective boundary layer example, frames and wall stress profiles read fields on
the host once per step.

Both builds serialize the OpenMP pressure reference sum for repeatability.
The device can sum in parts, so low bits may differ. The [device pressure solver](elmm/solver.cmake)
needs workspace within the remaining memory budget.

### Two revisions of the compiler

Check both reports before timing.

| File | What to inspect |
| --- | --- |
| `out/elmm/prepared.json` | `yields` for coverage by Routine |
| `out/elmm/resident/prepared.json` | `audit` for host statements that may bring arrays back |

Use `--compare out/elmm` with a **new** output directory. Any Routine with a worse yield fails the comparison.
To compare committed revisions without a GPU, run
[`scripts/check_elmm.py`](../docs/verification.md#elmm-preparation-versus-builds).
The [node report](../containers/README.md#validation) shows transfers during execution.

## PolyBench/Fortran

Generate one description per kernel from the PolyBench/Fortran 1.0 archive.
The separate archive carries The Ohio State University's copyright notice and no license.
[describe.py](polybench/describe.py) checks its digest
and uses the [template](polybench/benchmark.toml.in) for all 30 programs.

```bash
curl -LO https://www.cs.colostate.edu/~pouchet/software/polybench/download/polybench-fortran-1.0.tar.gz
python benchmarks/polybench/describe.py polybench-fortran-1.0.tar.gz out/polybench/descriptions
python -m compiler.resident out/polybench/descriptions/gemm.toml \
    --input polybench=polybench-fortran-1.0.tar.gz --output out/polybench/gemm --variant large \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
out/polybench/gemm/build/gemm-native
out/polybench/gemm/build/gemm
```

**Dataset** — Choose `standard` (default), `mini`, `small`, `large` or `extralarge` with `--variant`.

Both programs print array checksums and kernel time (`POLYBENCH_TIME`). The native kernel is serial.
The resident timing includes device initialization and transfers for that call.

[PolyBench tests](../compiler/tests/test_polybench.py) check preparation for every program.
With CUDA they also compare `mini` checksums and check expected launches.
[Set `POLYBENCH_ARCHIVE`](../docs/verification.md#supplying-inputs) to reuse your download.
