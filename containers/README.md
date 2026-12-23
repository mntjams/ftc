# Compare native and GPU runs of ELMM

Run from the repository root. Start with a two-step smoke test on an allocated GPU worker.
Use a full case for performance measurements. Keep the **output and work directories together**.
Each run needs fresh paths, and its report refers to the work tree.

| Task | Start here |
| --- | --- |
| Preview a job without submitting it | `./run_on_node.sh hopper01 --dry-run` |
| Run on an allocated Linux host | [Native tools](#run-natively) |
| Submit a job | [Slurm](#on-the-mff-clusters) or [Apptainer](#run-with-apptainer-on-slurm) |
| Reuse source trees | [Dependencies](#prepare-dependencies) |
| Check a result | [Validation](#validation), [timing](#timing-and-profiling) or [plotting](#plot-a-saved-report) |

## Resident comparison

The runner builds `ELMM-native` (Fortran/OpenMP with CPU PoisFFT/FFTW) and `ELMM`
(resident CUDA with the device Poisson solver) from the same application sources.
Choose a [description](../benchmarks/README.md#elmm) with `--elmm master` (default),
`--elmm dev` or `--elmm cut-cells`.

| `--case` | Input | Advection order | End time |
| --- | --- | ---: | ---: |
| `channel-simple` (default) | [Local channel](cases/channel-simple/), [origin](cases/channel-simple/origin.json) | 2 | 0.5 |
| `channel` | Pinned ELMM `examples/channel` | 4 | 50 |
| `sphere` (default for, and requires, `--elmm cut-cells`) | [Momentum cut cells](cases/sphere/README.md) | 2 | 20 |

### Run natively

Use Linux with a visible NVIDIA GPU, compatible driver and toolkit, GNU Fortran 15,
a CUDA-compatible C++ compiler, FFTW (single, double and OpenMP), BLAS, LAPACK and OpenSSL.
`--elmm cut-cells` also needs the [CGAL and Boost headers](../benchmarks/README.md#cgal-for-cut-cells).
The runner uses `python3` by default. Set `PYTHON` if needed to select Python 3.12+ with `venv` and `pip`.
It installs missing packages, including CMake 4+ and Ninja, in a private environment and may need network access.

```bash
OUTPUT_DIR="$PWD/results/resident-smoke" WORK_DIR="$PWD/results/resident-smoke/work" \
    ./containers/entrypoint.sh resident --steps 2 --repeats 1 --warmups 0
```

Omit `--steps` to run to the configured end.

- `./containers/entrypoint.sh resident --help` — Direct run options
- `./run_on_node.sh --help` — Slurm options

| Option | Effect |
| --- | --- |
| `--config DIR` | Load a custom case |
| `--grid`, `--domain-size` | Override cell counts or domain lengths |
| `--end-time`, `--cfl`, `--advection`, `--re` | Override individual case settings |
| `--precision dp` or `sp` | Double (default) or single precision |
| [`--fast-fp`](#the-native-control) | Relax floating-point settings for both builds |
| `--fortran`, `--cuda-host`, `--nvcc`, `--arch auto` | Select compilers and CUDA architecture |
| `--gpu` | Select a visible CUDA ordinal or UUID for a direct run |
| `--threads` | Starting OpenMP team for both runs (default 4) |
| `--gpu-threads` | OpenMP team during residency (default 1) |
| `--jobs` | Limit parallel compilation |
| `--gpu-budget 16G` | Limit device memory in bytes with optional K, M or G. Defaults to free memory less a reserve. |
| `--warmups 1 --repeats 7` | Default warmup and timing counts |
| `--timeout`, `--build-timeout` | Cap run and build time in seconds |

GPU runs ignore inherited runtime switches. Repeat `--gpu-env FORT_NAME=VALUE` to set them for
diagnostics, timing and profiling. The report lists them under `gpu_environment`.
The runner controls tracing, thread count and budget separately.

- `FORT_SCOPE_GRAPH_QUEUE=0` disables batching and submits each task immediately.
- `FORT_SCOPE_GRAPH_QUEUE_WORK=N` sets the queue's device-thread threshold.

### Prepare dependencies

The runner fetches ELMM, PoisFFT, VkFFT and the Poisson solver from the description's `[inputs]`.
With Git and Python 3.11+, the Slurm submission host prefetches them. Workers fetch missing revisions.

To populate the cache on a networked host, choose `master.toml`, `dev.toml` or `cut-cells.toml`.

```bash
python3 containers/source_cache.py --cache .cache benchmarks/elmm/master.toml elmm PoisFFT VkFFT solver
```

| Cache setting | Behavior |
| --- | --- |
| `--cache DIR` or `CACHE_ROOT` | Must be visible to workers. Slurm defaults to `WORKSPACE/.cache`. |
| Apptainer | Mounts the cache writable at `/cache` |
| Native jobs | Also reuse Python environments and pip downloads |
| Commit pin | Download once. File locks coordinate concurrent jobs. |
| Branch or tag | Refresh each run. If upstream is down, warn and use the last cached commit. |

### Optional local checkouts

| Launcher | Source paths |
| --- | --- |
| Slurm | `--deps "$DEPS_ROOT"` |
| Direct | Export `DEPS_ROOT` or pass `--app-root` and `--vkfft` |
| Separate solver | `--solver DIR` or `SOLVER_ROOT`. The runner snapshots and hashes local solver edits. |

Use clean, independent application checkouts at the pinned revisions or descendants.
Keep Git history for the ancestry check.

```bash
export DEPS_ROOT="/work/$USER/elmm-deps"
python3 - <<'PY'
import os, subprocess, tomllib
from pathlib import Path

root = Path(os.environ["DEPS_ROOT"])
root.mkdir(parents=True, exist_ok=True)
pins = tomllib.loads(Path("benchmarks/elmm/master.toml").read_text())["inputs"]
for name in ("elmm", "PoisFFT", "VkFFT"):
    pin = pins[name]
    subprocess.run(["git", "clone", pin["url"], root / name], check=True)
    subprocess.run(["git", "-C", root / name, "checkout", "--detach", pin["revision"]], check=True)
PY
```

## On the MFF clusters

Check `sinfo` and the [cluster guide](https://gitlab.mff.cuni.cz/mff/hpc/clusters) before submitting.

| Node | Default partition | Default account |
| --- | --- | --- |
| `hopper01` | `gpu-ffa-gpulab` | Site default |
| `bw01` | `gpu-short` | `kdss` |
| Other | Specify `--partition` | Site default |

`bw01` has Apptainer and Boost 1.75 but no CGAL (checked 22 December 2026).
Run `--elmm cut-cells` there in an [image with CGAL](#build-and-inspect-an-image).

```bash
./run_on_node.sh hopper01 --dry-run
./run_on_node.sh hopper01 --steps 2 --repeats 1 --warmups 0
./run_on_node.sh --case channel bw01
./run_on_node.sh hopper01 --jobs 16 --cpus 16 --mem 64G
```

The launcher prints paths, a job ID and monitoring commands. Execution requires an allocated worker.
Put resource and path options before `--` and extra resident arguments after it.

| Setting | Default or override |
| --- | --- |
| Submission | Wait and propagate failure. `--no-wait` returns after submission. `--interactive` uses `srun`. |
| Resources | 8 CPUs, 32G, one GPU, 90 minutes (two hours on `bw01` or for natural `channel`). Check site `SBATCH_*` overrides. |
| `--cpus all --threads all` | Use all requested cores. Build jobs default to the CPU request, capped at the allocation unless explicitly set. |
| `--output-dir` | `results/runs/` |
| `--work-dir` | `OUTPUT_DIR/work`. On Chimera, `$TMPDIR` counts against memory. Use `/scratch/tmp` for large builds and clean it up afterward. |
| `--runtime auto` | Use an available Apptainer/Singularity image, otherwise native tools. Force `native` or `apptainer` as needed. Images must already exist. |
| `FC` and `PYTHON` | Override native tools. Native jobs prefer `gfortran-15`. Check `modules.log` for worker modules. |
| `PLOT_PYTHON` | Separate Python 3.9+ with NumPy and Matplotlib for native plots. Containers use their bundled interpreter. |

### Run with Apptainer on Slurm

Build on a worker with fakeroot configured or use an existing image.
The job mounts the workspace and supplied dependency and solver checkouts read-only.

```bash
./containers/build-apptainer.sh --fakeroot -o /work/$USER/fortran-resident.sif

./run_on_node.sh hopper01 \
    --runtime apptainer --sif /work/$USER/fortran-resident.sif \
    --time 02:00:00 --output-dir /work/$USER/resident-smoke \
    --work-dir /scratch/tmp/$USER-resident-smoke \
    --steps 2 --repeats 1 --warmups 0
```

## Validation

Read `OUTPUT_DIR/resident/report.json` and `build.log`. Paths in container reports refer to mount points.
Diagnostics compare full fields and outputs for a native reference, a native repeat and a traced resident run.
Timed samples compare outputs against the same reference.

**Natural channel** means `--case channel --precision dp` with no step cap, custom configuration or overrides.
The default timeout is one hour per process.

| Natural channel check | Required result |
| --- | --- |
| Completion | Reach the time limit in the reference step count |
| Inventory | Match all 20 fields and 114 outputs, including bounds, layouts, coordinates and labels |
| Each field and output component | Relative L2 error ≤ 1%. For a zero reference, maximum absolute error ≤ `1e-6`. |
| Time columns | `atol=1e-6` and `rtol=1e-5` |

**Other cases** require pointwise agreement on full fields, bounds and final or available averaged VTK output.
Natural channel reports retain pointwise results for comparison.

Check both [trace results](resident_comparison.py) in `report.json`.

| Check | Requirement |
| --- | --- |
| `gpu_activity` | GPU launches for `subgrid::sgs_sigma_uniform` and `dynamics::convection`. No generated CPU events. |
| `residency` | At least one external commit per step on average and at most `max(2, steps // 4)` epochs |
| `residency` downloads | At most `2 × distinct downloaded fields + steps`. Count downloads at least half the largest allocation. |

These totals can reveal repeated transfers. They cannot identify the solver for each step.

To inspect existing dumps with the pointwise rule, use the experiment environment or its image.
Neither command needs a GPU.

```sh
python3 containers/resident_comparison.py --inspect-diagnostics OUTPUT_DIR/resident/diagnostics
```

```sh
OUTPUT_DIR=/path/to/run WORKSPACE_ROOT="$PWD" GPU_DEVICES=none \
    ./containers/run-apptainer.sh resident --inspect-diagnostics /output/resident/diagnostics
```

### Timing and profiling

Timed runs alternate native and GPU order without tracing and validate against the reference.
Diagnostics and timings use separate kernel caches. Zero warmups include first-use compilation in the first sample.
External load and CPU FFTW plan counts are uncontrolled. Treat capped runs as smoke tests.

| Report field | What it measures |
| --- | --- |
| `speedup` | Complete processes |
| `loop_speedup` | Time loop only |
| `phases` | Samples and medians for initialization, loop and finalization. Finalization includes output and downloads. Remaining wall time counts as process overhead. |

**Profiling**

- `--nsys` adds an isolated profile after timing. Profile failures are reported separately.
- `--nsys-steps N` limits the profile length.
- `resident/nsys/` contains `resident.nsys-rep` and text and CSV summaries.

Time in `cudaMemcpyAsync` can include waits for queued kernels.

### Source basis

Keep the source receipts, configuration, commands, binaries and toolchain details with the report.
The comparison uses the current workspace compiler and description. It builds from clean application
copies under `WORK_DIR/resident/application-basis`. To prepare these separately, run

```bash
.venv/bin/python containers/application_basis.py \
    --upstream-root "$DEPS_ROOT" --output out/applications
```

See `out/applications-preparation.json` for the commands in this example. Reuse validates the checkouts.
Dirty or incompatible application sources are rejected and left untouched.

### The native control

Both builds serialize the reference pressure sum for repeatability. The device may use a different
fixed summation order. The initial state depends on the thread count, so both modes start with the same team.

| Setting | Effect |
| --- | --- |
| Default | Strict math, `-O3` and no contraction for the native control |
| `--fast-fp` | Native release options from `[build.native]`, GPU contraction and fast division and square root |
| OpenMP | `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, `OMP_DYNAMIC=FALSE` |
| `OMP_SCHEDULE` | `static` for natural `channel` repeatability, runtime default otherwise |

## Build and inspect an image

```bash
./containers/build-docker.sh
./containers/build-apptainer.sh --fakeroot -o /work/$USER/fortran.sif

OUTPUT_DIR="$PWD/out-doctor" ./containers/run-docker.sh doctor
SIF_FILE=/work/$USER/fortran.sif ./containers/run-apptainer.sh doctor
```

Build on a worker. Set `CONTAINER_BUILD_TMPDIR` for Apptainer staging. The images package CUDA,
GNU Fortran, C++, CGAL, FFTW, OpenBLAS, LAPACK, OpenSSL and the Python dependencies. `--arch auto` checks the
allocated device. An incompatible target fails before the build. Confirm execution from the launch trace.

- **Images built from an older checkout** lack OpenSSL and CGAL. Rebuild them for every `--elmm` description:
  the Poisson solver of all three needs OpenSSL, and `cut-cells` also needs CGAL.
  In an old image, `master` and `dev` fail when CMake configures the solver. `cut-cells` stops before
  preparation, and `resident/build.log` names the missing header.
- Under Slurm use `GPU_DEVICES=GPU-UUID` for Docker or Podman. Scheduler ordinals can select the
  wrong physical device. Podman needs NVIDIA CDI. Apptainer and native runs respect CUDA visibility.
- `WORKSPACE_ROOT` and `COMPILER_ROOT` mount read-only source overrides.
  Apptainer also mounts `SOLVER_ROOT` and `DEPS_ROOT`.

## Plot a saved report

The comparison writes PNG, SVG and PDF plots under `resident/figures/`.
To redraw them without a GPU, choose a new output directory. Existing figures are preserved.

```bash
# Native: redraw the figures of one saved comparison report.
PYTHON=.venv/bin/python ./containers/reproduce_plots.sh \
    --experiment results/RUN/resident/report.json --output-dir results/RUN/replot

# Container: mount the run under /output.
OUTPUT_DIR=/work/USER/RUN ./containers/run-docker.sh reproduce-plots \
    --experiment /output/resident/report.json --output-dir /output/replot
```

## Other commands

- `doctor` reports tools, GPU, CPU affinity and memory headroom. It also works without a GPU.
- `./containers/entrypoint.sh test` runs the container tests.
- `bash` opens a shell with either launcher.
