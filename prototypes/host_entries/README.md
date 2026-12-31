# Prototype: generated Entries without `nvcc` or a GPU

Throwaway code for #567. Do not merge it.

```bash
python prototypes/host_entries/run.py out/host-entries            # needs gfortran-15 and g++-14
python prototypes/host_entries/run.py out/host-entries --device   # also builds and runs with nvcc
```

It builds four resident programs, compares their output with native, and does the same for nine deliberate faults.

| File | What it does |
| --- | --- |
| `run.py` | Prepares, edits, builds and runs the programs |
| `shim/cuda_runtime.h` | Stands in for CUDA: a launch calls the kernel once for each of its threads |
| `handing_once.f90` | First round of `host_writes/handed`, whose second round hides wrong values of the first |

**How it works**

1. `run.py` rewrites `kernel<<<grid, block, 0, stream>>>(…)` as a call that `g++` accepts.
   Generated kernels use no barriers, shared memory or atomics, so their threads can run one after another.
2. The runtime's reference backend already keeps a separate device copy in host memory.
   It declines launches, so `run.py` gives a copy of it a launch that runs the kernel, queued or direct.
3. `HOST_ORDER` sets the order of the threads: `forward`, `reverse`, `shuffle`, or `parallel` on four host threads.

## Results

Every program gives native output on the host backend, in each order, with as many launches as on the device.
The number of launches is in parentheses.

| Fault | CPU path | forward | reverse | shuffle | tsan | asan | device |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none: nest | same (0) | same (12) | same (12) | same (12) | same (12) | same (12) | same (12) |
| none: reduction | same (0) | same (2) | same (2) | same (2) | same (2) | same (2) | same (2) |
| none: host_access | same (0) | same (128) | same (128) | same (128) | same (128) | same (128) | same (128) |
| none: index | same (0) | same (1) | same (1) | same (1) | same (1) | same (1) | same (1) |
| dependence: iterations of a parallel loop read each other's results | same (0) | same (12) | **differs** (12) | **differs** (12) | ThreadSanitizer: data race | same (12) | **differs** (12) |
| dependence: result of the Index check ignored | **differs** (0) | same (2) | **differs** (2) | **differs** (2) | ThreadSanitizer: data race | same (2) | **differs** (2) |
| Host access: array that the host reads not brought back | same (0) | **differs** (128) | **differs** (128) | **differs** (128) | **differs** (128) | **differs** (128) | **differs** (128) |
| Host access: array that the host changes not taken | same (0) | **differs** (128) | **differs** (128) | **differs** (128) | **differs** (128) | **differs** (128) | **differs** (128) |
| Host access: partial results not brought back | same (0) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) |
| reduction: last partial result left out | **differs** (0) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) |
| reduction: threads share one accumulator | same (0) | same (2) | same (2) | same (2) | ThreadSanitizer: data race | same (2) | same (2) |
| kernel gets the address of the host's copy | same (0) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) | **differs** (2) | stops: Resident runtime failed: EXECUTION (status 6) |
| kernel runs one iteration too many | same (0) | same (1) | same (1) | same (1) | same (1) | AddressSanitizer: heap-buffer-overflow | same (1) |

- **CPU path** — The path that generated Entries already have for when the device has no room. It works on the
  host's arrays, so it can't show missing Host access.
- **tsan** and **asan** — Builds with ThreadSanitizer (order `parallel`) and AddressSanitizer (order `forward`)

| CPU time per program | `g++` build | `nvcc` build |
| --- | --- | --- |
| `nest`, 3 Entries | 4.6 s | 11.5 s |
| `reduction`, 4 Entries | 6.7 s | 15.5 s |
| `host_access`, 8 Entries | 13.3 s | 28.7 s |
| `index`, 2 Entries | 2.7 s | 7.5 s |

An `nvcc` build also configures CMake. The runtime library is left out: it is compiled once, in 11 s with `g++`.
