# Verifying a change

## Local verification

Run from the [repository root](../README.md#setup) with `.venv` active.
Start with the affected tests. Run pre-commit on the staged changes and
[type-check](#types) the Python projects you changed.

Use the [pre-push selection](#push-checks) for the final local test run.
A successful push hook covers that selection for the tested commit.
When working locally without pushing, apply the same table to the whole change.
Run the full suite when the table calls for it or the selection is uncertain.
For changes affecting GPU execution, run the affected CUDA tests on a device and
[check what skipped](#passed-or-skipped). CI skips tests that need a device.

| Command | Task |
| --- | --- |
| `scripts/pre-commit` | [Pre-commit checks](#coding-standards) |
| `python -m pytest compiler/tests/test_language.py` | One compiler module |
| `python -m pytest scripts/tests` | Script tests |
| `python -m pytest containers/tests` | Node runner |
| `python -m pytest -n auto -p scripts.ftc_pre_push_report` | Full suite with live failure reports. [Limit its workers](#worker-limits) on a busy machine. |
| `python -m pyright` | [Compiler and test types](#types) |
| `python -m pyright --project pyright-scripts.json` | [Script types](#types) |
| `git range-diff origin/main <old-tip> HEAD` | What a rebase changed. It leaves out merge commits, so check edits made in a merge yourself. |

For external inputs, see [PolyBench](#supplying-inputs), [ELMM tests](#optional-elmm-test)
and [ELMM comparisons](elmm-comparison.md).

### When you need the full suite

Use these steps if the [selection table](#push-checks) calls for the full suite on your whole change or you can't tell.
Other changes need only their selected tests.

1. **Edit** — Run affected tests and [type checks](#types) until the change is ready.
2. **Push** — Commit, push and wait for the hook instead of starting your own full run. It ignores uncommitted edits.
3. **Read the log** — The `testing` line in the [push log](#push-checks) names any subset. Test counts don't show it.
   Note the commit, which should match `git rev-parse HEAD`. The next push clears the log.
4. **Fill any gap** — If the table asks for your own run, commit everything and run the [full suite](#local-verification).
   It tests your working files, so don't edit meanwhile. [Limit its workers](#worker-limits) on a busy machine.
5. **Compare ELMM** — Before merging a change to the compiler, run [one comparison](elmm-comparison.md).

| Situation | Next step |
| --- | --- |
| Full run passed (`testing <commit>.`) | One is enough. Check [CUDA coverage and skips](#passed-or-skipped) separately. |
| Full run failed or was interrupted | Fix any failure, then push or run it again. |
| Push ran a subset (`testing <commit> with … only.`) or nothing (`skipping its tests`) | Do your own run unless an earlier one still counts. |
| No push planned | Do your own run unless an earlier one still counts. |
| Edited, rebased or merged after a full run | If it no longer counts, use a full push check or your own run. |

A passing full run still counts if `git diff --name-status <tested-commit> HEAD` lists no [tested path](#push-checks).

### Worker limits

Other sessions and push hooks often test on the same machine.
Run one pytest at a time per session, subagents included, and limit its workers.

```bash
python -m pytest -n auto --maxprocesses=3 compiler/tests
```

`-n auto` alone starts one worker per CPU, however busy the machine is.
The [push hook](#push-checks) works out a limit for its own runs. For a direct run, use the lower of the same two numbers.

| Limit | Workers |
| --- | --- |
| CPU | `nproc` minus the higher of the 1- and 5-minute load averages in `uptime`, but at least a quarter of the CPUs |
| Memory | Available MB in `free -m` divided by 1,500, but at least one |

For example, 12 CPUs at load 49 with 7,000 MB available allow 3 workers by CPU and 4 by memory, so use 3.

### CUDA objects of earlier runs

Install `ccache` to compile only the CUDA sources that changed since your last GPU test run.
Without it, each run compiles everything.

| Topic | Behavior |
| --- | --- |
| Folder | `$XDG_CACHE_HOME/ftc/cuda-objects` (default `~/.cache/ftc/cuda-objects`). Worktrees and test runs share it, also at the same time. |
| Size | At most 1 GB. The objects used least recently go first. You can delete the folder at any time. |
| Compiled again | Any change to the source, an included header, an option, a definition, `nvcc` or its host compiler |
| Turn off | `CCACHE_DISABLE=1` |
| Your own `CMAKE_CUDA_COMPILER_LAUNCHER` | CMake builds use it instead |
| Counts of reused and compiled sources | `ccache --dir ~/.cache/ftc/cuda-objects --show-stats` |

In a test that calls `nvcc`, compile with `compile_cuda` from
[native_support.py](../compiler/tests/native_support.py) and link in a separate step. Only objects are kept.

### Programs that share a build

Programs of several tests can share one build through `build_grouped` in
[resident_application_support.py](../compiler/tests/resident_application_support.py).
If the group fails to build, each test builds its own program, so only the faulty one fails.

### Entries without a GPU

The [host backend](../GLOSSARY.md#builds) builds a resident program with `g++` and runs its Entries on the host.
Use it for tests that compare output, launches or transfers with the native program. They also run in CI.

```python
def test_step_gives_native_results(tmp_path, host_builder):
    sources = {"m.f90": MODULE}
    check_program(
        tmp_path, host_builder, sources, MAIN, ("m::step",), launches=2
    )
```

`host_builder` takes the place of `resident_builder` in the other helpers too. See
[host_backend_support.py](../compiler/tests/host_backend_support.py) and
[resident_application_support.py](../compiler/tests/resident_application_support.py).

| Keep on the GPU | Why |
| --- | --- |
| A few programs for each kind of kernel | `nvcc` refuses code that `g++` accepts |
| Order of copies, launches and waits | The host backend finishes each at once |
| Math functions and numerical options | The device has its own |
| Device memory, sizes of launches, CUDA code of the runtime or an application | The host backend has none of it |

- **Data** — Give arrays values that a fault would change. Zeros or equal values can hide it.
- **Order of threads** — `check_queue_modes` and `check_program` run the program in reversed and in shuffled order.
  A failure names the order. Try another with `FORT_TEST_THREAD_ORDER=shuffle:12 python -m pytest ...`.
  If `forward` passes, iterations depend on each other.
- **Barriers, shared memory and atomics** — A kernel that uses one fails to build, since its threads run one by one.
- **Compiled objects** — They are [kept like CUDA objects](#cuda-objects-of-earlier-runs). Programs needn't share a build.

`host_builder.sanitize("thread")` and `host_builder.sanitize("address")` find faults that leave the output unchanged:

| Sanitizer | Finds | CPU time |
| --- | --- | --- |
| `thread` | Iterations that depend on each other or share a variable | Builds up to 1.5 times as long, launches of many threads 10 times |
| `address` | An access outside an array | Builds twice as long, launches of many threads 5 times |

Use `thread` only where no OpenMP threads run, as it takes what GNU's OpenMP library does for a fault.

## Pairwise tests

Use [PairwiseCases](../compiler/tests/pairwise_support.py) where a wrong decision about
[a combination of properties](../CODING_STANDARDS.md#treat-equivalent-fortran-forms-alike) can give wrong results.
Define a `NamedTuple` with one hashable field per choice. Keep expected results separate from those fields.

1. Pass every valid row as `valid`. Filter out illegal combinations here.
   Pass an ordered table of common cases as `defaults` and name the family's
   environment variable with `exhaustive_env`.
2. Call `cases.assert_coverage(required=regressions)` in a test. It checks
   that defaults include every pair found in valid rows and retain each
   required regression. Add rows when the test names uncovered pairs.
3. Parametrize tests with `cases.select()`. For expensive checks, use
   `cases.select(sample=representatives)` with a subset of defaults.
   Setting the variable to `1` expands both selections to all valid rows.

See the [small declaration example](../compiler/tests/test_pairwise_support.py)
and the [callback tests](../compiler/tests/test_resident_components.py).

## Component callbacks

The default callback tests keep six whole-array regressions and cover every
pair across four choices in ten cases. These vary the component type spec,
call syntax, whole array or full section, and direct or associated reference.
Each case goes through preparation and GNU Fortran. Four also compare native
and resident output and check launch counts with the launch queue on and off.

Run all 24 combinations, including CUDA, with the following command.
Append `-m 'not cuda'` for preparation and native tests only.

```sh
FORT_TEST_CALLBACK_EXHAUSTIVE=1 python -m pytest -k callback_keywords \
  compiler/tests/test_resident_components.py \
  compiler/tests/test_resident_host_writes_cuda.py
```

## Push checks

[Enable hooks](../README.md#development-setup) once per checkout.
[Pre-push](../scripts/pre-push) checks [standards](#coding-standards) on every commit the push adds. Remote's `main` branch needs to be present.
Tests run on each pushed tip in a temporary directory. You can keep editing.

| Changes in tested paths | Pytest selection |
| --- | --- |
| None | Skip |
| `scripts/` only | `scripts/tests` |
| Direct `compiler/tests/test_*.py` modules only | Changed modules and their direct and transitive test importers |
| Both groups | Combine selections |
| Other changes under `compiler/`, `benchmarks/` or `containers/`, or to `run_on_node.sh` or `pyproject.toml` | Full suite |

Deleting an unimported test alone selects nothing. Missing bases or ambiguous imports can force a full run.
The hook compares a new branch with the commit where it left `main`, and an existing one with its commit on the remote.
A later push can therefore select fewer tests than the whole branch needs.

Watch progress, worker limits and the 20 slowest test phases (`--durations=20`).
The hook prints each failing test's ID as it fails, including the phase for setup and teardown errors.
Add `-p scripts.ftc_pre_push_report` to a direct pytest run for the same live output.

```bash
tail -f "$(git rev-parse --git-path pre-push.log)"
```

Run this in the worktree you push from. Each has its own log.
Every push clears it first, even when everything is up to date.

- **Workers** scale with CPU load and available memory (1,500 MB per worker, minimum one).
  Set `PYTEST_XDIST_AUTO_NUM_WORKERS=4` to override both limits.
- `--no-verify` skips local hooks for one commit or push. Avoid it for routine work.

### CI

[CI](../.github/workflows/hooks.yml) runs pre-commit and every test on PRs and pushes to `main`.
Tests that need a GPU skip there. After `main` changes, it also [tests open PRs merged with it](../.github/workflows/open-prs.yml).

- **Parsing** — CI parses every source. Local runs load [saved trees](../compiler/README.md#saved-trees)
  unless you set `FTC_SAVED_TREES=0`.
- **Jobs** — One runs the script tests, the other the compiler and container tests.
- **Durations** — Each test job keeps the time of every test as an artifact, in JUnit XML.
  Download them with `gh run download <run-id>`.
- **Compilers** — GNU Fortran 15 by default, and versions 11 through 16 for array binding.

## Coding standards

`scripts/pre-commit` runs all four checks. See [rules and examples](../CODING_STANDARDS.md).

| Command | Check |
| --- | --- |
| `python -m ruff check .` | Lint |
| `python -m ruff format --check .` | Formatting |
| `python scripts/check_glossary.py GLOSSARY.md` | Glossary |
| `python scripts/check_standards.py` | All standards violations in staged files |

[The standards checker](../scripts/check_standards.py) reports every violation in staged files,
including on lines you did not change. The options below check other files instead.
When the glossary's terms or _Avoid_ words change, it also checks glossary terms in all other compiler modules.
It exits with `1` for violations and `2` if it could not check a module.

- `compiler/` — Comment and docstring length, one sentence per comment line, positional fparser reads,
  multiline Fortran and glossary terms.
- `scripts/` — Comment and docstring length, one sentence per comment line.
- Tests in both trees and `containers/tests/` — No articles (`a`, `an` or `the`) in test names.
- `compiler/tests/` and `containers/tests/` — No `next(...)` or `[0]` on a
  [directory listing](../CODING_STANDARDS.md#directory-listing-order), including through `list(...)`.

| Setting or option | Scope |
| --- | --- |
| `STANDARDS_BASE=REV` or `--base REV` | Override the default staged comparison against `HEAD` |
| `--all` | All tracked and non-ignored Python modules in scope |
| `--base REV --commit TIP` | Files that differ between `REV` and `TIP`, using the checkout's checker and `TIP`'s glossary |
| `--summary` | Counts by rule and distinct files |

## Types

Both checks use the pinned Pyright and dependencies in `.venv`.
The [development setup](../README.md#setup) includes them.
For type checks alone, use Python 3.14.11 as in CI and run
`python -m pip install --group typing` in the active environment.

| Scope | CI |
| --- | --- |
| [Compiler and its tests](../pyproject.toml) | PRs |
| [Scripts and their tests](../pyright-scripts.json) | PRs and pushes to `main` |

Run `python -m pyright` even when only the [fparser stubs](../typings/fparser-stubs/README.md)
change. It checks the full compiler and its tests against the current stubs.

Pyright flags reads of `.parent` on typed fparser nodes and allows writes.
Use [syntax parent readers](../CODING_STANDARDS.md#names-over-positions) even where Pyright cannot check
a read, such as `getattr(node, "parent")` or access through `Any`.

Pylance uses the same rule. Local hooks check positional fparser reads only.

## Supplying inputs

PolyBench tests download the [pinned archive](../benchmarks/README.md#polybenchfortran).
Without network access they skip unless you supply a matching archive.

```bash
POLYBENCH_ARCHIVE=/path/to/polybench-fortran-1.0.tar.gz \
    python -m pytest compiler/tests/test_polybench.py -n auto
```

### Optional ELMM test

To check the `[[assume]]` routines in [master.toml](../benchmarks/elmm/master.toml),
prepare the pinned ELMM revision with `--prepare-only --output out/elmm`.

```bash
export ELMM_CONFIGURED="$PWD/out/elmm/resident/configured"
python -m pytest compiler/tests/test_resident_change_summaries.py::test_elmm_assumed_routines_have_known_summaries
```

- Use an absolute path to the preprocessed `*.f90` files so pre-push can find them.
  Sources preprocessed with `PAR` also work.
- `unset ELMM_CONFIGURED` skips this test again.

## ELMM

- **Before a merge** — [Compare the preparations](elmm-comparison.md) of a change to the compiler with those of its base.
- **GPU builds** — [Build native and resident executables](../benchmarks/README.md#elmm) with CUDA.
- **GPU nodes** — [Compare both runs](../containers/README.md).

## Passed or skipped

Check pytest's summary or `pre-push.log`. A passing run can skip every GPU test.

```text
pre-push: selected: 101 passed, 0 failed, 0 errored, 21 skipped
pre-push: cuda: 0 passed, 0 failed, 0 errored, 20 skipped (all 20 CUDA tests skipped)
pre-push: skips: 20 (20 CUDA) CUDA device unavailable
pre-push: skips: 1 (0 CUDA) ELMM_CONFIGURED names no sources
```

| Report | Meaning |
| --- | --- |
| `selected` | Each test once. Setup and teardown errors take precedence. |
| `cuda` | Selected GPU tests, including module marks |
| `no CUDA tests selected` | The selection included no GPU tests |
| `all 20 CUDA tests skipped` | The selection included 20 GPU tests, but none ran |
| `subtests` | Counted separately, including skips |
| `skips` | Grouped by reason, with the CUDA share in parentheses |
| `test counts unavailable` | Interrupted run, worker failure or missing report. Pytest still determines the push result. |

- `-m "not cuda"` excludes GPU tests.
- `FORT_TEST_CUDA_ARCH=sm_86` selects the target for supported builds. Execution still needs a compatible device.
