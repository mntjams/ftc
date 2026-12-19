# Verifying a change

Which checks fit which change, what each needs, and how to tell a run that passed from one that skipped.
Each check is documented where it is defined; this guide links there.
Run every command from the repository root, in the virtual environment of the [README](../README.md#development-setup).

## Which check for which change

| Change | Check | Needs |
| --- | --- | --- |
| Any commit | The pre-commit checks: `scripts/pre-commit` | Nothing beyond `pip install --group dev` |
| Compiler code, while you work | The tests of the area, such as `python -m pytest compiler/tests/test_language.py`; `-n auto` runs them in parallel | GNU Fortran, a C++ compiler or CUDA for some tests, see [Passed or skipped](#passed-or-skipped) |
| Compiler code, before a pull request | The pyright errors it adds: `python scripts/check_pyright.py main` | `main` fetched |
| Compiler code, all of it | The coding standards of the whole tree: `python scripts/check_standards.py --all`, see [Coding standards](#coding-standards) | Nothing |
| A rebased branch | Dropped merge edits and tip differences: `python scripts/check_rebase.py <old-tip>`; add `--base <rev>` for a stacked branch and `--each` to check every commit | `<old-tip>` and the base present locally |
| Scripts under `scripts/` | `python -m pyright --project pyright-scripts.json` and `python -m pytest scripts/tests` | The repository's `.venv` |
| The ELMM node runner under `containers/` | `python -m pytest containers/tests` | Nothing |
| What the compiler does with PolyBench | `python -m pytest compiler/tests/test_polybench.py -n auto` | The PolyBench archive and the CUDA tools, see [Supplying inputs](#supplying-inputs) |
| What the compiler does with ELMM | `python scripts/check_elmm.py`, which prepares but builds nothing, see [ELMM](#elmm-preparation-versus-builds) | ELMM's pinned inputs |
| An ELMM run on the GPU | `python -m compiler.resident` or `./run_on_node.sh` | ELMM's pinned inputs and the CUDA tools |
| Any push | The pre-push hook checks compiler coding standards against the remote's `main` and runs the tests | As for the tests |

The CUDA tools are those that the README's [Setup](../README.md#setup) lists for building an application.
Tests that run CUDA programs also need a device.
`FORT_TEST_CUDA_ARCH=sm_86` builds the CUDA programs of a few tests for that architecture instead of the device found.

Before the tests, the pre-push hook checks each pushed commit's compiler coding standards against its merge base with the remote's `main`.
It reads the committed modules from Git without modifying the working folder or index, using the current checkout’s checker and Ruff settings and the pushed commit’s glossary.
The pre-push hook tests the commit of each pushed ref, not the working folder.
It skips a ref whose push changes no tested file.
When changes to tested files stay within either or both of these groups, the hook combines the selected tests in one pytest run.

- Changes under `scripts/` select `scripts/tests`.
- Changes to `test_*.py` modules directly under `compiler/tests/` select those modules and the test modules that import them directly or transitively.

Deleting only unimported compiler test modules skips pytest.
If scripts also change, the hook runs just `scripts/tests`.

Any other tested change runs the full suite, including changes to compiler test support files or subdirectories, compiler code, `benchmarks/`, `containers/`, `run_on_node.sh` or `pyproject.toml`.
The hook also runs the full suite if it lacks a comparison base or cannot narrow compiler tests safely, for example because of unparseable or non-UTF-8 files, package star imports or non-test modules importing a changed test.

Before each run the hook reports the worker count and what set it.
It subtracts the higher of the 1- and 5-minute load averages (rounded up) from the CPU count to allow for both spikes and sustained work.
The CPU limit stays at or above a quarter of the CPUs (rounded down) so a busy host still makes progress.
To protect against running out of memory, the hook also limits workers to one per 1,500 MB available, with at least one worker overall.
It reports unavailable readings, using the CPU count when load is missing and dropping the memory limit when available memory is unknown.
`PYTEST_XDIST_AUTO_NUM_WORKERS=4 git push` sets your own budget of four workers, overriding both limits.
For each tested commit, pytest lists the 20 slowest test phases (`--durations=20`) and the hook reports elapsed wall time in seconds, even on failure.
The README's [Development setup](../README.md#development-setup) says more, and [`scripts/pre-push`](../scripts/pre-push) and [`scripts/pre-commit`](../scripts/pre-commit) are the hooks themselves.

## Coding standards

[`CODING_STANDARDS.md`](../CODING_STANDARDS.md) holds the rules.
`scripts/check_standards.py` checks the length of comments and docstrings in Python modules under `compiler/` and `scripts/`, including their tests.
Under `compiler/` it also checks positional reads of fparser fields, `.parent` and `getattr(..., "parent", ...)` reads on fparser nodes outside `compiler/frontend/syntax.py`, Fortran built without `dedent` and [glossary terms](../CODING_STANDARDS.md#glossary-terms).
It also checks test names under `compiler/tests/`, `scripts/tests/` and `containers/tests/`.
Each `test_` function or method with `a`, `an` or `the` as a whole word between underscores or at the end counts once.
Under `compiler/tests/` it also counts each [`.replace` on a constant](../CODING_STANDARDS.md#changes-to-test-sources-fail-where-they-match-nothing), once for a chain of them.

| Command | Checks | Prints |
| --- | --- | --- |
| `python scripts/check_standards.py` | New findings in staged modules | Each finding |
| `python scripts/check_standards.py --summary` | New findings in staged modules | A summary |
| `python scripts/check_standards.py --all` | Every finding in the working folder | Each finding |
| `python scripts/check_standards.py --all --summary` | Every finding in the working folder | A summary |
| `python scripts/check_standards.py --base <rev> --commit <rev>` | New findings between two revisions | Each finding |

Without `--all` or `--commit` it compares the staged modules with `HEAD` (or `STANDARDS_BASE`, or `--base`), as the pre-commit hook does, and a finding that only moved does not count.
With `--base` and `--commit` it reads both revisions from Git without touching the working folder or index; the pre-push hook runs this on each pushed commit against its merge base with the remote's `main`.
With `--all` it reads every module in the working folder that Git does not ignore, including changes not staged and files not added.
A finding prints as `compiler/module.py:12: wrap at 80 columns`: its file, line and correction.
The summary counts the violations and the files that have them for each rule, then in total:

```
rule                          violations  files
comment and docstring length           3      2
positional fparser reads               0      0
fparser parent reads                   0      0
Fortran built without dedent           1      1
glossary terms                         0      0
articles in test names                 0      0
replace on a test constant             0      0
total                                  4      2
files scanned: 284
```

The files scanned are the modules it checked, with findings or without: the staged modules it compared, or with `--all` every module.
A file with findings of two rules counts once in the total.
It exits with 0 when it finds nothing, 1 when it finds something, and 2 when it cannot check.
A module that does not parse or is not UTF-8 is not scanned: it is named and the exit status is 2.

## Supplying inputs

The default test run skips one optional ELMM test unless you set `ELMM_CONFIGURED`.
Inputs are environment variables and command-line flags; no settings file holds them.
Keep your own paths in your shell, not in a tracked file.

The PolyBench test downloads the suite's archive, or takes it from `POLYBENCH_ARCHIVE`:

```bash
POLYBENCH_ARCHIVE=/path/to/polybench-fortran-1.0.tar.gz python -m pytest compiler/tests/test_polybench.py -n auto
```

The archive must match its pinned sha256, see [`benchmarks/README.md`](../benchmarks/README.md).
Without the archive and without network, its tests skip.

ELMM's inputs are source trees, one `--input NAME=PATH` for each that the description names.
`benchmarks/elmm/master.toml` names `elmm`, `PoisFFT`, `VkFFT` and `solver`, and each must be a checkout of its pinned revision or a descendant.
[`containers/README.md`](../containers/README.md) shows how to check them out.

### Optional ELMM test

`test_elmm_assumed_routines_have_known_summaries` checks the routines listed under `[[assume]]` in
[`benchmarks/elmm/master.toml`](../benchmarks/elmm/master.toml).
Use ELMM at the revision pinned in `[inputs.elmm]` in that file.
Set `ELMM_CONFIGURED` to the absolute path of the directory containing the preprocessed `*.f90` files.
The test reads files directly in that directory. It can take several minutes.

A [preparation](#elmm-preparation-versus-builds) with `--prepare-only` is enough.
For example, if you prepared `benchmarks/elmm/master.toml` with `--output out/elmm`, run

```bash
export ELMM_CONFIGURED="$PWD/out/elmm/resident/configured"
python -m pytest compiler/tests/test_resident_change_summaries.py::test_elmm_assumed_routines_have_known_summaries
```

The parallel build's sources preprocessed with `PAR` also work.
Exporting the absolute path lets the pre-push hook find the same files from its temporary checkout.
Run `unset ELMM_CONFIGURED` to skip this test again.

## ELMM: preparation versus builds

Preparing ELMM writes its resident sources and compiles nothing; it needs GNU Fortran and the inputs.
Comparing what two revisions prepare catches most compiler changes that affect ELMM:

```bash
python scripts/check_elmm.py --base main \
    --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
    --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver
```

The head defaults to the committed `HEAD`. Use `--head REV` to compare another commit.
Each side uses its own committed compiler and description. The defaults are `benchmarks/elmm/master.toml` and variant `dp`.
The head's compiler checks the inputs before either side runs, even on a cache hit, and compares the results.
The gate exits with 0 for the same **Entries** and no regression, 1 for a worse yield, 2 for changed **Entries** with no regression, and 3 if it could not compare.

When queuing behind a shared lock, resolve the head **before waiting**.
The shell expands `$(git rev-parse HEAD)` before it starts `flock`. A branch name passed to the gate can still move while it waits.
To pin the base as well, pass `--base "$(git rev-parse main)"`.

```bash
flock "$lock" python scripts/check_elmm.py --base main --head "$(git rev-parse HEAD)" \
    --input elmm=/path/to/elmm --input PoisFFT=/path/to/PoisFFT \
    --input VkFFT=/path/to/VkFFT --input solver=/path/to/solver
```

The gate prints `Preparing` or `Reusing` for each side.
Under the printed report folder (or a new folder given by `--report`), `base/` and `head/` each contain an `export/`, a `preparation/` and a `preparation.log`.
Links in the report point to the original files in the cache. Keep them in place and treat them as read-only.
Two ELMM sources use `__FILE__`, so changing the output path can change entry hashes.

Preparations live in `$XDG_CACHE_HOME/ftc/check-elmm` (default `~/.cache/ftc/check-elmm`), shared across worktrees.
Reuse requires the same compiler commit, description path, variant, preprocessor and input checkouts.
The gate checks each checkout's actual commit and file contents, including local edits.
Each side rechecks the inputs it needs, including any requirement for a clean checkout.
The gate prepares in the report when it cannot identify an input or create a cache entry.
It also skips reuse when `CPATH`, `GCC_EXEC_PREFIX` or `COMPILER_PATH` can supply extra headers or tools.
Only successful, readable preparations qualify, and the gate checks their contents again before reuse.
Deleting a report leaves cached files in place. Clearing the cache breaks links from existing reports.
To run with an empty cache, prefix the command with `XDG_CACHE_HOME="$(mktemp -d)"`.

Building ELMM compiles both executables and needs the CUDA tools.
`python -m compiler.resident` prepares and builds from a description, as the README's [Adapting an application](../README.md#adapting-an-application) shows; `--prepare-only` stops after the preparation.
`./run_on_node.sh` builds and runs ELMM on a GPU node and compares the native and the resident run, see [`containers/README.md`](../containers/README.md).

## Passed or skipped

A test whose tools or inputs are missing skips instead of failing, so a passing run may not have tested everything.
A pytest run that you start ends with a list of the tests it skipped and why.
The pre-push hook keeps pytest's failure and error details and groups skips by reason.
After pytest finishes each commit, the console and `pre-push.log` show a report from that run, even when tests fail.

```text
pre-push: selected: 101 passed, 0 failed, 0 errored, 21 skipped
pre-push: cuda: 0 passed, 0 failed, 0 errored, 20 skipped (all 20 CUDA tests skipped)
pre-push: subtests: 3 passed, 0 failed, 0 errored, 0 skipped
pre-push: skips: 1 (0 CUDA) ELMM_CONFIGURED not set
pre-push: skips: 20 (20 CUDA) missing nvcc
pre-push: 0123456789abcdef0123456789abcdef01234567 elapsed 24s.
```

`selected` counts each test once. A setup or teardown error takes precedence over the call result.
The `cuda` row counts the subset marked `cuda`, including module marks.
It says `no CUDA tests selected` when the selection contains none.
In the example, all 20 CUDA tests were selected and skipped.
Each skip count includes the CUDA share in parentheses.
Subtests get a separate row. When tests and subtests skip for the same reason, that line gives both counts separately.
An interrupted run, a worker crash or a missing report gives `test counts unavailable`.
The report leaves the push decision to pytest.

The usual reasons are a missing `nvcc` or CUDA device, a missing GNU Fortran or C++ compiler, and a missing PolyBench archive without network.
`-m "not cuda"` leaves out the tests marked as needing CUDA, when you know your machine has none.

GitHub runs both hooks on every pull request and every push to `main` ([`.github/workflows/hooks.yml`](../.github/workflows/hooks.yml)).
Its runners have no GPU, so the tests marked `cuda` skip there.

## Types

`python -m pyright --project pyright-scripts.json` checks every Python module under `scripts/`, including tests, and fails on any type error.
The [scripts project](../pyright-scripts.json) inherits the repository's settings, resolves packages from `.venv` and includes `scripts/` on the import path for scripts run directly.
GitHub runs the same command in the pre-commit job on pull requests and pushes to `main`.

`python scripts/check_pyright.py main` reports the pyright errors that the working folder adds to the compiler since it left `main`; the README's [Development setup](../README.md#development-setup) describes it.
`[tool.pyright]` in [`pyproject.toml`](../pyproject.toml) holds its settings, and [`typings/fparser-stubs`](../typings/fparser-stubs/README.md) the types it uses for fparser.
