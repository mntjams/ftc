# FTC
This is the current top-level README.
Some information may be duplicated but it will settle as I restructure the repo.

## Development setup

Get started with
```bash
git submodule update --init -- poisson-solver
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group dev
```
[`docs/verification.md`](docs/verification.md) says which checks fit which change.

Two git hooks check the code.
The pre-commit hook runs `ruff` (the formatter and linter) and checks `GLOSSARY.md`.
It also checks staged Python files under `compiler/` for new violations of [coding standards](CODING_STANDARDS.md).
It checks test names for articles in the compiler, scripts and containers test suites.
The pre-push hook checks the same coding standards against the remote's `main` and runs the tests.
Activate both
```bash
git config core.hooksPath scripts
```
Tests may not run in their entirety if the current machine doesn't satisfy requirements for their execution.
For example, CUDA tests won't run on a machine without `nvcc`.
If you wish to skip a hook for the current commit or push (not recommended), use
```bash
git commit --no-verify
git push --no-verify
```
The pre-push hook checks each pushed commit's coding standards against the remote's `main`, then tests the commit of each ref you push, not your working folder, which you can keep editing while it runs.
It skips the tests when a push changes no file they check, and runs only the tests of `scripts/` when a push changes nothing else they check.
It writes what it prints to `pre-push.log` in the git folder too; follow a running push with
```bash
tail -f "$(git rev-parse --git-path pre-push.log)"
```
It starts one test worker per CPU, but no more than the available memory holds; `PYTEST_XDIST_AUTO_NUM_WORKERS=4 git push` sets the number instead.
GitHub runs both hooks again for every pull request and every push to `main` (`.github/workflows/hooks.yml`).
Its runners have no GPU, so the tests marked `cuda` skip there.

Run the pre-commit checks together with `scripts/pre-commit` or separately with
```bash
python -m ruff check .
python -m ruff format --check .
python scripts/check_glossary.py GLOSSARY.md
python scripts/check_standards.py
```
With `--all`, `check_standards.py` checks every module in the working folder, and with `--summary` it counts violations and files per rule instead of listing them:
```bash
python scripts/check_standards.py --all --summary
```

To find the pyright errors that your change adds to the compiler, compare the working folder with a base revision, such as `main` or a commit id:
```bash
python scripts/check_pyright.py main
```
It compares with the commit where your branch left the base, so commits added to the base since then do not count.
It checks the modules under `compiler/` that differ from the base, and the modules that import them.
It reports each error that the base does not have in the same module; errors the base already has pass, wherever they moved.
It exits with 1 when it finds a new error, and with 2 when it cannot compare, such as when the base is not fetched or pyright is missing.
The base may be older than the script.
GitHub runs it on every pull request.

To compare a rebased branch with the old tip it replaced, pass the old tip:
```bash
python scripts/check_rebase.py <old-tip>
```
It reports merge edits dropped by the rebase and any difference between `HEAD` and the plain merge of `<old-tip>` with the base.
Pass `--base <rev>` to compare against another base instead of `main`, and `--each` to run the pre-commit checks and changed test modules on each rebased commit.
It exits with 1 when a merge edit is missing or a commit check fails, and with 2 when it cannot run.
When a push replaces commits on the remote, the pre-push hook runs this check as a warning without `--each` and lets the push go on.

Run all tests with
```bash
python -m pytest -n auto
```

### Additional worktrees

With the development environment and hooks set up, create a worktree and a new branch from the current commit with

```bash
python scripts/add_worktree.py ../ftc-topic topic
cd ../ftc-topic
source .venv/bin/activate
```

Pass `--base <revision>` to start at a different commit, such as a freshly fetched `mntjams/main`.
The helper checks that Git uses the executable `scripts/pre-commit` and `scripts/pre-push` in each worktree.
It links the new `.venv` to the existing environment. Installing or upgrading packages affects every worktree
sharing it. For a branch that needs different dependencies, use `git worktree add` directly and create a fresh
virtual environment there.

Below follows the old top-level README.

# Fortran applications on the GPU, from their own source

A source-to-source compiler that moves the nests of a Fortran application
to a GPU and keeps the arrays they use on the device between them. The
application's sources stay unchanged. A description says three things:

- which procedures to compile;
- where the arrays may stay on the device;
- how to build the result.

Nothing runs on the device that the compiler did not prove safe; a nest it
cannot prove stays the original Fortran. Every build also produces the native
executable from the same sources, as the control a resident run is compared
with.

## Repository structure

```
compiler/          the compiler (Python): kernel entries, resident builds of applications, the runtime
benchmarks/        applications described for the resident build
├── cdu/           the advection kernel of ELMM with a driver that times it
├── elmm/          ELMM, a large-eddy simulation of the atmospheric boundary layer
└── polybench/     PolyBench/Fortran: 30 programs of linear algebra, data mining and stencils
containers/        the ELMM comparison (native and resident) on GPU nodes: Docker, Apptainer, Slurm
run_on_node.sh     submits an ELMM comparison to a Slurm node (see containers/README.md)
pyproject.toml     Python dependencies and their versions, pytest and ruff settings
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip>=25.1"
python -m pip install --group dev
```

The compiler needs Python 3.12 or newer. Preparing an application needs GNU
Fortran, which preprocesses the sources. Building it also needs:

- a C++ compiler;
- the CUDA toolkit (`nvcc`);
- CMake 3.24 or newer;
- Ninja.

## Adapting an application

`python -m compiler.resident` prepares and builds an application from its
description:

```bash
python -m compiler.resident benchmarks/cdu/cdu.toml --output out/cdu \
    --fortran gfortran --cxx g++ --nvcc nvcc --architecture 86
out/cdu/build/cdu-native    # the original program
out/cdu/build/cdu           # its nests on the GPU
```

A description is TOML and has these parts:

- its source trees, given as `--input NAME=PATH` and checked against their
  pinned revisions;
- the sources the compiler reads, and the procedures whose nests become
  entries;
- edits that connect the entries to the application's code, such as residency
  directives like `!$fort enter`, anchored on the application's own text;
- the CMake build of the native and the resident executables.

[`benchmarks/README.md`](benchmarks/README.md) walks through the examples.
The format is documented in `compiler/resident/application.py`, and
[`compiler/README.md`](compiler/README.md) documents what the preparation does,
the directives, the supported Fortran and the compiler's other entry point
(one kernel for a caller that owns its residency domain).

## The ELMM comparison

`benchmarks/elmm` describes ELMM's time step on the GPU, with a device Poisson
solver for the pressure: `master.toml` for ELMM's master branch (about 700
entries), `dev.toml` for the head of its development branch (about 870) and
`cut-cells.toml` for the head of its branch `momentum-cut-cells`, whose case is
a sphere as a solid body in ELMM's momentum cut cells.
`./run_on_node.sh` and `containers/` build ELMM from one of them on a GPU node,
the master branch unless `--elmm dev` or `--elmm cut-cells` asks for another, run the native and the resident
executables on the same case, compare their fields and record the times; see
[`containers/README.md`](containers/README.md).

## Tests

```bash
python -m pytest compiler/tests -n auto     # also builds and runs CUDA programs where nvcc is installed
python -m pytest containers/tests
python -m pytest scripts/tests
(cd compiler && python -m ruff check .)
```
