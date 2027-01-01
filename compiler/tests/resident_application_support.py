"""
The small applications the resident build is tested on, and the tools a test
that builds one needs.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from textwrap import dedent, indent
from types import MappingProxyType
from typing import Any, NamedTuple, TypedDict

import pytest

from compiler.resident.anchors import find_routine_span
from compiler.resident.build import FORTRAN_OPTIONS, Toolchain, fill_cache_entry
from compiler.resident.project import (
    PreparedProject,
    ResidentProject,
    Selection,
    prepare,
)
from compiler.runtime import RESIDENT_SOURCES
from compiler.tests.native_support import detect_compute_capability
from compiler.tests.source_paths import RUNTIME, resolve_source

BOX = Path(__file__).resolve().parent / "apps/box"
UNITS = (
    "params",
    "fields",
    "boundaries",
    "sources",
    "stepper",
    "diagnostics",
    "main",
)


BOX_MODULES = tuple(BOX / f"{name}.f90" for name in UNITS if name != "main")
BOX_MAIN = BOX / "main.f90"
BOX_OPTIONS = {"defines": ("DOUBLE",)}

# The copies of a periodic direction do not meet from two cells on: the
# compiler finds that condition and the entry checks it.
# Each accumulating loop of the sources becomes three nests: partial
# results of a short loop, and partial results and their fold for a long
# one.
BOX_SELECTION = Selection(
    (
        "stepper::diffuse",
        "stepper::store",
        "boundaries::*",
        "sources::inject",
        "sources::sense",
        "sources::range",
        "diagnostics::summary",
        "diagnostics::peak",
    ),
    minimum_nests=16,
)


def list_resident_modules(entries: Sequence[str]) -> list[Path]:
    """List runtime and Entry modules in compilation order."""
    return [
        *(RUNTIME / name for name in RESIDENT_SOURCES if name.endswith(".f90")),
        *(Path(entry) / "shared_interface.f90" for entry in entries),
    ]


def list_prepared_fortran(prepared: PreparedProject) -> list[Path]:
    """List runtime modules, Entry interfaces and host sources."""
    return [
        *list_resident_modules(prepared["entries"]),
        *(Path(row["resident"]) for row in prepared["sources"]),
    ]


def find_fortran_compiler():
    return shutil.which("gfortran-15") or shutil.which("gfortran")


def require_fortran():
    """Skip tests requiring GNU Fortran when it is unavailable."""
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("GNU Fortran is required for preprocessing")

    return fortran


def _resolve_sources(
    directory: Path, texts: Mapping[str, str | Path] | Sequence[Path]
) -> tuple[Path, ...]:
    """Use checked-in sources in place and write generated texts by name."""
    if isinstance(texts, Mapping):
        return tuple(
            resolve_source(text, directory / name)
            for name, text in texts.items()
        )
    return tuple(texts)


class PreparedSource(NamedTuple):
    """The prepared project and one resident source text."""

    project: PreparedProject
    text: str


class PreparedSources(NamedTuple):
    """The prepared project and its resident source texts by file name."""

    project: PreparedProject
    texts: dict[str, str]

    def select_source(self, name: str) -> PreparedSource:
        """Keep the project and the resident text of the named file."""
        return PreparedSource(self.project, self.texts[name])


def prepare_sources(
    directory: Path,
    texts: Mapping[str, str | Path] | Sequence[Path],
    routines: tuple[str, ...] | Selection,
    *,
    fortran=None,
    project_options=None,
    output="prepared",
    **selection,
) -> PreparedSources:
    """Prepare selected routines and read each source from its resident path."""
    directory.mkdir(parents=True, exist_ok=True)
    project = ResidentProject(
        _resolve_sources(directory, texts),
        routines
        if isinstance(routines, Selection)
        else Selection(routines, **selection),
        **(project_options or {}),
    )
    prepared = prepare(
        project, directory / output, fortran=fortran or require_fortran()
    )
    paths = (Path(source["resident"]) for source in prepared["sources"])
    return PreparedSources(
        prepared, {path.name: path.read_text() for path in paths}
    )


def check_prepared_fortran(tmp_path, prepared, *, preprocess=False):
    """Compile the prepared host source with its runtime and interfaces."""
    subprocess.run(
        [
            require_fortran(),
            *(["-cpp"] if preprocess else []),
            "-fsyntax-only",
            "-ffree-line-length-none",
            *list_prepared_fortran(prepared),
        ],
        cwd=tmp_path,
        check=True,
    )


class Run(NamedTuple):
    """What a program printed, and the trace of its runtime."""

    output: str
    trace: list[str]


class Runs(NamedTuple):
    """The runs of a program and of its native twin."""

    # With the trace of the runtime.
    device: Run

    native: Run


# The variable with the order in which the host backend runs the threads of a
# launch: "forward", "reverse" or "shuffle:SEED".
# Other programs ignore it.
THREAD_ORDER = "FORT_TEST_THREAD_ORDER"


def list_thread_orders() -> tuple[str, str]:
    """
    List the order of one run, and another for a second run.

    Forward order would hide a dependence that the compiler missed.
    Reversed order breaks every dependence of a later iteration on an earlier
    one, and shuffled order also those the other way round.
    """
    order = os.environ.get(THREAD_ORDER)
    return (order, order) if order else ("reverse", "shuffle:567")


def run_program(
    binary: Path,
    *arguments,
    cwd: Path | None = None,
    threads: int = 2,
    order: str | None = None,
    **variables,
) -> Run:
    """
    Run a binary with only the requested FORT_* settings.

    ``order`` is that of ``THREAD_ORDER``, by default the first of
    ``list_thread_orders``.
    """
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    environment[THREAD_ORDER] = order or list_thread_orders()[0]
    environment.update(variables)
    result = subprocess.run(
        [str(binary), *map(str, arguments)],
        cwd=cwd or binary.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return Run(result.stdout, result.stderr.splitlines())


class FieldRun(NamedTuple):
    """What one run wrote to standard output, its trace and field.bin."""

    output: str
    trace: list[str]
    field: bytes


def run_field(binary, directory, *arguments, **variables) -> FieldRun:
    """Run on four threads and read the field from a fresh directory."""
    directory.mkdir()
    run = run_program(binary, *arguments, cwd=directory, threads=4, **variables)
    return FieldRun(
        run.output, run.trace, (directory / "field.bin").read_bytes()
    )


class BuiltPrograms(NamedTuple):
    """The prepared project and its binaries by program name."""

    project: PreparedProject
    binaries: dict[str, Path]


def build_programs(
    directory: Path,
    builder,
    sources: Mapping[str, str | Path] | Sequence[Path],
    programs: Mapping[str, str | Path],
    routines: tuple[str, ...] | Selection,
    *,
    name: str | None = None,
    fortran_options=FORTRAN_OPTIONS,
    native=True,
    **selection,
) -> BuiltPrograms:
    """Build named programs from one preparation, with optional native twins."""
    directory.mkdir(parents=True, exist_ok=True)
    modules = _resolve_sources(directory, sources)
    mains = {
        key: resolve_source(text, directory / f"{key}.f90")
        for key, text in programs.items()
    }
    prepared, _ = prepare_sources(
        directory,
        (*modules, *mains.values()),
        routines,
        fortran=builder.get_fortran(),
        **selection,
    )
    binaries = builder(
        prepared,
        directory / "built",
        name=name or next(iter(mains)),
        programs=mains,
        fortran_options=fortran_options,
        native=native,
    )
    return BuiltPrograms(prepared, binaries)


def build_and_run(
    directory,
    builder,
    module_text,
    program_text,
    *routines,
    fortran_options=FORTRAN_OPTIONS,
) -> Runs:
    """Build and run one program with tracing and its native twin."""
    _, binaries = build_programs(
        directory,
        builder,
        {"module.f90": module_text},
        {"program": program_text},
        routines,
        fortran_options=fortran_options,
    )
    return run_twins(binaries, "program")


def run_twins(binaries, name, directory=None) -> Runs:
    """Trace a program and run its native twin in the chosen directory."""
    return Runs(
        run_program(binaries[name], FORT_RUNTIME_TRACE="1", cwd=directory),
        run_program(binaries[name + "-native"], cwd=directory),
    )


class _EntryFiles(NamedTuple):
    """The relative path of one Entry and its generated files."""

    directory: Path
    files: dict[Path, bytes]


def _read_entry_files(prepared: PreparedProject, directory: Path):
    """Keep Entry hashes and files, normalizing the preparation path."""
    root = directory / "prepared"
    return [
        _EntryFiles(
            Path(entry).relative_to(root),
            {
                file.relative_to(entry): file.read_bytes().replace(
                    bytes(root), b"<prepared>"
                )
                for file in Path(entry).rglob("*")
                if file.is_file()
            },
        )
        for entry in prepared["entries"]
    ]


def _list_program_findings(prepared: PreparedProject, name: str):
    """Compare the findings for this program, independent of its name."""
    return [
        {
            key: value
            for key, value in finding.items()
            if key not in {"source", "id"}
        }
        | {"routine": "$program"}
        for finding in prepared["audit"]
        if finding["routine"] == f"$program::{name}"
    ]


class ProgramPart(NamedTuple):
    """A preparation of its own in a build with others, and its program."""

    prepared: PreparedProject
    main: Path


class GroupedProgram(NamedTuple):
    """A program that shares its CUDA build with others."""

    # Its modules by file name.
    modules: Mapping[str, Path | str]

    text: Path | str
    routines: tuple[str, ...]


def build_grouped(
    builder,
    key: str,
    programs: Mapping[str, GroupedProgram],
    name: str,
    *,
    joint: bool,
) -> BuiltPrograms:
    """
    Build the programs of a group once for all workers.

    Return the preparation of the program ``name`` and the binaries built.
    ``joint`` prepares the programs as one application. A Nest can then stay
    on the host because of another program, so test that the preparation is the
    one that each program gets alone.

    Where the group does not build, only the program ``name`` is built. The
    test of a faulty program then fails, and those of the others do not.
    """
    try:
        group = _build_once(builder, key, programs, joint)
    except RuntimeError:
        alone = {name: programs[name]}
        group = _build_once(builder, f"{key}-{name}", alone, joint)
    return BuiltPrograms(
        json.loads(Path(group["prepared"][name]).read_text()),
        {program: Path(path) for program, path in group["binaries"].items()},
    )


class _BuiltGroup(TypedDict):
    """Paths of the programs of a group, as JSON holds them."""

    # The record of each program's preparation.
    prepared: dict[str, str]

    binaries: dict[str, str]


def _build_once(
    builder, key: str, programs: Mapping[str, GroupedProgram], joint: bool
) -> _BuiltGroup:
    """
    Build programs once for all workers.

    Raises RuntimeError for each worker that asks where the build failed.
    """

    def fill(directory: Path) -> None:
        build = _build_jointly if joint else _build_apart
        try:
            built = build(directory, builder, key, programs)
        except Exception as error:
            # Workers that ask later must not build the same fault again.
            (directory / "error").write_text(f"{type(error).__name__}: {error}")
        else:
            (directory / "built.json").write_text(json.dumps(built))

    entry = fill_cache_entry(builder.cache, key, fill)
    if (entry / "error").exists():
        raise RuntimeError((entry / "error").read_text())
    return json.loads((entry / "built.json").read_text())


def _build_jointly(
    directory: Path, builder, key: str, programs: Mapping[str, GroupedProgram]
) -> _BuiltGroup:
    """Prepare the programs of a group as one application and build it."""
    modules: dict[str, Path | str] = {}
    routines: dict[str, None] = {}
    for program in programs.values():
        modules |= program.modules
        routines |= dict.fromkeys(program.routines)

    _, binaries = build_programs(
        directory,
        builder,
        modules,
        {name: program.text for name, program in programs.items()},
        tuple(routines),
        name=key,
    )
    record = str(directory / "prepared/prepared.json")
    return {
        "prepared": dict.fromkeys(programs, record),
        "binaries": {name: str(path) for name, path in binaries.items()},
    }


def _build_apart(
    directory: Path, builder, key: str, programs: Mapping[str, GroupedProgram]
) -> _BuiltGroup:
    """Prepare each program of a group alone, and build all in one project."""
    parts: dict[str, ProgramPart] = {}
    for name, program in programs.items():
        folder = directory / name
        folder.mkdir()
        main = resolve_source(program.text, folder / f"{name}.f90")
        prepared, _ = prepare_sources(
            folder,
            (*_resolve_sources(folder, program.modules), main),
            program.routines,
            fortran=builder.get_fortran(),
        )
        parts[name] = ProgramPart(prepared, main)

    binaries = builder.build_parts(parts, directory / "built", name=key)
    return {
        "prepared": {
            name: str(directory / name / "prepared/prepared.json")
            for name in programs
        },
        "binaries": {name: str(path) for name, path in binaries.items()},
    }


class ProgramGroup(NamedTuple):
    """Programs that share modules and a selection in a CUDA build."""

    module: Path | str
    routines: tuple[str, ...]
    programs: Mapping[str, Path | str]

    # Generated sources can all start with the same PROGRAM statement.
    original_name: str | None = None

    # More sources with modules, by file name.
    beside: Mapping[str, Path | str] = MappingProxyType({})

    def name_programs(self) -> Mapping[str, Path | str]:
        """Give generated programs distinct names for the shared preparation."""
        if self.original_name is None:
            return self.programs
        return {
            name: text.replace(
                f"program {self.original_name}", f"program {name}", 1
            )
            if isinstance(text, str)
            else text
            for name, text in self.programs.items()
        }

    def check_preparation(self, directory: Path) -> None:
        """Check each grouped program against a separate preparation."""
        sources = {
            f"{name}.f90": text for name, text in self.name_programs().items()
        }
        module = {"module.f90": self.module, **self.beside}
        grouped, texts = prepare_sources(
            directory, {**module, **sources}, self.routines
        )
        entries = _read_entry_files(grouped, directory)
        module_file = (
            self.module.name if isinstance(self.module, Path) else "module.f90"
        )
        for name, program in self.programs.items():
            alone = directory / name
            single, original = prepare_sources(
                alone, {**module, "program.f90": program}, self.routines
            )
            assert entries == _read_entry_files(single, alone), name
            assert texts[module_file] == original[module_file], name
            assert grouped["selection"] == single["selection"], name
            original_name = self.original_name or name
            if isinstance(program, Path):
                assert texts[program.name] == original[program.name], name
            else:
                restored = (
                    texts[f"{name}.f90"]
                    .replace(f"program {name}", f"program {original_name}", 1)
                    .replace(f"origin='{name}.f90::", "origin='program.f90::")
                )
                assert restored == original["program.f90"], name
            assert _list_program_findings(
                grouped, name
            ) == _list_program_findings(single, original_name), name

    def build(self, builder, key: str, name: str) -> BuiltPrograms:
        """Build the program ``name`` together with the others."""
        programs = {
            program: GroupedProgram(
                {"module.f90": self.module, **self.beside},
                text,
                self.routines,
            )
            for program, text in self.name_programs().items()
        }
        return build_grouped(builder, key, programs, name, joint=True)


def count_events(trace: Sequence[str], *kinds: str) -> int:
    """Count complete event names at the start of runtime trace lines."""
    prefixes = tuple(f"FORT_SCOPED {kind} " for kind in kinds)
    return sum(line.startswith(prefixes) for line in trace)


def count_launches(trace: Sequence[str]) -> int:
    """Count kernel launches."""
    return count_events(trace, "launch")


def check_queue_modes(
    binaries,
    name,
    directory,
    *arguments,
    launches: int,
    check_trace: Callable[[Sequence[str]], None] | None = None,
) -> str:
    """Compare native output with both queue modes and verify launches."""
    native = run_program(binaries[name + "-native"], *arguments, cwd=directory)
    for queue, order in zip(("0", "1"), list_thread_orders(), strict=True):
        device = run_program(
            binaries[name],
            *arguments,
            cwd=directory,
            order=order,
            FORT_SCOPE_GRAPH_QUEUE=queue,
            FORT_RUNTIME_TRACE="1",
        )
        modes = f"with FORT_SCOPE_GRAPH_QUEUE={queue} {THREAD_ORDER}={order}"
        assert device.output == native.output, (
            f"Other output than native {modes}",
            device.trace[-40:],
        )
        assert count_launches(device.trace) == launches, (
            modes,
            device.trace[-40:],
        )
        if check_trace is not None:
            check_trace(device.trace)
    return native.output


class CheckedProgram(NamedTuple):
    """The prepared project of a program, and what the program prints."""

    project: PreparedProject
    output: str


def check_program(
    directory: Path,
    builder,
    sources: Mapping[str, str | Path] | Sequence[Path],
    program: str | Path,
    routines: tuple[str, ...] | Selection,
    *arguments,
    launches: int,
    check_trace: Callable[[Sequence[str]], None] | None = None,
) -> CheckedProgram:
    """
    Build a program with its **Entries** and compare its runs with native.

    With the fixture ``host_builder`` as ``builder``, it needs no GPU.
    """
    prepared, binaries = build_programs(
        directory, builder, sources, {"main": program}, routines
    )
    output = check_queue_modes(
        binaries,
        "main",
        directory,
        *arguments,
        launches=launches,
        check_trace=check_trace,
    )
    return CheckedProgram(prepared, output)


def fit_lines(text: str, margin: int) -> str:
    """Indent lines that go into a `dedent` string behind its margin."""
    return indent(text, " " * margin).strip()


def run_before_and_after(
    tmp_path, source, main: str | Path, rewritten, flags: Sequence[str] = ()
):
    """Return the words printed before and after a rewrite."""
    return [
        run_fortran_program(tmp_path / name, [text], flags, main=main).split()
        for name, text in (("before", source), ("after", rewritten))
    ]


# A routine that can compare `name` with character constants.
_NAMED_SOURCE = dedent("""\
    module work
      implicit none
    contains
      subroutine step(a, b, name, n)
        integer, intent(in) :: n
        real, intent(inout) :: a(n,n), b(n,n)
        character(*), intent(in) :: name
        integer :: j
    {body}
      end subroutine
    end module
    """)


def write_if_action(action: str, *, block: bool) -> str:
    """Write what follows an IF condition for a logical or block IF."""
    if not block:
        return action
    return dedent(f"""\
        then
          {action}
        end if""")


def write_named_source(body: str) -> str:
    """Write the module `work` with `body` as the body of its routine."""
    return _NAMED_SOURCE.format(body=body)


def write_named_main(constant: str) -> str:
    """
    Write a program that prints what `work` assigns to `a`, first with
    `constant` as the name and then with another one.
    """
    return dedent(f"""\
        program main
          use work
          implicit none
          real :: a(2,2), b(2,2)
          b = reshape([3., 4., 5., 6.], [2, 2])
          a = 0
          call step(a, b, {constant}, 2)
          print '(4i4)', int(a)
          a = 0
          call step(a, b, 'other', 2)
          print '(4i4)', int(a)
        end program
        """)


def run_fortran_program(
    directory: Path,
    texts: Sequence[str],
    flags: Sequence[str] = (),
    *,
    main: str | Path | None = None,
    timeout: int | None = None,
) -> str:
    """
    Build the texts, in order, as one program with GNU Fortran, run it, and
    return what it prints.

    Compile a separate main program in place when given a checked-in path.
    ``directory`` is made for the build.
    """
    directory.mkdir()
    sources = [directory / "all.f90"]
    sources[0].write_text("".join(texts))
    if main is not None:
        sources.append(resolve_source(main, directory / "main.f90"))
    built = subprocess.run(
        [require_fortran(), *flags, *sources, "-o", "run"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run(
        ["./run"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    ).stdout


def read_compiler_report(directory: str | Path) -> dict[str, Any]:
    """
    Read the compiler report of an **Entry** of a preparation.

    `directory` is one that the preparation's result lists under `entries`.
    """
    return json.loads((Path(directory) / "compiler-report.json").read_text())


def read_compiler_reports(prepared: PreparedProject) -> list[dict[str, Any]]:
    """
    Read the compiler report of each **Entry** of a preparation, in the order of
    its result's `entries`.
    """
    return [read_compiler_report(entry) for entry in prepared["entries"]]


def read_execution_plans(prepared: PreparedProject) -> list[str]:
    """Read the execution plan of each **Entry** from its compiler report."""
    return [
        report["execution_plan"] for report in read_compiler_reports(prepared)
    ]


def read_routine_text(text: str, name: str) -> str:
    """Read the named routine from its header through its END statement."""
    try:
        start, end = find_routine_span(text, name)
    except ValueError:
        start, end = find_routine_span(text, name, kind="function")
    return text[start:end]


def read_entry_source(directory: str | Path) -> str:
    """
    Read the source that an **Entry** of a preparation was compiled from.

    `directory` is one that the preparation's result lists under `entries`.
    The source is the one that the entry's compiler report names, such as
    `.../prepared/extracted/fort_inline_c4dac517a7f2.f90`.
    Fails the test when the report names no source that exists.
    """
    # The directory of the source may hold others, and its file system decides
    # which of them it lists first.
    report = Path(directory) / "compiler-report.json"
    source = read_compiler_report(directory).get("scoped", {}).get("source")
    if source is None or not Path(source).is_file():
        pytest.fail(f"{report} names no source that exists: {source!r}")

    return Path(source).read_text()


def count_build_jobs() -> int:
    """
    Count the compiler processes one build runs at a time.

    The test workers of a run share the CPUs: with 12 CPUs and 4 workers, 3.
    """
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    return max(1, (os.cpu_count() or 1) // workers)


def require_cuda_toolchain() -> Toolchain:
    """
    Find the CUDA, C++ and Fortran compilers and the device's architecture.

    Skips the test that lacks one.
    """
    nvcc, host, fortran = (
        shutil.which("nvcc"),
        shutil.which("g++-14") or shutil.which("g++"),
        find_fortran_compiler(),
    )
    if (
        nvcc is None
        or host is None
        or fortran is None
        or not shutil.which("cmake")
        or not shutil.which("ninja")
    ):
        pytest.skip("CUDA, Fortran, CMake and Ninja are required")

    capability = detect_compute_capability()
    if capability is None:
        pytest.skip("CUDA device unavailable")

    return Toolchain.resolve(
        nvcc=nvcc,
        cxx=host,
        fortran=fortran,
        architecture=capability,
    )


RELAX = Path(__file__).resolve().parent / "apps/relax/relax.f90"


# The solver selects both its main program and its external routine.
RELAX_SELECTION = Selection(
    ("$program::relax", "$external::damp"), minimum_nests=12
)
