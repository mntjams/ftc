"""
PROTOTYPE of #567, not for merging: run generated Entries without nvcc or a GPU.

    python prototypes/host_entries/run.py OUTPUT [--device]

It links each program's Entries with the reference backend of the runtime, all
built by g++, and compares what the program prints with the native program.
Then it breaks a dependence, a Host access and a reduction on purpose and says
which runs notice. `--device` also builds and runs with nvcc.
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from compiler.resident.build import (  # noqa: E402
    RESIDENT,
    Executable,
    Library,
    Toolchain,
    build_project,
    list_resident_sources,
)
from compiler.resident.project import (  # noqa: E402
    ResidentProject,
    Selection,
    prepare,
)
from compiler.runtime import RESIDENT_SOURCES  # noqa: E402
from compiler.tests.resident_application_support import (  # noqa: E402
    RELAX,
    RELAX_SELECTION,
)
from compiler.tests.source_paths import RESIDENT as SOURCES  # noqa: E402
from compiler.tests.test_construct_reductions import write_sums  # noqa: E402
from compiler.tests.test_resident_automatic_arrays import (  # noqa: E402
    TRANSPORT,
)

RUNTIME = ROOT / "compiler/runtime"
SHIM = Path(__file__).parent / "shim"
FORTRAN = "gfortran-15"
CXX = "g++-14"
HOST = ["-ffp-contract=off", "-fopenmp"]
WORKERS = 3


class Program(NamedTuple):
    module: str
    main: Path
    routines: tuple[str, ...] | Selection
    arguments: tuple[str, ...] = ()


class Edit(NamedTuple):
    # "module" and "native" are the module before preparing, for both programs
    # or the native one alone. "*.f90" and "*.cu" are generated files.
    files: str

    # A regular expression, and what takes its place.
    old: str
    new: str


class Fault(NamedTuple):
    """What breaks a program as a fault of the compiler would."""

    program: str
    edits: tuple[Edit, ...]


PROGRAMS = {
    "nest": Program(
        TRANSPORT.read_text(),
        SOURCES / "transport/advecting.f90",
        ("transport::advect", "transport::take"),
    ),
    "reduction": Program(
        write_sums(), SOURCES / "diffusion/sums.f90", ("m::step",)
    ),
    "host_access": Program(
        "",
        RELAX,
        RELAX_SELECTION,
        # On the default grid, the cell that the host sets stays zero.
        ("16", "40"),
    ),
    "index": Program(
        (SOURCES / "host_writes/handed/handed.f90").read_text(),
        Path(__file__).with_name("handing_once.f90"),
        ("walls::shift", "walls::fill"),
    ),
}


FAULTS = {
    "dependence: iterations of a parallel loop read each other's results": Fault(
        "nest",
        (
            # Only the native program is told of the recurrence, as if the
            # compiler had missed it.
            Edit(
                "module", r"do i = lbound\(s, 1\),", "do i = lbound(s, 1) + 1,"
            ),
            Edit("native", r"s\(i,k\) = s\(i,k\)", "s(i,k) = s(i-1,k)"),
            Edit(
                "*.cu",
                r"(\] = \(fort_v\d+_s\[F_IDX\(\(\(fort_v\d+_i) - ",
                r"\1 - 1 - ",
            ),
        ),
    ),
    "dependence: result of the Index check ignored": Fault(
        "index",
        (
            Edit(
                "*.f90", "fort_distinct = fort_answer", "fort_distinct = .true."
            ),
        ),
    ),
    "Host access: array that the host reads not brought back": Fault(
        "host_access",
        (
            Edit(
                "*.f90",
                r"if \(fort_host2\) call resident%observe\(\[ &\n[^\n]*\n"
                r"(\s*if \(fort_host1\) call resident%host_takes[^\n]*\n[^\n]*\n\s*u\(n, n\))",
                r"\1",
            ),
        ),
    ),
    "Host access: array that the host changes not taken": Fault(
        "host_access",
        (
            Edit(
                "*.f90",
                r"if \(fort_host1\) call resident%host_takes\(\[ &\n[^\n]*\n(\s*u\(n, n\))",
                r"\1",
            ),
        ),
    ),
    "Host access: partial results not brought back": Fault(
        "reduction",
        (Edit("*.f90", r"call resident%observe\(fort_observed\)", "continue"),),
    ),
    "reduction: last partial result left out": Fault(
        "reduction",
        (
            Edit(
                "*.f90",
                r"(fort_red1_slot = 1, fort_red1_last)(\n\s*s = s)",
                r"\1 - 1\2",
            ),
        ),
    ),
    "reduction: threads share one accumulator": Fault(
        "reduction",
        (
            Edit(
                "*.cu",
                r"(?<!static )double (fort_v\d+_fort_red\d_a1);",
                r"static double \1;",
            ),
        ),
    ),
    "kernel gets the address of the host's copy": Fault(
        "index",
        (
            Edit(
                "*.cu",
                r"(fort_graph_0_values\.value_\d+ = fort_v\d+_\w+)_device;",
                r"\1;",
            ),
        ),
    ),
    "kernel runs one iteration too many": Fault(
        "index",
        (
            Edit(
                "*.cu",
                r"while \(fort_internal_point < fort_internal_total\)",
                "while (fort_internal_point <= fort_internal_total)",
            ),
        ),
    ),
}

# The ways to run on the host: the compiler flags and the environment.
MODES = {
    # The entries' own CPU path, which they take where the device has no room.
    "CPU path": ([], {"FORT_SCOPE_TEST_FAIL_ALLOC": "1"}),
    "forward": ([], {"HOST_ORDER": "forward"}),
    "reverse": ([], {"HOST_ORDER": "reverse"}),
    "shuffle": ([], {"HOST_ORDER": "shuffle"}),
    "tsan": (["-fsanitize=thread", "-g"], {"HOST_ORDER": "parallel"}),
    "asan": (["-fsanitize=address", "-g"], {"HOST_ORDER": "forward"}),
}


def run(command, directory: Path, **environment: str):
    result = subprocess.run(
        [str(word) for word in command],
        cwd=directory,
        env={**os.environ, "OMP_NUM_THREADS": "2", **environment},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    return result


def run_program(name: str, program: Path, directory: Path, **environment: str):
    """Run a program; its output includes the field that it writes."""
    field = directory / "field.bin"
    field.unlink(missing_ok=True)
    command = [program, *PROGRAMS[name].arguments]
    result = run(command, directory, **environment)
    if field.exists():
        result.stdout += sha256(field.read_bytes()).hexdigest()
    return result


def check(command, directory: Path) -> None:
    result = run(command, directory)
    if result.returncode:
        raise RuntimeError(f"{command}\n{result.stdout}{result.stderr}")


# The reference backend declines launches. This one runs the kernel, which is a
# host function here (see host_cuda::Packed), as the CUDA backend submits it.
DECLINE = """\
    static void launch(Context &, const LaunchBatch &, Prepare) {
        // Decline before reserving buffers or submitting uploads.
        throw Error(FORT_SCOPE_RESOURCE,"CUDA launches unavailable in the CPU reference backend");
    }
"""
RUN = """\
    static void launch(Context &c, const LaunchBatch &tasks, Prepare prepare) {
        prepare();
        seal_uploads(c);
        const fort_scope_trace_state_v1 unknown{};
        for (const auto *task : tasks) {
            const auto &kernel=task->kernel;
            using Host = void (*)(void *const *, const uint32_t *, const uint32_t *);
            reinterpret_cast<Host>(const_cast<void *>(kernel.function))(kernel.arguments,kernel.grid,kernel.block);
            ++c.stats.launches; ++c.stats.direct_kernels; mark_context_pending(c);
            trace(c,"launch",nullptr,0,task->provenance ? task->provenance.get() : &unknown);
        }
        ++c.stats.direct_submissions;
    }
"""


def build_runtime(directory: Path, flags: list[str]) -> Path:
    """Compile the runtime with its reference backend, once for all."""
    directory.mkdir(parents=True)
    for name in RESIDENT_SOURCES:
        source = RUNTIME / name
        if source.suffix == ".cu":
            text = source.read_text()
            assert DECLINE in text
            source = directory / name
            source.write_text(text.replace(DECLINE, RUN))
            compiler = [CXX, "-std=c++17", "-DFORT_SCOPE_CPU_TEST"]
            compiler += ["-I", RUNTIME, "-x", "c++"]
        else:
            compiler = [FORTRAN, "-ffree-line-length-none"]
        check(
            [
                *(*compiler, "-O2", *HOST),
                *(flags if source.suffix == ".cu" else ()),
                *("-c", source, "-o", source.stem + ".o"),
            ],
            directory,
        )
    return directory


def build_host(
    prepared, directory: Path, runtime: Path, flags: list[str]
) -> Path:
    """Build a prepared program with g++ in place of nvcc."""
    directory.mkdir(parents=True)
    objects = []
    for number, source in enumerate(
        [
            *(
                Path(entry) / "shared_interface.f90"
                for entry in prepared["entries"]
            ),
            *(Path(entry) / "shared_entry.cu" for entry in prepared["entries"]),
            *(Path(row["resident"]) for row in prepared["sources"]),
        ]
    ):
        target = directory / f"{number}.o"
        objects.append(target)
        if source.suffix == ".cu":
            # kernel<<<grid, block, 0, stream>>>(...) is no C++.
            text = re.sub(
                r"(\w+)<<<(.*?)>>>\(",
                r"host_cuda::launch(\1, \2)(",
                source.read_text(),
                flags=re.S,
            )
            # A queued launch gets its arguments behind pointers.
            text = re.sub(
                r"(kernel\.function = reinterpret_cast<const void \*>\()(\w+)\)",
                r"\1&host_cuda::Packed<&\2>::run)",
                text,
            )
            copy = directory / f"{number}.cpp"
            copy.write_text(text)
            check(
                [
                    *(CXX, "-std=c++17", "-O1", *HOST, *flags),
                    *("-I", SHIM, "-I", source.parent, "-I", RUNTIME),
                    *("-c", copy, "-o", target),
                ],
                directory,
            )
        else:
            check(
                [
                    *(FORTRAN, "-cpp", "-ffree-line-length-none", "-O3"),
                    # Instrumented Fortran would round sums in another order.
                    *(*HOST, "-I", runtime, "-c", source, "-o", target),
                ],
                directory,
            )
    program = directory / "program"
    check(
        [
            *(FORTRAN, *HOST, *flags, *objects),
            *sorted(runtime.glob("*.o")),
            *("-lstdc++", "-lpthread", "-o", program),
        ],
        directory,
    )
    return program


def edit_text(fault: Fault | None, files: str, text: str) -> str:
    for edit in fault.edits if fault else ():
        if edit.files == files:
            text = re.sub(edit.old, edit.new, text, flags=re.S)
    return text


def prepare_program(name: str, directory: Path, fault: Fault | None = None):
    program = PROGRAMS[name]
    directory.mkdir(parents=True)
    module = directory / "module.f90"
    module.write_text(edit_text(fault, "module", program.module))
    selection = program.routines
    if not isinstance(selection, Selection):
        selection = Selection(selection)
    prepared = prepare(
        ResidentProject(
            (*([module] if program.module else []), program.main), selection
        ),
        directory / "prepared",
        fortran=FORTRAN,
    )
    for suffix, folder in (("*.f90", "sources"), ("*.cu", "entries")):
        paths = list((directory / "prepared" / folder).rglob(suffix))
        texts = [path.read_text() for path in paths]
        edited = [edit_text(fault, suffix, text) for text in texts]
        for path, text in zip(paths, edited, strict=True):
            path.write_text(text)
        if fault and any(edit.files == suffix for edit in fault.edits):
            assert texts != edited, fault

    # The native program is built from what the preparation did not see.
    module.write_text(edit_text(fault, "native", module.read_text()))
    return prepared


def build_native(name: str, directory: Path) -> Path:
    check(
        [
            *(FORTRAN, "-O3", *HOST, "-ffree-line-length-none"),
            *(directory / "module.f90", PROGRAMS[name].main, "-o", "native"),
        ],
        directory,
    )
    return directory / "native"


def build_device(prepared, name: str, directory: Path, cache: Path) -> Path:
    main = PROGRAMS[name].main.resolve()
    resident = {
        Path(row["original"]).resolve(): Path(row["resident"])
        for row in prepared["sources"]
    }
    directory.mkdir(parents=True)
    output = build_project(
        directory,
        "device",
        [
            Library(
                RESIDENT,
                tuple(list_resident_sources(prepared, programs=[main])),
                link=("CUDA::cudart",),
            )
        ],
        [Executable("program", resident[main], RESIDENT)],
        toolchain=Toolchain.resolve(
            fortran=FORTRAN, cxx=CXX, nvcc="nvcc", architecture="86"
        ),
        jobs=2,
        cache=cache,
        definitions=(),
        fortran_options=("-O3", "-fopenmp", "-ffree-line-length-none"),
        strict_fp=True,
        include_directories=(),
    )
    return output / "program"


def describe(result, native: str) -> str:
    errors = result.stderr or result.stdout
    if found := re.search(
        r"(ThreadSanitizer: data race|AddressSanitizer: [\w-]+)", errors
    ):
        return found[1]
    if result.returncode:
        found = re.search(r"Resident runtime failed: .*?\)", errors)
        return "stops: " + (
            found[0] if found else f"exit status {result.returncode}"
        )
    launches = sum(
        line.startswith("FORT_SCOPED launch ") for line in errors.splitlines()
    )
    same = "same" if result.stdout == native else "**differs**"
    return f"{same} ({launches})"


def try_host(
    name: str, prepared, native: str, folder: Path, runtimes
) -> list[str]:
    """Run a program in every mode."""
    cells, programs = [], {}
    for mode, (flags, environment) in MODES.items():
        key = " ".join(flags)
        if key not in programs:
            programs[key] = build_host(
                prepared,
                folder / f"host-{mode}".replace(" ", "-"),
                runtimes[key],
                flags,
            )
        result = run_program(
            name,
            programs[key],
            folder,
            FORT_RUNTIME_TRACE="1",
            OMP_NUM_THREADS="1",
            ASAN_OPTIONS="detect_leaks=0",
            # libgfortran's own locks
            TSAN_OPTIONS="detect_deadlocks=0",
            **environment,
        )
        cells.append(describe(result, native))
    return cells


def read_cpu_time() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", action="store_true")
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    shutil.rmtree(output, ignore_errors=True)

    start = read_cpu_time()
    runtimes = {"": build_runtime(output / "runtime", [])}
    print(
        f"runtime library: {read_cpu_time() - start:.1f} s CPU with g++", end=""
    )
    if arguments.device:
        start = read_cpu_time()
        prepared = prepare_program("index", output / "warm")
        build_device(
            prepared, "index", output / "warm/device", output / "cache"
        )
        print(
            f", {read_cpu_time() - start:.1f} s with nvcc and one program",
            end="",
        )
    print()

    # One at a time, for the times.
    print("\n| Program | g++ build | g++ run | nvcc build | nvcc run |")
    print("| --- | --- | --- | --- | --- |")
    for name in PROGRAMS:
        folder = output / "timed" / name
        prepared = prepare_program(name, folder)
        start = read_cpu_time()
        program = build_host(prepared, folder / "host", runtimes[""], [])
        times = [read_cpu_time() - start]
        start = read_cpu_time()
        run_program(name, program, folder)
        times.append(read_cpu_time() - start)
        if arguments.device:
            start = read_cpu_time()
            program = build_device(
                prepared, name, folder / "device", output / "cache"
            )
            times.append(read_cpu_time() - start)
            start = read_cpu_time()
            run_program(name, program, folder)
            times.append(read_cpu_time() - start)
        print(
            f"| {name} | " + " | ".join(f"{t:.1f} s" for t in times) + " |",
            flush=True,
        )

    with ThreadPoolExecutor(WORKERS) as pool:
        flavors = {
            " ".join(flags): flags for flags, _ in MODES.values() if flags
        }
        built = pool.map(
            lambda item: build_runtime(
                output / f"runtime{item[0]}".replace(" ", ""), item[1]
            ),
            flavors.items(),
        )
        runtimes |= dict(zip(flavors, built, strict=True))

        # Preparations run one after another, as fparser has one state.
        cases = {f"none: {name}": (name, None) for name in PROGRAMS}
        cases |= {
            title: (fault.program, fault) for title, fault in FAULTS.items()
        }
        prepared = {}
        for number, (title, (name, fault)) in enumerate(cases.items()):
            folder = output / f"case-{number}"
            prepared[title] = (
                name,
                folder,
                prepare_program(name, folder, fault),
            )

        def try_case(title: str) -> str:
            name, folder, project = prepared[title]
            native = run_program(
                name, build_native(name, folder), folder, OMP_NUM_THREADS="1"
            ).stdout
            cells = try_host(name, project, native, folder, runtimes)
            if arguments.device:
                try:
                    program = build_device(
                        project, name, folder / "device", output / "cache"
                    )
                except RuntimeError as error:
                    cells.append(f"no build: {error}"[:60])
                else:
                    cells.append(
                        describe(
                            run_program(
                                name, program, folder, FORT_RUNTIME_TRACE="1"
                            ),
                            native,
                        )
                    )
            return f"| {title} | " + " | ".join(cells) + " |"

        heads = [*MODES, *(["device"] if arguments.device else [])]
        print("\n| Fault | " + " | ".join(heads) + " |")
        print("| --- |" + " --- |" * len(heads))
        for row in pool.map(try_case, prepared):
            print(row, flush=True)


if __name__ == "__main__":
    main()
