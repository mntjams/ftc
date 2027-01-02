"""
Build resident programs for the **Host backend**, which needs neither
nvcc nor a GPU.

g++ compiles the generated **Entries** with a stand-in for CUDA's header. The
reference runtime keeps the device copies in host memory of their own, and a
launch calls its kernel once for each of its threads.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from typing import Literal

from compiler.emission.numerical_contract import HOST_OPTIONS
from compiler.resident.build import FORTRAN_OPTIONS, fill_cache_entry
from compiler.resident.project import PreparedProject
from compiler.runtime import RESIDENT_SOURCES
from compiler.tests.native_support import compile_cxx_object
from compiler.tests.resident_application_support import ProgramPart
from compiler.tests.scoped_runtime_support import run_build
from compiler.tests.source_paths import ROOT, RUNTIME, SOURCES

BACKEND = SOURCES / "host_backend"

# The CPU path of an Entry runs on OpenMP threads, as in a CUDA build.
CXX_OPTIONS = ("-O1", "-fopenmp", *HOST_OPTIONS)

# A launch in a generated source: `kernel<<<grid, block, 0, stream>>>(`.
_LAUNCH = re.compile(r"(\w+)<<<(.*?)>>>\(", re.DOTALL)

# The address of a kernel in the description of a queued launch.
_ADDRESS = re.compile(r"reinterpret_cast<const void \*>\((\w+)\)")

# How a kernel stops the program, in the assembly language of the GPU.
_STOP = 'asm("trap;")'

# Barriers, shared memory and atomics, of CUDA and of g++.
_BETWEEN_THREADS = re.compile(
    r".*\b(__shared__|__sync\w+|__atomic\w+|atomic\w*|barrier)\b.*"
)


def write_host_source(text: str) -> str:
    """
    Write the CUDA source of an **Entry** for g++.

    A header cannot do all of it: `<<<` is no C++, and a kernel's address alone
    does not tell how to hand over its arguments.

        scale<<<blocks, 256, 0, stream>>>(a, n)
        reinterpret_cast<const void *>(scale)
        asm("trap;")

    becomes

        host_backend::configure(scale, blocks, 256, 0, stream)(a, n)
        reinterpret_cast<const void *>(&host_backend::Queued<&scale>::run)
        std::abort()

    Raises ValueError where a kernel's threads work together, as at a barrier:
    they run one after another here, which gives other results.
    """
    if found := _BETWEEN_THREADS.search(text):
        raise ValueError(
            f"The host backend runs the threads of a kernel one after another, "
            f"so a kernel with {found[1]} needs nvcc: {found[0].strip()}"
        )

    text = text.replace(_STOP, "std::abort()")
    text = _LAUNCH.sub(r"host_backend::configure(\1, \2)(", text)
    return _ADDRESS.sub(
        r"reinterpret_cast<const void *>(&host_backend::Queued<&\1>::run)", text
    )


@dataclass(frozen=True)
class HostBuilder:
    """
    Build resident programs with g++, where ``ResidentBuilder`` takes nvcc.

    Both are called alike. CMake is not needed, so ``name`` has no use here.
    """

    fortran: Path
    cxx: Path
    jobs: int

    # The folder of what the workers of a run share.
    shared: Path

    # What g++ builds into the Entries.
    # The other objects work with and without it.
    sanitizer: Literal["address", "thread"] | None = None

    def sanitize(self, sanitizer: Literal["address", "thread"]) -> HostBuilder:
        """
        Build programs that stop at a fault that the sanitizer finds.

        Under ThreadSanitizer, the threads of a launch run on four host
        threads. It finds iterations that depend on each other even where the
        output is right. AddressSanitizer finds an access outside an array.
        """
        return replace(self, sanitizer=sanitizer)

    @property
    def cache(self) -> Path:
        """Return the folder of ``build_grouped`` for this way to build."""
        return self.shared / (self.sanitizer or "plain")

    def get_fortran(self) -> str:
        """Return the compiler for preparing the project's sources."""
        return str(self.fortran)

    def __call__(
        self,
        prepared: PreparedProject,
        directory: Path,
        *,
        name: str,
        programs: Mapping[str, Path],
        native: bool = True,
        fortran_options: Sequence[str] = FORTRAN_OPTIONS,
    ) -> dict[str, Path]:
        """Build each program and, by default, its ``-native`` control."""
        directory.mkdir(parents=True)
        mains = {
            program: source.resolve() for program, source in programs.items()
        }
        sources = {
            Path(row["original"]).resolve(): Path(row["resident"])
            for row in prepared["sources"]
        }
        modules = [path for path in sources if path not in mains.values()]
        options = [
            *("-cpp", *fortran_options, *HOST_OPTIONS),
            *(f"-D{definition}" for definition in prepared["defines"]),
        ]
        runtime = self._build_runtime()
        entries = [Path(entry) for entry in prepared["entries"]]

        with ThreadPoolExecutor(self.jobs) as pool:
            resident = pool.submit(
                self._compile_fortran,
                [
                    *(entry / "shared_interface.f90" for entry in entries),
                    *(sources[path] for path in modules),
                    *(sources[main] for main in mains.values()),
                ],
                directory / "resident",
                [*options, f"-I{runtime}"],
            )
            control = pool.submit(
                self._compile_fortran,
                [*modules, *mains.values()] if native else [],
                directory / "native",
                options,
            )
            kernels = list(
                pool.map(
                    self._compile_entry,
                    entries,
                    (directory / f"entry-{number}" for number in count()),
                )
            )

        binaries = self._link(
            resident.result(),
            mains,
            directory,
            [
                *kernels,
                self._build_launcher(),
                *sorted(runtime.glob("*.o")),
                *([f"-fsanitize={self.sanitizer}"] if self.sanitizer else []),
                *("-lstdc++", "-lpthread"),
            ],
        )
        if native:
            binaries |= self._link(
                control.result(),
                {f"{program}-native": main for program, main in mains.items()},
                directory,
                [],
            )
        return binaries

    def build_parts(
        self, parts: Mapping[str, ProgramPart], directory: Path, *, name: str
    ) -> dict[str, Path]:
        """Build programs with a preparation each, and their controls."""
        binaries: dict[str, Path] = {}
        for program, part in parts.items():
            binaries |= self(
                part.prepared,
                directory / program,
                name=program,
                programs={program: part.main},
            )
        return binaries

    def _build_runtime(self) -> Path:
        """Compile the runtime once for all workers of a run."""

        def fill(directory: Path) -> None:
            compile_cxx_object(
                self.cxx,
                (RUNTIME / "scoped_runtime.cu").relative_to(ROOT),
                directory / "scoped_runtime.o",
                *CXX_OPTIONS,
                "-DFORT_SCOPE_CPU_TEST",
                "-DFORT_SCOPE_CPU_KERNELS",
                base=ROOT,
            )
            self._compile_fortran(
                [
                    RUNTIME / name
                    for name in RESIDENT_SOURCES
                    if name.endswith(".f90")
                ],
                directory,
                ["-O1", "-fopenmp", "-ffree-line-length-none"],
            )

        key = f"runtime-{self.fortran.name}"
        return fill_cache_entry(self.shared, key, fill)

    def _build_launcher(self) -> Path:
        """Compile what runs the threads of a launch, once as the runtime."""

        def fill(directory: Path) -> None:
            compile_cxx_object(
                self.cxx,
                (BACKEND / "threads.cpp").relative_to(ROOT),
                directory / "threads.o",
                *self._list_entry_options(),
                base=ROOT,
            )

        key = f"launcher-{self.sanitizer or 'plain'}"
        return fill_cache_entry(self.shared, key, fill) / "threads.o"

    def _list_entry_options(self) -> list[str]:
        """List the options of g++ for the **Entries** and their launches."""
        if self.sanitizer is None:
            return list(CXX_OPTIONS)
        return [*CXX_OPTIONS, f"-fsanitize={self.sanitizer}", "-g"]

    def _compile_entry(self, entry: Path, directory: Path) -> Path:
        """Compile the kernels and the host code of an **Entry**."""
        directory.mkdir()
        source = directory / "shared_entry.cpp"
        for name, target in (
            ("shared_entry.cu", source.name),
            # Functions that the kernels call.
            ("runtime.hpp", "runtime.hpp"),
        ):
            text = write_host_source((entry / name).read_text())
            (directory / target).write_text(text)
        (directory / "runtime").symlink_to(RUNTIME)
        (directory / "cuda").symlink_to(BACKEND)
        compile_cxx_object(
            self.cxx,
            Path(source.name),
            directory / "shared_entry.o",
            *self._list_entry_options(),
            *("-Iruntime", "-Icuda"),
            base=directory,
        )
        return directory / "shared_entry.o"

    def _compile_fortran(
        self, sources: Sequence[Path], directory: Path, options: Sequence[str]
    ) -> list[Path]:
        """Compile the sources in their order, with their modules."""
        directory.mkdir(exist_ok=True)
        objects = []
        for number, source in enumerate(sources):
            objects.append(directory / f"{number}-{source.stem}.o")
            run_build(
                [self.fortran, *options, "-c", source, "-o", objects[-1]],
                directory=directory,
            )
        return objects

    def _link(
        self,
        objects: Sequence[Path],
        mains: Mapping[str, Path],
        directory: Path,
        libraries: Sequence[Path | str],
    ) -> dict[str, Path]:
        """Link each program from the objects, which end with their mains."""
        shared = objects[: len(objects) - len(mains)]
        binaries = {}
        for main, program in zip(objects[len(shared) :], mains, strict=True):
            binaries[program] = directory / program
            run_build(
                [
                    *(self.fortran, "-fopenmp", main, *shared, *libraries),
                    *("-o", binaries[program]),
                ],
                directory=directory,
            )
        return binaries
