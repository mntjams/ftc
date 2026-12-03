"""Build a prepared resident application and its native control with CMake.

The generated project compiles the application twice: once from the original
sources, and once from the prepared sources together with the compiled
entries and the residency runtime. Both use the compiler's numerical build
options, so their arithmetic differs only by where it runs.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, TypedDict

from compiler.emission.numerical_contract import CUDA_OPTIONS, HOST_OPTIONS
from compiler.resident.files import write_record
from compiler.runtime import RESIDENT_SOURCES

if TYPE_CHECKING:
    # Only a type: importing it would load the whole preparation with the build.
    from compiler.resident.project import PreparedProject

FAST_CUDA_OPTIONS = (
    "--fmad=true",
    "--ftz=false",
    "--prec-div=false",
    "--prec-sqrt=false",
)
HIDDEN_OPTIONS = (
    "CFLAGS",
    "CXXFLAGS",
    "CUDAFLAGS",
    "FFLAGS",
    "FCFLAGS",
    "F90FLAGS",
    "LDFLAGS",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
)
ENTRY_SOURCES = ("shared_interface.f90", "shared_entry.cu")
# The options a Fortran source is compiled with where the application names none, and those of C sources.
FORTRAN_OPTIONS = ("-O3", "-fopenmp", "-ffree-line-length-none", "-g")
C_OPTIONS = ("-O3", "-fopenmp", "-g")
# Seconds CMake may take to configure a build, and to compile it: guards against a step that hangs. Configuring
# ELMM takes about 25 s on a workstation and once took more than 240 s on a shared node.
CONFIGURE_TIMEOUT, COMPILE_TIMEOUT = 1200, 2400
# The object libraries of a build and where it lands.
NATIVE, RESIDENT, OUTPUT = "native", "resident", "build"
# What of a directory is no source of a build.
_NOT_SOURCES = ("__pycache__", "*.o", "*.mod", "*.py")
_NO_SOURCE_OPTIONS: Mapping[Path, Sequence[str]] = MappingProxyType({})


@dataclass(frozen=True)
class ObjectLibrary:
    """Sources compiled together into one set of objects and Fortran modules.

    ``fortran_options`` and ``c_options``, where given, take the place of the project's for these sources and
    for the main programs linked with them, and ``link_options`` are what linking these programs adds: for a
    library that is compiled as another build system compiles it.
    """

    name: str
    sources: tuple[Path, ...]
    link: tuple[str, ...] = ()
    fortran_options: tuple[str, ...] | None = None
    c_options: tuple[str, ...] | None = None
    link_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Executable:
    """A main program linked against one object library."""

    name: str
    source: Path
    library: str


def cmake_path(path: Path) -> str:
    value = str(path.resolve())
    if any(
        character in value for character in ('"', ";", "\n", "\r", "$", "\\")
    ):
        raise ValueError("Unsupported CMake path: " + value)
    return '"' + value + '"'


def cmake_lists(
    name: str,
    libraries: Sequence[ObjectLibrary],
    executables: Iterable[Executable],
    *,
    include_directories: Iterable[Path] = (),
    definitions: Sequence[str] = (),
    fortran_options: Sequence[str] = FORTRAN_OPTIONS,
    c_options: Sequence[str] = C_OPTIONS,
    prologue: Iterable[str] = (),
    source_options: Mapping[Path, Sequence[str]] = _NO_SOURCE_OPTIONS,
    strict_fp: bool = True,
) -> str:
    """The text of a CMake project for the given object libraries and executables.

    ``prologue`` lines come before the targets, for dependencies the
    application brings (``find_library``, ``add_subdirectory``, interface
    targets named in a library's ``link``). ``source_options`` maps a source to
    compile options that apply to that file only. Fortran sources are
    preprocessed; when ``strict_fp`` is true (default), every language gets the
    compiler's strict numerical options.
    """
    host_options = HOST_OPTIONS if strict_fp else ()
    cuda_options = CUDA_OPTIONS if strict_fp else FAST_CUDA_OPTIONS
    host_cmake = (";" + ";".join(host_options)) if host_options else ""
    host_xcompiler = ("," + ",".join(host_options)) if host_options else ""
    host_space = (" " + " ".join(host_options)) if host_options else ""
    lines = [
        "cmake_minimum_required(VERSION 3.24)",
        f"project({name} LANGUAGES C CXX Fortran CUDA)",
        "set(CMAKE_EXPORT_COMPILE_COMMANDS ON)",
        "find_package(CUDAToolkit REQUIRED)",
        "find_package(OpenMP REQUIRED)",
        *prologue,
    ]
    includes = " ".join(cmake_path(path) for path in include_directories)
    # A program that is its application's only source has no library beside it.
    empty = {library.name for library in libraries if not library.sources}

    for lib in libraries:
        if lib.name in empty:
            continue
        target = lib.name + "_objects"
        modules = "${CMAKE_BINARY_DIR}/" + lib.name + "-modules"
        lines += [
            f"add_library({target} OBJECT\n  "
            + "\n  ".join(cmake_path(path) for path in lib.sources)
            + "\n)",
            f'file(MAKE_DIRECTORY "{modules}")',
            f'set_target_properties({target} PROPERTIES Fortran_MODULE_DIRECTORY "{modules}")',
            f'target_include_directories({target} PUBLIC "{modules}" {includes})',
        ]
        if definitions:
            lines.append(
                f"target_compile_definitions({target} PRIVATE {' '.join(definitions)})"
            )
        of_fortran = (
            fortran_options
            if lib.fortran_options is None
            else lib.fortran_options
        )
        of_c = c_options if lib.c_options is None else lib.c_options
        lines += [
            f"target_compile_options({target} PRIVATE "
            f'"$<$<COMPILE_LANGUAGE:Fortran>:-cpp;{";".join(of_fortran)}{host_cmake}>" '
            f'"$<$<COMPILE_LANGUAGE:C,CXX>:{";".join(of_c)}{host_cmake}>" '
            f'"$<$<COMPILE_LANGUAGE:CUDA>:-O3;-std=c++17;{";".join(cuda_options)};'
            f'-Xcompiler=-fPIC,-fopenmp{host_xcompiler}>" )',
            f"target_link_libraries({target} PUBLIC OpenMP::OpenMP_Fortran {' '.join(lib.link)})",
        ]

    for source, options in source_options.items():
        lines.append(
            f'set_source_files_properties({cmake_path(source)} PROPERTIES COMPILE_OPTIONS "'
            + ";".join(options)
            + '")'
        )

    by_name = {library.name: library for library in libraries}
    for executable in executables:
        lines += [
            f"add_executable({executable.name} {cmake_path(executable.source)})"
        ]
        if executable.library in empty:
            extra_link = " ".join(by_name[executable.library].link)
            lines += [
                f"target_link_libraries({executable.name} PRIVATE OpenMP::OpenMP_Fortran"
                + (f" {extra_link}" if extra_link else "")
                + ")"
            ]
            if includes:
                lines.append(
                    f"target_include_directories({executable.name} PRIVATE {includes})"
                )
        else:
            lines += [
                f"target_link_libraries({executable.name} PRIVATE {executable.library}_objects)"
            ]
        library = by_name[executable.library]
        of_fortran = (
            fortran_options
            if library.fortran_options is None
            else library.fortran_options
        )
        lines += [
            f"target_compile_options({executable.name} PRIVATE -cpp {' '.join(of_fortran)}{host_space})"
        ]
        if library.link_options:
            lines.append(
                f"target_link_options({executable.name} PRIVATE {' '.join(library.link_options)})"
            )
        if definitions:
            lines.append(
                f"target_compile_definitions({executable.name} PRIVATE {' '.join(definitions)})"
            )
        lines.append(
            f"set_target_properties({executable.name} PROPERTIES LINKER_LANGUAGE Fortran)"
        )
    return "\n".join(lines) + "\n"


def _hashes(root: Path) -> dict[str, str]:
    """The digest of every source file under a directory, by its path there."""
    return {
        str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and not any(
            fnmatchcase(part, pattern)
            for part in path.relative_to(root).parts
            for pattern in _NOT_SOURCES
        )
    }


def snapshot_directory(source: Path, target: Path) -> Path:
    """Copy a source directory into the build, or check an earlier copy is still what the source holds."""
    if target.exists():
        if _hashes(source) != _hashes(target):
            raise ValueError(
                "Build dependency changed; prepare a fresh build: "
                + str(source)
            )
    else:
        shutil.copytree(
            source, target, ignore=shutil.ignore_patterns(*_NOT_SOURCES)
        )
    return target


class _Receipt(TypedDict):
    """What ``run_logged`` writes beside a build step's log."""

    argv: list[str]
    cwd: str
    status: str
    returncode: NotRequired[int]
    error: NotRequired[str]
    seconds: NotRequired[float]


def run_logged(
    argv: Iterable[str | Path], directory: Path, label: str, *, timeout: float
) -> None:
    """Run one build step in its own process group, with its output in ``<label>.log``."""
    record: _Receipt = {
        "argv": [str(item) for item in argv],
        "cwd": str(directory),
        "status": "running",
    }
    receipt, log = (
        directory / (label + "-command.json"),
        directory / (label + ".log"),
    )
    write_record(receipt, record)
    start, process = time.monotonic(), None
    try:
        with log.open("w") as stream:
            process = subprocess.Popen(
                record["argv"],
                cwd=directory,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Where the step stopped tells a slow machine from a hang.
                lines = [
                    line
                    for line in log.read_text(errors="replace").splitlines()
                    if line.strip()
                ]
                last = f"; its last line: {lines[-1].strip()}" if lines else ""
                raise RuntimeError(
                    f"{label} took more than {timeout:g} seconds; inspect {log}{last}"
                ) from None
        record.update(
            returncode=returncode,
            status="passed" if returncode == 0 else "failed",
        )
        if returncode:
            raise RuntimeError(f"{label} failed; inspect {log}")
    except BaseException as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        record["seconds"] = time.monotonic() - start
        write_record(receipt, record)


def compiler_path(tool: str) -> Path:
    """The absolute path of the compiler ``tool``, a path or a name a shell would look up on ``PATH``.

    Symbolic links are kept, so that a wrapper such as ccache is still called by the name it dispatches on.
    """
    found = shutil.which(tool)
    if found is None:
        raise FileNotFoundError(f"No such compiler: {tool}")
    return Path(found).absolute()


def configure_and_compile(
    directory: Path,
    *,
    fortran: str,
    cxx: str,
    nvcc: str,
    architecture: str,
    jobs: int = 2,
    configure_timeout: float = CONFIGURE_TIMEOUT,
    compile_timeout: float = COMPILE_TIMEOUT,
) -> Path:
    """Run CMake on ``directory/CMakeLists.txt`` and build into ``directory/build``."""
    if jobs < 1:
        raise ValueError("Build jobs must be positive")
    for key in HIDDEN_OPTIONS:
        if os.environ.get(key):
            raise ValueError(
                "Hidden compiler options are not supported: " + key
            )
    directory = directory.resolve()
    output = directory / OUTPUT
    fortran_path, cxx_path, nvcc_path = (
        compiler_path(tool) for tool in (fortran, cxx, nvcc)
    )
    run_logged(
        [
            "cmake",
            "-S",
            directory,
            "-B",
            output,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_Fortran_COMPILER={fortran_path}",
            f"-DCMAKE_CXX_COMPILER={cxx_path}",
            f"-DCMAKE_CUDA_COMPILER={nvcc_path}",
            f"-DCMAKE_CUDA_HOST_COMPILER={cxx_path}",
            f"-DCMAKE_CUDA_ARCHITECTURES={architecture}",
        ],
        directory,
        "configure",
        timeout=configure_timeout,
    )
    run_logged(
        ["cmake", "--build", output, "--parallel", str(jobs)],
        directory,
        "compile",
        timeout=compile_timeout,
    )
    return output


def resident_sources(
    prepared: PreparedProject,
    runtime: Path,
    *,
    programs: Iterable[str | Path] = (),
) -> list[Path]:
    """The sources of the resident object library: prepared sources, runtime and compiled entries."""
    programs = {str(Path(path).resolve()) for path in programs}
    sources = [
        Path(item["resident"])
        for item in prepared["sources"]
        if item["original"] is None
        or str(Path(item["original"]).resolve()) not in programs
    ]
    sources += [runtime / name for name in RESIDENT_SOURCES]
    for entry in prepared["entries"]:
        sources += [Path(entry) / name for name in ENTRY_SOURCES]
    return sources


def build(
    prepared: PreparedProject,
    directory: Path,
    *,
    name: str,
    programs: Mapping[str, Path],
    fortran: str,
    cxx: str,
    nvcc: str,
    architecture: str,
    jobs: int = 2,
    native: bool = True,
    fortran_options: Sequence[str] = FORTRAN_OPTIONS,
    strict_fp: bool = True,
) -> dict[str, Path]:
    """Build the prepared application into ``directory/build``.

    ``programs`` maps an executable name to the original source of its main
    program, which must be one of the project's sources. Each program is built
    resident under that name and, with ``native``, from the original sources as
    ``<name>-native``. Returns the paths of the executables by name.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    runtime = snapshot_directory(
        Path(__file__).resolve().parents[1] / "runtime", directory / "runtime"
    )
    known = {
        str(Path(item["original"]).resolve()): Path(item["resident"])
        for item in prepared["sources"]
        if item["original"] is not None
    }
    mains = {
        target: str(source.resolve()) for target, source in programs.items()
    }
    missing = [source for source in mains.values() if source not in known]
    if missing:
        raise ValueError(
            "Program sources are not project sources: " + ", ".join(missing)
        )
    libraries = [
        ObjectLibrary(
            RESIDENT,
            tuple(resident_sources(prepared, runtime, programs=mains.values())),
            link=("CUDA::cudart",),
        )
    ]
    executables = [
        Executable(target, known[source], RESIDENT)
        for target, source in mains.items()
    ]
    if native:
        libraries.append(
            ObjectLibrary(
                NATIVE,
                tuple(
                    Path(path) for path in known if path not in mains.values()
                ),
            )
        )
        executables += [
            Executable(target + "-native", Path(source), NATIVE)
            for target, source in mains.items()
        ]
    include = sorted({Path(path).parent for path in known}) + [runtime]
    (directory / "CMakeLists.txt").write_text(
        cmake_lists(
            name,
            libraries,
            executables,
            include_directories=include,
            definitions=tuple(prepared["defines"]),
            fortran_options=fortran_options,
            strict_fp=strict_fp,
        )
    )
    output = configure_and_compile(
        directory,
        fortran=fortran,
        cxx=cxx,
        nvcc=nvcc,
        architecture=architecture,
        jobs=jobs,
    )
    return {
        executable.name: output / executable.name for executable in executables
    }
