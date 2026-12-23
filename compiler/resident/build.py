"""
Build a prepared resident application and its native control with CMake.

The generated project compiles the application twice: once from the original
sources, and once from the prepared sources together with the compiled
entries, linked with the **Runtime library**. Both use the compiler's numerical
build options, so their arithmetic differs only by where it runs.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from hashlib import sha256
from pathlib import Path
from textwrap import dedent
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, TypedDict

from compiler.emission.numerical_contract import CUDA_OPTIONS, HOST_OPTIONS
from compiler.resident.files import read_identity, write_record
from compiler.runtime import RESIDENT_SOURCES

if TYPE_CHECKING:
    # Only a type: importing it would load the whole preparation with the build.
    from compiler.resident.project import PreparedProject

# The numerical options of CUDA sources in a build that is not strict.
FAST_CUDA_OPTIONS = (
    "--fmad=true",
    "--ftz=false",
    "--prec-div=false",
    "--prec-sqrt=false",
)

# The environment variables through which a compiler would get options that the
# build does not name; a build refuses to run with one of them set.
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

# The sources of a compiled entry, in its directory.
ENTRY_SOURCES = ("shared_interface.f90", "shared_entry.cu")

# The options a Fortran source is compiled with where the application names
# none, and those of C and C++ sources.
FORTRAN_OPTIONS = ("-O3", "-fopenmp", "-ffree-line-length-none", "-g")
C_OPTIONS = ("-O3", "-fopenmp", "-g")

# Seconds CMake may take to configure a build, and to compile it: guards against
# a step that hangs.
# Configuring ELMM takes about 25 s on a workstation and once took more than
# 240 s on a shared node.
CONFIGURE_TIMEOUT, COMPILE_TIMEOUT = 1200, 2400

# The object libraries of a build and where it lands.
NATIVE, RESIDENT, OUTPUT = "native", "resident", "build"

# The folder of the runtime's sources beside this package, and of their copy in
# a build.
RUNTIME_FOLDER = "runtime"
_RUNTIME_SOURCE = Path(__file__).resolve().parents[1] / RUNTIME_FOLDER

# The **Runtime library**: the name of its project and library, the target that
# imports it into an application's project, and its directory in a build
# without a **Build cache**.
RUNTIME_PROJECT, RUNTIME_TARGET, RUNTIME_DIRECTORY = (
    "runtime",
    "resident_runtime",
    "runtime-library",
)

# The languages the runtime's objects need at link time.
RUNTIME_LANGUAGES = "CXX;CUDA;Fortran"

# The empty project that a **Build cache** configures once for each toolchain,
# whose compiler checks the runtime library's configure starts from.
TOOLCHAIN_PROJECT = "toolchain"

# Seconds a compiler may take to print its version, for a **Build cache** key,
# or to look for headers.
PROBE_TIMEOUT = 60

# What of a directory is no source of a build.
_NOT_SOURCES = ("__pycache__", "*.o", "*.mod", "*.py")

# The ``source_options`` of a project in which no source has options of its own.
_NO_SOURCE_OPTIONS: Mapping[Path, Sequence[str]] = MappingProxyType({})


@dataclass(frozen=True)
class Toolchain:
    """The compilers by absolute path and the CUDA architecture of a build."""

    fortran: Path
    cxx: Path
    nvcc: Path
    architecture: str

    @classmethod
    def resolve(
        cls, *, fortran: str, cxx: str, nvcc: str, architecture: str
    ) -> Toolchain:
        """
        Find the compilers by name on PATH or by a given path.

        Keep symbolic links so wrappers such as ccache see the name they
        dispatch on. A missing compiler raises FileNotFoundError.
        """

        def find_compiler_path(tool: str) -> Path:
            found = shutil.which(tool)
            if found is None:
                raise FileNotFoundError(f"No such compiler: {tool}")
            return Path(found).absolute()

        return cls(
            fortran=find_compiler_path(fortran),
            cxx=find_compiler_path(cxx),
            nvcc=find_compiler_path(nvcc),
            architecture=architecture,
        )

    def list_missing_cxx_headers(self, headers: Iterable[str]) -> list[str]:
        """
        List the headers that the C++ compiler does not find.

        It searches the system's directories and ``CPATH``, as in a build.

        For ``CGAL/version.h`` it preprocesses:

            #if !__has_include(<CGAL/version.h>)
            "CGAL/version.h"
            #endif
        """
        names = list(headers)
        source = "".join(
            dedent(f"""\
                #if !__has_include(<{name}>)
                "{name}"
                #endif
                """)
            for name in names
        )
        result = subprocess.run(
            [str(self.cxx), "-E", "-P", "-x", "c++", "-"],
            input=source,
            capture_output=True,
            text=True,
            check=False,
            timeout=PROBE_TIMEOUT,
        )
        if result.returncode:
            raise RuntimeError(
                f"{self.cxx} could not look for headers: {result.stderr.strip()}"
            )

        missing = result.stdout.splitlines()
        return [name for name in names if f'"{name}"' in missing]


@dataclass(frozen=True)
class Library:
    """
    Sources compiled together into one set of objects and Fortran modules.

    ``fortran_options`` and ``c_options``, where given, take the place of the
    project's for these sources and for the main programs linked with them, and
    ``link_options`` are what linking these programs adds: for a library that is
    compiled as another build system compiles it.
    """

    name: str
    sources: tuple[Path, ...]

    # What the objects are linked with, as CMake names it: targets or libraries.
    link: tuple[str, ...] = ()

    fortran_options: tuple[str, ...] | None = None
    c_options: tuple[str, ...] | None = None
    link_options: tuple[str, ...] = ()

    # Whether the objects go into a static library, which other projects link.
    static: bool = False


@dataclass(frozen=True)
class RuntimeLibrary:
    """The **Runtime library** as an application's build links it."""

    target: str

    # CMake lines that import the target before the application's libraries.
    prologue: tuple[str, ...]

    # Build directory supplying the application's initial compiler checks.
    checks_from: Path


@dataclass(frozen=True)
class Executable:
    """A main program linked against one object library."""

    name: str
    source: Path

    # The name of its ``Library``.
    library: str


def write_cmake_path(path: Path) -> str:
    """
    Write a path as a CMake file names it: absolute, in double quotes.

    Raises ValueError for a path with a character that CMake would not take as
    it is.
    """
    value = str(path.resolve())
    if any(
        character in value for character in ('"', ";", "\n", "\r", "$", "\\")
    ):
        raise ValueError("Unsupported CMake path: " + value)
    return '"' + value + '"'


def write_cmake_lists(
    name: str,
    libraries: Sequence[Library],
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
    """
    Write a CMake project for object or static libraries and executables.

    ``prologue`` lines come before the targets, for dependencies the
    application brings (``find_library``, ``add_subdirectory``, interface
    targets named in a library's ``link``). ``source_options`` maps a source to
    compile options that apply to that file only. Fortran sources are
    preprocessed; when ``strict_fp`` is true (default), every language gets the
    compiler's strict numerical options.

    For a library ``native`` of ``/src/a.f90`` and an executable ``app`` of
    ``/src/main.f90``, with dots for the lines of the properties and options:

        cmake_minimum_required(VERSION 3.24)
        project(app LANGUAGES C CXX Fortran CUDA)
        ...
        add_library(native_objects OBJECT
          "/src/a.f90"
        )
        ...
        add_executable(app "/src/main.f90")
        target_link_libraries(app PRIVATE native_objects)
        ...
    """
    host_options = HOST_OPTIONS if strict_fp else ()
    cuda_options = CUDA_OPTIONS if strict_fp else FAST_CUDA_OPTIONS

    # The host options as they follow other options in a CMake list, in the
    # list of ``-Xcompiler`` and among the words of a command.
    host_cmake = (";" + ";".join(host_options)) if host_options else ""
    host_xcompiler = ("," + ",".join(host_options)) if host_options else ""
    host_space = (" " + " ".join(host_options)) if host_options else ""

    # Every project starts with the same languages and packages, so that one
    # project's configure can start from another's (`configure_and_compile`).
    lines = [
        "cmake_minimum_required(VERSION 3.24)",
        f"project({name} LANGUAGES C CXX Fortran CUDA)",
        "set(CMAKE_EXPORT_COMPILE_COMMANDS ON)",
        # By default, CMake searches PATH for missing CUDA libraries on
        # each configure.
        # OpenMP and the application's libraries may need PATH.
        "if(DEFINED CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH)",
        '  set(_ftc_find_env "${CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH}")',
        "endif()",
        "set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)",
        "find_package(CUDAToolkit REQUIRED)",
        "if(DEFINED _ftc_find_env)",
        '  set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH "${_ftc_find_env}")',
        "  unset(_ftc_find_env)",
        "else()",
        "  unset(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH)",
        "endif()",
        "find_package(OpenMP REQUIRED)",
        *prologue,
    ]
    includes = " ".join(write_cmake_path(path) for path in include_directories)

    # A program that is its application's only source has no library beside it.
    empty = {library.name for library in libraries if not library.sources}

    for lib in libraries:
        if lib.name in empty:
            continue

        target = lib.name + "_objects"
        modules = "${CMAKE_BINARY_DIR}/" + lib.name + "-modules"
        kind = "STATIC" if lib.static else "OBJECT"
        lines += [
            f"add_library({target} {kind}\n  "
            + "\n  ".join(write_cmake_path(path) for path in lib.sources)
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
            f'set_source_files_properties({write_cmake_path(source)} PROPERTIES COMPILE_OPTIONS "'
            + ";".join(options)
            + '")'
        )

    by_name = {library.name: library for library in libraries}
    for executable in executables:
        lines += [
            f"add_executable({executable.name} {write_cmake_path(executable.source)})"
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


def _hash_sources(root: Path) -> dict[str, str]:
    """
    Hash every source file under a directory.

    Returns the digest of each file by its path in the directory. What
    ``_NOT_SOURCES`` names is left out.
    """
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
    """
    Copy a source directory into the build and return the copy, ``target``.

    Where ``target`` exists, it is an earlier copy: nothing is copied, and a
    copy that is no longer what the source holds is an error.
    """
    if target.exists():
        if _hash_sources(source) != _hash_sources(target):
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
    """
    Run one build step in its own process group.

    What it prints goes to ``<label>.log`` in ``directory``, and its command,
    status and time to ``<label>-command.json``. Raises RuntimeError where the
    step fails or takes more than ``timeout`` seconds. The process group is
    killed when the step is over, however it ends.
    """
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


def copy_compiler_checks(configured: Path, output: Path) -> None:
    """
    Start the build directory ``output`` from the checks of ``configured``.

    ``configured`` is the build directory of a project that the same CMake
    configured with the same compilers and the same first lines, as
    ``write_cmake_lists`` writes them. Its CMake cache, without the entries of
    its own project (those that name its directories, ``CMAKE_PROJECT_*`` and
    ``<project>_*``), and its ``CMakeFiles/<version>/*.cmake`` let CMake skip
    identifying the compilers and finding OpenMP again. Does nothing where
    ``output`` was configured before.
    """
    if (output / "CMakeCache.txt").exists():
        return

    # CMake writes the directories as resolved.
    configured = configured.resolve()
    text = (configured / "CMakeCache.txt").read_text()
    name = re.search(r"^CMAKE_PROJECT_NAME:\w+=(.*)$", text, re.MULTILINE)
    own = ("CMAKE_PROJECT_",) + ((name.group(1) + "_",) if name else ())

    # An entry goes with the `//` lines of its description above it: CMake
    # takes the line after them for the entry.
    project = str(configured.parent)
    lines: list[str] = []
    description: list[str] = []
    for line in text.splitlines():
        if line.startswith("//"):
            description.append(line)
            continue

        if project not in line and not line.startswith(own):
            lines += description + [line]
        description = []

    for path in (configured / "CMakeFiles").glob("[0-9]*/*.cmake"):
        target = output / path.relative_to(configured)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    (output / "CMakeCache.txt").write_text("\n".join(lines) + "\n")


def fill_cache_entry(
    cache: Path, key: str, fill: Callable[[Path], None]
) -> Path:
    """
    Return the directory of ``key`` in the **Build cache** ``cache``.

    The first process to ask for ``key`` calls ``fill`` with the empty
    directory, and processes that ask meanwhile wait for it. A fill that fails
    leaves the key for the next process to fill.
    """
    cache.mkdir(parents=True, exist_ok=True)
    entry, done = cache / key, cache / (key + ".done")
    with (cache / (key + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not done.exists():
            shutil.rmtree(entry, ignore_errors=True)
            entry.mkdir()
            fill(entry)
            done.touch()
    return entry


def identify_tool(path: Path) -> str:
    """
    Identify the program at ``path``, for a **Build cache** key.

    Gives its path, the size and time of the file a link leads to, so that an
    upgrade in place is a new tool, and what ``--version`` prints, which names
    the compiler behind a wrapper such as ccache.
    """
    status = path.resolve().stat()
    version = subprocess.run(
        [str(path), "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=PROBE_TIMEOUT,
    ).stdout
    return f"{path}:{status.st_size}:{status.st_mtime_ns}:{version}"


def identify_toolchain(toolchain: Toolchain) -> dict[str, object]:
    """
    Identify what configuring a project depends on, for a **Build cache** key.

    It is the configure command and each program it runs: CMake, the compilers
    and the C compiler, which CMake finds itself (``CC``, else ``cc``).
    Variables that reach a compiler outside its command line, such as
    ``CPATH``, are not part of it.
    """
    programs = [
        shutil.which(name) for name in ("cmake", os.environ.get("CC") or "cc")
    ]
    compilers = [toolchain.fortran, toolchain.cxx, toolchain.nvcc]
    return {
        "programs": [
            identify_tool(Path(program))
            for program in (*programs, *compilers)
            if program is not None
        ],
        "configure": write_configure_command(
            Path("/project"), toolchain=toolchain
        ),
    }


def write_digest(key: object) -> str:
    """Write a short digest of a **Build cache** key, which JSON can write."""
    return sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def configure_toolchain(
    cache: Path,
    identity: dict[str, object],
    *,
    toolchain: Toolchain,
) -> Path:
    """
    Configure an empty project once for each toolchain in the **Build cache**.

    ``identity`` is what ``identify_toolchain`` gives for the compilers. Returns
    the project's build directory, whose compiler checks other configures start
    from (``copy_compiler_checks``).
    """
    text = write_cmake_lists(TOOLCHAIN_PROJECT, [], [])

    def fill(directory: Path) -> None:
        (directory / "CMakeLists.txt").write_text(text)
        configure_and_compile(directory, toolchain=toolchain)

    name = TOOLCHAIN_PROJECT + "-" + write_digest({**identity, "project": text})
    return fill_cache_entry(cache, name, fill) / OUTPUT


def build_runtime_library(
    directory: Path,
    *,
    cache: Path | None,
    toolchain: Toolchain,
    jobs: int,
    fortran_options: Sequence[str],
    definitions: Sequence[str],
    strict_fp: bool,
    source: Path = _RUNTIME_SOURCE,
) -> RuntimeLibrary:
    """
    Compile the **Runtime library** with an application's options.

    With a **Build cache** ``cache``, it is compiled once for each key there:
    the runtime's sources, the toolchain (``identify_toolchain``) and the text
    of the library's project, which holds every compile option; its configure
    starts from the toolchain's (``configure_toolchain``). Without one, it is
    compiled in ``directory/runtime-library``.
    """

    def write_project(runtime: Path) -> str:
        return write_cmake_lists(
            RUNTIME_PROJECT,
            [
                Library(
                    RUNTIME_PROJECT,
                    tuple(runtime / name for name in RESIDENT_SOURCES),
                    link=("CUDA::cudart",),
                    static=True,
                )
            ],
            [],
            include_directories=(runtime,),
            definitions=definitions,
            fortran_options=fortran_options,
            strict_fp=strict_fp,
        )

    def fill(library: Path, checks_from: Path | None = None) -> None:
        runtime = snapshot_directory(source, library / RUNTIME_FOLDER)
        (library / "CMakeLists.txt").write_text(write_project(runtime))
        configure_and_compile(
            library,
            toolchain=toolchain,
            jobs=jobs,
            checks_from=checks_from,
        )

    if cache is None:
        library = directory / RUNTIME_DIRECTORY
        library.mkdir(parents=True, exist_ok=True)
        fill(library)
    else:
        cache = cache.resolve()
        identity = identify_toolchain(toolchain)
        checks = configure_toolchain(cache, identity, toolchain=toolchain)

        # The project as it would be for a runtime at `/runtime`: its
        # directory depends on the key.
        key = {
            "sources": _hash_sources(source),
            "toolchain": identity,
            "project": write_project(Path("/runtime")),
        }
        library = fill_cache_entry(
            cache,
            RUNTIME_PROJECT + "-" + write_digest(key),
            lambda library: fill(library, checks),
        )

    output = library / OUTPUT
    return RuntimeLibrary(
        target=RUNTIME_TARGET,
        prologue=write_runtime_import(output),
        checks_from=output,
    )


def write_runtime_import(output: Path) -> tuple[str, ...]:
    """
    Import the **Runtime library** from its build directory as resident_runtime.

    The link names OpenMP after the archive so that a linker with
    ``--as-needed`` keeps it when only the runtime calls it.
    """
    archive = output / f"lib{RUNTIME_PROJECT}_objects.a"
    modules = output / (RUNTIME_PROJECT + "-modules")
    properties = {
        "IMPORTED_LOCATION": write_cmake_path(archive),
        "IMPORTED_LINK_INTERFACE_LANGUAGES": f'"{RUNTIME_LANGUAGES}"',
        "INTERFACE_INCLUDE_DIRECTORIES": write_cmake_path(modules),
        "INTERFACE_LINK_LIBRARIES": '"CUDA::cudart;OpenMP::OpenMP_Fortran"',
    }
    return (
        f"add_library({RUNTIME_TARGET} STATIC IMPORTED)",
        f"set_target_properties({RUNTIME_TARGET} PROPERTIES\n  "
        + "\n  ".join(f"{name} {value}" for name, value in properties.items())
        + "\n)",
    )


def write_configure_command(
    directory: Path, *, toolchain: Toolchain
) -> list[str]:
    """
    Write the command that configures ``directory`` into its build.

    The compilers are as ``configure_and_compile`` takes them.
    """
    return [
        "cmake",
        "-S",
        str(directory),
        "-B",
        str(directory / OUTPUT),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_Fortran_COMPILER={toolchain.fortran}",
        f"-DCMAKE_CXX_COMPILER={toolchain.cxx}",
        f"-DCMAKE_CUDA_COMPILER={toolchain.nvcc}",
        f"-DCMAKE_CUDA_HOST_COMPILER={toolchain.cxx}",
        f"-DCMAKE_CUDA_ARCHITECTURES={toolchain.architecture}",
    ]


def configure_and_compile(
    directory: Path,
    *,
    toolchain: Toolchain,
    jobs: int = 2,
    checks_from: Path | None = None,
    configure_timeout: float = CONFIGURE_TIMEOUT,
    compile_timeout: float = COMPILE_TIMEOUT,
) -> Path:
    """
    Configure and compile ``directory/CMakeLists.txt`` with CMake.

    Returns the build directory, ``directory/build``. A configure starts from
    the compiler checks of the build directory ``checks_from``, where given (see
    ``copy_compiler_checks``). Raises ValueError where the environment sets one
    of ``HIDDEN_OPTIONS``.
    """
    if jobs < 1:
        raise ValueError("Build jobs must be positive")

    for key in HIDDEN_OPTIONS:
        if os.environ.get(key):
            raise ValueError(
                "Hidden compiler options are not supported: " + key
            )

    directory = directory.resolve()
    output = directory / OUTPUT
    command = write_configure_command(directory, toolchain=toolchain)
    if checks_from is not None:
        output.mkdir(parents=True, exist_ok=True)
        copy_compiler_checks(checks_from, output)

    run_logged(
        command,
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


def list_resident_sources(
    prepared: PreparedProject,
    *,
    programs: Iterable[str | Path] = (),
) -> list[Path]:
    """
    List the sources of the resident object library.

    They are the prepared sources and those of the compiled entries; the
    runtime's come linked, as the **Runtime library**. The prepared sources of
    ``programs``, the originals of the main programs, are left out: each
    executable compiles its own.
    """
    programs = {str(Path(path).resolve()) for path in programs}
    sources = [
        Path(item["resident"])
        for item in prepared["sources"]
        if str(Path(item["original"]).resolve()) not in programs
    ]
    for entry in prepared["entries"]:
        sources += [Path(entry) / name for name in ENTRY_SOURCES]
    return sources


def build_project(
    directory: Path,
    name: str,
    libraries: Sequence[Library],
    executables: Sequence[Executable],
    *,
    toolchain: Toolchain,
    jobs: int,
    cache: Path | None,
    definitions: Sequence[str],
    fortran_options: Sequence[str],
    strict_fp: bool,
    include_directories: Iterable[Path],
    gpu_link: Sequence[str] = (),
    prologue: Iterable[str] = (),
    source_options: Mapping[Path, Sequence[str]] = _NO_SOURCE_OPTIONS,
) -> Path:
    """
    Build the targets in ``directory/build`` and return that directory.

    Link the resident objects with the **Runtime library** before the
    application's additional GPU dependencies.
    """
    directory = directory.resolve()
    runtime = snapshot_directory(_RUNTIME_SOURCE, directory / RUNTIME_FOLDER)

    # Sources must stay unchanged while the runtime compiles too.
    sources = {path for lib in libraries for path in lib.sources}
    sources.update(executable.source for executable in executables)
    inputs = {path: read_identity(path)["sha256"] for path in sources}

    library = build_runtime_library(
        directory,
        source=runtime,
        cache=cache,
        toolchain=toolchain,
        jobs=jobs,
        fortran_options=fortran_options,
        definitions=definitions,
        strict_fp=strict_fp,
    )

    text = write_cmake_lists(
        name,
        [
            replace(lib, link=(*lib.link, library.target, *gpu_link))
            if lib.name == RESIDENT
            else lib
            for lib in libraries
        ],
        executables,
        include_directories=(*include_directories, runtime),
        definitions=definitions,
        fortran_options=fortran_options,
        prologue=(*library.prologue, *prologue),
        source_options=source_options,
        strict_fp=strict_fp,
    )
    (directory / "CMakeLists.txt").write_text(text)

    output = configure_and_compile(
        directory,
        toolchain=toolchain,
        jobs=jobs,
        checks_from=library.checks_from,
    )

    if any(
        read_identity(path)["sha256"] != digest
        for path, digest in inputs.items()
    ):
        raise ValueError("Build source changed during compilation")

    return output
