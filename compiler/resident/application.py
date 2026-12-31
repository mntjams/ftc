"""
Adapt an application to the resident build from a description of it in TOML.

The description names the source trees an application is built from, the sources
the compiler reads, the routines whose nests become entries, the edits that
connect the entries to the application's own code, and the build. ``prepare``
writes the resident sources; ``build`` compiles them with the application's
native control. ``python -m compiler.resident`` runs both.

A description (paths are relative to the file; ``input:path`` names a file
of an input tree)::

    # The CMake project.
    name = "ELMM"

    # What the compiler reads: files, or patterns of file names.
    sources = ["elmm:src/*.f90", ...]

    # What of the patterns' files is no source.
    exclude = ["elmm:src/*-inc.f90"]

    # The one of them that is the main program: in no library.
    program = "elmm:src/main.f90"

    # Modules that the application's own build generates (see below).
    generated = ["BuildInfo"]

    # Routines without a body in the sources that change only what they are
    # given (see below).
    outside_code = ["MPI_*"]

    # The only sources whose own arrays get the TARGET a binding needs;
    # without the key, those of every source.
    addressable = ["elmm:src/a.f90", ...]

    # A source tree, given as --input elmm=PATH.
    [inputs.elmm]

    # Where its pinned revision comes from.
    url = "https://..."

    # A git checkout of it, or of a descendant, is required.
    revision = "ddb426f..."

    # What of it the build snapshots; without, it is used in place.
    copy = ["src"]

    # Only files with these suffixes are copied.
    suffixes = [".f90", ".c"]

    # Files of these names are copied whatever their suffix.
    names = ["SConstruct"]

    # A git checkout of exactly ``revision``, without changes.
    clean = true

    # An archive, given as --input suite=FILE.
    [inputs.suite]
    url = "https://.../suite.tar.gz"

    # Its digest; it is unpacked, and ``copy`` copies out of it.
    sha256 = "..."

    # --variant dp; the first is the default.
    [variants.dp]
    defines = ["DPREC"]

    [selection]

    # The routines whose nests become entries.
    routines = ["Step", "Walls::*"]

    # Those whose statements take the place of their calls from them.
    inline = ["Halo"]

    # Those selected with all they call where their entries run.
    reach = ["Step"]

    # Those whose sums of reals may be summed in parts, in any order.
    reorder_sums = ["*"]

    # The number of source nests that entries must cover.
    minimum_nests = 131

    # Routines, selected as well, and what usually holds when they run.
    [[assume]]
    routines = ["Faces"]
    conditions = ["kind(west) == PERIODIC"]

    # One change of a source; who gets it is said below.
    [[edit]]

    # Edits of the preprocessed sources of the GPU build, before the
    # compiler's passes.
    [[rewrite]]

In the headers, ``[table]`` is one table (``[inputs.elmm]``: the table of the
input ``elmm``) and ``[[table]]`` one entry of a list: each ``[[edit]]`` adds
an edit, each ``[[executable]]`` an executable.

An application has two builds. The ``native`` one is the application as its
sources are, compiled for the host: the control. The ``gpu`` one is what the
compiler makes of them, with the selected nests as entries that run on
the device and keep their arrays there.

An ``[[assume]]`` table lists routines and conditions that are expected to hold
when they run. Each of the routines gets a specialization, a second body without
the IF branches the conditions decide. It tests the conditions in every call and
runs the specialization where they hold, and its body as written otherwise: a
run in which they do not hold is still right, and slower. What is refused, and
what the check assumes, is in ``compiler.resident.specialize``.

``outside_code`` names routines, by name or pattern, that the sources give no
body and that cannot change the application's variables but through their
arguments, such as the routines of an MPI library that a source declares by an
interface of its own. A call of one changes its arguments that its interface
does not give INTENT(IN) or VALUE, and they may keep what they are given. They
run a routine of the application only where a call of one of them hands it
that routine. Any other routine without a body in the sources may change
anything. The list also tells which names a module that no source holds brings
(see ``change_summaries.summarize_changes``).

A routine is named by its name alone (``Step``: the routine of that name in
whichever module it stands, or in the main program), an internal routine after
its host (``Step::inner``), and several by a pattern (``Walls::*``: the routines
of that module); see ``Selection`` for the qualified names these stand for, and
for ``inline``, ``reach``, ``reorder_sums`` and the assumed conditions. A
routine that ``reach`` names is selected with all it calls where its entries
run, wherever that stands, so that the list need not follow the application's
routines as they move, split and appear.

A pattern among the ``sources`` (``*``, ``?``, ``[...]`` in the file name)
stands for the files of its directory that match it and that ``exclude``
does not name, in the order of their names; a file that is also listed by
name keeps the place of its name. An application whose sources come and go
needs no list of them that way.

A module in ``generated`` is one that the application's own build writes and
this one does not, such as one that records how the program was built: its USE
statements go, and so does every CALL statement of a routine they import, a
one-line IF around it included. A USE statement of it lists what it imports
(``only:``), and an imported name that stands anywhere but in a CALL statement
is an error. Sources that use none of these modules need nothing.

A description holds no code. An edit names a place in a source and what goes
there: a file of code that belongs to the description, or something the
compiler writes.

An edit also says who gets it, in one of three ways:

- Nothing, or ``builds = ["gpu"]``: the GPU build alone. The edit is made once
  the entry calls are in place, so what it adds is host code that the
  compiler does not read: the directives that keep values on the device, and
  the application's own code for it.
- ``builds = ["native", "gpu"]`` (or ``["*"]``; the list may hold patterns):
  both builds. The edit changes the copies of the sources before the compiler
  reads them, so the native control has it too.
- ``option = "timing"``: the executables that list that option, of either
  build. Such an edit is of the main program, the one source an executable
  does not share with the others. The names of options are the
  description's own.

The place is, optionally, in the ``routine`` it is confined to
(``function = true`` for a function). It is one of ``at`` (a piece of text,
found once, tolerant of layout), ``between`` (two pieces of text: from the start
of the first to the end of the second), ``call`` (the CALL statement of that
routine), ``module_end`` (before ``END MODULE`` of that module),
``routine_end`` (the END statement of that routine) or, with none of them, the
whole routine. It is in the one source in which it is found; a ``file`` (a
source's file name) says which, where several sources have it. ``action`` is
``before``, ``after`` or ``replace``; a directive, and what goes at the end of a
module, go ``before`` unless it says otherwise.

What goes there is one of:

``template``
    The text of a file, put exactly where the place is. In a replacement,
    ``{original}`` stands for what it replaces.
``directive``
    A residency directive (``compiler.resident.directives``): ``enter``,
    ``stay if(ready)``, ``close``. A ``stay`` ends with the ``routine`` the
    edit names, unless an edit puts ``end stay`` in that routine. A stay
    that names no routine needs an explicit end in the same routine.
``phase``
    A phase of the program begins there, under the name the edit gives it
    (any name): the program measures the wall clock time from there until the
    next phase begins, or until the report. A phase that begins again adds to
    its time.
``report = "phases"``
    The last phase ends there, and the program prints
    ``Wall clock time for <phase>: <seconds>`` for each.
``dump``
    A list of allocatable arrays, each a name its place sees or
    ``Module::name``: each one that is allocated is written out whole, as
    ``fields-<name>.bin`` beside ``fields-<name>.shape`` (storage size, shape
    and bounds), for comparing two builds field by field.
``checksum``
    A list of arrays: the program prints ``checksum <name>: <sum>`` for each.

What the compiler writes stands on lines of its own, before the first line of
the place or after its last, indented like it; it replaces nothing.

``serial_reductions``, in place of all this, lists scalars: in the
``routine`` (or in the whole ``file``), one thread runs each OpenMP loop
that sums one of them (see ``_serialize_lines``), so that two runs add
in one order.

A preparation writes down what it made of the selected routines, as ``yields``
in its ``prepared.json``: the nests of each that entries cover and those
that stay on the host, the loops that entries run one iteration after another,
and the host statements that take arrays from the device, end the stay on it or
bring every value back (see ``yields``). Sources that changed under the
description may still take every edit and lose what it was written for, and so
may a change of the compiler: ``--compare DIRECTORY`` says what the preparation
has worse and better than the one in that directory, routine by routine, and
fails where something is worse.

The build::

    [build]
    fortran_options = ["-O3", "-fopenmp"]

    # Where included files are found, in preparation and in the build.
    include = ["elmm:src"]

    # Sources that are compiled as they are: the compiler does not read
    # them (C, C++, fixed-form Fortran).
    extra_sources = ["elmm:src/lapack.f"]

    # System libraries, found by name and linked.
    libraries = ["fftw3", "blas"]

    # What else is linked, as CMake names it: targets or libraries.
    link = ["OpenMP::OpenMP_Fortran"]

    # A file of CMake lines that stand before the builds' targets, where
    # {input:NAME} is the path of an input.
    cmake = "solver.cmake"

    # The compile options of single sources, after those of their language.
    [build.source_options]
    "elmm:src/x.f90" = ["-O0"]
    "elmm:src/y.cc" = ["-std=c++17"]

    # Where to get each C++ header that the build needs.
    # A build stops before preparation if the C++ compiler does not find one.
    [build.cxx_headers]
    "CGAL/version.h" = "install CGAL (libcgal-dev on Ubuntu)"

    # What the GPU build alone compiles and links besides.
    [build.gpu]
    extra_sources = ["sources/adapter.f90"]
    link = ["CUDA::cudart"]

    # The options of the native build where the build is not strict.
    [build.native]

    # In place of those of [build].
    fortran_options = ["-O3", "-ffast-math", "-fopenmp", "-flto"]

    # In place of the build's own for C and C++.
    c_options = ["-O3", "-fopenmp", "-flto"]

    # What linking its executables adds.
    link_options = ["-flto"]

    # One per program to build.
    [[executable]]
    name = "app"

    # The build it is of: "gpu" or "native".
    kind = "gpu"

    # The options whose edits its main program gets.
    options = ["timing"]

``[build]`` is of both builds. ``[build.gpu]`` adds to it for the GPU build
alone, with the keys ``extra_sources`` and ``link``: the application's own code
for the device and what that needs. The native build has no sources of its own
and links nothing of its own: the GPU build is compiled from the same sources
and links what it links.

``[build.native]`` holds only options: those the native build is compiled and
linked with where the build is not strict (``--fast-fp``), which are the ones
of the application's own release build. The control of a measurement is then
the application as its authors build it, with whatever that takes
(``-ffast-math``, ``-march=native``, link-time optimization). A strict build
does not read the table: it compiles both builds with the options of
``[build]``, so that their values can be compared one by one.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from textwrap import dedent
from textwrap import indent as indent_text
from typing import Any, NamedTuple, TypedDict

from compiler.frontend.openmp import list_directives, read_parts
from compiler.resident.anchors import (
    AmbiguousAnchor,
    find_all_calls,
    find_routine_span,
    find_unique_span,
)
from compiler.resident.build import NATIVE, RUNTIME_FOLDER, Toolchain
from compiler.resident.build import RESIDENT as RESIDENT_OBJECTS
from compiler.resident.directives import (
    RoutineBody,
    expand_directives,
    locate_directives,
)
from compiler.resident.files import Identity, read_identity, write_record
from compiler.resident.project import (
    PACKAGES,
    PREPARED,
    Assumption,
    PreparedProject,
    ResidentProject,
    ResidentSource,
    Selection,
)
from compiler.resident.project import prepare as prepare_project
from compiler.resident.yields import (
    Yield,
    collect_entry_sequential,
    compute_yield,
)
from compiler.source_analysis.editing import (
    CHARACTER_LITERAL,
    compile_name_pattern,
    find_top_level_parts,
    read_code,
    read_indent,
)
from compiler.source_analysis.segments import parse_license, write_license_line

# Where an edit puts what it brings, relative to its place.
_ACTIONS = {"before", "after", "replace"}

# The builds of an application, as a description names them: the application as
# its sources are, and the one whose selected nests run on the device.
GPU = "gpu"
_BUILDS = (NATIVE, GPU)

# The keys that say who gets an edit; without one, the GPU build.
_SCOPE = ("builds", "option")

# The runtime's source that the ``phase`` and ``report`` edits call.
PHASE_CLOCK = "phase_clock.f90"

# What a build's directory holds: the copies of the inputs, the preparation, the
# description's own files, and the records of each step.
APPLICATION, RESIDENT, OWN = "application", "resident", "own"
SOURCE_INPUTS, HOST_ACCESSES, BUILT = (
    "source-inputs.json",
    "host-accesses.json",
    "built.json",
)

# The interface target of what both object libraries of a build link.
NATIVE_LIBRARIES = "native_libraries"

# The versions of a system library's file that a build accepts besides the
# unversioned one.
_LIBRARY_VERSIONS = (3, 0)

# The keys that say where the place of an edit is; an edit has at most one.
_LOCATORS = ("at", "between", "call", "module_end", "routine_end")

# What an edit puts at its place: a file's text, or what the compiler writes for
# one of these.
_WRITTEN = ("directive", "phase", "report", "dump", "checksum")
_CONTENTS = ("template", *_WRITTEN, "serial_reductions")

# The name of a phase.
_PHASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}\Z")

# Loop directives after joining their lines and removing sentinels.
_OMP_DO = re.compile(r"(?i)do\b")
_OMP_END_DO = re.compile(r"(?i)end\s*do\b")


@dataclass(frozen=True)
class Edit:
    """
    One change of a source at a place in it (see the module's description).
    """

    # The source: its file name or its path, such as ``elmm:src/a.f90``.
    # Empty where the edit names none: the source is then the one in which the
    # place is found.
    file: str

    # One of ``_ACTIONS``.
    action: str

    # A template's text, put exactly where the place is.
    text: str = ""

    # Where the place is: at most one of the ``_LOCATORS``, optionally in
    # ``routine``, which is a function where ``function`` is true.
    routine: str | None = None
    function: bool = False
    at: str | None = None
    between: tuple[str, str] | None = None
    call: str | None = None
    module_end: str | None = None
    routine_end: str | None = None

    # What the compiler wrote: lines of their own before or after the lines of
    # the place, indented like them.
    lines: tuple[str, ...] = ()

    # The scalars whose OpenMP reductions one thread sums (see
    # ``_serialize_lines``).
    serial: tuple[str, ...] = ()

    # Whether the lines call the phase clock, which the build then compiles with
    # the application.
    clock: bool = False


class _Located(TypedDict):
    """The parts of an ``Edit``'s place that a description gives as text."""

    routine: str | None
    at: str | None
    call: str | None
    module_end: str | None
    routine_end: str | None


@dataclass(frozen=True)
class Input:
    """A source tree an application is built from."""

    name: str
    url: str | None = None
    revision: str | None = None

    # What of it a build copies.
    # None where it is used in place.
    copy: tuple[str, ...] | None = None

    suffixes: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    clean: bool = False

    # The digest of the archive that the input is given as.
    # None for a source tree.
    sha256: str | None = None


@dataclass(frozen=True)
class Executable:
    """
    A program to build: the main program of one build, with the edits of the
    options it lists.
    """

    name: str
    kind: str
    options: tuple[str, ...] = ()

    @property
    def library(self) -> str:
        """The object library that its main program is linked with."""
        return RESIDENT_OBJECTS if self.kind == GPU else NATIVE


@dataclass(frozen=True)
class GpuBuild:
    """
    What the GPU build alone compiles and links, besides what both builds do.
    """

    extra_sources: tuple[str, ...] = ()
    link: tuple[str, ...] = ()


@dataclass(frozen=True)
class NativeBuild:
    """
    The options of the native build where the build is not strict: those of the
    application's own release build.
    """

    fortran_options: tuple[str, ...] = ()
    c_options: tuple[str, ...] = ()
    link_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Build:
    """
    How both builds are compiled and linked, what the GPU build adds, and the
    native build's release options.
    """

    fortran_options: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    extra_sources: tuple[str, ...] = ()
    libraries: tuple[str, ...] = ()
    link: tuple[str, ...] = ()
    gpu: GpuBuild = GpuBuild()
    native: NativeBuild = NativeBuild()

    # The text of the file that ``cmake`` names, not its name.
    cmake: str = ""

    # The compile options of single sources, by the names of the sources.
    source_options: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {}
    )

    # Where to get each C++ header that the build needs, by the name that
    # ``#include`` gives it, such as ``CGAL/version.h``.
    cxx_headers: Mapping[str, str] = field(default_factory=lambda: {})


@dataclass(frozen=True)
class Application:
    """An application's description, read from its TOML file (see ``load``)."""

    # The TOML file.
    description: Path

    name: str
    inputs: dict[str, Input]

    # The preprocessor definitions of each variant.
    variants: dict[str, tuple[str, ...]]

    # Names of files and patterns of them, as the description has them.
    sources: tuple[str, ...]

    program: str

    # None for every source.
    addressable: tuple[str, ...] | None

    selection: Selection

    # The edits of both builds: of the copies of the sources, before the
    # compiler reads them.
    patches: tuple[Edit, ...]

    # The ``[[rewrite]]`` edits: of the preprocessed sources of the GPU build,
    # before the compiler's passes.
    source_rewrites: tuple[Edit, ...]

    # The edits of the GPU build alone: of its sources, once the entry calls are
    # in place.
    edits: tuple[Edit, ...]

    build: Build
    executables: tuple[Executable, ...]

    # The edits of each option: of the main program of the executables that list
    # it.
    option_edits: dict[str, tuple[Edit, ...]]

    # Patterns of files that the patterns among the sources do not stand for.
    exclude: tuple[str, ...] = ()

    # Modules that the application's own build generates and this one goes
    # without (see ``remove_generated``).
    generated: tuple[str, ...] = ()

    @property
    def root(self) -> Path:
        """The directory of the description, which its paths are relative to."""
        return self.description.parent

    @property
    def clocked(self) -> bool:
        """Whether an edit calls the phase clock."""
        return any(
            edit.clock
            for edit in (
                *self.patches,
                *self.source_rewrites,
                *self.edits,
                *(
                    edit
                    for edits in self.option_edits.values()
                    for edit in edits
                ),
            )
        )

    def collect_inputs_of(self, names: Iterable[str]) -> set[str]:
        """
        Collect the inputs that the names of the form ``input:path`` refer to.

        For ``["elmm:src/a.f90", "sources/b.f90"]``, it is ``{"elmm"}``.
        """
        return {name.split(":", 1)[0] for name in names if ":" in name}


class PreparedSource(ResidentSource):
    """
    A source of the resident build, with the digest of its ``resident`` file
    when it was prepared.
    """

    sha256: str


class PreparedApplication(TypedDict):
    """
    What ``prepare`` returns and writes as ``prepared.json``; ``build`` reads
    it.
    """

    version: int
    application: str

    # The path of the TOML file.
    description: str

    variant: str
    inputs: dict[str, str]
    sources: list[PreparedSource]
    program: str
    entry_directories: list[str]
    packages: str

    # What the preparation made of the selected routines (see
    # ``compiler.resident.yields``).
    yields: Yield


class Built(TypedDict):
    """What ``build`` returns and writes as ``built.json``."""

    status: str
    strict_fp: bool
    binaries: dict[str, Identity]
    libraries: dict[str, Identity]


def _check_keys(
    table: Mapping[str, object], allowed: Iterable[str], where: str
) -> None:
    """
    Check that a table has no keys but the allowed ones.

    ``where`` names the table in the error, as it does in the functions below.
    """
    unknown = set(table) - set(allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys in {where}: " + ", ".join(sorted(unknown))
        )


def _read_strings(
    table: Mapping[str, Any], key: str, where: str
) -> tuple[str, ...]:
    """Read the list of strings under a key, or none where the key is absent."""
    value = table.get(key, ())
    if not isinstance(value, list | tuple) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(f"{where}: {key} is a list of strings")
    return tuple(value)


def _read_string(table: Mapping[str, Any], key: str, where: str) -> str:
    """Read the string under a key, which has to be there and not empty."""
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where} needs {key}, a string")
    return value


# What the value of a key may be, as a message says it.
_KINDS = {str: "a string", bool: "true or false", int: "a whole number"}


def _read_optional[Value: (str, bool, int), Default](
    table: Mapping[str, Any],
    key: str,
    kind: type[Value],
    default: Default,
    where: str,
) -> Value | Default:
    """
    Read the value under a key, or return ``default`` where the key is absent.

    Raises ValueError where the value is not of ``kind``.
    """
    if key not in table:
        return default

    value = table[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ValueError(f"{where}: {key} is {_KINDS[kind]}")
    return value


# The statements that write one allocatable array out, where it is allocated.
# ``{local}`` is the name of the array where the statements stand.
# ``{name}`` is its own name.
_DUMP_ARRAY = """\
  if (allocated({local})) then
    open(newunit=fort_dump_unit, file='fields-{name}.bin', access='stream', form='unformatted', &
         status='new')
    write(fort_dump_unit) {local}
    close(fort_dump_unit)
    open(newunit=fort_dump_unit, file='fields-{name}.shape', status='new')
    write(fort_dump_unit, *) storage_size({local}), shape({local}), lbound({local}), ubound({local})
    close(fort_dump_unit)
  end if
"""


def _write_dump(names: Sequence[str]) -> tuple[str, ...]:
    """
    Write the statements that write allocatable arrays out whole.

    Each array that is allocated goes to ``fields-<name>.bin`` as its bytes,
    beside ``fields-<name>.shape`` with its storage size, shape and bounds. A
    name is one the place of the statements sees, or ``Module::name``.

    For ``["u", "Flow::p"]``, with the statements of ``_DUMP_ARRAY`` for each
    array in place of the dots:

        block
          use Flow, only: fort_dump_p => p
          integer :: fort_dump_unit
          if (allocated(u)) then
            ...
          end if
          if (allocated(fort_dump_p)) then
            ...
          end if
        end block
    """
    uses: list[str] = []
    writes: list[str] = []
    for item in names:
        module, _, name = item.rpartition("::")
        local = f"fort_dump_{name}" if module else name
        if module:
            uses.append(f"  use {module}, only: {local} => {name}")

        # Each line is filled in on its own, so that the lines stay those of
        # ``_DUMP_ARRAY`` whatever a name holds.
        writes += [
            line.format(local=local, name=name)
            for line in _DUMP_ARRAY.splitlines()
        ]
    return ("block", *uses, "  integer :: fort_dump_unit", *writes, "end block")


def _write_clock_call(call: str) -> tuple[str, ...]:
    """
    Write the statements that call a routine of the phase clock.

    The clock is ``compiler/runtime/phase_clock.f90``. For
    ``fort_phase_report()``:

        block
          use fort_phase_clock, only: fort_phase_report
          call fort_phase_report()
        end block
    """
    statements = dedent(f"""\
        block
          use fort_phase_clock, only: {call.split("(")[0]}
          call {call}
        end block
        """)
    return tuple(statements.splitlines())


def _write_edit_lines(table: Mapping[str, Any], where: str) -> tuple[str, ...]:
    """
    Write the lines of an edit that names one of ``_WRITTEN``.

    For ``directive = "close"``:

        !$fort close

    For ``checksum = ["U"]``:

        write(*, '(a, es24.16)') 'checksum u: ', sum([real(U, kind=8)])

    For ``phase`` and ``report`` see ``_write_clock_call``, and for ``dump``
    see ``_write_dump``.
    """
    if "directive" in table:
        line = "!$fort " + " ".join(
            _read_string(table, "directive", where).split()
        )
        try:
            expand_directives(line + "\n")
        except ValueError as error:
            raise ValueError(
                f"{where}: no residency directive: {table['directive']!r} ({error})"
            ) from None
        return (line,)

    if "phase" in table:
        if not _PHASE.match(_read_string(table, "phase", where)):
            raise ValueError(
                f"{where}: a phase has a name of letters, digits and spaces: {table['phase']!r}"
            )
        return _write_clock_call(f'fort_phase_begin("{table["phase"]}")')

    if "report" in table:
        if table["report"] != "phases":
            raise ValueError(f"{where}: what is reported is the phases")
        return _write_clock_call("fort_phase_report()")

    if "dump" in table:
        return _write_dump(_read_strings(table, "dump", where))

    return tuple(
        f"write(*, '(a, es24.16)') 'checksum {name.lower()}: ', sum([real({name}, kind=8)])"
        for name in _read_strings(table, "checksum", where)
    )


def _read_edit(table: Mapping[str, Any], root: Path, where: str) -> Edit:
    """
    Read and check one edit of a description.

    The file of a ``template`` is relative to ``root``.
    """
    _check_keys(
        table,
        {"file", "routine", "function", "action", *_CONTENTS, *_LOCATORS},
        where,
    )
    if sum(key in table for key in _CONTENTS) != 1:
        raise ValueError(f"{where} needs one of " + ", ".join(_CONTENTS))

    if sum(key in table for key in _LOCATORS) > 1:
        raise ValueError(f"{where} locates its place in more than one way")

    located = _Located(
        routine=_read_optional(table, "routine", str, None, where),
        at=_read_optional(table, "at", str, None, where),
        call=_read_optional(table, "call", str, None, where),
        module_end=_read_optional(table, "module_end", str, None, where),
        routine_end=_read_optional(table, "routine_end", str, None, where),
    )
    file, function = (
        _read_optional(table, "file", str, "", where),
        _read_optional(table, "function", bool, False, where),
    )
    if "serial_reductions" in table:
        if "action" in table or any(key in table for key in _LOCATORS):
            raise ValueError(
                f"{where}: reductions are made serial in a file or in a routine of it"
            )
        return Edit(
            file,
            "replace",
            function=function,
            **located,
            serial=_read_strings(table, "serial_reductions", where),
        )

    written = any(key in table for key in _WRITTEN)

    # A directive, and what goes at the end of a module, goes before its place
    # unless the edit says otherwise.
    table = (
        {"action": "before", **table}
        if "directive" in table or "module_end" in table
        else table
    )
    if table.get("action") not in (
        _ACTIONS - {"replace"} if written else _ACTIONS
    ):
        raise ValueError(
            f"{where} needs an action: before"
            + (" or after" if written else ", after or replace")
        )

    if not any(key in table for key in _LOCATORS) and "routine" not in table:
        raise ValueError(f"{where} locates no place")

    if "module_end" in table and table["action"] != "before":
        raise ValueError(
            f"{where}: what goes at the end of a module goes before its END MODULE"
        )

    between = (
        _read_strings(table, "between", where) if "between" in table else None
    )
    if between is not None and len(between) != 2:
        raise ValueError(f"{where}: between names two pieces of text")
    return Edit(
        file,
        table["action"],
        ""
        if written
        else (root / _read_string(table, "template", where)).read_text(),
        function=function,
        between=(between[0], between[1]) if between else None,
        **located,
        lines=_write_edit_lines(table, where) if written else (),
        clock="phase" in table or "report" in table,
    )


def _is_of_both_builds(table: Mapping[str, Any]) -> bool:
    """
    Tell whether an edit is of both builds, and not of the GPU build alone.

    ``builds`` lists builds, by name or by pattern (``"*"``). The native build
    is compiled from the copies of the sources, which the compiler reads for the
    GPU build as well: no edit is of the native build alone, and one that
    lists only the native build is an error.
    """
    if "builds" not in table:
        return False

    named = _read_strings(table, "builds", "edit")
    stray = [
        pattern
        for pattern in named
        if not any(fnmatchcase(build, pattern) for build in _BUILDS)
    ]
    if stray or not named:
        raise ValueError(
            "edit: builds lists "
            + " and ".join(_BUILDS)
            + ", or patterns of them"
            + (": " + ", ".join(stray) if stray else "")
        )

    if not any(fnmatchcase(GPU, pattern) for pattern in named):
        raise ValueError(
            "edit: an edit of the native build is one of both builds, which share their sources"
        )
    return any(fnmatchcase(NATIVE, pattern) for pattern in named)


# Directives as written by _write_edit_lines, with spaces normalized.
_STAY = re.compile(r"(?i)!\$fort stay\b")
_END_STAY = re.compile(r"(?i)!\$fort end stay\Z")


def _edits_stay(edit: Edit) -> bool:
    """Tell whether this edit opens or ends a stay."""
    return bool(
        edit.lines
        and (_STAY.match(edit.lines[0]) or _END_STAY.match(edit.lines[0]))
    )


def _read_edits(
    tables: Sequence[Mapping[str, Any]], root: Path
) -> tuple[Edit, ...]:
    """Read GPU edits. Their sources and routines are known at preparation."""
    edits = tuple(_read_edit(table, root, "edit") for table in tables)
    if not any(edit.lines and _END_STAY.match(edit.lines[0]) for edit in edits):
        for edit in edits:
            if (
                edit.routine is None
                and edit.lines
                and _STAY.match(edit.lines[0])
            ):
                raise ValueError(
                    f"edit: {edit.lines[0]} names no routine for it to end with, and no edit ends it"
                )
    return edits


def load(path: Path) -> Application:
    """
    Read and check an application's description.

    Raises ValueError for what the format does not allow.
    """
    path = path.resolve(strict=True)
    root = path.parent
    value = tomllib.loads(path.read_text(encoding="utf-8"))
    _check_keys(
        value,
        {
            "name",
            "inputs",
            "variants",
            "sources",
            "program",
            "addressable",
            "selection",
            "assume",
            "outside_code",
            "rewrite",
            "edit",
            "build",
            "executable",
            "exclude",
            "generated",
        },
        path.name,
    )

    inputs: dict[str, Input] = {}
    for name, table in value.get("inputs", {}).items():
        _check_keys(
            table,
            {"url", "revision", "copy", "suffixes", "names", "clean", "sha256"},
            f"inputs.{name}",
        )
        if "sha256" in table and ("revision" in table or "clean" in table):
            raise ValueError(
                f"inputs.{name}: an archive has a digest, not a revision"
            )

        where = f"inputs.{name}"
        inputs[name] = Input(
            name,
            _read_optional(table, "url", str, None, where),
            _read_optional(table, "revision", str, None, where),
            _read_strings(table, "copy", where) if "copy" in table else None,
            _read_strings(table, "suffixes", where),
            _read_strings(table, "names", where),
            _read_optional(table, "clean", bool, False, where),
            _read_optional(table, "sha256", str, None, where),
        )

    variants: dict[str, tuple[str, ...]] = {}
    for name, table in value.get("variants", {}).items():
        _check_keys(table, {"defines"}, f"variants.{name}")
        variants[name] = _read_strings(table, "defines", f"variants.{name}")

    selected = value.get("selection", {})
    _check_keys(
        selected,
        {"routines", "inline", "minimum_nests", "reach", "reorder_sums"},
        "selection",
    )
    inline = _read_strings(selected, "inline", "selection")
    assumptions: list[Assumption] = []
    for table in value.get("assume", ()):
        _check_keys(table, {"routines", "conditions"}, "assume")
        if not table.get("routines") or not table.get("conditions"):
            raise ValueError(
                "assume names routines and the conditions that usually hold when they run"
            )

        assumptions.append(
            Assumption(
                _read_strings(table, "routines", "assume"),
                _read_strings(table, "conditions", "assume"),
            )
        )
    selection = Selection(
        _read_strings(selected, "routines", "selection"),
        inline,
        tuple(assumptions),
        _read_optional(selected, "minimum_nests", int, 0, "selection"),
        reach=_read_strings(selected, "reach", "selection"),
        reorder_sums=_read_strings(selected, "reorder_sums", "selection"),
        outside_code=_read_strings(value, "outside_code", path.name),
    )

    build = value.get("build", {})
    _check_keys(
        build,
        {
            "fortran_options",
            "include",
            "extra_sources",
            "libraries",
            "link",
            "cmake",
            "source_options",
            "cxx_headers",
            GPU,
            NATIVE,
        },
        "build",
    )
    fields: dict[str, Any] = {
        key: _read_strings(build, key, "build")
        for key in build
        if key not in {"cmake", "source_options", "cxx_headers", GPU, NATIVE}
    }
    if NATIVE in build:
        release = build[NATIVE]
        options = ("fortran_options", "c_options", "link_options")
        if not isinstance(release, dict):
            raise ValueError(
                "build.native is a table: the options of the native build where the build is not strict"
            )

        if set(release) - set(options):
            raise ValueError(
                "Unknown keys in build.native: "
                + ", ".join(sorted(set(release) - set(options)))
                + "; [build] is of both builds and [build.gpu] adds to it for the GPU build: "
                "the native build has nothing of its own but the options of its release build"
            )

        fields["native"] = NativeBuild(
            *(_read_strings(release, key, "build.native") for key in options)
        )

    if GPU in build:
        added = build[GPU]
        if not isinstance(added, dict):
            raise ValueError(
                "build.gpu is a table: what the GPU build alone compiles and links"
            )

        _check_keys(added, {"extra_sources", "link"}, "build.gpu")
        fields["gpu"] = GpuBuild(
            _read_strings(added, "extra_sources", "build.gpu"),
            _read_strings(added, "link", "build.gpu"),
        )

    if "cmake" in build:
        fields["cmake"] = (
            root / _read_string(build, "cmake", "build")
        ).read_text(encoding="utf-8")

    if "source_options" in build:
        fields["source_options"] = {
            name: _read_strings(
                build["source_options"], name, "build.source_options"
            )
            for name in build["source_options"]
        }

    if "cxx_headers" in build:
        headers = build["cxx_headers"]
        if not isinstance(headers, dict):
            raise ValueError(
                "build.cxx_headers is a table: the C++ headers that the build needs, each with where to get it"
            )

        fields["cxx_headers"] = {
            name: _read_string(headers, name, "build.cxx_headers")
            for name in headers
        }

    build = Build(**fields)

    executables: list[Executable] = []
    for table in value.get("executable", ()):
        _check_keys(table, {"name", "kind", "options"}, "executable")
        name = _read_string(table, "name", "executable")
        if table.get("kind") not in _BUILDS:
            raise ValueError(
                f"Executable {name} needs its kind: " + " or ".join(_BUILDS)
            )

        if any(name == other.name for other in executables):
            raise ValueError(f"Two executables are called {name}")

        executables.append(
            Executable(
                name,
                table["kind"],
                _read_strings(table, "options", "executable"),
            )
        )

    # Each edit goes to the builds or to the option it names, in the order of
    # the description.
    shared: list[dict[str, Any]] = []
    own: list[dict[str, Any]] = []
    option_edits: dict[str, tuple[Edit, ...]] = {}
    for table in value.get("edit", ()):
        plain = {key: item for key, item in table.items() if key not in _SCOPE}
        if "option" in table:
            if "builds" in table:
                raise ValueError(
                    "edit: the executables that list an option get its edits, whatever their build"
                )

            option = _read_string(table, "option", "edit")
            option_edits[option] = (
                *option_edits.get(option, ()),
                _read_edit(plain, root, f"edit of the option {option}"),
            )
        elif _is_of_both_builds(table):
            shared.append(plain)
        else:
            own.append(plain)

    unknown = {
        name for executable in executables for name in executable.options
    } - set(option_edits)
    if unknown:
        raise ValueError(
            "Executables list options that no edit is of: "
            + ", ".join(sorted(unknown))
        )

    application = Application(
        path,
        _read_string(value, "name", path.name),
        inputs,
        variants,
        _read_strings(value, "sources", path.name),
        _read_string(value, "program", path.name),
        _read_strings(value, "addressable", path.name)
        if "addressable" in value
        else None,
        selection,
        tuple(_read_edit(table, root, "edit") for table in shared),
        tuple(
            _read_edit(table, root, "rewrite")
            for table in value.get("rewrite", ())
        ),
        _read_edits(own, root),
        build,
        tuple(executables),
        option_edits,
        _read_strings(value, "exclude", path.name),
        _read_strings(value, "generated", path.name),
    )

    # Where patterns stand for sources, the files they stand for are known when
    # the inputs are.
    if application.program not in application.sources and not any(
        map(_is_pattern, application.sources)
    ):
        raise ValueError(
            "The program is one of the sources: " + application.program
        )

    # The inputs that a path names are all described.
    edited = (
        edit.file
        for edits in (
            application.patches,
            application.source_rewrites,
            application.edits,
        )
        for edit in edits
        if edit.file
    )
    unknown = application.collect_inputs_of(
        (
            *application.sources,
            application.program,
            *(application.addressable or ()),
            *build.include,
            *build.extra_sources,
            *build.gpu.extra_sources,
            *build.source_options,
            *edited,
        )
    ) - set(inputs)
    if unknown:
        raise ValueError(
            "Paths name inputs that are not described: "
            + ", ".join(sorted(unknown))
        )
    return application


def _is_pattern(name: str) -> bool:
    return any(mark in name for mark in "*?[")


def _list_sources(
    application: Application, paths: Mapping[str, Path]
) -> list[Path]:
    """
    List the application's sources as files.

    A name stands for its file, and a pattern for the files of its directory
    that match it, in the order of their names: those that ``exclude`` does
    not name and that no name and no earlier pattern stands for. ``paths`` are
    the paths of the inputs. Raises ValueError for a pattern that matches no
    file.
    """
    named = {
        _resolve(name, paths, application.root)
        for name in application.sources
        if not _is_pattern(name)
    }
    sources: list[Path] = []
    for name in application.sources:
        if not _is_pattern(name):
            sources.append(_resolve(name, paths, application.root))
            continue

        prefix = name.split(":", 1)[0] + ":" if ":" in name else ""
        pattern = _resolve(name, paths, application.root)
        base = paths[prefix[:-1]] if prefix else application.root
        if _is_pattern(str(pattern.parent)):
            raise ValueError(
                "A pattern of sources is one of file names in a directory: "
                + name
            )

        found = [
            path
            for path in sorted(pattern.parent.glob(pattern.name))
            if path.is_file()
            and path not in named
            and path not in sources
            and not any(
                fnmatchcase(
                    prefix + path.relative_to(base).as_posix(), excluded
                )
                for excluded in application.exclude
            )
        ]
        if not found and not any(
            path.is_file() for path in pattern.parent.glob(pattern.name)
        ):
            raise ValueError("A pattern of sources matches no file: " + name)

        sources += found
    return sources


def _serialize_lines(text: str, names: Sequence[str], where: str) -> list[str]:
    """
    Make one thread run the OpenMP loops that sum the scalars ``names``.

    A loop under ``!$omp do reduction(+: s)`` adds its terms to ``s`` in an
    order the threads decide: two runs of one executable differ in rounding.
    Under ``!$omp master``, with a barrier after it, the terms are added in
    the order of the source. The ``!$fort reduction`` line that takes the
    place of the clause says the order is free where the device sums them.

    For ``names = ["s"]``:

        !$omp do reduction(+: s)
        do i = 1, n
          s = s + a(i)
        end do
        !$omp end do

    becomes:

        !$omp master
        !$fort reduction(+: s)
        do i = 1, n
          s = s + a(i)
        end do
        !$omp end master
        !$omp barrier

    Return one replacement per original line, including empty replacements
    for directive continuations. Raise ValueError if a named scalar has no
    matching loop, a matching directive has extra clauses or the loop lacks
    an END DO directive. ``where`` names the source in the message.
    """
    lines = text.splitlines(keepends=True)
    wanted = {name.lower() for name in names}
    found: set[str] = set()
    loops = (
        directive
        for directive in list_directives(lines)
        if _OMP_DO.match(directive.text) or _OMP_END_DO.match(directive.text)
    )
    for opening in loops:
        if not _OMP_DO.match(opening.text):
            continue

        operators, _ = parse_license(opening.text)
        summed = set(operators) & wanted
        if not summed:
            continue

        index = opening.lines[0]
        parts = read_parts(opening.text)
        if not parts or len(parts) != 2:
            raise ValueError(
                f"{where}: a loop with more clauses than its reduction is not made serial: "
                + lines[index].strip()
            )

        closing = next(loops, None)
        if closing is None or not _OMP_END_DO.match(closing.text):
            raise ValueError(
                f"{where}: no END DO directive ends the loop of "
                + lines[index].strip()
            )

        indent = read_indent(lines[index])
        for item in (*opening.lines, *closing.lines):
            lines[item] = ""

        stated = write_license_line(opening.text)
        lines[index] = indent_text(
            dedent(f"""\
            !$omp master
            {stated}
            """),
            indent,
        )
        lines[closing.lines[0]] = indent_text(
            dedent("""\
            !$omp end master
            !$omp barrier
            """),
            indent,
        )
        found |= summed

    if wanted - found:
        raise ValueError(
            f"{where}: no OpenMP loop sums " + ", ".join(sorted(wanted - found))
        )
    return lines


# A USE statement: its module and, where it has an ONLY list, what it lists.
_USE = re.compile(
    r"(?is)\s*use\b\s*(?:,\s*(?:non_)?intrinsic\s*)?(?:::)?\s*(\w+)\s*(?:,\s*only\s*:(.*))?\Z"
)

# What may stand before a statement on its line: the condition of a one-line IF.
_LOGICAL_IF = re.compile(r"(?is)\s*if\s*\(.*\)\s*\Z")


def remove_generated(text: str, modules: Iterable[str], where: str) -> str:
    """
    Remove the USE statements of ``modules`` and the CALL statements of what
    they import.

    A call goes with its whole lines, and so does a one-line IF whose
    statement it is. For ``modules = ["BuildInfo"]``, these lines go:

        use BuildInfo, only: PrintBuildInfo
        if (master) call PrintBuildInfo(output_unit)

    Returns the changed text. Raises ValueError where such a USE statement
    lists nothing it imports, or where an imported name stands elsewhere than
    in a CALL statement; ``where`` names the source in the message.
    """
    wanted = {name.lower() for name in modules}
    if not wanted or not compile_name_pattern(wanted).search(text):
        return text

    lines = text.splitlines(keepends=True)

    # Where each line starts in the text.
    starts = [0, *(found.end() for found in re.finditer("\n", text))]

    # The numbers of the lines that go, and the module of each imported name.
    gone: set[int] = set()
    imported: dict[str, str] = {}

    index = 0
    while index < len(lines):
        # One statement, with its continuation lines.
        first, code = index, read_code(lines[index]).rstrip()
        while code.endswith("&") and index + 1 < len(lines):
            index += 1
            code = code[:-1] + read_code(lines[index]).strip().removeprefix("&")
        index += 1

        found = _USE.match(code)
        if found is None or found.group(1).lower() not in wanted:
            continue

        if found.group(2) is None:
            raise ValueError(
                f"{where}: USE {found.group(1)} lists nothing it imports, so what calls it is not known"
            )

        for start, end in find_top_level_parts(found.group(2), ","):
            name = found.group(2)[start:end].split("=>")[0].strip()
            if not re.fullmatch(r"\w+", name):
                raise ValueError(
                    f"{where}: USE {found.group(1)} imports {name!r}, which no CALL statement names"
                )

            imported[name.lower()] = found.group(1)
        gone.update(range(first, index))

    for name, module in imported.items():
        for call in find_all_calls(text, name):
            first = bisect_right(starts, call.start) - 1
            last = bisect_right(starts, call.end - 1) - 1
            before = text[starts[first] : call.start]

            # Whether the line of the call continues the line before it.
            leading = (
                read_code(lines[first - 1]).rstrip().endswith("&")
                if first
                else False
            )
            if (
                leading
                or (before.strip() and not _LOGICAL_IF.match(before))
                or read_code(
                    text[
                        call.end : starts[last + 1]
                        if last + 1 < len(starts)
                        else len(text)
                    ]
                ).strip()
            ):
                raise ValueError(
                    f"{where}: a call of {name} of the generated module {module} shares its statement"
                )

            gone.update(range(first, last + 1))

    kept = [line for number, line in enumerate(lines) if number not in gone]
    if imported:
        pattern = compile_name_pattern(imported)
        for line in kept:
            used = pattern.search(CHARACTER_LITERAL.sub("", read_code(line)))
            if used is not None:
                raise ValueError(
                    f"{where}: {used.group(0)} of the generated module {imported[used.group(0).lower()]} "
                    "stands elsewhere than in a CALL statement"
                )
    return "".join(kept)


class _Replacement(NamedTuple):
    """Text taking the place of source[start:end]."""

    start: int
    end: int
    text: str


def _put_beside(text: str, start: int, end: int, edit: Edit) -> _Replacement:
    """
    Put an edit's lines before the lines of ``text[start:end]`` or after them.

    The lines are indented like the first line of the place. Returns the
    changed text. Raises ValueError where the lines would stand inside a
    statement that continues over several lines.
    """
    first = text.rfind("\n", 0, start) + 1
    rest = text[first:]
    indent = rest[: len(rest) - len(rest.lstrip(" \t"))]
    block = "".join(f"{indent}{line}\n" for line in edit.lines)
    if edit.action == "before":
        if first and read_code(
            text[text.rfind("\n", 0, first - 1) + 1 : first - 1]
        ).rstrip().endswith("&"):
            raise ValueError(
                f"{edit.file or 'The program'}: the place of an edit begins in a statement that "
                "goes on from the line before"
            )
        return _Replacement(first, first, block)

    # Where the line after the place starts.
    last = (
        end
        if end > start and text[end - 1] == "\n"
        else text.find("\n", end) + 1
    )
    if not last:
        last = len(text) + 1

    if (
        read_code(text[text.rfind("\n", 0, last - 1) + 1 : last - 1])
        .rstrip()
        .endswith("&")
    ):
        raise ValueError(
            f"{edit.file or 'The program'}: the place of an edit ends in a statement that goes on"
        )
    if last > len(text):
        return _Replacement(len(text), len(text), "\n" + block)
    return _Replacement(last, last, block)


def apply_edit(text: str, edit: Edit) -> str:
    """
    Make one edit in a text and return the changed text.

    Raises ValueError where the place of the edit is not found exactly once.
    """
    return _apply_edit(text, edit, {})


def _apply_edit(text: str, edit: Edit, stays: dict[int, Edit]) -> str:
    """Apply one edit, moving earlier stay directives with their lines."""
    changes = list(_find_replacements(text, edit))
    pieces: list[str] = []
    first = 0
    for change in changes:
        pieces.extend((text[first : change.start], change.text))
        first = change.end

    if stays:
        moved = {
            _move_stay(pos, text, changes): opening
            for pos, opening in stays.items()
        }
        stays.clear()
        stays.update(moved)

    if _edits_stay(edit):
        (insertion,) = changes
        stays[insertion.start + insertion.text.index("!")] = edit
    return "".join((*pieces, text[first:]))


def _move_stay(pos: int, text: str, changes: Sequence[_Replacement]) -> int:
    """Move a directive only by changes that precede it."""
    shift = 0
    for change in changes:
        if pos < change.start:
            break

        if pos < change.end:
            # A template can wrap the original, including a stay.
            original = text[change.start : change.end]
            if change.text.count(original) != 1:
                raise ValueError(
                    "An edit removes or duplicates a stay directive"
                )

            shift += change.text.index(original)
            break

        shift += len(change.text) - (change.end - change.start)
    return pos + shift


def _find_replacements(text: str, edit: Edit) -> Iterable[_Replacement]:
    """Yield the spans changed by an edit in source order."""
    # The routine that the place is confined to, or the whole text.
    low, high = 0, len(text)
    if edit.routine is not None:
        low, high = find_routine_span(
            text,
            edit.routine,
            kind="function" if edit.function else "subroutine",
        )
    region = text[low:high]
    if edit.serial:
        lines = _serialize_lines(
            region, edit.serial, edit.file or "The program"
        )
        start = low
        for line, replacement in zip(
            region.splitlines(keepends=True), lines, strict=True
        ):
            end = start + len(line)
            if line != replacement:
                yield _Replacement(start, end, replacement)
            start = end
        return

    # The place, as ``text[start:end]``.
    if edit.at is not None:
        start, end = find_unique_span(
            region, edit.at, message=f"{edit.file}: expected one {edit.at!r}"
        )
        start, end = low + start, low + end
    elif edit.between is not None:
        start = find_unique_span(
            region,
            edit.between[0],
            message=f"{edit.file}: expected one {edit.between[0]!r}",
        )[0]
        tail = find_unique_span(
            region[start:],
            edit.between[1],
            message=f"{edit.file}: expected one {edit.between[1]!r}",
        )[1]
        start, end = low + start, low + start + tail
    elif edit.call is not None:
        calls = find_all_calls(region, edit.call)
        if len(calls) != 1:
            error = AmbiguousAnchor if calls else ValueError
            raise error(
                f"{edit.file or 'The program'}: expected one call to {edit.call}"
                + (f" in {edit.routine}" if edit.routine is not None else "")
            )

        start, end = low + calls[0].start, low + calls[0].end
    elif edit.module_end is not None:
        match = re.search(
            rf"(?im)^[ \t]*end[ \t]*module[ \t]+{re.escape(edit.module_end)}\b",
            text,
        )
        if match is None:
            raise ValueError(f"{edit.file}: no END MODULE {edit.module_end}")

        start = end = match.start()
    elif edit.routine_end is not None:
        end = find_routine_span(
            text,
            edit.routine_end,
            kind="function" if edit.function else "subroutine",
        )[1]
        start = text.rfind("\n", 0, end) + 1
    else:
        start, end = low, high

    if edit.lines:
        yield _put_beside(text, start, end, edit)
        return

    if edit.action == "before":
        yield _Replacement(start, start, edit.text)
        return

    if edit.action == "after":
        yield _Replacement(end, end, edit.text)
        return

    replacement = edit.text.replace("{original}", text[start:end])

    # A file's text ends its last line; what it replaces may end in the middle
    # of one.
    if replacement.endswith("\n") and not text[start:end].endswith("\n"):
        replacement = replacement[:-1]
    yield _Replacement(start, end, replacement)


def _apply_edits(
    texts: Mapping[Path, str],
    edits: Iterable[Edit],
    locate: Callable[[str], Path],
    *,
    end_stays: bool = False,
) -> dict[Path, str]:
    """
    Apply edits to the texts of sources and return the changed texts.

    ``locate`` gives the path of the source whose file an edit names. An edit
    that names no file applies to the one source in which its place is found.
    For GPU edits, end each stay in the source and routine where it opened,
    unless an edit already ends it there.
    """
    changed: dict[Path, str] = {}
    stays: dict[Path, dict[int, Edit]] = {}
    for edit in edits:
        current = {
            path: changed.get(path, text) for path, text in texts.items()
        }
        path = locate(edit.file) if edit.file else find_source_of(current, edit)
        if path not in texts:
            raise ValueError(
                "An edit names a file that is not a source: " + edit.file
            )

        positions = stays.setdefault(path, {}) if end_stays else {}
        changed[path] = _apply_edit(current[path], edit, positions)

    for path, positions in stays.items():
        if positions:
            changed[path] = _end_stays(path, changed[path], positions)
    return changed


def _end_stays(path: Path, text: str, positions: Mapping[int, Edit]) -> str:
    """Supply missing ends in the bodies where the edits opened stays."""
    directives = {
        text.count("\n", 0, pos) + 1: positions[pos]
        for pos in sorted(positions)
    }
    holders = locate_directives(text, directives)
    opened: dict[RoutineBody, list[Edit]] = {}
    unmatched = None
    for line, edit in directives.items():
        body = holders.get(line)
        if body is None:
            raise ValueError(
                f"{path}:{line}: {edit.lines[0]} is outside any routine"
            )

        stack = opened.setdefault(body, [])
        if _STAY.match(edit.lines[0]):
            stack.append(edit)
        elif stack:
            stack.pop()
        else:
            unmatched = f"{path}:{line}: unmatched end stay in {body.qualified}"

    lines = text.splitlines(keepends=True)
    for body, stack in opened.items():
        for opening in stack:
            if opening.routine is None:
                raise ValueError(
                    f"{path}: {opening.lines[0]} requires an explicit end, but no edit ends it in {body.qualified}"
                )

            last = body.end - 1
            lines[last] = (
                read_indent(lines[last]) + "!$fort end stay\n" + lines[last]
            )

    if unmatched:
        raise ValueError(unmatched)
    return "".join(lines)


def find_source_of(texts: Mapping[Path, str], edit: Edit) -> Path:
    """
    Find the one of the texts in which an edit finds its place.

    Raises ValueError where none has the place, or more than one.
    """
    names = [
        name
        for name in (
            edit.routine,
            edit.routine_end,
            edit.module_end,
            edit.call,
        )
        if name
    ]
    patterns = [re.compile(rf"(?i)\b{re.escape(name)}\b") for name in names]
    found: list[Path] = []
    for path, text in texts.items():
        # Finding a routine parses its source: only the sources that name what
        # the place names are tried.
        if not all(pattern.search(text) for pattern in patterns):
            continue

        try:
            apply_edit(text, edit)
        except AmbiguousAnchor:
            if _edits_stay(edit):
                raise
            continue
        except ValueError:
            continue

        found.append(path)

    if len(found) != 1:
        place = names[0] if names else edit.at or edit.between
        raise ValueError(
            f"An edit that names no file finds its place ({place}) in {len(found)} sources"
            + (": " + ", ".join(path.name for path in found) if found else "")
        )
    return found[0]


def _run_git(directory: Path, *arguments: str) -> str:
    """Run a git command in a directory and return what it prints."""
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _check_revision(
    name: str, source: Path, revision: str, clean: bool
) -> None:
    """
    Check that an input is a git checkout of its revision or of a descendant.

    A ``clean`` one has to be exactly that revision, with no change and no
    untracked file.
    """
    try:
        head = _run_git(source, "rev-parse", "HEAD")
        based = (
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(source),
                    "merge-base",
                    "--is-ancestor",
                    revision,
                    head,
                ],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        changed = clean and _run_git(
            source, "status", "--porcelain", "--untracked-files=all"
        )
    except subprocess.CalledProcessError:
        raise ValueError(
            f"Input {name} must be a git checkout based on {revision}: {source}"
        ) from None

    if clean and (head != revision or changed):
        raise ValueError(
            f"Input {name} must be a clean checkout of {revision}: {source}"
        )

    if not based:
        raise ValueError(f"Input {name} must be based on {revision}: {source}")


def _copy_tree(
    source: Path, spec: Input, target: Path, origin: Path | None = None
) -> list[dict[str, Identity]]:
    """
    Copy what ``spec.copy`` names of ``source`` to ``target``.

    Without a list, all of it is copied. Of the files, only those with the
    suffixes or the names that ``spec`` lists are copied, where it lists
    suffixes. Returns one record for each file: its identity as ``original``
    and that of its copy as ``snapshot``. ``origin`` stands for ``source`` in
    the records, where ``source`` does not outlive the copy.
    """
    files: list[Path] = []
    for part in spec.copy if spec.copy is not None else (".",):
        root = source / part
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if path.is_file() and (
                not spec.suffixes
                or path.suffix.lower() in spec.suffixes
                or path.name in spec.names
            ):
                files.append(path)

    records: list[dict[str, Identity]] = []
    for path in files:
        output = target / path.relative_to(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        before: Identity = read_identity(path)
        shutil.copyfile(path, output)
        if (
            read_identity(path) != before
            or read_identity(output)["sha256"] != before["sha256"]
        ):
            raise ValueError("Source changed during snapshot: " + str(path))

        if origin is not None:
            before = {
                "path": f"{origin}:{path.relative_to(source)}",
                "sha256": before["sha256"],
            }
        records.append({"original": before, "snapshot": read_identity(output)})
    return records


def _unpack(
    name: str, archive: Path, spec: Input, target: Path
) -> list[dict[str, Identity]]:
    """
    Unpack an archive input and copy out of it.

    What its ``copy`` list names is copied to ``target``. An archive whose
    members all lie in one directory is unpacked without that directory.
    Returns the records of ``_copy_tree``.
    The archive's digest is not checked here: ``check_inputs`` checks it first.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as unpacked:
        try:
            with tarfile.open(archive) as members:
                members.extractall(unpacked, filter="data")
        except tarfile.TarError as error:
            raise ValueError(
                f"Input {name} is not a tar archive that unpacks safely: {archive}: {error}"
            ) from None

        entries = list(Path(unpacked).iterdir())
        root = (
            entries[0]
            if len(entries) == 1 and entries[0].is_dir()
            else Path(unpacked)
        )
        return _copy_tree(root, spec, target, origin=archive)


def _describe_input(spec: Input) -> str:
    """
    Say what the path of an input has to be.

    For an input with a revision that need not be clean: ``a checkout of
    ddb426f... or of a descendant, from https://...``.
    """
    if spec.sha256 is not None:
        what = f"the archive with sha256 {spec.sha256}"
    elif spec.revision is not None and spec.clean:
        what = f"a clean checkout of {spec.revision}"
    elif spec.revision is not None:
        what = f"a checkout of {spec.revision} or of a descendant"
    else:
        what = "its source tree"
    return what + (f", from {spec.url}" if spec.url else "")


def check_inputs(
    application: Application, given: Mapping[str, Path], names: Iterable[str]
) -> dict[str, Path]:
    """
    Check the paths given for the named inputs against the description.

    ``given`` are the paths that the command line gives for the inputs. An
    input with a ``revision`` has to be a git checkout of it or of a
    descendant, and exactly of it where it is ``clean``. An input with a
    ``sha256`` has to be an archive of that digest. Returns the resolved path
    of each input.
    """
    sources: dict[str, Path] = {}
    for name in sorted(names):
        spec = application.inputs[name]
        if name not in given:
            raise ValueError(
                f"Missing --input {name}=PATH, the path of "
                + _describe_input(spec)
            )

        source = given[name].resolve()
        if not source.exists():
            raise ValueError(f"Input {name} does not exist: {source}")

        if spec.revision is not None:
            _check_revision(name, source, spec.revision, spec.clean)

        if spec.sha256 is not None and (
            not source.is_file()
            or hashlib.sha256(source.read_bytes()).hexdigest() != spec.sha256
        ):
            raise ValueError(
                f"Input {name} must be {_describe_input(spec)}: {source}"
            )

        sources[name] = source
    return sources


def snapshot_inputs(
    application: Application,
    given: Mapping[str, Path],
    directory: Path,
    names: Iterable[str],
) -> tuple[dict[str, Path], dict[str, list[dict[str, Identity]]]]:
    """
    Copy the named inputs that have a ``copy`` list into ``directory``.

    An input without one is used in place. Each input is checked first (see
    ``check_inputs``). An input with a ``sha256`` is an archive, unpacked into
    ``directory``. ``given`` are the paths that the command line gives for
    the inputs. Returns the path at which each input is used and, for each
    copied input, the records of its files.
    """
    paths: dict[str, Path] = {}
    records: dict[str, list[dict[str, Identity]]] = {}
    for name, source in check_inputs(application, given, names).items():
        spec = application.inputs[name]
        if spec.sha256 is not None:
            records[name] = _unpack(name, source, spec, directory / name)
        elif spec.copy is None:
            paths[name] = source
            continue
        else:
            records[name] = _copy_tree(source, spec, directory / name)
        paths[name] = directory / name
    return paths, records


def _resolve(name: str, paths: Mapping[str, Path], root: Path) -> Path:
    """
    Find the path that a name of a description stands for.

    ``elmm:src/a.f90`` is ``src/a.f90`` in the tree of the input ``elmm``,
    whose path ``paths`` has, and ``sources/b.f90`` is relative to ``root``,
    the directory of the description.
    """
    if ":" in name:
        source, relative = name.split(":", 1)
        return paths[source] / relative
    return root / name


@dataclass(frozen=True)
class _Places:
    """
    Where the names of a description lead: into the trees of its inputs, or
    beside the description.
    """

    inputs: Mapping[str, Path]
    root: Path

    def resolve_name(self, name: str) -> Path:
        return _resolve(name, self.inputs, self.root)

    def resolve_names(self, names: Iterable[str]) -> list[Path]:
        return [self.resolve_name(name) for name in names]


@dataclass(frozen=True)
class _SourceNames:
    """The sources of an application, as its edits name them."""

    sources: Sequence[Path]
    places: _Places

    def locate(self, name: str) -> Path:
        """
        Find the source that an edit names.

        It names one by its path (``input:path``, ``directory/file``) or by a
        file name no other source has.
        """
        if ":" in name or "/" in name:
            return self.places.resolve_name(name).resolve()

        found = [path for path in self.sources if path.name == name]
        if len(found) != 1:
            raise ValueError(
                f"An edit names {name}, which is not the name of exactly one source"
            )
        return found[0]


def prepare(
    application: Application,
    given: Mapping[str, Path],
    directory: Path,
    *,
    variant: str,
    fortran: str,
    jobs: int = 1,
    earlier: Path | None = None,
) -> PreparedApplication:
    """
    Snapshot the inputs and write the resident sources and entries.

    All of it goes into ``directory``, which must not exist yet. ``given`` are
    the paths that the command line gives for the inputs, and ``fortran`` is
    the compiler that preprocesses the sources. Returns the record, which is
    also written as ``prepared.json`` and says what the preparation yields.
    With ``earlier``, the directory of another preparation, the two are
    compared once everything is written: what this one yields worse is an
    error.
    """
    if variant not in application.variants:
        raise ValueError(
            f"Unknown variant {variant!r}: expected one of "
            + ", ".join(application.variants)
        )

    # Check the earlier record before trying to create the new directory.
    before = None
    if earlier is not None:
        from compiler.resident.comparison import read_preparation

        try:
            before = read_preparation(earlier, earlier=True)
        except ValueError as error:
            raise ValueError(
                f"No preparation to compare with: {error}"
            ) from None

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    needed = application.collect_inputs_of(
        (
            *application.sources,
            *(application.addressable or ()),
            *application.build.include,
        )
    )
    paths, records = snapshot_inputs(
        application, given, directory / APPLICATION, needed
    )
    places = _Places(paths, application.root)

    # Each source by one path, however the description writes it: the compiler
    # names a source by where it is.
    sources = [path.resolve() for path in _list_sources(application, paths)]
    program = places.resolve_name(application.program).resolve()
    if program not in sources:
        raise ValueError(
            "The program is one of the sources: " + application.program
        )

    names = _SourceNames(sources, places)
    patches = _patch(application, names, directory)
    (directory / APPLICATION).mkdir(exist_ok=True)
    write_record(
        directory / APPLICATION / SOURCE_INPUTS,
        {"inputs": records, "patches": patches},
    )

    prepared = prepare_project(
        _build_project(application, names, variant),
        directory / RESIDENT,
        fortran=fortran,
        jobs=jobs,
    )
    nests = prepared["selection"]["nests"]

    # The entries the sources call: without those of a reduction whose nests did
    # not all compile.
    packages = json.loads((directory / RESIDENT / PACKAGES).read_text())
    shutil.copyfile(directory / RESIDENT / PACKAGES, directory / PACKAGES)

    # Where host statements of the selected routines get arrays back from the
    # device, for reading.
    write_record(
        directory / HOST_ACCESSES,
        [
            {key: item[key] for key in ("routine", "arrays", "text", "access")}
            for item in prepared["audit"]
        ],
    )

    entries = collect_entry_sequential(packages)
    result: PreparedApplication
    result = {
        "version": 3,
        "application": application.name,
        "description": str(application.description),
        "variant": variant,
        "inputs": {name: str(path) for name, path in paths.items()},
        "sources": [
            {**row, "sha256": read_identity(row["resident"])["sha256"]}
            for row in prepared["sources"]
        ],
        "program": str(program),
        "entry_directories": prepared["entries"],
        "packages": str(directory / PACKAGES),
        "yields": compute_yield(
            entries, prepared["selection"], prepared["audit"]
        ),
    }
    write_record(directory / PREPARED, result)
    print(
        "Prepared",
        len(result["entry_directories"]),
        "GPU entries covering",
        nests,
        "source loop nests",
        flush=True,
    )

    if earlier is not None and before is not None:
        from compiler.resident.comparison import (
            collect_preparation,
            print_comparison,
        )

        found = collect_preparation(
            result["yields"],
            entries,
            packages,
            prepared["selection"],
            prepared["audit"],
        )
        comparison = print_comparison(
            f"the one in {earlier}",
            before,
            "The preparation",
            found,
            raise_on_worse=True,
        )
        if (
            not comparison.better
            and not comparison.gather_costs
            and not comparison.entries_changed
        ):
            print(
                f"The preparation yields what the one in {earlier} does",
                flush=True,
            )
    return result


def _patch(
    application: Application, names: _SourceNames, directory: Path
) -> list[dict[str, Identity]]:
    """
    Apply the description's patches to the copies of the sources.

    The patches are the edits of both builds and the removal of what uses the
    ``generated`` modules. Returns, for each source they change, its identity
    ``before`` and ``after``. Raises ValueError for a source that is no copy in
    ``directory``: an input that is used in place is not changed.
    """
    texts = {path: path.read_text() for path in names.sources}
    patched = _apply_edits(texts, application.patches, names.locate)
    for path, text in texts.items():
        current = patched.get(path, text)
        if (
            changed := remove_generated(
                current, application.generated, path.name
            )
        ) != current:
            patched[path] = changed

    patches: list[dict[str, Identity]] = []
    for path, text in patched.items():
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(
                f"Refusing to patch uncopied input file in place: {path}"
            )

        before = read_identity(path)
        path.write_text(text)
        patches.append({"before": before, "after": read_identity(path)})
    return patches


def _make_rewrite(edit: Edit) -> Callable[[str], str]:
    """Make the function from text to text that makes one edit."""
    return lambda text: apply_edit(text, edit)


def _build_project(
    application: Application, names: _SourceNames, variant: str
) -> ResidentProject:
    """Build the project that the compiler prepares for an application."""
    rewrites: dict[Path, tuple[Callable[[str], str], ...]] = {}

    # The texts are read only where an edit names no file: its source is then
    # the one in which its place is found.
    texts = (
        {path: path.read_text() for path in names.sources}
        if any(not rewritten.file for rewritten in application.source_rewrites)
        else {}
    )
    for rewritten in application.source_rewrites:
        source = (
            names.locate(rewritten.file)
            if rewritten.file
            else find_source_of(texts, rewritten)
        )
        rewrites[source] = (
            *rewrites.get(source, ()),
            _make_rewrite(rewritten),
        )

    def apply_gpu_edits(texts: dict[Path, str]) -> dict[Path, str]:
        """
        Add the application's own residency code to the sources.

        The compiler calls it once the entry calls are in place.
        """
        return _apply_edits(
            texts, application.edits, names.locate, end_stays=True
        )

    places = names.places
    return ResidentProject(
        sources=tuple(names.sources),
        selection=application.selection,
        defines=application.variants[variant],
        include=tuple(places.resolve_names(application.build.include)),
        rewrites=rewrites,
        edit=apply_gpu_edits if application.edits else None,
        addressable=None
        if application.addressable is None
        else tuple(places.resolve_names(application.addressable)),
    )


def check_buildable_in(application: Application, directory: Path) -> None:
    """
    Check that a build's directory does not lie inside the description's own.

    A build copies the description's directory into its own.
    """
    if directory.resolve().is_relative_to(application.root.resolve()):
        raise ValueError(
            f"The build's directory lies in the description's, which the build copies: {directory}"
        )


def check_cxx_headers(application: Application, toolchain: Toolchain) -> None:
    """
    Refuse a build whose C++ compiler does not find a header it needs.

    The error names each missing header and where to get it.
    """
    headers = application.build.cxx_headers
    if not headers:
        return

    missing = toolchain.list_missing_cxx_headers(headers)
    if missing:
        raise ValueError(
            "\n".join(
                f"{toolchain.cxx} finds no header {name}: {headers[name]}"
                for name in missing
            )
        )


def build(
    application: Application,
    prepared: PreparedApplication,
    given: Mapping[str, Path],
    directory: Path,
    *,
    toolchain: Toolchain,
    jobs: int,
    strict_fp: bool = True,
    cache: Path | None = None,
) -> Built:
    """
    Compile the libraries and the executables of a prepared application.

    The native and the resident object library and each ``[[executable]]`` are
    built in ``directory``, where ``prepare`` wrote ``prepared``. ``given``
    are the paths that the command line gives for the inputs, of which the
    ones that the preparation did not need are snapshotted now.
    With ``strict_fp=False``, the native library uses the options of
    ``[build.native]``. The **Runtime library** comes from the **Build cache**
    ``cache``, where given. Returns the record also written as ``built.json``.
    """
    from compiler.resident.build import Executable as CMakeExecutable
    from compiler.resident.build import (
        Library,
        build_project,
        list_resident_sources,
        snapshot_directory,
        write_cmake_path,
    )

    if not re.fullmatch(r"[1-9][0-9]{1,2}[af]?", toolchain.architecture):
        raise ValueError("An explicit CUDA architecture is required")

    check_buildable_in(application, directory)
    check_cxx_headers(application, toolchain)
    directory = directory.resolve()
    for row in prepared["sources"]:
        if read_identity(row["resident"])["sha256"] != row["sha256"]:
            raise ValueError(
                "Prepared application source changed: " + row["resident"]
            )

    paths = {name: Path(path) for name, path in prepared["inputs"].items()}
    more, _records = snapshot_inputs(
        application,
        given,
        directory / APPLICATION,
        set(application.inputs) - set(paths),
    )
    paths.update(more)

    # The application's own files, as the build compiles them.
    places = _Places(
        paths, snapshot_directory(application.root, directory / OWN)
    )

    program = Path(prepared["program"])
    extra = places.resolve_names(application.build.extra_sources)
    missing = [str(path) for path in extra if not path.is_file()]
    if missing:
        raise ValueError(
            "The build names extra sources that do not exist: "
            + ", ".join(missing)
        )

    if application.clocked:
        extra.append(directory / RUNTIME_FOLDER / PHASE_CLOCK)

    # The sources of each object library: the main program is in neither.
    native = [
        Path(row["original"])
        for row in prepared["sources"]
        if Path(row["original"]) != program
    ] + extra
    compiled: PreparedProject = json.loads(
        (directory / RESIDENT / PREPARED).read_text()
    )
    resident = list_resident_sources(compiled, programs=(program,)) + extra
    resident += places.resolve_names(application.build.gpu.extra_sources)
    mains = _write_mains(application, prepared, directory)
    include = places.resolve_names(application.build.include)

    # The main programs are compiled from copies in the build: what the program
    # includes beside itself is in its directory.
    if program.parent not in include:
        include.append(program.parent)

    output = build_project(
        directory,
        application.name,
        [
            Library(
                NATIVE,
                tuple(native),
                link=(NATIVE_LIBRARIES,),
                **make_native_options(application.build, strict_fp),
            ),
            Library(
                RESIDENT_OBJECTS, tuple(resident), link=(NATIVE_LIBRARIES,)
            ),
        ],
        [
            CMakeExecutable(
                name, source, application.executables[index].library
            )
            for index, (name, source) in enumerate(mains.items())
        ],
        toolchain=toolchain,
        jobs=jobs,
        cache=cache,
        include_directories=include,
        definitions=application.variants[prepared["variant"]],
        fortran_options=application.build.fortran_options,
        gpu_link=application.build.gpu.link,
        prologue=_write_prologue(application, paths, write_cmake_path),
        source_options=_collect_source_options(application, prepared, places),
        strict_fp=strict_fp,
    )

    result: Built
    result = {
        "status": "PASS",
        "strict_fp": strict_fp,
        "binaries": {name: read_identity(output / name) for name in mains},
        "libraries": {
            path.name: read_identity(path)
            for path in sorted((output / "lib").glob("*.so"))
        }
        if (output / "lib").is_dir()
        else {},
    }
    write_record(directory / BUILT, result)
    print("Built native and resident executables:", output, flush=True)
    return result


def make_native_options(build: Build, strict_fp: bool) -> dict[str, Any]:
    """
    Make the keyword arguments that give the native object library its options.

    They are those of ``[build.native]``, and none for a strict build: the
    control of a build that is not strict is compiled as the application's own
    release build is. A strict build compiles it like the GPU build, whose
    values it is compared with one by one.
    """
    if strict_fp:
        return {}

    release = build.native
    return {
        "fortran_options": release.fortran_options or None,
        "c_options": release.c_options or None,
        "link_options": release.link_options,
    }


def _write_mains(
    application: Application, prepared: PreparedApplication, directory: Path
) -> dict[str, Path]:
    """
    Write the main program of each executable, with its edits, into the build.

    The edits are those of the options that the executable lists. Returns the
    file of each main program, ``<name>.f90`` in ``directory``, by the name of
    its executable.
    """
    program = Path(prepared["program"])
    resident_program = next(
        Path(row["resident"])
        for row in prepared["sources"]
        if row["original"] == str(program)
    )
    mains: dict[str, Path] = {}
    for executable in application.executables:
        text = (
            resident_program
            if executable.library == RESIDENT_OBJECTS
            else program
        ).read_text(encoding="utf-8")
        for name in executable.options:
            for edit in application.option_edits[name]:
                text = apply_edit(text, edit)

        if executable.library == RESIDENT_OBJECTS:
            # The directives that the edits brought; those of the source were
            # expanded when it was prepared.
            text, _directives = expand_directives(
                text, origin=program.stem.lower()
            )

        mains[executable.name] = directory / (executable.name + ".f90")
        mains[executable.name].write_text(text)
    return mains


def _write_prologue(
    application: Application,
    paths: Mapping[str, Path],
    write_cmake_path: Callable[[Path], str],
) -> list[str]:
    """
    Write the CMake lines that stand before the object libraries.

    They are the description's own lines, with the path of each input in
    place of its ``{input:NAME}``, and the lines of the system libraries that
    both object libraries link. For ``libraries = ["fftw3"]`` and
    ``link = ["OpenMP::OpenMP_Fortran"]`` the latter are:

        find_library(LIB_fftw3 NAMES fftw3 libfftw3.so.3 libfftw3.so.0 REQUIRED)
        add_library(native_libraries INTERFACE)
        target_link_libraries(native_libraries INTERFACE
            OpenMP::OpenMP_Fortran ${LIB_fftw3})

    where the last statement is one line.
    """
    prologue: list[str] = []
    for line in application.build.cmake.splitlines():
        for name, path in paths.items():
            line = line.replace("{input:" + name + "}", write_cmake_path(path))
        if line.strip():
            prologue.append(line)

    libraries = application.build.libraries
    versions = "".join(
        f" lib{{lib}}.so.{version}" for version in _LIBRARY_VERSIONS
    )
    prologue += [
        f"find_library(LIB_{lib} NAMES {lib}{versions.format(lib=lib)} REQUIRED)"
        for lib in libraries
    ]
    prologue += [
        f"add_library({NATIVE_LIBRARIES} INTERFACE)",
        f"target_link_libraries({NATIVE_LIBRARIES} INTERFACE "
        + " ".join(
            [
                *application.build.link,
                *("${LIB_" + lib + "}" for lib in libraries),
            ]
        )
        + ")",
    ]
    return prologue


def _collect_source_options(
    application: Application, prepared: PreparedApplication, places: _Places
) -> dict[Path, tuple[str, ...]]:
    """
    Collect the compile options of single sources, by the paths of the sources.

    The resident source made from one of them gets the same options.
    """
    resident_by_original = {
        Path(row["original"]).resolve(): Path(row["resident"]).resolve()
        for row in prepared["sources"]
    }
    options: dict[Path, tuple[str, ...]] = {}
    for name, values in application.build.source_options.items():
        resolved = places.resolve_name(name).resolve()
        options[resolved] = tuple(values)
        if resolved in resident_by_original:
            options[resident_by_original[resolved]] = tuple(values)
    return options
