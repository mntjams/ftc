"""Adapt an application to the resident build from a description of it in TOML.

The description names the source trees an application is built from, the
sources the compiler reads, the procedures whose loop nests become entries,
the edits that connect the entries to the application's own code, and the
build. ``prepare`` writes the resident sources; ``build`` compiles them with
the application's native control. ``python -m compiler.resident`` runs both.

A description (paths are relative to the file; ``input:path`` names a file
of an input tree)::

    name = "ELMM"                          # the CMake project

    [inputs.elmm]                          # a source tree, given as --input elmm=PATH
    url = "https://..."                    # where its pinned revision comes from
    revision = "ddb426f..."                # a git checkout of it, or of a descendant, is required
    copy = ["src"]                         # what of it the build snapshots; without, it is used in place
    suffixes = [".f90", ".c"]              # only files with these suffixes are copied
    clean = true                           # a git checkout of exactly ``revision``, without changes

    [inputs.suite]                         # an archive, given as --input suite=FILE
    url = "https://.../suite.tar.gz"
    sha256 = "..."                         # its digest; it is unpacked, and ``copy`` copies out of it

    [variants.dp]                          # --variant dp; the first is the default
    defines = ["DPREC"]

    sources = ["elmm:src/*.f90", ...]      # what the compiler reads: files, or patterns of file names
    exclude = ["elmm:src/*-inc.f90"]       # what of the patterns' files is no source
    program = "elmm:src/main.f90"          # the one of them that is the main program: in no library
    generated = ["BuildInfo"]              # modules that the application's own build generates (see below)
    addressable = ["elmm:src/a.f90", ...]  # the only sources whose own arrays get the TARGET a binding needs;
                                           # without the key, those of every source

    [selection]
    procedures = ["Step", "Walls::*"]      # the procedures whose loop nests become entries
    inline = ["Halo"]                      # those whose statements take the place of their calls from them
    reach = ["Step"]                       # those selected with all they call where their entries run
    reorder_sums = ["*"]                   # those whose sums of reals may be summed in parts, in any order
    minimum_nests = 131                    # the number of source loop nests that entries must cover

    [[assume]]                             # procedures, selected as well, and what usually holds when they run
    procedures = ["Faces"]
    conditions = ["kind(west) == PERIODIC"]

    [[edit]]     # one change of a source; who gets it is said below
    [[rewrite]]  # edits of the preprocessed sources of the GPU build, before the compiler's passes

In the headers, ``[table]`` is one table (``[inputs.elmm]``: the table of the
input ``elmm``) and ``[[table]]`` one entry of a list: each ``[[edit]]`` adds
an edit, each ``[[executable]]`` an executable.

An application has two builds. The ``native`` one is the application as its
sources are, compiled for the host: the control. The ``gpu`` one is what the
compiler makes of them, with the selected loop nests as entries that run on
the device and keep their arrays there.

An ``[[assume]]`` table lists procedures and conditions that are expected to
hold when they run. Each of the procedures gets a second version of its body
without the IF branches the conditions decide. It tests the conditions in
every call and runs that version where they hold, and its body as written
otherwise: a run in which they do not hold is still right, and slower. What
is refused, and what is not checked (a called procedure that changes a tested
module variable during the call), is in ``compiler.resident.specialize``.

A procedure is named by its name alone (``Step``: the procedure of that name
in whichever module it stands, or in the main program), an internal procedure
after its host (``Step::inner``), and several by a pattern (``Walls::*``: the
procedures of that module); see ``Selection`` for the qualified names these
stand for, and for ``inline``, ``reach``, ``reorder_sums`` and the assumed conditions. A
procedure that ``reach`` names is selected with all it calls where its
entries run, wherever that stands, so that the list need not follow the
application's procedures as they move, split and appear.

A pattern among the ``sources`` (``*``, ``?``, ``[...]`` in the file name)
stands for the files of its directory that match it and that ``exclude``
does not name, in the order of their names; a file that is also listed by
name keeps the place of its name. An application whose sources come and go
needs no list of them that way.

A module in ``generated`` is one that the application's own build writes and
this one does not, such as one that records how the program was built: its
USE statements go, and so does every CALL statement of a procedure they
import, a one-line IF around it included. A USE statement of it lists what
it imports (``only:``), and an imported name that stands anywhere but in a
CALL statement is an error. Sources that use none of these modules need
nothing.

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

The place is, optionally, in the ``procedure`` it is confined to
(``function = true`` for a function). It is one of ``at`` (a piece of text,
found once, tolerant of layout), ``between`` (two pieces of text: from the
start of the first to the end of the second), ``call`` (the CALL statement
of that procedure), ``module_end`` (before ``END MODULE`` of that module),
``procedure_end`` (the END statement of that procedure) or, with none of
them, the whole procedure. It is in the one source in which it is found; a
``file`` (a source's file name) says which, where several sources have it.
``action`` is ``before``, ``after`` or ``replace``; a directive, and what
goes at the end of a module, go ``before`` unless it says otherwise.

What goes there is one of:

``template``
    The text of a file, put exactly where the place is. In a replacement,
    ``{original}`` stands for what it replaces.
``directive``
    A residency directive (``compiler.resident.directives``): ``enter``,
    ``stay if(ready)``, ``close``. A ``stay`` ends with the ``procedure``
    the edit names, unless an edit puts ``end stay`` in that procedure.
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
``procedure`` (or in the whole ``file``), one thread runs each OpenMP loop
that sums one of them (see ``serial_reductions``), so that two runs add in
one order.

A preparation writes down what it made of the selected procedures, as
``yields`` in its ``prepared.json``: the loop nests of each that entries cover
and those that stay on the host, the loops that entries run one iteration
after another, and the host statements that take arrays from the device, end
the stay on it or bring every value back (see ``yields``). Sources that
changed under the description may still take every edit and lose what it was
written for, and so may a change of the compiler: ``--compare DIRECTORY``
says what the preparation has worse and better than the one in that
directory, procedure by procedure, and fails where something is worse.

The build::

    [build]
    fortran_options = ["-O3", "-fopenmp"]
    include = ["elmm:src"]                 # where included files are found, in preparation and in the build
    extra_sources = ["elmm:src/lapack.f"]  # sources that are compiled as they are: the compiler does not read
                                           # them (C, fixed-form Fortran)
    libraries = ["fftw3", "blas"]          # system libraries, found by name and linked
    link = ["OpenMP::OpenMP_Fortran"]      # what else is linked, as CMake names it: targets or libraries
    cmake = "solver.cmake"                 # a file of CMake lines that stand before the builds' targets, where
                                           # {input:NAME} is the path of an input
    [build.source_options]
    "elmm:src/x.f90" = ["-O0"]

    [build.gpu]                            # what the GPU build alone compiles and links besides
    extra_sources = ["sources/adapter.f90"]
    link = ["CUDA::cudart"]

    [build.native]                         # the options of the native build where the build is not strict
    fortran_options = ["-O3", "-ffast-math", "-fopenmp", "-flto"]  # in place of those of [build]
    c_options = ["-O3", "-fopenmp", "-flto"]                       # in place of the build's own for C
    link_options = ["-flto"]                                       # what linking its executables adds

    [[executable]]                         # one per program to build
    name = "app"
    kind = "gpu"                           # the build it is of: "gpu" or "native"
    options = ["timing"]                   # the options whose edits its main program gets

``[build]`` is of both builds. ``[build.gpu]`` adds to it for the GPU build
alone, with the keys ``extra_sources`` and ``link``: the application's own code
for the device and what that needs. The native build has no sources of its own
and links nothing of its own: the GPU build is compiled from the same sources
and links what it links.

``[build.native]`` holds only options: those the native build is compiled and
linked with where the build is not strict (``--fast-fp``), which are the ones
of the application's own release build. The control of a measurement is then
the application as its authors build it, with whatever that takes (``-ffast-math``,
``-march=native``, link-time optimization). A strict build does not read the
table: it compiles both builds with the options of ``[build]``, so that their
values can be compared one by one.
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
from typing import Any, TypedDict, TypeVar

from compiler.resident.anchors import (
    find_all_calls,
    find_routine_span,
    find_unique_span,
    strip_inline_comment,
)
from compiler.resident.build import NATIVE
from compiler.resident.build import RESIDENT as RESIDENT_OBJECTS
from compiler.resident.directives import expand_directives
from compiler.resident.editing import (
    CHARACTER_LITERAL,
    code_of,
    name_pattern,
    top_level_parts,
)
from compiler.resident.files import Identity, identity, write_record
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
    compare,
    reasons_of,
    statements_of,
    yield_of,
)

_ACTIONS = {"before", "after", "replace"}
# The builds of an application, as a description names them: the application as its sources are, and the one
# whose selected loop nests run on the device.
GPU = "gpu"
_BUILDS = (NATIVE, GPU)
# The keys that say who gets an edit; without one, the GPU build.
_SCOPE = ("builds", "option")
_Value = TypeVar("_Value", str, bool, int)
_Default = TypeVar("_Default")
# The runtime's source that the ``phase`` and ``report`` edits call.
PHASE_CLOCK = "phase_clock.f90"
# What a build's directory holds: the copies of the inputs, the preparation, the runtime, the description's own
# files, and the records of each step.
APPLICATION, RESIDENT, RUNTIME, OWN = (
    "application",
    "resident",
    "runtime",
    "own",
)
SOURCE_INPUTS, HOST_ACCESSES, BUILT = (
    "source-inputs.json",
    "host-accesses.json",
    "built.json",
)
# The interface target of what both object libraries of a build link.
NATIVE_LIBRARIES = "native_libraries"
# The versions of a system library's file that a build accepts besides the unversioned one.
_LIBRARY_VERSIONS = (3, 0)
_LOCATORS = ("at", "between", "call", "module_end", "procedure_end")
# What an edit puts at its place: a file's text, or what the compiler writes for one of these.
_WRITTEN = ("directive", "phase", "report", "dump", "checksum")
_CONTENTS = ("template", *_WRITTEN, "serial_reductions")
_PHASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}\Z")
_OMP_DO = re.compile(r"(?i)([ \t]*)!\$omp[ \t]+do\b(.*?)[ \t]*\Z")
_OMP_END_DO = re.compile(r"(?i)[ \t]*!\$omp[ \t]+end[ \t]*do\b")
_REDUCTION = re.compile(r"(?i)\breduction[ \t]*\(([^:()]+):([^()]*)\)")


@dataclass(frozen=True)
class Edit:
    """One change of a source at a place in it (see the module's description)."""

    file: str
    action: str
    # A template's text, put exactly where the place is.
    text: str = ""
    procedure: str | None = None
    function: bool = False
    at: str | None = None
    between: tuple[str, str] | None = None
    call: str | None = None
    module_end: str | None = None
    procedure_end: str | None = None
    # What the compiler wrote: lines of their own before or after the lines of the place, indented like them.
    lines: tuple[str, ...] = ()
    # The scalars whose OpenMP reductions one thread sums (see ``serial_reductions``).
    serial: tuple[str, ...] = ()
    # Whether the lines call the phase clock, which the build then compiles with the application.
    clock: bool = False


@dataclass(frozen=True)
class Input:
    """A source tree an application is built from."""

    name: str
    url: str | None = None
    revision: str | None = None
    copy: tuple[str, ...] | None = None
    suffixes: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    clean: bool = False
    sha256: str | None = None


@dataclass(frozen=True)
class Executable:
    """A program to build: the main program of one build, with the edits of the options it lists."""

    name: str
    kind: str
    options: tuple[str, ...] = ()

    @property
    def library(self) -> str:
        """The object library that its main program is linked with."""
        return RESIDENT_OBJECTS if self.kind == GPU else NATIVE


@dataclass(frozen=True)
class GpuBuild:
    """What the GPU build alone compiles and links, besides what both builds do."""

    extra_sources: tuple[str, ...] = ()
    link: tuple[str, ...] = ()


@dataclass(frozen=True)
class NativeBuild:
    """The options of the native build where the build is not strict: those of the application's own release build."""

    fortran_options: tuple[str, ...] = ()
    c_options: tuple[str, ...] = ()
    link_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Build:
    """How both builds are compiled and linked, what the GPU build adds, and the native build's release options."""

    fortran_options: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    extra_sources: tuple[str, ...] = ()
    libraries: tuple[str, ...] = ()
    link: tuple[str, ...] = ()
    gpu: GpuBuild = GpuBuild()
    native: NativeBuild = NativeBuild()
    cmake: str = ""
    source_options: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {}
    )


@dataclass(frozen=True)
class Application:
    """An application's description, read from its TOML file (see ``load``)."""

    root: Path
    name: str
    inputs: dict[str, Input]
    variants: dict[str, tuple[str, ...]]
    sources: tuple[str, ...]
    program: str
    # None for every source.
    addressable: tuple[str, ...] | None
    selection: Selection
    # The edits of both builds: of the copies of the sources, before the compiler reads them.
    patches: tuple[Edit, ...]
    source_rewrites: tuple[Edit, ...]
    # The edits of the GPU build alone: of its sources, once the entry calls are in place.
    edits: tuple[Edit, ...]
    build: Build
    executables: tuple[Executable, ...]
    # The edits of each option: of the main program of the executables that list it.
    option_edits: dict[str, tuple[Edit, ...]]
    # Patterns of files that the patterns among the sources do not stand for.
    exclude: tuple[str, ...] = ()
    # Modules that the application's own build generates and this one goes without (see ``without_generated``).
    generated: tuple[str, ...] = ()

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

    def inputs_of(self, names: Iterable[str]) -> set[str]:
        """The inputs that the ``input:path`` names refer to."""
        return {name.split(":", 1)[0] for name in names if ":" in name}


class PreparedSource(ResidentSource):
    """A source of the resident build, with the digest of its ``resident`` file when it was prepared."""

    sha256: str


class PreparedApplication(TypedDict):
    """What ``prepare`` returns and writes as ``prepared.json``; ``build`` reads it."""

    version: int
    application: str
    variant: str
    inputs: dict[str, str]
    sources: list[PreparedSource]
    program: str
    entry_directories: list[str]
    packages: str
    # What the preparation made of the selected procedures (see ``compiler.resident.yields``).
    yields: Yield


class Built(TypedDict):
    """What ``build`` returns and writes as ``built.json``."""

    status: str
    strict_fp: bool
    binaries: dict[str, Identity]
    libraries: dict[str, Identity]


def _keys(
    table: Mapping[str, object], allowed: Iterable[str], where: str
) -> None:
    unknown = set(table) - set(allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys in {where}: " + ", ".join(sorted(unknown))
        )


def _strings(table: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    """The list of strings under a key, or none where the key is absent."""
    value = table.get(key, ())
    if not isinstance(value, list | tuple) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(f"{where}: {key} is a list of strings")
    return tuple(value)


def _string(table: Mapping[str, Any], key: str, where: str) -> str:
    """The string under a key that has to be there."""
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where} needs {key}, a string")
    return value


# What the value of a key may be, as a message says it.
_KINDS = {str: "a string", bool: "true or false", int: "a whole number"}


def _optional[_Value: (str, bool, int), _Default](
    table: Mapping[str, Any],
    key: str,
    kind: type[_Value],
    default: _Default,
    where: str,
) -> _Value | _Default:
    """The value under a key, which is of ``kind``, or ``default`` where the key is absent."""
    if key not in table:
        return default
    value = table[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ValueError(f"{where}: {key} is {_KINDS[kind]}")
    return value


def _dump(names: Sequence[str]) -> tuple[str, ...]:
    """The statements that write allocatable arrays out whole, where they are allocated.

    Each array goes to ``fields-<name>.bin`` as its bytes, beside
    ``fields-<name>.shape`` with its storage size, shape and bounds. A name is
    one the place of the statements sees, or ``Module::name``.
    """
    uses: list[str] = []
    writes: list[str] = []
    for item in names:
        module, _, name = item.rpartition("::")
        local = f"fort_dump_{name}" if module else name
        if module:
            uses.append(f"  use {module}, only: {local} => {name}")
        writes += [
            f"  if (allocated({local})) then",
            f"    open(newunit=fort_dump_unit, file='fields-{name}.bin', access='stream', form='unformatted', &",
            "         status='new')",
            f"    write(fort_dump_unit) {local}",
            "    close(fort_dump_unit)",
            f"    open(newunit=fort_dump_unit, file='fields-{name}.shape', status='new')",
            f"    write(fort_dump_unit, *) storage_size({local}), shape({local}), lbound({local}), ubound({local})",
            "    close(fort_dump_unit)",
            "  end if",
        ]
    return ("block", *uses, "  integer :: fort_dump_unit", *writes, "end block")


def _clock(call: str) -> tuple[str, ...]:
    """The statements that call a procedure of the phase clock (``compiler/runtime/phase_clock.f90``)."""
    return (
        "block",
        f"  use fort_phase_clock, only: {call.split('(')[0]}",
        f"  call {call}",
        "end block",
    )


def _written(table: Mapping[str, Any], where: str) -> tuple[str, ...]:
    """The lines the compiler writes for the one of ``_WRITTEN`` that an edit names."""
    if "directive" in table:
        line = "!$fort " + " ".join(_string(table, "directive", where).split())
        try:
            expand_directives(line + "\n")
        except ValueError as error:
            raise ValueError(
                f"{where}: no residency directive: {table['directive']!r} ({error})"
            ) from None
        return (line,)
    if "phase" in table:
        if not _PHASE.match(_string(table, "phase", where)):
            raise ValueError(
                f"{where}: a phase has a name of letters, digits and spaces: {table['phase']!r}"
            )
        return _clock(f'fort_phase_begin("{table["phase"]}")')
    if "report" in table:
        if table["report"] != "phases":
            raise ValueError(f"{where}: what is reported is the phases")
        return _clock("fort_phase_report()")
    if "dump" in table:
        return _dump(_strings(table, "dump", where))
    return tuple(
        f"write(*, '(a, es24.16)') 'checksum {name.lower()}: ', sum([real({name}, kind=8)])"
        for name in _strings(table, "checksum", where)
    )


def _edit(table: Mapping[str, Any], root: Path, where: str) -> Edit:
    _keys(
        table,
        {"file", "procedure", "function", "action", *_CONTENTS, *_LOCATORS},
        where,
    )
    if sum(key in table for key in _CONTENTS) != 1:
        raise ValueError(f"{where} needs one of " + ", ".join(_CONTENTS))
    if sum(key in table for key in _LOCATORS) > 1:
        raise ValueError(f"{where} locates its place in more than one way")
    located = {
        key: _optional(table, key, str, None, where)
        for key in ("procedure", "at", "call", "module_end", "procedure_end")
    }
    file, function = (
        _optional(table, "file", str, "", where),
        _optional(table, "function", bool, False, where),
    )
    if "serial_reductions" in table:
        if "action" in table or any(key in table for key in _LOCATORS):
            raise ValueError(
                f"{where}: reductions are made serial in a file or in a procedure of it"
            )
        return Edit(
            file,
            "replace",
            function=function,
            **located,
            serial=_strings(table, "serial_reductions", where),
        )
    written = any(key in table for key in _WRITTEN)
    # A directive, and what goes at the end of a module, goes before its place unless the edit says otherwise.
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
    if not any(key in table for key in _LOCATORS) and "procedure" not in table:
        raise ValueError(f"{where} locates no place")
    if "module_end" in table and table["action"] != "before":
        raise ValueError(
            f"{where}: what goes at the end of a module goes before its END MODULE"
        )
    between = _strings(table, "between", where) if "between" in table else None
    if between is not None and len(between) != 2:
        raise ValueError(f"{where}: between names two pieces of text")
    return Edit(
        file,
        table["action"],
        ""
        if written
        else (root / _string(table, "template", where)).read_text(),
        function=function,
        between=(between[0], between[1]) if between else None,
        **located,
        lines=_written(table, where) if written else (),
        clock="phase" in table or "report" in table,
    )


def _of_both_builds(table: Mapping[str, Any]) -> bool:
    """Whether an edit is of both builds; it is of the GPU build alone otherwise.

    ``builds`` lists builds, by name or by pattern (``"*"``). The native build is compiled from the copies of
    the sources, which the compiler reads for the GPU build as well: no edit is of the native build alone.
    """
    if "builds" not in table:
        return False
    named = _strings(table, "builds", "edit")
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


_STAY = re.compile(r"(?i)\s*stay\b")
_END_STAY = re.compile(r"(?i)\s*end\s*stay\s*\Z")


def _edits(tables: Sequence[Mapping[str, Any]], root: Path) -> tuple[Edit, ...]:
    """The edits of a description: a stay that an edit opens in a procedure ends with the procedure, unless an
    edit ends it there."""
    edits = [_edit(table, root, "edit") for table in tables]
    ended = {
        (
            table.get("file", ""),
            (
                table.get("procedure") or table.get("procedure_end") or ""
            ).lower(),
        )
        for table in tables
        if _END_STAY.match(table.get("directive", ""))
    }
    for table in tables:
        if not _STAY.match(table.get("directive", "")):
            continue
        procedure = table.get("procedure")
        if procedure is None:
            if not ended:
                raise ValueError(
                    f"edit: the stay {table['directive']!r} names no procedure for it to end with, and no edit ends it"
                )
            continue
        if (table.get("file", ""), procedure.lower()) not in ended:
            edits.append(
                _edit(
                    {
                        key: value
                        for key, value in table.items()
                        if key in {"file", "function"}
                    }
                    | {"procedure_end": procedure, "directive": "end stay"},
                    root,
                    "edit",
                )
            )
    return tuple(edits)


def load(path: Path) -> Application:
    """Read and check an application's description."""
    path = path.resolve(strict=True)
    root = path.parent
    value = tomllib.loads(path.read_text(encoding="utf-8"))
    _keys(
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
        _keys(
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
            _optional(table, "url", str, None, where),
            _optional(table, "revision", str, None, where),
            _strings(table, "copy", where) if "copy" in table else None,
            _strings(table, "suffixes", where),
            _strings(table, "names", where),
            _optional(table, "clean", bool, False, where),
            _optional(table, "sha256", str, None, where),
        )
    variants: dict[str, tuple[str, ...]] = {}
    for name, table in value.get("variants", {}).items():
        _keys(table, {"defines"}, f"variants.{name}")
        variants[name] = _strings(table, "defines", f"variants.{name}")
    selected = value.get("selection", {})
    _keys(
        selected,
        {"procedures", "inline", "minimum_nests", "reach", "reorder_sums"},
        "selection",
    )
    inline = _strings(selected, "inline", "selection")
    assumptions: list[Assumption] = []
    for table in value.get("assume", ()):
        _keys(table, {"procedures", "conditions"}, "assume")
        if not table.get("procedures") or not table.get("conditions"):
            raise ValueError(
                "assume names procedures and the conditions that usually hold when they run"
            )
        assumptions.append(
            Assumption(
                _strings(table, "procedures", "assume"),
                _strings(table, "conditions", "assume"),
            )
        )
    selection = Selection(
        _strings(selected, "procedures", "selection"),
        inline,
        tuple(assumptions),
        _optional(selected, "minimum_nests", int, 0, "selection"),
        reach=_strings(selected, "reach", "selection"),
        reorder_sums=_strings(selected, "reorder_sums", "selection"),
    )
    build = value.get("build", {})
    _keys(
        build,
        {
            "fortran_options",
            "include",
            "extra_sources",
            "libraries",
            "link",
            "cmake",
            "source_options",
            GPU,
            NATIVE,
        },
        "build",
    )
    fields: dict[str, Any] = {
        key: _strings(build, key, "build")
        for key in build
        if key not in {"cmake", "source_options", GPU, NATIVE}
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
            *(_strings(release, key, "build.native") for key in options)
        )
    if GPU in build:
        added = build[GPU]
        if not isinstance(added, dict):
            raise ValueError(
                "build.gpu is a table: what the GPU build alone compiles and links"
            )
        _keys(added, {"extra_sources", "link"}, "build.gpu")
        fields["gpu"] = GpuBuild(
            _strings(added, "extra_sources", "build.gpu"),
            _strings(added, "link", "build.gpu"),
        )
    if "cmake" in build:
        fields["cmake"] = (root / _string(build, "cmake", "build")).read_text(
            encoding="utf-8"
        )
    if "source_options" in build:
        fields["source_options"] = {
            name: _strings(
                build["source_options"], name, "build.source_options"
            )
            for name in build["source_options"]
        }
    build = Build(**fields)
    executables: list[Executable] = []
    for table in value.get("executable", ()):
        _keys(table, {"name", "kind", "options"}, "executable")
        name = _string(table, "name", "executable")
        if table.get("kind") not in _BUILDS:
            raise ValueError(
                f"Executable {name} needs its kind: " + " or ".join(_BUILDS)
            )
        if any(name == other.name for other in executables):
            raise ValueError(f"Two executables are called {name}")
        executables.append(
            Executable(
                name, table["kind"], _strings(table, "options", "executable")
            )
        )
    # Each edit goes to the builds or to the option it names, in the order of the description.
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
            option = _string(table, "option", "edit")
            option_edits[option] = (
                *option_edits.get(option, ()),
                _edit(plain, root, f"edit of the option {option}"),
            )
        elif _of_both_builds(table):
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
        root,
        _string(value, "name", path.name),
        inputs,
        variants,
        _strings(value, "sources", path.name),
        _string(value, "program", path.name),
        _strings(value, "addressable", path.name)
        if "addressable" in value
        else None,
        selection,
        tuple(_edit(table, root, "edit") for table in shared),
        tuple(
            _edit(table, root, "rewrite") for table in value.get("rewrite", ())
        ),
        _edits(own, root),
        build,
        tuple(executables),
        option_edits,
        _strings(value, "exclude", path.name),
        _strings(value, "generated", path.name),
    )
    # Where patterns stand for sources, the files they stand for are known when the inputs are.
    if application.program not in application.sources and not any(
        map(_is_pattern, application.sources)
    ):
        raise ValueError(
            "The program is one of the sources: " + application.program
        )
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
    unknown = application.inputs_of(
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


def _sources(application: Application, paths: Mapping[str, Path]) -> list[Path]:
    """The application's sources as files: each name, and the files each pattern stands for."""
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


def serial_reductions(text: str, names: Sequence[str], where: str) -> str:
    """The text with the OpenMP loops that sum the scalars ``names`` run by one thread.

    A loop under ``!$omp do reduction(+: s)`` adds its terms to ``s`` in an
    order the threads decide: two runs of one executable differ in rounding.
    Under ``!$omp master``, with a barrier after it, the terms are added in
    the order of the source. The ``!$fort reduction`` line that takes the
    place of the clause says the order is free where the device sums them.
    """
    lines = text.splitlines(keepends=True)
    wanted = {name.lower() for name in names}
    found: set[str] = set()
    index = 0
    while index < len(lines):
        opening = _OMP_DO.match(lines[index].rstrip("\r\n"))
        clause = _REDUCTION.search(opening.group(2)) if opening else None
        summed = (
            {name.strip().lower() for name in clause.group(2).split(",")}
            if clause
            else set()
        )
        if opening is None or clause is None or not summed & wanted:
            index += 1
            continue
        if (
            opening.group(2)[: clause.start()]
            + opening.group(2)[clause.end() :]
        ).strip():
            raise ValueError(
                f"{where}: a loop with more clauses than its reduction is not made serial: "
                + lines[index].strip()
            )
        end = next(
            (
                later
                for later in range(index + 1, len(lines))
                if _OMP_END_DO.match(lines[later])
                or _OMP_DO.match(lines[later].rstrip("\r\n"))
            ),
            None,
        )
        if end is None or not _OMP_END_DO.match(lines[end]):
            raise ValueError(
                f"{where}: no END DO directive ends the loop of "
                + lines[index].strip()
            )
        indent = opening.group(1)
        operator, scalars = (
            clause.group(1).strip(),
            ", ".join(name.strip() for name in clause.group(2).split(",")),
        )
        lines[index] = (
            f"{indent}!$omp master\n{indent}!$fort reduction({operator}: {scalars})\n"
        )
        lines[end] = f"{indent}!$omp end master\n{indent}!$omp barrier\n"
        found |= summed & wanted
        index = end + 1
    if wanted - found:
        raise ValueError(
            f"{where}: no OpenMP loop sums " + ", ".join(sorted(wanted - found))
        )
    return "".join(lines)


_USE = re.compile(
    r"(?is)\s*use\b\s*(?:,\s*(?:non_)?intrinsic\s*)?(?:::)?\s*(\w+)\s*(?:,\s*only\s*:(.*))?\Z"
)
_LOGICAL_IF = re.compile(r"(?is)\s*if\s*\(.*\)\s*\Z")


def without_generated(text: str, modules: Iterable[str], where: str) -> str:
    """The text without its USE statements of ``modules`` and without the CALL statements of what they import.

    A call goes with its whole lines, and so does a one-line IF whose
    statement it is. Raises ValueError where such a USE statement lists
    nothing it imports, or where an imported name stands elsewhere.
    """
    wanted = {name.lower() for name in modules}
    if not wanted or not name_pattern(wanted).search(text):
        return text
    lines = text.splitlines(keepends=True)
    starts = [0, *(found.end() for found in re.finditer("\n", text))]
    gone: set[int] = set()
    imported: dict[str, str] = {}
    index = 0
    while index < len(lines):
        first, code = index, code_of(lines[index]).rstrip()
        while code.endswith("&") and index + 1 < len(lines):
            index += 1
            code = code[:-1] + code_of(lines[index]).strip().removeprefix("&")
        index += 1
        found = _USE.match(code)
        if found is None or found.group(1).lower() not in wanted:
            continue
        if found.group(2) is None:
            raise ValueError(
                f"{where}: USE {found.group(1)} lists nothing it imports, so what calls it is not known"
            )
        for start, end in top_level_parts(found.group(2), ","):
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
            leading = (
                code_of(lines[first - 1]).rstrip().endswith("&")
                if first
                else False
            )
            if (
                leading
                or (before.strip() and not _LOGICAL_IF.match(before))
                or code_of(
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
        pattern = name_pattern(imported)
        for line in kept:
            used = pattern.search(CHARACTER_LITERAL.sub("", code_of(line)))
            if used is not None:
                raise ValueError(
                    f"{where}: {used.group(0)} of the generated module {imported[used.group(0).lower()]} "
                    "stands elsewhere than in a CALL statement"
                )
    return "".join(kept)


def _beside(text: str, start: int, end: int, edit: Edit) -> str:
    """The text with an edit's lines before the lines of ``text[start:end]`` or after them, indented like them."""
    first = text.rfind("\n", 0, start) + 1
    indent = re.match(r"[ \t]*", text[first:]).group()
    block = "".join(f"{indent}{line}\n" for line in edit.lines)
    if edit.action == "before":
        if first and strip_inline_comment(
            text[text.rfind("\n", 0, first - 1) + 1 : first - 1]
        )[0].rstrip().endswith("&"):
            raise ValueError(
                f"{edit.file or 'The program'}: the place of an edit begins in a statement that "
                "goes on from the line before"
            )
        return text[:first] + block + text[first:]
    last = (
        end
        if end > start and text[end - 1] == "\n"
        else text.find("\n", end) + 1
    )
    if not last:
        text, last = text + "\n", len(text) + 1
    if (
        strip_inline_comment(
            text[text.rfind("\n", 0, last - 1) + 1 : last - 1]
        )[0]
        .rstrip()
        .endswith("&")
    ):
        raise ValueError(
            f"{edit.file or 'The program'}: the place of an edit ends in a statement that goes on"
        )
    return text[:last] + block + text[last:]


def apply_edit(text: str, edit: Edit) -> str:
    """The text with one edit made; raises ValueError where its place is not found exactly once."""
    low, high = 0, len(text)
    if edit.procedure is not None:
        low, high = find_routine_span(
            text,
            edit.procedure,
            kind="function" if edit.function else "subroutine",
        )
    region = text[low:high]
    if edit.serial:
        return (
            text[:low]
            + serial_reductions(region, edit.serial, edit.file or "The program")
            + text[high:]
        )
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
            raise ValueError(
                f"{edit.file or 'The program'}: expected one call to {edit.call}"
                + (
                    f" in {edit.procedure}"
                    if edit.procedure is not None
                    else ""
                )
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
    elif edit.procedure_end is not None:
        end = find_routine_span(
            text,
            edit.procedure_end,
            kind="function" if edit.function else "subroutine",
        )[1]
        start = text.rfind("\n", 0, end) + 1
    else:
        start, end = low, high
    if edit.lines:
        return _beside(text, start, end, edit)
    if edit.action == "before":
        return text[:start] + edit.text + text[start:]
    if edit.action == "after":
        return text[:end] + edit.text + text[end:]
    replacement = edit.text.replace("{original}", text[start:end])
    # A file's text ends its last line; what it replaces may end in the middle of one.
    if replacement.endswith("\n") and not text[start:end].endswith("\n"):
        replacement = replacement[:-1]
    return text[:start] + replacement + text[end:]


def _edited(
    texts: Mapping[Path, str],
    edits: Iterable[Edit],
    locate: Callable[[str], Path],
) -> dict[Path, str]:
    """Apply edits to the texts of the paths ``locate`` gives for their files; returns the changed texts.

    An edit that names no file applies to the one source in which its place
    is found.
    """
    changed: dict[Path, str] = {}
    for edit in edits:
        current = {
            path: changed.get(path, text) for path, text in texts.items()
        }
        path = locate(edit.file) if edit.file else placed_in(current, edit)
        if path not in texts:
            raise ValueError(
                "An edit names a file that is not a source: " + edit.file
            )
        changed[path] = apply_edit(current[path], edit)
    return changed


def placed_in(texts: Mapping[Path, str], edit: Edit) -> Path:
    """The one of the texts in which an edit finds its place."""
    names = [
        re.compile(rf"(?i)\b{re.escape(name)}\b")
        for name in (
            edit.procedure,
            edit.procedure_end,
            edit.module_end,
            edit.call,
        )
        if name
    ]
    found: list[Path] = []
    for path, text in texts.items():
        # Finding a procedure parses its source: only the sources that name what the place names are tried.
        if not all(name.search(text) for name in names):
            continue
        try:
            apply_edit(text, edit)
        except ValueError:
            continue
        found.append(path)
    if len(found) != 1:
        place = (
            edit.procedure
            or edit.procedure_end
            or edit.module_end
            or edit.call
            or edit.at
            or edit.between
        )
        raise ValueError(
            f"An edit that names no file finds its place ({place}) in {len(found)} sources"
            + (": " + ", ".join(path.name for path in found) if found else "")
        )
    return found[0]


def _git(directory: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _check_revision(
    name: str, source: Path, revision: str, clean: bool
) -> None:
    """An input is a git checkout of its revision or of a descendant; a ``clean`` one is exactly that revision."""
    try:
        head = _git(source, "rev-parse", "HEAD")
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
        changed = clean and _git(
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
    """Copy what ``spec.copy`` names of ``source`` (all of it, without a list) to ``target``; return the records.

    ``origin`` stands for ``source`` in the records, where ``source`` does not outlive the copy.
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
        before: Identity = identity(path)
        shutil.copyfile(path, output)
        if (
            identity(path) != before
            or identity(output)["sha256"] != before["sha256"]
        ):
            raise ValueError("Source changed during snapshot: " + str(path))
        if origin is not None:
            before = {
                "path": f"{origin}:{path.relative_to(source)}",
                "sha256": before["sha256"],
            }
        records.append({"original": before, "snapshot": identity(output)})
    return records


def _unpack(
    name: str, archive: Path, spec: Input, target: Path
) -> list[dict[str, Identity]]:
    """Check an archive input against its digest and copy what its ``copy`` list names out of it; return the records.

    An archive whose members all lie in one directory is unpacked without that directory.
    """
    if (
        not archive.is_file()
        or hashlib.sha256(archive.read_bytes()).hexdigest() != spec.sha256
    ):
        raise ValueError(
            f"Input {name} must be the archive with sha256 {spec.sha256}: {archive}"
        )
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


def snapshot_inputs(
    application: Application,
    given: Mapping[str, Path],
    directory: Path,
    names: Iterable[str],
) -> tuple[dict[str, Path], dict[str, list[dict[str, Identity]]]]:
    """Copy the named inputs that have a ``copy`` list into ``directory``; return the path of each input.

    An input without one is used in place. An input with a ``revision`` is checked against it first. An input with
    a ``sha256`` is an archive of that digest, unpacked into ``directory``.
    """
    paths: dict[str, Path] = {}
    records: dict[str, list[dict[str, Identity]]] = {}
    for name in sorted(names):
        spec = application.inputs[name]
        if name not in given:
            raise ValueError(f"Missing --input {name}=PATH")
        source = given[name].resolve(strict=True)
        if spec.revision is not None:
            _check_revision(name, source, spec.revision, spec.clean)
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
    """The path an ``input:path`` name, or a path relative to the description, stands for."""
    if ":" in name:
        source, relative = name.split(":", 1)
        return paths[source] / relative
    return root / name


@dataclass(frozen=True)
class _Places:
    """Where the names of a description lead: into the trees of its inputs, or beside the description."""

    inputs: Mapping[str, Path]
    root: Path

    def of(self, name: str) -> Path:
        return _resolve(name, self.inputs, self.root)

    def each(self, names: Iterable[str]) -> list[Path]:
        return [self.of(name) for name in names]


@dataclass(frozen=True)
class _SourceNames:
    """The sources of an application, as its edits name them."""

    sources: Sequence[Path]
    places: _Places

    def locate(self, name: str) -> Path:
        """The source an edit names: by its path (``input:path``, ``directory/file``) or by a file name no other has."""
        if ":" in name or "/" in name:
            return self.places.of(name).resolve()
        found = [path for path in self.sources if path.name == name]
        if len(found) != 1:
            raise ValueError(
                f"An edit names {name}, which is not the name of exactly one source"
            )
        return found[0]


def _earlier_yield(earlier: Path) -> Yield:
    """What the preparation in a directory yields."""
    record = earlier / PREPARED
    if not record.is_file():
        raise ValueError(f"No preparation to compare with: {record} is missing")
    before = json.loads(record.read_text()).get("yields")
    if before is None:
        raise ValueError(
            f"{record} does not say what its preparation yields: prepare it again"
        )
    return before


def _compare_yield(
    found: Yield,
    earlier: Path,
    before: Yield,
    reasons: Mapping[str, list[str]],
    statements: Mapping[str, list[str]],
) -> None:
    """Say what a preparation yields better than an earlier one, and fail with what it yields worse."""
    worse, better = compare(before, found, reasons, statements)
    for line in better:
        print(f"Better than in {earlier}:", line, flush=True)
    if worse:
        raise ValueError(
            f"The preparation yields less than the one in {earlier}:\n"
            + "".join(f"  {line}\n" for line in worse).rstrip("\n")
        )
    if not better:
        print(
            "The preparation yields what the one in",
            earlier,
            "does",
            flush=True,
        )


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
    """Snapshot the inputs and write the resident sources and entries into ``directory``; return the record.

    The record says what the preparation yields. With ``earlier``, the
    directory of another preparation, the two are compared once everything
    is written: what this one yields worse is an error.
    """
    if variant not in application.variants:
        raise ValueError(
            f"Unknown variant {variant!r}: expected one of "
            + ", ".join(application.variants)
        )
    # Before the work, not after it.
    before = _earlier_yield(earlier) if earlier is not None else None
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    needed = application.inputs_of(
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
    # Each source by one path, however the description spells it: the compiler names a source by where it is.
    sources = [path.resolve() for path in _sources(application, paths)]
    program = places.of(application.program).resolve()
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
        _project(application, names, variant),
        directory / RESIDENT,
        fortran=fortran,
        jobs=jobs,
    )
    nests = prepared["selection"]["nests"]
    # The entries the sources call: without those of a reduction whose nests did not all compile.
    packages = json.loads((directory / RESIDENT / PACKAGES).read_text())
    shutil.copyfile(directory / RESIDENT / PACKAGES, directory / PACKAGES)
    # Where host statements of the selected procedures get arrays back from the device, for reading.
    write_record(
        directory / HOST_ACCESSES,
        [
            {
                key: item[key]
                for key in ("procedure", "arrays", "text", "access")
            }
            for item in prepared["audit"]
        ],
    )
    result: PreparedApplication
    result = {
        "version": 3,
        "application": application.name,
        "variant": variant,
        "inputs": {name: str(path) for name, path in paths.items()},
        "sources": [
            {**row, "sha256": identity(row["resident"])["sha256"]}
            for row in prepared["sources"]
        ],
        "program": str(program),
        "entry_directories": prepared["entries"],
        "packages": str(directory / PACKAGES),
        "yields": yield_of(packages, prepared["selection"], prepared["audit"]),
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
        _compare_yield(
            result["yields"],
            earlier,
            before,
            reasons_of(prepared["selection"]),
            statements_of(prepared["audit"]),
        )
    return result


def _patch(
    application: Application, names: _SourceNames, directory: Path
) -> list[dict[str, Identity]]:
    """Apply the description's patches to the copies of the sources; the identity of each before and after."""
    texts = {path: path.read_text() for path in names.sources}
    patched = _edited(texts, application.patches, names.locate)
    for path, text in texts.items():
        current = patched.get(path, text)
        if (
            changed := without_generated(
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
        before = identity(path)
        path.write_text(text)
        patches.append({"before": before, "after": identity(path)})
    return patches


def _rewrite(edit: Edit) -> Callable[[str], str]:
    """One edit as a function from text to text."""
    return lambda text: apply_edit(text, edit)


def _project(
    application: Application, names: _SourceNames, variant: str
) -> ResidentProject:
    """The project that the compiler prepares for an application."""
    rewrites: dict[Path, tuple[Callable[[str], str], ...]] = {}
    texts = (
        {path: path.read_text() for path in names.sources}
        if any(not rewritten.file for rewritten in application.source_rewrites)
        else {}
    )
    for rewritten in application.source_rewrites:
        source = (
            names.locate(rewritten.file)
            if rewritten.file
            else placed_in(texts, rewritten)
        )
        rewrites[source] = (*rewrites.get(source, ()), _rewrite(rewritten))

    def edit(texts: dict[Path, str]) -> dict[Path, str]:
        """The application's own residency code, added once the entry calls are in place."""
        return _edited(texts, application.edits, names.locate)

    places = names.places
    return ResidentProject(
        sources=tuple(names.sources),
        selection=application.selection,
        defines=application.variants[variant],
        include=tuple(places.each(application.build.include)),
        rewrites=rewrites,
        edit=edit if application.edits else None,
        addressable=None
        if application.addressable is None
        else tuple(places.each(application.addressable)),
    )


def buildable_in(application: Application, directory: Path) -> None:
    """Refuse a build directory inside the description's own, which a build copies into its directory."""
    if directory.resolve().is_relative_to(application.root.resolve()):
        raise ValueError(
            f"The build's directory lies in the description's, which the build copies: {directory}"
        )


def build(
    application: Application,
    prepared: PreparedApplication,
    given: Mapping[str, Path],
    directory: Path,
    *,
    fortran: str,
    cxx: str,
    nvcc: str,
    architecture: str,
    jobs: int,
    strict_fp: bool = True,
) -> Built:
    """Compile the native and resident libraries and the executables of a prepared application."""
    from compiler.resident.build import Executable as CMakeExecutable
    from compiler.resident.build import (
        ObjectLibrary,
        cmake_lists,
        cmake_path,
        configure_and_compile,
        resident_sources,
        snapshot_directory,
    )

    if not re.fullmatch(r"[1-9][0-9]{1,2}[af]?", architecture):
        raise ValueError("An explicit CUDA architecture is required")
    buildable_in(application, directory)
    directory = directory.resolve()
    for row in prepared["sources"]:
        if identity(row["resident"])["sha256"] != row["sha256"]:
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
    runtime = snapshot_directory(
        Path(__file__).resolve().parents[1] / RUNTIME, directory / RUNTIME
    )
    # The application's own files, as the build compiles them.
    places = _Places(
        paths, snapshot_directory(application.root, directory / OWN)
    )
    program = Path(prepared["program"])
    extra = places.each(application.build.extra_sources)
    missing = [str(path) for path in extra if not path.is_file()]
    if missing:
        raise ValueError(
            "The build names extra sources that do not exist: "
            + ", ".join(missing)
        )
    if application.clocked:
        extra.append(runtime / PHASE_CLOCK)
    native = [
        Path(row["original"])
        for row in prepared["sources"]
        if row["original"] is not None and Path(row["original"]) != program
    ] + extra
    compiled: PreparedProject = json.loads(
        (directory / RESIDENT / PREPARED).read_text()
    )
    resident = resident_sources(compiled, runtime, programs=(program,)) + extra
    resident += places.each(application.build.gpu.extra_sources)
    mains = _mains(application, prepared, directory)
    include = places.each(application.build.include)
    # The main programs are compiled from copies in the build: what the program includes beside itself is in its
    # directory.
    if program.parent not in include:
        include.append(program.parent)
    text = cmake_lists(
        application.name,
        [
            ObjectLibrary(
                NATIVE,
                tuple(native),
                link=(NATIVE_LIBRARIES,),
                **native_options(application.build, strict_fp),
            ),
            ObjectLibrary(
                RESIDENT_OBJECTS,
                tuple(resident),
                link=(NATIVE_LIBRARIES, *application.build.gpu.link),
            ),
        ],
        [
            CMakeExecutable(
                name, source, application.executables[index].library
            )
            for index, (name, source) in enumerate(mains.items())
        ],
        include_directories=(*include, runtime),
        definitions=application.variants[prepared["variant"]],
        fortran_options=application.build.fortran_options,
        prologue=_prologue(application, paths, cmake_path),
        source_options=_source_options(application, prepared, places),
        strict_fp=strict_fp,
    )
    (directory / "CMakeLists.txt").write_text(text)
    inputs = {
        str(path): identity(path)["sha256"]
        for path in {*native, *resident, *mains.values()}
    }
    output = configure_and_compile(
        directory,
        fortran=fortran,
        cxx=cxx,
        nvcc=nvcc,
        architecture=architecture,
        jobs=jobs,
    )
    if any(
        identity(path)["sha256"] != digest for path, digest in inputs.items()
    ):
        raise ValueError("Build source changed during compilation")
    result: Built
    result = {
        "status": "PASS",
        "strict_fp": strict_fp,
        "binaries": {name: identity(output / name) for name in mains},
        "libraries": {
            path.name: identity(path)
            for path in sorted((output / "lib").glob("*.so"))
        }
        if (output / "lib").is_dir()
        else {},
    }
    write_record(directory / BUILT, result)
    print("Built native and resident executables:", output, flush=True)
    return result


def native_options(build: Build, strict_fp: bool) -> dict[str, Any]:
    """The options of the native object library, where they are not the build's: those of ``[build.native]``.

    The control of a build that is not strict is compiled as the application's own release build is. A strict
    build compiles it like the GPU build, whose values it is compared with one by one.
    """
    if strict_fp:
        return {}
    release = build.native
    return {
        "fortran_options": release.fortran_options or None,
        "c_options": release.c_options or None,
        "link_options": release.link_options,
    }


def _mains(
    application: Application, prepared: PreparedApplication, directory: Path
) -> dict[str, Path]:
    """Write the main program of each executable, with its edits, into the build; their files by executable."""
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
            # The directives that the edits brought; those of the source were expanded when it was prepared.
            text, _directives = expand_directives(
                text, origin=program.stem.lower()
            )
        mains[executable.name] = directory / (executable.name + ".f90")
        mains[executable.name].write_text(text)
    return mains


def _prologue(
    application: Application,
    paths: Mapping[str, Path],
    cmake_path: Callable[[Path], str],
) -> list[str]:
    """The CMake lines before the libraries: the description's own, and the system libraries both link."""
    prologue: list[str] = []
    for line in application.build.cmake.splitlines():
        for name, path in paths.items():
            line = line.replace("{input:" + name + "}", cmake_path(path))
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


def _source_options(
    application: Application, prepared: PreparedApplication, places: _Places
) -> dict[Path, tuple[str, ...]]:
    """The compile options of single sources, for each such source and for its resident version."""
    resident_by_original = {
        Path(row["original"]).resolve(): Path(row["resident"]).resolve()
        for row in prepared["sources"]
        if row["original"] is not None
    }
    options: dict[Path, tuple[str, ...]] = {}
    for name, values in application.build.source_options.items():
        resolved = places.of(name).resolve()
        options[resolved] = tuple(values)
        if resolved in resident_by_original:
            options[resident_by_original[resolved]] = tuple(values)
    return options
