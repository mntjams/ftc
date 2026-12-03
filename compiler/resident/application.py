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
    addressable = ["elmm:src/a.f90", ...]  # sources whose own arrays get the TARGET a binding needs

    [domain]                               # the residency domain (see ResidentDomain)
    module = "..."; object = "..."; check = "..."; prefix = "rk"

    [[held]]                               # arrays the domain binds itself
    procedure = "m::p"; array = "a"; handle = "state%a"

    [[selection]]                          # see Selection
    label = "rk"; procedures = [...]; minimum_nests = 131
    assume = [...]; inline = [...]; native_rejections = true

    [rewrites]                             # the compiler's loop rewrites, by file name
    "advection.f90" = ["tile_scratch"]

    [[patch]]    # edits of the snapshot itself: the native and the resident build see them
    [[rewrite]]  # edits of the preprocessed sources, before the compiler's passes
    [[edit]]     # edits after the entry calls are in place; may add residency directives

A pattern among the ``sources`` (``*``, ``?``, ``[...]`` in the file name)
stands for the files of its directory that match it and that ``exclude``
does not name, in the order of their names; a file that is also listed by
name keeps the place of its name. An application whose sources come and go
needs no list of them that way.

An edit names a ``file`` (a source's file name) and, optionally, the
``procedure`` it is confined to (``function = true`` for a function). It
locates a place by one of ``at`` (a piece of text, found once, tolerant of
layout), ``between`` (two pieces of text: from the start of the first to the
end of the second), ``call`` (the CALL statement of that procedure) or
``module_end`` (before ``END MODULE`` of that module), or, with none of
them, the whole procedure. ``action`` is ``before``, ``after`` or
``replace``; ``text`` or ``template`` (a file) is what is inserted, where a
replacement's ``{original}`` stands for what it replaces.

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
    extra = ["elmm:src/lapack.f"]          # sources the compiler does not read, in both libraries
    resident = ["sources/adapter.f90"]     # the application's own residency sources, in the resident library
    libraries = ["fftw3", "blas"]          # system libraries both libraries link
    link = ["OpenMP::OpenMP_Fortran"]      # targets both libraries link
    resident_link = ["CUDA::cudart"]       # targets the resident library links besides
    cmake = '''add_subdirectory({input:solver} solver)'''   # CMake lines before the libraries
    [build.source_options]
    "elmm:src/x.f90" = ["-O0"]

    [[executable]]                         # one per program to build
    name = "app"; library = "resident"; edits = ["timing"]
    [[program_edit.timing]]                # edits of the main program, by name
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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, TypedDict

from compiler.resident.anchors import (
    find_call_span,
    find_routine_span,
    find_unique_span,
)
from compiler.resident.configure import Identity
from compiler.resident.project import (
    DEFAULT_DOMAIN,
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
from compiler.scopes.resident_splice import ResidentDomain

_ACTIONS = {"before", "after", "replace"}
_LOCATORS = ("at", "between", "call", "module_end")


@dataclass(frozen=True)
class Edit:
    """One anchored change of a source (see the module's description)."""

    file: str
    action: str
    text: str
    procedure: str | None = None
    function: bool = False
    at: str | None = None
    between: tuple[str, str] | None = None
    call: str | None = None
    module_end: str | None = None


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
    name: str
    library: str
    edits: tuple[str, ...] = ()


@dataclass(frozen=True)
class Build:
    fortran_options: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    resident: tuple[str, ...] = ()
    libraries: tuple[str, ...] = ()
    link: tuple[str, ...] = ()
    resident_link: tuple[str, ...] = ()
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
    addressable: tuple[str, ...]
    # None for an application that keeps no residency state of its own (see ``DEFAULT_DOMAIN``).
    domain: ResidentDomain | None
    held: dict[tuple[str, str], str]
    selections: tuple[Selection, ...]
    rewrites: dict[str, tuple[str, ...]]
    patches: tuple[Edit, ...]
    source_rewrites: tuple[Edit, ...]
    edits: tuple[Edit, ...]
    build: Build
    executables: tuple[Executable, ...]
    program_edits: dict[str, tuple[Edit, ...]]
    # Patterns of files that the patterns among the sources do not stand for.
    exclude: tuple[str, ...] = ()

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


def _edit(table: Mapping[str, Any], root: Path, where: str) -> Edit:
    _keys(
        table,
        {
            "file",
            "procedure",
            "function",
            "action",
            "text",
            "template",
            *_LOCATORS,
        },
        where,
    )
    if table.get("action") not in _ACTIONS:
        raise ValueError(f"{where} needs an action: before, after or replace")
    if sum(key in table for key in _LOCATORS) > 1:
        raise ValueError(f"{where} locates its place in more than one way")
    if not any(key in table for key in _LOCATORS) and "procedure" not in table:
        raise ValueError(f"{where} locates no place")
    if ("text" in table) == ("template" in table):
        raise ValueError(f"{where} needs either a text or a template")
    text = (
        table["text"]
        if "text" in table
        else (root / table["template"]).read_text()
    )
    between = tuple(table["between"]) if "between" in table else None
    if between is not None and len(between) != 2:
        raise ValueError(f"{where}: between names two pieces of text")
    return Edit(
        table["file"],
        table["action"],
        text,
        table.get("procedure"),
        table.get("function", False),
        table.get("at"),
        between,
        table.get("call"),
        table.get("module_end"),
    )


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
            "domain",
            "held",
            "selection",
            "rewrites",
            "patch",
            "rewrite",
            "edit",
            "build",
            "executable",
            "program_edit",
            "exclude",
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
        inputs[name] = Input(
            name,
            table.get("url"),
            table.get("revision"),
            tuple(table["copy"]) if "copy" in table else None,
            tuple(table.get("suffixes", ())),
            tuple(table.get("names", ())),
            table.get("clean", False),
            table.get("sha256"),
        )
    variants = {
        name: tuple(table.get("defines", ()))
        for name, table in value.get("variants", {}).items()
    }
    selections: list[Selection] = []
    for table in value.get("selection", ()):
        _keys(
            table,
            {
                "label",
                "procedures",
                "minimum_nests",
                "native_rejections",
                "assume",
                "inline",
            },
            "selection",
        )
        selections.append(
            Selection(
                table["label"],
                tuple(table["procedures"]),
                table.get("minimum_nests", 0),
                table.get("native_rejections", True),
                tuple(table.get("assume", ())),
                tuple(table.get("inline", ())),
            )
        )
    domain = value.get("domain")
    if domain is not None:
        _keys(domain, {"module", "object", "check", "prefix"}, "domain")
        domain = ResidentDomain(**domain)
    held: dict[tuple[str, str], str] = {}
    for table in value.get("held", ()):
        _keys(table, {"procedure", "array", "handle"}, "held")
        held[table["procedure"], table["array"]] = table["handle"]
    build = value.get("build", {})
    _keys(
        build,
        {
            "fortran_options",
            "include",
            "extra",
            "resident",
            "libraries",
            "link",
            "resident_link",
            "cmake",
            "source_options",
        },
        "build",
    )
    fields: dict[str, Any] = {
        key: tuple(item) if isinstance(item, list) else item
        for key, item in build.items()
    }
    build = Build(**fields)
    executables: list[Executable] = []
    for table in value.get("executable", ()):
        _keys(table, {"name", "library", "edits"}, "executable")
        if table["library"] not in {"native", "resident"}:
            raise ValueError(
                f"Executable {table['name']} needs the native or the resident library"
            )
        executables.append(
            Executable(
                table["name"], table["library"], tuple(table.get("edits", ()))
            )
        )
    program_edits = {
        name: tuple(
            _edit(table, root, f"program_edit.{name}") for table in tables
        )
        for name, tables in value.get("program_edit", {}).items()
    }
    unknown = {
        name for executable in executables for name in executable.edits
    } - set(program_edits)
    if unknown:
        raise ValueError(
            "Executables name program edits that are not described: "
            + ", ".join(sorted(unknown))
        )
    application = Application(
        root,
        value["name"],
        inputs,
        variants,
        tuple(value["sources"]),
        value["program"],
        tuple(value.get("addressable", ())),
        domain,
        held,
        tuple(selections),
        {
            name: tuple(items)
            for name, items in value.get("rewrites", {}).items()
        },
        tuple(_edit(table, root, "patch") for table in value.get("patch", ())),
        tuple(
            _edit(table, root, "rewrite") for table in value.get("rewrite", ())
        ),
        tuple(_edit(table, root, "edit") for table in value.get("edit", ())),
        build,
        tuple(executables),
        program_edits,
        tuple(value.get("exclude", ())),
    )
    # Where patterns stand for sources, the files they stand for are known when the inputs are.
    if application.program not in application.sources and not any(
        map(_is_pattern, application.sources)
    ):
        raise ValueError(
            "The program is one of the sources: " + application.program
        )
    unknown = application.inputs_of(
        (
            *application.sources,
            *application.addressable,
            *build.include,
            *build.extra,
            *build.source_options,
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
        start, end, _raw, _arguments = find_call_span(
            text, edit.call, within_routine=edit.procedure
        )
    elif edit.module_end is not None:
        match = re.search(
            rf"(?im)^\s*end\s*module\s+{re.escape(edit.module_end)}\b", text
        )
        if match is None:
            raise ValueError(f"{edit.file}: no END MODULE {edit.module_end}")
        start = end = match.start()
    else:
        start, end = low, high
    if edit.action == "before":
        return text[:start] + edit.text + text[start:]
    if edit.action == "after":
        return text[:end] + edit.text + text[end:]
    return (
        text[:start]
        + edit.text.replace("{original}", text[start:end])
        + text[end:]
    )


def _edited(
    texts: Mapping[Path, str],
    edits: Iterable[Edit],
    locate: Callable[[str], Path],
) -> dict[Path, str]:
    """Apply edits to the texts of the paths ``locate`` gives for their files; returns the changed texts."""
    changed: dict[Path, str] = {}
    for edit in edits:
        path = locate(edit.file)
        if path not in texts:
            raise ValueError(
                "An edit names a file that is not a source: " + edit.file
            )
        changed[path] = apply_edit(changed.get(path, texts[path]), edit)
    return changed


def _identity(path: str | Path) -> Identity:
    path = Path(path).resolve(strict=True)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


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
        before: Identity = _identity(path)
        shutil.copyfile(path, output)
        if (
            _identity(path) != before
            or _identity(output)["sha256"] != before["sha256"]
        ):
            raise ValueError("Source changed during snapshot: " + str(path))
        if origin is not None:
            before = {
                "path": f"{origin}:{path.relative_to(source)}",
                "sha256": before["sha256"],
            }
        records.append({"original": before, "snapshot": _identity(output)})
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


def _compare_yield(
    found: Yield,
    earlier: Path,
    reasons: Mapping[str, list[str]],
    statements: Mapping[str, list[str]],
) -> None:
    """Say what a preparation yields better than an earlier one, and fail with what it yields worse."""
    record = earlier / "prepared.json"
    if not record.is_file():
        raise ValueError(f"No preparation to compare with: {record} is missing")
    before = json.loads(record.read_text()).get("yields")
    if before is None:
        raise ValueError(
            f"{record} does not say what its preparation yields: prepare it again"
        )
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
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    needed = application.inputs_of(
        (
            *application.sources,
            *application.addressable,
            *application.build.include,
        )
    )
    paths, records = snapshot_inputs(
        application, given, directory / "application", needed
    )
    sources = _sources(application, paths)
    program = _resolve(application.program, paths, application.root)
    if program not in sources:
        raise ValueError(
            "The program is one of the sources: " + application.program
        )

    def locate(name: str) -> Path:
        """The source an edit names: ``input:path``, or a file name no other source has."""
        if ":" in name:
            return _resolve(name, paths, application.root)
        found = [path for path in sources if path.name == name]
        if len(found) != 1:
            raise ValueError(
                f"An edit names {name}, which is not the name of exactly one source"
            )
        return found[0]

    patched = _edited(
        {path: path.read_text() for path in sources},
        application.patches,
        locate,
    )
    patches: list[dict[str, Identity]] = []
    for path, text in patched.items():
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(
                f"Refusing to patch uncopied input file in place: {path}"
            )
        before = _identity(path)
        path.write_text(text)
        patches.append({"before": before, "after": _identity(path)})
    (directory / "application").mkdir(exist_ok=True)
    (directory / "application" / "source-inputs.json").write_text(
        json.dumps({"inputs": records, "patches": patches}, indent=2) + "\n"
    )

    def rewrite(edits: Sequence[Edit]) -> Callable[[str], str]:
        def apply(text: str, edits: Sequence[Edit] = edits) -> str:
            for edit in edits:
                text = apply_edit(text, edit)
            return text

        return apply

    # The project names the sources it rewrites by file name.
    rewrites: dict[str, tuple[str | Callable[[str], str], ...]] = {
        locate(name).name: tuple(items)
        for name, items in application.rewrites.items()
    }
    for rewritten in application.source_rewrites:
        name = locate(rewritten.file).name
        rewrites[name] = (*rewrites.get(name, ()), rewrite((rewritten,)))

    def edit(texts: dict[Path, str]) -> dict[Path, str]:
        """The application's own residency code, added once the entry calls are in place."""
        return _edited(texts, application.edits, locate)

    project = ResidentProject(
        sources=tuple(sources),
        selections=application.selections,
        defines=application.variants[variant],
        include=tuple(
            _resolve(name, paths, application.root)
            for name in application.build.include
        ),
        domain=application.domain or DEFAULT_DOMAIN,
        rewrites=rewrites,
        edit=edit if application.edits else None,
        held=application.held,
        addressable=tuple(
            _resolve(name, paths, application.root)
            for name in application.addressable
        ),
    )
    prepared = prepare_project(
        project, directory / "resident", fortran=fortran, jobs=jobs
    )
    for row in prepared["selections"]:
        print(
            "Generated",
            row["label"],
            row["entries"],
            "entries covering",
            row["nests"],
            "source nests",
            flush=True,
        )
    labels = [selection.label for selection in application.selections]
    packages = [
        json.loads(
            (
                directory
                / "resident"
                / (label + "-entries")
                / "device-entries.json"
            ).read_text()
        )
        for label in labels
    ]
    (directory / "packages.json").write_text(
        json.dumps(packages, indent=2) + "\n"
    )
    # Where host statements of the selected procedures get arrays back from the device, for reading.
    (directory / "host-accesses.json").write_text(
        json.dumps(
            [
                {
                    key: item[key]
                    for key in ("procedure", "arrays", "text", "access")
                }
                for item in prepared["audit"]
            ],
            indent=2,
        )
        + "\n"
    )
    result: PreparedApplication
    result = {
        "version": 3,
        "application": application.name,
        "variant": variant,
        "inputs": {name: str(path) for name, path in paths.items()},
        "sources": [
            {**row, "sha256": _identity(row["resident"])["sha256"]}
            for row in prepared["sources"]
        ],
        "program": str(program),
        "entry_directories": prepared["entries"],
        "packages": str(directory / "packages.json"),
        "yields": yield_of(packages, prepared["selections"], prepared["audit"]),
    }
    (directory / "prepared.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        "Prepared", len(result["entry_directories"]), "GPU entries", flush=True
    )
    if earlier is not None:
        _compare_yield(
            result["yields"],
            earlier,
            reasons_of(prepared["selections"]),
            statements_of(prepared["audit"]),
        )
    return result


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
    directory = directory.resolve()
    for row in prepared["sources"]:
        if _identity(row["resident"])["sha256"] != row["sha256"]:
            raise ValueError(
                "Prepared application source changed: " + row["resident"]
            )
    paths = {name: Path(path) for name, path in prepared["inputs"].items()}
    others = set(application.inputs) - set(paths)
    more, _records = snapshot_inputs(
        application, given, directory / "application", others
    )
    paths.update(more)
    runtime = snapshot_directory(
        Path(__file__).resolve().parents[1] / "runtime", directory / "runtime"
    )
    # The application's own files, as the build compiles them.
    own = snapshot_directory(application.root, directory / "own")
    program = Path(prepared["program"])
    resident_program = next(
        Path(row["resident"])
        for row in prepared["sources"]
        if row["original"] == str(program)
    )
    extra = [
        path
        for path in (
            _resolve(name, paths, own) for name in application.build.extra
        )
        if path.is_file()
    ]
    native = [
        Path(row["original"])
        for row in prepared["sources"]
        if row["original"] is not None and Path(row["original"]) != program
    ] + extra
    compiled: PreparedProject = json.loads(
        (directory / "resident" / "prepared.json").read_text()
    )
    resident = resident_sources(compiled, runtime, programs=(program,)) + extra
    resident += [
        _resolve(name, paths, own) for name in application.build.resident
    ]

    mains: dict[str, Path] = {}
    for executable in application.executables:
        text = (
            resident_program if executable.library == "resident" else program
        ).read_text(encoding="utf-8")
        for name in executable.edits:
            for edit in application.program_edits[name]:
                text = apply_edit(text, edit)
        mains[executable.name] = directory / (executable.name + ".f90")
        mains[executable.name].write_text(text)

    prologue: list[str] = []
    for line in application.build.cmake.splitlines():
        for name, path in paths.items():
            line = line.replace("{input:" + name + "}", cmake_path(path))
        if line.strip():
            prologue.append(line)

    libraries = application.build.libraries
    prologue += [
        f"find_library(LIB_{lib} NAMES {lib} lib{lib}.so.3 lib{lib}.so.0 REQUIRED)"
        for lib in libraries
    ]
    prologue += [
        "add_library(native_libraries INTERFACE)",
        "target_link_libraries(native_libraries INTERFACE "
        + " ".join(
            [
                *application.build.link,
                *("${LIB_" + lib + "}" for lib in libraries),
            ]
        )
        + ")",
    ]
    include = [_resolve(name, paths, own) for name in application.build.include]
    # The main programs are compiled from copies in the build: what the program includes beside itself is in its
    # directory.
    if program.parent not in include:
        include.append(program.parent)
    resident_by_original = {
        Path(row["original"]).resolve(): Path(row["resident"]).resolve()
        for row in prepared["sources"]
        if row["original"] is not None
    }
    resolved_source_options: dict[Path, tuple[str, ...]] = {}
    for name, options in application.build.source_options.items():
        resolved = _resolve(name, paths, own).resolve()
        resolved_source_options[resolved] = tuple(options)
        if resolved in resident_by_original:
            resolved_source_options[resident_by_original[resolved]] = tuple(
                options
            )
    text = cmake_lists(
        application.name,
        [
            ObjectLibrary("native", tuple(native), link=("native_libraries",)),
            ObjectLibrary(
                "resident",
                tuple(resident),
                link=("native_libraries", *application.build.resident_link),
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
        prologue=prologue,
        source_options=resolved_source_options,
        strict_fp=strict_fp,
    )
    (directory / "CMakeLists.txt").write_text(text)
    inputs = {
        str(path): _identity(path)["sha256"]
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
        _identity(path)["sha256"] != digest for path, digest in inputs.items()
    ):
        raise ValueError("Build source changed during compilation")
    result: Built
    result = {
        "status": "PASS",
        "strict_fp": strict_fp,
        "binaries": {name: _identity(output / name) for name in mains},
        "libraries": {
            path.name: _identity(path)
            for path in sorted((output / "lib").glob("*.so"))
        }
        if (output / "lib").is_dir()
        else {},
    }
    (directory / "built.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Built native and resident executables:", output, flush=True)
    return result
