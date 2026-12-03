"""Prepare the sources of an application whose selected loop nests stay on the device.

A ``ResidentProject`` names the application's Fortran sources and the
procedures whose loop nests become compiled entries. ``prepare`` preprocesses
the sources, exports and compiles the entries, puts their calls back in place
and expands the residency directives. What it returns says which file the
resident build compiles for each original source and which entry directories
to add; ``compiler.resident.build`` turns that into executables.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from itertools import count
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from compiler.frontend.syntax import parse_fortran
from compiler.resident.array_statements import lower_array_statements
from compiler.resident.configure import configure_sources, distinct_name
from compiler.resident.directives import expand_directives
from compiler.resident.helpers import prepare_helpers
from compiler.resident.inlining import InlineRecord, inline_calls
from compiler.resident.private_arrays import expand_private_arrays
from compiler.resident.procedures import (
    holds_selected,
    integer_variables,
    procedures_of,
)
from compiler.resident.reductions import LOWERED_NESTS, lower_reductions, switch
from compiler.resident.rewrites import inline_tile_scratch_nests
from compiler.resident.specialize import integer_parameters, specialize
from compiler.resident.storage import addressable_arrays, lend_storage
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compiling_pool,
    export_resident_entries,
    host_statement_id,
    pass_scalars_by_value,
)
from compiler.scopes.resident_splice import (
    ResidentDomain,
    may_be_kept,
    splice_resident_entries,
)

# The domain of an application that keeps no residency state of its own; the
# runtime provides this module (``resident_application.f90``).
DEFAULT_DOMAIN = ResidentDomain(
    "fort_resident_application", "resident", "resident_require"
)

# What ``ResidentProject.edit`` returns: the texts it changed, by original path, and the sources it adds, by
# plain file name.
EditedTexts = Mapping[Path | str, str] | Mapping[Path, str] | Mapping[str, str]
# What the audit says a piece of host code needs: the names of the arrays, the kind of access, and the records
# of those arrays for ``resident_splice.host_access_block``.
_Need = tuple[list[str], str, list[dict[str, Any]]]


class ResidentSource(TypedDict):
    """A source: its ``original`` file (None for one an edit added) and the ``resident`` file built in its place."""

    original: str | None
    resident: str
    changed: bool


class DomainRecord(TypedDict):
    """The residency domain of a prepared project; ``default`` when it is ``DEFAULT_DOMAIN``."""

    module: str
    object: str
    default: bool


class SelectionSummary(TypedDict):
    """What a selection compiled (see ``_summary``)."""

    label: str
    entries: int
    nests: int
    rejected: list[dict[str, Any]]
    descended: NotRequired[list[dict[str, Any]]]


class AuditFinding(TypedDict):
    """A host statement that touches an array an entry binds (see ``audit``)."""

    id: str
    procedure: str
    source: str
    first_line: int
    last_line: int
    arrays: list[str]
    calls: list[str]
    text: str
    access: str
    # The statement's record, for the access generated around it; taken out before the report.
    statement: NotRequired[dict[str, Any]]


class PreparedProject(TypedDict):
    """What ``prepare`` returns and writes as ``prepared.json``."""

    version: int
    kind: str
    defines: list[str]
    domain: DomainRecord
    sources: list[ResidentSource]
    entries: list[str]
    selections: list[SelectionSummary]
    directives: int
    audit: list[AuditFinding]
    inlined: list[InlineRecord]
    helpers: list[dict[str, Any]]
    array_statements: list[dict[str, Any]]
    reductions: list[dict[str, Any]]
    private_arrays: list[dict[str, Any]]
    temporaries: list[dict[str, str]]


@dataclass(frozen=True)
class Selection:
    """Procedures whose loop nests become entries, and how their entries are compiled.

    ``procedures`` are ``module::name`` values or globs over them; an internal
    procedure is ``host::name`` after its host's name, an external procedure
    ``$external::name``. ``minimum_nests`` is the number of source loop nests that
    must end up compiled; fewer is an error, so lost coverage is not silent.
    With ``native_rejections`` off, a nest the compiler rejects is left exactly
    as it is, for code the activation condition makes unreachable. ``assume``
    lists comparisons ``<expression> <relation> <integer constant>``, or LOGICAL
    variables and their negations, that usually hold
    when the procedures run: each procedure gets a second version of its body
    with the branches they decide folded away, used while they hold, so that
    loop nests the branches kept apart can share an entry and a launch (see
    ``compiler.resident.specialize``). The procedures are then exact names.
    ``inline`` names procedures (``module::name``) whose calls from the
    selection's procedures are replaced by their statements, so that the nests
    of several calls in a row can share entries and launches (see
    ``compiler.resident.inlining``); a call that cannot be replaced exactly
    stays a call.
    """

    label: str
    procedures: tuple[str, ...]
    minimum_nests: int = 0
    native_rejections: bool = True
    assume: tuple[str, ...] = ()
    inline: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResidentProject:
    """An application and what of it stays on the device.

    ``sources`` are all Fortran sources that the selected procedures and the
    modules they use live in. ``rewrites`` maps a source file name to the
    rewrites applied to it before export: the name of the compiler's loop
    rewrite (``tile_scratch``) or functions from text to text. ``edit(texts)`` gets the text of every source, by original path,
    after the entry calls are in place and before directives are expanded; it
    returns the texts it changed, and may add new sources under a plain file
    name. It is how directives and residency code reach sources the
    application does not own. ``native(region, original)`` may return the
    replacement for a rejected nest instead of the default, which publishes
    the device values first. ``held`` maps ``(procedure, array name)`` to a
    handle expression for arrays the domain binds itself. ``addressable`` lists
    the sources whose own arrays (module arrays, allocatable locals) get the
    TARGET attribute a binding needs, as paths or, where a file name is
    unique, as names; None means every source. Dummy arrays get it in every
    source (see ``storage.addressable_arrays``).
    ``include`` lists the directories that preprocessing searches for included
    files after each source's own.
    """

    sources: tuple[Path, ...]
    selections: tuple[Selection, ...]
    defines: tuple[str, ...] = ()
    include: tuple[Path, ...] = ()
    domain: ResidentDomain = DEFAULT_DOMAIN
    rewrites: Mapping[str, tuple[str | Callable[[str], str], ...]] = field(
        default_factory=lambda: {}
    )
    edit: Callable[[dict[Path, str]], EditedTexts] | None = None
    native: Callable[[dict[str, Any], str], str | None] | None = None
    held: Mapping[tuple[str, str], str] = field(default_factory=lambda: {})
    addressable: tuple[str | Path, ...] | None = None


def _rewrite(name: str | Callable[[str], str], text: str) -> str:
    if callable(name):
        return name(text)
    if name == "tile_scratch":
        text, changes = inline_tile_scratch_nests(text)
    else:
        raise ValueError("Unknown source rewrite: " + name)
    if not changes:
        raise ValueError(f"The {name} rewrite found nothing to change")
    return text


def audit(
    extracted: Mapping[str, Any],
    packages: Sequence[Mapping[str, Any]],
    selected: Collection[str],
) -> list[AuditFinding]:
    """Host statements of the selected procedures that touch an array an entry binds.

    Compiled entries keep such an array's newest values on the device, so a
    host statement in the same procedure that names it needs them brought
    back first, and the device needs to hear of what the statement changes.
    The preparation generates that around each statement listed here (see
    ``resident_splice.host_access_block``). A statement is not listed when a
    residency directive directly precedes it or sits inside it (the source
    sees to it), or when all it does with arrays is pass them whole to
    procedures that are selected themselves or that only pass them on to
    such procedures. A call through a type-bound procedure counts as a call of
    every procedure bound under that name in the type family of the object.
    ``access`` is ``arrays`` for
    access to the arrays the statement touches, ``publish`` where every value
    comes back first (what the statement reaches is not all known, or cannot
    be named where it stands), and ``leave`` where no access to arrays can be
    right and the values stop being kept on the device instead: a call into
    host code that itself reaches selected procedures or that may deallocate
    a kept array, and a loop statement that reads an array while entries run
    in the loop.

    A dummy array counts whatever it is called: the array it is associated
    with may be one that an entry elsewhere binds under another name. So do
    the arrays that a called host procedure, or one it calls, uses without
    being handed them: module arrays, and variables of the calling procedure
    seen by its internal procedures.

    The list is for reading: each entry is a place where arrays may travel.
    The audit looks inside the selected procedures and follows their calls.
    """
    needed = _access_needed(extracted, packages, selected)
    findings: list[AuditFinding] = []
    for statement in extracted["host_statements"]:
        need = needed(statement)
        if need is not None:
            findings.append(
                {
                    "id": statement["id"],
                    "procedure": statement["procedure"],
                    # Lines of the preprocessed source the entries were exported from.
                    "source": statement["source"],
                    "first_line": statement["first_line"],
                    "last_line": statement["last_line"],
                    "arrays": need[0],
                    "calls": statement["calls"],
                    "text": statement["text"],
                    "access": need[1],
                    "statement": {**statement, "arrays": need[2]},
                }
            )
    return findings


def _access_needed(
    extracted: Mapping[str, Any],
    packages: Sequence[Mapping[str, Any]],
    selected: Collection[str],
) -> Callable[[Mapping[str, Any]], _Need | None]:
    """The judgment of ``audit`` on one piece of host code.

    The code is a host statement, or a nest that stays on the host, as the
    export describes them. The answer is None, or the names of the arrays it
    needs, the kind of access, and the records of those arrays for the block
    that ``resident_splice.host_access_block`` generates.
    """
    bound = {
        resource["resource"]
        for package in packages
        for item in package["entries"]
        for resource in item["region"]["resources"]
        if resource["rank"]
    }
    forwarders = extracted.get("forwarders", {})

    def covered(call: str, visiting: tuple[str, ...] = ()) -> bool:
        """A selected procedure, or a wrapper around such procedures."""
        if any(fnmatchcase(call, pattern) for pattern in selected):
            return True
        wrapper = forwarders.get(call)
        return bool(
            wrapper
            and call not in visiting
            and not any(
                may_be_kept(resource, bound) for resource in wrapper["used"]
            )
            and all(
                covered(item, (*visiting, call)) for item in wrapper["calls"]
            )
        )

    def reaches(call: str, visiting: tuple[str, ...] = ()) -> bool:
        if any(fnmatchcase(call, pattern) for pattern in selected):
            return True
        wrapper = forwarders.get(call)
        return bool(
            wrapper
            and call not in visiting
            and any(
                reaches(item, (*visiting, call)) for item in wrapper["calls"]
            )
        )

    def reached(
        calls: Iterable[str],
    ) -> tuple[dict[str, dict[str, bool]], bool]:
        """The arrays that the host procedures behind ``calls`` touch without being handed them, and a flag.

        Each array comes with whether it may be ``written`` or ``released``.
        An array that a procedure only passes whole to selected procedures,
        or to wrappers around them, is theirs. The flag says that a call may
        reach a procedure that is not known.
        """
        found: dict[str, dict[str, bool]] = {}
        opaque, pending = False, list(calls)
        seen: set[str] = set()
        while pending:
            name = pending.pop()
            record = forwarders.get(name) if name not in seen else None
            seen.add(name)
            if record is None:
                continue
            opaque = opaque or record["opaque"]
            pending += record["calls"]
            handed_on = all(covered(call) for call in record["calls"])
            for root, item in record["outside"].items():
                if item["passed"] and handed_on:
                    continue
                known = found.setdefault(
                    root, {"written": False, "released": False}
                )
                known.update(
                    written=known["written"] or item["written"],
                    released=known["released"] or item["released"],
                )
        return found, opaque

    def needed(code: Mapping[str, Any]) -> _Need | None:
        items = {
            item["resource"]: item
            for item in code["arrays"]
            if may_be_kept(item["resource"], bound)
        }
        if code.get("acknowledged"):
            return None
        touched, opaque = reached(code["calls"])
        opaque, forgets = opaque or code.get("opaque", False), False
        for item in code.get("reached", ()):
            use = touched.get(item["resource"])
            if use is None or not may_be_kept(item["resource"], bound):
                continue
            # What the code cannot name, it cannot ask for alone.
            opaque = opaque or item.get("unnameable", False)
            forgets = forgets or use["released"]
            access = "write" if use["written"] else "read"
            known = items.get(item["resource"], {**item, "access": "read"})
            items[item["resource"]] = {
                **known,
                "handed": False,
                "access": known["access"]
                if known["access"] != "read"
                else access,
            }
        kept = [
            items[resource]
            for resource in sorted(items)
            if not items[resource].get("unnameable")
        ]
        # A module array the code reaches through a call goes by the name its module gives it.
        arrays = [
            item["use"][1] if item.get("use") else item["name"] for item in kept
        ]
        if forgets:
            # Host code in there may deallocate an array: nothing of it may stay registered.
            return arrays, "leave", kept
        if opaque:
            # What the code reaches is not all known, or cannot be named here: every value comes back first.
            return arrays, "publish", kept
        if not arrays:
            return None
        if (
            all(item["handed"] for item in kept)
            and code["calls"]
            and all(covered(call) for call in code["calls"])
        ):
            return None
        # A call into host code that itself reaches selected procedures cannot simply be given the
        # arrays: the entries in there need them on the device. Nor can a loop statement that reads an
        # array while entries run in its loop.
        return (
            arrays,
            "leave"
            if code["kind"] == "Nonlabel_Do_Stmt"
            or any(reaches(call) for call in code["calls"])
            else "arrays",
            kept,
        )

    return needed


class _Sources:
    """The text of each project source as the passes leave it, and the file the export reads it from.

    A text that a pass changes is written to ``rewritten/`` under the name of
    the file it was read from; ``changed`` are the sources that a pass changed.
    """

    def __init__(
        self, directory: Path, files: Iterable[tuple[Path, Path]]
    ) -> None:
        self.directory, self.files = directory, dict(files)
        self.texts = {
            original: path.read_text() for original, path in self.files.items()
        }
        self.changed: set[Path] = set()

    def update(self, original: Path, text: str) -> None:
        if text == self.texts[original]:
            return
        path = self.directory / "rewritten" / self.files[original].name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        self.files[original], self.texts[original] = path, text
        self.changed.add(original)

    def each(
        self,
        rewrite: Callable[[Path, str], tuple[str, Iterable[Mapping[str, Any]]]],
    ) -> list[dict[str, Any]]:
        """Apply ``rewrite(original, text) -> (text, records)`` to every source; its records, with their source."""
        found: list[dict[str, Any]] = []
        for original in self.files:
            text, records = rewrite(original, self.texts[original])
            self.update(original, text)
            found += [{**record, "source": original} for record in records]
        return found


def _specialized(
    sources: _Sources, selection: Selection, constants: Mapping[str, int]
) -> None:
    """Give the selected procedures their versions for the selection's assumed conditions."""
    by_source: dict[Path, list[str]] = {}
    for name in selection.procedures:
        # A pattern may name the procedure, such as one for whichever module it stands in, if it names one.
        found = [
            (original, scope.qualified)
            for original, text in sources.texts.items()
            if holds_selected(text, [name.lower()])
            for scope in procedures_of(parse_fortran(text))
            if fnmatchcase(scope.qualified, name.lower())
        ]
        if len(found) != 1:
            raise ValueError(
                f"Assumed conditions need the name of one procedure: {name} names {len(found)}"
            )
        by_source.setdefault(found[0][0], []).append(found[0][1])
    for original, names in by_source.items():
        sources.update(
            original,
            specialize(
                sources.texts[original], names, selection.assume, constants
            ),
        )


def _rewritten_spans(
    sources: _Sources,
    record: Mapping[str, Any],
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The spans of ``items`` that hold a nest one rewrite wrote: they name its tag."""
    lines = sources.texts[record["source"]].splitlines()
    return [
        item
        for item in items
        if item["procedure"] == record["procedure"]
        and record["tag"]
        in "\n".join(lines[item["first_line"] - 1 : item["last_line"]])
    ]


def _settle_reductions(
    package: dict[str, Any],
    lowered: Sequence[dict[str, Any]],
    chosen: Collection[str],
    sources: _Sources,
) -> dict[str, Any]:
    """Keep a rewritten reduction's entries only where all its nests compiled; return the package without the rest.

    A rewritten reduction runs on the device only when all its nests compiled.
    Otherwise its original nest runs, and what the rewrite added is left out
    of the entries and the report.
    """
    for record in lowered:
        if not any(
            fnmatchcase(record["procedure"], pattern) for pattern in chosen
        ):
            continue
        own = [
            item
            for item in package["entries"]
            if _reduction(item["region"], lowered) is record
        ]
        record["compiled"] = (
            sum(len(item["region"]["source_loop_spans"]) for item in own)
            == LOWERED_NESTS
        )
        if record["compiled"]:
            continue
        mine = _rewritten_spans(sources, record, package["rejected"])
        # A nest that was tried piece by piece says why at its outermost loop; the pieces only add
        # that they do not stand on their own.
        opened = _rewritten_spans(sources, record, package.get("descended", ()))
        record["reason"] = (
            "; ".join(sorted({item["reason"] for item in opened or mine}))
            or "its nests were not exported"
        )
        package = {
            **package,
            "entries": [item for item in package["entries"] if item not in own],
            "rejected": [
                item for item in package["rejected"] if item not in mine
            ],
            "descended": [
                item
                for item in package.get("descended", ())
                if item not in opened
            ],
        }
    return package


def _reduction(
    entry: Mapping[str, Any], lowered: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    """The rewritten nest an exported entry belongs to: its parameters carry the nest's names."""
    return next(
        (
            record
            for record in lowered
            if record["procedure"] == entry["procedure"]
            and any(
                parameter["name"].startswith(record["tag"])
                for parameter in entry["parameters"]
            )
        ),
        None,
    )


def _settle_array_statements(
    package: dict[str, Any],
    array_statements: Iterable[dict[str, Any]],
    chosen: Collection[str],
    sources: _Sources,
) -> dict[str, Any]:
    """Take the nests of array assignments that did not compile out of the rejections; return the package.

    Such a nest stays in place and runs on the host, as the statement did: it
    is host code for the audit, not a rejected nest.
    """
    for record in array_statements:
        if "tag" not in record or not any(
            fnmatchcase(record["procedure"], pattern) for pattern in chosen
        ):
            continue
        mine = _rewritten_spans(sources, record, package["rejected"])
        if mine:
            record.update(
                lowered=False,
                reason="; ".join(sorted({item["reason"] for item in mine})),
                nests=[
                    {**item, "source": str(sources.files[record["source"]])}
                    for item in mine
                ],
            )
            package = {
                **package,
                "rejected": [
                    item for item in package["rejected"] if item not in mine
                ],
            }
    return package


def _compile_selection(
    selection: Selection,
    extracted: Mapping[str, Any],
    directory: Path,
    *,
    host_threads: int,
    pool: ProcessPoolExecutor | None,
) -> dict[str, Any]:
    """Compile the entries of one selection's procedures (see ``compile_resident_entries``)."""
    chosen = [name.lower() for name in selection.procedures]

    def selected(item: Mapping[str, Any]) -> bool:
        return any(
            fnmatchcase(item["procedure"], pattern) for pattern in chosen
        )

    group = {
        **extracted,
        "entries": [item for item in extracted["entries"] if selected(item)],
        "rejected": [item for item in extracted["rejected"] if selected(item)],
    }
    group = pass_scalars_by_value(
        group, directory / (selection.label + "-values")
    )
    retried = count(1)

    def expand(region: Mapping[str, Any]) -> dict[str, Any]:
        """The nests of an entry that did not compile, each exported as an entry of its own."""
        more = extracted["retry"](
            region["procedure"], region["first_line"], region["last_line"]
        )
        return pass_scalars_by_value(
            more, directory / f"{selection.label}-values-{next(retried)}"
        )

    return compile_resident_entries(
        group,
        directory / (selection.label + "-entries"),
        host_threads=host_threads,
        expand=expand,
        pool=pool,
    )


def _summary(
    selection: Selection, package: Mapping[str, Any]
) -> SelectionSummary:
    """What a selection compiled; raises ValueError when it is fewer nests than the selection requires."""
    nests = sum(
        len(item["region"]["source_loop_spans"]) for item in package["entries"]
    )
    if nests < selection.minimum_nests:
        raise ValueError(
            f"Selection {selection.label} compiled {nests} loop nests; at least {selection.minimum_nests} are required"
        )
    summary: SelectionSummary
    summary = {
        "label": selection.label,
        "entries": len(package["entries"]),
        "nests": nests,
        "rejected": package["rejected"],
    }
    if package.get("descended"):
        # Loops the host runs around entries: each did not compile as a nest of its own.
        summary["descended"] = package["descended"]
    return summary


def _without(
    records: Iterable[Mapping[str, Any]], keys: Collection[str]
) -> list[dict[str, Any]]:
    """Records for the report: without the keys only the preparation uses, with their source as text."""
    return [
        {
            key: str(value) if key == "source" else value
            for key, value in record.items()
            if key not in keys
        }
        for record in records
    ]


def prepare(
    project: ResidentProject,
    directory: Path,
    *,
    fortran: str,
    host_threads: int = 4,
    jobs: int = 1,
) -> PreparedProject:
    """Write the resident variant of the application's sources into ``directory``.

    Returns, and writes as ``prepared.json``: ``sources``, one record per
    project source with the ``original`` file and the ``resident`` file the
    resident build compiles in its place (the original itself when nothing
    changed), followed by the sources an edit added, whose ``original`` is
    None; ``entries``, the directories of the compiled entries; and one
    summary per selection; ``audit``, the host statements that touch bound
    arrays (see ``audit``); ``inlined``, the calls a selection asked to replace
    by the callee's statements, each ``inlined`` or with the ``reason`` it
    stays a call; ``helpers``, the rewrites of the procedures the selected ones
    call (see ``compiler.resident.helpers``); ``array_statements``, the array
    assignments outside loops in
    the selected procedures, each ``lowered`` to its loop nest or with the
    ``reason`` it stays host code (see ``compiler.resident.array_statements``);
    ``reductions``, the loop nests that only
    accumulate scalars, each with ``compiled`` or the ``reason`` it stays on
    the host (see ``compiler.resident.reductions``); ``private_arrays``, the
    arrays of run-time size that a loop's OpenMP directive made private, each
    ``expanded`` over the loops of a nest or with the ``reason`` it stays as
    it is (see ``compiler.resident.private_arrays``); and ``temporaries``, the
    arrays a selected procedure allocates and deallocates in each call, whose
    storage the domain lends instead (see ``storage.lend_storage``).
    The directory must not exist. The entries are compiled ``jobs`` at a time,
    which changes nothing of what is written.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    labels = [selection.label for selection in project.selections]
    if len(set(labels)) != len(labels):
        raise ValueError("Selections need distinct labels")
    patterns = [
        name.lower()
        for selection in project.selections
        for name in selection.procedures
    ]
    configured = configure_sources(
        project.sources,
        patterns,
        directory / "configured",
        fortran=fortran,
        defines=project.defines,
        include=project.include,
    )
    originals = [
        Path(item["original"]["path"]) for item in configured["sources"]
    ]
    unknown = set(project.rewrites) - {path.name for path in originals}
    if unknown:
        raise ValueError(
            "Rewrites name files that are not project sources: "
            + ", ".join(sorted(unknown))
        )
    sources = _Sources(
        directory,
        (
            (original, Path(item["prepared"]["path"]))
            for item, original in zip(
                configured["sources"], originals, strict=True
            )
        ),
    )
    for original in originals:
        text = sources.texts[original]
        for name in project.rewrites.get(original.name, ()):
            text = _rewrite(name, text)
        sources.update(original, text)

    constants = (
        integer_parameters(sources.texts.values())
        if any(
            selection.assume or selection.inline
            for selection in project.selections
        )
        else {}
    )
    integers = (
        integer_variables(sources.texts.values())
        if any(selection.inline for selection in project.selections)
        else {}
    )
    # Calls are replaced first, so that assumed conditions also fold what the calls brought in.
    inlined: list[InlineRecord] = []
    for selection in project.selections:
        for original in originals if selection.inline else ():
            text, records = inline_calls(
                sources.texts[original],
                selection.procedures,
                selection.inline,
                constants,
                integers,
            )
            sources.update(original, text)
            inlined += records
    for selection in project.selections:
        if selection.assume:
            _specialized(sources, selection, constants)
    # A private array of run-time size gets elements for each iteration of the loops it is private to.
    private_arrays = sources.each(
        lambda original, text: expand_private_arrays(
            text,
            patterns,
            [
                other
                for source, other in sources.texts.items()
                if source != original
            ],
        )
    )
    # What the selected procedures call is written in a form their loop nests can take in.
    helpers = sources.each(
        lambda _original, text: prepare_helpers(text, patterns)
    )
    # Array assignments outside loops become the loop nests they stand for.
    array_statements = sources.each(
        lambda original, text: lower_array_statements(
            text,
            patterns,
            [
                other
                for source, other in sources.texts.items()
                if source != original
            ],
        )
    )
    # Nests that only accumulate scalars get a form whose partial results the device can store.
    reductions = sources.each(
        lambda _original, text: lower_reductions(text, patterns)
    )
    lowered = [record for record in reductions if "tag" in record]

    extracted = export_resident_entries(
        list(sources.files.values()), patterns, directory / "extracted"
    )
    packages: list[dict[str, Any]] = []
    summaries: list[SelectionSummary] = []
    with compiling_pool(jobs) or nullcontext() as pool:
        for selection in project.selections:
            chosen = [name.lower() for name in selection.procedures]
            package = _compile_selection(
                selection,
                extracted,
                directory,
                host_threads=host_threads,
                pool=pool,
            )
            package = _settle_reductions(package, lowered, chosen, sources)
            package = _settle_array_statements(
                package, array_statements, chosen, sources
            )
            summaries.append(_summary(selection, package))
            packages.append(
                package
                if selection.native_rejections
                else {**package, "rejected": []}
            )

    temporaries, findings, accessed = _host_access(
        extracted, packages, patterns, array_statements, sources
    )
    spliced = splice_resident_entries(
        packages,
        directory / "spliced",
        domain=project.domain,
        native=project.native,
        held=project.held,
        host=accessed,
    )
    replaced = {
        item["original"]["path"]: Path(item["replacement"]["path"])
        for item in spliced["sources"]
    }
    texts: dict[Path, str] = {}
    touched = set(sources.changed)
    for original in originals:
        before = str(sources.files[original].resolve())
        texts[original] = (
            replaced[before].read_text()
            if before in replaced
            else sources.texts[original]
        )
        if before in replaced:
            touched.add(original)
    by_source: dict[str, dict[str, list[str]]] = {}
    for item in temporaries:
        by_source.setdefault(item["source"], {}).setdefault(
            item["procedure"], []
        ).append(item["name"])
    for original in originals:
        names = by_source.get(
            str(sources.files[original].resolve())
        ) or by_source.get(str(sources.files[original]))
        if names:
            texts[original] = lend_storage(
                texts[original], project.domain, names
            )
            touched.add(original)
    for record in lowered:
        if not record.get("compiled"):
            # Its original nest runs instead, after the device values are published.
            if texts[record["source"]].count(switch(record["tag"])) != 1:
                raise ValueError(
                    "Lost the switch of the rewritten reduction in "
                    + record["procedure"]
                )
            texts[record["source"]] = texts[record["source"]].replace(
                switch(record["tag"]), switch(record["tag"], compiled=False)
            )
    added: dict[str, str] = {}
    if project.edit is not None:
        for key, text in project.edit(dict(texts)).items():
            if key in texts:
                if text != texts[key]:
                    texts[key] = text
                    touched.add(key)
            elif Path(key).name != str(key):
                raise ValueError(
                    "An edit may add sources only under a plain file name: "
                    + str(key)
                )
            else:
                added[str(key)] = text
    records, directives = _write_sources(
        project, directory / "sources", originals, texts, touched, added
    )

    result: PreparedProject
    result = {
        "version": 1,
        "kind": "resident_application",
        "defines": list(project.defines),
        "domain": {
            "module": project.domain.module,
            "object": project.domain.object,
            "default": project.domain == DEFAULT_DOMAIN,
        },
        "sources": records,
        "entries": [
            item["directory"]
            for package in packages
            for item in package["entries"]
        ],
        "selections": summaries,
        "directives": directives,
        "audit": findings,
        "inlined": inlined,
        "helpers": _without(helpers, ()),
        "array_statements": _without(
            array_statements, {"tag", "arrays", "text"}
        ),
        "reductions": _without(reductions, {"tag"}),
        "private_arrays": _without(private_arrays, ()),
        "temporaries": [
            {"procedure": item["procedure"], "name": item["name"]}
            for item in temporaries
        ],
    }
    (directory / "prepared.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def _host_access(
    extracted: Mapping[str, Any],
    packages: Sequence[dict[str, Any]],
    patterns: Collection[str],
    array_statements: Iterable[dict[str, Any]],
    sources: _Sources,
) -> tuple[list[dict[str, Any]], list[AuditFinding], list[dict[str, Any]]]:
    """The lent temporaries, the audit's findings, and the host code that gets access generated around it."""
    # Temporary arrays of the selected procedures that entries keep on the device: the domain lends their
    # storage, so their ALLOCATE and DEALLOCATE are no host statements that need anything.
    resources = {
        resource["resource"]
        for package in packages
        for item in package["entries"]
        for resource in item["region"]["resources"]
        if resource["rank"]
    }
    temporaries = [
        item
        for item in extracted.get("temporaries", ())
        if item["resource"] in resources
    ]
    lent = {
        (item["source"], *span)
        for item in temporaries
        for key in ("allocate", "deallocate")
        for span in item[key]
    }
    # Host statements in the body of a loop count where the host runs the loop, not where it is an entry.
    reached = [
        item
        for item in extracted["host_statements"]
        if not item.get("alternative_of")
    ]
    reached += [
        item
        for package in packages
        for item in package.get("host_statements", ())
    ]
    reached = [
        item
        for item in reached
        if (item["source"], item["first_line"], item["last_line"]) not in lent
    ]
    findings = audit(
        {**extracted, "host_statements": reached}, packages, patterns
    )
    # A nest that stays on the host is host code like any statement, and is judged the same way.
    needed = _access_needed(extracted, packages, patterns)
    for package in packages:
        for region in package["rejected"]:
            if "arrays" in region:
                need = needed(region)
                region.update(
                    arrays=need[2] if need else [],
                    leave=bool(need and need[1] == "leave"),
                    publish=bool(need and need[1] == "publish"),
                )
    bound = {
        resource["name"].lower().split("%")[0]
        for package in packages
        for item in package["entries"]
        for resource in item["region"]["resources"]
        if resource["rank"]
    }
    # Each of them gets the access it needs generated around it.
    accessed = [
        {
            **finding.pop("statement"),
            "leave": finding["access"] == "leave",
            "publish": finding["access"] == "publish",
        }
        for finding in findings
    ]
    for record in array_statements:
        nests = record.pop("nests", ())
        named = (
            sorted(bound.intersection(record.get("arrays", ())))
            if record.get("lowered") is False
            else []
        )
        if named:
            # The same finding, with the same id, that the statement gives where it is not rewritten.
            findings.append(
                {
                    "id": host_statement_id(
                        record["procedure"], record["text"]
                    ),
                    "procedure": record["procedure"],
                    "source": str(sources.files[record["source"]]),
                    "first_line": record["line"],
                    "last_line": record["line"],
                    "arrays": named,
                    "calls": [],
                    "text": record["text"],
                    "access": "arrays",
                }
            )
            accessed += nests
    return temporaries, findings, accessed


def _write_sources(
    project: ResidentProject,
    output: Path,
    originals: Iterable[Path],
    texts: Mapping[Path, str],
    touched: Collection[Path],
    added: Mapping[str, str],
) -> tuple[list[ResidentSource], int]:
    """Expand the directives, add TARGET where bindings need it, and write each changed source into ``output``.

    Returns one record per source and the number of directives expanded.
    """
    bindable_sources = (
        None
        if project.addressable is None
        else {
            item if isinstance(item, str) else item.resolve()
            for item in project.addressable
        }
    )
    output.mkdir()
    records: list[ResidentSource] = []
    directives, names = 0, set(added)
    for original in originals:
        text, expanded = expand_directives(
            texts[original], project.domain, origin=original.stem.lower()
        )
        directives += len(expanded)
        changed = original in touched or bool(expanded)
        # Every source's dummy arrays get the attribute; the arrays of its own only where they are bound.
        bindable = addressable_arrays(
            text,
            own=bindable_sources is None
            or original in bindable_sources
            or original.name in bindable_sources,
        )
        changed, text = changed or bindable != text, bindable
        resident = original
        if changed:
            name = original.name
            if name in names:
                name = distinct_name(original)
            names.add(name)
            resident = output / name
            resident.write_text(text)
        records.append(
            {
                "original": str(original),
                "resident": str(resident),
                "changed": changed,
            }
        )
    for name, text in added.items():
        text, expanded = expand_directives(
            text, project.domain, origin=Path(name).stem.lower()
        )
        directives += len(expanded)
        (output / name).write_text(text)
        records.append(
            {"original": None, "resident": str(output / name), "changed": True}
        )
    return records, directives
