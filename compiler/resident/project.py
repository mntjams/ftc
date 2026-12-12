"""Prepare the sources of an application whose selected loop nests stay on the device.

A ``ResidentProject`` names the application's Fortran sources and the
procedures whose loop nests become compiled entries. ``prepare`` preprocesses
the sources, exports and compiles the entries, puts their calls back in place
and expands the residency directives. What it returns says which file the
resident build compiles for each original source and which entry directories
to add; ``compiler.resident.build`` turns that into executables.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, NotRequired, TypedDict

from compiler.frontend.syntax import parse_fortran
from compiler.resident.array_statements import (
    lower_array_statements,
    lower_section_operations,
)
from compiler.resident.associations import expand_associations
from compiler.resident.cache_forms import forward_scratch_arrays, join_strips
from compiler.resident.configure import configure_sources
from compiler.resident.constant_arrays import fold_constant_arrays
from compiler.resident.copies import CopyWriter
from compiler.resident.directives import expand_directives, stay_holders
from compiler.resident.files import distinct_name, write_record
from compiler.resident.helpers import prepare_helpers
from compiler.resident.inlining import InlineRecord, inline_calls
from compiler.resident.private_arrays import expand_private_arrays
from compiler.resident.procedures import Selected, integer_variables, unit_names
from compiler.resident.reductions import (
    LOWERED_NESTS,
    lower_element_accumulators,
    lower_element_sums,
    lower_iteration_sums,
    lower_reductions,
    lower_scattered_sums,
    original_marker,
    switch,
)
from compiler.resident.specialize import integer_parameters, specialize
from compiler.resident.storage import (
    addressable_arrays,
    keep_automatic_arrays,
    lend_storage,
)
from compiler.scopes.reach import closure, inverse
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compiling_pool,
    export_resident_entries,
    host_statement_id,
    reached_procedures,
)
from compiler.scopes.resident_splice import (
    bound_fields,
    bound_resources,
    may_be_kept,
    splice_resident_entries,
)

# What ``ResidentProject.edit`` returns: the texts it changed, by original path, and the sources it adds, by
# plain file name.
EditedTexts = Mapping[Path | str, str] | Mapping[Path, str] | Mapping[str, str]
# What a preparation writes into its directory: the preprocessed sources, those a pass changed, the exported
# regions, the compiled entries, the sources with the entry calls, the resident sources, and its record.
CONFIGURED, REWRITTEN, EXTRACTED, SPLICED, SOURCES = (
    "configured",
    "rewritten",
    "extracted",
    "spliced",
    "sources",
)
ENTRIES = "entries"
# Where a selection that reaches from procedures is configured once with those alone, to find what they reach.
REACH = "reach"
PREPARED = "prepared.json"
# The packages of entries that the written sources call, as the preparation settled them.
PACKAGES = "packages.json"

# The kinds of access the audit gives host code: to the arrays it touches, to every value (all come back
# first), or none (the values stop being kept on the device).
ARRAYS, PUBLISH, LEAVE = "arrays", "publish", "leave"


class Need(NamedTuple):
    """What the audit says a piece of host code needs."""

    # The names of the arrays, as the code can name them.
    arrays: list[str]
    # ARRAYS, PUBLISH or LEAVE.
    access: str
    # The records of the arrays, for ``resident_splice.host_access_block``.
    records: list[dict[str, Any]]


class ResidentSource(TypedDict):
    """A source: its ``original`` file (None for one an edit added) and the ``resident`` file built in its place."""

    original: str | None
    resident: str
    changed: bool


class SelectionSummary(TypedDict):
    """What the selection compiled (see ``_summary``)."""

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


class PreparedProject(TypedDict):
    """What ``prepare`` returns and writes as ``prepared.json``."""

    version: int
    kind: str
    defines: list[str]
    sources: list[ResidentSource]
    entries: list[str]
    selection: SelectionSummary
    directives: int
    audit: list[AuditFinding]
    inlined: list[InlineRecord]
    helpers: list[dict[str, Any]]
    section_operations: list[dict[str, Any]]
    array_statements: list[dict[str, Any]]
    reductions: list[dict[str, Any]]
    element_sums: list[dict[str, Any]]
    scattered_sums: list[dict[str, Any]]
    iteration_sums: list[dict[str, Any]]
    element_accumulators: list[dict[str, Any]]
    private_arrays: list[dict[str, Any]]
    constant_arrays: list[dict[str, Any]]
    strips: list[dict[str, Any]]
    automatic: list[dict[str, Any]]
    followed: list[str]
    temporaries: list[dict[str, str]]
    copies: list[dict[str, Any]]


@dataclass(frozen=True)
class Assumption:
    """Conditions that usually hold when some selected procedures run.

    ``conditions`` are comparisons ``<expression> <relation> <integer
    constant>``, or LOGICAL variables and their negations. Each of the
    ``procedures`` (exact names) gets a second version of its body with the
    branches they decide folded away, used while they hold, so that loop nests
    the branches kept apart can share an entry and a launch (see
    ``compiler.resident.specialize``). The procedures are selected with the
    selection's own.
    """

    procedures: tuple[str, ...]
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class Selection:
    """The procedures whose loop nests become entries, and how their entries are compiled.

    ``procedures`` are ``module::name`` values or globs over them; an internal
    procedure is ``host::name`` after its host's name, an external procedure
    ``$external::name``. A pattern that begins with none of these, ``name`` or
    ``host::name``, names its procedure in whichever module it stands, like
    ``*::name``. ``inline`` names procedures (``module::name``) whose calls
    from the selected procedures are replaced by their statements, so that the
    nests of several calls in a row can share entries and launches; a call
    that keeps its nest on the host is replaced without being named (see
    ``compiler.resident.inlining``); a call that cannot be replaced exactly
    stays a call. ``assumptions`` are selected too, with their conditions.
    ``minimum_nests`` is the number of source loop nests that must end up
    compiled; fewer is an error, so lost coverage is not silent. With
    ``native_rejections`` off, a nest the compiler rejects is left exactly as
    it is, for code the activation condition makes unreachable. ``reach``
    names procedures that are selected with all that the selection reaches
    by calls where its entries run (see ``resident_entries.reached_procedures``),
    so that the selection need not name it. In the procedures
    ``reorder_sums`` names, a sum of reals may be summed in parts, in an
    order of the compiler's, as if an OpenMP ``reduction`` clause said so: its
    last bits can differ from the host's (see ``compiler.resident.reductions``).
    """

    procedures: tuple[str, ...]
    inline: tuple[str, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    minimum_nests: int = 0
    native_rejections: bool = True
    reach: tuple[str, ...] = ()
    reorder_sums: tuple[str, ...] = ()

    @property
    def selected(self) -> Selected:
        """The selected procedures, those of the assumptions among them."""
        return Selected.of(
            (
                *self.procedures,
                *(
                    name
                    for item in self.assumptions
                    for name in item.procedures
                ),
            )
        )


@dataclass(frozen=True)
class ResidentProject:
    """An application and what of it stays on the device.

    ``sources`` are all Fortran sources that the selected procedures and the
    modules they use live in. ``rewrites`` maps a source to the
    functions from text to text that are applied to it before export.
    ``edit(texts)`` gets the text of every source, by original path,
    after the entry calls are in place and before directives are expanded; it
    returns the texts it changed, and may add new sources under a plain file
    name. It is how directives and residency code reach sources the
    application does not own. ``native(region, original)`` may return the
    replacement for a rejected nest instead of the default, which publishes
    the device values first. ``addressable`` lists
    the sources whose own arrays (module arrays, allocatable locals) get the
    TARGET attribute a binding needs, as paths or, where a file name is
    unique, as names; None means every source. Dummy arrays get it in every
    source (see ``storage.addressable_arrays``).
    ``include`` lists the directories that preprocessing searches for included
    files after each source's own. With ``follow``, the procedures that the
    selected ones call are looked at as well, and those they call in turn:
    their statements get access to arrays where they stand, and their loop
    nests stay on the host (see ``resident_entries.followed_procedures``).
    Without it, a call into such a procedure is judged where it stands, by
    all that the procedure may do.
    """

    sources: tuple[Path, ...]
    selection: Selection
    defines: tuple[str, ...] = ()
    include: tuple[Path, ...] = ()
    rewrites: Mapping[Path, tuple[Callable[[str], str], ...]] = field(
        default_factory=lambda: {}
    )
    edit: Callable[[dict[Path, str]], EditedTexts] | None = None
    native: Callable[[dict[str, Any], str], str | None] | None = None
    addressable: tuple[str | Path, ...] | None = None
    follow: bool = True


def _launching(
    packages: Sequence[Mapping[str, Any]], calls: Mapping[str, Iterable[str]]
) -> set[str]:
    """The procedures with entries, and those that call one of them in turn, by the ``calls`` of each."""
    callers = inverse(calls)
    return set(
        closure(
            {
                item["region"]["procedure"]
                for package in packages
                for item in package["entries"]
            },
            lambda name: callers.get(name, ()),
        )
    )


class HostAudit:
    """The judgment on the host code of the procedures that see to their own arrays.

    Those are the ``selected`` procedures and the ones the export followed.
    The code is a host statement, or a nest that stays on the host, as the
    export describes them.
    """

    def __init__(
        self,
        extracted: Mapping[str, Any],
        packages: Sequence[Mapping[str, Any]],
        selected: Selected,
    ) -> None:
        self.selected = selected
        self.bound = bound_resources(packages)
        # Fields of elements that host code may reach in an array no item of it names (``inside``).
        self.fields = bound_fields(packages)
        self.forwarders: Mapping[str, Any] = extracted.get("forwarders", {})
        self.followed = set(extracted.get("followed", ()))
        # The procedures in whose calls an entry runs: those with entries of their own, and those that call one of
        # them, themselves or through the host procedures they call.
        self.launching = _launching(
            packages,
            {
                **extracted.get("callees", {}),
                **{
                    name: record["calls"]
                    for name, record in self.forwarders.items()
                },
            },
        )
        # An array that host code hands to a call in which entries may run may stay on the device when the call
        # returns, kept under the name the callee gives it: whether the domain holds it is asked where host code
        # names it.
        self.bound = self.bound | {
            item["resource"]
            for statement in extracted.get("host_statements", ())
            if any(self.reaches(call) for call in statement["calls"])
            for item in statement["arrays"]
            if item.get("handed")
        }

    def _theirs(self, item: Mapping[str, Any], calls: Sequence[str]) -> bool:
        """Whether host code hands an array to its calls, and they see to it.

        A procedure that sees to its own arrays sees to one handed whole. A
        section only one with entries sees to: a followed procedure asks for
        its dummy, which is no array the domain keeps.
        """
        return bool(item["handed"]) and all(
            self.covered(call, entries=bool(item.get("section")))
            for call in calls
        )

    def covered(
        self,
        call: str,
        visiting: tuple[str, ...] = (),
        *,
        entries: bool = False,
    ) -> bool:
        """A selected procedure, or a wrapper around such procedures; with ``entries``, not a followed one."""
        if call in self.selected:
            return not (entries and call in self.followed)
        wrapper = self.forwarders.get(call)
        return bool(
            wrapper
            and call not in visiting
            and not any(
                may_be_kept(resource, self.bound)
                for resource in wrapper["used"]
            )
            and all(
                self.covered(item, (*visiting, call), entries=entries)
                for item in wrapper["calls"]
            )
        )

    def reaches(self, call: str) -> bool:
        """Whether an entry may run in a call (see ``launching``).

        A selected procedure without entries, which calls none that has one,
        runs host code only: what a call into it hands over stays handed.
        """
        return call in self.launching

    def reached(
        self, calls: Iterable[str]
    ) -> tuple[dict[str, dict[str, bool]], bool]:
        """The arrays that the host procedures behind ``calls`` touch without being handed them, and a flag.

        Each array comes with whether it may be ``written`` or ``released``.
        An array that a procedure only passes whole to selected procedures,
        or to wrappers around them, is theirs. The flag says that a call may
        reach a procedure that is not known.
        """
        found: dict[str, dict[str, bool]] = {}
        opaque = False
        for name in closure(
            calls,
            lambda name: (
                self.forwarders[name]["calls"]
                if name in self.forwarders
                else ()
            ),
        ):
            record = self.forwarders.get(name)
            if record is None:
                continue
            opaque = (
                opaque
                or record["opaque"]
                or not self.fields.isdisjoint(record.get("inside", ()))
            )
            handed_on = all(self.covered(call) for call in record["calls"])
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

    def needed(self, code: Mapping[str, Any]) -> Need | None:
        """What a piece of host code needs, or None where it needs nothing."""
        items = {
            item["resource"]: item
            for item in code["arrays"]
            if may_be_kept(item["resource"], self.bound)
        }
        if code.get("acknowledged"):
            return None
        touched, opaque = self.reached(code["calls"])
        opaque = (
            opaque
            or code.get("opaque", False)
            or not self.fields.isdisjoint(code.get("inside", ()))
        )
        forgets = False
        # The arrays that procedures behind the calls touch on their own, where the code cannot see when.
        behind: set[str] = set()
        for item in code.get("reached", ()):
            use = touched.get(item["resource"])
            if use is None or not may_be_kept(item["resource"], self.bound):
                continue
            behind.add(item["resource"])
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
        arrays = _spelled(kept)
        if forgets:
            # Host code in there may deallocate an array: nothing of it may stay registered.
            return Need(arrays, LEAVE, kept)
        if opaque:
            # What the code reaches is not all known, or cannot be named here: every value comes back first.
            return Need(arrays, PUBLISH, kept)
        if not arrays:
            # The fields it reaches through the lists of a table are asked for where the statements stand.
            return Need([], ARRAYS, []) if code.get("through") else None
        if (
            all(self._theirs(item, code["calls"]) for item in kept)
            and code["calls"]
            and not code.get("through")
        ):
            return None
        # A loop statement that reads an array while entries run in its loop cannot be given it.
        if code["kind"] == "Nonlabel_Do_Stmt":
            return Need(arrays, LEAVE, kept)
        if any(self.reaches(call) for call in code["calls"]):
            # The statement reads its own arrays before its calls run, and a function it references may not
            # change what the rest of the statement reads: an array it only reads can come back first, and the
            # entries in the calls find it on the device still. One it hands whole to procedures that see to
            # their own arrays is theirs. Anything else, a call into host code that itself reaches selected
            # procedures cannot simply be given: the entries in there need it on the device.
            rest = [
                item for item in kept if not self._theirs(item, code["calls"])
            ]
            if code.get("through") or any(
                item["access"] != "read" or item["resource"] in behind
                for item in rest
            ):
                return Need(arrays, LEAVE, kept)
            return Need(_spelled(rest), ARRAYS, rest)
        # No entry runs in the calls. The procedures they come to may ask for arrays where their statements
        # stand: the code takes the arrays before it and holds none across it (see ``host_access_block``).
        return Need(arrays, ARRAYS, kept)

    def findings(
        self, statements: Iterable[Mapping[str, Any]]
    ) -> list[tuple[AuditFinding, dict[str, Any]]]:
        """The host statements that need something, each with its record for the access generated around it."""
        found: list[tuple[AuditFinding, dict[str, Any]]] = []
        for statement in statements:
            need = self.needed(statement)
            if need is not None:
                found.append(
                    (
                        {
                            "id": statement["id"],
                            "procedure": statement["procedure"],
                            # Lines of the preprocessed source the entries were exported from.
                            "source": statement["source"],
                            "first_line": statement["first_line"],
                            "last_line": statement["last_line"],
                            "arrays": need.arrays,
                            "calls": statement["calls"],
                            "text": statement["text"],
                            "access": need.access,
                        },
                        {**statement, "arrays": need.records},
                    )
                )
        return found


def audit(
    extracted: Mapping[str, Any],
    packages: Sequence[Mapping[str, Any]],
    selected: Selected,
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
    return [
        finding
        for finding, _statement in HostAudit(
            extracted, packages, selected
        ).findings(extracted["host_statements"])
    ]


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
        path = self.directory / REWRITTEN / self.files[original].name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        self.files[original], self.texts[original] = path, text
        self.changed.add(original)

    def others(self, original: Path) -> list[str]:
        """The texts of the other sources, for what a pass looks up in the modules a source uses."""
        return [
            text for source, text in self.texts.items() if source != original
        ]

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


def _qualified(
    name: str,
    units: Collection[str],
    programs: Mapping[str, str],
    elsewhere: str,
) -> str:
    """A procedure's pattern over qualified names, of which ``units`` are the first parts (see ``unit_names``).

    A pattern that does not begin with one of them names its procedure
    wherever it stands: ``name`` and ``host::internal`` are ``*::name`` and
    ``*::host::internal``. Where only a main program holds a procedure of
    that name, they are what the program calls them (``programs``: the text
    of each after its PROGRAM statement; ``elsewhere``: all other text).
    """
    first, separator, _ = name.lower().partition("::")
    if separator and (first in units or any(mark in first for mark in "*?[")):
        return name
    declared = re.compile(
        rf"(?im)^[ \t]*(?:[a-z]+[ \t]+)*(?:subroutine|function)[ \t]+{re.escape(first)}\b"
    )
    for program, body in programs.items():
        if first == program:
            return "$program::" + name
        if declared.search(body) and not declared.search(elsewhere):
            return f"$program::{program}::{name}"
    return "*::" + name


def _specialized(
    sources: _Sources, assumption: Assumption, constants: Mapping[str, int]
) -> None:
    """Give the procedures of an assumption their versions for its conditions."""
    by_source: dict[Path, list[str]] = {}
    for name in assumption.procedures:
        # A pattern may name the procedure, such as one for whichever module it stands in, if it names one.
        named = Selected.of([name])
        found = [
            (original, scope.qualified)
            for original, text in sources.texts.items()
            if named.may_hold(text)
            for scope in named.within(parse_fortran(text))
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
                sources.texts[original], names, assumption.conditions, constants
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
    chosen: Selected,
    sources: _Sources,
    host_nests: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Keep a rewritten reduction's entries only where all its nests compiled; return the package without the rest.

    A rewritten reduction runs on the device only when all its nests compiled.
    Otherwise its original nest runs, a nest that does not compile like any
    other, and what the rewrite added is left out of the entries and the
    report. Where they compiled, the original nest runs only where they do
    not: it is host code for the audit, not a rejected nest, and
    ``host_nests`` gets it by the identity of the record. Each record of
    ``lowered`` is marked ``compiled``, or gets the ``reason`` it is not.
    """
    for record in lowered:
        if record["procedure"] not in chosen:
            continue
        own = [
            item
            for item in package["entries"]
            if _reduction(item["region"], lowered) is record
        ]
        record["compiled"] = sum(
            len(item["region"]["source_loop_spans"]) for item in own
        ) == record.get("nests", LOWERED_NESTS)
        original = _original_spans(sources, record, package["rejected"])
        if record["compiled"]:
            if original:
                host_nests[id(record)] = [
                    {**item, "source": str(sources.files[record["source"]])}
                    for item in original
                ]
                package = {
                    **package,
                    "rejected": [
                        item
                        for item in package["rejected"]
                        if item not in original
                    ],
                }
            continue
        mine = [
            item
            for item in _rewritten_spans(sources, record, package["rejected"])
            if item not in original
        ]
        # A nest that was tried piece by piece says why at its outermost loop; the pieces only add
        # that they do not stand on their own.
        opened = [
            item
            for item in _rewritten_spans(
                sources, record, package.get("descended", ())
            )
            if item
            not in _original_spans(
                sources, record, package.get("descended", ())
            )
        ]
        record["reason"] = (
            "; ".join(sorted({item["reason"] for item in opened or mine}))
            or "its nests were not exported"
        )
        # The original nest stays with the host, for why its rewritten nests do not compile.
        rejected = [
            {
                **item,
                "reason": "its sums in parts do not compile: "
                + record["reason"],
            }
            if item in original
            else item
            for item in package["rejected"]
            if item not in mine
        ]
        package = {
            **package,
            "entries": [item for item in package["entries"] if item not in own],
            "rejected": rejected,
            "descended": [
                item
                for item in package.get("descended", ())
                if item not in opened
            ],
        }
    return package


def _original_spans(
    sources: _Sources,
    record: Mapping[str, Any],
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The spans of ``items`` that hold the original nest of a rewritten reduction: they name its marker."""
    lines = sources.texts[record["source"]].splitlines()
    marker = original_marker(record["tag"])
    return [
        item
        for item in items
        if item["procedure"] == record["procedure"]
        and marker
        in "\n".join(lines[item["first_line"] - 1 : item["last_line"]])
    ]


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
    chosen: Selected,
    sources: _Sources,
    host_nests: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Take the nests of array assignments that did not compile out of the rejections; return the package.

    Such a nest stays in place and runs on the host, as the statement did: it
    is host code for the audit, not a rejected nest. Its record says so
    (``lowered`` is false, with the ``reason``), and ``host_nests`` gets the
    nests of each such record, by the record's identity.
    """
    for record in array_statements:
        if "tag" not in record or record["procedure"] not in chosen:
            continue
        mine = _rewritten_spans(sources, record, package["rejected"])
        if mine:
            record.update(
                lowered=False,
                reason="; ".join(sorted({item["reason"] for item in mine})),
            )
            host_nests[id(record)] = [
                {**item, "source": str(sources.files[record["source"]])}
                for item in mine
            ]
            package = {
                **package,
                "rejected": [
                    item for item in package["rejected"] if item not in mine
                ],
            }
    return package


def _compile(
    selected: Selected,
    extracted: Mapping[str, Any],
    directory: Path,
    *,
    host_threads: int,
    pool: ProcessPoolExecutor | None,
) -> dict[str, Any]:
    """Compile the entries of the selected procedures (see ``compile_resident_entries``)."""
    group = {
        **extracted,
        "entries": [
            item
            for item in extracted["entries"]
            if item["procedure"] in selected
        ],
        "rejected": [
            item
            for item in extracted["rejected"]
            if item["procedure"] in selected
        ],
    }

    def expand(region: Mapping[str, Any]) -> Mapping[str, Any]:
        """The nests of an entry that did not compile, each exported as an entry of its own."""
        return extracted["retry"](
            region["procedure"], region["first_line"], region["last_line"]
        )

    return compile_resident_entries(
        group,
        directory / ENTRIES,
        host_threads=host_threads,
        expand=expand,
        pool=pool,
    )


def _nests(package: Mapping[str, Any]) -> int:
    """The number of source loop nests that the entries of a package cover."""
    return sum(
        len(item["region"]["source_loop_spans"]) for item in package["entries"]
    )


def _summary(package: Mapping[str, Any]) -> SelectionSummary:
    """What the selection compiled."""
    summary: SelectionSummary
    summary = {
        "entries": len(package["entries"]),
        "nests": _nests(package),
        "rejected": package["rejected"],
    }
    if package.get("descended"):
        # Loops the host runs around entries: each did not compile as a nest of its own.
        summary["descended"] = package["descended"]
    return summary


@dataclass(frozen=True)
class PassRecords:
    """What each pass over the text of the sources did (see ``prepare`` for what a record says)."""

    inlined: list[InlineRecord]
    associations: list[dict[str, Any]]
    automatic: list[dict[str, Any]]
    private_arrays: list[dict[str, Any]]
    strips: list[dict[str, Any]]
    helpers: list[dict[str, Any]]
    constant_arrays: list[dict[str, Any]]
    section_operations: list[dict[str, Any]]
    array_statements: list[dict[str, Any]]
    element_accumulators: list[dict[str, Any]]
    iteration_sums: list[dict[str, Any]]
    element_sums: list[dict[str, Any]]
    scattered_sums: list[dict[str, Any]]
    reductions: list[dict[str, Any]]


def rewrite_sources(
    sources: _Sources, selection: Selection
) -> tuple[PassRecords, Selection]:
    """Run the passes that write the selected procedures in a form whose loop nests can be exported.

    Returns their records, and the selection with the procedures the passes
    added to it: the versions of selected procedures for calls that leave
    out optional arguments.
    """
    selected = selection.selected
    constants = integer_parameters(sources.texts.values())
    integers = integer_variables(sources.texts.values())
    # Calls are replaced first, so that assumed conditions also fold what the calls brought in.
    inlined: list[InlineRecord] = []
    for original in list(sources.files):
        text, records = inline_calls(
            sources.texts[original],
            selected.patterns,
            selection.inline,
            constants,
            integers,
        )
        sources.update(original, text)
        inlined += records
    for assumption in selection.assumptions:
        _specialized(sources, assumption, constants)
    # An associate name in a loop is the variable it stands for, so that the loop's nests can name it.
    associations = sources.each(
        lambda _original, text: expand_associations(text, selected)
    )
    # An automatic array that a loop uses lives from call to call, so that an entry can bind it.
    automatic = sources.each(
        lambda _original, text: keep_automatic_arrays(text, selected, constants)
    )
    # A private array of run-time size gets elements for each iteration of the loops it is private to.
    private_arrays = sources.each(
        lambda original, text: expand_private_arrays(
            text, selected, sources.others(original)
        )
    )
    # One that could get none, a scratch array of a nest written for a cache, is read as what defines it,
    # and the nest's loops over strips and over a strip's points become loops over the points.
    forwarded = sources.each(
        lambda original, text: forward_scratch_arrays(
            text, selected, sources.others(original)
        )
    )
    # The record of such an array says what became of it in the end.
    looked_at = {(record["procedure"], record["array"]) for record in forwarded}
    private_arrays = [
        record
        for record in private_arrays
        if "reason" not in record
        or (record["procedure"], record["array"]) not in looked_at
    ] + forwarded
    strips = sources.each(
        lambda original, text: join_strips(
            text, selected, sources.others(original)
        )
    )
    # What the selected procedures call is written in a form their loop nests can take in.
    helpers = sources.each(
        lambda _original, text: prepare_helpers(text, selected)
    )
    # A call that leaves out optional arguments now calls a version of its procedure without them. The version
    # of a selected procedure is selected with it: its nests are those of the procedure, and become entries too.
    selection = replace(
        selection,
        procedures=(
            *selection.procedures,
            *sorted(
                {
                    record["callee"].rsplit("::", 1)[0]
                    + "::"
                    + record["version"]
                    for record in helpers
                    if "version" in record and record["callee"] in selected
                }
            ),
        ),
    )
    selected = selection.selected
    # An array that every assignment gives one constant is read as the constant: a version without an optional
    # argument is left with such an array where the argument would have refined a default.
    constant_arrays = sources.each(
        lambda original, text: fold_constant_arrays(
            text, selected, sources.others(original)
        )
    )
    # In a nest, the array operations of run-time extent become the loops they stand for.
    section_operations = sources.each(
        lambda original, text: lower_section_operations(
            text, selected, sources.others(original)
        )
    )
    # Array assignments outside loops become the loop nests they stand for.
    # One of the kept automatic arrays has the shape its declaration gives it.
    shaped = {(record["procedure"], record["array"]) for record in automatic}
    array_statements = sources.each(
        lambda original, text: lower_array_statements(
            text, selected, sources.others(original), shaped
        )
    )
    # A loop each of whose iterations sums the terms of a nest into a scalar keeps the sums of all its
    # iterations in an array, so that the device can sum them in parts like the sums below.
    # A nest that accumulates into an element that its loops do not choose accumulates in a scalar instead.
    element_accumulators = sources.each(
        lambda original, text: lower_element_accumulators(
            text, selected, sources.others(original)
        )
    )
    # Sums of reals are taken where the source or the description leaves their order free.
    unordered = selection.reorder_sums
    iteration_sums = sources.each(
        lambda _original, text: lower_iteration_sums(
            text, selected, unordered=unordered
        )
    )
    # A nest that sums into elements of an array, in an order the source left free, sums one iteration of its
    # outer loops at a time first, so that only its innermost loop is left to run inside each parallel iteration.
    element_sums = sources.each(
        lambda _original, text: lower_element_sums(
            text, selected, unordered=unordered
        )
    )
    # A nest that sums into elements that its own values choose, in an order the source left free, sums into a
    # copy of the arrays for each of many slots first, so that the slots can run at once.
    scattered_sums = sources.each(
        lambda original, text: lower_scattered_sums(
            text,
            selected,
            unordered=unordered,
            sources=sources.others(original),
        )
    )
    # Nests that only accumulate scalars get a form whose partial results the device can store.
    reductions = sources.each(
        lambda _original, text: lower_reductions(
            text, selected, unordered=unordered
        )
    )
    return PassRecords(
        inlined,
        associations,
        automatic,
        private_arrays,
        strips,
        helpers,
        constant_arrays,
        section_operations,
        array_statements,
        element_accumulators,
        iteration_sums,
        element_sums,
        scattered_sums,
        reductions,
    ), selection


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
    None; ``entries``, the directories of the compiled entries; ``selection``,
    what the selection compiled; ``audit``, the host statements that touch bound
    arrays (see ``audit``); ``inlined``, the calls the selection asked to replace
    by the callee's statements, each ``inlined`` or with the ``reason`` it
    stays a call; ``helpers``, the rewrites of the procedures the selected ones
    call (see ``compiler.resident.helpers``); ``section_operations``, the
    statements of nests whose array operations of run-time extent became
    loops, or the ``reason`` they stay (see ``lower_section_operations``);
    ``array_statements``, the array
    assignments outside loops in
    the selected procedures, each ``lowered`` to its loop nest or with the
    ``reason`` it stays host code (see ``compiler.resident.array_statements``);
    ``reductions``, the loop nests that only
    accumulate scalars, each with ``compiled`` or the ``reason`` it stays on
    the host (see ``compiler.resident.reductions``), with ``element_accumulators``,
    ``iteration_sums``, ``element_sums`` and ``scattered_sums``, the nests those
    passes wrote before; ``private_arrays``, the
    arrays of run-time size that a loop's OpenMP directive made private, each
    ``expanded`` over the loops of a nest (see
    ``compiler.resident.private_arrays``), ``forwarded`` to where it is read
    (see ``compiler.resident.cache_forms``) or with the ``reason`` it stays as
    it is; ``constant_arrays``, the arrays that every assignment gives one
    constant, each read as that ``constant`` or with the ``reason`` it stays
    (see ``compiler.resident.constant_arrays``); ``strips``, the nests whose
    loops over strips were joined with the loops over a strip's points (see
    ``compiler.resident.cache_forms``); ``automatic``, the automatic arrays
    that now live from call to call (see ``storage.keep_automatic_arrays``);
    ``temporaries``, the
    arrays a selected procedure allocates and deallocates in each call, whose
    storage the domain lends instead (see ``storage.lend_storage``); and
    ``copies``, the calls that would hand a procedure that sees to its arrays
    a copy, each with the test of contiguity it runs and the temporaries it
    manages otherwise, or the end of the stay on the device before it (see
    ``compiler.resident.copies``).
    The directory must not exist. The entries are compiled ``jobs`` at a time,
    which changes nothing of what is written.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    project = _qualified_selection(project)
    if project.selection.reach:
        project = _with_reached(project, directory, fortran=fortran, jobs=jobs)
    sources = _configured(project, directory, fortran=fortran, jobs=jobs)
    edited: dict[Path, str] = {}
    added: dict[str, str] = {}
    if project.edit is not None:
        # An edit whose place is not in the sources fails here, not once every entry has been compiled. The
        # edit itself is made to the texts as they come out of the preparation.
        edited, added = _edited(project.edit, sources.texts)
    # Host code that runs while a stay is open is looked at, wherever the source or the edit opens it.
    stays = stay_holders(
        [*{**sources.texts, **edited}.values(), *added.values()]
    )
    passes, selection = rewrite_sources(sources, project.selection)
    selected = selection.selected
    lowered = [record for record in passes.reductions if "tag" in record]

    extracted = export_resident_entries(
        list(sources.files.values()),
        selected.patterns,
        directory / EXTRACTED,
        follow=project.follow,
        stays=stays,
    )
    followed: list[str] = extracted["followed"]
    # The nests of the array assignments that stay on the host, by the identity of the assignment's record.
    host_nests: dict[int, list[dict[str, Any]]] = {}
    with compiling_pool(jobs) or nullcontext() as pool:
        package = _compile(
            selected, extracted, directory, host_threads=host_threads, pool=pool
        )
        package = _settle_reductions(
            package, lowered, selected, sources, host_nests
        )
        package = _settle_array_statements(
            package, passes.array_statements, selected, sources, host_nests
        )
        if _nests(package) < selection.minimum_nests:
            raise ValueError(
                f"Entries cover {_nests(package)} loop nests; at least {selection.minimum_nests} are required"
            )

        # What the selected procedures call is host code that is looked at where it stands. Where the selection
        # leaves its rejected nests exactly as they are, they are no host code that is judged.
        host = _host_access(
            extracted,
            [
                package
                if selection.native_rejections
                else {**package, "rejected": []}
            ],
            selected.with_(followed),
            passes.array_statements,
            lowered,
            host_nests,
            sources,
        )
        spliced = splice_resident_entries(
            host.packages,
            directory / SPLICED,
            native=project.native,
            host=host.accessed,
            kept=host.kept,
        )
        texts, touched, added = _final_texts(
            project, sources, spliced, host.temporaries, lowered
        )
        # What stands in for the copies that calls would hand procedures that see to their arrays, written as the
        # sources are written out: whether an array is a target shows there.
        copies = CopyWriter(sources.files, extracted["copies"], host.findings)
        records, directives = _write_sources(
            project, directory / SOURCES, texts, touched, added, pool, copies
        )

    summary = _summary(
        host.packages[0] if selection.native_rejections else package
    )
    result: PreparedProject
    result = {
        "version": 1,
        "kind": "resident_application",
        "defines": list(project.defines),
        "sources": records,
        "entries": [
            item["directory"]
            for package in host.packages
            for item in package["entries"]
        ],
        "selection": summary,
        "directives": directives,
        "audit": copies.audit,
        "inlined": passes.inlined,
        "associations": _without(passes.associations, ()),
        "helpers": _without(passes.helpers, ()),
        "section_operations": _without(passes.section_operations, ()),
        "array_statements": _without(
            passes.array_statements, {"tag", "arrays", "text"}
        ),
        "reductions": _without(passes.reductions, {"tag"}),
        "element_sums": _without(passes.element_sums, ()),
        "scattered_sums": _without(passes.scattered_sums, ()),
        "iteration_sums": _without(passes.iteration_sums, ()),
        "element_accumulators": _without(passes.element_accumulators, ()),
        "private_arrays": _without(passes.private_arrays, ()),
        "constant_arrays": _without(passes.constant_arrays, ()),
        "strips": _without(passes.strips, ()),
        "automatic": _without(passes.automatic, ()),
        "followed": followed,
        "temporaries": [
            {"procedure": item["procedure"], "name": item["name"]}
            for item in host.temporaries
        ],
        "copies": copies.records,
    }
    write_record(directory / PACKAGES, host.packages)
    write_record(directory / PREPARED, result)
    return result


def _qualified_selection(project: ResidentProject) -> ResidentProject:
    """The project with the names of its selection as the patterns over qualified names they stand for."""
    units: set[str] = set()
    programs: dict[str, str] = {}
    elsewhere: list[str] = []
    for source in project.sources:
        text = source.read_text(errors="replace")
        units |= unit_names(text)
        program = re.search(r"(?im)^[ \t]*program[ \t]+([a-z_]\w*)", text)
        if program is not None:
            programs[program.group(1).lower()] = text[program.end() :]
        elsewhere.append(text if program is None else text[: program.start()])
    outside = "\n".join(elsewhere)

    def qualified(names: Iterable[str]) -> tuple[str, ...]:
        return tuple(
            _qualified(name, units, programs, outside) for name in names
        )

    selection = project.selection
    return replace(
        project,
        selection=replace(
            selection,
            procedures=qualified(selection.procedures),
            inline=qualified(selection.inline),
            assumptions=tuple(
                replace(item, procedures=qualified(item.procedures))
                for item in selection.assumptions
            ),
            reach=qualified(selection.reach),
            reorder_sums=qualified(selection.reorder_sums),
        ),
    )


def _with_reached(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> ResidentProject:
    """The project with the procedures its selection reaches from, and all that the selection reaches, selected.

    What it reaches is found in the sources configured with those
    procedures selected, as their passes see them.
    """
    selection = project.selection
    roots = replace(
        project,
        selection=replace(
            selection,
            procedures=(*selection.procedures, *selection.reach),
            reach=(),
        ),
    )
    sources = _configured(roots, directory / REACH, fortran=fortran, jobs=jobs)
    reached = reached_procedures(
        list(sources.files.values()), roots.selection.selected.patterns
    )
    return replace(
        roots,
        selection=replace(
            roots.selection, procedures=(*roots.selection.procedures, *reached)
        ),
    )


def _configured(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> _Sources:
    """The project's sources, preprocessed, with the rewrites the project names applied."""
    configured = configure_sources(
        project.sources,
        project.selection.selected,
        directory / CONFIGURED,
        fortran=fortran,
        defines=project.defines,
        include=project.include,
        jobs=jobs,
    )
    originals = [
        Path(item["original"]["path"]) for item in configured["sources"]
    ]
    rewrites = {
        path.resolve(): functions
        for path, functions in project.rewrites.items()
    }
    unknown = set(rewrites) - set(originals)
    if unknown:
        raise ValueError(
            "Rewrites name files that are not project sources: "
            + ", ".join(sorted(map(str, unknown)))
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
        for rewrite in rewrites.get(original, ()):
            text = rewrite(text)
        sources.update(original, text)
    return sources


def _final_texts(
    project: ResidentProject,
    sources: _Sources,
    spliced: Mapping[str, Any],
    temporaries: Iterable[Mapping[str, Any]],
    lowered: Iterable[Mapping[str, Any]],
) -> tuple[dict[Path, str], set[Path], dict[str, str]]:
    """The text of each source with the entry calls in place, the sources that changed, and the added sources.

    The texts take the spliced sources, lend the storage of the temporaries,
    run the original nest of each rewritten reduction that did not compile,
    and get the project's edit.
    """
    replaced = {
        item["original"]["path"]: Path(item["replacement"]["path"])
        for item in spliced["sources"]
    }
    texts: dict[Path, str] = {}
    touched = set(sources.changed)
    for original in sources.files:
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
    for original in sources.files:
        names = by_source.get(
            str(sources.files[original].resolve())
        ) or by_source.get(str(sources.files[original]))
        if names:
            texts[original] = lend_storage(texts[original], names)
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
        changed, added = _edited(project.edit, texts)
        touched.update(
            key for key, text in changed.items() if text != texts[key]
        )
        texts.update(changed)
    return texts, touched, added


def _edited(
    edit: Callable[[dict[Path, str]], EditedTexts], texts: Mapping[Path, str]
) -> tuple[dict[Path, str], dict[str, str]]:
    """What a project's edit makes of the texts: the sources it changes, and those it adds by file name."""
    changed: dict[Path, str] = {}
    added: dict[str, str] = {}
    for key, text in edit(dict(texts)).items():
        if key in texts:
            changed[Path(key)] = text
        elif Path(key).name != str(key):
            raise ValueError(
                "An edit may add sources only under a plain file name: "
                + str(key)
            )
        else:
            added[str(key)] = text
    return changed, added


class _HostAccess(NamedTuple):
    """What ``_host_access`` finds."""

    # The temporary arrays whose storage the domain lends.
    temporaries: list[dict[str, Any]]
    findings: list[AuditFinding]
    # The host code that gets access generated around it.
    accessed: list[dict[str, Any]]
    # The packages, with what each nest that stays on the host needs.
    packages: list[dict[str, Any]]
    # The arrays that entries may keep on the device (see ``HostAudit``).
    kept: set[str]


def _spelled(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """The names of arrays as host code names them: a module array that it reaches through a call by the name
    its module gives it."""
    return [
        item["use"][1] + item["name"][len(item["name"].split("%", 1)[0]) :]
        if item.get("use")
        else item["name"]
        for item in items
    ]


def _judged(region: dict[str, Any], judge: HostAudit) -> dict[str, Any]:
    """A nest that stays on the host, with the arrays it needs and whether the values leave the device for it."""
    if "arrays" not in region:
        return region
    need = judge.needed(region)
    return {
        **region,
        "arrays": need.records if need else [],
        "leave": bool(need and need.access == LEAVE),
        "publish": bool(need and need.access == PUBLISH),
    }


def _host_access(
    extracted: Mapping[str, Any],
    packages: Sequence[dict[str, Any]],
    watched: Selected,
    array_statements: Iterable[dict[str, Any]],
    reductions: Iterable[dict[str, Any]],
    host_nests: Mapping[int, list[dict[str, Any]]],
    sources: _Sources,
) -> _HostAccess:
    """Judge the host code of the watched procedures: what gets access generated around it, and which kind.

    ``host_nests`` are the nests of the array assignments that stay on the
    host (see ``_settle_array_statements``) and the original nests of the
    rewritten reductions whose nests compiled (see ``_settle_reductions``).
    """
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
    judge = HostAudit(extracted, packages, watched)
    audited = judge.findings(reached)
    findings = [finding for finding, _statement in audited]
    # A nest that stays on the host is host code like any statement, and is judged the same way. So are the
    # statements of an entry, for where the entry does not run them: they get what they need then.
    judged = [
        {
            **package,
            "entries": [
                {
                    **item,
                    "region": {
                        **item["region"],
                        "fallback": _judged(
                            dict(item["region"].get("host_code", {})), judge
                        ),
                    },
                }
                for item in package["entries"]
            ],
            "rejected": [
                _judged(region, judge) for region in package["rejected"]
            ],
        }
        for package in packages
    ]
    # Each of them gets the access it needs generated around it.
    accessed = [
        {
            **statement,
            "leave": finding["access"] == LEAVE,
            "publish": finding["access"] == PUBLISH,
        }
        for finding, statement in audited
    ]
    for record in array_statements:
        # The nests of an array assignment that stay on the host are host code like the statement: a dummy
        # among its arrays may be associated with one an entry elsewhere binds under another name.
        nests = (
            [_judged(nest, judge) for nest in host_nests.get(id(record), ())]
            if record.get("lowered") is False
            else []
        )
        needing = [
            nest
            for nest in nests
            if nest["arrays"] or nest["leave"] or nest["publish"]
        ]
        if needing:
            access = (
                LEAVE
                if any(nest["leave"] for nest in needing)
                else PUBLISH
                if any(nest["publish"] for nest in needing)
                else ARRAYS
            )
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
                    "arrays": sorted(
                        {
                            item["name"]
                            for nest in needing
                            for item in nest["arrays"]
                        }
                    ),
                    "calls": [],
                    "text": record["text"],
                    "access": access,
                }
            )
            accessed += needing
    for record in reductions:
        # The original nest of a reduction runs where its rewritten nests do not, as host code: no finding of
        # the audit, since it does not run while they do.
        nests = [
            _judged(nest, judge) for nest in host_nests.get(id(record), ())
        ]
        accessed += [
            nest
            for nest in nests
            if nest["arrays"] or nest["leave"] or nest["publish"]
        ]
    return _HostAccess(temporaries, findings, accessed, judged, judge.bound)


def _addressable(arguments: tuple[str, bool]) -> str:
    """``addressable_arrays`` of a text and whether its own arrays are bound; for a pool of processes."""
    text, own = arguments
    return addressable_arrays(text, own=own)


def _write_sources(
    project: ResidentProject,
    output: Path,
    texts: Mapping[Path, str],
    touched: Collection[Path],
    added: Mapping[str, str],
    pool: ProcessPoolExecutor | None,
    finish: Callable[[Path, str], str],
) -> tuple[list[ResidentSource], int]:
    """Expand the directives, add TARGET where bindings need it, have ``finish`` write the calls that copies would
    be handed to anew (it gets a source's original path and its text), and write each changed source into
    ``output``.

    Returns one record per source and the number of directives expanded.
    Each text is parsed for its arrays, in the processes of ``pool`` where
    there is one.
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
    expanded = {
        original: expand_directives(text, origin=original.stem.lower())
        for original, text in texts.items()
    }
    # Every source's dummy arrays get the attribute; the arrays of its own only where they are bound.
    tasks = [
        (
            text,
            bindable_sources is None
            or original in bindable_sources
            or original.name in bindable_sources,
        )
        for original, (text, _directives) in expanded.items()
    ]
    bindable = list(
        pool.map(_addressable, tasks)
        if pool is not None
        else map(_addressable, tasks)
    )
    for (original, (text, found)), bound in zip(
        expanded.items(), bindable, strict=True
    ):
        bound = finish(original, bound)
        directives += len(found)
        changed = original in touched or bool(found) or bound != text
        resident = original
        if changed:
            name = original.name
            if name in names:
                name = distinct_name(original)
            names.add(name)
            resident = output / name
            resident.write_text(bound)
        records.append(
            {
                "original": str(original),
                "resident": str(resident),
                "changed": changed,
            }
        )
    for name, text in added.items():
        text, found = expand_directives(text, origin=Path(name).stem.lower())
        directives += len(found)
        (output / name).write_text(text)
        records.append(
            {"original": None, "resident": str(output / name), "changed": True}
        )
    return records, directives
