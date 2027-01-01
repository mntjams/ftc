"""
Prepare the sources of an application whose selected nests stay on the
device.

A ``ResidentProject`` names the application's Fortran sources and the
routines whose nests become compiled entries. ``prepare`` preprocesses the
sources, exports and compiles the entries, puts their calls back in place and
expands the residency directives. What it returns says which file the resident
build compiles for each original source and which entry directories to add;
``compiler.resident.build`` turns that into executables.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from shutil import rmtree
from typing import Any, NamedTuple, NotRequired, Protocol, TypedDict, cast

from compiler.frontend.resolver import map_held_modules
from compiler.frontend.syntax import parse_fortran
from compiler.ir import FileLine
from compiler.resident.array_statements import (
    lower_array_statements,
    lower_section_operations,
)
from compiler.resident.cache_forms import forward_scratch_arrays, join_strips
from compiler.resident.configure import configure_sources
from compiler.resident.copies import CopyWriter
from compiler.resident.directives import expand_directives, find_stay_holders
from compiler.resident.files import make_distinct_name, write_record
from compiler.resident.helpers import prepare_helpers_across
from compiler.resident.inlining import InlineRecord, inline_calls
from compiler.resident.list_gathers import gather_lists, guard_list_gathers
from compiler.resident.private_arrays import expand_private_arrays
from compiler.resident.reductions import (
    LOWERED_NESTS,
    SplitSources,
    lower_element_accumulators,
    lower_element_sums,
    lower_iteration_sums,
    lower_reductions,
    split_scattered_sums,
    write_original_marker,
)
from compiler.resident.refusals import list_refused_forms
from compiler.resident.specialize import specialize
from compiler.resident.storage import (
    keep_automatic_arrays,
    lend_storage,
    write_targets,
)
from compiler.resident.switches import (
    SwitchBranches,
    find_switch_branches,
    write_switch,
)
from compiler.resident.targets import TargetSource, find_required_targets
from compiler.resident.thread_checks import write_thread_checks
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    export_resident_entries,
    list_reached_routines,
    list_threaded_routines,
    make_compiling_pool,
    make_host_statement_id,
)
from compiler.scopes.resident_records import (
    IncomingReadReason,
    ListChoiceReason,
)
from compiler.scopes.resident_splice import (
    collect_bound_fields,
    collect_bound_resources,
    may_be_kept,
    may_hold_kept,
    only_releases,
    splice_resident_entries,
)
from compiler.source_analysis.associations import expand_associations
from compiler.source_analysis.change_summaries import (
    ChangeSummaries,
    summarize_changes,
)
from compiler.source_analysis.editing import (
    replace_openmp_sentinels,
    uncomment_openmp_lines,
)
from compiler.source_analysis.line_maps import (
    LineMap,
    Locate,
    follow_line_map,
    trace_changes,
)
from compiler.source_analysis.named_constants import (
    IntegerConstants,
    collect_integer_constants,
)
from compiler.source_analysis.reach import compute_closure, invert_edges
from compiler.source_analysis.routines import (
    Selected,
    collect_unit_names,
    list_routines,
)
from compiler.source_analysis.syntax_queries import (
    OPAQUE,
    UNRESOLVED,
    is_dummy_resource,
)

type _Edit = Callable[[dict[Path, str]], Mapping[Path, str]]

# What a preparation writes into its directory: the preprocessed sources, those
# a pass changed, the exported entry nests, the compiled entries, the sources
# with the entry calls, and the resident sources.
CONFIGURED, REWRITTEN, EXTRACTED, SPLICED, SOURCES = (
    "configured",
    "rewritten",
    "extracted",
    "spliced",
    "sources",
)
ENTRIES = "entries"

# Where a selection that reaches from routines is configured once with those
# alone, to find what they reach.
REACH = "reach"

# The record of a preparation (see ``PreparedProject``).
PREPARED = "prepared.json"

# The packages of entries that the written sources call, as the preparation
# settled them.
PACKAGES = "packages.json"

# The key under which a pass's record holds where its line stands in the
# user's sources, beside the line of the text the pass read (see
# ``_Sources.add_original_place``).
_PLACE = "place"

# The kinds of access the audit gives host code: to the arrays it touches, to
# every value (all come back first), or none (the values stop being kept on the
# device).
# Where the storage or the old values of all arrays end, the domain forgets
# them and moves nothing.
ARRAYS, PUBLISH, LEAVE = "arrays", "publish", "leave"
RELEASE = "release"


class Need(NamedTuple):
    """What the audit says a piece of host code needs."""

    # The names of the arrays, as the code can name them.
    arrays: list[str]

    # ARRAYS, PUBLISH or LEAVE.
    access: str

    # The records of the arrays, for
    # ``resident_splice.write_host_access_block``.
    records: list[dict[str, Any]]


class ResidentSource(TypedDict):
    """An original source and the resident file built in its place."""

    original: str
    resident: str
    changed: bool


class SelectionSummary(TypedDict):
    """What the selection compiled (see ``_summarize``)."""

    entries: int
    nests: int
    rejected: list[dict[str, Any]]
    descended: NotRequired[list[dict[str, Any]]]


class RefusedRoutine(TypedDict):
    """A **Routine** with a form that is not accepted."""

    routine: str
    source: str
    line: int

    # Such as ``a branch to a label`` (see ``accepted_forms``).
    form: str


class AuditFinding(TypedDict):
    """A host statement that touches an array an entry binds."""

    id: str
    routine: str
    source: str
    first_line: int
    last_line: int
    arrays: list[str]
    calls: list[str]
    text: str
    access: str

    # When a copy or callback needs no handover.
    unless: NotRequired[str]


class _PassReport(TypedDict):
    """Ordinary passes in report order, independent of when they run."""

    associations: list[dict[str, Any]]
    helpers: list[dict[str, Any]]
    section_operations: list[dict[str, Any]]
    array_statements: list[dict[str, Any]]
    reductions: list[dict[str, Any]]
    element_sums: list[dict[str, Any]]
    scattered_sums: list[dict[str, Any]]
    iteration_sums: list[dict[str, Any]]
    element_accumulators: list[dict[str, Any]]
    private_arrays: list[dict[str, Any]]
    gathered_lists: list[dict[str, Any]]
    strips: list[dict[str, Any]]
    automatic: list[dict[str, Any]]


class PreparedProject(_PassReport):
    """What ``prepare`` returns and writes as ``prepared.json``."""

    version: int
    kind: str
    defines: list[str]

    # How long each step took, in order (see ``_StepTimer``).
    seconds: dict[str, float]

    sources: list[ResidentSource]
    entries: list[str]
    selection: SelectionSummary
    refused: list[RefusedRoutine]
    directives: int
    audit: list[AuditFinding]
    inlined: list[InlineRecord]
    followed: list[str]
    temporaries: list[dict[str, str]]
    copies: list[dict[str, Any]]


@dataclass(frozen=True)
class Assumption:
    """
    Conditions that usually hold when some selected routines run.

    ``conditions`` are comparisons ``<expression> <relation> <integer
    constant>``, or LOGICAL variables and their negations. Each of the
    ``routines`` (exact names) gets a specialization, a second body with the
    branches they decide folded away, used while they hold, so that nests
    the branches kept apart can share an entry and a launch (see
    ``compiler.resident.specialize``). The routines are selected with the
    selection's own.
    """

    routines: tuple[str, ...]
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class Selection:
    """
    The routines whose nests become entries, and how their entries are
    compiled.

    - ``routines`` are ``module::name`` values or globs over them; an internal
      routine is ``host::name`` after its host's name, an external routine
      ``$external::name``. A pattern that begins with none of these, ``name`` or
      ``host::name``, names its routine in whichever module it stands, like
      ``*::name``.
    - ``inline`` names routines (``module::name``) whose calls from the selected
      routines are replaced by their statements, so that the nests of several
      calls in a row can share entries and launches; a call that keeps its nest
      on the host is replaced without being named (see
      ``compiler.resident.inlining``); a call that cannot be replaced exactly
      stays a call.
    - ``assumptions`` are selected too, with their conditions.
    - ``minimum_nests`` is the number of source nests that must end up
      compiled; fewer is an error, so lost coverage is not silent.
    - ``reach`` names routines that are selected with all that the selection
      reaches by calls where its entries run (see
      ``resident_entries.list_reached_routines``), so that the selection need
      not name it.
    - In the routines ``reorder_sums`` names, a sum of reals may be summed in
      parts, in an order of the compiler's, as if an OpenMP ``reduction`` clause
      said so: its last bits can differ from the host's (see
      ``compiler.resident.reductions``).
    - ``outside_code`` names, by name or pattern, routines without a body in
      the sources that are **Outside code** (see
      ``change_summaries.summarize_changes``).
    - ``threaded`` is for the preparation to fill in: by **Threaded routine**,
      the reason why it stays on the host, selected or not (see
      ``_configure_beside_threads``).
    """

    routines: tuple[str, ...]
    inline: tuple[str, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    minimum_nests: int = 0
    reach: tuple[str, ...] = ()
    reorder_sums: tuple[str, ...] = ()
    outside_code: tuple[str, ...] = ()
    threaded: Mapping[str, str] = field(default_factory=lambda: {})

    def collect_named(self) -> Selected:
        """Collect the patterns of every option that name a routine."""
        return Selected.make(
            (
                *self.selected.patterns,
                *self.inline,
                *self.reach,
                *self.reorder_sums,
            )
        ).keep_names()

    @property
    def selected(self) -> Selected:
        """
        The selected routines, those of the assumptions among them, but for
        the **Threaded routines**.
        """
        selected = Selected.make(
            (
                *self.routines,
                *(name for item in self.assumptions for name in item.routines),
            )
        )
        return replace(selected, excluded=frozenset(self.threaded))


@dataclass(frozen=True)
class ResidentProject:
    """
    An application and what of it stays on the device.

    - ``sources`` are all Fortran sources that the selected routines and the
      modules they use live in.
    - ``include`` lists the directories that preprocessing searches for included
      files after each source's own.
    - ``rewrites`` maps a source to the functions from text to text that are
      applied to it before export.
    - ``edit(texts)`` receives all source texts keyed by their original,
      resolved paths. Before export, FTC calls it on configured texts to
      validate edits and find routines that open a stay. FTC calls it again
      after inserting Entry calls and applies the returned changes before
      expanding directives. Return changed texts under their original keys.
      Unknown paths raise ``ValueError``. Input files stay unchanged.
    - ``native(rejected, original)`` may return the replacement for a rejected
      nest instead of the default, which publishes the device values first.
      The record names original lines, as the report does.
    - ``addressable`` lists the sources whose own arrays (those of modules
      and main programs, allocatable locals, and locals whose address the
      generated code takes) get the TARGET attribute a binding needs, as paths
      or, where a file name is unique, as names; None means every source.
      Dummy arrays in any source get it where a binding or a matching interface
      needs it.
    """

    sources: tuple[Path, ...]
    selection: Selection
    defines: tuple[str, ...] = ()
    include: tuple[Path, ...] = ()
    rewrites: Mapping[Path, tuple[Callable[[str], str], ...]] = field(
        default_factory=lambda: {}
    )
    edit: _Edit | None = None
    native: Callable[[dict[str, Any], str], str | None] | None = None
    addressable: tuple[str | Path, ...] | None = None


def _collect_launching(
    packages: Sequence[Mapping[str, Any]], calls: Mapping[str, Iterable[str]]
) -> set[str]:
    """
    Collect the routines in whose calls an entry runs.

    They are the routines with entries, and those that call one of them in turn,
    by the ``calls`` of each.
    """
    callers = invert_edges(calls)
    return set(
        compute_closure(
            {
                item["entry_nests"]["routine"]
                for package in packages
                for item in package["entries"]
            },
            lambda name: callers.get(name, ()),
        )
    )


class HostAudit:
    """
    The judgment on the host code of the routines that see to their own arrays.

    These include followed Routines and exclude PURE Routines, even where
    the selection names them.
    The code is a host statement, or a nest that stays on the host, as the
    export describes them.

    A finding's ``access`` says what happens before the statement:
    - ``arrays`` gives the host the arrays the statement touches.
    - ``publish`` brings every value back when some array is unknown or
      cannot be named here.
    - ``leave`` ends the stay when a call may deallocate a kept array or
      both access arrays and reach entries, or when a loop statement reads
      an array while entries run inside the loop.
    """

    def __init__(
        self,
        extracted: Mapping[str, Any],
        packages: Sequence[Mapping[str, Any]],
        gathered: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        self.asking = set(extracted["asking"])
        self.bound = collect_bound_resources(packages)
        gathered = [record for record in gathered if record.get("compiled")]
        self.gatherers = {
            f"{record['routine']}::{record['tag'].removesuffix('_')}"
            for record in gathered
        }
        self.gathered_tables = {
            table["resource"]
            for record in gathered
            for table in record.get("tables", ())
        }

        # Fields of elements that host code may reach in an array no item of it
        # names (``inside``).
        self.fields = collect_bound_fields(packages)

        # Those that Entries gather from the elements of an array.
        # The address of an element does not find the gathered copy.
        self.element_fields = collect_bound_fields(packages, elements=True)

        # A component whose owner the caller cannot name may still be
        # kept through a Dummy argument or a pointer.
        # Direct field bindings are already checked against "inside".
        self.indirect_allocation = any(
            resource["rank"]
            and (
                (
                    is_dummy_resource(resource["resource"])
                    and "element_field" not in resource["attributes"]
                )
                or "pointer" in resource["attributes"]
            )
            for package in packages
            for item in package["entries"]
            for resource in item["entry_nests"]["resources"]
        )

        self.forwarders: Mapping[str, Any] = extracted.get("forwarders", {})
        self.followed = set(extracted.get("followed", ()))

        # The routines in whose calls an entry runs: those with entries of their
        # own, and those that call one of them, themselves or through the host
        # routines they call.
        self.launching = _collect_launching(
            packages,
            {
                **extracted.get("callees", {}),
                **{
                    name: record["calls"]
                    for name, record in self.forwarders.items()
                },
            },
        )

        # An array that host code hands to a call in which entries may run may
        # stay on the device when the call returns, kept under the name the
        # callee gives it: whether the domain holds it is asked where host code
        # names it.
        self.bound = self.bound | {
            item["resource"]
            for statement in extracted.get("host_statements", ())
            if any(self.reaches(call) for call in statement["calls"])
            for item in statement["arrays"]
            if item.get("handed")
        }

    def _is_theirs(self, item: Mapping[str, Any], calls: Sequence[str]) -> bool:
        """
        Check whether host code hands an array to its calls, and they see to it.

        A routine that sees to its own arrays sees to one handed whole. A
        section only one with entries sees to: a followed routine asks for its
        dummy argument, which is no array the domain keeps.
        """
        return bool(item["handed"]) and all(
            self.is_covered(call, entries=bool(item.get("section")))
            for call in calls
        )

    def is_covered(
        self,
        call: str,
        visiting: tuple[str, ...] = (),
        *,
        entries: bool = False,
    ) -> bool:
        """
        Check whether the callee handles its own Host access or just
        forwards arrays to Routines that do.

        With ``entries``, a followed routine does not count. ``visiting`` are
        the wrappers on the way to this one.
        """
        if call in self.asking:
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
                self.is_covered(item, (*visiting, call), entries=entries)
                for item in wrapper["calls"]
            )
        )

    def reaches(self, call: str) -> bool:
        """
        Check whether an entry may run in a call (see ``launching``).

        A selected routine without entries, which calls none that has one, runs
        host code only: what a call into it hands over stays handed.
        """
        return call in self.launching

    def collect_reached(
        self, calls: Iterable[str]
    ) -> tuple[dict[str, dict[str, bool]], bool]:
        """
        Collect the arrays that the host routines behind ``calls`` touch without
        being handed them.

        Each array comes with whether it may be ``written`` or ``released``. An
        array that a routine only passes whole to selected routines, or to
        wrappers around them, is theirs. The flag that is returned too says that
        a call may reach a routine that is not known.
        """
        found: dict[str, dict[str, bool]] = {}
        opaque = False
        for name in compute_closure(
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
                or not self.fields.isdisjoint(record.get("addressed", ()))
            )
            handed_on = all(self.is_covered(call) for call in record["calls"])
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

    def _leaves_ended_arrays(self, calls: Iterable[str]) -> bool:
        """
        Tell whether a call may leave the domain an array that has ended.

        A host routine behind it can hand an entry an array of its own.
        """
        return any(
            self.reaches(taker)
            for name in compute_closure(
                calls,
                lambda name: self.forwarders.get(name, {}).get("calls", ()),
            )
            for taker in self.forwarders.get(name, {}).get("hands_own", ())
        )

    def find_need(self, code: Mapping[str, Any]) -> Need | None:
        """Find what a piece of host code needs; None where it needs nothing."""
        items = {
            item["resource"]: (
                item
                if may_hold_kept(item, self.bound)
                else {**item, "gathered": True}
            )
            for item in code["arrays"]
            if may_hold_kept(item, self.bound)
            or (
                item["access"] != "read"
                and item["resource"] in self.gathered_tables
            )
        }
        # A BLOCK bound may read an array that first becomes visible
        # inside the BLOCK.
        # Its Host access must precede the BLOCK.
        if any(item.get("unnameable") for item in items.values()):
            return Need([], LEAVE, [])
        if code.get("reentrant"):
            # Publishing leaves Entries active.
            # Host code could launch one, then read or free its data.
            return Need([], LEAVE, [])
        if code.get("acknowledged"):
            return None

        # A callee handles its body, but the caller must supply the
        # values read by its declarations, even before an Entry runs.
        for root, item in items.items():
            if item.get("on_entry") and self._is_theirs(item, code["calls"]):
                items[root] = {**item, "handed": False, "access": "read"}

        touched, opaque = self.collect_reached(code["calls"])
        opaque = (
            opaque
            or code.get("opaque", False)
            or (
                self.indirect_allocation
                and code.get("indirect_allocation", False)
            )
            or not self.fields.isdisjoint(code.get("inside", ()))
            or not self.element_fields.isdisjoint(code.get("addressed", ()))
            or any(
                item.get("characters") == "bytes"
                and not self._is_theirs(item, code["calls"])
                for item in items.values()
            )
        )
        forgets = self._leaves_ended_arrays(code["calls"])

        # The arrays that routines behind the calls touch on their own, where
        # the code cannot see when.
        behind: set[str] = set()
        for item in code.get("reached", ()):
            use = touched.get(item["resource"])
            held = may_hold_kept(item, self.bound)
            if use is None or not (
                held
                or (
                    (use["written"] or use["released"])
                    and item["resource"] in self.gathered_tables
                )
            ):
                continue

            behind.add(item["resource"])

            # What the code cannot name, it cannot ask for alone.
            opaque = opaque or item.get("unnameable", False)

            forgets = forgets or use["released"]
            access = "write" if use["written"] else "read"
            known = items.get(
                item["resource"],
                {
                    **item,
                    "access": "read",
                    **({} if held else {"gathered": True}),
                },
            )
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
        arrays = _list_host_names(kept)
        if forgets:
            # Host code in there may deallocate an array: nothing of it may stay
            # registered.
            return Need(arrays, LEAVE, kept)

        # A required leave takes precedence over publication.
        # A call can launch and change the array even after publication.
        calls = code["calls"]
        launches = any(self.reaches(call) for call in calls)
        if (
            opaque
            and code["kind"] == "Call_Stmt"
            and UNRESOLVED in calls
            and not behind
            and not code.get("through")
            and all(name == UNRESOLVED or name in self.asking for name in calls)
        ):
            # Re-entry was ruled out above.
            # Publish before evaluating callback arguments, including copies.
            # The known targets handle their own Host access when they run.
            return Need(arrays, PUBLISH, kept)
        rest = [item for item in kept if not self._is_theirs(item, calls)]
        if (
            launches
            and arrays
            and (
                code.get("through")
                or any(
                    item["access"] != "read" or item["resource"] in behind
                    for item in rest
                )
            )
        ):
            return Need(arrays, LEAVE, kept)

        if opaque:
            # What the code reaches is not all known, or cannot be named here:
            # every value comes back first.
            return Need(arrays, PUBLISH, kept)

        if not arrays:
            # The fields it reaches through the lists of a table are asked for
            # where the statements stand.
            return Need([], ARRAYS, []) if code.get("through") else None

        if not rest and code["calls"] and not code.get("through"):
            return None

        # A loop statement that reads an array while entries run in its loop
        # cannot be given it.
        if code["kind"] == "Nonlabel_Do_Stmt":
            return Need(arrays, LEAVE, kept)

        if launches:
            # The host can read its own arrays before the calls.
            # Arrays handed whole to Entries remain theirs.
            return _need_arrays(rest)

        # No entry runs in the calls.
        # The routines they come to may ask for arrays where their statements
        # stand: the code takes the arrays before it and holds none across it
        # (see ``write_host_access_block``).
        return _need_arrays(kept)

    def list_findings(
        self, statements: Iterable[Mapping[str, Any]]
    ) -> list[tuple[AuditFinding, dict[str, Any]]]:
        """
        List the host statements that need something, each with its record for
        the access generated around it.
        """
        found: list[tuple[AuditFinding, dict[str, Any]]] = []
        for statement in statements:
            # A conditional call can publish just before launching,
            # exactly as the standalone CALL of a block IF does.
            # Only the audit summary combines both paths.
            condition = statement.get("condition_uses")
            action = statement.get("action_uses")
            branch = {}
            if condition and action:
                before = self.find_need(condition)
                inside = self.find_need(action)
                need = _combine_needs(before, inside)
                branch["before_condition"] = _apply_need(condition, before)
                branch["inside_branch"] = _apply_need(action, inside)
            else:
                need = self.find_need(statement)
            if need is None:
                continue
            finding: AuditFinding = {
                "id": statement["id"],
                "routine": statement["routine"],
                "source": statement["source"],
                "first_line": statement["first_line"],
                "last_line": statement["last_line"],
                "arrays": need.arrays,
                "calls": statement["calls"],
                "text": statement["text"],
                "access": need.access,
            }
            code = {
                **statement,
                **branch,
                "arrays": need.records,
                "gathering": statement["routine"] in self.gatherers,
            }

            # Even a condition with no array names can read kept values
            # through a call.
            # Judge it before moving access into the branch.
            if condition and not action:
                code["action_only"] = self.find_need(condition) is None

            if need.access == ARRAYS and only_releases(code, self.bound):
                finding["access"] = RELEASE

            # Keep the fallback for an unseen caller.
            # Only skip it if ordinary dispatch needs no Host access.
            if callback := statement.get("callback"):
                # A guard on the action cannot cover the condition.
                dispatch = action or statement
                calls = [
                    name for name in dispatch["calls"] if name != UNRESOLVED
                ]
                known = {
                    **dispatch,
                    "calls": calls,
                    "reentrant": False,
                    "opaque": False,
                }
                # Every call must be to a target that the test names.
                local = callback["targets"]
                if (
                    need.access == LEAVE
                    and not branch.get("before_condition", {}).get("leave")
                    and all(
                        name in self.asking and name in local for name in calls
                    )
                    and self.find_need(known) is None
                ):
                    targets = [local[name] for name in calls]
                    guarded = branch.get("inside_branch", code)
                    guarded["callback"] = callback
                    guarded["targets"] = targets
                    finding["unless"] = (
                        f"{callback['name']} is {' or '.join(targets)}"
                    )

            found.append((finding, code))
        return found


class _SourceFile(NamedTuple):
    """A project source, the file it was prepared into and its line map."""

    original: Path
    path: Path
    line_map: LineMap


class _Sources:
    """
    The text of each project source as the passes leave it, the file the
    export reads it from, and where each of its lines stands in the user's
    sources.

    A text that a pass changes is written to ``rewritten/`` under the name of
    the file it was read from; ``changed`` are the sources that a pass changed
    or that lost OpenMP directives.
    """

    def __init__(self, directory: Path, files: Iterable[_SourceFile]) -> None:
        self.directory = directory
        self.files: dict[Path, Path] = {}
        self.line_maps: dict[Path, LineMap] = {}
        for item in files:
            self.files[item.original] = item.path
            self.line_maps[item.original] = item.line_map
        self.texts = {
            original: path.read_text() for original, path in self.files.items()
        }
        self.changed: set[Path] = set()

        # The routines that are not accepted (see ``check_forms``).
        self.refused: list[RefusedRoutine] = []

        # The routines whose OpenMP directives ``configure_sources`` removed.
        self.serialized: set[str] = set()

    def check_forms(self, selection: Selection) -> None:
        """
        Refuse the forms of the sources that are not accepted.

        Lists each **Routine** with such a form in ``refused``. Raises
        ``ValueError`` for a form that concerns a whole source, and for a
        refused routine that ``selection`` names rather than matches.
        """
        problems: list[str] = []
        named = selection.collect_named()
        for original, text in self.texts.items():
            for form, place, routine in list_refused_forms(
                text, self.line_maps[original]
            ):
                where = f"{place.path}:{place.line}"
                if routine is None:
                    problems.append(f"{where}: FTC does not accept {form}")
                    continue

                self.refused.append(
                    {
                        "routine": routine,
                        "source": place.path,
                        "line": place.line,
                        "form": form,
                    }
                )
                if routine in named:
                    problems.append(
                        f"{where}: {routine} has {form}, which FTC does not"
                        " accept"
                    )
        if problems:
            raise ValueError("\n".join(problems))

    def update(self, original: Path, text: str) -> None:
        """
        Take what a pass made of a source's text; where the changes it made are
        traced (see ``line_maps.trace_changes``), its line map follows them.
        """
        if text == self.texts[original]:
            return

        path = self.directory / REWRITTEN / self.files[original].name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        self.line_maps[original] = follow_line_map(
            self.texts[original], self.line_maps[original], text
        )
        self.files[original], self.texts[original] = path, text
        self.changed.add(original)

    def add_original_place(
        self, original: Path, record: Mapping[str, Any]
    ) -> dict[str, Any]:
        """
        Give a pass's record of a source its ``source`` and, where it names a
        ``line`` of the source's text, the ``place`` of that line in the user's
        sources (see ``_make_report_records``).
        """
        placed = {**record, "source": original}
        if "line" in record:
            placed[_PLACE] = self.line_maps[original][record["line"] - 1]
        return placed

    def name_lines(self, original: Path, text: str) -> Callable[[int], str]:
        """
        Name the lines of what became of a source's text, such as ``line 12 of
        /work/flow.f90``, as they stand in the user's sources.
        """
        line_map: LineMap | None = None

        def name_line(number: int) -> str:
            nonlocal line_map
            if line_map is None:
                line_map = follow_line_map(
                    self.texts[original], self.line_maps[original], text
                )
            place = line_map[number - 1]
            return f"line {place.line} of {place.path}"

        return name_line

    def locate(self, file_line: FileLine) -> FileLine:
        """
        Find where a line of a file the export read stands in the user's
        sources; a line of any other file stands where it is.
        """
        for original, path in self.files.items():
            if file_line.path in {str(path), str(path.resolve())}:
                return self.line_maps[original][file_line.line - 1]
        return file_line

    def rewrite_across(
        self,
        rewrite: Callable[
            [Mapping[Path, str]],
            tuple[Mapping[Path, str], Iterable[tuple[Path, Mapping[str, Any]]]],
        ],
    ) -> list[dict[str, Any]]:
        """
        Apply ``rewrite(texts) -> (texts, records)`` to all sources at once, for
        a pass that may change one source for another's sake.

        Each record comes with its source; returns them, each with its
        ``source``.
        """
        with trace_changes():
            texts, records = rewrite(self.texts)
            placed = [
                self.add_original_place(original, record)
                for original, record in records
            ]
            for original, text in texts.items():
                self.update(original, text)
        return placed

    def list_others(self, original: Path) -> list[str]:
        """
        List the texts of the other sources, for what a pass looks up in the
        modules a source uses.
        """
        return [
            text for source, text in self.texts.items() if source != original
        ]

    def rewrite(
        self,
        original: Path,
        rewrite: Callable[[str], tuple[str, Iterable[Mapping[str, Any]]]],
    ) -> list[dict[str, Any]]:
        """
        Apply ``rewrite(text) -> (text, records)`` to one source, tracing the
        changes it makes.

        Returns the records, each with its ``source`` and the place of its line
        (see ``add_original_place``).
        """
        with trace_changes():
            text, records = rewrite(self.texts[original])
            placed = [
                self.add_original_place(original, record) for record in records
            ]
            self.update(original, text)
        return placed

    def rewrite_each(
        self,
        rewrite: Callable[[Path, str], tuple[str, Iterable[Mapping[str, Any]]]],
    ) -> list[dict[str, Any]]:
        """
        Apply ``rewrite(original, text) -> (text, records)`` to every source.

        Returns the records, each with its ``source`` and the place of its line
        (see ``add_original_place``).
        """
        return [
            record
            for original in list(self.files)
            for record in self.rewrite(original, partial(rewrite, original))
        ]


def _qualify(
    name: str,
    units: Collection[str],
    programs: Mapping[str, str],
    elsewhere: str,
) -> str:
    """
    Write a routine's name as a pattern over qualified names.

    ``units`` are the first parts of such names (see ``collect_unit_names``). A
    name whose first part is one of them, or a glob, is taken as it is. Any
    other names its routine wherever it stands: ``stress`` and ``stress::face``
    become ``*::stress`` and ``*::stress::face``. The name of a main program
    becomes ``$program::box``. Where only a main program holds a routine of that
    name, the names are what the program calls them, such as
    ``$program::box::report`` (``programs``: the text of each program after its
    PROGRAM statement, by its name; ``elsewhere``: all other text).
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


def _specialize_routines(
    sources: _Sources,
    assumption: Assumption,
    constants: IntegerConstants,
    summaries: ChangeSummaries,
    selected: Selected,
) -> None:
    """
    Give the routines of an assumption their specializations for its
    conditions, where ``summaries`` show that nothing they run changes what
    the conditions test. Those that ``selected`` excludes stay as written.

    Raises ``ValueError`` for a name that does not name exactly one routine.
    """
    by_source: dict[Path, list[str]] = {}
    for name in assumption.routines:
        # A pattern may name the routine, such as one for whichever module it
        # stands in, if it names one.
        named = Selected.make([name])
        found = [
            (original, scope.qualified)
            for original, text in sources.texts.items()
            if named.may_hold(text)
            for scope in named.select_from(parse_fortran(text))
        ]
        if len(found) != 1:
            raise ValueError(
                f"Assumed conditions need the name of one routine: {name} names {len(found)}"
            )

        original, qualified = found[0]
        if qualified in selected:
            by_source.setdefault(original, []).append(qualified)

    for original, names in by_source.items():
        sources.rewrite(
            original,
            lambda text, names=names: (
                specialize(
                    text, names, assumption.conditions, constants, summaries
                ),
                (),
            ),
        )


def _list_rewritten_spans(
    sources: _Sources,
    record: Mapping[str, Any],
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    List the spans of ``items`` that hold a nest which one rewrite wrote.

    Such a span names the tag of the rewrite's ``record``.
    """
    lines = sources.texts[record["source"]].splitlines()
    return [
        item
        for item in items
        if item["routine"] == record["routine"]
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
    """
    Keep a rewritten reduction's entries only where all its nests compiled;
    return the package without the rest.

    A rewritten reduction runs on the device only when all its nests compiled.
    Otherwise its original nest runs, a nest that does not compile like any
    other, and what the rewrite added is left out of the entries and the
    report. Where they compiled, the original nest runs only where they do
    not: it is host code for the audit, not a rejected nest, and
    ``host_nests`` gets it by the identity of the record. Each record of
    ``lowered`` is marked ``compiled``, or gets the ``reason`` it is not.
    """
    for record in lowered:
        if record["routine"] not in chosen:
            continue

        own = [
            item
            for item in package["entries"]
            if _find_reduction(item["entry_nests"], lowered) is record
        ]
        record["compiled"] = sum(
            len(item["entry_nests"]["source_loop_spans"]) for item in own
        ) == record.get("nests", LOWERED_NESTS)
        original = _list_original_spans(sources, record, package["rejected"])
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
            for item in _list_rewritten_spans(
                sources, record, package["rejected"]
            )
            if item not in original
        ]

        # A nest that was tried piece by piece says why at its outermost loop;
        # the pieces only add that they do not stand on their own.
        opened = [
            item
            for item in _list_rewritten_spans(
                sources, record, package.get("descended", ())
            )
            if item
            not in _list_original_spans(
                sources, record, package.get("descended", ())
            )
        ]
        record["reason"] = (
            "; ".join(sorted({item["reason"] for item in opened or mine}))
            or "its nests were not exported"
        )

        # The original nest stays with the host, for why its rewritten nests do
        # not compile.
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


def _list_original_spans(
    sources: _Sources,
    record: Mapping[str, Any],
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    List the spans of ``items`` that hold the original nest of a rewritten
    reduction.

    Such a span names the marker of the reduction's ``record``.
    """
    lines = sources.texts[record["source"]].splitlines()
    marker = write_original_marker(record["tag"])
    return [
        item
        for item in items
        if item["routine"] == record["routine"]
        and marker
        in "\n".join(lines[item["first_line"] - 1 : item["last_line"]])
    ]


def _find_reduction(
    entry: Mapping[str, Any], lowered: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    """
    Find the rewritten nest that an exported entry belongs to.

    The names of the entry's dummy arguments (its ``parameters``) carry the tag
    of the nest. Returns None for an entry of no rewritten nest.
    """
    return next(
        (
            record
            for record in lowered
            if record["routine"] == entry["routine"]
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
    """
    Take the nests of array assignments that did not compile out of the
    rejections; return the package.

    Such a nest stays in place and runs on the host, as the statement did: it
    is host code for the audit, not a rejected nest. Its record says so
    (``lowered`` is false, with the ``reason``), and ``host_nests`` gets the
    nests of each such record, by the record's identity.
    """
    for record in array_statements:
        if "tag" not in record or record["routine"] not in chosen:
            continue

        mine = _list_rewritten_spans(sources, record, package["rejected"])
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


class _GatherSwitch(NamedTuple):
    """The decision on a gather and where each alternative stands."""

    record: dict[str, Any]
    branches: SwitchBranches

    def find_idle_span(self) -> tuple[int, int]:
        """Return the lines of the branch that will not run."""
        return (
            self.branches.original
            if self.record["compiled"]
            else self.branches.rewritten
        )


class _SettledGathers(NamedTuple):
    """The active branches and the failed gathers to report on their pieces."""

    package: dict[str, Any]
    piece_failures: list[_GatherSwitch]


def _settle_gathers(
    package: dict[str, Any],
    gathered: Iterable[dict[str, Any]],
    sources: _Sources,
) -> _SettledGathers:
    """
    Keep the nest that reads gathered copies of lists where all of it
    compiled and no active entry writes a gathered field on the device, else
    the original nest beside it.

    The two stand in the branches of a switch (see
    ``compiler.resident.switches``), so only one of them runs.
    What the export found, also of the loops inside a nest, belongs to the
    branch whose lines it stands in.
    Mark each gather ``compiled`` or record its failure and give that reason
    to the rejected original nest. Return the package for the active branches
    and the gathers whose failures the summary should report on pieces.
    """
    switches: list[_GatherSwitch] = []
    for record in gathered:
        routine = record["routine"]
        branches = find_switch_branches(
            sources.texts[record["source"]], record["tag"]
        )
        switches.append(_GatherSwitch(record, branches))
        failed = [
            item
            for key in ("rejected", "descended")
            for item in package.get(key, ())
            if _stands_in(item, routine, branches.rewritten)
        ]
        record["compiled"] = not failed and any(
            _stands_in(item["entry_nests"], routine, branches.rewritten)
            for item in package["entries"]
        )
        if not record["compiled"]:
            record["reason"] = (
                "the nest that reads gathered copies does not compile: "
                + (
                    "; ".join(sorted({item["reason"] for item in failed}))
                    or "it was not exported"
                )
            )

    # Turning a switch off can expose another writer in the original nest.
    changed = bool(switches)
    while changed:
        changed = False
        written_fields: set[str] = set()
        for entry in package["entries"]:
            entry_nests = entry["entry_nests"]
            if any(
                _stands_in(
                    entry_nests,
                    switch.record["routine"],
                    switch.find_idle_span(),
                )
                for switch in switches
            ):
                continue

            written = set(entry_nests["written_resources"])
            for resource in entry_nests["resources"]:
                if resource["resource"] in written and "of" in resource:
                    written_fields.add(
                        resource.get("field_origin", resource["of"])
                    )

        for switch in switches:
            record = switch.record
            if not record["compiled"]:
                continue

            overlap = sorted(
                {
                    field.split("::")[-1]
                    for field in record["fields"]
                    for written in written_fields
                    if _is_same_field(field, written)
                }
            )
            if overlap:
                record["compiled"] = False
                record["reason"] = (
                    "an entry writes a gathered field on the device: "
                    + ", ".join(overlap)
                )
                changed = True

    piece_failures = []
    for switch in switches:
        routine = switch.record["routine"]
        idle = switch.find_idle_span()

        if not switch.record["compiled"]:
            rejected = _give_original_reason(package["rejected"], switch)
            if rejected is None:
                piece_failures.append(switch)
            else:
                package = {**package, "rejected": rejected}

        package = {
            **package,
            **{
                key: [
                    item
                    for item in package[key]
                    if not _stands_in(
                        item.get("entry_nests", item), routine, idle
                    )
                ]
                for key in (
                    "entries",
                    "rejected",
                    "descended",
                    "host_statements",
                )
                if key in package
            },
        }
    return _SettledGathers(package, piece_failures)


def _give_original_reason(
    rejected: Sequence[dict[str, Any]], switch: _GatherSwitch
) -> list[dict[str, Any]] | None:
    """
    Give the gather's reason to the original nest in the rejections.

    The branch ends with the nest (see ``write_switch_construct``), and the
    loops inside it end before it. Return None if no rejection covers it.
    """
    original = switch.branches.original
    nest = min(
        (
            item
            for item in rejected
            if _stands_in(item, switch.record["routine"], original)
            and item["last_line"] == original[1]
        ),
        key=lambda item: item["first_line"],
        default=None,
    )
    if nest is None:
        return None

    return [
        {**item, "reason": switch.record["reason"]} if item is nest else item
        for item in rejected
    ]


def _report_piece(
    item: dict[str, Any], failures: Sequence[_GatherSwitch]
) -> dict[str, Any]:
    """Append the gather failure to a List choice only in the summary."""
    if isinstance(item.get("reason"), ListChoiceReason):
        for switch in failures:
            if _stands_in(
                item, switch.record["routine"], switch.branches.original
            ):
                reason = f"{item['reason']} ({switch.record['reason']})"
                return {**item, "reason": reason}
    return item


def _is_same_field(gathered: str, written: str) -> bool:
    """
    Tell whether a gathered field, ``module::type%field``, may be the one an
    entry writes: ``module::type%field`` or ``type%field``.

    A side that names no module of the type (a type a main program or a
    routine declares, ``$program::point%n`` or ``::point%n``) matches by the
    type's name alone.
    """
    gathered_module, _, gathered_field = gathered.rpartition("::")
    written_module, _, written_field = written.rpartition("::")
    return gathered_field == written_field and (
        gathered_module == written_module
        or not gathered_module.isidentifier()
        or not written_module.isidentifier()
    )


def _stands_in(
    item: Mapping[str, Any], routine: str, span: tuple[int, int]
) -> bool:
    """
    Tell whether what the export found of the routine ``routine`` stands
    within the first and last lines of ``span``.
    """
    first, last = span
    return (
        item["routine"] == routine
        and first <= item["first_line"]
        and item["last_line"] <= last
    )


def _compile(
    selected: Selected,
    extracted: Mapping[str, Any],
    directory: Path,
    *,
    host_threads: int,
    pool: ProcessPoolExecutor | None,
    locate: Locate,
) -> dict[str, Any]:
    """
    Compile the entries of the selected routines (see
    ``compile_resident_entries``); why one does not compile names lines as
    ``locate`` places them in the user's sources.
    """
    group = {
        **extracted,
        "entries": [
            item for item in extracted["entries"] if item["routine"] in selected
        ],
    }

    def expand(entry_nests: Mapping[str, Any]) -> Mapping[str, Any]:
        """
        Export the nests of an entry that did not compile, each as an entry of
        its own.
        """
        return extracted["retry"](
            entry_nests["routine"],
            entry_nests["first_line"],
            entry_nests["last_line"],
        )

    return compile_resident_entries(
        group,
        directory / ENTRIES,
        host_threads=host_threads,
        expand=expand,
        pool=pool,
        locate=locate,
    )


def _count_nests(package: Mapping[str, Any]) -> int:
    """Count the source nests that the entries of a package cover."""
    return sum(
        len(item["entry_nests"]["source_loop_spans"])
        for item in package["entries"]
    )


def _summarize(
    package: Mapping[str, Any], piece_failures: Sequence[_GatherSwitch]
) -> SelectionSummary:
    """Summarize what the selection compiled."""
    summary: SelectionSummary
    summary = {
        "entries": len(package["entries"]),
        "nests": _count_nests(package),
        "rejected": [
            _report_piece(item, piece_failures) for item in package["rejected"]
        ],
    }
    if package.get("descended"):
        # Loops the host runs around entries: each did not compile as a nest of
        # its own.
        summary["descended"] = package["descended"]
    return summary


def _locate_native(
    native: Callable[[dict[str, Any], str], str | None] | None, locate: Locate
) -> Callable[[dict[str, Any], str], str | None] | None:
    """
    Hand the project's ``native`` the record of a rejected nest at the lines
    where ``locate`` places it in the user's sources.
    """
    if native is None:
        return None
    return lambda rejected, original: native(
        _locate_span(rejected, locate), original
    )


def _locate_summary(
    summary: SelectionSummary, locate: Locate
) -> SelectionSummary:
    """
    Write the spans of a summary's rejected and descended nests as ``locate``
    places them in the user's sources.
    """
    located = summary.copy()
    located["rejected"] = [
        _locate_span(item, locate) for item in summary["rejected"]
    ]
    if "descended" in summary:
        located["descended"] = [
            _locate_span(item, locate) for item in summary["descended"]
        ]
    return located


def _add_declined_reductions(
    summary: SelectionSummary, reductions: Sequence[Mapping[str, Any]]
) -> SelectionSummary:
    """
    Add to each ``IncomingReadReason`` why the scalar reduction pass declined
    its nest, where it did.

    The pass declined the nest where one of its ``reductions`` records has a
    ``reason``, and its routine, source and line are those of a line of the
    nest. Both stand at lines of the user's sources.
    """

    def add_declined(item: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(item["reason"], IncomingReadReason):
            return item

        declined = sorted(
            {
                record["reason"]
                for record in reductions
                if "reason" in record
                and record["routine"] == item["routine"]
                and record["source"] == item["source"]
                and item["first_line"] <= record["line"] <= item["last_line"]
            }
        )
        if not declined:
            return item

        return {
            **item,
            "reason": IncomingReadReason(
                f"{item['reason']}; the scalar reduction pass declined the "
                f"nest: {'; '.join(declined)}"
            ),
        }

    added = summary.copy()
    added["rejected"] = [add_declined(item) for item in summary["rejected"]]
    return added


def _locate_span(record: Mapping[str, Any], locate: Locate) -> dict[str, Any]:
    """
    Write the ``source``, ``first_line`` and ``last_line`` of a record, and the
    spans of the loops it is an alternative of, as ``locate`` places them in
    the user's sources.
    """
    source = record["source"]
    located = {
        **record,
        **_locate_lines(
            source, record["first_line"], record["last_line"], locate
        ),
    }
    if "alternative_of" in record:
        located["alternative_of"] = [
            _locate_lines(source, first_line, last_line, locate)
            for first_line, last_line in record["alternative_of"]
        ]
    return located


def _locate_lines(
    source: str, first_line: int, last_line: int, locate: Locate
) -> dict[str, Any]:
    """
    Place the span of ``source`` from ``first_line`` to ``last_line`` in the
    user's sources, as ``source``, ``first_line`` and ``last_line``.

    A span whose last line stands elsewhere than its first, such as in another
    file, ends where it begins.
    """
    begins = locate(FileLine(source, first_line))
    ends = locate(FileLine(source, last_line))
    return {
        "source": begins.path,
        "first_line": begins.line,
        "last_line": ends.line
        if ends.path == begins.path and ends.line >= begins.line
        else begins.line,
    }


class _Rewrite(Protocol):
    """Rewrite one source with the others available for lookups."""

    def __call__(
        self, text: str, selected: Selected, /, *, sources: Sequence[str]
    ) -> tuple[str, Iterable[Mapping[str, Any]]]: ...


type _Run = Callable[[Selected], list[dict[str, Any]]]


class _Pass(NamedTuple):
    name: str
    run: _Run
    hidden: tuple[str, ...] = ()


class _Outcome(NamedTuple):
    records: list[dict[str, Any]]
    hidden: tuple[str, ...]


class _Rewrites(NamedTuple):
    # The records of the inlined calls, each with its place (see
    # ``_Sources.add_original_place``).
    inlined: list[dict[str, Any]]
    passes: dict[str, _Outcome]
    selection: Selection

    # The routines that may be written for one thread: the selected ones, those
    # inside them that lost OpenMP directives, and the copies of both.
    serial: set[str]


def rewrite_sources(sources: _Sources, selection: Selection) -> _Rewrites:
    """
    Run the passes that write the selected routines in a form whose nests
    can be exported.

    Returns their records, and the selection with the routines the passes added
    to it: the versions of selected routines for calls that leave out optional
    arguments or hand elements.
    """
    selected = selection.selected
    constants = collect_integer_constants(sources.texts.values())

    # Calls are replaced first, so that assumed conditions also fold what the
    # calls brought in.
    summaries = summarize_changes(
        sources.texts.values(), selection.outside_code
    )
    inlined = sources.rewrite_each(
        lambda original, text: inline_calls(
            text,
            selected,
            selection.inline,
            constants,
            sources.list_others(original),
            summaries=summaries,
        )
    )

    # Specialization changes nothing that a summary counts.
    # Summaries hold for each assumption, for calls in private array loops and
    # for each CALL beside an array operation.
    if any(record.get("inlined") for record in inlined):
        summaries = summarize_changes(
            sources.texts.values(), selection.outside_code
        )
    for assumption in selection.assumptions:
        _specialize_routines(
            sources, assumption, constants, summaries, selected
        )

    passes: dict[str, _Outcome] = {}

    def run(*steps: _Pass) -> None:
        for step in steps:
            passes[step.name] = _Outcome(step.run(selected), step.hidden)

    def apply_to_each(rewrite: _Rewrite) -> _Run:
        return lambda chosen: sources.rewrite_each(
            lambda original, text: rewrite(
                text, chosen, sources=sources.list_others(original)
            )
        )

    run(
        _Pass("associations", apply_to_each(expand_associations)),
        _Pass(
            "automatic",
            lambda chosen: sources.rewrite_each(
                lambda _, text: keep_automatic_arrays(
                    text, chosen, constants, selection.threaded
                )
            ),
        ),
        _Pass(
            "private_arrays",
            lambda chosen: sources.rewrite_each(
                lambda _, text: expand_private_arrays(
                    text, chosen, summaries=summaries
                )
            ),
        ),
    )

    # A scratch array that could not be expanded may still be read as
    # what defines it, allowing the loops over strips to be joined.
    forwarded = apply_to_each(forward_scratch_arrays)(selected)

    # Report successful forwarding.
    # If both passes refuse, keep the reason the array could not be expanded.
    scratch = {
        (record["routine"], record["array"]): record for record in forwarded
    }
    kept = []
    for record in passes["private_arrays"].records:
        key = (record["routine"], record["array"])
        if "reason" not in record or key not in scratch:
            kept.append(record)
        elif "reason" in scratch[key]:
            scratch[key] = record

    passes["private_arrays"].records[:] = kept + list(scratch.values())

    # The automatic arrays that live from call to call, those of the internal
    # routines of versions among them once these are made.
    automatic_arrays = {
        (record["routine"], record["array"])
        for record in passes["automatic"].records
    }
    run(
        _Pass("strips", apply_to_each(join_strips)),
        _Pass(
            "helpers",
            lambda chosen: sources.rewrite_across(
                lambda texts: prepare_helpers_across(
                    texts, chosen, automatic_arrays
                )
            ),
        ),
    )

    # A call that leaves out optional arguments, or hands an element, now calls
    # a version of its routine.
    # The version of a selected routine is selected with it: its nests are
    # those of the routine, and become entries too.
    versions: dict[str, str] = {}
    for record in passes["helpers"].records:
        if "version" in record:
            callee = record["callee"]
            version = f"{callee.rpartition('::')[0]}::{record['version']}"
            versions[version] = callee

    # Whether a CALL runs host code is asked of the versions too.
    if versions:
        summaries = summarize_changes(
            sources.texts.values(), selection.outside_code
        )

    selection = replace(
        selection,
        routines=(
            *selection.routines,
            *sorted(
                version
                for version, callee in versions.items()
                if callee in selected
            ),
        ),
        # A version of a **Threaded routine** is one too, and a pattern may
        # match it.
        threaded={
            copy: reason
            for routine, reason in selection.threaded.items()
            for copy in _list_copies([routine], versions)
        },
    )
    selected = selection.selected
    named = (
        scope.qualified
        for text in sources.texts.values()
        for scope in selected.select_from(parse_fortran(text))
    )
    serial = set(_list_copies({*named, *sources.serialized}, versions))

    unordered = selection.reorder_sums
    run(
        _Pass(
            "gathered_lists",
            lambda chosen: sources.rewrite_across(
                lambda texts: gather_lists(texts, chosen)
            ),
            ("tag", "fields", "tables"),
        ),
        _Pass(
            "section_operations",
            apply_to_each(
                partial(lower_section_operations, summaries=summaries)
            ),
        ),
        _Pass(
            "array_statements",
            # Kept automatic arrays have the shape of their declaration.
            apply_to_each(
                partial(
                    lower_array_statements,
                    shaped=automatic_arrays,
                    summaries=summaries,
                )
            ),
            ("tag", "arrays", "text"),
        ),
        _Pass(
            "element_accumulators", apply_to_each(lower_element_accumulators)
        ),
        _Pass(
            "iteration_sums",
            apply_to_each(partial(lower_iteration_sums, unordered=unordered)),
        ),
        _Pass(
            "element_sums",
            apply_to_each(partial(lower_element_sums, unordered=unordered)),
        ),
    )

    # Include the versions and their calls.
    # Scattered sums copy existing calls and zero their scratch before use.
    # Neither pass changes module declarations.
    split_sources = SplitSources(
        list(sources.texts.values()), selection.outside_code
    )

    run(
        _Pass(
            "scattered_sums",
            apply_to_each(
                partial(
                    split_scattered_sums,
                    unordered=unordered,
                    split_sources=split_sources,
                )
            ),
        ),
        _Pass(
            "reductions",
            apply_to_each(
                partial(
                    lower_reductions,
                    unordered=unordered,
                    split_sources=split_sources,
                )
            ),
            ("tag",),
        ),
    )
    return _Rewrites(inlined, passes, selection, serial)


def _list_copies(
    routines: Iterable[str], versions: Mapping[str, str]
) -> list[str]:
    """
    List routines with their copies in ``versions``.

    ``versions`` holds the routine that each **Version** copies. For the version
    ``columns::column_fort_1`` of ``columns::column``, the internal routine
    ``columns::column::inner`` has the copy ``columns::column_fort_1::inner``.
    A version can have versions, too.
    """
    return compute_closure(
        routines,
        lambda routine: [
            version + routine.removeprefix(callee)
            for version, callee in versions.items()
            if f"{routine}::".startswith(f"{callee}::")
        ],
    )


def _make_report_records(outcome: _Outcome) -> list[dict[str, Any]]:
    """
    Make the records for the report from those of a pass.

    They are without the keys that only the preparation uses, and have their
    source as text. The ``source`` and ``line`` of a record that names a line
    are where the line stands in the user's sources.
    """
    return [_write_place(record, outcome.hidden) for record in outcome.records]


def _write_place(
    record: Mapping[str, Any], hidden: Collection[str] = ()
) -> dict[str, Any]:
    """
    Write a record with the ``place`` that ``_Sources.add_original_place`` gave
    it as its ``source`` and ``line``, without the ``hidden`` keys.
    """
    written = {
        key: str(value) if key == "source" else value
        for key, value in record.items()
        if key not in hidden and key != _PLACE
    }
    if _PLACE in record:
        place: FileLine = record[_PLACE]
        written.update(source=place.path, line=place.line)
    return written


class _StepTimer:
    """
    Times the steps of a preparation, which follow one another.

    A step lasts from the end of the one before, so no time between them is
    lost.
    """

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._start = time.monotonic()

    def end_step(self, name: str) -> None:
        """Record the time since the last step ended as that of ``name``."""
        now = time.monotonic()
        self.seconds[name] = round(now - self._start, 3)
        self._start = now


def prepare(
    project: ResidentProject,
    directory: Path,
    *,
    fortran: str,
    host_threads: int = 4,
    jobs: int = 1,
) -> PreparedProject:
    """
    Write the resident variant of the application's sources into ``directory``.

    The directory must not exist. The entries are compiled ``jobs`` at a time,
    which changes nothing of what is written but ``seconds``.

    Returns, and writes as ``prepared.json``:

    - ``seconds``: how long each step took, such as ``rewrite``;
    - ``sources``: one record per project source with the ``original`` file and
      the ``resident`` file the resident build compiles in its place (the
      original itself when nothing changed);
    - ``entries``: the directories of the compiled entries;
    - ``selection``: what the selection compiled;
    - ``refused``: the routines with a form that is not accepted, each with its
      place. They are not selected or followed, and a call of one is an
      **Opaque call**;
    - ``audit``: host statements touching bound arrays (see ``HostAudit``);
    - ``inlined``: the calls the selection asked to replace by the callee's
      statements, each ``inlined`` or with the ``reason`` it stays a call;
    - ``helpers``: the rewrites of the routines the selected ones call (see
      ``compiler.resident.helpers``);
    - ``section_operations``: the statements whose array operations of
      run-time extent became loops, or the ``reason`` they stay (see
      ``lower_section_operations``);
    - ``array_statements``: the array assignments outside nests in the selected
      routines, and the one-line WHERE and FORALL statements in nests, each
      ``lowered`` to its nest or with the ``reason`` it stays host code (see
      ``compiler.resident.array_statements``);
    - ``reductions``: the nests that only accumulate scalars, each with
      ``compiled`` or the ``reason`` it stays on the host (see
      ``compiler.resident.reductions``), with ``element_accumulators``,
      ``iteration_sums``, ``element_sums`` and ``scattered_sums``, the nests
      those passes wrote before;
    - ``private_arrays``: the arrays of run-time size that a loop's OpenMP
      directive made private, each ``expanded`` over the loops of a nest (see
      ``compiler.resident.private_arrays``), ``forwarded`` to where it is read
      (see ``compiler.resident.cache_forms``) or with the ``reason`` it stays as
      it is;
    - ``gathered_lists``: the nests that read the lists of the elements of a
      table where they choose the element, each with the ``lists`` it reads
      gathered copies of and whether that nest ``compiled``, and with the
      ``reason`` it reads them as they are where it does not (see
      ``compiler.resident.list_gathers``);
    - ``strips``: the nests whose loops over strips were joined with the loops
      over a strip's points (see ``compiler.resident.cache_forms``);
    - ``automatic``: the automatic arrays that now live from call to call (see
      ``storage.keep_automatic_arrays``);
    - ``temporaries``: the arrays a selected routine allocates and deallocates
      in each call, whose storage the domain lends instead (see
      ``storage.lend_storage``);
    - ``copies``: the calls that would hand a routine that sees to its arrays a
      copy, each with the ``temporaries`` it manages for values, or why the stay
      on the device ends before it (``leave``) and the test of contiguity by
      which it lasts (see ``compiler.resident.copies``).
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    timer = _StepTimer()

    project = _qualify_selection(project)
    if project.selection.reach:
        project = _select_reached(
            project, directory, fortran=fortran, jobs=jobs
        )
        timer.end_step("reach")
    project, sources, own, opaque = _configure_beside_threads(
        project, directory, fortran=fortran, jobs=jobs
    )
    timer.end_step("configure")

    # Host code that runs while a stay is open is looked at, wherever the source
    # or the edit opens it.
    stays = find_stay_holders(own.values())

    inlined, passes, selection, serial = rewrite_sources(
        sources, project.selection
    )
    selected = selection.selected
    lowered = [
        record for record in passes["reductions"].records if "tag" in record
    ]
    gathered = [
        record for record in passes["gathered_lists"].records if "tag" in record
    ]
    timer.end_step("rewrite")

    extracted = export_resident_entries(
        list(sources.files.values()),
        selected.patterns,
        directory / EXTRACTED,
        stays=stays,
        outside_code=selection.outside_code,
        threaded=selection.threaded,
    )
    followed: list[str] = extracted["followed"]
    timer.end_step("export")

    # The nests of the array assignments that stay on the host, by the identity
    # of the assignment's record.
    host_nests: dict[int, list[dict[str, Any]]] = {}
    with make_compiling_pool(jobs) or nullcontext() as pool:
        package = _compile(
            selected,
            extracted,
            directory,
            host_threads=host_threads,
            pool=pool,
            locate=sources.locate,
        )
        package = _settle_reductions(
            package, lowered, selected, sources, host_nests
        )
        package = _settle_array_statements(
            package,
            passes["array_statements"].records,
            selected,
            sources,
            host_nests,
        )
        package, piece_failures = _settle_gathers(package, gathered, sources)
        if _count_nests(package) < selection.minimum_nests:
            raise ValueError(
                f"Entries cover {_count_nests(package)} loop nests; at least {selection.minimum_nests} are required"
            )
        timer.end_step("compile")

        # What the selected routines call is host code that is looked at where
        # it stands.
        host = _find_host_access(
            extracted,
            [package],
            passes["array_statements"].records,
            lowered,
            host_nests,
            gathered=gathered,
        )
        timer.end_step("host_access")

        spliced = splice_resident_entries(
            host.packages,
            directory / SPLICED,
            native=_locate_native(project.native, sources.locate),
            host=host.accessed,
            kept=host.kept,
        )
        texts, touched = _build_final_texts(
            project,
            sources,
            spliced,
            host.temporaries,
            [*lowered, *gathered],
            gathered=gathered,
        )
        timer.end_step("splice")

        if project.edit is not None:
            # What the edit renames may be written for one thread.
            # Threads that call it make an **Opaque call**.
            final = _list_routine_names(texts)
            edited = final - _list_routine_names(sources.texts)
            serial |= edited
            opaque |= not edited.isdisjoint(selection.threaded)

            # No statement shows that one of them lost directives.
            if not sources.serialized <= final:
                sources.serialized |= edited

        # What stands in for the copies that calls would hand routines that see
        # to their arrays, written as the sources are written out: whether an
        # array is a target shows there.
        copies = CopyWriter(sources.files, host.copies, host.findings)

        def finish(original: Path, text: str) -> str:
            text = copies(original, text)
            if opaque:
                text = write_thread_checks(
                    text, own[original], serial, sources.serialized
                )
            return text

        records, directives = _write_sources(
            project,
            directory / SOURCES,
            texts,
            touched,
            finish,
            sources.name_lines,
        )
        timer.end_step("write")

    reports = {
        name: _make_report_records(passes[name])
        for name in _PassReport.__annotations__
    }
    summary = _add_declined_reductions(
        _locate_summary(
            _summarize(host.packages[0], piece_failures), sources.locate
        ),
        reports["reductions"],
    )
    result: PreparedProject
    result = {
        "version": 2,
        "kind": "resident_application",
        "defines": list(project.defines),
        "seconds": timer.seconds,
        "sources": records,
        "entries": [
            item["directory"]
            for package in host.packages
            for item in package["entries"]
        ],
        "selection": summary,
        "refused": sources.refused,
        "directives": directives,
        "audit": [
            cast(AuditFinding, _locate_span(item, sources.locate))
            for item in copies.audit
        ],
        "inlined": [
            cast(InlineRecord, _write_place(record)) for record in inlined
        ],
        **cast(_PassReport, reports),
        "followed": followed,
        "temporaries": [
            {"routine": item["routine"], "name": item["name"]}
            for item in host.temporaries
        ],
        "copies": copies.records,
    }
    write_record(directory / PACKAGES, host.packages)
    write_record(directory / PREPARED, result)
    return result


def _qualify_selection(project: ResidentProject) -> ResidentProject:
    """
    Write the names of a project's selection as the patterns over qualified
    names they stand for.

    Returns the project with that selection.
    """
    units: set[str] = set()
    programs: dict[str, str] = {}
    elsewhere: list[str] = []
    for source in project.sources:
        text = source.read_text(errors="replace")
        units |= collect_unit_names(text)
        program = re.search(r"(?im)^[ \t]*program[ \t]+([a-z_]\w*)", text)
        if program is not None:
            programs[program.group(1).lower()] = text[program.end() :]
        elsewhere.append(text if program is None else text[: program.start()])
    outside = "\n".join(elsewhere)

    def qualify_all(names: Iterable[str]) -> tuple[str, ...]:
        return tuple(_qualify(name, units, programs, outside) for name in names)

    selection = project.selection
    return replace(
        project,
        selection=replace(
            selection,
            routines=qualify_all(selection.routines),
            inline=qualify_all(selection.inline),
            assumptions=tuple(
                replace(item, routines=qualify_all(item.routines))
                for item in selection.assumptions
            ),
            reach=qualify_all(selection.reach),
            reorder_sums=qualify_all(selection.reorder_sums),
        ),
    )


def _select_reached(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> ResidentProject:
    """
    Select the routines that a project's selection reaches from, and all that
    the selection reaches.

    Returns the project with them selected. What it reaches is found in the
    sources configured with those routines selected, as their passes see them.
    """
    selection = project.selection
    roots = replace(
        project,
        selection=replace(
            selection,
            routines=(*selection.routines, *selection.reach),
            reach=(),
        ),
    )
    sources = _configure(roots, directory / REACH, fortran=fortran, jobs=jobs)
    reached = list_reached_routines(
        list(sources.files.values()),
        roots.selection.selected.patterns,
        outside_code=roots.selection.outside_code,
    )
    return replace(
        roots,
        selection=replace(
            roots.selection, routines=(*roots.selection.routines, *reached)
        ),
    )


def _list_routine_names(texts: Mapping[Path, str]) -> set[str]:
    """List the qualified names of the routines of some sources."""
    return {
        scope.qualified
        for text in texts.values()
        for scope in list_routines(parse_fortran(text))
    }


class _ConfiguredProject(NamedTuple):
    """A project whose **Threaded routines** are known, and its sources."""

    # With the **Threaded routines** in its selection.
    project: ResidentProject

    sources: _Sources

    # The user's text of each source, with the project's edit: no pass has
    # changed it, though selected routines lack their directives.
    own: Mapping[Path, str]

    # Whether threads make an **Opaque call**, which may run any routine.
    opaque: bool


def _configure_beside_threads(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> _ConfiguredProject:
    """
    Configure a project's sources, with the **Threaded routines** as they are
    written.

    Configuring removes the directives of the selected routines, so only the
    constructs that it leaves count. A selected routine that one of them may
    reach gets its directives back, and its constructs count then: this goes
    on until none gets any back.
    """
    chosen = project.selection.selected
    while True:
        sources = _configure(project, directory, fortran=fortran, jobs=jobs)

        # An edit whose place is not in the sources fails here, not once every
        # entry has been compiled.
        # The edit itself is made to the texts as they come out of the
        # preparation.
        own = dict(sources.texts)
        if project.edit is not None:
            own.update(_apply_edit(project.edit, own))
        threads = list_threaded_routines(
            own.values(), outside_code=project.selection.outside_code
        )
        before = project.selection.threaded
        refused = {item["routine"] for item in sources.refused}
        threaded = {
            name: _explain_threads(holders, chosen, refused)
            for name, holders in threads.holders.items()
        }
        project = replace(
            project, selection=replace(project.selection, threaded=threaded)
        )

        # An internal routine may stand in the lines of a selected host.
        if not any(
            name in chosen or name.rpartition("::")[0] in chosen
            for name in threaded.keys() - before.keys()
        ):
            return _ConfiguredProject(project, sources, own, threads.opaque)

        for name in (CONFIGURED, REWRITTEN):
            rmtree(directory / name, ignore_errors=True)


def _explain_threads(
    holders: Sequence[str], chosen: Selected, refused: set[str]
) -> str:
    """
    Explain why a **Threaded routine** stays on the host that constructs in
    ``holders`` may reach.

    A ``chosen`` holder has a construct only because threads run it, too: then
    those that reach it are among the others. One of the ``refused`` routines
    cannot be selected, though a pattern may match it.
    """
    others = [
        name for name in holders if name not in chosen or name in refused
    ] or holders
    names = " and ".join(others)
    reason = f"threads of an OpenMP construct in {names} may run this routine"
    if not refused.isdisjoint(others):
        return reason
    return (
        f"{reason}; selecting {names} too avoids this rejection, unless an edit"
        " writes the construct"
    )


def _configure(
    project: ResidentProject, directory: Path, *, fortran: str, jobs: int
) -> _Sources:
    """
    Preprocess the project's sources and apply the rewrites that the project
    names.
    """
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
            _SourceFile(
                original, Path(item["prepared"]["path"]), item["line_map"]
            )
            for item, original in zip(
                configured["sources"], originals, strict=True
            )
        ),
    )

    # A source that lost directives is written, even if nothing else changes it:
    # the user's file still has the constructs of the selected routines.
    for original, item in zip(originals, configured["sources"], strict=True):
        for directive in item["serialized_directives"]:
            sources.serialized.add(str(directive["routine"]))
            sources.changed.add(original)

    for original in originals:
        text = sources.texts[original]
        for rewrite in rewrites.get(original, ()):
            text = replace_openmp_sentinels(rewrite(text))
        sources.update(original, text)

    _refuse_modules_held_twice(sources.texts)
    sources.check_forms(project.selection)
    return sources


def _refuse_modules_held_twice(texts: Mapping[Path, str]) -> None:
    """
    Refuse sources that hold one module twice: the passes assume one source
    per module (see ``resolver.Resolver``).

    Raises ``ValueError`` naming the module and the sources.
    """
    holding = map_held_modules(texts)
    for module, held in holding.items():
        if len(held) > 1:
            raise ValueError(
                f"module {module} is held by {', '.join(map(str, held))}: "
                "the sources may hold each module once"
            )


class _FinalTexts(NamedTuple):
    """What ``_build_final_texts`` returns."""

    # The text of each source with the entry calls in place, by original path.
    texts: dict[Path, str]

    # The sources that lost OpenMP directives, or that a pass, the entry calls,
    # the lent storage or the edit changed.
    touched: set[Path]


def _build_final_texts(
    project: ResidentProject,
    sources: _Sources,
    spliced: Mapping[str, Any],
    temporaries: Iterable[Mapping[str, Any]],
    switched: Iterable[Mapping[str, Any]],
    *,
    gathered: Iterable[Mapping[str, Any]] = (),
) -> _FinalTexts:
    """
    Build the text of each source with the entry calls in place.

    The texts take the spliced sources, lend the storage of the temporaries,
    turn off the switch of each rewrite that did not compile (see
    ``compiler.resident.switches``), and get the project's edit.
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
            item["routine"], []
        ).append(item["name"])

    for original in sources.files:
        names = by_source.get(
            str(sources.files[original].resolve())
        ) or by_source.get(str(sources.files[original]))
        if names:
            texts[original] = lend_storage(texts[original], names)
            touched.add(original)

    for record in switched:
        if not record.get("compiled"):
            # Its original nest runs instead, as host code.
            if texts[record["source"]].count(write_switch(record["tag"])) != 1:
                raise ValueError(
                    "Lost the switch of the rewritten nest in "
                    + record["routine"]
                )

            texts[record["source"]] = texts[record["source"]].replace(
                write_switch(record["tag"]),
                write_switch(record["tag"], compiled=False),
            )

    gathers_by_source: dict[Path, list[Mapping[str, Any]]] = {}
    for record in gathered:
        if record.get("compiled"):
            gathers_by_source.setdefault(record["source"], []).append(record)

    for source_path, records in gathers_by_source.items():
        updated = guard_list_gathers(texts[source_path], records)
        if updated != texts[source_path]:
            texts[source_path] = updated
            touched.add(source_path)

    if project.edit is not None:
        changed = _apply_edit(project.edit, texts)
        touched.update(
            key for key, text in changed.items() if text != texts[key]
        )
        texts.update(changed)
    return _FinalTexts(texts, touched)


def _apply_edit(edit: _Edit, texts: Mapping[Path, str]) -> Mapping[Path, str]:
    """Apply edits only to the project's original sources."""
    changed = edit(dict(texts))
    for path in changed:
        if path not in texts:
            raise ValueError(f"Edit target is not a project source: {path}")
    return changed


class _HostAccess(NamedTuple):
    """What ``_find_host_access`` finds."""

    # The temporary arrays whose storage the domain lends.
    temporaries: list[dict[str, Any]]

    findings: list[AuditFinding]

    # The host code that gets access generated around it.
    accessed: list[dict[str, Any]]

    # The packages, with what each nest that stays on the host needs.
    packages: list[dict[str, Any]]

    # Calls requiring a temporary or an epoch exit.
    copies: list[dict[str, Any]]

    # The arrays that entries may keep on the device (see ``HostAudit``).
    kept: set[str]


def _need_arrays(items: list[dict[str, Any]]) -> Need:
    """Publish numeric values hidden behind unlimited polymorphic arrays."""
    # Object access covers fields alone, and passing a CLASS(*) pointer
    # to the runtime can give it the address of a temporary.
    publish = any(item["type"] == "class(*)" for item in items)
    return Need(_list_host_names(items), PUBLISH if publish else ARRAYS, items)


def _list_host_names(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """
    List the names of arrays as host code names them.

    A module array that it reaches through a call goes by the name its module
    gives it.
    """
    return [
        item["use"][1] + item["name"][len(item["name"].split("%", 1)[0]) :]
        if item.get("use")
        else item["name"]
        for item in items
    ]


def _judge_host_code(code: dict[str, Any], judge: HostAudit) -> dict[str, Any]:
    """
    Judge statements that stay on the host.

    Return the statements with the arrays they need and whether the values
    leave the device for them.
    """
    if "arrays" not in code:
        return code

    return _apply_need(code, judge.find_need(code))


def _combine_needs(before: Need | None, inside: Need | None) -> Need | None:
    """Summarize access to the condition and the guarded statement."""
    if before is None:
        return inside
    if inside is None:
        return before
    access = {before.access, inside.access}
    return Need(
        sorted(set(before.arrays + inside.arrays)),
        LEAVE if LEAVE in access else PUBLISH if PUBLISH in access else ARRAYS,
        before.records + inside.records,
    )


def _apply_need(code: Mapping[str, Any], need: Need | None) -> dict[str, Any]:
    """Record the Host access that the splice will generate."""
    return {
        **code,
        "arrays": need.records if need else [],
        "leave": bool(need and need.access == LEAVE),
        "publish": bool(need and need.access == PUBLISH),
    }


def _list_copied_calls(
    calls: Iterable[dict[str, Any]], judge: HostAudit
) -> list[dict[str, Any]]:
    """
    List the calls that manage copies of their own or end the stay.

    For an untracked component, a section or a value, the stay ends only where
    Entries can run: they alone keep a copy of it.
    """
    result = []
    for call in calls:
        # An Opaque call can reach any Entry.
        reached = call.get("untracked_reaches", ())
        if judge.launching and (
            OPAQUE in reached or any(judge.reaches(name) for name in reached)
        ):
            reason = "cannot track " + ", ".join(call["untracked"])
            result.append({**call, "leave": reason, "arguments": []})
        elif call["arguments"] and (
            "leave" not in call
            or any(item["whole"] for item in call["arguments"])
            or any(judge.reaches(name) for name in call["callees"])
        ):
            result.append(call)
    return result


def _list_lent_storage(
    extracted: Mapping[str, Any],
    packages: Sequence[dict[str, Any]],
    accessed: Sequence[dict[str, Any]],
    copies: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep temporaries that Entries use within a single epoch."""
    generated: dict[str, set[int]] = {}

    def record_exit(item: Mapping[str, Any]) -> None:
        generated.setdefault(item["routine"], set()).add(item["first_line"])

    for statement in accessed:
        if statement.get("leave"):
            record_exit(statement)
    for call in copies:
        if "leave" in call:
            generated.setdefault(call["routine"], set()).update(call["lines"])
    for package in packages:
        for item in package["entries"]:
            nests = item["entry_nests"]
            if nests["fallback"].get("leave"):
                record_exit(nests)
        for nest in package["rejected"]:
            if nest.get("leave"):
                record_exit(nest)

    resources = {
        resource["resource"]
        for package in packages
        for item in package["entries"]
        for resource in item["entry_nests"]["resources"]
        if resource["rank"]
    }
    return [
        item
        for item in extracted["list_temporaries"](generated)
        if item["resource"] in resources
    ]


def _find_host_access(
    extracted: Mapping[str, Any],
    packages: Sequence[dict[str, Any]],
    array_statements: Iterable[dict[str, Any]],
    reductions: Iterable[dict[str, Any]],
    host_nests: Mapping[int, list[dict[str, Any]]],
    *,
    gathered: Iterable[Mapping[str, Any]] = (),
) -> _HostAccess:
    """
    Find the access that the host code of the watched routines needs.

    It judges what gets access generated around it, and which kind.
    ``host_nests`` are the nests of the array assignments that stay on the host
    (see ``_settle_array_statements``) and the original nests of the rewritten
    reductions whose nests compiled (see ``_settle_reductions``).
    """
    # Host statements in the body of a loop count where the host runs the loop,
    # not where it is an entry.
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
    judge = HostAudit(extracted, packages, gathered=gathered)
    audited = judge.list_findings(reached)

    # A nest that stays on the host is host code like any statement, and is
    # judged the same way.
    # So are the statements of an entry, for where the entry does not run them:
    # they get what they need then.
    judged = [
        {
            **package,
            "entries": [
                {
                    **item,
                    "entry_nests": {
                        **item["entry_nests"],
                        "fallback": _judge_host_code(
                            dict(item["entry_nests"].get("host_code", {})),
                            judge,
                        ),
                    },
                }
                for item in package["entries"]
            ],
            "rejected": [
                _judge_host_code(nest, judge) for nest in package["rejected"]
            ],
        }
        for package in packages
    ]

    findings = [finding for finding, _statement in audited]

    # Each of them gets the **Host access** it needs generated around it.
    accessed = [
        {
            **statement,
            "leave": finding["access"] == LEAVE,
            "publish": finding["access"] == PUBLISH,
        }
        for finding, statement in audited
    ]

    for record in array_statements:
        # The nests of an array assignment that stay on the host are host code
        # like the statement: a dummy argument among its arrays may be
        # associated with one an entry elsewhere binds under another name.
        nests = (
            [
                _judge_host_code(nest, judge)
                for nest in host_nests.get(id(record), ())
            ]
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

            # The same finding, with the same id, that the statement gives where
            # it is not rewritten, at the lines of the nests that stand for it.
            findings.append(
                {
                    "id": make_host_statement_id(
                        record["routine"], record["text"]
                    ),
                    "routine": record["routine"],
                    "source": needing[0]["source"],
                    "first_line": min(nest["first_line"] for nest in needing),
                    "last_line": max(nest["last_line"] for nest in needing),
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
        # The original nest of a reduction runs where its rewritten nests do
        # not, as host code: no finding of the audit, since it does not run
        # while they do.
        nests = [
            _judge_host_code(nest, judge)
            for nest in host_nests.get(id(record), ())
        ]
        accessed += [
            nest
            for nest in nests
            if nest["arrays"] or nest["leave"] or nest["publish"]
        ]

    # Remove Host access for ALLOCATE and DEALLOCATE only after all
    # generated exits are known and the domain can lend storage.
    copies = _list_copied_calls(extracted["copies"], judge)
    temporaries = _list_lent_storage(extracted, judged, accessed, copies)
    lent = {
        (item["source"], *span)
        for item in temporaries
        for key in ("allocate", "deallocate")
        for span in item[key]
    }

    def needs_access(item: Mapping[str, Any]) -> bool:
        return (
            item["source"],
            item["first_line"],
            item["last_line"],
        ) not in lent

    findings = [item for item in findings if needs_access(item)]
    accessed = [item for item in accessed if needs_access(item)]
    return _HostAccess(
        temporaries, findings, accessed, judged, copies, judge.bound
    )


def _write_sources(
    project: ResidentProject,
    output: Path,
    texts: Mapping[Path, str],
    touched: Collection[Path],
    finish: Callable[[Path, str], str],
    name_lines: Callable[[Path, str], Callable[[int], str]],
) -> tuple[list[ResidentSource], int]:
    """
    Write each changed source into ``output``.

    Before that it expands the directives, adds TARGET where bindings need it,
    and has ``finish`` write the calls that copies would be handed to anew
    (``finish`` gets a source's original path and its text). An error in a
    directive names its line as ``name_lines(original, text)`` names the lines
    of a source's text.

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
    directives = 0
    names: set[str] = set()
    expanded = {
        original: expand_directives(
            text,
            origin=original.stem.lower(),
            name_line=name_lines(original, text),
        )
        for original, text in texts.items()
    }

    sources = {}
    for path, (text, _) in expanded.items():
        # Include calls and pointer assignments that only OpenMP compiles.
        # Removing the sentinel for analysis keeps original line locations.
        active = uncomment_openmp_lines(text)
        locate = name_lines(path, text)
        ordinary = (
            None
            if active == text
            else TargetSource(text, parse_fortran(text), locate)
        )
        sources[path] = TargetSource(
            active, parse_fortran(active), locate, ordinary
        )
    required = find_required_targets(
        list(sources.values()),
        project.selection.outside_code,
    )
    for original, (text, found) in expanded.items():
        own = (
            bindable_sources is None
            or original in bindable_sources
            or original.name in bindable_sources
        )
        source = sources[original]
        bound = write_targets(
            text,
            source.tree,
            own=own,
            required=required,
            ordinary=source.ordinary.tree if source.ordinary else None,
        )
        bound = finish(original, bound)
        directives += len(found)
        changed = original in touched or bool(found) or bound != text
        resident = original
        if changed:
            name = original.name
            if name in names:
                name = make_distinct_name(original)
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

    return records, directives
