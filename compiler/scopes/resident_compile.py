"""
Compile exported entries for the device, and settle which of them are used.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import islpy as isl

from compiler.driver.options import (
    NO_CHECKED_TUPLES,
    CheckedTuples,
    IndependentLoop,
)
from compiler.ir import CompilationError, FileLine
from compiler.scopes.resident_records import (
    CompiledEntry,
    EntryNests,
    HostCode,
    HostStatement,
    Rejection,
    make_rejection,
    mark_as_alternative,
)
from compiler.source_analysis.line_maps import Locate, locate_mentions
from compiler.source_analysis.syntax_queries import ID_LENGTH

if TYPE_CHECKING:
    from concurrent.futures import Future, ProcessPoolExecutor

    from compiler.scopes.regions import EntryNestsExtraction

# The threads of the host that an entry is compiled for unless the caller says
# how many.
HOST_THREADS = 4

# The level at which the entries are optimized.
_OPT_LEVEL = 1

# The header that the sources of an entry share.
_COMMON_HEADER = "runtime.hpp"

# The report that the directory of an entry is given besides its sources.
REPORT_FILE = "compiler-report.json"

# The record that the directory of the compiled entries is given.
DEVICE_ENTRIES_FILE = "device-entries.json"


def compile_resident_entry(
    source: str,
    entry: str,
    directory: Path,
    *,
    host_threads: int = HOST_THREADS,
    checked_tuples: CheckedTuples = NO_CHECKED_TUPLES,
    independent: tuple[IndependentLoop, ...] = (),
) -> dict[str, Any]:
    """
    Compile one entry for forced device placement and write its sources.

    The directory receives the entry's sources, the common header they
    include and ``compiler-report.json``; the scoped runtime they include as
    well is the one the application builds once (``compiler.runtime``).
    Returns the report; its ``scoped`` member is what a caller needs to bind
    arguments and call the entry. ``checked_tuples`` names the arrays whose
    **Checked tuples** the caller's **Index check** covers, as
    ``CompilerOptions`` says. ``independent`` are the loops whose OpenMP
    directive promised their iterations independent.

    Raises ``CompilationError`` where the entry does not compile.
    """
    from compiler.driver.kernel_entry import emit_entry
    from compiler.driver.options import CompilerOptions
    from compiler.offload.config import OffloadConfig

    try:
        config = OffloadConfig(host_threads)
    except ValueError as error:
        raise CompilationError(str(error)) from error

    options = CompilerOptions(
        opt_level=_OPT_LEVEL,
        checked_tuples=checked_tuples,
        independent_loops=independent,
    )

    emitted = emit_entry(
        Path(source).resolve(),
        entry,
        directory,
        options=options,
        offload_config=config,
        common_header=_COMMON_HEADER,
        runtime=False,
    )
    (emitted.directory / REPORT_FILE).write_text(
        json.dumps(emitted.report, indent=2) + "\n"
    )
    return emitted.report


class _Job(NamedTuple):
    """What compiling one entry takes."""

    source: str
    entry: str
    directory: Path
    host_threads: int

    # The entry's dummy arguments whose **Checked tuples** the caller's
    # **Index check** covers.
    checked_tuples: CheckedTuples

    # The loops whose OpenMP directive promised their iterations independent.
    independent: tuple[IndependentLoop, ...] = ()


# What came of compiling an entry: the report and None, or None and why the
# entry does not compile.
_Outcome = tuple[dict[str, Any] | None, str | None]


def _attempt(job: _Job) -> _Outcome:
    """
    Compile one entry, and catch the error of one that does not compile.

    Returns its report and None, or None and why it does not compile.
    """
    try:
        return compile_resident_entry(
            job.source,
            job.entry,
            job.directory,
            host_threads=job.host_threads,
            checked_tuples=job.checked_tuples,
            independent=job.independent,
        ), None
    except (CompilationError, isl.Error) as error:
        return None, str(error)


def make_compiling_pool(jobs: int) -> ProcessPoolExecutor | None:
    """
    Make a pool of ``jobs`` processes that compile entries.

    It is for ``compile_resident_entries``. Returns None for one job.
    """
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if jobs <= 1:
        return None

    context = get_context("forkserver")
    context.set_forkserver_preload([__name__])
    return ProcessPoolExecutor(jobs, mp_context=context)


class _Started(NamedTuple):
    """A job that the pool was given, and its outcome to come."""

    job: _Job
    future: Future[_Outcome]


class _Attempts:
    """
    Entries compiled ahead of the loop that decides which of them are used, by
    the processes of ``pool``.

    Without a pool an entry is compiled when its result is asked for. With one,
    each entry that may be asked for is compiled as soon as it is known.

    The output is the same either way. An attempt whose result is not needed in
    the end loses its files. So does one whose directory another job has to
    write first: it is compiled again when its own turn comes.
    """

    # The attempts that the pool was given, by the directory that each writes.
    started: dict[Path, _Started]

    # The directories of the entries whose results were asked for.
    used: set[Path]

    def __init__(self, pool: ProcessPoolExecutor | None) -> None:
        self.pool = pool
        self.started, self.used = {}, set()

    def start(self, job: _Job) -> None:
        # Two attempts that would write one directory are not made at once, and
        # none is made ahead over files that are asked for already.
        if (
            self.pool is not None
            and job.directory not in self.started
            and job.directory not in self.used
        ):
            self.started[job.directory] = _Started(
                job, self.pool.submit(_attempt, job)
            )

    def wait_for_result(self, job: _Job) -> _Outcome:
        """
        Wait for the outcome of a job, compiling it here unless the pool does.

        An attempt of the pool at another job that writes the same directory
        ends first, and its result is not used from then on.
        """
        started = self.started.get(job.directory)
        if started is not None and started.job != job:
            self._drop(job.directory)
            started = None

        self.used.add(job.directory)
        return _attempt(job) if started is None else started.future.result()

    def close(self) -> None:
        """
        End the attempts whose results were not asked for, and remove their
        directories.
        """
        for directory in list(self.started):
            self._drop(directory)

    def _drop(self, directory: Path) -> None:
        """
        Forget the attempt that writes a directory. Where its result was not
        asked for, end it and remove the directory.
        """
        future = self.started.pop(directory).future

        # Whoever asked for the result has waited for the attempt to end.
        if directory in self.used:
            return

        if not future.cancel():
            future.exception()
        shutil.rmtree(directory, ignore_errors=True)


class _Pending(NamedTuple):
    """An exported entry that waits for its turn, and its job."""

    entry_nests: EntryNests
    job: _Job


class _Span(NamedTuple):
    """The lines of a routine that an entry stands for."""

    routine: str
    first_line: int
    last_line: int


class _Tried(NamedTuple):
    """
    A span that did not compile as an entry but holds others: its rejection, and
    how it touches arrays.
    """

    rejection: Rejection
    host_code: HostCode | dict[str, Any]


@dataclass
class _Compiled:
    """What became of the exported entries, each compiled where it counts."""

    entries: list[CompiledEntry] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    tried: dict[_Span, _Tried] = field(default_factory=dict)

    # What the exports of nests one by one added to the export's rejections and
    # host statements.
    expanded_rejected: list[Rejection] = field(default_factory=list)
    expanded_host_statements: list[HostStatement] = field(default_factory=list)


# An inlined-through chain in a reason, such as
# ``(inlined through region at /work/a.f90:9 -> fort_helper_0)``.
_CHAIN = re.compile(r"\(inlined through [^)]*\)")

# A routine's name in an inlined-through chain: the caller after "through" or
# the callee after "->".
_CHAIN_NAME = re.compile(r"(?:(?<=through )|(?<=-> ))(?P<name>\w+)")


class _Locator:
    """
    Writes why an entry does not compile with the lines it names as they stand
    in the user's sources.

    A line of an entry's source is the line it was written from (see
    ``EntryNestsExtraction``), and ``locate`` places that line in the user's
    sources. An inlined-through chain names routines, not the entry or its
    **Embedded helpers**.
    """

    def __init__(
        self, extractions: Mapping[str, EntryNestsExtraction], locate: Locate
    ) -> None:
        self.extractions, self.locate = extractions, locate

    def locate_reason(self, reason: str) -> str:
        """Write a reason as it stands in the user's sources."""
        names: dict[str, str] = {}
        for path, extraction in self.extractions.items():
            if path in reason:
                names.update(extraction.routine_names)

        def name_routines(chain: re.Match[str]) -> str:
            return _CHAIN_NAME.sub(
                lambda found: names.get(found["name"], found["name"]),
                chain[0],
            )

        located = locate_mentions(
            _CHAIN.sub(name_routines, reason), self._locate_line
        )

        # A reason of a class of its own, such as an ``IncomingReadReason``,
        # stays of that class, and that object where it names no line.
        return reason if located == reason else type(reason)(located)

    def locate_failure[Failure: Mapping[str, Any]](
        self, failure: Failure
    ) -> Failure:
        """
        Write the reason of a rejection, and those of its **Parallel regions**,
        as they stand in the user's sources.
        """
        located: dict[str, Any] = dict(failure)
        if "reason" in failure:
            located["reason"] = self.locate_reason(failure["reason"])
        if "regions" in failure:
            located["regions"] = [
                {**region, "reason": self.locate_reason(region["reason"])}
                if "reason" in region
                else region
                for region in failure["regions"]
            ]
        return cast(Failure, located)

    def _locate_line(self, file_line: FileLine) -> FileLine:
        """
        Place a line in the user's sources: a line of an entry's source as the
        line it was written from.
        """
        extraction = self.extractions.get(file_line.path)
        if extraction is not None and 0 < file_line.line <= len(
            extraction.line_map
        ):
            file_line = extraction.line_map[file_line.line - 1]
        return self.locate(file_line)


def _counts(item: Mapping[str, Any], opened: Collection[_Span]) -> bool:
    """
    Tell whether a record counts: it is no alternative, or one of spans that
    all turned out not to be entries (``opened``).
    """
    return all(
        _Span(item["routine"], *span) in opened
        for span in item.get("alternative_of", ())
    )


def _make_job(
    entry_nests: Mapping[str, Any], directory: Path, host_threads: int
) -> _Job:
    """
    Make the job that compiles the entry of ``entry_nests``.

    The sources of the entry go to a directory of their own in ``directory``.
    """
    checked_tuples = entry_nests.get("checked_tuples", ())
    arrays = {item["resource"] for item in checked_tuples}
    reads = {
        item["resource"] for item in checked_tuples if item.get("read_only")
    }

    def name_dummies(resources: Collection[str]) -> tuple[str, ...]:
        """Name the entry's dummy arguments for the arrays of ``resources``."""
        return tuple(
            dummy["name"]
            for dummy in entry_nests["parameters"]
            if dummy["rank"] and dummy["resource"] in resources
        )

    return _Job(
        entry_nests["input_path"],
        entry_nests["entry"],
        directory / entry_nests["source_identity"][:ID_LENGTH],
        host_threads,
        checked_tuples=CheckedTuples(name_dummies(arrays), name_dummies(reads)),
        independent=tuple(
            IndependentLoop(
                item["first_line"],
                item["last_line"],
                item["loops"],
                tuple(item["private"]),
            )
            for item in entry_nests.get("independent", ())
        ),
    )


def _judge(
    report: dict[str, Any] | None, reason: str | None, locator: _Locator
) -> Rejection | None:
    """
    Judge whether an entry is kept, from what came of compiling it.

    Returns why it is not kept, as ``locator`` writes it: it does not compile,
    or would leave a **Parallel region** on the host. Returns None where it is
    kept.
    """
    if report is None:
        # An entry that does not compile comes with why.
        assert reason is not None
        return {"reason": locator.locate_reason(reason)}

    unavailable = [
        item
        for item in report["scoped"]["region_execution"]
        if not item["gpu_available"]
    ]
    if not unavailable:
        return None
    return locator.locate_failure(
        {
            "reason": "Resident GPU entry contains native-only regions",
            "regions": unavailable,
        }
    )


def _compile_pending(
    extracted: Mapping[str, Any],
    directory: Path,
    host_threads: int,
    expand: Callable[[EntryNests], Mapping[str, Any]] | None,
    attempts: _Attempts,
    locator: _Locator,
) -> _Compiled:
    """
    Compile the exported entries in their order, each unless a span it is an
    alternative of compiled.

    An entry that fails and holds others goes to ``tried`` for what was
    exported in its place, which is exported at that point (``expand``) for
    nests that share an entry; any other entry that fails is rejected.
    """

    def prepare(entries: Iterable[EntryNests]) -> list[_Pending]:
        """Make the jobs of entries, and start those that the pool can take."""
        prepared = [
            _Pending(
                entry_nests, _make_job(entry_nests, directory, host_threads)
            )
            for entry_nests in entries
        ]

        for item in prepared:
            attempts.start(item.job)
        return prepared

    compiled = _Compiled()
    pending = deque(prepare(extracted["entries"]))
    while pending:
        entry_nests, job = pending.popleft()
        if not _counts(entry_nests, compiled.tried):
            continue

        span: Rejection = {
            "routine": entry_nests["routine"],
            "source": entry_nests["source"],
            "first_line": entry_nests["first_line"],
            "last_line": entry_nests["last_line"],
        }
        mark_as_alternative(span, entry_nests.get("alternative_of", ()))
        key = _Span(
            entry_nests["routine"],
            entry_nests["first_line"],
            entry_nests["last_line"],
        )

        report, reason = attempts.wait_for_result(job)
        failure = _judge(report, reason, locator)
        if failure is None:
            # A kept entry compiled, and so has its report.
            assert report is not None
            compiled.entries.append(
                {
                    "entry_nests": entry_nests,
                    "directory": str(job.directory),
                    "entry": report["scoped"],
                }
            )
        elif entry_nests.get("descends"):
            # The host may run this loop; what its body holds was exported for
            # this case.
            compiled.tried[key] = _Tried(
                {**span, **failure}, entry_nests.get("host_code", {})
            )
        elif expand is not None and len(entry_nests["source_loop_spans"]) > 1:
            # One nest may be all that stands in the way of the others: each is
            # exported on its own.
            more = expand(entry_nests)
            compiled.tried[key] = _Tried(
                {**span, **failure}, entry_nests.get("host_code", {})
            )

            # The nests come next, in their order.
            pending.extendleft(reversed(prepare(more["entries"])))

            compiled.expanded_rejected += [
                locator.locate_failure(item) for item in more["rejected"]
            ]
            compiled.expanded_host_statements += more["host_statements"]
        else:
            compiled.rejected.append(
                make_rejection(
                    {**span, **failure}, (), entry_nests.get("host_code", {})
                )
            )
    return compiled


def _list_reasons_inside(
    key: _Span, records: Iterable[Mapping[str, Any]]
) -> list[str]:
    """List why what a span holds did not compile either, for the report."""
    return sorted(
        {
            ": ".join(
                [
                    item["reason"],
                    *(
                        region["reason"]
                        for region in item.get("regions", ())
                        if region.get("reason")
                    ),
                ]
            )
            for item in records
            if item["routine"] == key.routine
            and [key.first_line, key.last_line]
            in item.get("alternative_of", ())
        }
    )


def _settle(
    extracted: Mapping[str, Any], compiled: _Compiled
) -> dict[str, Any]:
    """
    Build the record of the compiled entries.

    It says which spans the host runs around entries, and what is rejected.
    A span is worth opening when an entry compiled somewhere inside it; one
    that is not is rejected as a whole, with why what it holds did not
    compile.
    """
    tried = compiled.tried
    fruitful = {
        _Span(item["entry_nests"]["routine"], *span)
        for item in compiled.entries
        for span in item["entry_nests"].get("alternative_of", ())
    }
    opened = {key for key in tried if key in fruitful}

    failed = [
        *extracted["rejected"],
        *compiled.expanded_rejected,
        *compiled.rejected,
    ]
    unexplained = (*failed, *(item.rejection for item in tried.values()))
    rejected = [item for item in failed if _counts(item, opened)]
    rejected += [
        {
            **item.rejection,
            **item.host_code,
            "inside": _list_reasons_inside(key, unexplained),
        }
        for key, item in tried.items()
        if key not in opened and _counts(item.rejection, opened)
    ]
    rejected.sort(
        key=lambda item: (item["source"], item["first_line"], item["last_line"])
    )

    descended = [
        {
            name: value
            for name, value in item.rejection.items()
            if name != "alternative_of"
        }
        for key, item in tried.items()
        if key in opened
    ]

    return {
        "version": 2,
        "kind": "resident_device_entries",
        "source_inputs": extracted["source_inputs"],
        "entries": compiled.entries,
        "rejected": rejected,
        "descended": descended,
        "host_statements": [
            item
            for item in (
                *extracted.get("host_statements", ()),
                *compiled.expanded_host_statements,
            )
            if item.get("alternative_of") and _counts(item, opened)
        ],
    }


def compile_resident_entries(
    extracted: Mapping[str, Any],
    directory: Path,
    *,
    host_threads: int = HOST_THREADS,
    expand: Callable[[EntryNests], Mapping[str, Any]] | None = None,
    pool: ProcessPoolExecutor | None = None,
    locate: Locate = lambda file_line: file_line,
) -> dict[str, Any]:
    """
    Compile every exported entry and keep those whose regions all run on the
    device.

    An entry that the compiler rejects, or that would leave a region on the
    host, joins the export's rejections with its source span, so the caller
    keeps that span native.

    For a span marked ``descends`` (a loop the host may run around nests, or
    nests that share an entry with one) the entries exported for what it
    holds are compiled in its place, and they are kept when at least one of
    them compiles: the span is then listed under ``descended``, and the host
    statements of a loop's body under ``host_statements``. When none compiles
    the span is rejected as a whole, which hands its arrays to the host once
    instead of once per iteration; its record says under ``inside`` why what
    it holds did not compile either.

    Nests that share an entry which does not compile are tried one by one in
    the same way: ``expand(entry_nests)`` exports them when that happens (see
    the ``retry`` of an export), and returns their entries, rejections and host
    statements.

    Why a span does not compile names lines as they stand in the user's
    sources: those of an entry's source are the lines they were written from
    (the export's ``extractions``), which ``locate`` places, once the entry
    fails.

    Writes and returns ``device-entries.json``. With a ``pool`` (see
    ``make_compiling_pool``), its processes compile entries at the same time.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)

    locator = _Locator(extracted.get("extractions", {}), locate)
    extracted = {
        **extracted,
        "rejected": [
            locator.locate_failure(item) for item in extracted["rejected"]
        ],
    }
    attempts = _Attempts(pool)
    try:
        compiled = _compile_pending(
            extracted, directory, host_threads, expand, attempts, locator
        )
    finally:
        attempts.close()

    record = _settle(extracted, compiled)
    (directory / DEVICE_ENTRIES_FILE).write_text(
        json.dumps(record, indent=2) + "\n"
    )
    return record
