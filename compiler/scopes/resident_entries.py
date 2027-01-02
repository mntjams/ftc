"""
Numerical entries for a caller-owned residency domain.

This producer deliberately has no placement or lifetime policy. It exports
source-backed numerical entry nests through the same extraction used by checked
source scopes. The owner retains scalar control flow, native effects and
allocation epochs. Every exported entry still goes through ordinary numerical
lowering and dependence analysis before it can execute on a device.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any

from compiler.frontend.syntax import is_declared_pure, kind_of, walk_ancestors
from compiler.ir import CompilationError
from compiler.scopes.resident_addresses import get_address_proof
from compiler.scopes.resident_callbacks import collect_callbacks
from compiler.scopes.resident_calls import (
    list_call_sites,
    list_called,
)
from compiler.scopes.resident_compile import (
    compile_resident_entries,
    compile_resident_entry,
    make_compiling_pool,
)
from compiler.scopes.resident_copies import find_copied_calls
from compiler.scopes.resident_export import (
    Exported,
    ExportSetting,
    export_followed,
    export_selected,
    export_split,
    export_unchanged,
    make_host_statement_id,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import (
    HostRecord,
    Stays,
    build_host_routine_records,
    find_epoch_exits,
    find_followed_routines,
    find_held_routines,
    find_reached_selection,
)
from compiler.scopes.resident_lifetimes import collect_ending_arrays
from compiler.scopes.resident_records import (
    RetriedExport,
    Temporary,
    make_rejection,
)
from compiler.scopes.resident_references import list_type_families
from compiler.scopes.resident_temporaries import _list_temporaries
from compiler.scopes.threaded_routines import (
    ThreadedRoutines,
    find_threaded_routines,
)
from compiler.source_analysis.editing import replace_openmp_sentinels
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.source_effects import SourceEffects
from compiler.source_analysis.source_scopes import INTERNAL_FUNCTION
from compiler.source_analysis.syntax_queries import DO_CONSTRUCT

__all__ = [
    "compile_resident_entries",
    "compile_resident_entry",
    "export_resident_entries",
    "find_followed_routines",
    "make_host_statement_id",
    "list_reached_routines",
    "list_threaded_routines",
    "make_compiling_pool",
]

# A main program, or a routine inside one, as a selection names it: the program
# is the first group.
_PROGRAM = re.compile(r"(\$program::[a-z][a-z0-9_]*)(?:::|$)")

# The PROGRAM statement of a source: the name of the program is the first group.
_PROGRAM_STATEMENT = re.compile(r"(?im)^[ \t]*program[ \t]+([a-z]\w*)")

# The start of the issue by which the analysis keeps a main program from being
# exported.
_PROGRAM_FRAME = "original program frame"

# The characters that make a selection a glob pattern.
_GLOB = "*?["


def _list_programs(routines: Iterable[str]) -> tuple[str, ...]:
    """
    List the main programs that ``routines`` name, or name a routine inside
    of.

    For ``$program::main::step`` it is ``$program::main``.
    """
    return tuple(
        sorted(
            {
                match.group(1)
                for name in routines
                if (match := _PROGRAM.match(name.lower()))
            }
        )
    )


def _build_analysis(
    paths: Sequence[Path],
    programs: Sequence[str],
    outside_code: Sequence[str] = (),
    *,
    shares_trees: bool = False,
) -> SourceEffects:
    """
    Build the analysis of the sources that an export looks at the routines of,
    with ``programs`` as routines.

    A main program is analysed as a routine only when it, or a routine inside
    it, is asked for by name.
    """
    analysis = SourceEffects(
        paths,
        program_roots=tuple(programs),
        shares_trees=shares_trees,
        outside_code=outside_code,
    )

    # The body of a module function holds nests like any subroutine's.
    # Those of an internal one stay on the host (see
    # ``resident_calls.is_followable``).
    for name, routine in analysis.numerical_helpers.items():
        analysis.routines.setdefault(name, routine)

    # So does the body of a main program that was asked for.
    # Its variables live as long as the run, like a module's; the analysis keeps
    # a program frame for call ownership only until it is selected here.
    for name in programs:
        routine = analysis.routines.get(name)
        if routine is not None:
            routine.issues[:] = [
                issue
                for issue in routine.issues
                if not issue.startswith(_PROGRAM_FRAME)
            ]

            # A scalar of the frame is working storage of its nests like a
            # routine's local: nothing returns to find it changed, and a later
            # read in the frame is seen by the liveness check.
            for binding in routine.scope.bindings.values():
                if not binding.rank:
                    binding.attributes = binding.attributes - {"save"}
    return analysis


def list_reached_routines(
    paths: Iterable[Path],
    routines: Sequence[str],
    *,
    outside_code: Sequence[str] = (),
) -> list[str]:
    """
    List the routines that the given ones reach by calls where their entries
    run, by qualified name.

    Those are the routines an export of them would follow (see
    ``find_followed_routines``), with the loops that call a routine which
    would launch entries once selected counted among those that hold entries
    (see ``find_reachable_routines``): the code that runs where their entries
    run, wherever it stands, with what one thread runs once they are selected
    (see ``find_reached_selection``). One thread must run what is selected: a
    routine that the threads of a construct elsewhere call is not among them.
    """
    analysis = _build_analysis(
        tuple(paths), _list_programs(routines), outside_code
    )
    facts = ExportFacts(analysis)
    return find_reached_selection(facts, _resolve_routines(analysis, routines))


def _read_program_names(paths: Iterable[Path]) -> set[str]:
    """
    Read the main programs of the sources, by qualified name.

    For ``program main`` it is ``$program::main``.
    """
    return {
        "$program::" + match.group(1).lower()
        for path in paths
        for match in _PROGRAM_STATEMENT.finditer(
            path.read_text(errors="replace")
        )
    }


def list_threaded_routines(
    texts: Iterable[str], *, outside_code: Sequence[str] = ()
) -> ThreadedRoutines:
    """
    List the **Threaded routines** of some sources (see
    ``find_threaded_routines``).

    A call that an edit of the project writes on a ``!$`` line counts, too.
    """
    texts = list(texts)
    if not any("$omp" in text.lower() for text in texts):
        return ThreadedRoutines({}, opaque=False)

    with TemporaryDirectory() as directory:
        paths: list[Path] = []
        for number, text in enumerate(texts):
            path = Path(directory, f"source{number}.f90")
            path.write_text(replace_openmp_sentinels(text))
            paths.append(path)

        # The passes read these sources next.
        analysis = _build_analysis(
            paths,
            sorted(_read_program_names(paths)),
            (*outside_code, "omp_*"),
            shares_trees=True,
        )
    return find_threaded_routines(ExportFacts(analysis))


def _keep_arrays_of_callbacks_on_host(
    exports: Sequence[Exported],
    host_routines: Mapping[str, HostRecord],
    families: Mapping[str, Sequence[str]],
    callbacks: Collection[str],
) -> None:
    """
    Reject Entries over arrays that a thread of C may still use.

    C may run one of the ``callbacks`` on a thread of its own, where it makes a
    pointer of the address of an object. Without a proof of which object that
    is (see ``resident_addresses``), no Nest can tell whether it uses an array
    that the thread may still change (see ``resident_threads``). Any component
    counts where it is not all known what a callback does. An entry that the
    export may still split (``descends``) stays.
    """
    calls = {
        name
        for export in exports
        for code in (
            *export.host_statements,
            *export.rejected,
            *(entry["host_code"] for entry in export.entries),
        )
        for name in code.get("calls", ())
    }
    running = [
        host_routines[name]
        for name in compute_closure(
            sorted(calls & host_routines.keys() & set(callbacks)),
            lambda name: (
                host_routines[name]["calls"] if name in host_routines else ()
            ),
        )
        if name in host_routines
    ]
    unknown = any(record["opaque"] for record in running)
    unnamed = {
        f"{related}%{component}"
        for record in running
        for field in record["fields"].get("inside", ())
        for typename, _, component in [field.rpartition("%")]
        for related in (typename, *families.get(typename, ()))
    }
    for export in exports:
        kept: list[Any] = []
        for entry in export.entries:
            reached = sorted(
                {
                    origin.rpartition("::")[2]
                    for resource in entry.get("resources", ())
                    if (origin := resource.get("field_origin")) is not None
                    and (unknown or origin in unnamed)
                }
            )
            if not reached or entry.get("descends"):
                kept.append(entry)
                continue

            export.rejected.append(
                make_rejection(
                    {
                        "routine": entry["routine"],
                        "source": entry["source"],
                        "first_line": entry["first_line"],
                        "last_line": entry["last_line"],
                        "reason": "a callback that C may run on a thread"
                        " reaches components that the entry would keep, of an"
                        f" object that is not known: {', '.join(reached)}",
                    },
                    entry.get("alternative_of", ()),
                    entry["host_code"],
                )
            )

        export.entries[:] = kept


def _list_callees_of(
    facts: ExportFacts, routines: Iterable[str]
) -> dict[str, list[str]]:
    """
    List what each of the given routines calls or references, by whatever call.
    """
    found: dict[str, list[str]] = {}
    for name in sorted(routines):
        routine = facts.analysis.routines.get(name)
        if routine is not None and routine.execution is not None:
            found[name] = sorted(set(list_called(facts, name)))
    return found


def _resolve_routines(
    analysis: SourceEffects, routines: Iterable[str] | None
) -> list[str]:
    """
    Resolve names or glob patterns to the accepted routines they select.

    The routines come in the order of the selection, each once, and all of them
    without ``routines``. Raises ``CompilationError`` for a name that is no
    accepted routine, and for a pattern that matches no routine at all. An
    internal function is none of them.
    """
    available = sorted(
        name
        for name, routine in analysis.routines.items()
        if name not in analysis.refused
        and routine.source_kind != INTERNAL_FUNCTION
    )
    if routines is None:
        return available

    selected: dict[str, None] = {}
    for spec in routines:
        pattern = spec.lower()
        if any(character in pattern for character in _GLOB):
            matches = [name for name in available if fnmatchcase(name, pattern)]
            if not matches and not any(
                fnmatchcase(name, pattern) for name in analysis.refused
            ):
                raise CompilationError(
                    "Resident routine pattern matched no routines: " + spec
                )
        elif pattern in analysis.refused:
            raise CompilationError(
                f"Resident routine {spec} has {analysis.refused[pattern].form},"
                " which is not accepted"
            )
        elif pattern in available:
            matches = [pattern]
        else:
            raise CompilationError("Resident routine is unavailable: " + spec)

        selected.update(dict.fromkeys(matches))
    return list(selected)


def _find_called_in_loops(
    facts: ExportFacts, callers: Collection[str]
) -> set[str]:
    """
    Find the routines that any routine of ``callers`` calls inside a DO loop,
    directly or through other calls.
    """
    direct: set[str] = set()
    for caller in callers:
        routine = facts.analysis.routines.get(caller)
        if routine is None or routine.execution is None:
            continue

        for site in list_call_sites(facts, routine):
            call, names = site.node, site.list_source_targets()
            if not names:
                continue

            for above in walk_ancestors(call):
                if above is routine.execution:
                    break

                if kind_of(above) == DO_CONSTRUCT:
                    direct.update(names)
                    break

    return set(
        compute_closure(sorted(direct), lambda name: list_called(facts, name))
    )


def export_resident_entries(
    paths: Iterable[Path],
    routines: Sequence[str] | None,
    directory: Path,
    *,
    stays: Stays | None = None,
    outside_code: Sequence[str] = (),
    threaded: Mapping[str, str] = MappingProxyType({}),
) -> dict[str, Any]:
    """
    Export resident numerical entries for explicit routines or glob patterns.

    ``asking`` lists the Routines that handle their own Host access.
    The result names followed routines under ``followed`` and those that
    reach a selected routine in turn under ``reaching``.
    Their host statements, including their nests, are listed with those
    of the selected routines.
    This includes routines and main programs whose statements may run
    during a stay.

    ``threaded`` gives the reason why each **Threaded routine** stays as it is
    written. Neither it nor what it calls asks the domain: their callers see to
    their arrays. The nests of the requested ones are all rejected for that
    reason.

    Besides ``entries`` and ``rejected``, the result lists ``host_statements``:
    the statements of the selected routines that stay host code and name arrays,
    each with its span, the arrays and whether a residency directive directly
    precedes it or sits inside it (``acknowledged``). Inside, a directive that
    names only what the compiler added does not count, and neither does the
    ``!$fort host`` of an inner loop. They run beside the entries, so each one
    that touches an array an entry binds needs the host to hold current values.

    A loop whose body holds a nest beside other statements, or one nest
    while its iterations may depend on each other (see ``resident_loops``), may
    be a nest itself, or a loop the host has to run around nests (an iteration,
    a time loop, a sweep). When it cannot be exported, its body is exported in
    its place. When it can, its entry is marked ``descends`` and its body is
    exported too: the entries, rejections and host statements of the body
    carry ``alternative_of``, the spans of the loops they replace, outermost
    first, and count only where none of those loops compiled as an entry (see
    ``compile_resident_entries``). An entry that such a loop shares with other
    nests is marked the same way, with each of its nests as the alternative.

    ``copies`` lists the calls that would hand the selected and the followed
    routines copies of arrays (see ``find_copied_calls``).

    ``list_temporaries`` takes the lines of generated epoch exits by routine
    and returns the temporary arrays eligible for Lent storage.

    ``extractions`` holds each entry written, by the path of its source, so that
    a line of the source can be traced to the lines it was written from, also
    for those that ``retry`` writes later.
    """
    paths = tuple(paths)
    stays = stays or Stays()
    programs = _list_programs(routines or ())
    if stays.entering or stays.staying:
        # A stay that outlasts its routine goes on in the callers, up to the
        # main program, which may open one.
        programs = tuple(sorted({*programs, *_read_program_names(paths)}))

    analysis = _build_analysis(paths, programs, outside_code)
    directory.mkdir(parents=True, exist_ok=False)
    facts = ExportFacts(analysis)
    requested = _resolve_routines(analysis, routines)
    facts.ending_arrays = collect_ending_arrays(facts)

    # PURE Routines cannot call the resident runtime.
    # Report their Nests but handle their effects at the caller.
    selected_routines = [
        name
        for name in requested
        if name not in threaded
        and not is_declared_pure(analysis.routines[name].scope.node)
    ]
    facts.callbacks = collect_callbacks(facts, selected_routines)

    held = find_held_routines(facts, stays, {*selected_routines, *threaded})
    followed, reaching, launching = find_followed_routines(
        facts, selected_routines, excluded=threaded, held=held
    )

    asking = {*selected_routines, *followed}
    facts.address_proof = get_address_proof(facts).leave_out(asking)

    # A callback can enter through an external function whose body has no
    # array analysis.
    # A main program cannot be a callback.
    unguarded = {
        name
        for name in facts.get_call_model().scopes
        if name not in asking and not _PROGRAM.fullmatch(name)
    }
    # So can a routine that is not accepted, whose body nothing relies on.
    facts.unguarded_reentry = bool(
        analysis.refused or unguarded - analysis.routines.keys()
    ) or any(
        site.call.callees.reason
        or not asking.isdisjoint(site.list_source_targets())
        or bool(facts.callbacks.get(id(site.node)))
        for name in sorted(unguarded)
        for site in list_call_sites(facts, analysis.routines[name])
    )

    host_routine, host_routines = build_host_routine_records(facts, asking)
    setting = ExportSetting(
        facts,
        directory,
        host_routine,
        launching,
        asking,
        entering=stays.entering,
        called_in_loops=_find_called_in_loops(facts, asking),
    )
    exports = [
        export_unchanged(facts, analysis.routines[routine], threaded[routine])
        if routine in threaded
        else export_selected(setting, routine)
        for routine in requested
    ]
    for routine in followed:
        export = export_followed(setting, routine)
        if routine in held:
            export.host_statements[:] = [
                item
                for item in export.host_statements
                if held[routine].runs_in_stay(item["first_line"])
            ]
        exports.append(export)

    def list_temporaries(
        generated: Mapping[str, set[int]],
    ) -> list[Temporary]:
        """Find what may use Lent storage once generated exits are known."""
        exits = find_epoch_exits(facts, selected_routines, generated)
        return [
            item
            for name in selected_routines
            for item in _list_temporaries(
                facts, analysis.routines[name], exits.get(name, ())
            )
        ]

    def retry(routine: str, first: int, last: int) -> RetriedExport:
        """
        Export the nests of a span that was exported as one entry, each as an
        entry of its own.
        """
        export = export_split(setting, routine, {(first, last)})
        return {
            "source_inputs": analysis.sources,
            "entries": export.entries,
            "rejected": export.rejected,
            "host_statements": export.host_statements,
        }

    # Calls that would hand the routines that see to their arrays copies, and
    # what stands in for the copies.
    copies = find_copied_calls(
        facts,
        asking,
        launching,
        host_routines,
    )

    families = list_type_families(facts)
    _keep_arrays_of_callbacks_on_host(
        exports,
        host_routines,
        families,
        set[str]().union(*facts.callbacks.values()),
    )

    return {
        "version": 3,
        "kind": "caller_owned_resident_entries",
        "source_inputs": analysis.sources,
        "entries": [item for export in exports for item in export.entries],
        "rejected": [item for export in exports for item in export.rejected],
        "host_statements": [
            item for export in exports for item in export.host_statements
        ],
        "list_temporaries": list_temporaries,
        "retry": retry,
        "extractions": setting.extractions,
        "asking": sorted(asking),
        "followed": followed,
        "reaching": reaching,
        "callees": _list_callees_of(facts, asking),
        "copies": copies,
        "families": families,
        "forwarders": {
            name: {
                **record,
                "outside": {
                    root: {
                        key: value
                        for key, value in item.items()
                        if key != "binding"
                    }
                    for root, item in record["outside"].items()
                },
            }
            for name, record in sorted(host_routines.items())
        },
    }
