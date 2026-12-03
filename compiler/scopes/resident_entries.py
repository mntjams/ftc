"""Numerical entries for a caller-owned residency domain.

This producer deliberately has no placement or lifetime policy. It exports
source-backed numerical regions through the same extraction used by checked
source scopes. The owner retains scalar control flow, native effects and
allocation epochs. Every exported entry still goes through ordinary numerical
lowering and dependence analysis before it can execute on a device.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from compiler.frontend.source_effects import SourceEffects
from compiler.ir import CompilationError
from compiler.scopes.resident_calls import call_sites
from compiler.scopes.resident_compile import (
    compile_resident_entries,
    compile_resident_entry,
    compiling_pool,
)
from compiler.scopes.resident_copies import copied_calls
from compiler.scopes.resident_export import (
    Exported,
    ExportSetting,
    export_followed,
    export_selected,
    export_split,
    host_statement_id,
)
from compiler.scopes.resident_facts import BoundProcedures as _BoundProcedures
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import (
    Followed,
    HostRecord,
    Stays,
    followed_procedures,
    held_procedures,
    host_procedure_records,
    launching_procedures,
    reached_selection,
    stay_spans,
)
from compiler.scopes.resident_records import RetriedExport, Temporary
from compiler.scopes.resident_temporaries import _temporaries

__all__ = [
    "_BoundProcedures",
    "compile_resident_entries",
    "compile_resident_entry",
    "compiling_pool",
    "export_resident_entries",
    "followed_procedures",
    "host_statement_id",
    "reached_procedures",
]

# A main program, or a procedure inside one, as a selection names it: the program is the first group.
_PROGRAM = re.compile(r"(\$program::[a-z][a-z0-9_]*)(?:::|$)")
_PROGRAM_STATEMENT = re.compile(r"(?im)^[ \t]*program[ \t]+([a-z]\w*)")
# The start of the issue by which the analysis keeps a main program from being exported.
_PROGRAM_FRAME = "original program frame"
# The characters that make a selection a glob pattern.
_GLOB = "*?["


def _programs(procedures: Iterable[str]) -> tuple[str, ...]:
    """The main programs that ``procedures`` name, or name a procedure inside of."""
    return tuple(
        sorted(
            {
                match.group(1)
                for name in procedures
                if (match := _PROGRAM.match(name.lower()))
            }
        )
    )


def _analysis(paths: Sequence[Path], programs: Sequence[str]) -> SourceEffects:
    """The analysis of the sources that an export looks at the procedures of, with ``programs`` as procedures.

    A main program is analysed as a procedure only when it, or a procedure inside it, is asked for by name.
    """
    analysis = SourceEffects(paths, program_roots=tuple(programs))
    analysis.element_fields = True
    # The body of a module function holds loop nests like any subroutine's.
    for name, routine in analysis.numerical_helpers.items():
        if routine.source_kind == "function" and name not in analysis.routines:
            analysis.routines[name] = routine
    # So does the body of a main program that was asked for. Its variables live as long as the run, like a
    # module's; the analysis keeps a program frame for call ownership only until it is selected here.
    for name in programs:
        routine = analysis.routines.get(name)
        if routine is not None:
            routine.issues[:] = [
                issue
                for issue in routine.issues
                if not issue.startswith(_PROGRAM_FRAME)
            ]
            # A scalar of the frame is working storage of its nests like a procedure's local: nothing
            # returns to find it changed, and a later read in the frame is seen by the liveness check.
            for binding in routine.scope.bindings.values():
                if not binding.rank:
                    binding.attributes = binding.attributes - {"save"}
    return analysis


def reached_procedures(
    paths: Iterable[Path], procedures: Sequence[str]
) -> list[str]:
    """The procedures that the given ones reach by calls where their entries run, by qualified name.

    Those are the procedures an export of them would follow (see
    ``followed_procedures``), with the loops that call a procedure which
    would launch entries once selected counted among those that hold entries
    (see ``reachable_procedures``): the code that runs where their entries
    run, wherever it stands, with what one thread runs once they are
    selected (see ``reached_selection``). One thread must run what is
    selected: a procedure that the threads of a construct elsewhere call is
    not among them.
    """
    analysis = _analysis(tuple(paths), _programs(procedures))
    facts = ExportFacts(analysis)
    return reached_selection(facts, _resolve_procedures(analysis, procedures))


def _program_names(paths: Iterable[Path]) -> set[str]:
    """The main programs of the sources, by qualified name."""
    return {
        "$program::" + match.group(1).lower()
        for path in paths
        for match in _PROGRAM_STATEMENT.finditer(
            path.read_text(errors="replace")
        )
    }


def _unnamed_fields_stay(
    exports: Iterable[Exported], host_procedures: Mapping[str, HostRecord]
) -> None:
    """Leave to the host the nests whose entries would keep a field that host code reaches unnamed.

    A procedure that the selection calls and that is not selected may reach
    the fields of an array that one object holds in a way no access names:
    through a pointer it makes of an address it is handed, or through an
    object of a type that extends the one its caller knows. Wherever such a
    procedure runs, every value would come back first (see
    ``HostAudit.reached``). Kept on the host, the field needs nothing there.
    An entry that the export may still split (``descends``) stays.
    """
    unnamed = {
        field
        for record in host_procedures.values()
        for field in record["inside"]
    }
    for export in exports:
        kept: list[Any] = []
        for entry in export.entries:
            reached = sorted(
                {
                    resource["of"]
                    for resource in entry.get("resources", ())
                    if resource.get("of") in unnamed
                }
            )
            if not reached or entry.get("descends"):
                kept.append(entry)
                continue
            export.rejected.append(
                {
                    "procedure": entry["procedure"],
                    "source": entry["source"],
                    "first_line": entry["first_line"],
                    "last_line": entry["last_line"],
                    "reason": "host code that the selection calls reaches fields the entry would keep where no access "
                    "names them: " + ", ".join(reached),
                    **(
                        {"alternative_of": entry["alternative_of"]}
                        if "alternative_of" in entry
                        else {}
                    ),
                    **entry["host_code"],
                }
            )
        export.entries[:] = kept


def _callees_of(
    facts: ExportFacts, procedures: Iterable[str]
) -> dict[str, list[str]]:
    """What each of the given procedures calls or references, by whatever call."""
    found: dict[str, list[str]] = {}
    for name in sorted(procedures):
        routine = facts.analysis.routines.get(name)
        if routine is not None and routine.execution is not None:
            found[name] = sorted(
                {
                    callee
                    for site in call_sites(facts, routine)
                    for callee in site.names
                }
            )
    return found


def _resolve_procedures(
    analysis: SourceEffects, procedures: Iterable[str] | None
) -> list[str]:
    """The procedures that names or glob patterns select, in their order, each once; all without ``procedures``."""
    available = sorted(analysis.routines)
    if procedures is None:
        return available
    selected: dict[str, None] = {}
    for spec in procedures:
        pattern = spec.lower()
        if any(character in pattern for character in _GLOB):
            matches = [name for name in available if fnmatchcase(name, pattern)]
            if not matches:
                raise CompilationError(
                    "Resident procedure pattern matched no routines: " + spec
                )
        elif pattern in analysis.routines:
            matches = [pattern]
        else:
            raise CompilationError("Resident procedure is unavailable: " + spec)
        selected.update(dict.fromkeys(matches))
    return list(selected)


def export_resident_entries(
    paths: Iterable[Path],
    procedures: Sequence[str] | None,
    directory: Path,
    *,
    follow: bool = True,
    stays: Stays | None = None,
) -> dict[str, Any]:
    """Export resident numerical entries for explicit procedures or glob patterns.

    With ``follow``, the procedures that the selected ones reach by calls are
    looked at too (see ``followed_procedures``): the result names them under
    ``followed`` (and under ``reaching`` those that reach a selected
    procedure in turn) and lists their host statements with those of the
    selected procedures, their loop nests among them. So are the procedures
    whose statements may run while a stay of ``stays`` is open (see
    ``held_procedures``), main programs among them.

    Besides ``entries`` and ``rejected``, the result lists ``host_statements``:
    the statements of the selected procedures that stay host code and name
    arrays, each with its span, the arrays and whether a residency directive
    directly precedes it or sits inside it (``acknowledged``). They run beside
    the entries, so each one that touches an array an entry binds needs the
    host to hold current values.

    A loop whose body holds a loop nest beside other statements, or one nest
    while its iterations may depend on each other (see ``resident_loops``), may be a
    nest itself, or a loop the host has to run around nests (an iteration, a
    time loop, a sweep). When it cannot be exported, its body is exported in
    its place. When
    it can, its entry is marked ``descends`` and its body is exported too:
    the entries, rejections and host statements of the body carry
    ``alternative_of``, the spans of the loops they replace, outermost first,
    and count only where none of those loops compiled as an entry (see
    ``compile_resident_entries``). An entry that such a loop shares with other
    nests is marked the same way, with each of its nests as the alternative.

    ``copies`` lists the calls that would hand the selected and the followed
    procedures copies of arrays (see ``copied_calls``).
    """
    paths = tuple(paths)
    stays = stays or Stays()
    programs = _programs(procedures or ())
    if follow and (stays.entering or stays.staying):
        # A stay that outlasts its procedure goes on in the callers, up to the main program, which may open one.
        programs = tuple(sorted({*programs, *_program_names(paths)}))
    analysis = _analysis(paths, programs)
    directory.mkdir(parents=True, exist_ok=False)
    facts = ExportFacts(analysis)
    resolved_procedures = _resolve_procedures(analysis, procedures)
    followed, reaching, launching = (
        followed_procedures(facts, resolved_procedures)
        if follow
        else Followed([], [], set())
    )
    held, held_reaching = (
        held_procedures(
            facts, stays, launching, {*resolved_procedures, *followed}
        )
        if follow
        else ([], [])
    )
    followed, reaching = (
        sorted({*followed, *held}),
        sorted({*reaching, *held_reaching}),
    )
    launching = {*launching, *held_reaching}
    temporaries: list[Temporary] = []
    host_procedure, host_procedures = host_procedure_records(
        facts, {*resolved_procedures, *followed}
    )
    setting = ExportSetting(
        facts,
        directory,
        host_procedure,
        launching,
        {*resolved_procedures, *followed},
    )
    exports: list[Exported] = []
    for procedure in resolved_procedures:
        exports.append(export_selected(setting, procedure))
        temporaries += _temporaries(
            analysis, analysis.routines[procedure], procedure
        )
    exports += [
        export_followed(setting, procedure)
        for procedure in followed
        if procedure not in held
    ]
    # Of a procedure whose statements may run in a stay, only those that may run while it is open are host code
    # that needs anything.
    opening = {*stays.entering, *held_reaching}
    for procedure in held:
        export = export_followed(setting, procedure)
        spans = stay_spans(facts, procedure, opening)
        if spans is not None:
            export.host_statements[:] = [
                item
                for item in export.host_statements
                if any(
                    first <= item["first_line"] <= last for first, last in spans
                )
            ]
        exports.append(export)
    _unnamed_fields_stay(exports, host_procedures)

    def retry(procedure: str, first: int, last: int) -> RetriedExport:
        """The nests of a span that was exported as one entry, each as an entry of its own."""
        export = export_split(setting, procedure, {(first, last)})
        return {
            "source_inputs": analysis.sources,
            "entries": export.entries,
            "rejected": export.rejected,
            "host_statements": export.host_statements,
        }

    # Calls that would hand the procedures that see to their arrays copies, and what stands in for the copies.
    copies = copied_calls(
        facts,
        {*resolved_procedures, *followed},
        launching
        if follow
        else launching_procedures(facts, resolved_procedures),
        host_procedures,
    )
    return {
        "version": 2,
        "kind": "caller_owned_resident_entries",
        "source_inputs": analysis.sources,
        "entries": [item for export in exports for item in export.entries],
        "rejected": [item for export in exports for item in export.rejected],
        "host_statements": [
            item for export in exports for item in export.host_statements
        ],
        "temporaries": temporaries,
        "retry": retry,
        "followed": followed,
        "reaching": reaching,
        "callees": _callees_of(facts, {*resolved_procedures, *followed}),
        "copies": copies,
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
            for name, record in sorted(host_procedures.items())
        },
    }
