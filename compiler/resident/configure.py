"""Preprocess application sources into the text the compiler analyses and edits."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

from fparser.two.Fortran2003 import Block_Nonlabel_Do_Construct
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import item_span, parse_fortran, required_part
from compiler.resident.anchors import strip_inline_comment
from compiler.resident.editing import plain_line_ends, separate_statements
from compiler.resident.files import Identity, distinct_name, identity
from compiler.resident.procedures import Selected, heading_of
from compiler.scopes.segments import (
    collapse_of,
    license_line,
    parse_license,
    private_marker,
)


class ConfiguredSource(TypedDict):
    """One preprocessed source: its original, its prepared copy, how it was made and what it lost."""

    original: Identity
    prepared: Identity
    command: list[str]
    # The ``line``, text (``directive``) and ``procedure`` of each OpenMP directive line blanked.
    serialized_directives: list[dict[str, int | str]]


class Configured(TypedDict):
    """What ``configure_sources`` returns."""

    version: int
    kind: str
    defines: list[str]
    procedures: list[str]
    sources: list[ConfiguredSource]


# The directive that may promise that the iterations of its loops are independent of each other, and the clauses
# with which it still does.
_PARALLEL_DO = re.compile(r"(?i)\s*parallel\s+do\b")
_PROMISING_CLAUSES = frozenset(
    {
        "private",
        "shared",
        "default",
        "schedule",
        "collapse",
        "num_threads",
        "proc_bind",
    }
)
# A clause of a directive: its name and what its parentheses hold, one level of them inside.
_CLAUSE = re.compile(r"[\s,]*(\w+)\s*(?:\((?:[^()]|\([^()]*\))*\))?")
# What in a loop keeps its directive from promising: a line of OpenMP, a directive or a line that only an
# OpenMP build compiles, and a call.
_OPENMP_LINE = re.compile(r"(?i)\s*!\$(?:omp\b|\s)")
_CALL = re.compile(r"(?i)(?<![\w%])call\s+\w")
_THREADPRIVATE = re.compile(r"(?im)^\s*!\$omp\s+threadprivate\b")
# The preprocessor's options: those of an optimized OpenMP build, so that a source sees the macros it is built with.
PREPROCESSOR_OPTIONS = (
    "-cpp",
    "-E",
    "-P",
    "-O3",
    "-ffree-line-length-none",
    "-fopenmp",
)
# Seconds the preprocessor may take for one source.
PREPROCESSOR_TIMEOUT = 120


def configure_sources(
    paths: Iterable[Path],
    procedures: Iterable[str],
    directory: Path,
    *,
    fortran: str,
    defines: Sequence[str] = (),
    include: Iterable[Path] = (),
    jobs: int = 1,
) -> Configured:
    """Preprocess each source and serialize the selected procedures.

    Writes one preprocessed copy of every file into ``directory``; the originals
    are untouched. Included files are searched for in each source's own
    directory, then in the ``include`` directories. OpenMP directives are
    blanked only inside the procedures
    named in ``procedures`` (``module::name``, ``module::host::name`` for an
    internal procedure, ``$external::name`` for an external procedure,
    ``$program::name`` for a main program, or globs): their loop nests become entries that one
    serial caller dispatches. A directive with a ``reduction`` clause leaves a
    ``!$fort reduction`` line, which keeps what the clause says about the
    accumulation order, and a PARALLEL DO that promises independent
    iterations leaves ``!$fort independent`` at the end of its DO statement
    (see ``serialize_openmp``). Every statement, branch and expression stays. Returns
    the record of originals, prepared copies and removed directives. The
    preprocessor runs on ``jobs`` sources at a time. Statements that share a
    line are put on lines of their own.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    selected = Selected.of(procedures)
    included = ["-I" + str(item.resolve()) for item in include]

    def preprocessed(filename: Path) -> tuple[Path, Identity, list[str], str]:
        """A source, its identity before, the preprocessor's command and what it printed."""
        source = filename.resolve(strict=True)
        before = identity(source)
        command = [
            fortran,
            *PREPROCESSOR_OPTIONS,
            *("-D" + value for value in defines),
            "-I" + str(source.parent),
            *included,
            str(source),
        ]
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            timeout=PREPROCESSOR_TIMEOUT,
        )
        if result.returncode:
            raise RuntimeError(
                "Preprocessing failed: " + str(source) + "\n" + result.stderr
            )
        return source, before, command, result.stdout

    records: list[ConfiguredSource] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as threads:
        outputs = list(threads.map(preprocessed, paths))
    # A THREADPRIVATE variable is a copy for each thread, which no promise of a loop's directive speaks of: where
    # a source declares one, no directive promises that its loop's iterations are independent.
    promising = not any(_THREADPRIVATE.search(text) for *_, text in outputs)
    for source, before, command, preprocessed_text in outputs:
        # One statement to a line, so that an edit of the lines of a statement changes no other, and lines that
        # end where the parser's do.
        text = separate_statements(plain_line_ends(preprocessed_text))
        lines = text.splitlines(keepends=True)
        removed: list[dict[str, int | str]] = []
        if selected.may_hold(text):
            for scope in selected.within(parse_fortran(text)):
                first, last = (
                    item_span(heading_of(scope.node))[0],
                    item_span(scope.node.content[-1])[1],
                )
                ends = _loop_ends(scope.node) if promising else None
                removed += [
                    {
                        "line": index + 1,
                        "directive": directive,
                        "procedure": scope.qualified,
                    }
                    for index, directive in serialize_openmp(
                        lines, first - 1, last, ends=ends
                    )
                ]
        target = directory / distinct_name(source)
        target.write_text("".join(lines))
        if identity(source) != before:
            raise ValueError(
                "Source changed while it was preprocessed: " + str(source)
            )
        records.append(
            {
                "original": before,
                "prepared": identity(target),
                "command": command,
                "serialized_directives": removed,
            }
        )
    return {
        "version": 1,
        "kind": "configured_resident_sources",
        "defines": list(defines),
        "procedures": sorted(selected.patterns),
        "sources": records,
    }


def _construct_privates(
    lines: Sequence[str], first: int, last: int
) -> dict[int, set[str]]:
    """What a ``parallel`` construct makes private for each loop directive inside it, by the directive's line.

    A name that is private to the construct belongs to each thread for the
    whole of it: it may be given a value before a loop and read in the loop.
    Only a name that stands nowhere in the construct but in the loops of its
    loop directives has no value when an iteration of one of them starts.
    """
    directives = [
        (index, re.sub(r"(?i)^\s*!\$omp&?", "", lines[index]).strip())
        for index in range(first, last)
        if re.match(r"(?i)\s*!\$omp\b", lines[index])
    ]
    found: dict[int, set[str]] = {}
    for place, (opening, text) in enumerate(directives):
        if not re.match(r"(?i)parallel\b(?!\s*do\b)", text):
            continue
        closing = next(
            (
                index
                for index, other in directives[place + 1 :]
                if re.match(r"(?i)end\s+parallel\b", other)
            ),
            None,
        )
        # The directive with its continuation lines.
        clauses, index = text, opening
        while clauses.rstrip().endswith("&") and index + 1 < last:
            index += 1
            clauses = (
                clauses.rstrip().rstrip("&")
                + " "
                + re.sub(r"(?i)^\s*!\$omp&?", "", lines[index]).strip()
            )
        private = parse_license(clauses)[1]
        if closing is None or not private:
            continue
        inside = [
            (index, other)
            for index, other in directives
            if opening < index < closing
        ]
        loops = [
            index for index, other in inside if re.match(r"(?i)do\b", other)
        ]
        ends = [
            index
            for index, other in inside
            if re.match(r"(?i)end\s+do\b", other)
        ]
        if len(loops) != len(ends) or any(
            begin > end for begin, end in zip(loops, ends, strict=True)
        ):
            continue  # A loop directive without its END DO directive: where its loop ends is not said.
        outside = [
            lines[index]
            for index in range(opening + 1, closing)
            if not any(
                begin <= index <= end
                for begin, end in zip(loops, ends, strict=True)
            )
        ]
        code = "\n".join(
            strip_inline_comment(line.rstrip("\n"))[0] for line in outside
        ).lower()
        kept = {
            name
            for name in private
            if not re.search(rf"(?<![\w%]){re.escape(name)}(?!\w)", code)
        }
        for index in loops:
            found[index] = kept
    return found


def _loop_ends(node: Base) -> dict[int, int]:
    """The line of the END DO statement of each DO construct in ``node``, by the line of its DO statement; both
    counted from 0, as the lines of the text are."""
    ends: dict[int, int] = {}
    for loop in walk(node, Block_Nonlabel_Do_Construct):
        ends[item_span(required_part(loop, "Nonlabel_Do_Stmt"))[0] - 1] = (
            item_span(required_part(loop, "End_Do_Stmt"))[1] - 1
        )
    return ends


def _clause_names(text: str) -> set[str] | None:
    """The names of the clauses in the text of a directive after its name; None where it is no list of clauses."""
    return (
        None
        if _CLAUSE.sub("", text).strip()
        else {name.lower() for name in _CLAUSE.findall(text)}
    )


def _independent_loops(
    directive: str,
    lines: Sequence[str],
    loop: int,
    ends: Mapping[int, int] | None,
) -> int | None:
    """How many loops a PARALLEL DO promises independent iterations of, where it promises that for the loop whose
    DO statement is on line ``loop``: the number its COLLAPSE says, or 1.

    It promises it where none of its clauses lets an iteration wait for or
    depend on another (ORDERED, REDUCTION, LASTPRIVATE, IF and the like are
    not taken) and nothing in the loop does: an OpenMP line inside it, such
    as an ATOMIC or a CRITICAL construct, or a call, whose callee may hold
    one. ``ends`` are the END DO lines of the loops by their DO lines, as
    ``serialize_openmp`` has them.
    """
    start = _PARALLEL_DO.match(directive)
    if ends is None or loop not in ends or start is None:
        return None
    clauses = _clause_names(directive[start.end() :])
    if clauses is None or not clauses <= _PROMISING_CLAUSES:
        return None
    if any(
        _OPENMP_LINE.match(line)
        or _CALL.search(strip_inline_comment(line.rstrip("\n"))[0])
        for line in lines[loop + 1 : ends[loop]]
    ):
        return None
    return collapse_of(directive)


def serialize_openmp(
    lines: list[str],
    first: int,
    last: int,
    *,
    ends: Mapping[int, int] | None = None,
) -> list[tuple[int, str]]:
    """Blank the OpenMP directives in ``lines[first:last]``; return ``(index, text)`` of each removed line.

    The loop nests of a selected procedure become entries that one serial
    caller dispatches. A directive with a ``reduction`` clause leaves a
    ``!$fort reduction`` line: what the clause says about the order of an
    accumulation outlives the directive. A loop directive with a ``private``
    clause and no reduction leaves ``!$fort private(...)`` at the end of the
    DO statement: the names have no value when an iteration starts. So do
    the names that a ``parallel`` construct around the loop directive makes
    private, where they stand in its loops only (see ``_construct_privates``),
    and a ``collapse`` clause stays with them: the iterations of that many
    loops may run in any order. A PARALLEL DO that promises that the
    iterations of its loops are independent of each other leaves
    ``!$fort independent(n)`` there as well (see ``_independent_loops``);
    ``ends`` are the lines of the END DO statements of the loops, by those of
    their DO statements, without which no directive is taken to promise it.
    """
    removed: list[tuple[int, str]] = []
    constructs = _construct_privates(lines, first, last)
    index = first
    while index < last:
        if not re.match(r"\s*!\$omp\b", lines[index], re.IGNORECASE):
            index += 1
            continue
        # One directive, with its continuation lines.
        group = [index]
        while (
            lines[group[-1]].rstrip().endswith("&")
            and group[-1] + 1 < last
            and re.match(r"\s*!\$omp\b", lines[group[-1] + 1], re.IGNORECASE)
        ):
            group.append(group[-1] + 1)
        text = " ".join(
            re.sub(r"(?i)^\s*!\$omp&?", "", lines[item]).strip().rstrip("&")
            for item in group
        )
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        for item in group:
            removed.append((item, lines[item].rstrip()))
            lines[item] = "\n"
        stated = license_line(text)
        private = parse_license(text)[1] | constructs.get(index, set())
        if stated is not None:
            lines[index] = indent + stated + "\n"
        elif re.search(r"(?i)\bdo\b", text) and not re.match(
            r"(?i)\s*end\b", text
        ):
            # What a loop's directive makes private has no value when an iteration starts, and what it promises
            # holds for the loop's iterations. That is said at the end of the DO statement, where it stays with
            # the loop through every rewrite.
            loop = next(
                (
                    item
                    for item in range(group[-1] + 1, min(last, group[-1] + 8))
                    if re.match(r"(?i)\s*do\b", lines[item])
                ),
                None,
            )
            if loop is not None and not lines[loop].rstrip().endswith("&"):
                if private:
                    code, comment = strip_inline_comment(
                        lines[loop].rstrip("\n")
                    )
                    marker = private_marker(private, collapse_of(text))
                    lines[loop] = (
                        code.rstrip()
                        + "  "
                        + marker
                        + (" " + comment if comment else "")
                        + "\n"
                    )
                independent = _independent_loops(text, lines, loop, ends)
                if independent:
                    lines[loop] = (
                        lines[loop].rstrip("\n")
                        + f" !$fort independent({independent})\n"
                    )
        index = group[-1] + 1
    return removed
