"""
Preprocess application sources into the text the compiler analyses and edits.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypedDict

from fparser.common.readfortran import FortranStringReader
from fparser.two.Fortran2003 import (
    Block_Nonlabel_Do_Construct,
    Nonlabel_Do_Stmt,
    Program,
)
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend.accepted_forms import find_refusals
from compiler.frontend.openmp import (
    Directive,
    list_directives,
    read_parts,
    scan_directives,
    skip_comments,
)
from compiler.frontend.syntax import (
    get_item_span,
    parse_alone,
    parse_fortran,
    require_part,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.resident.files import Identity, make_distinct_name, read_identity
from compiler.source_analysis.editing import (
    normalize_line_ends,
    read_code,
    replace_openmp_sentinels,
    separate_statements,
    split_comment,
)
from compiler.source_analysis.line_maps import (
    LineMap,
    carry_line_map,
    follow_line_map,
    trace_changes,
)
from compiler.source_analysis.routines import (
    RoutinePatterns,
    Selected,
    list_routines,
    read_header,
    read_line_span,
)
from compiler.source_analysis.segments import (
    format_license,
    parse_license,
    read_collapse,
    write_private_marker,
)


class ConfiguredSource(TypedDict):
    """
    One preprocessed source: its original, its prepared copy, how it was made
    and what it lost.
    """

    original: Identity
    prepared: Identity
    command: list[str]

    # Where each line of the prepared copy stands in the user's sources.
    line_map: LineMap

    # The ``line``, text (``directive``) and ``routine`` of each OpenMP
    # directive line blanked.
    serialized_directives: list[dict[str, int | str]]


class Configured(TypedDict):
    """What ``configure_sources`` returns."""

    version: int
    kind: str
    defines: list[str]
    routines: list[str]
    sources: list[ConfiguredSource]


class Preprocessed(NamedTuple):
    """A source and what the preprocessor made of it."""

    source: Path

    # The identity of the source before the preprocessor read it.
    before: Identity

    # The command of the preprocessor.
    command: list[str]

    # What the preprocessor printed: the preprocessed source.
    text: str

    # Where each line of ``text``, its line ends normalized (see
    # ``normalize_line_ends``), stands in the user's sources.
    line_map: LineMap


# The directive that may promise that the iterations of its loops are
# independent of each other, and the clauses with which it still does.
_PARALLEL_DO = re.compile(r"(?i)\s*parallel\s+do\b")
_PROMISING_CLAUSES = frozenset(
    {
        "private",
        "shared",
        "default",
        "schedule",
        "collapse",
        "proc_bind",
    }
)

# What in a loop keeps its directive from promising: a line of OpenMP, a
# directive or a line that only an OpenMP build compiles, and a call of a
# routine that may hold one.
_OPENMP_LINE = re.compile(r"(?i)\s*!\$(?:omp\b|\s)")
_CALL = re.compile(r"(?i)(?<![\w%])call\s+(\w+)(\s*%)?")

# The statements that open and close a routine, as far as its lines are told
# from those of the others.
_ROUTINE = re.compile(
    r"(?i)^[ \t]*(?:(?:[a-z]\w*(?:[ \t]*\([^)]*\))?)[ \t]+)*(?:subroutine|function)[ \t]+(\w+)"
)
_ROUTINE_END = re.compile(r"(?i)^[ \t]*end[ \t]*(?:subroutine|function)\b")

# The directive that gives each thread its own copy of a variable.
_THREADPRIVATE = re.compile(r"(?i)threadprivate\b")

# How a ``FortranSyntaxError`` names the line where the parser gave up.
_SYNTAX_ERROR = re.compile(r"at line (?P<line>\d+)\n>>>\s*(?P<code>.*)")

# The preprocessor's options: those of an optimized OpenMP build, so that a
# source sees the macros it is built with.
PREPROCESSOR_OPTIONS = (
    "-cpp",
    "-E",
    "-P",
    "-O3",
    "-ffree-line-length-none",
    "-fopenmp",
)

# What the preprocessor prints, without ``-P``, where the lines that follow
# come from another file or line: ``# 12 "/work/flow.F90" 2``.
_LINE_MARKER = re.compile(
    r'# (?P<line>\d+) "(?P<name>(?:[^"\\]|\\.)*)"(?: \d+)*'
)

# Seconds the preprocessor may take for one source.
PREPROCESSOR_TIMEOUT = 120


def preprocess(
    path: Path, fortran: str, defines: Iterable[str], include: Iterable[Path]
) -> Preprocessed:
    """
    Run the preprocessor of the compiler ``fortran`` on one source.

    Included files are searched for in the source's own directory, then in the
    ``include`` directories.
    """
    source = path.resolve(strict=True)
    before = read_identity(source)
    command = [
        fortran,
        *PREPROCESSOR_OPTIONS,
        *("-D" + value for value in defines),
        "-I" + str(source.parent),
        *("-I" + str(item.resolve()) for item in include),
        str(source),
    ]

    def run_preprocessor(arguments: list[str]) -> str:
        result = subprocess.run(
            arguments,
            text=True,
            capture_output=True,
            timeout=PREPROCESSOR_TIMEOUT,
        )
        if result.returncode:
            raise RuntimeError(
                "Preprocessing failed: " + str(source) + "\n" + result.stderr
            )
        return result.stdout

    # The copy is what ``command`` prints; the same run without ``-P`` says
    # where its lines come from, counted by their line feeds.
    text = run_preprocessor(command)
    marked, line_map = read_line_markers(
        normalize_line_ends(
            run_preprocessor([item for item in command if item != "-P"])
        )
    )
    return Preprocessed(
        source,
        before,
        command,
        text,
        carry_line_map(marked, line_map, normalize_line_ends(text)),
    )


def configure_sources(
    paths: Iterable[Path],
    routines: RoutinePatterns,
    directory: Path,
    *,
    fortran: str,
    defines: Sequence[str] = (),
    include: Iterable[Path] = (),
    jobs: int = 1,
) -> Configured:
    """
    Preprocess each source and serialize the selected routines.

    Writes one preprocessed copy of every file into ``directory``; the originals
    are untouched. Included files are searched for in each source's own
    directory, then in the ``include`` directories. The preprocessor is the
    compiler ``fortran``, and it runs on ``jobs`` sources at a time. Lines that
    only OpenMP compiles, such as ``!$ n = 1``, become ordinary ones.
    Statements that share a line are put on lines of their own.

    OpenMP directives are blanked only inside the routines named in
    ``routines`` (``module::name``, ``module::host::name`` for an internal
    routine, ``$external::name`` for an external routine, ``$program::name`` for
    a main program, or globs): their nests become entries that one serial
    caller dispatches. A directive with a ``reduction`` clause leaves a
    ``!$fort reduction`` line, which keeps what the clause says about the
    accumulation order, and a PARALLEL DO that promises independent iterations
    leaves ``!$fort independent`` at the end of its DO statement (see
    ``serialize_openmp``). Every statement, branch and expression stays.
    A routine that ``routines`` excludes or that has a form that is not
    accepted keeps its directives, even inside a host that loses its own.

    Returns the record of originals, prepared copies and removed directives.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    selected = Selected.make(routines)
    include = tuple(include)
    records: list[ConfiguredSource] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as threads:
        outputs = list(
            threads.map(
                lambda path: preprocess(path, fortran, defines, include), paths
            )
        )

    # Their lines end where the parser's do.
    texts = [normalize_line_ends(output.text) for output in outputs]

    # A THREADPRIVATE variable is a copy for each thread, which no promise of a
    # loop's directive speaks of: where a source declares one, no directive
    # promises that its loop's iterations are independent.
    # A directive that cannot be read may declare one.
    promising = not any(
        directive is None or _THREADPRIVATE.match(directive.text)
        for text in texts
        for _, directive in scan_directives(text.splitlines())
    )

    # A loop that calls a routine keeps its promise where neither the routine
    # nor what it calls runs a line of OpenMP, such as a CRITICAL construct,
    # which lets iterations that are not independent take turns.
    free = find_routines_without_openmp(texts) if promising else frozenset()

    for output in outputs:
        source, before, command = output.source, output.before, output.command

        # Every build of the copies uses OpenMP, so the lines that only OpenMP
        # compiles become ordinary ones.
        #
        # One statement to a line, so that an edit of the lines of a statement
        # changes no other, and lines that end where the parser's do.
        normalized = replace_openmp_sentinels(normalize_line_ends(output.text))
        with trace_changes():
            text = separate_statements(normalized)
            line_map = follow_line_map(normalized, output.line_map, text)
        lines = text.splitlines(keepends=True)
        removed: list[dict[str, int | str]] = []
        tree = parse_configured(text, line_map)

        # A source with a directive that cannot be read stays as it is, for the
        # check that names its line (see ``refusals.list_refused_forms``).
        unread = any(
            directive is None for _, directive in scan_directives(lines)
        )
        for scope in () if unread else selected.select_from(tree):
            first, last = (
                get_item_span(read_header(scope.node))[0],
                get_item_span(scope.node.content[-1])[1],
            )
            ends = _find_loop_ends(scope.node) if promising else None
            removed += [
                {
                    "line": index + 1,
                    "directive": directive,
                    "routine": scope.qualified,
                }
                for index, directive in serialize_openmp(
                    lines, first - 1, last, ends=ends, free=free
                )
            ]

        written = text.splitlines(keepends=True)
        refused = find_refusals(tree).routines
        for scope in list_routines(tree):
            first, last = read_line_span(scope.node)
            if (
                scope.qualified in selected.excluded
                or id(scope.node) in refused
            ):
                lines[first - 1 : last] = written[first - 1 : last]

            # An internal routine comes after its host.
            for item in removed:
                if first <= int(item["line"]) <= last:
                    item["routine"] = scope.qualified
        removed = [
            item
            for item in removed
            if item["directive"] != lines[int(item["line"]) - 1].rstrip()
        ]

        target = directory / make_distinct_name(source)
        target.write_text("".join(lines))
        line_map = carry_line_map(text, line_map, "".join(lines))
        if read_identity(source) != before:
            raise ValueError(
                "Source changed while it was preprocessed: " + str(source)
            )

        records.append(
            {
                "original": before,
                "prepared": read_identity(target),
                "command": command,
                "serialized_directives": removed,
                "line_map": line_map,
            }
        )
    return {
        "version": 2,
        "kind": "configured_resident_sources",
        "defines": list(defines),
        "routines": sorted(selected.patterns),
        "sources": records,
    }


def parse_configured(text: str, line_map: LineMap) -> Program:
    """
    Parse a configured text. A line that the parser cannot read, such as
    ``do concurrent (i = 1:n) shared(n, d)``, raises an error that names its
    place in the user's source.
    """
    try:
        return parse_fortran(text)
    except FortranSyntaxError as error:
        found = _SYNTAX_ERROR.match(str(error))
        if found is None:
            raise
        raise CompilationError(
            f"invalid Fortran syntax: {found['code']}",
            SourceLocation(line_map[int(found["line"]) - 1], ()),
        ) from error


def read_line_markers(output: str) -> tuple[str, LineMap]:
    """
    Read what the preprocessor printed without ``-P``: the text without its
    line markers, and where each of its lines comes from.

    For

        # 1 "/work/flow.F90"
        module flow
        # 1 "/work/sizes.h" 1
        integer, parameter :: n = 8
        # 3 "/work/flow.F90" 2
        end module

    the text is the three lines of code, from line 1 of ``flow.F90``, line 1
    of ``sizes.h`` and line 3 of ``flow.F90``. A file is named by its resolved
    path.
    """
    lines: list[str] = []
    line_map: list[FileLine] = []
    path, line = "", 1
    for printed in output.splitlines(keepends=True):
        marker = _LINE_MARKER.fullmatch(printed.rstrip("\r\n"))
        if marker is not None:
            name = re.sub(r"\\(.)", r"\1", marker["name"])

            # The preprocessor's own names, such as ``<built-in>``, are no
            # files to resolve.
            path = name if name.startswith("<") else str(Path(name).resolve())
            line = int(marker["line"])
            continue

        lines.append(printed)
        line_map.append(FileLine(path, line))
        line += 1
    return "".join(lines), tuple(line_map)


class _ConstructClauses(NamedTuple):
    operators: dict[str, str]
    private: set[str]


def _find_construct_clauses(
    lines: Sequence[str], groups: Sequence[Directive]
) -> dict[int, _ConstructClauses]:
    """
    Find the reductions and safe private names for each loop directive.

    Returns the names, in lower case, by the line of each loop directive
    inside a construct of ``groups``.

    A name that is private to the construct belongs to each thread for the
    whole of it: it may be given a value before a loop and read in the loop.
    Only a name that stands nowhere in the construct but in the loops of its
    loop directives has no value when an iteration of one of them starts. In

        !$omp parallel private(i, t, u)
        u = 0
        !$omp do
        do i = 1, n
          t = a(i)
          b(i) = t + u
        end do
        !$omp end do
        !$omp end parallel

    these are ``i`` and ``t``, for the line of ``!$omp do``.
    """
    stack: list[list[Directive]] = []
    found: dict[int, _ConstructClauses] = {}
    for group in groups:
        words = group.words.split()
        if words[:1] == ["parallel"] and "do" not in words:
            stack.append([group])
            continue
        if not stack:
            continue
        if words[:2] != ["end", "parallel"] or "do" in words:
            stack[-1].append(group)
            continue

        opening, *inside = stack.pop()
        closing = group.lines[0]
        operators, private = parse_license(opening.text)
        loops = [
            item.lines[0] for item in inside if re.match(r"do\b", item.words)
        ]
        for index in loops:
            found[index] = _ConstructClauses(operators, set())
        if not private:
            continue

        ends = [
            item.lines[0]
            for item in inside
            if re.match(r"end do\b", item.words)
        ]
        if len(loops) != len(ends) or any(
            begin > end for begin, end in zip(loops, ends, strict=True)
        ):
            # A loop directive without its END DO directive: where its loop ends
            # is not said.
            continue

        # The code of the construct that is in none of these loops.
        outside = [
            lines[index]
            for index in range(opening.lines[-1] + 1, closing)
            if not any(
                begin <= index <= end
                for begin, end in zip(loops, ends, strict=True)
            )
        ]
        code = "\n".join(read_code(line) for line in outside).lower()
        kept = {
            name
            for name in private
            if not re.search(rf"(?<![\w%]){re.escape(name)}(?!\w)", code)
        }
        for index in loops:
            found[index] = _ConstructClauses(operators, kept)
    return found


def _find_loop_ends(node: Base) -> dict[int, int]:
    """
    Find the line of the END DO statement of each DO construct in ``node``.

    Returns the lines by the last line of the opening DO statement. Both
    are counted from 0, as the lines of the text are.
    """
    ends: dict[int, int] = {}
    for loop in walk(node, Block_Nonlabel_Do_Construct):
        ends[get_item_span(require_part(loop, "Nonlabel_Do_Stmt"))[1] - 1] = (
            get_item_span(require_part(loop, "End_Do_Stmt"))[1] - 1
        )
    return ends


def find_routines_without_openmp(texts: Iterable[str]) -> frozenset[str]:
    """
    Find the routines of a project that run no line of OpenMP.

    Returns their names in lower case; ``texts`` are the sources of the
    project.

    Those are the routines whose lines hold none (a directive, or a line that
    only an OpenMP build compiles) and whose CALL statements call only such
    routines. A name stands for every routine of the project that has it, and
    the lines of an internal routine count for its host as well; a routine that
    calls one the project does not define, or calls through a component, is not
    one of them. Function references are not looked at.
    """
    # Whether the lines of each routine hold a line of OpenMP, and what its CALL
    # statements call: None for a call through a component.
    holds: dict[str, bool] = {}
    calls: dict[str, set[str | None]] = {}

    for text in texts:
        # The routine of the line and its hosts, the innermost last.
        opened: list[str] = []
        for line in text.splitlines():
            if _ROUTINE_END.match(line):
                if opened:
                    opened.pop()
                continue

            begun = _ROUTINE.match(line)
            if begun is not None and not re.match(r"(?i)\s*end\b", line):
                opened.append(begun.group(1).lower())
                holds.setdefault(opened[-1], False)
                calls.setdefault(opened[-1], set())
                continue

            if not opened:
                continue

            openmp = _OPENMP_LINE.match(line) is not None
            called = [
                None if found.group(2) else found.group(1).lower()
                for found in _CALL.finditer(read_code(line))
            ]
            for name in opened:
                holds[name] = holds[name] or openmp
                calls[name].update(called)

    # A routine whose lines hold none still runs one where it calls a routine
    # that does: such routines go until none is left.
    free = {name for name, held in holds.items() if not held}
    while True:
        kept = {
            name
            for name in free
            if all(callee in free for callee in calls[name])
        }
        if kept == free:
            return frozenset(free)
        free = kept


def _count_independent_loops(
    directive: str,
    lines: Sequence[str],
    loop: int,
    ends: Mapping[int, int] | None,
    free: Collection[str] = (),
) -> int | None:
    """
    Count the loops whose iterations a PARALLEL DO promises to be independent.

    It is the number that the COLLAPSE of ``directive`` says, or 1: for
    ``parallel do private(t) collapse(2)`` it is 2. Returns None where the
    directive does not promise that for the loop whose DO statement is on
    line ``loop``.

    It promises it where none of its clauses lets an iteration wait for or
    depend on another (REDUCTION, LASTPRIVATE and the like are not taken) and
    nothing in the loop does: an OpenMP line inside it, such as an ATOMIC or a
    CRITICAL construct, or a call of a routine that may hold one.
    ``free`` are the routines that hold none (see
    ``find_routines_without_openmp``). ``ends`` are the END DO lines of the
    loops by their DO lines, as ``serialize_openmp`` has them.
    """
    start = _PARALLEL_DO.match(directive)
    if ends is None or loop not in ends or start is None:
        return None

    clauses = read_parts(directive[start.end() :])
    if clauses is None or any(
        part.word not in _PROMISING_CLAUSES or not part.arguments
        for part in clauses
    ):
        return None

    for line in lines[loop + 1 : ends[loop]]:
        if _OPENMP_LINE.match(line) or any(
            called.group(2) or called.group(1).lower() not in free
            for called in _CALL.finditer(read_code(line))
        ):
            return None
    return read_collapse(directive)


def _find_associated_loop(
    lines: Sequence[str], first: int, last: int
) -> int | None:
    """Find the last line of the DO statement following a loop directive."""
    start = skip_comments(lines, first, last)
    if start == last or lines[start].lstrip().startswith("!"):
        return None

    # fparser handles statement labels, construct names and continuations.
    reader = FortranStringReader("".join(lines[start:last]))
    statement = parse_alone(Nonlabel_Do_Stmt, reader)
    if statement is None:
        return None
    return start + get_item_span(statement)[1] - 1


def serialize_openmp(
    lines: list[str],
    first: int,
    last: int,
    *,
    ends: Mapping[int, int] | None = None,
    free: Collection[str] = (),
) -> list[tuple[int, str]]:
    """
    Blank the OpenMP directives in ``lines[first:last]``.

    The nests of a selected routine become entries that one serial caller
    dispatches. The lines of the directives are left empty, and what a directive
    says of its loop stays as a ``!$fort`` line or comment:

        !$omp parallel do reduction(+: total)
        do i = 1, n

        !$omp parallel do private(t) collapse(2)
        do j = 1, n

    becomes:

        !$fort reduction(+: total)
        do i = 1, n

        do j = 1, n  !$fort private(t) collapse(2) !$fort independent(2)

    Each DO inherits the reductions of its innermost parallel construct.
    Its ``!$fort reduction`` line keeps the order of accumulation free.
    A private clause leaves ``!$fort private(...)`` on the DO statement.
    The names have no value when an iteration starts. So do those a
    ``parallel`` construct around the loop directive makes private, where
    they stand in its loops only (see ``_find_construct_clauses``), and a
    ``collapse`` clause stays with them: the iterations of that many loops
    may run in any order. A PARALLEL DO that promises that the iterations of
    its loops are independent of each other leaves ``!$fort independent(n)``
    there as well (see ``_count_independent_loops``).

    ``ends`` are the lines of the END DO statements of the loops, by those of
    their DO statements, without which no directive is taken to promise it;
    ``free`` are the routines that a promising loop may call.

    Returns ``(index, text)`` of each removed line.
    """
    removed: list[tuple[int, str]] = []
    directives = list(list_directives(lines, first, last))
    constructs = _find_construct_clauses(lines, directives)
    for directive in directives:
        group, text = directive.lines, directive.text
        index = group[0]
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        for item in group:
            removed.append((item, lines[item].rstrip()))
            lines[item] = "\n"

        words = directive.words.split()
        if "do" not in words or words[0] == "end":
            continue

        loop = _find_associated_loop(lines, group[-1] + 1, last)
        if loop is None:
            continue

        operators, private = parse_license(text)
        inherited, names = constructs.get(index, _ConstructClauses({}, set()))
        private |= names
        stated = format_license(inherited | operators, private)
        if stated is not None:
            lines[index] = indent + stated + "\n"

        if private or (stated and read_collapse(text) > 1):
            code, comment = split_comment(lines[loop])
            marker = write_private_marker(private, read_collapse(text))
            lines[loop] = (
                code.rstrip()
                + "  "
                + marker
                + (" " + comment if comment else "")
                + "\n"
            )
        independent = _count_independent_loops(text, lines, loop, ends, free)
        if independent:
            lines[loop] = (
                lines[loop].rstrip("\n")
                + f" !$fort independent({independent})\n"
            )

    return removed
