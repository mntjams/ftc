"""
Find places in Fortran source text: anchors, routines and calls.

An anchor identifies one place by its exact text. Only if that text is
absent do we try its tokens, ignoring layout and ordinary comments.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

from fparser.two.Fortran2003 import Program
from fparser.two.utils import walk

from compiler.frontend import syntax
from compiler.frontend.syntax import (
    find_parent_of_kind,
    get_item_span,
    get_routine_name,
)
from compiler.source_analysis.editing import (
    CHARACTER_LITERAL,
    LITERAL_OR_COMMENT,
    NAME_NUMBER_OR_OPERATOR,
    find_closing_parenthesis,
    mask_source,
    read_indent,
)


def _sanitize_for_parse(text: str) -> str:
    """
    Blank the preprocessor's lines and replace its macros with constants.

    Every line keeps its number: a line such as ``#ifdef DISTRIBUTED`` becomes
    an empty line. ``__FILE__`` becomes ``'__FILE__'`` and ``__LINE__``
    becomes ``0``.
    """
    lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("#"):
            lines.append("\n" if line.endswith("\n") else "")
        else:
            lines.append(
                line.replace("__FILE__", "'__FILE__'").replace("__LINE__", "0")
            )
    return "".join(lines)


def parse_fortran(text: str) -> Program:
    """
    Parse Fortran text that may not have been preprocessed.

    The tree is that of ``syntax.parse_fortran``. Text that still carries
    preprocessor lines is retried with those lines blanked, so the statements
    of every ``#ifdef`` branch stay.
    """
    try:
        return syntax.parse_fortran(text)
    except Exception:
        return syntax.parse_fortran(_sanitize_for_parse(text))


# Keep each literal, name and number intact.
# A compound keyword such as END DO may appear as one word or two.
_TOKEN = re.compile(
    CHARACTER_LITERAL.pattern
    + r"|!\$omp\b"
    + r"|(?P<compound>end\s*(?:do|if|subroutine|function|module|block|select|associate|type)|else\s*if)\b"
    + "|"
    + NAME_NUMBER_OR_OPERATOR.pattern
    + r"|::|/=|==|<=|>=|=>|\*\*|//|\S",
    re.IGNORECASE,
)
_LINE_END = r"[ \t]*(?:![^\n]*)?\r?\n"
_BETWEEN_LINES = rf"{_LINE_END}(?:(?![ \t]*!\$omp\b){_LINE_END})*+[ \t]*"
_CONTINUATION = rf"&{_BETWEEN_LINES}&?"


def _write_statement_pattern(code: str) -> str:
    """Write a pattern matching a statement across blanks and continuations."""
    parts: list[str] = []
    previous_word = False
    for found in _TOKEN.finditer(code):
        value = found.group()
        word = value[0].isalnum() or value[0] == "_"
        if parts:
            repeat = "+" if word and previous_word else "*"
            parts.append(rf"(?:\s|{_CONTINUATION})" + repeat)

        token = re.escape(value)
        if found.lastgroup == "compound":
            token = re.sub(r"(?i)^(end|else)\s*", r"\1\\s*", value)
        if word:
            token = rf"(?<!\w){token}(?!\w)"

        parts.append(token)
        previous_word = word
    return "".join(parts)


_LAYOUT = re.compile(
    LITERAL_OR_COMMENT.pattern + rf"|(?P<join>{_CONTINUATION})|\n",
    LITERAL_OR_COMMENT.flags,
)


def _list_statements(anchor: str) -> Iterator[str]:
    """Split at line ends outside literals and join continued statements."""
    parts: list[str] = []
    offset = 0
    for found in _LAYOUT.finditer(anchor):
        parts.append(anchor[offset : found.start()])
        offset = found.end()
        if found.lastgroup == "join":
            parts.append(" ")
        elif found.group() == "\n":
            if line := "".join(parts).strip():
                yield line
            parts.clear()
        elif found.lastgroup != "comment":
            parts.append(found.group())

    parts.append(anchor[offset:])
    if line := "".join(parts).strip():
        yield line


def _compile_anchors(anchor: str) -> Iterator[re.Pattern[str]]:
    """Match the anchor's code, ignoring ordinary comments and layout."""
    statements = list(_list_statements(anchor))
    if not statements:
        return

    body = _BETWEEN_LINES.join(
        _write_statement_pattern(line) for line in statements
    )

    prefix = r"^[ \t]*" if "\n" in anchor or anchor[0] in " \t" else ""
    suffix = _LINE_END if anchor.endswith("\n") else ""
    yield re.compile(prefix + body + suffix, re.IGNORECASE | re.MULTILINE)

    # A routine or module may omit its name at END.
    end = re.fullmatch(
        r"(end\s*(?:subroutine|function|module))\s+([a-z_]\w*)",
        "\n".join(statements),
        re.IGNORECASE,
    )
    if end:
        unnamed = _write_statement_pattern(end[1]) + r"(?=[ \t]*(?:!|;|$))"
        yield re.compile(
            prefix + unnamed + suffix, re.IGNORECASE | re.MULTILINE
        )


def _compile_exact(anchor: str) -> re.Pattern[str]:
    """Match the original text outside longer names."""
    before = r"\b" if re.match(r"\w", anchor[0]) else ""
    after = r"\b" if re.match(r"\w", anchor[-1]) else ""
    return re.compile(before + re.escape(anchor) + after)


class AmbiguousAnchor(ValueError):
    """More than one place in a source matches an edit."""


def find_unique_span(
    text: str, anchor: str, *, message: str | None = None
) -> tuple[int, int]:
    """
    Return the original source span of a unique anchor.

    Only an exact match may distinguish statements by comment. Where none
    matches exactly, try the code alone with layout changes. Raise ValueError
    with the supplied message for a missing or ambiguous anchor.
    """
    masked = mask_source(text)

    def find_matches(pattern: re.Pattern[str]) -> list[tuple[int, int]]:
        matches: list[tuple[int, int]] = []
        offset = 0
        while found := pattern.search(text, offset):
            # A match may start at a quote or comment marker, as for CDU's
            # warm-up line, but not inside a literal or comment.
            first = found.start() + len(read_indent(found.group()))
            if first == found.end() or masked[first] == text[first]:
                matches.append(found.span())

            # Count overlaps, e.g. both occurrences of a+a in a+a+a.
            offset = found.start() + 1
        return matches

    matches = find_matches(_compile_exact(anchor)) if anchor else []
    if not matches:
        for pattern in _compile_anchors(anchor):
            matches = find_matches(pattern)
            if matches:
                break

    if len(matches) == 1:
        return matches[0]

    error = AmbiguousAnchor if matches else ValueError
    raise error(
        message or f"Expected exactly one occurrence of the anchor: {anchor!r}"
    )


def list_line_char_offsets(text: str) -> list[tuple[int, int]]:
    """
    List where each line of ``text`` starts and ends, by its line number.

    An entry is ``(line_start, line_end_no_nl)``, in characters from the start
    of the text. Lines are numbered from 1.
    """
    # Entry 0 stands for no line.
    offsets: list[tuple[int, int]] = [(0, 0)]
    pos = 0
    for line in text.splitlines(keepends=True):
        no_nl = line.rstrip("\r\n")
        offsets.append((pos, pos + len(no_nl)))
        pos += len(line)
    return offsets


def find_routine_span(
    text: str, name: str, *, kind: str = "subroutine"
) -> tuple[int, int]:
    """
    Find the Fortran subroutine or function ``name`` in ``text``.

    Returns ``(start_char, end_char)``: from the start of the line of its first
    statement to the end of its END statement. ``kind`` is ``"subroutine"`` or
    ``"function"``. Where several routines have the name, those written inside
    another routine do not count. Text that does not parse is searched for the
    first and last lines of the routine.

    Raises ValueError unless exactly one routine is found.
    """
    target = name.lower()
    sub_kind = (
        "Subroutine_Subprogram"
        if kind == "subroutine"
        else "Function_Subprogram"
    )
    stmt_kind = "Subroutine_Stmt" if kind == "subroutine" else "Function_Stmt"
    end_kind = (
        "End_Subroutine_Stmt" if kind == "subroutine" else "End_Function_Stmt"
    )

    try:
        tree = parse_fortran(text)
    except Exception:
        tree = None

    if tree is not None:
        top_matches: list[tuple[int, int]] = []
        all_matches: list[tuple[int, int]] = []
        offsets = list_line_char_offsets(text)
        for node in walk(tree):
            if type(node).__name__ != sub_kind:
                continue

            stmt = next(
                (c for c in node.content if type(c).__name__ == stmt_kind), None
            )
            end_stmt = next(
                (
                    c
                    for c in reversed(node.content)
                    if type(c).__name__ == end_kind
                ),
                None,
            )
            if stmt is None or end_stmt is None:
                continue

            if get_routine_name(stmt) != target:
                continue

            s_line = get_item_span(stmt)[0]
            e_line = get_item_span(end_stmt)[1]
            char_span = (offsets[s_line][0], offsets[e_line][1])
            all_matches.append(char_span)
            if find_parent_of_kind(node, "Internal_Subprogram_Part") is None:
                top_matches.append(char_span)

        chosen = top_matches if top_matches else all_matches
        if len(chosen) == 1:
            return chosen[0]

        if len(chosen) > 1:
            raise AmbiguousAnchor(
                f"Expected one complete original {name} routine"
            )

    # Fallback line scanner if raw syntax contains unsupported preprocessor
    # blocks.
    start_pat = re.compile(
        rf"(?im)^[ \t]*(?:(?:pure|elemental|recursive|impure|module)\s+)*{kind}\s+{re.escape(name)}\b(?:\s*\(|[ \t]*(?:!.*)?$)"
    )
    starts = list(start_pat.finditer(text))
    if len(starts) == 1:
        named_end = re.search(
            rf"(?im)^[ \t]*end\s*{kind}\s+{re.escape(name)}\b[^\n]*",
            text[starts[0].end() :],
        )
        end = named_end or re.search(
            rf"(?im)^[ \t]*end\s*{kind}[ \t]*(?:!.*)?$",
            text[starts[0].end() :],
        )
        if end is not None:
            return starts[0].start(), starts[0].end() + end.end()

    error = AmbiguousAnchor if len(starts) > 1 else ValueError
    raise error(f"Expected one complete original {name} routine")


class CallSpan(NamedTuple):
    """Where a CALL statement starts and ends, and its original text."""

    start: int
    end: int
    text: str


# Blanks and continuations between the name, subscripts and components.
_GAP = re.compile(rf"[ \t]*(?:{_CONTINUATION}[ \t]*)*")


def _skip_gap(masked: str, offset: int) -> int:
    """Skip any blanks and continuations after a name or closing parenthesis."""
    gap = _GAP.match(masked, offset)
    assert gap is not None
    return gap.end()


def find_all_calls(text: str, callee_name: str) -> list[CallSpan]:
    """
    Find CALL statements naming a routine, including those after IF.

    A call without arguments ends with the name. A call to a binding such
    as ``call cells(i)%update(x)`` is no call to ``cells``.
    """
    masked = mask_source(text)
    pattern = re.compile(
        rf"(?im)(?:^|(?<=\)))[ \t]*call\s+{re.escape(callee_name)}(?!\w)"
    )
    results: list[CallSpan] = []
    for found in pattern.finditer(masked):
        start, end = found.span()
        following = _skip_gap(masked, end)
        if masked.startswith("(", following):
            closing = find_closing_parenthesis(masked, following)
            if closing is None:
                continue

            end = closing + 1
            following = _skip_gap(masked, end)

        if not masked.startswith("%", following):
            results.append(CallSpan(start, end, text[start:end]))
    return results
