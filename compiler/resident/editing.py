"""The lines of a source text: edits of them, and what the passes read and write of the text of a line.

A pass collects ``Edit`` values against the line numbers of the text it
parsed and applies them together with ``apply_edits``. The other functions
split a line into code and comment, find names and parentheses in code, and
write code back so that comments and character constants stay as they are.
Nothing here reads a tree.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

from compiler.resident.anchors import strip_inline_comment

# What a statement is indented by inside the construct or the procedure that holds it.
INDENT = "  "
# The width past which a generated statement is continued on the next line.
_WIDTH = 110
# An integer constant as an argument, a bound or the value of a named constant is written.
INTEGER_LITERAL = re.compile(r"[+-]?\d+\Z")
# A character literal, to the end of the line where it is continued on the next.
CHARACTER_LITERAL = re.compile(
    r"'(?:[^']|'')*(?:'|$)|\"(?:[^\"]|\"\")*(?:\"|$)"
)
# What code is read as when names are replaced: a dotted operator or logical constant (.and., .eq., .true.), a
# number (1, 1.5, 1.e3, .5d0, 2_8; the dot of 1.eq.n is the operator's), or a name.
_TOKENS = re.compile(
    r"\.[a-z]+\.|(?:\d+(?:\.(?![a-z]+\.)\d*)?|\.\d+)(?:[edq][+-]?\d+)?(?:_\w+)?|[a-z_]\w*",
    re.IGNORECASE,
)
# The name of the function whose argument list opens at the end of some code.
_CALLED = re.compile(r"(?i)(?<![\w%])(\w+)\s*\(\s*$")


class Prefix:
    """What the names begin with that the passes introduce into a source, each before a number.

    They stand in one place so that no two passes take the same names.
    """

    # The loop variables of the nest that an array assignment becomes, and of one that names a private array.
    ARRAY_NEST = "fort_arr"
    # The loops, and the value of a reduction, that an array operation of run-time extent in a nest becomes.
    SECTION_LOOP = "fort_aop"
    PRIVATE_NEST = "fort_prv"
    # The variable that takes a bound of a private array at the start of a call.
    PRIVATE_BOUND = "fort_prvb"
    # The locals of a procedure whose statements stand in place of a call.
    INLINED = "fort_inl"
    # All that the rewrite of a nest that only accumulates scalars declares.
    REDUCTION = "fort_red"
    # The partial sums of a nest that sums into elements, and the sums of the iterations of a loop.
    ELEMENT_SUMS = "fort_sum"
    # All that the rewrite of a nest declares which sums into elements that its values choose.
    SCATTERED_SUMS = "fort_sct"
    ITERATION_SUMS = "fort_acc"
    # The scalar that a nest accumulates in, in place of an element that its loops do not choose.
    ELEMENT_VALUE = "fort_elt"
    # The array of one element that keeps an accumulated value on the device.
    KEPT_VALUE = "fort_kept"
    # The flag that says a loop goes on, the one that says the rest of an iteration runs, the counter of a
    # loop without control, and the flag that says a RETURN was reached.
    LOOP_GOES = "fort_go_"
    ITERATION_GOES = "fort_on_"
    LOOP_TRIP = "fort_trip_"
    RETURNED = "fort_left_"
    # What stands between the name of a procedure and the number of a version of it without optional dummies.
    VERSION = "_fort_"


class Numbered:
    """The numbers of the names that a pass makes up with one prefix in one text, counted from one."""

    def __init__(self, prefix: str) -> None:
        self.prefix, self.taken = prefix, 0

    @property
    def next(self) -> int:
        """The number that the next name carries, without taking it."""
        return self.taken + 1

    def take(self, names: int = 1) -> int:
        """Take the numbers of ``names`` names in a row; the first of them."""
        first = self.taken + 1
        self.taken += names
        return first

    def fresh(self) -> str:
        """A name with the next number."""
        return f"{self.prefix}{self.take()}"


class Edit(NamedTuple):
    """Lines ``first`` to ``last`` of a text, counted from one, and the lines that take their place.

    With ``last`` one less than ``first`` nothing is replaced: the lines are
    put in before line ``first``.
    """

    first: int
    last: int
    lines: list[str]

    @classmethod
    def before(cls, line: int, lines: list[str]) -> Edit:
        """The edit that puts ``lines`` in before a line."""
        return cls(line, line - 1, lines)

    @classmethod
    def after(cls, line: int, lines: list[str]) -> Edit:
        """The edit that puts ``lines`` in after a line."""
        return cls(line + 1, line, lines)


def apply_edits(
    lines: list[str], edits: Iterable[Edit], *, ties_by_text: bool = False
) -> list[str]:
    """Apply edits made against the same line numbers to ``lines``, the last lines first; returns ``lines``.

    Edits of one span are applied in the order they were made in, so that
    of two insertions before one line the later one comes to stand first.
    With ``ties_by_text`` they are applied in the falling order of their
    lines instead. Two edits that replace a line each, or one that puts
    lines in among those another replaces, raise ``ValueError``: the one
    applied first would be lost.
    """
    ordered = (
        sorted(edits, reverse=True)
        if ties_by_text
        else sorted(
            edits, key=lambda edit: (edit.first, edit.last), reverse=True
        )
    )
    _check_apart(ordered)
    for first, last, replacement in ordered:
        lines[first - 1 : last] = replacement
    return lines


def _check_apart(edits: Sequence[Edit]) -> None:
    """Raise ``ValueError`` where two edits replace a line each, or one puts lines in among those another replaces."""
    replaced = sorted(
        (edit.first, edit.last) for edit in edits if edit.last >= edit.first
    )
    for (first, last), (after, _end) in zip(
        replaced, replaced[1:], strict=False
    ):
        if after <= last:
            raise ValueError(
                f"Two edits replace line {after}, which lines {first} to {last} hold"
            )
    starts = [first for first, _last in replaced]
    for edit in edits:
        if edit.last < edit.first:
            # The replaced span that begins last before the place, if the place falls inside it.
            index = bisect_left(starts, edit.first) - 1
            if index >= 0 and edit.first <= replaced[index][1]:
                raise ValueError(
                    f"Lines are put in before line {edit.first}, which an edit replaces"
                )


def shares_lines(lines: Sequence[str]) -> bool:
    """Whether source lines hold more than one statement: another follows a semicolon."""
    quote = ""
    for line in lines:
        places, quote, _comment = _scan(line, quote)
        if places:
            return True
    return False


def _scan(line: str, quote: str = "") -> tuple[list[int], str, int]:
    """The separators of a line's code, the delimiter of a character constant it continues into the next line
    (empty where none), and where its comment begins (its length where it has none)."""
    places: list[int] = []
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == quote and line[index + 1 : index + 2] == quote:
                index += 1
            elif char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "!":
            return places, "", index
        elif char == ";":
            places.append(index)
        index += 1
    # A constant that is still open goes on in the next line only where this one ends with an ampersand.
    return (
        places,
        quote if quote and line.rstrip().endswith("&") else "",
        len(line),
    )


# What ``str.splitlines`` takes for the end of a line besides the line feed, and the parser does not: a form feed
# and the like, a carriage return not followed by a line feed, and the separators of Unicode.
_OTHER_LINE_ENDS = re.compile("\r(?!\n)|[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def plain_line_ends(text: str) -> str:
    """The text with lines that end in a line feed alone: every other character that ends a line for
    ``str.splitlines`` is a blank, and a carriage return before a line feed goes.

    The parser counts lines by their line feeds: where both count alike, the
    lines of a statement are the same for a pass that splits the text and
    for the tree.
    """
    return _OTHER_LINE_ENDS.sub(" ", text.replace("\r\n", "\n"))


def separate_statements(text: str) -> str:
    """The text with every statement that follows a semicolon on a line of its own, at the line's indentation.

    A comment at the end of a line stays at the end of its last statement;
    an empty statement goes. Comment lines are left as they are.
    """
    output: list[str] = []
    quote = ""
    for line in text.splitlines(keepends=True):
        if not quote and line.lstrip().startswith("!"):
            output.append(line)
            continue
        places, continued, comment = _scan(line, quote)
        quote = continued
        if not places:
            output.append(line)
            continue
        ending = line[len(line.rstrip("\r\n")) :]
        bounds = [-1, *places, comment]
        pieces = [
            line[start + 1 : end]
            for start, end in zip(bounds, bounds[1:], strict=False)
        ]
        indent = indent_of(line)
        # The first statement keeps its place in the line, and the last one the blanks before the comment.
        written = [
            piece.rstrip() if index == 0 else indent + piece.strip()
            for index, piece in enumerate(pieces)
            if piece.strip()
        ] or [indent]
        remark = line[comment:].rstrip("\r\n")
        if remark:
            written[-1] = (
                written[-1] + pieces[-1][len(pieces[-1].rstrip()) :]
                if pieces[-1].strip()
                else written[-1] + " "
            ) + remark
        output += [item + "\n" for item in written[:-1]] + [
            written[-1] + ending
        ]
    return "".join(output)


def indent_of(line: str) -> str:
    """The blanks a line begins with."""
    return line[: len(line) - len(line.lstrip())]


def margin_of(heading: str) -> str:
    """What the declarations of a procedure are indented by, from the line its heading stands on."""
    return " " * (len(indent_of(heading)) + len(INDENT))


def split_comment(line: str) -> tuple[str, str]:
    """The code of a line and the comment after it, without the end of the line."""
    return strip_inline_comment(line.rstrip("\n"))


def code_of(line: str) -> str:
    """The code of a line: without its comment and the end of the line."""
    return split_comment(line)[0]


def comment_of(line: str) -> str:
    """The comment at the end of a line, empty where it has none."""
    return split_comment(line)[1]


def name_pattern(
    names: str | Iterable[str], after: str = ""
) -> re.Pattern[str]:
    """A pattern for one of ``names`` as a whole name, in any case; a name after ``%`` is a component and is none.

    ``after`` is the pattern of what must follow the name.
    """
    listed = [names] if isinstance(names, str) else list(names)
    return re.compile(
        r"(?i)(?<![\w%])(?:"
        + "|".join(re.escape(name) for name in listed)
        + r")(?!\w)"
        + after
    )


def called_before(code: str, place: int) -> str | None:
    """The lower-case name of the function whose argument list opens right before ``place``; None where none does."""
    found = _CALLED.search(code[:place])
    return found.group(1).lower() if found is not None else None


def closing_parenthesis(text: str, opening: int) -> int | None:
    """The place of the parenthesis that closes the one at ``opening``; None where the text ends before it."""
    depth = 0
    for place in range(opening, len(text)):
        depth += (text[place] == "(") - (text[place] == ")")
        if depth == 0:
            return place
    return None


def top_level_parts(text: str, separator: str) -> list[tuple[int, int]]:
    """The places of the parts of ``text`` that ``separator`` divides outside parentheses and brackets."""
    parts: list[tuple[int, int]] = []
    depth = start = 0
    for place, character in enumerate(text):
        depth += (character in "([") - (character in ")]")
        if character == separator and depth == 0:
            parts.append((start, place))
            start = place + 1
    return [*parts, (start, len(text))]


def outside_literals(line: str, change: Callable[[str], str]) -> str:
    """A line with ``change`` applied to each piece of its code between character constants.

    The constants and the comment stay as they are.
    """
    code, comment = split_comment(line)
    parts: list[str] = []
    cursor = 0
    for literal in CHARACTER_LITERAL.finditer(code):
        parts += [change(code[cursor : literal.start()]), literal.group(0)]
        cursor = literal.end()
    return "".join(parts) + change(code[cursor:]) + comment + "\n"


def renamed_lines(
    lines: Iterable[str], mapping: Mapping[str, str]
) -> list[str]:
    """Replace whole names outside comments and character literals; a name after ``%`` is a field and stays."""
    if not mapping:
        return list(lines)

    def rename(match: re.Match[str], code: str) -> str:
        token = match.group(0)
        replacement = (
            mapping.get(token.lower())
            if token[0].isalpha() or token[0] == "_"
            else None
        )
        if replacement is None or code[: match.start()].rstrip().endswith("%"):
            return token
        return replacement

    def names(code: str) -> str:
        return _TOKENS.sub(lambda match: rename(match, code), code)

    return [outside_literals(line, names) for line in lines]


class _Change(NamedTuple):
    """Text for the places ``first`` to ``last`` of some code; at one place, a lower ``order`` comes first."""

    first: int
    last: int
    order: int
    text: str


class Code:
    """The code of some lines without their comments, as one text in which places are found and changed."""

    def __init__(self, lines: Sequence[str]):
        parts = [split_comment(line) for line in lines]
        self.comments = [comment for _code, comment in parts]
        self.text = "\n".join(code for code, _comment in parts)
        # Character constants hold no names: found places are those of the code around them.
        self.masked = "\n".join(
            CHARACTER_LITERAL.sub(lambda match: " " * len(match.group(0)), code)
            for code, _comment in parts
        )
        self.edits: list[_Change] = []

    def closing(self, opening: int) -> int:
        """The place of the parenthesis that closes the one at ``opening``."""
        place = closing_parenthesis(self.masked, opening)
        if place is None:
            raise ValueError(
                "A parenthesis is not closed in the lines of one statement"
            )
        return place

    def after(self, place: int) -> int:
        """The first place at or after ``place`` that holds more than a blank."""
        while place < len(self.masked) and self.masked[place] in " \t":
            place += 1
        return place

    def statement_end(self, place: int) -> int:
        """Where the code of the statement that holds ``place`` ends, behind its continuation lines."""
        while True:
            end = self.masked.find("\n", place)
            if end < 0:
                return len(self.masked.rstrip())
            if not self.masked[place:end].rstrip().endswith("&"):
                return place + len(self.masked[place:end].rstrip())
            place = end + 1

    def change(self, first: int, last: int, text: str, order: int = 0) -> None:
        """Put ``text`` in place of what stands from ``first`` to ``last`` (see ``_Change`` for ``order``)."""
        self.edits.append(_Change(first, last, order, text))

    def lines(self) -> list[str]:
        text = self.text
        for first, last, _order, replacement in sorted(
            self.edits, reverse=True
        ):
            text = text[:first] + replacement + text[last:]
        return [
            code + comment + "\n"
            for code, comment in zip(
                text.split("\n"), self.comments, strict=True
            )
        ]


def wrapped(text: str, indent: str) -> list[str]:
    """One statement as lines no longer than the free-form limit allows."""
    if "'" in text or '"' in text:
        return [
            indent + text + "\n"
        ]  # A blank inside a character constant is no place to continue.
    lines: list[str] = []
    current = indent
    for word in text.split(" "):
        if len(current) + len(word) + 3 > _WIDTH and current.strip():
            lines.append(current.rstrip() + " &\n")
            current = indent + "  "
        current += word + " "
    return [*lines, current.rstrip() + "\n"]
