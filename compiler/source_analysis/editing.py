"""
The lines of a source text: edits of them, and what the passes read and write of
the text of a line.

A pass collects ``Edit`` values against the line numbers of the text it
parsed and applies them together with ``apply_edits``. The other functions
split a line into code and comment, find names and parentheses in code, and
write code back so that comments and character constants stay as they are.
Nothing here reads a tree.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from difflib import SequenceMatcher
from typing import NamedTuple

from compiler.source_analysis.line_maps import is_tracing, note_change

# What a statement is indented by inside the construct or the routine that holds
# it.
INDENT = "  "

# The start of a line that only OpenMP compiles: ``!$`` of ``!$ n = 1``, and
# of a line that continues one, as ``!$& + 1`` does.
OPENMP_ONLY_LINE = re.compile(r"\s*!\$(?:\s|&|$)")

# The width past which a generated statement is continued on the next line.
_WIDTH = 110

# An integer constant as an argument, a bound or the value of a named constant
# is written.
INTEGER_LITERAL = re.compile(r"[+-]?\d+\Z")

# A character literal continues between two ampersands.
# Skip blank lines, comments and preprocessor directives between them.
_LITERAL_BREAK = (
    r"&[ \t]*\r?\n"
    r"(?:[ \t]*(?:![^\n]*|#(?:[^\n]*\\[ \t]*\r?\n)*+[^\n]*)?\r?\n)*+"
    r"[ \t]*&"
)
CHARACTER_LITERAL = re.compile(
    rf"'(?:{_LITERAL_BREAK}|[^'\n]|'')*(?:'|$)"
    rf'|"(?:{_LITERAL_BREAK}|[^"\n]|"")*(?:"|$)',
    re.MULTILINE,
)

# Read literals and ordinary comments together.
# A quote in a comment cannot open a literal, nor can an exclamation mark
# in a literal start a comment.
LITERAL_OR_COMMENT = re.compile(
    CHARACTER_LITERAL.pattern
    + r"|(?P<directive>^[ \t]*!\$omp\b)|(?P<comment>![^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)

# What code is read as when names are replaced: a dotted operator or logical
# constant (.and., .eq., .true.), a number (1, 1.5, 1.e3, .5d0, 2_8; the dot of
# 1.eq.n is the operator's), or a name.
NAME_NUMBER_OR_OPERATOR = re.compile(
    r"\.[a-z]+\.|(?:\d+(?:\.(?![a-z]+\.)\d*)?|\.\d+)(?:[edq][+-]?\d+)?(?:_\w+)?|[a-z_]\w*",
    re.IGNORECASE,
)

# The name of the function whose argument list opens at the end of some code.
_CALLED = re.compile(r"(?i)(?<![\w%])(\w+)\s*\(\s*$")


class Prefix:
    """
    What the names begin with that the passes introduce into a source, each
    before a number.

    They stand in one place so that no two passes take the same names.
    """

    # The loop variables of the nest that an array assignment becomes.
    ARRAY_NEST = "fort_arr"

    # The loops, and the value of a reduction, that an array operation of
    # run-time extent in a nest becomes.
    SECTION_LOOP = "fort_aop"

    # What stands for a component while an assignment that names it becomes
    # loops (see ``component_names``).
    # No source gets one.
    COMPONENT = "fort_cmp"

    # The loop variables of the nest that an array assignment naming a private
    # array becomes.
    PRIVATE_NEST = "fort_prv"

    # The variable that takes a bound of a private array at the start of a call.
    PRIVATE_BOUND = "fort_prvb"

    # The locals of a routine whose statements stand in place of a call.
    INLINED = "fort_inl"

    # All that the rewrite of a nest that only accumulates scalars declares.
    REDUCTION = "fort_red"

    # The partial sums of a nest that sums into elements.
    ELEMENT_SUMS = "fort_sum"

    # The sums of the iterations of a loop.
    ITERATION_SUMS = "fort_acc"

    # The scalar that a nest accumulates in, in place of an element that its
    # loops do not choose.
    ELEMENT_VALUE = "fort_elt"

    # The array of one element that keeps an accumulated value on the device.
    KEPT_VALUE = "fort_kept"

    # The routine that gathers the lists of the elements of a table for a nest,
    # and the copies it gathers them into.
    GATHER = "fort_gath"

    # The temporary and the contiguous pointer that a call hands instead of
    # an array that may need copying.
    COPY = "fort_copy"
    CONTIGUOUS = "fort_contig"

    # The flag that says a loop goes on, the one that says the rest of an
    # iteration runs, the counter of a loop without control, and the flag that
    # says a RETURN was reached.
    LOOP_GOES = "fort_go_"
    ITERATION_GOES = "fort_on_"
    LOOP_TRIP = "fort_trip_"
    RETURNED = "fort_left_"

    # What stands between the name of a routine and the number of a version of
    # it (see ``helpers._Versioning``).
    VERSION = "_fort_"


class Numbered:
    """
    The numbers of the names that a pass makes up with one prefix in one text,
    counted from one.
    """

    def __init__(self, prefix: str) -> None:
        self.prefix, self.taken = prefix, 0

    @classmethod
    def start_after(cls, prefix: str, text: str, *shared: str) -> Numbered:
        """
        Start after the highest suffix of this prefix or any sharing its count.

        After ``fort_go_1`` and ``fort_trip_3``, take ``fort_go_4``.
        """
        prefixes = "|".join(map(re.escape, (prefix, *shared)))
        suffixes = re.findall(rf"(?i)\b(?:{prefixes})(\d+)\b", text)
        numbers = cls(prefix)
        numbers.taken = max(map(int, suffixes), default=0)
        return numbers

    @property
    def next(self) -> int:
        """The number that the next name carries, without taking it."""
        return self.taken + 1

    def take(self, names: int = 1) -> int:
        """Take the numbers of ``names`` names in a row and return the first."""
        first = self.taken + 1
        self.taken += names
        return first

    def take_name(self) -> str:
        """Take the next number and return its name, such as ``fort_arr3``."""
        return f"{self.prefix}{self.take()}"


class Edit(NamedTuple):
    """
    Lines ``first`` to ``last`` of a text, counted from one, and the lines that
    take their place.

    With ``last`` one less than ``first`` nothing is replaced: the lines are
    put in before line ``first``.
    """

    first: int
    last: int
    lines: list[str]

    # Whether lines put in belong to the line before them, such as an END IF
    # after a nest, not to the one after them.
    belongs_before: bool = False

    # The line that each of ``lines`` comes from, for its **Original line**.
    # None where ``apply_edits`` finds it out (see ``_Origins``).
    origins: tuple[int, ...] | None = None

    @classmethod
    def replace_with_origins(
        cls, first: int, last: int, written: Iterable[tuple[int, str]]
    ) -> Edit:
        """
        Make the edit that replaces lines ``first`` to ``last`` by those of
        ``written``, each given with the line it comes from.

        With ``[(9, "b = 2\\n"), (8, "a = 1\\n")]`` the two lines change places.
        """
        placed = list(written)
        return cls(
            first,
            last,
            [line for _origin, line in placed],
            origins=tuple(origin for origin, _line in placed),
        )

    @classmethod
    def insert_before(cls, line: int, lines: list[str]) -> Edit:
        """Make the edit that puts ``lines`` in before a line."""
        return cls(line, line - 1, lines)

    @classmethod
    def insert_after(cls, line: int, lines: list[str]) -> Edit:
        """Make the edit that puts ``lines`` in after a line."""
        return cls(line + 1, line, lines, belongs_before=True)


# The fewest lines in a row that a line written elsewhere copies, for the
# copy to keep their lines (see ``_Origins``).
_COPIED_RUN = 3


def _write_line_key(line: str) -> str:
    """
    Write a line as it compares with its copies: in lower case, without
    blanks.
    """
    return "".join(line.lower().split())


class _Origins:
    """
    Where the lines that edits write come from in the lines they were given.

    A line that stays as it was, or that takes the place of one line, comes
    from that line. So does a line of a copy of others, such as the body of a
    **Specialization** or of a **Version**: the copy holds at least
    ``_COPIED_RUN`` of their lines in a row, whatever their case and blanks,
    one of which stands nowhere else, and a line between two such runs takes
    the place of one line. Any other line comes from the first line the edit
    replaces, the statement or construct that it was written for; a line put
    in comes from the line it is put in before, or after
    (``Edit.belongs_before``). An edit with ``origins`` says itself where its
    lines come from.

    An item of the lines given or written may hold several lines of the text:
    lines are counted in the text, from one.
    """

    def __init__(self, items: Sequence[str]) -> None:
        self.text = "".join(items)
        self.lines = self.text.splitlines()

        # The line of the text that each item begins on, and that after the
        # last.
        self.starts = [1]
        for item in items:
            self.starts.append(self.starts[-1] + len(item.splitlines()))

        keys = [_write_line_key(line) for line in self.lines]
        self.once = {key for key, count in Counter(keys).items() if count == 1}
        self.copies = SequenceMatcher(None)
        self.copies.set_seq2(keys)

    def list_given(self) -> list[list[int]]:
        """List the lines of the text that each item given holds."""
        return [
            list(range(first, after))
            for first, after in zip(self.starts, self.starts[1:], strict=False)
        ]

    def list_origins(self, edit: Edit) -> list[list[int]]:
        """List where the lines of each item that ``edit`` writes come from."""
        if edit.origins is not None:
            return [
                [self.starts[origin - 1]] * len(item.splitlines())
                for origin, item in zip(edit.origins, edit.lines, strict=True)
            ]

        written = "".join(edit.lines).splitlines()
        origins: list[int | None] = [None] * len(written)
        first = self.starts[edit.first - 1]
        if edit.last >= edit.first:
            replaced = self.lines[first - 1 : self.starts[edit.last] - 1]
            matcher = SequenceMatcher(None, replaced, written, autojunk=False)
            for tag, old, old_end, new, new_end in matcher.get_opcodes():
                if tag == "equal" or (
                    tag == "replace" and old_end - old == new_end - new
                ):
                    origins[new:new_end] = range(first + old, first + old_end)
        self._find_copied(written, origins)

        anchor = (
            first - 1
            if edit.last < edit.first and edit.belongs_before
            else first
        )
        anchor = min(max(anchor, 1), len(self.lines))
        found = [anchor if origin is None else origin for origin in origins]
        listed: list[list[int]] = []
        for item in edit.lines:
            count = len(item.splitlines())
            listed.append(found[:count])
            found = found[count:]
        return listed

    def _find_copied(
        self, written: Sequence[str], origins: list[int | None]
    ) -> None:
        """
        Give the lines of ``written`` that copy others those lines, where they
        have none yet.

        Each run of lines without one is looked at on its own, since a copy
        and the lines it copies may both stand among those written.
        """
        start = 0
        while start < len(written):
            if origins[start] is not None:
                start += 1
                continue

            end = start
            while end < len(written) and origins[end] is None:
                end += 1
            self._find_copied_run(written, origins, start, end)
            start = end

    def _find_copied_run(
        self,
        written: Sequence[str],
        origins: list[int | None],
        start: int,
        end: int,
    ) -> None:
        """Give lines ``start`` to ``end`` of ``written`` lines they copy."""
        keys = [_write_line_key(line) for line in written[start:end]]
        self.copies.set_seq1(keys)
        runs = [
            run
            for run in self.copies.get_matching_blocks()
            if run.size >= _COPIED_RUN
            and not self.once.isdisjoint(keys[run.a : run.a + run.size])
        ]
        for run in runs:
            origins[start + run.a : start + run.a + run.size] = range(
                run.b + 1, run.b + run.size + 1
            )

        # Between two runs, as many lines as they hold in the copied text: the
        # lines that the copy changed, such as a renamed header.
        for before, after in zip(runs, runs[1:], strict=False):
            written_first = before.a + before.size
            copied_first = before.b + before.size
            count = after.a - written_first
            if count > 0 and count == after.b - copied_first:
                origins[start + written_first : start + after.a] = range(
                    copied_first + 1, copied_first + count + 1
                )


def apply_edits(
    lines: list[str], edits: Iterable[Edit], *, ties_by_text: bool = False
) -> list[str]:
    """
    Apply edits made against the same line numbers to ``lines``.

    The edits of the last lines are applied first, and ``lines`` is returned.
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

    # While changes are traced, each line written says where it comes from.
    tracing = is_tracing() and bool(lines)
    given = _Origins(lines if tracing else ())
    origins = given.list_given()
    for edit in ordered:
        if tracing:
            origins[edit.first - 1 : edit.last] = given.list_origins(edit)
        lines[edit.first - 1 : edit.last] = edit.lines
    if tracing:
        note_change(
            given.text,
            "".join(lines),
            [origin for item in origins for origin in item],
        )
    return lines


def _check_apart(edits: Sequence[Edit]) -> None:
    """
    Check that no two edits replace the same line, and that none puts lines in
    among those another replaces.

    Raises ``ValueError`` otherwise.
    """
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
            # The replaced span that begins last before the place, if the place
            # falls inside it.
            index = bisect_left(starts, edit.first) - 1
            if index >= 0 and edit.first <= replaced[index][1]:
                raise ValueError(
                    f"Lines are put in before line {edit.first}, which an edit replaces"
                )


def shares_lines(lines: Sequence[str]) -> bool:
    """
    Tell whether source lines hold more than one statement: another follows a
    semicolon.
    """
    quote = ""
    for line in lines:
        places, quote, _comment = _scan(line, quote)
        if places:
            return True
    return False


class _Scan(NamedTuple):
    """What ``_scan`` found in one line."""

    # The places of the semicolons that separate the statements of its code.
    separators: list[int]

    # The delimiter of a character constant that the line continues into the
    # next one, empty where it continues none.
    quote: str

    # Where its comment begins: the length of the line where it has none.
    comment: int


def _scan(line: str, quote: str = "") -> _Scan:
    """
    Scan a line for the semicolons between its statements.

    ``quote`` is the delimiter of a character constant that the line before
    continues into this one, empty where it continues none.
    """
    places: list[int] = []
    index = 0

    # Comments and blank lines may stand between the lines of a constant.
    if line.lstrip()[:1] in ("", "!"):
        return _Scan(places, quote, index)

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
            return _Scan(places, "", index)
        elif char == ";":
            places.append(index)
        index += 1

    # A constant that is still open goes on in the next line only where this one
    # ends with an ampersand.
    return _Scan(
        places,
        quote if quote and line.rstrip().endswith("&") else "",
        len(line),
    )


# What ``str.splitlines`` takes for the end of a line besides the line feed, and
# the parser does not: a form feed and the like, a carriage return not followed
# by a line feed, and the separators of Unicode.
_OTHER_LINE_ENDS = re.compile("\r(?!\n)|[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def normalize_line_ends(text: str) -> str:
    """
    End every line of a text with a line feed alone.

    Every other character that ends a line for ``str.splitlines`` becomes a
    blank, and a carriage return before a line feed goes. The parser counts
    lines by their line feeds: where both count alike, the lines of a
    statement are the same for a pass that splits the text and for the tree.
    """
    return _OTHER_LINE_ENDS.sub(" ", text.replace("\r\n", "\n"))


def uncomment_openmp_line(line: str) -> str:
    """
    Write a line that only OpenMP compiles without its sentinel, its columns
    kept: ``!$ tid = 0`` becomes ``   tid = 0``.

    Any other line stays as it is. So does each line of a source that a
    preparation has configured (see ``replace_openmp_sentinels``): this is for
    any other text.
    """
    if OPENMP_ONLY_LINE.match(line):
        return line.replace("!$", "  ", 1)
    return line


def uncomment_openmp_lines(text: str) -> str:
    """
    Write each line of a text as ``uncomment_openmp_line`` does, which leaves
    one that a preparation has configured as it is.
    """
    return "".join(map(uncomment_openmp_line, text.splitlines(keepends=True)))


# The sentinel of a line that only OpenMP compiles, on the first line of a
# statement and on one that continues it.
_SENTINEL = re.compile(r"[ \t]*!\$\s")
_CONTINUED_SENTINEL = re.compile(r"(?i)[ \t]*!\$(?!omp\b)")


def replace_openmp_sentinels(text: str) -> str:
    """
    Write a source as a compiler with OpenMP reads it.

    Blanks replace the sentinel of each line that only OpenMP compiles, so that
    lines and columns stay: ``!$ n = k &`` and ``!$& + 1`` become
    ``   n = k &`` and ``  & + 1``. A directive, such as ``!$omp barrier``,
    stays as it is.

    A comment that only looks like such a line, as in ``n = 1 !$ y = p``,
    becomes ``!! y = p``, since a pass may write it on a line of its own.
    """
    written: list[str] = []
    quote = ""
    continued = False
    for line in text.splitlines(keepends=True):
        sentinel = _CONTINUED_SENTINEL if continued else _SENTINEL
        if sentinel.match(line):
            line = line.replace("!$", "  ", 1)

        _places, quote, start = _scan(line, quote)
        code, comment = line[:start], line[start:]
        if OPENMP_ONLY_LINE.match(comment):
            comment = comment.replace("!$", "!!", 1)
        written.append(code + comment)
        if code.strip():
            continued = code.rstrip().endswith("&")
    return "".join(written)


def restore_openmp_lines(
    given: Iterable[str], written: Iterable[str]
) -> list[str]:
    """
    Give the lines that only OpenMP compiles their sentinels back.

    ``written`` has one line for each of the ``given``, as a rewrite left it
    after ``uncomment_openmp_line`` read it: ``   tid = 1`` for ``!$ tid = 0``
    becomes ``!$ tid = 1``.
    A line that did not change is the given one, and a line left without code
    gets no sentinel.
    """
    restored: list[str] = []
    for line, text in zip(given, written, strict=True):
        plain = uncomment_openmp_line(line)
        if text == plain:
            restored.append(line)
        elif plain == line or not read_code(text).strip():
            restored.append(text)
        else:
            restored.append(f"{read_indent(line)}!$ {text.lstrip()}")
    return restored


def separate_statements(text: str) -> str:
    """
    Put every statement that follows a semicolon on a line of its own.

    The line has the indentation of the one it was part of. A comment at the
    end of a line stays at the end of its last statement; an empty statement
    goes. Each conditional OpenMP statement keeps its sentinel.
    Ordinary comments stay as they are. For example,

        a = 1; b = 2  ! both

    becomes

        a = 1
        b = 2  ! both

    While changes are traced, both lines come from the line they shared.
    """
    output: list[str] = []
    origins: list[int] = []
    quote = ""
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        active = uncomment_openmp_line(line)
        written, quote = _separate_line(active, quote)
        if active != line:
            start = line.index("!$")
            written = [
                item[:start] + "!$" + item[start + 2 :] for item in written
            ]
        output += written
        origins += [number] * len(written)

    separated = "".join(output)
    note_change(text, separated, origins)
    return separated


def _separate_line(line: str, quote: str) -> tuple[list[str], str]:
    """
    Separate the statements of one line (see ``separate_statements``).

    ``quote`` is the quote of a character constant that a line before left
    open, or empty. Returns the lines and the quote this line leaves open.
    """
    if not quote and line.lstrip().startswith("!"):
        return [line], quote

    places, continued, comment = _scan(line, quote)
    if not places:
        return [line], continued

    ending = line[len(line.rstrip("\r\n")) :]
    bounds = [-1, *places, comment]
    pieces = [
        line[start + 1 : end]
        for start, end in zip(bounds, bounds[1:], strict=False)
    ]
    indent = read_indent(line)

    # The first statement keeps its place in the line, and the last one the
    # blanks before the comment.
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

    return [item + "\n" for item in written[:-1]] + [
        written[-1] + ending
    ], continued


def read_indent(line: str) -> str:
    """Read the blanks a line begins with."""
    return line[: len(line) - len(line.lstrip())]


def make_margin(header: str) -> str:
    """
    Make the blanks that the declarations of a routine are indented by, from the
    line its header stands on.
    """
    return " " * (len(read_indent(header)) + len(INDENT))


def split_comment(line: str) -> tuple[str, str]:
    """
    Split a line into its code and the comment after it, without the end of the
    line.
    """
    line = line.rstrip("\n")
    for found in LITERAL_OR_COMMENT.finditer(line):
        if found.lastgroup == "comment":
            return line[: found.start()], found.group()
    return line, ""


def _split_comments(text: str) -> tuple[str, list[str]]:
    """
    Split a text into its code and the comment of each line, empty where a line
    has none.

    A comment between the lines of a character constant stays with the code.
    """
    comments = [""] * (text.count("\n") + 1)
    parts: list[str] = []
    cursor = line = 0
    for found in LITERAL_OR_COMMENT.finditer(text):
        if found.lastgroup != "comment":
            continue

        code = text[cursor : found.start()]
        parts.append(code)
        cursor = found.end()
        line += code.count("\n")
        comments[line] = found.group()
    return "".join([*parts, text[cursor:]]), comments


def mask_source(text: str) -> str:
    """
    Blank literals and comments after their opening character.

    Search the whole text so a continued literal stays open. Keeping its
    opening quote lets an anchor begin there, but not inside the literal.
    """

    def mask(found: re.Match[str]) -> str:
        if found.lastgroup == "directive":
            return found.group()
        return text[found.start()] + " " * (len(found.group()) - 1)

    return LITERAL_OR_COMMENT.sub(mask, text)


def read_code(line: str) -> str:
    """Read the code of a line: without its comment and the end of the line."""
    return split_comment(line)[0]


def read_comment(line: str) -> str:
    """Read the comment at the end of a line, empty where it has none."""
    return split_comment(line)[1]


def compile_name_pattern(
    names: str | Iterable[str], after: str = ""
) -> re.Pattern[str]:
    """
    Compile a pattern for one of ``names`` as a whole name, in any case.

    A name after ``%`` is a component and does not match. ``after`` is the
    pattern of what must follow the name.
    """
    listed = [names] if isinstance(names, str) else list(names)
    return re.compile(
        r"(?i)(?<![\w%])(?:"
        + "|".join(re.escape(name) for name in listed)
        + r")(?!\w)"
        + after
    )


def find_free_name(
    candidates: Iterable[str], texts: Collection[str], taken: Collection[str]
) -> str:
    """Take the first name absent from the source texts and earlier edits."""
    for name in candidates:
        if name in taken:
            continue
        pattern = compile_name_pattern(name)
        if not any(pattern.search(text) for text in texts):
            return name
    raise ValueError("No free name among candidates")


def find_called_before(code: str, place: int) -> str | None:
    """
    Find the function whose argument list opens right before ``place``.

    Returns its name in lower case, such as ``max`` for the place of ``a`` in
    ``x = MAX(a, b)``, or None where no argument list opens there.
    """
    found = _CALLED.search(code[:place])
    return found.group(1).lower() if found is not None else None


def find_closing_parenthesis(text: str, opening: int) -> int | None:
    """
    Find the place of the parenthesis that closes the one at ``opening``.

    Returns None where the text ends before it.
    """
    depth = 0
    for place in range(opening, len(text)):
        depth += (text[place] == "(") - (text[place] == ")")
        if depth == 0:
            return place
    return None


def find_top_level_parts(text: str, separator: str) -> list[tuple[int, int]]:
    """
    Find the parts of ``text`` that ``separator`` divides outside parentheses
    and brackets, ignoring character literals.

    A part is given by the place it begins at and the place after its end:
    a comma divides ``f(a, b), c`` into ``(0, 7)`` and ``(8, 10)``.
    """
    parts: list[tuple[int, int]] = []
    depth = start = 0
    for place, character in enumerate(mask_literals(text)):
        depth += (character in "([") - (character in ")]")
        if character == separator and depth == 0:
            parts.append((start, place))
            start = place + 1
    return [*parts, (start, len(text))]


def change_outside_literals(
    lines: Iterable[str], change: Callable[[str], str]
) -> list[str]:
    """
    Apply ``change`` to each piece of the code of some lines between character
    constants.

    A piece is of one line. A constant may go on over several.
    The constants and the comments stay as they are.
    Returns the lines, each of which ends with a line feed.
    """
    text = "".join(line.removesuffix("\n") + "\n" for line in lines)
    parts: list[str] = []
    cursor = 0

    def change_until(place: int) -> None:
        pieces = text[cursor:place].split("\n")
        parts.append("\n".join(map(change, pieces)))

    for found in LITERAL_OR_COMMENT.finditer(text):
        if found.lastgroup == "directive":
            continue

        change_until(found.start())
        parts.append(found.group())
        cursor = found.end()
    change_until(len(text))
    return [f"{line}\n" for line in "".join(parts).split("\n")[:-1]]


def rename_in_lines(
    lines: Iterable[str], mapping: Mapping[str, str]
) -> list[str]:
    """
    Replace whole names outside comments and character literals.

    ``mapping`` gives the new name of a name in lower case.
    A name after ``%`` is a component and stays: with ``{"x": "y"}``,
    ``x = a%x + x  ! x`` becomes ``y = a%x + y  ! x``.
    """
    given = list(lines)
    if not mapping or not given:
        return given

    code = Code(given)
    for found in NAME_NUMBER_OR_OPERATOR.finditer(code.masked):
        name = found.group().lower()
        if name in mapping and not code.follows_percent(found.start()):
            code.change(found.start(), found.end(), mapping[name])
    return code.write_lines()


class _Change(NamedTuple):
    """
    Text for the places ``first`` to ``last`` of some code; at one place, a
    lower ``order`` comes first.
    """

    first: int
    last: int
    order: int
    text: str


def mask_literals(code: str) -> str:
    """
    Write code with each character constant blanked, so that a place found in
    it is that of the code: ``f('(x)', y)`` becomes ``f(     , y)``.
    A constant that goes on over lines leaves their ends.
    """
    return CHARACTER_LITERAL.sub(
        lambda found: re.sub(r"[^\n]", " ", found.group()), code
    )


class _Reference(NamedTuple):
    """Match and parentheses, or next nonblank and None for a bare name."""

    match: re.Match[str]
    opening: int
    closing: int | None


class Code:
    """
    The code of some lines without their comments, as one text in which places
    are found and changed.
    """

    def __init__(self, lines: Sequence[str]):
        # The lines are read together, as a character constant may go on over
        # several.
        self.text, self.comments = _split_comments(
            "\n".join(line.rstrip("\n") for line in lines)
        )

        # Character constants hold no names: found places are those of the code
        # around them.
        self.masked = mask_literals(self.text)
        self.edits: list[_Change] = []

    def read_plain(self) -> str:
        """
        Read the code as one text, with each character constant and each
        ``&`` blanked.

        Outside character constants, an ``&`` only says that a line goes on: as
        a blank, a statement reads the same on one line as over several, where
        it splits no token over lines.
        """
        return self.masked.replace("&", " ")

    def list_references(
        self,
        pattern: re.Pattern[str],
        *,
        text: str | None = None,
        skip_components: bool = False,
    ) -> Iterator[_Reference]:
        """
        List references including nested matches, so callers can skip an
        outer reference and still change an inner one.

        ``text`` has the places of ``masked``, as that of ``read_plain`` has.
        Match through the opening parenthesis or just the name. For a bare
        name, look for subscripts on the same line. A missing closing
        parenthesis gives None. With skip_components, also skip names
        separated from a percent sign by blanks or a line end.
        """
        if text is None:
            text = self.masked

        for match in pattern.finditer(text):
            if skip_components and self.follows_percent(match.start()):
                continue

            opening = match.end() - 1
            if text[opening] != "(":
                opening = self.skip_blanks(match.end())

            closing = (
                find_closing_parenthesis(text, opening)
                if text[opening : opening + 1] == "("
                else None
            )
            yield _Reference(match, opening, closing)

    def follows_percent(self, place: int) -> bool:
        """
        Tell whether a percent sign stands before ``place``, so that a name
        there is a component. Blanks and line ends may stand between them.
        """
        while place and self.masked[place - 1] in " \t\n&":
            place -= 1
        return self.masked.endswith("%", 0, place)

    def find_closing(self, opening: int) -> int:
        """
        Find the place of the parenthesis that closes the one at ``opening``.

        Raises ``ValueError`` where the lines end before it.
        """
        return self.require_closing(
            find_closing_parenthesis(self.masked, opening)
        )

    @staticmethod
    def require_closing(place: int | None) -> int:
        """Reject a missing closing parenthesis in a complete statement."""
        if place is None:
            raise ValueError(
                "A parenthesis is not closed in the lines of one statement"
            )

        return place

    def skip_blanks(self, place: int) -> int:
        """
        Find the first place at or after ``place`` that holds more than a blank.
        """
        while place < len(self.masked) and self.masked[place] in " \t":
            place += 1
        return place

    def find_statement_end(self, place: int) -> int:
        """
        Find where the code of the statement that holds ``place`` ends, behind
        its continuation lines.
        """
        while True:
            end = self.masked.find("\n", place)
            if end < 0:
                return len(self.masked.rstrip())
            if not self.masked[place:end].rstrip().endswith("&"):
                return place + len(self.masked[place:end].rstrip())
            place = end + 1

    def change(self, first: int, last: int, text: str, order: int = 0) -> None:
        """
        Put ``text`` in place of what stands from ``first`` to ``last`` (see
        ``_Change`` for ``order``).
        Changes do not overlap; several may stand at one place.
        """
        self.edits.append(_Change(first, last, order, text))

    def write_lines(self) -> list[str]:
        """Write the lines with every change made and their comments back."""
        parts: list[str] = []
        cursor = 0
        for first, last, _order, replacement in sorted(self.edits):
            parts += [self.text[cursor:first], replacement]
            cursor = last
        parts.append(self.text[cursor:])
        return [
            code + comment + "\n"
            for code, comment in zip(
                "".join(parts).split("\n"), self.comments, strict=True
            )
        ]


def wrap_statement(text: str, indent: str) -> list[str]:
    """
    Wrap one statement into lines no longer than the free-form limit allows.

    Each line begins with ``indent`` and ends with a line feed; a line that
    continues the one before is indented two blanks more:

        x = first + second + &
          third
    """
    if "'" in text or '"' in text:
        # A blank inside a character constant is no place to continue.
        return [indent + text + "\n"]

    lines: list[str] = []
    current = indent
    for word in text.split(" "):
        if len(current) + len(word) + 3 > _WIDTH and current.strip():
            lines.append(current.rstrip() + " &\n")
            current = indent + "  "
        current += word + " "
    return [*lines, current.rstrip() + "\n"]
