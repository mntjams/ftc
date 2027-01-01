"""Read free-form OpenMP directives, retaining their physical lines."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple

# The constructs that a DO loop makes, which may go without an end
# directive.
LOOP_CONSTRUCTS = frozenset(
    {
        *("do", "parallel do", "do simd", "parallel do simd", "simd"),
        *("taskloop", "taskloop simd", "loop", "parallel loop"),
        *("distribute", "distribute simd"),
    }
)

# A line of an OpenMP directive, and what follows its sentinel:
# `` parallel`` of ``!$omp parallel``.
_OPENMP_DIRECTIVE = re.compile(r"(?i)\s*!\$omp\b(.*)")

# A token of a directive that runs no routine by itself: a literal constant,
# a name, an intrinsic operator, a parenthesis or a separator.
# A defined operator, ``.add.``, runs its function: it is no token.
_TOKEN = re.compile(
    r"""(?ix)\s*(
        '(?:[^']|'')*' | "(?:[^"]|"")*"
        | \.(?:true|false)\.(?:_\w+)?
        | \.(?:eq|ne|lt|le|gt|ge|and|or|not|eqv|neqv)\.
        | (?:\d+(?:\.(?![a-z]+\.)\d*)? | \.\d+)(?:[edq][+-]?\d+)?(?:_\w+)?
        | [a-z_]\w*
        | \*\* | // | == | /= | <= | >= | [-+*/<>(),:]
    )"""
)

# A character constant that ends on its line.
_STRING = re.compile("'[^']*'|\"[^\"]*\"")

# A name: ``num_threads`` of ``num_threads(4)``.
NAME = re.compile(r"(?i)[a-z_]\w*")


class DirectivePart(NamedTuple):
    """
    A word of a directive's name, or a clause, with its arguments:
    ``DirectivePart("private", ("a", ",", "b"))`` for ``private(a, b)``.
    """

    # Lower case.
    word: str

    # The tokens between its parentheses, or None without parentheses.
    arguments: tuple[str, ...] | None


def list_tokens(text: str, *, keep_unknown: bool = False) -> list[str] | None:
    """
    List the tokens of ``_TOKEN`` that ``text`` holds.

    Returns None for unknown syntax unless only the structure matters.
    With ``keep_unknown``, retain unknown characters inside clause arguments.
    """
    tokens: list[str] = []
    place = 0
    end = len(text.rstrip())
    while place < end:
        token = _TOKEN.match(text, place)
        if token is None:
            if not keep_unknown:
                return None
            if not text[place].isspace():
                tokens.append(text[place])
            place += 1
            continue

        tokens.append(token[1])
        place = token.end()
    return tokens


def split_directive(tokens: list[str]) -> list[DirectivePart] | None:
    """
    Split the tokens of a directive (see ``list_tokens``) into its parts:
    the words of its name and its clauses, each with its arguments.

    ``parallel do private(k), schedule(static)`` gives ``parallel``, ``do``,
    ``private`` and ``schedule``.
    ``enddo`` gives ``end`` and ``do``, as ``end do``.
    Returns None where a part is no name, or its parentheses do not match.
    """
    first = tokens[0].lower() if tokens else ""
    if first.startswith("end") and first != "end":
        tokens = ["end", first.removeprefix("end"), *tokens[1:]]

    parts: list[DirectivePart] = []
    place = 0
    while place < len(tokens):
        word = tokens[place]
        place += 1
        if word == "," and parts:
            continue
        if not NAME.fullmatch(word):
            return None

        if place == len(tokens) or tokens[place] != "(":
            parts.append(DirectivePart(word.lower(), None))
            continue

        depth = 0
        for end in range(place, len(tokens)):
            depth += {"(": 1, ")": -1}.get(tokens[end], 0)
            if depth == 0:
                parts.append(
                    DirectivePart(word.lower(), tuple(tokens[place + 1 : end]))
                )
                place = end + 1
                break
        else:
            return None
    return parts


class Directive(NamedTuple):
    """One OpenMP directive and the zero-based lines that carry it."""

    lines: list[int]
    text: str

    @property
    def words(self) -> str:
        """Read leading words up to the first clause with arguments."""
        words = []
        for part in read_parts(self.text) or ():
            if part.arguments is not None:
                break
            words.append(part.word)
        return " ".join(words)


def skip_comments(lines: Sequence[str | None], first: int, last: int) -> int:
    """Find the next statement or directive, or return the end of the range."""
    for index in range(first, last):
        line = lines[index]
        if line is None or not is_ordinary_comment(line):
            return index
    return last


def read_openmp_line(line: str) -> str | None:
    """Read one directive line without its sentinel or trailing comment."""
    match = _OPENMP_DIRECTIVE.match(line)
    return None if match is None else _cut_comment(match[1]).rstrip()


def is_ordinary_comment(line: str) -> bool:
    """Tell whether a line can be skipped between statements."""
    text = line.lstrip()
    return not text or (text.startswith("!") and not text.startswith("!$"))


def join_directive(
    first: int, opening: str, following: Iterable[tuple[int, str | None]]
) -> Directive | None:
    """
    Join continued lines, or return None for an unfinished directive.

    One whose character constant continues on the next line counts as
    unfinished: a ``!`` in the rest of the constant starts no comment.
    """
    if opening.lstrip().startswith("&"):
        return None

    text = opening
    lines = [first]
    after = iter(following)
    while text.endswith("&"):
        if re.search("['\"]", _STRING.sub("", text)):
            return None

        for index, line in after:
            if line is None:
                return None
            if is_ordinary_comment(line):
                continue

            continued = read_openmp_line(line)
            if continued is None:
                return None

            lines.append(index)
            part = continued.lstrip()
            text = text[:-1] + (
                part[1:] if part.startswith("&") else " " + part
            )
            break
        else:
            return None

    return Directive(lines, text.strip())


def scan_directives(
    lines: Sequence[str | None], first: int = 0, last: int | None = None
) -> Iterator[tuple[int, Directive | None]]:
    """
    Read the directives in a source range or a sequence of comment nodes, each
    after its first line, or None in place of an unfinished one.

    In ``lines``, None stands for an intervening statement in a parsed
    sequence.
    """
    if last is None:
        last = len(lines)

    remaining = ((i, lines[i]) for i in range(first, last))
    for index, line in remaining:
        opening = read_openmp_line(line) if line is not None else None
        if opening is not None:
            yield index, join_directive(index, opening, remaining)


def list_directives(
    lines: Sequence[str | None], first: int = 0, last: int | None = None
) -> Iterator[Directive]:
    """
    Read whole directives as ``scan_directives`` does.

    Raises ``ValueError`` for one that is unfinished or malformed.
    """
    for index, directive in scan_directives(lines, first, last):
        if directive is None:
            raise ValueError(f"invalid OpenMP continuation at line {index + 1}")
        parts = read_parts(directive.text)
        if not parts or any(
            part.word == "private" and not _lists_names(part.arguments)
            for part in parts
        ):
            raise ValueError(f"malformed OpenMP directive at line {index + 1}")
        yield directive


def find_construct_end(
    name: str, following: Iterable[tuple[int, str]]
) -> int | None:
    """
    Find the end directive of the construct ``name`` among the names of the
    directives after its own, each with its place.

    A construct of the same name may nest in it.
    """
    depth = 0
    for place, found in following:
        if found == name:
            depth += 1
        elif found == "end " + name:
            if depth == 0:
                return place
            depth -= 1
    return None


def _cut_comment(line: str) -> str:
    """Cut what follows the ``!`` of a comment off a line of a directive."""
    quote = None
    for place, char in enumerate(line):
        if quote is not None:
            quote = None if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "!":
            return line[:place]
    return line


def read_parts(text: str) -> list[DirectivePart] | None:
    """Read directive words and clauses, or None for unknown syntax."""
    tokens = list_tokens(text, keep_unknown=True)
    return split_directive(tokens) if tokens is not None else None


def _lists_names(arguments: tuple[str, ...] | None) -> bool:
    """Tell whether a clause lists names separated by commas."""
    return bool(
        arguments
        and len(arguments) % 2
        and all(
            token == "," if index % 2 else NAME.fullmatch(token)
            for index, token in enumerate(arguments)
        )
    )
