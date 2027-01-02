"""
Where each line of a text that preparation made stands in the user's sources.

Preparation reads the user's sources through copies: what the preprocessor
printed, and the texts that passes make of it. A ``LineMap`` gives each line of
such a copy its **Original line**, so that what the preparation reports names
the user's sources: a line inside an included file names that file.

A pass changes a text with edits (see ``editing.apply_edits``). While
``trace_changes`` traces them, each says which line of the text it was given
each line it writes comes from, and ``follow_line_map`` follows a map through
them; a change made otherwise is followed by comparing the lines of the two
texts (``carry_line_map``). A pass that makes changes of both kinds in turn
follows each itself and notes them as one (``GivenLines.note_whole_change``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from difflib import SequenceMatcher
from operator import attrgetter
from typing import Any, NamedTuple, cast

from compiler.frontend.syntax import get_first_line
from compiler.ir import FileLine

# The file and line in the user's sources of each line of a text, the first line
# first.
type LineMap = tuple[FileLine, ...]

# What places a line in the user's sources.
type Locate = Callable[[FileLine], FileLine]

# The line that a message names after a file's path, such as ``:12`` in
# ``/work/flow.f90:12``.
_LINE_NUMBER = re.compile(r":(?P<line>\d+)")


class Change(NamedTuple):
    """A change of a text, and where each line it wrote comes from."""

    before: str
    after: str

    # The line of ``before``, counted from one, that each line of ``after``
    # comes from.
    origins: tuple[int, ...]


# The changes traced so far, the first first; None where none are traced.
_CHANGES: ContextVar[list[Change] | None] = ContextVar(
    "line_map_changes", default=None
)


@contextmanager
def trace_changes() -> Generator[None]:
    """Trace the changes that edits make, until the block ends."""
    token = _CHANGES.set([])
    try:
        yield
    finally:
        _CHANGES.reset(token)


def is_tracing() -> bool:
    """Tell whether changes are traced."""
    return _CHANGES.get() is not None


def note_change(before: str, after: str, origins: Sequence[int]) -> None:
    """
    Note a change while changes are traced: ``origins`` are the lines of
    ``before`` that the lines of ``after`` come from.

    A change whose origins are not one per line of ``after`` is left out, to be
    followed by comparing the texts.
    """
    changes = _CHANGES.get()
    if (
        changes is not None
        and before != after
        and len(origins) == len(after.splitlines())
    ):
        changes.append(Change(before, after, tuple(origins)))


def follow_line_map[Place](
    before: str, line_map: Sequence[Place], after: str
) -> tuple[Place, ...]:
    """
    Follow the line map of a text to the text that changes made of it.

    The map follows the traced changes that lead on from ``before``, and those
    that made ``after``; between the texts where the two end, it is carried
    by comparing them (see ``carry_line_map``).
    """
    changes = _CHANGES.get() or []

    # The changes that lead on from ``before``, each the last that changed the
    # text it was given.
    leading: list[Change] = []
    text, start = before, 0
    while text != after:
        index = _find_last(
            changes, start, len(changes), attrgetter("before"), text
        )
        if index is None:
            break

        leading.append(changes[index])
        text, start = changes[index].after, index + 1

    # The changes that made ``after``, back to where those above end.
    making: list[Change] = []
    reached = after
    end = len(changes)
    while reached != text:
        index = _find_last(changes, start, end, attrgetter("after"), reached)
        if index is None:
            break

        making.append(changes[index])
        reached, end = changes[index].before, index

    followed = tuple(line_map)
    for change in leading:
        followed = _follow_change(followed, change)
    if reached != text:
        followed = carry_line_map(text, followed, reached)
    for change in reversed(making):
        followed = _follow_change(followed, change)
    return followed


def _find_last(
    changes: Sequence[Change],
    start: int,
    end: int,
    read: Callable[[Change], str],
    text: str,
) -> int | None:
    """
    Find the last change between ``start`` and ``end`` whose text that
    ``read`` reads is ``text``.
    """
    return next(
        (
            index
            for index in reversed(range(start, end))
            if read(changes[index]) == text
        ),
        None,
    )


def _follow_change[Place](
    line_map: tuple[Place, ...], change: Change
) -> tuple[Place, ...]:
    """Follow a line map of ``change.before`` to ``change.after``."""
    return tuple(line_map[origin - 1] for origin in change.origins)


class GivenLines:
    """
    The line of the text that a pass was given that each line of its text
    stands for now.

    A pass that changes a text in rounds names in its records lines of the
    text as a round left it; ``write_given_line`` writes them as lines of the
    text as given.
    """

    def __init__(self, text: str) -> None:
        self.given_text = text
        self.text = text
        self.given_lines = tuple(range(1, len(text.splitlines()) + 1))

    def follow(self, text: str) -> None:
        """Follow the text to what the pass made of it."""
        if text != self.text:
            self.given_lines = follow_line_map(
                self.text, self.given_lines, text
            )
            self.text = text

    def note_whole_change(self) -> None:
        """
        Note all that the pass changed so far as one change, whose lines come
        from ``given_lines``.
        """
        note_change(self.given_text, self.text, self.given_lines)

    def write_given_line[Record: Mapping[str, Any]](
        self, record: Record
    ) -> Record:
        """Write a record of the text as it stands with the line as given."""
        if "line" not in record:
            return record
        return cast(
            Record, {**record, "line": self.given_lines[record["line"] - 1]}
        )

    def write_given_lines_and_follow[Record: Mapping[str, Any]](
        self, records: Sequence[Record], text: str
    ) -> list[Record]:
        """
        Write records of the text as it stands with the lines as given, then
        follow the text to ``text``, what the pass made of it.
        """
        written = [self.write_given_line(record) for record in records]
        self.follow(text)
        return written


def carry_line_map[Place](
    before: str, line_map: Sequence[Place], after: str
) -> tuple[Place, ...]:
    """
    Carry the line map of a text over to the text that a change made of it.

    The map gives each line of ``before`` a place: where it stands in the
    user's sources (a ``LineMap``), or any other, such as the line of the text
    that a pass was given.

    A line that the change kept keeps its place. A line that replaced others
    takes the place of the one it stands for, or of the last of them where
    more lines replaced fewer: the lines that an array assignment becomes
    take the line of the assignment. An inserted line takes the place of the
    nearest line around it that is not blank, the one after it first: what a
    pass writes before a nest, or after its end, belongs to the nest.

    Raises ``ValueError`` where ``line_map`` is not one place per line of
    ``before``.
    """
    old, new = before.splitlines(), after.splitlines()
    if len(old) != len(line_map):
        raise ValueError(
            f"a line map of {len(line_map)} lines for a text of {len(old)}"
        )

    # The lines that a change leaves at the start and at the end, compared
    # once.
    shortest = min(len(old), len(new))
    head = 0
    while head < shortest and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < shortest - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1

    carried: list[Place] = list(line_map[:head])
    matcher = SequenceMatcher(
        None, old[head : len(old) - tail], new[head : len(new) - tail]
    )
    for tag, first, last, new_first, new_last in matcher.get_opcodes():
        first, last = first + head, last + head
        count = new_last - new_first
        if tag == "equal":
            carried += line_map[first:last]
        elif tag == "replace":
            carried += [
                line_map[first + min(index, last - first - 1)]
                for index in range(count)
            ]
        elif tag == "insert":
            carried += [_find_neighbour(old, line_map, first)] * count
    carried += line_map[len(old) - tail :]
    return tuple(carried)


def _find_neighbour[Place](
    lines: Sequence[str], line_map: Sequence[Place], index: int
) -> Place:
    """
    Find the place that lines inserted before ``lines[index]`` take.

    It is that of the line after them or of the one before them, whichever is
    not blank, the one after them first.
    """
    around = [found for found in (index, index - 1) if 0 <= found < len(lines)]
    if not around:
        raise ValueError("lines inserted into an empty text have no place")

    chosen = next(
        (found for found in around if lines[found].strip()), around[0]
    )
    return line_map[chosen]


def map_printed_lines(node: object, path: str, line: int) -> LineMap:
    """
    Map the lines of ``str(node)`` to the lines of the file ``path`` that the
    statements and comments printed on them were read from.

    A statement made anew, which no line was read for, stands at the line of
    the construct around it, and one outside any at ``line``. Where the
    printed lines are not one per statement, all stand at ``line``.
    """

    def map_part(part: object, around: int) -> list[int]:
        content = getattr(part, "content", None)
        if not isinstance(content, list):
            own = get_first_line(part) or around
            return [own] * (str(part).count("\n") + 1)

        first = next(
            (found for item in content if (found := get_first_line(item))),
            around,
        )
        return [found for item in content for found in map_part(item, first)]

    printed = str(node).count("\n") + 1
    lines = map_part(node, line)
    if len(lines) != printed:
        lines = [line] * printed
    return tuple(FileLine(path, found) for found in lines)


def locate_mentions(text: str, locate: Locate) -> str:
    """
    Write each line of a file that ``text`` names, such as ``/work/a.f90:12``,
    as ``locate`` places it.

    A path may hold blanks: of the paths that may end before ``:12``, the
    longest that ``locate`` places elsewhere is taken, and none where it
    places none.
    """
    written: list[str] = []
    start = 0
    for number in _LINE_NUMBER.finditer(text):
        line = int(number["line"])
        for begin in range(start, number.start()):
            if text[begin] != "/":
                continue

            named = FileLine(text[begin : number.start()], line)
            found = locate(named)
            if found != named:
                written += [text[start:begin], f"{found.path}:{found.line}"]
                start = number.end()
                break
    written.append(text[start:])
    return "".join(written)
