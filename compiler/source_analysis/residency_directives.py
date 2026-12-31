"""
Read residency directives, the ``!$fort`` lines of an application that say
where values stay on the device (see ``compiler.resident.directives``).
"""

from __future__ import annotations

import re
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.syntax import get_item_span, get_source_line
from compiler.source_analysis.segments import FORT_LINE

# An array as a directive names it: a variable or a component of one, such as
# ``u`` or ``state%u``.
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:%[A-Za-z][A-Za-z0-9_]*)*\Z")

# One field of an array of derived type, such as ``objects(:)%field``.
FIELD = re.compile(
    r"([A-Za-z][A-Za-z0-9_]*)\s*\(\s*:\s*\)\s*%\s*([A-Za-z][A-Za-z0-9_]*)\Z"
)

# The clauses that each directive which generates code may have.
_CLAUSES: dict[str, set[str]] = {
    "enter": {"budget", "if", "device"},
    "leave": set(),
    "close": set(),
    "publish": {"if"},
    "stay": {"budget", "if", "device"},
    "end stay": set(),
    "observe": {"if"},
    "release": set(),
    "active": set(),
}

# The directives that take names in parentheses.
_ARGUMENTS = {"observe", "release", "active"}


class Directive(NamedTuple):
    """A directive that generates code, as ``parse_directive`` read it."""

    # The directive's name in lower case, such as ``observe`` or ``end stay``.
    name: str

    # The names in parentheses after the directive's name, as they are written.
    arguments: list[str]

    # The text in the parentheses of each clause, by the clause's name in lower
    # case, such as ``{"if": "n > 0"}``.
    clauses: dict[str, str | None]


def parse_directive(text: str, line_name: str) -> Directive:
    """
    Split the text of a directive into its name, its arguments and its clauses.

    For ``observe(u, v) if(flag)`` these are ``observe``, ``["u", "v"]`` and
    ``{"if": "flag"}``. ``line_name`` names the line the directive stands on,
    such as ``line 12``, which the errors name: a ``ValueError`` is raised for
    a directive that is malformed or unknown, and for a clause or arguments
    that it does not take.
    """
    # Each word of the text with what stands in parentheses after it, None where
    # nothing does.
    words: list[tuple[str, str | None]] = []
    position = 0
    while position < len(text):
        match = re.compile(r"\s*([A-Za-z_]\w*)\s*").match(text, position)
        if match is None:
            raise ValueError(
                f"Malformed residency directive on {line_name}: {text!r}"
            )

        word, position, value = match.group(1).lower(), match.end(), None
        if position < len(text) and text[position] == "(":
            depth, start = 0, position
            while position < len(text):
                depth += (text[position] == "(") - (text[position] == ")")
                position += 1
                if depth == 0:
                    break

            if depth:
                raise ValueError(
                    f"Unbalanced parentheses in the residency directive on {line_name}"
                )

            value = text[start + 1 : position - 1].strip()

        words.append((word, value))

    if not words:
        raise ValueError(f"Empty residency directive on {line_name}")

    if words == [("end", None), ("stay", None)]:
        words = [("end stay", None)]

    (name, arguments), clauses = words[0], dict(words[1:])
    if name not in _CLAUSES:
        raise ValueError(f"Unknown residency directive on {line_name}: {name}")

    if (
        len(clauses) != len(words) - 1
        or set(clauses) - _CLAUSES[name]
        or any(value is None for value in clauses.values())
    ):
        raise ValueError(
            f"Unsupported clause in the residency directive on {line_name}: {text!r}"
        )

    if (arguments is not None) != (name in _ARGUMENTS):
        raise ValueError(
            f"The {name} directive on {line_name} "
            + (
                "needs a list of arrays"
                if name in _ARGUMENTS
                else "takes no arguments"
            )
        )

    names: list[str] = []
    if arguments is not None:
        names = [item.strip() for item in re.split(r",(?![^()]*\))", arguments)]
        if not all(
            _NAME.match(item) or (name == "observe" and FIELD.match(item))
            for item in names
        ):
            raise ValueError(
                f"The {name} directive on {line_name} takes array names, not expressions"
            )

    return Directive(name, names, clauses)


def name_line(number: int) -> str:
    """Name a line of the text as the errors do: ``line 12``."""
    return f"line {number}"


def read_active_variable(comment: Base) -> str | None:
    """
    Read the lower-case variable set by ``!$fort active``.

    Return None for any other comment and raise ValueError for a malformed
    ``active`` directive.
    """
    match = FORT_LINE.match(get_source_line(comment))
    if match is None or not re.match(r"(?i)active\b", match.group("body")):
        return None

    directive = parse_directive(
        match.group("body"), name_line(get_item_span(comment)[0])
    )
    (variable,) = directive.arguments
    return variable.lower()
