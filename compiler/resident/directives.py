"""
Residency directives: comment lines that place the domain's epoch and its host
access.

Compiled entries keep the values of arrays on the device. The directives say
what the compiler cannot decide from the nests alone: where the
application starts and stops keeping values there, and where code that stays
on the host needs them. They are comments, so the same source builds natively
unchanged.

    !$fort enter [budget(<bytes>)] [if(<condition>)] [device(<ordinal>)]
    !$fort leave
    !$fort stay [budget(<bytes>)] [if(<condition>)] [device(<ordinal>)]
    !$fort end stay
    !$fort close
    !$fort publish [if(<condition>)]
    !$fort observe(<array>[, <array>...]) [if(<condition>)]
    !$fort release(<array>[, <array>...])
    !$fort active(<logical variable>)
    !$fort host
    !$fort reduction(<operator>: <scalars>) [private(<scalars>)]

``enter`` starts keeping values on the device unless that is already the case;
without ``budget`` the domain may use what the device has free at that point.
``leave`` brings every value back and stops. ``stay`` and ``end stay`` do both
for a part of the computation: values are kept on the device from one to the
other unless they already are, and then neither does anything, so that the
part can stand inside a longer stay as well as on its own. Its host code keeps
the threads it has. ``close`` also frees the device state and must run before
the bound arrays are deallocated at program end.
``publish`` brings every value back to the host and forgets the device copies:
put it before host code whose accesses are not known. ``observe`` brings back
only the named arrays and keeps their device copies, for host code that reads
them. One field of an array of derived type is named ``objects(:)%field``.
``release`` retires a temporary's device copy without bringing it back, before
the temporary is deallocated. ``active`` sets a logical variable to whether
values are on the device now, for source that does something else in that
case. Every other directive except ``enter``, ``stay`` and ``close`` does
nothing while values are not on the device.

The last two generate no code. ``host`` among the statements of a loop says the
loop is host code that takes care of its own access, so it is neither compiled,
nor looked into for nests, nor reported. ``reduction`` before a nest says the
named scalars only accumulate there and the order of their terms is free (see
``compiler.resident.reductions``). Its ``<scalars>`` are one name, or several
with commas between them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple, TypedDict

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    find_part,
    get_item_span,
    get_source_line,
    parse_fortran,
)
from compiler.scopes.resident_followed import Stays
from compiler.scopes.resident_splice import write_observe_field
from compiler.source_analysis.routines import (
    list_routines,
    read_line_span,
)
from compiler.source_analysis.segments import FORT_LINE, parse_license

# An array as a directive names it: a variable or a component of one, such as
# ``u`` or ``state%u``.
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:%[A-Za-z][A-Za-z0-9_]*)*\Z")

# One field of an array of derived type, such as ``objects(:)%field``.
_FIELD = re.compile(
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


class DirectiveRecord(TypedDict):
    """
    A residency directive that ``expand_directives`` found: its line, name,
    arrays and clauses.
    """

    line: int
    directive: str
    arrays: list[str]
    clauses: dict[str, str | None]


class _Directive(NamedTuple):
    """A directive that generates code, as ``_parse_directive`` read it."""

    # The directive's name in lower case, such as ``observe`` or ``end stay``.
    name: str

    # The names in parentheses after the directive's name, as they are written.
    arguments: list[str]

    # The text in the parentheses of each clause, by the clause's name in lower
    # case, such as ``{"if": "n > 0"}``.
    clauses: dict[str, str | None]


def _parse_directive(text: str, line_name: str) -> _Directive:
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
            _NAME.match(item) or (name == "observe" and _FIELD.match(item))
            for item in names
        ):
            raise ValueError(
                f"The {name} directive on {line_name} takes array names, not expressions"
            )

    return _Directive(name, names, clauses)


def read_active_variable(comment: Base) -> str | None:
    """
    Read the lower-case variable set by ``!$fort active``.

    Return None for any other comment and raise ValueError for a malformed
    ``active`` directive.
    """
    match = FORT_LINE.match(get_source_line(comment))
    if match is None or not re.match(r"(?i)active\b", match.group("body")):
        return None

    directive = _parse_directive(
        match.group("body"), _name_line(get_item_span(comment)[0])
    )
    (variable,) = directive.arguments
    return variable.lower()


def _write_block(
    indent: str, body: Iterable[str], *, binding: bool = False
) -> str:
    """
    Write a BLOCK construct that holds the lines of ``body`` and may name the
    domain in them.

    Every line begins with ``indent``. With ``binding`` the block also uses
    ``iso_c_binding``. For the body ``call resident%close()``:

        block
          use fort_resident_application, only: resident
          call resident%close()
        end block
    """
    lines = ["block"]
    if binding:
        lines.append("  use, intrinsic :: iso_c_binding")
    lines += [
        "  use fort_resident_application, only: resident",
        *("  " + line for line in body),
        "end block",
    ]
    return "".join(indent + line + "\n" for line in lines)


def _generate(
    name: str,
    names: Sequence[str],
    clauses: Mapping[str, str | None],
    indent: str,
    origin: str,
) -> str:
    """
    Write the BLOCK construct that one directive stands for.

    ``names`` are the directive's arguments and ``indent`` is what its line is
    indented by; see ``expand_directives`` for ``origin``. Raises
    ``ValueError`` for an ``active`` that does not name one variable.
    """
    this = "resident"
    condition = clauses.get("if")
    active = f"{this}%active" + (f" .and. ({condition})" if condition else "")
    if name == "enter":
        budget = (
            f", int({clauses['budget']}, c_size_t)"
            if "budget" in clauses
            else ""
        )
        start = f"call {this}%begin_epoch(int({clauses.get('device', '0')}, c_int){budget})"
        guarded = [f"if ({condition}) {start}"] if condition else [start]
        return _write_block(
            indent,
            [
                f"if (.not. {this}%active) then",
                *("  " + line for line in guarded),
                "endif",
            ],
            binding=True,
        )

    if name == "leave":
        return _write_block(
            indent, [f"if ({this}%active) call {this}%end_epoch()"]
        )

    if name == "stay":
        budget = (
            f", int({clauses['budget']}, c_size_t)"
            if "budget" in clauses
            else ""
        )
        wanted = f"({condition})" if condition else ".true."
        return _write_block(
            indent,
            [
                f"call {this}%begin_stay({wanted}, int({clauses.get('device', '0')}, c_int){budget})"
            ],
            binding=True,
        )

    if name == "end stay":
        return _write_block(indent, [f"call {this}%end_stay()"])

    if name == "close":
        return _write_block(indent, [f"call {this}%close()"])

    if name == "publish":
        return _write_block(indent, [f"if ({active}) call {this}%publish()"])

    if name == "active":
        if len(names) != 1:
            raise ValueError("The active directive takes one logical variable")

        return _write_block(indent, [f"{names[0]} = {this}%active"])

    if name == "release":
        return _write_block(
            indent,
            [
                f"if ({this}%active) then",
                *(f"  call {this}%release({item})" for item in names),
                "endif",
            ],
        )

    # What is left is ``observe``.
    # The domain observes whole arrays by the handles that binding them gives,
    # and a field of an array of derived type by the address of its first value.
    handles = "fort_observed"
    arrays = [item for item in names if not _FIELD.match(item)]
    binds = [
        f"  {handles}({index}) = {this}%bind({item}, lbound({item}), .true., origin='{origin}::{item.lower()}')"
        for index, item in enumerate(arrays, 1)
    ]
    if arrays:
        binds.append(f"  call {this}%observe({handles})")

    for objects, member in (
        field.groups() for item in names if (field := _FIELD.match(item))
    ):
        binds.append("  " + write_observe_field(this, objects, member))

    declaration = (
        [f"integer(c_int64_t) :: {handles}({len(arrays)})"] if arrays else []
    )
    return _write_block(
        indent,
        [*declaration, f"if ({active}) then", *binds, "endif"],
        binding=True,
    )


def _name_line(number: int) -> str:
    """Name a line of the text as the errors do: ``line 12``."""
    return f"line {number}"


def expand_directives(
    text: str,
    *,
    origin: str = "source",
    name_line: Callable[[int], str] = _name_line,
) -> tuple[str, list[DirectiveRecord]]:
    """
    Replace every residency directive in ``text`` by the code it stands for.

    ``origin`` labels the bindings an ``observe`` makes, for the runtime's
    diagnostics. Returns the new text and one record per directive. Raises
    ``ValueError`` for a directive that is malformed, naming its line as
    ``name_line`` does (``line 12`` by default). For example,

        !$fort leave

    becomes

        block
          use fort_resident_application, only: resident
          if (resident%active) call resident%end_epoch()
        end block
    """
    output: list[str] = []
    records: list[DirectiveRecord] = []
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        match = FORT_LINE.match(line.rstrip("\r\n"))
        if match is None:
            output.append(line)
            continue

        # ``host`` and ``reduction`` generate no code: their lines go.
        word = match.group("body").split("(", 1)[0].strip().lower()
        if word in {"host", "reduction"}:
            if (word == "host") != (
                match.group("body").strip().lower() == "host"
            ) or (
                word == "reduction"
                and not parse_license(match.group("body"))[0]
            ):
                raise ValueError(
                    f"Malformed residency directive on {name_line(number)}: {match.group('body')!r}"
                )

            records.append(
                {"line": number, "directive": word, "arrays": [], "clauses": {}}
            )
            continue

        line_name = name_line(number)
        name, names, clauses = _parse_directive(match.group("body"), line_name)
        try:
            output.append(
                _generate(name, names, clauses, match.group("indent"), origin)
            )
        except ValueError as error:
            raise ValueError(f"{error} ({line_name})") from error

        records.append(
            {
                "line": number,
                "directive": name,
                "arrays": names,
                "clauses": clauses,
            }
        )

    return "".join(output), records


# The directives that open a stay: ``enter`` leaves it open when its routine
# returns.
_OPENING = re.compile(
    r"^[ \t]*!\$fort[ \t]+(enter|stay)\b", re.IGNORECASE | re.MULTILINE
)


class RoutineBody(NamedTuple):
    """The routine and its lines, up to but excluding CONTAINS or END."""

    qualified: str
    first: int
    end: int


def locate_directives(
    text: str, lines: Iterable[int]
) -> dict[int, RoutineBody]:
    """Map each directive line to its routine, including internal routines."""
    wanted = set(lines)
    holders = {}
    for scope in list_routines(parse_fortran(text)):
        first, end = read_line_span(scope.node)
        internal = find_part(scope.node, "Internal_Subprogram_Part")
        if internal is not None:
            end = read_line_span(internal)[0]
        for line in wanted:
            if first < line < end:
                holders[line] = RoutineBody(scope.qualified, first, end)
    return holders


def find_stay_holders(texts: Iterable[str]) -> Stays:
    """
    Find the routines of ``texts`` that hold a directive opening a stay, by
    qualified name.

    The result keeps those that hold an ``enter`` apart from those that hold a
    ``stay``. A directive belongs to the innermost routine (or main program)
    around it; one outside every routine belongs to none.
    """
    entering: set[str] = set()
    staying: set[str] = set()
    for text in texts:
        openings = [
            (text.count("\n", 0, match.start()) + 1, match.group(1).lower())
            for match in _OPENING.finditer(text)
        ]
        if not openings:
            continue

        holders = locate_directives(text, (line for line, _ in openings))
        for line, name in openings:
            if line in holders:
                (entering if name == "enter" else staying).add(
                    holders[line].qualified
                )

    return Stays(frozenset(entering), frozenset(staying))
