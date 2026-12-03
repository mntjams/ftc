"""Residency directives: comment lines that place the domain's epoch and its host access.

Compiled entries keep array values on the device. The directives say what the
compiler cannot decide from the loop nests alone: where the application starts
and stops keeping values there, and where code that stays on the host needs
them. They are comments, so the same source builds natively unchanged.

    !$fort enter [budget(<bytes>)] [if(<condition>)] [device(<ordinal>)]
    !$fort leave
    !$fort close
    !$fort publish [if(<condition>)]
    !$fort observe(<array>[, <array>...]) [if(<condition>)]
    !$fort release(<array>[, <array>...])
    !$fort active(<logical variable>)
    !$fort host
    !$fort reduction(<operator>: <scalar>[, <scalar>...]) [private(<scalar>[, <scalar>...])]

``enter`` starts keeping values on the device unless that is already the case;
without ``budget`` the domain may use what the device has free at that point.
``leave`` brings every value back and stops. ``close`` also frees the device
state and must run before the bound arrays are deallocated at program end.
``publish`` brings every value back to the host and forgets the device copies:
put it before host code whose accesses are not known. ``observe`` brings back
only the named arrays and keeps their device copies, for host code that reads
them. One field of an array of derived type is named ``objects(:)%field``. ``release`` retires a temporary's device copy without bringing it back,
before the temporary is deallocated. ``active`` sets a logical variable to
whether values are on the device now, for source that does something else in
that case. Every other directive except ``enter`` and ``close`` does nothing
while values are not on the device.

The last two generate no code. ``host`` inside a loop nest says the nest is
host code that takes care of its own access, so it is neither compiled nor
reported. ``reduction`` before a nest says the named scalars only accumulate
there and the order of their terms is free (see ``compiler.resident.reductions``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TypedDict

from compiler.scopes.resident_splice import ResidentDomain
from compiler.scopes.segments import FORT_LINE, parse_license

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:%[A-Za-z][A-Za-z0-9_]*)*\Z")
_FIELD = re.compile(
    r"([A-Za-z][A-Za-z0-9_]*)\s*\(\s*:\s*\)\s*%\s*([A-Za-z][A-Za-z0-9_]*)\Z"
)
_CLAUSES: dict[str, set[str]] = {
    "enter": {"budget", "if", "device"},
    "leave": set(),
    "close": set(),
    "publish": {"if"},
    "observe": {"if"},
    "release": set(),
    "active": set(),
}
_ARGUMENTS = {"observe", "release", "active"}


class DirectiveRecord(TypedDict):
    """A residency directive that ``expand_directives`` found: its line, name, arrays and clauses."""

    line: int
    directive: str
    arrays: list[str]
    clauses: dict[str, str | None]


def _clauses(
    text: str, line: int
) -> tuple[str, list[str], dict[str, str | None]]:
    """Split ``name(args) clause(value) ...`` into the name, its arguments and its clauses."""
    words: list[tuple[str, str | None]] = []
    position = 0
    while position < len(text):
        match = re.compile(r"\s*([A-Za-z_]\w*)\s*").match(text, position)
        if match is None:
            raise ValueError(
                f"Malformed residency directive on line {line}: {text!r}"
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
                    f"Unbalanced parentheses in the residency directive on line {line}"
                )
            value = text[start + 1 : position - 1].strip()
        words.append((word, value))
    if not words:
        raise ValueError(f"Empty residency directive on line {line}")
    (name, arguments), clauses = words[0], dict(words[1:])
    if name not in _CLAUSES:
        raise ValueError(f"Unknown residency directive on line {line}: {name}")
    if (
        len(clauses) != len(words) - 1
        or set(clauses) - _CLAUSES[name]
        or any(value is None for value in clauses.values())
    ):
        raise ValueError(
            f"Unsupported clause in the residency directive on line {line}: {text!r}"
        )
    if (arguments is not None) != (name in _ARGUMENTS):
        raise ValueError(
            f"The {name} directive on line {line} "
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
                f"The {name} directive on line {line} takes array names, not expressions"
            )
    return name, names, clauses


def _block(
    indent: str,
    domain: ResidentDomain,
    body: Iterable[str],
    *,
    binding: bool = False,
) -> str:
    lines = ["block"]
    if binding:
        lines.append("  use, intrinsic :: iso_c_binding")
    lines += [
        f"  use {domain.module}, only: {domain.object}",
        *("  " + line for line in body),
        "end block",
    ]
    return "".join(indent + line + "\n" for line in lines)


def _generate(
    name: str,
    names: Sequence[str],
    clauses: Mapping[str, str | None],
    indent: str,
    domain: ResidentDomain,
    origin: str,
) -> str:
    this = domain.object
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
        return _block(
            indent,
            domain,
            [
                f"if (.not. {this}%active) then",
                *("  " + line for line in guarded),
                "endif",
            ],
            binding=True,
        )
    if name == "leave":
        return _block(
            indent, domain, [f"if ({this}%active) call {this}%end_epoch()"]
        )
    if name == "close":
        return _block(indent, domain, [f"call {this}%close()"])
    if name == "publish":
        return _block(indent, domain, [f"if ({active}) call {this}%publish()"])
    if name == "active":
        if len(names) != 1:
            raise ValueError("The active directive takes one logical variable")
        return _block(indent, domain, [f"{names[0]} = {this}%active"])
    if name == "release":
        return _block(
            indent,
            domain,
            [
                f"if ({this}%active) then",
                *(f"  call {this}%release_real({item})" for item in names),
                "endif",
            ],
        )
    handles = f"{domain.prefix}_observed"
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
        binds.append(
            f"  if (size({objects}) > 0) call {this}%observe_field(c_loc({objects}(lbound({objects},1))%{member}))"
        )
    declaration = (
        [f"integer(c_int64_t) :: {handles}({len(arrays)})"] if arrays else []
    )
    return _block(
        indent,
        domain,
        [*declaration, f"if ({active}) then", *binds, "endif"],
        binding=True,
    )


def expand_directives(
    text: str, domain: ResidentDomain, *, origin: str = "source"
) -> tuple[str, list[DirectiveRecord]]:
    """Replace every residency directive in ``text`` by the code it stands for.

    ``domain`` is the ``ResidentDomain`` the application's entries use;
    ``origin`` labels the bindings an ``observe`` makes, for the runtime's
    diagnostics. Returns the new text and one record per directive.
    """
    output: list[str] = []
    records: list[DirectiveRecord] = []
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        match = FORT_LINE.match(line.rstrip("\r\n"))
        if match is None:
            output.append(line)
            continue
        word = match.group("body").split("(", 1)[0].strip().lower()
        if word in {"host", "reduction"}:
            if (word == "host") != (
                match.group("body").strip().lower() == "host"
            ) or (
                word == "reduction"
                and not parse_license(match.group("body"))[0]
            ):
                raise ValueError(
                    f"Malformed residency directive on line {number}: {match.group('body')!r}"
                )
            records.append(
                {"line": number, "directive": word, "arrays": [], "clauses": {}}
            )
            continue
        name, names, clauses = _clauses(match.group("body"), number)
        try:
            output.append(
                _generate(
                    name, names, clauses, match.group("indent"), domain, origin
                )
            )
        except ValueError as error:
            raise ValueError(f"{error} (line {number})") from error
        records.append(
            {
                "line": number,
                "directive": name,
                "arrays": names,
                "clauses": clauses,
            }
        )
    return "".join(output), records
