"""Give each iteration its own elements of a private array whose size is known only when the program runs.

A loop that works on one line of a field at a time often keeps a copy of the
line in an array that its OpenMP directive makes private:

    real :: line(0:ubound(u,1))
    !$omp parallel do private(i, j, line)
    do j = 1, n
      line = u(:,j)
      do i = 1, m
        u(i,j) = 0.5 * (line(i-1) + line(i+1))
      end do
    end do

Every thread has a line of its own; an entry runs all iterations at once and
needs one per iteration. The array gets a dimension for each of the loops
that stand directly inside one another, from the one the directive names
down to the first that holds more than a loop, and is allocated around them:

    real, allocatable :: line(:,:)
    allocate(line(0:ubound(u,1), 1:n))
    do j = 1, n
      do fort_prv1_1 = lbound(line,1), ubound(line,1)
        line(fort_prv1_1, j) = u(fort_prv1_1 - (lbound(line,1)) + (lbound(u,1)), j)
      end do
    end do
    do j = 1, n
      do i = 1, m
        u(i,j) = 0.5 * (line(i-1, j) + line(i+1, j))
      end do
    end do
    deallocate(line)

An array assignment that names the array is written as its loops (see
``compiler.resident.array_statements``), and a LOGICAL array is kept as
INTEGER ones and zeros, which is what a device array can hold. With the
array's elements belonging to one iteration each, the statements of the
innermost of those loops need not run one iteration after another any more:
where no scalar carries a value from one statement to another, and every
array that one of them assigns is named in both by the same iteration's
subscripts, each gets the loops for itself, so that its own loops stand
directly inside them. A statement that stands alone under a condition which
stays the same while the loops run takes the condition outside them:

    do j = 1, n                         if (.not. open) then
      if (.not. open) then                do j = 1, n
        do i = -2, 0                        do i = -2, 0
          on(i, j) = 0          ->            on(i, j) = 0
        end do                              end do
      end if                              end do
    end do                              end if

The array is left as it is, with the reason in the record, where it is used
outside the loops that make it private, where the loops do not count by one
between bounds that stay as they are, or where a LOGICAL array is used other
than element by element. Arrays of constant size are not looked at: an entry
holds their elements as scalars.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of
from compiler.resident.procedures import (
    Code,
    Procedure,
    declarations_end,
    declarations_of,
    dummy_names,
    heading_of,
    holds_selected,
    line_span,
    names_in,
    normalized,
    procedures_of,
)
from compiler.scopes.segments import _PRIVATE, private_marker, private_names

from .anchors import _strip_inline_comment
from .array_statements import (
    _ELEMENTAL,
    _Modules,
    _Names,
    _nest,
    _subscripts,
    _Unchanged,
    _wrapped,
)

_INQUIRIES = frozenset({"lbound", "ubound", "size"})
_TYPES = re.compile(r"(?i)(real|integer|logical|double\s*precision)\b")
_NAME = re.compile(r"(?i)(?<![\w.%])[a-z]\w*")
# The statements a loop body may hold for its statements to get the loops each for itself.
_PLAIN = frozenset(
    {
        "Assignment_Stmt",
        "If_Stmt",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "Cycle_Stmt",
        "Exit_Stmt",
        "Continue_Stmt",
    }
)


class PrivateArrayRecord(TypedDict):
    """A private array of run-time size: ``expanded`` over that many ``loops``, or the ``reason`` it stays."""

    procedure: str
    array: str
    line: NotRequired[int]
    expanded: NotRequired[bool]
    loops: NotRequired[int]
    reason: NotRequired[str]


class _Refused(Exception):
    """Why an array of a procedure stays as it is."""

    def __init__(self, procedure: str, array: str, reason: str):
        super().__init__(reason)
        self.procedure, self.array, self.reason = procedure, array, reason


@dataclass
class _Plan:
    """What was done to a procedure: its expanded arrays, whether LOGICAL, and how many loops carry each nest's."""

    arrays: dict[str, bool] = field(default_factory=lambda: {})
    depths: list[int] = field(default_factory=lambda: [])


def _marked(loop: Base, lines: Sequence[str]) -> set[str]:
    """The names of the ``!$fort private`` comment at the end of the loop's DO statement."""
    opening = next(
        item for item in loop.content if kind_of(item) == "Nonlabel_Do_Stmt"
    )
    # Read from the line: the tree keeps a comment with whatever construct follows it.
    return private_names(
        _strip_inline_comment(lines[line_span(opening)[1] - 1].rstrip("\n"))[1]
    )


def _marked_loops(
    nodes: Iterable[Base], lines: Sequence[str]
) -> Iterator[tuple[Base, set[str]]]:
    """The loops with a ``!$fort private`` comment that stand in no other such loop, with its names."""
    for node in nodes:
        if kind_of(node) == "Block_Nonlabel_Do_Construct" and (
            names := _marked(node, lines)
        ):
            yield node, names
        elif hasattr(node, "content"):
            yield from _marked_loops(node.content, lines)


def _body(loop: Base) -> list[Base]:
    return [
        item
        for item in loop.content
        if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}
    ]


def _control(loop: Base) -> tuple[str, list[Base]] | None:
    """The variable and the bounds of a counted loop."""
    opening = next(
        item for item in loop.content if kind_of(item) == "Nonlabel_Do_Stmt"
    )
    counted = (
        opening.items[1].items[1] if opening.items[1] is not None else None
    )
    return (str(counted[0]).lower(), list(counted[1])) if counted else None


def _chain(loop: Base, depth: int | None = None) -> list[Base]:
    """The loops that stand directly inside one another from ``loop`` down, ``depth`` of them where given."""
    chain = [loop]
    while (
        (depth is None or len(chain) < depth)
        and len(body := _body(chain[-1])) == 1
        and kind_of(body[0]) == "Block_Nonlabel_Do_Construct"
    ):
        chain.append(body[0])
    return chain


def _own_line(lines: Sequence[str], node: Base) -> bool:
    """Whether a statement stands on a line of its own, without a label or a name."""
    first, last = line_span(node)
    return (
        first == last
        and ";" not in _strip_inline_comment(lines[first - 1].rstrip("\n"))[0]
        and getattr(node.item, "label", None) is None
        and getattr(node.item, "name", None) is None
    )


def _changed(nodes: Iterable[Base], names: _Names) -> set[str]:
    """The names that statements may give a value: assigned, counted by a loop, or handed to a procedure."""
    found: set[str] = set()
    for node in nodes:
        for item in walk(node):
            kind = kind_of(item)
            if kind in {"Assignment_Stmt", "Pointer_Assignment_Stmt"}:
                found.update(names_in(item.items[0])[:1])
            elif kind == "Nonlabel_Do_Stmt":
                if item.items[1] is not None and item.items[1].items[1]:
                    found.add(str(item.items[1].items[1][0]).lower())
            elif kind in {
                "Call_Stmt",
                "Read_Stmt",
                "Allocate_Stmt",
                "Deallocate_Stmt",
                "Nullify_Stmt",
                "Inquire_Stmt",
                "Function_Reference",
            }:
                found.update(names_in(item))
            elif kind == "Part_Ref" and not names.array(str(item.items[0])):
                # A function may change what it is given.
                found.update(names_in(item.items[1]))
    return found


def _dimensions(bounds: str) -> list[tuple[str, str]] | None:
    """``(lower, upper)`` of each dimension of explicit bounds; None for any other."""
    found: list[tuple[str, str]] = []
    depth, start, parts, colons = 0, 0, [], []
    for place, character in enumerate(bounds + ","):
        depth += (character == "(") - (character == ")")
        if depth == 0 and character == ":":
            colons.append(place)
        if depth == 0 and character == ",":
            parts.append(
                (bounds[start:place], [colon - start for colon in colons])
            )
            start, colons = place + 1, []
    for text, colons in parts:
        if len(colons) > 1 or not text or "*" in text.split(":")[-1][:1]:
            return None
        lower, upper = (
            (text[: colons[0]], text[colons[0] + 1 :])
            if colons
            else ("1", text)
        )
        if not lower or not upper or upper == "*":
            return None
        found.append((lower, upper))
    return found


def _identifiers(text: str, names: _Names) -> set[str]:
    """The names of variables in an expression's text: not its intrinsic functions."""
    found: set[str] = set()
    for match in _NAME.finditer(text):
        name = match.group(0).lower()
        if (
            text[match.end() :].lstrip().startswith("(")
            and name in _ELEMENTAL | _INQUIRIES
            and names.find(name) is None
        ):
            continue
        found.add(name)
    return found


def _constant(text: str, names: _Names) -> bool:
    """Whether an expression names nothing but constants."""
    return all(
        (declared := names.find(name)) is not None
        and "parameter" in declared[1]
        for name in _identifiers(text, names)
    )


def _stable(
    text: str, names: _Names, own: Collection[str], changed: Collection[str]
) -> bool:
    """Whether an expression has the value of the procedure's start wherever the procedure evaluates it.

    It has where it names constants, the procedure's own variables that
    nothing gives a value, and the bounds of its arrays that cannot be
    allocated anew.
    """

    def shaped(match: re.Match[str]) -> str:
        declared = names.find(match.group(2))
        fixed = (
            declared is not None
            and declared[2] is not None
            and match.group(2).lower() in own
            and not re.search(r"\b(allocatable|pointer)\b", declared[1])
        )
        return (
            match.group(1) + ("" if fixed else match.group(2)) + match.group(3)
        )

    rest = re.sub(
        r"(?i)((?:lbound|ubound|size)\s*\(\s*)([a-z]\w*)(\s*[,)])", shaped, text
    )
    return all(
        (declared := names.find(name)) is not None
        and (
            "parameter" in declared[1] or (name in own and name not in changed)
        )
        for name in _identifiers(rest, names)
    )


def _selected(
    tree: Base, patterns: Collection[str]
) -> Iterator[tuple[Procedure, Base]]:
    for scope in procedures_of(tree):
        execution = part_of(scope.node, "Execution_Part")
        if execution is not None and any(
            fnmatchcase(scope.qualified, pattern) for pattern in patterns
        ):
            yield scope, execution


def _apply(lines: list[str], edits: list[tuple[int, int, list[str]]]) -> str:
    for first, last, replacement in sorted(
        edits, key=lambda edit: (edit[0], edit[1]), reverse=True
    ):
        lines[first - 1 : last] = replacement
    return "".join(lines)


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _extend(
    text: str,
    patterns: Collection[str],
    modules: _Modules,
    refused: dict[str, dict[str, str]],
) -> tuple[str, dict[str, _Plan], list[PrivateArrayRecord]]:
    """Give the private arrays of run-time size their further dimensions and their allocations."""
    lines = text.splitlines(keepends=True)
    edits: list[tuple[int, int, list[str]]] = []
    plans: dict[str, _Plan] = {}
    records: list[PrivateArrayRecord] = []
    number = 0
    for scope, execution in _selected(parse_fortran(text), patterns):
        named = dict(
            (id(loop), marked)
            for loop, marked in _marked_loops(execution.content, lines)
        )
        # Each loop with the private names it uses: a directive may name what its loop never touches.
        loops = [
            (
                loop,
                marked
                & {
                    str(item).lower()
                    for item in walk(loop)
                    if kind_of(item) == "Name"
                },
            )
            for loop, marked in _marked_loops(execution.content, lines)
        ]
        if not loops:
            continue
        own, dummies = declarations_of(scope.node), set(dummy_names(scope.node))
        names = _Names(scope, modules)
        specification = part_of(scope.node, "Specification_Part")
        internal = part_of(scope.node, "Internal_Subprogram_Part")
        # What the internal procedures name of this one's, and what they may change: not what they declare.
        inner: set[str] = set()
        changed = _changed(execution.content, names)
        for item in internal.content if internal is not None else ():
            if kind_of(item) in {
                "Subroutine_Subprogram",
                "Function_Subprogram",
            }:
                theirs = set(declarations_of(item))
                inner |= {
                    str(node).lower()
                    for node in walk(item)
                    if kind_of(node) == "Name"
                } - theirs
                changed |= _changed((item,), names) - theirs
        chosen: dict[str, list[tuple[str, str]]] = {}
        for name in sorted(
            {name for _loop, marked in loops for name in marked}
        ):
            declared = own.get(name)
            if (
                declared is None
                or declared[2] is None
                or name in dummies
                or declared[3]
                or declared[1].replace(",", "").strip()
                or not _TYPES.match(declared[0])
            ):
                continue
            dimensions = _dimensions(declared[2])
            if dimensions is None or all(
                _constant(bound, names) for pair in dimensions for bound in pair
            ):
                continue
            if name in refused.get(scope.qualified, {}):
                continue

            def refuse(
                reason: str, procedure: str = scope.qualified, array: str = name
            ) -> _Refused:
                return _Refused(procedure, array, reason)

            inside = sum(
                1
                for loop, marked in loops
                if name in marked
                for item in walk(loop)
                if kind_of(item) == "Name" and str(item).lower() == name
            )
            if (
                sum(
                    1
                    for item in walk(execution)
                    if kind_of(item) == "Name" and str(item).lower() == name
                )
                != inside
            ):
                raise refuse(
                    "it is used outside the loops that make it private"
                )
            if name in inner:
                raise refuse("an internal procedure names it")
            if (
                sum(
                    1
                    for item in walk(specification)
                    if kind_of(item) == "Name" and str(item).lower() == name
                )
                != 1
            ):
                raise refuse("another declaration names it")
            if (
                len(
                    {
                        len(_chain(loop))
                        for loop, marked in loops
                        if name in marked
                    }
                )
                != 1
            ):
                raise refuse(
                    "its loops do not stand as deep in one another everywhere"
                )
            for loop, marked in loops:
                if name not in marked:
                    continue
                within = _changed((loop,), names)
                for level in _chain(loop):
                    control = _control(level)
                    opening = next(
                        item
                        for item in level.content
                        if kind_of(item) == "Nonlabel_Do_Stmt"
                    )
                    closing = next(
                        item
                        for item in level.content
                        if kind_of(item) == "End_Do_Stmt"
                    )
                    if control is None or (
                        len(control[1]) == 3
                        and normalized(control[1][2]) != "1"
                    ):
                        raise refuse("a loop around it does not count by one")
                    if not _own_line(lines, opening) or not _own_line(
                        lines, closing
                    ):
                        raise refuse(
                            "a loop around it does not open and close on lines of their own"
                        )
                    if {
                        item for bound in control[1] for item in names_in(bound)
                    } & within:
                        raise refuse(
                            "the bounds of a loop around it change while the loops run"
                        )
                if any(
                    kind_of(item) in {"Exit_Stmt", "Cycle_Stmt"}
                    and item.items[1] is not None
                    for item in walk(loop)
                ):
                    raise refuse("a statement leaves a named loop")
            chosen[name] = dimensions
        if not chosen:
            continue
        plan = plans[scope.qualified] = _Plan(
            {
                name: own[name][0].lower().startswith("logical")
                for name in chosen
            }
        )
        heading = line_span(heading_of(scope.node))[1]
        margin = " " * (len(_indent(lines[heading - 1])) + 2)
        # The bounds an array is declared with are those of the call's start: a value that the procedure or
        # what it calls may change is taken then.
        taken: dict[str, str] = {}
        declared_bounds: dict[str, list[str]] = {}
        for name, dimensions in chosen.items():
            declared_bounds[name] = []
            for lower, upper in dimensions:
                pair: list[str] = []
                for bound in (lower, upper):
                    if not _stable(bound, names, own, changed):
                        if bound not in taken:
                            number += 1
                            taken[bound] = f"fort_prvb{number}"
                        bound = taken[bound]
                    pair.append(bound)
                declared_bounds[name].append(":".join(pair))
        if taken:
            first = line_span(
                next(
                    item
                    for item in execution.content
                    if kind_of(item) != "Comment"
                )
            )[0]
            edits.append(
                (
                    first,
                    first - 1,
                    [
                        f"{margin}{name} = {bound}\n"
                        for bound, name in taken.items()
                    ],
                )
            )
            after = declarations_end(scope.node)
            edits.append(
                (
                    after + 1,
                    after,
                    _wrapped("integer :: " + ", ".join(taken.values()), margin),
                )
            )
        for statement in (
            specification.content if specification is not None else ()
        ):
            if kind_of(statement) != "Type_Declaration_Stmt":
                continue
            dtype, attributes, entities = statement.items
            mine = [
                entity
                for entity in entities.items
                if str(entity.items[0]).lower() in chosen
            ]
            if not mine:
                continue
            first, last = line_span(statement)
            indent = _indent(lines[first - 1])
            others = [
                str(entity) for entity in entities.items if entity not in mine
            ]
            replacement = (
                _wrapped(
                    f"{dtype}{', ' + str(attributes) if attributes is not None else ''} :: "
                    + ", ".join(others),
                    indent,
                )
                if others
                else []
            )
            for entity in mine:
                name = str(entity.items[0])
                rank = len(chosen[name.lower()]) + next(
                    len(_chain(loop))
                    for loop, marked in loops
                    if name.lower() in marked
                )
                replacement += [
                    f"{indent}{dtype}, allocatable :: {name}({', '.join([':'] * rank)})\n"
                ]
            edits.append((first, last, replacement))
        for loop, marked in loops:
            mine = sorted(name for name in chosen if name in marked)
            if not mine:
                continue
            chain = _chain(loop)
            controls = [
                control
                for level in chain
                if (control := _control(level)) is not None
            ]
            plan.depths.append(len(chain))
            first, last = line_span(loop)
            indent = _indent(lines[first - 1])
            carried = [
                f"{' '.join(str(control[1][0]).split())}:{' '.join(str(control[1][1]).split())}"
                for control in controls
            ]
            code = Code(lines[first - 1 : last])
            suffix = ", ".join(control[0] for control in controls)
            for name in mine:
                for match in re.finditer(
                    rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)", code.masked
                ):
                    following = code.after(match.end())
                    inquiry = re.search(
                        r"(?i)(?<![\w%])(\w+)\s*\(\s*$",
                        code.masked[: match.start()],
                    )
                    if code.masked[following : following + 1] == "(":
                        code.change(
                            place := code.closing(following),
                            place,
                            ", " + suffix,
                        )
                    elif (
                        inquiry is not None
                        and inquiry.group(1).lower() in _INQUIRIES
                        and code.masked[following : following + 1] == ","
                    ):
                        continue  # The bounds of its own dimensions are what they were.
                    elif (
                        inquiry is not None
                        and inquiry.group(1).lower() == "size"
                        and len(chosen[name]) == 1
                        and code.masked[following : following + 1] == ")"
                    ):
                        code.change(match.end(), match.end(), ", 1")
                    elif code.masked[following : following + 1] == "&":
                        raise _Refused(
                            scope.qualified,
                            name,
                            "a line ends between its name and its subscripts",
                        )
                    else:
                        code.change(
                            match.end(),
                            match.end(),
                            "("
                            + ", ".join([":"] * len(chosen[name]))
                            + ", "
                            + suffix
                            + ")",
                        )
            rewritten = code.lines()
            kept = sorted(
                (named[id(loop)] - set(mine))
                | {control[0] for control in controls}
            )
            rewritten[0] = _PRIVATE.sub(
                lambda _match, kept=kept: private_marker(kept), rewritten[0]
            )
            allocations = [
                line
                for name in mine
                for line in _wrapped(
                    f"allocate({name}({', '.join([*declared_bounds[name], *carried])}))",
                    indent,
                )
            ]
            edits.append(
                (
                    first,
                    last,
                    [
                        *allocations,
                        *rewritten,
                        *(f"{indent}deallocate({name})\n" for name in mine),
                    ],
                )
            )
            records += [
                {
                    "procedure": scope.qualified,
                    "array": name,
                    "line": first,
                    "expanded": True,
                    "loops": len(chain),
                }
                for name in mine
            ]
    return _apply(lines, edits), plans, records


def _nests(execution: Base, plan: _Plan, lines: Sequence[str]) -> list[Base]:
    """The loops that the arrays of a plan were expanded over, in the order of the source."""
    return [
        loop
        for loop, _marked_names in _marked_loops(execution.content, lines)
        if any(
            kind_of(item) == "Name" and str(item).lower() in plan.arrays
            for item in walk(loop)
        )
    ]


def _lowered(text: str, plans: dict[str, _Plan], modules: _Modules) -> str:
    """Write the array assignments that name an expanded array as their loops."""
    lines = text.splitlines(keepends=True)
    edits: list[tuple[int, int, list[str]]] = []
    number = 0
    for scope, execution in _selected(parse_fortran(text), plans):
        plan = plans[scope.qualified]
        names = _Names(scope, modules)
        added: list[str] = []
        for loop in _nests(execution, plan, lines):
            conditional = {
                id(item.items[1])
                for item in walk(loop)
                if kind_of(item) == "If_Stmt"
            }
            for node in walk(loop):
                if (
                    kind_of(node) == "If_Stmt"
                    and kind_of(node.items[1]) == "Assignment_Stmt"
                ):
                    condition, statement = node.items[0], node.items[1]
                elif (
                    kind_of(node) == "Assignment_Stmt"
                    and id(node) not in conditional
                ):
                    condition, statement = None, node
                else:
                    continue
                if not any(
                    kind_of(item) == "Name" and str(item).lower() in plan.arrays
                    for item in walk(statement)
                ):
                    continue
                first, last = line_span(node)
                if getattr(node.item, "label", None) is not None or any(
                    ";" in _strip_inline_comment(line.rstrip("\n"))[0]
                    for line in lines[first - 1 : last]
                ):
                    continue
                indent = _indent(lines[first - 1])
                try:
                    made = _nest(
                        statement,
                        names,
                        number + 1,
                        indent + ("  " if condition is not None else ""),
                        prefix="fort_prv",
                    )
                except _Unchanged:
                    continue
                if made is None:
                    continue
                number += 1
                nest, variables, _arrays = made
                if condition is not None:
                    nest = [
                        *_wrapped(f"if ({condition}) then", indent),
                        *nest,
                        indent + "end if\n",
                    ]
                edits.append((first, last, nest))
                added += variables
        if added:
            heading = line_span(heading_of(scope.node))[1]
            after = declarations_end(scope.node)
            edits.append(
                (
                    after + 1,
                    after,
                    _wrapped(
                        "integer :: " + ", ".join(added),
                        " " * (len(_indent(lines[heading - 1])) + 2),
                    ),
                )
            )
    return _apply(lines, edits)


def _integers(text: str, plans: dict[str, _Plan]) -> str:
    """Keep the expanded LOGICAL arrays as INTEGER ones and zeros."""
    if not any(
        logical for plan in plans.values() for logical in plan.arrays.values()
    ):
        return text
    lines = text.splitlines(keepends=True)
    edits: list[tuple[int, int, list[str]]] = []
    for scope, execution in _selected(parse_fortran(text), plans):
        logical = {
            name
            for name, is_logical in plans[scope.qualified].arrays.items()
            if is_logical
        }
        if not logical:
            continue
        specification = part_of(scope.node, "Specification_Part")
        for statement in (
            specification.content if specification is not None else ()
        ):
            if kind_of(statement) == "Type_Declaration_Stmt" and any(
                str(entity.items[0]).lower() in logical
                for entity in statement.items[2].items
            ):
                first, last = line_span(statement)
                edits.append(
                    (
                        first,
                        last,
                        [
                            f"{_indent(lines[first - 1])}integer, allocatable :: "
                            + ", ".join(
                                str(entity)
                                for entity in statement.items[2].items
                            )
                            + "\n"
                        ],
                    )
                )
        for loop in _nests(execution, plans[scope.qualified], lines):
            elements = {
                id(item.items[0])
                for item in walk(loop)
                if kind_of(item) == "Part_Ref"
                and not any(
                    kind_of(subscript) == "Subscript_Triplet"
                    for subscript in _subscripts(item)
                )
            }
            handed = {
                id(name)
                for call in walk(loop)
                if kind_of(call) == "Call_Stmt"
                for name in walk(call)
                if kind_of(name) == "Name"
            }
            # Its bounds are no values of its elements.
            elements |= {
                id(argument)
                for item in walk(loop)
                if kind_of(item) == "Intrinsic_Function_Reference"
                and str(item.items[0]).lower() in _INQUIRIES
                and item.items[1] is not None
                for argument in list(getattr(item.items[1], "items", ()))[:1]
            }
            for item in walk(loop):
                if (
                    kind_of(item) == "Name"
                    and (name := str(item).lower()) in logical
                ):
                    if id(item) not in elements:
                        raise _Refused(
                            scope.qualified,
                            name,
                            "the LOGICAL array is used other than by its elements",
                        )
                    if id(item) in handed:
                        raise _Refused(
                            scope.qualified,
                            name,
                            "an element of the LOGICAL array is handed to a procedure",
                        )
            first, last = line_span(loop)
            code = Code(lines[first - 1 : last])
            pattern = "|".join(re.escape(name) for name in sorted(logical))
            for match in re.finditer(
                rf"(?i)(?<![\w%])(?:{pattern})\s*\(", code.masked
            ):
                closing = code.closing(match.end() - 1)
                following = code.after(closing + 1)
                if (
                    code.masked[following : following + 1] == "="
                    and code.masked[following + 1 : following + 2] != "="
                ):
                    # An assignment to the element: what it is given becomes one or zero.
                    value = code.after(following + 1)
                    code.change(value, value, "merge(1, 0, ", 0)
                    code.change(end := code.statement_end(value), end, ")", 2)
                else:
                    code.change(match.start(), match.start(), "(", 1)
                    code.change(closing + 1, closing + 1, " /= 0)", 1)
            edits.append((first, last, code.lines()))
    return _apply(lines, edits)


class _Uses:
    """What one statement of a loop's body names: scalars it sets, loop variables, free names, and array elements."""

    def __init__(self, statement: Base, names: _Names):
        self.assigned: set[str] = set()
        self.counted: set[str] = set()
        self.free: set[str] = set()
        self.written: set[str] = set()
        # Each reference of an array: its subscripts' texts, or None for a use of the whole array.
        self.references: dict[str, list[list[str] | None]] = {}
        self.leaves = False
        self.names = names
        self._visit(statement, frozenset(), False)

    def _visit(
        self, node: object, bound: frozenset[str], counted: bool
    ) -> None:
        kind = kind_of(node)
        if node is None or isinstance(node, str):
            return
        if isinstance(node, (list, tuple)):
            for item in node:
                self._visit(item, bound, counted)
            return
        if (
            getattr(node, "item", None) is not None
            and kind not in _PLAIN
            and kind != "Comment"
        ):
            raise _Unchanged("a statement of another kind")
        if kind == "Comment":
            return
        if kind == "Block_Nonlabel_Do_Construct":
            control = _control(node)
            if control is None:
                raise _Unchanged("a loop that does not count")
            for item in control[1]:
                self._visit(item, bound, counted)
            self.counted.add(control[0])
            for item in _body(node):
                self._visit(item, bound | {control[0]}, True)
        elif kind in {"Exit_Stmt", "Cycle_Stmt"}:
            self.leaves |= not counted or node.items[1] is not None
        elif kind == "Assignment_Stmt":
            target = node.items[0]
            if kind_of(target) == "Name":
                name = str(target).lower()
                if self.names.rank(name):
                    self.written.add(name)
                    self.references.setdefault(name, []).append(None)
                else:
                    self.assigned.add(name)
                    self.free.add(name)
            elif kind_of(target) == "Part_Ref" and self.names.rank(
                str(target.items[0])
            ):
                self.written.add(str(target.items[0]).lower())
                self._visit(target, bound, counted)
            else:
                raise _Unchanged(
                    "an assignment to more than a variable or an element"
                )
            self._visit(node.items[2], bound, counted)
        elif kind == "Name":
            name = str(node).lower()
            if self.names.rank(name):
                self.references.setdefault(name, []).append(None)
            elif name not in bound:
                self.free.add(name)
        elif kind == "Part_Ref":
            name = str(node.items[0]).lower()
            if not self.names.rank(name):
                raise _Unchanged("a function is called")
            self.references.setdefault(name, []).append(
                [normalized(item) for item in _subscripts(node)]
            )
            self._visit(node.items[1], bound, counted)
        elif (
            kind == "Intrinsic_Function_Reference"
            and str(node.items[0]).lower() in _INQUIRIES
        ):
            # The bounds of an array are no values of its elements.
            arguments = list(getattr(node.items[1], "items", ()))
            self._visit(
                arguments[1:]
                if arguments and kind_of(arguments[0]) == "Name"
                else arguments,
                bound,
                counted,
            )
        elif kind in {
            "Data_Ref",
            "Function_Reference",
            "Structure_Constructor",
            "Array_Constructor",
        }:
            raise _Unchanged("more than variables and elements")
        else:
            children = getattr(node, "items", None)
            self._visit(
                children
                if children is not None
                else getattr(node, "content", ()),
                bound,
                counted,
            )


def _together(first: _Uses, second: _Uses, carried: Sequence[str]) -> bool:
    """Whether two statements of a body must stay in one run of the loops around them."""
    scalars = lambda uses: uses.assigned | uses.counted  # noqa: E731
    if scalars(first) & second.free or scalars(second) & first.free:
        return True
    for name in (
        (first.written | second.written)
        & first.references.keys()
        & second.references.keys()
    ):
        references = first.references[name] + second.references[name]
        if any(reference is None for reference in references):
            return True
        # An element belongs to one iteration where a dimension of every reference holds each loop's variable.
        for variable in carried:
            if not any(
                all(
                    len(reference) > axis and reference[axis] == variable
                    for reference in references
                    if reference is not None
                )
                for axis in range(
                    max(len(reference) for reference in references if reference)
                )
            ):
                return True
    return False


def _invariant(node: object, names: _Names, changed: Collection[str]) -> bool:
    """Whether a condition has one value while a nest runs: scalars the nest gives no value, and constants.

    Whether an optional argument is there is such a value too. An element
    of an array or a function may give another in each iteration.
    """
    kind = kind_of(node)
    if (
        node is None
        or isinstance(node, str)
        or kind.endswith("_Literal_Constant")
        or kind.startswith("Signed_")
    ):
        return True
    if isinstance(node, (list, tuple)):
        return all(_invariant(item, names, changed) for item in node)
    if kind == "Name":
        try:
            return (
                not names.rank(str(node)) and str(node).lower() not in changed
            )
        except _Unchanged:
            return False
    if kind == "Intrinsic_Function_Reference":
        return str(node.items[0]).lower() == "present"
    if kind in {
        "Part_Ref",
        "Data_Ref",
        "Function_Reference",
        "Structure_Constructor",
        "Array_Constructor",
    }:
        return False
    return _invariant(getattr(node, "items", ()), names, changed)


def _condition(
    statement: Base, lines: Sequence[str]
) -> tuple[Base, int, int] | None:
    """The condition of an IF construct of one branch, and the lines of its IF and END IF statements."""
    if kind_of(statement) != "If_Construct":
        return None
    parts = [item for item in statement.content if kind_of(item) != "Comment"]
    if (
        kind_of(parts[0]) != "If_Then_Stmt"
        or kind_of(parts[-1]) != "End_If_Stmt"
        or any(kind_of(item) in {"Else_If_Stmt", "Else_Stmt"} for item in parts)
        or not _own_line(lines, parts[0])
        or not _own_line(lines, parts[-1])
    ):
        return None
    return parts[0].items[0], line_span(parts[0])[0], line_span(parts[-1])[0]


def _split(text: str, plans: dict[str, _Plan], modules: _Modules) -> str:
    """Give the statements of the innermost carrying loop the loops each for itself, where that changes nothing.

    A statement that then stands alone in the loops under a condition that
    stays the same while they run takes the condition outside them.
    """
    lines = text.splitlines(keepends=True)
    edits: list[tuple[int, int, list[str]]] = []
    for scope, execution in _selected(parse_fortran(text), plans):
        plan = plans[scope.qualified]
        names = _Names(scope, modules)
        for loop, depth in zip(
            _nests(execution, plan, lines), plan.depths, strict=True
        ):
            chain = _chain(loop, depth)
            statements = _body(chain[-1])
            carried = [
                control[0]
                for level in chain
                if (control := _control(level)) is not None
            ]
            if not statements:
                continue
            try:
                uses = [_Uses(statement, names) for statement in statements]
            except _Unchanged:
                continue
            if any(
                item.leaves or (item.assigned | item.counted) & set(carried)
                for item in uses
            ):
                continue
            cut = [True] * len(statements)
            for one in range(len(statements)):
                for other in range(one + 1, len(statements)):
                    if _together(uses[one], uses[other], carried):
                        cut[one + 1 : other + 1] = [False] * (other - one)
            starts = [index for index in range(len(statements)) if cut[index]]
            changed = _changed((loop,), names)
            # The statements that stand alone under a condition the loops do not change.
            outside = {
                start: found
                for position, start in enumerate(starts)
                if (
                    starts[position + 1]
                    if position + 1 < len(starts)
                    else len(statements)
                )
                == start + 1
                and (found := _condition(statements[start], lines)) is not None
                and _invariant(found[0], names, changed)
            }
            if len(starts) < 2 and not outside:
                continue
            openings = [
                line_span(
                    next(
                        item
                        for item in level.content
                        if kind_of(item) == "Nonlabel_Do_Stmt"
                    )
                )[0]
                for level in chain
            ]
            closings = [
                line_span(
                    next(
                        item
                        for item in level.content
                        if kind_of(item) == "End_Do_Stmt"
                    )
                )[0]
                for level in chain
            ]
            first, last = line_span(loop)
            # What stands between the loops' opening lines stays with the first run, what stands before their
            # closing lines with the last.
            head = lines[first - 1 : line_span(statements[0])[0] - 1]
            tail = lines[closings[-1] - 1 : last]
            bare_head = [lines[line - 1] for line in openings]
            bare_tail = [lines[line - 1] for line in reversed(closings)]
            replacement: list[str] = []
            for position, start in enumerate(starts):
                stop = (
                    starts[position + 1]
                    if position + 1 < len(starts)
                    else len(statements)
                )
                # Comments ahead of a statement go with it.
                begin = (
                    line_span(statements[start - 1])[1] + 1
                    if position
                    else line_span(statements[0])[0]
                )
                end = (
                    line_span(statements[stop - 1])[1]
                    if stop < len(statements)
                    else closings[-1] - 1
                )
                opening = head if position == 0 else bare_head
                closing = tail if stop == len(statements) else bare_tail
                if start in outside:
                    _found, then, endif = outside[start]
                    replacement += (
                        lines[begin - 1 : then]
                        + opening
                        + lines[then : endif - 1]
                        + closing
                        + lines[endif - 1 : end]
                    )
                else:
                    replacement += opening + lines[begin - 1 : end] + closing
            edits.append((first, last, replacement))
    return _apply(lines, edits)


def expand_private_arrays(
    text: str, procedures: Iterable[str], sources: Sequence[str] = ()
) -> tuple[str, list[PrivateArrayRecord]]:
    """Expand the private arrays of run-time size in the selected procedures of one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection;
    ``sources`` are the texts of the project's other sources, where names
    that reach a procedure through USE statements are declared. Returns the
    new text and the records of its arrays: ``procedure`` and ``array``, and
    either, for each loop nest, the nest's ``line`` with ``expanded`` and the
    number of ``loops`` it was expanded over, or the ``reason`` the array
    stays as it is.
    """
    patterns = [pattern.lower() for pattern in procedures]
    if _PRIVATE.search(text) is None or not holds_selected(text, patterns):
        return text, []
    modules = _Modules(text, sources)
    refused: dict[str, dict[str, str]] = {}
    while True:
        try:
            extended, plans, records = _extend(text, patterns, modules, refused)
            if plans:
                extended = _split(
                    _integers(_lowered(extended, plans, modules), plans),
                    plans,
                    modules,
                )
            break
        except _Refused as refusal:
            refused.setdefault(refusal.procedure, {})[refusal.array] = (
                refusal.reason
            )
    kept: list[PrivateArrayRecord] = [
        {"procedure": procedure, "array": array, "reason": reason}
        for procedure, arrays in sorted(refused.items())
        for array, reason in sorted(arrays.items())
    ]
    return extended, [*records, *kept]
