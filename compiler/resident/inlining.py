"""Replace calls to a small procedure by its statements, so that its loop nests join the caller's.

A procedure that is called several times in a row with different arrays, such
as a halo update per field, gives one group of entries per call. Its nests
touch different arrays in each call and could run in the same launches, but
entries are formed per procedure. With the calls replaced by the procedure's
statements the nests stand next to each other in the caller, where the usual
grouping and the dependence proof decide what runs together.

The replacement is exact text substitution, so it is made only where that is
the whole story of the call:

* caller and callee are procedures of the same module, or the callee is an
  internal procedure of the caller, and the callee has no USE statements,
  internal procedures, RETURN or labelled statements;
* the callee declares only its dummies and scalar locals without attributes;
* each array dummy gets a whole array whose declared bounds in the caller are
  those of the dummy, so every subscript means the same element; or, where
  the dummy takes its shape from the actual argument, a whole array or its
  lines, such as ``u(:,j,k)``: each subscript is then written as the element
  of the array it stands for;
* each scalar dummy is INTENT(IN), is not assigned, and gets a name, a
  constant or an expression that the callee's statements do not change.

The callee's OpenMP directives are dropped as those of the caller are, with
their reduction clauses kept as ``!$fort reduction`` lines. A constant actual
argument decides the callee's branches on that dummy, which
are folded. A local that is assigned once, at the top of what remains, from
values the statements do not change is replaced by that value, so no scalar
assignment separates the nests. Other locals get names of their own in the
caller.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from types import MappingProxyType
from typing import TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of
from compiler.resident.procedures import (
    Code,
    Declaration,
    Procedure,
    declarations_end,
    declarations_of,
    heading_of,
    holds_selected,
    line_span,
    names_in,
    procedures_of,
    renamed_lines,
)

from .anchors import _strip_inline_comment
from .configure import serialize_openmp
from .specialize import _Conditions, _fold

_LITERAL = re.compile(r"[+-]?\d+\Z")
_NO_CONSTANTS: Mapping[str, int] = MappingProxyType({})
_NO_INTEGERS: Mapping[str, str] = MappingProxyType({})


class _CallPlace(TypedDict):
    """A call to a callee: the procedures and the line of the call."""

    caller: str
    callee: str
    line: int


class KeptCall(_CallPlace):
    """A call that stays, and why."""

    reason: str


class InlinedCall(_CallPlace):
    """A call replaced by the callee's statements."""

    inlined: bool


InlineRecord = KeptCall | InlinedCall


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


class _Callee:
    """What a procedure looks like to a caller that takes its statements; ``reason`` says why it cannot."""

    scope: Procedure
    reason: str | None
    dummies: list[str]
    declared: dict[str, Declaration]
    visible: dict[str, Declaration]
    assigned: set[str]
    passed: set[str]
    locals: dict[str, str]
    execution: Base | None

    def __init__(self, scope: Procedure):
        self.scope, self.reason = scope, None
        # What a procedure that cannot be taken in has: no dummies, declarations, changes or locals.
        (
            self.dummies,
            self.declared,
            self.visible,
            self.assigned,
            self.passed,
            self.locals,
        ) = (
            [],
            {},
            {},
            set(),
            set(),
            {},
        )
        node = scope.node
        statement = part_of(node, "Subroutine_Stmt")
        self.execution = part_of(node, "Execution_Part")
        if statement is None or self.execution is None:
            self.reason = "it is not a subroutine with statements"
            return
        self.dummies = [
            str(item).lower()
            for item in getattr(statement.items[2], "items", ())
        ]
        self.declared = declarations_of(node)
        # What its names stand for: its own declarations, then those of its hosts, the innermost first.
        self.visible = {}
        for host in (*reversed(scope.hosts), node):
            self.visible.update(declarations_of(host))
        specification = part_of(node, "Specification_Part")
        kinds = {
            kind_of(item)
            for item in (
                specification.content if specification is not None else ()
            )
        }
        if part_of(node, "Internal_Subprogram_Part") is not None or kinds - {
            "Type_Declaration_Stmt",
            "Comment",
            "Implicit_Part",
        }:
            self.reason = "it has more than declarations and statements"
            return
        for name, (
            _dtype,
            attributes,
            bounds,
            initialized,
        ) in self.declared.items():
            if name in self.dummies:
                if bounds is None and "intent(in)" not in normalized(
                    attributes
                ):
                    self.reason = (
                        f"its scalar argument {name} is not INTENT(IN)"
                    )
            elif (
                bounds is not None
                or initialized
                or attributes.replace(",", "").strip()
            ):
                self.reason = f"its local {name} is more than a plain scalar"
        if set(self.dummies) - set(self.declared):
            self.reason = "it does not declare all its arguments"
        assigned: set[str] = set()
        passed: set[str] = set()
        for item in walk(self.execution):
            kind = kind_of(item)
            if kind in {"Return_Stmt", "Stop_Stmt", "Goto_Stmt"}:
                self.reason = (
                    "it has a "
                    + kind.removesuffix("_Stmt").upper()
                    + " statement"
                )
            if (
                kind in {"Cycle_Stmt", "Exit_Stmt"}
                and item.items[1] is not None
            ):
                # One without a name goes on in a loop of the callee's own, wherever its statements stand.
                self.reason = (
                    "it has a "
                    + kind.removesuffix("_Stmt").upper()
                    + " statement that names a loop"
                )
            if getattr(getattr(item, "item", None), "label", None) is not None:
                self.reason = "it has a labelled statement"
            if kind == "Assignment_Stmt" and kind_of(item.items[0]) == "Name":
                assigned.add(str(item.items[0]).lower())
            if (
                kind == "Nonlabel_Do_Stmt"
                and item.items[1] is not None
                and item.items[1].items[1] is not None
            ):
                assigned.add(str(item.items[1].items[1][0]).lower())
            if kind == "Call_Stmt":
                # What a call changes is not visible here; the arguments could be the dummies.
                passed.update(names_in(item.items[1]))
        assigned |= passed
        self.assigned, self.passed = assigned, passed
        scalar_dummies = {
            name
            for name in self.dummies
            if self.declared.get(name, (None, None, None))[2] is None
        }
        if self.reason is None and scalar_dummies & assigned:
            self.reason = "it changes a scalar argument"
        self.locals = {
            name: dtype
            for name, (dtype, _a, _b, _i) in self.declared.items()
            if name not in self.dummies
        }


@dataclass
class _Placed:
    """Where the elements of an array dummy are: in ``base``, at its ``subscripts``.

    A subscript is the text the call gives, or None for a dimension that the
    dummy runs over; ``lowers`` holds, for each of those, the lower bound of
    the dummy and of the array there.
    """

    base: str
    subscripts: list[str | None]
    lowers: list[tuple[str, str]]


def _top_level(text: str, separator: str) -> list[tuple[int, int]]:
    """The places of the parts of ``text`` that ``separator`` divides outside parentheses."""
    parts: list[tuple[int, int]] = []
    depth = start = 0
    for place, character in enumerate(text):
        depth += (character in "([") - (character in ")]")
        if character == separator and depth == 0:
            parts.append((start, place))
            start = place + 1
    return [*parts, (start, len(text))]


def _lower_bounds(
    name: str, declaration: Declaration, assumed: bool = False
) -> list[str] | None:
    """The lower bound of each dimension of a declared array; with ``assumed``, None unless every extent is the actual's."""
    _dtype, attributes, bounds, _initialized = declaration
    if bounds is None:
        return None
    lowers: list[str] = []
    for axis, (first, last) in enumerate(_top_level(bounds, ","), 1):
        colons = _top_level(bounds[first:last], ":")
        if len(colons) > 2 or (
            assumed
            and (len(colons) != 2 or bounds[colons[1][0] + first : last])
        ):
            return None
        lower = (
            bounds[first:last][colons[0][0] : colons[0][1]]
            if len(colons) == 2
            else ""
        )
        if (
            not lower
            and len(colons) == 2
            and not assumed
            and re.search(r"\b(allocatable|pointer)\b", attributes)
        ):
            lower = f"lbound({name},{axis})"
        lowers.append(lower or "1")
    return lowers


def _placed(
    dummy: str,
    actual: Base,
    callee: _Callee,
    declared: Mapping[str, Declaration],
) -> _Placed | str:
    """Where a dummy that takes its shape from ``actual`` has its elements, or why the call cannot say."""
    value = " ".join(str(actual).split())
    refusal = (
        f"{value} is not a whole array declared with the bounds of {dummy}"
    )
    lowers = _lower_bounds(dummy, callee.declared[dummy], assumed=True)
    kind = kind_of(actual)
    if lowers is None or kind not in {"Name", "Part_Ref"}:
        return refusal
    base = str(actual if kind == "Name" else actual.items[0])
    mine = declared.get(base.lower())
    own = _lower_bounds(base, mine) if mine is not None else None
    if own is None:
        return refusal
    subscripts: list[str | None] = [None] * len(own)
    if kind == "Part_Ref":
        given = (
            list(getattr(actual.items[1], "items", (actual.items[1],)))
            if kind_of(actual.items[1]) == "Section_Subscript_List"
            else [actual.items[1]]
        )
        if len(given) != len(own):
            return refusal
        for axis, item in enumerate(given):
            if kind_of(item) == "Subscript_Triplet":
                if any(part is not None for part in item.items):
                    return f"{value} is less than whole lines of {base}"
            elif any(
                (found := declared.get(name)) is not None
                and found[2] is not None
                for name in names_in(item)
            ):
                return f"a subscript of {value} names an array"
            elif set(names_in(item)) & callee.assigned:
                return f"the statements change what the argument {value} names"
            else:
                subscripts[axis] = " ".join(str(item).split())
    slots = [axis for axis, item in enumerate(subscripts) if item is None]
    if len(slots) != len(lowers):
        return refusal
    return _Placed(
        base,
        subscripts,
        [(lower, own[axis]) for lower, axis in zip(lowers, slots, strict=True)],
    )


def _resubscripted(
    lines: Sequence[str], sections: Mapping[str, _Placed]
) -> list[str] | str:
    """The statements with each reference to an array dummy written as the elements it stands for.

    Returns the reason instead where a reference asks for the dummy's own
    bounds, which the array it stands for does not have.
    """
    code = Code(lines)
    for dummy, placed in sections.items():
        whole = (
            placed.base
            + "("
            + ", ".join(item or ":" for item in placed.subscripts)
            + ")"
        )
        for match in re.finditer(
            rf"(?i)(?<![\w%]){re.escape(dummy)}(?!\w)", code.masked
        ):
            following = code.after(match.end())
            if code.masked[following : following + 1] != "(":
                asked = re.search(
                    r"(?i)(?<![\w%])(\w+)\s*\(\s*$",
                    code.masked[: match.start()],
                )
                if asked is not None and asked.group(1).lower() in {
                    "lbound",
                    "ubound",
                }:
                    return f"the bounds of {dummy} are asked for"
                code.change(match.start(), match.end(), whole)
                continue
            closing = code.closing(following)
            given = [
                (first + following + 1, last + following + 1)
                for first, last in _top_level(
                    code.masked[following + 1 : closing], ","
                )
            ]
            if len(given) != len(placed.lowers):
                return f"{dummy} is not given a subscript for each dimension"
            code.change(match.start(), match.end(), placed.base)
            for (first, last), (lower, there) in zip(
                given, placed.lowers, strict=True
            ):
                if normalized(lower) == normalized(there):
                    continue
                # Each bound of a section, and the subscript of an element, moves with the lower bound.
                for start, stop in _top_level(code.masked[first:last], ":")[:2]:
                    if code.masked[first + start : first + stop].strip():
                        end = (
                            first
                            + start
                            + len(
                                code.masked[
                                    first + start : first + stop
                                ].rstrip()
                            )
                        )
                        code.change(end, end, f" - ({lower}) + ({there})")
            # The subscripts the call gives stand where the array has them.
            order, position = 0, 0
            for item in placed.subscripts:
                if item is None:
                    position += 1
                    continue
                order += 1
                if position < len(given):
                    code.change(
                        given[position][0],
                        given[position][0],
                        item + ", ",
                        order - len(placed.subscripts),
                    )
                else:
                    code.change(closing, closing, ", " + item, order)
    return code.lines()


def _converts_nothing(
    value: str,
    callee: _Callee,
    dtype: str,
    integers: Mapping[str, str],
    constants: Mapping[str, int],
) -> bool:
    """Whether assigning ``value`` to an integer local of type ``dtype`` leaves it as it is.

    It does when ``value`` is integer literals and scalars of the local's own
    type under + - * / and parentheses: substituted for the local, it then has
    the local's value. A name is the callee's or its hosts', else one of the
    module variables ``integers`` (see ``integer_variables``), else a named
    constant of ``constants`` for a default integer. A real, a call, an
    element or another kind would lose the conversion of the assignment.
    """
    wanted = normalized(dtype)
    if not wanted.startswith("integer"):
        return False
    for token in re.findall(r"[a-z_]\w*\s*\(?|\d\w*|\S", value.lower()):
        if token[0].isdigit():
            if not token.isdigit():
                return False
        elif token[0].isalpha() or token[0] == "_":
            declared = callee.visible.get(token)
            if declared is not None:
                if declared[2] is not None or normalized(declared[0]) != wanted:
                    return False
            elif integers.get(token) != wanted and not (
                token in constants and wanted == "integer"
            ):
                return False
        elif token not in "+-*/()":
            return False
    return True


def _substituted(
    lines: Sequence[str],
    callee: _Callee,
    indent: str,
    integers: Mapping[str, str],
    constants: Mapping[str, int],
) -> tuple[list[str], set[str]]:
    """Replace locals that are assigned once, at the top, from values the statements leave alone."""
    code = [_strip_inline_comment(line.rstrip("\n"))[0] for line in lines]
    base = min(
        (len(line) - len(line.lstrip()) for line in code if line.strip()),
        default=0,
    )
    replaced: dict[str, str] = {}
    kept: list[str] = []
    depth = 0
    for index, line in enumerate(code):
        # Only a statement outside every construct runs each time; folding leaves branch bodies indented.
        statement = line.strip().lower()
        closes = bool(
            re.match(r"end\s*(if|do|select|block|where|associate)\b", statement)
        )
        opens = bool(
            re.match(
                r"(\w+\s*:\s*)?(do\b|select\b|block\b|associate\b|where\s*\(.*\)\s*$)",
                statement,
            )
            or re.match(r"(\w+\s*:\s*)?if\s*\(.*\)\s*then$", statement)
        )
        depth -= closes
        match = re.match(r"\s*([A-Za-z]\w*)\s*=(?!=)\s*(.+?)\s*$", line)
        name = match.group(1).lower() if match else None
        if (
            match
            and depth == 0
            and name in callee.locals
            and name not in callee.passed
            and _converts_nothing(
                match.group(2), callee, callee.locals[name], integers, constants
            )
            and sum(
                bool(
                    re.search(
                        rf"(?i)(?<![\w%]){re.escape(name)}\s*=(?!=)", other
                    )
                )
                for other in code
            )
            == 1
            and not any(
                re.search(rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)", other)
                for other in code[:index]
            )
            and not {
                item.lower()
                for item in re.findall(r"[A-Za-z]\w*", match.group(2))
            }
            & callee.assigned
        ):
            value = match.group(2)
            replaced[name] = (
                value if re.fullmatch(r"\w+", value) else f"({value})"
            )
        else:
            kept.append(lines[index])
        depth += opens
    kept = renamed_lines(kept, replaced)
    return [
        indent + line[base:] if line.strip() else line for line in kept
    ], set(replaced)


def inline_calls(
    text: str,
    callers: Iterable[str],
    callees: Iterable[str],
    constants: Mapping[str, int] = _NO_CONSTANTS,
    integers: Mapping[str, str] = _NO_INTEGERS,
) -> tuple[str, list[InlineRecord]]:
    """Replace calls to ``callees`` in the procedures matching ``callers`` by the callees' statements.

    Both are ``module::name`` values or globs of them. ``constants``
    maps named integer constants to their values, for folding the branches a
    constant argument decides; ``integers`` gives the types of the integer
    variables of modules (see ``integer_variables``), for taking a local's
    value in its place. Returns the new text and one record per call:
    ``caller``, ``callee``, ``line`` and either ``inlined`` or the ``reason``
    the call stays.
    """
    wanted = {name.lower() for name in callees}
    if not holds_selected(text, wanted):
        return text, []
    lines = text.splitlines(keepends=True)
    tree = parse_fortran(text)
    scopes = list(procedures_of(tree))
    available = {
        scope.qualified: _Callee(scope)
        for scope in scopes
        if any(fnmatchcase(scope.qualified, pattern) for pattern in wanted)
    }
    patterns = [pattern.lower() for pattern in callers]
    edits: list[tuple[int, int, list[str]]] = []
    records: list[InlineRecord] = []
    number = 0
    for scope in scopes:
        if (
            not any(
                fnmatchcase(scope.qualified, pattern) for pattern in patterns
            )
            or scope.qualified in available
        ):
            continue
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        # A name is that of the innermost procedure that declares it: an internal procedure of the caller, of
        # one of its hosts, or a procedure of the module.
        parts = scope.qualified.split("::")
        hosts = ["::".join(parts[:count]) for count in range(len(parts), 0, -1)]
        # A module's own arrays are whole arrays too; the caller's declarations come first.
        declared: dict[str, Declaration] = {}
        for host in (*reversed(scope.hosts), scope.node):
            declared.update(declarations_of(host))
        added: list[str] = []
        for call in walk(execution):
            if kind_of(call) != "Call_Stmt":
                continue
            callee = next(
                (
                    found
                    for host in hosts
                    if (
                        found := available.get(
                            host + "::" + str(call.items[0]).lower()
                        )
                    )
                    is not None
                ),
                None,
            )
            if callee is None:
                continue
            first, last = line_span(call)
            record: _CallPlace = {
                "caller": scope.qualified,
                "callee": callee.scope.qualified,
                "line": first,
            }
            arguments = (
                list(getattr(call.items[1], "items", ()))
                if call.items[1] is not None
                else []
            )
            reason = callee.reason
            if reason is None and (
                not re.match(r"(?i)\s*call\b", lines[first - 1])
                or _strip_inline_comment(lines[last - 1].rstrip("\n"))[
                    0
                ].rstrip()[-1:]
                != ")"
            ):
                reason = "the call is not a statement of its own"
            if reason is None and (
                len(arguments) != len(callee.dummies)
                or any(kind_of(item) == "Actual_Arg_Spec" for item in arguments)
            ):
                reason = "the arguments are not all given, by position"
            mapping: dict[str, str] = {}
            sections: dict[str, _Placed] = {}
            facts: list[str] = []
            for dummy, actual in zip(callee.dummies, arguments, strict=False):
                if reason is not None:
                    break
                bounds = callee.declared[dummy][2]
                value = " ".join(str(actual).split())
                if bounds is not None:
                    mine = declared.get(value.lower())
                    if (
                        kind_of(actual) == "Name"
                        and mine is not None
                        and mine[2] == bounds
                    ):
                        mapping[dummy] = value
                        continue
                    placed = _placed(dummy, actual, callee, declared)
                    if isinstance(placed, str):
                        reason = placed
                    elif kind_of(actual) == "Name" and all(
                        normalized(lower) == normalized(there)
                        for lower, there in placed.lowers
                    ):
                        # The whole array, with the dummy's lower bounds: every reference means the same.
                        mapping[dummy] = value
                    else:
                        sections[dummy] = placed
                elif {name for name in names_in(actual)} & callee.assigned:
                    reason = (
                        f"the statements change what the argument {value} names"
                    )
                else:
                    mapping[dummy] = (
                        value
                        if re.fullmatch(r"[\w.+-]+", value)
                        else f"({value})"
                    )
                    if _LITERAL.match(value):
                        facts.append(f"{dummy} == {value}")
            if reason is not None:
                records.append({**record, "reason": reason})
                continue
            number += 1
            body = list(callee.execution.content)
            if facts:
                shadowed = {
                    var
                    for var, (
                        _dtype,
                        attrs,
                        _bounds,
                        _init,
                    ) in callee.visible.items()
                    if "parameter" not in attrs
                }
                scoped_constants = {
                    k: v for k, v in constants.items() if k not in shadowed
                }
                body_lines = _fold(
                    body, lines, _Conditions(facts, scoped_constants), [0]
                )
            else:
                start, stop = line_span(callee.execution)
                body_lines = lines[start - 1 : stop]
            indent = lines[first - 1][
                : len(lines[first - 1]) - len(lines[first - 1].lstrip())
            ]
            # The caller is a selected procedure: what it takes in runs serially like its own statements.
            body_lines = list(body_lines)
            serialize_openmp(body_lines, 0, len(body_lines))
            body_lines, gone = _substituted(
                body_lines, callee, indent, integers, constants
            )
            fresh = {
                name: f"fort_inl{number}_{name}"
                for name in callee.locals
                if name not in gone
            }
            used = {
                name
                for name in fresh
                if any(
                    re.search(rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)", line)
                    for line in body_lines
                )
            }
            body_lines = renamed_lines(
                body_lines, {**{name: fresh[name] for name in used}, **mapping}
            )
            if sections:
                # After the names of the callee are those of the caller: the call's subscripts are the caller's.
                rewritten = _resubscripted(body_lines, sections)
                if isinstance(rewritten, str):
                    number -= 1
                    records.append({**record, "reason": rewritten})
                    continue
                body_lines = rewritten
            added += [
                f"{callee.locals[name]} :: {fresh[name]}"
                for name in sorted(used)
            ]
            edits.append((first, last, body_lines))
            records.append({**record, "inlined": True})
        if added:
            heading = line_span(heading_of(scope.node))[1]
            after = declarations_end(scope.node)
            margin = " " * (
                len(lines[heading - 1]) - len(lines[heading - 1].lstrip()) + 2
            )
            edits.append(
                (after + 1, after, [margin + item + "\n" for item in added])
            )
    for first, last, replacement in sorted(
        edits, key=lambda edit: (edit[0], edit[1]), reverse=True
    ):
        lines[first - 1 : last] = replacement
    return "".join(lines), records
