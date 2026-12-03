"""Replace calls to a small procedure by its statements, so that its loop nests join the caller's.

A procedure that is called several times in a row with different arrays, such
as a halo update per field, gives one group of entries per call. Its nests
touch different arrays in each call and could run in the same launches, but
entries are formed per procedure. With the calls replaced by the procedure's
statements the nests stand next to each other in the caller, where the usual
grouping and the dependence proof decide what runs together.

The calls replaced are those to the procedures a description names and,
named or not, those that keep their nest on the host: a call in a counted
loop to an internal procedure of the caller, or of its host, with an argument
that an entry cannot pass on, as its calls pass whole arrays only:

* a section of an array, such as ``u(:,j,k)``, for a dummy that takes its
  shape from it;
* an array of the caller's whose size the run decides and which a loop around
  the call makes private. An entry has no such array of its own; with
  elements for each iteration (see ``compiler.resident.private_arrays``), the
  array is a section of the larger one.

With the procedure's statements in place of the call, the arrays are read and
written element by element. Any other call stays a call, which an entry takes
in as it stands.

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
from types import MappingProxyType
from typing import NamedTuple, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ancestors,
    children_of,
    kind_of,
    part_of,
    required_part,
    statement_of,
)
from compiler.resident.editing import (
    INTEGER_LITERAL,
    Code,
    Edit,
    Numbered,
    Prefix,
    called_before,
    code_of,
    comment_of,
    indent_of,
    name_pattern,
    renamed_lines,
    top_level_parts,
)
from compiler.resident.procedures import (
    Declaration,
    Loop,
    Procedure,
    Rewrite,
    Selected,
    called,
    declarations_of,
    do_variable,
    dummy_names,
    line_span,
    names_in,
    normalized,
    procedures_of,
    spaced,
    visible_declarations,
)
from compiler.scopes.segments import private_names

from .configure import serialize_openmp
from .names import Unchanged, subscripts_of
from .specialize import Conditions, Folder, visible_constants

_NO_CONSTANTS: Mapping[str, int] = MappingProxyType({})
_NO_INTEGERS: Mapping[str, str] = MappingProxyType({})
# A name in the bounds of an array: a variable, an inquiry or a named constant.
_BOUND_NAME = re.compile(r"(?i)(?<![\w%.])[a-z]\w*")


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
    free: set[str]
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
        self.free: set[str] = set()
        node = scope.node
        statement = part_of(node, "Subroutine_Stmt")
        self.execution = part_of(node, "Execution_Part")
        if statement is None or self.execution is None:
            self.reason = "it is not a subroutine with statements"
            return
        self.dummies = list(dummy_names(node))
        self.declared = declarations_of(node)
        # What its names stand for: its own declarations, then those of its hosts, the innermost first.
        self.visible = visible_declarations(scope)
        kinds = {
            kind_of(item)
            for item in children_of(part_of(node, "Specification_Part"))
        }
        if part_of(node, "Internal_Subprogram_Part") is not None or kinds - {
            "Type_Declaration_Stmt",
            "Comment",
            "Implicit_Part",
        }:
            self.reason = "it has more than declarations and statements"
            return
        for name, found in self.declared.items():
            if name in self.dummies:
                if found.bounds is None and "intent(in)" not in normalized(
                    found.attributes
                ):
                    self.reason = (
                        f"its scalar argument {name} is not INTENT(IN)"
                    )
            elif (
                found.bounds is not None
                or found.initialized
                or found.attributes.replace(",", "").strip()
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
                and (variable := do_variable(item)) is not None
            ):
                assigned.add(variable)
            if kind == "Call_Stmt":
                # What a call changes is not visible here; the arguments could be the dummies.
                passed.update(names_in(item.items[1]))
        assigned |= passed
        self.assigned, self.passed = assigned, passed
        scalar_dummies = {
            name
            for name in self.dummies
            if (found := self.declared.get(name)) is None
            or found.bounds is None
        }
        if self.reason is None and scalar_dummies & assigned:
            self.reason = "it changes a scalar argument"
        self.locals = {
            name: found.dtype
            for name, found in self.declared.items()
            if name not in self.dummies
        }
        # The names the statements take from where the callee stands: its module's, or its host's.
        self.free = (
            set(names_in(self.execution)) - set(self.dummies) - set(self.locals)
        )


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


def _lower_bounds(
    name: str, declaration: Declaration, assumed: bool = False
) -> list[str] | None:
    """The lower bound of each dimension of a declared array; with ``assumed``, None unless every extent is the actual's."""
    attributes, bounds = declaration.attributes, declaration.bounds
    if bounds is None:
        return None
    lowers: list[str] = []
    for axis, (first, last) in enumerate(top_level_parts(bounds, ","), 1):
        colons = top_level_parts(bounds[first:last], ":")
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
    declaration: Declaration,
) -> _Placed:
    """Where a dummy that takes its shape from ``actual`` has its elements; raises ``Unchanged`` where the call
    cannot say.

    ``declaration`` is the dummy's, with its bounds in the caller's names.
    """
    value = spaced(actual)
    refusal = (
        f"{value} is not a whole array declared with the bounds of {dummy}"
    )
    lowers = _lower_bounds(dummy, declaration, assumed=True)
    kind = kind_of(actual)
    if lowers is None or kind not in {"Name", "Part_Ref"}:
        raise Unchanged(refusal)
    base = str(actual if kind == "Name" else actual.items[0])
    mine = declared.get(base.lower())
    own = _lower_bounds(base, mine) if mine is not None else None
    if own is None:
        raise Unchanged(refusal)
    subscripts: list[str | None] = [None] * len(own)
    if kind == "Part_Ref":
        given = (
            list(getattr(actual.items[1], "items", (actual.items[1],)))
            if kind_of(actual.items[1]) == "Section_Subscript_List"
            else [actual.items[1]]
        )
        if len(given) != len(own):
            raise Unchanged(refusal)
        for axis, item in enumerate(given):
            if kind_of(item) == "Subscript_Triplet":
                if any(part is not None for part in item.items):
                    raise Unchanged(
                        f"{value} is less than whole lines of {base}"
                    )
            elif any(
                (found := declared.get(name)) is not None
                and found.bounds is not None
                for name in names_in(item)
            ):
                raise Unchanged(f"a subscript of {value} names an array")
            elif set(names_in(item)) & callee.assigned:
                raise Unchanged(
                    f"the statements change what the argument {value} names"
                )
            else:
                subscripts[axis] = spaced(item)
    slots = [axis for axis, item in enumerate(subscripts) if item is None]
    if len(slots) != len(lowers):
        raise Unchanged(refusal)
    return _Placed(
        base,
        subscripts,
        [(lower, own[axis]) for lower, axis in zip(lowers, slots, strict=True)],
    )


def _resubscripted(
    lines: Sequence[str], sections: Mapping[str, _Placed]
) -> list[str]:
    """The statements with each reference to an array dummy written as the elements it stands for.

    Raises ``Unchanged`` where a reference asks for the dummy's own bounds,
    which the array it stands for does not have.
    """
    code = Code(lines)
    for dummy, placed in sections.items():
        whole = (
            placed.base
            + "("
            + ", ".join(item or ":" for item in placed.subscripts)
            + ")"
        )
        for match in name_pattern(dummy).finditer(code.masked):
            following = code.after(match.end())
            if code.masked[following : following + 1] != "(":
                if called_before(code.masked, match.start()) in {
                    "lbound",
                    "ubound",
                }:
                    raise Unchanged(f"the bounds of {dummy} are asked for")
                code.change(match.start(), match.end(), whole)
                continue
            closing = code.closing(following)
            given = [
                (first + following + 1, last + following + 1)
                for first, last in top_level_parts(
                    code.masked[following + 1 : closing], ","
                )
            ]
            if len(given) != len(placed.lowers):
                raise Unchanged(
                    f"{dummy} is not given a subscript for each dimension"
                )
            code.change(match.start(), match.end(), placed.base)
            for (first, last), (lower, there) in zip(
                given, placed.lowers, strict=True
            ):
                if normalized(lower) == normalized(there):
                    continue
                # Each bound of a section, and the subscript of an element, moves with the lower bound.
                for start, stop in top_level_parts(
                    code.masked[first:last], ":"
                )[:2]:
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
                if (
                    declared.bounds is not None
                    or normalized(declared.dtype) != wanted
                ):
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
    code = [code_of(line) for line in lines]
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
                bool(name_pattern(name, r"\s*=(?!=)").search(other))
                for other in code
            )
            == 1
            and not any(
                name_pattern(name).search(other) for other in code[:index]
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


class _Arguments(NamedTuple):
    """What a call gives a callee.

    ``mapping`` is the text each dummy is written as, ``sections`` where
    the elements of a dummy are that takes its shape from its argument, and
    ``facts`` the conditions that hold of the scalar dummies which get an
    integer constant.
    """

    mapping: dict[str, str]
    sections: dict[str, _Placed]
    facts: list[str]


def _argument_text(value: str) -> str:
    """An actual argument as it may stand for its dummy in an expression."""
    return value if re.fullmatch(r"[\w.+-]+", value) else f"({value})"


def _arguments(
    arguments: Sequence[Base],
    callee: _Callee,
    declared: Mapping[str, Declaration],
) -> _Arguments:
    """What the arguments of a call are in the callee's statements; raises ``Unchanged`` where they cannot be.

    The bounds of an array dummy may name scalar dummies: they are read in the
    caller's names, with each scalar dummy as the call gives it.
    """
    given = _Arguments({}, {}, [])
    scalars = {
        dummy: _argument_text(spaced(actual))
        for dummy, actual in zip(callee.dummies, arguments, strict=False)
        if callee.declared[dummy].bounds is None
    }
    for dummy, actual in zip(callee.dummies, arguments, strict=False):
        declaration = callee.declared[dummy]
        if declaration.bounds is not None:
            declaration = declaration._replace(
                bounds=renamed_lines([declaration.bounds], scalars)[0].rstrip(
                    "\n"
                )
            )
        bounds = declaration.bounds
        value = spaced(actual)
        if bounds is not None:
            mine = declared.get(value.lower())
            if (
                kind_of(actual) == "Name"
                and mine is not None
                and normalized(mine.bounds or "") == normalized(bounds)
            ):
                given.mapping[dummy] = value
                continue
            placed = _placed(dummy, actual, callee, declared, declaration)
            if kind_of(actual) == "Name" and all(
                normalized(lower) == normalized(there)
                for lower, there in placed.lowers
            ):
                # The whole array, with the dummy's lower bounds: every reference means the same.
                given.mapping[dummy] = value
            else:
                given.sections[dummy] = placed
        elif set(names_in(actual)) & callee.assigned:
            raise Unchanged(
                f"the statements change what the argument {value} names"
            )
        else:
            given.mapping[dummy] = _argument_text(value)
            if INTEGER_LITERAL.match(value):
                given.facts.append(f"{dummy} == {value}")
    return given


class _Taken(NamedTuple):
    """The statements of a callee as a caller takes them in, and the declarations of the locals they keep."""

    lines: list[str]
    declarations: list[str]


def _statements(
    callee: _Callee,
    given: _Arguments,
    number: int,
    indent: str,
    lines: Sequence[str],
    constants: Mapping[str, int],
    integers: Mapping[str, str],
) -> _Taken:
    """The statements of a callee for one call, the ``number``-th taken in.

    Raises ``Unchanged``, or ValueError where what the call's constants
    decide cannot be folded away, where they cannot be written for it.
    """
    execution = required_part(callee.scope.node, "Execution_Part")
    if given.facts:
        folder = Folder(
            lines,
            Conditions(
                given.facts, visible_constants(constants, callee.visible)
            ),
        )
        body_lines = folder.fold(list(execution.content))
    else:
        start, stop = line_span(execution)
        body_lines = list(lines[start - 1 : stop])
    # The caller is a selected procedure: what it takes in runs serially like its own statements.
    serialize_openmp(body_lines, 0, len(body_lines))
    body_lines, gone = _substituted(
        body_lines, callee, indent, integers, constants
    )
    fresh = {
        name: f"{Prefix.INLINED}{number}_{name}"
        for name in callee.locals
        if name not in gone
    }
    used = {
        name
        for name in fresh
        if any(name_pattern(name).search(line) for line in body_lines)
    }
    body_lines = renamed_lines(
        body_lines, {**{name: fresh[name] for name in used}, **given.mapping}
    )
    if given.sections:
        # After the names of the callee are those of the caller: the call's subscripts are the caller's.
        body_lines = _resubscripted(body_lines, given.sections)
    return _Taken(
        body_lines,
        [f"{callee.locals[name]} :: {fresh[name]}" for name in sorted(used)],
    )


def _keeps_nest_on_host(
    call: Base,
    arguments: Sequence[Base],
    target: Procedure,
    scope: Procedure,
    lines: Sequence[str],
    constants: Mapping[str, int],
) -> bool:
    """Whether a call of ``scope`` keeps its nest on the host, so that it is replaced unasked.

    It does where it stands in a counted loop, calls an internal procedure of
    ``scope`` or of its host, and passes a section of an array for a dummy
    that takes its shape from it, or an array of ``scope``'s whose size the
    run decides and which a loop around the call makes private.
    """
    if (
        not target.hosts
        or kind_of(target.hosts[0]) == "Module"
        or target.node is scope.node
    ):
        return False
    loops = [
        loop for node in ancestors(call) if (loop := Loop.of(node)) is not None
    ]
    if not any(loop.variable is not None for loop in loops):
        return False
    private = {
        name
        for loop in loops
        for name in private_names(
            comment_of(lines[line_span(loop.statement)[1] - 1])
        )
    }
    dummies, own, caller_dummies = (
        declarations_of(target.node),
        declarations_of(scope.node),
        dummy_names(scope.node),
    )
    # A bound that names nothing but constants, which no variable of the caller's hides, is the source's.
    known = visible_constants(constants, visible_declarations(scope))
    for dummy, actual in zip(dummy_names(target.node), arguments, strict=False):
        kind = kind_of(actual)
        if (
            kind == "Part_Ref"
            and (declared := dummies.get(dummy)) is not None
            and _lower_bounds(dummy, declared, assumed=True) is not None
            and any(
                kind_of(item) == "Subscript_Triplet"
                for item in subscripts_of(actual)
            )
        ):
            return True
        name = str(actual).lower() if kind == "Name" else ""
        mine = (
            own.get(name)
            if name in private and name not in caller_dummies
            else None
        )
        if (
            mine is not None
            and mine.bounds is not None
            and not mine.attributes.replace(",", "").strip()
            and not mine.initialized
            and any(
                item.lower() not in known
                for item in _BOUND_NAME.findall(mine.bounds)
            )
        ):
            return True
    return False


def inline_calls(
    text: str,
    callers: Iterable[str],
    callees: Iterable[str],
    constants: Mapping[str, int] = _NO_CONSTANTS,
    integers: Mapping[str, str] = _NO_INTEGERS,
) -> tuple[str, list[InlineRecord]]:
    """Replace calls to ``callees`` in the procedures matching ``callers`` by the callees' statements.

    Both are ``module::name`` values or globs of them. A call that keeps its
    nest on the host is replaced too, named or not (see the module's
    description). ``constants`` maps named integer constants to their values,
    for folding the branches a constant argument decides and for telling the
    arrays of run-time size; ``integers`` gives the types of the integer
    variables of modules (see ``integer_variables``), for taking a local's
    value in its place. Returns the new text and one record per call:
    ``caller``, ``callee``, ``line`` and either ``inlined`` or the ``reason``
    the call stays.
    """
    inlined = Selected.of(callees)
    rewrite = Rewrite.of(text, callers)
    if rewrite is None:
        return text, []
    lines, edits = rewrite.lines, rewrite.edits
    procedures = {
        scope.qualified: scope for scope in procedures_of(rewrite.tree)
    }
    looked_at: dict[str, _Callee] = {}
    records: list[InlineRecord] = []
    numbers = Numbered(Prefix.INLINED)
    for scope, execution in rewrite.procedures():
        if scope.qualified in inlined:
            continue
        # A module's own arrays are whole arrays too; the caller's declarations come first.
        declared = visible_declarations(scope)
        added: list[str] = []
        for call in walk(execution):
            target = (
                called(scope, str(call.items[0]).lower(), procedures)
                if kind_of(call) == "Call_Stmt"
                else None
            )
            if target is None:
                continue
            arguments = (
                list(getattr(call.items[1], "items", ()))
                if call.items[1] is not None
                else []
            )
            if target.qualified not in inlined and not _keeps_nest_on_host(
                call, arguments, target, scope, lines, constants
            ):
                continue
            callee = looked_at.get(target.qualified)
            if callee is None:
                callee = looked_at[target.qualified] = _Callee(target)
            # A call in an IF statement stands on the lines of the IF statement.
            first, last = line_span(statement_of(call))
            record: _CallPlace = {
                "caller": scope.qualified,
                "callee": callee.scope.qualified,
                "line": first,
            }
            try:
                if callee.reason is not None:
                    raise Unchanged(callee.reason)
                if (
                    not re.match(r"(?i)\s*call\b", lines[first - 1])
                    or code_of(lines[last - 1]).rstrip()[-1:] != ")"
                ):
                    raise Unchanged("the call is not a statement of its own")
                if len(arguments) != len(callee.dummies) or any(
                    kind_of(item) == "Actual_Arg_Spec" for item in arguments
                ):
                    raise Unchanged(
                        "the arguments are not all given, by position"
                    )
                given = _arguments(arguments, callee, declared)
                # A name of the callee's module that the caller declares for itself would mean the caller's.
                captured = (
                    []
                    if any(host is scope.node for host in callee.scope.hosts)
                    else sorted(callee.free & set(declarations_of(scope.node)))
                )
                if captured:
                    raise Unchanged(f"the caller declares {captured[0]} itself")
                taken = _statements(
                    callee,
                    given,
                    numbers.next,
                    indent_of(lines[first - 1]),
                    lines,
                    constants,
                    integers,
                )
            except (Unchanged, ValueError) as reason:
                records.append({**record, "reason": str(reason)})
                continue
            numbers.take()
            added += taken.declarations
            edits.append(Edit(first, last, taken.lines))
            records.append({**record, "inlined": True})
        rewrite.declare(scope.node, added)
    return rewrite.result(), records
