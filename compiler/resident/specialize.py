"""A second version of a procedure's body for the case that declared conditions hold.

Branches on run-time configuration keep loop nests apart that one launch could
run together: each branch is its own entry, and the host decides between them
at every call. When the application can say which values its configuration has
while its fields stay on the device, the branches those values decide are
folded away in a copy of the body, and the nests that remain end up next to
each other. The original body stays for every other case::

    if (<the conditions>) then
      <body with the decided branches folded>
    else
      <original body>
    end if
"""

from __future__ import annotations

import operator
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    item_span,
    kind_of,
    parse_fortran,
    parser,
    part_of,
)
from compiler.resident.editing import (
    INTEGER_LITERAL,
    Edit,
    apply_edits,
    indent_of,
    shares_lines,
)
from compiler.resident.procedures import (
    LOOP,
    Declaration,
    TypeDeclaration,
    entity_name,
    normalized,
    procedures_of,
    spaced,
    visible_declarations,
)
from compiler.scopes.segments import statement_span

# A source that may declare a named constant.
_PARAMETER = re.compile(r"(?i)\bparameter\b")
# Every comparison of two known integers is decided, not only the equalities a condition may state.
_RELATIONS: dict[str, Callable[[int, int], bool]] = {
    "==": operator.eq,
    ".EQ.": operator.eq,
    "/=": operator.ne,
    ".NE.": operator.ne,
    "<": operator.lt,
    ".LT.": operator.lt,
    "<=": operator.le,
    ".LE.": operator.le,
    ">": operator.gt,
    ".GT.": operator.gt,
    ">=": operator.ge,
    ".GE.": operator.ge,
}


def integer_parameters(texts: Iterable[str]) -> dict[str, int]:
    """Integer named constants with one literal value throughout ``texts``, by lower-case name.

    A name that is given different values in different places is left out:
    without scoping, its value at a use is not known.
    """
    values: dict[str, int] = {}
    conflicting: set[str] = set()
    for text in texts:
        if not _PARAMETER.search(text):
            continue
        for statement in walk(
            parse_fortran(text), Fortran2003.Type_Declaration_Stmt
        ):
            declaration = TypeDeclaration.of(statement)
            if not declaration.dtype.lower().startswith(
                "integer"
            ) or "parameter" not in (
                attribute.lower() for attribute in declaration.attributes
            ):
                continue
            for entity in declaration.entities:
                value = (
                    ""
                    if entity.items[3] is None
                    else str(entity.items[3].items[1]).replace(" ", "")
                )
                if (
                    entity.items[1] is None
                    and INTEGER_LITERAL.match(value)
                    and values.setdefault(entity_name(entity), int(value))
                    != int(value)
                ):
                    conflicting.add(entity_name(entity))
    return {
        name: value for name, value in values.items() if name not in conflicting
    }


_SYMBOLS = {
    ".EQ.": "==",
    ".NE.": "/=",
    ".LT.": "<",
    ".LE.": "<=",
    ".GT.": ">",
    ".GE.": ">=",
}
_MIRRORED = {"==": "==", "/=": "/=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


class Decider(ABC):
    """What decides the conditions of the IF statements and constructs that a ``Folder`` folds."""

    @abstractmethod
    def atom(self, node: Base) -> bool | None:
        """True, False, or None when ``node`` is not decided; it is no ``.not.``, ``.and.`` or ``.or.`` of others."""

    def decide(self, node: Base) -> bool | None:
        """True, False, or None when ``node`` is not decided."""
        kind = kind_of(node)
        if kind == "Parenthesis":
            return self.decide(node.items[1])
        if kind == "And_Operand" and str(node.items[0]).upper() == ".NOT.":
            value = self.decide(node.items[1])
            return None if value is None else not value
        if kind in {"Or_Operand", "Equiv_Operand"} and str(
            node.items[1]
        ).upper() in {".AND.", ".OR."}:
            both = str(node.items[1]).upper() == ".AND."
            sides = [self.decide(node.items[0]), self.decide(node.items[2])]
            if (not both) in sides:
                return not both
            return both if sides == [both, both] else None
        return self.atom(node)


class Conditions(Decider):
    """What a set of conditions ``expression <relation> integer constant`` decides about other conditions.

    An equality gives the expression its value. Another relation bounds it:
    ``viscosity > 0`` decides ``viscosity <= 0``, for instance. A LOGICAL
    variable, or ``.not.`` one, gives the variable its value.
    """

    def __init__(self, conditions: Iterable[str], constants: Mapping[str, int]):
        parser()  # the expression classes exist once a parser has been created
        self.constants = constants
        self.known: dict[str, int] = {}
        self.bounds: dict[str, list[tuple[str, int]]] = {}
        self.names: set[str] = set()
        self.truths: dict[str, bool] = {}
        for text in conditions:
            node = Fortran2003.Expr(text)
            # A LOGICAL variable, or its negation, is a value of its own.
            negated = (
                kind_of(node) == "And_Operand"
                and str(node.items[0]).upper() == ".NOT."
            )
            variable = node.items[1] if negated else node
            if kind_of(variable) in {"Name", "Data_Ref"}:
                self.truths[normalized(variable)] = not negated
                self.names |= {
                    str(name).lower()
                    for name in walk(variable, Fortran2003.Name)
                }
                continue
            relation = (
                _SYMBOLS.get(str(node.items[1]).upper(), str(node.items[1]))
                if kind_of(node) == "Level_4_Expr"
                else None
            )
            if relation not in _MIRRORED or relation == "/=":
                raise ValueError(
                    "An assumed condition has the form <expression> <relation> <integer constant>: "
                    + text
                )
            value = self._value(node.items[2])
            if value is None:
                raise ValueError(
                    "The constant of an assumed condition has no known integer value: "
                    + text
                )
            key = normalized(node.items[0])
            if relation == "==":
                if self.known.setdefault(key, value) != value:
                    raise ValueError(
                        "Assumed conditions contradict each other: " + text
                    )
            else:
                self.bounds.setdefault(key, []).append((relation, value))
            self.names |= {
                str(name).lower()
                for name in walk(node.items[0], Fortran2003.Name)
            }

    def _implied(self, key: str, relation: str, value: int) -> bool | None:
        """Whether the bounds known for ``key`` make ``key <relation> value`` true or false; None if neither."""
        lower, upper = (None, False), (None, False)
        for bound, constant in self.bounds.get(key, ()):
            if bound in {">", ">="} and (
                lower[0] is None
                or constant > lower[0]
                or (constant == lower[0] and bound == ">")
            ):
                lower = (constant, bound == ">")
            if bound in {"<", "<="} and (
                upper[0] is None
                or constant < upper[0]
                or (constant == upper[0] and bound == "<")
            ):
                upper = (constant, bound == "<")
        above = lower[0] is not None and (
            lower[0] > value or (lower[0] == value and lower[1])
        )  # every x > value
        at_least = (
            lower[0] is not None and lower[0] >= value
        )  # every x >= value
        below = upper[0] is not None and (
            upper[0] < value or (upper[0] == value and upper[1])
        )  # every x < value
        at_most = upper[0] is not None and upper[0] <= value  # every x <= value
        truth = {
            ">": (above, at_most),
            ">=": (at_least, below),
            "<": (below, at_least),
            "<=": (at_most, above),
            "==": (False, above or below),
            "/=": (above or below, False),
        }[relation]
        return True if truth[0] else False if truth[1] else None

    def _value(self, node: Base) -> int | None:
        if kind_of(node) == "Parenthesis":
            return self._value(node.items[1])
        key = normalized(node)
        if key in self.known:
            return self.known[key]
        if INTEGER_LITERAL.match(key):
            return int(key)
        return self.constants.get(key) if kind_of(node) == "Name" else None

    def atom(self, node: Base) -> bool | None:
        """True, False, or None when the conditions do not decide a variable or a comparison."""
        kind = kind_of(node)
        if kind in {"Name", "Data_Ref"} and normalized(node) in self.truths:
            return self.truths[normalized(node)]
        if kind == "Level_4_Expr" and str(node.items[1]).upper() in _RELATIONS:
            left, right = self._value(node.items[0]), self._value(node.items[2])
            if left is not None and right is not None:
                return _RELATIONS[str(node.items[1]).upper()](left, right)
            relation = _SYMBOLS.get(
                str(node.items[1]).upper(), str(node.items[1])
            )
            if right is not None and normalized(node.items[0]) in self.bounds:
                return self._implied(normalized(node.items[0]), relation, right)
            if left is not None and normalized(node.items[2]) in self.bounds:
                return self._implied(
                    normalized(node.items[2]), _MIRRORED[relation], left
                )
        return None


def _decides(node: Base, conditions: Decider, one_line: bool) -> bool:
    """Whether the conditions decide an IF somewhere in ``node``."""
    kinds = {
        "If_Then_Stmt",
        "Else_If_Stmt",
        *(("If_Stmt",) if one_line else ()),
    }
    return any(
        kind_of(item) in kinds and conditions.decide(item.items[0]) is not None
        for item in walk(node)
    )


def _leading(comments: Iterable[Base], lines: Sequence[str]) -> list[str]:
    """The lines of comments, and blank lines, the parser put in front of a construct that are lines of their own.

    A comment at the end of the line before belongs to that line, which is
    written with its statement.
    """
    found: list[str] = []
    for item in comments:
        if getattr(item, "item", None) is None:
            continue
        text = lines[item_span(item)[0] - 1 : item_span(item)[1]]
        if all(
            not line.strip() or line.lstrip().startswith("!") for line in text
        ):
            found += text
    return found


class _Branch(NamedTuple):
    """A branch of an IF construct: the statement that opens it, its statements, and what the conditions say of it."""

    header: Base
    body: list[Base]
    value: bool | None


class Folder:
    """Writes the source lines of statements with the IFs that conditions decide folded away.

    Every decided IF construct is folded, and with ``one_line`` every
    decided IF statement. Lines are written whole and once: a statement on
    a line already written, the second of two on a line or the comment
    after a statement, is written with it. ``covered`` is the last line
    written or folded away, ``decided`` the number of branches and IF
    statements that were decided. A decided IF must have its first and last
    lines to itself: ValueError otherwise.
    """

    def __init__(
        self, lines: Sequence[str], conditions: Decider, one_line: bool = False
    ) -> None:
        self.lines, self.conditions, self.one_line = lines, conditions, one_line
        self.covered = 0
        self.decided = 0

    def fold(self, nodes: Iterable[Base]) -> list[str]:
        """The lines of ``nodes``, folded."""
        output: list[str] = []
        for node in nodes:
            first, last = statement_span(node)
            kind = kind_of(node)
            if (
                self.one_line
                and kind == "If_Stmt"
                and (value := self.conditions.decide(node.items[0])) is not None
            ):
                self._alone(first, last)
                self.decided += 1
                if value:
                    output.append(
                        indent_of(self.lines[first - 1])
                        + str(node.items[1])
                        + "\n"
                    )
                self.covered = max(self.covered, last)
            elif kind == LOOP and _decides(
                node, self.conditions, self.one_line
            ):
                output += self._loop(node)
            elif kind == "If_Construct" and _decides(
                node, self.conditions, self.one_line
            ):
                output += self._if_construct(node, first, last)
            else:
                # Nothing in it is decided: it stays as it is, wherever its lines stand.
                output += self._unwritten(first, last)
        return output

    def _unwritten(self, first: int, last: int) -> list[str]:
        """Those of the lines ``first`` to ``last`` that are neither written nor folded away; they count as written."""
        if last <= self.covered:
            return []
        lines = list(self.lines[max(first, self.covered + 1) - 1 : last])
        self.covered = last
        return lines

    def _alone(self, first: int, last: int) -> None:
        if shares_lines(self.lines[first - 1 : first]) or shares_lines(
            self.lines[last - 1 : last]
        ):
            raise ValueError(
                "A decided IF shares a line with another statement: "
                + self.lines[first - 1].strip()
            )

    def _loop(self, node: Base) -> list[str]:
        """A loop whose body holds decided branches: they are decided like any others.

        What lies between its statements stays as it is.
        """
        position = next(
            index
            for index, item in enumerate(node.content)
            if kind_of(item) == "Nonlabel_Do_Stmt"
        )
        opening, ending = node.content[position], node.content[-1]
        output = _leading(node.content[:position], self.lines)
        output += self._unwritten(*item_span(opening))
        for item in node.content[position + 1 : -1]:
            if kind_of(item) == "Comment":
                continue
            output += self._unwritten(
                self.covered + 1, statement_span(item)[0] - 1
            )
            output += self.fold([item])
        return output + self._unwritten(self.covered + 1, item_span(ending)[1])

    def _if_construct(self, node: Base, first: int, last: int) -> list[str]:
        """An IF construct without the branches that the conditions rule out, or as the one branch they choose."""
        self._alone(first, last)
        output: list[str] = []
        branches: list[tuple[Base, list[Base]]] = []
        for item in node.content:
            if kind_of(item) in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
                branches.append((item, []))
            elif kind_of(item) == "End_If_Stmt":
                break
            elif branches:
                branches[-1][1].append(item)
            else:
                # A comment the parser attached in front of the construct's first statement.
                output += _leading([item], self.lines)
        kept: list[_Branch] = []
        for header, body in branches:
            value = (
                True
                if kind_of(header) == "Else_Stmt"
                else self.conditions.decide(header.items[0])
            )
            if value is False:
                self.decided += 1
                continue
            kept.append(_Branch(header, body, value))
            if value:
                self.decided += kind_of(header) != "Else_Stmt"
                break
        if kept and kept[0].value:
            self.covered = max(self.covered, item_span(kept[0].header)[1])
            output += self.fold(kept[0].body)
        elif kept:
            for position, branch in enumerate(kept):
                start, stop = item_span(branch.header)
                text = list(self.lines[start - 1 : stop])
                if branch.value:
                    text = [indent_of(text[0]) + "else\n"]
                elif position == 0 and kind_of(branch.header) == "Else_If_Stmt":
                    text = [
                        re.sub(
                            r"(?i)^(\s*)else\s*if\b", r"\1if", text[0], count=1
                        ),
                        *text[1:],
                    ]
                output += text
                self.covered = max(self.covered, stop)
                output += self.fold(branch.body)
            end = item_span(node.content[-1])
            output += self.lines[end[0] - 1 : end[1]]
        # The construct's lines are written or folded away, the comment after its END IF with them.
        self.covered = max(self.covered, last)
        return output


def visible_constants(
    constants: Mapping[str, int], declared: Mapping[str, Declaration]
) -> dict[str, int]:
    """The named constants that no variable among ``declared`` hides: a variable of that name is not a constant."""
    shadowed = {
        name
        for name, found in declared.items()
        if "parameter" not in found.attributes
    }
    return {
        name: value for name, value in constants.items() if name not in shadowed
    }


def specialize(
    text: str,
    procedures: Iterable[str],
    conditions: Sequence[str],
    constants: Mapping[str, int],
) -> str:
    """Give each of ``procedures`` a version of its body for the case that ``conditions`` hold.

    ``procedures`` are ``module::name`` names of procedures of ``text`` (see
    ``procedures.unit_names``). ``conditions`` are Fortran comparisons
    ``<expression> <relation> <integer constant>``, or LOGICAL variables and
    their negations, that the procedures can evaluate; ``constants`` maps named
    constants to their values (see ``integer_parameters``). An IF branch is
    folded when the conditions decide it. A procedure tests the conditions once
    at entry and runs the original body when they do not hold, so nothing it
    calls may change what they test: that is not checked where a callee
    reaches a tested variable as a module variable. Raises ValueError when the
    conditions decide no branch of a procedure, when a procedure itself
    assigns to a variable they name or passes one to a call, or when its body
    cannot be written twice.
    """
    scopes = {
        scope.qualified: scope for scope in procedures_of(parse_fortran(text))
    }
    lines = text.splitlines(keepends=True)
    edits: list[Edit] = []
    for name in procedures:
        scope = scopes.get(name.lower())
        if scope is None:
            raise ValueError(f"Expected the procedure {name} to specialize")
        # A variable of the procedure or of a host, the innermost declaration first, is not a constant.
        known = Conditions(
            conditions,
            visible_constants(constants, visible_declarations(scope)),
        )
        edits.append(_specialized(scope.node, name, lines, conditions, known))
    return "".join(apply_edits(lines, edits, ties_by_text=True))


def _specialized(
    procedure: Base,
    name: str,
    lines: Sequence[str],
    conditions: Iterable[str],
    known: Conditions,
) -> Edit:
    """The edit that gives one procedure its version for the case that ``known`` holds."""
    execution = part_of(procedure, "Execution_Part")
    if execution is None:
        raise ValueError(f"Procedure {name} has no executable statements")
    for node in walk(execution):
        item = getattr(node, "item", None)
        if item is not None and (
            getattr(item, "label", None) is not None
            or getattr(item, "name", None)
        ):
            raise ValueError(
                f"Procedure {name} has a labelled or named statement; its body cannot be written twice"
            )
        # The conditions are tested once, at entry: the body must not be able to change them.
        changed: Sequence[Fortran2003.Name] = ()
        if kind_of(node) == "Assignment_Stmt":
            changed = [name for name in walk(node.items[0], Fortran2003.Name)][
                :1
            ]
        elif kind_of(node) == "Call_Stmt" and node.items[1] is not None:
            changed = walk(node.items[1], Fortran2003.Name)
        elif (
            kind_of(node) == "Nonlabel_Do_Stmt"
            and node.items[1] is not None
            and node.items[1].items[1] is not None
        ):
            # A loop counts with its variable.
            changed = [node.items[1].items[1][0]]
        if any(str(item).lower() in known.names for item in changed):
            raise ValueError(
                f"Procedure {name} may change what an assumed condition tests: "
                + spaced(node)
            )
    first, last = statement_span(execution)
    folder = Folder(lines, known)
    folded = folder.fold(execution.content)
    if not folder.decided:
        raise ValueError(f"The assumed conditions decide no branch of {name}")
    original = list(lines[first - 1 : last])
    indent = indent_of(original[0])
    test = (" .and. &\n" + indent + "    ").join(
        "(" + condition.strip() + ")" for condition in conditions
    )
    return Edit(
        first,
        last,
        [
            f"{indent}if ({test}) then\n",
            *folded,
            f"{indent}else\n",
            *original,
            f"{indent}end if\n",
        ],
    )
