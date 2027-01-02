"""
The specialization of a routine: a second body for the case that declared
conditions hold.

Branches on run-time configuration keep nests apart that one launch could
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
from textwrap import dedent
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend.resolver import UNKNOWN
from compiler.frontend.syntax import (
    find_part,
    get_argument_list,
    get_condition,
    get_construct_name,
    get_item_span,
    get_left_operand,
    kind_of,
    list_children,
    parse_alone,
    parse_fortran,
    parse_fortran_once,
)
from compiler.source_analysis.associations import (
    Scopes,
    list_given_names,
)
from compiler.source_analysis.change_summaries import (
    ChangeStep,
    ChangeSummaries,
    FollowedChanges,
    list_own_statements,
)
from compiler.source_analysis.editing import (
    INTEGER_LITERAL,
    OPENMP_ONLY_LINE,
    Edit,
    apply_edits,
    read_indent,
    shares_lines,
    uncomment_openmp_line,
    uncomment_openmp_lines,
)
from compiler.source_analysis.named_constants import IntegerConstants
from compiler.source_analysis.names import (
    Names,
    Variable,
    list_path_parts,
    read_path,
)
from compiler.source_analysis.openmp_directives import read_directive
from compiler.source_analysis.routines import (
    LOOP,
    Routine,
    collapse_blanks,
    list_routines,
    normalize,
)
from compiler.source_analysis.segments import read_statement_span
from compiler.source_analysis.statement_effects import may_call

# Every comparison of two known integers is decided, not only the equalities a
# condition may state.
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


# The symbol of each relation that is written with letters.
_SYMBOLS = {
    ".EQ.": "==",
    ".NE.": "/=",
    ".LT.": "<",
    ".LE.": "<=",
    ".GT.": ">",
    ".GE.": ">=",
}

# Each relation as it reads once its sides are swapped: `a < b` is `b > a`.
_MIRRORED = {"==": "==", "/=": "/=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}

# An OpenMP directive that only declares, as read by
# ``openmp_directives.read_directive``: `` threadprivate(t)``.
_DECLARATIVE_DIRECTIVE = re.compile(
    r"(?i)\s*(?:(?:begin|end)[\s_]*)?"
    r"(?:declare[\s_]*(?:simd|reduction|target|mapper|variant|induction)"
    r"|assumes)\b"
    r"|\s*(?:threadprivate|groupprivate|requires)\b"
)

# An OpenMP directive that has a declarative and an executable form, or that
# stands for one that the compiler chooses.
_AMBIGUOUS_DIRECTIVE = re.compile(
    r"(?i)\s*(?:allocate|(?:begin[\s_]*)?metadirective|error)\b"
)

# An OpenMP directive that creates a task, as read by
# ``openmp_directives.read_directive``: `` task``, `` parallel master
# taskloop``, but not `` taskwait``.
_OPENING_TASK = re.compile(
    r"(?i)\s*(?:(?:parallel|master|masked)\s+)*task(?:loop)?\b"
)


class Decider(ABC):
    """
    What decides the conditions of the IF statements and constructs that a
    ``Folder`` folds.
    """

    @abstractmethod
    def decide_atom(self, node: Base) -> bool | None:
        """
        Decide a condition without ``.not.``, ``.and.`` or ``.or.`` at its top.

        Returns True, False, or None when ``node`` is not decided.
        """

    def decide(self, node: Base) -> bool | None:
        """
        Decide the condition ``node``.

        Returns True, False, or None when it is not decided. A ``.not.``,
        ``.and.`` or ``.or.`` is decided from its operands: ``a .or. b`` is
        true as soon as one of them is.
        """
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

        return self.decide_atom(node)


class _Bound(NamedTuple):
    """The tightest bound that the conditions give an expression on one side."""

    # None where no condition bounds the expression on that side.
    constant: int | None

    # Whether the expression cannot be the constant itself: `x > 0`, and not
    # `x >= 0`.
    strict: bool


class Conditions(Decider):
    """
    What a set of conditions ``expression <relation> integer constant`` decides
    about other conditions.

    An equality gives the expression its value. Another relation bounds it:
    ``viscosity > 0`` decides ``viscosity <= 0``, for instance. A LOGICAL
    variable, or ``.not.`` one, gives the variable its value.
    """

    def __init__(self, conditions: Iterable[str], constants: Mapping[str, int]):
        self.constants = constants

        # The value of each expression that a condition gives one, by the
        # expression's text without blanks, in lower case.
        self.known: dict[str, int] = {}

        # What bounds each other expression, as relations and their constants:
        # `(">", 0)` for `viscosity > 0`.
        self.bounds: dict[str, list[tuple[str, int]]] = {}

        # The names in what the conditions test, in lower case.
        self.names: set[str] = set()

        # The variable paths in what the conditions test, each in lower case:
        # ``["cfg", "mode"]`` for ``cfg%mode``.
        self.paths: list[list[str]] = []

        # The value of each LOGICAL variable that a condition states or negates.
        self.truths: dict[str, bool] = {}

        for text in conditions:
            node = parse_alone(Fortran2003.Expr, text)

            # A LOGICAL variable, or its negation, is a value of its own.
            negated = (
                kind_of(node) == "And_Operand"
                and str(node.items[0]).upper() == ".NOT."
            )
            variable = node.items[1] if negated else node
            if kind_of(variable) in {"Name", "Data_Ref"}:
                self.truths[normalize(variable)] = not negated
                self.names |= {
                    str(name).lower()
                    for name in walk(variable, Fortran2003.Name)
                }
                self.paths += _collect_tested_paths(variable)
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

            value = self._find_value(node.items[2])
            if value is None:
                raise ValueError(
                    "The constant of an assumed condition has no known integer value: "
                    + text
                )

            left = get_left_operand(node)
            key = normalize(left)
            if relation == "==":
                if self.known.setdefault(key, value) != value:
                    raise ValueError(
                        "Assumed conditions contradict each other: " + text
                    )
            else:
                self.bounds.setdefault(key, []).append((relation, value))

            self.names |= {
                str(name).lower() for name in walk(left, Fortran2003.Name)
            }
            self.paths += _collect_tested_paths(left)

    def _decide_from_bounds(
        self, key: str, relation: str, value: int
    ) -> bool | None:
        """
        Decide ``key <relation> value`` from the bounds known for ``key``.

        Returns True or False where the bounds make it so, None if neither:
        with ``viscosity > 0`` known, ``viscosity <= 0`` is False and
        ``viscosity > 1`` is not decided.
        """
        lower, upper = _Bound(None, False), _Bound(None, False)
        for bound, constant in self.bounds.get(key, ()):
            if bound in {">", ">="} and (
                lower.constant is None
                or constant > lower.constant
                or (constant == lower.constant and bound == ">")
            ):
                lower = _Bound(constant, bound == ">")

            if bound in {"<", "<="} and (
                upper.constant is None
                or constant < upper.constant
                or (constant == upper.constant and bound == "<")
            ):
                upper = _Bound(constant, bound == "<")

        # Every x > value.
        above = lower.constant is not None and (
            lower.constant > value or (lower.constant == value and lower.strict)
        )

        # Every x >= value.
        at_least = lower.constant is not None and lower.constant >= value

        # Every x < value.
        below = upper.constant is not None and (
            upper.constant < value or (upper.constant == value and upper.strict)
        )

        # Every x <= value.
        at_most = upper.constant is not None and upper.constant <= value

        # For each relation: what makes it true, and what makes it false.
        holds, fails = {
            ">": (above, at_most),
            ">=": (at_least, below),
            "<": (below, at_least),
            "<=": (at_most, above),
            "==": (False, above or below),
            "/=": (above or below, False),
        }[relation]
        return True if holds else False if fails else None

    def _find_value(self, node: Base) -> int | None:
        """
        Find the integer value of an expression.

        It is the value a condition gives the expression, that of an integer
        literal, or that of a named constant. None for any other expression.
        """
        if kind_of(node) == "Parenthesis":
            return self._find_value(node.items[1])

        key = normalize(node)
        if key in self.known:
            return self.known[key]

        if INTEGER_LITERAL.match(key):
            return int(key)
        return self.constants.get(key) if kind_of(node) == "Name" else None

    def decide_atom(self, node: Base) -> bool | None:
        """
        Decide a LOGICAL variable or a comparison.

        Returns True, False, or None when the conditions do not decide it.
        """
        kind = kind_of(node)
        if kind in {"Name", "Data_Ref"} and normalize(node) in self.truths:
            return self.truths[normalize(node)]

        if kind == "Level_4_Expr" and str(node.items[1]).upper() in _RELATIONS:
            left, right = (
                self._find_value(node.items[0]),
                self._find_value(node.items[2]),
            )
            if left is not None and right is not None:
                return _RELATIONS[str(node.items[1]).upper()](left, right)

            relation = _SYMBOLS.get(
                str(node.items[1]).upper(), str(node.items[1])
            )
            if right is not None and normalize(node.items[0]) in self.bounds:
                return self._decide_from_bounds(
                    normalize(node.items[0]), relation, right
                )

            if left is not None and normalize(node.items[2]) in self.bounds:
                return self._decide_from_bounds(
                    normalize(node.items[2]), _MIRRORED[relation], left
                )

        return None


def _decides(node: Base, conditions: Decider, one_line: bool) -> bool:
    """
    Tell whether the conditions decide an IF somewhere in ``node``.

    An IF statement counts only with ``one_line``.
    """
    kinds = {
        "If_Then_Stmt",
        "Else_If_Stmt",
        *(("If_Stmt",) if one_line else ()),
    }
    return any(
        kind_of(item) in kinds and conditions.decide(item.items[0]) is not None
        for item in walk(node)
    )


def _collect_leading_lines(
    comments: Iterable[Base], lines: Sequence[str]
) -> list[str]:
    """
    Collect the lines of the comments that the parser put in front of a
    construct.

    Blank lines among them count too, but only lines of their own do: a
    comment at the end of the line before belongs to that line, which is
    written with its statement.
    """
    found: list[str] = []
    for item in comments:
        if getattr(item, "item", None) is None:
            continue

        text = lines[get_item_span(item)[0] - 1 : get_item_span(item)[1]]
        if all(
            not line.strip() or line.lstrip().startswith("!") for line in text
        ):
            found += text

    return found


class _Branch(NamedTuple):
    """
    A branch of an IF construct: the statement that opens it, its statements,
    and what the conditions say of it.
    """

    header: Base
    body: list[Base]
    value: bool | None


class Folder:
    """
    Writes the source lines of statements with the IFs that conditions decide
    folded away.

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
        """Write the lines of ``nodes`` with their decided IFs folded away."""
        output: list[str] = []
        for node in nodes:
            first, last = read_statement_span(node)
            kind = kind_of(node)
            if (
                self.one_line
                and kind == "If_Stmt"
                and (value := self.conditions.decide(node.items[0])) is not None
            ):
                self._check_alone(first, last)
                self.decided += 1
                if value:
                    output.append(
                        read_indent(self.lines[first - 1])
                        + str(node.items[1])
                        + "\n"
                    )

                self.covered = max(self.covered, last)
            elif kind == LOOP and _decides(
                node, self.conditions, self.one_line
            ):
                output += self._fold_loop(node)
            elif kind == "If_Construct" and _decides(
                node, self.conditions, self.one_line
            ):
                output += self._fold_if_construct(node, first, last)
            else:
                # Nothing in it is decided: it stays as it is, wherever its
                # lines stand.
                output += self._write_unwritten_lines(first, last)

        return output

    def _write_unwritten_lines(self, first: int, last: int) -> list[str]:
        """
        Write those of the lines ``first`` to ``last`` that are not yet written
        or folded away.

        They count as written from then on.
        """
        if last <= self.covered:
            return []

        lines = list(self.lines[max(first, self.covered + 1) - 1 : last])
        self.covered = last
        return lines

    def _check_alone(self, first: int, last: int) -> None:
        """
        Check that a decided IF has its first and last lines to itself.

        Raises ValueError where it shares one with another statement.
        """
        if shares_lines(self.lines[first - 1 : first]) or shares_lines(
            self.lines[last - 1 : last]
        ):
            raise ValueError(
                "A decided IF shares a line with another statement: "
                + self.lines[first - 1].strip()
            )

    def _fold_loop(self, node: Base) -> list[str]:
        """
        Write a loop whose body holds decided branches, with those folded away.

        They are decided like any others. What lies between the loop's
        statements stays as it is.
        """
        position = next(
            index
            for index, item in enumerate(node.content)
            if kind_of(item) == "Nonlabel_Do_Stmt"
        )
        opening, ending = node.content[position], node.content[-1]
        output = _collect_leading_lines(node.content[:position], self.lines)
        output += self._write_unwritten_lines(*get_item_span(opening))
        for item in node.content[position + 1 : -1]:
            if kind_of(item) == "Comment":
                continue

            output += self._write_unwritten_lines(
                self.covered + 1, read_statement_span(item)[0] - 1
            )
            output += self.fold([item])

        return output + self._write_unwritten_lines(
            self.covered + 1, get_item_span(ending)[1]
        )

    def _fold_if_construct(
        self, node: Base, first: int, last: int
    ) -> list[str]:
        """
        Write an IF construct without the branches that the conditions rule out.

        Where they rule out every branch before one they choose, the
        statements of that branch are all that is written. Otherwise a branch
        they rule out goes, a branch they choose becomes the ELSE, and an
        ELSE IF that becomes the first branch replaces an unnamed IF. With
        ``bc(west) == PERIODIC`` known:

            if (mode==2) then
              u(1) = 0
            else if (bc(west)/=PERIODIC) then
              u(1) = 2
            else
              u(1) = 3
            end if

        becomes

            if (mode==2) then
              u(1) = 0
            else
              u(1) = 3
            end if
        """
        self._check_alone(first, last)
        output: list[str] = []
        branches: list[_Branch] = []
        for item in node.content:
            if kind_of(item) in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
                branches.append(_Branch(item, [], None))
            elif kind_of(item) == "End_If_Stmt":
                break
            elif branches:
                branches[-1].body.append(item)
            else:
                # A comment the parser attached in front of the construct's
                # first statement.
                output += _collect_leading_lines([item], self.lines)

        kept: list[_Branch] = []
        for branch in branches:
            header = branch.header
            value = (
                True
                if kind_of(header) == "Else_Stmt"
                else self.conditions.decide(get_condition(header))
            )
            if value is False:
                self.decided += 1
                continue

            kept.append(branch._replace(value=value))
            if value:
                self.decided += kind_of(header) != "Else_Stmt"
                break

        if kept and kept[0].value:
            self.covered = max(self.covered, get_item_span(kept[0].header)[1])
            output += self.fold(kept[0].body)
        elif kept:
            # A named IF needs its opener to match ELSE IF and END IF.
            # Keep its empty branch when an ELSE IF would take its place.
            opening = branches[0].header
            if kept[0].header is not opening and get_construct_name(opening):
                kept.insert(0, _Branch(opening, [], False))

            for position, branch in enumerate(kept):
                start, stop = get_item_span(branch.header)
                text = list(self.lines[start - 1 : stop])
                if branch.value:
                    text = [read_indent(text[0]) + "else\n"]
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

            end = get_item_span(node.content[-1])
            output += self.lines[end[0] - 1 : end[1]]

        # The construct's lines are written or folded away, the comment after
        # its END IF with them.
        self.covered = max(self.covered, last)
        return output


def specialize(
    text: str,
    routines: Iterable[str],
    conditions: Sequence[str],
    constants: IntegerConstants,
    summaries: ChangeSummaries,
) -> str:
    """
    Give each of ``routines`` a specialization, a second body for the case
    that ``conditions`` hold.

    ``routines`` are routine keys of ``text``, written ``module::name`` (see
    ``routines.collect_unit_names``). ``conditions`` are Fortran comparisons
    ``<expression> <relation> <integer constant>``, or LOGICAL variables and
    their negations, that the routines can evaluate; ``constants`` are the
    integer named constants of the sources (see
    ``named_constants.collect_integer_constants``), of which a routine reads
    those that it sees. ``summaries`` are the change summaries of all
    sources, ``text`` among them (see ``change_summaries.summarize_changes``).
    An IF branch is folded when the conditions decide it.

    A routine tests the conditions once at entry and runs the original body
    when they do not hold, so nothing that it runs may change what they
    test: neither its own statements nor any routine they call, as the
    summaries tell.
    The check assumes what the standard lets a compiler assume: that the
    program keeps the rules for **Actual arguments** that share storage,
    and that no other thread changes a tested variable during the call.
    It assumes too that the bodies of the sources are the ones linked, and
    that **Outside code** reaches only what the program hands it, and
    BIND(C) variables by their names.
    What a module that no source holds brings is in
    ``change_summaries.summarize_changes``.

    Raises ValueError when the conditions decide no branch of a routine, when
    a condition calls a function other than an intrinsic one, or when a
    tested variable is one that the routine's statements cannot speak for:
    the sources do not show its declaration, or it is ASYNCHRONOUS, BIND(C),
    THREADPRIVATE or in EQUIVALENCE (see ``_find_tested_variables``), or
    **Outside code** may keep it (see ``change_summaries.Handed``).
    Raises it too when a statement of a routine, or a routine that it may
    run, may change a tested variable, or where the summaries cannot name
    all that it may change (see ``ChangeSummaries.list_statement_changes``):
    the message names the statements on the way, from the routine's own.
    Raises it as well when a statement gives a tested name to an index or to
    an associate name of another variable, when the routine opens an OpenMP
    task, which may run after it returns, when the body cannot be written
    twice, or when an OpenMP line before it may belong to it or not (see
    ``read_body_span``).

    Where a source has lines that only OpenMP compiles, the routine is
    checked as well as a compiler with OpenMP reads them (see
    ``ChangeSummaries.with_openmp``): it is refused where it is refused so,
    and where the conditions fold its body otherwise so, such as where a
    ``!$ use`` gives a named constant another value or a line ``!$ else``
    opens a branch.
    """
    reading = _Reading.read(text, summaries, constants)
    with_openmp = None
    if summaries.with_openmp is not summaries:
        openmp = summaries.with_openmp
        with_openmp = _Reading.read(
            uncomment_openmp_lines(text),
            openmp,
            IntegerConstants(openmp.modules.resolver),
        )

    edits = [
        _specialize_routine(reading, with_openmp, name, conditions)
        for name in routines
    ]
    return "".join(apply_edits(reading.lines, edits, ties_by_text=True))


def _refuse_calling_conditions(
    conditions: Iterable[str], scopes: Scopes, name: str
) -> None:
    """
    Refuse conditions of the routine ``name`` that call a function that is
    not intrinsic, as ``get_mode() == 1`` does: it may read what no tested
    variable shows.

    So does ``state == ON`` where an interface gives ``==`` for the type of
    ``state`` a function. ``abs(mode) == 1`` is kept.
    """
    for text in conditions:
        condition = parse_alone(Fortran2003.Expr, text)
        if may_call(condition, scopes):
            raise ValueError(
                f"An assumed condition of {name} calls a function: {text}"
            )


def _find_tested_variables(
    known: Conditions, names: Names, summaries: ChangeSummaries, name: str
) -> frozenset[Variable]:
    """
    Find the variables that the conditions ``known`` test in the routine
    ``name``, whose names are ``names``, without named constants.

    Raises ValueError where a tested variable is one that the routine's
    statements cannot speak for: the sources do not show what its name means
    or where it is declared, code may reach it without naming it, as it
    may an ASYNCHRONOUS variable (see ``Names.find_exposure``), or
    **Outside code** may keep it, as ``summaries.handed`` tells.
    """
    tested: set[Variable] = set()
    for base in sorted(
        {path[0] for path in known.paths} - known.constants.keys()
    ):
        variable = names.find_variable(base)
        if variable is UNKNOWN:
            raise ValueError(
                f"An assumed condition of {name} tests {base}, whose meaning the sources do not show"
            )
        if variable is None:
            raise ValueError(
                f"An assumed condition of {name} tests {base}, whose declaration no source shows"
            )

        exposure = names.find_exposure(base)
        if exposure is not None:
            raise ValueError(
                f"An assumed condition of {name} tests {base}, which is {exposure}"
            )

        aliased = _is_aliased(
            names, [path for path in known.paths if path[0] == base]
        )
        if summaries.handed.may_keep(variable, aliased):
            if variable in summaries.handed.variables:
                reason = "which outside code may keep"
                steps = summaries.trace_handed(variable)
            else:
                reason = (
                    "which a pointer may reach. Outside code may keep a pointer"
                )
                steps = summaries.trace_handed(None)

            detail = (
                f": {steps[0].routine}: {_write_steps(steps)}" if steps else ""
            )
            raise ValueError(
                f"An assumed condition of {name} tests {base}, {reason}{detail}"
            )

        tested.add(variable)
    return frozenset(tested)


def _is_aliased(names: Names, paths: Sequence[Sequence[str]]) -> bool:
    """
    Tell whether a pointer may reach what the tested variable paths
    ``paths`` select: whether a variable or part of them has TARGET or
    POINTER (see ``Names.read_aliasing``).

    ``[["cfg", "mode"]]`` is aliased where ``cfg`` has TARGET.
    """
    aliasing = names.read_aliasing(paths)
    return aliasing.target or aliasing.pointer


def _collect_tested_paths(node: Base) -> list[list[str]]:
    """
    Collect the variable paths that a tested expression reads:
    ``[["cfg", "mode"]]`` for ``cfg%mode``, ``[["bc"], ["west"]]`` for
    ``bc(west)``.
    """
    kind = kind_of(node)
    if kind in {"Data_Ref", "Part_Ref"}:
        path = read_path(node)
        nested = [
            sub
            for part in list_path_parts(node)
            if kind_of(part) == "Part_Ref"
            and (subscripts := get_argument_list(part)) is not None
            for sub in _collect_tested_paths(subscripts)
        ]
        return ([path] if path is not None else []) + nested
    if kind == "Name":
        return [[str(node).lower()]]
    return [
        path
        for child in list_children(node)
        for path in _collect_tested_paths(child)
    ]


def _refuse_changing_statement(
    statement: Base,
    scopes: Scopes,
    summaries: ChangeSummaries,
    tested: frozenset[Variable],
    aliased: bool,
    name: str,
) -> None:
    """
    Refuse a statement of the routine ``name`` that may change a variable of
    ``tested``, following its calls (see
    ``ChangeSummaries.list_statement_changes``), or that may change what the
    summaries cannot name.

    ``aliased`` tells whether a pointer may reach a tested variable.
    The message names the statements on the way to the change.
    """
    changes = summaries.list_statement_changes(statement, scopes)
    if changes.reasons:
        reason = min(
            changes.reasons,
            key=lambda each: (each.routine, each.kind.value, each.text),
        )
        steps = summaries.trace_statement_changes(
            statement, scopes, lambda found: reason in found.reasons
        )
        raise _make_refusal(
            name,
            _write_steps(steps) + f", where {reason.routine} {reason.text}",
        )

    def changes_tested(found: FollowedChanges) -> bool:
        return bool(found.variables & tested) or (
            aliased and found.stores_aliased
        )

    if changes_tested(changes):
        steps = summaries.trace_statement_changes(
            statement, scopes, changes_tested
        )
        raise _make_refusal(name, _write_steps(steps))


def _refuse_opening_task(routine: Routine, name: str) -> None:
    """
    Refuse the routine ``name`` where its own lines open an OpenMP directive
    that creates a task, ``!$omp task`` or ``!$omp taskloop`` among others.

    A task may run after the routine returns, when what the conditions test
    may have changed, whatever ``taskwait`` follows.
    The parser may put the first directive of the body among the
    specification statements, so every comment of the routine counts.
    """
    for statement in list_own_statements(routine):
        if kind_of(statement) != "Comment":
            continue

        directive = read_directive(statement)
        if directive and _OPENING_TASK.match(directive):
            raise ValueError(
                f"Routine {name} opens a task, which may run after it"
                f" returns: {collapse_blanks(statement)}"
            )


def _make_refusal(name: str, detail: str) -> ValueError:
    """
    Make the error that refuses the routine ``name`` for what ``detail``
    names: ``Routine config::step may change what an assumed condition
    tests: mode = 2``.
    """
    return ValueError(
        f"Routine {name} may change what an assumed condition tests: {detail}"
    )


def _write_steps(steps: Sequence[ChangeStep]) -> str:
    """
    Write the statements on the way to a change, each after the first with
    its routine: ``CALL reset -> settings::reset: CALL set ->
    settings::set: mode = 2``.
    """
    return " -> ".join(
        step.statement if position == 0 else f"{step.routine}: {step.statement}"
        for position, step in enumerate(steps)
    )


class _Folded(NamedTuple):
    """A routine whose execution part a ``Folder`` folded."""

    routine: Routine
    folder: Folder

    # The lines that the folder wrote.
    lines: list[str]


class _Reading(NamedTuple):
    """
    A source as one compiler reads it, with the summaries and constants of
    all sources read so.
    """

    lines: list[str]

    # Its routines, by qualified name.
    routines: Mapping[str, Routine]

    summaries: ChangeSummaries
    constants: IntegerConstants

    @classmethod
    def read(
        cls,
        text: str,
        summaries: ChangeSummaries,
        constants: IntegerConstants,
    ) -> _Reading:
        """Read the routines of ``text``."""
        return cls(
            text.splitlines(keepends=True),
            {
                routine.qualified: routine
                for routine in list_routines(parse_fortran(text))
            },
            summaries,
            constants,
        )

    def fold_routine(self, name: str, conditions: Sequence[str]) -> _Folded:
        """
        Fold the execution part of the routine ``name`` for ``conditions``,
        once ``_check_routine`` lets it be specialized.
        """
        routine = self.routines.get(name.lower())
        if routine is None:
            raise ValueError(f"Expected the routine {name} to specialize")

        known = Conditions(conditions, self.constants.find_values(routine))
        execution = _check_routine(
            Scopes(routine, Names(routine, self.summaries.modules)),
            self.summaries,
            name,
            conditions,
            known,
        )
        folder = Folder(self.lines, known)
        return _Folded(routine, folder, folder.fold(execution.content))


def _specialize_routine(
    reading: _Reading,
    with_openmp: _Reading | None,
    name: str,
    conditions: Sequence[str],
) -> Edit:
    """
    Give one routine its specialization for the case that ``conditions``
    hold.

    Returns the edit that writes the body twice, as the module shows, from
    ``reading``, the source as a compiler without OpenMP reads it.
    ``with_openmp`` reads it as a compiler with OpenMP does, where a line
    that only OpenMP compiles holds a statement: the routine must be
    specialized the same way so.
    Raises ValueError as ``specialize`` says.
    """
    routine, folder, folded = reading.fold_routine(name, conditions)
    if not folder.decided:
        raise ValueError(f"The assumed conditions decide no branch of {name}")

    lines = reading.lines
    body = read_body_span(routine)

    # The OpenMP lines that open the body come before its first statement.
    folded[:0] = lines[body.first - 1 : body.statements - 1]

    if with_openmp is not None:
        try:
            written = with_openmp.fold_routine(name, conditions).lines
        except ValueError as refusal:
            raise ValueError(f"{refusal}, with OpenMP") from refusal
        if _list_code_lines(map(uncomment_openmp_line, folded)) != (
            _list_code_lines(written)
        ):
            raise ValueError(
                f"The assumed conditions fold {name} otherwise with OpenMP"
            )

    original = list(lines[body.first - 1 : body.last])
    indent = read_indent(lines[body.statements - 1])
    test = (" .and. &\n" + indent + "    ").join(
        "(" + condition.strip() + ")" for condition in conditions
    )
    return Edit(
        body.first,
        body.last,
        [
            f"{indent}if ({test}) then\n",
            *folded,
            f"{indent}else\n",
            *original,
            f"{indent}end if\n",
        ],
    )


def _list_code_lines(lines: Iterable[str]) -> list[str]:
    """
    List the lines that hold code, without their blanks at either end: not
    those that are blank or a comment alone.
    """
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("!")
    ]


def _check_routine(
    scopes: Scopes,
    summaries: ChangeSummaries,
    name: str,
    conditions: Iterable[str],
    known: Conditions,
) -> Base:
    """
    Refuse the routine ``name`` of ``scopes`` where it may not be
    specialized for the case that ``known`` holds; returns its execution
    part.

    ``summaries`` tell what its statements may change, ``conditions`` are
    the texts that the IF tests.
    Raises ValueError as ``specialize`` says.
    """
    routine = scopes.routine
    names = scopes.names
    execution = find_part(routine.node, "Execution_Part")
    if execution is None:
        raise ValueError(f"Routine {name} has no executable statements")

    _refuse_calling_conditions(conditions, scopes, name)
    tested = _find_tested_variables(known, names, summaries, name)
    aliased = _is_aliased(names, known.paths)

    for node in walk(execution):
        item = getattr(node, "item", None)
        if item is not None and (
            getattr(item, "label", None) is not None
            or getattr(item, "name", None)
        ):
            raise ValueError(
                f"Routine {name} has a labelled or named statement; its body cannot be written twice"
            )

        # Where the body gives a tested name to another variable, an IF on
        # that name could be decided as if it tested the variable.
        if kind_of(node).endswith("_Stmt") and any(
            item.name in known.names
            for item in list_given_names(node)
            if not item.whole
        ):
            raise _make_refusal(name, collapse_blanks(node))

    _refuse_opening_task(routine, name)

    # The conditions are tested once, at entry: nothing that the body runs
    # may change them.
    for statement in list_own_statements(routine):
        _refuse_changing_statement(
            statement, scopes, summaries, tested, aliased, name
        )
    return execution


class BodySpan(NamedTuple):
    """The lines of the body of a routine that ``specialize`` writes twice."""

    # The first line: that of the first statement, or of an OpenMP line before
    # it that the routine's executable code starts with.
    first: int

    # The first line of the first executable statement.
    statements: int

    last: int


def read_body_span(routine: Routine) -> BodySpan:
    """
    Read the lines of the body of ``routine`` that ``specialize`` writes
    twice: its execution part, from the OpenMP line before it that its
    executable code starts with.

    The parser puts the comments before the first executable statement in
    the specification part, OpenMP lines among them. In

        integer :: i
        !$omp threadprivate(t)
        !$omp parallel do
        do i = 1, 4

    the body starts at ``!$omp parallel do``. A directive that only
    declares, or any other comment, stays before the IF that tests the
    conditions.
    Raises ValueError, naming the line, at a directive that may be either
    or that does not end, and at a line that only OpenMP compiles whose text
    is not one statement of either kind (see ``_is_executable``). Raises it
    too where the routine has no executable statements.
    """
    execution = find_part(routine.node, "Execution_Part")
    if execution is None:
        raise ValueError(
            f"Routine {routine.qualified} has no executable statements"
        )

    statements, last = read_statement_span(execution)
    items = [
        node
        for node in walk(find_part(routine.node, "Specification_Part"))
        if getattr(node, "item", None) is not None
    ]

    # The comments after the last specification statement.
    last_declared = max(
        (
            get_item_span(node)[1]
            for node in items
            if kind_of(node) != "Comment"
        ),
        default=0,
    )
    comments = [
        node
        for node in items
        if kind_of(node) == "Comment" and get_item_span(node)[0] > last_declared
    ]

    for comment in comments:
        if _opens_body(comment, routine.qualified):
            return BodySpan(get_item_span(comment)[0], statements, last)

    return BodySpan(statements, statements, last)


def _opens_body(comment: Base, name: str) -> bool:
    """
    Tell whether a comment after the specification statements of the routine
    ``name`` starts its executable code: an OpenMP directive that does not
    only declare, or a line that only OpenMP compiles whose statement is
    executable, as ``!$ tid = 0`` is.

    Raises ValueError where it cannot tell (see ``read_body_span``).
    """
    text = str(comment)
    sentinel = OPENMP_ONLY_LINE.match(text)
    opens = (
        _is_executable(text[sentinel.end() :])
        if sentinel
        else _is_executable_directive(comment)
    )
    if opens is None:
        raise ValueError(
            f"Routine {name} has an OpenMP line that may come before or "
            f"after the IF that tests the conditions: "
            f"{collapse_blanks(comment)}"
        )

    return opens


def _is_executable_directive(comment: Base) -> bool | None:
    """
    Tell whether a comment opens an OpenMP directive that does not only
    declare: ``!$omp parallel do`` does, ``!$omp threadprivate(t)`` and a
    line that continues a directive do not.

    None for a directive that has both forms or that does not end.
    """
    directive = read_directive(comment)
    if directive is None or _AMBIGUOUS_DIRECTIVE.match(directive):
        return None

    return bool(directive) and not _DECLARATIVE_DIRECTIVE.match(directive)


def _is_executable(statement: str) -> bool | None:
    """
    Tell whether a statement is executable, as the parser reads it in a
    routine of its own: ``tid = 0`` is, ``integer :: tid`` is not.

    None for text that is not one statement, and for a FORMAT statement, which
    may stand in either part.
    """
    try:
        unit = parse_fortran_once(
            dedent(f"""\
                subroutine s
                {statement}
                end subroutine
                """)
        )
    except FortranSyntaxError:
        return None

    parts = [
        kind_of(node)
        for node in walk(unit)
        if kind_of(node) in {"Specification_Part", "Execution_Part"}
    ]
    statements = [
        node
        for node in walk(unit)
        if getattr(node, "item", None) is not None
        and kind_of(node).endswith("_Stmt")
        and kind_of(node) not in {"Subroutine_Stmt", "End_Subroutine_Stmt"}
    ]
    if len(statements) != 1:
        return None
    (found,) = statements

    if kind_of(found) == "Format_Stmt":
        return None

    return parts == ["Execution_Part"]
