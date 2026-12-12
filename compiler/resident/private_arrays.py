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

The loops' dimensions stand after the array's own, as above, unless the loop
fills the array from a section of another array, one element for one. A loop
over the lines of the second dimension is such a one:

    do j = 1, m                           allocate(line(1:m, 0:ubound(u,2)))
      line = u(j, :)              ->      ...
                                              line(j, fort_prv1_1) = u(j, fort_prv1_1 - ...)

The array is then laid out as the array it copies: an entry walks both in
one order, where it would otherwise have to walk one of them across its
lines. Sections that do not agree on a layout leave it as above.

The array is left as it is, with the reason in the record, where it is used
outside the loops that make it private, where the loops do not count by one
between bounds that stay as they are, or where a LOGICAL array is used other
than element by element. Arrays of constant size are not looked at: an entry
holds their elements as scalars.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, part_of
from compiler.resident.editing import (
    INDENT,
    Code,
    Edit,
    Numbered,
    Prefix,
    called_before,
    comment_of,
    indent_of,
    name_pattern,
    shares_lines,
    top_level_parts,
    wrapped,
)
from compiler.resident.procedures import (
    LOOP,
    NEST_STATEMENTS,
    Loop,
    Procedure,
    Rewrite,
    Selected,
    declarations_of,
    do_variable,
    dummy_names,
    heading_margin,
    line_span,
    names_in,
    normalized,
    spaced,
    type_declarations,
)
from compiler.scopes.segments import (
    PRIVATE_MARKER,
    private_marker,
    private_names,
)

from .array_statements import loop_nest
from .names import ELEMENTAL, Modules, Names, Unchanged, subscripts_of

_INQUIRIES = frozenset({"lbound", "ubound", "size"})
_TYPES = re.compile(r"(?i)(real|integer|logical|double\s*precision)\b")
_NAME = re.compile(r"(?i)(?<![\w.%])[a-z]\w*")
# The statements a loop body may hold for its statements to get the loops each for itself.
_PLAIN = NEST_STATEMENTS | {"Cycle_Stmt", "Exit_Stmt", "Continue_Stmt"}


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
    # Read from the line: the tree keeps a comment with whatever construct follows it.
    return private_names(
        comment_of(lines[line_span(Loop(loop).statement)[1] - 1])
    )


def _marked_loops(
    nodes: Iterable[Base], lines: Sequence[str]
) -> Iterator[tuple[Base, set[str]]]:
    """The loops with a ``!$fort private`` comment that stand in no other such loop, with its names."""
    for node in nodes:
        if kind_of(node) == LOOP and (names := _marked(node, lines)):
            yield node, names
        elif hasattr(node, "content"):
            yield from _marked_loops(node.content, lines)


def _own_line(lines: Sequence[str], node: Base) -> bool:
    """Whether a statement stands on a line of its own, without a label or a name."""
    first, last = line_span(node)
    return (
        first == last
        and not shares_lines(lines[first - 1 : first])
        and getattr(node.item, "label", None) is None
        and getattr(node.item, "name", None) is None
    )


def _names(node: Base | None) -> Counter[str]:
    """How often each lower-case name stands in a part of a tree."""
    return Counter(
        str(item).lower() for item in walk(node) if kind_of(item) == "Name"
    )


def _changed(nodes: Iterable[Base], names: Names) -> set[str]:
    """The names that statements may give a value: assigned, counted by a loop, or handed to a procedure."""
    found: set[str] = set()
    for node in nodes:
        for item in walk(node):
            kind = kind_of(item)
            if kind in {"Assignment_Stmt", "Pointer_Assignment_Stmt"}:
                found.update(names_in(item.items[0])[:1])
            elif (
                kind == "Nonlabel_Do_Stmt"
                and (variable := do_variable(item)) is not None
            ):
                found.add(variable)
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


class _Dimension(NamedTuple):
    """The texts of the lower and the upper bound of a dimension."""

    lower: str
    upper: str


def _dimensions(bounds: str) -> list[_Dimension] | None:
    """Each dimension of explicit bounds; None for any other bounds."""
    found: list[_Dimension] = []
    for first, last in top_level_parts(bounds, ","):
        text = bounds[first:last]
        sides = top_level_parts(text, ":")
        if len(sides) > 2 or not text or "*" in text.split(":")[-1][:1]:
            return None
        lower, upper = (
            (text[: sides[0][1]], text[sides[1][0] :])
            if len(sides) == 2
            else ("1", text)
        )
        if not lower or not upper or upper == "*":
            return None
        found.append(_Dimension(lower, upper))
    return found


def _identifiers(text: str, names: Names) -> set[str]:
    """The names of variables in an expression's text: not its intrinsic functions."""
    found: set[str] = set()
    for match in _NAME.finditer(text):
        name = match.group(0).lower()
        if (
            text[match.end() :].lstrip().startswith("(")
            and name in ELEMENTAL | _INQUIRIES
            and names.find(name) is None
        ):
            continue
        found.add(name)
    return found


def _constant(text: str, names: Names) -> bool:
    """Whether an expression names nothing but constants."""
    return all(
        (declared := names.find(name)) is not None
        and "parameter" in declared.attributes
        for name in _identifiers(text, names)
    )


def _stable(
    text: str, names: Names, own: Collection[str], changed: Collection[str]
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
            and declared.bounds is not None
            and match.group(2).lower() in own
            and not re.search(r"\b(allocatable|pointer)\b", declared.attributes)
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
            "parameter" in declared.attributes
            or (name in own and name not in changed)
        )
        for name in _identifiers(rest, names)
    )


class _Private:
    """A procedure whose loops an OpenMP directive gave private names: the loops, and what its names stand for."""

    def __init__(
        self,
        scope: Procedure,
        execution: Base,
        lines: Sequence[str],
        loops: Sequence[tuple[Base, set[str]]],
        modules: Modules,
    ) -> None:
        self.scope, self.execution, self.lines = scope, execution, lines
        # The names of each loop's comment, by the loop's id.
        self.named = {id(loop): marked for loop, marked in loops}
        self.mentions = {
            id(loop): _names(loop) for loop, _marked_names in loops
        }
        # Each loop with the private names it uses: a directive may name what its loop never touches.
        self.loops = [
            (loop, marked & self.mentions[id(loop)].keys())
            for loop, marked in loops
        ]
        self.own, self.dummies = (
            declarations_of(scope.node),
            set(dummy_names(scope.node)),
        )
        self.names = Names(scope, modules)
        self.specification = part_of(scope.node, "Specification_Part")
        # How often the statements and the specifications name each name.
        self.used, self.specified = (
            _names(execution),
            _names(self.specification),
        )
        internal = part_of(scope.node, "Internal_Subprogram_Part")
        # What the internal procedures name of this one's, and what they may change: not what they declare.
        self.inner: set[str] = set()
        self.changed = _changed(execution.content, self.names)
        for item in internal.content if internal is not None else ():
            if kind_of(item) in {
                "Subroutine_Subprogram",
                "Function_Subprogram",
            }:
                theirs = set(declarations_of(item))
                self.inner |= _names(item).keys() - theirs
                self.changed |= _changed((item,), self.names) - theirs
        self._within: dict[int, set[str]] = {}

    def within(self, loop: Base) -> set[str]:
        """The names that the statements of a loop may give a value."""
        if id(loop) not in self._within:
            self._within[id(loop)] = _changed((loop,), self.names)
        return self._within[id(loop)]

    def dimensions(self, name: str) -> list[_Dimension] | None:
        """The declared dimensions of a private array of run-time size that the procedure holds for itself, or None."""
        declared = self.own.get(name)
        if (
            declared is None
            or declared.bounds is None
            or name in self.dummies
            or declared.initialized
            or declared.attributes.replace(",", "").strip()
            or not _TYPES.match(declared.dtype)
        ):
            return None
        dimensions = _dimensions(declared.bounds)
        if dimensions is None or all(
            _constant(bound, self.names)
            for pair in dimensions
            for bound in pair
        ):
            return None
        return dimensions

    def obstacle(self, name: str) -> str | None:
        """Why a private array cannot get a dimension for the loops it is private to; None where it can."""
        mine = [loop for loop, marked in self.loops if name in marked]
        if self.used[name] != sum(
            self.mentions[id(loop)][name] for loop in mine
        ):
            return "it is used outside the loops that make it private"
        if name in self.inner:
            return "an internal procedure names it"
        if self.specified[name] != 1:
            return "another declaration names it"
        if len({len(Loop(loop).chain()) for loop in mine}) != 1:
            return "its loops do not stand as deep in one another everywhere"
        for loop in mine:
            for level in Loop(loop).chain():
                limits = level.limits
                if level.counter is None or (
                    len(limits) == 3 and normalized(limits[2]) != "1"
                ):
                    return "a loop around it does not count by one"
                if not _own_line(self.lines, level.statement) or not _own_line(
                    self.lines, level.end
                ):
                    return "a loop around it does not open and close on lines of their own"
                if {
                    item for bound in limits for item in names_in(bound)
                } & self.within(loop):
                    return "the bounds of a loop around it change while the loops run"
            if any(
                kind_of(item) in {"Exit_Stmt", "Cycle_Stmt"}
                and item.items[1] is not None
                for item in walk(loop)
            ):
                return "a statement leaves a named loop"
        return None


def _declared_bounds(
    private: _Private, chosen: Mapping[str, list[_Dimension]], numbers: Numbered
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The bounds each chosen array is allocated with, and the variables that take the bounds which may change.

    The bounds an array is declared with are those of the call's start: a
    value that the procedure or what it calls may change is taken then.
    """
    taken: dict[str, str] = {}
    bounds: dict[str, list[str]] = {}
    for name, dimensions in chosen.items():
        bounds[name] = []
        for dimension in dimensions:
            pair: list[str] = []
            for bound in dimension:
                if not _stable(
                    bound, private.names, private.own, private.changed
                ):
                    if bound not in taken:
                        taken[bound] = numbers.fresh()
                    bound = taken[bound]
                pair.append(bound)
            bounds[name].append(":".join(pair))
    return bounds, taken


def _redeclared(
    private: _Private, chosen: Mapping[str, list[_Dimension]]
) -> list[Edit]:
    """The edits that declare the chosen arrays allocatable, with a dimension more for each loop that carries them."""
    edits: list[Edit] = []
    for declaration in type_declarations(private.scope.node):
        others, mine = declaration.split(chosen)
        if not mine:
            continue
        first, last = line_span(declaration.statement)
        indent = indent_of(private.lines[first - 1])
        replacement = (
            wrapped(declaration.text(others), indent) if others else []
        )
        for entity in mine:
            name = str(entity.items[0])
            rank = len(chosen[name.lower()]) + next(
                len(Loop(loop).chain())
                for loop, marked in private.loops
                if name.lower() in marked
            )
            replacement.append(
                declaration.written(
                    indent,
                    [f"{name}({', '.join([':'] * rank)})"],
                    ["allocatable"],
                )
            )
        edits.append(Edit(first, last, replacement))
    return edits


class _Layout(Exception):
    """A use of an array cannot be written with the loops' dimensions among its own."""


# The number of a dimension, as the last argument of an inquiry.
_DIMENSION = re.compile(r",\s*(\d+)\s*\)")


def _layouts(
    loop: Base, ranks: Mapping[str, int], controls: Sequence[str]
) -> dict[str, list[str | None]]:
    """Where the dimensions of each private array of a loop stand: a loop's variable, or None for one of its own.

    The loops' dimensions follow the array's own, unless the statements that
    use an array whole name sections of other arrays that all hold one
    element for each of its own, at one place among the variables of the
    loops: the array is then laid out like those.
    """
    found: dict[int, set[tuple[str | None, ...]]] = {}
    for statement in walk(loop):
        if kind_of(statement) != "Assignment_Stmt":
            continue
        whole = {
            ranks[str(item).lower()]
            for item in walk(statement)
            if kind_of(item) == "Name"
            and str(item).lower() in ranks
            and not (
                kind_of(item.parent) == "Part_Ref"
                and item.parent.items[0] is item
            )
        }
        for part in walk(statement) if whole else ():
            if (
                kind_of(part) != "Part_Ref"
                or str(part.items[0]).lower() in ranks
            ):
                continue
            subscripts = subscripts_of(part)
            if not any(
                kind_of(item) == "Subscript_Triplet" for item in subscripts
            ):
                continue
            layout = tuple(
                None
                if kind_of(item) == "Subscript_Triplet"
                and normalized(item) == ":"
                else normalized(item)
                for item in subscripts
            )
            named = [entry for entry in layout if entry is not None]
            if (
                sorted(named) == sorted(controls)
                and layout.count(None) in whole
            ):
                found.setdefault(layout.count(None), set()).add(layout)
    return {
        name: list(next(iter(found[rank])))
        if len(found.get(rank, ())) == 1
        else [None] * rank + list(controls)
        for name, rank in ranks.items()
    }


def _subscripted(
    code: Code, name: str, layout: Sequence[str | None], procedure: str
) -> None:
    """Give every use of an array in ``code`` the subscripts of the loops that carry it, where ``layout`` has them.

    Raises ``_Layout`` where a use cannot be written with them among the array's own.
    """
    own = [place for place, entry in enumerate(layout) if entry is None]
    # The loops' dimensions after the array's own are added to what is there.
    appended = own == list(range(len(own)))
    suffix = ", ".join(entry for entry in layout if entry is not None)
    for match in name_pattern(name).finditer(code.masked):
        following = code.after(match.end())
        inquiry = called_before(code.masked, match.start())
        if code.masked[following : following + 1] == "(":
            closing = code.closing(following)
            if appended:
                code.change(closing, closing, ", " + suffix)
                continue
            inside = code.text[following + 1 : closing]
            parts = [
                inside[first:last].strip()
                for first, last in top_level_parts(
                    code.masked[following + 1 : closing], ","
                )
            ]
            if "\n" in inside or len(parts) != len(own):
                raise _Layout
            given = iter(parts)
            code.change(
                following + 1,
                closing,
                ", ".join(
                    next(given) if entry is None else entry for entry in layout
                ),
            )
        elif (
            inquiry in _INQUIRIES
            and code.masked[following : following + 1] == ","
        ):
            if appended:
                continue  # The bounds of its own dimensions are what they were.
            dimension = _DIMENSION.match(code.masked, following)
            if dimension is None or not 1 <= int(dimension.group(1)) <= len(
                own
            ):
                raise _Layout
            code.change(
                dimension.start(1),
                dimension.end(1),
                str(own[int(dimension.group(1)) - 1] + 1),
            )
        elif (
            inquiry == "size"
            and len(own) == 1
            and code.masked[following : following + 1] == ")"
        ):
            code.change(match.end(), match.end(), f", {own[0] + 1}")
        elif code.masked[following : following + 1] == "&":
            raise _Refused(
                procedure,
                name,
                "a line ends between its name and its subscripts",
            )
        else:
            code.change(
                match.end(),
                match.end(),
                "("
                + ", ".join(":" if entry is None else entry for entry in layout)
                + ")",
            )


def _extend(
    text: str,
    selected: Selected,
    modules: Modules,
    refused: dict[str, dict[str, str]],
) -> tuple[str, dict[str, _Plan], list[PrivateArrayRecord]]:
    """Give the private arrays of run-time size their further dimensions and their allocations.

    An array that cannot get them is noted in ``refused`` with the reason.
    """
    rewrite = Rewrite(text, selected)
    lines, edits = rewrite.lines, rewrite.edits
    plans: dict[str, _Plan] = {}
    records: list[PrivateArrayRecord] = []
    numbers = Numbered(Prefix.PRIVATE_BOUND)
    for scope, execution in rewrite.procedures():
        marked_loops = list(_marked_loops(execution.content, lines))
        if not marked_loops:
            continue
        private = _Private(scope, execution, lines, marked_loops, modules)
        chosen: dict[str, list[_Dimension]] = {}
        for name in sorted(
            {name for _loop, marked in private.loops for name in marked}
        ):
            dimensions = private.dimensions(name)
            if dimensions is None or name in refused.get(scope.qualified, {}):
                continue
            reason = private.obstacle(name)
            if reason is not None:
                refused.setdefault(scope.qualified, {})[name] = reason
                continue
            chosen[name] = dimensions
        if not chosen:
            continue
        plan = plans[scope.qualified] = _Plan(
            {
                name: private.own[name].dtype.lower().startswith("logical")
                for name in chosen
            }
        )
        margin = heading_margin(scope.node, lines)
        declared_bounds, taken = _declared_bounds(private, chosen, numbers)
        if taken:
            first = line_span(
                next(
                    item
                    for item in execution.content
                    if kind_of(item) != "Comment"
                )
            )[0]
            edits.append(
                Edit.before(
                    first,
                    [
                        f"{margin}{name} = {bound}\n"
                        for bound, name in taken.items()
                    ],
                )
            )
            rewrite.declare(
                scope.node,
                [f"integer :: {', '.join(taken.values())}"],
                margin,
                wrap=True,
            )
        edits += _redeclared(private, chosen)
        for loop, marked in private.loops:
            mine = sorted(name for name in chosen if name in marked)
            if not mine:
                continue
            chain = Loop(loop).chain()
            controls = [level for level in chain if level.counter is not None]
            plan.depths.append(len(chain))
            first, last = line_span(loop)
            indent = indent_of(lines[first - 1])
            carried = {
                str(
                    level.variable
                ): f"{spaced(level.limits[0])}:{spaced(level.limits[1])}"
                for level in controls
            }
            ranks = {name: len(chosen[name]) for name in mine}
            layouts = _layouts(loop, ranks, list(carried))
            try:
                code = Code(lines[first - 1 : last])
                for name in mine:
                    _subscripted(code, name, layouts[name], scope.qualified)
            except _Layout:
                # The loops' dimensions go after the arrays' own, where every use can take them.
                layouts = {
                    name: [None] * rank + list(carried)
                    for name, rank in ranks.items()
                }
                code = Code(lines[first - 1 : last])
                for name in mine:
                    _subscripted(code, name, layouts[name], scope.qualified)
            rewritten = code.lines()
            kept = sorted(
                (private.named[id(loop)] - set(mine))
                | {str(level.variable) for level in controls}
            )
            rewritten[0] = PRIVATE_MARKER.sub(
                lambda _match, kept=kept: private_marker(kept), rewritten[0]
            )
            allocations: list[str] = []
            for name in mine:
                bounds = iter(declared_bounds[name])
                allocations += wrapped(
                    "allocate({}({}))".format(
                        name,
                        ", ".join(
                            next(bounds) if entry is None else carried[entry]
                            for entry in layouts[name]
                        ),
                    ),
                    indent,
                )
            edits.append(
                Edit(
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
    return rewrite.result(), plans, records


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


def _lowered(text: str, plans: dict[str, _Plan], modules: Modules) -> str:
    """Write the array assignments that name an expanded array as their loops."""
    rewrite = Rewrite(text, Selected.of(plans))
    lines, edits = rewrite.lines, rewrite.edits
    numbers = Numbered(Prefix.PRIVATE_NEST)
    for scope, execution in rewrite.procedures():
        plan = plans[scope.qualified]
        names = Names(scope, modules)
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
                if getattr(
                    node.item, "label", None
                ) is not None or shares_lines(lines[first - 1 : last]):
                    continue
                indent = indent_of(lines[first - 1])
                try:
                    made = loop_nest(
                        statement,
                        names,
                        numbers.next,
                        indent + (INDENT if condition is not None else ""),
                        prefix=numbers.prefix,
                    )
                except Unchanged:
                    continue
                if made is None:
                    continue
                numbers.take()
                nest, variables = made.lines, made.variables
                if condition is not None:
                    nest = [
                        *wrapped(f"if ({condition}) then", indent),
                        *nest,
                        indent + "end if\n",
                    ]
                edits.append(Edit(first, last, nest))
                added += variables
        rewrite.declare(
            scope.node,
            [f"integer :: {', '.join(added)}"] if added else [],
            wrap=True,
        )
    return rewrite.result()


def _integers(text: str, plans: dict[str, _Plan]) -> str:
    """Keep the expanded LOGICAL arrays as INTEGER ones and zeros."""
    if not any(
        logical for plan in plans.values() for logical in plan.arrays.values()
    ):
        return text
    rewrite = Rewrite(text, Selected.of(plans))
    lines, edits = rewrite.lines, rewrite.edits
    for scope, execution in rewrite.procedures():
        logical = {
            name
            for name, is_logical in plans[scope.qualified].arrays.items()
            if is_logical
        }
        if not logical:
            continue
        for declaration in type_declarations(scope.node):
            if declaration.split(logical)[1]:
                first, last = line_span(declaration.statement)
                entities = ", ".join(map(str, declaration.entities))
                edits.append(
                    Edit(
                        first,
                        last,
                        [
                            f"{indent_of(lines[first - 1])}integer, allocatable :: {entities}\n"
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
                    for subscript in subscripts_of(item)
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
            for match in name_pattern(sorted(logical), r"\s*\(").finditer(
                code.masked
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
            edits.append(Edit(first, last, code.lines()))
    return rewrite.result()


class _Uses:
    """What one statement of a loop's body names: scalars it sets, loop variables, free names, and array elements."""

    def __init__(self, statement: Base, names: Names):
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
            raise Unchanged("a statement of another kind")
        if kind == "Comment":
            return
        if kind == LOOP:
            loop = Loop(node)
            if loop.variable is None:
                raise Unchanged("a loop that does not count")
            for item in loop.limits:
                self._visit(item, bound, counted)
            self.counted.add(loop.variable)
            for item in loop.body():
                self._visit(item, bound | {loop.variable}, True)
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
                raise Unchanged(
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
                raise Unchanged("a function is called")
            self.references.setdefault(name, []).append(
                [normalized(item) for item in subscripts_of(node)]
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
            raise Unchanged("more than variables and elements")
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


def _invariant(node: object, names: Names, changed: Collection[str]) -> bool:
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
        except Unchanged:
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


class _Guard(NamedTuple):
    """An IF construct of one branch: its condition, and the lines of its IF and its END IF statement."""

    condition: Base
    opens: int
    closes: int


def _condition(statement: Base, lines: Sequence[str]) -> _Guard | None:
    """The IF construct of one branch that a statement is, where its IF and END IF stand on lines of their own."""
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
    return _Guard(
        parts[0].items[0], line_span(parts[0])[0], line_span(parts[-1])[0]
    )


def _split(text: str, plans: dict[str, _Plan], modules: Modules) -> str:
    """Give the statements of the innermost carrying loop the loops each for itself, where that changes nothing.

    A statement that then stands alone in the loops under a condition that
    stays the same while they run takes the condition outside them.
    """
    rewrite = Rewrite(text, Selected.of(plans))
    lines, edits = rewrite.lines, rewrite.edits
    for scope, execution in rewrite.procedures():
        plan = plans[scope.qualified]
        names = Names(scope, modules)
        for loop, depth in zip(
            _nests(execution, plan, lines), plan.depths, strict=True
        ):
            chain = Loop(loop).chain(depth)
            statements = chain[-1].body()
            carried = [
                level.variable for level in chain if level.variable is not None
            ]
            if not statements:
                continue
            try:
                uses = [_Uses(statement, names) for statement in statements]
            except Unchanged:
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
                and _invariant(found.condition, names, changed)
            }
            if len(starts) < 2 and not outside:
                continue
            openings = [line_span(level.statement)[0] for level in chain]
            closings = [line_span(level.end)[0] for level in chain]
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
            edits.append(Edit(first, last, replacement))
    return rewrite.result()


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
    selected = Selected.of(procedures)
    if PRIVATE_MARKER.search(text) is None or not selected.may_hold(text):
        return text, []
    modules = Modules(text, sources)
    refused: dict[str, dict[str, str]] = {}
    while True:
        try:
            extended, plans, records = _extend(text, selected, modules, refused)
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
