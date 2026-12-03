"""Take back two things a loop nest does for the cache of a CPU.

A nest that is written for a cache works through its points strip by strip,
and keeps what one strip needs twice in a scratch array that fits the cache:

    !$omp parallel do private(i, li, line)
    do bi = 1, n, strip
      do i = bi - 1, min(bi + strip - 1, n) + 1
        li = i - bi + 1
        line(li) = u(i) * u(i)
      end do
      do i = bi, min(bi + strip - 1, n)
        li = i - bi + 1
        v(i) = line(li + 1) - line(li - 1)
      end do
    end do

On a device every point is computed for itself. Its loops count through the
points, and it has no cache for a scratch array to fit.

``forward_scratch_arrays`` reads a scratch array as what defines it. The
array is one that an OpenMP directive made private and that no dimension for
the iterations could be given to (``compiler.resident.private_arrays`` has
been through the source before). One perfect nest assigns each of its
elements once, by statements that hold nothing but assignments; what follows
that nest in the same block reads elements, and every element it reads is
shown to be one the nest assigned in the same pass through the block. Each
read then becomes the expression that defined the element, and the nest
goes:

      do i = bi, min(bi + strip - 1, n)
        li = i - bi + 1
        v(i) = (u(i + 1) * u(i + 1)) - (u(i - 1) * u(i - 1))
      end do

``join_strips`` then makes one loop of a loop over strips and the loop over
the points of a strip, for each of the loops that the directive let run in
any order, where nothing but the bounds names the strip:

    do i = 1, n

A step that is no positive constant is asked first, since no strip runs with
a step below one.

Both leave an array or a loop as it is where one of these things cannot be
shown, and say so in their records.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ancestors,
    index_of,
    kind_of,
    statement_of,
)
from compiler.resident.editing import Edit, comment_of, indent_of, wrapped
from compiler.resident.procedures import (
    LOOP,
    NEST_STATEMENTS,
    Loop,
    Place,
    Procedure,
    Rewrite,
    line_span,
    names_in,
    normalized,
)
from compiler.scopes.segments import (
    PRIVATE_MARKER,
    collapsed_loops,
    private_marker,
    private_names,
)

from .forms import Form, choice, equal, form_of, never_above, parse_expression
from .names import Modules, Names, Unchanged, subscripts_of

# How many scalars deep a subscript is followed to the statements that give them their values.
_SCALARS_FOLLOWED = 8


class ScratchRecord(TypedDict):
    """A private scratch array: ``forwarded``, with the ``line`` of the loop it was private to, or the ``reason`` it stays."""

    procedure: str
    array: str
    line: NotRequired[int]
    forwarded: NotRequired[bool]
    reason: NotRequired[str]


class StripRecord(Place):
    """A nest over strips at ``line`` whose ``loops`` were joined with the loops over their points."""

    loops: int


class _Counted(NamedTuple):
    """How a DO construct counts: its variable in lower case, its bounds and its step, None where it has none."""

    variable: str
    lower: Base
    upper: Base
    step: Base | None


def _counted(node: Base) -> _Counted:
    """How a DO construct counts; ``Unchanged`` for one that does not."""
    loop = Loop(node)
    limits = loop.limits
    if loop.variable is None or len(limits) not in {2, 3}:
        raise Unchanged("a loop does not count")
    return _Counted(
        loop.variable,
        limits[0],
        limits[1],
        limits[2] if len(limits) == 3 else None,
    )


def _assigned(nodes: Iterable[Base]) -> set[str]:
    """The names that statements give a value: scalars and arrays they assign, and the variables of their loops."""
    found: set[str] = set()
    for node in nodes:
        for item in walk(node):
            if kind_of(item) == "Assignment_Stmt":
                found.update(names_in(item.items[0])[:1])
            elif kind_of(item) == "Loop_Control" and item.items[1]:
                found.add(str(item.items[1][0]).lower())
    return found


# The statements that open a part of a construct: what stands before one is not always run before what follows.
_PARTS = frozenset(
    {
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "Select_Case_Stmt",
        "Case_Stmt",
        "Where_Construct_Stmt",
        "Elsewhere_Stmt",
        "Masked_Elsewhere_Stmt",
    }
)


def _before(node: Base, top: Base) -> Iterator[Base]:
    """The statements that always run before ``node`` in the pass through the loops and branches it stands in."""
    while node is not top and node.parent is not None:
        siblings = (
            node.parent.content if hasattr(node.parent, "content") else ()
        )
        place = next(
            (index for index, item in enumerate(siblings) if item is node), 0
        )
        for item in reversed(siblings[:place]):
            if kind_of(item) in _PARTS:
                break
            yield item
        node = node.parent


def _has_value(reference: Base, top: Base) -> bool:
    """Whether a name is given its value where it is read: by a loop it stands in, or by a statement before it."""
    name = str(reference).lower()
    statement = statement_of(reference)
    if (
        kind_of(statement) == "Assignment_Stmt"
        and statement.items[0] is reference
    ):
        return True
    if (
        kind_of(statement) == "Nonlabel_Do_Stmt"
        and kind_of(statement.items[1]) == "Loop_Control"
        and statement.items[1].items[1]
        and statement.items[1].items[1][0] is reference
    ):
        return True
    node = statement
    while node is not top and node.parent is not None:
        node = node.parent
        if kind_of(node) == LOOP and _counted(node).variable == name:
            return True
    return any(
        kind_of(item) == "Assignment_Stmt" and normalized(item.items[0]) == name
        for item in _before(statement, top)
    )


# What may follow a nest that assigns a scratch array, in its block.
_ACTIONS = NEST_STATEMENTS | {"Continue_Stmt", "Cycle_Stmt", "Comment"}


def _name_pattern(names: Iterable[str]) -> re.Pattern[str]:
    return re.compile(
        r"(?<![\w%])(?<!\d\.)("
        + "|".join(re.escape(name) for name in sorted(names))
        + r")(?!\w)",
        re.IGNORECASE,
    )


class _Range(NamedTuple):
    """A loop that counts by one: its variable and its bounds."""

    variable: str
    lower: Form
    upper: Form


class _Place(NamedTuple):
    """A subscript of an assigned element: the variable of the loop that runs it, and what is added to it."""

    variable: str
    added: Form


class _Element(NamedTuple):
    """The elements a nest assigns of one array: their subscripts, and the text of what an element is."""

    places: list[_Place]
    text: str


class _Producer:
    """A perfect nest that assigns scratch arrays element by element, and what each element is."""

    def __init__(self, nest: Base, names: Names, block: Sequence[Base]) -> None:
        self.nest = nest
        self.loops: list[_Range] = []
        chain = Loop(nest).chain()
        for loop in chain:
            counted = _counted(loop.node)
            if counted.step is not None:
                raise Unchanged(
                    "the nest that assigns it does not count by one"
                )
            self.loops.append(
                _Range(
                    counted.variable,
                    form_of(counted.lower),
                    form_of(counted.upper),
                )
            )
        statements = chain[-1].body()
        if any(kind_of(item) != "Assignment_Stmt" for item in statements):
            raise Unchanged(
                "the nest that assigns it holds more than assignments"
            )
        self.variables = [variable for variable, _lower, _upper in self.loops]
        changed = _assigned(block)
        for _variable, lower, upper in self.loops:
            if (lower.names() | upper.names()) & changed:
                raise Unchanged(
                    "the bounds of the nest that assigns it change in the block"
                )
        # The scalars of the nest's statements: as sums of its variables where they are sums, and as text.
        sums: dict[str, Form] = {}
        texts: dict[str, str] = {}
        self.scalars: set[str] = set()
        self.elements: dict[str, _Element] = {}
        for statement in statements:
            target, value = statement.items[0], statement.items[2]
            text = str(value)
            if "'" in text or '"' in text:
                raise Unchanged(
                    "the nest that assigns it holds a character constant"
                )
            if texts:
                text = _name_pattern(texts).sub(
                    lambda match: "(" + texts[match.group(1).lower()] + ")",
                    text,
                )
            if kind_of(target) == "Name":
                name = str(target).lower()
                if (
                    name in self.scalars
                    or name in self.variables
                    or not names.own_scalar(name)
                ):
                    raise Unchanged(f"the nest that assigns it changes {name}")
                self.scalars.add(name)
                texts[name] = text
                with suppress(Unchanged):
                    sums[name] = form_of(value).given(sums)
                continue
            if kind_of(target) != "Part_Ref":
                raise Unchanged(
                    "the nest that assigns it assigns more than scalars and elements"
                )
            array = str(target.items[0]).lower()
            if array in self.elements:
                raise Unchanged(f"{array} is assigned twice")
            places: list[_Place] = []
            for subscript in subscripts_of(target):
                if kind_of(subscript) == "Subscript_Triplet":
                    raise Unchanged(f"{array} is assigned by sections")
                form = form_of(subscript).given(sums)
                counted = [
                    variable
                    for variable in self.variables
                    if variable in form.terms
                ]
                if len(counted) != 1 or form.terms[counted[0]] != 1:
                    raise Unchanged(
                        f"a subscript of {array} is not one variable of the loops and what is added to it"
                    )
                added = form.plus(form.only(counted[0]), -1)
                if added.names() & (changed | self.scalars):
                    raise Unchanged(
                        f"a subscript of {array} changes in the block"
                    )
                places.append(_Place(counted[0], added))
            if sorted(variable for variable, _added in places) != sorted(
                self.variables
            ):
                raise Unchanged(
                    f"{array} has no element for each iteration of the nest that assigns it"
                )
            # What the element is made of may not change before it is read.
            used = set(names_in(parse_expression(text)))
            if used & (changed - set(self.variables)):
                raise Unchanged(
                    f"what {array} is assigned from changes in the block"
                )
            self.elements[array] = _Element(places, text)

    def bounds(self, variable: str) -> tuple[Form, Form]:
        return next(
            (lower, upper)
            for name, lower, upper in self.loops
            if name == variable
        )


def _reads(
    producer: _Producer,
    array: str,
    reference: Base,
    top: Base,
    block: Sequence[Base],
) -> str:
    """What an element that is read was assigned: the defining expression at the place of the read."""
    places, text = producer.elements[array]
    subscripts = subscripts_of(reference)
    if len(subscripts) != len(places) or any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts
    ):
        raise Unchanged(f"{array} is read by more than its elements")
    statement = statement_of(reference)
    if kind_of(statement) == "Nonlabel_Do_Stmt":
        raise Unchanged(f"{array} is read by the bounds of a loop")
    # The loops the read stands in, inside the block, and what the scalars before it are.
    loops: dict[str, tuple[Form, Form]] = {}
    node = statement
    while node is not top:
        node = node.parent
        if kind_of(node) == LOOP:
            counted = _counted(node)
            if counted.step is not None:
                raise Unchanged(
                    f"a loop that reads {array} does not count by one"
                )
            loops[counted.variable] = (
                form_of(counted.lower),
                form_of(counted.upper),
            )
    changed = _assigned(block)

    def value(form: Form, place: Base, depth: int = 0) -> Form:
        """The form in the variables of the loops, with each scalar as the one statement before ``place`` gives it."""
        known: dict[str, Form] = {}
        for name in sorted(form.names() & changed - set(loops)):
            given = [
                item
                for item in walk(top)
                if kind_of(item) == "Assignment_Stmt"
                and normalized(item.items[0]) == name
            ]
            before = [
                item
                for item in _before(place, top)
                if any(item is other for other in given)
            ]
            if len(given) != 1 or len(before) != 1 or depth > _SCALARS_FOLLOWED:
                raise Unchanged(
                    f"{name}, in a subscript of {array}, has no one value where it is read"
                )
            known[name] = value(form_of(given[0].items[2]), given[0], depth + 1)
        return form.given(known)

    shifted: dict[str, str] = {}
    for (variable, added), subscript in zip(places, subscripts, strict=True):
        index = value(form_of(subscript), statement).plus(added, -1)
        lower, upper = producer.bounds(variable)
        counted = [name for name in loops if name in index.terms]
        low = high = index
        if len(counted) == 1 and abs(index.terms[counted[0]]) == 1:
            first, last = (
                value(bound, _loop_of(statement, counted[0], top))
                for bound in loops[counted[0]]
            )
            if (first.names() | last.names()) & set(loops):
                raise Unchanged(
                    f"a loop that reads {array} is bounded by another"
                )
            ends = {counted[0]: first}, {counted[0]: last}
            low, high = (
                index.given(end)
                for end in (
                    ends if index.terms[counted[0]] == 1 else ends[::-1]
                )
            )
        elif counted:
            raise Unchanged(
                f"a subscript of {array} is not one variable of the loops and what is added to it"
            )
        if not (never_above(lower, low) and never_above(high, upper)):
            raise Unchanged(
                f"{array} may be read where the nest before did not assign it"
            )
        shifted[variable] = index.text()
    return _name_pattern(shifted).sub(
        lambda match: "(" + shifted[match.group(1).lower()] + ")", text
    )


def _loop_of(node: Base, variable: str, top: Base) -> Base:
    while node is not top:
        node = node.parent
        if kind_of(node) == LOOP and _counted(node).variable == variable:
            return node
    raise Unchanged("a loop is not found")


def _scratch(
    scope: Procedure, lines: Sequence[str], names: Names
) -> dict[str, int]:
    """The private arrays of run-time size that a procedure holds as it declares them, by the line of their loop."""
    found: dict[str, int] = {}
    for node in walk(scope.node, Fortran2003.Block_Nonlabel_Do_Construct):
        first = line_span(Loop(node).statement)[1]
        for name in sorted(private_names(comment_of(lines[first - 1]))):
            declared = names.own.get(name)
            if (
                declared is not None
                and declared.bounds is not None
                and names.private(name)
                and re.search(r"[a-z]", declared.bounds)
            ):
                found.setdefault(name, first)
    return found


def _block(nest: Base) -> tuple[list[Base], list[Base]]:
    """The statements that one pass runs through with a nest, and those of them after it."""
    # A loop's own statement is none of them.
    block = [
        item
        for item in nest.parent.content
        if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"}
    ]
    return block, block[index_of(block, nest) + 1 :]


class _Assigning(NamedTuple):
    """A nest that assigns scratch arrays, and those arrays."""

    nest: Base
    arrays: list[str]


class _Rewritten(NamedTuple):
    """A statement that reads scratch arrays, and its text with what defines the elements in their place."""

    statement: Base
    text: str


@dataclass
class _Plan:
    """A nest that assigns scratch arrays and goes: its arrays, and the statements that read them, by their id."""

    nest: Base
    arrays: list[str]
    rewritten: dict[int, _Rewritten]


class _Forwarding:
    """The scratch arrays of a procedure, the nests that assign them, and why an array stays as it is."""

    def __init__(
        self, execution: Base, scratch: Collection[str], names: Names
    ) -> None:
        self.execution, self.names = execution, names
        self.reasons: dict[str, str] = {}
        # The nests that assign each array: a procedure may use one scratch array in several blocks, each of
        # which assigns it before it reads it. And the arrays of each nest, by the nest's id.
        self.assigning: dict[str, list[Base]] = {}
        self.nests: dict[int, _Assigning] = {}
        for array in sorted(scratch):
            for statement in walk(execution, Fortran2003.Assignment_Stmt):
                if names_in(statement.items[0])[:1] != [array]:
                    continue
                if kind_of(statement.parent) != LOOP:
                    self.reasons[array] = (
                        "a statement outside the loops assigns it"
                    )
                    continue
                nest = statement.parent
                while (
                    kind_of(nest.parent) == LOOP
                    and len(Loop(nest.parent).body()) == 1
                ):
                    nest = nest.parent
                arrays = self.nests.setdefault(
                    id(nest), _Assigning(nest, [])
                ).arrays
                if array not in arrays:
                    arrays.append(array)
                self.assigning.setdefault(array, []).append(nest)
            if array not in self.assigning:
                self.reasons.setdefault(array, "nothing assigns it")

    def _owner(self, name: Base, array: str) -> Base | None:
        """The nest that assigns the element a use of the array names: the one it stands in, or after in its block."""
        above = (*ancestors(name), name)
        for nest in self.assigning.get(array, ()):
            if any(part is nest for part in above) or any(
                part is item for item in _block(nest)[1] for part in above
            ):
                return nest
        return None

    def _reads(
        self, nest: Base, arrays: Collection[str]
    ) -> dict[int, _Rewritten]:
        """The statements that read what ``nest`` assigns, each with the defining expressions in place of the reads.

        Raises ``Unchanged`` where the nest has to stay.
        """
        block, later = _block(nest)
        if any(kind_of(item) in _PARTS for item in later):
            raise Unchanged(
                "the nest that assigns it stands in a branch that others follow"
            )
        producer = _Producer(nest, self.names, block)
        if sorted(producer.elements) != sorted(arrays):
            raise Unchanged("the nest that assigns it assigns other arrays too")
        for item in (nest, *later):
            for part in walk(item):
                if (
                    getattr(part, "item", None) is not None
                    and kind_of(part) not in _ACTIONS
                ):
                    raise Unchanged(
                        f"a {kind_of(part)} follows the nest that assigns it"
                    )
                if kind_of(part) == "Part_Ref" and not self.names.array(
                    str(part.items[0])
                ):
                    raise Unchanged(
                        f"{str(part.items[0]).lower()} may be a function"
                    )
        # Every use of the arrays that is this nest's: the assignment, and reads of elements in what follows.
        rewritten: dict[int, _Rewritten] = {}
        done: set[tuple[int, str]] = set()
        for name in walk(self.execution):
            if kind_of(name) != "Name" or str(name).lower() not in arrays:
                continue
            array = str(name).lower()
            mine = self._owner(name, array)
            if mine is None:
                raise Unchanged(
                    f"{array} is used where no nest of its block assigned it before"
                )
            if mine is not nest:
                continue
            if any(part is nest for part in ancestors(name)):
                if (
                    kind_of(name.parent) == "Part_Ref"
                    and statement_of(name).items[0] is name.parent
                ):
                    continue
                raise Unchanged(f"the nest that assigns {array} reads it")
            top = next(
                item
                for item in later
                if any(part is item for part in (*ancestors(name), name))
            )
            if (
                kind_of(name.parent) != "Part_Ref"
                or name.parent.items[0] is not name
            ):
                raise Unchanged(
                    f"{array} is used beyond the elements that the block reads after assigning them"
                )
            statement = statement_of(name)
            if kind_of(statement) == "Assignment_Stmt" and any(
                part is statement.items[0] for part in (*ancestors(name), name)
            ):
                raise Unchanged(f"{array} is assigned again")
            expression = _reads(producer, array, name.parent, top, block)
            if (id(statement), str(name.parent)) in done:
                continue  # The same element, read a second time by the statement.
            done.add((id(statement), str(name.parent)))
            text = (
                rewritten[id(statement)].text
                if id(statement) in rewritten
                else str(statement)
            )
            found = re.compile(r"(?<![\w%])" + re.escape(str(name.parent)))
            if not found.search(text):
                raise Unchanged(
                    f"a read of {array} is not found in its statement"
                )
            rewritten[id(statement)] = _Rewritten(
                statement,
                found.sub(lambda _match, new=expression: "(" + new + ")", text),
            )
        # Nothing else may depend on the nest: its scalars and variables get their values anew where they are read.
        for name in walk(self.execution):
            if (
                kind_of(name) == "Name"
                and str(name).lower()
                in {*producer.scalars, *producer.variables}
                and not any(part is nest for part in ancestors(name))
                and not _has_value(name, self.execution)
            ):
                raise Unchanged(
                    f"{str(name).lower()} keeps its value from the nest that assigns it"
                )
        return rewritten

    def plans(self) -> list[_Plan]:
        """The nests that go, with all their arrays: an array goes only if it goes from every block that uses it."""
        plans: dict[int, _Plan] = {}
        for nest, arrays in self.nests.values():
            try:
                plans[id(nest)] = _Plan(nest, arrays, self._reads(nest, arrays))
            except Unchanged as kept:
                for array in arrays:
                    self.reasons.setdefault(array, str(kept))
        while True:
            lost = [
                key
                for key, plan in plans.items()
                if any(array in self.reasons for array in plan.arrays)
            ]
            if not lost:
                return list(plans.values())
            for key in lost:
                for array in plans.pop(key).arrays:
                    self.reasons.setdefault(
                        array, "another array of the nest that assigns it stays"
                    )


def _forward(
    scope: Procedure, execution: Base, lines: Sequence[str], names: Names
) -> tuple[list[Edit], list[ScratchRecord], set[str]]:
    """The edits that forward the scratch arrays of a procedure, a record for each array, and the arrays forwarded."""
    changes: list[Edit] = []
    scratch = _scratch(scope, lines, names)
    forwarding = _Forwarding(execution, scratch, names)
    forwarded: set[str] = set()
    for plan in forwarding.plans():
        changes.append(Edit(*line_span(plan.nest), []))
        for statement, text in plan.rewritten.values():
            start, end = line_span(statement)
            changes.append(
                Edit(start, end, wrapped(text, indent_of(lines[start - 1])))
            )
        forwarded.update(plan.arrays)
    records: list[ScratchRecord] = [
        {
            "procedure": scope.qualified,
            "array": array,
            "line": scratch[array],
            "forwarded": True,
        }
        if array in forwarded
        else {
            "procedure": scope.qualified,
            "array": array,
            "reason": forwarding.reasons[array],
        }
        for array in sorted(scratch)
    ]
    return changes, records, forwarded


def forward_scratch_arrays(
    text: str, procedures: Iterable[str], sources: Sequence[str] = ()
) -> tuple[str, list[ScratchRecord]]:
    """Read the private scratch arrays of the selected procedures of one source as what defines them.

    ``procedures`` are ``module::name`` values or globs, as in a selection;
    ``sources`` are the texts of the project's other sources, where names
    that reach a procedure through USE statements are declared. Returns the
    new text and a record for each array (see the module).
    """
    rewrite = Rewrite.of(text, procedures, PRIVATE_MARKER)
    if rewrite is None:
        return text, []
    modules, lines, changes = (
        Modules(text, sources),
        rewrite.lines,
        rewrite.edits,
    )
    records: list[ScratchRecord] = []
    for scope, execution in rewrite.procedures():
        found, noted, forwarded = _forward(
            scope, execution, lines, Names(scope, modules)
        )
        records += noted
        changes += found
        if forwarded:
            # The arrays are no longer used: no loop needs to hear of them.
            first, last = line_span(scope.node)
            taken = {start for start, _end, _new in found}
            for number in range(first, last + 1):
                if number not in taken and PRIVATE_MARKER.search(
                    lines[number - 1]
                ):
                    kept = private_names(lines[number - 1]) - forwarded
                    changes.append(
                        Edit(
                            number,
                            number,
                            [
                                PRIVATE_MARKER.sub(
                                    lambda _match, kept=kept: private_marker(
                                        kept
                                    ),
                                    lines[number - 1],
                                )
                            ],
                        )
                    )
    return rewrite.result(ties_by_text=True), records


class _Strip(NamedTuple):
    """A loop over strips: its DO construct, its bounds and the width of a strip."""

    node: Base
    lower: Form
    upper: Form
    step: Form


def _strips(
    top: Base, lines: Sequence[str]
) -> tuple[list[_Strip], list[Base], str] | None:
    """The loops over strips that start at a loop, the loops over their points, and what must hold of the steps."""
    line = lines[line_span(Loop(top).statement)[1] - 1]
    allowed = collapsed_loops(comment_of(line))
    strips: list[_Strip] = []
    node = top
    while len(strips) < allowed:
        counted = _counted(node)
        inner = Loop(node).body()
        if counted.step is None or len(inner) != 1 or kind_of(inner[0]) != LOOP:
            break
        strips.append(
            _Strip(
                node,
                form_of(counted.lower),
                form_of(counted.upper),
                form_of(counted.step),
            )
        )
        node = inner[0]
    if not strips:
        return None
    points: list[Base] = []
    open_strips = {_counted(strip.node).variable: strip for strip in strips}
    while open_strips:
        if kind_of(node) != LOOP:
            return None
        counted = _counted(node)
        begin = form_of(counted.lower)
        if (
            counted.step is not None
            or len(begin.terms) != 1
            or begin.constant
            or next(iter(begin.terms)) not in open_strips
            or begin.terms[next(iter(begin.terms))] != 1
        ):
            return None
        strip = open_strips.pop(next(iter(begin.terms)))
        # The last point of the strip: min(strip + step - 1, the last point of all).
        end = begin.plus(strip.step).plus(Form(constant=1), -1)
        if not equal(form_of(counted.upper), choice("min", [end, strip.upper])):
            return None
        points.append(node)
        inner = Loop(node).body()
        if open_strips and len(inner) != 1:
            return None
        node = inner[0] if inner else node
    conditions = [
        f"{strip.step.text()} >= 1"
        for strip in strips
        if strip.step.terms or strip.step.constant < 1
    ]
    return strips, points, " .and. ".join(conditions)


def _unread(
    top: Base, execution: Base, private: set[str], names: Names
) -> list[Base]:
    """The statements of a nest that give a private scalar a value nothing reads."""
    read = {
        str(name).lower()
        for name in walk(execution)
        if kind_of(name) == "Name"
        and not (
            kind_of(statement_of(name)) == "Assignment_Stmt"
            and statement_of(name).items[0] is name
        )
    }
    return [
        item
        for item in walk(top)
        if kind_of(item) == "Assignment_Stmt"
        and kind_of(item.items[0]) == "Name"
        and str(item.items[0]).lower() in private - read
        and names.own_scalar(str(item.items[0]).lower())
        and all(
            names.array(str(part.items[0]))
            for part in walk(item.items[2])
            if kind_of(part) == "Part_Ref"
        )
    ]


def _names_of(statement: Base) -> set[int]:
    """The ids of the names in a statement."""
    return {id(name) for name in walk(statement) if kind_of(name) == "Name"}


def _join(
    scope: Procedure, execution: Base, lines: Sequence[str], names: Names
) -> tuple[list[Edit], list[StripRecord]]:
    """The edits that join the loops over strips of a procedure with the loops over their points, and their records."""
    changes: list[Edit] = []
    records: list[StripRecord] = []
    # Joined nests that stand next to each other under one condition share its IF construct.
    opened: tuple[Base, str] | None = None
    for top in walk(execution, Fortran2003.Block_Nonlabel_Do_Construct):
        try:
            found = _strips(top, lines)
            if found is None:
                continue
            strips, points, condition = found
            variables = {_counted(strip.node).variable for strip in strips}
            fixed = set().union(
                *(
                    strip.lower.names()
                    | strip.upper.names()
                    | strip.step.names()
                    for strip in strips
                )
            )
            if fixed & _assigned([top]):
                continue
            opening = line_span(Loop(top).statement)[1]
            unread = _unread(
                top, execution, private_names(lines[opening - 1]), names
            )
            gone = {
                id(name) for statement in unread for name in walk(statement)
            }
            # Nothing but the bounds of the loops over the points may name a strip.
            bounds = set().union(
                *(_names_of(Loop(node).statement) for node in points)
            )
            own = set().union(
                *(_names_of(Loop(strip.node).statement) for strip in strips)
            )
            if any(
                kind_of(name) == "Name"
                and str(name).lower() in variables
                and id(name) not in bounds | own | gone
                and (
                    any(part is top for part in ancestors(name))
                    or not _has_value(name, execution)
                )
                for name in walk(execution)
            ):
                continue
        except Unchanged:
            continue
        first = line_span(top)[0]
        changes += [Edit(*line_span(statement), []) for statement in unread]
        indent = indent_of(lines[first - 1])
        private = private_names(lines[opening - 1]) - variables
        before = [
            item
            for item in top.parent.content[: index_of(top.parent.content, top)]
            if kind_of(item) != "Comment"
        ]
        joins = (
            opened is not None
            and condition
            and opened[1] == condition
            and before
            and before[-1] is opened[0]
        )
        for place, strip in enumerate(strips):
            start, end = (
                line_span(Loop(strip.node).statement),
                line_span(Loop(strip.node).end),
            )
            guarded = condition and place == 0
            changes.append(
                Edit(
                    *start,
                    [f"{indent}if ({condition}) then\n"]
                    if guarded and not joins
                    else [],
                )
            )
            changes.append(Edit(*end, [f"{indent}end if\n"] if guarded else []))
        if joins:
            # The IF construct of the nest before goes on to the end of this one.
            closing = line_span(Loop(opened[0]).end)
            changes[:] = [change for change in changes if change[:2] != closing]
            changes.append(Edit(*closing, []))
        opened = (top, condition) if condition else None
        for place, node in enumerate(points):
            counted = _counted(node)
            strip = next(
                item
                for item in strips
                if form_of(counted.lower).terms.get(
                    _counted(item.node).variable
                )
                == 1
            )
            marker = (
                "  " + private_marker(private, len(points))
                if place == 0
                else ""
            )
            changes.append(
                Edit(
                    *line_span(Loop(node).statement),
                    [
                        f"{indent}do {counted.variable} = {strip.lower.text()}, {strip.upper.text()}{marker}\n"
                    ],
                )
            )
        records.append(
            {"procedure": scope.qualified, "line": first, "loops": len(strips)}
        )
    return changes, records


def join_strips(
    text: str, procedures: Iterable[str], sources: Sequence[str] = ()
) -> tuple[str, list[StripRecord]]:
    """Make one loop of each loop over strips and the loop over a strip's points, in the selected procedures.

    A statement of such a nest that gives a private scalar a value which
    nothing reads goes with the strips. ``sources`` are the project's other
    sources, as for ``forward_scratch_arrays``. Returns the new text and a
    record for each nest that was joined (see the module).
    """
    rewrite = Rewrite.of(text, procedures, PRIVATE_MARKER)
    if rewrite is None:
        return text, []
    modules = Modules(text, sources)
    records: list[StripRecord] = []
    for scope, execution in rewrite.procedures():
        found, noted = _join(
            scope, execution, rewrite.lines, Names(scope, modules)
        )
        rewrite.edits += found
        records += noted
    return rewrite.result(ties_by_text=True), records
