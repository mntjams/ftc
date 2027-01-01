"""
Take back two things a nest does for the cache of a CPU.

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
        v(i) = (u((i+1)) * u((i+1))) - (u((i-1)) * u((i-1)))
      end do

``join_strips`` then makes one loop of a loop over strips and the loop over
the points of a strip, for each of the loops that the directive let run in
any order, where nothing but the bounds names the strip:

    do i = 1, n

A red-black sweep visits one colour in each strip. With a nonnegative
dividend, joining preserves that colour even across odd strip widths:

    do i = bi+mod(bi+j+k-1,2), min(bi+strip-1,n), 2

becomes, for strips starting at one,

    do i = 1+mod(1+j+k-1,2), n, 2

A strip width that is no positive constant is checked first, since no strip
runs with a width below one.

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

from compiler.frontend.arguments import pair_arguments
from compiler.frontend.control_flow import (
    JumpKind,
    UnknownPart,
    list_leaving_jumps,
    read_jump_kind,
)
from compiler.frontend.syntax import (
    DoCounter,
    find_do_counter,
    find_index_of,
    find_parent_begun_by,
    find_parent_of_kind,
    find_statement_of,
    get_assignment_target,
    get_construct_name,
    get_label,
    get_operator,
    get_parent,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_operands,
    unwrap_parentheses,
    walk_ancestors,
    walk_parent_pairs,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.editing import (
    Edit,
    read_comment,
    read_indent,
    shares_lines,
    wrap_statement,
)
from compiler.source_analysis.names import (
    Modules,
    Named,
    Names,
    Unchanged,
    list_subscripts,
)
from compiler.source_analysis.routines import (
    LOOP,
    NEST_STATEMENTS,
    Loop,
    Place,
    Rewrite,
    Routine,
    RoutinePatterns,
    list_names_in,
    normalize,
    read_line_span,
)
from compiler.source_analysis.segments import (
    PRIVATE_MARKER,
    count_collapsed_loops,
    read_private_names,
    write_private_marker,
)
from compiler.source_analysis.statement_effects import may_call
from compiler.source_analysis.syntax_queries import (
    collect_assigned_names,
    find_target_base,
)
from compiler.source_analysis.value_types import means_intrinsic

from .forms import (
    Form,
    are_equal,
    counts_by_one,
    evaluate_integer_constant,
    evaluate_step,
    is_never_above,
    make_choice,
    parse_expression,
    read_form,
)
from .reductions import find_marker_before

# How many scalars deep a subscript is followed to the statements that give them
# their values.
_SCALARS_FOLLOWED = 8


class ScratchRecord(TypedDict):
    """
    The record of a scratch array: ``forwarded``, with the ``line`` of the loop
    it was private to, or the ``reason`` it stays.
    """

    routine: str
    array: str
    line: NotRequired[int]
    forwarded: NotRequired[bool]
    reason: NotRequired[str]


class StripRecord(Place):
    """
    A nest over strips at ``line`` whose ``loops`` were joined with the loops
    over their points.
    """

    loops: int


def _require_counter(loop: Loop) -> DoCounter:
    """Reject loops without a counter before using their bounds."""
    if loop.counter is None:
        raise Unchanged("a loop does not count")

    return loop.counter


# The statements that open a part of a construct: what stands before one is not
# always run before what follows.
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


def _list_statements_before(node: Base, top: Base) -> Iterator[Base]:
    """
    List the statements that always run before ``node`` in one pass.

    The pass is the one through the loops and branches that ``node`` stands
    in, up to ``top``. The nearest statement comes first.
    """
    for below, above in walk_parent_pairs(node, top):
        siblings = above.content if hasattr(above, "content") else ()
        place = next(
            (index for index, item in enumerate(siblings) if item is below), 0
        )
        for item in reversed(siblings[:place]):
            if kind_of(item) in _PARTS:
                break

            yield item


def _has_value(reference: Base, top: Base) -> bool:
    """
    Tell whether a name is given its value where it is read.

    A loop it stands in gives it one, or a statement that always runs before
    it. A name that is itself assigned, or counted with, has one too.
    """
    name = str(reference).lower()
    statement = find_statement_of(reference)
    if (
        kind_of(statement) == "Assignment_Stmt"
        and statement.items[0] is reference
    ):
        return True

    if (
        kind_of(statement) == "Nonlabel_Do_Stmt"
        and (counter := find_do_counter(statement)) is not None
        and counter.variable is reference
    ):
        return True

    for _, above in walk_parent_pairs(statement, top):
        if (
            kind_of(above) == LOOP
            and _require_counter(Loop(above)).name == name
        ):
            return True

    return any(
        kind_of(item) == "Assignment_Stmt" and normalize(item.items[0]) == name
        for item in _list_statements_before(statement, top)
    )


# What may follow a nest that assigns a scratch array, in its block, besides a
# CYCLE.
_ACTIONS = NEST_STATEMENTS | {"Continue_Stmt", "Comment"}


def _build_name_pattern(names: Iterable[str]) -> re.Pattern[str]:
    """
    Build the pattern that finds each use of one of ``names`` in Fortran text.

    A component after ``%`` is no use, and neither is the exponent of a
    constant such as ``1.d0``.
    """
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
    """
    A subscript of an assigned element: the variable of the loop that runs it,
    and what is added to it.
    """

    variable: str
    added: Form


class _Element(NamedTuple):
    """
    The elements a nest assigns of one array: their subscripts, and the text of
    what an element is.
    """

    places: list[_Place]
    text: str


class _Producer:
    """
    A perfect nest that assigns scratch arrays element by element, and what each
    element is.

    ``block`` holds the statements that one pass runs through with the nest.
    Raises ``Unchanged`` for a nest whose elements cannot be read as what
    defines them.
    """

    def __init__(
        self, nest: Base, scopes: Scopes, block: Sequence[Base]
    ) -> None:
        self.nest = nest
        self.scopes = scopes
        names = scopes.names

        # The loops of the nest, the outermost first.
        self.loops: list[_Range] = []
        chain = Loop(nest).list_chain()
        for loop in chain:
            counter = _require_counter(loop)
            if not counts_by_one(loop, scopes):
                raise Unchanged(
                    "the nest that assigns it does not count by one"
                )

            self.loops.append(
                _Range(
                    counter.name,
                    read_form(counter.lower),
                    read_form(counter.upper),
                )
            )

        statements = chain[-1].list_body()
        if any(kind_of(item) != "Assignment_Stmt" for item in statements):
            raise Unchanged(
                "the nest that assigns it holds more than assignments"
            )

        self.variables = [variable for variable, _lower, _upper in self.loops]
        changed = collect_assigned_names(
            block, target=find_target_base, loops="Loop_Control"
        )
        for _variable, lower, upper in self.loops:
            if (lower.list_names() | upper.list_names()) & changed:
                raise Unchanged(
                    "the bounds of the nest that assigns it change in the block"
                )

        # The scalars of the nest's statements: as sums of its variables where
        # they are sums, and as text.
        sums: dict[str, Form] = {}
        texts: dict[str, str] = {}
        self.scalars: set[str] = set()

        # What the nest assigns of each array, by the array.
        self.elements: dict[str, _Element] = {}

        for statement in statements:
            target, value = statement.items[0], statement.items[2]
            text = str(value)
            if "'" in text or '"' in text:
                raise Unchanged(
                    "the nest that assigns it holds a character constant"
                )

            if texts:
                text = _build_name_pattern(texts).sub(
                    lambda match: "(" + texts[match.group(1).lower()] + ")",
                    text,
                )

            if kind_of(target) == "Name":
                name = str(target).lower()
                if (
                    name in self.scalars
                    or name in self.variables
                    or not names.is_own_scalar(name)
                ):
                    raise Unchanged(f"the nest that assigns it changes {name}")

                self.scalars.add(name)
                texts[name] = text
                with suppress(Unchanged):
                    sums[name] = read_form(value).substitute(sums)

                continue

            if kind_of(target) != "Part_Ref":
                raise Unchanged(
                    "the nest that assigns it assigns more than scalars and elements"
                )

            array = str(target.items[0]).lower()
            if array in self.elements:
                raise Unchanged(f"{array} is assigned twice")

            places: list[_Place] = []
            for subscript in list_subscripts(target):
                if kind_of(subscript) == "Subscript_Triplet":
                    raise Unchanged(f"{array} is assigned by sections")

                form = read_form(subscript).substitute(sums)
                counted = [
                    variable
                    for variable in self.variables
                    if variable in form.terms
                ]
                if len(counted) != 1 or form.terms[counted[0]] != 1:
                    raise Unchanged(
                        f"a subscript of {array} is not one variable of the loops and what is added to it"
                    )

                added = form.add(form.keep_only(counted[0]), -1)
                if added.list_names() & (changed | self.scalars):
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
            used = set(list_names_in(parse_expression(text)))
            if used & (changed - set(self.variables)):
                raise Unchanged(
                    f"what {array} is assigned from changes in the block"
                )

            self.elements[array] = _Element(places, text)

    def find_bounds(self, variable: str) -> tuple[Form, Form]:
        return next(
            (lower, upper)
            for name, lower, upper in self.loops
            if name == variable
        )


def _write_defining_expression(
    producer: _Producer,
    array: str,
    reference: Base,
    top: Base,
    block: Sequence[Base],
) -> str:
    """
    Write the expression that defined the element which ``reference`` reads.

    It is what the producer's nest assigned to the element, with the
    variables of that nest as they are at the place of the read. Where the
    nest assigned ``line(li) = u(i) * u(i)`` and ``li`` is ``i - bi + 1`` in
    both loops, the read ``line(li + 1)`` gives ``u((i+1)) * u((i+1))``.

    ``top`` is the statement of ``block`` that holds the read. Raises
    ``Unchanged`` where the element is not shown to be one that the nest
    assigned in the same pass through the block.
    """
    places, text = producer.elements[array]
    subscripts = list_subscripts(reference)
    if len(subscripts) != len(places) or any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts
    ):
        raise Unchanged(f"{array} is read by more than its elements")

    statement = find_statement_of(reference)
    if kind_of(statement) == "Nonlabel_Do_Stmt":
        raise Unchanged(f"{array} is read by the bounds of a loop")

    # The loops the read stands in, inside the block, and what the scalars
    # before it are.
    loops: dict[str, tuple[Form, Form]] = {}
    node = statement
    while node is not top:
        node = get_parent(node)
        if kind_of(node) == LOOP:
            loop = Loop(node)
            counter = _require_counter(loop)
            if not counts_by_one(loop, producer.scopes):
                raise Unchanged(
                    f"a loop that reads {array} does not count by one"
                )

            loops[counter.name] = (
                read_form(counter.lower),
                read_form(counter.upper),
            )

    changed = collect_assigned_names(
        block, target=find_target_base, loops="Loop_Control"
    )

    def substitute_scalars(form: Form, place: Base, depth: int = 0) -> Form:
        """
        Replace each scalar of ``form`` by what the statement before ``place``
        assigns it.

        What is left is a form in the variables of the loops. Raises
        ``Unchanged`` for a scalar that no one statement gives its value.
        """
        known: dict[str, Form] = {}
        for name in sorted(form.list_names() & changed - set(loops)):
            given = [
                item
                for item in walk(top)
                if kind_of(item) == "Assignment_Stmt"
                and normalize(item.items[0]) == name
            ]
            before = [
                item
                for item in _list_statements_before(place, top)
                if any(item is other for other in given)
            ]
            if len(given) != 1 or len(before) != 1 or depth > _SCALARS_FOLLOWED:
                raise Unchanged(
                    f"{name}, in a subscript of {array}, has no one value where it is read"
                )

            known[name] = substitute_scalars(
                read_form(given[0].items[2]), given[0], depth + 1
            )
        return form.substitute(known)

    shifted: dict[str, str] = {}
    for (variable, added), subscript in zip(places, subscripts, strict=True):
        index = substitute_scalars(read_form(subscript), statement).add(
            added, -1
        )
        lower, upper = producer.find_bounds(variable)
        counted = [name for name in loops if name in index.terms]

        # The least and the greatest subscript that the loop around the read
        # reaches.
        low = high = index
        if len(counted) == 1 and abs(index.terms[counted[0]]) == 1:
            first, last = (
                substitute_scalars(
                    bound, _find_loop_of(statement, counted[0], top)
                )
                for bound in loops[counted[0]]
            )
            if (first.list_names() | last.list_names()) & set(loops):
                raise Unchanged(
                    f"a loop that reads {array} is bounded by another"
                )

            ends = {counted[0]: first}, {counted[0]: last}
            low, high = (
                index.substitute(end)
                for end in (
                    ends if index.terms[counted[0]] == 1 else ends[::-1]
                )
            )
        elif counted:
            raise Unchanged(
                f"a subscript of {array} is not one variable of the loops and what is added to it"
            )

        if not (is_never_above(lower, low) and is_never_above(high, upper)):
            raise Unchanged(
                f"{array} may be read where the nest before did not assign it"
            )

        shifted[variable] = index.write_expression()
    return _build_name_pattern(shifted).sub(
        lambda match: "(" + shifted[match.group(1).lower()] + ")", text
    )


def _find_loop_of(node: Base, variable: str, top: Base) -> Base:
    """
    Find the loop around ``node``, up to ``top``, that counts with ``variable``.

    Raises ``Unchanged`` where there is none.
    """
    while node is not top:
        node = get_parent(node)
        if (
            kind_of(node) == LOOP
            and _require_counter(Loop(node)).name == variable
        ):
            return node

    raise Unchanged("a loop is not found")


def _find_scratch_arrays(
    scope: Routine, lines: Sequence[str], names: Names
) -> dict[str, int]:
    """
    Find the scratch arrays of a routine, each with the line of its loop.

    They are the arrays of run-time size, of the routine's own, that the
    ``!$fort private`` comment of a loop names: the routine holds them as it
    declares them. The line is that of the first loop that names the array.
    """
    found: dict[str, int] = {}
    for node in walk(scope.node, Fortran2003.Block_Nonlabel_Do_Construct):
        first = read_line_span(Loop(node).statement)[1]
        for name in sorted(read_private_names(read_comment(lines[first - 1]))):
            declared = names.own.get(name)
            if (
                declared is not None
                and declared.bounds is not None
                and names.is_private(name)
                and re.search(r"[a-z]", declared.bounds)
            ):
                found.setdefault(name, first)
    return found


def _read_block(nest: Base) -> tuple[list[Base], list[Base]]:
    """
    Read the block of a nest.

    Returns the statements that one pass runs through with the nest, and
    those of them after it.
    """
    # A loop's own statement is none of them.
    block = [
        item
        for item in get_parent(nest).content
        if kind_of(item) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"}
    ]
    return block, block[find_index_of(block, nest) + 1 :]


class _Assigning(NamedTuple):
    """A nest that assigns scratch arrays, and those arrays."""

    nest: Base
    arrays: list[str]


class _Rewritten(NamedTuple):
    """
    A statement that reads scratch arrays, and its text with what defines the
    elements in their place.
    """

    statement: Base
    text: str


@dataclass
class _Plan:
    """
    A nest that assigns scratch arrays and goes: its arrays, and the statements
    that read them, by their id.
    """

    nest: Base
    arrays: list[str]
    rewritten: dict[int, _Rewritten]


class _Forwarding:
    """
    The scratch arrays of a routine, the nests that assign them, and why an
    array stays as it is.
    """

    def __init__(
        self, execution: Base, scratch: Collection[str], scopes: Scopes
    ) -> None:
        self.execution, self.names = execution, scopes.names
        self.scopes = scopes

        # Why an array stays as it is, by the array.
        self.reasons: dict[str, str] = {}

        # The nests that assign each array.
        # A routine may use one scratch array in several blocks, each of which
        # assigns it before it reads it.
        self.assigning: dict[str, list[Base]] = {}

        # Each of those nests with its arrays, by the nest's id.
        self.nests: dict[int, _Assigning] = {}
        for array in sorted(scratch):
            for statement in walk(execution, Fortran2003.Assignment_Stmt):
                if list_names_in(statement.items[0])[:1] != [array]:
                    continue

                if find_parent_of_kind(statement, LOOP) is None:
                    self.reasons[array] = (
                        "a statement outside the loops assigns it"
                    )
                    continue

                nest = get_parent(statement)
                while (
                    outer := find_parent_of_kind(nest, LOOP)
                ) is not None and len(Loop(outer).list_body()) == 1:
                    nest = outer

                arrays = self.nests.setdefault(
                    id(nest), _Assigning(nest, [])
                ).arrays
                if array not in arrays:
                    arrays.append(array)

                self.assigning.setdefault(array, []).append(nest)

            if array not in self.assigning:
                self.reasons.setdefault(array, "nothing assigns it")

    def _find_owner(self, name: Base, array: str) -> Base | None:
        """
        Find the nest that assigns the element a use of the array names.

        It is the nest the use stands in, or stands after in its block. None
        where no nest of the block assigned the array before the use.
        """
        above = (*walk_ancestors(name), name)
        for nest in self.assigning.get(array, ()):
            if any(part is nest for part in above) or any(
                part is item for item in _read_block(nest)[1] for part in above
            ):
                return nest

        return None

    def _rewrite_reads(
        self, nest: Base, arrays: Collection[str]
    ) -> dict[int, _Rewritten]:
        """
        Rewrite the statements that read what ``nest`` assigns.

        Returns each of them, by its id, with the defining expressions in place
        of the reads. Raises ``Unchanged`` where the nest has to stay.
        """
        block, later = _read_block(nest)
        if any(kind_of(item) in _PARTS for item in later):
            raise Unchanged(
                "the nest that assigns it stands in a branch that others follow"
            )

        producer = _Producer(nest, self.scopes, block)
        if sorted(producer.elements) != sorted(arrays):
            raise Unchanged("the nest that assigns it assigns other arrays too")

        for item in (nest, *later):
            for part in walk(item):
                if (
                    getattr(part, "item", None) is not None
                    and kind_of(part) not in _ACTIONS
                    and read_jump_kind(part) is not JumpKind.CYCLE
                ):
                    raise Unchanged(
                        f"a {kind_of(part)} follows the nest that assigns it"
                    )

                if kind_of(part) == "Part_Ref" and not self.names.is_array(
                    str(part.items[0])
                ):
                    raise Unchanged(
                        f"{str(part.items[0]).lower()} may be a function"
                    )

        # Every use of the arrays that is this nest's: the assignment, and reads
        # of elements in what follows.
        rewritten: dict[int, _Rewritten] = {}
        done: set[tuple[int, str]] = set()
        for name in walk(self.execution):
            if kind_of(name) != "Name" or str(name).lower() not in arrays:
                continue

            array = str(name).lower()
            mine = self._find_owner(name, array)
            if mine is None:
                raise Unchanged(
                    f"{array} is used where no nest of its block assigned it before"
                )

            if mine is not nest:
                continue

            if any(part is nest for part in walk_ancestors(name)):
                reference = find_parent_of_kind(name, "Part_Ref")
                if (
                    reference is not None
                    and find_statement_of(name).items[0] is reference
                ):
                    continue

                raise Unchanged(f"the nest that assigns {array} reads it")

            top = next(
                item
                for item in later
                if any(part is item for part in (*walk_ancestors(name), name))
            )
            reference = find_parent_begun_by(name, "Part_Ref")
            if reference is None:
                raise Unchanged(
                    f"{array} is used beyond the elements that the block reads after assigning them"
                )

            statement = find_statement_of(name)
            if kind_of(statement) == "Assignment_Stmt" and any(
                part is statement.items[0]
                for part in (*walk_ancestors(name), name)
            ):
                raise Unchanged(f"{array} is assigned again")

            expression = _write_defining_expression(
                producer, array, reference, top, block
            )
            if (id(statement), str(reference)) in done:
                # The same element, read a second time by the statement.
                continue

            done.add((id(statement), str(reference)))
            text = (
                rewritten[id(statement)].text
                if id(statement) in rewritten
                else str(statement)
            )
            found = re.compile(r"(?<![\w%])" + re.escape(str(reference)))
            if not found.search(text):
                raise Unchanged(
                    f"a read of {array} is not found in its statement"
                )

            rewritten[id(statement)] = _Rewritten(
                statement,
                found.sub(lambda _match, new=expression: "(" + new + ")", text),
            )

        # Nothing else may depend on the nest: its scalars and variables get
        # their values anew where they are read.
        for name in walk(self.execution):
            if (
                kind_of(name) == "Name"
                and str(name).lower()
                in {*producer.scalars, *producer.variables}
                and not any(part is nest for part in walk_ancestors(name))
                and not _has_value(name, self.execution)
            ):
                raise Unchanged(
                    f"{str(name).lower()} keeps its value from the nest that assigns it"
                )

        return rewritten

    def build_plans(self) -> list[_Plan]:
        """
        Plan the nests that go, with all their arrays.

        An array goes only if it goes from every block that uses it, and a nest
        only with all of its arrays. ``reasons`` then tells why each of the
        other arrays stays.
        """
        plans: dict[int, _Plan] = {}
        for nest, arrays in self.nests.values():
            try:
                plans[id(nest)] = _Plan(
                    nest, arrays, self._rewrite_reads(nest, arrays)
                )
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


class _Forwarded(NamedTuple):
    """
    What forwarding did in one routine: its edits, a record for each scratch
    array, and the names of the arrays that were forwarded.
    """

    edits: list[Edit]
    records: list[ScratchRecord]
    arrays: set[str]


def _forward(
    scope: Routine, execution: Base, lines: Sequence[str], names: Names
) -> _Forwarded:
    """
    Forward the scratch arrays of a routine.

    Each read of an array becomes the expression that defined the element,
    and the nest that assigned the array goes.
    """
    changes: list[Edit] = []
    scratch = _find_scratch_arrays(scope, lines, names)
    forwarding = _Forwarding(execution, scratch, Scopes(scope, names))
    forwarded: set[str] = set()
    for plan in forwarding.build_plans():
        changes.append(Edit(*read_line_span(plan.nest), []))
        for statement, text in plan.rewritten.values():
            start, end = read_line_span(statement)
            changes.append(
                Edit(
                    start,
                    end,
                    wrap_statement(text, read_indent(lines[start - 1])),
                )
            )

        forwarded.update(plan.arrays)

    records: list[ScratchRecord] = [
        {
            "routine": scope.qualified,
            "array": array,
            "line": scratch[array],
            "forwarded": True,
        }
        if array in forwarded
        else {
            "routine": scope.qualified,
            "array": array,
            "reason": forwarding.reasons[array],
        }
        for array in sorted(scratch)
    ]
    return _Forwarded(changes, records, forwarded)


def forward_scratch_arrays(
    text: str, routines: RoutinePatterns, sources: Sequence[str] = ()
) -> tuple[str, list[ScratchRecord]]:
    """
    Read the scratch arrays of the selected routines as what defines them.

    ``text`` is one source. ``routines`` are ``module::name`` values or globs,
    as in a selection; ``sources`` are the texts of the project's other sources,
    where names that reach a routine through USE statements are declared.
    Returns the new text and a record for each array (see the module).

    Where a nest assigned ``line(li) = u(i) * u(i)``, the statement

        v(i) = line(li + 1) - line(li - 1)

    becomes

        v(i) = (u((i+1)) * u((i+1))) - (u((i-1)) * u((i-1)))
    """
    rewrite = Rewrite.begin(text, routines, PRIVATE_MARKER)
    if rewrite is None:
        return text, []

    modules, lines, changes = (
        Modules.read(text, sources),
        rewrite.lines,
        rewrite.edits,
    )
    records: list[ScratchRecord] = []
    for scope, execution in rewrite.list_routines():
        found, noted, forwarded = _forward(
            scope, execution, lines, Names(scope, modules)
        )
        records += noted
        changes += found
        if forwarded:
            # The arrays are no longer used: no loop needs to hear of them.
            first, last = read_line_span(scope.node)
            taken = {edit.first for edit in found}
            for number in range(first, last + 1):
                if number not in taken and PRIVATE_MARKER.search(
                    lines[number - 1]
                ):
                    kept = read_private_names(lines[number - 1]) - forwarded
                    changes.append(
                        Edit(
                            number,
                            number,
                            [
                                PRIVATE_MARKER.sub(
                                    lambda _match, kept=kept: (
                                        write_private_marker(kept)
                                    ),
                                    lines[number - 1],
                                )
                            ],
                        )
                    )

    return rewrite.write_result(ties_by_text=True), records


class _Strip(NamedTuple):
    """
    A loop over strips: its DO construct, its bounds and the width of a strip.
    """

    loop: Loop
    variable: str
    lower: Form
    upper: Form
    step: Form


class _GuardedNest(NamedTuple):
    """
    A joined nest that an IF construct guards: the DO construct it was, and the
    condition the construct asks.
    """

    nest: Base
    condition: str


class _Points(NamedTuple):
    """A points loop, its strip and the bounds to emit after joining."""

    loop: Loop
    strip: _Strip
    bounds: str


class _StripNest(NamedTuple):
    """
    A nest over strips: its loops over strips and the loops over their points.
    """

    strips: list[_Strip]

    # The DO constructs of the loops over the points, the outermost first.
    points: list[_Points]

    # What must hold of the steps for the strips to run, as Fortran, such as
    # `strip >= 1`.
    # Empty where every step is a positive constant.
    condition: str


def _read_integer_counter(name: str, loop: Loop, scopes: Scopes) -> str:
    """Require an integer counter and return its normalized type spec."""
    found = scopes.find(name, loop.statement)
    if isinstance(found, Named) and found.type_spec:
        spec = normalize(found.type_spec)
        if spec.startswith("integer"):
            return spec

    raise Unchanged("the colour requires integer counters")


def _write_first_strip(first: int, spec: str) -> str:
    """Write the first value with the kind of the strip counter it replaces."""
    if spec == "integer":
        return str(first)

    kind = re.fullmatch(r"integer\((?:kind=)?(\d+)\)", spec)
    if not kind:
        raise Unchanged("unknown strip counter kind")

    return f"{first}_{kind[1]}"


def _join_parity_start(
    loop: Loop,
    strip: _Strip,
    reference: Base,
    points: list[_Points],
    scopes: Scopes,
) -> str:
    """Check bi + mod(bi + j + k - 1, 2) and replace bi by its first value."""
    if (
        kind_of(reference) != "Intrinsic_Function_Reference"
        or get_reference_name(reference) != "mod"
    ):
        raise Unchanged("the offset must be intrinsic MOD")

    arguments = pair_arguments(
        ("a", "p"), list_actual_arguments(reference)
    ).find_matched()
    if not arguments or len(arguments) != 2:
        raise Unchanged("MOD requires a dividend and divisor")

    dividend, divisor = arguments["a"], arguments["p"]
    if evaluate_integer_constant(divisor, loop, scopes) != 2:
        raise Unchanged("MOD must have divisor two")

    # Only enclosing point counters and constants may choose the colour.
    # Inspect the names before simplifying, so cancellation hides no reads.
    outer = {_require_counter(point.loop).name: point.strip for point in points}
    form = read_form(dividend, strict=True)
    if form.terms.get(strip.variable) != 1:
        raise Unchanged("the strip must occur once in the dividend")

    first = evaluate_integer_constant(
        _require_counter(strip.loop).lower, strip.loop, scopes
    )
    if first is None:
        raise Unchanged("the first strip has no known start")

    # Bound each enclosing point at the end that minimizes its contribution.
    # A negative dividend can start the loop before the strip.
    minimum = form.constant + first
    names = {normalize(node): node for node in walk(dividend, Fortran2003.Name)}
    for name, node in names.items():
        if name == strip.variable:
            continue

        factor = form.terms.get(name, 0)
        if name in outer:
            _read_integer_counter(name, loop, scopes)
            enclosing = outer[name].loop
            counter = _require_counter(enclosing)
            bound = counter.lower if factor > 0 else counter.upper
            value = evaluate_integer_constant(bound, enclosing, scopes)
        else:
            value = evaluate_integer_constant(node, loop, scopes)

        if value is None:
            raise Unchanged("the colour has no known lower bound")

        minimum += factor * value

    if minimum < 0:
        raise Unchanged("the MOD dividend may be negative")

    # Preserve the grouping and kinds of the original arithmetic.
    # Collecting constants can overflow a literal even when the source never
    # overflows.
    spec = _read_integer_counter(strip.variable, loop, scopes)
    literal = _write_first_strip(first, spec)
    replacement = f"({literal})" if first < 0 else literal
    pattern = _build_name_pattern([strip.variable])
    joined = pattern.sub(replacement, normalize(dividend))
    return f"{literal}+mod({joined},{normalize(divisor)})"


def _can_simplify(statement: Base, scopes: Scopes) -> bool:
    """
    Guard against dropping or repeating calls when joining strips.
    Form sorts arguments of MIN and MAX, so require any apparent intrinsic
    to have its intrinsic meaning.
    """
    for node in walk(statement):
        # Normalization removes spaces and folds case even inside quotes.
        if kind_of(node) == "Char_Literal_Constant":
            return False

        # An associate can shadow MIN or MAX and parse as an array.
        # Keep its subscripts out of the comparison of sorted arguments.
        if (
            kind_of(node) == "Part_Ref"
            and (name := get_reference_name(node)) in {"min", "max"}
            and scopes.is_associate_name(name, statement)
        ):
            return False

        if kind_of(
            node
        ) == "Intrinsic_Function_Reference" and not means_intrinsic(
            get_reference_name(node), statement, scopes
        ):
            return False
    return not may_call(statement, scopes)


def _find_strips(
    top: Base, lines: Sequence[str], scopes: Scopes
) -> _StripNest | None:
    """
    Find the nest over strips that starts at the loop ``top``.

    For the nest of the module's example, once its scratch array is forwarded:
    the loop ``do bi = 1, n, strip``, the loop
    ``do i = bi, min(bi + strip - 1, n)`` over the points of a strip, and the
    condition ``strip >= 1``.

    A points loop may also visit one colour, as in
    ``do i = bi+mod(bi+j+k-1,2), min(bi+strip-1,n), 2``. Its upper bound
    still counts from ``bi``, even when the first point is ``bi+1``.

    None where ``top`` starts no such nest. Raises ``Unchanged`` for a loop
    that does not count.
    """
    line = lines[read_line_span(Loop(top).statement)[1] - 1]
    allowed = count_collapsed_loops(read_comment(line))
    strips: list[_Strip] = []
    node = top
    while len(strips) < allowed:
        loop = Loop(node)
        counter = _require_counter(loop)
        inner = loop.list_body()
        if counter.step is None or len(inner) != 1 or kind_of(inner[0]) != LOOP:
            break

        if not _can_simplify(loop.statement, scopes):
            return None

        strips.append(
            _Strip(
                loop,
                counter.name,
                read_form(counter.lower),
                read_form(counter.upper),
                read_form(counter.step),
            )
        )
        node = inner[0]

    # An array reference can have the same spelling as the clipping MIN.
    if not strips or not means_intrinsic(
        "min", strips[0].loop.statement, scopes
    ):
        return None

    points: list[_Points] = []
    open_strips = {strip.variable: strip for strip in strips}
    while open_strips:
        if kind_of(node) != LOOP:
            return None

        loop = Loop(node)
        counter = _require_counter(loop)
        if not _can_simplify(loop.statement, scopes):
            return None
        step = evaluate_step(loop, scopes)
        start = unwrap_parentheses(counter.lower)
        offset = None
        if (
            step == 2
            and kind_of(start) == "Level_2_Expr"
            and get_operator(start) == "+"
        ):
            start, offset = map(unwrap_parentheses, list_operands(start))
            if kind_of(offset) == "Name":
                start, offset = offset, start
            if kind_of(start) != "Name":
                return None
        elif step != 1:
            return None

        begin = read_form(start)
        strip = open_strips.pop(begin.write_expression(), None)
        if strip is None:
            return None

        lower = strip.lower.write_expression()
        if offset is not None:
            lower = _join_parity_start(loop, strip, offset, points, scopes)

        # Clip at the end of the strip even if its first point is skipped.
        end = begin.add(strip.step).add(Form(constant=1), -1)
        if not are_equal(
            read_form(counter.upper), make_choice("min", [end, strip.upper])
        ):
            return None

        bounds = f"{lower}, {strip.upper.write_expression()}"
        points.append(
            _Points(loop, strip, bounds + (", 2" if step == 2 else ""))
        )
        inner = loop.list_body()
        if open_strips and len(inner) != 1:
            return None

        node = inner[0] if inner else node

    # An EXIT from the innermost loop must stop at this strip.
    # Joined loops visit the points in another order, so nothing else may leave
    # them early either.
    # A CYCLE of the innermost loop skips one point in both.
    innermost = points[-1].loop
    jumps = list_leaving_jumps(innermost.list_body())
    if isinstance(jumps, UnknownPart) or any(
        jump.kind is not JumpKind.CYCLE
        or jump.target is not innermost.statement
        for jump in jumps
    ):
        return None

    conditions = []
    for strip in strips:
        width = evaluate_step(strip.loop, scopes)
        if width is None or width < 1:
            conditions.append(f"{strip.step.write_expression()} >= 1")

    return _StripNest(strips, points, " .and. ".join(dict.fromkeys(conditions)))


def _list_unread_assignments(
    top: Base, execution: Base, private: set[str], scopes: Scopes
) -> list[Base]:
    """
    List the statements of a nest that give a scalar a value nothing reads.

    The scalar is one of ``private``, the names that the directive of the nest
    ``top`` made private: ``li = i - bi + 1``, say, once nothing in the routine
    reads ``li``. A statement whose value may call a function stays.
    """
    read = {
        str(name).lower()
        for name in walk(execution)
        if kind_of(name) == "Name"
        and not (
            kind_of(find_statement_of(name)) == "Assignment_Stmt"
            and get_assignment_target(find_statement_of(name)) is name
        )
    }
    return [
        item
        for item in walk(top, Fortran2003.Assignment_Stmt)
        if kind_of(target := get_assignment_target(item)) == "Name"
        and (name := normalize(target)) in private - read
        and scopes.names.is_own_scalar(name)
        and _can_simplify(item, scopes)
    ]


def _can_replace_statement(statement: Base, lines: Sequence[str]) -> bool:
    """Keep the ends of labelled loops, construct names and neighbours."""
    if get_label(statement) is not None or get_construct_name(statement):
        return False

    first, last = read_line_span(statement)
    return not shares_lines(lines[first - 1 : last])


def _collect_name_ids(statement: Base) -> set[int]:
    """Collect the ids of the names in a statement."""
    return {id(name) for name in walk(statement) if kind_of(name) == "Name"}


def _join(
    scope: Routine, execution: Base, lines: Sequence[str], names: Names
) -> tuple[list[Edit], list[StripRecord]]:
    """
    Join the loops over strips of a routine with the loops over their points.

    Returns the edits, and a record for each nest that was joined.
    """
    changes: list[Edit] = []
    records: list[StripRecord] = []

    scopes = Scopes(scope, names)

    # Joined nests that stand next to each other under one condition share its
    # IF construct.
    opened: _GuardedNest | None = None
    for top in walk(execution, Fortran2003.Block_Nonlabel_Do_Construct):
        try:
            found = _find_strips(top, lines, scopes)
            if found is None:
                continue

            strips, points, condition = found
            variables = {strip.variable for strip in strips}
            fixed = set().union(
                *(
                    strip.lower.list_names()
                    | strip.upper.list_names()
                    | strip.step.list_names()
                    for strip in strips
                )
            )
            if fixed & collect_assigned_names(
                [top], target=find_target_base, loops="Loop_Control"
            ):
                continue

            opening = read_line_span(Loop(top).statement)[1]
            unread = _list_unread_assignments(
                top, execution, read_private_names(lines[opening - 1]), scopes
            )

            boundaries = [
                statement
                for item in (*strips, *points)
                for statement in (item.loop.statement, item.loop.end)
            ]
            if not all(
                _can_replace_statement(statement, lines)
                for statement in (*boundaries, *unread)
            ):
                continue

            gone = {
                id(name) for statement in unread for name in walk(statement)
            }

            # Nothing but the bounds of the loops over the points may name a
            # strip.
            bounds = set().union(
                *(_collect_name_ids(point.loop.statement) for point in points)
            )
            own = set().union(
                *(_collect_name_ids(strip.loop.statement) for strip in strips)
            )
            if any(
                kind_of(name) == "Name"
                and str(name).lower() in variables
                and id(name) not in bounds | own | gone
                and (
                    any(part is top for part in walk_ancestors(name))
                    or not _has_value(name, execution)
                )
                for name in walk(execution)
            ):
                continue
        except Unchanged:
            continue

        first = read_line_span(top)[0]
        changes += [
            Edit(*read_line_span(statement), []) for statement in unread
        ]
        indent = read_indent(lines[first - 1])
        private = read_private_names(lines[opening - 1]) - variables
        block = get_parent(top).content
        before = [
            item
            for item in block[: find_index_of(block, top)]
            if kind_of(item) != "Comment"
        ]
        # The nest before, where this one goes on in its IF construct.
        joined = (
            opened.nest
            if opened is not None
            and condition
            and opened.condition == condition
            and before
            and before[-1] is opened.nest
            else None
        )

        # The DO and END DO statements of the strips go.
        # The first pair becomes the IF construct that asks the condition.
        for place, strip in enumerate(strips):
            start, end = (
                read_line_span(strip.loop.statement),
                read_line_span(strip.loop.end),
            )
            guarded = condition and place == 0
            replacement = []
            if guarded and joined is None:
                replacement.append(f"{indent}if ({condition}) then\n")
                stated = find_marker_before(lines, first)
                if stated is not None:
                    line = stated.position + 1
                    changes.append(Edit(line, line, []))
                    replacement.append(lines[stated.position])
            changes.append(Edit(*start, replacement))
            changes.append(Edit(*end, [f"{indent}end if\n"] if guarded else []))

        if joined is not None:
            # The IF construct of the nest before goes on to the end of this
            # one.
            closing = read_line_span(Loop(joined).end)
            changes[:] = [change for change in changes if change[:2] != closing]
            changes.append(Edit(*closing, []))

        opened = _GuardedNest(top, condition) if condition else None

        # Each loop over the points of a strip runs over the points of all
        # strips.
        for place, point in enumerate(points):
            counter = _require_counter(point.loop)
            marker = (
                "  " + write_private_marker(private, len(points))
                if place == 0
                else ""
            )
            changes.append(
                Edit(
                    *read_line_span(point.loop.statement),
                    [f"{indent}do {counter.name} = {point.bounds}{marker}\n"],
                )
            )

        records.append(
            {"routine": scope.qualified, "line": first, "loops": len(strips)}
        )

    return changes, records


def join_strips(
    text: str, routines: RoutinePatterns, sources: Sequence[str] = ()
) -> tuple[str, list[StripRecord]]:
    """
    Join each loop over strips with the loop over the points of a strip.

    This is done in the selected routines of the source ``text``. A statement of
    such a nest goes with the strips where it gives a scalar that the directive
    made private a value which nothing reads. ``sources`` are the project's
    other sources, as for ``forward_scratch_arrays``.
    Returns the new text and a record for each nest that was joined (see the
    module).

    With a step ``strip`` that is no constant, the nest

        do bi = 1, n, strip  !$fort private(bi, i, li)
          do i = bi, min(bi + strip - 1, n)
            li = i - bi + 1
            v(i) = 2 * u(i)
          end do
        end do

    becomes

        if (strip >= 1) then
        do i = 1, n  !$fort private(i, li)
            v(i) = 2 * u(i)
          end do
        end if

    For a red-black sweep the same strips turn
    ``do i = bi+mod(bi+j+k-1,2), min(bi+strip-1,n), 2`` into
    ``do i = 1+mod(1+j+k-1,2), n, 2`` when the enclosing points ``j`` and
    ``k`` start at one. A possibly negative dividend keeps the strips.
    """
    rewrite = Rewrite.begin(text, routines, PRIVATE_MARKER)
    if rewrite is None:
        return text, []

    modules = Modules.read(text, sources)
    records: list[StripRecord] = []
    for scope, execution in rewrite.list_routines():
        found, noted = _join(
            scope, execution, rewrite.lines, Names(scope, modules)
        )
        rewrite.edits += found
        records += noted

    return rewrite.write_result(ties_by_text=True), records
