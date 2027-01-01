"""
Where control goes: the statements through which it leaves others, and which
values the statements that run after a **Nest** read before they set them.

``list_leaving_jumps`` lists the statements through which control may leave
some statements without coming to their end:

    do j = 1, n
      if (x(j) < 0) exit outer
      if (x(j) > 9) cycle
    end do

For this loop, it is the EXIT alone, which leaves the loop ``outer`` around it.
A form that is not known gives an ``UnknownPart``, which is no empty list.

``ControlFlow`` follows the ways that control can take through the statements
of a **Routine**: along loops, branches, EXIT, CYCLE, RETURN and STOP. Its
caller describes what each statement reads and sets.

    do i = 1, size(x)
      p = abs(x(i))
    end do
    if (k == 1) p = 3
    y(1) = p

With the Nest as ``nest``, the value that it leaves in ``p`` is still needed,
since ``k`` may be 2:

    flow = ControlFlow(list_children(execution_part))
    reads = flow.find_later_reads([nest], ["i", "p"], describe)
    assert reads == Reads(certain={"p"}, unknown=set())

For ``y(1) = p``, ``describe`` returns ``Effects(reads={"p"})``.

Any other statement leads to an unknown place: every value that comes there may
be read. None is left in the Fortran that a preparation accepts (see
``accepted_forms``).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from itertools import takewhile
from typing import NamedTuple

from fparser.two.Fortran2003 import Comment
from fparser.two.utils import Base

from compiler.frontend.accepted_forms import name_refused_form
from compiler.frontend.syntax import (
    NodeOrSequence,
    find_loop_condition,
    find_part,
    get_condition,
    get_conditional_statement,
    get_construct_name,
    get_left_construct_name,
    get_selector,
    kind_of,
    list_children,
    walk_nodes,
    walk_parent_pairs,
)


@dataclass(frozen=True)
class UnknownPart:
    """
    A part of a statement that does more than the sources or FTC tell.

    It stands in place of a list. It counts as true, as a list with items does,
    and iterating over it fails: whoever asks has to say what it means there.
    """

    node: Base

    # What it does or holds that is not known: ``has a branch to a label``.
    reason: str

    def __str__(self) -> str:
        first, _, _ = str(self.node).partition("\n")
        return f"{self.reason}: {first}"


# What a query lists, or the part that keeps it from listing all.
type Answer[T] = tuple[T, ...] | UnknownPart


class JumpKind(Enum):
    """How a statement sends control elsewhere than to the next statement."""

    # Behind the construct it leaves.
    EXIT = "EXIT"

    # To the next iteration of a loop.
    CYCLE = "CYCLE"

    # To the caller of the **Routine**.
    RETURN = "RETURN"

    # Nowhere: STOP and ERROR STOP end the program.
    STOP = "STOP"


class Jump(NamedTuple):
    """A statement that sends control elsewhere than to the next statement."""

    # The EXIT, CYCLE, RETURN, STOP or ERROR STOP itself, without the IF of a
    # one-line IF.
    statement: Base

    kind: JumpKind

    # The statement that opens the construct that an EXIT leaves or a CYCLE
    # goes on with.
    # Loops that share an end are one construct, so the construct would not tell
    # them apart.
    # None for RETURN and STOP.
    target: Base | None

    def names_construct(self) -> bool:
        """Tell whether an EXIT or a CYCLE names what it leaves."""
        return (
            self.target is not None
            and get_left_construct_name(self.statement) is not None
        )


class Effects(NamedTuple):
    """
    What a part of a statement does with the values asked about.

    It reads values before it sets any. Other values may be named too.
    """

    reads: Collection[str] = ()

    # Those it always gives a new value, which leaves nothing of the old one.
    # An assignment to an element does not set an array.
    sets: Collection[str] = ()

    # Those it may read or set, where the caller cannot tell.
    unsure: Collection[str] = ()


class Reads(NamedTuple):
    """The values that may be read before they are set."""

    # Those that a statement on a known path reads.
    certain: set[str]

    # Those for which the caller was unsure of a statement, or where control
    # goes on in a way that is not known.
    unknown: set[str]

    @property
    def possible(self) -> set[str]:
        return self.certain | self.unknown


# Describe a part of the source that runs as one:
# - a statement, such as an assignment, a CALL or a RETURN;
# - a WHERE or FORALL construct;
# - the ``Loop_Control`` of a counted DO or a DO CONCURRENT, which reads the
#   bounds once and sets the variable of a counted DO;
# - the expression that an IF, a DO WHILE or a SELECT CASE decides by;
# - an ASSOCIATE or SELECT TYPE statement;
# - the ``Specification_Part`` of a BLOCK construct.
#
# Within an ASSOCIATE or a BLOCK, a name can stand for another variable.
type Describe = Callable[[Base], Effects]


# The statements that transfer values between variables and a file, by a Routine
# where a type defines its own input or output.
TRANSFERRING = frozenset({"Print_Stmt", "Read_Stmt", "Write_Stmt"})

# Those, and the others that do input or output.
INPUT_OUTPUT_STATEMENTS = TRANSFERRING | {
    "Backspace_Stmt",
    "Close_Stmt",
    "Endfile_Stmt",
    "Flush_Stmt",
    "Inquire_Stmt",
    "Open_Stmt",
    "Rewind_Stmt",
    "Wait_Stmt",
}

# The statements and constructs that assign many values wherever they stand.
MANY_ASSIGNING = frozenset(
    {"Forall_Construct", "Forall_Stmt", "Where_Construct", "Where_Stmt"}
)

# What runs and goes on to the next statement.
_PLAIN = (
    INPUT_OUTPUT_STATEMENTS
    | MANY_ASSIGNING
    | {
        "Allocate_Stmt",
        "Assignment_Stmt",
        "Call_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Pointer_Assignment_Stmt",
    }
)

# The constructs and statements under which a statement runs only where a
# condition holds.
CONDITIONAL = MANY_ASSIGNING | {
    "Case_Construct",
    "If_Construct",
    "If_Stmt",
    "Select_Type_Construct",
}

# What only leads to the next statement.
_INERT = frozenset(
    {"Comment", "Continue_Stmt", "Data_Stmt", "End_Do_Stmt", "Format_Stmt"}
)

# What sends control elsewhere.
_JUMPS = {
    "Cycle_Stmt": JumpKind.CYCLE,
    "Error_Stop_Stmt": JumpKind.STOP,
    "Exit_Stmt": JumpKind.EXIT,
    "Return_Stmt": JumpKind.RETURN,
    "Stop_Stmt": JumpKind.STOP,
}

# The statements that open a construct that an EXIT may name.
_LOOP_OPENINGS = frozenset({"Label_Do_Stmt", "Nonlabel_Do_Stmt"})
_OPENINGS = _LOOP_OPENINGS | {
    "Associate_Stmt",
    "Block_Stmt",
    "If_Then_Stmt",
    "Select_Case_Stmt",
    "Select_Type_Stmt",
}

# A directive with which OpenMP leaves a construct.
_CANCELLING = re.compile(r"(?i)\s*!\$omp\s+cancel")

# The constructs whose statements the flow follows one by one.
#
# A Specification_Part here is not the first of its BLOCK.
# fparser puts comments and FORMAT lines between the statements into one, most
# of them within an Implicit_Part.
_CONSTRUCTS = frozenset(
    {
        "Action_Term_Do_Construct",
        "Associate_Construct",
        "Block_Construct",
        "Block_Label_Do_Construct",
        "Block_Nonlabel_Do_Construct",
        "Case_Construct",
        "If_Construct",
        "Implicit_Part",
        "Select_Type_Construct",
        "Specification_Part",
    }
)

# The statements that divide an IF or a SELECT construct after its first one.
_DIVIDING = frozenset(
    {
        "Case_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "End_Select_Stmt",
        "End_Select_Type_Stmt",
        "Type_Guard_Stmt",
    }
)


# The other statements that lead to the next one, or to a part of the construct
# that they stand in.
_LEADING = (
    _PLAIN
    | _INERT
    | _OPENINGS
    | _DIVIDING
    | {
        # Declarations, which only evaluate bounds and lengths.
        "Contiguous_Stmt",
        "Type_Declaration_Stmt",
        "Use_Stmt",
        # Parts of constructs.
        "Elsewhere_Stmt",
        "End_Associate_Stmt",
        "End_Block_Stmt",
        "End_Forall_Stmt",
        "End_Where_Stmt",
        "Forall_Construct_Stmt",
        "If_Stmt",
        "Masked_Elsewhere_Stmt",
        "Where_Construct_Stmt",
    }
)


def read_jump_kind(statement: Base) -> JumpKind | None:
    """
    Read how a statement itself sends control elsewhere.

    None for any other statement, a one-line IF with an EXIT among them, and
    for one whose way ``list_jumps`` does not know, such as a GOTO.
    """
    return _JUMPS.get(kind_of(statement))


def list_jumps(nodes: NodeOrSequence) -> Answer[Jump]:
    """
    List the statements in ``nodes`` that send control elsewhere than to the
    next statement, also those that stay inside ``nodes``.

    Unknown where ``nodes`` have a form that may do it in another way, such as
    a branch to a label.
    """
    jumps: list[Jump] = []
    for node in _walk_executable(nodes):
        kind = kind_of(node)
        if kind == "Comment":
            if _CANCELLING.match(str(node)):
                return UnknownPart(node, "has a directive that may leave")
            continue

        if (jump := _JUMPS.get(kind)) is not None:
            target = None
            if jump in {JumpKind.EXIT, JumpKind.CYCLE}:
                target = _find_opening(node)
                if target is None:
                    return UnknownPart(node, "leaves what FTC looks at")
            jumps.append(Jump(node, jump, target))

        # A label after ``err=`` or in the arguments of a CALL is no accepted
        # form either.
        reason = name_refused_form(node, kind)
        if reason is not None:
            return UnknownPart(node, f"has {reason}")
        if jump is None and kind.endswith("_Stmt") and kind not in _LEADING:
            return UnknownPart(node, f"has an unknown statement ({kind})")
    return tuple(jumps)


def list_leaving_jumps(nodes: NodeOrSequence) -> Answer[Jump]:
    """
    List the statements in ``nodes`` through which control may go on outside
    of them, without coming to their end.

    For the body of a loop, a CYCLE of that loop is one, for the loop itself it
    is none. Unknown as ``list_jumps`` says.
    """
    jumps = list_jumps(nodes)
    if isinstance(jumps, UnknownPart) or not jumps:
        return jumps

    inside = {id(node) for node in walk_nodes(nodes)}
    return tuple(
        jump
        for jump in jumps
        if jump.target is None or id(jump.target) not in inside
    )


def _walk_executable(node: NodeOrSequence) -> Iterator[Base]:
    """
    Walk the nodes that run, so without the declarations of a BLOCK.

    fparser puts comments between its statements among declarations too.
    """
    if isinstance(node, Base):
        yield node
    for child in list_children(node):
        if kind_of(child) == "Specification_Part":
            yield from walk_nodes(child, Comment)
        elif isinstance(child, (Base, tuple, list)):
            yield from _walk_executable(child)


def _find_opening(statement: Base) -> Base | None:
    """
    Find the statement that opens the construct that an EXIT or a CYCLE names
    or, unnamed, the innermost loop around it.

    None where that stands outside the tree of the statement.
    """
    name = get_left_construct_name(statement)
    for child, parent in walk_parent_pairs(statement):
        before = takewhile(
            lambda node, child=child: node is not child, list_children(parent)
        )
        for opening in reversed(list(before)):
            if (
                kind_of(opening) in _LOOP_OPENINGS
                if name is None
                else kind_of(opening) in _OPENINGS
                and _read_name(opening) == name
            ):
                return opening
    return None


@dataclass
class _Place:
    """A point that control passes."""

    # What runs there, None where nothing does.
    part: Base | None = None

    # Whether control goes on from there in a way that the flow does not know.
    unknown: bool = False

    # The places that control goes to once ``part`` has run.
    following: list[int] = field(default_factory=list)


class _Enclosing(NamedTuple):
    """A construct around a statement, which EXIT may leave."""

    # The statement that opens it.
    opening: Base

    end: int

    # Where the next trip of a loop starts, None for any other construct.
    trip: int | None = None


class _Branch(NamedTuple):
    """The statement that opens a branch, or ends a construct, and the rest."""

    opening: Base
    body: list[Base]


class ControlFlow:
    """
    The ways that control can take through a sequence of statements.

    They are those of an ``Execution_Part``, or a part of them such as the body
    of a loop. The tree must not change while the flow is in use.

    Comments count for nothing, OpenMP directives among them: the preparation of
    a **Selected routine** removes those.
    """

    def __init__(self, statements: Sequence[Base]) -> None:
        # Kept with their ids, so that no other node takes one.
        self._statements = tuple(statements)
        self._places: list[_Place] = []

        # The places inside each statement and construct, by its ``id``.
        self._inside: dict[int, range] = {}

        # The constructs around the statement being added, from the outside in.
        self._enclosing: list[_Enclosing] = []

        # What adds a construct, by the kind of its first statement.
        self._openers = {
            "Associate_Stmt": self._add_block,
            "Block_Stmt": self._add_block,
            "If_Then_Stmt": self._add_if,
            "Label_Do_Stmt": self._add_loop,
            "Nonlabel_Do_Stmt": self._add_loop,
            "Select_Case_Stmt": self._add_select,
            "Select_Type_Stmt": self._add_select,
        }

        self._start = self._add_place()
        self._add_sequence(self._statements, self._start)

    def find_later_reads(
        self,
        selection: Collection[Base],
        values: Collection[str],
        describe: Describe,
    ) -> Reads:
        """
        Find the ``values`` that may be read after the end of ``selection``
        before they are set.

        The selection is a **Nest**, or several that run one after another. What
        it reads itself when it runs again is not reported: that is for the
        caller to check. Whoever needs the values once the **Routine** returns,
        such as its caller, is not reported either.

        All are unknown where the selection stands in a construct that the flow
        does not follow.
        """
        inside: set[int] = set()
        for node in selection:
            places = self._inside.get(id(node))
            if places is None:
                return Reads(set(), set(values))
            inside.update(places)

        if any(self._places[place].unknown for place in inside):
            return Reads(set(), set(values))

        starts = {
            following
            for place in inside
            for following in self._places[place].following
        }
        return self._follow(starts - inside, values, describe, inside)

    def find_first_reads(
        self, values: Collection[str], describe: Describe
    ) -> Reads:
        """
        Find the ``values`` that may be read before they are set, from the first
        statement on.

        For the body of a loop, an iteration may read these from the one before
        it.
        """
        return self._follow({self._start}, values, describe, frozenset())

    def _follow(
        self,
        starts: Iterable[int],
        values: Collection[str],
        describe: Describe,
        excluded: Collection[int],
    ) -> Reads:
        """
        Find what is read from ``starts`` on, without entering the places in
        ``excluded``.
        """
        certain: set[str] = set()
        unknown: set[str] = set()

        # The values that have come to each place without being set, and those
        # that have yet to be followed from one.
        reached: defaultdict[int, set[str]] = defaultdict(set)
        waiting = [(place, set(values)) for place in starts]
        while waiting:
            number, arriving = waiting.pop()
            held = arriving - reached[number] - certain
            if not held:
                continue

            reached[number] |= held
            place = self._places[number]
            if place.unknown:
                unknown |= held
                continue

            if place.part is not None:
                effects = describe(place.part)
                certain |= held.intersection(effects.reads)
                held.difference_update(effects.reads)
                unknown |= held.intersection(effects.unsure)
                held.difference_update(effects.unsure, effects.sets)
            waiting += [
                (following, held)
                for following in place.following
                if following not in excluded
            ]
        return Reads(certain, unknown - certain)

    def _add_place(
        self,
        before: int | None = None,
        part: Base | None = None,
        *,
        unknown: bool = False,
    ) -> int:
        """
        Add a place that control reaches from ``before``.

        Without ``before``, nothing leads there yet.
        """
        place = len(self._places)
        self._places.append(_Place(part, unknown))
        if before is not None:
            self._connect(before, place)
        return place

    def _connect(self, place: int, following: int) -> None:
        self._places[place].following.append(following)

    # The methods below add statements that control comes to from ``place``, and
    # return the place that it leaves them from.

    def _add_sequence(self, nodes: Sequence[Base], place: int) -> int:
        """Add statements and constructs that stand one after another."""
        for index, node in enumerate(nodes):
            add_opened = self._openers.get(kind_of(node))
            if add_opened is not None:
                # The rest stands in the construct that this statement opens.
                # That also holds for ``do 10 j = 1, m`` inside ``do 10 i = 1,
                # n``: fparser reads loops that share an end as one construct.
                return add_opened(node, nodes[index + 1 :], place)

            first = len(self._places)
            place = self._add_node(node, place)
            self._inside[id(node)] = range(first, len(self._places))
        return place

    def _add_node(self, node: Base, place: int) -> int:
        """Add one statement or construct."""
        kind = kind_of(node)
        if kind in _INERT:
            return place
        if kind in _CONSTRUCTS:
            return self._add_sequence(list_children(node), place)
        if kind == "If_Stmt":
            place = self._add_place(place, get_condition(node))
            end = self._add_place(place)
            action = get_conditional_statement(node)
            self._connect(self._add_node(action, place), end)
            return end
        if kind in _PLAIN:
            return self._add_place(place, node)

        jumps = list_jumps(node)
        if read_jump_kind(node) is None or isinstance(jumps, UnknownPart):
            self._add_place(place, unknown=True)
            return self._add_place()

        (jump,) = jumps
        if jump.target is None:
            self._add_place(place, node)
        elif (target := self._find_target(jump)) is not None:
            self._connect(place, target)
        else:
            self._add_place(place, unknown=True)
        return self._add_place()

    def _find_target(self, jump: Jump) -> int | None:
        """
        Find the place that an EXIT or a CYCLE leads to, None where the
        construct is not in the flow.
        """
        return next(
            (
                construct.end if jump.kind is JumpKind.EXIT else construct.trip
                for construct in self._enclosing
                if construct.opening is jump.target
            ),
            None,
        )

    def _add_loop(self, header: Base, body: Sequence[Base], place: int) -> int:
        """Add a DO statement and what it repeats."""
        control = find_part(header, "Loop_Control")
        condition = (
            find_loop_condition(control) if control is not None else None
        )
        if control is not None and condition is None:
            # A counted loop reads its bounds once, before the first trip.
            place = self._add_place(place, control)

        # A DO WHILE reads its condition before each trip.
        # A DO without control has no other end than EXIT.
        trip = self._add_place(place, condition)
        end = self._add_place(trip if control is not None else None)

        self._enclosing.append(_Enclosing(header, end, trip))
        self._connect(self._add_sequence(body, trip), trip)
        self._enclosing.pop()
        return end

    def _add_if(self, header: Base, rest: Sequence[Base], place: int) -> int:
        """Add the branches of an IF construct."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(header, end))
        for opening, body in _divide(header, rest):
            kind = kind_of(opening)
            if kind == "End_If_Stmt":
                self._connect(place, end)
            elif kind == "Else_Stmt":
                self._connect(self._add_sequence(body, place), end)
                place = self._add_place()
            else:
                # The next condition is read where this one does not hold.
                place = self._add_place(place, get_condition(opening))
                self._connect(self._add_sequence(body, place), end)
        self._enclosing.pop()
        return end

    def _add_select(
        self, header: Base, rest: Sequence[Base], place: int
    ) -> int:
        """Add the branches of a SELECT construct, of which one runs at most."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(header, end))

        chosen = kind_of(header) == "Select_Case_Stmt"
        place = self._add_place(
            place, get_selector(header) if chosen else header
        )

        first, *branches, _ = _divide(header, rest)
        place = self._add_sequence(first.body, place)
        for _, body in branches:
            self._connect(self._add_sequence(body, place), end)
        if not any(_is_default(opening) for opening, _ in branches):
            self._connect(place, end)
        self._enclosing.pop()
        return end

    def _add_block(self, header: Base, rest: Sequence[Base], place: int) -> int:
        """Add the statements of an ASSOCIATE or BLOCK construct."""
        end = self._add_place()
        self._enclosing.append(_Enclosing(header, end))

        body = rest
        if kind_of(header) == "Associate_Stmt":
            place = self._add_place(place, header)
        elif kind_of(rest[0]) == "Specification_Part":
            declarations, *body = rest
            place = self._add_place(place, declarations)

        *body, _ = body
        self._connect(self._add_sequence(body, place), end)
        self._enclosing.pop()
        return end


def _read_name(header: Base) -> str | None:
    """Read the lower-case name of the construct that a statement opens."""
    name = get_construct_name(header)
    return name.lower() if name is not None else None


def _divide(header: Base, rest: Sequence[Base]) -> list[_Branch]:
    """
    Divide a construct at the statements that open its branches and end it.

    ``rest`` is what stands after its first statement, ``header``.
    """
    branches = [_Branch(header, [])]
    for node in rest:
        if kind_of(node) in _DIVIDING:
            branches.append(_Branch(node, []))
        else:
            branches[-1].body.append(node)
    return branches


def _is_default(opening: Base) -> bool:
    """Tell CASE DEFAULT or CLASS DEFAULT from other branches."""
    _, choice, *_ = str(opening).upper().split()
    return choice == "DEFAULT"
