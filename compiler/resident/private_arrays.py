"""
Give each iteration its own elements of a private array whose size is known only
when the program runs.

A private array is here what OpenMP calls one: an array that the PRIVATE
clause of a loop's directive names, so that every thread works on a copy of
its own. A loop that works on one line of a field at a time often keeps a
copy of the line in such an array:

    real :: line(0:n)
    !$omp parallel do private(i, j, line)
    do j = 1, m
      line = u(0:n, j)
      do i = 1, n - 1
        u(i,j) = 0.5 * (line(i-1) + line(i+1))
      end do
    end do

Every thread has a line of its own; an entry runs all iterations at once and
needs one per iteration. The array is expanded: it gets a dimension for each
of the loops that stand directly inside one another, from the one the
directive names down to the first that holds more than a loop, and is
allocated around them:

    real, allocatable :: line(:,:)
    allocate(line(0:n, 1:m))
    do j = 1, m
      do fort_prv1_1 = lbound(line,1), ubound(line,1)
        line(fort_prv1_1, j) = u(fort_prv1_1 - (lbound(line,1)) + (0), j)
      end do
    end do
    do j = 1, m
      do i = 1, n - 1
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

    do j = 1, m
      line = u(j, :)

gives the array the loop's dimension first:

    allocate(line(1:m, 0:n))
    do j = 1, m
      do fort_prv1_1 = lbound(line,2), ubound(line,2)
        line(j, fort_prv1_1) = u(j, fort_prv1_1 - ...)

The array is then laid out as the array it copies: an entry walks both in
one order, where it would otherwise have to walk one of them across its
lines. Sections that do not agree on a layout leave it as above.

The array is left as it is, with the reason in the record, where it is used
outside the loops that make it private, where the loops do not count by one
between bounds that stay as they are, or where a LOGICAL array is used other
than element by element. Arrays of constant size are not looked at: those
are the private arrays of the glossary, whose elements an entry holds as
scalars.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_parent_begun_by,
    find_part,
    get_namelist_group,
    kind_of,
    list_written_in,
    walk_ancestors,
)
from compiler.resident.editing import (
    INDENT,
    Code,
    Edit,
    Numbered,
    Prefix,
    compile_name_pattern,
    find_called_before,
    find_top_level_parts,
    read_comment,
    read_indent,
    shares_lines,
    wrap_statement,
)
from compiler.resident.routines import (
    LOOP,
    NEST_STATEMENTS,
    DeclaredAxis,
    Loop,
    Rewrite,
    Routine,
    RoutinePatterns,
    Selected,
    collapse_blanks,
    list_dummy_names,
    list_names_in,
    list_type_declarations,
    normalize,
    read_declarations,
    read_header_margin,
    read_line_span,
)
from compiler.scopes.resident_syntax import is_whole_axis
from compiler.scopes.segments import (
    PRIVATE_MARKER,
    read_private_names,
    write_private_marker,
)

from .array_statements import write_nest
from .associations import Change, Scopes, list_changed_names
from .change_summaries import (
    ChangeSummaries,
    find_variable_at,
    list_explicit_calls,
    list_referenced_variables,
    summarize_changes,
    write_openmp_source,
)
from .forms import counts_by_one
from .names import (
    ELEMENTAL,
    Modules,
    Names,
    Reach,
    Unchanged,
    Variable,
    list_subscripts,
)

# The intrinsic functions that ask an array for its bounds or its size and read
# none of its elements.
_INQUIRIES = frozenset({"lbound", "ubound", "size"})

# The types of the arrays that are expanded, at the start of a declaration.
_TYPES = re.compile(r"(?i)(real|integer|logical|double\s*precision)\b")

# A name in the text of an expression: not the letters of a number, of an
# operator such as ``.and.``, or of a component after ``%``.
_NAME = re.compile(r"(?i)(?<![\w.%])[a-z]\w*")

# The statements a loop body may hold for its statements to get the loops each
# for itself.
_PLAIN = NEST_STATEMENTS | {"Cycle_Stmt", "Exit_Stmt", "Continue_Stmt"}


class PrivateArrayRecord(TypedDict):
    """
    A private array of run-time size: ``expanded`` over that many ``loops``, or
    the ``reason`` it stays.
    """

    routine: str
    array: str

    # The line where the nest starts that the array was expanded over.
    line: NotRequired[int]

    expanded: NotRequired[bool]
    loops: NotRequired[int]
    reason: NotRequired[str]


class _Refused(Exception):
    """Why an array of a routine stays as it is."""

    def __init__(self, routine: str, array: str, reason: str):
        super().__init__(reason)
        self.routine, self.array, self.reason = routine, array, reason


@dataclass
class _Plan:
    """What was done to the private arrays of one routine."""

    # The expanded arrays, and whether each is LOGICAL.
    arrays: dict[str, bool] = field(default_factory=lambda: {})

    # How many loops carry the arrays of each nest they were expanded
    # over, in the order of the source.
    depths: list[int] = field(default_factory=lambda: [])


def _read_marked_names(loop: Base, lines: Sequence[str]) -> set[str]:
    """
    Read the names that the ``!$fort private`` comment of a loop lists.

    The comment stands at the end of the loop's DO statement.
    For ``do j = 1, m  !$fort private(i, j, line)`` the names are ``i``, ``j``
    and ``line``.
    """
    # Read from the line: the tree keeps a comment with whatever construct
    # follows it.
    return read_private_names(
        read_comment(lines[read_line_span(Loop(loop).statement)[1] - 1])
    )


def _list_marked_loops(
    nodes: Iterable[Base], lines: Sequence[str]
) -> Iterator[tuple[Base, set[str]]]:
    """
    List the loops with a ``!$fort private`` comment, each with its names.

    A loop that stands in another such loop is not listed.
    """
    for node in nodes:
        if kind_of(node) == LOOP and (names := _read_marked_names(node, lines)):
            yield node, names
        elif hasattr(node, "content"):
            yield from _list_marked_loops(node.content, lines)


def _has_own_line(lines: Sequence[str], node: Base) -> bool:
    """
    Check whether a statement has one line to itself and no label or name.
    """
    first, last = read_line_span(node)
    return (
        first == last
        and not shares_lines(lines[first - 1 : first])
        and getattr(node.item, "label", None) is None
        and getattr(node.item, "name", None) is None
    )


# The constructs and routines within a routine that may give a name a meaning
# of their own.
_NAMING_SCOPES = frozenset(
    {"Block_Construct", "Subroutine_Subprogram", "Function_Subprogram"}
)


def _count_names(node: Base | None) -> Counter[str]:
    """Count how often each name stands in a part of a tree, in lower case."""
    return Counter(
        str(item).lower() for item in walk(node) if kind_of(item) == "Name"
    )


def _list_namelist_objects(read: Base, group: str, names: Names) -> set[str]:
    """
    List the names that a READ statement of the namelist group ``group``
    gives a value: the objects of the group, by the names that the routine
    sees them by.

    The group is what the innermost BLOCK construct or internal routine
    around the statement that names it makes it, else what the routine's
    scopes make it.
    Where the sources do not show the group's objects, it may be any name
    that the routine names.
    """
    block = next(
        (
            outer
            for outer in walk_ancestors(read)
            if kind_of(outer) in _NAMING_SCOPES
            and outer is not names.node
            and names.find_named_in(outer, group) is not None
        ),
        None,
    )
    objects = names.list_namelist_objects(group, block)
    if objects is None:
        return set(_count_names(names.node))
    return set(objects)


def _collect_changed_names(
    nodes: Iterable[Base], scope: Routine, names: Names
) -> set[str]:
    """
    Collect the names that statements of ``scope`` may give a value.

    Those are the names that ``list_changed_names`` says a statement may change,
    such as what it assigns, a loop's variable, what is handed to a routine
    and what a specifier such as ``iostat=k`` assigns, by the variable that an
    associate name stands for; the objects of the namelist groups that are
    read; and what is handed to a function, which may change what it is
    given.
    """
    scopes = Scopes(scope, names)
    found: set[str] = set()
    for node in nodes:
        found.update(
            scopes.find_standing_for(change.name, change.at).name
            for change in list_changed_names(node, scopes).named
        )
        for item in walk(node):
            kind = kind_of(item)
            if (
                kind == "Read_Stmt"
                and (group := get_namelist_group(item)) is not None
            ):
                found |= _list_namelist_objects(item, group, names)
            elif kind == "Function_Reference":
                found.update(list_names_in(item))
            elif kind == "Part_Ref" and not names.is_array(str(item.items[0])):
                found.update(list_names_in(item.items[1]))
    return found


def _list_identifiers(text: str, names: Names) -> set[str]:
    """
    List the names of variables in the text of an expression, in lower case.

    The name of an elemental intrinsic function or of an inquiry that is
    called, such as ``ubound`` in ``ubound(u,1)``, is none, unless the sources
    declare it.
    """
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


def _is_constant(text: str, names: Names) -> bool:
    """Check whether an expression names nothing but constants."""
    return all(
        (declared := names.find(name)) is not None
        and "parameter" in declared.attributes
        for name in _list_identifiers(text, names)
    )


def _is_stable(
    text: str, names: Names, own: Collection[str], changed: Collection[str]
) -> bool:
    """
    Check whether an expression keeps the value it has at the routine's start.

    It does where it names constants, the routine's own variables that nothing
    gives a value, and the bounds of its arrays that cannot be allocated anew.
    ``own`` are the names that the routine declares and ``changed`` those that
    some statement may give a value.
    """

    # An inquiry about an array of the routine's own that is neither ALLOCATABLE
    # nor a POINTER reads no value that changes: the array's name is taken out
    # of the text.
    def remove_array_with_stable_bounds(match: re.Match[str]) -> str:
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
        r"(?i)((?:lbound|ubound|size)\s*\(\s*)([a-z]\w*)(\s*[,)])",
        remove_array_with_stable_bounds,
        text,
    )
    return all(
        (declared := names.find(name)) is not None
        and (
            "parameter" in declared.attributes
            or (name in own and name not in changed)
        )
        for name in _list_identifiers(rest, names)
    )


class _MarkedLoops(NamedTuple):
    """The marked loops in a selected routine, each with its private names."""

    scope: Routine
    execution: Base
    loops: list[tuple[Base, set[str]]]


def _list_selected_loops(rewrite: Rewrite) -> Iterator[_MarkedLoops]:
    """List the selected routines that hold marked loops."""
    for scope, execution in rewrite.list_routines():
        marked = list(_list_marked_loops(execution.content, rewrite.lines))
        if marked:
            yield _MarkedLoops(scope, execution, marked)


class _OpenMPLoop(NamedTuple):
    """A marked loop and its scopes as a compiler with OpenMP reads them."""

    loop: Base
    scopes: Scopes


def _read_openmp_loops(
    text: str, selected: Selected, summaries: ChangeSummaries
) -> dict[tuple[int, int], _OpenMPLoop]:
    """
    Read marked loops by source span, keeping lines that only OpenMP compiles.

    Use the current source, which may have changed since specialization.
    Leave the table empty where either reading suffices or parsing failed.
    """
    openmp = summaries.with_openmp
    if openmp is summaries or openmp.unreadable_lines:
        return {}

    source = write_openmp_source(text)
    if source is None:
        return {}

    rewrite = Rewrite(source, selected)
    found: dict[tuple[int, int], _OpenMPLoop] = {}
    for routine, _, marked in _list_selected_loops(rewrite):
        scopes = Scopes(routine, Names(routine, openmp.modules))
        for loop, _ in marked:
            found[read_line_span(loop)] = _OpenMPLoop(loop, scopes)
    return found


class _LoopChanges:
    """What a loop may change, its calls followed."""

    def __init__(self, loop: Base, scopes: Scopes, summaries: ChangeSummaries):
        self.names = scopes.names
        self.scopes = scopes
        self.summaries = summaries
        self.variables: set[Variable] = set()
        self.stores_aliased = False
        self.unknown = False
        self.loop = loop

        # Names in calls in statements whose changes are not all known,
        # including what their associate names stand for.
        self.possible_arguments: set[str] = set()

        for statement in walk(loop):
            kind = kind_of(statement)
            if not (kind.endswith("_Stmt") or kind == "Comment"):
                continue

            changes = summaries.list_statement_changes(statement, scopes)
            self.variables.update(changes.variables)
            self.stores_aliased |= changes.stores_aliased
            if changes.reasons:
                # An unknown call may change even a local passed to it.
                self.unknown = True
                self.possible_arguments.update(
                    scopes.find_standing_for(name, call).name
                    for call in list_explicit_calls(statement, scopes)
                    for name in list_names_in(call)
                )

    def find_bound_obstacle(self, lines: Sequence[str]) -> str | None:
        """Find why a loop bound cannot give the array a dimension."""
        for level in Loop(self.loop).list_chain():
            if not counts_by_one(level, self.scopes):
                return "a loop around it does not count by one"

            if not _has_own_line(lines, level.statement) or not _has_own_line(
                lines, level.end
            ):
                return "a loop around it does not open and close on lines of their own"

            if any(self.calls_unsafe_function(bound) for bound in level.limits):
                return "a bound of a loop around it calls a function"

            if any(self.may_change_bound(bound) for bound in level.limits):
                return (
                    "the bounds of a loop around it change while the loops run"
                )
        return None

    def calls_unsafe_function(self, bound: Base) -> bool:
        """Tell whether evaluating a bound again may change the program."""
        functions = self.summaries.list_repeatable_functions(bound, self.scopes)
        if functions is None:
            return True

        # Summaries do not list what a function reads.
        # It may read any module or COMMON variable and its actual arguments.
        if functions and (
            self.unknown
            or self.stores_aliased
            or any(
                self.summaries.is_module_or_common(variable)
                for variable in self.variables
            )
            or self.may_change_bound(bound)
        ):
            return True

        return any(
            function.startswith(self.scopes.routine.qualified + "::")
            for function in functions
        )

    def may_change_bound(self, bound: Base) -> bool:
        """Tell whether the loop may change a variable in this bound."""
        stores_aliased = self.stores_aliased or self.unknown
        for variable, reference in list_referenced_variables(
            bound, self.scopes
        ):
            if not isinstance(variable, Change):
                if stores_aliased and self.summaries.may_return_pointer(
                    variable, self.scopes
                ):
                    return True
                continue

            if self.may_change(variable):
                return True

            if (
                stores_aliased
                and self.scopes.read_variable_path(reference, bound)
                and (
                    self.scopes.may_designate_pointer(reference, bound)
                    or self.scopes.may_designate_target(reference, bound)
                )
            ):
                return True
        return False

    def may_change(self, bound: Change) -> bool:
        """Tell whether the loop may change what this name stands for."""
        # A COMMON block has its own check below, by block name.
        name = bound.name
        lookup = self.names.look_at(bound.at)
        if lookup.find_exposure(name, include_common=False) is not None:
            return True

        variable = find_variable_at(name, bound.at, self.scopes)

        # Summaries omit locals that live only for a BLOCK.
        # Their assignments and uses as arguments still count inside it.
        if variable is None:
            return name in _collect_changed_names(
                (self.loop,), self.scopes.routine, self.names
            )

        # Two routines may name the same COMMON storage differently.
        if isinstance(variable, Variable):
            block = self.summaries.find_common_block(variable)
            if block is not None and any(
                self.summaries.find_common_block(changed) == block
                for changed in self.variables
            ):
                return True

        return variable in self.variables or (
            self.unknown
            and (
                name in self.possible_arguments
                or self.names.find_reach(name) != Reach.NOTHING
            )
        )


class _Private:
    """
    A routine whose loops an OpenMP directive gave private names: the loops, and
    what its names stand for.
    """

    def __init__(
        self,
        marked_loops: _MarkedLoops,
        lines: Sequence[str],
        summaries: ChangeSummaries,
        openmp_loops: Mapping[tuple[int, int], _OpenMPLoop],
    ) -> None:
        scope, execution, loops = marked_loops
        self.openmp_loops = openmp_loops
        self.summaries = summaries
        self.scope, self.execution, self.lines = scope, execution, lines

        # The names of each loop's comment, by the loop's id.
        self.named = {id(loop): marked for loop, marked in loops}

        # How often the statements of each loop name each name, by the loop's
        # id.
        self.mentions = {
            id(loop): _count_names(loop) for loop, _marked_names in loops
        }

        # Each loop with the private names it uses: a directive may name what
        # its loop never touches.
        self.loops = [
            (loop, marked & self.mentions[id(loop)].keys())
            for loop, marked in loops
        ]

        # What the routine declares, and its dummy arguments.
        self.own, self.dummies = (
            read_declarations(scope.node),
            set(list_dummy_names(scope.node)),
        )
        self.names = Names(scope, summaries.modules)
        self.specification = find_part(scope.node, "Specification_Part")

        # How often the statements and the specifications name each name.
        self.used, self.specified = (
            _count_names(execution),
            _count_names(self.specification),
        )

        # What the internal routines name of this one's, and what they may
        # change: not what they declare.
        self.inner: set[str] = set()
        self.changed = _collect_changed_names(
            execution.content, scope, self.names
        )
        for item in list_written_in(scope.node):
            theirs = set(read_declarations(item))
            self.inner |= _count_names(item).keys() - theirs
            self.changed |= (
                _collect_changed_names((item,), scope, self.names) - theirs
            )

        # Why a bound is unsafe, by the loop's id.
        self._within: dict[int, str | None] = {}

    def find_bound_obstacle(self, loop: Base) -> str | None:
        """Check each bound with and without OpenMP, following calls."""
        changes = _LoopChanges(
            loop, Scopes(self.scope, self.names), self.summaries
        )
        reason = changes.find_bound_obstacle(self.lines)
        openmp = self.summaries.with_openmp
        if reason is not None or openmp is self.summaries:
            return reason

        # The allocation uses the loops of the first reading.
        # Each dimension must come from the same loop in both.
        other = self.openmp_loops.get(read_line_span(loop))
        if other is None or [
            read_line_span(level.node) for level in Loop(loop).list_chain()
        ] != [
            read_line_span(level.node)
            for level in Loop(other.loop).list_chain()
        ]:
            return "the loops around it cannot be matched with OpenMP"

        return _LoopChanges(
            other.loop, other.scopes, openmp
        ).find_bound_obstacle(self.lines)

    def find_dimensions(self, name: str) -> tuple[DeclaredAxis, ...] | None:
        """
        Find the declared dimensions of a private array of run-time size.

        Returns None for any other name.
        Such an array is one that the routine holds for itself: a REAL, INTEGER
        or LOGICAL array that is no dummy argument, has no further attribute and
        no initial value, and whose explicit bounds are not all constants.
        """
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

        dimensions = declared.axes
        if not dimensions or any(
            not lower or not upper or upper.startswith("*")
            for lower, upper in dimensions
        ):
            return None

        if all(
            _is_constant(bound, self.names)
            for pair in dimensions
            for bound in pair
        ):
            return None

        return dimensions

    def find_obstacle(self, name: str) -> str | None:
        """
        Find why a private array cannot get a dimension for the loops it is
        private to.

        Returns the reason as the array's record gives it, or None where the
        array can get the dimensions.
        """
        mine = [loop for loop, marked in self.loops if name in marked]
        if self.used[name] != sum(
            self.mentions[id(loop)][name] for loop in mine
        ):
            return "it is used outside the loops that make it private"

        if name in self.inner:
            return "an internal routine names it"

        if self.specified[name] != 1:
            return "another declaration names it"

        if len({len(Loop(loop).list_chain()) for loop in mine}) != 1:
            return "its loops do not stand as deep in one another everywhere"

        for loop in mine:
            if id(loop) not in self._within:
                self._within[id(loop)] = self.find_bound_obstacle(loop)
            if reason := self._within[id(loop)]:
                return reason

            if any(
                kind_of(item) in {"Exit_Stmt", "Cycle_Stmt"}
                and item.items[1] is not None
                for item in walk(loop)
            ):
                return "a statement leaves a named loop"
        return None


def _write_declared_bounds(
    private: _Private,
    chosen: Mapping[str, tuple[DeclaredAxis, ...]],
    numbers: Numbered,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """
    Write the bounds that each chosen array is allocated with.

    Returns them by the array's name, one text such as ``0:n`` for each
    dimension, and the variables that take the bounds which may change, by the
    text of the bound.

    The bounds an array is declared with are those of the call's start.
    A bound whose value the routine or what it calls may change is taken then,
    into a variable such as ``fort_prvb1`` that the allocation names in its
    place.
    """
    taken: dict[str, str] = {}
    bounds: dict[str, list[str]] = {}
    for name, dimensions in chosen.items():
        bounds[name] = []
        for dimension in dimensions:
            pair: list[str] = []
            for bound in dimension:
                if not _is_stable(
                    bound, private.names, private.own, private.changed
                ):
                    if bound not in taken:
                        taken[bound] = numbers.take_name()
                    bound = taken[bound]
                pair.append(bound)
            bounds[name].append(":".join(pair))
    return bounds, taken


def _redeclare(
    private: _Private, chosen: Mapping[str, tuple[DeclaredAxis, ...]]
) -> list[Edit]:
    """
    Build the edits that declare the chosen arrays allocatable.

    Each array gets a dimension more for each loop that carries it: under one
    loop, ``real :: line(0:n)`` becomes ``REAL, allocatable :: line(:, :)``.
    What a declaration declares besides the chosen arrays stays in a statement
    of its own.
    """
    edits: list[Edit] = []
    for declaration in list_type_declarations(private.scope.node):
        others, mine = declaration.split(chosen)
        if not mine:
            continue

        first, last = read_line_span(declaration.statement)
        indent = read_indent(private.lines[first - 1])
        replacement = (
            wrap_statement(declaration.write_statement(others), indent)
            if others
            else []
        )
        for entity in mine:
            name = str(entity.items[0])
            rank = len(chosen[name.lower()]) + next(
                len(Loop(loop).list_chain())
                for loop, marked in private.loops
                if name.lower() in marked
            )
            replacement.append(
                declaration.write_line(
                    indent,
                    [f"{name}({', '.join([':'] * rank)})"],
                    ["allocatable"],
                )
            )
        edits.append(Edit(first, last, replacement))
    return edits


class _Layout(Exception):
    """
    A use of an array cannot be written with the loops' dimensions among its
    own.
    """


# The number of a dimension, as the last argument of an inquiry.
_DIMENSION = re.compile(r",\s*(\d+)\s*\)")


def _choose_layouts(
    loop: Base, ranks: Mapping[str, int], controls: Sequence[str]
) -> dict[str, list[str | None]]:
    """
    Choose where the dimensions of each private array of a loop stand.

    ``ranks`` are the ranks that the arrays are declared with, by their names,
    and ``controls`` the variables of the loops that carry them.
    A layout has an entry for each dimension of the expanded array: a loop's
    variable, or None for one of the array's own.

    The loops' dimensions follow the array's own, as in ``[None, "j"]``, unless
    the statements that use an array whole name sections of other arrays
    that all hold one element for each of its own, at one place among the
    variables of the loops.
    The array is then laid out like those: ``line = u(j, :)`` gives ``line``
    the layout ``["j", None]``.
    """
    # The layouts that the sections of other arrays ask for, by the number of
    # dimensions they run over.
    found: dict[int, set[tuple[str | None, ...]]] = {}
    for statement in walk(loop):
        if kind_of(statement) != "Assignment_Stmt":
            continue

        # The ranks of the private arrays that the statement uses whole.
        whole = {
            ranks[str(item).lower()]
            for item in walk(statement)
            if kind_of(item) == "Name"
            and str(item).lower() in ranks
            and find_parent_begun_by(item, "Part_Ref") is None
        }
        for part in walk(statement) if whole else ():
            if (
                kind_of(part) != "Part_Ref"
                or str(part.items[0]).lower() in ranks
            ):
                continue

            subscripts = list_subscripts(part)
            if not any(
                kind_of(item) == "Subscript_Triplet" for item in subscripts
            ):
                continue

            layout = tuple(
                None if is_whole_axis(item) else normalize(item)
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


def _add_loop_subscripts(
    code: Code, name: str, layout: Sequence[str | None], routine: str
) -> None:
    """
    Give every use of an array in ``code`` the subscripts of the loops that
    carry it, where ``layout`` has them.

    With the layout ``[None, "j"]``, ``line(i-1)`` becomes ``line(i-1, j)``,
    the whole array ``line`` becomes ``line(:, j)`` and ``size(line)`` becomes
    ``size(line, 1)``.
    Under another layout an inquiry such as ``ubound(line, 1)`` gets the
    number that the dimension has in the expanded array.

    Raises ``_Layout`` where a use cannot be written with them among the array's
    own, and ``_Refused`` for the array of ``routine`` where a line ends
    between its name and its subscripts.
    """
    own = [place for place, entry in enumerate(layout) if entry is None]

    # The loops' dimensions after the array's own are added to what is there.
    appended = own == list(range(len(own)))
    suffix = ", ".join(entry for entry in layout if entry is not None)
    pattern = compile_name_pattern(name)
    for match, following, closing in code.list_references(pattern):
        inquiry = find_called_before(code.masked, match.start())
        if code.masked[following : following + 1] == "(":
            closing = code.require_closing(closing)
            if appended:
                code.change(closing, closing, ", " + suffix)
                continue

            inside = code.text[following + 1 : closing]
            parts = [
                inside[first:last].strip()
                for first, last in find_top_level_parts(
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
                # The bounds of its own dimensions are what they were.
                continue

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
                routine,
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


class _Extended(NamedTuple):
    """A source whose private arrays got their dimensions, see ``_extend``."""

    text: str

    # What was done to each routine that has expanded arrays, by its qualified
    # name, such as ``lines::smooth``.
    plans: dict[str, _Plan]

    # A record for each expanded array and each nest that carries it.
    records: list[PrivateArrayRecord]


def _extend(
    text: str,
    selected: Selected,
    summaries: ChangeSummaries,
    refused: dict[str, dict[str, str]],
) -> _Extended:
    """
    Give the private arrays of run-time size their further dimensions and their
    allocations.

    An array that cannot get them is noted in ``refused`` with the reason, by
    the qualified name of its routine and its own name.
    An array that is noted there already is left as it is.
    """
    rewrite = Rewrite(text, selected)
    openmp_loops = _read_openmp_loops(text, selected, summaries)
    lines, edits = rewrite.lines, rewrite.edits
    plans: dict[str, _Plan] = {}
    records: list[PrivateArrayRecord] = []
    numbers = Numbered(Prefix.PRIVATE_BOUND)
    for marked_loops in _list_selected_loops(rewrite):
        # Choose the arrays that can get the dimensions.
        scope = marked_loops.scope
        private = _Private(marked_loops, lines, summaries, openmp_loops)
        chosen: dict[str, tuple[DeclaredAxis, ...]] = {}
        for name in sorted(
            {name for _loop, marked in private.loops for name in marked}
        ):
            dimensions = private.find_dimensions(name)
            if dimensions is None or name in refused.get(scope.qualified, {}):
                continue

            reason = private.find_obstacle(name)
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

        # A bound that may change is taken into a variable before the first
        # statement of the routine, as in ``fort_prvb1 = nmod``.
        margin = read_header_margin(scope.node, lines)
        declared_bounds, taken = _write_declared_bounds(
            private, chosen, numbers
        )
        if taken:
            first = read_line_span(
                next(
                    item
                    for item in marked_loops.execution.content
                    if kind_of(item) != "Comment"
                )
            )[0]
            edits.append(
                Edit.insert_before(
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

        edits += _redeclare(private, chosen)
        for loop, marked in private.loops:
            mine = sorted(name for name in chosen if name in marked)
            if not mine:
                continue

            chain = Loop(loop).list_chain()
            controls = [
                level.counter for level in chain if level.counter is not None
            ]
            plan.depths.append(len(chain))
            first, last = read_line_span(loop)
            indent = read_indent(lines[first - 1])

            # The dimension that each loop gives the arrays, by the loop's
            # variable: ``1:m`` for ``do j = 1, m``.
            carried = {
                counter.name: f"{collapse_blanks(counter.lower)}:{collapse_blanks(counter.upper)}"
                for counter in controls
            }
            ranks = {name: len(chosen[name]) for name in mine}
            layouts = _choose_layouts(loop, ranks, list(carried))
            try:
                code = Code(lines[first - 1 : last])
                for name in mine:
                    _add_loop_subscripts(
                        code, name, layouts[name], scope.qualified
                    )
            except _Layout:
                # The loops' dimensions go after the arrays' own, where every
                # use can take them.
                layouts = {
                    name: [None] * rank + list(carried)
                    for name, rank in ranks.items()
                }
                code = Code(lines[first - 1 : last])
                for name in mine:
                    _add_loop_subscripts(
                        code, name, layouts[name], scope.qualified
                    )

            # The comment of the loop no longer names the expanded arrays, and
            # it names the variables of the loops that carry them.
            rewritten = code.write_lines()
            kept = sorted(
                (private.named[id(loop)] - set(mine))
                | {counter.name for counter in controls}
            )
            rewritten[0] = PRIVATE_MARKER.sub(
                lambda _match, kept=kept: write_private_marker(kept),
                rewritten[0],
            )

            # The loop stands between the allocations of its arrays and their
            # deallocations:
            #
            #     allocate(line(0:n, 1:m))
            #     do j = 1, m  !$fort private(i, j)
            #       ...
            #     end do
            #     deallocate(line)
            allocations: list[str] = []
            for name in mine:
                bounds = iter(declared_bounds[name])
                allocations += wrap_statement(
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
                PrivateArrayRecord(
                    routine=scope.qualified,
                    array=name,
                    line=first,
                    expanded=True,
                    loops=len(chain),
                )
                for name in mine
            ]
    return _Extended(rewrite.write_result(), plans, records)


def _list_nests(
    execution: Base, plan: _Plan, lines: Sequence[str]
) -> list[Base]:
    """
    List the loops that the arrays of a plan were expanded over, in the order of
    the source.
    """
    return [
        loop
        for loop, _marked_names in _list_marked_loops(execution.content, lines)
        if any(
            kind_of(item) == "Name" and str(item).lower() in plan.arrays
            for item in walk(loop)
        )
    ]


def _lower_array_assignments(
    text: str, plans: dict[str, _Plan], modules: Modules
) -> str:
    """
    Write the array assignments that name an expanded array as their loops.

    ``line(:, j) = u(0:n, j)`` becomes a loop over ``fort_prv1_1`` (see
    ``write_nest``).
    An assignment that cannot become its loops stays as it is.
    """
    rewrite = Rewrite(text, Selected.make(plans))
    lines, edits = rewrite.lines, rewrite.edits
    numbers = Numbered(Prefix.PRIVATE_NEST)
    for scope, execution in rewrite.list_routines():
        plan = plans[scope.qualified]
        names = Names(scope, modules)
        added: list[str] = []
        for loop in _list_nests(execution, plan, lines):
            # The assignments that are the action of a one-line IF, by their
            # ids: those are taken with their IF.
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

                first, last = read_line_span(node)
                if getattr(
                    node.item, "label", None
                ) is not None or shares_lines(lines[first - 1 : last]):
                    continue

                indent = read_indent(lines[first - 1])
                try:
                    made = write_nest(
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

                # A one-line IF keeps its condition around the nest.
                numbers.take()
                nest, variables = made.lines, made.variables
                if condition is not None:
                    nest = [
                        *wrap_statement(f"if ({condition}) then", indent),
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
    return rewrite.write_result()


def _keep_logicals_as_integers(text: str, plans: dict[str, _Plan]) -> str:
    """
    Keep the expanded LOGICAL arrays as INTEGER ones and zeros.

    The array is declared ``integer, allocatable``.
    An element that is assigned gets one or zero, as in
    ``on(i, j) = merge(1, 0, u(i, j) > 0)``, and one that is read holds where it
    is not zero, as in ``if ((on(i - 1, j) /= 0)) u(i, j) = 0``.

    Raises ``_Refused`` for an array that is used other than by its elements, or
    of which an element is handed to a routine.
    """
    if not any(
        logical for plan in plans.values() for logical in plan.arrays.values()
    ):
        return text

    rewrite = Rewrite(text, Selected.make(plans))
    lines, edits = rewrite.lines, rewrite.edits
    for scope, execution in rewrite.list_routines():
        logical = {
            name
            for name, is_logical in plans[scope.qualified].arrays.items()
            if is_logical
        }
        if not logical:
            continue

        for declaration in list_type_declarations(scope.node):
            if declaration.split(logical).selected:
                first, last = read_line_span(declaration.statement)
                entities = ", ".join(map(str, declaration.entities))
                edits.append(
                    Edit(
                        first,
                        last,
                        [
                            f"{read_indent(lines[first - 1])}integer, allocatable :: {entities}\n"
                        ],
                    )
                )

        for loop in _list_nests(execution, plans[scope.qualified], lines):
            # The names that stand for an element: the array's name in
            # ``on(i, j)``, by its id.
            elements = {
                id(item.items[0])
                for item in walk(loop)
                if kind_of(item) == "Part_Ref"
                and not any(
                    kind_of(subscript) == "Subscript_Triplet"
                    for subscript in list_subscripts(item)
                )
            }

            # The names in CALL statements, by their ids.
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
                            "an element of the LOGICAL array is handed to a routine",
                        )

            first, last = read_line_span(loop)
            code = Code(lines[first - 1 : last])
            pattern = compile_name_pattern(sorted(logical), r"\s*\(")
            for match, _opening, closing in code.list_references(pattern):
                closing = code.require_closing(closing)

                following = code.skip_blanks(closing + 1)
                if (
                    code.masked[following : following + 1] == "="
                    and code.masked[following + 1 : following + 2] != "="
                ):
                    # An assignment to the element: what it is given becomes one
                    # or zero.
                    value = code.skip_blanks(following + 1)
                    code.change(value, value, "merge(1, 0, ", 0)
                    code.change(
                        end := code.find_statement_end(value), end, ")", 2
                    )
                else:
                    # A read of the element: it holds where it is not zero.
                    code.change(match.start(), match.start(), "(", 1)
                    code.change(closing + 1, closing + 1, " /= 0)", 1)
            edits.append(Edit(first, last, code.write_lines()))
    return rewrite.write_result()


class _Uses:
    """
    What one statement of a loop's body names.

    Making one raises ``Unchanged`` for a statement that holds more than
    loops that count, conditions, and assignments of variables and elements
    without function calls.
    """

    def __init__(self, statement: Base, names: Names):
        # The scalars that the statement assigns.
        self.assigned: set[str] = set()

        # The variables of the loops in the statement.
        self.counted: set[str] = set()

        # The scalars that it names outside the loops that count them, those
        # that it assigns among them.
        self.free: set[str] = set()

        # The arrays that it assigns, whole or by element.
        self.written: set[str] = set()

        # Each reference of an array: its subscripts' texts, or None for a use
        # of the whole array.
        self.references: dict[str, list[list[str] | None]] = {}

        # Whether an EXIT or CYCLE may leave the statement: one that stands in
        # no loop of the statement, or one that names a loop.
        self.leaves = False
        self.names = names
        self._visit(statement, frozenset(), False)

    def _visit(
        self, node: object, bound: frozenset[str], counted: bool
    ) -> None:
        """
        Note what ``node`` and the nodes below it name.

        ``bound`` are the variables of the statement's loops around the node,
        and ``counted`` says whether there is such a loop.
        """
        kind = kind_of(node)
        if node is None or isinstance(node, str):
            return

        if isinstance(node, (list, tuple)):
            for item in node:
                self._visit(item, bound, counted)
            return

        # An object of fparser's tree that is no node names nothing.
        if not isinstance(node, Base):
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
            for item in loop.list_body():
                self._visit(item, bound | {loop.variable}, True)
        elif kind in {"Exit_Stmt", "Cycle_Stmt"}:
            self.leaves |= not counted or node.items[1] is not None
        elif kind == "Assignment_Stmt":
            target = node.items[0]
            if kind_of(target) == "Name":
                name = str(target).lower()
                if self.names.read_rank(name):
                    self.written.add(name)
                    self.references.setdefault(name, []).append(None)
                else:
                    self.assigned.add(name)
                    self.free.add(name)
            elif kind_of(target) == "Part_Ref" and self.names.read_rank(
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
            if self.names.read_rank(name):
                self.references.setdefault(name, []).append(None)
            elif name not in bound:
                self.free.add(name)
        elif kind == "Part_Ref":
            name = str(node.items[0]).lower()
            if not self.names.read_rank(name):
                raise Unchanged("a function is called")

            self.references.setdefault(name, []).append(
                [normalize(item) for item in list_subscripts(node)]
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


def _must_stay_together(
    first: _Uses, second: _Uses, carried: Sequence[str]
) -> bool:
    """
    Check whether two statements must stay in one run of the loops around them.

    They must where one gives a scalar a value that the other names, and where
    both name an array that one of them assigns, unless every reference names
    an element of the same iteration.
    ``carried`` are the variables of the loops.
    """
    list_given_scalars = lambda uses: uses.assigned | uses.counted  # noqa: E731
    if (
        list_given_scalars(first) & second.free
        or list_given_scalars(second) & first.free
    ):
        return True

    for name in (
        (first.written | second.written)
        & first.references.keys()
        & second.references.keys()
    ):
        references = first.references[name] + second.references[name]
        if any(reference is None for reference in references):
            return True

        # An element belongs to one iteration where a dimension of every
        # reference holds each loop's variable.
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


def _is_invariant(node: object, names: Names, changed: Collection[str]) -> bool:
    """
    Check whether a condition has one value while a nest runs.

    It has where it names constants and scalars that the nest gives no value;
    ``changed`` are the names that it may give one.
    Whether an optional argument is there is such a value too.
    An element of an array or a function may give another in each iteration.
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
        return all(_is_invariant(item, names, changed) for item in node)

    if kind == "Name":
        try:
            return (
                not names.read_rank(str(node))
                and str(node).lower() not in changed
            )
        except Unchanged:
            return False

    if kind == "Intrinsic_Function_Reference" and isinstance(node, Base):
        return str(node.items[0]).lower() == "present"

    if kind in {
        "Part_Ref",
        "Data_Ref",
        "Function_Reference",
        "Structure_Constructor",
        "Array_Constructor",
    }:
        return False

    return _is_invariant(getattr(node, "items", ()), names, changed)


class _Guard(NamedTuple):
    """An IF construct of one branch."""

    condition: Base

    # The numbers of the lines of its IF and its END IF statement, from one.
    opens: int
    closes: int


def _find_guard(statement: Base, lines: Sequence[str]) -> _Guard | None:
    """
    Find the IF construct of one branch that a statement is.

    Returns None for any other statement, and for a construct whose IF and
    END IF do not stand on lines of their own.
    """
    if kind_of(statement) != "If_Construct":
        return None

    parts = [item for item in statement.content if kind_of(item) != "Comment"]
    if (
        kind_of(parts[0]) != "If_Then_Stmt"
        or kind_of(parts[-1]) != "End_If_Stmt"
        or any(kind_of(item) in {"Else_If_Stmt", "Else_Stmt"} for item in parts)
        or not _has_own_line(lines, parts[0])
        or not _has_own_line(lines, parts[-1])
    ):
        return None

    return _Guard(
        parts[0].items[0],
        read_line_span(parts[0])[0],
        read_line_span(parts[-1])[0],
    )


def _split(text: str, plans: dict[str, _Plan], modules: Modules) -> str:
    """
    Give the statements of the innermost carrying loop the loops each for
    itself, where that changes nothing.

    A statement that then stands alone in the loops under a condition that
    stays the same while they run takes the condition outside them.
    The module's docstring shows both.
    """
    rewrite = Rewrite(text, Selected.make(plans))
    lines, edits = rewrite.lines, rewrite.edits
    for scope, execution in rewrite.list_routines():
        plan = plans[scope.qualified]
        names = Names(scope, modules)
        for loop, depth in zip(
            _list_nests(execution, plan, lines), plan.depths, strict=True
        ):
            chain = Loop(loop).list_chain(depth)
            statements = chain[-1].list_body()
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

            # The loops are cut before a statement unless two statements that
            # must stay together stand on the two sides of the cut.
            cut = [True] * len(statements)
            for one in range(len(statements)):
                for other in range(one + 1, len(statements)):
                    if _must_stay_together(uses[one], uses[other], carried):
                        cut[one + 1 : other + 1] = [False] * (other - one)
            starts = [index for index in range(len(statements)) if cut[index]]
            changed = _collect_changed_names((loop,), scope, names)

            # The statements that stand alone under a condition the loops do not
            # change.
            outside = {
                start: found
                for position, start in enumerate(starts)
                if (
                    starts[position + 1]
                    if position + 1 < len(starts)
                    else len(statements)
                )
                == start + 1
                and (found := _find_guard(statements[start], lines)) is not None
                and _is_invariant(found.condition, names, changed)
            }
            if len(starts) < 2 and not outside:
                continue

            openings = [read_line_span(level.statement)[0] for level in chain]
            closings = [read_line_span(level.end)[0] for level in chain]
            first, last = read_line_span(loop)

            # What stands between the loops' opening lines stays with the first
            # run, what stands before their closing lines with the last.
            head = lines[first - 1 : read_line_span(statements[0])[0] - 1]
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
                    read_line_span(statements[start - 1])[1] + 1
                    if position
                    else read_line_span(statements[0])[0]
                )
                end = (
                    read_line_span(statements[stop - 1])[1]
                    if stop < len(statements)
                    else closings[-1] - 1
                )
                opening = head if position == 0 else bare_head
                closing = tail if stop == len(statements) else bare_tail
                if start in outside:
                    # The loops open after the IF line and close before the
                    # END IF line.
                    guard = outside[start]
                    replacement += (
                        lines[begin - 1 : guard.opens]
                        + opening
                        + lines[guard.opens : guard.closes - 1]
                        + closing
                        + lines[guard.closes - 1 : end]
                    )
                else:
                    replacement += opening + lines[begin - 1 : end] + closing
            edits.append(Edit(first, last, replacement))
    return rewrite.write_result()


def expand_private_arrays(
    text: str,
    routines: RoutinePatterns,
    sources: Sequence[str] = (),
    *,
    summaries: ChangeSummaries | None = None,
) -> tuple[str, list[PrivateArrayRecord]]:
    """
    Expand the private arrays of run-time size in one source.

    Only the selected routines are looked at: ``routines`` are
    ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources, where names that
    reach a routine through USE statements are declared.
    Pass ``summaries`` instead when the change summaries of all the sources
    are already available.

    Returns the new text and the records of its arrays: ``routine`` and
    ``array``, and either, for each nest, the nest's ``line`` with
    ``expanded`` and the number of ``loops`` it was expanded over, or the
    ``reason`` the array stays as it is.
    """
    selected = Selected.make(routines)
    if PRIVATE_MARKER.search(text) is None or not selected.may_hold(text):
        return text, []

    if summaries is None:
        summaries = summarize_changes([text, *sources])
    modules = summaries.modules

    # An array that a later step refuses is left out, and the source is
    # rewritten from the start without it.
    refused: dict[str, dict[str, str]] = {}
    while True:
        try:
            extended, plans, records = _extend(
                text, selected, summaries, refused
            )
            if plans:
                extended = _split(
                    _keep_logicals_as_integers(
                        _lower_array_assignments(extended, plans, modules),
                        plans,
                    ),
                    plans,
                    modules,
                )
            break
        except _Refused as refusal:
            refused.setdefault(refusal.routine, {})[refusal.array] = (
                refusal.reason
            )

    kept: list[PrivateArrayRecord] = [
        {"routine": routine, "array": array, "reason": reason}
        for routine, arrays in sorted(refused.items())
        for array, reason in sorted(arrays.items())
    ]
    return extended, [*records, *kept]
