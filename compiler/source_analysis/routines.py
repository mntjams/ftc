"""
The routines of a source, and what the passes read of their trees and write into
their text.

Each function takes a parsed tree (see ``compiler.frontend.syntax``) or the
lines of the text it was parsed from; none changes a tree.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from functools import cached_property, lru_cache
from typing import Any, NamedTuple, TypedDict

from fparser.two.utils import Base

from compiler.frontend.accepted_forms import find_refusals
from compiler.frontend.resolver import (
    list_constructs_at,
    list_specification_statements,
)
from compiler.frontend.syntax import (
    DoCounter,
    find_dimension,
    find_do_counter,
    find_entity_shape,
    find_header,
    find_part,
    get_array_specs,
    get_literal_kind,
    get_module_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_children,
    list_constant_names,
    list_dummy_argument_names,
    list_equivalence_objects,
    list_written_in,
    parse_fortran,
    read_attribute_entities,
    read_attribute_statements,
    read_base_name,
    read_intent,
    require_part,
    walk_ancestors,
    walk_nodes,
)
from compiler.frontend.syntax import (
    find_entity_bounds as find_entity_bounds,
)
from compiler.frontend.syntax import (
    find_entity_initializer as find_entity_initializer,
)
from compiler.frontend.syntax import (
    read_entity_name as read_entity_name,
)
from compiler.source_analysis.editing import (
    INTEGER_LITERAL,
    Edit,
    apply_edits,
    find_top_level_parts,
    make_margin,
    mask_source,
    wrap_statement,
)
from compiler.source_analysis.syntax_queries import (
    find_do_variable as find_do_variable,
)
from compiler.source_analysis.syntax_queries import write_text_of


class Place(TypedDict):
    """
    What the record of a pass is about: a statement or a construct of a
    routine, by its first line.
    """

    routine: str
    line: int


class Kept(Place):
    """What a pass leaves as it is, and why."""

    reason: str


# The most elements of an array that a pass writes element by element: a small
# matrix, or a few sums at once.
SMALL_ARRAY_ELEMENTS = 16

# ``!GCC$ ivdep`` is about the loop after it, unlike ``!GCC$ attributes``.
_LOOP_DIRECTIVE = re.compile(r"(?i)\s*!(?:gcc|dir|dec)\$(?!\s*attributes\b)")


def read_constant_bounds(
    declaration: Declaration,
) -> tuple[tuple[int, int], ...] | None:
    """
    Read integer literal bounds, such as ((1, 2), (0, 3)) for w(2,0:3).

    Return None for other bounds and for scalars.
    """
    axes = declaration.axes
    if not axes:
        return None

    bounds: list[tuple[int, int]] = []
    for lower, upper in axes:
        if not INTEGER_LITERAL.match(
            lower.strip()
        ) or not INTEGER_LITERAL.match(upper.strip()):
            return None

        bounds.append((int(lower), int(upper)))
    return tuple(bounds)


class DeclaredAxis(NamedTuple):
    """Lower and upper expressions, with empty text for omitted bounds."""

    lower: str
    upper: str


@dataclass(frozen=True)
class DeclaredEntity:
    """
    The syntax by which a declaration statement declares one entity: its
    **Type spec**, the attributes of the statement and the entity.
    """

    dtype: Base
    attributes: tuple[Base, ...]
    entity: Base

    @cached_property
    def flags(self) -> frozenset[str]:
        """
        The names of the attributes, in lower case and without what one has in
        parentheses.
        """
        return frozenset(
            str(item).split("(")[0].strip().lower() for item in self.attributes
        )

    @cached_property
    def shape(self) -> Base | None:
        """
        The array spec that the entity is declared with: its own, else that of a
        DIMENSION attribute.
        """
        return find_entity_shape(self.entity, find_dimension(self.attributes))

    @cached_property
    def axes(self) -> tuple[Base, ...]:
        """The dimensions that the entity is declared with."""
        return tuple(list_children(self.shape))

    @cached_property
    def intent(self) -> str | None:
        """What an INTENT attribute gives: ``in``, ``out`` or ``inout``."""
        return next(
            (
                read_intent(item)
                for item in self.attributes
                if kind_of(item) == "Intent_Attr_Spec"
            ),
            None,
        )


@dataclass(frozen=True)
class Declaration:
    """
    What a type declaration says of one entity.

    ``attributes`` is the text of its attributes in lower case, without
    DIMENSION; ``bounds`` the text of its array bounds without spaces, None
    for a scalar.

    For ``a`` of ``real, allocatable :: a(n, n)``: ``REAL``, ``allocatable``,
    ``n,n`` and False.
    """

    dtype: str
    attributes: str
    bounds: str | None
    initialized: bool

    # None where no statement writes the declaration so.
    syntax: DeclaredEntity | None = field(
        default=None, compare=False, repr=False
    )

    @cached_property
    def axes(self) -> tuple[DeclaredAxis, ...] | None:
        """
        Read one pair per axis, () for a scalar and None for assumed rank.

        In w(n,0:*) the pairs are ("1", "n") and ("0", "*").
        In w(:,0:) they are ("", "") and ("0", "").
        """
        if self.bounds is None:
            return ()
        if self.bounds == "..":
            return None

        axes: list[DeclaredAxis] = []
        for first, last in find_top_level_parts(self.bounds, ","):
            text = self.bounds[first:last]
            parts = find_top_level_parts(text, ":")
            if len(parts) == 1:
                axes.append(DeclaredAxis("1", text))
            else:
                _, colon = parts[0]
                axes.append(DeclaredAxis(text[:colon], text[colon + 1 :]))
        return tuple(axes)

    @property
    def rank(self) -> int | None:
        """Read the rank, 0 for a scalar and None for assumed rank."""
        axes = self.axes
        return None if axes is None else len(axes)


def is_derived_array_of_rank_one(declaration: Declaration) -> bool:
    """
    Tell whether a declaration declares a rank-one array of a derived type that
    is not polymorphic.

    ``type(point) :: points(:)`` does; ``class(point) :: points(:)`` does not,
    nor does ``type(point) :: grid(:, :)``.
    """
    return (
        normalize(declaration.dtype).startswith("type(")
        and declaration.rank == 1
    )


def normalize(node: Base | str) -> str:
    """
    Write a node's text without spaces and in lower case.

    Equal Fortran gives equal text: ``A( i, J )`` becomes ``a(i,j)``.
    """
    return re.sub(r"\s+", "", str(node)).lower()


def collapse_blanks(node: Base | str) -> str:
    """
    Write a node's text on one line, with single spaces outside character
    constants, as ``write_text_of`` does for the export of entries.
    """
    return write_text_of(node)


def find_line_span(node: Base) -> tuple[int, int] | None:
    """
    Find the first and last source line of a statement, construct or part.

    Returns None for a part of nothing but comments.
    """
    item = getattr(node, "item", None)
    if item is not None:
        return item.span

    spans = [
        span
        for span in (
            find_line_span(child)
            for child in node.content
            if kind_of(child) != "Comment"
        )
        if span is not None
    ]

    # A part that holds nothing but comments has no statement to place it by.
    return (
        (min(first for first, _ in spans), max(last for _, last in spans))
        if spans
        else None
    )


def read_line_span(node: Base) -> tuple[int, int]:
    """
    Read the first and last source line of a statement or construct.

    Raises ``ValueError`` for a part of nothing but comments.
    """
    span = find_line_span(node)
    if span is None:
        raise ValueError(
            f"A {kind_of(node)} of nothing but comments has no source lines"
        )
    return span


def list_names_in(node: Any) -> list[str]:
    """
    List the lower-case names in ``node``, in source order.

    The fields selected from them are left out: ``Obj(i) % Field(j)`` gives
    ``obj``, ``i`` and ``j``.
    """
    if node is None or isinstance(node, str):
        return []
    if isinstance(node, tuple | list):
        # The control of a DO loop holds its variable and its limits in a tuple
        # and a list.
        return [name for item in node for name in list_names_in(item)]
    if kind_of(node) == "Name":
        return [str(node).lower()]
    if kind_of(node) == "Data_Ref":
        # object(i)%field: the object and its subscripts are names of the scope;
        # the field is not.
        return list_names_in(node.items[0]) + [
            name
            for part in node.items[1:]
            if kind_of(part) != "Name"
            for name in list_names_in(getattr(part, "items", (None, None))[1])
        ]

    children = getattr(node, "items", None)
    if children is None:
        children = getattr(node, "content", ())
    return [name for child in children for name in list_names_in(child)]


def list_referenced_names(node: Base) -> Iterator[str]:
    """
    Yield the names of ``list_names_in`` and those without a ``Name`` node.

    ``size`` of the intrinsic function reference ``size(v)``, ``f`` of the
    reference without arguments ``f()``, and ``rk`` of the literal ``1.0_rk``.
    """
    yield from list_names_in(node)
    for item in walk_nodes(node):
        if kind_of(item) in {"Intrinsic_Name", "Type_Name"}:
            yield str(item).lower()

        kind = get_literal_kind(item)
        if kind is not None and not kind.isdigit():
            yield kind.lower()


def is_module(node: Base) -> bool:
    """Tell whether a node is a module, whose routines are not internal."""
    return kind_of(node) == "Module"


def map_modules(trees: Iterable[Base]) -> dict[str, Base]:
    """Map the modules of parsed sources by their names."""
    return {
        get_module_name(node): node
        for tree in trees
        for node in tree.content
        if is_module(node)
    }


def read_chain_scope_name(
    chain: Sequence[Base], qualified: str, place: int
) -> str:
    """
    Read the name of the scope ``chain[place]`` of the routine ``qualified``
    whose scopes ``chain`` are.

    It is the name of a module, else the qualified name of the routine or of a
    host: ``config::step`` at place 1 of ``config::step::inner``.
    """
    if is_module(chain[place]):
        return get_module_name(chain[place])

    # Each host routine drops one part of the qualified name.
    return qualified.rsplit("::", place)[0]


@dataclass
class Routine:
    """A routine with the scopes its names can come from, innermost first."""

    # Its name after its module's and its hosts', in lower case, such as
    # ``flow::scale::inner`` (see ``collect_unit_names``).
    qualified: str
    node: Base
    hosts: tuple[Base, ...] = ()

    @property
    def chain(self) -> tuple[Base, ...]:
        """The routine's node, then those of its hosts: its scopes."""
        return (self.node, *self.hosts)

    def list_scopes_at(self, node: Base) -> tuple[Base, ...]:
        """
        List the scopes whose names a node of the routine sees, innermost
        first: the constructs around it, the routine and its hosts.
        """
        return (*list_constructs_at(node), *self.chain)

    def is_internal(self) -> bool:
        """
        Tell whether the routine is written inside another routine or a main
        program, after its CONTAINS.
        """
        return bool(self.hosts) and not is_module(self.hosts[0])

    def read_internal(self, node: Base) -> Routine:
        """
        Read the internal routine ``node`` of this routine.

        It is ``flow::outer::scale`` for ``scale`` written in ``flow::outer``.
        """
        return Routine(
            f"{self.qualified}::{read_routine_name(node)}", node, self.chain
        )


def read_header(node: Base) -> Base:
    """
    Read the statement that opens a routine or a main program.

    Raises ``ValueError`` for a node that has none.
    """
    header = find_header(node) or find_part(node, "Program_Stmt")
    if header is None:
        raise ValueError(
            f"A {kind_of(node)} has no SUBROUTINE, FUNCTION or PROGRAM statement"
        )
    return header


def read_routine_name(node: Base) -> str:
    """
    Read the lower-case name of a routine: ``step`` for ``subroutine step(a)``.
    """
    return get_routine_name(read_header(node))


def list_dummy_names(node: Base) -> tuple[str, ...]:
    """
    List the lower-case names of the dummy arguments of a routine.

    For ``subroutine Scale(Arr, val, n)`` they are ``arr``, ``val`` and ``n``.
    A main program has none.
    """
    header = read_header(node)
    if kind_of(header) not in {"Subroutine_Stmt", "Function_Stmt"}:
        return ()
    return tuple(list_dummy_argument_names(header))


def collect_escaping_names(node: Base) -> set[str]:
    """
    Collect the lower-case names through which a routine's values leave it.

    They are its dummy arguments and, for a function, its result.
    """
    names = set(list_dummy_names(node))
    header = read_header(node)
    if kind_of(header) == "Function_Stmt":
        names.add(get_result_name(header))
    return names


def collect_unit_names(text: str) -> set[str]:
    """
    Collect the first parts of the names that select routines of ``text``.

    A module's routines are ``module::name``, an external routine is
    ``$external::name`` and a named main program ``$program::name``; internal
    routines add ``::name`` to their host's.
    """
    return {
        "$external",
        "$program",
        *(
            match.group(1).lower()
            for match in re.finditer(r"(?im)^\s*module\s+([a-z_]\w*)\b", text)
        ),
    }


# The characters that make a pattern a glob.
_GLOB = "*?["

# The name after SUBROUTINE, FUNCTION or PROGRAM, wherever a text writes one,
# also on a line that continues the keyword's, past comment and blank lines.
_DECLARED = re.compile(
    r"(?i)\b(?:subroutine|function|program)"
    r"(?:[ \t]|&[ \t]*(?:![^\n]*)?\n(?:[ \t]*(?:![^\n]*)?\n)*[ \t]*&?)+"
    r"([a-z_]\w*)"
)


# The break inside a continued word, such as ``func&`` then ``&tion``.
_SPLIT_WORD = re.compile(r"(?<=\w)&(?:[ \t]*(?:![^\n]*)?\r?\n)++[ \t]*&(?=\w)")


def join_split_words(text: str) -> str:
    """Join continued words in code for name searches."""
    # A comment ending in foo& cannot continue into the next line's name.
    return _SPLIT_WORD.sub("", mask_source(text))


class _Declared(NamedTuple):
    """The units of a text and the names it declares."""

    # The units, as ``collect_unit_names`` gives them.
    units: frozenset[str]

    # The names of its routines and programs, in lower case.
    names: frozenset[str]

    # Whether a word goes on on another line, which hides what it declares.
    split: bool


@lru_cache(maxsize=1024)
def _collect_declared(text: str) -> _Declared:
    """Collect the units of a text and the names it declares."""
    return _Declared(
        frozenset(collect_unit_names(text)),
        frozenset(name.lower() for name in _DECLARED.findall(text)),
        _SPLIT_WORD.search(text) is not None,
    )


def may_declare_routine(text: str, name: str) -> bool:
    """
    Tell whether a text may declare a routine of the lower-case ``name``,
    without parsing it.

    It may wherever SUBROUTINE, FUNCTION or PROGRAM stands before the name,
    whatever the **Header** names before them:
    ``pure real(8) function weighted(p)`` and
    ``real*8 pure function weighted(p)`` may declare ``weighted``.
    A text that goes on with a word on another line may declare any name.
    """
    declared = _collect_declared(text)
    return declared.split or name in declared.names


@dataclass(frozen=True)
class Selected:
    """
    The routines that patterns over qualified names stand for.

    A pattern is ``module::name`` or a glob over such names (see
    ``collect_unit_names`` for what stands in place of the module), in lower
    case.
    ``qualified in selected`` says whether a routine is one of them.
    """

    patterns: tuple[str, ...]

    # Routines that are left out although a pattern may match them, and keep
    # the text they were written with.
    excluded: frozenset[str] = frozenset()

    @classmethod
    def make(cls, patterns: RoutinePatterns) -> Selected:
        """Make the selection of ``patterns``, which may be one already."""
        return (
            patterns
            if isinstance(patterns, Selected)
            else cls(tuple(pattern.lower() for pattern in patterns))
        )

    def __contains__(self, qualified: object) -> bool:
        return (
            isinstance(qualified, str)
            and qualified not in self.excluded
            and any(
                fnmatchcase(qualified, pattern) for pattern in self.patterns
            )
        )

    def __bool__(self) -> bool:
        return bool(self.patterns)

    def keep_names(self) -> Selected:
        """
        Keep the patterns that name a routine: ``flow::step``, and
        ``*::step`` for a ``step`` in whichever module, but not ``flow::*``.
        """
        return Selected(
            tuple(
                pattern
                for pattern in self.patterns
                if not set(_GLOB).intersection(pattern.partition("::")[2])
            )
        )

    @cached_property
    def _parts(self) -> tuple[tuple[str, str | None], ...]:
        """
        Of each pattern, its first part and the plain name that follows it, if
        one does.
        """
        parts: list[tuple[str, str | None]] = []
        for pattern in self.patterns:
            unit, _, rest = pattern.partition("::")
            name = rest.split("::", 1)[0]
            parts.append(
                (
                    unit,
                    name
                    if name and not any(mark in name for mark in _GLOB)
                    else None,
                )
            )
        return tuple(parts)

    def may_hold(self, text: str) -> bool:
        """
        Check whether ``text`` may hold a selected routine, without parsing.

        A pattern's first part matches a unit of the text and, where a plain
        name follows it, the text may declare a routine or program of that
        name (see ``may_declare_routine``).
        That keeps a pattern for a routine of whichever module, ``*::name``,
        from holding in every text.
        """
        declared = _collect_declared(text)
        return any(
            (name is None or may_declare_routine(text, name))
            and any(fnmatchcase(item, unit) for item in declared.units)
            for unit, name in self._parts
        )

    def select_from(self, tree: Base) -> Iterator[Routine]:
        """List the selected routines of a parsed source that are accepted."""
        return (
            scope
            for scope in list_accepted_routines(tree)
            if scope.qualified in self
        )

    def extend_with(self, patterns: Iterable[str]) -> Selected:
        """Make a selection of these routines and those of more patterns."""
        return replace(
            self,
            patterns=(
                *self.patterns,
                *(pattern.lower() for pattern in patterns),
            ),
        )


# Routines as a selection, or as the patterns that make one (see
# ``Selected.make``).
RoutinePatterns = Selected | Iterable[str]


def list_routines(tree: Base) -> Iterator[Routine]:
    """List the routines of a parsed source, each with its hosts."""

    def list_subprograms(
        nodes: Iterable[Base], prefix: str, hosts: tuple[Base, ...]
    ) -> Iterator[Routine]:
        for node in nodes:
            if kind_of(node) in {
                "Subroutine_Subprogram",
                "Function_Subprogram",
            }:
                scope = Routine(
                    f"{prefix}::{read_routine_name(node)}", node, hosts
                )
                yield scope
                yield from list_internal(scope)

    def list_internal(scope: Routine) -> Iterator[Routine]:
        for node in list_written_in(scope.node):
            internal = scope.read_internal(node)
            yield internal
            yield from list_internal(internal)

    for module in (node for node in tree.content if kind_of(node) == "Module"):
        name = get_module_name(module)
        container = find_part(module, "Module_Subprogram_Part")
        yield from list_subprograms(
            container.content if container is not None else (), name, (module,)
        )

    # Program units of their own: external routines and the main program.
    yield from list_subprograms(tree.content, "$external", ())
    for program in (
        node for node in tree.content if kind_of(node) == "Main_Program"
    ):
        if (statement := find_part(program, "Program_Stmt")) is not None:
            scope = Routine(
                "$program::" + str(statement.items[1]).lower(), program, ()
            )
            yield scope
            yield from list_internal(scope)


def locate_routine(node: Base) -> Routine:
    """Make the ``Routine`` of a routine's node (see ``list_routines``)."""
    *_, tree = (node, *walk_ancestors(node))
    return next(found for found in list_routines(tree) if found.node is node)


def list_accepted_routines(tree: Base) -> Iterator[Routine]:
    """
    List the routines of a parsed source that a pass may rewrite or follow.

    It leaves out those with a form that is not accepted (see
    ``accepted_forms.find_refusals``).
    """
    refused = find_refusals(tree).routines
    return (
        scope for scope in list_routines(tree) if id(scope.node) not in refused
    )


def list_interface_bodies(
    scope: Base, *, abstract: bool = True
) -> Iterator[tuple[Base, Base]]:
    """
    List the interface bodies of the interface blocks of a scope, each with
    its **Header**: ``subroutine set()`` of ``interface`` ... ``end
    interface``.

    ``abstract`` tells whether those of abstract interface blocks count.
    """
    for block in list_specification_statements(scope):
        if kind_of(block) != "Interface_Block" or (
            not abstract
            and normalize(require_part(block, "Interface_Stmt")).startswith(
                "abstract"
            )
        ):
            continue

        for body in list_children(block):
            header = find_header(body)
            if header is not None:
                yield body, header


# The statements of a nest that holds nothing but loops, conditions and
# assignments.
# Own statement list: what the passes that rewrite nests can write.
NEST_STATEMENTS = frozenset(
    {
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "If_Stmt",
        "Assignment_Stmt",
    }
)

# The kind of a DO construct, and the statements that open and close one.
LOOP = "Block_Nonlabel_Do_Construct"
_LOOP_ENDS = frozenset({"Nonlabel_Do_Stmt", "End_Do_Stmt"})


class Counting(NamedTuple):
    """
    How a loop counts, as the source writes it: its variable in lower case, its
    bounds and its step, 1 if none.
    """

    variable: str
    lower: str
    upper: str
    step: str


@dataclass(frozen=True, eq=False)
class Loop:
    """
    A DO construct: its statements and, where it counts, its variable and
    bounds.
    """

    node: Base

    @classmethod
    def match(cls, node: object) -> Loop | None:
        """
        Make the loop that ``node`` is.

        Returns None for anything but a DO construct.
        """
        return (
            cls(node)
            if isinstance(node, Base) and kind_of(node) == LOOP
            else None
        )

    @cached_property
    def statement(self) -> Base:
        """The DO statement."""
        return require_part(self.node, "Nonlabel_Do_Stmt")

    @cached_property
    def end(self) -> Base:
        """The END DO statement."""
        return require_part(self.node, "End_Do_Stmt")

    @cached_property
    def counter(self) -> DoCounter | None:
        """
        The variable the loop counts with and its bounds; None for a loop
        without control and for a DO WHILE.
        """
        return find_do_counter(self.statement)

    @property
    def variable(self) -> str | None:
        """The lower-case name of the variable the loop counts with, or None."""
        return self.counter.name if self.counter is not None else None

    @property
    def limits(self) -> list[Base]:
        """
        The lower and upper bound and, where the source gives one, the step;
        empty if the loop does not count.
        """
        return list(self.counter.limits) if self.counter is not None else []

    @property
    def step(self) -> Base | None:
        """The explicit step of a counted loop, or None if omitted."""
        return self.counter.step if self.counter is not None else None

    def read_counting(self) -> Counting | None:
        """
        Read how the loop counts, as text.

        For ``do i = n, 1, -1`` it is ``("i", "n", "1", "- 1")``. Returns None
        for a loop that does not count.
        """
        if self.counter is None:
            return None

        return Counting(
            self.counter.name,
            str(self.counter.lower),
            str(self.counter.upper),
            str(self.counter.step) if self.counter.step is not None else "1",
        )

    def list_body(self, comments: bool = False) -> list[Base]:
        """
        List what stands between the DO and the END DO statement.

        With ``comments``, the comment lines are listed too.
        """
        return [
            item
            for item in self.node.content
            if kind_of(item) not in _LOOP_ENDS
            and (comments or kind_of(item) != "Comment")
        ]

    def find_inner(self) -> Loop | None:
        """Find the loop that is all the body holds; None for any other body."""
        body = self.list_body()
        return Loop.match(body[0]) if len(body) == 1 else None

    def runs_around_nests(self) -> bool:
        """
        Check whether the body holds a loop beside other statements.

        Such a loop runs around nests, or is one itself.
        """
        body = self.list_body()
        return len(body) > 1 and any(kind_of(item) == LOOP for item in body)

    def list_chain(self, depth: int | None = None) -> list[Loop]:
        """
        List the loops that stand directly inside one another, from this one
        down.

        With ``depth``, the list ends after that many loops.
        """
        chain: list[Loop] = [self]
        while (depth is None or len(chain) < depth) and (
            inner := chain[-1].find_inner()
        ) is not None:
            chain.append(inner)
        return chain


class SplitEntities(NamedTuple):
    """Entities outside and inside a set of names, each in source order."""

    others: list[Base]
    selected: list[Base]


class TypeDeclaration(NamedTuple):
    """
    A type declaration statement: its type, its attributes and its entities, as
    the source writes them.
    """

    statement: Base
    dtype: str
    attributes: list[str]
    entities: list[Base]
    dimension: Base | None

    @classmethod
    def read(cls, statement: Base) -> TypeDeclaration:
        dtype, attributes, entities = statement.items
        return cls(
            statement,
            str(dtype),
            [str(item) for item in list_children(attributes)],
            list(entities.items),
            find_dimension(attributes),
        )

    def split(self, names: Container[str]) -> SplitEntities:
        """Split the entities by whether their names are among ``names``."""
        groups = SplitEntities([], [])
        for entity in self.entities:
            if read_entity_name(entity) in names:
                groups.selected.append(entity)
            else:
                groups.others.append(entity)
        return groups

    def write_statement(
        self,
        entities: Iterable[object],
        attributes: Iterable[str] | None = None,
    ) -> str:
        """
        Write the statement that declares ``entities`` alone.

        Where ``attributes`` are given, they stand in place of its own. For
        ``real(8), allocatable :: Arr, w(3)`` and the entity ``w(3)``:

            REAL(KIND = 8), ALLOCATABLE :: w(3)
        """
        listed = [
            self.dtype,
            *(self.attributes if attributes is None else attributes),
        ]
        return f"{', '.join(listed)} :: {', '.join(map(str, entities))}"

    def write_line(
        self,
        indent: str,
        entities: Iterable[object],
        attributes: Iterable[str] | None = None,
    ) -> str:
        """
        Write the statement of ``write_statement`` as a line of its own,
        indented by ``indent``.
        """
        return indent + self.write_statement(entities, attributes) + "\n"


def list_type_declarations(node: Base) -> Iterator[TypeDeclaration]:
    """
    List the type declaration statements that a routine or a module specifies.
    """
    return (
        TypeDeclaration.read(statement)
        for statement in list_specification_statements(node)
        if kind_of(statement) == "Type_Declaration_Stmt"
    )


def read_attributed_names(statement: Base) -> Mapping[str, Base | None]:
    """
    Read the lower-case names that a separate statement gives an attribute or
    a shape.

    Each has the array spec that the statement gives it, or None.
    A type declaration and other statements give no names.
    """
    kind = kind_of(statement)
    if kind == "Parameter_Stmt":
        return dict.fromkeys(list_constant_names(statement))
    if kind == "Equivalence_Stmt":
        return dict.fromkeys(
            map(read_base_name, list_equivalence_objects(statement))
        )
    if kind == "Cray_Pointer_Stmt":
        return get_array_specs(statement)
    return read_attribute_entities(statement)


def read_separate_attributes(
    statements: Iterable[Base], kinds: Container[str] | None = None
) -> dict[str, dict[str, Base | None]]:
    """
    Read the separate statements of the selected kinds by lower-case name.

    Each kind gives its array spec or None. For ``target :: w(n), t``, only
    ``w`` and ``t`` have a Target_Stmt, and only ``w`` has an array spec.
    """
    found: dict[str, dict[str, Base | None]] = {}
    for statement in statements:
        kind = kind_of(statement)
        if kinds is not None and kind not in kinds:
            continue

        for name, spec in read_attributed_names(statement).items():
            found.setdefault(name, {})[kind] = spec
    return found


def _list_component_definitions(definition: Base) -> Iterator[TypeDeclaration]:
    """
    List the definitions of data components in a derived type.

    They are written as type declaration statements are.
    """
    # A comment or an empty line ends one part of the components and begins
    # another.
    return (
        TypeDeclaration.read(statement)
        for part in list_children(definition)
        if kind_of(part) == "Component_Part"
        for statement in list_children(part)
        if kind_of(statement) == "Data_Component_Def_Stmt"
    )


def read_declarations(node: Base) -> dict[str, Declaration]:
    """
    Read what declarations say of each entity, by its lower-case name.

    They are the type declarations of a routine or a module, or the component
    definitions of a derived type.
    """
    separate = read_attribute_statements(
        list(list_specification_statements(node))
    )
    contiguous = separate.get_contiguous_names()
    found: dict[str, Declaration] = {}
    for declaration in (
        *list_type_declarations(node),
        *_list_component_definitions(node),
    ):
        dimension = declaration.dimension
        dimension_text = str(dimension)
        dtype, attribute_nodes, _ = declaration.statement.items
        attribute_nodes = tuple(list_children(attribute_nodes))
        common_attributes = ", ".join(
            attr.lower()
            for attr in declaration.attributes
            if attr != dimension_text
        )

        for entity in declaration.entities:
            name = read_entity_name(entity)
            bounds = find_entity_shape(entity, dimension)
            attributes = common_attributes
            if name in contiguous:
                attributes = (
                    f"{attributes}, contiguous" if attributes else "contiguous"
                )
            found[name] = Declaration(
                declaration.dtype,
                attributes,
                None if bounds is None else normalize(bounds),
                find_entity_initializer(entity) is not None,
                DeclaredEntity(dtype, attribute_nodes, entity),
            )
    return found


def find_declarations_end(node: Base) -> int:
    """
    Find the last line of a routine's header and specifications.

    What is declared anew goes after it.
    """
    ends = [
        span[1]
        for item in list_specification_statements(node)
        if kind_of(item) != "Comment"
        and (span := find_line_span(item)) is not None
    ]
    return max([read_line_span(read_header(node))[1], *ends])


def insert_at_start(
    execution: Base, lines: Sequence[str], statements: list[str]
) -> Edit:
    """
    Make the edit that puts ``statements`` before those of a routine.

    A directive such as ``!GCC$ ivdep`` stays with the loop after it.
    """
    start = line = min(
        span[0]
        for item in list_children(execution)
        if (span := find_line_span(item)) is not None
    )
    while lines[line - 2].lstrip()[:1] in ("", "!"):
        line -= 1
        if _LOOP_DIRECTIVE.match(lines[line - 1]):
            start = line
    return Edit.insert_before(start, statements)


def read_header_margin(node: Base, lines: Sequence[str]) -> str:
    """
    Read what the declarations of a routine are indented by.

    It is taken from the last line of the routine's header (see
    ``make_margin``).
    """
    return make_margin(lines[read_line_span(read_header(node))[1] - 1])


def declare(
    node: Base,
    lines: Sequence[str],
    declarations: Iterable[str],
    margin: str | None = None,
    wrap: bool = False,
) -> Edit:
    """
    Make the edit that puts ``declarations`` after a routine's specifications.

    Each goes on a line of its own, indented by ``margin`` or, without one,
    as the routine's declarations are. With ``wrap``, one that is long goes on
    in the lines after it.
    """
    margin = read_header_margin(node, lines) if margin is None else margin
    written = (
        [line for item in declarations for line in wrap_statement(item, margin)]
        if wrap
        else [margin + item + "\n" for item in declarations]
    )
    return Edit.insert_after(find_declarations_end(node), written)


@dataclass
class Rewrite:
    """
    A pass over one source: the routines it rewrites, and the edits it makes
    against the lines it parsed.
    """

    text: str
    selected: Selected
    lines: list[str] = field(init=False)
    edits: list[Edit] = field(default_factory=lambda: [])

    def __post_init__(self) -> None:
        self.lines = self.text.splitlines(keepends=True)

    @classmethod
    def begin(
        cls,
        text: str,
        routines: RoutinePatterns,
        marker: re.Pattern[str] | None = None,
    ) -> Rewrite | None:
        """
        Begin the pass over ``text``.

        Returns None where the text can hold no selected routine, or has no
        ``marker`` where one is given.
        """
        selected = Selected.make(routines)
        if (
            marker is not None and marker.search(text) is None
        ) or not selected.may_hold(text):
            return None
        return cls(text, selected)

    @cached_property
    def tree(self) -> Base:
        return parse_fortran(self.text)

    def list_routines(self) -> Iterator[tuple[Routine, Base]]:
        """
        List the selected routines that have statements, each with its execution
        part.
        """
        for scope in self.selected.select_from(self.tree):
            if (
                execution := find_part(scope.node, "Execution_Part")
            ) is not None:
                yield scope, execution

    def declare(
        self,
        node: Base,
        declarations: Sequence[str],
        margin: str | None = None,
        wrap: bool = False,
    ) -> None:
        """
        Declare ``declarations``, if there are any, after the specifications of
        a routine (see ``declare``).
        """
        if declarations:
            self.edits.append(
                declare(node, self.lines, declarations, margin, wrap)
            )

    def write_result(self, ties_by_text: bool = False) -> str:
        """
        Write the text with the edits applied (see ``apply_edits`` for
        ``ties_by_text``).
        """
        return "".join(
            apply_edits(self.lines, self.edits, ties_by_text=ties_by_text)
        )


def find_local_candidate[Known](
    scope: Routine, name: str, routines: Mapping[str, Known]
) -> Known | None:
    """
    Find the innermost routine of this name that a pass could handle.

    The table holds routines by qualified name. A match is a candidate for
    a rewrite or a refusal record. Before rewriting, check that the call
    means it with ``calls.find_reason_in_caller``.
    """
    qualified = scope.qualified
    while qualified:
        found = routines.get(qualified + "::" + name)
        if found is not None:
            return found

        qualified = qualified.rpartition("::")[0]
    return None
