"""The procedures of a source, and what the passes read of their trees and write into their text.

Each function takes a parsed tree (see ``compiler.frontend.syntax``) or the
lines of the text it was parsed from; none changes a tree.
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property, lru_cache
from typing import Any, NamedTuple, TypedDict, TypeVar

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    children_of,
    kind_of,
    parse_fortran,
    part_of,
    required_part,
)
from compiler.resident.editing import (
    INTEGER_LITERAL,
    Edit,
    apply_edits,
    closing_parenthesis,
    margin_of,
    wrapped,
)

_Known = TypeVar("_Known")


class Place(TypedDict):
    """What the record of a pass is about: a statement or a construct of a procedure, by its first line."""

    procedure: str
    line: int


class Kept(Place):
    """What a pass leaves as it is, and why."""

    reason: str


# The most elements of an array that a pass writes element by element: a small matrix, or a few sums at once.
SMALL_ARRAY_ELEMENTS = 16


def constant_bounds(text: str | None) -> tuple[tuple[int, int], ...] | None:
    """The bounds of an array declared with integer literals, per axis; None for any other declaration."""
    bounds: list[tuple[int, int]] = []
    for axis in (text or ":").split(","):
        lower, colon, upper = axis.partition(":")
        lower, upper = (lower, upper) if colon else ("1", lower)
        if not INTEGER_LITERAL.match(
            lower.strip()
        ) or not INTEGER_LITERAL.match(upper.strip()):
            return None
        bounds.append((int(lower), int(upper)))
    return tuple(bounds)


class Declaration(NamedTuple):
    """What a type declaration says of one entity.

    ``attributes`` is the text of its attributes in lower case, without
    DIMENSION; ``bounds`` the text of its array bounds without spaces, None
    for a scalar.
    """

    dtype: str
    attributes: str
    bounds: str | None
    initialized: bool


def normalized(node: Base | str) -> str:
    """A node's text without spaces, in lower case: equal for equal Fortran."""
    return re.sub(r"\s+", "", str(node)).lower()


def spaced(node: Base | str) -> str:
    """A node's text with one space wherever it has blanks or a line ends."""
    return " ".join(str(node).split())


def optional_line_span(node: Base) -> tuple[int, int] | None:
    """First and last source line of a statement, construct or part; None for a part of nothing but comments."""
    item = getattr(node, "item", None)
    if item is not None:
        return item.span
    spans = [
        span
        for span in (
            optional_line_span(child)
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


def line_span(node: Base) -> tuple[int, int]:
    """First and last source line of a statement or construct."""
    span = optional_line_span(node)
    if span is None:
        raise ValueError(
            f"A {kind_of(node)} of nothing but comments has no source lines"
        )
    return span


def names_in(node: Any) -> list[str]:
    """Lower-case names in ``node``, in source order, without the fields selected from them."""
    if node is None or isinstance(node, str):
        return []
    if isinstance(node, tuple | list):
        # The control of a DO loop holds its variable and its limits in a tuple and a list.
        return [name for item in node for name in names_in(item)]
    if kind_of(node) == "Name":
        return [str(node).lower()]
    if kind_of(node) == "Data_Ref":
        # object(i)%field: the object and its subscripts are names of the scope; the field is not.
        return names_in(node.items[0]) + [
            name
            for part in node.items[1:]
            if kind_of(part) != "Name"
            for name in names_in(getattr(part, "items", (None, None))[1])
        ]
    children = getattr(node, "items", None)
    if children is None:
        children = getattr(node, "content", ())
    return [name for child in children for name in names_in(child)]


@dataclass
class Procedure:
    """A procedure with the scopes its names can come from, innermost first."""

    qualified: str
    node: Base
    hosts: tuple[Base, ...] = ()


def heading_of(node: Base) -> Base:
    """The statement that opens a procedure or a main program."""
    heading = (
        part_of(node, "Subroutine_Stmt")
        or part_of(node, "Function_Stmt")
        or part_of(node, "Program_Stmt")
    )
    if heading is None:
        raise ValueError(
            f"A {kind_of(node)} has no SUBROUTINE, FUNCTION or PROGRAM statement"
        )
    return heading


def dummy_names(node: Base) -> tuple[str, ...]:
    """Lower-case dummy argument names of a subroutine or function node."""
    heading = heading_of(node)
    if (
        kind_of(heading) not in {"Subroutine_Stmt", "Function_Stmt"}
        or heading.items[2] is None
    ):
        return ()
    return tuple(
        str(item).lower() for item in getattr(heading.items[2], "items", ())
    )


def escaping_names(node: Base) -> set[str]:
    """Lower-case names through which a procedure's values leave it: its dummies and, for a function, its result."""
    names = set(dummy_names(node))
    heading = heading_of(node)
    if kind_of(heading) == "Function_Stmt":
        result = str(heading.items[1]).lower()
        for item in getattr(heading.items[3], "items", None) or ():
            if item is not None and kind_of(item) == "Name":
                result = str(item).lower()
        names.add(result)
    return names


def unit_names(text: str) -> set[str]:
    """The first parts of the names procedures of ``text`` can be selected by.

    A module's procedures are ``module::name``, an external procedure is
    ``$external::name`` and a named main program ``$program::name``; internal
    procedures add ``::name`` to their host's.
    """
    return {
        "$external",
        "$program",
        *(
            match.group(1).lower()
            for match in re.finditer(r"(?im)^\s*module\s+([a-z_]\w*)\b", text)
        ),
    }


_GLOB = "*?["
_DECLARED = re.compile(
    r"(?i)\b(?:subroutine|function|program)[ \t]+([a-z_]\w*)"
)


@lru_cache(maxsize=1024)
def _declared(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """The units of a text (see ``unit_names``) and the names of the procedures and programs it declares."""
    return frozenset(unit_names(text)), frozenset(
        name.lower() for name in _DECLARED.findall(text)
    )


@dataclass(frozen=True)
class Selected:
    """The procedures that patterns over qualified names stand for.

    A pattern is ``module::name`` or a glob over such names (see
    ``unit_names`` for what stands in place of the module), in lower case.
    ``qualified in selected`` says whether a procedure is one of them.
    """

    patterns: tuple[str, ...]

    @classmethod
    def of(cls, patterns: Selected | Iterable[str]) -> Selected:
        """The selection of ``patterns``, which may be one already."""
        return (
            patterns
            if isinstance(patterns, Selected)
            else cls(tuple(pattern.lower() for pattern in patterns))
        )

    def __contains__(self, qualified: object) -> bool:
        return isinstance(qualified, str) and any(
            fnmatchcase(qualified, pattern) for pattern in self.patterns
        )

    def __bool__(self) -> bool:
        return bool(self.patterns)

    @cached_property
    def _parts(self) -> tuple[tuple[str, str | None], ...]:
        """Of each pattern, its first part and the plain name that follows it, if one does."""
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
        """Whether ``text`` may hold a selected procedure: a cheap answer that spares parsing it.

        A pattern's first part matches a unit of the text and, where a plain
        name follows it, the text declares a procedure or program of that
        name. That keeps a pattern for a procedure of whichever module,
        ``*::name``, from holding in every text.
        """
        units, declared = _declared(text)
        return any(
            (name is None or name in declared)
            and any(fnmatchcase(item, unit) for item in units)
            for unit, name in self._parts
        )

    def within(self, tree: Base) -> Iterator[Procedure]:
        """The selected procedures of a parsed source."""
        return (
            scope for scope in procedures_of(tree) if scope.qualified in self
        )

    def with_(self, patterns: Iterable[str]) -> Selected:
        """This selection and the procedures of more patterns."""
        return Selected(
            (*self.patterns, *(pattern.lower() for pattern in patterns))
        )


def procedures_of(tree: Base) -> Iterator[Procedure]:
    def subprograms(
        nodes: Iterable[Base], prefix: str, hosts: tuple[Base, ...]
    ) -> Iterator[Procedure]:
        for node in nodes:
            statement = (
                heading_of(node)
                if kind_of(node)
                in {"Subroutine_Subprogram", "Function_Subprogram"}
                else None
            )
            if statement is None:
                continue
            scope = Procedure(
                prefix + "::" + str(statement.items[1]).lower(), node, hosts
            )
            yield scope
            yield from internal(scope)

    def internal(scope: Procedure) -> Iterator[Procedure]:
        container = part_of(scope.node, "Internal_Subprogram_Part")
        yield from subprograms(
            container.content if container is not None else (),
            scope.qualified,
            (scope.node, *scope.hosts),
        )

    for module in (node for node in tree.content if kind_of(node) == "Module"):
        name = str(required_part(module, "Module_Stmt").items[1]).lower()
        container = part_of(module, "Module_Subprogram_Part")
        yield from subprograms(
            container.content if container is not None else (), name, (module,)
        )
    # Program units of their own: external procedures and the main program.
    yield from subprograms(tree.content, "$external", ())
    for program in (
        node for node in tree.content if kind_of(node) == "Main_Program"
    ):
        if (statement := part_of(program, "Program_Stmt")) is not None:
            scope = Procedure(
                "$program::" + str(statement.items[1]).lower(), program, ()
            )
            yield scope
            yield from internal(scope)


# The statements of a nest that holds nothing but loops, conditions and assignments.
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
    """How a loop counts, as the source writes it: its variable in lower case, its bounds and its step, 1 if none."""

    variable: str
    lower: str
    upper: str
    step: str


@dataclass(frozen=True, eq=False)
class Loop:
    """A DO construct: its statements and, where it counts, its variable and bounds."""

    node: Base

    @classmethod
    def of(cls, node: object) -> Loop | None:
        """The loop that ``node`` is; None for anything but a DO construct."""
        return (
            cls(node)
            if isinstance(node, Base) and kind_of(node) == LOOP
            else None
        )

    @cached_property
    def statement(self) -> Base:
        """The DO statement."""
        return required_part(self.node, "Nonlabel_Do_Stmt")

    @cached_property
    def end(self) -> Base:
        """The END DO statement."""
        return required_part(self.node, "End_Do_Stmt")

    @cached_property
    def counter(self) -> tuple[Base, list[Base]] | None:
        """The variable the loop counts with and its bounds; None for a loop without control and for a DO WHILE."""
        control = self.statement.items[1]
        return control.items[1] if control is not None else None

    @property
    def variable(self) -> str | None:
        """The lower-case name of the variable the loop counts with, or None."""
        return do_variable(self.statement)

    @property
    def limits(self) -> list[Base]:
        """The lower and upper bound and, where the source gives one, the step; empty if the loop does not count."""
        return list(self.counter[1]) if self.counter is not None else []

    def counting(self) -> Counting | None:
        """How the loop counts, as text; None if it does not."""
        if self.counter is None:
            return None
        limits = self.limits
        return Counting(
            str(self.counter[0]).lower(),
            *(str(limit) for limit in limits),
            *(["1"] if len(limits) == 2 else []),
        )

    def body(self, comments: bool = False) -> list[Base]:
        """What stands between the DO and the END DO statement, with ``comments`` the comment lines too."""
        return [
            item
            for item in self.node.content
            if kind_of(item) not in _LOOP_ENDS
            and (comments or kind_of(item) != "Comment")
        ]

    def inner(self) -> Loop | None:
        """The loop that is all the body holds, or None."""
        body = self.body()
        return Loop.of(body[0]) if len(body) == 1 else None

    def runs_around_nests(self) -> bool:
        """Whether the body holds a loop beside other statements: such a loop runs around nests, or is one itself."""
        body = self.body()
        return len(body) > 1 and any(kind_of(item) == LOOP for item in body)

    def chain(self, depth: int | None = None) -> list[Loop]:
        """The loops that stand directly inside one another from this one down, ``depth`` of them where given."""
        chain = [self]
        while (depth is None or len(chain) < depth) and (
            inner := chain[-1].inner()
        ) is not None:
            chain.append(inner)
        return chain


def do_variable(statement: Base) -> str | None:
    """The lower-case name of the variable a DO statement counts with; None for one without control and a DO WHILE."""
    control = statement.items[1]
    return (
        str(control.items[1][0]).lower()
        if control is not None and control.items[1] is not None
        else None
    )


def _extract_dimension(attrs: str) -> tuple[str | None, str]:
    """Return ``(bounds_text_or_None, attrs_without_dimension)`` using balanced parentheses."""
    match = re.search(r"dimension\s*\(", attrs)
    closing = (
        closing_parenthesis(attrs, match.end() - 1)
        if match is not None
        else None
    )
    if match is None or closing is None:
        return None, attrs
    return attrs[match.end() : closing], attrs[: match.start()] + attrs[
        closing + 1 :
    ]


def integer_variables(texts: Iterable[str]) -> dict[str, str]:
    """Integer scalar variables of the modules in ``texts``: lower-case name -> type text without spaces.

    A name that modules declare with different types is left out: without
    scoping, which one a use means is not known.
    """
    types: dict[str, str] = {}
    conflicting: set[str] = set()
    for text in texts:
        if not re.search(r"(?im)^\s*module\s+(?!procedure\b)\w", text):
            continue
        for module in (
            node
            for node in parse_fortran(text).content
            if kind_of(node) == "Module"
        ):
            for name, declared in declarations_of(module).items():
                dtype = normalized(declared.dtype)
                if (
                    declared.bounds is None
                    and "parameter" not in declared.attributes
                    and types.setdefault(name, dtype) != dtype
                ):
                    conflicting.add(name)
    return {
        name: dtype
        for name, dtype in types.items()
        if dtype.startswith("integer") and name not in conflicting
    }


def entity_name(entity: Base) -> str:
    """The lower-case name that an entity of a type declaration declares."""
    return str(entity.items[0]).lower()


class TypeDeclaration(NamedTuple):
    """A type declaration statement: its type, its attributes and its entities, as the source writes them."""

    statement: Base
    dtype: str
    attributes: list[str]
    entities: list[Base]

    @classmethod
    def of(cls, statement: Base) -> TypeDeclaration:
        dtype, attributes, entities = statement.items
        return cls(
            statement,
            str(dtype),
            [str(item) for item in children_of(attributes)],
            list(entities.items),
        )

    def split(self, names: Container[str]) -> tuple[list[Base], list[Base]]:
        """The entities whose names are not among ``names``, and those whose names are, each in source order."""
        return (
            [
                entity
                for entity in self.entities
                if entity_name(entity) not in names
            ],
            [
                entity
                for entity in self.entities
                if entity_name(entity) in names
            ],
        )

    def text(
        self,
        entities: Iterable[object],
        attributes: Iterable[str] | None = None,
    ) -> str:
        """The statement that declares ``entities`` alone, with ``attributes`` in place of its own where given."""
        listed = [
            self.dtype,
            *(self.attributes if attributes is None else attributes),
        ]
        return f"{', '.join(listed)} :: {', '.join(map(str, entities))}"

    def written(
        self,
        indent: str,
        entities: Iterable[object],
        attributes: Iterable[str] | None = None,
    ) -> str:
        """``text`` as a line of its own, indented by ``indent``."""
        return indent + self.text(entities, attributes) + "\n"


def type_declarations(node: Base) -> Iterator[TypeDeclaration]:
    """The type declaration statements among the specifications of a procedure or a module."""
    return (
        TypeDeclaration.of(statement)
        for statement in children_of(part_of(node, "Specification_Part"))
        if kind_of(statement) == "Type_Declaration_Stmt"
    )


def _component_definitions(definition: Base) -> Iterator[TypeDeclaration]:
    """The definitions of data components in a derived type, which are written as type declaration statements are."""
    # A comment or an empty line ends one part of the components and begins another.
    return (
        TypeDeclaration.of(statement)
        for part in children_of(definition)
        if kind_of(part) == "Component_Part"
        for statement in children_of(part)
        if kind_of(statement) == "Data_Component_Def_Stmt"
    )


def declarations_of(node: Base) -> dict[str, Declaration]:
    """What the type declarations of a procedure or a module, or the component definitions of a derived type, say of
    each entity, by its lower-case name."""
    found: dict[str, Declaration] = {}
    for declaration in (
        *type_declarations(node),
        *_component_definitions(node),
    ):
        shared, stripped = _extract_dimension(
            ", ".join(declaration.attributes).lower()
        )
        for entity in declaration.entities:
            bounds = entity.items[1] if entity.items[1] is not None else shared
            found[entity_name(entity)] = Declaration(
                declaration.dtype,
                stripped,
                None if bounds is None else normalized(bounds),
                entity.items[3] is not None,
            )
    return found


def visible_declarations(scope: Procedure) -> dict[str, Declaration]:
    """What type declarations say of the names of a procedure: its own, then its hosts', the innermost first."""
    declared: dict[str, Declaration] = {}
    for host in (*reversed(scope.hosts), scope.node):
        declared.update(declarations_of(host))
    return declared


def declarations_end(node: Base) -> int:
    """The last line of a procedure's heading and specifications: what is declared anew goes after it."""
    ends = [
        span[1]
        for item in children_of(part_of(node, "Specification_Part"))
        if kind_of(item) != "Comment"
        and (span := optional_line_span(item)) is not None
    ]
    return max([line_span(heading_of(node))[1], *ends])


def heading_margin(node: Base, lines: Sequence[str]) -> str:
    """What the declarations of a procedure are indented by, from the last line of its heading."""
    return margin_of(lines[line_span(heading_of(node))[1] - 1])


def declare(
    node: Base,
    lines: Sequence[str],
    declarations: Iterable[str],
    margin: str | None = None,
    wrap: bool = False,
) -> Edit:
    """The edit that puts ``declarations``, each on a line, after the specifications of a procedure; with ``wrap``,
    one that is long goes on in the lines after it."""
    margin = heading_margin(node, lines) if margin is None else margin
    written = (
        [line for item in declarations for line in wrapped(item, margin)]
        if wrap
        else [margin + item + "\n" for item in declarations]
    )
    return Edit.after(declarations_end(node), written)


@dataclass
class Rewrite:
    """A pass over one source: the procedures it rewrites, and the edits it makes against the lines it parsed."""

    text: str
    selected: Selected
    lines: list[str] = field(init=False)
    edits: list[Edit] = field(default_factory=lambda: [])

    def __post_init__(self) -> None:
        self.lines = self.text.splitlines(keepends=True)

    @classmethod
    def of(
        cls,
        text: str,
        procedures: Selected | Iterable[str],
        marker: re.Pattern[str] | None = None,
    ) -> Rewrite | None:
        """The pass over ``text``; None where it can hold no selected procedure, or no ``marker`` where one is given."""
        selected = Selected.of(procedures)
        if (
            marker is not None and marker.search(text) is None
        ) or not selected.may_hold(text):
            return None
        return cls(text, selected)

    @cached_property
    def tree(self) -> Base:
        return parse_fortran(self.text)

    def procedures(self) -> Iterator[tuple[Procedure, Base]]:
        """The selected procedures that have statements, each with its execution part."""
        for scope in self.selected.within(self.tree):
            if (execution := part_of(scope.node, "Execution_Part")) is not None:
                yield scope, execution

    def declare(
        self,
        node: Base,
        declarations: Sequence[str],
        margin: str | None = None,
        wrap: bool = False,
    ) -> None:
        """Declare ``declarations``, if there are any, after the specifications of a procedure (see ``declare``)."""
        if declarations:
            self.edits.append(
                declare(node, self.lines, declarations, margin, wrap)
            )

    def result(self, ties_by_text: bool = False) -> str:
        """The text with the edits applied (see ``apply_edits`` for ``ties_by_text``)."""
        return "".join(
            apply_edits(self.lines, self.edits, ties_by_text=ties_by_text)
        )


def called(
    scope: Procedure, name: str, procedures: Mapping[str, _Known]
) -> _Known | None:
    """What ``procedures`` holds, by qualified name, for the procedure a call of ``name`` in ``scope`` means.

    A name is that of the innermost procedure that declares it: an internal
    procedure of the caller, one of a host of the caller, or a procedure of
    the module.
    """
    qualified = scope.qualified
    while qualified:
        found = procedures.get(qualified + "::" + name)
        if found is not None:
            return found
        qualified = qualified.rpartition("::")[0]
    return None
