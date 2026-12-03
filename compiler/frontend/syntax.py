"""The compiler's view of fparser trees: one parser, node kinds and parts, declared types.

Every pass reads Fortran text through ``parse_fortran``, which keeps the trees
of the texts it parsed last. The passes of a preparation each walk all the
sources of an application and most leave most sources as they are, so a pass
finds most of its trees already parsed. A tree is shared with other callers
and must not be changed.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Iterator, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

from fparser.common.readfortran import FortranStringReader
from fparser.two.Fortran2003 import Program
from fparser.two.parser import ParserFactory
from fparser.two.utils import Base

from compiler.ir.kinds import CHARACTER_KIND, DEFAULT_KIND, DOUBLE_KIND

if TYPE_CHECKING:
    from compiler.frontend.kinds import KindScope
    from compiler.ir import SourceLocation

# More trees than an application has sources, so that a pass over all of them does not evict the trees the next
# pass reads. A tree takes some tens of times the memory of its text.
_KEPT_TREES = 256
# The types of double precision, by the names they are declared with.
_DOUBLE = {"double precision": "real", "double complex": "complex"}


@cache
def parser() -> type[Program]:
    """The Fortran 2008 parser, created once: creating one registers all its syntax classes."""
    return ParserFactory().create(std="f2008")


# The trees of the texts parsed last, by their text; the one used last comes last.
_TREES: OrderedDict[str, Program] = OrderedDict()


def parse_fortran(text: str) -> Program:
    """The tree of free-form Fortran text, comments kept; shared, so it must not be changed."""
    tree = _TREES.get(text)
    if tree is None:
        tree = _TREES[text] = parse_fortran_once(text)
        if len(_TREES) > _KEPT_TREES:
            _TREES.popitem(last=False)
    else:
        _TREES.move_to_end(text)
    return tree


def take_fortran_tree(text: str) -> Program:
    """The tree of free-form Fortran text, comments kept, for the caller alone: it may change it.

    A tree that the text's last parse left among the shared ones is taken
    from them, which saves parsing the text again.
    """
    tree = _TREES.pop(text, None)
    return tree if tree is not None else parse_fortran_once(text)


def parse_fortran_once(text: str) -> Program:
    """The tree of free-form Fortran text that is read once, comments kept: it takes no place among the kept trees.

    For a piece of a source or a made-up unit around an expression, whose
    tree nothing asks for again.
    """
    return parser()(FortranStringReader(text, ignore_comments=False))


def kind_of(node: object) -> str:
    """The name of a node's syntax class, such as ``Assignment_Stmt``."""
    return type(node).__name__


def children_of(node: Base | Sequence[Any] | None) -> Sequence[Any]:
    """A construct's statements, a statement's items, or the members of a tuple or list; empty for anything else."""
    if isinstance(node, (tuple, list)):
        return node
    return getattr(node, "content", getattr(node, "items", ())) or ()


def part_of(node: Base | Sequence[Any] | None, name: str) -> Base | None:
    """The first child of the given kind, or None."""
    return next(
        (child for child in children_of(node) if kind_of(child) == name), None
    )


def required_part(node: Base, name: str) -> Base:
    """The first child of the given kind, for a part the grammar requires, such as the DO statement of a DO construct.

    A part that may be missing (a ``Specification_Part``, an ``Execution_Part``) is ``part_of``'s.
    """
    part = part_of(node, name)
    if part is None:
        raise ValueError(f"A {kind_of(node)} without its {name}")
    return part


def item_span(node: Base) -> tuple[int, int]:
    """The first and last source line of a statement or comment read from a reader: its ``item.span``.

    A construct has no lines of its own (``procedures.line_span`` finds them
    from its statements), nor does a node made from a string.
    """
    if node.item is None:
        raise ValueError(
            f"A {kind_of(node)} that was not read from a source has no source lines"
        )
    return node.item.span


def ancestors(node: Base) -> Iterator[Base]:
    """What a node stands in, from its parent out to the whole tree."""
    while getattr(node, "parent", None) is not None:
        node = node.parent
        yield node


def statement_of(node: Base) -> Base:
    """The statement a node stands in, or is: what was read from source lines of its own.

    The statement after the condition of an IF statement has none: its
    statement is the IF statement.
    """
    while getattr(node, "item", None) is None:
        if node.parent is None:
            raise ValueError(
                f"A {kind_of(node)} that stands in no statement read from a source"
            )
        node = node.parent
    return node


def inside(node: Base, kinds: Collection[str], top: Base) -> bool:
    """Whether ``node`` stands in a construct of one of ``kinds`` below ``top``."""
    above = node.parent
    while above is not None and above is not top:
        if kind_of(above) in kinds:
            return True
        above = above.parent
    return False


def index_of(nodes: Sequence[Base], node: Base) -> int:
    """Where ``node`` itself stands among ``nodes``: nodes of equal text are equal, and may stand before it."""
    for index, item in enumerate(nodes):
        if item is node:
            return index
    raise ValueError(f"The {kind_of(node)} is not among the nodes")


def declared_type(
    spec: Base, kinds: KindScope, location: SourceLocation
) -> tuple[str, int]:
    """The type and kind that an ``Intrinsic_Type_Spec`` declares, DOUBLE PRECISION as REAL(8).

    The kind selector is evaluated by ``kinds`` (a scope's ``KindScope``); one
    that cannot be evaluated raises ``CompilationError`` at ``location``.
    Without a selector the kind is the default kind. The selector of a
    CHARACTER gives its length, and its kind only where it names one.
    """
    base = str(spec.items[0]).lower()
    if base in _DOUBLE:
        return _DOUBLE[base], DOUBLE_KIND
    kind = kind_selected(spec)
    if kind is None:
        return base, CHARACTER_KIND if base == "character" else DEFAULT_KIND
    return base, kinds.integer(kind, location)


def kind_selected(spec: Base) -> Base | None:
    """The expression that selects the kind of an ``Intrinsic_Type_Spec``; None where it declares the default one.

    The selector of a CHARACTER gives its length, and its kind only where it
    names one: ``character(10)`` and ``character*10`` are of the default kind.
    """
    selector = spec.items[1]
    if selector is None or kind_of(selector) == "Length_Selector":
        return None
    return selector.items[1]
