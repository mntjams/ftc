"""The compiler's view of fparser trees: one parser, node kinds and parts, declared types.

Every pass reads Fortran text through ``parse_fortran``, which keeps the trees
of the texts it parsed last. The passes of a preparation each walk all the
sources of an application and most leave most sources as they are, so a pass
finds most of its trees already parsed. A tree is shared with other callers
and must not be changed.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any

from fparser.common.readfortran import FortranStringReader
from fparser.two.Fortran2003 import Program
from fparser.two.parser import ParserFactory
from fparser.two.utils import Base

if TYPE_CHECKING:
    from compiler.frontend.lowering import _KindScope
    from compiler.ir import SourceLocation

# More trees than an application has sources, so that a pass over all of them does not evict the trees the next
# pass reads. A tree takes some tens of times the memory of its text.
_KEPT_TREES = 256


@cache
def parser() -> type[Program]:
    """The Fortran 2008 parser, created once: creating one registers all its syntax classes."""
    return ParserFactory().create(std="f2008")


@lru_cache(maxsize=_KEPT_TREES)
def parse_fortran(text: str) -> Program:
    """The tree of free-form Fortran text, comments kept; shared, so it must not be changed."""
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


def declared_type(
    spec: Base, kinds: _KindScope, location: SourceLocation
) -> tuple[str, int]:
    """The type and kind that an ``Intrinsic_Type_Spec`` declares, DOUBLE PRECISION as REAL(8).

    The kind selector is evaluated by ``kinds`` (a scope's ``_KindScope``); one
    that cannot be evaluated raises ``CompilationError`` at ``location``.
    Without a selector the kind is 4.
    """
    base, selector = spec.items
    base = str(base).lower()
    if base == "double precision":
        return "real", 8
    if selector is None:
        return base, 4
    return base, kinds.integer(selector.items[1], location)
