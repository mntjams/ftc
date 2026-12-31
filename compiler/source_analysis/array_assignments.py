"""The array assignments of a **Routine** that stand in no **Nest**."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_parent_of_kind,
    find_statement_of,
    get_assignment_target,
    get_condition,
    get_conditional_statement,
    get_reference_name,
    kind_of,
    list_children,
)
from compiler.source_analysis.names import Names, list_subscripts
from compiler.source_analysis.routines import Loop


class Assignment(NamedTuple):
    """An assignment that stands in no nest, see ``list_assignments``."""

    # The statement as it stands in the source: the assignment, or the one-line
    # WHERE, FORALL or IF that holds it.
    node: Base

    # The condition of the one-line IF, or None.
    condition: Base | None

    # The assignment or the WHERE statement itself.
    statement: Base


def list_outside_nests(nodes: Iterable[Base]) -> Iterator[Base]:
    """
    List the statements and constructs that stand in no nest.

    Those are the ones outside every loop, in IF branches too, and those in the
    body of a loop that holds a nest beside other statements. Other constructs,
    such as WHERE, are listed whole.
    """
    for node in nodes:
        if kind_of(node) == "If_Construct":
            yield from list_outside_nests(node.content)
        elif (loop := Loop.match(node)) is None:
            yield node
        elif loop.runs_around_nests():
            yield from list_outside_nests(node.content)


def list_assignments(nodes: Iterable[Base]) -> Iterator[Assignment]:
    """
    List the assignments that stand in no nest (see ``list_outside_nests``).

    A loop that holds a nest beside other statements runs around nests, and an
    array assignment in its body is one more of them.
    Those in WHERE constructs, FORALL constructs and FORALL statements are
    listed too.
    """
    for node in list_outside_nests(nodes):
        condition, statement = (
            (get_condition(node), get_conditional_statement(node))
            if kind_of(node) == "If_Stmt"
            else (None, node)
        )
        kind = kind_of(statement)
        if kind in {"Assignment_Stmt", "Where_Stmt"}:
            yield Assignment(node, condition, statement)
        elif kind in {"Where_Construct", "Forall_Construct", "Forall_Stmt"}:
            for assignment in walk(statement, Fortran2003.Assignment_Stmt):
                masked = find_parent_of_kind(assignment, "Where_Stmt")
                inner = assignment if masked is None else masked
                yield Assignment(find_statement_of(inner), condition, inner)


def get_target(statement: Base) -> Base:
    """Get what an assignment or the one in a WHERE statement assigns."""
    if kind_of(statement) == "Where_Stmt":
        statement = get_conditional_statement(statement)
    return get_assignment_target(statement)


def find_assigned_array(target: Base, names: Names) -> str | None:
    """
    Find the lower-case name of the array that ``target`` assigns.

    It is ``a`` for the whole array ``a`` and for a section such as
    ``A(1:n, j)``.
    Returns None for

    * a scalar, an element or a component;
    * a vector subscript without a section, as in ``a(list)``;
    * an array that the sources do not declare with all its attributes (see
      ``Names.is_array``);
    * working storage of the routine (see ``Names.is_private``).
    """
    kind = kind_of(target)
    if kind == "Part_Ref":
        if not any(
            kind_of(item) == "Subscript_Triplet"
            for item in list_subscripts(target)
        ):
            return None
    elif kind != "Name":
        return None

    name = str(target).lower() if kind == "Name" else get_reference_name(target)
    return name if names.is_array(name) and not names.is_private(name) else None


def list_array_assignments(execution: Base, names: Names) -> Iterator[Base]:
    """
    List the statements that ``array_statements.lower_array_statements`` may
    write as nests: those outside loops that assign an array the sources
    declare.
    """
    for node, _, statement in list_assignments(list_children(execution)):
        if find_assigned_array(get_target(statement), names) is not None:
            yield node
