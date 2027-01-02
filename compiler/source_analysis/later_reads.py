"""
Where a **Routine** reads the scalars that its **Nests** set.

A rewritten **Nest** computes ``p`` in copies of its own, so the routine's
``p`` keeps an old value:

    do i = 1, size(x)
      p = abs(x(i))
      s = max(s, p)
    end do
    y(1) = p

``LaterReads`` finds that ``y(1) = p`` needs the new one.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from functools import cached_property

from fparser.two.utils import Base, walk

from compiler.frontend.control_flow import ControlFlow, Effects, Reads
from compiler.frontend.resolver import read_scope_names
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    find_do_counter,
    get_assignment_target,
    kind_of,
    list_associations,
    list_children,
    list_data_objects,
    require_part,
    walk_variable_names,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.names import Names, Reach
from compiler.source_analysis.routines import list_names_in
from compiler.source_analysis.statement_effects import CallKind, read_call_kind


class LaterReads:
    """
    What may read the scalars of a **Routine** after a **Nest**.

    ``find_later`` follows the statements by the names that they write. Ask
    ``may_be_hidden`` first: for such a scalar the names do not tell.

    The tree must not change while the answers are in use.
    """

    def __init__(self, names: Names) -> None:
        self._names = names
        self._scopes = Scopes(names.scope, names)

    @cached_property
    def _statements(self) -> Sequence[Base]:
        return list_children(require_part(self._names.node, "Execution_Part"))

    @cached_property
    def _flow(self) -> ControlFlow:
        return ControlFlow(self._statements)

    @cached_property
    def _blocks(self) -> list[Base]:
        return [
            item
            for item in walk(self._statements)
            if kind_of(item) == "Block_Construct"
        ]

    @cached_property
    def _shared(self) -> set[str]:
        """
        What the routine names in DATA and NAMELIST statements, the associate
        names and what they stand for: ``p`` and ``q`` for ``associate (p =>
        q)``.
        """
        names = self._names
        groups = read_scope_names(names.node).namelists
        found = set().union(*groups.values())
        for item in walk(names.node):
            if kind_of(item) == "Data_Stmt":
                found.update(list_names_in(list_data_objects(item)))
            elif kind_of(item) in ASSOCIATION_HEADERS.values():
                for association in list_associations(item):
                    found.update(str(name).lower() for name in association)
        return found

    def may_be_hidden(self, name: str) -> bool:
        """
        Tell whether a scalar may be read where no later statement names it, or
        whether its name may stand for another variable in one.

        It may if it is saved, a pointer or a target, in DATA, EQUIVALENCE or
        NAMELIST, or if an internal routine, an ASSOCIATE or a BLOCK names it.
        """
        return (
            self._names.find_reach(name) is not Reach.NOTHING
            or name in self._shared
            or any(
                self._names.find_named_in(block, name) is not None
                for block in self._blocks
            )
        )

    def find_later(self, nest: Base, scalars: Collection[str]) -> Reads:
        """
        Find the ``scalars`` whose value from ``nest`` a later statement may
        read (see ``ControlFlow.find_later_reads``).
        """
        return self._flow.find_later_reads([nest], scalars, self._describe)

    def reads_certainly(self, nest: Base, scalars: Collection[str]) -> bool:
        """
        Tell whether a later statement is known to read the value that ``nest``
        leaves in one of ``scalars``.
        """
        later = self.find_later(nest, scalars)
        return not all(map(self.may_be_hidden, later.certain))

    def _describe(self, part: Base) -> Effects:
        """
        Describe what a part of the routine does with the names that it writes.

        A CALL or a defined assignment may read the scalars that it names, or
        set them.
        """
        if read_call_kind(part, self._scopes) in {
            CallKind.CALL,
            CallKind.REDEFINITION,
        }:
            return Effects(unsure=_list_names(part))
        return _read_effects(part)


def find_carried(body: Sequence[Base], scalars: Collection[str]) -> set[str]:
    """
    Find the ``scalars`` whose value one iteration of a loop in a **Nest** may
    read from an earlier one.
    """
    return ControlFlow(body).find_first_reads(scalars, _read_effects).possible


def _read_effects(part: Base) -> Effects:
    """
    Read what a part of the flow does with the names that it writes: an
    assignment sets the scalar on its left side, and a counted DO its variable.

    Any other statement counts as reading each scalar that it names, also one
    that it only sets, as ``read (5, *) p`` does.
    """
    written = None
    if kind_of(part) == "Assignment_Stmt":
        written = get_assignment_target(part)
    elif kind_of(part) == "Loop_Control" and (counter := find_do_counter(part)):
        written = counter.variable

    if kind_of(written) != "Name":
        return Effects(_list_names(part))
    reads = {
        str(name).lower()
        for name in walk_variable_names(part)
        if name is not written
    }
    return Effects(reads, sets={str(written).lower()})


def _list_names(part: Base) -> set[str]:
    return {str(name).lower() for name in walk_variable_names(part)}
