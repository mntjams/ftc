"""
Which statements of a project may run a line of OpenMP, in themselves or in what
they call.

An OpenMP directive such as CRITICAL lets iterations that are not independent
take turns, so the directive of a loop promises independent iterations only
where the loop runs none:

    !$omp parallel do private(i)
    do i = 1, n
      call &
        put(h, idx(i))   ! adds 1 to h(idx(i)) in a CRITICAL construct
    end do

``OpenMPCalls`` follows the calls by the names of **Routines**. A call that it
cannot tell may run anything.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Sequence

from fparser.two.Fortran2003 import Comment
from fparser.two.utils import Base

from compiler.frontend.control_flow import UnknownPart
from compiler.frontend.resolver import Resolver
from compiler.frontend.syntax import (
    NodeOrSequence,
    list_parts,
    walk_nodes,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.names import Modules
from compiler.source_analysis.reach import walk_closure
from compiler.source_analysis.routines import (
    Routine,
    list_routines,
    map_modules,
)
from compiler.source_analysis.statement_effects import (
    describe,
    read_called_name,
)

_OPENMP = re.compile(r"(?i)\s*!\$omp\b")


class OpenMPCalls:
    """
    The calls of the parsed sources ``trees`` that may run a line of OpenMP.

    In them, a line that only OpenMP compiles is an ordinary one.
    """

    def __init__(self, trees: Sequence[Base]) -> None:
        self._modules = Modules(Resolver(map_modules(trees).get))

        # A name stands for every routine of the project that has it.
        self._routines: defaultdict[str, list[Routine]] = defaultdict(list)
        for tree in trees:
            for routine in list_routines(tree):
                name = routine.qualified.rpartition("::")[2]
                self._routines[name].append(routine)

        # What the routines of each name asked about call.
        self._called: dict[str | None, list[str | None]] = {}

    def may_run_openmp(self, nodes: NodeOrSequence, routine: Routine) -> bool:
        """
        Tell whether ``nodes`` of a routine may run a line of OpenMP, by
        themselves or through calls.
        """
        return _holds_openmp(nodes) or None in walk_closure(
            self._list_called(nodes, self._read_scopes(routine)),
            self._read_called_by,
        )

    def _read_called_by(self, name: str | None) -> list[str | None]:
        """Read what ``_list_called_by`` lists, once for each name."""
        if name not in self._called:
            self._called[name] = list(self._list_called_by(name))
        return self._called[name]

    def _list_called_by(self, name: str | None) -> Iterator[str | None]:
        """
        List what the routines of a name call, None where one of them holds a
        line of OpenMP or may call another routine.
        """
        routines = self._routines.get(name or "", ())
        if not routines or any(
            _holds_openmp(routine.node) for routine in routines
        ):
            yield None
            return

        for routine in routines:
            yield from self._list_called(
                list(list_parts(routine.node, "Execution_Part")),
                self._read_scopes(routine),
            )

    def _list_called(
        self, nodes: NodeOrSequence, scopes: Scopes
    ) -> Iterator[str | None]:
        """
        List the lower-case names by which ``nodes`` call routines, None for a
        call without a plain name and where a call may be hidden.
        """
        calls = describe(nodes, scopes).calls
        if isinstance(calls, UnknownPart):
            yield None
            return

        for node, _ in calls:
            name = read_called_name(node)
            yield None if name is None else name.lower()

    def _read_scopes(self, routine: Routine) -> Scopes:
        names = self._modules.read_names(routine.node)
        return Scopes(names.scope, names)


def _holds_openmp(nodes: NodeOrSequence) -> bool:
    """Tell whether a part of a tree holds an OpenMP directive."""
    return any(
        _OPENMP.match(str(comment)) for comment in walk_nodes(nodes, Comment)
    )
