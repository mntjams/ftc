"""Which routine a call names where it stands in the source."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.resolver import Declared, Resolver, map_held_modules
from compiler.frontend.syntax import (
    kind_of,
    parse_fortran,
    walk_ancestors,
)
from compiler.source_analysis.associations import list_associate_names
from compiler.source_analysis.names import read_scope_name
from compiler.source_analysis.routines import (
    Routine,
    find_local_candidate,
    list_accepted_routines,
    may_declare_routine,
    read_routine_name,
)


class ModuleDefinition[Source: Hashable](NamedTuple):
    """
    Where a module routine is defined: its source, the routine and the
    lower-case name of its module.
    """

    source: Source
    routine: Routine
    module: str


class ModuleCall[Source: Hashable](NamedTuple):
    """A module definition and any reason the caller cannot rely on it."""

    definition: ModuleDefinition[Source]
    reason: str | None


class ModuleRoutines[Source: Hashable]:
    """
    The module routines of a project's sources, each source read as its text
    stands when one of its routines is asked for.
    """

    def __init__(self, texts: Mapping[Source, str]) -> None:
        self.texts = texts

        # The source that holds each module: one, as a preparation checks.
        self.module_sources = {
            module: sources[0]
            for module, sources in map_held_modules(texts).items()
        }

        # The routines of each text read so far, by the text: a changed text is
        # read anew.
        self._routines: dict[str, dict[str, Routine]] = {}

    def list_routines(self, source: Source) -> dict[str, Routine]:
        """List the accepted routines of a source by **Routine key**."""
        text = self.texts[source]
        if text not in self._routines:
            self._routines[text] = {
                routine.qualified: routine
                for routine in list_accepted_routines(parse_fortran(text))
            }
        return self._routines[text]

    def find_definition(
        self, scope: Routine, call: Base, name: str, resolver: Resolver
    ) -> ModuleDefinition[Source] | None:
        """
        Find the module routine that ``name`` means at ``call``, with the
        source that defines it and its module.

        For ``call flat_stress(u)`` in a routine under
        ``use walls, only: flat_stress``, it is ``walls::flat_stress`` of the
        source that holds ``module walls``.

        Returns None where the name means no routine of a module (see
        ``resolver.Resolver.find_meaning``): the scope or one of its hosts
        names it, or their USE statements bring something else, or what the
        sources do not show.
        """
        found = resolver.find_declared(scope.list_scopes_at(call), name)
        if found is None or found.module is None:
            return None

        # Most names that a module may bring are variables: a source is parsed
        # for one it declares a routine of.
        source = self.module_sources.get(found.module)
        if source is None or not may_declare_routine(
            self.texts[source], found.name
        ):
            return None

        routine = self.list_routines(source).get(
            f"{found.module}::{found.name}"
        )
        return (
            None
            if routine is None
            else ModuleDefinition(source, routine, found.module)
        )

    def resolve_call(
        self, caller: Routine, call: Base, name: str, resolver: Resolver
    ) -> ModuleCall[Source] | None:
        """
        Find the definition and check whether the caller can follow this call.

        A rejected call keeps its definition for **Pruned copy** diagnostics.
        """
        definition = self.find_definition(caller, call, name, resolver)
        if definition is None:
            return None

        reason = find_reason_in_caller(
            caller, call, name, definition.routine, resolver
        )
        return ModuleCall(definition, reason)


def find_called(
    caller: Routine,
    call: Base,
    name: str,
    routines: Mapping[str, Routine],
    resolver: Resolver,
) -> Routine | None:
    """
    Find the local routine that a call names, or None if it names none.

    Used by passes that follow calls within a module. Passes that record
    refusals ask ``find_reason_in_caller`` for the reason themselves.
    """
    candidate = find_local_candidate(caller, name, routines)
    if (
        candidate is None
        or find_reason_in_caller(caller, call, name, candidate, resolver)
        is not None
    ):
        return None
    return candidate


def find_reason_in_caller(
    caller: Routine,
    statement: Base,
    name: str,
    callee: Routine,
    resolver: Resolver,
) -> str | None:
    """
    Find why a call by the lower-case ``name``, in the statement ``statement``
    of the routine ``caller``, may call another routine than ``callee``:
    ``walls::sample gives weighted a meaning of its own``.

    The name must mean ``callee`` where the call stands, as ``resolver`` finds
    it from the BLOCK constructs around the statement out, and be no generic
    name, whose routines the arguments of the call choose among.
    An ASSOCIATE around the statement, which the resolver does not read, gives
    the name a meaning of its own too.
    Returns None where the call calls ``callee``.
    """
    reason = f"{caller.qualified} gives {name} a meaning of its own"
    constructs = _list_constructs_around(statement)
    if any(
        name in list_associate_names(construct)
        for construct in constructs
        if kind_of(construct) == "Associate_Construct"
    ):
        return reason

    # A name that no scope names means a routine written in no module.
    found = resolver.find_meaning(caller.list_scopes_at(statement), name)
    if found is None:
        return (
            None
            if not callee.hosts
            else f"{caller.qualified} does not see {callee.qualified}"
        )

    if not isinstance(found, Declared):
        return (
            f"the sources do not show what {name} means in {caller.qualified}"
        )

    if resolver.is_generic(found):
        scope = read_scope_name(
            found,
            resolver,
            caller.chain,
            caller.qualified,
            name_block_after_routine=True,
        )
        return (
            f"{found.name} is a generic name of "
            f"{scope}, which may mean another "
            "routine"
        )

    return None if _is_meant(found, callee) else reason


def _list_constructs_around(statement: Base) -> list[Base]:
    """
    List the constructs around a statement of a routine, innermost first.
    """
    constructs: list[Base] = []
    for node in walk_ancestors(statement):
        if kind_of(node) == "Execution_Part":
            break
        constructs.append(node)
    return constructs


def _is_meant(found: Declared, routine: Routine) -> bool:
    """
    Tell whether a name that the resolver found declared means ``routine``:
    the scope that declares it is the one that ``routine`` is written in.
    """
    if found.name != read_routine_name(routine.node) or not routine.hosts:
        return False
    if found.node is not None:
        return found.node is routine.hosts[0]
    return routine.qualified == f"{found.module}::{found.name}"
