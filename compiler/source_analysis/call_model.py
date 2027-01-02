"""
What the names of some sources mean and which **Routines** their calls run,
read together for all sources.

The export, Host access, Specialization and Inlining ask it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from fparser.two.utils import Base

from compiler.frontend.resolver import Resolver
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import (
    Callees,
    SourceRoutines,
    list_scope_lookups,
    read_source_routines,
    resolve_name_in,
)
from compiler.source_analysis.names import (
    Modules,
    Names,
    ScopedName,
    VisibleNames,
)
from compiler.source_analysis.routines import list_routines, map_modules


@dataclass
class CallModel:
    """
    What the names of some sources mean, and which routines their calls run.
    """

    modules: Modules

    # Those of each routine, by its qualified name.
    scopes: dict[str, Scopes]

    routines: SourceRoutines
    units: Mapping[str, Base]
    lookups: Sequence[VisibleNames]

    # What ``resolve_routine`` found, by the identity of the innermost scope
    # around the name.
    _resolved: dict[ScopedName, Callees | None] = field(
        default_factory=dict[ScopedName, Callees | None]
    )

    def resolve_routine(
        self, name: str, lookup: VisibleNames
    ) -> Callees | None:
        """
        Resolve a lower-case name as that of a routine where ``lookup`` looks
        names up (see ``callees.resolve_name_in``).
        """
        key = ScopedName(id(lookup.innermost), name)
        if key not in self._resolved:
            self._resolved[key] = resolve_name_in(name, lookup, self.routines)
        return self._resolved[key]


def read_call_model(
    texts: Sequence[str],
    trees: Sequence[Base],
    outside_code: Sequence[str],
    resolver: Resolver | None = None,
) -> CallModel:
    """
    Read call targets from the same trees that the caller will walk.

    ``resolver`` is that of the trees, where the caller has read them.
    """
    units = map_modules(trees)
    modules = Modules(
        Resolver(units.get, outside_code)
        if resolver is None
        else resolver.copy_with_lookup_rules(outside_patterns=outside_code)
    )
    named = [
        Scopes(routine, Names(routine, modules))
        for tree in trees
        for routine in list_routines(tree)
    ]
    repeated = sorted(
        qualified
        for qualified, count in Counter(
            scopes.routine.qualified for scopes in named
        ).items()
        if count > 1
    )
    if repeated:
        raise ValueError(
            "Expected one routine of each qualified name, found more of "
            + ", ".join(repeated)
        )
    lookups = list_scope_lookups(units, named, modules)
    return CallModel(
        modules,
        {scopes.routine.qualified: scopes for scopes in named},
        read_source_routines(
            texts, trees, units, named, modules, lookups, outside_code
        ),
        units,
        lookups,
    )
