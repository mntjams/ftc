"""The INTEGER constants that scopes get from the modules they use, for their kind selectors.

A scope's ``KindScope`` knows the constants that the scope declares. This
gives it those that it imports: a kind constant of an intrinsic module, or a
PARAMETER of a module among the sources, under the name the scope has for it.
A name that may mean more than one thing gets no value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.kinds import IntrinsicKind, intrinsic_kind_imports
from compiler.frontend.source_scopes import Binding, Scope, exported
from compiler.frontend.syntax import children_of, kind_of, part_of
from compiler.ir import CompilationError

if TYPE_CHECKING:
    from compiler.frontend.source_effects import SourceEffects

# The most sets of names that modules export which one transaction keeps. Paths through cyclic or diamond-shaped
# imports can have many; this bounds the memory, never the analysis.
_KEPT_EXPORTS = 4096

# What a name of a scope stands for: a binding (by identity), or an intrinsic module's kind.
_Identity = int | IntrinsicKind
# A lookup that is being made: the scope, by identity, and the name.
_Key = tuple[int, str]


class _Found(NamedTuple):
    """What a lookup of a name finds: what it stands for, and whether something else has the name."""

    identities: set[_Identity]
    blocked: bool


class _Kind(NamedTuple):
    """What a name of a scope is as a kind: the kind of an intrinsic module's constant if it is one, and whether
    the name may mean more than one thing."""

    intrinsic: int | None
    conflict: bool


class KindImports:
    """One transaction of imports, with the lookups it has made.

    Only declarations and imports decide the lookups, never the values that
    the transaction gives; they are kept for the transaction alone, whose
    scopes all outlive it. No scope is marked as done: an import that leads
    back to a scope it is importing into stops there, so what a scope gets
    depends on where the import started.
    """

    def __init__(self, analysis: SourceEffects):
        self.analysis = analysis
        self._direct: dict[int, dict[str, set[IntrinsicKind]]] = {}
        self._exports: dict[tuple[str, frozenset[str]], set[str]] = {}
        self._kinds: dict[_Key, _Kind] = {}
        self._bindings: dict[_Key, Binding | None] = {}
        self._selectors: dict[int, frozenset[str]] = {}
        # The kind selectors of each scope, by the identity of the scope.
        self._selector_nodes: dict[int, list[Base]] | None = None

    def selectors(self, target: Scope) -> frozenset[str]:
        """The names that the kind selectors of a scope's declarations read."""
        if self._selector_nodes is None:
            self._selector_nodes = {}
            for declared in self.analysis.kind_expressions:
                self._selector_nodes.setdefault(id(declared.scope), []).append(
                    declared.selector
                )
        key = id(target)
        if key not in self._selectors:
            self._selectors[key] = frozenset(
                str(node).lower()
                for selector in self._selector_nodes.get(key, ())
                for node in walk(selector)
                if kind_of(node) == "Name"
            )
        return self._selectors[key]

    def binding(self, target: Scope, name: str) -> Binding | None:
        """The variable or constant that a name means in a scope."""
        key = id(target), name
        if key not in self._bindings:
            self._bindings[key] = self.analysis._binding(target, name)
        return self._bindings[key]

    def direct_kinds(self, target: Scope) -> dict[str, set[IntrinsicKind]]:
        """The kind constants that the USE statements of a scope itself take from the intrinsic modules."""
        key = id(target)
        if key not in self._direct:
            result: dict[str, set[IntrinsicKind]] = {}
            for node in children_of(part_of(target.node, "Specification_Part")):
                for name, identity in intrinsic_kind_imports(node).items():
                    result.setdefault(name, set()).add(identity)
            self._direct[key] = result
        return self._direct[key]

    def _lookup(
        self,
        owner: Scope,
        spelling: str,
        active: set[_Key],
        done: dict[_Key, _Found],
    ) -> _Found:
        """What a name stands for in a scope, within one ``kind`` lookup.

        ``active`` holds the lookups that this one is part of: meeting one of
        them again finds the name blocked. ``done`` holds the answers of the
        lookups already made, which are given again.
        """
        key = id(owner), spelling
        if key in active:
            return _Found(set(), True)
        if key not in done:
            active.add(key)
            done[key] = self._identities(owner, spelling, active, done)
            active.remove(key)
        return done[key]

    def _identities(
        self,
        owner: Scope,
        spelling: str,
        active: set[_Key],
        done: dict[_Key, _Found],
    ) -> _Found:
        """What a name stands for in a scope, from its declarations, its imports and else its host.

        Intrinsic kinds have no ordinary storage Binding. Follow their
        exact original module exports without inventing a PARAMETER or
        selecting one of several distinct/unknown declarations.
        """
        binding = owner.bindings.get(spelling)
        if binding is not None:
            return _Found({id(binding)}, False)
        if (
            spelling in owner.ambiguous_imports
            or spelling in owner.procedures
            or spelling in owner.generics
            or spelling in owner.externals
            or spelling in owner.procedure_arguments
        ):
            return _Found(set(), True)
        identities: set[_Identity] = set(
            self.direct_kinds(owner).get(spelling, ())
        )
        blocked = False
        explicit = owner.imports.get(spelling)
        sources = ([explicit] if explicit is not None else []) + [
            (module, spelling)
            for module in owner.wildcards
            if spelling not in owner.wildcard_exclusions.get(module, ())
        ]
        for module, remote in sources:
            target = self.analysis.modules.get(module)
            if target is None:
                blocked = True
            elif exported(target, remote):
                child = self._lookup(target, remote, active, done)
                identities.update(child.identities)
                blocked |= child.blocked
            elif explicit == (module, remote):
                blocked = True
        # A USE-associated entity shadows a host-associated entity.
        # Consult the host only after proving no local entity exists.
        if not identities and not blocked and owner.parent is not None:
            return self._lookup(owner.parent, spelling, active, done)
        return _Found(identities, blocked)

    def kind(self, start: Scope, name: str) -> _Kind:
        """What a name of a scope is as a kind."""
        key = id(start), name
        if key in self._kinds:
            return self._kinds[key]
        identities, blocked = self._lookup(start, name, set(), {})
        if blocked or len(identities) > 1:
            result = _Kind(None, True)
        else:
            identity = next(iter(identities), None)
            result = _Kind(
                identity.kind if isinstance(identity, IntrinsicKind) else None,
                False,
            )
        # Only the answer for the scope and name asked for is kept. What the lookups under it found can depend
        # on the lookups they were made in; sharing them would change which cycles are refused.
        self._kinds[key] = result
        return result

    def exports(
        self, module: str, visited: frozenset[str] = frozenset()
    ) -> set[str]:
        """The names that a module makes accessible, its own and those of the modules it uses whole."""
        lookup_key = module, visited
        if lookup_key in self._exports:
            return self._exports[lookup_key]
        target = self.analysis.modules.get(module)
        if target is None or module in visited:
            return set()
        names = (
            set(target.bindings)
            | set(target.imports)
            | set(self.direct_kinds(target))
        )
        for parent in target.wildcards:
            names.update(self.exports(parent, visited | {module}))
        result = {name for name in names if exported(target, name)}
        if len(self._exports) < _KEPT_EXPORTS:
            self._exports[lookup_key] = result
        return result

    def into(self, scope: Scope, active: frozenset[int] = frozenset()) -> None:
        """Give a scope's ``KindScope`` the INTEGER constants that the scope imports."""
        if id(scope) in active:
            return
        active = active | {id(scope)}
        modules = self.analysis.modules
        imported: list[str] = []
        for local, (module, remote) in scope.imports.items():
            target = modules.get(module)
            if target is not None and exported(target, remote):
                imported.append(local)
        for module in scope.wildcards:
            if modules.get(module):
                imported += sorted(self.exports(module))
        for local in [
            *sorted(set(self.direct_kinds(scope)) | self.selectors(scope)),
            *imported,
        ]:
            # Resolve the complete local import set. Choosing one declaration
            # here would silently price/lower an ambiguous imported kind.
            intrinsic, conflict = self.kind(scope, local)
            if conflict:
                if local not in scope.bindings:
                    scope.kinds.values[local] = None
                continue
            binding = self.binding(scope, local)
            if binding is None:
                if intrinsic is not None:
                    scope.kinds.values[local] = intrinsic
                continue
            if (
                binding.dtype != "integer"
                or binding.rank
                or "parameter" not in binding.attributes
            ):
                continue
            # The scope that declares the parameter: the module, or a host procedure that declares its own.
            owner = binding.declaring_scope or modules.get(
                binding.root.split("::", 1)[0]
            )
            if owner is None:
                continue
            self.into(owner, active)
            try:
                value = owner.constant(binding.name)
            except CompilationError:
                continue
            if local not in scope.bindings:
                scope.kinds.values[local] = value
