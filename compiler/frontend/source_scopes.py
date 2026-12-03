"""The scopes of the analysed sources: what their names are declared as, and what a name means in a scope.

A scope is a module, a procedure, or a BLOCK or ASSOCIATE construct. A name
means what the scope itself declares, else the one thing that the modules it
uses export under the name, else what the scope around it calls so.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Generic, NamedTuple, NotRequired, TypedDict, TypeVar

from fparser.two.utils import Base

from compiler.frontend.kinds import KindScope, KindValue
from compiler.frontend.syntax import children_of, kind_of
from compiler.ir import CompilationError, SourceLocation

_Found = TypeVar("_Found")


class _AxisRecord(TypedDict):
    kind: str
    source: str
    bounds: list[str | None]


class PartRecord(TypedDict):
    """The part ``array(:, :, subscript)`` of an array: the array as the nests name it, and its resource."""

    array: str
    resource: str
    subscript: str
    allocatable: bool


class BindingRecord(TypedDict):
    """What ``Binding.public`` reports of a binding."""

    name: str
    resource: str
    type: str
    kind: int | None
    rank: int
    intent: str | None
    attributes: list[str]
    lower_bounds: tuple[str, ...]
    shape: list[_AxisRecord]
    # Of a field of the elements of an array of derived type that an entry binds: ``type%field``, and for
    # the field of a list the resources of the arrays that the list may be.
    of: NotRequired[str]
    may_be: NotRequired[list[str]]
    # Of an array that stands for a part of another.
    part: NotRequired[PartRecord]


@dataclass
class Binding:
    name: str
    root: str
    dtype: str
    kind: int | None
    rank: int
    intent: str | None = None
    attributes: frozenset[str] = frozenset()
    lower_bounds: tuple[str, ...] = ()
    lower_bound_nodes: tuple[Base | None, ...] = field(default=(), repr=False)
    shape_nodes: tuple[Base, ...] = field(default=(), repr=False)
    declaring_scope: Scope | None = field(
        default=None, repr=False, compare=False
    )
    # The object whose field a component binding is; a binding of no component has none (``hasattr`` tells).
    component_object: Binding = field(init=False, repr=False, compare=False)

    def signature(self) -> tuple[str, int | None, int]:
        return self.dtype, self.kind, self.rank

    @property
    def contiguous(self) -> bool:
        """Whether the array's elements stand one after the other in memory, whatever is handed or associated.

        An allocatable array and one of explicit shape do; a pointer's target
        and an array of assumed shape may be a section with a stride.
        """
        return (
            bool(self.attributes & {"allocatable", "contiguous"})
            or "pointer" not in self.attributes
            and all(
                kind_of(axis) == "Explicit_Shape_Spec"
                for axis in self.shape_nodes
            )
        )

    def public(self) -> BindingRecord:
        return {
            "name": self.name,
            "resource": self.root,
            "type": self.dtype,
            "kind": self.kind,
            "rank": self.rank,
            "intent": self.intent,
            "attributes": sorted(self.attributes),
            "lower_bounds": self.lower_bounds,
            "shape": [
                {
                    "kind": kind_of(axis),
                    "source": str(axis),
                    "bounds": (
                        [
                            str(axis.items[1])
                            if axis.items[1] is not None
                            else None,
                            "*",
                        ]
                        if kind_of(axis) == "Assumed_Size_Spec"
                        else [
                            str(item) if item is not None else None
                            for item in axis.items
                        ]
                    ),
                }
                for axis in self.shape_nodes
            ],
        }


@dataclass
class Scope:
    module: str
    path: Path
    node: Base
    parent: Scope | None = None
    kinds: KindScope = field(default_factory=KindScope)
    bindings: dict[str, Binding] = field(default_factory=lambda: {})
    # The aliases of an ASSOCIATE whose selectors are not followed: inside it they name nothing, neither what the
    # enclosing scopes call so nor a procedure.
    hidden: set[str] = field(default_factory=lambda: set())
    imports: dict[str, tuple[str, str]] = field(default_factory=lambda: {})
    wildcards: list[str] = field(default_factory=lambda: [])
    wildcard_exclusions: dict[str, set[str]] = field(default_factory=lambda: {})
    ambiguous_imports: set[str] = field(default_factory=lambda: set())
    generics: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: {}
    )
    issues: list[str] = field(default_factory=lambda: [])
    default_public: bool = True
    access: dict[str, bool] = field(default_factory=lambda: {})
    externals: set[str] = field(default_factory=lambda: set())
    procedure_arguments: set[str] = field(default_factory=lambda: set())
    # Lexical procedure bindings are distinct from module exports. In
    # particular, equal helper names in two CONTAINS owners must not collide.
    procedures: dict[str, str] = field(default_factory=lambda: {})
    intrinsic_procedures: dict[str, str] = field(default_factory=lambda: {})
    intrinsic_wildcards: set[str] = field(default_factory=lambda: set())
    # The procedure, BLOCK or ASSOCIATE a scope is, as ``module::procedure...``; a module's scope has none.
    qualified: str = field(init=False, repr=False, compare=False)
    # The derived types a scope defines, by name; set by ``component_bindings.register_types``.
    component_types: dict[str, ComponentSchema] = field(
        default_factory=lambda: {}, repr=False, compare=False
    )

    def constant(self, node: KindValue) -> int:
        """The value of an INTEGER constant expression of this scope; raises ``CompilationError`` if it has none."""
        return self.kinds.integer(node, SourceLocation(str(self.path)))


@dataclass
class Routine:
    scope: Scope
    arguments: tuple[str, ...]
    execution: Base | None
    qualified: str
    issues: list[str]
    source_kind: str = "module"


class KindSelector(NamedTuple):
    """A declaration whose kind is evaluated once the constants its scope imports are known."""

    binding: Binding
    scope: Scope
    selector: Base


def evaluate_kinds(declared: Iterable[KindSelector]) -> None:
    """Give declarations the kinds their selectors have now; none where a selector cannot be evaluated."""
    for binding, scope, selector in declared:
        # An unresolved kind cannot select a generic overload.
        try:
            binding.kind = scope.constant(selector)
        except CompilationError:
            # The initial local specification may have resolved a direct
            # intrinsic export before the complete module import graph
            # exposed a conflict. Never retain that provisional width.
            binding.kind = None


@dataclass(frozen=True)
class Component:
    """A component declaration of a derived type: its type specification, its attributes and its entity."""

    dtype: Base
    attributes: tuple[Base, ...]
    entity: Base

    @cached_property
    def flags(self) -> frozenset[str]:
        """The names of the attributes, in lower case and without what one has in parentheses."""
        return frozenset(
            str(item).split("(")[0].strip().lower() for item in self.attributes
        )

    @cached_property
    def axes(self) -> tuple[Base, ...]:
        """The dimensions the entity is declared with: its own, else those of a DIMENSION attribute."""
        dimension = next(
            (
                item.items[1]
                for item in self.attributes
                if kind_of(item) == "Dimension_Component_Attr_Spec"
            ),
            None,
        )
        return tuple(
            children_of(
                self.entity.items[1]
                if self.entity.items[1] is not None
                else dimension
            )
        )


@dataclass(frozen=True)
class ComponentSchema:
    name: str
    scope: Scope = field(compare=False, repr=False)
    node: Base = field(compare=False, repr=False)
    members: dict[str, Component] = field(compare=False, repr=False)
    private: bool = False
    reason: str | None = None
    # The type this one extends: its components come first in an object, and are named like the type's own.
    parent: str | None = None

    def hides(self, component: Component, scope: Scope) -> bool:
        """Whether a component of the type is private to the module that defines the type, as a scope sees it."""
        return (
            self.private or "private" in component.flags
        ) and scope.module != self.scope.module


def exported(scope: Scope, name: str) -> bool:
    """Whether a module makes one of its names accessible to the scopes that use it."""
    name = name.lower()
    if name in scope.access:
        return scope.access[name]
    binding = scope.bindings.get(name)
    if binding and "private" in binding.attributes:
        return False
    if binding and "public" in binding.attributes:
        return True
    return scope.default_public


def use_sources(scope: Scope, name: str) -> tuple[tuple[str, str], ...] | None:
    """Visible USE candidates, including exclusions on unrestricted renames.

    Repeated unrestricted imports intersect exclusions: another USE can
    make the original name visible again. Explicit ONLY imports remain
    available independently of those exclusions.
    """
    if name in scope.ambiguous_imports:
        return None
    choices = [scope.imports[name]] if name in scope.imports else []
    choices += [
        (module, name)
        for module in scope.wildcards
        if name not in scope.wildcard_exclusions.get(module, ())
    ]
    return tuple(dict.fromkeys(choices))


class Resolver(Generic[_Found]):
    """Finds what a name means in a scope, for one kind of thing that names mean.

    ``local`` gives what a scope itself declares under a name. Where it has
    nothing and ``closed`` tells that the scope gives the name another
    meaning, the name means nothing of this kind. Else it means what the
    modules that the scope uses export under it, if that is one thing by
    ``identity``, and with no such module what the scope around means by it.
    ``visit`` is called with the depth of every lookup that is made.
    """

    def __init__(
        self,
        modules: Mapping[str, Scope],
        local: Callable[[Scope, str], _Found | None],
        identity: Callable[[_Found], Hashable],
        *,
        closed: Callable[[Scope, str], bool] = lambda scope, name: False,
        visit: Callable[[int], None] = lambda depth: None,
    ):
        self.modules, self.local, self.identity, self.closed, self.visit = (
            modules,
            local,
            identity,
            closed,
            visit,
        )
        # What the names of modules mean, kept from ``remember`` on, and the lookups that ended at a scope and
        # name they were already looking through.
        self._kept: dict[tuple[int, str], _Found | None] | None = None
        self._cycles = 0

    def remember(self) -> None:
        """Keep, from here on, what the names of modules mean: the declarations of the modules are complete.

        What a name means in a procedure or a construct is not kept, since a
        consumer may give such a scope names for a while.
        """
        self._kept = {}

    def resolve(
        self,
        scope: Scope | None,
        name: str,
        active: tuple[tuple[int, str], ...] = (),
    ) -> _Found | None:
        """What a name, in lower case, means in a scope; None where it means nothing or more than one thing."""
        if scope is None:
            return None
        key = id(scope), name
        if key in active:
            self._cycles += 1
            return None
        self.visit(len(active))
        if self._kept is None or self.modules.get(scope.module) is not scope:
            return self._resolve(scope, name, (*active, key))
        if key not in self._kept:
            cycles = self._cycles
            found = self._resolve(scope, name, (*active, key))
            if cycles != self._cycles:
                # A lookup that met itself depends on where it started.
                return found
            self._kept[key] = found
        return self._kept[key]

    def _resolve(
        self, scope: Scope, name: str, active: tuple[tuple[int, str], ...]
    ) -> _Found | None:
        local = self.local(scope, name)
        if local is not None:
            return local
        if self.closed(scope, name):
            return None
        sources = use_sources(scope, name)
        if sources is None:
            return None
        found: dict[Hashable, _Found] = {}
        for module, remote in sources:
            owner = self.modules.get(module)
            if owner is None:
                # A name of a module that is not among the sources shadows what the scope around calls so.
                return None
            if not exported(owner, remote):
                if scope.imports.get(name) == (module, remote):
                    return None
                continue
            result = self.resolve(owner, remote, active)
            if result is not None:
                found[self.identity(result)] = result
        if found:
            return next(iter(found.values())) if len(found) == 1 else None
        return (
            self.resolve(scope.parent, name, active) if scope.parent else None
        )


def schemas(
    modules: Mapping[str, Scope],
    *,
    visit: Callable[[int], None] = lambda depth: None,
) -> Resolver[ComponentSchema]:
    """A resolver of the names of derived types."""
    return Resolver(
        modules,
        lambda scope, name: scope.component_types.get(name),
        lambda schema: id(schema.node),
        visit=visit,
    )
