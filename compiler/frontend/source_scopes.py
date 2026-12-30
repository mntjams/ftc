"""
The scopes of the analysed sources: what their names are declared as, and what a
name means in a scope.

A scope is a module, a routine, a BLOCK or a construct with associate names.
Which scope gives a name its meaning is what ``resolver.Resolver`` says.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base

from compiler.frontend.kinds import KindScope, KindValue
from compiler.frontend.resolver import (
    Declared,
    Resolver,
)
from compiler.frontend.syntax import (
    find_dimension,
    find_entity_shape,
    find_part,
    kind_of,
    list_children,
    requires_explicit_external,
)
from compiler.ir import CompilationError, FileLine, SourceLocation


class _AxisRecord(TypedDict):
    kind: str
    source: str
    bounds: list[str | None]


class PartRecord(TypedDict):
    """
    The part ``array(:, :, subscript)`` of an array: the array as the nests name
    it, and its resource.
    """

    array: str
    resource: str
    subscript: str
    allocatable: bool


class BindingRecord(TypedDict):
    """What ``Binding.make_record`` reports of a binding."""

    name: str
    resource: str
    type: str
    kind: int | None
    rank: int
    intent: str | None
    attributes: list[str]
    lower_bounds: tuple[str, ...]
    shape: list[_AxisRecord]

    # Of a field of the elements of an array of derived type that an entry
    # binds: ``type%field``, and for the field of a list the resources of the
    # arrays that the list may be.
    of: NotRequired[str]
    may_be: NotRequired[list[str]]

    # Of an array that stands for a part of another.
    part: NotRequired[PartRecord]


class BindingSignature(NamedTuple):
    """The type, kind and rank of a binding, such as ``("real", 8, 0)``."""

    dtype: str

    # None where the kind is not known.
    kind: int | None

    rank: int


@dataclass
class Binding:
    name: str
    root: str
    dtype: str

    # None where it is not known, as for a kind selector that cannot be
    # evaluated.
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

    # The object whose field a component binding is; a binding of no component
    # has none (``hasattr`` tells).
    component_object: Binding = field(init=False, repr=False, compare=False)

    # The subscripts that select the element holding an **Owned array**, such
    # as ``("l",)`` for ``phi(l)%arr``.
    # Empty for any other variable.
    owner_subscripts: tuple[str, ...] = ()

    def make_signature(self) -> BindingSignature:
        return BindingSignature(self.dtype, self.kind, self.rank)

    @property
    def contiguous(self) -> bool:
        """
        Whether the array's elements stand one after the other in memory,
        whatever is handed or associated.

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

    def make_record(self) -> BindingRecord:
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

    # Dummy arguments of unknown rank and aliases that depend on them.
    # Neither has a fixed-rank Binding that an Entry could use.
    assumed_rank: set[str] = field(default_factory=set)

    # Aliases of ASSOCIATE or SELECT TYPE that are not followed: inside it
    # they name nothing, neither what the enclosing scopes call so nor a
    # routine.
    hidden: set[str] = field(default_factory=lambda: set())

    # The names to which two USE statements of intrinsic modules give
    # different routines.
    ambiguous_imports: set[str] = field(default_factory=lambda: set())

    generics: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: {}
    )
    issues: list[str] = field(default_factory=lambda: [])

    externals: set[str] = field(default_factory=lambda: set())
    routine_arguments: set[str] = field(default_factory=lambda: set())

    # Lexical routine bindings are distinct from module exports.
    # In particular, equal helper names in two CONTAINS owners must not collide.
    routines: dict[str, str] = field(default_factory=lambda: {})

    intrinsic_routines: dict[str, str] = field(default_factory=lambda: {})
    intrinsic_wildcards: set[str] = field(default_factory=lambda: set())

    # The routine or construct a scope is, as ``module::routine...``; a
    # module's scope has none.
    qualified: str = field(init=False, repr=False, compare=False)

    # The derived types a scope defines, by name; set by
    # ``component_bindings.register_types``.
    component_types: dict[str, ComponentSchema] = field(
        default_factory=lambda: {}, repr=False, compare=False
    )

    @cached_property
    def requires_external(self) -> bool:
        """Tell whether this scope or a host requires explicit EXTERNAL."""
        return requires_explicit_external(
            find_part(self.node, "Specification_Part")
        ) or (self.parent is not None and self.parent.requires_external)

    def has_assumed_rank(self) -> bool:
        """Tell whether this scope or a host names assumed-rank data."""
        return bool(self.assumed_rank) or (
            self.parent is not None and self.parent.has_assumed_rank()
        )

    def evaluate_constant(self, node: KindValue) -> int:
        """
        Evaluate an INTEGER constant expression of this scope.

        Raises ``CompilationError`` if it has no value.
        """
        return self.kinds.evaluate_constant(
            node, SourceLocation(FileLine(str(self.path)), ())
        )


@dataclass
class Routine:
    scope: Scope
    arguments: tuple[str, ...]
    execution: Base | None
    qualified: str
    issues: list[str]
    source_kind: str = "module"


class KindSelector(NamedTuple):
    """
    A declaration whose kind is evaluated once the constants its scope imports
    are known.
    """

    binding: Binding
    scope: Scope
    selector: Base


def evaluate_kinds(declared: Iterable[KindSelector]) -> None:
    """
    Give declarations the kinds their selectors have now.

    A declaration whose selector cannot be evaluated gets None.
    """
    for binding, scope, selector in declared:
        # An unresolved kind cannot select a generic overload.
        try:
            binding.kind = scope.evaluate_constant(selector)
        except CompilationError:
            # The initial local specification may have resolved a direct
            # intrinsic export before the complete module import graph
            # exposed a conflict.
            # Never retain that provisional width.
            binding.kind = None


@dataclass(frozen=True)
class Component:
    """
    A component declaration of a derived type: its type specification, its
    attributes and its entity.
    """

    dtype: Base
    attributes: tuple[Base, ...]
    entity: Base

    @cached_property
    def flags(self) -> frozenset[str]:
        """
        The names of the attributes, in lower case and without what one has in
        parentheses.
        """
        return frozenset(
            str(item).split("(")[0].strip().lower() for item in self.attributes
        )

    @cached_property
    def axes(self) -> tuple[Base, ...]:
        """
        The dimensions the entity is declared with: its own, else those of a
        DIMENSION attribute.
        """
        shape = find_entity_shape(self.entity, find_dimension(self.attributes))
        return tuple(list_children(shape))


@dataclass(frozen=True)
class ComponentSchema:
    name: str
    scope: Scope = field(compare=False, repr=False)
    node: Base = field(compare=False, repr=False)
    members: dict[str, Component] = field(compare=False, repr=False)
    private: bool = False
    reason: str | None = None

    # The type this one extends: its components come first in an object, and are
    # named like the type's own.
    parent: str | None = None

    def hides(self, component: Component, scope: Scope) -> bool:
        """
        Tell whether the type hides one of its components from a scope.

        It does when the component, or the type as a whole, is private and the
        scope is of another module than the one that defines the type.
        """
        return (
            self.private or "private" in component.flags
        ) and scope.module != self.scope.module


class Lookup[Found]:
    """
    Finds what a name means in a scope, for one kind of thing that names mean.

    ``local`` gives what a scope declares under a name: a binding or a derived
    type.
    Where it gives nothing, the resolver decides which scope gives the name
    its meaning (see ``resolver.Resolver.find_in_scope``): a module that the
    scope uses, or one of the scopes around.
    The name means nothing of this kind where ``closed`` tells that the scope
    gives it another meaning, or where the scope names it as something else.
    ``visit`` is called with the depth of every lookup that is made.
    """

    def __init__(
        self,
        resolver: Resolver,
        modules: Mapping[str, Scope],
        local: Callable[[Scope, str], Found | None],
        *,
        closed: Callable[[Scope, str], bool] = lambda scope, name: False,
        visit: Callable[[int], None] = lambda depth: None,
        type_names: bool = False,
    ):
        self.resolver, self.modules, self.local = resolver, modules, local
        self.closed, self.visit = closed, visit

        # Whether the names are of derived types (see
        # ``resolver.Resolver.find_in_scope``).
        self.type_names = type_names

        # What the names of modules mean, kept from ``remember`` on.
        # None before that.
        self._kept: dict[tuple[int, str], Found | None] | None = None

        # The number of lookups that ended at a scope and name they were already
        # looking through.
        self._cycles = 0

    def remember(self) -> None:
        """
        Keep, from here on, what the names of modules mean.

        It is called once the declarations of the modules are complete.
        What a name means in a routine or a construct is not kept, since a
        consumer may give such a scope names for a while.
        """
        self._kept = {}

    def resolve(
        self,
        scope: Scope | None,
        name: str,
        active: tuple[tuple[int, str], ...] = (),
    ) -> Found | None:
        """
        Find what a name, in lower case, means in a scope.

        Returns None where it means nothing of this kind, or what the sources
        do not show.
        ``active`` holds the lookups that this one is part of, each a scope, by
        identity, and a name.
        """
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
    ) -> Found | None:
        local = self.local(scope, name)
        if local is not None:
            return local

        if self.closed(scope, name):
            return None

        found = self.resolver.find_in_scope(
            scope.node, name, type_name=self.type_names
        )
        if found is None:
            return (
                self.resolve(scope.parent, name, active)
                if scope.parent
                else None
            )
        if not isinstance(found, Declared) or found.module is None:
            return None

        # The scope of a module that the sources hold.
        return self.resolve(self.modules[found.module], found.name, active)


def make_schema_lookup(
    resolver: Resolver,
    modules: Mapping[str, Scope],
    *,
    visit: Callable[[int], None] = lambda depth: None,
) -> Lookup[ComponentSchema]:
    """Make a lookup of the names of derived types."""
    return Lookup(
        resolver,
        modules,
        lambda scope, name: scope.component_types.get(name),
        visit=visit,
        type_names=True,
    )
