"""
The scopes of the analysed sources: what their names are declared as, and what a
name means in a scope.

A scope is a module, a routine, a BLOCK or a construct with associate names.
Which scope gives a name its meaning is what ``resolver.Resolver`` says.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base

from compiler.frontend.dummies import Passing
from compiler.frontend.kinds import KindScope, KindValue
from compiler.frontend.syntax import (
    find_dimension,
    find_entity_shape,
    find_part,
    kind_of,
    list_children,
    requires_explicit_external,
)
from compiler.ir import FileLine, SourceLocation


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

    # The array whose element a scalar stands for while nests are exported (see
    # ``resident_values.replace_with_scalars``).
    element_of: Binding | None = field(default=None, repr=False, compare=False)

    @property
    def passing(self) -> Passing:
        """How a call passes an argument to this **Dummy argument**."""
        return Passing(
            self.intent,
            "value" in self.attributes,
            "pointer" in self.attributes,
            "allocatable" in self.attributes,
            "optional" in self.attributes,
        )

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

    issues: list[str] = field(default_factory=lambda: [])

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

    def list_scopes(self) -> Iterator[Scope]:
        """List this scope and those around it, innermost first."""
        yield self
        if self.parent is not None:
            yield from self.parent.list_scopes()

    def list_nodes(self) -> Iterator[Base]:
        """List the nodes of this scope and of those around it."""
        return (scope.node for scope in self.list_scopes())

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

    # Whether its statements or names are changed for a while, as the export
    # does (see ``resident_tree_edits.TreeEdits``).
    edited: bool = False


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
