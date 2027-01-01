"""
The derived types of the sources, and which bindings a **Receiver** may run.

Each type is known by its definition. Two scopes may define types of one name,
and a USE statement may rename one.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.resolver import UNKNOWN, Unknown
from compiler.frontend.syntax import (
    SpecificBinding,
    find_part,
    kind_of,
    list_children,
    list_declared_names,
    list_parts,
    list_type_parameters,
    read_generic_binding,
    read_specific_binding,
    require_part,
)
from compiler.source_analysis.names import (
    DERIVED_TYPE,
    DerivedType,
    VisibleNames,
    read_derived_type,
    read_scope,
)
from compiler.source_analysis.routines import DeclaredEntity, normalize


# Compared by identity: each binding statement is one binding.
@dataclass(frozen=True, eq=False)
class TypeBinding:
    """A specific binding, and the type definition that writes it."""

    owner: SourceType
    syntax: SpecificBinding
    private: bool

    @property
    def deferred(self) -> bool:
        """Tell whether only an extension gives the binding a routine."""
        return "deferred" in self.syntax.attributes

    def overrides(self, inherited: TypeBinding) -> bool:
        """
        Tell whether this binding surely replaces an inherited one of its name.

        A PRIVATE binding is accessible only in its own module. Elsewhere the
        standard makes the same name another binding, and GNU Fortran still
        overrides it: either may run.
        """
        return (
            not inherited.private
            or self.owner.get_module() is inherited.owner.get_module()
        )


# Compared by identity, as its definition is.
@dataclass(eq=False)
class SourceType:
    """A derived type that a source defines."""

    derived: DerivedType

    # The names that its scope sees, which its declarations use.
    lookup: VisibleNames

    # None where it extends no type, or one that the sources do not show.
    parent: SourceType | None = None

    # The types that extend it directly, and those that may.
    extensions: list[SourceType] = field(default_factory=list)

    # By their names, for this definition alone.
    specifics: dict[str, TypeBinding] = field(default_factory=dict)

    # The specific bindings that each generic name lists here.
    generics: dict[str, list[str]] = field(default_factory=dict)

    # Generic bindings accessible only in the declaring scope.
    private_generics: set[str] = field(default_factory=set)

    @cached_property
    def name(self) -> str:
        """Its lower-case name where it is defined."""
        (name,) = list_declared_names(self._statement)
        return name

    @property
    def module(self) -> str:
        """
        The name of the module that holds it, ``$external`` or ``$program`` for
        one of another unit.
        """
        return self.lookup.qualified.split("::", 1)[0]

    @cached_property
    def is_parameterized(self) -> bool:
        """Tell whether it has type parameters, so that no layout is known."""
        return bool(list_type_parameters(self._statement))

    @property
    def _statement(self) -> Base:
        """The statement that opens the definition."""
        return require_part(self.derived.definition, "Derived_Type_Stmt")

    def hides(self, component: DeclaredEntity, module: str) -> bool:
        """
        Tell whether it hides one of its components from the scopes of a module:
        the component, or the type as a whole, is PRIVATE in another module.
        """
        return (
            self.derived.private_components or "private" in component.flags
        ) and module != self.module

    def find_component(self, name: str) -> OwnedComponent | Unknown | None:
        """
        Find the type that declares a component, itself or one it extends.

        For a parent component such as ``ext%base``, it is the parent type
        alone.
        Returns None where no type of the line declares it, also for a procedure
        pointer, and UNKNOWN where the sources do not show one of them whole.
        """
        for current in self.list_chain():
            if current.is_parameterized:
                return UNKNOWN
            declared = current.derived.components.get(name)
            if declared is not None and declared.syntax is not None:
                return OwnedComponent(current, declared.syntax)
            if current.derived.parent == name:
                parent = current.parent
                return UNKNOWN if parent is None else OwnedComponent(parent)
        return UNKNOWN if self.extends_unknown() else None

    def get_module(self) -> Base:
        """Get the module, or other outermost scope, that holds it."""
        return self.lookup.chain[-1]

    def list_chain(self) -> list[SourceType]:
        """List this type and those it extends, the nearest first."""
        chain: list[SourceType] = []
        current: SourceType | None = self
        while current is not None and current not in chain:
            chain.append(current)
            current = current.parent
        return chain

    def extends_unknown(self) -> bool:
        """Tell whether it extends, at some step, a type no source defines."""
        last = self.list_chain()[-1]
        return last.derived.parent is not None and last.parent is None

    def list_family(self) -> list[SourceType]:
        """List this type and those that extend it, at any depth."""
        family: dict[SourceType, None] = {}
        pending: list[SourceType] = [self]
        while pending:
            current = pending.pop()
            if current not in family:
                family[current] = None
                pending.extend(reversed(current.extensions))
        return list(family)

    def list_specific_names(self, name: str) -> list[str]:
        """
        List the specific bindings that ``name`` stands for: itself, or those
        of a generic binding, which adds to an inherited one of its name.
        """
        chain = self.list_chain()
        names = [name] if any(name in each.specifics for each in chain) else []
        for each in chain:
            names += each.generics.get(name, [])
        return list(dict.fromkeys(names))

    def find_bindings(self, name: str) -> Iterator[TypeBinding]:
        """
        Find what an object of exactly this type runs for a specific binding:
        its own or the nearest inherited one (see ``TypeBinding.overrides``).
        """
        nearer: list[TypeBinding] = []
        for each in self.list_chain():
            binding = each.specifics.get(name)
            if binding is None:
                continue
            if not any(other.overrides(binding) for other in nearer):
                yield binding
            nearer.append(binding)


class OwnedComponent(NamedTuple):
    """A component of a derived type, and the type that declares it."""

    owner: SourceType

    # None for a parent component, which is an object of ``owner``.
    syntax: DeclaredEntity | None = None

    def read_dtype(self) -> str:
        """Read the type that it has as a lower-case declaration."""
        return (
            f"type({self.owner.name})"
            if self.syntax is None
            else str(self.syntax.dtype).lower()
        )


class ObjectType(NamedTuple):
    """The derived type that a declaration gives an object."""

    type: SourceType

    # Whether the object may be of an extension: CLASS, not TYPE.
    polymorphic: bool

    def list_bindings(self, name: str) -> list[TypeBinding]:
        """
        List the bindings with routines that a call of ``name`` may run on the
        object.

        ``type(plane)`` runs its own or an inherited binding.
        ``class(frame)`` also runs each override in a type that extends it.
        The declared type tells what a generic name stands for.
        """
        possible = self.type.list_family() if self.polymorphic else [self.type]
        return list(
            dict.fromkeys(
                binding
                for specific in self.type.list_specific_names(name)
                for each in possible
                for binding in each.find_bindings(specific)
                if not binding.deferred
            )
        )


class SourceTypes:
    """The derived types of the sources, each by its definition."""

    def __init__(self, types: Iterable[SourceType] = ()):
        self._types = {id(each.derived.definition): each for each in types}

        for each in self:
            if each.derived.parent is None:
                continue

            found = self.find_type(each.derived.parent, each.lookup)
            each.parent = found if isinstance(found, SourceType) else None

            # A module that no source holds may bring any type of the sources,
            # so an unknown parent may be each of them.
            for parent in self if each.parent is None else (each.parent,):
                parent.extensions.append(each)

    def __iter__(self) -> Iterator[SourceType]:
        return iter(self._types.values())

    def find_type(
        self, name: str, lookup: VisibleNames
    ) -> SourceType | Unknown | None:
        """
        Find the type that a name means to a scope.

        Returns None where no scope names it, and UNKNOWN where the sources do
        not show its definition, or show several.
        """
        origins = lookup.find_origins(name, type_name=True)
        if origins is not None and origins.is_empty():
            return None
        if (
            origins is None
            or len(origins.declared) != 1
            or origins.outside_names
            or origins.intrinsic_names
        ):
            return UNKNOWN

        (found,) = origins.declared
        derived = lookup.modules.read_declaring(found).types.get(found.name)
        return (
            UNKNOWN
            if derived is None
            else self._types.get(id(derived.definition), UNKNOWN)
        )

    def read_definition(
        self, definition: Base, lookup: VisibleNames
    ) -> SourceType:
        """Reuse the indexed type or read a definition local to an interface."""
        return self._types.get(id(definition)) or _read_source_type(
            definition, lookup
        )

    def get_type(self, definition: Base) -> SourceType | None:
        """Get the type that a definition defines, if these hold it."""
        return self._types.get(id(definition))

    def has_ancestor(self, definition: Base, ancestor: int) -> bool | None:
        """
        Tell whether a type is another one or extends it, at any depth.

        ``ancestor`` is the identity of the other one's definition.
        Returns None where the type has an unknown ancestor.
        """
        found = self.get_type(definition)
        if found is None:
            return None
        if any(
            id(each.derived.definition) == ancestor
            for each in found.list_chain()
        ):
            return True
        return None if found.extends_unknown() else False

    def may_assign_parts(
        self, definition: Base, assigning: Collection[int]
    ) -> bool:
        """
        Tell whether intrinsic assignment of an object may call the defined
        assignment of its parent or of a component, at any depth.

        ``assigning`` are the identities of the definitions with a binding for
        assignment.
        """
        if not assigning:
            return False

        whole = self.get_type(definition)
        if whole is None:
            return True

        pending = whole.list_chain()
        seen: set[SourceType] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current is not whole and (
                id(current.derived.definition) in assigning
            ):
                return True
            for declared in current.derived.components.values():
                if (
                    DERIVED_TYPE.fullmatch(normalize(declared.dtype)) is None
                    or "pointer" in declared.attributes
                ):
                    continue
                part = self.read_object_type(declared.dtype, current.lookup)
                if not isinstance(part, ObjectType):
                    return True
                pending += part.type.list_chain()
        return False

    def read_object_type(
        self, type_spec: str, lookup: VisibleNames
    ) -> ObjectType | Unknown | None:
        """
        Read a **Type spec** as the scope of ``lookup`` means it.

        Returns None for an intrinsic type, and UNKNOWN for ``class(*)`` and
        where the sources do not show the type.
        """
        written = normalize(type_spec)
        named = DERIVED_TYPE.fullmatch(written)
        if named is None:
            return UNKNOWN if written.startswith(("class(", "type(")) else None

        found = self.find_type(named[1], lookup)
        return (
            ObjectType(found, polymorphic=written.startswith("class("))
            if isinstance(found, SourceType)
            else UNKNOWN
        )

    def follow_components(
        self, found: ObjectType | Unknown | None, components: Sequence[str]
    ) -> ObjectType | Unknown | None:
        """
        Find the type selected by a path of component names.

        Returns None for an intrinsic type and where no type declares a
        component, and UNKNOWN where the sources do not show a type.
        """
        for component in components:
            if not isinstance(found, ObjectType):
                return found
            found = self.select_component(found, component)
        return found

    def select_component(
        self, object_type: ObjectType, name: str
    ) -> ObjectType | Unknown | None:
        """
        Read the type of a component of an object, or of its parent component:
        ``frame`` in ``self%frame`` is of ``type(frame)``.

        Returns None for an intrinsic type and where no type declares it, and
        UNKNOWN where the sources do not show a type.
        """
        for owner in object_type.type.list_chain():
            component = owner.derived.find_component(name)
            if component is not None:
                return self.read_object_type(component.dtype, owner.lookup)
        return UNKNOWN if object_type.type.extends_unknown() else None


def read_source_types(lookups: Sequence[VisibleNames]) -> SourceTypes:
    """Read the derived types that the scopes of ``lookups`` define."""
    return SourceTypes(
        _read_source_type(definition, lookup)
        for lookup in lookups
        for part in list_parts(lookup.innermost, "Specification_Part")
        for definition in walk(part)
        if kind_of(definition) == "Derived_Type_Def"
    )


def _read_source_type(definition: Base, lookup: VisibleNames) -> SourceType:
    """Read a derived type definition, without the types that it names."""
    # A definition in an interface body is none of the scope's own.
    own = read_scope(lookup.innermost).types.values()
    derived = next(
        (each for each in own if each.definition is definition), None
    )
    found = SourceType(derived or read_derived_type(definition), lookup)
    bindings = list_children(find_part(definition, "Type_Bound_Procedure_Part"))
    private = any(kind_of(item) == "Binding_Private_Stmt" for item in bindings)

    def is_private(attributes: Collection[str]) -> bool:
        """Explicit access takes precedence over the binding default."""
        return "private" in attributes or (
            private and "public" not in attributes
        )

    for item in bindings:
        if kind_of(item) == "Specific_Binding":
            syntax = read_specific_binding(item)
            found.specifics[syntax.name] = TypeBinding(
                found,
                syntax,
                is_private(syntax.attributes),
            )
        elif kind_of(item) == "Generic_Binding":
            generic = read_generic_binding(item)
            name = generic.spec.lower()
            found.generics.setdefault(name, []).extend(generic.bindings)
            if is_private([generic.access] if generic.access else []):
                found.private_generics.add(name)
    return found
