"""
Original-source identities for fixed fields and lexical ASSOCIATE aliases.

This provider never replaces source declarations or evaluates selectors.  A
numeric leaf identifies storage in its original object; unsupported siblings do
not change the proof for that leaf.  Array-valued objects, dynamic components
and expression selectors deliberately retain an explicit source boundary.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterator
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from fparser.two import Fortran2003
from fparser.two.utils import Base, BlockBase

from compiler.frontend.kinds import NUMERIC_TYPES, PLAIN_TYPES
from compiler.frontend.resolver import NAMING_CONSTRUCTS, opens_naming_construct
from compiler.frontend.syntax import (
    KEYWORD_ARGUMENTS,
    NodeOrSequence,
    collect_other_names,
    find_entity_initializer,
    find_part,
    get_association_header,
    get_extended_type,
    get_intrinsic_type_spec,
    kind_of,
    list_associations,
    list_children,
    list_declared_names,
    list_type_parameters,
    parse_alone,
    walk_ancestors,
    walk_nodes,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.integers import fits_integer
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND
from compiler.source_analysis.source_scopes import (
    Binding,
    Component,
    ComponentSchema,
    Routine,
    Scope,
)

if TYPE_CHECKING:
    from compiler.source_analysis.source_effects import SourceEffects

__all__ = [
    "ComponentAccess",
    "ComponentSchema",
    "Member",
    "bind_component",
    "find_component_access",
    "find_declaring_schema",
    "find_declaring_type",
    "find_member",
    "find_references",
    "find_source_scope",
    "holds_unlisted_array",
    "list_array_components",
    "list_type_hierarchy",
    "register_associates",
    "register_types",
    "resolve_binding",
]

# The types and kinds of the components that have fixed storage in an object.
_FIELD_TYPES = NUMERIC_TYPES | {
    ("integer", DOUBLE_KIND),
    ("logical", 1),
    ("logical", DEFAULT_KIND),
}

# How deep the objects that are components of an object are looked into for
# arrays.
_NESTED_OBJECTS = 4

# The highest rank of a component.
_COMPONENT_RANK = 4

# The attributes with which the storage of a variable may change behind the
# statements that name it.
_UNSTEADY = frozenset({"asynchronous"})

# The attributes with which an object is not one fixed place for the statements
# that name it.
_UNCERTAIN = _UNSTEADY | {"pointer", "allocatable", "optional"}

# The declared type of an object of derived type, as a binding has it:
# ``type(name)`` or ``class(name)``.
_DERIVED = re.compile(r"(type|class)\s*\(\s*([a-z][a-z0-9_]*)\s*\)")


@dataclass(frozen=True)
class ComponentAccess:
    """
    What a component reference accesses.

    For ``a%b%c(i)``, where ``a`` is a scalar object: the binding of ``c``
    under the name ``a%b%c``, the binding of ``a``, the path ``("b", "c")``
    and the index ``i``.
    """

    # The component that the reference names.
    binding: Binding = field(compare=False, repr=False)

    # The object, or the array of objects, that holds the component.
    # It is ``binding`` itself for a variable that is no component and for a
    # list that is named whole (``table(i, j)%list``).
    root_binding: Binding = field(compare=False, repr=False)

    # The reference as the source writes it.
    selector: Base = field(compare=False, repr=False)

    # The names of the components from the object to the one accessed, in lower
    # case.
    path: tuple[str, ...] = ()

    # The subscripts of the reference.
    # For a field of the elements of an array, ``objects(i)%vector(k)``, those
    # of the field come first and those of the array follow: ``k``, ``i``.
    # For ``objects(i)%vector`` a section over the whole vector comes first.
    indices: tuple[Base, ...] = field(default=(), compare=False, repr=False)


class Member(NamedTuple):
    """A component of a derived type, as the type declares it."""

    # The type as the declaration writes it, in lower case, such as ``real``
    # or ``type(t)``.
    dtype: str

    # The names of the attributes, in lower case.
    flags: frozenset[str]

    # The number of the dimensions the component is declared with.
    rank: int

    # The scope that defines the type that declares the component.
    scope: Scope


def register_types(scope: Scope, spec: Base | None) -> None:
    """
    Register the derived types that a specification part defines in ``scope``.

    Nothing is rejected here. A component of any type is kept, and a type
    that cannot be used whole, one with type parameters or with a component
    declared twice, is kept with the ``reason``.

    For

        type, extends(base) :: t
            real :: w(3)
        end type

    ``scope.component_types["t"]`` has the member ``w`` and the parent
    ``base``.
    """
    schemas: dict[str, ComponentSchema] = {}
    for node in list_children(spec):
        if kind_of(node) != "Derived_Type_Def":
            continue

        header = find_part(node, "Derived_Type_Stmt")
        if header is None:
            continue

        (name,) = list_declared_names(header)

        reason = (
            "parameterized derived types require a complete field-layout proof"
            if list_type_parameters(header)
            else None
        )

        members: dict[str, Component]
        members, private = {}, False
        for part in list_children(node):
            if kind_of(part) == "Private_Components_Stmt":
                private = True
            if kind_of(part) != "Component_Part":
                continue

            for declaration in list_children(part):
                if kind_of(declaration) == "Private_Components_Stmt":
                    private = True
                elif kind_of(declaration) == "Data_Component_Def_Stmt":
                    dtype, attrs, entities = declaration.items
                    for entity in list_children(entities):
                        member = str(entity.items[0]).lower()
                        if member in members:
                            reason = (
                                "duplicate derived component declaration: "
                                + member
                            )
                        members[member] = Component(
                            dtype, tuple(list_children(attrs)), entity
                        )

        schemas[name] = ComponentSchema(
            name,
            scope,
            node,
            members,
            private,
            reason,
            get_extended_type(header),
        )
    scope.component_types = schemas


class ComponentDeclaration(NamedTuple):
    """The declaring type and component, or the selected parent type alone."""

    schema: ComponentSchema
    component: Component | None

    def read_dtype(self) -> str:
        """The selected type as a lower-case declaration."""
        if self.component is None:
            return f"type({self.schema.name})"
        return str(self.component.dtype).lower()


def find_declaring_schema(
    schema: ComponentSchema,
    member: str,
    resolve: Callable[[Scope, str], ComponentSchema | None],
) -> ComponentDeclaration | None:
    """
    Find the type that declares a component of a type, and the declaration.

    It is ``schema`` itself or one it extends: for ``type, extends(base) :: t``
    and a component that only ``base`` declares, it is ``base``.

    For an explicit parent component like ``ext%base``, return just the
    selected type: there is no separate component declaration.

    ``resolve`` gives the type a name means in a scope. Returns None where no
    type of the line declares the component, or where one of them is not known
    whole.
    """
    for current in list_type_hierarchy(schema, resolve):
        if member in current.members:
            return ComponentDeclaration(current, current.members[member])
        if current.parent == member:
            parent = resolve(current.scope, member)
            return ComponentDeclaration(parent, None) if parent else None
    return None


def list_type_hierarchy(
    schema: ComponentSchema,
    resolve: Callable[[Scope, str], ComponentSchema | None],
) -> Iterator[ComponentSchema]:
    """Visit a type followed by each of its ancestors."""
    seen: set[int] = set()
    current: ComponentSchema | None = schema
    while (
        current is not None
        and not current.reason
        and id(current.node) not in seen
    ):
        seen.add(id(current.node))
        yield current
        current = (
            resolve(current.scope, current.parent) if current.parent else None
        )


def _read_derived_name(keyword: str, dtype: Base | str) -> str | None:
    """
    Read the name of a derived type from ``type(name)`` or ``class(name)``.

    ``keyword`` says which of the two is asked for. With ``"type"``,
    ``type(t)`` gives ``t``, and ``class(t)`` gives None like any other type.
    """
    match = _DERIVED.fullmatch(str(dtype).lower())
    return match.group(2) if match and match.group(1) == keyword else None


def _read_typename(dtype: Base | str) -> str | None:
    return _read_derived_name("type", dtype)


def _read_classname(dtype: Base | str) -> str | None:
    return _read_derived_name("class", dtype)


def list_array_components(
    analysis: SourceEffects,
    scope: Scope,
    owner: Binding,
    consumer_scope: Scope,
    *,
    host_pointers: bool = False,
) -> list[Binding]:
    """
    List the arrays of numbers that a scalar object of derived type holds.

    They are its components, or components of the objects that are its
    components, down to the depth ``_NESTED_OBJECTS``. For

        type t
            real :: w(3)
            real, allocatable :: a(:)
        end type
        type(t) :: object

    they are the bindings ``object%w`` and ``object%a``.

    Whoever is handed the object, or assigns it, may reach each of them: an
    allocatable array of its own, or one of fixed size inside the object or
    inside an object that is a component. Those behind a pointer or inside an
    allocatable or array-valued component are not found this way. An object
    that is itself an array, a pointer, allocatable or optional has none.
    With ``host_pointers``, include initialized array pointers whose targets
    Outside code can also reach.

    ``scope`` is where the type of the object is looked up when the binding
    names no declaring scope. ``consumer_scope`` is the scope that names the
    object: a component that is private to another module is left out.
    """
    found: list[Binding] = []

    def visit(parent: Binding, defining: Scope, name: str, depth: int) -> None:
        typename = _read_typename(parent.dtype) or (
            _read_classname(parent.dtype) if not depth else None
        )
        schema = (
            analysis.derived_types.resolve(defining, typename)
            if typename
            else None
        )
        if schema is None or depth >= _NESTED_OBJECTS:
            return
        for current in list_type_hierarchy(
            schema, analysis.derived_types.resolve
        ):
            for member in current.members:
                try:
                    binding, inner = bind_component(
                        analysis,
                        defining,
                        parent,
                        member,
                        Fortran2003.Name(member),
                        consumer_scope=consumer_scope,
                        allocated=True,
                        host_pointer=host_pointers,
                    )
                except CompilationError:
                    continue

                binding.name = name + "%" + member
                if binding.rank and binding.dtype in PLAIN_TYPES:
                    found.append(binding)
                elif not binding.rank and _read_typename(binding.dtype):
                    visit(binding, inner, binding.name, depth + 1)

    if not owner.rank and not owner.attributes & {
        "pointer",
        "allocatable",
        "optional",
    }:
        visit(owner, owner.declaring_scope or scope, owner.name, 0)
    return found


def holds_unlisted_array(
    analysis: SourceEffects,
    scope: Scope,
    owner: Binding,
    listed: Collection[str],
    *,
    check: Literal["all", "pointers", "copies"] = "all",
) -> bool:
    """
    Tell whether a variable of derived type may hold an array that is not
    among ``listed``, by resource.

    With only ``main%w`` listed, ``type(path) :: main`` holds ``main%ends``:

        type path
            real :: w(3)
            type(point) :: ends(2)
        end type

    It may hold one behind a pointer or allocatable component, in an object of
    a type that the sources do not show, and in a CLASS object, whose type can
    extend the declared one.
    Characters and complex numbers do not count: no entry keeps them.
    With ``check="pointers"``, check for reachable targets behind pointers.
    With ``check="copies"``, check arrays of the declared type that a whole
    object assignment copies, excluding pointer targets.
    """

    def visit(
        defining: Scope, dtype: str, resource: str, ancestors: tuple[int, ...]
    ) -> bool:
        if not dtype.startswith(("type", "class")):
            return False

        typename = _read_typename(dtype)
        if check == "copies" and not typename:
            typename = _read_classname(dtype)
        schema = (
            analysis.derived_types.resolve(defining, typename)
            if typename
            else None
        )
        if schema is None or schema.reason:
            return True
        if id(schema.node) in ancestors:
            return False
        ancestors = (*ancestors, id(schema.node))

        for name, component in schema.members.items():
            member = f"{resource}%{name}"
            member_type = str(component.dtype).lower()
            if member in listed or member_type.startswith(
                ("character", "complex")
            ):
                continue

            if check == "copies" and "pointer" in component.flags:
                continue
            if (
                "pointer" in component.flags
                or (
                    check != "pointers"
                    and (component.axes or "allocatable" in component.flags)
                )
                or visit(schema.scope, member_type, member, ancestors)
            ):
                return True

        # Inherited components are named like the type's own.
        return schema.parent is not None and visit(
            schema.scope, f"type({schema.parent})", resource, ancestors
        )

    return visit(
        owner.declaring_scope or scope, str(owner.dtype).lower(), owner.root, ()
    )


def find_component_declaration(
    analysis: SourceEffects, scope: Scope, typename: str | None, member: str
) -> ComponentDeclaration | None:
    """
    Find the type that declares a component of the type that ``typename`` means
    in ``scope``, and the declaration.

    Returns None if the type or the component is unknown.
    """
    schema = (
        analysis.derived_types.resolve(scope, typename) if typename else None
    )
    if schema is None:
        return None
    return find_declaring_schema(schema, member, analysis.derived_types.resolve)


def find_declaring_type(
    analysis: SourceEffects, scope: Scope, dtype: Base | str, member: str
) -> str | None:
    """
    Find the name of the type that declares a component of a derived type.

    It is the type itself or one it extends. ``dtype`` is the type as a binding
    has it, such as ``type(t)``, and ``scope`` is where its name is looked up.
    Returns None where the sources do not say.
    """
    found = find_component_declaration(
        analysis, scope, _read_typename(dtype) or _read_classname(dtype), member
    )
    return found.schema.name if found is not None else None


def find_member(
    analysis: SourceEffects, scope: Scope, dtype: Base | str, member: str
) -> Member | None:
    """
    Find a component of a derived type: its type, attributes and rank, and the
    scope that defines the type.

    For ``type(t)`` and the component ``real, allocatable :: a(:, :, :)`` of
    ``t``, the type is ``real``, the attributes are ``{"allocatable"}`` and the
    rank is 3.

    Returns None where the sources do not say. Unlike a binding, this is also
    there for a pointer or an allocatable component.
    """
    found = find_component_declaration(
        analysis, scope, _read_typename(dtype) or _read_classname(dtype), member
    )
    if found is None:
        return None

    component = found.component
    return Member(
        found.read_dtype(),
        component.flags if component else frozenset(),
        len(component.axes) if component else 0,
        found.schema.scope,
    )


def bind_component(
    analysis: SourceEffects,
    scope: Scope,
    parent: Binding,
    member: str,
    node: Base,
    *,
    consumer_scope: Scope,
    allocated: bool = False,
    host_pointer: bool = False,
) -> tuple[Binding, Scope]:
    """
    Build the binding of the component ``member`` of the object ``parent``.

    Also returns the scope that defines the type that declares the component.
    The binding has the resource of ``parent`` with ``%member`` after it, and
    is named as ``node`` is written, in lower case.

    With ``allocated``, the component may be an allocatable array of numbers:
    an array of its own, with a descriptor in the object, that is there or
    not and has the bounds it was allocated with. Its binding says so like
    that of any allocatable array. With ``host_pointer``, a Host access may
    also ask an initialized array pointer for its target.

    ``scope`` is where the type of ``parent`` is looked up, and
    ``consumer_scope`` is the scope of the reference. Raises
    ``CompilationError`` for a component that cannot be bound, such as one
    that no type declares, one that is private to a module other than that of
    ``consumer_scope``, or a pointer.
    """
    typename = _read_typename(parent.dtype)
    if (
        typename is None
        and not parent.rank
        and not hasattr(parent, "component_object")
    ):
        # A polymorphic dummy argument has the components of its declared type,
        # whatever else its object holds.
        typename = _read_classname(parent.dtype)

    schema = (
        analysis.derived_types.resolve(scope, typename) if typename else None
    )
    if schema is None:
        raise CompilationError(
            "source component type is unavailable or ambiguous: "
            + str(parent.dtype)
        )

    if schema.reason:
        raise CompilationError(schema.reason)

    found = find_declaring_schema(
        schema, member, analysis.derived_types.resolve
    )
    if found is None:
        raise CompilationError(
            "source component declaration is unavailable: " + member
        )

    if found.component is None:
        # A parent component narrows the declared type without changing
        # storage: ext%base%c and ext%c have the same resource.
        binding = replace(
            parent,
            name=str(node).lower(),
            dtype=found.read_dtype(),
            declaring_scope=found.schema.scope,
        )
        binding.component_object = getattr(parent, "component_object", parent)
        return binding, found.schema.scope

    schema, component = found.schema, found.component
    flags = component.flags
    if schema.hides(component, consumer_scope):
        raise CompilationError(
            "source component is private in its defining module: " + member
        )

    pointing = (
        host_pointer
        and "pointer" in flags
        and find_entity_initializer(component.entity) is not None
    )
    deferred = (
        allocated
        and ("allocatable" in flags or pointing)
        and kind_of(component.dtype) == "Intrinsic_Type_Spec"
    )
    if flags & _UNSTEADY or flags & {"allocatable", "pointer"} and not deferred:
        raise CompilationError(
            "source component association or lifetime is uncertain: " + member
        )

    base, width = _read_field_type(component.dtype, schema.scope, scope, member)
    axes = component.axes
    lowers = _read_fixed_lower_bounds(axes, schema.scope, deferred, member)
    if len(axes) > _COMPONENT_RANK or deferred and not axes:
        raise CompilationError(
            "source component rank exceeds supported layout: " + member
        )

    inherited = parent.attributes & {"save", "target", "contiguous", "intent"}
    binding = Binding(
        str(node).lower(),
        parent.root + "%" + member,
        base,
        width,
        len(axes),
        parent.intent,
        frozenset(flags | inherited),
        tuple(lowers),
        tuple(axis.items[0] for axis in axes),
        axes,
        declaring_scope=schema.scope,
    )
    binding.component_object = getattr(parent, "component_object", parent)
    return binding, schema.scope


def _read_field_type(
    dtype: Base, defining: Scope, scope: Scope, member: str
) -> tuple[str, int | None]:
    """
    Read the type and kind of a component of fixed storage.

    A number or truth value has both, such as ``("real", 8)`` for ``real(8)``.
    An object has its type as it is written, in lower case, and no kind, such
    as ``("type(t)", None)``. Any other component raises ``CompilationError``.

    ``defining`` is the scope that defines the type that declares the
    component, where the kind is evaluated. ``scope`` and ``member`` say in an
    error which file and component it is about.
    """
    if kind_of(dtype) == "Intrinsic_Type_Spec":
        if str(dtype.items[0]).lower() not in PLAIN_TYPES | {
            "double precision"
        }:
            raise CompilationError(
                "source component requires fixed numeric storage: " + member
            )

        try:
            base, width = get_intrinsic_type_spec(
                dtype,
                defining.kinds,
                SourceLocation(FileLine(str(scope.path)), ()),
            )
        except CompilationError as error:
            raise CompilationError(
                "source component kind is not fixed: " + member
            ) from error

        if (base, width) not in _FIELD_TYPES:
            raise CompilationError(
                "unsupported source component numeric kind: " + member
            )
        return base, width

    if _read_typename(dtype):
        return str(dtype).lower(), None
    raise CompilationError(
        "source component requires nonpolymorphic fixed storage: " + member
    )


def _read_fixed_lower_bounds(
    axes: tuple[Base, ...], defining: Scope, deferred: bool, member: str
) -> list[str]:
    """
    Read the lower bounds of a component whose extents are constants.

    For ``w(0:3, 2)`` they are ``["0", "1"]``.

    With ``deferred``, the extents may also come with the allocation of the
    component, as in ``a(:)``: the lower bound of such an axis is given as
    ``"1"``. Any other axis raises ``CompilationError``. ``defining`` is the
    scope that evaluates the bounds.
    """
    lowers: list[str] = []
    for axis in axes:
        if deferred and kind_of(axis) == "Deferred_Shape_Spec":
            lowers.append("1")
            continue

        if kind_of(axis) != "Explicit_Shape_Spec":
            raise CompilationError(
                "source component requires fixed explicit extents: " + member
            )

        lower, upper = axis.items
        try:
            lo = 1 if lower is None else defining.evaluate_constant(lower)
            hi = defining.evaluate_constant(upper)
        except CompilationError as error:
            raise CompilationError(
                "source component extents are not fixed: " + member
            ) from error

        if not fits_integer(lo) or not fits_integer(hi):
            raise CompilationError(
                "source component bounds exceed supported INTEGER ABI: "
                + member
            )

        lowers.append(str(lo))
    return lowers


def _bind_list(
    analysis: SourceEffects, scope: Scope, element: Base, member: str
) -> Binding:
    """
    Build the binding of ``table(i, j)%list``: the rank-one array of derived
    type that one element of a table has for itself.

    ``element`` is ``table(i, j)`` and ``member`` is ``list``.

    A pointer associates the list with an array, or it is allocated for the
    element. It is an array of derived type like any other, and is bound
    by where it stands in memory when an entry is called; which array that is
    depends on the subscripts, which are part of the binding's names. The
    ``list`` attribute tells consumers so: they see to it that the subscripts
    stay as they are while the list is used, and that nothing is written
    where another name may reach.
    """
    table = analysis._find_binding(scope, element.items[0])
    subscripts = tuple(list_children(element.items[1]))
    unsupported = CompilationError(
        "source component needs one element of a rank-one array of derived type: "
        + str(element)
        + " % "
        + member
    )
    if (
        table is None
        or table.rank != len(subscripts)
        or hasattr(table, "component_object")
        or any(
            kind_of(item) not in {"Name", "Int_Literal_Constant"}
            for item in subscripts
        )
    ):
        raise unsupported

    if table.attributes & (_UNSTEADY | {"pointer", "optional"}):
        raise CompilationError(
            "source component object association or lifetime is uncertain: "
            + table.root
        )

    found = find_component_declaration(
        analysis,
        table.declaring_scope or scope,
        _read_typename(table.dtype),
        member,
    )
    if found is None or found.component is None:
        raise unsupported

    schema, component = found.schema, found.component
    flags, axes = component.flags, component.axes
    if (
        len(axes) != 1
        or not flags & {"pointer", "allocatable"}
        or flags & _UNSTEADY
        or _read_typename(component.dtype) is None
    ):
        raise unsupported

    if schema.hides(component, scope):
        raise CompilationError(
            "source component is private in its defining module: " + member
        )

    selected = (
        "("
        + ", ".join(str(item).lower() for item in subscripts)
        + ")%"
        + member
    )
    return Binding(
        table.name + selected,
        table.root + selected,
        str(component.dtype).lower(),
        None,
        1,
        table.intent,
        frozenset(
            (flags & {"pointer", "allocatable"})
            | {"list"}
            | (table.attributes & {"save", "target"})
        ),
        ("1",),
        (None,),
        axes,
        declaring_scope=schema.scope,
    )


def _read_element_field(
    analysis: SourceEffects, scope: Scope, node: Base
) -> ComponentAccess:
    """
    Read what ``objects(i)%field`` accesses: one numeric field of the elements
    of an array of derived type.

    The field of all elements is one array resource, ``objects%field``, with the
    shape and bounds of ``objects``. Its storage is strided through the array of
    structures, which the ``element_field`` attribute tells consumers. A field
    that is itself a vector of fixed size, ``objects(i)%vector`` or one element
    of it, ``objects(i)%vector(k)``, has the vector's axis first,
    then those of ``objects``. The array of derived type may be the list
    of one element of a table, ``table(i, j)%objects`` (see ``_bind_list``).
    """
    *selector, reference, member = node.items

    # The element of a vector field that the reference selects, where it selects
    # one.
    selected: tuple[Base, ...] = ()
    if kind_of(member) == "Part_Ref":
        member, selected = (
            member.items[0],
            tuple(list_children(member.items[1])),
        )

    root = (
        _bind_list(
            analysis, scope, selector[0], str(reference.items[0]).lower()
        )
        if selector
        else analysis._find_binding(scope, reference.items[0])
    )
    if root is None:
        raise CompilationError(
            "source component object is unresolved: " + str(reference.items[0])
        )

    indices = tuple(list_children(reference.items[1]))
    if (
        root.rank < 1
        or len(indices) != root.rank
        or any(kind_of(item) == "Subscript_Triplet" for item in indices)
    ):
        raise CompilationError(
            "source component needs one element of an array of derived type: "
            + str(node)
        )

    if (
        root.attributes & (_UNSTEADY | {"optional"})
        or "pointer" in root.attributes
        and not selector
    ):
        raise CompilationError(
            "source component object association or lifetime is uncertain: "
            + root.root
        )

    field_binding, field_scope = bind_component(
        analysis,
        root.declaring_scope or scope,
        root,
        str(member).lower(),
        node,
        consumer_scope=scope,
    )
    numeric = (field_binding.dtype, field_binding.kind)
    vector = (
        field_binding.rank == 1
        and numeric in NUMERIC_TYPES
        and len(selected) <= 1
        and not any(kind_of(item) == "Subscript_Triplet" for item in selected)
    )
    if not vector and (
        field_binding.rank
        or selected
        or numeric not in NUMERIC_TYPES | {("logical", DEFAULT_KIND)}
    ):
        raise CompilationError(
            "an element field needs a REAL, default INTEGER or default LOGICAL "
            "component that is a scalar or, but for LOGICAL, a vector: "
            + str(node)
        )

    # A vector field has its own axis ahead of the objects': every element of
    # it, or the one selected.
    own = (
        (
            field_binding.lower_bounds,
            field_binding.lower_bound_nodes,
            field_binding.shape_nodes,
        )
        if vector
        else ((), (), ())
    )
    attributes = (field_binding.attributes | {"element_field"}) - {
        "allocatable"
    }
    if vector:
        attributes = attributes | {"vector_field"}
    binding = replace(
        field_binding,
        name=root.name + "%" + str(member).lower(),
        rank=root.rank + len(own[0]),
        attributes=frozenset(attributes),
        lower_bounds=(*own[0], *root.lower_bounds),
        lower_bound_nodes=(*own[1], *root.lower_bound_nodes),
        shape_nodes=(*own[2], *root.shape_nodes),
    )
    binding.component_object = root
    if vector and not selected:
        upper = field_scope.evaluate_constant(
            field_binding.shape_nodes[0].items[1]
        )
        selected = (
            parse_alone(
                Fortran2003.Subscript_Triplet,
                f"{field_binding.lower_bounds[0]}:{upper}",
            ),
        )
    return ComponentAccess(
        binding, root, node, (str(member).lower(),), (*selected, *indices)
    )


def find_component_access(
    analysis: SourceEffects,
    scope: Scope,
    node: Base,
    *,
    host_pointer: bool = False,
) -> ComponentAccess | None:
    """
    Find what a component reference accesses.

    A component reference is a ``Data_Ref``, such as ``object%field``. Returns
    None for any other node, and raises ``CompilationError`` for a component
    reference that cannot be followed.
    """
    if kind_of(node) != "Data_Ref":
        return None
    return _read_component_access(
        analysis, scope, node, host_pointer=host_pointer
    )


def _read_component_access(
    analysis: SourceEffects,
    scope: Scope,
    node: Base,
    *,
    host_pointer: bool = False,
) -> ComponentAccess:
    """Read what a ``Data_Ref`` accesses."""
    parts = tuple(node.items)
    if analysis._native_metadata and parts and kind_of(parts[0]) == "Part_Ref":
        return _read_native_element(analysis, scope, node)

    # An **Element field**, or the **List** of a table element, is bound as one
    # array.
    if (
        len(parts) in {2, 3}
        and all(kind_of(part) == "Part_Ref" for part in parts[:-1])
        and kind_of(parts[-1]) in {"Name", "Part_Ref"}
        and all(kind_of(part.items[0]) == "Name" for part in parts[:-1])
    ):
        if len(parts) == 2 and kind_of(parts[1]) == "Name":
            # ``table(i, j)%list``, named whole to ask for its size, where the
            # component is such a list.
            try:
                whole = _bind_list(
                    analysis, scope, parts[0], str(parts[1]).lower()
                )
            except CompilationError:
                whole = None
            if whole is not None:
                return ComponentAccess(
                    whole, whole, node, (str(parts[1]).lower(),)
                )
        return _read_element_field(analysis, scope, node)

    if len(parts) < 2 or kind_of(parts[0]) != "Name":
        raise CompilationError(
            "source component needs one scalar variable object: " + str(node)
        )

    root = analysis._find_binding(scope, parts[0])
    if root is None:
        raise CompilationError(
            "source component object is unresolved: " + str(parts[0])
        )

    if root.rank or root.attributes & _UNCERTAIN:
        raise CompilationError(
            "source component object association or lifetime is uncertain: "
            + root.root
        )

    # USE may import only the object, with several renamed re-exports.
    # Its declared type need not be visible (and can be shadowed) at the use
    # site.
    # Resolve the type in the original declaration's scope, while retaining the
    # consumer scope for private-component access checks.
    path: list[str]
    indices: tuple[Base, ...]
    current, defining_scope, path, indices = (
        root,
        root.declaring_scope or scope,
        [],
        (),
    )
    for index, part in enumerate(parts[1:], 1):
        if current.rank:
            raise CompilationError(
                "array-valued derived component needs an explicit element mapping"
            )

        if kind_of(part) == "Name":
            member = str(part).lower()
        elif kind_of(part) == "Part_Ref" and index == len(parts) - 1:
            member = str(part.items[0]).lower()
            indices = tuple(list_children(part.items[1]))
        else:
            raise CompilationError(
                "source component selector needs a fixed field path: "
                + str(node)
            )

        # The last component may be an allocatable array, bound as an array of
        # its own.
        current, defining_scope = bind_component(
            analysis,
            defining_scope,
            current,
            member,
            node,
            consumer_scope=scope,
            allocated=index == len(parts) - 1,
            host_pointer=host_pointer,
        )
        path.append(member)

    if indices and (not current.rank or len(indices) != current.rank):
        raise CompilationError(
            "source component subscript rank differs from its declaration"
        )

    current.name = "%".join(
        str(part.items[0] if kind_of(part) == "Part_Ref" else part).lower()
        for part in parts
    )
    return ComponentAccess(
        current,
        getattr(root, "component_object", root),
        node,
        tuple(path),
        indices,
    )


def _read_native_element(
    analysis: SourceEffects, scope: Scope, node: Base
) -> ComponentAccess:
    """
    Read what ``objects(i)%field`` accesses: one fixed scalar field of an
    element of an original native array of derived type.

    Such objects never become numerical GPU captures. A consumer must reserve
    their original storage range with the scoped runtime before native
    execution, so an alias of an already managed numerical buffer closes
    ownership safely.
    """
    parts = tuple(node.items)
    if (
        len(parts) != 2
        or kind_of(parts[0]) != "Part_Ref"
        or kind_of(parts[1]) != "Name"
    ):
        raise CompilationError(
            "native metadata requires an array element and one fixed scalar field"
        )

    base, subscripts = parts[0].items
    root = analysis._find_binding(scope, base)
    if (
        root is None
        or not root.rank
        or not root.dtype.startswith("type(")
        or root.attributes & {"pointer", "optional", "asynchronous", "value"}
    ):
        raise CompilationError(
            "native metadata requires an original nonpolymorphic array descriptor"
        )

    indices = tuple(list_children(subscripts))
    if len(indices) != root.rank or any(
        kind_of(index) == "Subscript_Triplet" for index in indices
    ):
        raise CompilationError(
            "native metadata requires complete scalar element coordinates"
        )

    # The selected scalar retains its declaring type and visibility checks.
    # Allocation lifetime belongs to the original array object, never to a
    # synthetic scalar field or a packed numerical capture.
    element = copy(root)
    (
        element.rank,
        element.shape_nodes,
        element.lower_bounds,
        element.lower_bound_nodes,
    ) = 0, (), (), ()
    member = str(parts[1]).lower()
    binding, _ = bind_component(
        analysis,
        root.declaring_scope or scope,
        element,
        member,
        node,
        consumer_scope=scope,
    )
    if binding.rank or binding.dtype not in PLAIN_TYPES:
        raise CompilationError(
            "native metadata field requires fixed scalar numeric storage"
        )

    binding.component_object = root
    binding.name = str(node).lower()
    return ComponentAccess(binding, root, node, (member,), indices)


def resolve_binding(
    analysis: SourceEffects, scope: Scope, node: Base
) -> Binding | None:
    """
    Resolve a component reference to the binding of the component.

    Returns None for a node that is no component reference.
    """
    access = find_component_access(analysis, scope, node)
    return access.binding if access is not None else None


@overload
def find_source_scope(
    analysis: SourceEffects, node: NodeOrSequence, default: Scope
) -> Scope: ...
@overload
def find_source_scope(
    analysis: SourceEffects, node: NodeOrSequence, default: None = None
) -> Scope | None: ...
def find_source_scope(
    analysis: SourceEffects,
    node: NodeOrSequence,
    default: Scope | None = None,
) -> Scope | None:
    """
    Find the scope that a node of a routine, or a tuple or list of such nodes,
    stands in.

    It is that of the innermost construct around the node whose names it sees
    (see ``resolver.list_constructs_at``), or the routine's. Returns
    ``default`` for a node that stands in no routine of the sources, such as
    one that was parsed on its own.
    """
    if not isinstance(node, Base):
        return next(
            (
                scope
                for item in node
                if isinstance(item, (Base, tuple, list))
                and (scope := find_source_scope(analysis, item)) is not None
            ),
            default,
        )

    below = node
    for above in walk_ancestors(node):
        # An interface body sees no name of the routine around it.
        if kind_of(above) == "Interface_Block":
            break

        scope = analysis.scopes_by_node.get(id(above))
        if scope is not None and not opens_naming_construct(below):
            return scope
        below = above
    return default


class _ConstructScopes:
    """
    Builds the scopes of the constructs of a **Routine** that give names a
    meaning of their own.
    """

    def __init__(self, analysis: SourceEffects, routine: Routine):
        self.analysis, self.routine = analysis, routine

    def visit(self, node: Base, scope: Scope, path: tuple[int, ...]) -> None:
        """
        Build the scopes of the constructs in ``node``, which ``scope`` holds.

        ``path`` is where ``node`` is in the routine's execution part.
        """
        kind = kind_of(node)
        if kind in NAMING_CONSTRUCTS:
            scope = (
                self.build_block_scope(node, scope, path)
                if kind == "Block_Construct"
                else self.build_association_scope(
                    node, get_association_header(node), scope, path
                )
            )
            self.analysis.scopes_by_node[id(node)] = scope
        for index, item in enumerate(list_children(node)):
            # A statement holds no construct.
            if isinstance(item, BlockBase):
                self.visit(item, scope, (*path, index))

    def build_block_scope(
        self, node: Base, scope: Scope, path: tuple[int, ...]
    ) -> Scope:
        """
        Build the scope of a BLOCK construct, with what its specification part
        declares.
        """
        child = Scope(scope.module, scope.path, node, scope)
        child.qualified = (
            self.routine.qualified + "$block:" + ".".join(map(str, path))
        )
        child.issues = self.analysis._read_specification(
            child, qualified=child.qualified
        )
        return child

    def build_association_scope(
        self, node: Base, header: Base, scope: Scope, path: tuple[int, ...]
    ) -> Scope:
        """
        Build the scope of ASSOCIATE or SELECT TYPE.

        In ``associate (w => object%width)`` the alias ``w`` is bound to the
        component ``object%width``. In ``select type (shape)`` the variable
        keeps its binding.

        Where a selector is not a scalar variable that can be followed, no
        alias is bound. Inside the construct each then resolves to nothing, so
        a statement that names it is not taken to name what the enclosing
        scope calls so.
        """
        child = Scope(scope.module, scope.path, node, scope, kinds=scope.kinds)
        child.qualified = (
            self.routine.qualified + "$associate:" + ".".join(map(str, path))
        )
        associations = list_associations(header)
        if kind_of(header) == "Select_Type_Stmt":
            ((name, selector),) = associations
            if name is selector:
                binding = self.analysis._find_binding(scope, name)
                if binding is not None:
                    child.bindings[binding.name] = binding
                return child

        try:
            for name, selector in associations:
                alias = str(name).lower()
                binding = self.resolve_selector(scope, selector)
                if alias in child.bindings:
                    raise CompilationError(
                        "duplicate source ASSOCIATE alias: " + alias
                    )

                projected = copy(binding)
                projected.name = alias
                child.bindings[alias] = projected
        except CompilationError:
            child.bindings = {}
        return child

    def resolve_selector(self, scope: Scope, selector: Base) -> Binding:
        """
        Resolve the selector of an association to the scalar variable it is.

        Raises ``CompilationError`` for any other selector.
        """
        if kind_of(selector) == "Name":
            binding = self.analysis._find_binding(scope, selector)
            if binding is None:
                raise CompilationError(
                    "source ASSOCIATE selector is unresolved"
                )

            access = ComponentAccess(
                binding, getattr(binding, "component_object", binding), selector
            )
        elif kind_of(selector) == "Data_Ref":
            access = _read_component_access(self.analysis, scope, selector)
        else:
            raise CompilationError(
                "source ASSOCIATE requires an original scalar variable selector"
            )

        binding = access.binding
        if access.indices or binding.rank or binding.attributes & _UNCERTAIN:
            raise CompilationError(
                "source ASSOCIATE selector association or bounds are unsupported"
            )
        return binding


def register_associates(analysis: SourceEffects, routine: Routine) -> None:
    """
    Build the scopes of the constructs of a Routine that give names a meaning
    of their own.
    """
    if routine.execution is not None:
        _ConstructScopes(analysis, routine).visit(
            routine.execution, routine.scope, ()
        )


def find_references(
    analysis: SourceEffects, scope: Scope, node: NodeOrSequence | None
) -> Iterator[tuple[Binding, Base]]:
    """
    Yield each variable that a tree, or a tuple or list of one, references,
    with the node that references it.

    A reference is yielded whole: ``a%b(i)`` yields the binding of the
    component ``a%b`` and then that of ``i``, since field names are never
    variable names. A name that means no variable yields nothing, and an absent
    node has no references. A component reference that cannot be followed
    raises ``CompilationError``.
    """
    if node is None:
        return

    yield from _list_references(
        analysis, find_source_scope(analysis, node, scope), node
    )


def _list_references(
    analysis: SourceEffects, scope: Scope, node: NodeOrSequence
) -> Iterator[tuple[Binding, Base]]:
    """Yield the references in a tree that stands in ``scope``."""
    if isinstance(node, Base):
        kind = kind_of(node)
        if kind == "Data_Ref":
            access = _read_component_access(analysis, scope, node)
            yield access.binding, node
            for index in access.indices:
                yield from _list_references(analysis, scope, index)
            return

        if kind in {"Name", "Part_Ref"}:
            base = node.items[0] if kind == "Part_Ref" else node
            binding = analysis._find_binding(scope, base)
            if binding is not None:
                yield binding, node
            if kind == "Part_Ref":
                for index in list_children(node.items[1]):
                    yield from _list_references(analysis, scope, index)
            return

        if kind in KEYWORD_ARGUMENTS:
            yield from _list_references(analysis, scope, node.items[1])
            return

    gives_names = isinstance(node, Base) and kind_of(node) in NAMING_CONSTRUCTS
    for child in list_children(node):
        if isinstance(child, (Base, tuple, list)) or hasattr(child, "content"):
            yield from _list_references(
                analysis,
                find_source_scope(analysis, child, scope)
                if gives_names
                else scope,
                child,
            )


class NamedArray(NamedTuple):
    """A name in a statement and the array that it is."""

    name: Fortran2003.Name
    binding: Binding


def list_named_arrays(
    analysis: SourceEffects, routine: Routine, node: Base
) -> Iterator[NamedArray]:
    """
    List the names in ``node`` that are arrays the routine can name.

    The names of ``collect_other_names`` are left out: ``t`` is no array in
    ``b%t`` and in ``twice(t=1)``.
    """
    others = collect_other_names(node)
    for name in walk_nodes(node, Fortran2003.Name):
        if id(name) in others:
            continue

        binding = analysis._find_binding(routine.scope, name)
        if binding is not None and binding.rank:
            yield NamedArray(name, binding)
