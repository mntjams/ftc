"""
Original-source identities for fixed fields and lexical ASSOCIATE aliases.

This provider never replaces source declarations or evaluates selectors.  A
numeric leaf identifies storage in its original object; unsupported siblings do
not change the proof for that leaf.  Array-valued objects, dynamic components
and expression selectors deliberately retain an explicit source boundary.
"""

from __future__ import annotations

import re
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Sequence,
)
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.kind_imports import KindImports
from compiler.frontend.kinds import NUMERIC_TYPES, PLAIN_TYPES
from compiler.frontend.source_scopes import (
    Binding,
    Component,
    ComponentSchema,
    Routine,
    Scope,
    evaluate_kinds,
)
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    KEYWORD_ARGUMENTS,
    NodeOrSequence,
    find_entity_initializer,
    find_part,
    get_argument_list,
    get_association_header,
    get_designator,
    get_extended_type,
    get_intrinsic_type_spec,
    kind_of,
    list_associations,
    list_children,
    list_declared_names,
    list_reference_parts,
    list_type_parameters,
    parse_alone,
    walk_variable_names,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.integers import fits_integer
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND

if TYPE_CHECKING:
    from compiler.frontend.source_effects import SourceEffects

__all__ = [
    "ComponentAccess",
    "ComponentSchema",
    "Member",
    "bind_component",
    "check_component_visible",
    "find_assumed_rank_reference",
    "find_assumed_rank_scope",
    "find_component_access",
    "find_declaring_schema",
    "find_declaring_type",
    "find_element_array",
    "find_member",
    "find_references",
    "find_source_scope",
    "holds_unlisted_array",
    "is_fixed_index",
    "is_owned_array",
    "list_array_components",
    "list_type_hierarchy",
    "may_call_component_assignment",
    "register_associates",
    "register_types",
    "resolve_binding",
    "select_element",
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
_UNSTEADY = frozenset({"volatile", "asynchronous"})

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


def may_hold_allocations(
    analysis: SourceEffects, scope: Scope, dtype: str
) -> bool:
    """
    Tell whether an object, or one that it holds, may have an ALLOCATABLE
    component.
    """
    resolve = analysis.derived_types.resolve
    pending = [(scope, dtype)]
    seen: set[int] = set()
    while pending:
        scope, dtype = pending.pop()
        derived = _DERIVED.fullmatch(dtype.lower())
        if derived is None:
            continue
        schema = resolve(scope, derived[2])
        if schema is None or schema.reason or derived[1] == "class":
            return True
        for current in list_type_hierarchy(schema, resolve):
            if id(current.node) in seen:
                break
            seen.add(id(current.node))
            for member in current.members.values():
                if "allocatable" in member.flags:
                    return True
                if "pointer" not in member.flags:
                    pending.append((current.scope, str(member.dtype)))
    return False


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


def may_call_component_assignment(
    analysis: SourceEffects, schema: ComponentSchema
) -> bool:
    """Check for assignment bindings of components within a whole object."""
    owners = analysis.assignment_owners
    if not owners:
        return False

    resolve = analysis.derived_types.resolve
    pending = list(list_type_hierarchy(schema, resolve))

    # Intrinsic assignment also assigns the implicit parent component.
    if any(
        parent is not schema and id(parent.node) in owners for parent in pending
    ):
        return True

    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current.node) in seen:
            continue
        seen.add(id(current.node))
        for component in current.members.values():
            name = _read_typename(component.dtype)
            if name is None or "pointer" in component.flags:
                continue
            nested = resolve(current.scope, name)
            if nested is None:
                return True
            for ancestor in list_type_hierarchy(nested, resolve):
                if id(ancestor.node) in owners:
                    return True
                pending.append(ancestor)
    return False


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


def _find_declaration(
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
    found = _find_declaration(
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
    found = _find_declaration(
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


def is_parent_component(
    analysis: SourceEffects, scope: Scope, dtype: str, member: str
) -> bool:
    """Tell whether a component is all that an object inherits: ``ext%base``."""
    found = _find_declaration(
        analysis, scope, _read_typename(dtype) or _read_classname(dtype), member
    )
    return found is not None and found.component is None


def follow_members(
    analysis: SourceEffects,
    owner: Binding,
    scope: Scope,
    names: Iterable[str],
) -> Iterator[Member | None]:
    """
    Find the components that ``owner%first%second`` goes through, in turn.

    None, and nothing after it, where the sources do not say.
    """
    dtype, scope = owner.dtype, owner.declaring_scope or scope
    for name in names:
        member = find_member(analysis, scope, dtype, name)
        yield member
        if member is None:
            return
        dtype, scope = member.dtype, member.scope


def names_several_objects(
    analysis: SourceEffects,
    scope: Scope,
    owner: Binding,
    parts: Sequence[Base],
) -> bool:
    """
    Tell whether a component reference names one component of several objects,
    as ``cells%x`` and ``cells(1:n)%x`` do for an array ``cells``.

    ``parts`` are the parts of the reference to ``owner`` or its component.
    """
    names = [
        str(
            get_designator(part) if kind_of(part) == "Part_Ref" else part
        ).lower()
        for part in parts[1:-1]
    ]
    ranks = [
        owner.rank,
        *(
            member.rank if member is not None else 0
            for member in follow_members(analysis, owner, scope, names)
        ),
    ]
    return any(
        rank
        and (
            kind_of(part) == "Name"
            or any(kind_of(item) == "Subscript_Triplet" for item in walk(part))
        )
        for part, rank in zip(parts[:-1], ranks, strict=False)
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

    found = _find_declaration(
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


def check_component_visible(
    analysis: SourceEffects, scope: Scope, component: Binding
) -> None:
    """
    Check that a scope can name a component, such as ``phi(1)%arr``.

    Raises an error where ``arr`` or its type is private and the scope is
    outside the module that defines the type.
    """
    owner = component.component_object
    member = component.root.rsplit("%", 1)[1]
    found = _find_declaration(
        analysis,
        owner.declaring_scope or scope,
        _read_typename(owner.dtype) or _read_classname(owner.dtype),
        member,
    )
    if (
        found is None
        or found.component is None
        or found.schema.hides(found.component, scope)
    ):
        raise CompilationError(
            "source component is private in its defining module: " + member
        )


def is_owned_array(binding: Binding) -> bool:
    """Tell whether a binding is an **Owned array**, such as ``phi(l)%arr``."""
    return bool(binding.owner_subscripts)


def is_fixed_index(analysis: SourceEffects, scope: Scope, index: Base) -> bool:
    """
    Tell whether a subscript keeps its value until a statement assigns it.

    An integer literal does, and so does a scalar such as ``l`` that is no
    pointer, volatile, asynchronous or possibly absent. A TARGET counts too:
    a caller whose statements may write through a pointer has to rule it out.
    """
    if kind_of(index) == "Int_Literal_Constant":
        return True
    if kind_of(index) != "Name":
        return False

    binding = analysis._find_binding(scope, index)
    return (
        binding is not None
        and not binding.rank
        and not binding.attributes & _UNCERTAIN
    )


def select_element(objects: Binding, element: Base) -> Binding:
    """
    Bind one element of an array of objects, or the target of a pointer.

    The subscripts become part of its names. For ``phi(l)`` and the binding of
    ``phi`` in the module ``levels``, the resource is ``levels::phi(l)``.
    """
    name = str(element).lower()
    base = (
        get_designator(element) if kind_of(element) == "Part_Ref" else element
    )
    return replace(
        objects,
        name=name,
        root=objects.root + name[len(str(base)) :],
        rank=0,
        attributes=objects.attributes - {"pointer", "allocatable", "optional"},
    )


class ElementArray(NamedTuple):
    """An allocatable array of numbers that an element of ``objects`` holds."""

    objects: Binding

    # The name of the component, in lower case.
    member: str


def find_element_array(
    analysis: SourceEffects, scope: Scope, node: Base
) -> ElementArray | None:
    """
    Find the array component that ``phi(l + 1)%arr(i, j)`` names, whatever
    selects the element.

    None for a reference of any other form or to a component of any other kind.
    """
    parts = list_reference_parts(node) if kind_of(node) == "Data_Ref" else []
    if len(parts) != 2 or kind_of(parts[0]) != "Part_Ref":
        return None

    element, last = parts
    objects = analysis._find_binding(scope, get_designator(element))
    if objects is None or not objects.rank:
        return None

    member = str(
        get_designator(last) if kind_of(last) == "Part_Ref" else last
    ).lower()
    declared = find_member(
        analysis, objects.declaring_scope or scope, objects.dtype, member
    )
    if (
        declared is None
        or "allocatable" not in declared.flags
        or not declared.rank
        or _DERIVED.fullmatch(declared.dtype)
    ):
        return None
    return ElementArray(objects, member)


def _read_owned_array(
    analysis: SourceEffects, scope: Scope, node: Base
) -> ComponentAccess | None:
    """
    Read what ``phi(l)%arr(i, j)`` accesses, where ``arr`` is an **Owned
    array**.

    It is bound like the array of a scalar object, with its own rank and
    bounds. The subscripts of ``phi`` are part of the binding's names and its
    ``owner_subscripts``: consumers see to it that ``l`` stays as it is and
    that ``phi`` has the element.

    Returns None for a component of any other kind.
    """
    found = find_element_array(analysis, scope, node)
    if found is None:
        return None

    objects, member = found
    element, last = list_reference_parts(node)
    defining = objects.declaring_scope or scope

    # Only named statements free or change the arrays of a module's variable.
    # A caller may free those of a dummy argument, and hand it over twice.
    # A pointer may name those of a TARGET where host code reads them.
    if objects.attributes & (_UNSTEADY | {"pointer", "target"}) or not any(
        objects.declaring_scope is module
        for module in analysis.modules.values()
    ):
        raise CompilationError(
            "source component object association or lifetime is uncertain: "
            + objects.root
        )

    # The elements of a CLASS table may hold more than their declared type says,
    # and SELECT TYPE gives the table's name to an object without a lifetime of
    # its own.
    if _read_typename(objects.dtype) is None:
        raise CompilationError(
            "source component type is unavailable or ambiguous: "
            + str(objects.dtype)
        )

    # A write to an array of the Entry may change a TARGET too.
    subscripts = list_children(get_argument_list(element))
    if (
        len(subscripts) != objects.rank
        or not all(is_fixed_index(analysis, scope, item) for item in subscripts)
        or any(
            "target" in index.attributes
            for index, _ in find_references(analysis, scope, subscripts)
        )
    ):
        raise CompilationError(
            "an owned array needs an owner selected by plain scalars or "
            "integer literals: " + str(node)
        )

    owner = select_element(objects, element)
    binding, _ = bind_component(
        analysis,
        defining,
        owner,
        member,
        node,
        consumer_scope=scope,
        allocated=True,
    )
    binding.name = f"{owner.name}%{member}"
    binding.component_object = objects
    binding.owner_subscripts = tuple(str(item).lower() for item in subscripts)

    indices = (
        tuple(list_children(get_argument_list(last)))
        if kind_of(last) == "Part_Ref"
        else ()
    )
    if indices and len(indices) != binding.rank:
        raise CompilationError(
            "source component subscript rank differs from its declaration"
        )

    return ComponentAccess(
        binding, replace(objects, rank=0), node, (member,), indices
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

    # An **Element field**, the **List** of a table element or an **Owned
    # array** is bound as one array.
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

        if len(parts) == 2:
            owned = _read_owned_array(analysis, scope, node)
            if owned is not None:
                return owned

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
        or root.attributes
        & {"pointer", "optional", "volatile", "asynchronous", "value"}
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
    Find the scope that a node of a routine's execution part, or a tuple or
    list of such nodes, stands in.

    Use the innermost BLOCK or association scope around the node,
    or the routine itself. Returns ``default`` for a node that
    ``register_associates`` has not indexed.
    """
    registered = analysis._source_scopes.get(id(node))
    return registered if registered is not None else default


def find_assumed_rank_scope(
    analysis: SourceEffects,
    scope: Scope,
    name: Base,
) -> Scope | None:
    """Resolve a variable name to its assumed-rank Dummy or associate scope."""
    local = find_source_scope(analysis, name, scope)
    return analysis.assumed_rank.resolve(local, str(name).lower())


def find_assumed_rank_reference(
    analysis: SourceEffects, scope: Scope, node: Base
) -> Base | None:
    """Find the first reference to an assumed-rank Dummy or its associate."""
    if not scope.has_assumed_rank():
        return None

    for item in walk_variable_names(node):
        if find_assumed_rank_scope(analysis, scope, item) is not None:
            return item
    return None


class _ConstructScopes:
    """
    Give each statement the scope of its enclosing construct or Routine.
    """

    def __init__(self, analysis: SourceEffects, routine: Routine):
        self.analysis, self.routine = analysis, routine

    def visit(
        self, node: NodeOrSequence, scope: Scope, path: tuple[int, ...]
    ) -> None:
        """
        Index a tree, or a tuple or list of one, that stands in a scope.

        ``path`` is where the tree is in the routine's execution part.
        """
        self.analysis._source_scopes[id(node)] = scope
        if isinstance(node, Base) and kind_of(node) == "Block_Construct":
            child = self.build_block_scope(node, scope, path)
            entered = False
            for index, item in enumerate(list_children(node)):
                if kind_of(item) == "Block_Stmt":
                    self.visit(item, scope, (*path, index))
                    entered = True
                else:
                    self.visit(
                        item, child if entered else scope, (*path, index)
                    )
        elif (
            isinstance(node, Base)
            and kind_of(node) in ASSOCIATION_HEADERS
            and (
                kind_of(node) != "Select_Type_Construct"
                or scope.has_assumed_rank()
            )
        ):
            header = get_association_header(node)
            child = self.build_association_scope(node, header, scope, path)
            for index, item in enumerate(list_children(node)):
                # Selector expressions execute in the enclosing scope.
                self.visit(
                    item, scope if item is header else child, (*path, index)
                )
        else:
            for index, child in enumerate(list_children(node)):
                if isinstance(child, (Base, tuple, list)) or hasattr(
                    child, "content"
                ):
                    self.visit(child, scope, (*path, index))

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
        start = len(self.analysis.kind_expressions)
        child.issues = self.analysis._read_specification(
            child, qualified=child.qualified
        )
        KindImports(self.analysis).import_into(child)
        evaluate_kinds(self.analysis.kind_expressions[start:])
        return child

    def build_association_scope(
        self, node: Base, header: Base, scope: Scope, path: tuple[int, ...]
    ) -> Scope:
        """
        Build the scope of ASSOCIATE, SELECT RANK or SELECT TYPE.

        A rank associate keeps the selector's assumed-rank dependency.

        In ``associate (w => object%width)`` the alias ``w`` is bound to the
        component ``object%width``.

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
        if kind_of(header) == "Select_Rank_Stmt":
            child.assumed_rank.update(
                str(item.name).lower() for item in associations
            )
            return child

        if kind_of(header) == "Associate_Stmt":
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
            else:
                return child

        # A type guard can introduce an alias for the rank associate or
        # hide it with an unrelated name.
        child.hidden = {str(item.name).lower() for item in associations}

        # Sections and expressions such as w => +v still depend on the
        # rank associate v even when no fixed-rank binding follows it.
        for name, selector in associations:
            if (
                find_assumed_rank_reference(self.analysis, scope, selector)
                is not None
            ):
                child.assumed_rank.add(str(name).lower())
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
    Index BLOCK and association scopes of a Routine.

    SELECT TYPE stays on the host and needs a scope only for tracking
    assumed-rank dependencies.

    The aliases of an ASSOCIATE with a selector that is not a plain scalar
    variable are bound to nothing.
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

    scope = find_source_scope(analysis, node, scope)
    if isinstance(node, Base):
        kind = kind_of(node)
        if kind == "Data_Ref":
            access = _read_component_access(analysis, scope, node)
            yield access.binding, node
            for index in access.indices:
                yield from find_references(analysis, scope, index)
            return

        if kind in {"Name", "Part_Ref"}:
            base = node.items[0] if kind == "Part_Ref" else node
            binding = analysis._find_binding(scope, base)
            if binding is not None:
                yield binding, node
            if kind == "Part_Ref":
                for index in list_children(node.items[1]):
                    yield from find_references(analysis, scope, index)
            return

        if kind in KEYWORD_ARGUMENTS:
            yield from find_references(analysis, scope, node.items[1])
            return

    for child in list_children(node):
        if isinstance(child, (Base, tuple, list)) or hasattr(child, "content"):
            yield from find_references(analysis, scope, child)
