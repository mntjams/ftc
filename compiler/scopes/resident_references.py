"""
Which arrays a reference of host code names.

**Host access** asks the domain for an array by its name. It can name a
variable that is an array, an array component of one object such as ``flow%u``,
and an **Element field** such as ``points%flux``. What a reference reaches in
any other way, through a pointer, an allocatable object or the element of a
component, counts by the types on its way: ``point%flux`` for
``box%points(k)%flux``. Whether an Entry keeps such a field, under whatever
name, decides whether the host needs all values back.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from typing import Literal, NamedTuple

from fparser.two.Fortran2003 import Data_Ref
from fparser.two.utils import Base

from compiler.frontend.resolver import Declared, Origins
from compiler.frontend.syntax import (
    get_designator,
    get_parent,
    kind_of,
    list_reference_parts,
    parse_alone,
    unwrap_substring,
)
from compiler.scopes.numerical import find_known_access
from compiler.scopes.resident_calls import (
    find_expression_call,
    list_scope_nodes,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.associate_names import (
    find_leading_name,
    follow_name,
    follow_selectors,
)
from compiler.source_analysis.component_bindings import (
    ComponentAccess,
    find_component_declaration,
    find_source_scope,
    list_array_components,
    list_type_hierarchy,
)
from compiler.source_analysis.names import is_interoperable_pointer
from compiler.source_analysis.source_effects import Binding, Routine, Scope
from compiler.source_analysis.source_scopes import ComponentSchema
from compiler.source_analysis.syntax_queries import (
    ABSENT,
    DERIVED_TYPE,
    read_resource_owner,
)

# The types of a component that an Entry can keep.
_NUMERIC = re.compile(r"(real|integer|logical|double)")

# The type of an object that can hold anything.
ANY_TYPE = "class(*)"

# The runtime's modules, whose variables direct clients of the runtime use.
_RUNTIME_MODULES = frozenset(
    {"fort_resident_application", "fort_resident_domain", "fort_scoped_memory"}
)

# What a component reference can end in that is no component.
_PROPERTIES = frozenset({"re", "im", "kind", "len"})


class TypeFields(NamedTuple):
    """
    The numeric components that an object of a type holds, at any depth, by
    the types of their objects (see ``write_field_origin``).
    """

    # Scalar components that stand in the object itself.
    scalars: frozenset[str] = frozenset()

    # Array components of the object itself and of its component objects, each
    # as often as the object has it: two component objects can have one type.
    each_array: tuple[str, ...] = ()

    # Those of what stands in an allocatable or array-valued component.
    inner: frozenset[str] = frozenset()

    # Whether the object has pointers, whose targets may be anything.
    points: bool = False

    # Whether a part of the type is not shown by the sources.
    unknown: bool = False

    @property
    def arrays(self) -> frozenset[str]:
        """The names of ``each_array``."""
        return frozenset(self.each_array)


class FieldUse(NamedTuple):
    """
    Components that host code reaches in ways that no name of an array tells of,
    by the types of their objects (see ``write_field_origin``).
    """

    # Those reached through a pointer, an allocatable object or the elements of
    # a component, or that the object holds under no name.
    inside: frozenset[str] = frozenset()

    # Arrays in the elements of an array that has a name, such as ``w`` of
    # ``cells(k)%w``: an Entry may keep one of them as an array of its own.
    apart: frozenset[str] = frozenset()

    # Components of an object that may be an element of an array: an Entry may
    # keep them for all elements at once.
    spread: frozenset[str] = frozenset()

    def join(self, other: FieldUse) -> FieldUse:
        """Add what other code reaches."""
        return FieldUse(
            self.inside | other.inside,
            self.apart | other.apart,
            self.spread | other.spread,
        )

    def make_record(self) -> dict[str, list[str]]:
        """Make the record of the kinds that are there."""
        return {
            kind: sorted(names)
            for kind, names in self._asdict().items()
            if names
        }


class Reference(NamedTuple):
    """What a reference names (see ``read_reference``)."""

    # Those that Host access can ask for, under the names it needs.
    arrays: tuple[Binding, ...] = ()

    # What it may reach beside them.
    fields: FieldUse = FieldUse()

    # The numeric component that it ends in, None for any other reference.
    origin: str | None = None

    # Whether it goes through a pointer at numbers, which may point at any
    # array, and whether that pointer is an array itself.
    points: bool = False
    points_at_array: bool = False

    # Whether an object that it names whole has pointers.
    holds_pointers: bool = False

    # Whether the sources do not show what it names.
    unknown: bool = False

    # Whether an associate name stands for the arrays, so that the statements
    # ahead of the construct may not know them by their own.
    renamed: bool = False

    # Whether EQUIVALENCE gives the variable the storage of another.
    shared: bool = False


def is_kept_type(dtype: str) -> bool:
    """
    Tell whether an Entry can keep an array of a type, or a part of one: no
    Entry keeps characters or complex numbers.
    """
    return bool(
        _NUMERIC.match(dtype.lower()) or DERIVED_TYPE.fullmatch(dtype.lower())
    )


def write_field_origin(schema: ComponentSchema, field: str) -> str:
    """
    Name a component by the type of its object, before any USE rename: ``u`` of
    a ``type(frame)``, which may inherit it, is ``frames::frame%u``.
    """
    return f"{_name_type(schema)}%{field}"


def _name_type(schema: ComponentSchema) -> str:
    """Name a type with its module, as ``frames::frame``."""
    return f"{schema.scope.module}::{schema.name}"


def list_type_families(facts: ExportFacts) -> dict[str, list[str]]:
    """
    List, for each type that extends another or is extended, the types that it
    extends and those that extend it, by their names with their modules.

    An object can go by any of these types, and so can its components.
    """
    found: dict[str, list[str]] = {}
    schemas = _index_schemas(facts)
    for defined in facts.get_call_model().routines.types:
        schema = schemas.get(id(defined.derived.definition))
        related = [
            _name_type(schemas[id(each.derived.definition)])
            for each in (*defined.list_chain(), *defined.list_family())
            if each is not defined and id(each.derived.definition) in schemas
        ]
        if schema is not None and related:
            found[_name_type(schema)] = sorted(set(related))
    return found


def has_attribute(
    facts: ExportFacts,
    binding: Binding,
    attribute: Literal["allocatable", "pointer", "target"],
) -> bool:
    """
    Tell whether a variable, or the object that holds it, has an attribute, also
    by a statement of its own.
    """
    owner = getattr(binding, "component_object", binding)
    if attribute in binding.attributes | owner.attributes:
        return True
    scope = owner.declaring_scope
    if scope is None or owner.root in facts.object_pointers:
        return False

    # A USE rename changes the local spelling only.
    declared = facts.get_call_model().modules.read_scope(scope.node)
    named = {
        "allocatable": declared.allocatables,
        "pointer": declared.pointers,
        "target": declared.targets,
    }[attribute]
    return read_resource_owner(owner.root) in named


def _find_schema(
    facts: ExportFacts, scope: Scope, dtype: str
) -> ComponentSchema | None:
    """Find the definition of a derived type, None where it is not shown."""
    named = DERIVED_TYPE.fullmatch(dtype.lower())
    schema = (
        facts.analysis.derived_types.resolve(scope, named[1]) if named else None
    )
    return None if schema is None or schema.reason else schema


def _holds_no_arrays(facts: ExportFacts, scope: Scope, dtype: str) -> bool:
    """
    Tell whether a type is a C address or the runtime's own descriptor, which
    the sources need not show.
    """
    named = DERIVED_TYPE.fullmatch(dtype.lower())
    if named is None:
        return False

    # The call model includes the runtime interface.
    # Publishing before device access would invalidate its handles.
    origins = facts.get_call_model().modules.resolver.find_origins(
        list_scope_nodes(scope), named[1], type_name=True
    )
    return is_interoperable_pointer(origins) or origins == Origins(
        (Declared("fort_scoped_memory", "fort_scope_access"),)
    )


def _is_of_runtime(facts: ExportFacts, scope: Scope, name: str) -> bool:
    """Tell whether a name can only come from the runtime's own modules."""
    origins = facts.analysis.resolver.find_origins(scope.list_nodes(), name)
    if origins is None or origins.intrinsic:
        return False
    holders = origins.outside | {found.module for found in origins.declared}
    return bool(holders) and holders <= _RUNTIME_MODULES


def read_type_fields(
    facts: ExportFacts, scope: Scope, dtype: str
) -> TypeFields:
    """
    Read what an object of a derived type holds.

    ``class(shape)`` also holds what each type that extends it adds.
    """
    if _holds_no_arrays(facts, scope, dtype):
        return TypeFields()

    schema = _find_schema(facts, scope, dtype)
    if schema is None:
        return TypeFields(unknown=True)

    found = _read_schema_fields(facts, schema)
    if dtype.startswith("class"):
        for extension in _list_extensions(facts, schema):
            more = _read_schema_fields(facts, extension)
            # Its components have no name through the declared type.
            found = found._replace(
                inner=found.inner | more.scalars | more.arrays | more.inner,
                points=found.points or more.points,
                unknown=found.unknown or more.unknown,
            )
    return found


def read_definition_fields(facts: ExportFacts, definition: Base) -> TypeFields:
    """Read what an object of the type with this definition holds."""
    schema = _index_schemas(facts).get(id(definition))
    return (
        TypeFields(unknown=True)
        if schema is None
        else _read_schema_fields(facts, schema)
    )


def _index_schemas(facts: ExportFacts) -> dict[int, ComponentSchema]:
    """Index the types of the sources by the identity of their definitions."""
    analysis = facts.analysis
    return facts.answers(
        "type definitions",
        (),
        lambda: {
            id(each.node): each
            for scope in (
                *analysis.modules.values(),
                *(routine.scope for routine in analysis.routines.values()),
            )
            for each in scope.component_types.values()
        },
    )


def _list_extensions(
    facts: ExportFacts, schema: ComponentSchema
) -> Iterator[ComponentSchema]:
    """List the types of the sources that extend a type, at any depth."""
    defined = facts.get_call_model().routines.types.get_type(schema.node)
    if defined is None:
        return

    schemas = _index_schemas(facts)
    for each in defined.list_family():
        found = schemas.get(id(each.derived.definition))
        if each is not defined and found is not None:
            yield found


def _read_schema_fields(
    facts: ExportFacts,
    schema: ComponentSchema,
    around: frozenset[int] = frozenset(),
) -> TypeFields:
    """Read the components of a type and of the types they have."""
    if not around:
        return facts.answers(
            "type fields",
            (schema.node,),
            lambda: _read_schema_fields(
                facts, schema, frozenset({id(schema.node)})
            ),
        )

    scalars: set[str] = set()
    arrays: list[str] = []
    inner: set[str] = set()
    points = unknown = False
    resolve = facts.analysis.derived_types.resolve
    for current in list_type_hierarchy(schema, resolve):
        if current.parent and resolve(current.scope, current.parent) is None:
            unknown = True
        for name, component in current.members.items():
            dtype = str(component.dtype).lower()
            pointer = "pointer" in component.flags
            if _NUMERIC.match(dtype):
                points = points or pointer
                origin = write_field_origin(schema, name)
                if component.axes or component.flags & ABSENT:
                    arrays.append(origin)
                else:
                    scalars.add(origin)
                continue

            if DERIVED_TYPE.fullmatch(dtype) is None or _holds_no_arrays(
                facts, current.scope, dtype
            ):
                # No Entry keeps characters or complex numbers.
                points = points or pointer
                continue
            if pointer:
                # A copy of the object copies no target.
                points = True
                continue

            part = _find_schema(facts, current.scope, dtype)
            if part is None:
                unknown = True
                continue
            if id(part.node) in around:
                continue

            nested = _read_schema_fields(facts, part, around | {id(part.node)})
            points = points or nested.points
            unknown = unknown or nested.unknown
            if component.axes or "allocatable" in component.flags:
                inner |= nested.scalars | nested.arrays | nested.inner
            else:
                scalars |= nested.scalars
                arrays += nested.each_array
                inner |= nested.inner
    return TypeFields(
        frozenset(scalars), tuple(arrays), frozenset(inner), points, unknown
    )


class _Step(NamedTuple):
    """One component on the way of a reference."""

    # Its name by the type that declares it, and its type.
    origin: str
    dtype: str
    scope: Scope

    flags: frozenset[str]
    axes: tuple[Base, ...]

    @property
    def rank(self) -> int:
        """The number of its dimensions."""
        return len(self.axes)


def _follow_path(
    facts: ExportFacts, scope: Scope, owner: Binding, parts: list[Base]
) -> list[_Step] | None:
    """
    Follow the components of a reference from the variable ``owner``.

    Returns None for one that its type does not show, as for a component that
    only the type in ``type is (big)`` has.
    """
    steps: list[_Step] = []
    dtype, scope = owner.dtype, owner.declaring_scope or scope
    for part in parts:
        name = str(find_leading_name(part)).lower()
        if name in _PROPERTIES and DERIVED_TYPE.fullmatch(dtype) is None:
            break

        named = DERIVED_TYPE.fullmatch(dtype)
        declared = find_component_declaration(
            facts.analysis, scope, named[1] if named else None, name
        )
        if declared is None:
            return None

        owning = _find_schema(facts, scope, dtype) or declared.schema
        dtype, scope = declared.read_dtype(), declared.schema.scope
        if declared.component is not None:
            steps.append(
                _Step(
                    write_field_origin(owning, name),
                    dtype,
                    scope,
                    declared.component.flags,
                    declared.component.axes,
                )
            )
    return steps


def _find_access(
    facts: ExportFacts, scope: Scope, reference: Base
) -> ComponentAccess | None:
    """
    Find the component that a reference names by a name of its own.

    An element, a section or all of an array of objects stands for the whole
    **Element field**: ``points(2:3)%flux`` and ``points%flux`` name what
    ``points(1)%flux`` does.
    """
    parts = list_reference_parts(reference)
    owner = facts.analysis._find_binding(scope, find_leading_name(parts[0]))
    if owner is not None and owner.rank and len(parts) == 2:
        ones = ", ".join("1" * owner.rank)
        reference = parse_alone(
            Data_Ref,
            f"{find_leading_name(parts[0])}({ones})"
            f" % {find_leading_name(parts[1])}",
        )
    return find_known_access(facts.analysis, scope, reference)


def read_reference(
    facts: ExportFacts, routine: Routine, reference: Base
) -> Reference:
    """
    Read which arrays a reference names where it stands.

    ``reference`` is a variable, an element, a section or a component of one.
    A name that is no variable of the sources names none. An associate name
    names what its selector does.
    """
    at = unwrap_substring(reference)
    reference = read_component_reference(at)
    if kind_of(reference) == "Intrinsic_Function_Reference":
        # fparser takes an element ``all(1)`` of an imported array for the
        # intrinsic function.
        reference = get_designator(reference)
    followed = follow_selectors(facts.analysis, routine, reference)
    if followed is not None:
        return _read_reference(
            facts, followed.scope, followed.reference
        )._replace(renamed=True)

    lead = find_leading_name(reference)
    if kind_of(lead) not in {"Name", "Intrinsic_Name"}:
        return Reference()
    selector = follow_name(facts.analysis, lead)
    if selector is not lead:
        # The value of a selector was read where the construct begins.
        return Reference(unknown=_may_hold_pointer(facts, routine, selector))

    scope = find_source_scope(facts.analysis, at, routine.scope)
    return _read_reference(facts, scope, reference)


def _may_hold_pointer(
    facts: ExportFacts, routine: Routine, selector: Base
) -> bool:
    """
    Tell whether the value of a selector may be a pointer, as the result of a
    function can be, or an object, which can hold one.
    """
    if facts.make_value_types(routine).read_type(selector).intrinsic is None:
        return True
    site = find_expression_call(facts, routine, selector)
    return (
        site is not None
        and not facts.get_call_model().routines.pointer_results.isdisjoint(
            site.list_source_targets()
        )
    )


def read_component_reference(value: Base) -> Base:
    """
    Read a component that fparser takes for a function pointer.

    It can do so with a keyword in ``f(d%x, n=1)`` or ``f(a=d%x)``. The
    reference keeps its place, where enclosing ASSOCIATE constructs are visible.
    """
    if kind_of(value) != "Proc_Component_Ref":
        return value
    reference = parse_alone(Data_Ref, str(value))
    reference.parent = get_parent(value)
    return reference


def _read_reference(
    facts: ExportFacts, scope: Scope, reference: Base
) -> Reference:
    """
    Read a reference that begins with a name of ``scope``.

    A whole USE of a module that no source holds may bring any name, and so
    hides what the scopes around it make the name.
    """
    lead = find_leading_name(reference)
    owner = facts.analysis.find_variable(scope, lead)
    if not isinstance(owner, Binding):
        return Reference(
            unknown=owner is not None
            and not _is_of_runtime(facts, scope, str(lead).lower())
        )
    return _read_named(facts, scope, reference, owner)._replace(
        shared=facts.shares_storage(owner)
    )


def _read_named(
    facts: ExportFacts, scope: Scope, reference: Base, owner: Binding
) -> Reference:
    """Read which arrays a reference to the variable ``owner`` names."""
    lead = find_leading_name(reference)
    named = rename_binding_as_written(owner, lead)
    if kind_of(reference) != "Data_Ref":
        return read_variable(facts, scope, named)

    access = _find_access(facts, scope, reference)
    if access is not None and "list" not in access.root_binding.attributes:
        found = access.binding
        origin = find_origin(facts, found)
        fields = frozenset({origin} if origin else ())
        if "element_field" in found.attributes:
            return Reference(
                (rename_field_as_written(found, lead),),
                FieldUse(apart=fields),
                origin,
            )
        if DERIVED_TYPE.fullmatch(found.dtype):
            return read_variable(facts, scope, found)
        if found.rank:
            return Reference(
                (_rename_component(found, owner, lead),),
                FieldUse(spread=fields)
                if may_be_element(facts, owner)
                else FieldUse(),
                origin,
            )

    _, *rest = list_reference_parts(reference)
    steps = _follow_path(facts, scope, owner, rest)
    if steps is None:
        declaring = owner.declaring_scope or scope
        shown = _holds_no_arrays(facts, declaring, owner.dtype)
        return Reference(unknown=not shown)
    if not steps:
        # ``z%re`` is a part of ``z``.
        return read_variable(facts, scope, named)

    # A scalar component stands in its object, which no Entry keeps.
    # But a pointer or a target may be an element of an array.
    last = steps[-1]
    ranks = [step.rank for step in steps]
    numeric = bool(_NUMERIC.match(last.dtype))
    if (
        access is not None
        and numeric
        and "list" not in (access.root_binding.attributes)
    ):
        return Reference(
            fields=FieldUse(spread=frozenset({last.origin}))
            if may_be_element(facts, owner)
            else FieldUse()
        )

    # Of an object behind a pointer, a scalar may be an element's.
    if numeric and not any(rank for rank in (owner.rank, *ranks)):
        return Reference(
            fields=FieldUse(spread=frozenset({last.origin})),
            points="pointer" in last.flags,
        )

    inside = {last.origin} if numeric else set[str]()
    points = "pointer" in last.flags and not DERIVED_TYPE.fullmatch(last.dtype)
    unknown = False
    if DERIVED_TYPE.fullmatch(last.dtype):
        fields = read_type_fields(facts, last.scope, last.dtype)
        inside |= fields.scalars | fields.arrays | fields.inner
        unknown = fields.unknown
    return Reference(
        fields=FieldUse(frozenset(inside)),
        origin=last.origin if numeric else None,
        points=points,
        points_at_array=points and bool(last.rank),
        unknown=unknown,
    )


def _rename_component(found: Binding, owner: Binding, lead: Base) -> Binding:
    """Name an array component by the name that its object has here."""
    if owner.name.lower() == str(lead).lower():
        return found
    renamed = replace(
        found, name=str(lead) + "%" + found.name.partition("%")[2]
    )
    renamed.component_object = found.component_object
    return renamed


def may_be_element(facts: ExportFacts, owner: Binding) -> bool:
    """
    Tell whether an object may be an element of an array that an Entry has
    under another name.

    Fortran forbids to change any other **Dummy argument** under two names.
    """
    return not owner.rank and (
        has_attribute(facts, owner, "pointer")
        or has_attribute(facts, owner, "target")
    )


def read_variable(
    facts: ExportFacts, scope: Scope, binding: Binding
) -> Reference:
    """Read which arrays a variable or a component object names whole."""
    dtype = binding.dtype.lower()
    if dtype.replace(" ", "") == ANY_TYPE:
        return Reference((binding,))
    if DERIVED_TYPE.fullmatch(dtype) is None:
        keeps = has_attribute(facts, binding, "pointer") or (
            binding.rank and is_kept_type(dtype)
        )
        return Reference((binding,) if keeps else ())

    declaring = binding.declaring_scope or scope
    fields = read_type_fields(facts, declaring, dtype)
    if binding.rank and not has_attribute(facts, binding, "pointer"):
        return Reference(
            (binding,),
            FieldUse(fields.inner, apart=fields.arrays),
            holds_pointers=fields.points,
            unknown=fields.unknown,
        )

    every = fields.scalars | fields.arrays | fields.inner
    if binding.attributes & ABSENT or has_attribute(facts, binding, "pointer"):
        return Reference(
            fields=FieldUse(every)
            if binding.rank
            else FieldUse(every - fields.scalars, spread=fields.scalars),
            holds_pointers=fields.points,
            unknown=fields.unknown,
        )

    listed = list_array_components(facts.analysis, declaring, binding, scope)
    # A parent component such as ``d%frame`` has the resource of ``d``.
    named = Counter(
        origin
        for array in listed
        for path in [array.root[len(binding.root) + 1 :].split("%")]
        if (origin := _follow_names(facts, declaring, binding.dtype, path))
    )

    # An array of another module may be PRIVATE, so that it has no name here.
    hidden = frozenset(Counter(fields.each_array) - named)
    return Reference(
        tuple(listed),
        FieldUse(
            hidden | fields.inner,
            spread=fields.scalars.union(named)
            if may_be_element(facts, binding)
            else frozenset(),
        ),
        holds_pointers=fields.points,
        unknown=fields.unknown,
    )


def find_named_array(
    facts: ExportFacts, scope: Scope, reference: Base
) -> Binding | None:
    """
    Find the array, or the scalar, that a reference names whole or in part,
    also one that Host access has no name for, such as ``levels(k)%u``.

    None where the sources do not show it, for a part of complex numbers such as
    ``z%re``, and for a component of several objects.
    """
    owner = facts.analysis._find_binding(scope, find_leading_name(reference))
    if owner is None or kind_of(reference) != "Data_Ref":
        return owner

    first, *rest = list_reference_parts(reference)
    steps = _follow_path(facts, scope, owner, rest)
    if steps is None or len(steps) != len(rest):
        return None
    ranks = [owner.rank, *(step.rank for step in steps[:-1])]
    if any(
        rank and kind_of(part) != "Part_Ref"
        for rank, part in zip(ranks, (first, *rest[:-1]), strict=True)
    ):
        return None

    last = steps[-1]
    numeric = _NUMERIC.match(last.dtype)
    return Binding(
        str(reference),
        last.origin,
        {"double": "real"}.get(numeric[1], numeric[1])
        if numeric
        else last.dtype,
        None,
        last.rank,
        attributes=last.flags,
        shape_nodes=last.axes,
    )


def find_origin(facts: ExportFacts, binding: Binding) -> str | None:
    """
    Find the component that an array such as ``flow%u`` or ``points%flux`` is,
    by the type of its object. None for an array of its own.
    """
    owner = getattr(binding, "component_object", None)
    if owner is None:
        return None
    path = binding.root[len(owner.root) + 1 :].split("%")
    return _follow_names(facts, owner.declaring_scope, owner.dtype, path)


def _follow_names(
    facts: ExportFacts, scope: Scope | None, dtype: str, path: list[str]
) -> str | None:
    """Name the last component of a path by the type that declares it."""
    origin = None
    for name in path:
        named = DERIVED_TYPE.fullmatch(dtype.lower())
        declared = (
            find_component_declaration(facts.analysis, scope, named[1], name)
            if named and scope is not None
            else None
        )
        if declared is None or scope is None:
            return None
        origin = write_field_origin(
            _find_schema(facts, scope, dtype) or declared.schema, name
        )
        dtype, scope = declared.read_dtype(), declared.schema.scope
    return origin


def rename_binding_as_written(binding: Binding, name: Base) -> Binding:
    """
    Return the binding of an array under the name the source gives it here.

    A USE may have renamed the array: for the binding of ``velocity`` and the
    name ``u``, as after ``use flow, only: u => velocity``, the result is that
    binding named ``u``. The binding of a component is returned as it is.
    """
    if binding.name.lower() == str(name).lower() or hasattr(
        binding, "component_object"
    ):
        return binding
    return replace(binding, name=str(name))


def rename_field_as_written(binding: Binding, owner: Base) -> Binding:
    """
    Return an element field's binding under the name its array has here.

    The field is one of the elements of an array of derived type, and a USE may
    have renamed that array. ``owner`` is what the reference to the field begins
    with.
    """
    array = binding.component_object
    if (
        kind_of(owner) != "Name"
        or "%" in array.name
        or array.name.lower() == str(owner).lower()
    ):
        return binding

    renamed = replace(
        binding, name=str(owner) + binding.name[len(array.name) :]
    )
    renamed.component_object = replace(array, name=str(owner))
    return renamed
