"""
What the names in a **Routine** stand for where a statement uses them.

``Scopes`` reads a name from the scopes around a statement. In

    associate (p => points(j))
      flux(p%i) = 1
    end associate

``p%i`` is the component ``i`` of ``points(j)``, and ``flux`` an array or a
function by what the innermost scope that names it makes it.

``list_changed_names`` lists the names that a statement may change,
``list_given_names`` those that it gives anew.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Forall_Triplet_Spec,
    Read_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.changed_references import (
    list_changed_references,
)
from compiler.frontend.resolver import Declared, Unknown
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    Association,
    find_parent_of_kind,
    find_part,
    get_actual_value,
    get_association_header,
    get_counted_variable,
    get_keyword_argument,
    get_namelist_group,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_associations,
    list_children,
    list_reference_parts,
    read_base_name,
    read_index_scope,
    require_part,
    unwrap_parentheses,
    unwrap_substring,
    walk_ancestors,
    walk_parent_pairs,
)
from compiler.source_analysis.names import (
    CALL_REFERENCES,
    ELEMENTAL,
    ELEMENTWISE_OPERATIONS,
    Named,
    Names,
    Reach,
    Variable,
    VisibleNames,
    list_path_parts,
    list_subscripts,
    read_path,
)
from compiler.source_analysis.routines import (
    Declaration,
    Routine,
    normalize,
)

# The elemental intrinsic functions, which give a scalar where each argument
# is one: ``max(i, 1)``.
ELEMENTAL_INTRINSICS = ELEMENTAL | {
    "len_trim",
    "ichar",
    "iachar",
    "index",
    "scan",
    "verify",
}

# The intrinsic functions that give a scalar whatever their arguments are:
# ``size(a)``, ``len(text)`` and ``dot_product(u, v)``.
_INQUIRIES = frozenset(
    {"size", "len", "kind", "huge", "digits", "bit_size", "dot_product"}
)

# Reductions eligible for writing out an ASSOCIATE selector when their
# only argument is the array.
SELECTOR_REDUCTIONS = frozenset(
    {"sum", "product", "minval", "maxval", "count", "any", "all"}
)

# The intrinsic functions that give the scalar bound of one dimension where
# they are given it: ``lbound(a, 1)`` and ``lbound(a, dim=1)``, but not
# ``lbound(a)``.
BOUND_INTRINSICS = frozenset({"lbound", "ubound"})


def list_construct_associations(construct: Base) -> list[Association]:
    """
    List the ``(associate name, selector)`` pairs of an ASSOCIATE or a SELECT
    TYPE construct.

    For ``associate(p => points(j), w => a(j))`` these are ``(p, points(j))``
    and ``(w, a(j))``. ``select type (shape)`` gives the name of its selector
    anew: its pair is ``(shape, shape)``.
    """
    return list_associations(get_association_header(construct))


def list_associate_names(construct: Base) -> list[str]:
    """
    List the lower-case associate names of a construct: ``p`` and ``w`` for
    ``associate(p => points(j), w => a(j))``.
    """
    return [
        str(name).lower() for name, _ in list_construct_associations(construct)
    ]


def list_loop_variables(construct: Base, routine: Base) -> set[str]:
    """
    List the variables that the DO loops around a construct in ``routine``
    count with, which nothing may change while the loops run.
    """
    found: set[str] = set()
    for outer in walk_ancestors(construct):
        if outer is routine:
            break

        opening = find_part(outer, "Nonlabel_Do_Stmt") or find_part(
            outer, "Label_Do_Stmt"
        )
        if kind_of(outer).endswith("Do_Construct") and opening is not None:
            found.update(
                read_base_name(change.node)
                for change in list_changed_references(opening)
            )
    return found


def _list_indices(node: Base) -> set[str]:
    """
    List the lower-case indices of the DO CONCURRENT and FORALL headers in
    ``node``: ``m`` and ``k`` for ``forall (m = 1:n, k = 1:n)``.
    """
    return {
        _read_counted_name(index) for index in walk(node, Forall_Triplet_Spec)
    }


def is_implied_do_index(reference: Base) -> bool:
    """An implied DO gives its index to the values inside its loop."""
    name = str(reference).lower()
    for child, parent in walk_parent_pairs(reference):
        kind = kind_of(parent)
        if kind.endswith("_Stmt"):
            break
        if kind == "Ac_Implied_Do":
            scope = read_index_scope(parent)
            if child is scope.body[0] and name == str(scope.indices[0]).lower():
                return True
    return False


def _read_counted_name(control: Base) -> str:
    """
    Read the lower-case name that an index or an implied DO counts with.

    It is ``m`` for the index ``m = 1:n`` of a DO CONCURRENT or a FORALL, and
    for the control ``m = 1, n`` of an implied DO.
    """
    return str(get_counted_variable(control)).lower()


def find_dim_argument(
    arguments: Sequence[Base], position: int = 1
) -> Base | None:
    """Find DIM by keyword or position, where a MASK may also fit."""
    for place, argument in enumerate(arguments):
        keyword = get_keyword_argument(argument)
        if keyword is not None:
            if keyword.name == "dim":
                return argument
        elif place == position:
            return argument
    return None


@dataclass(frozen=True)
class Scopes:
    """
    The scopes that the names in a routine's statements come from.

    From the statement outward, they are the ASSOCIATE, SELECT TYPE, SELECT
    RANK and BLOCK constructs around it, then its routine, its hosts and the
    modules that these use. The innermost scope that names a name decides
    what it is (see ``Names.find_named``).
    """

    # The routine whose statements are being analyzed.
    routine: Routine

    # What the names of the routine stand for.
    names: Names

    def enter_routine(self, node: Base) -> Scopes:
        """Make the scopes of another routine of the sources, by its node."""
        names = self.names.modules.read_names(node)
        return Scopes(names.scope, names)

    def may_name_function(self, reference: Base, at: Base) -> bool:
        """
        Tell whether a reference at ``at`` is one to a function, or may be.

        It may where it cannot be an element, as ``f()``, where it has
        subscripts but its name is no array, and where a scope gives a routine
        the name of an intrinsic function. ``points(idx(j))%x(2)`` is none
        where ``points`` and the component ``x`` of its type are arrays (see
        ``is_array``).
        A node that is no reference, such as an operation, is none.
        """
        kind = kind_of(reference)
        if kind in CALL_REFERENCES:
            return True

        # The parser takes a reference for one to an intrinsic function by its
        # name alone.
        # A scope that names it makes it a routine of its own, or an array.
        if kind == "Intrinsic_Function_Reference":
            found = self.find(get_reference_name(reference), at)
            return isinstance(found, Named) and not found.is_array

        # The parts of a path of components are looked at with the path.
        if kind == "Data_Ref" or (
            kind == "Part_Ref"
            and find_parent_of_kind(reference, "Data_Ref") is None
        ):
            path = read_path(reference)
            return path is None or not all(
                self.is_array(path[: place + 1], at)
                for place, part in enumerate(list_path_parts(reference))
                if kind_of(part) == "Part_Ref"
            )
        return False

    def is_array(self, path: Sequence[str], at: Base) -> bool:
        """
        Tell whether what a path of names selects at ``at`` is an array.

        The path is ``["points"]`` for ``points(j)`` and ``["points", "x"]``
        for ``points(j)%x(2)``.
        ``at`` is the construct whose selector holds the path, or a node of a
        construct's body: its names are those of the scopes around it.
        An associate name is no function: with subscripts it is an element.
        """
        selected = self._find_selected(path, at)
        return isinstance(selected, _Associated) or (
            selected is not None and selected.is_array
        )

    def is_variable(self, selector: Base, construct: Base) -> bool:
        """
        Tell whether a selector of ``construct`` is a variable whose
        subscripts are scalars.

        It is a name, an element, or a path of components through elements:
        each part but the last selects a scalar (see ``selects_scalar``). So
        ``a``, ``points(j)`` and ``points(j)%x(2)`` are variables, and
        ``a(1:n)``, ``a(idx)`` for an **Index array** ``idx``, the **Element
        field** ``points%x``, and ``a + 1`` are none.
        """
        kind = kind_of(selector)
        if kind == "Name":
            return True

        path = read_path(selector)
        if kind not in {"Part_Ref", "Data_Ref"} or path is None:
            return False

        parts = list_path_parts(selector)
        last = parts[-1]
        return self.selects_scalar(selector, construct, len(parts) - 1) and (
            kind_of(last) != "Part_Ref"
            or self.is_element(path, list_subscripts(last), construct)
        )

    def is_element(
        self, path: Sequence[str], subscripts: Sequence[Base], at: Base
    ) -> bool:
        """
        Tell whether what a path of names at ``at`` selects, with
        ``subscripts``, is an element: an array at scalar subscripts.

        The path is that of ``is_array``.
        """
        return self.is_array(path, at) and all(
            self.is_scalar(subscript, at) for subscript in subscripts
        )

    def is_scalar(self, expression: Base, at: Base) -> bool:
        """
        Tell whether an expression is a scalar, its names looked up from the
        scopes around ``at``.

        It is a literal constant, a name or a path that selects a scalar (see
        ``selects_scalar``), or an operation or an intrinsic function of
        scalars (see ``_is_scalar_intrinsic``). For an array ``idx``,
        ``idx(1) + 1`` and ``max(j, 1)`` are scalars, and ``idx``, ``idx + 1``
        and ``idx(1:2)`` are none.
        """
        kind = kind_of(expression)
        if kind.endswith("Literal_Constant"):
            return True
        if kind in {"Name", "Part_Ref", "Data_Ref"}:
            return self.selects_scalar(expression, at)
        if kind == "Intrinsic_Function_Reference":
            return self._is_scalar_intrinsic(expression, at)
        if kind in ELEMENTWISE_OPERATIONS:
            return all(
                self.is_scalar(item, at)
                for item in expression.items
                if isinstance(item, Base)
            )
        return False

    def _is_scalar_intrinsic(self, reference: Base, at: Base) -> bool:
        """
        Tell whether a reference that the parser takes for one to an intrinsic
        function at ``at`` is a scalar.

        A scope that names the function makes it an array, whose element at
        scalar subscripts is a scalar, or a routine, which
        ``may_name_function`` tells.
        Inquiries, single-argument reductions, bounds with DIM and
        elemental functions of scalars can give scalar subscripts.
        """
        name = get_reference_name(reference)
        arguments = list_actual_arguments(reference)
        if self.find(name, at) is not None:
            return self.is_element([name], arguments, at)

        if name in _INQUIRIES:
            return True
        if name in SELECTOR_REDUCTIONS:
            # Writing out a selector repeats its evaluation.
            # Keep reductions with additional arguments in the construct,
            # even if assignment analysis can determine their rank.
            return len(arguments) == 1
        if name in BOUND_INTRINSICS:
            return find_dim_argument(arguments) is not None
        return name in ELEMENTAL_INTRINSICS and all(
            self.is_scalar(get_actual_value(argument), at)
            for argument in arguments
        )

    def selects_scalar(
        self, reference: Base, at: Base, leading: int | None = None
    ) -> bool:
        """
        Tell whether a name, an element or a path of components at ``at``
        selects a scalar.

        Given ``leading``, only so many parts from the start count:
        ``points(j)`` of ``points(j)%x`` for 1.

        Each part with subscripts is an element of an array at scalar
        subscripts, and each other part is no array:
        ``j``, ``idx(1)`` and ``points(j)%i`` select scalars where ``j`` and
        the component ``i`` are scalars, and the **Element field**
        ``points%i`` selects none.
        A name whose type the sources do not show selects none, and an
        associate name selects a scalar where its selector is one.
        """
        path = read_path(reference)
        if path is None:
            return False

        for place, part in enumerate(list_path_parts(reference)[:leading]):
            selected = self._find_selected(path[: place + 1], at)
            if kind_of(part) == "Part_Ref":
                if not self.is_element(
                    path[: place + 1], list_subscripts(part), at
                ):
                    return False
            elif isinstance(selected, _Associated):
                if not self.is_scalar(selected.selector, selected.construct):
                    return False
            elif (
                selected is None
                or selected.is_array
                or selected.type_spec is None
            ):
                return False
        return True

    def find_selected_declaration(
        self, path: Sequence[str], at: Base
    ) -> Declaration | None:
        """
        Find the declaration of a component through its visible variable.

        The type is the one that the variable is declared with, also where a
        SELECT TYPE guard names another (see ``find_component``).
        """
        selected = self._find_selected(path, at)
        if isinstance(selected, Named) and selected.located is not None:
            return selected.located.declaration
        return None

    def has_fixed_binding(self, receiver: Base, name: str, at: Base) -> bool:
        """Tell whether the object at a type-bound call fixes its binding."""
        path = read_path(receiver)
        if path is None:
            return False
        selected = self._find_selected(path, at)
        return (
            isinstance(selected, Named)
            and selected.located is not None
            and self.names.has_fixed_binding(selected.located, name)
        )

    def _find_selected(
        self, path: Sequence[str], at: Base
    ) -> _Associated | Named | None:
        """
        Find what a path of names at ``at`` selects: an associate name alone,
        or what the scopes and the types make the last part (see
        ``Names.find_component_of``).

        The path is that of ``is_array``.
        Returns None where the sources do not show it.
        """
        found = self.find(path[0], at)
        if isinstance(found, _Associated) and len(path) == 1:
            return found

        start = self._follow(path, at)
        if start is None or start.named is None:
            return None
        return self.names.find_component_of(start.named, start.components)

    def goes_through_pointer_component(self, reference: Base, at: Base) -> bool:
        """Tell whether a reference goes through a known pointer component."""
        path = self.read_variable_path(reference, at)
        return path is not None and any(
            component is not None and "pointer" in component.attributes
            for component in self._list_components(path, at)
        )

    def find_component(
        self, path: Sequence[str], at: Base
    ) -> Declaration | None:
        """
        Find the declaration of the component that a path of names selects at
        ``at``, also in the type that a SELECT TYPE guard names.

        Returns None where the sources do not show it.
        """
        components = list(self._list_components(path, at))
        return components[-1] if components else None

    def _list_components(
        self, path: Sequence[str], at: Base
    ) -> Iterator[Declaration | None]:
        """
        List the declarations of the components that a path of names goes
        through: those of ``b`` and ``c`` for ``a%b%c``.

        The last one is None where the sources do not show the next component.
        """
        start = self.locate_receiver(path, at)
        if not isinstance(start, TypedPath):
            yield None
            return

        type_spec, lookup, components = start
        for name in components:
            component = lookup.select_component(type_spec, name)
            if component is None:
                yield None
                return

            yield component.declaration
            type_spec = component.declaration.dtype
            lookup = component.owner

    def may_go_through_pointer(self, path: Sequence[str], at: Base) -> bool:
        """
        Tell whether a part of a path of names at ``at`` may be a pointer.

        The path is that of ``is_array``; a part may be one as
        ``_may_be_pointer`` tells.
        """
        return any(
            self._may_be_pointer(path[:end], at)
            for end in range(1, len(path) + 1)
        )

    def _may_be_pointer(self, path: Sequence[str], at: Base) -> bool:
        """
        Tell whether the last part of a path of names may be a pointer.

        It may as ``Names.may_be_pointer`` tells, and where no scope names what
        the path starts from.

        An associate name is none: it stands for what its selector selected
        where its construct began.
        """
        if len(path) == 1 and self.is_associate_name(path[0], at):
            return False

        start = self._follow(path, at)
        if start is None:
            return False

        return start.named is None or self.names.may_be_pointer(
            start.named, start.components
        )

    def may_hold_pointer(self, reference: Base, at: Base) -> bool:
        """
        Tell whether what a reference at ``at`` selects may hold a pointer.

        It may as ``Names.may_hold_pointer`` tells, and where no scope names
        what the reference starts from.
        """
        start = self._follow_reference(reference, at)
        return (
            start is None
            or start.named is None
            or self.names.may_hold_pointer(start.named, start.components)
        )

    def may_designate_pointer(self, reference: Base, at: Base) -> bool:
        """
        Tell whether what ``reference`` at ``at`` designates may be or go
        through a pointer, following associate names to their selectors.

        Returns True where no declaration tells what the base or a component
        along the path is.
        """
        start = self._follow_reference(reference, at)
        if start is None or start.named is None:
            return True

        return any(
            self.names.may_be_pointer(start.named, start.components[:end])
            for end in range(len(start.components) + 1)
        )

    def may_go_through_pointer_to(self, reference: Base, at: Base) -> bool:
        """
        Tell whether ``reference`` at ``at`` may reach what it designates
        through a pointer, following associate names to their selectors.

        A part before the last counts, the last does not: ``holder%p`` of
        ``holder%p => x`` goes through one where ``holder`` is a pointer, and
        ``p`` alone through none.
        Returns True where no declaration tells what the base or a component
        along the path is.
        """
        # The parser reads the object of ``holder%p => x`` as a pointer
        # component of the variable ``holder``: a pointer may designate all
        # of that variable.
        if kind_of(reference) == "Data_Pointer_Object":
            holder = list_reference_parts(reference)[0]
            return self.may_designate_pointer(holder, at)

        start = self._follow_reference(reference, at)
        if start is None or start.named is None:
            return True

        return any(
            self.names.may_be_pointer(start.named, start.components[:end])
            for end in range(len(start.components))
        )

    def may_designate_target(self, reference: Base, at: Base) -> bool:
        """
        Tell whether what ``reference`` at ``at`` designates may be a target,
        following associate names to their selectors.
        """
        start = self._follow_reference(reference, at)
        return (
            start is None
            or start.named is None
            or self.names.may_be_target(start.named, start.components)
        )

    def read_variable_path(self, reference: Base, at: Base) -> list[str] | None:
        """Read a designator path, including arrays parsed as intrinsics."""
        base = unwrap_substring(reference)
        if kind_of(base) == "Intrinsic_Function_Reference":
            path = [get_reference_name(base)]
            return path if self.is_array(path, at) else None

        return read_path(base)

    def _follow_reference(self, reference: Base, at: Base) -> _Start | None:
        """
        Follow a designator reference at ``at`` through any associate names.

        Unwraps a character substring to its base reference.
        """
        path = self.read_variable_path(reference, at)
        if path is None:
            return None

        return self._follow(path, at)

    def locate_receiver(
        self, path: Sequence[str], at: Base
    ) -> TypedPath | ReceiverExpression | None:
        """Find the type of the receiver where its name gets its meaning."""
        name, *components = path
        while isinstance(found := self.find(name, at), _Associated):
            guard = found.find_guard_type(at)
            if guard is not None:
                return TypedPath(
                    f"type({guard})",
                    self.names.look_at(found.construct),
                    components,
                )

            selector = unwrap_parentheses(found.selector)
            if kind_of(selector) in {
                "Part_Ref",
                "Function_Reference",
                "Structure_Constructor",
            } and self.may_name_function(selector, found.construct):
                return ReceiverExpression(
                    selector,
                    self.names.look_at(found.construct),
                    components,
                )

            selected = self._follow_selector(
                selector, found.construct, components
            )
            if selected is None:
                return None
            name, *components = selected
            at = found.construct

        if found is None or found.type_spec is None:
            return None
        origin = self.find_declaration(name, at)
        lookup = self.names.look_at(at)
        if origin is not None:
            lookup = lookup.enter_declaration(origin)
        return TypedPath(found.type_spec, lookup, components)

    def locate_object(self, reference: Base, at: Base) -> TypedPath | None:
        """
        Find the type of the one object that a name or a path of components
        stands for: ``type(frame)`` of ``f`` where ``select type (f => d)``
        has ``type is (frame)``.

        Returns None for an array or an element, where an associate name on the
        way stands for one, and where the sources do not show it.
        """
        guarded: TypedPath | None = None
        components: list[str] = []
        while True:
            path = read_path(reference)
            if path is None or any(
                kind_of(part) != "Name" for part in list_path_parts(reference)
            ):
                return None
            name, *selected = path
            components = selected + components
            found = self.find(name, at)
            if not isinstance(found, _Associated):
                break

            guard = found.find_exact_guard_type(at)
            if guard is not None and guarded is None:
                guarded = TypedPath(
                    f"type({guard})",
                    self.names.look_at(found.construct),
                    components,
                )
                components = []
            reference, at = found.selector, found.construct

        origin = self.find_declaration(name, at)
        if origin is None:
            return None
        declaring = self.names.modules.read_declaring(origin)
        type_spec = declaring.type_specs.get(origin.name)
        if type_spec is None or origin.name in declaring.arrays:
            return None
        if guarded is not None:
            # The guard gives the type of the variable itself.
            return None if components else guarded
        return TypedPath(
            type_spec,
            self.names.look_at(at).enter_declaration(origin),
            components,
        )

    def _follow_selector(
        self, selector: Base, at: Base, components: Sequence[str]
    ) -> list[str] | None:
        """Replace an associate name by its selector path."""
        selected = self.read_variable_path(selector, at)
        return None if not selected else [*selected, *components]

    def find_start(self, path: Sequence[str], at: Base) -> DeclaredStart | None:
        """
        Find the variable that a path of names at ``at`` starts from and its
        declaration, following associate names to their selectors.

        Returns None where the sources do not show it.
        """
        start = self._follow(path, at)
        origin = (
            None
            if start is None
            else self.find_declaration(start.name, start.at)
        )
        if start is None or origin is None:
            return None

        return DeclaredStart(
            origin,
            self.names.look_at(start.at).enter_declaration(origin),
            start.components,
        )

    def _follow(self, path: Sequence[str], at: Base) -> _Start | None:
        """
        Follow a path of names at ``at`` to the variable that it starts from.

        The components of an associate name are those of what it stands for:
        under ``associate(p => points(j)%at)``, ``p%x`` starts from ``points``
        and selects ``["at", "x"]`` of it.
        Returns None where a selector on the way is no path of names (see
        ``read_path``).
        """
        while isinstance(found := self.find(path[0], at), _Associated):
            selected = self._follow_selector(
                found.selector, found.construct, path[1:]
            )
            if selected is None:
                return None

            path = selected
            at = found.construct
        return _Start(path[0], at, found, path[1:])

    def is_associate_name(self, name: str, at: Base) -> bool:
        """Does an enclosing construct give ``name`` its meaning here?"""
        return isinstance(self._find_construct_naming(name, at), _Associated)

    def find(self, name: str, at: Base) -> _Associated | Named | None:
        """
        Find what the innermost scope around ``at`` that names ``name`` makes
        it.

        That is an associate name, or what a BLOCK construct or the routine
        makes it (see ``is_array``).

        Returns None where no scope names the name.
        """
        found = self._find_around(name, at)
        return found if found is not None else self.names.find_named(name)

    def find_reference(
        self, name: str, at: Base, within: Base | None = None
    ) -> Change | Base:
        """
        Follow associate names to a variable or a selector expression.

        With ``within``, stop at names given outside that construct.
        """
        while isinstance(
            found := self._find_construct_naming(name, at), _Associated
        ):
            if within is not None and not _stands_in(found.construct, within):
                break

            path = self.read_variable_path(found.selector, found.construct)
            if path is None or self.may_name_function(
                found.selector, found.construct
            ):
                return found.selector
            name = path[0]
            at = found.construct

        return Change(name, at)

    def find_declaration(self, name: str, at: Base) -> Declared | None:
        """
        Find the declaration of a whole variable at a statement.

        Follow an associate name in the scope of its selector. An element,
        expression or SELECT TYPE needs its own type analysis.
        Never fall through to a hidden declaration in those cases.
        """
        while isinstance(
            found := self._find_construct_naming(name, at), _Associated
        ):
            if (
                kind_of(found.construct) != "Associate_Construct"
                or kind_of(found.selector) != "Name"
            ):
                return None
            name = str(found.selector).lower()
            at = found.construct
        return self.names.resolver.find_visible_declaration(
            self.routine.list_scopes_at(at), name
        )

    def find_reach(self, name: str, construct: Base) -> Reach:
        """
        Find what besides the statements of ``construct`` may change ``name``
        while it runs.

        Nothing may change the variable of a loop around the construct while
        the loop runs. An associate name or a name of a BLOCK construct around
        it is taken for one that anything may change. Any other name is the
        routine's (see ``Names.find_reach``).
        """
        if name in list_loop_variables(construct, self.routine.node):
            return Reach.NOTHING

        if self._find_around(name, construct) is not None:
            return Reach.ANYTHING
        return self.names.find_reach(name)

    def resolve(self, name: str, at: Base, construct: Base) -> str:
        """
        Resolve a name at ``at``, a node of ``construct``, to the name of the
        variable that it stands for there.

        An associate name of ``construct``, or of a construct inside it around
        ``at``, stands for the variable that its selector starts from. In

            associate(p => a(m))
              associate(c => m)
                c = c + 1

        ``c`` at the assignment resolves to ``m``, and ``p`` would resolve to
        ``a``. Any other name resolves to itself.
        """
        return self.find_standing_for(name, at, construct).name

    def find_standing_for(
        self, name: str, at: Base, within: Base | None = None
    ) -> Change:
        """
        Find the variable that ``name`` at ``at`` stands for.

        The node that comes with it is the one whose scopes say what its name
        means.

        An associate name stands for the variable that its selector starts
        from, named around its construct: in

            associate(p => a(m))
              p = 1

        ``p`` at the assignment stands for ``a`` at the ASSOCIATE construct.
        Names without a variable path stand for themselves at ``at``.
        """
        reference = self.find_reference(name, at, within)
        return reference if isinstance(reference, Change) else Change(name, at)

    def find_declaring_part(self, name: str, at: Base) -> Base:
        """
        Find the part that gives ``name`` the meaning that it has at ``at``,
        where that is no associate name.

        It is the declarations of a BLOCK construct around ``at``, or the
        routine's node. Names looked up from there are seen as the declaration
        sees them, past the associate names around ``at``.
        """
        around = self._find_construct_naming(name, at)
        if isinstance(around, Base):
            return require_part(around, "Specification_Part")
        return self.routine.node

    def list_namelist_objects(
        self, group: str, at: Base
    ) -> frozenset[str] | None:
        """
        List the names of what a READ or WRITE statement at ``at`` of the
        namelist group ``group`` transfers: the group's objects, by the names
        that the routine sees them by (see ``Names.list_namelist_objects``).

        An associate name is a variable, which the statement reads as its
        format: it transfers none.
        Returns None where the sources do not show what ``group`` means or
        what its objects are.
        """
        around = self._find_construct_naming(group, at)
        if isinstance(around, _Associated):
            return frozenset()
        return self.names.list_namelist_objects(group, around)

    def list_namelist_variables(
        self, group: str, at: Base
    ) -> frozenset[Variable | Unknown | None]:
        """
        List the variables that a READ or WRITE statement at ``at`` of the
        namelist group ``group`` transfers, as ``list_namelist_objects`` finds
        the group (see ``Names.list_namelist_variables``).
        """
        around = self._find_construct_naming(group, at)
        if isinstance(around, _Associated):
            return frozenset()
        return self.names.list_namelist_variables(group, around)

    def _find_around(self, name: str, at: Base) -> _Associated | Named | None:
        """
        Find the meaning of the name in the innermost enclosing construct
        that gives it a meaning.

        Returns None where none of them names the name.
        """
        found = self._find_construct_naming(name, at)
        if found is None or isinstance(found, _Associated):
            return found

        # The types of what a BLOCK construct declares are not looked up.
        named = self.names.find_named_in(found, name)
        return None if named is None else named._replace(located=None)

    def _find_construct_naming(
        self, name: str, at: Base
    ) -> _Associated | Base | None:
        """
        Find the innermost construct around ``at`` that names ``name``.
        Return the associate name it gives or the BLOCK construct.

        Returns None where none of them names the name.
        """
        below = at
        for outer in walk_ancestors(at):
            if outer is self.routine.node:
                break

            # A selector reads the names around its own construct.
            kind = kind_of(outer)
            if (
                kind in ASSOCIATION_HEADERS
                and below is not get_association_header(outer)
            ):
                selectors = {
                    str(associate_name).lower(): selector
                    for associate_name, selector in list_construct_associations(
                        outer
                    )
                }
                if name in selectors:
                    return _Associated(outer, selectors[name])
            elif kind == "Block_Construct" and self.gives_anew(outer, name):
                return outer
            below = outer
        return None

    def gives_anew(self, block: Base, name: str) -> bool:
        """
        Tell whether a BLOCK construct gives ``name`` a meaning of its own: it
        names it itself or brings it by a USE statement (see
        ``Names.find_named_in``).
        """
        return self.names.find_named_in(block, name) is not None


class _Associated(NamedTuple):
    """An associate name: the construct that gives it, and its selector."""

    construct: Base
    selector: Base

    def find_guard_type(self, at: Base) -> str | None:
        """Find the type given to this associate name by SELECT TYPE."""
        if kind_of(self.construct) != "Select_Type_Construct":
            return None
        guard = self._find_guard(at)
        name = find_part(guard, "Type_Name") if guard is not None else None
        return None if name is None else str(name).lower()

    def find_exact_guard_type(self, at: Base) -> str | None:
        """Find the type given by TYPE IS, unlike CLASS IS an exact one."""
        guard = self._find_guard(at)
        if guard is None or not normalize(guard).startswith("typeis("):
            return None
        return self.find_guard_type(at)

    def _find_guard(self, at: Base) -> Base | None:
        """Find the type guard of the branch containing the reference."""
        guard = None
        for child in list_children(self.construct):
            if _stands_in(at, child):
                break
            if kind_of(child) == "Type_Guard_Stmt":
                guard = child
        return guard


class TypedPath(NamedTuple):
    """The type spec at the start of a path, its scope and remaining parts."""

    type_spec: str
    lookup: VisibleNames
    components: Sequence[str]


class ReceiverExpression(NamedTuple):
    """The constructor or function result selected by an associate name."""

    selector: Base
    lookup: VisibleNames
    components: Sequence[str]


class _Start(NamedTuple):
    """
    The variable that a path of names starts from, and the components that the
    path selects of it (see ``Scopes._follow``).
    """

    name: str

    # The node whose scopes say what the name means.
    at: Base

    # What the innermost scope that names the variable makes it.
    # None where no scope names it.
    named: Named | None

    components: Sequence[str]


class DeclaredStart(NamedTuple):
    """Where the variable that a path of names starts from is declared."""

    origin: Declared

    # The names that the scope declaring it sees.
    lookup: VisibleNames

    # What the path selects of it.
    components: Sequence[str]


def _stands_in(node: Base, construct: Base) -> bool:
    """Tell whether ``node`` is ``construct`` or stands in it."""
    return node is construct or any(
        above is construct for above in walk_ancestors(node)
    )


class GivenName(NamedTuple):
    """
    A name that a statement gives anew to the construct it opens, or to
    itself.
    """

    # In lower case.
    name: str

    # The name of the variable that an associate name stands for, in lower
    # case: ``a`` for ``p => a(j)``.
    # None for an index of a DO CONCURRENT or a FORALL, and for an associate
    # name of an expression that is no variable, such as ``n + 1``.
    base: str | None

    # Whether the associate name stands for the whole of ``base``, which it
    # names: ``select type (shape)`` or ``associate (mode => mode)``.
    whole: bool


def list_given_names(statement: Base) -> list[GivenName]:
    """
    List the names that a statement gives anew.

    These are ``k`` for ``do concurrent (k = 1:n)`` or ``forall (k = 1:n)``,
    and ``p`` standing for ``a`` for ``associate (p => a(j))`` or ``select
    type (p => a(j))``.
    """
    given = [GivenName(name, None, False) for name in _list_indices(statement)]
    if kind_of(statement) in ASSOCIATION_HEADERS.values():
        for name, selector in list_associations(statement):
            base = (
                read_base_name(selector)
                if kind_of(selector) in {"Name", "Part_Ref", "Data_Ref"}
                else None
            )
            name = str(name).lower()
            given.append(GivenName(name, base, str(selector).lower() == name))
    return given


class Change(NamedTuple):
    """A name that a statement may change, with its reference."""

    # In lower case.
    name: str

    # The reference, whose scopes say what the name means: an associate name
    # there stands for its selector's variable.
    at: Base


class Changes(NamedTuple):
    """What a statement may change."""

    named: list[Change]

    # The objects of the namelist groups that the statement reads, by the
    # names that the routine sees them by.
    # The scope that declares a group names them, so no associate name stands
    # for one.
    objects: frozenset[str]

    # The namelist groups that the statement reads, whose objects the sources
    # do not show, sorted.
    unknown_groups: list[str]

    # The variables of ``objects``, also of those that the routine sees by no
    # name (see ``Names.list_namelist_variables``).
    object_variables: frozenset[Variable | Unknown | None]

    def describe_unknown_groups(self) -> str | None:
        """
        Describe the namelist groups whose objects the sources do not show:
        ``reads the namelist group grp, whose objects the sources do not
        show``.

        Returns None where there are none.
        """
        if not self.unknown_groups:
            return None
        return f"reads the namelist group {', '.join(self.unknown_groups)}, whose objects the sources do not show"


def list_changed_names(statement: Base, scopes: Scopes) -> Changes:
    """
    List the names that a statement, or a construct, may change.

    Those are the names that its changed references start from (see
    ``list_changed_references``): ``w`` and ``mode`` for ``allocate (w(2),
    stat=mode)``. What calls may change is left to ``statement_effects``.
    A READ statement of a namelist group changes the group's objects, which
    it does not name: ``k`` for ``read (buf, nml=grp)`` after ``namelist /grp/
    k`` (see ``Scopes.list_namelist_objects``).
    """
    named = [
        Change(read_base_name(change.node), change.node)
        for change in list_changed_references(statement)
    ]

    # The READ statements of namelist groups.
    objects: set[str] = set()
    unknown: set[str] = set()
    variables: set[Variable | Unknown | None] = set()
    for read in walk(statement, Read_Stmt):
        group = get_namelist_group(read)
        if group is None:
            continue

        found = scopes.list_namelist_objects(group, read)
        if found is None:
            unknown.add(group)
        else:
            objects |= found
            variables |= scopes.list_namelist_variables(group, read)
    return Changes(
        named, frozenset(objects), sorted(unknown), frozenset(variables)
    )
