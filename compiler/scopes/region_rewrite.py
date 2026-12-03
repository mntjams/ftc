"""Write the loops of a region, and the helpers they call, as an entry holds them.

An entry is a procedure of its own. What the loops name comes to it as
arguments under names of its own, arrays with their lower bounds beside them,
and the helpers the loops call stand in it as copies. ``Interface`` says what
an entry is given and how it names it; ``Rewriter`` writes the statements
accordingly.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, NamedTuple, overload

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base

from compiler.frontend.component_bindings import (
    component_access,
    source_scope_for,
)
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    children_of,
    kind_of,
    part_of,
    required_part,
)
from compiler.ir import CompilationError
from compiler.ir.integers import fits_integer
from compiler.scopes.constant_parameters import (
    ConstantParameters,
    integer_constant,
)
from compiler.scopes.helper_closure import (
    declared_pure,
    helper_actuals,
    intrinsic_shadowed,
    same_named,
)
from compiler.scopes.numerical import (
    ARRAY_INQUIRIES,
    DEFAULT_INTEGER,
    DEFAULT_LOGICAL,
    LASTING,
    LOGICAL_TYPES,
    NUMERIC_TYPES,
    UNCERTAIN,
    known_access,
)
from compiler.scopes.section_operations import expand_full_sections

# How the flags are named that stand for stored LOGICAL words in calls.
_FLAG_PREFIX = "fort_region_flag_"
# MIN and MAX, which an entry is given with two operands at a time.
FOLDED_INTRINSICS = frozenset({"min", "max"})

ELEMENT_REFERENCES = (
    "inline helper arrays with lower bounds require element references"
)


class _Text:
    """Statements written as they are, in place of one statement of a tree that is only written out."""

    def __init__(self, text: str):
        self.text = text

    def tofortran(self, tab: str = "", isfix: bool | None = None) -> str:
        return "\n".join(tab + line for line in self.text.split("\n"))

    def __str__(self) -> str:
        return self.text


def logical_field(binding: Binding) -> bool:
    """A default LOGICAL field of the elements of a list: the entry reads the words it is stored in."""
    return "element_field" in binding.attributes and binding.dtype == "logical"


def logical_words(binding: Binding) -> bool:
    """A default LOGICAL array, or such a field of a list: what an entry is given as INTEGER words."""
    return (
        logical_field(binding)
        or (binding.dtype, binding.kind) == DEFAULT_LOGICAL
        and bool(binding.rank)
    )


def numerical_type(binding: Binding) -> str:
    """The type an entry declares for a binding."""
    # The numerical ABI uses default INTEGER and its C-bool LOGICAL model.
    # Their original kinds are checked where the region's interface is made.
    # Real temporaries must retain their precision as well as the array/scalar
    # captures.
    if logical_words(binding):
        return "integer"
    return (
        binding.dtype
        if binding.dtype in {"integer", "logical"}
        else f"{binding.dtype}({binding.kind})"
    )


def element_count(binding: Binding, reference: Base) -> bool:
    """Whether ``reference`` names an array of derived type only to ask for its extent or its bounds: SIZE,
    LBOUND or UBOUND, without DIM or along its one dimension."""
    parent = getattr(getattr(reference, "parent", None), "parent", None)
    if not (
        binding.rank == 1
        and str(binding.dtype).lower().startswith("type")
        and (kind_of(reference) == "Name" or "list" in binding.attributes)
        and kind_of(parent) == "Intrinsic_Function_Reference"
    ):
        return False
    intrinsic, arguments = (
        str(parent.items[0]).lower(),
        children_of(parent.items[1]),
    )
    if not arguments or arguments[0] is not reference:
        return False
    return (intrinsic == "size" and len(arguments) == 1) or (
        intrinsic in {"size", "lbound", "ubound"}
        and len(arguments) == 2
        and str(arguments[1]) == "1"
    )


class ValuedElement(NamedTuple):
    """One element of a short array that comes to an entry as a value."""

    # The element as a scalar capture, named as the source writes the element.
    binding: Binding
    subscript: tuple[int, ...]


class Valued(NamedTuple):
    """A short array that an entry only reads, whose elements come to it as values."""

    array: Binding
    elements: tuple[ValuedElement, ...]


@dataclass
class Interface:
    """What an entry is given and what it keeps for itself, with the names of both."""

    # The entry's own variables, by resource: the scalars the loops set, the procedure's fixed arrays and the
    # short arrays of modules.
    private: dict[str, Binding]
    # The names that are taken in the entry.
    occupied: set[str]
    # The constants that the entry declares or is given.
    constants: ConstantParameters
    # What the entry is given as arguments, by resource.
    captures: dict[str, Binding]
    # The short arrays whose elements come as values, by resource: each with its elements. Those of modules.
    valued: dict[str, Valued]
    module_values: set[str]
    # The name of each capture in the entry, by resource; the captured arrays, by that name; and the name of
    # the lower bound of each of their axes.
    capture_names: dict[str, str] = field(default_factory=lambda: {})
    arrays: dict[str, Binding] = field(default_factory=lambda: {})
    lowers: dict[tuple[str, int], str] = field(default_factory=lambda: {})
    # The name of each helper's copy, by the helper's qualified name; and, by the identity of a helper's array
    # dummy that declares lower bounds, those bounds.
    helper_names: dict[str, str] = field(default_factory=lambda: {})
    helper_lowers: dict[int, tuple[int, ...]] = field(
        default_factory=lambda: {}
    )


def _reference(name: str, subscripts: Sequence[str]) -> str:
    """An element or a section of the array ``name``, written with its subscripts."""
    return name + "(" + ",".join(subscripts) + ")"


def _truth(word: str) -> Base:
    """The LOGICAL value that a stored word stands for."""
    return F.Parenthesis("(" + word + " /= 0)")


def _stored(condition: object, word: str) -> str:
    """The statements that store a LOGICAL value as the word that is one or zero."""
    return f"IF ({condition}) THEN\n  {word} = 1\nELSE\n  {word} = 0\nEND IF"


def _last_index(lower: str, name: str, axis: int) -> Base:
    """The upper bound of an axis of a captured array, from the name of its lower bound and its extent."""
    return F.Level_2_Expr(f"({lower} + (SIZE({name},{axis}) - 1))")


class _Flag(NamedTuple):
    """A LOGICAL variable that stands for a stored word in a call that may change it."""

    name: str
    word: str
    intent: str


class Rewriter:
    """Writes the loops of a region and the helpers they call as an entry holds them.

    Captures go by their names in the entry, arrays are subscripted from one,
    helpers are called by the names of their copies, and constants are the
    entry's own or literal. A tree that is rewritten is left as it is: the
    result is a copy, which is only written out.
    """

    def __init__(
        self,
        analysis: SourceEffects,
        routine: Routine,
        bodies: Sequence[tuple[Routine, Base]],
        interface: Interface,
    ) -> None:
        self.analysis, self.routine, self.bodies, self.interface = (
            analysis,
            routine,
            bodies,
            interface,
        )
        # The index variables of whole-array sections, and the conditions under which the sections conform.
        self.section_variables: list[str] = []
        self.section_guards: list[str] = []
        # Flags that stand for LOGICAL fields in calls that may change them.
        self.flag_variables: list[str] = []

    def indices(
        self, name: str, indices: Sequence[Any], owner: Routine
    ) -> list[str]:
        """The subscripts of a captured array, counted from one in each axis as the entry holds it."""
        if len(indices) != self.interface.arrays[name].rank:
            raise CompilationError(
                "inline numerical array accesses require rank-preserving indices"
            )
        rendered: list[str] = []
        for axis, index in enumerate(indices, 1):
            lower = self.interface.lowers[name, axis]

            if kind_of(index) != "Subscript_Triplet":
                rendered.append(f"({self.rewrite(index, owner)}) - {lower} + 1")
                continue
            start, stop, step = index.items
            try:
                stride = 1 if step is None else owner.scope.constant(step)
            except CompilationError as error:
                raise CompilationError(
                    "inline array slices require a constant nonzero stride"
                ) from error
            if not fits_integer(stride) or not stride:
                raise CompilationError(
                    "inline array slices require a constant nonzero INTEGER stride"
                )
            original_lower = F.Name(lower)
            original_upper = _last_index(lower, name, axis)
            # Fortran uses declared bounds for omitted endpoints regardless of
            # stride. In particular, a(::-1) need not denote a reversed array.
            start = original_lower if start is None else start
            stop = original_upper if stop is None else stop
            # Omitted endpoints above already use normalized descriptor names;
            # transform only original expressions, never synthetic source names.
            first = (
                str(start)
                if start is original_lower or start is original_upper
                else str(self.rewrite(start, owner))
            )
            last = (
                str(stop)
                if stop is original_lower or stop is original_upper
                else str(self.rewrite(stop, owner))
            )
            rendered.append(
                f"({first}) - {lower} + 1 : ({last}) - {lower} + 1 : {stride}"
            )
        return rendered

    def stored_word(self, value: Base, owner: Routine) -> str | None:
        """The word a LOGICAL field of one element of a list is stored in, as the entry names it; None otherwise."""
        captures, names = self.interface.captures, self.interface.capture_names
        if kind_of(value) == "Part_Ref" and kind_of(value.items[0]) == "Name":
            # An element of a default LOGICAL array.
            array = self.analysis._binding(owner.scope, value.items[0])
            if (
                array is None
                or array.root not in captures
                or not logical_words(array)
                or logical_field(array)
            ):
                return None
            return _reference(
                names[array.root],
                self.indices(
                    names[array.root], children_of(value.items[1]), owner
                ),
            )
        if kind_of(value) != "Data_Ref":
            return None
        access = known_access(
            self.analysis,
            source_scope_for(self.analysis, value, owner.scope),
            value,
        )
        if (
            access is None
            or not logical_field(access.binding)
            or access.binding.root not in captures
            or not access.indices
        ):
            return None
        name = names[access.binding.root]
        return _reference(name, self.indices(name, access.indices, owner))

    @overload
    def rewrite(
        self, value: Sequence[Any], owner: Routine
    ) -> Sequence[Any]: ...

    @overload
    def rewrite(self, value: object, owner: Routine) -> object: ...

    def rewrite(self, value: object, owner: Routine) -> object:
        """A copy of a tree of ``owner`` as the entry writes it."""
        if isinstance(value, (tuple, list)):
            return type(value)(self.rewrite(child, owner) for child in value)
        if not isinstance(value, Base):
            return value
        by_kind = self._BY_KIND.get(kind_of(value))
        rewritten = by_kind(self, value, owner) if by_kind is not None else None
        return self._children(value, owner) if rewritten is None else rewritten

    def helper_source(self, qualified: str, helper: Routine) -> list[str]:
        """The lines of a helper's copy in the entry: its statement, its declarations, its statements and its END."""
        statement = part_of(
            helper.scope.node, "Subroutine_Stmt"
        ) or required_part(helper.scope.node, "Function_Stmt")
        header = copy.copy(statement)
        prefix = self.rewrite(statement.items[0], helper)
        if not declared_pure(helper):
            # The analysis found it pure; the entry's own copy says so.
            prefix = F.Prefix(
                ("pure " + str(prefix)) if prefix is not None else "pure"
            )
        header.items = (
            prefix,
            F.Name(self.interface.helper_names[qualified]),
            *statement.items[2:],
        )
        declarations: list[str] = []
        for declaration in children_of(
            part_of(helper.scope.node, "Specification_Part")
        ):
            text = self._helper_declaration(declaration, helper)
            if text is not None:
                declarations.append(text)
        ending = (
            "end function"
            if kind_of(statement) == "Function_Stmt"
            else "end subroutine"
        )
        return [
            str(header),
            *declarations,
            str(self.rewrite(helper.execution, helper)),
            ending,
        ]

    def _helper_declaration(
        self, declaration: Base, helper: Routine
    ) -> str | None:
        """A declaration of a helper as its copy states it; None for one the copy does without."""
        if kind_of(declaration) in {"Implicit_Part", "Comment", "Use_Stmt"}:
            # Original imported constants are resolved below. An unused
            # intrinsic IEEE import does not move its caller's guards.
            return None
        if kind_of(declaration) != "Type_Declaration_Stmt":
            raise CompilationError(
                "unsupported inline numerical helper specification: "
                + kind_of(declaration)
            )
        _dtype, attributes, entities = declaration.items
        captures = self.interface.captures
        # A constant that the entry declares or is given is no longer the helper's own.
        retained = [
            entity
            for entity in children_of(entities)
            if (
                root := helper.scope.bindings[str(entity.items[0]).lower()].root
            )
            not in self.interface.constants.names
            and not (
                root in captures and "parameter" in captures[root].attributes
            )
        ]
        if not retained:
            return None
        entities = copy.copy(entities)
        entities.items = tuple(retained)
        own = [
            helper.scope.bindings[str(entity.items[0]).lower()]
            for entity in children_of(entities)
        ]
        if any(id(binding) in self.interface.helper_lowers for binding in own):
            attributes, entities.items = self._from_one(
                attributes, retained, own
            )
        if any(binding.attributes & (LASTING | UNCERTAIN) for binding in own):
            raise CompilationError(
                "inline numerical helper storage association is unsupported"
            )
        # A helper's own variables are not passed to the entry: a LOGICAL of any kind is a flag in it.
        if any(
            (binding.dtype, binding.kind) not in NUMERIC_TYPES | LOGICAL_TYPES
            for binding in own
        ):
            raise CompilationError(
                "unsupported inline numerical helper declaration type"
            )
        if any(
            binding.signature()[:2] != own[0].signature()[:2] for binding in own
        ):
            raise CompilationError(
                "inline numerical helper declaration has inconsistent type"
            )
        updated = copy.copy(declaration)
        updated.items = (
            F.Intrinsic_Type_Spec(numerical_type(own[0])),
            self.rewrite(attributes, helper),
            self.rewrite(entities, helper),
        )
        return str(updated)

    def _from_one(
        self,
        attributes: Base | None,
        entities: Sequence[Base],
        own: Sequence[Binding],
    ) -> tuple[Base | None, tuple[Base, ...]]:
        """The attributes and entities of a declaration whose array dummies with lower bounds are declared from one.

        A DIMENSION attribute gives its shape to each entity, which then says it itself.
        """
        shared = (
            next(
                (
                    item
                    for item in children_of(attributes)
                    if kind_of(item) == "Dimension_Attr_Spec"
                ),
                None,
            )
            if attributes is not None
            else None
        )
        rebased: list[Base] = []
        for entity, binding in zip(entities, own, strict=True):
            if id(binding) in self.interface.helper_lowers:
                entity = copy.copy(entity)
                entity.items = (
                    entity.items[0],
                    F.Array_Spec(",".join(":" * binding.rank)),
                    *entity.items[2:],
                )
            elif entity.items[1] is None and shared is not None:
                entity = copy.copy(entity)
                entity.items = (
                    entity.items[0],
                    shared.items[1],
                    *entity.items[2:],
                )
            elif entity.items[1] is None and binding.rank:
                raise CompilationError(
                    "inline helper array declaration is not understood"
                )
            rebased.append(entity)
        if shared is not None:
            # The other attributes stay as they were parsed: CONTIGUOUS is none the older standard knows.
            kept = [
                item for item in children_of(attributes) if item is not shared
            ]
            attributes = copy.copy(attributes) if kept else None
            if attributes is not None:
                attributes.items = tuple(kept)
        return attributes, tuple(rebased)

    def _assignment(self, value: Base, owner: Routine) -> object | None:
        word = self.stored_word(value.items[0], owner)
        if word is not None:
            # A LOGICAL field is stored as the word that is true or false.
            return _Text(_stored(self.rewrite(value.items[2], owner), word))
        if owner is not self.routine:
            return None
        target = value.items[0]
        base = target.items[0] if kind_of(target) == "Part_Ref" else target
        target_binding = self.analysis._binding(owner.scope, base)
        bounded = kind_of(target) == "Part_Ref" and any(
            kind_of(index) == "Subscript_Triplet"
            and any(child is not None for child in index.items)
            for index in children_of(target.items[1])
        )
        if bounded or (
            target_binding and target_binding.root in self.interface.private
        ):
            return None
        expanded = expand_full_sections(
            self.analysis,
            self.routine,
            value,
            self.section_variables,
            self.section_guards,
        )
        return None if expanded is None else self.rewrite(expanded, owner)

    def _if_stmt(self, value: Base, owner: Routine) -> object:
        # An action that takes several statements, such as the loop a whole section becomes, needs the construct.
        action = self.rewrite(value.items[1], owner)
        if isinstance(action, _Text) or hasattr(action, "content"):
            return _Text(
                f"IF ({self.rewrite(value.items[0], owner)}) THEN\n{action.tofortran('  ')}\nEND IF"
            )
        result = copy.copy(value)
        result.items = (self.rewrite(value.items[0], owner), action)
        return result

    def _call(self, value: Base, owner: Routine) -> object | None:
        helper, actuals = helper_actuals(self.analysis, owner, value)
        if helper is None:
            return None
        flags: dict[int, _Flag] = {}
        for formal, actual in zip(helper.arguments, actuals, strict=False):
            word = (
                self.stored_word(actual, owner) if actual is not None else None
            )
            declared = helper.scope.bindings.get(formal)
            if word is not None and (
                declared is None or declared.intent != "in"
            ):
                flags[id(actual)] = _Flag(
                    self._flag_name(),
                    word,
                    declared.intent
                    if declared is not None and declared.intent
                    else "inout",
                )
                self.flag_variables.append(flags[id(actual)].name)
        if not flags:
            return self._helper_call(value, helper, owner)

        def argument(item: Base) -> object:
            # A flag stands for the field, whether the call hands it in its place or with the dummy's keyword.
            if (
                kind_of(item) == "Actual_Arg_Spec"
                and id(item.items[1]) in flags
            ):
                spec = copy.copy(item)
                spec.items = (
                    item.items[0],
                    F.Name(flags[id(item.items[1])].name),
                )
                return spec
            return (
                F.Name(flags[id(item)].name)
                if id(item) in flags
                else self.rewrite(item, owner)
            )

        # The call may change a LOGICAL field: it is given a flag of its own, which holds the field's
        # value before the call unless the call only sets it, and whose value the field takes after.
        arguments = copy.copy(value.items[1])
        arguments.items = tuple(argument(item) for item in value.items[1].items)
        call = copy.copy(value)
        call.items = (
            F.Name(self.interface.helper_names[helper.qualified]),
            arguments,
            *value.items[2:],
        )
        return _Text(
            "\n".join(
                [
                    *(
                        f"{flag.name} = ({flag.word} /= 0)"
                        for flag in flags.values()
                        if flag.intent != "out"
                    ),
                    str(call),
                    *(_stored(flag.name, flag.word) for flag in flags.values()),
                ]
            )
        )

    def _flag_name(self) -> str:
        """A name for the next flag that no name of the region or its helpers is."""
        number = len(self.flag_variables)
        while (
            name := _FLAG_PREFIX + str(number)
        ) in self.interface.occupied or name in self.flag_variables:
            number += 1
        return name

    def _helper_call(
        self, value: Base, helper: Routine, owner: Routine
    ) -> Base:
        """A call or a reference of a helper, which the entry holds a copy of under a name of its own."""
        result = copy.copy(value)
        result.items = (
            F.Name(self.interface.helper_names[helper.qualified]),
            self.rewrite(value.items[1], owner),
            *value.items[2:],
        )
        return result

    def _helper_reference(self, value: Base, owner: Routine) -> object | None:
        helper, _ = helper_actuals(self.analysis, owner, value)
        return (
            None if helper is None else self._helper_call(value, helper, owner)
        )

    def _data_ref(self, value: Base, owner: Routine) -> object:
        access = component_access(
            self.analysis,
            source_scope_for(self.analysis, value, owner.scope),
            value,
        )
        binding = access.binding
        if binding.root not in self.interface.captures:
            raise CompilationError(
                "inline field is not a proved original capture"
            )
        name = self.interface.capture_names[binding.root]
        if not access.indices:
            return F.Name(name)
        element = _reference(name, self.indices(name, access.indices, owner))
        return (
            _truth(element) if logical_field(binding) else F.Part_Ref(element)
        )

    def _keep(self, value: Base, owner: Routine) -> object:
        return value

    def _copy(self, value: Base, owner: Routine) -> object:
        return copy.copy(value)

    def _second_item(self, value: Base, owner: Routine) -> object:
        """A node of two parts whose first is syntax: the keyword of an argument, or the DO of a loop's statement."""
        result = copy.copy(value)
        result.items = (value.items[0], self.rewrite(value.items[1], owner))
        return result

    def _intrinsic(self, value: Base, owner: Routine) -> object | None:
        intrinsic = str(value.items[0]).lower()
        if intrinsic_shadowed(self.analysis, owner, intrinsic):
            raise CompilationError(
                "inline numerical intrinsic is shadowed: " + intrinsic
            )
        if (
            intrinsic in FOLDED_INTRINSICS
            and len(children_of(value.items[1])) > 2
        ):
            # One operand after another with the result so far, as the native compiler takes them.
            operands = [
                str(self.rewrite(item, owner))
                for item in children_of(value.items[1])
            ]
            folded = operands[0]
            for operand in operands[1:]:
                folded = f"{intrinsic.upper()}({folded}, {operand})"
            return F.Intrinsic_Function_Reference(folded)
        return (
            self._inquiry(value, owner, intrinsic)
            if intrinsic in ARRAY_INQUIRIES
            else None
        )

    def _inquiry(self, value: Base, owner: Routine, intrinsic: str) -> object:
        """LBOUND, UBOUND or SIZE of a captured array, by the bounds and the extents the entry is given."""
        captures, names = self.interface.captures, self.interface.capture_names
        arguments = children_of(value.items[1])
        original_array = (
            self.analysis._binding(
                source_scope_for(self.analysis, arguments[0], owner.scope),
                arguments[0],
            )
            if arguments and kind_of(arguments[0]) in {"Name", "Data_Ref"}
            else None
        )
        if original_array is not None and element_count(
            original_array, arguments[0]
        ):
            # Every element field has the extent of its array of derived type, along its last axis: a
            # vector field has its own axis ahead of it.
            fields = sorted(
                (name, captures[root].rank)
                for root, name in names.items()
                if getattr(captures[root], "component_object", None) is not None
                and captures[root].component_object.root == original_array.root
                and "element_field" in captures[root].attributes
            )
            if not fields:
                raise CompilationError(
                    "SIZE of an array of derived type needs one of its fields in the region"
                )
            name, rank = fields[0]
            if intrinsic == "size":
                return F.Intrinsic_Function_Reference(
                    f"SIZE({name})" if rank == 1 else f"SIZE({name},{rank})"
                )
            # The field is given the bounds of its array along that axis.
            lower = self.interface.lowers[name, rank]
            return (
                F.Name(lower)
                if intrinsic == "lbound"
                else _last_index(lower, name, rank)
            )
        if (
            original_array is None
            or original_array.root not in captures
            or not original_array.rank
        ):
            raise CompilationError(
                "inline array inquiry requires an original array descriptor"
            )
        if (
            owner is not self.routine
            and original_array is owner.scope.bindings.get(original_array.name)
            and not same_named(
                self.analysis,
                self.routine,
                owner,
                original_array.name,
                self.bodies,
            )
        ):
            # The dummy of a helper has the descriptor of whatever it is handed.
            raise CompilationError(
                "inline array inquiry of a helper's dummy needs the array of that name"
            )
        name = names[original_array.root]
        if intrinsic == "size":
            # Full-layout shape is unchanged by coordinate rebasing.
            result = copy.copy(value)
            actuals = copy.copy(value.items[1])
            actuals.items = (F.Name(name), *self.rewrite(arguments[1:], owner))
            result.items = (value.items[0], actuals)
            return result
        if (
            len(arguments) != 2
            or kind_of(arguments[1]) != "Int_Literal_Constant"
        ):
            raise CompilationError(
                "inline bounds inquiries require a constant scalar DIM"
            )
        axis = int(str(arguments[1]).split("_")[0])
        if (name, axis) not in self.interface.lowers:
            raise CompilationError(
                "inline bounds inquiry DIM is outside the original rank"
            )
        lower = self.interface.lowers[name, axis]
        return (
            F.Name(lower)
            if intrinsic == "lbound"
            else _last_index(lower, name, axis)
        )

    def _part_ref(self, value: Base, owner: Routine) -> object | None:
        helper, _ = helper_actuals(self.analysis, owner, value)
        if helper is not None:
            return self._helper_call(value, helper, owner)
        interface = self.interface
        binding = self.analysis._binding(owner.scope, value.items[0])
        # A dummy or a local of a helper is the helper's, whatever array of the region goes by the same name.
        captured_array = (
            binding is not None
            and binding.root in interface.captures
            and binding.rank
            and not (
                owner is not self.routine
                and binding is owner.scope.bindings.get(binding.name)
            )
        )
        private_array = (
            binding is not None
            and binding.rank
            and (
                binding.root in interface.private
                or binding.root in interface.constants.names
                or binding is owner.scope.bindings.get(binding.name)
            )
        )
        if not captured_array and not private_array:
            name = str(value.items[0]).lower()
            found = (
                self.analysis._candidates(
                    source_scope_for(self.analysis, value, owner.scope),
                    value.items[0],
                )
                if name == "ieee_is_nan"
                and len(children_of(value.items[1])) == 1
                else ()
            )
            if found and all(
                item.removeprefix("$intrinsic::").startswith(
                    "ieee_arithmetic::"
                )
                for item in found
            ):
                # IEEE_IS_NAN of IEEE_ARITHMETIC, the intrinsic module or a source module that stands in
                # for it where the compiler has none: the comparison that only a NaN fails.
                operand = str(
                    self.rewrite(children_of(value.items[1])[0], owner)
                )
                return F.Expr(f"(({operand}) /= ({operand}))")
            if intrinsic_shadowed(self.analysis, owner, name):
                raise CompilationError(
                    "inline numerical intrinsic is shadowed: " + name
                )
        if captured_array:
            name = interface.capture_names[binding.root]
            indices = children_of(value.items[1])
            element = _reference(name, self.indices(name, indices, owner))
            if not logical_words(binding):
                return F.Part_Ref(element)
            if any(kind_of(index) == "Subscript_Triplet" for index in indices):
                raise CompilationError(
                    "a LOGICAL array is read by its elements: " + binding.root
                )
            return _truth(element)
        if binding is not None and id(binding) in interface.helper_lowers:
            indices = children_of(value.items[1])
            if len(indices) != binding.rank or any(
                kind_of(index) == "Subscript_Triplet" for index in indices
            ):
                raise CompilationError(ELEMENT_REFERENCES)
            rendered = [
                f"({self.rewrite(index, owner)}) - ({lower}) + 1"
                for index, lower in zip(
                    indices, interface.helper_lowers[id(binding)], strict=True
                )
            ]
            return F.Part_Ref(_reference(str(value.items[0]), rendered))
        return None

    def _name(self, value: Base, owner: Routine) -> object | None:
        # In a helper function, its name stands for its result, which takes the helper's new name; in the
        # region's own function it is the result variable, a scalar like any other.
        statement = (
            part_of(owner.scope.node, "Function_Stmt")
            if owner is not self.routine
            else None
        )
        if (
            statement is not None
            and statement.items[3] is None
            and str(value).lower() == str(statement.items[1]).lower()
        ):
            return F.Name(self.interface.helper_names[owner.qualified])
        binding = self.analysis._binding(owner.scope, value)
        if binding is None and owner.scope.kinds.has_constant(
            str(value).lower()
        ):
            # A kind of an intrinsic module (``real32``): the region's own module has no USE that names it.
            return F.Int_Literal_Constant(str(owner.scope.constant(value)))
        if not binding or "parameter" not in binding.attributes:
            return None
        if binding.root in self.interface.constants.names:
            return F.Name(self.interface.constants.names[binding.root])
        if binding.root in self.interface.captures:
            return F.Name(self.interface.capture_names[binding.root])
        if (
            owner is not self.routine
            and binding is owner.scope.bindings.get(binding.name)
        ) or binding.dtype == "real":
            return copy.copy(value)
        # Resolve kinds/constants in the original lexical scope; a new
        # module cannot silently acquire a same-spelling imported value.
        if (binding.dtype, binding.kind) != DEFAULT_INTEGER:
            raise CompilationError(
                "inline numerical constants currently require default INTEGER"
            )
        return integer_constant(owner.scope, value)

    def _literal(self, value: Base, owner: Routine) -> object | None:
        if value.items[1] is None:
            return None
        result = copy.copy(value)
        result.items = (
            value.items[0],
            str(owner.scope.constant(value.items[1])),
        )
        return result

    def _children(self, value: Base, owner: Routine) -> object:
        """A copy of a node with its parts rewritten."""
        result = copy.copy(value)
        for attribute in ("content", "items"):
            if hasattr(value, attribute):
                setattr(
                    result,
                    attribute,
                    self.rewrite(getattr(value, attribute), owner),
                )
        return result

    # What rewrites a node of each kind; a node of another kind, or one that these leave (None), is copied with
    # its parts rewritten.
    _BY_KIND: ClassVar[
        dict[str, Callable[[Rewriter, Base, Routine], object | None]]
    ] = {
        "Assignment_Stmt": _assignment,
        "If_Stmt": _if_stmt,
        "Call_Stmt": _call,
        "Data_Ref": _data_ref,
        "Comment": _keep,
        "End_Do_Stmt": _copy,
        "Actual_Arg_Spec": _second_item,
        "Nonlabel_Do_Stmt": _second_item,
        "Intrinsic_Function_Reference": _intrinsic,
        "Part_Ref": _part_ref,
        "Function_Reference": _helper_reference,
        "Structure_Constructor": _helper_reference,
        "Name": _name,
        "Real_Literal_Constant": _literal,
        "Int_Literal_Constant": _literal,
    }
