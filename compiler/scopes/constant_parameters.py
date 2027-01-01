"""
Carry immutable source constants into extracted entry nests.

Initializers retain their Fortran types and expressions. Unsupported scalar
initializers can instead supply their original Fortran value through a visible,
read-only scalar capture; a constant that the calling routine does not see, such
as one a called routine declares for itself, supplies it through its
initializer, written as the call can evaluate it. Array initializers retain the
complete constant proof. Values are never folded using Python floating-point
arithmetic.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, NamedTuple, overload

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base

from compiler.frontend.syntax import (
    find_dimension,
    find_entity_shape,
    find_part,
    get_intrinsic_type_spec,
    kind_of,
    list_children,
    parse_alone,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.integers import fits_integer, write_integer
from compiler.scopes.numerical import (
    DEFAULT_INTEGER,
    NUMERIC_TYPES,
    resolve_resource_binding,
    write_constant_shape,
)
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)

# How deep the declarations of constants may refer to others.
_DEPTH = 16

# How many constants an entry takes in.
_CONSTANTS = 256

# How many nodes the expressions of an entry's constants may have in all.
_VISITS = 4096

# The name of a constant that an entry declares, before its number.
_CONSTANT_PREFIX = "fort_region_constant_"

# The name of a place in an expression that the expression of another constant
# takes, before its numbers.
_PLACE_PREFIX = "fort_at_call_"

# The intrinsic functions that a constant an entry declares may call.
_CONVERSIONS = frozenset({"real", "int"})

# The nodes that no initializer may hold.
_UNBOUNDED = frozenset(
    {"Ac_Implied_Do", "Function_Reference", "Structure_Constructor", "Data_Ref"}
)

# The nodes that an initializer which the calling routine evaluates may not hold
# either.
_ELEMENTS = frozenset({"Part_Ref", "Array_Constructor"})

# The diagnostics that more than one place raises.
_OPERANDS = "inline initializer requires original constant operands"
_BOUNDED = "inline constant initializer requires bounded numeric expressions"
_NOT_INTRINSIC = (
    "inline constant initializer calls a name that is not surely intrinsic"
)


@dataclass(frozen=True)
class ConstantParameters:
    """The constants that an entry declares for itself or is given."""

    # The name of each constant that the entry declares, by resource, such as
    # ``{"m::half": "fort_region_constant_0"}``.
    names: dict[str, str]

    # The declarations of those constants, in the order that lets each name what
    # it needs.
    declarations: tuple[str, ...]

    # The SHA-256 of the declarations and of the sources they come from.
    # Empty where the entry has no constant.
    identity: str

    # The scalar constants that the entry is given as values.
    scalar_captures: tuple[Binding, ...] = ()

    # For a captured constant that the calling routine cannot name: its resource
    # and the expression that has its value there.
    evaluated: tuple[tuple[str, str], ...] = ()


def evaluate_integer_constant(scope: Scope, value: Base) -> F.Level_2_Expr:
    """
    Evaluate an INTEGER constant expression of ``scope`` to a literal.

    For ``2 * n`` where the scope sees ``integer, parameter :: n = 4``, it is
    the literal ``8``.

    Raises ``CompilationError`` when the expression has no constant value, or
    one that is not a default INTEGER's.
    """
    result = scope.evaluate_constant(value)
    if not fits_integer(result):
        raise CompilationError(
            "inline constant exceeds the existing INTEGER ABI"
        )
    return parse_alone(F.Level_2_Expr, write_integer(result))


class _UnsupportedInitializer(CompilationError):
    """
    Raised for an initializer that an entry cannot hold in a declaration of its
    own.
    """


def _is_default_integer(binding: Binding) -> bool:
    """
    Tell whether a constant is a default INTEGER scalar.

    The value of such a constant takes its place.
    """
    return not binding.rank and (binding.dtype, binding.kind) == DEFAULT_INTEGER


def _is_surely_intrinsic(
    analysis: SourceEffects, name: str, scope: Scope
) -> bool:
    """
    Tell whether a name can only mean the intrinsic routine in a scope.

    Nothing else is called so there.
    """
    return not (
        analysis._find_binding(scope, name)
        or analysis._list_candidates(scope, name)
        or analysis._has_unknown_exports(scope)
    )


def _read_parameter_declaration(
    analysis: SourceEffects, binding: Binding
) -> tuple[Scope, Base]:
    """
    Read where a constant is declared and what it is initialized with.

    For ``half`` of ``real(dp), parameter :: half = 0.5_dp`` in a module
    ``m``, returns the scope of ``m`` and the expression ``0.5_dp``.

    Raises ``CompilationError`` unless a module or a routine declares the
    constant, with an initializer and with the type and the shape that
    ``binding`` has.
    """
    refusal = CompilationError(
        "inline constant requires its original declaring scope"
    )
    scope = binding.declaring_scope
    if scope is None:
        raise refusal

    owner = getattr(scope, "qualified", scope.module)
    routine = analysis.numerical_helpers.get(owner)
    declaring = (
        routine.scope if routine is not None else analysis.modules.get(owner)
    )

    # Only a constant that a module or a routine declares is outlined: not one
    # of a BLOCK, and not an ASSOCIATE name for one.
    if (
        scope is not declaring
        or scope.bindings.get(binding.name) is not binding
        or binding.root != owner + "::" + binding.name
    ):
        raise refusal

    for node in list_children(find_part(scope.node, "Specification_Part")):
        if kind_of(node) != "Type_Declaration_Stmt":
            continue

        dtype, attributes, entities = node.items
        if not any(
            str(item).lower() == "parameter"
            for item in list_children(attributes)
        ):
            continue

        for entity in list_children(entities):
            if (
                str(entity.items[0]).lower() == binding.name
                and entity.items[3] is not None
            ):
                shape = find_entity_shape(entity, find_dimension(attributes))
                axes = tuple(list_children(shape))
                if (
                    len(axes) != binding.rank
                    or len(binding.shape_nodes) != len(axes)
                    or any(
                        left is not right
                        for left, right in zip(
                            axes, binding.shape_nodes, strict=True
                        )
                    )
                    or kind_of(dtype) != "Intrinsic_Type_Spec"
                ):
                    raise CompilationError(
                        "inline constant descriptor differs from its original declaration"
                    )

                base, width = get_intrinsic_type_spec(
                    dtype,
                    scope.kinds,
                    SourceLocation(FileLine(str(scope.path)), ()),
                )
                if (base, width) != (binding.dtype, binding.kind):
                    raise CompilationError(
                        "inline constant type differs from its original declaration"
                    )
                return scope, entity.items[3].items[1]
    raise CompilationError("inline constant requires its original initializer")


class _Checkpoint(NamedTuple):
    """
    What an outline holds before it tries a constant, to go back to where the
    constant cannot be declared.
    """

    names: dict[str, str]
    ordered: list[tuple[str, str]]
    active: set[str]
    occupied: set[str]


class _Outline:
    """
    The constants that an entry declares for itself or is given, taken from
    their original declarations.

    A constant the entry declares brings the constants its initializer names
    with it. One whose initializer the entry cannot hold is given to the entry
    as a value: read where the entry is called, or, where the calling routine
    does not see it, evaluated there from its initializer.
    """

    def __init__(
        self, analysis: SourceEffects, routine: Routine, occupied: set[str]
    ) -> None:
        self.analysis, self.routine = analysis, routine

        # The names taken in the entry, which the constants' names join.
        self.occupied = occupied

        # The name of each constant the entry declares, by resource.
        self.names: dict[str, str] = {}

        # The resource and the declaration of each of those constants, in the
        # order that lets each name what it needs.
        self.ordered: list[tuple[str, str]] = []

        # The resources of the constants whose declarations are being followed.
        self.active: set[str] = set()

        # The constants the entry is given.
        self.captures: list[Binding] = []

        # Of those, the ones evaluated at the call: the resource of each and
        # its expression.
        self.evaluated: list[tuple[str, str]] = []

        # What the identity of the entry owes to each constant it is given.
        self.authority: list[str] = []

        # How many nodes of initializers were copied so far (see ``_VISITS``).
        self.visits = 0

    def make_checkpoint(self) -> _Checkpoint:
        return _Checkpoint(
            dict(self.names),
            list(self.ordered),
            set(self.active),
            set(self.occupied),
        )

    def restore(self, checkpoint: _Checkpoint) -> None:
        """
        Discard what was declared since the checkpoint.

        No part of a closure outlives a constant it failed for.
        """
        self.names.clear()
        self.names.update(checkpoint.names)
        self.ordered[:] = checkpoint.ordered
        self.active.clear()
        self.active.update(checkpoint.active)
        self.occupied.clear()
        self.occupied.update(checkpoint.occupied)

    def require(self, binding: Binding, depth: int) -> str:
        """
        Declare a constant in the entry, with what its initializer names.

        Returns the name of the constant in the entry. For ``half`` of
        ``real(dp), parameter :: half = 0.5_dp``, where ``dp`` is 8, it
        returns ``fort_region_constant_0`` and the entry declares:

            real(8), parameter :: fort_region_constant_0 = 0.5_8

        A constant that the initializer names, such as ``half`` in
        ``quarter = half / 2``, is declared before this one, and the
        initializer names it as the entry does. A default INTEGER scalar that
        the initializer names is written as its value. ``depth`` counts the
        constants through which this one was reached.

        Raises ``_UnsupportedInitializer`` for an initializer that the entry
        cannot hold, and ``CompilationError`` for a constant that is neither a
        numeric scalar nor a numeric constant array.
        """
        if binding.root in self.active or depth >= _DEPTH:
            raise CompilationError(
                "inline constant closure is cyclic or exceeds the depth budget"
            )

        if binding.root in self.names:
            return self.names[binding.root]

        if (
            "parameter" not in binding.attributes
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
            or binding.rank > 1
        ):
            raise CompilationError(
                "inline constants require scalar or bounded rank-one numeric PARAMETER storage"
            )

        if len(self.names) >= _CONSTANTS:
            raise CompilationError(
                "inline constant closure exceeds the declaration budget"
            )

        name = _CONSTANT_PREFIX + str(len(self.names))
        if name in self.occupied:
            raise CompilationError(
                "inline constant namespace conflicts with original source"
            )

        self.occupied.add(name)
        self.names[binding.root] = name
        self.active.add(binding.root)
        scope, initializer = _read_parameter_declaration(self.analysis, binding)
        shape = (
            write_constant_shape(self.routine, binding) if binding.rank else ()
        )

        def refuse(kind: str, value: Base) -> None:
            if kind in _UNBOUNDED:
                raise _UnsupportedInitializer(_BOUNDED)

            if kind == "Intrinsic_Function_Reference":
                called = str(value.items[0]).lower()
                if called not in _CONVERSIONS or not _is_surely_intrinsic(
                    self.analysis, called, scope
                ):
                    raise _UnsupportedInitializer(
                        "inline constant initializer requires proved numeric conversions"
                    )

        def replace_name(value: Base) -> object:
            other = self.analysis._find_binding(scope, value)
            if other is None or "parameter" not in other.attributes:
                raise CompilationError(_OPERANDS)

            if _is_default_integer(other):
                return evaluate_integer_constant(scope, value)
            return F.Name(self.require(other, depth + 1))

        rendered = self._copy_initializer(
            initializer, scope, replace_name, refuse, keywords=True
        )
        self.active.remove(binding.root)

        dtype = (
            "integer" if binding.dtype == "integer" else f"real({binding.kind})"
        )
        dimensions = "(" + ",".join(shape) + ")" if shape else ""
        self.ordered.append(
            (
                binding.root,
                f"{dtype}, parameter :: {name}{dimensions} = {rendered}",
            )
        )
        return name

    def write_at_call(self, binding: Binding, depth: int) -> str:
        """
        Write a scalar constant as an expression that its entry's caller can
        evaluate.

        The expression holds literals and intrinsic functions only, and has
        the constant's type. For ``mine`` of

            real(dp), parameter :: third = 1.0_dp / 3
            real(dp), parameter :: mine = sqrt(third) * 2 * n

        where ``dp`` is 8 and ``n`` is the INTEGER constant 4:

            real(SQRT(real(1.0_8 / 3, 8)) * 2 * 4, 8)

        The calling routine evaluates it, in Fortran: what it names must mean
        there what it means where the constant is declared. ``depth`` counts the
        constants through which this one was reached.
        """
        if (
            depth >= _DEPTH
            or binding.rank
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
        ):
            raise CompilationError(
                "inline scalar PARAMETER cannot be evaluated where its entry is called: "
                + binding.root
            )

        scope, initializer = _read_parameter_declaration(self.analysis, binding)

        # The expression of each constant that the initializer names, by the
        # place that stands for it in the text.
        parts: dict[str, str] = {}

        def refuse(kind: str, value: Base) -> None:
            if kind == "Intrinsic_Function_Reference":
                called = str(value.items[0]).lower()
                if not _is_surely_intrinsic(
                    self.analysis, called, scope
                ) or not _is_surely_intrinsic(
                    self.analysis, called, self.routine.scope
                ):
                    raise CompilationError(_NOT_INTRINSIC)
            elif kind in _UNBOUNDED | _ELEMENTS:
                raise CompilationError(_BOUNDED)

        def replace_name(value: Base) -> object:
            other = self.analysis._find_binding(scope, value)
            if (
                other is None
                or "parameter" not in other.attributes
                or other.rank
            ):
                raise CompilationError(_OPERANDS)

            if _is_default_integer(other):
                return evaluate_integer_constant(scope, value)

            # A name of its own for the constant's expression, which takes its
            # place in the text.
            place = f"{_PLACE_PREFIX}{len(parts)}_{depth}"
            parts[place] = self.write_at_call(other, depth + 1)
            return F.Name(place)

        text = str(
            self._copy_initializer(
                initializer, scope, replace_name, refuse, keywords=False
            )
        )
        for place, part in parts.items():
            text = text.replace(place, part)

        convert = "int" if binding.dtype == "integer" else "real"
        if not _is_surely_intrinsic(self.analysis, convert, self.routine.scope):
            raise CompilationError(_NOT_INTRINSIC)
        return f"{convert}({text}, {binding.kind})"

    def capture(self, binding: Binding) -> None:
        """
        Give the entry a scalar constant as a value.

        The call of the entry reads the constant where the calling routine sees
        it, and evaluates its initializer where it does not (see
        ``write_at_call``).
        """
        if (
            binding.rank
            or "parameter" not in binding.attributes
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
        ):
            raise CompilationError(
                "inline scalar PARAMETER requires its supported original numeric type"
            )

        try:
            visible = resolve_resource_binding(
                self.analysis, self.routine, binding.root
            )
        except CompilationError:
            # The calling routine does not see it: a constant of a routine it
            # calls.
            # It can still evaluate what the constant is declared as.
            self.evaluated.append(
                (binding.root, self.write_at_call(binding, 0))
            )
            self.captures.append(binding)
            self.authority.append(
                binding.root
                + "\0"
                + self.evaluated[-1][1]
                + "\0"
                + self.analysis.sources[
                    str(
                        _read_parameter_declaration(self.analysis, binding)[
                            0
                        ].path
                    )
                ]
            )
            return

        if visible is not binding:
            raise CompilationError(
                "inline scalar PARAMETER requires its original visible binding"
            ) from None

        scope, initializer = _read_parameter_declaration(self.analysis, binding)
        self.captures.append(binding)
        self.authority.append(
            binding.root
            + "\0"
            + str(initializer)
            + "\0"
            + self.analysis.sources[str(scope.path)]
        )

    def build_parameters(self) -> ConstantParameters:
        """
        Build the record of what was collected.

        Its identity covers the declarations and the sources they come from.
        """
        # Include original dependency files and normalized declarations:
        # configured initializers can differ even when their original edit
        # target is unchanged.
        authority = "\0".join(
            [
                *(root + "\0" + text for root, text in self.ordered),
                *self.authority,
            ]
        )
        return ConstantParameters(
            self.names,
            tuple(text for _, text in self.ordered),
            sha256(authority.encode()).hexdigest(),
            tuple(self.captures),
            tuple(self.evaluated),
        )

    def _count_visit(self) -> None:
        self.visits += 1
        if self.visits > _VISITS:
            raise CompilationError(
                "inline constant initializer exceeds the expression budget"
            )

    @overload
    def _copy_initializer(
        self,
        value: tuple[Any, ...],
        scope: Scope,
        replace_name: Callable[[Base], object],
        refuse: Callable[[str, Base], None],
        *,
        keywords: bool,
    ) -> tuple[Any, ...]: ...

    @overload
    def _copy_initializer(
        self,
        value: object,
        scope: Scope,
        replace_name: Callable[[Base], object],
        refuse: Callable[[str, Base], None],
        *,
        keywords: bool,
    ) -> object: ...

    def _copy_initializer(
        self,
        value: object,
        scope: Scope,
        replace_name: Callable[[Base], object],
        refuse: Callable[[str, Base], None],
        *,
        keywords: bool,
    ) -> object:
        """
        Copy an initializer of ``scope`` with its kinds written as literals.

        ``0.5_dp`` becomes ``0.5_8`` where ``dp`` is 8 in the scope.

        ``replace_name`` gives what takes the place of a name, and ``refuse``
        raises for a node, of the kind it is told, that the result may not hold.
        ``keywords`` says whether the keyword of an argument is syntax; else
        it is read as a name like any other.
        """
        self._count_visit()
        if isinstance(value, (tuple, list)):
            return type(value)(
                self._copy_initializer(
                    child, scope, replace_name, refuse, keywords=keywords
                )
                for child in value
            )

        if not isinstance(value, Base):
            return value

        kind = kind_of(value)
        if kind == "Name":
            return replace_name(value)

        refuse(kind, value)
        if kind == "Kind_Selector":
            return parse_alone(
                F.Kind_Selector,
                "(kind="
                + str(
                    scope.kinds.evaluate_constant(
                        value.items[1],
                        SourceLocation(FileLine(str(scope.path)), ()),
                    )
                )
                + ")",
            )

        result = copy.copy(value)
        if kind == "Actual_Arg_Spec" and keywords:
            result.items = (
                value.items[0],
                self._copy_initializer(
                    value.items[1],
                    scope,
                    replace_name,
                    refuse,
                    keywords=keywords,
                ),
            )
        elif (
            kind in {"Real_Literal_Constant", "Int_Literal_Constant"}
            and value.items[1] is not None
        ):
            result.items = (
                value.items[0],
                str(scope.evaluate_constant(value.items[1])),
            )
        elif hasattr(value, "items"):
            result.items = self._copy_initializer(
                value.items, scope, replace_name, refuse, keywords=keywords
            )
        return result


def outline_constants(
    analysis: SourceEffects,
    routine: Routine,
    bindings: Iterable[Binding],
    occupied: set[str],
) -> ConstantParameters:
    """
    Collect the constants among ``bindings`` for an entry of ``routine``.

    Each constant is declared in the entry with the constants its initializer
    names, read from their original declarations, or is given to the entry as a
    value where the entry cannot hold its initializer. A default INTEGER
    scalar whose value the compiler can compute is left out: its value takes
    its place. How far declarations are followed is bounded (see ``_DEPTH``,
    ``_CONSTANTS`` and ``_VISITS``). ``occupied`` holds the names taken in the
    entry, and gets those of the declared constants.

    Raises ``CompilationError`` for a constant that can be neither declared
    nor given, such as a constant array whose initializer the entry cannot
    hold.
    """
    selected: list[Binding] = []
    for binding in bindings:
        if "parameter" not in binding.attributes:
            continue

        if _is_default_integer(binding):
            # Retain the existing exact INTEGER substitution where available.
            # Other original scalar initializers need the same capture proof
            # as REAL constants; they are not evaluated by a Python fallback.
            scope = binding.declaring_scope
            try:
                if scope is not None:
                    scope.evaluate_constant(F.Name(binding.name))
                    continue
            except CompilationError:
                pass

        selected.append(binding)

    if not selected:
        return ConstantParameters({}, (), "")

    outline = _Outline(analysis, routine, occupied)
    for binding in sorted(selected, key=lambda item: item.root):
        checkpoint = outline.make_checkpoint()
        try:
            outline.require(binding, 0)
        except _UnsupportedInitializer:
            if binding.rank:
                # A constant array cannot depend on a runtime dummy argument.
                raise

            outline.restore(checkpoint)
            outline.capture(binding)
    return outline.build_parameters()
