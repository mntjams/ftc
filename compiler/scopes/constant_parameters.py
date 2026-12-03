"""Carry immutable source constants into an outlined numerical region.

Initializers retain their Fortran types and expressions. Unsupported scalar
initializers can instead supply their original Fortran value through a visible,
read-only scalar capture; a constant that the calling procedure does not see,
such as one a called procedure declares for itself, supplies it through its
initializer, written as the call can evaluate it. Array initializers retain
the complete constant proof. Values are never folded using Python
floating-point arithmetic.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from hashlib import sha256
from typing import NamedTuple

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base

from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    children_of,
    declared_type,
    kind_of,
    part_of,
)
from compiler.ir import CompilationError, SourceLocation
from compiler.ir.integers import fits_integer, integer_text
from compiler.scopes.numerical import (
    DEFAULT_INTEGER,
    NUMERIC_TYPES,
    fixed_shape,
    resource_binding,
)

# How deep the declarations of constants may refer to others, how many an entry takes in, and how many nodes
# their expressions may have in all.
_DEPTH = 16
_CONSTANTS = 256
_VISITS = 4096

# The names of the constants an entry declares, and of the places in an expression that the expressions of
# other constants take.
_CONSTANT_PREFIX = "fort_region_constant_"
_PLACE_PREFIX = "fort_at_call_"

# The intrinsic functions that a constant an entry declares may call.
_CONVERSIONS = frozenset({"real", "int"})
# What no initializer may hold, and what one that the calling procedure evaluates may not hold either.
_UNBOUNDED = frozenset(
    {"Ac_Implied_Do", "Function_Reference", "Structure_Constructor", "Data_Ref"}
)
_ELEMENTS = frozenset({"Part_Ref", "Array_Constructor"})

_OPERANDS = "inline initializer requires original constant operands"
_BOUNDED = "inline constant initializer requires bounded numeric expressions"
_NOT_INTRINSIC = (
    "inline constant initializer calls a name that is not surely intrinsic"
)


@dataclass(frozen=True)
class ConstantParameters:
    names: dict[str, str]
    declarations: tuple[str, ...]
    identity: str
    scalar_captures: tuple[Binding, ...] = ()
    # For a captured constant that the calling procedure cannot name: the expression that has its value there.
    evaluated: tuple[tuple[str, str], ...] = ()


def integer_constant(scope: Scope, value: Base) -> F.Level_2_Expr:
    """A default INTEGER constant expression of ``scope`` as the literal of its value."""
    result = scope.constant(value)
    if not fits_integer(result):
        raise CompilationError(
            "inline constant exceeds the existing INTEGER ABI"
        )
    return F.Level_2_Expr(integer_text(result))


class _UnsupportedInitializer(CompilationError):
    """An original initializer is outside the outlined constant language."""


def _default_integer(binding: Binding) -> bool:
    """Whether a constant is a default INTEGER scalar, whose value takes its place."""
    return not binding.rank and (binding.dtype, binding.kind) == DEFAULT_INTEGER


def _surely_intrinsic(analysis: SourceEffects, name: str, scope: Scope) -> bool:
    """Whether a name means the intrinsic procedure in a scope: nothing else is called so there."""
    return not (
        analysis._binding(scope, name)
        or analysis._candidates(scope, name)
        or analysis._unknown_exports(scope)
    )


def _parameter_declaration(
    analysis: SourceEffects, binding: Binding
) -> tuple[Scope, Base]:
    """The scope that declares a constant, and the expression it is initialized with."""
    scope = binding.declaring_scope
    owner = getattr(scope, "qualified", getattr(scope, "module", None))
    procedure = analysis.numerical_helpers.get(owner)
    declaring = (
        procedure.scope
        if procedure is not None
        else analysis.modules.get(owner)
    )
    # Only a constant that a module or a procedure declares is outlined: not one of a BLOCK,
    # and not an ASSOCIATE name for one.
    if (
        scope is None
        or scope is not declaring
        or scope.bindings.get(binding.name) is not binding
        or binding.root != owner + "::" + binding.name
    ):
        raise CompilationError(
            "inline constant requires its original declaring scope"
        )
    for node in children_of(part_of(scope.node, "Specification_Part")):
        if kind_of(node) != "Type_Declaration_Stmt":
            continue
        dtype, attributes, entities = node.items
        if not any(
            str(item).lower() == "parameter" for item in children_of(attributes)
        ):
            continue
        for entity in children_of(entities):
            if (
                str(entity.items[0]).lower() == binding.name
                and entity.items[3] is not None
            ):
                dimension = next(
                    (
                        item.items[1]
                        for item in children_of(attributes)
                        if kind_of(item) == "Dimension_Attr_Spec"
                    ),
                    None,
                )
                shape = (
                    entity.items[1]
                    if entity.items[1] is not None
                    else dimension
                )
                axes = tuple(children_of(shape))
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
                base, width = declared_type(
                    dtype, scope.kinds, SourceLocation(str(scope.path))
                )
                if (base, width) != (binding.dtype, binding.kind):
                    raise CompilationError(
                        "inline constant type differs from its original declaration"
                    )
                return scope, entity.items[3].items[1]
    raise CompilationError("inline constant requires its original initializer")


class _Checkpoint(NamedTuple):
    """What an outline holds before it tries a constant, to go back to where the constant cannot be declared."""

    names: dict[str, str]
    ordered: list[tuple[str, str]]
    active: set[str]
    occupied: set[str]


class _Outline:
    """The constants that an entry declares for itself or is given, taken from their original declarations.

    A constant the entry declares brings the constants its initializer names
    with it. One whose initializer the entry cannot hold is given to the entry
    as a value: read where the entry is called, or, where the calling
    procedure does not see it, evaluated there from its initializer.
    """

    def __init__(
        self, analysis: SourceEffects, routine: Routine, occupied: set[str]
    ) -> None:
        self.analysis, self.routine = analysis, routine
        # The names taken in the entry, which the constants' names join.
        self.occupied = occupied
        # The name of each constant the entry declares, by resource, and their declarations in the order
        # that lets each name what it needs.
        self.names: dict[str, str] = {}
        self.ordered: list[tuple[str, str]] = []
        # The constants whose declarations are being followed.
        self.active: set[str] = set()
        # The constants the entry is given; of those, the ones evaluated at the call, each with its expression;
        # and what the identity of the entry owes to each.
        self.captures: list[Binding] = []
        self.evaluated: list[tuple[str, str]] = []
        self.authority: list[str] = []
        self.visits = 0

    def checkpoint(self) -> _Checkpoint:
        return _Checkpoint(
            dict(self.names),
            list(self.ordered),
            set(self.active),
            set(self.occupied),
        )

    def restore(self, checkpoint: _Checkpoint) -> None:
        """Discard what was declared since the checkpoint: no part of a closure outlives a constant it failed for."""
        self.names.clear()
        self.names.update(checkpoint.names)
        self.ordered[:] = checkpoint.ordered
        self.active.clear()
        self.active.update(checkpoint.active)
        self.occupied.clear()
        self.occupied.update(checkpoint.occupied)

    def require(self, binding: Binding, depth: int) -> str:
        """The name of a constant in the entry, which declares it and what its initializer names."""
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
        scope, initializer = _parameter_declaration(self.analysis, binding)
        shape = fixed_shape(self.routine, binding) if binding.rank else ()

        def refuse(kind: str, value: Base) -> None:
            if kind in _UNBOUNDED:
                raise _UnsupportedInitializer(_BOUNDED)
            if kind == "Intrinsic_Function_Reference":
                called = str(value.items[0]).lower()
                if called not in _CONVERSIONS or not _surely_intrinsic(
                    self.analysis, called, scope
                ):
                    raise _UnsupportedInitializer(
                        "inline constant initializer requires proved numeric conversions"
                    )

        def named(value: Base) -> object:
            other = self.analysis._binding(scope, value)
            if other is None or "parameter" not in other.attributes:
                raise CompilationError(_OPERANDS)
            if _default_integer(other):
                return integer_constant(scope, value)
            return F.Name(self.require(other, depth + 1))

        rendered = self._initializer(
            initializer, scope, named, refuse, keywords=True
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

    def at_call(self, binding: Binding, depth: int) -> str:
        """A scalar constant as an expression of literals and intrinsic functions, of the constant's type.

        The calling procedure evaluates it, in Fortran: what it names must
        mean there what it means where the constant is declared.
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
        scope, initializer = _parameter_declaration(self.analysis, binding)
        parts: dict[str, str] = {}

        def refuse(kind: str, value: Base) -> None:
            if kind == "Intrinsic_Function_Reference":
                called = str(value.items[0]).lower()
                if not _surely_intrinsic(
                    self.analysis, called, scope
                ) or not _surely_intrinsic(
                    self.analysis, called, self.routine.scope
                ):
                    raise CompilationError(_NOT_INTRINSIC)
            elif kind in _UNBOUNDED | _ELEMENTS:
                raise CompilationError(_BOUNDED)

        def named(value: Base) -> object:
            other = self.analysis._binding(scope, value)
            if (
                other is None
                or "parameter" not in other.attributes
                or other.rank
            ):
                raise CompilationError(_OPERANDS)
            if _default_integer(other):
                return integer_constant(scope, value)
            # A name of its own for the constant's expression, which takes its place in the text.
            place = f"{_PLACE_PREFIX}{len(parts)}_{depth}"
            parts[place] = self.at_call(other, depth + 1)
            return F.Name(place)

        text = str(
            self._initializer(initializer, scope, named, refuse, keywords=False)
        )
        for place, part in parts.items():
            text = text.replace(place, part)
        convert = "int" if binding.dtype == "integer" else "real"
        if not _surely_intrinsic(self.analysis, convert, self.routine.scope):
            raise CompilationError(_NOT_INTRINSIC)
        return f"{convert}({text}, {binding.kind})"

    def capture(self, binding: Binding) -> None:
        """Give the entry a scalar constant as a value, which the call reads or evaluates."""
        if (
            binding.rank
            or "parameter" not in binding.attributes
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
        ):
            raise CompilationError(
                "inline scalar PARAMETER requires its supported original numeric type"
            )
        try:
            visible = resource_binding(
                self.analysis, self.routine, binding.root
            )
        except CompilationError:
            # The calling procedure does not see it: a constant of a procedure it calls. It can still
            # evaluate what the constant is declared as.
            self.evaluated.append((binding.root, self.at_call(binding, 0)))
            self.captures.append(binding)
            self.authority.append(
                binding.root
                + "\0"
                + self.evaluated[-1][1]
                + "\0"
                + self.analysis.sources[
                    str(_parameter_declaration(self.analysis, binding)[0].path)
                ]
            )
            return
        if visible is not binding:
            raise CompilationError(
                "inline scalar PARAMETER requires its original visible binding"
            ) from None
        scope, initializer = _parameter_declaration(self.analysis, binding)
        self.captures.append(binding)
        self.authority.append(
            binding.root
            + "\0"
            + str(initializer)
            + "\0"
            + self.analysis.sources[str(scope.path)]
        )

    def parameters(self) -> ConstantParameters:
        """What was collected. The identity covers the declarations and the sources they come from."""
        # Include original dependency files and normalized declarations: configured
        # initializers can differ even when their original edit target is unchanged.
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

    def _tick(self) -> None:
        self.visits += 1
        if self.visits > _VISITS:
            raise CompilationError(
                "inline constant initializer exceeds the expression budget"
            )

    def _initializer(
        self,
        value: object,
        scope: Scope,
        named: Callable[[Base], object],
        refuse: Callable[[str, Base], None],
        *,
        keywords: bool,
    ) -> object:
        """A copy of an initializer of ``scope`` with its kinds as literals.

        ``named`` gives what takes the place of a name, and ``refuse`` raises
        for a node, of the kind it is told, that the result may not hold.
        ``keywords`` says whether the keyword of an argument is syntax; else
        it is read as a name like any other.
        """
        self._tick()
        if isinstance(value, (tuple, list)):
            return type(value)(
                self._initializer(
                    child, scope, named, refuse, keywords=keywords
                )
                for child in value
            )
        if not isinstance(value, Base):
            return value
        kind = kind_of(value)
        if kind == "Name":
            return named(value)
        refuse(kind, value)
        if kind == "Kind_Selector":
            return F.Kind_Selector(
                "(kind="
                + str(
                    scope.kinds.integer(
                        value.items[1], SourceLocation(str(scope.path))
                    )
                )
                + ")"
            )
        result = copy.copy(value)
        if kind == "Actual_Arg_Spec" and keywords:
            result.items = (
                value.items[0],
                self._initializer(
                    value.items[1], scope, named, refuse, keywords=keywords
                ),
            )
        elif (
            kind in {"Real_Literal_Constant", "Int_Literal_Constant"}
            and value.items[1] is not None
        ):
            result.items = (value.items[0], str(scope.constant(value.items[1])))
        elif hasattr(value, "items"):
            result.items = self._initializer(
                value.items, scope, named, refuse, keywords=keywords
            )
        return result


def outline_constants(
    analysis: SourceEffects,
    routine: Routine,
    bindings: Iterable[Binding],
    occupied: set[str],
) -> ConstantParameters:
    """Resolve a bounded declaration closure through original lexical imports."""
    selected: list[Binding] = []
    for binding in bindings:
        if "parameter" not in binding.attributes:
            continue
        if _default_integer(binding):
            # Retain the existing exact INTEGER substitution where available.
            # Other original scalar initializers need the same capture proof
            # as REAL constants; they are not evaluated by a Python fallback.
            scope = binding.declaring_scope
            try:
                if scope is not None:
                    scope.constant(F.Name(binding.name))
                    continue
            except CompilationError:
                pass
        selected.append(binding)
    if not selected:
        return ConstantParameters({}, (), "")
    outline = _Outline(analysis, routine, occupied)
    for binding in sorted(selected, key=lambda item: item.root):
        checkpoint = outline.checkpoint()
        try:
            outline.require(binding, 0)
        except _UnsupportedInitializer:
            if binding.rank:
                raise  # An array PARAMETER cannot depend on a runtime dummy.
            outline.restore(checkpoint)
            outline.capture(binding)
    return outline.parameters()
