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
from typing import Any, overload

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
from compiler.scopes.numerical import NUMERIC_TYPES, resource_binding

# How deep the declarations of constants may refer to others, how many an entry takes in, and how many nodes
# their expressions may have in all.
_DEPTH = 16
_CONSTANTS = 256
_VISITS = 4096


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


def outline_constants(
    analysis: SourceEffects,
    routine: Routine,
    bindings: Iterable[Binding],
    occupied: set[str],
    fixed_shape: Callable[[Routine, Binding], tuple[str, ...]],
) -> ConstantParameters:
    """Resolve a bounded declaration closure through original lexical imports."""
    selected: list[Binding] = []
    for binding in bindings:
        if "parameter" not in binding.attributes:
            continue
        if (
            not binding.rank
            and binding.dtype == "integer"
            and binding.kind == 4
        ):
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
    names: dict[str, str] = {}
    ordered: list[tuple[str, str]] = []
    active: set[str] = set()
    captures: list[Binding] = []
    evaluated: list[tuple[str, str]] = []
    capture_authority: list[str] = []
    visits = 0

    def declaration(binding: Binding) -> tuple[Scope, Base]:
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
                str(item).lower() == "parameter"
                for item in children_of(attributes)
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
        raise CompilationError(
            "inline constant requires its original initializer"
        )

    def require(binding: Binding, depth: int) -> str:
        if binding.root in active or depth >= _DEPTH:
            raise CompilationError(
                "inline constant closure is cyclic or exceeds the depth budget"
            )
        if binding.root in names:
            return names[binding.root]
        if (
            "parameter" not in binding.attributes
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
            or binding.rank > 1
        ):
            raise CompilationError(
                "inline constants require scalar or bounded rank-one numeric PARAMETER storage"
            )
        if len(names) >= _CONSTANTS:
            raise CompilationError(
                "inline constant closure exceeds the declaration budget"
            )
        name = "fort_region_constant_" + str(len(names))
        if name in occupied:
            raise CompilationError(
                "inline constant namespace conflicts with original source"
            )
        occupied.add(name)
        names[binding.root] = name
        active.add(binding.root)
        scope, initializer = declaration(binding)
        shape = fixed_shape(routine, binding) if binding.rank else ()
        rendered = normalize(initializer, scope, depth + 1)
        active.remove(binding.root)
        dtype = (
            "integer" if binding.dtype == "integer" else f"real({binding.kind})"
        )
        dimensions = "(" + ",".join(shape) + ")" if shape else ""
        ordered.append(
            (
                binding.root,
                f"{dtype}, parameter :: {name}{dimensions} = {rendered}",
            )
        )
        return name

    @overload
    def normalize(
        value: tuple[Any, ...], scope: Scope, depth: int
    ) -> tuple[Any, ...]: ...

    @overload
    def normalize(value: object, scope: Scope, depth: int) -> object: ...

    def normalize(value: object, scope: Scope, depth: int) -> object:
        nonlocal visits
        visits += 1
        if visits > _VISITS:
            raise CompilationError(
                "inline constant initializer exceeds the expression budget"
            )
        if isinstance(value, (tuple, list)):
            return type(value)(
                normalize(child, scope, depth) for child in value
            )
        if not isinstance(value, Base):
            return value
        kind = kind_of(value)
        if kind == "Name":
            binding = analysis._binding(scope, value)
            if binding is None or "parameter" not in binding.attributes:
                raise CompilationError(
                    "inline initializer requires original constant operands"
                )
            if (
                binding.dtype == "integer"
                and not binding.rank
                and binding.kind == 4
            ):
                return integer_constant(scope, value)
            return F.Name(require(binding, depth))
        if kind in {
            "Ac_Implied_Do",
            "Function_Reference",
            "Structure_Constructor",
            "Data_Ref",
        }:
            raise _UnsupportedInitializer(
                "inline constant initializer requires bounded numeric expressions"
            )
        if kind == "Intrinsic_Function_Reference":
            name = str(value.items[0]).lower()
            if (
                name not in {"real", "int"}
                or analysis._binding(scope, name)
                or analysis._candidates(scope, F.Name(name))
                or analysis._unknown_exports(scope)
            ):
                raise _UnsupportedInitializer(
                    "inline constant initializer requires proved numeric conversions"
                )
        if kind == "Actual_Arg_Spec":
            result = copy.copy(value)
            result.items = (
                value.items[0],
                normalize(value.items[1], scope, depth),
            )
            return result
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
        if (
            kind in {"Real_Literal_Constant", "Int_Literal_Constant"}
            and value.items[1] is not None
        ):
            result = copy.copy(value)
            result.items = (value.items[0], str(scope.constant(value.items[1])))
            return result
        result = copy.copy(value)
        if hasattr(value, "items"):
            result.items = normalize(value.items, scope, depth)
        return result

    def intrinsic(name: str, scope: Scope) -> bool:
        """Whether a name means the intrinsic procedure in a scope: nothing else is called so there."""
        return not (
            analysis._binding(scope, name)
            or analysis._candidates(scope, F.Name(name))
            or analysis._unknown_exports(scope)
        )

    def at_call(binding: Binding, depth: int) -> str:
        """A scalar constant as an expression of literals and intrinsic functions, of the constant's type.

        The calling procedure evaluates it, in Fortran: what it names must
        mean there what it means where the constant is declared.
        """
        nonlocal visits
        if (
            depth >= _DEPTH
            or binding.rank
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
        ):
            raise CompilationError(
                "inline scalar PARAMETER cannot be evaluated where its entry is called: "
                + binding.root
            )
        scope, initializer = declaration(binding)
        parts: dict[str, str] = {}

        def written(value: object) -> object:
            nonlocal visits
            visits += 1
            if visits > _VISITS:
                raise CompilationError(
                    "inline constant initializer exceeds the expression budget"
                )
            if isinstance(value, (tuple, list)):
                return type(value)(written(child) for child in value)
            if not isinstance(value, Base):
                return value
            kind = kind_of(value)
            if kind == "Name":
                other = analysis._binding(scope, value)
                if (
                    other is None
                    or "parameter" not in other.attributes
                    or other.rank
                ):
                    raise CompilationError(
                        "inline initializer requires original constant operands"
                    )
                if other.dtype == "integer" and other.kind == 4:
                    return integer_constant(scope, value)
                # A name of its own for the constant's expression, which takes its place in the text.
                name = f"fort_at_call_{len(parts)}_{depth}"
                parts[name] = at_call(other, depth + 1)
                return F.Name(name)
            if kind == "Intrinsic_Function_Reference":
                if not intrinsic(
                    str(value.items[0]).lower(), scope
                ) or not intrinsic(str(value.items[0]).lower(), routine.scope):
                    raise CompilationError(
                        "inline constant initializer calls a name that is not surely intrinsic"
                    )
            elif kind in {
                "Ac_Implied_Do",
                "Function_Reference",
                "Structure_Constructor",
                "Data_Ref",
                "Part_Ref",
                "Array_Constructor",
            }:
                raise CompilationError(
                    "inline constant initializer requires bounded numeric expressions"
                )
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
            if (
                kind in {"Real_Literal_Constant", "Int_Literal_Constant"}
                and value.items[1] is not None
            ):
                result.items = (
                    value.items[0],
                    str(scope.constant(value.items[1])),
                )
            elif hasattr(value, "items"):
                result.items = written(value.items)
            return result

        text = str(written(initializer))
        for name, part in parts.items():
            text = text.replace(name, part)
        convert = "int" if binding.dtype == "integer" else "real"
        if not intrinsic(convert, routine.scope):
            raise CompilationError(
                "inline constant initializer calls a name that is not surely intrinsic"
            )
        return f"{convert}({text}, {binding.kind})"

    def capture(binding: Binding) -> None:
        if (
            binding.rank
            or "parameter" not in binding.attributes
            or (binding.dtype, binding.kind) not in NUMERIC_TYPES
        ):
            raise CompilationError(
                "inline scalar PARAMETER requires its supported original numeric type"
            )
        try:
            visible = resource_binding(analysis, routine, binding.root)
        except CompilationError:
            # The calling procedure does not see it: a constant of a procedure it calls. It can still
            # evaluate what the constant is declared as.
            evaluated.append((binding.root, at_call(binding, 0)))
            captures.append(binding)
            capture_authority.append(
                binding.root
                + "\0"
                + evaluated[-1][1]
                + "\0"
                + analysis.sources[str(declaration(binding)[0].path)]
            )
            return
        if visible is not binding:
            raise CompilationError(
                "inline scalar PARAMETER requires its original visible binding"
            ) from None
        scope, initializer = declaration(binding)
        captures.append(binding)
        capture_authority.append(
            binding.root
            + "\0"
            + str(initializer)
            + "\0"
            + analysis.sources[str(scope.path)]
        )

    for binding in sorted(selected, key=lambda item: item.root):
        previous_names, previous_ordered = dict(names), list(ordered)
        previous_active, previous_occupied = set(active), set(occupied)
        try:
            require(binding, 0)
        except _UnsupportedInitializer:
            if binding.rank:
                raise  # An array PARAMETER cannot depend on a runtime dummy.
            # Discard the entire attempted declaration closure. In particular,
            # no partially outlined dependency may survive an unsupported use.
            names.clear()
            names.update(previous_names)
            ordered[:] = previous_ordered
            active.clear()
            active.update(previous_active)
            occupied.clear()
            occupied.update(previous_occupied)
            capture(binding)
    # Include original dependency files and normalized declarations: configured
    # initializers can differ even when their original edit target is unchanged.
    authority = "\0".join(
        [*(root + "\0" + text for root, text in ordered), *capture_authority]
    )
    identity = sha256(authority.encode()).hexdigest()
    return ConstantParameters(
        names,
        tuple(text for _, text in ordered),
        identity,
        tuple(captures),
        tuple(evaluated),
    )
