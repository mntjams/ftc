"""Source-backed call bindings without evaluating actuals or rebasing sections.

Resolved objects borrow the original syntax during analysis. Public records are
plain values suitable for summary caches; they never contain parser objects or
claim physical transfer coordinates without a runtime descriptor proof.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, TypeGuard

from fparser.two.utils import Base

from compiler.frontend.arguments import (
    Misplaced,
    MisplacedArgument,
    by_dummy,
    keyword_of,
)
from compiler.frontend.component_bindings import (
    _classname,
    _typename,
    declaring,
    source_scope_for,
)
from compiler.frontend.kinds import PLAIN_TYPES, is_double_literal
from compiler.frontend.source_scopes import (
    Binding,
    ComponentSchema,
    Routine,
    Scope,
    schemas,
)
from compiler.frontend.syntax import (
    children_of,
    declared_type,
    kind_of,
    required_part,
)
from compiler.ir import CompilationError, SourceLocation
from compiler.ir.kinds import DEFAULT_KIND, DOUBLE_KIND

if TYPE_CHECKING:
    from compiler.frontend.source_effects import SourceEffects

# The type, kind and rank of a value; the kind is None where it is not known.
_Signature = tuple[str, int | None, int]
# The kinds of the numbers that an expression of an actual argument may be of, and those of the elements of an
# array constructor.
_NUMBER_KINDS = frozenset({DEFAULT_KIND, DOUBLE_KIND})
_ELEMENT_KINDS = _NUMBER_KINDS | {1}
# The attributes of a dummy with which a call needs an explicit interface.
_DESCRIPTOR_ATTRIBUTES = frozenset(
    {
        "optional",
        "allocatable",
        "pointer",
        "value",
        "contiguous",
        "asynchronous",
        "volatile",
    }
)
# What is wrong with a source call whose actual argument is not in its place.
_MISPLACED = {
    Misplaced.UNKNOWN_KEYWORD: "unknown source-call keyword: ",
    Misplaced.POSITIONAL_AFTER_KEYWORD: "positional source-call argument follows a keyword",
    Misplaced.TOO_MANY: "too many source-call arguments",
    Misplaced.DUPLICATE: "duplicate source-call argument: ",
}


def _arrange(
    callee: Routine, original: Sequence[Any]
) -> tuple[Base | None, ...]:
    """The actuals of a CALL in the order of the callee's dummies, ``None`` for an absent optional one."""
    try:
        values = by_dummy(callee.arguments, original)
    except MisplacedArgument as error:
        raise CompilationError(_MISPLACED[error.reason] + error.name) from error
    for formal in callee.arguments:
        binding = callee.scope.bindings.get(formal)
        if binding is None:
            raise CompilationError(
                "source-call formal declaration is unavailable: " + formal
            )
        if formal not in values and "optional" not in binding.attributes:
            raise CompilationError(
                "required source-call argument is missing: " + formal
            )
    return tuple(values.get(formal) for formal in callee.arguments)


_SUPPORTED: frozenset[tuple[str, int, int]] = frozenset(
    (dtype, kind, 0) for dtype in ("integer", "real") for kind in _NUMBER_KINDS
)


def _supported(signature: _Signature) -> TypeGuard[tuple[str, int, int]]:
    """Whether a signature is one of the supported target ABI's."""
    return signature in _SUPPORTED


def scalar_numeric_result(
    operator: str, left: _Signature, right: _Signature
) -> _Signature | None:
    """Return the supported target ABI signature or decline the operation.

    Fortran 2023 10.1.5.1 and 10.1.9.3 determine type and kind independently
    of evaluation. In particular REAL ** INTEGER keeps the REAL kind, while
    two INTEGER kinds use the greater exponent range, including for **.
    This service never folds, rewrites or authorizes evaluating an expression.
    """
    if (
        operator not in {"+", "-", "*", "/", "**"}
        or not _supported(left)
        or not _supported(right)
    ):
        return None
    reals = [value[1] for value in (left, right) if value[0] == "real"]
    return (
        ("real", max(reals), 0)
        if reals
        else ("integer", max(left[1], right[1]), 0)
    )


def _match_signature(
    declaration: Binding, signature: _Signature | None
) -> None:
    if (
        signature is None
        or None in (declaration.kind, signature[1])
        or declaration.signature() != signature
    ):
        raise CompilationError(
            "source-call type, kind or rank mismatch: " + declaration.name
        )


def _external_interface(routine: Routine) -> str | None:
    """Why an external procedure's implicit interface is not known well enough to call, or None.

    Available implementation source is not itself an explicit caller
    interface. Descriptor dummies, keyword calls and changed calling
    conventions must wait for a proof of that original interface.
    """
    statement = required_part(routine.scope.node, "Subroutine_Stmt")
    prefix, _name, _arguments, suffix = statement.items
    reason: str | None = None
    if suffix is not None or any(
        str(item).lower() == "elemental" for item in children_of(prefix)
    ):
        reason = (
            "external calling convention requires a proven explicit interface"
        )
    for name in routine.arguments:
        binding = routine.scope.bindings.get(name)
        if (
            binding is None
            or binding.dtype not in PLAIN_TYPES
            or binding.kind is None
        ):
            reason = (
                reason
                or "external formal type requires a proven explicit interface"
            )
        elif binding.attributes & _DESCRIPTOR_ATTRIBUTES or any(
            kind_of(axis) != "Explicit_Shape_Spec"
            and not (
                kind_of(axis) == "Assumed_Size_Spec"
                and index == binding.rank - 1
            )
            for index, axis in enumerate(binding.shape_nodes)
        ):
            reason = (
                reason
                or "external descriptor or shape requires a proven explicit interface"
            )
    return reason


def _literal_signature(scope: Scope, node: Base) -> _Signature:
    """The type, kind and rank of a literal constant; the kind is None where it cannot be evaluated."""
    dtype = {
        "Int_Literal_Constant": "integer",
        "Real_Literal_Constant": "real",
        "Logical_Literal_Constant": "logical",
    }[kind_of(node)]
    width = (
        DOUBLE_KIND
        if dtype == "real" and is_double_literal(node.items[0])
        else DEFAULT_KIND
    )
    if node.items[1] is not None:
        try:
            width = scope.constant(node.items[1])
        except CompilationError:
            width = None
    return dtype, width, 0


def _resolve_candidates(
    analysis: SourceEffects,
    scope: Scope,
    call_node: Base,
    associate: Callable[[Routine, tuple[Base | None, ...]], None],
) -> Routine:
    """The one procedure a CALL can mean whose dummies its actuals associate with."""
    target, arguments = call_node.items
    if kind_of(target) != "Name":
        raise CompilationError("indirect calls are scope boundaries")
    original = tuple(children_of(arguments))
    matches: list[Routine]
    errors: list[CompilationError]
    matches, errors = [], []
    candidates = analysis._candidates(scope, target)
    unavailable = [
        procedure
        for procedure in candidates
        if procedure not in analysis.routines
    ]
    if unavailable:
        raise CompilationError(
            "source call interface closure unavailable: "
            + ", ".join(unavailable)
        )
    for procedure in candidates:
        callee = analysis.routines[procedure]
        try:
            if callee.source_kind == "external":
                reason = _external_interface(callee)
                if reason is not None:
                    raise CompilationError(reason + ": " + procedure)
                if any(keyword_of(item) is not None for item in original):
                    raise CompilationError(
                        "external keyword arguments require a proven explicit interface: "
                        + procedure
                    )
            associate(callee, _arrange(callee, original))
            matches.append(callee)
        except OriginalCallBudgetExceeded:
            raise
        except CompilationError as error:
            errors.append(error)
    if len(matches) != 1:
        if (
            not matches
            and errors
            and len({str(error) for error in errors}) == 1
        ):
            raise errors[0]
        raise CompilationError(
            "source call is unresolved or ambiguous: " + str(target)
        )
    return matches[0]


# This association layer retains original source semantics only. In particular,
# its storage reference is not a rectangle, a capture, or a no-alias proof.
class OriginalCallBudgetExceeded(CompilationError):
    """Original association inspection exceeded a bounded source scan."""


@dataclass(frozen=True)
class OriginalActualType:
    dtype: str
    kind: int | None
    rank: int
    binding: Binding | None = field(default=None, compare=False, repr=False)
    schema: ComponentSchema | None = field(
        default=None, compare=False, repr=False
    )


class _OriginalTypes:
    """Bounded declaration/type inspection; no layout, payload or index evaluation."""

    def __init__(self, analysis: SourceEffects, caller_scope: Scope):
        self.analysis, self.caller_scope = analysis, caller_scope
        self.visits = self.type_lookups = 0
        # The derived type that a name means in a scope, through USE and host association.
        self.resolve = schemas(
            analysis.modules, visit=self.count_lookup
        ).resolve

    def count_lookup(self, depth: int) -> None:
        """Count one lookup of a type's name, which the budget of the analysis has to allow."""
        self.type_lookups += 1
        if (
            self.type_lookups > self.analysis.procedure_limit
            or depth >= self.analysis.depth_limit
        ):
            raise CompilationError(
                "source object type resolution budget exhausted"
            )

    def schema(
        self, scope: Scope | None, dtype: str, *, polymorphic: bool = False
    ) -> ComponentSchema | None:
        """The type a declared type names; with ``polymorphic``, also the declared type of a polymorphic one."""
        name = _typename(dtype) or (_classname(dtype) if polymorphic else None)
        if name is None:
            if dtype not in PLAIN_TYPES:
                raise CompilationError(
                    "original call requires a known nonpolymorphic declared type"
                )
            return None
        schema = self.resolve(scope, name)
        if schema is None or schema.reason:
            raise CompilationError(
                "original call declaring type is unavailable or unsupported"
            )
        return schema

    def declared(
        self, binding: Binding, *, components: bool = False
    ) -> OriginalActualType:
        """What a declared binding is; with ``components``, as the object whose components a reference names.

        A component that an object of ``CLASS(t)`` holds is declared in ``t``
        or in a parent of it, whatever type the object has as it runs.
        """
        # A binding that no scope declares, such as an ASSOCIATE alias of a component, is no declared binding.
        scope = binding.declaring_scope
        if scope is None or scope.bindings.get(binding.name) is not binding:
            raise CompilationError(
                "original call requires an exact declared binding"
            )
        return OriginalActualType(
            binding.dtype,
            binding.kind,
            binding.rank,
            binding,
            self.schema(scope, binding.dtype, polymorphic=components),
        )

    def indices(self, scope: Scope, part: Base, rank: int, depth: int) -> int:
        if kind_of(part) != "Part_Ref":
            return rank
        indices = tuple(children_of(part.items[1]))
        if len(indices) != rank:
            raise CompilationError(
                "original call array subscripts do not match declared rank"
            )
        logical_rank = 0
        for index in indices:
            values = (
                index.items
                if kind_of(index) == "Subscript_Triplet"
                else (index,)
            )
            logical_rank += kind_of(index) == "Subscript_Triplet"
            for value in values:
                if value is not None:
                    typed = self.actual(scope, value, depth + 1)
                    if typed.dtype != "integer" or typed.rank:
                        raise CompilationError(
                            "original call requires scalar INTEGER section indices"
                        )
        return logical_rank

    def storage(
        self, scope: Scope, node: Base, depth: int
    ) -> OriginalActualType | None:
        parts = tuple(node.items) if kind_of(node) == "Data_Ref" else (node,)
        base = (
            parts[0].items[0] if kind_of(parts[0]) == "Part_Ref" else parts[0]
        )
        if kind_of(base) != "Name":
            return None
        binding = self.analysis._binding(scope, base)
        if binding is None:
            return None
        typed = self.declared(binding, components=len(parts) > 1)
        rank = self.indices(scope, parts[0], typed.rank, depth)
        dtype, width, schema = typed.dtype, typed.kind, typed.schema
        for part in parts[1:]:
            self.tick(depth)
            if schema is None:
                raise CompilationError(
                    "original call component requires a declared source type"
                )
            name = str(
                part.items[0] if kind_of(part) == "Part_Ref" else part
            ).lower()
            found = declaring(schema, name, self.resolve)
            if found is None:
                raise CompilationError(
                    "original call component declaration unavailable: " + name
                )
            schema, component = found
            if schema.hides(component, scope):
                raise CompilationError(
                    "original call component is inaccessible: " + name
                )
            spec, field_rank = component.dtype, len(component.axes)
            if rank and field_rank:
                raise CompilationError(
                    "original call requires at most one array part in a component reference"
                )
            if kind_of(spec) == "Intrinsic_Type_Spec":
                dtype, width = declared_type(
                    spec, schema.scope.kinds, SourceLocation(str(scope.path))
                )
            else:
                dtype, width = str(spec).lower(), None
            owner = schema.scope
            schema = self.schema(owner, dtype)
            rank += self.indices(scope, part, field_rank, depth)
        return OriginalActualType(dtype, width, rank, binding, schema)

    def tick(self, depth: int) -> None:
        self.visits += 1
        if (
            depth > self.analysis.depth_limit
            or self.visits > self.analysis.operation_limit
        ):
            raise OriginalCallBudgetExceeded(
                "original call type inspection budget exhausted"
            )

    def actual(
        self, scope: Scope, node: Base, depth: int = 0
    ) -> OriginalActualType:
        self.tick(depth)
        if kind_of(node) in {"Name", "Part_Ref", "Data_Ref"}:
            storage = self.storage(scope, node, depth)
            if storage is not None:
                return storage
        items = children_of(node)
        if (
            kind_of(node) == "Array_Constructor"
            and kind_of(node.items[1]) == "Ac_Value_List"
        ):
            # Type association only: retain the original vector expression and
            # its evaluation point. Implied DOs, explicit type specifications,
            # nested arrays and mixed kinds require separate expression proof.
            values = tuple(children_of(node.items[1]))
            if values:
                typed = tuple(
                    self.actual(scope, value, depth + 1) for value in values
                )
                first = typed[0]
                if (
                    first.dtype in PLAIN_TYPES
                    and first.kind in _ELEMENT_KINDS
                    and not first.rank
                    and all(
                        (value.dtype, value.kind, value.rank)
                        == (first.dtype, first.kind, 0)
                        for value in typed
                    )
                ):
                    return OriginalActualType(first.dtype, first.kind, 1)
        if kind_of(node) == "Parenthesis":
            typed = self.actual(scope, items[1], depth + 1)
            return OriginalActualType(
                typed.dtype, typed.kind, typed.rank, schema=typed.schema
            )
        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            typed = self.actual(scope, items[1], depth + 1)
            if (
                typed.dtype in {"integer", "real"}
                and typed.kind in _NUMBER_KINDS
                and not typed.rank
            ):
                return OriginalActualType(typed.dtype, typed.kind, 0)
        if len(items) == 3 and str(items[1]) in {"+", "-", "*", "/", "**"}:
            left, right = (
                self.actual(scope, child, depth + 1)
                for child in (items[0], items[2])
            )
            signature = scalar_numeric_result(
                str(items[1]),
                (left.dtype, left.kind, left.rank),
                (right.dtype, right.kind, right.rank),
            )
            if signature is not None:
                return OriginalActualType(*signature)
        if kind_of(node) in {
            "Int_Literal_Constant",
            "Real_Literal_Constant",
            "Logical_Literal_Constant",
        }:
            signature = _literal_signature(scope, node)
            if signature[1] is not None:
                return OriginalActualType(*signature)
        raise CompilationError(
            "original call actual type requires separate source expression authority: "
            + str(node)
        )

    def associate(
        self,
        callee: Routine,
        actuals: Sequence[Base | None],
        *,
        known: bool = False,
    ) -> None:
        """Check that each actual associates with its dummy: type, kind, rank and, where written, storage.

        With ``known`` only the actuals whose type can be told are checked; one whose type cannot may be of any.
        """
        for formal, actual in zip(callee.arguments, actuals, strict=True):
            declaration = callee.scope.bindings[formal]
            expected = self.declared(declaration)
            if actual is None:
                continue
            try:
                typed = self.actual(self.caller_scope, actual)
            except OriginalCallBudgetExceeded:
                raise
            except CompilationError:
                if known:
                    continue
                raise
            if expected.schema is not None:
                if (
                    expected.schema is not typed.schema
                    or expected.rank != typed.rank
                ):
                    raise CompilationError(
                        "source-call canonical declaring type or rank mismatch: "
                        + formal
                    )
            else:
                _match_signature(
                    declaration, (typed.dtype, typed.kind, typed.rank)
                )
            if typed.binding is None and (
                declaration.intent in {"out", "inout"}
                or declaration.attributes & {"pointer", "allocatable"}
            ):
                raise CompilationError(
                    "source-call writable or descriptor actual requires original storage: "
                    + formal
                )


def called_procedure(
    analysis: SourceEffects, scope: Scope, call_node: Base
) -> Routine:
    """The procedure that a CALL statement calls, for what it may reach rather than how its arguments associate.

    As ``resolve_original_call``, or, where the type of an actual argument
    cannot be told (an expression of an intrinsic function), the one
    procedure of a generic name that the other arguments leave: the call
    calls one of them, and no other fits.
    """
    try:
        return resolve_original_call(analysis, scope, call_node)
    except OriginalCallBudgetExceeded:
        raise
    except CompilationError:
        types = _OriginalTypes(analysis, scope)
        return _resolve_candidates(
            analysis, scope, call_node, partial(types.associate, known=True)
        )


def resolve_original_call(
    analysis: SourceEffects, scope: Scope, call_node: Base
) -> Routine:
    """The procedure, a ``Routine`` of the analysis, that a CALL statement of a procedure calls.

    ``scope`` is the scope the statement stands in. The answer is kept per statement.
    """
    if kind_of(call_node) != "Call_Stmt":
        raise CompilationError(
            "original association requires the corresponding CALL syntax"
        )
    if source_scope_for(analysis, call_node) is not scope:
        raise CompilationError(
            "original call requires its exact original statement and lexical scope"
        )
    callee = analysis.resolved_calls.get(id(call_node))
    if callee is None:
        callee = analysis.resolved_calls[id(call_node)] = _resolve_candidates(
            analysis,
            scope,
            call_node,
            _OriginalTypes(analysis, scope).associate,
        )
    return callee
