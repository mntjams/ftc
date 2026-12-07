"""Lower the supported Fortran subset into an ordered, immutable computation IR.

Parsing details stay inside this module. In particular, inlining resolves dummy
arguments to their actual storage identities before any dependence analysis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import StringIO
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, TypeGuard

from fparser.common.readfortran import FortranFileReader
from fparser.two.Fortran2003 import Program
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend.syntax import parser
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    Expr,
    FunctionIR,
    If,
    IntrinsicCall,
    Literal,
    Loop,
    PrivateArrayOrigin,
    Reference,
    ScalarType,
    Size,
    SourceLocation,
    Statement,
    Symbol,
    Unary,
    walk_expr,
)
from compiler.ir.integers import constant_integer, integer_literal
from compiler.ir.intrinsics import (
    ARRAY_INQUIRIES,
    INTRINSIC_ARGUMENTS,
    INTRINSICS,
    KIND_ARGUMENT,
    MODEL_INQUIRIES,
    intrinsic_kind,
    intrinsic_type,
    model_inquiry,
)

# The most elements a fixed array, vector or unrolled loop is expanded into, and the most for all of an entry's.
SCALARIZED_ELEMENTS = 256
_SCALARIZED_TOTAL = 4096

# The longest chain of calls from an entry, where each helper calls the next.
_HELPER_DEPTH = 8
# The most calls that may be inlined in one entry.
_HELPER_CALLS = 128

# The size of a bound expression of a fixed vector that is simplified: its depth and its terms.
_BOUND_DEPTH = 64
_BOUND_TERMS = 32
# A private vector shorter than this is read at a run-time index by choosing among its elements.
_SELECTED_ELEMENTS = 16
# The largest constant INTEGER exponent of a power that is expanded into products.
_POWER = 16

# The binary operators whose operands are LOGICAL, such as `a .and. b`.
_LOGICAL_OPERATORS = frozenset({".and.", ".or.", ".eqv.", ".neqv."})
# The binary operators that lowering supports.
# They are in lowercase, as lowering reads them: `.AND.` is `.and.`.
# They are arithmetic, comparisons (`<` and `.lt.`) and logical.
# The power `**` is not one of them, because it is lowered on its own.
_BINARY_OPERATORS = (
    frozenset({"+", "-", "*", "/"})
    | {"==", "/=", "<", "<=", ">", ">="}
    | {".eq.", ".ne.", ".lt.", ".le.", ".gt.", ".ge."}
    | _LOGICAL_OPERATORS
)


def _intrinsic_kind_imports(node: Base) -> dict[str, tuple[str, str, int]]:
    """Canonical standard kind exports of one unchanged original USE."""
    if type(node).__name__ != "Use_Stmt":
        return {}
    nature, _, module, only, names = node.items
    module = str(module).lower()
    available = _KindScope.intrinsic_kinds.get(module, {})
    if not available or str(nature).upper() == "NON_INTRINSIC":
        return {}
    selected: dict[str, int] = (
        {}
        if str(only).upper().replace(" ", "") == ",ONLY:"
        else dict(available)
    )
    for name in getattr(names, "items", ()):
        if type(name).__name__ == "Rename":
            local, remote = (
                str(name.items[1]).lower(),
                str(name.items[2]).lower(),
            )
            selected.pop(remote, None)
        else:
            local = remote = str(name).lower()
        if remote in available:
            selected[local] = available[remote]
    identities: dict[str, tuple[str, str, int]] = {}
    for local, width in selected.items():
        remote = next(
            (
                str(name.items[2]).lower()
                for name in getattr(names, "items", ())
                if type(name).__name__ == "Rename"
                and str(name.items[1]).lower() == local
            ),
            local,
        )
        identities[local] = (module, remote, width)
    return identities


@dataclass(frozen=True)
class _Declaration:
    """
    One variable of a routine, checked and complete.

    For `real(8), intent(in), dimension(:) :: a, b`, two records: one for `a`
    and one for `b`.
    Function results and the compiler's own temporaries have one too.
    """

    name: str

    # The type of the variable, or of one element of an array.
    dtype: ScalarType

    # The number of axes: 0 for a scalar, 2 for `a(:, :)`.
    rank: int

    # The INTENT of a **Dummy argument**: "in", "out" or "inout".
    # A dummy argument declared without INTENT gets "inout" if it is an array
    # and "in" if it is a scalar.
    # None when the variable is not a dummy argument
    intent: str | None

    # Where the variable is declared.
    location: SourceLocation

    # The name as the source writes it, such as "A", used to name its `Symbol`.
    spelling: str

    # True when `intent` was filled in because the declaration has no INTENT.
    # A call to a **Helper** treats such an argument differently,
    # see `bind_whole_variable`.
    inferred_intent: bool = False

    # The lower and upper bound of each axis, such as `((1, 3),)` for `w(3)`.
    # Empty for a scalar and for an array of assumed shape, such as `a(:)`.
    bounds: tuple[tuple[int, int], ...] = ()

    # The value of a PARAMETER, such as `(/ 0.5d0, 2.0d0 /)`.
    # None for other variables.
    initializer: Base | None = None

    # True for a PARAMETER: a constant scalar or a **Constant array**.
    constant: bool = False

    # True for a **Dummy argument** declared with VALUE.
    by_value: bool = False


@dataclass(frozen=True)
class _DeclarationAttributes:
    """
    The attributes of one declaration statement, as written, shared by the
    names it declares.

    For `real(8), intent(in), dimension(:) :: a, b`: intent `in` and the shape
    `(:)`, for both `a` and `b`.

    Each name then gets a `_Declaration`, built from these attributes, its type
    and its own shape.
    """

    # The INTENT, such as "in", "out" or "inout".
    # None when the statement has no INTENT
    intent: str | None

    # The shape of the DIMENSION attribute, such as `(:)` or `(3)`.
    # None when the statement has no DIMENSION.
    dimensions: Base | None

    # True when the statement has CONTIGUOUS, which only an array may have.
    contiguous: bool

    # True when the statement has PARAMETER.
    # Each name is then a constant: a scalar or a **Constant array**.
    constant: bool

    # True when the statement has VALUE.
    # The **Dummy argument** is then passed by value.
    by_value: bool


@dataclass(frozen=True)
class _RoutinePrefix:
    """
    The prefix of a routine header, the words before SUBROUTINE or FUNCTION.

    For `pure real(8) function twice(x)`: pure, with the result type spec
    `real(8)`.
    """

    pure: bool

    # The type spec of a function's result, such as `real(8)`.
    # None when the prefix has no type spec, as in a subroutine.
    result_type: Base | None


@dataclass(frozen=True)
class _Routine:
    name: str
    module: str
    arguments: tuple[str, ...]
    declarations: tuple[_Declaration, ...]
    execution: tuple[Base, ...]
    location: SourceLocation
    kinds: _KindScope
    key: tuple[str, str]
    parent: tuple[str, str] | None = None
    result: str | None = None
    pure: bool = False


def _names(node: object, name: str) -> bool:
    return any(
        type(item).__name__ == "Name" and str(item).lower() == name
        for item in walk(node)
    )


def _indexes_bounded(
    node: object, iterator: str, bindings: Mapping[str, object]
) -> bool:
    """Whether a loop's variable is a subscript of an array whose elements are known one by one.

    Not counted is a subscript inside a loop around the variable, such as
    ``do ii = i-3, i+3``: that loop's variable is the one that says which
    element it is, as far from ``i`` as each of its iterations.
    """
    if isinstance(node, (list, tuple)):
        return any(_indexes_bounded(item, iterator, bindings) for item in node)
    kind = type(node).__name__
    if kind == "Block_Nonlabel_Do_Construct":
        header = next(
            (
                item
                for item in node.content
                if type(item).__name__ == "Nonlabel_Do_Stmt"
            ),
            None,
        )
        control = header.items[1] if header is not None else None
        counted = control.items[1] if control is not None else None
        if counted and all(_names(bound, iterator) for bound in counted[1][:2]):
            return False
    if (
        kind == "Part_Ref"
        and isinstance(bindings.get(str(node.items[0]).lower()), _BoundedArray)
        and _names(node.items[1], iterator)
    ):
        return True
    return (
        _indexes_bounded(getattr(node, "children", ()), iterator, bindings)
        if isinstance(node, Base)
        else False
    )


@dataclass(frozen=True)
class _BoundedArray[Element](ABC):
    """A Fortran array of constant bounds whose elements are known one by one."""

    # What the array is, as diagnostics name it.
    role: ClassVar[str]

    name: str
    dtype: ScalarType
    bounds: tuple[tuple[int, int], ...]
    elements: tuple[Element, ...]

    @property
    def rank(self) -> int:
        return len(self.bounds)

    def offset(self, indices: Sequence[int], location: SourceLocation) -> int:
        """The position in ``elements`` of the element at constant subscripts, which must be within the bounds."""
        offset, pitch = 0, 1
        for index, (lower, upper) in zip(indices, self.bounds, strict=True):
            if not lower <= index <= upper:
                raise CompilationError(
                    f"{self.role} array subscript outside bounds of {self.name}",
                    location,
                )
            offset += (index - lower) * pitch
            pitch *= max(0, upper - lower + 1)
        return offset

    @abstractmethod
    def element(
        self, indices: Sequence[int], location: SourceLocation
    ) -> Element: ...

    @abstractmethod
    def value(self, indices: Sequence[int], location: SourceLocation) -> Expr:
        """What reading the element at constant subscripts is, as an expression."""


@dataclass(frozen=True)
class _PrivateArray(_BoundedArray[Symbol]):
    """A bounded Fortran array represented by independently defined scalars."""

    role = "private"

    def element(
        self, indices: Sequence[int], location: SourceLocation
    ) -> Symbol:
        return self.elements[self.offset(indices, location)]

    def value(self, indices: Sequence[int], location: SourceLocation) -> Expr:
        return Reference(self.element(indices, location))


@dataclass(frozen=True)
class _ConstantArray(_BoundedArray[Expr]):
    """Immutable declared constants; these are not private runtime storage."""

    role = "constant"

    def element(self, indices: Sequence[int], location: SourceLocation) -> Expr:
        offset = self.offset(indices, location)
        if offset >= len(self.elements):
            raise CompilationError(
                "PARAMETER arrays require dependency-ordered initializers",
                location,
            )
        return self.elements[offset]

    def value(self, indices: Sequence[int], location: SourceLocation) -> Expr:
        return self.element(indices, location)


@dataclass(frozen=True)
class _FixedVector:
    """A transient bounded expression, expanded before the public scalar IR."""

    dtype: ScalarType
    elements: tuple[Expr, ...]


# Type of storage used by a variable during lowering.
# Dictates what storage will be used in the resulting C++ code.
# Is either:
# - Symbol - scalar or assumed shape array
# - _PrivateArray - fixed size array of (modifiable) scalars
# - _ConstantArray - fixed size array of constants
_Storage = Symbol | _PrivateArray | _ConstantArray

# Value of an expression while it is lowered
# Is either:
# - Expr - literal, reference, array access, ...
# - _FixedVector - array expression
#
# _PrivateArray is the whole array and _FixedVector is an expression.
_Value = Expr | _FixedVector


@dataclass(frozen=True)
class _Call:
    """A call to a helper, such as `entry at m.f90:10 -> outer`."""

    # The routine that contains the call.
    caller: _Routine

    # The source file and line of the call.
    path: str
    line: int

    # The name of the called helper.
    # It is not a `_Routine`, because an error in the helper's declarations
    # names the call before the helper's `_Routine` exists.
    helper_name: str

    def __str__(self) -> str:
        return (
            f"{self.caller.name} at {self.path}:{self.line}"
            f" -> {self.helper_name}"
        )


class _IteratorValues(NamedTuple):
    """The values that the iterator of an unrolled loop takes."""

    # One value per iteration, such as 1, 2 and 3 for `do k = 1, 3`.
    iterations: list[int | Expr]

    # The value the iterator has after the loop, such as 4 for `do k = 1, 3`.
    after_loop: int | Expr


@dataclass(frozen=True)
class _Frame:
    """Lowered routine and auxiliary information used for lowering."""

    routine: _Routine

    # What source declares for each name
    declarations: Mapping[str, _Declaration]

    # What is in the actual name
    bindings: Mapping[str, _Storage]

    # The calls that led here, the entry's call first.
    # For example `entry at m.f90:10 -> outer`, `outer at m.f90:20 -> inner`
    # when `routine` is `inner`.
    # Empty when `routine` is the entry.
    # Used to reject recursion, to limit the depth of calls and in error
    # messages.
    inlined_through_chain: tuple[_Call, ...]

    # Counters of the loops we are currently inside, including the callers' loops.
    # Set is frozen because we create a new frame when entering a new loop.
    active_iterators: frozenset[Symbol]


@dataclass
class _CallBinding:
    """
    What binding the actual arguments of one call to a helper produces.

    The examples are for `call scale(w, a(i))`, where `w` is a private array
    and the helper is:

        pure subroutine scale(v, x)
            real(8), intent(inout) :: v(2)
            real(8), intent(inout) :: x
            x = x * v(1)
        end subroutine scale
    """

    # The storage that each dummy argument stands for, by its name.
    # Here `v` is `w` itself, and `x` is a new scalar copy of `a(i)`.
    # The result variable of a function helper is added too.
    actuals: dict[str, _Storage] = field(default_factory=dict)

    # Statements that go before the helper's statements.
    # Here `x = a(i)`, which gives the copy its value.
    prelude: list[Statement] = field(default_factory=list)

    # The scalar storage of each argument, one set per argument, in order.
    # Here the elements of `w`, then the copy `x`.
    storage: list[set[Symbol]] = field(default_factory=list)

    # The storage the helper may change.
    # Here the elements of `w` and the copy `x`.
    writable: set[Symbol] = field(default_factory=set)

    # Each element passed by Copy-back, with its copy.
    # Here `a(i)` with `x`: after the helper's statements, `a(i) = x`.
    copy_backs: list[tuple[ArrayAccess, Symbol]] = field(default_factory=list)

    # Elements of private arrays that the helper may not change.
    # They are passed to a dummy without INTENT from a variable that the caller
    # may not change.
    read_only: set[Symbol] = field(default_factory=set)


def _constant(values: tuple[int | None, ...]) -> TypeGuard[tuple[int, ...]]:
    """Whether all of the values of INTEGER expressions are constants."""
    return not any(value is None for value in values)


def _scalars(values: tuple[_Value, ...]) -> TypeGuard[tuple[Expr, ...]]:
    """Whether none of the values is a fixed vector."""
    return not any(isinstance(value, _FixedVector) for value in values)


def _constant_value(value: _Value, location: SourceLocation) -> int | None:
    """The value of a constant INTEGER expression, as ``constant_integer`` finds it; None for a fixed vector."""
    return (
        None
        if isinstance(value, _FixedVector)
        else constant_integer(value, location)
    )


def _assignable(
    values: tuple[Expr, ...],
) -> TypeGuard[tuple[Reference | ArrayAccess, ...]]:
    """Whether all of the values are variables or array elements, which an assignment can define."""
    return not any(
        not isinstance(item, (Reference, ArrayAccess)) for item in values
    )


@dataclass(frozen=True)
class ProcedureCandidate:
    """A module procedure and its frontend result, before dependence checks."""

    module: str
    name: str
    location: SourceLocation
    annotated: bool
    lowerable: bool
    reason: str | None = None

    @property
    def qualified_name(self) -> str:
        return f"{self.module}::{self.name}"


# What a kind or other INTEGER constant expression can be given as: its syntax, a name or a value.
_KindValue = Base | str | int


class _KindScope:
    """Resolve declared INTEGER constants lazily under the supported ABI model.

    Unsupported, unrelated module declarations must not make a selected routine
    fail. In particular, an arbitrary variable named ``knd`` is never assumed to
    mean double precision.
    """

    intrinsic_kinds = {
        "iso_fortran_env": {"int32": 4, "int64": 8, "real32": 4, "real64": 8},
        "iso_c_binding": {"c_float": 4, "c_double": 8},
    }

    def __init__(
        self,
        specification: Base | None = None,
        parent: _KindScope | None = None,
    ):
        self.parent = parent
        # The names a specification imports or declares, each with its value or expression if it is a default
        # INTEGER constant, else None.
        self.values: dict[str, _KindValue | None] = {}
        for node in getattr(specification, "content", ()):
            if type(node).__name__ == "Use_Stmt":
                self.values.update(
                    (name, item[2])
                    for name, item in _intrinsic_kind_imports(node).items()
                )
            elif type(node).__name__ == "Type_Declaration_Stmt":
                dtype, attributes, entities = node.items
                parameter = any(
                    str(item).upper() == "PARAMETER"
                    for item in getattr(attributes, "items", ())
                )
                default_integer = type(
                    dtype
                ).__name__ == "Intrinsic_Type_Spec" and dtype.items == (
                    "INTEGER",
                    None,
                )
                for entity in entities.items:
                    name, dimensions, length, initializer = entity.items
                    value = None
                    if (
                        parameter
                        and default_integer
                        and dimensions is None
                        and length is None
                        and initializer
                    ):
                        value = initializer.items[1]
                    self.values[str(name).lower()] = value

    def has_constant(self, name: str) -> bool:
        if name in self.values:
            return self.values[name] is not None
        return self.parent is not None and self.parent.has_constant(name)

    def integer(
        self,
        node: _KindValue,
        location: SourceLocation,
        active: frozenset[str] = frozenset(),
    ) -> int:
        kind = type(node).__name__
        if isinstance(node, int):
            return node
        if kind == "Name" or isinstance(node, str):
            name = str(node).lower()
            if name.isdigit():
                return int(name)
            if name in active:
                raise CompilationError(
                    f"cyclic kind parameter {name}", location
                )
            if name in self.values:
                value = self.values[name]
                if value is not None:
                    return self.integer(value, location, active | {name})
            elif self.parent is not None:
                return self.parent.integer(node, location, active)
            raise CompilationError(
                f"unresolved INTEGER kind parameter {name}", location
            )
        if kind == "Int_Literal_Constant" and node.items[1] is None:
            return int(node.items[0])
        if kind == "Parenthesis":
            return self.integer(node.items[1], location, active)
        if kind == "Intrinsic_Function_Reference":
            name, arguments = node.items
            args = getattr(arguments, "items", ())
            if str(name).upper() == "KIND" and len(args) == 1:
                argument = args[0]
                if (
                    type(argument).__name__ == "Actual_Arg_Spec"
                    and str(argument.items[0]).lower() == "x"
                ):
                    argument = argument.items[1]
                if type(argument).__name__ in {
                    "Real_Literal_Constant",
                    "Int_Literal_Constant",
                    "Logical_Literal_Constant",
                }:
                    value, selector = argument.items
                    return (
                        self.integer(selector, location, active)
                        if selector is not None
                        else (
                            8
                            if type(argument).__name__
                            == "Real_Literal_Constant"
                            and "d" in value.lower()
                            else 4
                        )
                    )
        items = getattr(node, "items", ())
        if len(items) == 2 and str(items[0]) in {"+", "-"}:
            operand = Literal(
                str(self.integer(items[1], location, active)),
                ScalarType.INTEGER,
            )
            value = constant_integer(Unary(str(items[0]), operand), location)
            if value is not None:
                return value
        if len(items) == 3 and str(items[1]) in {"+", "-", "*", "/"}:
            left = Literal(
                str(self.integer(items[0], location, active)),
                ScalarType.INTEGER,
            )
            right = Literal(
                str(self.integer(items[2], location, active)),
                ScalarType.INTEGER,
            )
            value = constant_integer(
                Binary(str(items[1]), left, right), location
            )
            if value is not None:
                return value
        raise CompilationError(
            f"unsupported INTEGER kind constant {node}", location
        )

    def real_type(
        self, selector: _KindValue, location: SourceLocation
    ) -> ScalarType:
        value = self.integer(selector, location)
        if value not in {4, 8}:
            raise CompilationError(
                f"unsupported REAL kind {value}; supported kinds are 4 and 8",
                location,
            )
        return ScalarType.REAL32 if value == 4 else ScalarType.REAL


class _Lowerer:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.symbols: list[Symbol] = []
        self.routines: dict[tuple[str, str], _Routine] = {}
        self.routine_nodes: dict[tuple[str, str], tuple[str, Base]] = {}
        self.module_kinds: dict[str, _KindScope] = {}
        self.annotated: set[tuple[str, str]] = set()
        self.active_kinds = _KindScope()
        self.parents: dict[tuple[str, str], tuple[str, str] | None] = {}
        self.active_frames: list[_Frame] = []
        # Elements of private arrays that are read-only while an inlined call runs: passed to a dummy without
        # INTENT from a variable the caller may not change.
        self.read_only: set[Symbol] = set()
        self.pending: list[Statement] = []
        # The assignment target being lowered: an element chosen at run time cannot be one.
        self.target_node: int | None = None
        self.inline_calls = 0
        self.private_array_groups = 0
        # The value of the variable of each loop that is being written out iteration by iteration: a constant,
        # or the expression that is as far from a point of the loops around it as the iteration says.
        self.unrolled_values: dict[Symbol, int | Expr] = {}
        self.unrolled_iterations = 0
        self.vector_elements = 0
        self.constant_initialization = False
        self.requires_numerical_environment = False

    def location(
        self, node: Base, inlined_through_chain: tuple[_Call, ...] = ()
    ) -> SourceLocation:
        call_stack = tuple(str(call) for call in inlined_through_chain)
        for child in walk(node):
            span = getattr(getattr(child, "item", None), "span", None)
            if span:
                return SourceLocation(self.path, span[0], call_stack)
        # Embedded actions (for example single-line IF assignments/calls) inherit
        # their source span from the enclosing parser node.
        parent = getattr(node, "parent", None)
        while parent is not None:
            span = getattr(getattr(parent, "item", None), "span", None)
            if span:
                return SourceLocation(self.path, span[0], call_stack)
            parent = getattr(parent, "parent", None)
        return SourceLocation(self.path, 1, call_stack)

    def error(
        self,
        message: str,
        node: Base,
        inlined_through_chain: tuple[_Call, ...] = (),
    ) -> CompilationError:
        return CompilationError(
            message, self.location(node, inlined_through_chain)
        )

    def discover(self, tree: Base) -> None:
        for module in (
            node for node in walk(tree) if type(node).__name__ == "Module"
        ):
            module_statement = next(
                child
                for child in module.content
                if type(child).__name__ == "Module_Stmt"
            )
            module_name = str(module_statement.items[1])
            specification = next(
                (
                    child
                    for child in module.content
                    if type(child).__name__ == "Specification_Part"
                ),
                None,
            )
            self.module_kinds[module_name.lower()] = _KindScope(specification)
            for part in module.content:
                if type(part).__name__ != "Module_Subprogram_Part":
                    continue
                for subroutine in part.content:
                    if type(subroutine).__name__ not in {
                        "Subroutine_Subprogram",
                        "Function_Subprogram",
                    }:
                        continue
                    annotated = any(
                        type(child).__name__ == "Comment"
                        and str(child).strip().lower() == "! kernel"
                        for child in subroutine.content
                    )
                    self.register_routine(
                        subroutine, module_name, None, annotated
                    )

    def register_routine(
        self,
        node: Base,
        module: str,
        parent: tuple[str, str] | None,
        annotated: bool = False,
    ) -> None:
        statement = next(
            child
            for child in node.content
            if type(child).__name__ in {"Subroutine_Stmt", "Function_Stmt"}
        )
        name = str(statement.items[1]).lower()
        key = (module.lower(), (parent[1] + "::" if parent else "") + name)
        if key in self.routine_nodes:
            raise self.error(f"duplicate procedure {name}", statement)
        self.routine_nodes[key] = (module, node)
        self.parents[key] = parent
        if annotated:
            self.annotated.add(key)
        for part in node.content:
            if type(part).__name__ == "Internal_Subprogram_Part":
                for child in part.content:
                    if type(child).__name__ in {
                        "Subroutine_Subprogram",
                        "Function_Subprogram",
                    }:
                        self.register_routine(child, module, key)

    def get_routine(
        self, key: tuple[str, str], inlined_through_chain: tuple[str, ...] = ()
    ) -> _Routine:
        """
        Get the routine with a routine key, such as `(flow, scale)`.

        Its declarations are read the first time.
        An error in them names the calls in `inlined_through_chain`.
        """
        if key not in self.routines:
            module, node = self.routine_nodes[key]
            try:
                self.routines[key] = self.read_routine(node, module, key)
            except CompilationError as error:
                location = error.location
                if location is not None:
                    location = SourceLocation(
                        location.path, location.line, inlined_through_chain
                    )
                raise CompilationError(error.message, location) from error
        return self.routines[key]

    def read_routine(
        self, node: Base, module: str, key: tuple[str, str]
    ) -> _Routine:
        """
        Read a subroutine or function: its header, its declarations and its
        statements.

        For

            pure real(8) function twice(x)
                real(8), intent(in) :: x
                twice = 2 * x
            end function twice

        a pure **Routine** with the **Dummy argument** `x`, the result
        `twice`, the declarations of `x` and `twice`, and one statement.
        """
        statement = next(
            child
            for child in node.content
            if type(child).__name__ in {"Subroutine_Stmt", "Function_Stmt"}
        )
        _, name, argument_list, _ = statement.items

        result_name = self.find_result_name(statement)
        prefix = self.read_prefix(statement)

        arguments = (
            tuple(str(value).lower() for value in argument_list.items)
            if argument_list is not None
            else ()
        )
        if len(set(arguments)) != len(arguments):
            raise self.error("duplicate dummy argument names", statement)

        # The kind constants that the declarations can use, such as `knd` in
        # `real(knd)`: the routine's own, then those of its parent routine or
        # of its module.
        specification = next(
            (
                child
                for child in node.content
                if type(child).__name__ == "Specification_Part"
            ),
            None,
        )
        parent = self.parents[key]
        parent_kinds = (
            self.get_routine(parent).kinds
            if parent
            else self.module_kinds[module.lower()]
        )
        kinds = _KindScope(specification, parent_kinds)

        declarations: list[_Declaration] = []
        execution: tuple[Base, ...] = ()
        for child in node.content:
            kind = type(child).__name__
            if kind == "Specification_Part":
                declarations.extend(
                    self.specification(child, set(arguments), kinds)
                )
            elif kind == "Execution_Part":
                execution = tuple(child.content)
            elif kind not in {
                "Comment",
                "Subroutine_Stmt",
                "End_Subroutine_Stmt",
                "Function_Stmt",
                "End_Function_Stmt",
                "Internal_Subprogram_Part",
            }:
                raise self.error(
                    f"unsupported subroutine construct {kind}", child
                )

        names = [declaration.name for declaration in declarations]
        if len(set(names)) != len(names):
            raise self.error("duplicate declarations", statement)
        undeclared = set(arguments) - set(names)
        if undeclared:
            raise self.error(
                f"dummy arguments require explicit declarations: {', '.join(sorted(undeclared))}",
                statement,
            )

        if result_name is not None and result_name not in names:
            declarations.append(
                self.build_result_declaration(
                    result_name, prefix.result_type, kinds, statement
                )
            )

        return _Routine(
            str(name),
            module,
            arguments,
            tuple(declarations),
            execution,
            self.location(statement),
            kinds,
            key,
            parent,
            result_name,
            prefix.pure,
        )

    def find_result_name(self, statement: Base) -> str | None:
        """
        Find the name of a function's result in its header statement.

        For `function twice(x) result(y)`: `y`.
        For `function twice(x)`: `twice`.
        For a subroutine, which has no result: None.

        Any suffix of a subroutine is rejected, and so is a BIND suffix of a
        function, such as `bind(c)` in `function twice(x) result(y) bind(c)`.
        A function with `bind(c)` and no RESULT crashes instead (#19).
        """
        _, name, _, suffix = statement.items
        if type(statement).__name__ != "Function_Stmt":
            if suffix is not None:
                raise self.error(
                    "BIND and other subroutine suffixes are unsupported",
                    statement,
                )
            return None

        if suffix is not None and suffix.items[1] is not None:
            raise self.error(
                "BIND function suffixes are unsupported", statement
            )

        if suffix is not None and suffix.items[0]:
            return str(suffix.items[0]).lower()
        return str(name).lower()

    def read_prefix(self, statement: Base) -> _RoutinePrefix:
        """
        Read the prefix of a routine header into a `_Prefix`.

        The prefix may hold PURE, RECURSIVE and the intrinsic type spec of a
        function's result.
        Anything else, such as ELEMENTAL, is rejected.
        """
        prefix = statement.items[0]
        result_type = next(
            (
                value
                for value in getattr(prefix, "items", ())
                if type(value).__name__ == "Intrinsic_Type_Spec"
            ),
            None,
        )

        if prefix is not None and any(
            str(value).upper() not in {"PURE", "RECURSIVE"}
            and value is not result_type
            for value in prefix.items
        ):
            raise self.error(
                f"unsupported subroutine prefix {prefix}", statement
            )

        return _RoutinePrefix(
            pure=any(
                str(value).upper() == "PURE"
                for value in getattr(prefix, "items", ())
            ),
            result_type=result_type,
        )

    def build_result_declaration(
        self,
        result_name: str,
        result_type: Base | None,
        kinds: _KindScope,
        statement: Base,
    ) -> _Declaration:
        """
        Build the declaration of a function's result from the type spec in its
        header, for a result that the function's body does not declare.

        For `pure real(8) function twice(x)`: a REAL scalar `twice`.
        """
        if result_type is None:
            raise self.error(
                "function result requires an explicit scalar declaration",
                statement,
            )

        type_name, selector = result_type.items
        if str(type_name).upper() == "REAL":
            dtype = (
                ScalarType.REAL32
                if selector is None
                else kinds.real_type(
                    selector.items[1], self.location(statement)
                )
            )
        elif str(type_name).upper() == "DOUBLE PRECISION" and selector is None:
            dtype = ScalarType.REAL
        elif (
            str(type_name).upper() in {"INTEGER", "LOGICAL"}
            and selector is None
        ):
            dtype = (
                ScalarType.INTEGER
                if str(type_name).upper() == "INTEGER"
                else ScalarType.LOGICAL
            )
        else:
            raise self.error("unsupported function result type", statement)

        return _Declaration(
            result_name,
            dtype,
            0,
            None,
            self.location(statement),
            result_name,
        )

    def specification(
        self, node: Base, arguments: set[str], kinds: _KindScope
    ) -> list[_Declaration]:
        declarations: list[_Declaration] = []
        for child in node.content:
            kind = type(child).__name__
            if kind == "Type_Declaration_Stmt":
                type_node, attributes, entities = child.items
                if (
                    type(type_node).__name__ == "Intrinsic_Type_Spec"
                    and type_node.items == ("INTEGER", None)
                    and tuple(
                        str(item).upper()
                        for item in getattr(attributes, "items", ())
                    )
                    == ("PARAMETER",)
                    and all(
                        entity.items[1] is None and entity.items[3] is not None
                        for entity in entities.items
                    )
                ):
                    if any(
                        str(entity.items[0]).lower() in arguments
                        for entity in entities.items
                    ):
                        raise self.error(
                            "dummy arguments cannot be PARAMETER constants",
                            child,
                        )
                    continue
                declarations.extend(
                    self.read_declaration(child, arguments, kinds)
                )
            elif kind == "Use_Stmt" and str(child.items[2]).lower() in {
                *_KindScope.intrinsic_kinds,
                "ieee_arithmetic",
                "ieee_exceptions",
            }:
                if str(child.items[0]).upper() == "NON_INTRINSIC":
                    raise self.error(
                        "non-intrinsic module imports are unsupported", child
                    )
            elif kind == "Implicit_Part":
                for item in child.content:
                    if type(item).__name__ == "Comment":
                        continue
                    if (
                        type(item).__name__ != "Implicit_Stmt"
                        or str(item).strip().upper() != "IMPLICIT NONE"
                    ):
                        raise self.error(
                            "only IMPLICIT NONE is supported", item
                        )
            elif kind != "Comment":
                raise self.error(
                    f"unsupported specification statement {kind}: {child}",
                    child,
                )
        return declarations

    def read_declaration(
        self, node: Base, arguments: set[str], kinds: _KindScope
    ) -> list[_Declaration]:
        """
        Read one type declaration statement into one record per declared name.

        For `real(8), intent(in) :: a(:), x`: the records of `a`, a REAL array
        of rank 1, and of `x`, a REAL scalar, both of intent `in`.

        `arguments` holds the routine's **Dummy argument** names, such as
        `{"a", "x"}`.
        """
        type_spec, attribute_list, entities = node.items

        dtype = self.convert_declared_type_spec(type_spec, node, kinds)

        attributes = self.read_declaration_attributes(attribute_list, node)

        return [
            self.build_declared_name(
                entity, dtype, attributes, arguments, kinds, node
            )
            for entity in entities.items
        ]

    def convert_declared_type_spec(
        self, type_spec: Base, statement: Base, kinds: _KindScope
    ) -> ScalarType:
        """
        Convert the type spec of a declaration statement into a scalar type.

        For example, `integer` gives `ScalarType.INTEGER`, `real` gives
        `ScalarType.REAL32`, and `real(8)` and `double precision` give
        `ScalarType.REAL`.
        """
        if type(type_spec).__name__ != "Intrinsic_Type_Spec":
            raise self.error(
                "only INTEGER, LOGICAL, and REAL declarations are supported",
                statement,
            )

        type_name, selector = type_spec.items
        if str(type_name).upper() == "INTEGER" and selector is None:
            return ScalarType.INTEGER
        if str(type_name).upper() == "LOGICAL" and selector is None:
            return ScalarType.LOGICAL
        if str(type_name).upper() == "REAL" and selector is None:
            return ScalarType.REAL32
        if (
            str(type_name).upper() == "REAL"
            and selector is not None
            and type(selector).__name__ == "Kind_Selector"
        ):
            return kinds.real_type(selector.items[1], self.location(statement))
        if str(type_name).upper() == "DOUBLE PRECISION" and selector is None:
            return ScalarType.REAL
        raise self.error(
            "only default INTEGER, LOGICAL, and REAL kinds 4 and 8 are supported",
            statement,
        )

    def read_declaration_attributes(
        self, attributes: Base | None, statement: Base
    ) -> _DeclarationAttributes:
        """
        Read the attributes of a declaration statement, such as
        `intent(in), dimension(:)` in `real(8), intent(in), dimension(:) :: a`.
        """
        intent: str | None = None
        dimensions = None
        contiguous = False
        constant = False
        by_value = False
        for attribute in attributes.items if attributes is not None else ():
            kind = type(attribute).__name__
            if kind == "Intent_Attr_Spec":
                if intent is not None:
                    raise self.error("duplicate INTENT attributes", statement)
                intent = str(attribute.items[1]).lower()
            elif kind == "Dimension_Attr_Spec":
                dimensions = attribute.items[1]
            elif kind == "Attr_Spec" and str(attribute).upper() == "CONTIGUOUS":
                contiguous = True
            elif kind == "Attr_Spec" and str(attribute).upper() == "TARGET":
                # TARGET lets a Fortran pointer point at the variable.
                # The compiler supports no pointers, so TARGET changes nothing.
                continue
            elif kind == "Attr_Spec" and str(attribute).upper() == "PARAMETER":
                constant = True
            elif kind == "Attr_Spec" and str(attribute).upper() == "VALUE":
                by_value = True
            else:
                raise self.error(
                    f"unsupported declaration attribute {attribute}", statement
                )

        return _DeclarationAttributes(
            intent=intent,
            dimensions=dimensions,
            contiguous=contiguous,
            constant=constant,
            by_value=by_value,
        )

    def build_declared_name(
        self,
        entity: Base,
        dtype: ScalarType,
        attributes: _DeclarationAttributes,
        arguments: set[str],
        kinds: _KindScope,
        statement: Base,
    ) -> _Declaration:
        """
        Check one name of a declaration statement and build its record.

        For `x` in `real(8), intent(in) :: a(:), x`: a REAL scalar of intent
        `in`.

        `entity` is the name as declared, with its own shape and initializer
        if it has them, such as `c(2) = (/ 0.5d0, 2.0d0 /)`.
        """
        name_node, entity_dimensions, length, initializer = entity.items
        name = str(name_node).lower()

        if length is not None or (
            initializer is not None and not attributes.constant
        ):
            raise self.error(
                "initialized variables, PARAMETER declarations, and character lengths are unsupported",
                statement,
            )

        if attributes.dimensions is not None and entity_dimensions is not None:
            raise self.error(
                f"duplicate array dimensions for {name}", statement
            )

        shape = (
            entity_dimensions
            if entity_dimensions is not None
            else attributes.dimensions
        )
        rank = 0
        bounds: tuple[tuple[int, int], ...] = ()
        if shape is not None:
            rank = len(shape.items)
            if dtype is ScalarType.LOGICAL:
                raise self.error("LOGICAL arrays are unsupported", statement)
            bounds = self.read_array_bounds(
                shape, name, arguments, kinds, statement
            )
        elif attributes.contiguous:
            raise self.error("CONTIGUOUS requires an array", statement)

        intent = attributes.intent
        if name in arguments:
            # A dummy argument declared without INTENT, such as `a` in
            # `real(8) :: a(:)`, is read and written if it is an array.
            # A scalar one is only read, and a write to it is an error.
            if intent is None:
                intent = "inout" if rank else "in"
        elif attributes.intent is not None:
            raise self.error(
                f"INTENT is only valid for dummy arguments: {name}", statement
            )

        if attributes.constant and (
            name in arguments
            or initializer is None
            or rank
            and (rank != 1 or not bounds)
        ):
            raise self.error(
                "PARAMETER declarations require initialized scalars or bounded rank-one vectors",
                statement,
            )

        if attributes.by_value and (
            name not in arguments or rank or intent != "in"
        ):
            raise self.error(
                "VALUE currently requires a read-only scalar dummy", statement
            )

        return _Declaration(
            name=name,
            dtype=dtype,
            rank=rank,
            intent=intent,
            location=self.location(statement),
            spelling=str(name_node),
            inferred_intent=name in arguments and attributes.intent is None,
            bounds=bounds,
            initializer=initializer.items[1] if initializer else None,
            constant=attributes.constant,
            by_value=attributes.by_value,
        )

    def read_array_bounds(
        self,
        shape: Base,
        name: str,
        arguments: set[str],
        kinds: _KindScope,
        statement: Base,
    ) -> tuple[tuple[int, int], ...]:
        """
        Read the lower and upper bound of each axis of a declared array.

        For `w(0:2, 3)`, a **Private array**: `((0, 2), (1, 3))`.
        For `a(:, :)`, a **Dummy argument** of assumed shape: `()`, because its
        bounds are known only when the program runs.
        Only a **Dummy argument** may have an assumed shape.
        """
        if type(shape).__name__ == "Explicit_Shape_Spec_List":
            bounds = tuple(
                (
                    1
                    if item.items[0] is None
                    else kinds.integer(item.items[0], self.location(statement)),
                    kinds.integer(item.items[1], self.location(statement)),
                )
                for item in shape.items
            )

            count = 1
            for lower, upper in bounds:
                count *= max(0, upper - lower + 1)
            if count > SCALARIZED_ELEMENTS:
                raise self.error(
                    f"private fixed array exceeds the {SCALARIZED_ELEMENTS}-element scalarization budget",
                    statement,
                )
            return bounds

        if type(shape).__name__ != "Assumed_Shape_Spec_List" or any(
            value.items != (None, None) for value in shape.items
        ):
            raise self.error(
                "arrays require assumed shape ':' or bounded constant explicit shape",
                statement,
            )

        if name not in arguments:
            raise self.error(f"local arrays are unsupported: {name}", statement)
        return ()

    def selected_element(
        self, symbol: _PrivateArray, index: Expr, location: SourceLocation
    ) -> Reference:
        """The element of a private vector at a run-time index, as a chain of comparisons with each index.

        An index outside the bounds, which Fortran leaves undefined, gives the last element.
        """
        lower, upper = symbol.bounds[0]
        index_symbol = self.temporary(
            ScalarType.INTEGER, location, "fort_element_index"
        )
        value_symbol = self.temporary(
            symbol.dtype, location, "fort_element_value"
        )
        self.pending.append(
            Assignment(Reference(index_symbol), index, location)
        )
        selected = Block(
            (
                Assignment(
                    Reference(value_symbol),
                    Reference(symbol.element((upper,), location)),
                    location,
                ),
            )
        )
        for position in range(upper - 1, lower - 1, -1):
            selected = Block(
                (
                    If(
                        Binary(
                            "==",
                            Reference(index_symbol),
                            Literal(str(position), ScalarType.INTEGER),
                        ),
                        Block(
                            (
                                Assignment(
                                    Reference(value_symbol),
                                    Reference(
                                        symbol.element((position,), location)
                                    ),
                                    location,
                                ),
                            )
                        ),
                        selected,
                        location,
                    ),
                )
            )
        self.pending.extend(selected.statements)
        return Reference(value_symbol)

    def private_array(self, declaration: _Declaration) -> _PrivateArray:
        """A fixed array of the declaration's bounds, as one scalar per element."""
        count = 1
        for lower, upper in declaration.bounds:
            count *= max(0, upper - lower + 1)
        group_id = self.private_array_groups
        self.private_array_groups += 1
        elements = tuple(
            self.new_symbol(
                replace(
                    declaration,
                    spelling=f"{declaration.spelling}_{index}",
                    rank=0,
                    intent=None,
                ),
                private_array_origin=PrivateArrayOrigin(
                    group_id, declaration.bounds, index
                ),
            )
            for index in range(count)
        )
        return _PrivateArray(
            declaration.name, declaration.dtype, declaration.bounds, elements
        )

    def new_symbol(
        self,
        declaration: _Declaration,
        parameter: bool = False,
        *,
        private_array_origin: PrivateArrayOrigin | None = None,
    ) -> Symbol:
        symbol = Symbol(
            len(self.symbols),
            declaration.spelling,
            declaration.dtype,
            declaration.rank,
            declaration.intent,
            parameter,
            private_array_origin,
            declaration.by_value,
        )
        self.symbols.append(symbol)
        return symbol

    def lower_entry(self, routine: _Routine) -> FunctionIR:
        """Lower an entry, with the helpers that it calls inlined."""
        self.check_entry(routine)

        dummy_argument_symbols = self.create_dummy_argument_symbols(routine)
        body = self.lower_routine_body(
            routine,
            dummy_argument_bindings=dummy_argument_symbols,
            inlined_through_chain=(),
            active_iterators=frozenset(),
        )

        return FunctionIR(
            routine.name,
            routine.module,
            tuple(dummy_argument_symbols.values()),
            tuple(self.symbols),
            body,
            self.path,
            requires_numerical_environment=self.requires_numerical_environment,
        )

    @staticmethod
    def check_entry(routine: _Routine) -> None:
        """
        Check that a routine can be an entry.

        It must be a module subroutine. Its array dummy arguments must have
        assumed shape, such as `a(:)`, and its scalar ones must be read-only,
        such as `integer, intent(in) :: n`.
        """
        if routine.result is not None or routine.parent is not None:
            raise CompilationError(
                "entries must be module subroutines", routine.location
            )

        declarations = [
            declaration
            for declaration in routine.declarations
            if declaration.name in routine.arguments
        ]
        if any(declaration.bounds for declaration in declarations):
            raise CompilationError(
                "entry arrays must have assumed shape ':' in every dimension",
                routine.location,
            )

        if any(
            not declaration.rank and declaration.intent != "in"
            for declaration in declarations
        ):
            raise CompilationError(
                "writable scalar entry dummy arguments are unsupported",
                routine.location,
            )

    def create_dummy_argument_symbols(
        self, routine: _Routine
    ) -> dict[str, Symbol]:
        """
        Create one symbol for each dummy argument of an entry.

        They are in the order of the header, such as `a`, `n` for
        `subroutine entry(a, n)`.
        """
        declarations = {
            declaration.name: declaration
            for declaration in routine.declarations
        }
        return {
            name: self.new_symbol(declarations[name], parameter=True)
            for name in routine.arguments
        }

    def lower_routine_body(
        self,
        routine: _Routine,
        dummy_argument_bindings: Mapping[str, _Storage],
        inlined_through_chain: tuple[_Call, ...],
        active_iterators: frozenset[Symbol],
    ) -> Block:
        """
        Lower a routine whose dummy arguments already have storage.

        `dummy_argument_bindings` holds that storage. For a function, it also
        holds the storage of the result variable.

        The routine's own variables get their storage here.
        """
        declarations = {
            declaration.name: declaration
            for declaration in routine.declarations
        }
        outer_bindings: Mapping[str, _Storage] = {}

        # A routine written inside another one also sees the names of the outer
        # routine, except those that it declares itself.
        if routine.parent is not None:
            outer_frame = next(
                (
                    active_frame
                    for active_frame in reversed(self.active_frames)
                    if active_frame.routine.key == routine.parent
                ),
                None,
            )
            if outer_frame is None:
                raise CompilationError(
                    "internal helper requires its lexical host activation",
                    routine.location,
                )

            outer_bindings = outer_frame.bindings
            declarations = {
                **{
                    name: replace(value, intent="in") if routine.pure else value
                    for name, value in outer_frame.declarations.items()
                },
                **declarations,
            }

        bindings = {
            **outer_bindings,
            **dummy_argument_bindings,
            **self.create_local_storage(routine, dummy_argument_bindings),
        }

        # The frame holds this dict, not a copy, so it also sees the elements
        # that `lower_initializers` puts in `bindings`.
        frame = _Frame(
            routine=routine,
            declarations=declarations,
            bindings=bindings,
            inlined_through_chain=inlined_through_chain,
            active_iterators=active_iterators,
        )

        previous_kinds = self.active_kinds
        self.active_kinds = routine.kinds
        self.active_frames.append(frame)
        try:
            initializers = self.lower_initializers(
                routine, declarations, bindings
            )
            body = self.lower_statements(routine.execution, frame)
            return Block((*initializers, *body.statements))
        finally:
            self.active_frames.pop()
            self.active_kinds = previous_kinds

    def create_local_storage(
        self,
        routine: _Routine,
        dummy_argument_bindings: Mapping[str, _Storage],
    ) -> dict[str, _Storage]:
        """
        Create the storage of the variables that a routine declares itself.

        These are the declared names that are not in `dummy_argument_bindings`.

        A constant array has no elements yet, see `lower_initializers`.
        """
        storage: dict[str, _Storage] = {}
        for declaration in routine.declarations:
            if declaration.name in dummy_argument_bindings:
                continue

            if declaration.constant and declaration.rank:
                storage[declaration.name] = _ConstantArray(
                    declaration.name,
                    declaration.dtype,
                    declaration.bounds,
                    elements=(),
                )
            elif declaration.bounds:
                storage[declaration.name] = self.private_array(declaration)
            else:
                storage[declaration.name] = self.new_symbol(declaration)
        return storage

    def lower_initializers(
        self,
        routine: _Routine,
        declarations: Mapping[str, _Declaration],
        bindings: dict[str, _Storage],
    ) -> list[Statement]:
        """
        Lower the initial values in a routine's declarations, top to bottom.

        For a scalar, returns an assignment, after the statements that compute
        its value. They come before the routine's statements.
        For `real(8), parameter :: h = 0.5d0`:

        h = 0.5d0

        For a constant array, returns nothing. It fills the array instead: it
        puts the array with its elements in `bindings`.

        `declarations` and `bindings` hold all names that the routine sees.
        """
        statements: list[Statement] = []
        for declaration in routine.declarations:
            if declaration.initializer is None:
                continue

            storage = bindings[declaration.name]
            if isinstance(storage, _ConstantArray):
                elements = self.evaluate_constant_array(
                    declaration, declarations, bindings
                )
                bindings[declaration.name] = replace(storage, elements=elements)
                continue

            value, prelude = self.evaluate_initializer(declaration, bindings)
            if isinstance(value, _FixedVector):
                raise CompilationError(
                    "scalar PARAMETER initializer requires a scalar expression",
                    declaration.location,
                )

            statements.extend(prelude)
            statements.append(
                Assignment(Reference(storage), value, declaration.location)
            )
        return statements

    def evaluate_constant_array(
        self,
        declaration: _Declaration,
        declarations: Mapping[str, _Declaration],
        bindings: Mapping[str, _Storage],
    ) -> tuple[Expr, ...]:
        """
        Compute the elements of one constant array.

        For `real(8), parameter :: c(2) = (/ 0.5d0, 2.0d0 /)`, they are `0.5d0`
        and `2.0d0`.
        For `real(8), parameter :: c(2) = 0.5d0`, both are `0.5d0`.

        The initial value can use a constant array that is declared above this
        one, because `bindings` already holds its elements.
        """
        value, prelude = self.evaluate_initializer(declaration, bindings)

        lower, upper = declaration.bounds[0]
        count = max(0, upper - lower + 1)
        values = (
            value.elements
            if isinstance(value, _FixedVector)
            else (value,) * count
        )
        if len(values) != count:
            raise CompilationError(
                "PARAMETER vector initializer extent differs from its declaration",
                declaration.location,
            )

        # The only variables that an element may use are scalar constants, such
        # as `h` in `real(8), parameter :: c(2) = (/ h, 2 * h /)`.
        constant_symbols = {
            bindings[name]
            for name, item in declarations.items()
            if item.constant and isinstance(bindings.get(name), Symbol)
        }
        if prelude or any(
            isinstance(item, (ArrayAccess, Size))
            or isinstance(item, Reference)
            and item.symbol not in constant_symbols
            for expression in values
            for item in walk_expr(expression)
        ):
            raise CompilationError(
                "PARAMETER vector requires immutable constant expressions",
                declaration.location,
            )

        return tuple(
            self.convert(expression, declaration.dtype, declaration.location)
            for expression in values
        )

    def evaluate_initializer(
        self, declaration: _Declaration, bindings: Mapping[str, _Storage]
    ) -> tuple[_Value, tuple[Statement, ...]]:
        """
        Evaluate the initial value in a declaration, such as `0.5d0` in
        `real(8), parameter :: h = 0.5d0`.

        Also returns the statements that compute it.
        """
        previous_constant = self.constant_initialization
        self.constant_initialization = declaration.constant
        try:
            return self.evaluated(
                declaration.initializer, bindings, declaration.location
            )
        finally:
            self.constant_initialization = previous_constant

    def evaluated(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> tuple[_Value, tuple[Statement, ...]]:
        """Keep pure-call work at the exact evaluation point of its expression."""
        previous = self.pending
        self.pending = []
        try:
            expression = self.expression(node, bindings, location)
            return expression, tuple(self.pending)
        finally:
            self.pending = previous

    def lower_statements(self, nodes: Sequence[Base], frame: _Frame) -> Block:
        """Lower a list of statements, each with the method for its kind."""
        statements: list[Statement] = []
        for node in nodes:
            kind = type(node).__name__
            if kind in {"Comment", "Continue_Stmt"}:
                continue

            location = self.location(node, frame.inlined_through_chain)
            if kind == "Assignment_Stmt":
                lowered = self.lower_assignment(node, frame, location)
            elif kind == "If_Stmt":
                lowered = self.lower_if_statement(node, frame, location)
            elif kind == "If_Construct":
                lowered = self.lower_if_construct(node, frame, location)
            elif kind == "Block_Nonlabel_Do_Construct":
                lowered = self.lower_do_loop(node, frame)
            elif kind == "Call_Stmt":
                lowered = self.lower_call_statement(node, frame, location)
            else:
                raise CompilationError(
                    f"unsupported execution construct {kind}: {node}", location
                )
            statements.extend(lowered)
        return Block(tuple(statements))

    def lower_assignment(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement]:
        """
        Lower an assignment, such as `a(i) = f(x)`.

        Statements that compute the two sides come first, such as those of the
        helper `f`.
        """
        target_node, _, value_node = node.items

        self.target_node = id(target_node)
        try:
            target, target_prelude = self.evaluated(
                target_node, frame.bindings, location
            )
        finally:
            self.target_node = None

        targets = (
            target.elements if isinstance(target, _FixedVector) else (target,)
        )
        if not _assignable(targets):
            raise CompilationError(
                "assignment targets must be scalar variables or array elements",
                location,
            )

        self.check_targets_writable(target_node, targets, frame, location)

        value, value_prelude = self.evaluated(
            value_node, frame.bindings, location
        )
        if (self.dtype(target) is ScalarType.LOGICAL) != (
            self.dtype(value) is ScalarType.LOGICAL
        ):
            raise CompilationError(
                "assignment requires compatible logical or numeric types",
                location,
            )

        statements = [*target_prelude, *value_prelude]
        if isinstance(target, _FixedVector):
            if (
                not isinstance(value, _FixedVector)
                and self.has_floating_value(value)
            ) or self.has_floating_work(statements):
                self.requires_numerical_environment = True

            statements.extend(
                self.assign_elements(targets, target.dtype, value, location)
            )
        elif isinstance(value, _FixedVector):
            raise CompilationError(
                "scalar assignment requires a scalar expression", location
            )
        else:
            statements.append(Assignment(targets[0], value, location))
        return statements

    def check_targets_writable(
        self,
        target_node: Base,
        targets: tuple[Reference | ArrayAccess, ...],
        frame: _Frame,
        location: SourceLocation,
    ) -> None:
        """
        Check that an assignment may change each of its targets.

        `target_node` is the left side as written, such as `w(1:2)`, and
        `targets` are the variables and array elements it stands for.
        """
        name = str(
            target_node
            if type(target_node).__name__ == "Name"
            else target_node.items[0]
        ).lower()

        if (
            frame.declarations[name].intent == "in"
            or frame.declarations[name].constant
            or any(
                item.symbol.intent == "in" or item.symbol in self.read_only
                for item in targets
            )
        ):
            raise CompilationError(
                f"cannot write INTENT(IN) variable {name}", location
            )

        if any(item.symbol in frame.active_iterators for item in targets):
            raise CompilationError(
                f"cannot modify active loop iterator {name}", location
            )

    def assign_elements(
        self,
        targets: tuple[Reference | ArrayAccess, ...],
        dtype: ScalarType,
        value: _Value,
        location: SourceLocation,
    ) -> list[Statement]:
        """
        Assign `value` to the elements of an array or an array section.

        The value is first saved in temporaries of the scalar type `dtype`.

        For `w(2:3) = w(1:2)`, where `w_0` is the element `w(1)`:

        fort_snapshot_7 = w_0
        fort_snapshot_8 = w_1
        w_1 = fort_snapshot_7
        w_2 = fort_snapshot_8

        For `w(1:2) = x`:

        fort_broadcast_7 = x
        w_0 = fort_broadcast_7
        w_1 = fort_broadcast_7
        """
        statements: list[Statement] = []
        saved: list[Reference] = []
        if isinstance(value, _FixedVector):
            if len(targets) != len(value.elements):
                raise CompilationError(
                    "array assignment vector extents differ", location
                )

            # Fortran computes the whole right side before it changes the left.
            # Without the temporaries, `w(2:3) = w(1:2)` would change `w(2)`
            # before reading it.
            for expression in value.elements:
                symbol = self.temporary(dtype, location, "fort_snapshot")
                statements.append(
                    Assignment(Reference(symbol), expression, location)
                )
                saved.append(Reference(symbol))
        else:
            symbol = self.temporary(dtype, location, "fort_broadcast")
            statements.append(Assignment(Reference(symbol), value, location))
            saved = [Reference(symbol)] * len(targets)

        statements.extend(
            Assignment(target, expression, location)
            for target, expression in zip(targets, saved, strict=True)
        )
        return statements

    def lower_if_statement(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement]:
        """Lower a one-line IF, such as `if (x > 0) y = x`."""
        condition, prelude = self.evaluated(
            node.items[0], frame.bindings, location
        )
        then_body = self.lower_statements((node.items[1],), frame)
        return self.build_if(condition, prelude, then_body, Block(()), location)

    def lower_if_construct(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement]:
        """
        Lower an IF construct, which ends with `end if`.

        An ELSE IF becomes an IF inside the else branch of the IF before it.

        For example:

        if (p) then
            x = 1
        else if (q) then
            x = 2
        else
            x = 3
        end if

        becomes:

        if (p) then
            x = 1
        else
            if (q) then
                x = 2
            else
                x = 3
            end if
        end if
        """
        # The first node can be a comment that stands before the construct.
        children = [
            child for child in node.content if type(child).__name__ != "Comment"
        ]
        if not children or type(children[0]).__name__ != "If_Then_Stmt":
            raise CompilationError(
                "IF construct has no original header", location
            )

        # Lower the statements of each branch.
        # A header is the line that starts a branch, such as `else if (q) then`.
        branches: list[tuple[Base, Block]] = []
        header = children[0]
        branch_nodes: list[Base] = []
        for child in children[1:]:
            if type(child).__name__ in {
                "Else_If_Stmt",
                "Else_Stmt",
                "End_If_Stmt",
            }:
                branches.append(
                    (header, self.lower_statements(branch_nodes, frame))
                )
                header, branch_nodes = child, []
            else:
                branch_nodes.append(child)

        # Nest the branches, the last one first,
        # because each IF holds the branches after it.
        # So the temporaries of a later condition are numbered before those of
        # an earlier one.
        statements: list[Statement] = []
        for header, body in reversed(branches):
            if type(header).__name__ == "Else_Stmt":
                statements = list(body.statements)
            else:
                header_location = self.location(
                    header, frame.inlined_through_chain
                )
                condition, prelude = self.evaluated(
                    header.items[0], frame.bindings, header_location
                )
                statements = self.build_if(
                    condition,
                    prelude,
                    body,
                    Block(tuple(statements)),
                    header_location,
                )
        return statements

    def build_if(
        self,
        condition: _Value,
        prelude: tuple[Statement, ...],
        then_body: Block,
        else_body: Block,
        location: SourceLocation,
    ) -> list[Statement]:
        """
        Build an IF from its lowered parts, after checking its condition.

        `prelude` holds the statements that compute the condition, such as
        those of the helper `f` in `if (f(x) > 0)`. They come before the IF.
        """
        if (
            isinstance(condition, _FixedVector)
            or self.dtype(condition) is not ScalarType.LOGICAL
        ):
            raise CompilationError("IF condition must be LOGICAL", location)

        return [*prelude, If(condition, then_body, else_body, location)]

    def lower_do_loop(self, node: Base, frame: _Frame) -> list[Statement]:
        """
        Lower a DO loop, such as `do i = 1, n`.

        It becomes one `Loop`, or one copy of its body per iteration when it
        indexes a private or constant array, see `lower_unrolled_loop`.
        """
        loop_nodes = [
            child for child in node.content if type(child).__name__ != "Comment"
        ]
        # The lines `do i = 1, n` and `end do` are not part of the body.
        do_statement, body_nodes = loop_nodes[0], loop_nodes[1:-1]
        location = self.location(do_statement, frame.inlined_through_chain)

        # Reject the other forms of DO, such as `do while (x > 0)`.
        if type(do_statement).__name__ != "Nonlabel_Do_Stmt":
            raise CompilationError(
                "only nonlabel counted DO loops are supported", location
            )

        control = do_statement.items[1]
        if (
            control is None
            or control.items[0] is not None
            or control.items[1] is None
            or any(value is not None for value in control.items[2:])
        ):
            raise CompilationError(
                "only counted DO loops are supported", location
            )

        # For `do i = 1, n, 2`, the ranges are `1`, `n` and `2`.
        iterator_node, ranges = control.items[1]
        iterator = self.resolve_iterator(iterator_node, frame, location)

        statements: list[Statement] = []
        step: Expr | int = 1
        if len(ranges) == 3:
            step, prelude = self.lower_loop_step(ranges[2], frame, location)
            statements.extend(prelude)

        lower, prelude = self.evaluated(ranges[0], frame.bindings, location)
        statements.extend(prelude)
        upper, prelude = self.evaluated(ranges[1], frame.bindings, location)
        statements.extend(prelude)
        if (
            isinstance(lower, _FixedVector)
            or isinstance(upper, _FixedVector)
            or any(
                self.dtype(value) != ScalarType.INTEGER
                for value in (lower, upper)
            )
        ):
            raise CompilationError(
                "loop bounds must be INTEGER expressions", location
            )

        # Inside the body, the iterator is active, so the body cannot change it.
        body_frame = replace(
            frame, active_iterators=frame.active_iterators | {iterator}
        )
        if _indexes_bounded(
            body_nodes, str(iterator_node).lower(), frame.bindings
        ):
            values = self.list_iterator_values(
                lower, upper, step, frame, location
            )
            statements.extend(
                self.lower_unrolled_loop(
                    iterator, values, body_nodes, body_frame, location
                )
            )
        else:
            body = self.lower_statements(body_nodes, body_frame)
            statements.append(
                Loop(iterator, lower, upper, body, location, step)
            )
        return statements

    def resolve_iterator(
        self, iterator_node: Base, frame: _Frame, location: SourceLocation
    ) -> Symbol:
        """
        Find the variable that a DO loop counts with.

        For `do i = 1, n`, it is `i`.

        It must be an INTEGER scalar that the routine may change and that no
        loop around this one counts with.
        """
        iterator = self.lookup(iterator_node, frame.bindings, location)
        if (
            isinstance(iterator, _BoundedArray)
            or iterator.rank
            or iterator.dtype != ScalarType.INTEGER
        ):
            raise CompilationError(
                "loop iterators must be INTEGER scalars", location
            )

        if (
            iterator.intent == "in"
            or frame.declarations[str(iterator_node).lower()].intent == "in"
        ):
            raise CompilationError(
                "loop iterators must be writable local INTEGER scalars",
                location,
            )

        if iterator in frame.active_iterators:
            raise CompilationError(
                "nested loops cannot reuse an active iterator", location
            )
        return iterator

    def lower_loop_step(
        self, step_node: Base, frame: _Frame, location: SourceLocation
    ) -> tuple[Expr, tuple[Statement, ...]]:
        """
        Lower the step of a DO loop, such as `2` in `do i = 1, n, 2`.

        Also returns the statements that compute the step, which come before the
        loop.
        """
        step, prelude = self.evaluated(step_node, frame.bindings, location)
        if (
            isinstance(step, _FixedVector)
            or self.dtype(step) != ScalarType.INTEGER
        ):
            raise CompilationError(
                "loop strides must be INTEGER expressions", location
            )

        # Reject `0`, and also `-0`, which is a `Unary` around the literal.
        constant = step
        while isinstance(constant, Unary):
            constant = constant.operand
        if isinstance(constant, Literal) and int(constant.value) == 0:
            raise CompilationError("loop stride must not be zero", location)
        return step, prelude

    def list_iterator_values(
        self,
        lower: Expr,
        upper: Expr,
        step: Expr | int,
        frame: _Frame,
        location: SourceLocation,
    ) -> _IteratorValues:
        """
        List the values that the iterator of an unrolled loop takes.

        For `do k = 1, 3`: 1, 2 and 3, and 4 after the loop.

        For `do ii = i - 1, i + 1` inside a loop over `i`:
        `i - 1`, `i - 1 + 1` and `i - 1 + 2`, and `i - 1 + 3` after the loop.

        The iterations count towards the limit on all unrolled iterations of
        the entry. `frame` is the one outside the loop.
        """
        start = constant_integer(lower, location)
        stop = constant_integer(upper, location)
        stride = (
            step if isinstance(step, int) else constant_integer(step, location)
        )

        # The bounds of a loop such as `do ii = i - 1, i + 1` are not constants,
        # but the number of its iterations is, because `i` is in both bounds.
        # Then `start` and `stop` are the distances from `i`: -1 and 1.
        is_relative = False
        if (start is None or stop is None) and stride:
            lower_terms, lower_offset = self.integer_affine(lower, location)
            upper_terms, upper_offset = self.integer_affine(upper, location)
            if (
                lower_terms
                and lower_terms == upper_terms
                and all(
                    isinstance(term, Reference)
                    and term.symbol in frame.active_iterators
                    for term in lower_terms
                )
            ):
                is_relative = True
                start, stop = lower_offset, upper_offset

        if start is None or stop is None or stride is None or stride == 0:
            raise CompilationError(
                "private array indexing loops require bounded constant ranges",
                location,
            )

        trip_count = max(0, (stop - start) // stride + 1)
        if self.unrolled_iterations + trip_count > SCALARIZED_ELEMENTS:
            raise CompilationError(
                f"private array indexing loop exceeds the {SCALARIZED_ELEMENTS}-iteration unrolling budget",
                location,
            )

        self.unrolled_iterations += trip_count

        # Raises an error when the value after the loop does not fit an INTEGER.
        # For `do ii = i - 1, i + 1`, it checks only the distance from `i`.
        integer_literal(str(start + trip_count * stride), location)

        values: list[int | Expr] = []
        for ordinal in range(trip_count + 1):
            distance = ordinal * stride
            if not is_relative:
                values.append(start + distance)
            elif ordinal == 0:
                values.append(lower)
            else:
                values.append(
                    Binary(
                        "+", lower, Literal(str(distance), ScalarType.INTEGER)
                    )
                )
        return _IteratorValues(iterations=values[:-1], after_loop=values[-1])

    def lower_unrolled_loop(
        self,
        iterator: Symbol,
        values: _IteratorValues,
        body_nodes: Sequence[Base],
        body_frame: _Frame,
        location: SourceLocation,
    ) -> list[Statement]:
        """
        Write out a loop that indexes a private or constant array.

        The body is written once per iteration.

        For a private array `w`, whose element `w(1)` is the scalar `w_0`:

        do k = 1, 2
            w(k) = a(k)
        end do

        becomes:

        k = 1
        w_0 = a(1)
        k = 2
        w_1 = a(2)
        k = 3
        """
        statements: list[Statement] = []
        previous_values = dict(self.unrolled_values)
        try:
            for value in values.iterations:
                statements.append(
                    self.assign_iterator(iterator, value, location)
                )

                # While the body is lowered, the iterator stands for `value`.
                self.unrolled_values[iterator] = value
                body = self.lower_statements(body_nodes, body_frame)
                statements.extend(body.statements)
        finally:
            self.unrolled_values = previous_values

        statements.append(
            self.assign_iterator(iterator, values.after_loop, location)
        )
        return statements

    @staticmethod
    def assign_iterator(
        iterator: Symbol, value: int | Expr, location: SourceLocation
    ) -> Assignment:
        """Assign a value to the iterator of a loop, such as `k = 2`."""
        if isinstance(value, int):
            value = Literal(str(value), ScalarType.INTEGER)
        return Assignment(Reference(iterator), value, location)

    def lower_call_statement(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement]:
        """Lower a CALL, such as `call bump(x)`, to the helper's statements."""
        name_node, argument_list = node.items
        if type(name_node).__name__ != "Name":
            raise CompilationError(
                "only direct calls to module subroutines are supported",
                location,
            )

        callee = self.find_callee(str(name_node), frame.routine, location)
        if callee.result is not None:
            raise CompilationError("function used as a subroutine", location)

        block, _ = self.inline_call(callee, argument_list, frame, location)
        return list(block.statements)

    def find_callee_key(
        self, name: str, routine: _Routine
    ) -> tuple[str, str] | None:
        """
        Find the routine key of the routine that `routine` calls by `name`.

        For `call scale(x)` in the routine `outer` of the module `flow`, it is
        `(flow, outer::scale)` if `scale` is written inside `outer`, and
        `(flow, scale)` if it is written directly in the module.

        It is `None` if `routine` can call no routine of the module by that
        name.
        """
        scope: tuple[str, str] | None = routine.key
        while scope is not None:
            key = (routine.module.lower(), scope[1] + "::" + name.lower())
            if key in self.routine_nodes:
                return key
            scope = self.parents[scope]
        key = (routine.module.lower(), name.lower())
        return key if key in self.routine_nodes else None

    def find_callee(
        self, name: str, routine: _Routine, location: SourceLocation
    ) -> _Routine:
        """
        Find the routine that `routine` calls by `name` at `location`.

        Raises an error if it can call no routine of the module by that name.
        """
        inlined_through_chain = (
            *location.call_stack,
            str(_Call(routine, self.path, location.line, name)),
        )
        key = self.find_callee_key(name, routine)
        if key is None:
            raise CompilationError(
                f"call to unknown or external kernel {name}", location
            )
        return self.get_routine(key, inlined_through_chain)

    def inline_call(
        self,
        callee: _Routine,
        argument_list: Base | None,
        frame: _Frame,
        location: SourceLocation,
    ) -> tuple[Block, _Storage | None]:
        """
        Replace one call with the statements of the helper `callee`.

        The block holds the statements that prepare the arguments, then the
        helper's statements, then the Copy-back assignments.
        For `call bump(a(i))`, where `bump` has the INTENT(INOUT) dummy
        argument `x`:

            x = a(i)
            x = x + 1
            a(i) = x

        Also returns the storage of the result, which is `None` for a
        subroutine.
        """
        inlined_through_chain = (
            *frame.inlined_through_chain,
            _Call(frame.routine, self.path, location.line, callee.name),
        )

        # Inlining a routine into itself would never end.
        if any(call.caller.key == callee.key for call in inlined_through_chain):
            raise CompilationError(
                f"recursive kernel call to {callee.name} is unsupported",
                location,
            )

        if len(inlined_through_chain) > _HELPER_DEPTH:
            raise CompilationError(
                f"calls to helpers are nested more than {_HELPER_DEPTH} deep",
                location,
            )

        self.inline_calls += 1
        if self.inline_calls > _HELPER_CALLS:
            raise CompilationError(
                f"more than {_HELPER_CALLS} calls to helpers are inlined",
                location,
            )

        helper_declarations = {
            declaration.name: declaration for declaration in callee.declarations
        }

        actual_nodes = self.order_actual_arguments(
            callee, argument_list, location
        )

        binding = self.bind_arguments(
            callee,
            helper_declarations,
            actual_nodes,
            frame,
            inlined_through_chain,
            location,
        )

        # Only the arguments of a PURE helper are checked.
        if callee.pure:
            self.check_writable_storage_disjoint(binding, location)

        if callee.result is not None:
            self.create_function_result(
                callee, helper_declarations, binding, location
            )

        self.save_copy_back_subscripts(callee, binding, location)

        # The helper's statements may not change the elements in
        # `binding.read_only`.
        # Those that were not read-only before are writable again afterwards.
        read_only = binding.read_only - self.read_only
        self.read_only |= read_only
        try:
            body = self.lower_routine_body(
                callee,
                dummy_argument_bindings=binding.actuals,
                inlined_through_chain=inlined_through_chain,
                active_iterators=frame.active_iterators,
            )
        finally:
            self.read_only -= read_only

        self.check_outputs_defined(
            callee, helper_declarations, binding, body, frame, location
        )

        copy_back_assignments = tuple(
            Assignment(element, Reference(copy), location)
            for element, copy in binding.copy_backs
        )
        result = (
            binding.actuals.get(callee.result)
            if callee.result is not None
            else None
        )
        return (
            Block(
                tuple(binding.prelude) + body.statements + copy_back_assignments
            ),
            result,
        )

    @staticmethod
    def check_writable_storage_disjoint(
        binding: _CallBinding, location: SourceLocation
    ) -> None:
        """
        Check that no two arguments share storage that the helper may change.

        For `call swap(x, x)`, where `swap` changes both of its dummy
        arguments, both would stand for the same variable `x`.
        Fortran does not allow that.
        """
        for index, symbols in enumerate(binding.storage):
            if symbols & binding.writable and any(
                symbols & other for other in binding.storage[index + 1 :]
            ):
                raise CompilationError(
                    "pure helper arguments have overlapping writable storage",
                    location,
                )

    def create_function_result(
        self,
        callee: _Routine,
        helper_declarations: Mapping[str, _Declaration],
        binding: _CallBinding,
        location: SourceLocation,
    ) -> None:
        """
        Create the result variable of the function helper `callee`.

        It is a new scalar, or a new private array for a result of constant
        bounds, and goes into `binding.actuals` under the result's name.
        For `y = twice(x)`, the helper's statements assign the new variable
        `twice`, and `y = twice` comes after them.

        A function helper must be PURE, and each of its dummy arguments
        INTENT(IN).
        """
        if not callee.pure:
            raise CompilationError(
                "numerical helper functions must be PURE", location
            )
        if any(
            helper_declarations[name].intent != "in"
            for name in callee.arguments
        ):
            raise CompilationError(
                "pure numerical function arguments must have INTENT(IN)",
                location,
            )

        declaration = helper_declarations[callee.result]
        if declaration.rank and not declaration.bounds:
            raise CompilationError(
                "numerical helper function results must be scalars or fixed arrays",
                location,
            )

        binding.actuals[callee.result] = (
            self.private_array(replace(declaration, intent=None))
            if declaration.rank
            else self.new_symbol(replace(declaration, intent=None))
        )

    def save_copy_back_subscripts(
        self,
        callee: _Routine,
        binding: _CallBinding,
        location: SourceLocation,
    ) -> None:
        """
        Save the subscripts that the call could change.

        These are the subscripts of the elements passed by Copy-back.
        Fortran passes the element itself, chosen once when the call starts.
        So its copy must go back to that element, even if the helper changes
        a variable in its subscripts.
        A copy that goes back earlier can change such a variable too.
        Such subscripts are saved before the helper's statements, and the copy
        goes back to the element at the saved subscripts.
        For `call swap(k(1), k(k(1)))`, where `swap` exchanges its INTENT(INOUT)
        dummy arguments `p` and `q`:

            p = k(1)
            q = k(k(1))
            idx = k(1)
            t = p
            p = q
            q = t
            k(1) = p
            k(idx) = q

        Without `idx`, `q` would go to `k(k(1))` after `k(1)` has changed.

        Also rejects a call that passes the array of a Copy-back element in
        another argument too, such as `call f(a(i), a)`.
        """
        changing = binding.writable | {
            element.symbol for element, _copy in binding.copy_backs
        }

        for position, (element, copy) in enumerate(binding.copy_backs):
            if any(element.symbol in symbols for symbols in binding.storage):
                raise CompilationError(
                    f"an element passed to {callee.name} may not be the same one after the call",
                    location,
                )

            if (
                not {
                    value.symbol
                    for index in element.indices
                    for value in walk_expr(index)
                    if isinstance(value, (Reference, ArrayAccess))
                }
                & changing
            ):
                continue

            indices: list[Expr] = []
            for index in element.indices:
                if not isinstance(index, Literal):
                    snapshot = self.temporary(
                        ScalarType.INTEGER, location, "fort_idx"
                    )
                    binding.prelude.append(
                        Assignment(Reference(snapshot), index, location)
                    )
                    index = Reference(snapshot)
                indices.append(index)
            binding.copy_backs[position] = (
                replace(element, indices=tuple(indices)),
                copy,
            )

    def check_outputs_defined(
        self,
        callee: _Routine,
        helper_declarations: Mapping[str, _Declaration],
        binding: _CallBinding,
        body: Block,
        frame: _Frame,
        location: SourceLocation,
    ) -> None:
        """
        Check that the helper's statements `body` define all of its outputs.

        The outputs are the scalars and private arrays bound to INTENT(OUT)
        dummy arguments, and the result of a function helper.
        Each must be assigned on every path through `body`, before it is read.
        Fortran makes an INTENT(OUT) dummy argument undefined when the call
        starts, so its storage must not keep a value from before the call,
        such as from an earlier iteration of a loop around it.
        This rejects:

            pure subroutine half(x, y)
                real(8), intent(in) :: x
                real(8), intent(out) :: y
                if (x > 0) y = x / 2
            end subroutine half
        """
        output_symbols: set[Symbol] = set()
        for dummy_name, actual in binding.actuals.items():
            if (
                helper_declarations[dummy_name].intent == "out"
                or dummy_name == callee.result
            ):
                output_symbols.update(
                    actual.elements
                    if isinstance(actual, _PrivateArray)
                    else (actual,)
                    if isinstance(actual, Symbol) and not actual.rank
                    else ()
                )
        if not output_symbols:
            return

        from compiler.analysis.semantics import validate_block

        defined = validate_block(
            body, set(self.symbols) - output_symbols, frame.active_iterators
        )
        if not output_symbols <= defined:
            raise CompilationError(
                "private INTENT(OUT) helper results require complete ordered definitions",
                location,
            )

    def order_actual_arguments(
        self,
        callee: _Routine,
        argument_list: Base | None,
        location: SourceLocation,
    ) -> Sequence[Base]:
        """
        Order the actual arguments of a call by the helper's header.

        Each takes the place of its dummy argument.
        For the helper `subroutine scale(v, x)`, both `call scale(w, x=a(i))`
        and `call scale(x=a(i), v=w)` give `w` and `a(i)`.

        Keyword arguments must come after the positional ones, and every dummy
        argument must get exactly one actual argument.
        """
        actual_nodes = getattr(argument_list, "items", ())
        if any(
            type(node).__name__ == "Actual_Arg_Spec" for node in actual_nodes
        ):
            # Keyword arguments, after the positional ones, name the dummies they are for.
            seen_keyword = False
            positional: list[Base] = []
            for node in actual_nodes:
                if type(node).__name__ == "Actual_Arg_Spec":
                    seen_keyword = True
                elif seen_keyword:
                    raise CompilationError(
                        f"positional argument cannot follow keyword argument in call to {callee.name}",
                        location,
                    )
                else:
                    positional.append(node)
            ordered = dict(zip(callee.arguments, positional, strict=False))
            for node in actual_nodes:
                if type(node).__name__ == "Actual_Arg_Spec":
                    keyword = str(node.items[0]).lower()
                    if keyword not in callee.arguments or keyword in ordered:
                        raise CompilationError(
                            f"call to {callee.name} names argument {keyword} wrongly",
                            location,
                        )
                    ordered[keyword] = node.items[1]
            if set(ordered) != set(callee.arguments):
                raise CompilationError(
                    f"call to {callee.name} has the wrong number of arguments",
                    location,
                )
            actual_nodes = tuple(ordered[name] for name in callee.arguments)

        if len(actual_nodes) != len(callee.arguments):
            raise CompilationError(
                f"call to {callee.name} has the wrong number of arguments",
                location,
            )
        return actual_nodes

    def bind_arguments(
        self,
        callee: _Routine,
        helper_declarations: Mapping[str, _Declaration],
        actual_nodes: Sequence[Base],
        frame: _Frame,
        inlined_through_chain: tuple[_Call, ...],
        location: SourceLocation,
    ) -> _CallBinding:
        """
        Bind each dummy argument of the helper `callee` to its actual argument.

        `actual_nodes` are the actual arguments in the order of the dummy
        arguments, see `order_actual_arguments`.
        """
        if frame.routine.pure and not callee.pure:
            raise CompilationError(
                f"PURE procedure cannot call non-pure helper {callee.name}",
                location,
            )

        binding = _CallBinding()
        for dummy_name, actual_node in zip(
            callee.arguments, actual_nodes, strict=True
        ):
            self.bind_argument(
                callee,
                helper_declarations[dummy_name],
                actual_node,
                frame,
                binding,
                inlined_through_chain,
                location,
            )
        return binding

    def bind_argument(
        self,
        callee: _Routine,
        dummy: _Declaration,
        actual_node: Base,
        frame: _Frame,
        binding: _CallBinding,
        inlined_through_chain: tuple[_Call, ...],
        location: SourceLocation,
    ) -> None:
        """
        Bind one dummy argument of the helper `callee` to its actual argument.

        `dummy` is the declaration of the dummy argument, and `actual_node` is
        the actual argument as written.
        The kind of the actual argument decides which method binds it:
        - `bind_copy_back`: an array element or section, such as `a(i)` or
          `a(1:2)`, for a dummy argument that a PURE helper may change
        - `bind_private_array_copy`: an array expression, such as
          `(/ x, y /)`, for an INTENT(IN) dummy array of constant bounds
        - `bind_value`: any other expression, such as `a(i) + 1`, for a scalar
          dummy argument
        - `bind_whole_variable`: a variable passed whole, such as `w`
        """
        if (
            not dummy.rank
            and dummy.intent in {"out", "inout"}
            and not callee.pure
        ):
            origin = dummy.location
            origin = SourceLocation(
                origin.path,
                origin.line,
                tuple(str(call) for call in inlined_through_chain),
            )
            raise CompilationError(
                "writable scalar helper arguments require a PURE numerical closure",
                origin,
            )

        name = (
            str(actual_node).lower()
            if type(actual_node).__name__ == "Name"
            else None
        )
        if name is None and not callee.pure:
            raise CompilationError(
                "call arguments must be positional whole variables for non-pure helpers",
                location,
            )

        actual = frame.bindings.get(name) if name is not None else None
        copy_back = (
            dummy.intent in {"out", "inout"}
            and callee.pure
            and type(actual_node).__name__ == "Part_Ref"
        )
        if copy_back and (dummy.bounds or not dummy.rank):
            self.bind_copy_back(
                callee, dummy, actual_node, frame, binding, location
            )
        elif actual is None and dummy.bounds and dummy.intent == "in":
            self.bind_private_array_copy(
                callee, dummy, actual_node, frame, binding, location
            )
        elif not dummy.rank and (actual is None or actual.rank):
            self.bind_value(
                callee, dummy, actual_node, frame, binding, location
            )
        else:
            self.bind_whole_variable(
                callee, dummy, name, actual, frame, binding, location
            )

    def bind_whole_variable(
        self,
        callee: _Routine,
        dummy: _Declaration,
        name: str | None,
        actual: _Storage | None,
        frame: _Frame,
        binding: _CallBinding,
        location: SourceLocation,
    ) -> None:
        """
        Bind a variable passed whole, such as `w`, to a dummy argument.

        The dummy argument stands for the caller's own storage: inside the
        helper, `v(1)` means `w(1)` and no copy is made.

        `name` is the name of the variable and `actual` its storage.
        Both are `None` when the actual argument is not a variable, which is an
        error for a dummy array.
        """
        if dummy.rank:
            actual = self.fit_array_to_dummy(callee, dummy, actual, location)

        if actual.rank != dummy.rank or actual.dtype != dummy.dtype:
            raise CompilationError(
                f"type or rank mismatch for argument {dummy.name} of {callee.name}",
                location,
            )

        symbols = self.list_storage_symbols(actual)
        read_only = self.is_read_only_variable(name, actual, symbols, frame)
        # A dummy argument declared without INTENT may be changed too, but is
        # not checked here.
        # Instead, if the caller may not change a private array passed to it,
        # its elements are read-only during the call, see `_CallBinding`.
        if dummy.intent in {"out", "inout"} and not dummy.inferred_intent:
            if read_only:
                raise CompilationError(
                    f"writable argument {dummy.name} of {callee.name} aliases a read-only variable",
                    location,
                )
            if not dummy.rank and (
                not callee.pure or any(symbol.parameter for symbol in symbols)
            ):
                raise CompilationError(
                    "writable scalar helper arguments require pure calls and private storage",
                    location,
                )
            binding.writable.update(symbols)
        elif (
            dummy.inferred_intent
            and read_only
            and isinstance(actual, _PrivateArray)
        ):
            binding.read_only.update(actual.elements)

        binding.storage.append(symbols)
        binding.actuals[dummy.name] = actual

    def fit_array_to_dummy(
        self,
        callee: _Routine,
        dummy: _Declaration,
        actual: _Storage | None,
        location: SourceLocation,
    ) -> _Storage:
        """
        Give a whole array the bounds of the dummy array it is passed to.

        For a dummy array of constant bounds, such as `v(2)`, the actual
        argument must be a private or constant array of the same extents.
        It keeps its elements and takes the dummy's bounds: for `w(0:1)`, the
        helper's `v(1)` is `w(0)`.

        For an assumed-shape dummy array, such as `v(:)`, a private or constant
        array takes the lower bound 1 on each axis, as Fortran gives it.
        An assumed-shape array of the caller keeps its storage.

        `actual` is `None` when the actual argument is not a variable, which
        is an error.
        """
        if actual is None or not actual.rank:
            if actual is not None:
                raise CompilationError(
                    f"type or rank mismatch for argument {dummy.name} of {callee.name}",
                    location,
                )
            raise CompilationError(
                "array call arguments must be positional whole variables",
                location,
            )

        if not dummy.bounds:
            if isinstance(actual, _BoundedArray):
                return replace(
                    actual,
                    bounds=tuple(
                        (1, max(0, hi - lo + 1)) for lo, hi in actual.bounds
                    ),
                )
            return actual

        if not isinstance(actual, _BoundedArray):
            raise CompilationError(
                "explicit-shape numerical helpers require private fixed arrays",
                location,
            )

        dummy_extents = tuple(
            max(0, upper - lower + 1) for lower, upper in dummy.bounds
        )
        actual_extents = tuple(
            max(0, upper - lower + 1) for lower, upper in actual.bounds
        )
        if dummy_extents != actual_extents:
            raise CompilationError(
                "private array helper shape mismatch", location
            )
        return replace(actual, bounds=dummy.bounds)

    @staticmethod
    def list_storage_symbols(storage: _Storage) -> set[Symbol]:
        """
        List the scalar variables that hold the storage of a variable.

        These are the elements of a private array, the variables that the
        values of a constant array read, or the variable itself.
        """
        if isinstance(storage, _PrivateArray):
            return set(storage.elements)
        if isinstance(storage, _ConstantArray):
            return {
                value.symbol
                for expression in storage.elements
                for value in walk_expr(expression)
                if isinstance(value, Reference)
            }
        return {storage}

    @staticmethod
    def is_read_only_variable(
        name: str | None,
        storage: _Storage,
        symbols: set[Symbol],
        frame: _Frame,
    ) -> bool:
        """
        Tell whether the caller may not change the variable `name`.

        That is a constant array, a variable declared INTENT(IN) or PARAMETER,
        or a variable whose storage `symbols` holds an INTENT(IN) variable or
        the counter of a loop around the call.
        """
        declaration = frame.declarations.get(name) if name is not None else None
        return (
            isinstance(storage, _ConstantArray)
            or (
                declaration is not None
                and (declaration.intent == "in" or declaration.constant)
            )
            or any(
                symbol.intent == "in" or symbol in frame.active_iterators
                for symbol in symbols
            )
        )

    def bind_value(
        self,
        callee: _Routine,
        dummy: _Declaration,
        actual_node: Base,
        frame: _Frame,
        binding: _CallBinding,
        location: SourceLocation,
    ) -> None:
        """
        Bind the value of an expression to a scalar INTENT(IN) dummy argument.

        The value goes into a new scalar before the helper's statements.
        For `twice(a(i) + 1)`, where `twice` has the dummy argument `y`:

            y = a(i) + 1
        """
        if dummy.intent != "in":
            raise CompilationError(
                "writable scalar helper arguments require private whole variables",
                location,
            )

        value, prelude = self.evaluated(actual_node, frame.bindings, location)
        if isinstance(value, _FixedVector):
            raise CompilationError(
                "scalar helper argument requires a scalar expression",
                location,
            )

        binding.prelude.extend(prelude)
        actual = self.new_symbol(replace(dummy, intent=None, rank=0))
        binding.prelude.append(Assignment(Reference(actual), value, location))
        if self.dtype(value) is not dummy.dtype:
            raise CompilationError(
                f"type or rank mismatch for argument {dummy.name} of {callee.name}",
                location,
            )

        binding.storage.append({actual})
        binding.actuals[dummy.name] = actual

    def bind_private_array_copy(
        self,
        callee: _Routine,
        dummy: _Declaration,
        actual_node: Base,
        frame: _Frame,
        binding: _CallBinding,
        location: SourceLocation,
    ) -> None:
        """
        Bind an array expression to an INTENT(IN) private array.

        The dummy argument is an array of constant bounds.
        The values go into a new private array of the dummy's shape before the
        helper's statements.
        For `call show((/ x, 2 * x /))`, where `show` has the dummy argument
        `v(2)`:

            v_0 = x
            v_1 = 2 * x
        """
        copy, value, prelude = self.evaluate_private_array_copy(
            callee, dummy, actual_node, frame, location
        )
        binding.prelude.extend(prelude)
        binding.prelude.extend(
            Assignment(Reference(element), item, location)
            for element, item in zip(copy.elements, value.elements, strict=True)
        )

        binding.storage.append(set(copy.elements))
        binding.actuals[dummy.name] = copy

    def bind_copy_back(
        self,
        callee: _Routine,
        dummy: _Declaration,
        actual_node: Base,
        frame: _Frame,
        binding: _CallBinding,
        location: SourceLocation,
    ) -> None:
        """
        Bind an array element or section by Copy-back.

        The dummy argument is one that a PURE helper may change.
        The helper works on a copy: a new scalar for an element, and a new
        private array for a section.
        After the helper's statements, each element of the copy goes back to
        the element it came from.
        For `call bump(a(i))`, where `bump` has the INTENT(INOUT) dummy
        argument `x`:

            x = a(i)
            x = x + 1
            a(i) = x

        The first line is only there for INTENT(INOUT), and the second is the
        helper's statement.
        """
        array = str(actual_node.items[0]).lower()
        if dummy.rank:
            # A section, such as `a(1:2)`.
            copy, value, prelude = self.evaluate_private_array_copy(
                callee, dummy, actual_node, frame, location
            )
            binding.prelude.extend(prelude)

            elements = self.check_copy_back_targets(
                value.elements, array, dummy, callee, frame, location
            )
            binding.copy_backs.extend(zip(elements, copy.elements, strict=True))

            if dummy.intent != "out":
                binding.prelude.extend(
                    Assignment(Reference(element), item, location)
                    for element, item in zip(
                        copy.elements, value.elements, strict=True
                    )
                )

            # A dummy argument declared without INTENT is not counted as
            # writable, as in `bind_whole_variable`.
            if not dummy.inferred_intent:
                binding.writable.update(copy.elements)
            binding.storage.append(set(copy.elements))
            binding.actuals[dummy.name] = copy
            return

        # An element, such as `a(i)`.
        value, prelude = self.evaluated(actual_node, frame.bindings, location)
        (element,) = self.check_copy_back_targets(
            (value,), array, dummy, callee, frame, location
        )
        if self.dtype(element) is not dummy.dtype:
            raise CompilationError(
                f"type or rank mismatch for argument {dummy.name} of {callee.name}",
                location,
            )

        binding.prelude.extend(prelude)
        element_copy = self.new_symbol(replace(dummy, intent=None, rank=0))
        if dummy.intent == "inout":
            binding.prelude.append(
                Assignment(Reference(element_copy), element, location)
            )

        binding.copy_backs.append((element, element_copy))
        binding.storage.append({element_copy})
        binding.writable.add(element_copy)
        binding.actuals[dummy.name] = element_copy

    def check_copy_back_targets(
        self,
        values: Sequence[_Value],
        array: str,
        dummy: _Declaration,
        callee: _Routine,
        frame: _Frame,
        location: SourceLocation,
    ) -> list[ArrayAccess]:
        """
        Check that Copy-back may assign to an actual argument's elements.

        Returns the elements.
        `values` are what the actual argument, such as `a(1:2)`, evaluates to,
        and `array` is the name of its array, here `a`.
        Each value must be an element of the array, which may not be INTENT(IN)
        or a constant.
        """
        elements = [item for item in values if isinstance(item, ArrayAccess)]
        if (
            len(elements) != len(values)
            or frame.declarations[array].intent == "in"
            or frame.declarations[array].constant
            or any(item.symbol.intent == "in" for item in elements)
        ):
            raise CompilationError(
                f"writable argument {dummy.name} of {callee.name} aliases a read-only variable",
                location,
            )
        return elements

    def evaluate_private_array_copy(
        self,
        callee: _Routine,
        dummy: _Declaration,
        actual_node: Base,
        frame: _Frame,
        location: SourceLocation,
    ) -> tuple[_PrivateArray, _FixedVector, tuple[Statement, ...]]:
        """
        Evaluate an array expression for a private array dummy argument.

        Also creates the private array that receives its values.
        The dummy argument is an array of constant bounds.
        Returns the new private array, the value of the expression, and the
        statements that must come before the value.
        The value must have the dummy's scalar type and number of elements.
        """
        value, prelude = self.evaluated(actual_node, frame.bindings, location)
        copy = self.private_array(replace(dummy, intent=None))
        if (
            not isinstance(value, _FixedVector)
            or len(value.elements) != len(copy.elements)
            or value.dtype is not dummy.dtype
        ):
            raise CompilationError(
                f"type or shape mismatch for argument {dummy.name} of {callee.name}",
                location,
            )
        return copy, value, prelude

    @staticmethod
    def lookup(
        node: Base, bindings: Mapping[str, _Storage], location: SourceLocation
    ) -> _Storage:
        name = str(node).lower()
        if name not in bindings:
            raise CompilationError(
                f"unknown or undeclared variable {node}", location
            )
        return bindings[name]

    def expression(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        expression = self.lower_expression(node, bindings, location)
        for value in (
            expression.elements
            if isinstance(expression, _FixedVector)
            else (expression,)
        ):
            constant_integer(value, location)
        return expression

    def temporary(
        self, dtype: ScalarType, location: SourceLocation, prefix: str
    ) -> Symbol:
        name = prefix + "_" + str(len(self.symbols))
        return self.new_symbol(
            _Declaration(name, dtype, 0, None, location, name)
        )

    def fixed_vector(
        self,
        dtype: ScalarType,
        elements: Iterable[Expr],
        location: SourceLocation,
    ) -> _FixedVector:
        elements = tuple(elements)
        self.vector_elements += len(elements)
        if (
            len(elements) > SCALARIZED_ELEMENTS
            or self.vector_elements > _SCALARIZED_TOTAL
        ):
            raise CompilationError(
                "fixed vector expansion exceeds its bounded scalarization budget",
                location,
            )
        # Scalarization must not erase the floating environment contract of
        # new vector arithmetic, conversions or assignments. Address metadata
        # alone (for example SIZE of a real array) is not a floating value.
        if (
            dtype in {ScalarType.REAL32, ScalarType.REAL}
            or any(self.has_floating_value(value) for value in elements)
            or self.has_floating_work(self.pending)
        ):
            self.requires_numerical_environment = True
        return _FixedVector(dtype, elements)

    @staticmethod
    def has_floating_value(expression: Expr) -> bool:
        real = {ScalarType.REAL32, ScalarType.REAL}
        return any(
            (isinstance(item, (Literal, IntrinsicCall)) and item.dtype in real)
            or (
                isinstance(item, (Reference, ArrayAccess))
                and item.symbol.dtype in real
            )
            for item in walk_expr(expression)
        )

    def has_floating_work(self, statements: Iterable[Statement]) -> bool:
        for statement in statements:
            if isinstance(statement, Assignment):
                if self.has_floating_value(
                    statement.value
                ) or self.has_floating_value(statement.target):
                    return True
            elif isinstance(statement, Loop):
                bounds = statement.header_expressions()
                if any(
                    self.has_floating_value(bound) for bound in bounds
                ) or self.has_floating_work(statement.body.statements):
                    return True
            elif isinstance(statement, If) and (
                self.has_floating_value(statement.condition)
                or self.has_floating_work(statement.then_body.statements)
                or self.has_floating_work(statement.else_body.statements)
            ):
                return True
        return False

    def convert(
        self, expression: Expr, dtype: ScalarType, location: SourceLocation
    ) -> Expr:
        source = self.dtype(expression)
        if source is dtype:
            return expression
        if ScalarType.LOGICAL in {source, dtype}:
            raise CompilationError(
                "constant initialization requires compatible logical or numeric types",
                location,
            )
        if dtype is ScalarType.INTEGER:
            return IntrinsicCall("int", (expression,), dtype)
        return IntrinsicCall(
            "real",
            (
                expression,
                Literal(
                    "4" if dtype is ScalarType.REAL32 else "8",
                    ScalarType.INTEGER,
                ),
            ),
            dtype,
        )

    def elementwise(
        self,
        arguments: Sequence[_Value],
        operation: Callable[..., Expr],
        dtype: ScalarType,
        location: SourceLocation,
        *,
        scalar_arguments: frozenset[int] = frozenset(),
    ) -> _Value:
        vectors = [
            value for value in arguments if isinstance(value, _FixedVector)
        ]
        if not vectors:
            return operation(*arguments)
        extent = len(vectors[0].elements)
        if any(len(value.elements) != extent for value in vectors):
            raise CompilationError(
                "array expression vector extents differ", location
            )
        values: list[tuple[Expr, ...]] = []
        for index, value in enumerate(arguments):
            if isinstance(value, _FixedVector):
                if index in scalar_arguments:
                    raise CompilationError(
                        "array expression requires a scalar intrinsic argument",
                        location,
                    )
                values.append(value.elements)
            elif (
                index in scalar_arguments
                or isinstance(value, Literal)
                or self.constant_initialization
            ):
                values.append((value,) * extent)
            else:
                constant_integer(value, location)
                symbol = self.temporary(
                    self.dtype(value), location, "fort_broadcast"
                )
                self.pending.append(
                    Assignment(Reference(symbol), value, location)
                )
                values.append((Reference(symbol),) * extent)
        return self.fixed_vector(
            dtype,
            (operation(*items) for items in zip(*values, strict=True)),
            location,
        )

    def constant_subscript(
        self, index: Expr, location: SourceLocation
    ) -> int | None:
        """The value of a subscript that is a constant, also once equal variables cancel.

        They do in ``w(ii - i)`` inside ``do ii = i-3, i+3``, where each
        iteration's ``ii`` is written as ``i`` and a constant.
        """
        value = constant_integer(index, location)
        if value is None and any(
            not isinstance(known, int)
            for known in self.unrolled_values.values()
        ):
            try:
                terms, offset = self.integer_affine(index, location)
            except CompilationError:
                return None
            return None if terms else offset
        return value

    def integer_affine(
        self, expression: Expr, location: SourceLocation, depth: int = 0
    ) -> tuple[dict[Expr, int], int]:
        """Cancel equal runtime origins without evaluating any runtime bound."""
        if depth > _BOUND_DEPTH:
            raise CompilationError(
                "fixed vector bound expression exceeds its depth budget",
                location,
            )
        value = constant_integer(expression, location)
        if value is not None:
            return {}, value
        if isinstance(expression, Unary) and expression.operator in {"+", "-"}:
            terms, offset = self.integer_affine(
                expression.operand, location, depth + 1
            )
            factor = -1 if expression.operator == "-" else 1
            return {
                key: factor * value for key, value in terms.items()
            }, factor * offset
        if isinstance(expression, Binary) and expression.operator in {"+", "-"}:
            left, a = self.integer_affine(expression.left, location, depth + 1)
            right, b = self.integer_affine(
                expression.right, location, depth + 1
            )
            factor = -1 if expression.operator == "-" else 1
            for key, value in right.items():
                left[key] = left.get(key, 0) + factor * value
                if not left[key]:
                    del left[key]
            if len(left) > _BOUND_TERMS:
                raise CompilationError(
                    "fixed vector bound expression exceeds its term budget",
                    location,
                )
            return left, a + factor * b
        return {expression: 1}, 0

    def lower_array_section(
        self,
        array: _Storage,
        subscripts: Sequence[Base | None],
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _FixedVector:
        """
        Lower an array section, such as `a(i, 1:3)`, to a **Fixed vector** of
        its elements.

        For `a(i, 1:3)`: the elements `a(i, 1)`, `a(i, 2)` and `a(i, 3)`.

        A subscript that is None stands for `:`, the whole axis.
        A whole array of rank 1, such as `w` in `w + 1.0`, comes here as
        `w(:)`.
        Exactly one axis varies.
        """
        if len(subscripts) != array.rank:
            raise CompilationError("array section rank mismatch", location)

        # The subscript of each fixed axis, and None for the varying axis.
        axes: list[Expr | None] = []

        # The subscripts of the varying axis, one per element of the section.
        varying_subscripts: tuple[Expr, ...] | None = None

        for axis, subscript in enumerate(subscripts):
            if (
                subscript is not None
                and type(subscript).__name__ != "Subscript_Triplet"
            ):
                axes.append(
                    self.lower_fixed_subscript(
                        array, subscript, bindings, location
                    )
                )
                continue

            if varying_subscripts is not None:
                raise CompilationError(
                    "fixed vector sections require exactly one varying axis",
                    location,
                )
            varying_subscripts = self.lower_varying_subscripts(
                array, axis, subscript, bindings, location
            )
            axes.append(None)

        if varying_subscripts is None:
            raise CompilationError(
                "fixed vector section requires one varying axis", location
            )

        elements = self.make_section_elements(
            array, axes, varying_subscripts, location
        )
        return self.fixed_vector(array.dtype, elements, location)

    def lower_fixed_subscript(
        self,
        array: _Storage,
        subscript: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower the subscript of an axis that does not vary in a section, such as
        `i` in `a(i, 1:3)`.

        The subscript must be one scalar INTEGER.
        In the target of an assignment, it is copied as
        `copy_target_subscript` describes.
        """
        index = self.lower_expression(subscript, bindings, location)
        if not self.is_scalar_integer(index):
            raise CompilationError(
                "array subscripts require scalar INTEGER expressions",
                location,
            )
        return self.copy_target_subscript(array, index, location)

    def lower_varying_subscripts(
        self,
        array: _Storage,
        axis: int,
        triplet: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> tuple[Expr, ...]:
        """
        Lower the axis that varies in a section to its subscripts, one per
        element.

        For `1:5:2` in `a(i, 1:5:2)`: `1`, `1 + 2` and `1 + 4`.
        For `j:j + 2`: `j`, `j + 1` and `j + 2`.

        `triplet` is None for `:`, the whole axis.
        An omitted start or stop is the lower or upper bound of the axis,
        even when the stride is negative, as in Fortran.
        So `w(::-1)` of a **Private array** `w(3)` is empty, and `w(3:1:-1)`
        is `w` reversed.

        The number of elements must be known when the compiler runs.
        So the stride must be a constant other than 0, and the stop must
        differ from the start by a constant.
        `a(:)` of an array of assumed shape is rejected, because its size is
        known only when the program runs.

        In the target of an assignment, the start of a section of more than
        one element is copied as `copy_target_subscript` describes.
        """
        bounded = isinstance(array, _BoundedArray)
        start_node, stop_node, stride_node = (
            (None, None, None) if triplet is None else triplet.items
        )
        stride = (
            1
            if stride_node is None
            else _constant_value(
                self.lower_expression(stride_node, bindings, location),
                location,
            )
        )
        if stride is None or stride == 0:
            raise CompilationError(
                "fixed vector sections require a constant nonzero stride",
                location,
            )

        lower = Literal(
            str(array.bounds[axis][0]) if bounded else "1",
            ScalarType.INTEGER,
        )
        upper = (
            Literal(str(array.bounds[axis][1]), ScalarType.INTEGER)
            if bounded
            else Size(array, axis + 1)
        )

        start = (
            lower
            if start_node is None
            else self.lower_expression(start_node, bindings, location)
        )
        stop = (
            upper
            if stop_node is None
            else self.lower_expression(stop_node, bindings, location)
        )
        if not all(self.is_scalar_integer(value) for value in (start, stop)):
            raise CompilationError(
                "fixed vector bounds require scalar INTEGER expressions",
                location,
            )

        # The start and the stop as their variable terms and a constant.
        # `j + 2` is the term `j`, with factor 1, and the constant 2.
        start_terms, start_offset = self.integer_affine(start, location)
        stop_terms, stop_offset = self.integer_affine(stop, location)
        if start_terms != stop_terms:
            raise CompilationError(
                "array section requires bounded constant cardinality",
                location,
            )

        distance = stop_offset - start_offset
        extent = max(0, distance // stride + 1) if distance * stride >= 0 else 0
        if extent > SCALARIZED_ELEMENTS:
            raise CompilationError(
                f"fixed vector section exceeds the {SCALARIZED_ELEMENTS}-element scalarization budget",
                location,
            )

        if extent > 1:
            start = self.copy_target_subscript(array, start, location)

        return tuple(
            start
            if index == 0
            else Binary(
                "+", start, Literal(str(index * stride), ScalarType.INTEGER)
            )
            for index in range(extent)
        )

    def is_scalar_integer(self, value: _Value) -> TypeGuard[Expr]:
        """
        Check that a lowered value is one INTEGER, not a **Fixed vector** and
        not a number of another type.
        """
        return (
            not isinstance(value, _FixedVector)
            and self.dtype(value) is ScalarType.INTEGER
        )

    def copy_target_subscript(
        self, array: _Storage, subscript: Expr, location: SourceLocation
    ) -> Expr:
        """
        Copy a subscript in the target of an assignment into a temporary, so
        that the assignment cannot change it.

        In `a(a(1, 1), 1:2) = 0` with `a(1, 1)` equal to 1, the first element
        written is `a(1, 1)`, and the second must still go to row 1, not 0.

        Only a subscript of an array of assumed shape is copied, and only when
        it is not a literal.
        A subscript of a **Private array** or a **Constant array** is a
        constant, so an assignment cannot change it.
        """
        if (
            isinstance(array, _BoundedArray)
            or self.target_node is None
            or isinstance(subscript, Literal)
        ):
            return subscript

        copy = self.temporary(ScalarType.INTEGER, location, "fort_idx")
        self.pending.append(Assignment(Reference(copy), subscript, location))
        return Reference(copy)

    def make_section_elements(
        self,
        array: _Storage,
        axes: Sequence[Expr | None],
        varying_subscripts: Sequence[Expr],
        location: SourceLocation,
    ) -> list[Expr]:
        """
        Make the elements of a section from the subscripts of its axes.

        `axes` holds the subscript of each fixed axis, and None for the varying
        axis, whose subscripts are `varying_subscripts`.
        For `a(i, 1:3)`: `axes` is `i` and None, `varying_subscripts` is `1`,
        `1 + 1` and `1 + 2`, and the elements are `a(i, 1)`, `a(i, 1 + 1)`
        and `a(i, 1 + 2)`.

        An element of an array of assumed shape is an IR array access.
        An element of a **Private array** or a **Constant array** is its
        scalar variable or its value, so every subscript must be a constant.
        """
        elements: list[Expr] = []
        for varying_subscript in varying_subscripts:
            indices = tuple(
                varying_subscript if subscript is None else subscript
                for subscript in axes
            )
            if isinstance(array, _BoundedArray):
                constants = tuple(
                    self.constant_subscript(index, location)
                    for index in indices
                )
                if not _constant(constants):
                    raise CompilationError(
                        "private sections require constant subscripts and bounds",
                        location,
                    )
                elements.append(array.value(constants, location))
            else:
                elements.append(ArrayAccess(array, indices))
        return elements

    def array_constructor(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _FixedVector:
        constructor = node.items[1]
        dtype: ScalarType | None = None
        if type(constructor).__name__ == "Ac_Spec":
            type_node, constructor = constructor.items
            if type(type_node).__name__ != "Intrinsic_Type_Spec":
                raise CompilationError(
                    "array constructors require a supported numeric type",
                    location,
                )
            name, selector = type_node.items
            if str(name).upper() == "REAL":
                dtype = (
                    ScalarType.REAL32
                    if selector is None
                    else self.active_kinds.real_type(
                        selector.items[1], location
                    )
                )
            elif str(name).upper() == "DOUBLE PRECISION" and selector is None:
                dtype = ScalarType.REAL
            elif str(name).upper() == "INTEGER" and selector is None:
                dtype = ScalarType.INTEGER
            else:
                raise CompilationError(
                    "array constructors require a supported numeric type",
                    location,
                )
        elements: list[Expr] = []
        for item in getattr(constructor, "items", ()):
            value = self.lower_expression(item, bindings, location)
            if dtype is None:
                dtype = self.dtype(value)
            if (
                type(node.items[1]).__name__ != "Ac_Spec"
                and self.dtype(value) is not dtype
            ):
                raise CompilationError(
                    "untyped array constructor elements require matching kinds",
                    location,
                )
            elements.extend(
                self.convert(element, dtype, location)
                for element in (
                    value.elements
                    if isinstance(value, _FixedVector)
                    else (value,)
                )
            )
            if len(elements) > SCALARIZED_ELEMENTS:
                raise CompilationError(
                    f"array constructor exceeds the {SCALARIZED_ELEMENTS}-element scalarization budget",
                    location,
                )
        if dtype is None:
            raise CompilationError(
                "empty array constructors require an explicit supported type",
                location,
            )
        return self.fixed_vector(dtype, elements, location)

    def intrinsic_arguments(
        self, name: str, argument_list: Base | None, location: SourceLocation
    ) -> tuple[Any, ...]:
        """Resolve positional/keyword arguments before lowering their values."""
        if name not in INTRINSIC_ARGUMENTS:
            raise CompilationError(f"unsupported intrinsic {name}", location)
        source: tuple[Any, ...] = getattr(argument_list, "items", ())
        parameters = INTRINSIC_ARGUMENTS[name]
        if name in {"min", "max"}:
            parameters = tuple(f"a{index + 1}" for index in range(len(source)))
        arguments: list[Any] = [None] * len(parameters)
        keyword_seen = False
        for index, argument in enumerate(source):
            if type(argument).__name__ == "Actual_Arg_Spec":
                keyword, argument = argument.items
                keyword = str(keyword).lower()
                if keyword not in parameters:
                    raise CompilationError(
                        f"unknown keyword {keyword} for intrinsic {name.upper()}",
                        location,
                    )
                index = parameters.index(keyword)
                keyword_seen = True
            elif keyword_seen:
                raise CompilationError(
                    f"positional argument after keyword for intrinsic {name.upper()}",
                    location,
                )
            if index >= len(arguments):
                raise CompilationError(
                    f"wrong number of arguments for intrinsic {name.upper()}",
                    location,
                )
            if arguments[index] is not None:
                raise CompilationError(
                    f"duplicate argument {parameters[index]} for intrinsic {name.upper()}",
                    location,
                )
            arguments[index] = argument
        required = (
            INTRINSICS[name].minimum_arguments if name in INTRINSICS else 1
        )
        if len(arguments) < required or any(
            argument is None for argument in arguments[:required]
        ):
            raise CompilationError(
                f"missing required argument for intrinsic {name.upper()}",
                location,
            )
        while arguments and arguments[-1] is None:
            arguments.pop()
        if name in {"min", "max"} and any(
            argument is None for argument in arguments
        ):
            raise CompilationError(
                f"missing required argument for intrinsic {name.upper()}",
                location,
            )
        return tuple(arguments)

    def kind_argument(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Literal:
        if type(node).__name__ == "Name" and str(node).lower() not in bindings:
            value = self.active_kinds.integer(node, location)
        else:
            value = _constant_value(
                self.lower_expression(node, bindings, location), location
            )
        if value is None:
            raise CompilationError(
                "KIND must be a constant INTEGER expression", location
            )
        return Literal(str(value), ScalarType.INTEGER)

    def array_inquiry(
        self,
        name: str,
        args: tuple[Any, ...],
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        if type(args[0]).__name__ != "Name":
            raise CompilationError(
                f"{name.upper()} requires a whole array", location
            )
        symbol = self.lookup(args[0], bindings, location)
        if not symbol.rank:
            raise CompilationError(
                f"{name.upper()} requires an array", location
            )
        if (
            len(args) == 3
            and self.kind_argument(args[2], bindings, location).value != "4"
        ):
            raise CompilationError(
                f"{name.upper()} supports only default INTEGER result kind 4",
                location,
            )
        if len(args) == 1 or args[1] is None:
            if name != "size":
                raise CompilationError(
                    f"{name.upper()} requires DIM; array-valued results are unsupported",
                    location,
                )
            if isinstance(symbol, _BoundedArray):
                count = 1
                for lower, upper in symbol.bounds:
                    count *= max(0, upper - lower + 1)
                return Literal(str(count), ScalarType.INTEGER)
            total: Expr = Size(symbol, 1)
            for dimension in range(2, symbol.rank + 1):
                total = Binary("*", total, Size(symbol, dimension))
            return total
        dim = self.lower_expression(args[1], bindings, location)
        if (
            isinstance(dim, _FixedVector)
            or self.dtype(dim) is not ScalarType.INTEGER
        ):
            raise CompilationError(
                f"{name.upper()} dimension must be INTEGER", location
            )
        dimension = constant_integer(dim, location)
        one = Literal("1", ScalarType.INTEGER)
        if dimension is not None:
            if not 1 <= dimension <= symbol.rank:
                raise CompilationError(
                    f"{name.upper()} dimension {dimension} is outside rank {symbol.rank} of {symbol.name}",
                    location,
                )
            if isinstance(symbol, _BoundedArray):
                lower, upper = symbol.bounds[dimension - 1]
                value = (
                    lower
                    if name == "lbound"
                    else upper
                    if name == "ubound"
                    else max(0, upper - lower + 1)
                )
                # Fortran bounds inquiries on an empty dimension return 1/0.
                if upper < lower and name in {"lbound", "ubound"}:
                    value = 1 if name == "lbound" else 0
                return Literal(str(value), ScalarType.INTEGER)
            return one if name == "lbound" else Size(symbol, dimension)
        if isinstance(symbol, _BoundedArray):
            raise CompilationError(
                "private array inquiries require constant DIM", location
            )
        # Assumed-shape dummy bounds start at 1. Select runtime dimensions from
        # existing extent nodes so dependence and memory analyses see metadata.
        result: Expr = one if name == "lbound" else Size(symbol, symbol.rank)
        for dimension in range(max(1, symbol.rank - 1), 0, -1):
            result = IntrinsicCall(
                "merge",
                (
                    one if name == "lbound" else Size(symbol, dimension),
                    result,
                    Binary(
                        "==", dim, Literal(str(dimension), ScalarType.INTEGER)
                    ),
                ),
                ScalarType.INTEGER,
            )
        return result

    def lower_operands(
        self,
        left_node: Base,
        right_node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> tuple[_Value, _Value]:
        """Lower both operands of a binary operator.

        An integer literal with a kind next to a REAL operand is converted to
        that operand's kind before anything else is done with it, so it is the
        REAL literal of its value.
        """

        def kinded(node: Base) -> bool:
            return (
                type(node).__name__ == "Int_Literal_Constant"
                and node.items[1] is not None
            )

        if kinded(left_node) != kinded(right_node):
            other = self.lower_expression(
                right_node if kinded(left_node) else left_node,
                bindings,
                location,
            )
            dtype = self.dtype(other)
            if dtype in {ScalarType.REAL32, ScalarType.REAL}:
                value = Literal(
                    str(
                        int(
                            str(
                                left_node.items[0]
                                if kinded(left_node)
                                else right_node.items[0]
                            )
                        )
                    )
                    + ".0",
                    dtype,
                )
                return (value, other) if kinded(left_node) else (other, value)
        return (
            self.lower_expression(left_node, bindings, location),
            self.lower_expression(right_node, bindings, location),
        )

    def lower_sum(
        self,
        argument_list: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower SUM of one **Fixed vector** of numbers, without DIM or MASK.

        The value is the sum of its elements, added one by one to zero:
        `sum(w)` with `real(8) :: w(3)` is `((0.0 + w_0) + w_1) + w_2`.
        """
        args = getattr(argument_list, "items", ())
        if (
            len(args) == 1
            and type(args[0]).__name__ == "Actual_Arg_Spec"
            and str(args[0].items[0]).lower() == "array"
        ):
            args = (args[0].items[1],)
        if len(args) != 1 or type(args[0]).__name__ == "Actual_Arg_Spec":
            raise CompilationError(
                "short SUM supports only one fixed numeric vector without DIM or MASK",
                location,
            )

        vector = self.lower_expression(args[0], bindings, location)
        if (
            not isinstance(vector, _FixedVector)
            or vector.dtype is ScalarType.LOGICAL
        ):
            raise CompilationError(
                "short SUM requires a fixed numeric vector", location
            )
        if vector.dtype in {ScalarType.REAL32, ScalarType.REAL}:
            self.requires_numerical_environment = True

        # The native backend's serial SUM adds in this order, starting at zero.
        # This is not the order of an OpenMP reduction.
        result: Expr = Literal(
            "0" if vector.dtype is ScalarType.INTEGER else "0.0",
            vector.dtype,
        )
        for element in vector.elements:
            result = Binary("+", result, element)
        return result

    def lower_dot_product(
        self,
        argument_list: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower DOT_PRODUCT of two **Fixed vectors** of numbers of one kind and
        one length.

        The value is the sum of the products of their elements, added one by
        one to zero: `dot_product(u, v)` with `real(8) :: u(2), v(2)` is
        `(0.0 + u_0 * v_0) + u_1 * v_1`.
        """
        args = getattr(argument_list, "items", ())
        if len(args) != 2:
            raise CompilationError(
                "DOT_PRODUCT requires two private constant vector sections",
                location,
            )

        left, right = (
            self.lower_expression(arg, bindings, location) for arg in args
        )
        if not isinstance(left, _FixedVector) or not isinstance(
            right, _FixedVector
        ):
            raise CompilationError(
                "DOT_PRODUCT requires two fixed numeric vectors", location
            )
        if len(left.elements) != len(right.elements):
            raise CompilationError(
                "DOT_PRODUCT vector extents differ", location
            )
        if left.dtype is not right.dtype or left.dtype is ScalarType.LOGICAL:
            raise CompilationError(
                "DOT_PRODUCT requires matching numeric kinds", location
            )
        if left.dtype in {ScalarType.REAL32, ScalarType.REAL}:
            self.requires_numerical_environment = True

        result: Expr = Literal(
            "0" if left.dtype is ScalarType.INTEGER else "0.0", left.dtype
        )
        for a, b in zip(left.elements, right.elements, strict=True):
            result = Binary("+", result, Binary("*", a, b))
        return result

    def lower_norm2(
        self,
        argument_list: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """Lower NORM2 of a fixed real vector, as GNU Fortran expands it.

        A running scale keeps the squares from overflowing: each nonzero
        element either becomes the new scale, which rescales the sum, or adds
        its square relative to the scale. The order of the operations is
        GNU Fortran's, so the result agrees with the host's to the last bit.
        """
        args = getattr(argument_list, "items", ())
        if (
            len(args) == 1
            and type(args[0]).__name__ == "Actual_Arg_Spec"
            and str(args[0].items[0]).lower() == "x"
        ):
            args = (args[0].items[1],)
        if len(args) != 1 or type(args[0]).__name__ == "Actual_Arg_Spec":
            raise CompilationError(
                "NORM2 supports one fixed real vector without DIM", location
            )
        vector = self.lower_expression(args[0], bindings, location)
        if not isinstance(vector, _FixedVector) or vector.dtype not in {
            ScalarType.REAL32,
            ScalarType.REAL,
        }:
            raise CompilationError(
                "NORM2 requires a fixed real vector", location
            )
        self.requires_numerical_environment = True
        dtype = vector.dtype
        scale, total, size, ratio = (
            Reference(self.temporary(dtype, location, prefix))
            for prefix in (
                "fort_norm_scale",
                "fort_norm_sum",
                "fort_norm_abs",
                "fort_norm_ratio",
            )
        )
        one, zero = Literal("1.0", dtype), Literal("0.0", dtype)
        self.pending += [
            Assignment(scale, one, location),
            Assignment(total, zero, location),
        ]
        for element in vector.elements:
            larger = Block(
                (
                    Assignment(ratio, Binary("/", scale, size), location),
                    Assignment(
                        total,
                        Binary(
                            "+",
                            Binary("*", Binary("*", ratio, ratio), total),
                            one,
                        ),
                        location,
                    ),
                    Assignment(scale, size, location),
                )
            )
            smaller = Block(
                (
                    Assignment(ratio, Binary("/", size, scale), location),
                    Assignment(
                        total,
                        Binary("+", Binary("*", ratio, ratio), total),
                        location,
                    ),
                )
            )
            self.pending.append(
                If(
                    Binary("/=", element, zero),
                    Block(
                        (
                            Assignment(
                                size,
                                IntrinsicCall("abs", (element,), dtype),
                                location,
                            ),
                            If(
                                Binary(">", size, scale),
                                larger,
                                smaller,
                                location,
                            ),
                        )
                    ),
                    Block(()),
                    location,
                )
            )
        return Binary("*", IntrinsicCall("sqrt", (total,), dtype), scale)

    def lower_intrinsic_call(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a call of an intrinsic function, such as `abs(x)`, `size(a, 1)`
        or `sum(w)`.

        SUM, DOT_PRODUCT and NORM2 have methods of their own, and so have the
        array inquiries, such as `size(a, 1)`.
        A model inquiry, such as `huge(x)`, is a constant that depends only on
        the type of `x`.
        Any other intrinsic applies to each element of a **Fixed vector**:
        `abs(w)` is `abs(w_0)`, `abs(w_1)`, and so on.
        """
        name_node, argument_list = node.items
        name = str(name_node).lower()
        if name == "sum":
            return self.lower_sum(argument_list, bindings, location)
        if name == "dot_product":
            return self.lower_dot_product(argument_list, bindings, location)
        if name == "norm2":
            return self.lower_norm2(argument_list, bindings, location)
        args = self.intrinsic_arguments(name, argument_list, location)
        if name in ARRAY_INQUIRIES:
            return self.array_inquiry(name, args, bindings, location)
        if name in MODEL_INQUIRIES:
            # Whole arrays and undefined scalars are valid inquiry operands.
            if (
                type(args[0]).__name__ == "Name"
                and str(args[0]).lower() in bindings
            ):
                dtype = self.lookup(args[0], bindings, location).dtype
            else:
                dtype = self.dtype(
                    self.lower_expression(args[0], bindings, location)
                )
            return model_inquiry(name, dtype, location)
        arguments = tuple(
            self.kind_argument(arg, bindings, location)
            if name in KIND_ARGUMENT and index == 1
            else self.lower_expression(arg, bindings, location)
            for index, arg in enumerate(args)
        )
        kinds = {self.dtype(arg) for arg in arguments}
        if (
            name in {"min", "max"}
            and kinds == {ScalarType.REAL32, ScalarType.REAL}
            and _scalars(arguments)
        ):
            # GNU Fortran takes REAL arguments of two kinds, each in the wider kind: a single precision
            # constant is the double of its single precision value.
            arguments = tuple(
                arg
                if self.dtype(arg) is ScalarType.REAL
                else IntrinsicCall("dble", (arg,), ScalarType.REAL)
                for arg in arguments
            )
        dtype = intrinsic_type(
            name,
            tuple(self.dtype(arg) for arg in arguments),
            location,
            kind=intrinsic_kind(name, arguments, location),
        )
        if (
            name in {"min", "max"}
            and len(arguments) > 2
            and dtype in {ScalarType.REAL32, ScalarType.REAL}
            and any(
                isinstance(argument, _FixedVector) for argument in arguments
            )
        ):
            raise CompilationError(
                "real vector MIN/MAX supports only two operands until native NaN ordering is proved",
                location,
            )
        return self.elementwise(
            arguments,
            lambda *values: IntrinsicCall(name, values, dtype),
            dtype,
            location,
            scalar_arguments=frozenset((1,))
            if name in KIND_ARGUMENT
            else frozenset(),
        )

    def lower_expression(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower an expression to its value, by the kind of syntax node.

        For `a(i) + 2`, the value is the IR expression `a(i) + 2`.
        For an array expression, such as `w + 1.0` with a **Private array**
        `w(3)`, it is a **Fixed vector** of one value per element.
        """
        kind = type(node).__name__
        if kind == "Name":
            return self.lower_name(node, bindings, location)
        if kind in {
            "Logical_Literal_Constant",
            "Int_Literal_Constant",
            "Real_Literal_Constant",
        }:
            return self.lower_literal(node, location)
        if kind == "Parenthesis":
            return self.lower_expression(node.items[1], bindings, location)
        if kind == "Array_Constructor":
            return self.array_constructor(node, bindings, location)
        if kind == "Part_Ref":
            return self.lower_array_reference(node, bindings, location)
        if kind == "Function_Reference":
            return self.lower_function_reference(node, bindings, location)
        if kind == "Intrinsic_Function_Reference":
            return self.lower_intrinsic_reference(node, bindings, location)

        # fparser gives each operator its own kind of node, such as
        # `Level_2_Expr` for `a + b` and `Or_Operand` for `a .and. b`.
        # So an operator is found by its items: `-x` has ("-", x), and `a + b`
        # has (a, "+", b).
        items = getattr(node, "items", ())
        if len(items) == 2 and str(items[0]).upper() in {"+", "-", ".NOT."}:
            return self.lower_unary_operator(node, bindings, location)
        if len(items) == 3 and str(items[1]).lower() == "**":
            return self.lower_power(node, bindings, location)
        if len(items) == 3 and str(items[1]).lower() in _BINARY_OPERATORS:
            return self.lower_binary_operator(node, bindings, location)
        raise CompilationError(
            f"unsupported expression {kind}: {node}", location
        )

    def lower_unary_operator(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a unary operator: `-x` or `+x` of a number, or `.not. l` of a
        LOGICAL.

        On a **Fixed vector**, the operator applies to each element.
        """
        operator_node, operand_node = node.items
        operator = str(operator_node).lower()
        operand = self.lower_expression(operand_node, bindings, location)

        logical = self.dtype(operand) is ScalarType.LOGICAL
        if (operator == ".not.") != logical:
            raise CompilationError(
                "invalid operand type for unary operator", location
            )

        return self.elementwise(
            (operand,),
            lambda value: Unary(operator, value),
            self.dtype(operand),
            location,
        )

    def lower_power(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a power `x**y`.

        An INTEGER constant exponent from 0 through `_POWER` gives products:
        - `x**3` is `x * x * x`
        - `x**0` is `1`, or `1.0` for a REAL `x`

        On a **Fixed vector**, this applies to each element.

        A REAL power of a REAL scalar, such as `x**y`, is POW of the two in
        the wider kind: `pow(dble(x), y)` for a REAL32 `x` and a REAL `y`.
        Any other exponent is rejected.
        """
        left_node, _, right_node = node.items
        left = self.lower_expression(left_node, bindings, location)
        right = self.lower_expression(right_node, bindings, location)
        exponent = _constant_value(right, location)
        if (
            exponent is None
            and self.dtype(left) in {ScalarType.REAL32, ScalarType.REAL}
            and self.dtype(right) in {ScalarType.REAL32, ScalarType.REAL}
            and not isinstance(left, _FixedVector)
            and not isinstance(right, _FixedVector)
        ):
            self.requires_numerical_environment = True
            dtype = (
                ScalarType.REAL
                if ScalarType.REAL in {self.dtype(left), self.dtype(right)}
                else ScalarType.REAL32
            )
            widened = [
                value
                if self.dtype(value) is dtype
                else IntrinsicCall("dble", (value,), dtype)
                for value in (left, right)
            ]
            return IntrinsicCall("pow", tuple(widened), dtype)

        if (
            exponent is None
            or not 0 <= exponent <= _POWER
            or self.dtype(left) is ScalarType.LOGICAL
        ):
            raise CompilationError(
                f"numerical powers require an INTEGER constant exponent from 0 through {_POWER}",
                location,
            )

        def multiply_out(value: Expr) -> Expr:
            if exponent == 0:
                return Literal(
                    "1" if self.dtype(left) is ScalarType.INTEGER else "1.0",
                    self.dtype(left),
                )
            result = value
            for _ in range(exponent - 1):
                result = Binary("*", result, value)
            return result

        return self.elementwise(
            (left,), multiply_out, self.dtype(left), location
        )

    def lower_binary_operator(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a binary operator of `_BINARY_OPERATORS`, such as `a + b`,
        `a < b` or `l .and. m`.

        A logical operator, such as `.and.`, needs LOGICAL operands.
        Every other operator needs numbers.
        On a **Fixed vector**, the operator applies to each element: `w + 1.0`
        is `w_0 + 1.0`, `w_1 + 1.0`, and so on.
        """
        left_node, operator_node, right_node = node.items
        operator = str(operator_node).lower()
        left, right = self.lower_operands(
            left_node, right_node, bindings, location
        )

        logical_operator = operator in _LOGICAL_OPERATORS
        if any(
            (self.dtype(operand) is ScalarType.LOGICAL) != logical_operator
            for operand in (left, right)
        ):
            raise CompilationError(
                "invalid operand types for operator " + operator,
                location,
            )

        dtype = self.dtype(Binary(operator, left, right))
        return self.elementwise(
            (left, right),
            lambda a, b: Binary(operator, a, b),
            dtype,
            location,
        )

    def lower_name(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a name that stands alone in an expression, such as `x` in `x + 1`.

        A name can be:
        - an INTEGER constant that is not a variable, such as `n` from
          `integer, parameter :: n = 3` in the module: the literal `3`
        - a whole array, such as `w` in `w + 1.0`: a **Fixed vector** of its
          elements
        - the counter of a loop that **Scalarization** writes out once per
          iteration: its value in this iteration, such as `2`
        - any other variable: a reference to it
        """
        name = str(node).lower()
        if name not in bindings and self.active_kinds.has_constant(name):
            return Literal(
                str(self.active_kinds.integer(node, location)),
                ScalarType.INTEGER,
            )

        symbol = self.lookup(node, bindings, location)
        if isinstance(symbol, _BoundedArray) or symbol.rank:
            return self.lower_array_section(
                symbol, (None,) * symbol.rank, bindings, location
            )
        if symbol in self.unrolled_values:
            value = self.unrolled_values[symbol]
            return (
                Literal(str(value), ScalarType.INTEGER)
                if isinstance(value, int)
                else value
            )
        return Reference(symbol)

    def lower_literal(self, node: Base, location: SourceLocation) -> Literal:
        """
        Lower a literal constant, such as `2`, `1.5`, `1.5d0` or `.true.`.

        The literal gives its own type:
        - `2` is INTEGER
        - `1.5` is REAL32, and `1.5d0` is REAL
        - `1.5_dp` has the kind of `dp`, such as REAL for
          `integer, parameter :: dp = 8`
        - `.true.` is LOGICAL

        The exponent letter `d` becomes `e`: `1.5d0` is written `1.5e0`.
        An INTEGER or LOGICAL literal with a kind, such as `2_8`, is rejected.
        """
        node_kind = type(node).__name__
        value, literal_kind = node.items
        if node_kind == "Logical_Literal_Constant":
            if literal_kind is not None:
                raise CompilationError(
                    "logical literal kinds are unsupported", location
                )
            return Literal(str(value).lower(), ScalarType.LOGICAL)

        if node_kind == "Int_Literal_Constant" and literal_kind is not None:
            raise CompilationError(
                "integer literal kinds are unsupported; only default INTEGER is supported",
                location,
            )
        if node_kind == "Int_Literal_Constant":
            integer_literal(str(value), location, source_token=True)
            dtype = ScalarType.INTEGER
        elif literal_kind is not None:
            dtype = self.active_kinds.real_type(literal_kind, location)
        elif "d" in str(value).lower():
            dtype = ScalarType.REAL
        else:
            dtype = ScalarType.REAL32
        return Literal(str(value).replace("D", "e").replace("d", "e"), dtype)

    def lower_array_reference(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a name with subscripts, such as `a(i, j)` or `a(i, 1:3)`.

        A section, such as `a(i, 1:3)`, is a **Fixed vector** of its elements.
        An element of a **Dummy argument** of assumed shape, such as `a(i, j)`
        for `real(8) :: a(:, :)`, is an IR array access.

        fparser reads a function reference such as `f(x)` in the same way,
        because it cannot tell it from an array element.
        So a name that is not a variable here is lowered as a function
        reference.
        """
        if str(node.items[0]).lower() not in bindings:
            return self.lower_function_reference(node, bindings, location)

        symbol = self.lookup(node.items[0], bindings, location)
        subscripts = node.items[1].items
        if not symbol.rank or len(subscripts) != symbol.rank:
            raise CompilationError(
                f"array access rank mismatch for {symbol.name}", location
            )
        if any(
            type(index).__name__ == "Subscript_Triplet" for index in subscripts
        ):
            return self.lower_array_section(
                symbol, subscripts, bindings, location
            )

        indices = tuple(
            self.lower_expression(index, bindings, location)
            for index in subscripts
        )
        if not _scalars(indices) or any(
            self.dtype(index) != ScalarType.INTEGER for index in indices
        ):
            raise CompilationError(
                "array subscripts must be INTEGER expressions", location
            )
        if isinstance(symbol, _BoundedArray):
            return self.lower_bounded_array_element(
                node, symbol, indices, location
            )
        return ArrayAccess(symbol, indices)

    def lower_bounded_array_element(
        self,
        node: Base,
        symbol: _BoundedArray,
        indices: tuple[Expr, ...],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower one element of a **Private array** or a **Constant array**.

        The subscripts must be constants, once the counters of loops that
        **Scalarization** writes out have their values.
        For `w(2)` with `real(8) :: w(3)`, the value is the element's own
        variable, `w_1`.
        For `c(2)` with `real(8), parameter :: c(2) = (/ 0.5d0, 2.0d0 /)`, it
        is the literal `2.0e0`.

        One case allows a subscript known only when the code runs: reading,
        not writing, a one-dimensional **Private array** of at most 16
        (`_SELECTED_ELEMENTS`) elements.
        The element is then chosen by comparing the subscript with each index.
        """
        constants = tuple(
            self.constant_subscript(index, location) for index in indices
        )
        if _constant(constants):
            return symbol.value(constants, location)

        if (
            isinstance(symbol, _PrivateArray)
            and symbol.rank == 1
            and id(node) != self.target_node
            and symbol.bounds[0][1] - symbol.bounds[0][0] < _SELECTED_ELEMENTS
        ):
            return self.selected_element(symbol, indices[0], location)
        raise CompilationError(
            "private fixed array accesses require constant subscripts",
            location,
        )

    def lower_intrinsic_reference(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a reference to a name that fparser knows as an intrinsic, such as
        `abs(x)` or `sum(w)`.

        A **Helper** of the same name hides the intrinsic, so the reference is
        then a function reference.
        A variable of the same name is rejected.
        """
        name = str(node.items[0]).lower()
        if name in bindings:
            raise CompilationError(
                "intrinsic name is shadowed by local storage: " + name,
                location,
            )

        if (
            self.find_callee_key(name, self.active_frames[-1].routine)
            is not None
        ):
            return self.lower_function_reference(node, bindings, location)
        return self.lower_intrinsic_call(node, bindings, location)

    def lower_function_reference(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a function reference, such as `f(x)` in `y = f(x) + 1`.

        The statements of `f` go to `pending`, so they come before the statement
        that contains the reference.

        The value is the result variable of `f`, or a fixed vector of its
        elements if it is an array.
        """
        # The active iterators of this frame do not include the loops opened
        # since its routine was inlined. A CALL statement in the same place sees
        # those too. This difference is kept on purpose: removing it could
        # change which calls are accepted.
        frame = self.active_frames[-1]
        callee = self.find_callee(str(node.items[0]), frame.routine, location)
        if callee.result is None:
            raise CompilationError("subroutine used as a function", location)
        body, result = self.inline_call(
            callee, node.items[1], replace(frame, bindings=bindings), location
        )
        self.pending.extend(body.statements)
        if isinstance(result, _PrivateArray):
            # A fixed array result is the vector of its elements.
            return self.fixed_vector(
                result.dtype,
                tuple(Reference(element) for element in result.elements),
                location,
            )
        return Reference(result)

    def dtype(self, expression: _Value) -> ScalarType:
        if isinstance(expression, (Literal, IntrinsicCall, _FixedVector)):
            return expression.dtype
        if isinstance(expression, (Reference, ArrayAccess)):
            return expression.symbol.dtype
        if isinstance(expression, Size):
            return ScalarType.INTEGER
        if isinstance(expression, Unary):
            return self.dtype(expression.operand)
        if expression.operator not in {"+", "-", "*", "/"}:
            return ScalarType.LOGICAL
        operand_types = {
            self.dtype(expression.left),
            self.dtype(expression.right),
        }
        if ScalarType.REAL in operand_types:
            return ScalarType.REAL
        if ScalarType.REAL32 in operand_types:
            return ScalarType.REAL32
        return ScalarType.INTEGER


def _parse_file(path: Path, *, source_text: str | None = None) -> Program:
    try:
        source = str(path)
        if source_text is not None:
            source = StringIO(source_text)
            source.name = str(path)
        reader = FortranFileReader(source, ignore_comments=False)
        return parser()(reader)
    except OSError as error:
        raise CompilationError(
            f"cannot read source: {error}", SourceLocation(str(path))
        ) from error
    except FortranSyntaxError as error:
        raise CompilationError(
            f"invalid Fortran syntax: {error}", SourceLocation(str(path))
        ) from error


def lower_file(
    path: str | Path, entry_name: str, *, source_text: str | None = None
) -> FunctionIR:
    """Lower an entry and its reachable same-module helpers into typed IR.

    Select ``module::procedure`` to disambiguate a multi-module file. Marker
    comments never restrict entry or helper selection.
    Unreachable procedures are parsed but their unsupported semantics are ignored.
    When supplied, captured text replaces the live root file while its filename
    retains source form and diagnostic identity. The caller authenticates text
    and any expanded include dependencies before using this route.
    """
    path = Path(path)
    tree = _parse_file(path, source_text=source_text)
    return _lower_tree(tree, path, entry_name)


def _lower_tree(tree: Program, path: str | Path, entry_name: str) -> FunctionIR:
    """Share source-backed file and compiler-owned string entry resolution."""
    lowerer = _Lowerer(path)
    lowerer.discover(tree)
    requested = entry_name.lower().split("::")
    matches = [
        key
        for key in lowerer.routine_nodes
        if (
            list(key) == requested
            if len(requested) > 1
            else key[1] == requested[0]
        )
    ]
    if len(matches) != 1:
        reason = "not found" if not matches else "ambiguous across modules"
        raise CompilationError(
            f"entry kernel {entry_name!r} is {reason}",
            SourceLocation(str(path)),
        )
    return lowerer.lower_entry(lowerer.get_routine(matches[0]))


def discover_file(path: str | Path) -> tuple[ProcedureCandidate, ...]:
    """Inspect every module subroutine, reporting frontend rejections separately.

    ``lowerable`` only covers parsing, types, and supported constructs. It does
    not promise dependence legality or successful generation; callers must run
    the normal compiler pipeline before selecting a candidate for replacement.
    """
    path = Path(path)
    tree = _parse_file(path)
    index = _Lowerer(path)
    index.discover(tree)
    candidates: list[ProcedureCandidate] = []
    for key, (module, node) in index.routine_nodes.items():
        if (
            index.parents[key] is not None
            or type(node).__name__ != "Subroutine_Subprogram"
        ):
            continue
        statement = next(
            child
            for child in node.content
            if type(child).__name__ == "Subroutine_Stmt"
        )
        reason = None
        try:
            lowerer = _Lowerer(path)
            lowerer.discover(tree)
            lowerer.lower_entry(lowerer.get_routine(key))
        except CompilationError as error:
            reason = str(error)
        candidates.append(
            ProcedureCandidate(
                module,
                str(statement.items[1]),
                index.location(statement),
                key in index.annotated,
                reason is None,
                reason,
            )
        )
    return tuple(candidates)
