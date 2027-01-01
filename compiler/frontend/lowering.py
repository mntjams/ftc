"""
Lower the supported Fortran subset into an ordered, immutable computation IR.

Parsing details stay inside this module. In particular, inlining resolves dummy
arguments to their actual storage identities before any dependence analysis.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial, reduce
from itertools import chain
from math import prod
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, TypeGuard

from fparser.two.Fortran2003 import Program
from fparser.two.utils import Base, FortranSyntaxError

from compiler.analysis.semantics import validate_block
from compiler.frontend.arguments import (
    MisplacedArgument,
    find_sole_actual,
    pair_arguments,
)
from compiler.frontend.kinds import (
    INTRINSIC_CONSTANTS,
    ConstantEvaluator,
    KindScope,
    convert_intrinsic_type_spec,
    is_double_literal,
)
from compiler.frontend.resolver import Declared, Resolver
from compiler.frontend.syntax import (
    find_entity_shape,
    find_part,
    find_result_type_spec,
    get_first_line,
    get_header_binding,
    get_header_prefix,
    get_literal_kind,
    get_module_name,
    get_reference_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_children,
    list_dummy_argument_names,
    list_written_in,
    open_file_reader,
    read_attribute_entities,
    read_implicit_types,
    read_intent,
    require_header,
    run_parser,
    walk_ancestors,
)
from compiler.frontend.uses import IEEE_MODULES, read_use_statement
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    Expr,
    FileLine,
    FunctionIR,
    If,
    InlinedThroughCall,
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
from compiler.ir.integers import (
    LinearTerms,
    collect_linear_terms,
    evaluate_integer,
    make_integer,
    parse_integer_literal,
)
from compiler.ir.intrinsics import (
    ARRAY_INQUIRIES,
    INTRINSICS,
    KIND_ARGUMENT,
    MODEL_INQUIRIES,
    check_bit_operands,
    evaluate_intrinsic_kind,
    evaluate_model_inquiry,
    infer_intrinsic_type,
    make_conversion,
)
from compiler.ir.kinds import DEFAULT_KIND, REAL_TYPES, TYPE_SPEC_OF, promote
from compiler.ir.nodes import (
    ARITHMETIC_OPERATORS,
    BINARY_OPERATORS,
    LOGICAL_OPERATORS,
    UNARY_OPERATORS,
    list_read_expressions,
    walk_statements,
)

# The most elements of one private array or of one fixed vector.
# Also the most iterations that Scalarization writes out for all loops of an
# entry together.
SCALARIZED_ELEMENTS = 256

# The most elements of all fixed vectors of an entry together.
_SCALARIZED_TOTAL = 4096

# The most helpers that may be nested, where each one calls the next.
_HELPER_DEPTH = 8

# The most calls that may be inlined in one entry.
_HELPER_CALLS = 128

# The most terms of a bound expression of a fixed vector that is simplified.
_BOUND_TERMS = 32

# A one-dimensional private array of at most this many elements may be read or
# assigned at an index known only when the code runs, by comparing the index
# with that of each element.
_SELECTED_ELEMENTS = 16

# The largest constant INTEGER exponent of a power that is written as products.
_POWER = 16

# The comparisons that Fortran also writes with letters, each with the one
# operator the IR has for it.
_COMPARISONS = {
    ".eq.": "==",
    ".ne.": "/=",
    ".lt.": "<",
    ".le.": "<=",
    ".gt.": ">",
    ".ge.": ">=",
}

# The intrinsics that take any number of arguments.
_EXTREMA = frozenset({"min", "max"})


@dataclass(frozen=True)
class _Declaration:
    """
    One variable of a routine, checked and complete.

    For `real(8), intent(in), dimension(:) :: a, b`, two records: one for `a`
    and one for `b`.
    Function results and the compiler's own temporaries have one too.
    """

    # The name in lower case, such as "a" for a variable declared as `A`.
    name: str

    # The type of the variable, or of one element of an array.
    dtype: ScalarType

    # The number of axes: 0 for a scalar, 2 for `a(:, :)`.
    rank: int

    # The INTENT of a dummy argument: "in", "out" or "inout".
    # A dummy argument declared without INTENT gets "inout" if it is an array
    # and "in" if it is a scalar.
    # None when the variable is not a dummy argument.
    intent: str | None

    var_decl_file_line: FileLine

    # The name as the source writes it, such as "A", used to name its `Symbol`.
    source_name: str

    # True when `intent` was filled in because the declaration has no INTENT.
    # A call to a Helper treats such an argument differently, see
    # `bind_argument`.
    inferred_intent: bool = False

    # The lower and upper bound of each axis, such as `((1, 3),)` for `w(3)`.
    # Empty for a scalar and for an array of assumed shape, such as `a(:)`.
    bounds: tuple[tuple[int, int], ...] = ()

    # The value of a PARAMETER, such as `(/ 0.5d0, 2.0d0 /)`.
    # None for other variables.
    initializer: Base | None = None

    # True for a PARAMETER: a constant scalar or a constant array.
    constant: bool = False

    # True for a dummy argument declared with VALUE.
    by_value: bool = False

    @property
    def read_only(self) -> bool:
        """
        Tell whether the variable may not be changed.

        That is an INTENT(IN) dummy argument or a PARAMETER.
        """
        return self.intent == "in" or self.constant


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
    """A subroutine or function, as `read_routine` reads it."""

    # The names of the routine and of its module, as the source writes them.
    name: str
    module: str

    # The names of the dummy arguments in lower case, in the order of the
    # header.
    arguments: tuple[str, ...]

    # One record per variable, the result of a function among them.
    declarations: tuple[_Declaration, ...]

    # The syntax nodes of the statements, and of the comments between them.
    execution: tuple[Base, ...]

    header_file_line: FileLine

    # The INTEGER constants that the routine can use, such as `knd` in
    # `real(knd)`.
    kinds: KindScope

    # The routine key, such as `("flow", "outer::scale")`.
    key: tuple[str, str]

    # The routine key of the routine that this one is written inside.
    # None for a routine written directly in a module.
    parent: tuple[str, str] | None = None

    # The name of a function's result in lower case.
    # None for a subroutine.
    result: str | None = None

    # True for a routine declared PURE or ELEMENTAL.
    pure: bool = False


def _walk_nodes(nodes: object) -> Iterator[object]:
    """
    Walk the nodes of a tree, or of several, in the order that fparser's `walk`
    lists them.
    """
    for node in nodes if isinstance(nodes, (list, tuple)) else (nodes,):
        yield node
        if isinstance(node, Base):
            yield from _walk_nodes(node.children)
        elif isinstance(node, tuple):
            for component in node:
                yield from _walk_nodes(component)


def _names(node: object, name: str) -> bool:
    """Tell whether a tree holds the name `name`, given in lower case."""
    return any(
        kind_of(item) == "Name" and str(item).lower() == name
        for item in _walk_nodes(node)
    )


def _indexes_bounded_array(
    nodes: Sequence[Base], iterator: str, bindings: Mapping[str, object]
) -> bool:
    """
    Tell whether a loop's iterator is a subscript of a private or constant
    array.

    `nodes` are the statements of the loop, and `iterator` is the iterator's
    name in lower case.
    For `do k = 1, 2`, the statement `w(k) = a(k)` with a private array `w`
    counts.

    Not counted is a subscript inside a loop whose bounds name the iterator,
    such as `do ii = i-3, i+3`: that loop's iterator is the one that says which
    element it is, as far from `i` as each of its iterations.
    """
    if not any(
        isinstance(storage, _BoundedArray) for storage in bindings.values()
    ):
        return False
    return _subscripts_bounded_array(nodes, iterator, bindings)


def _subscripts_bounded_array(
    node: object, iterator: str, bindings: Mapping[str, object]
) -> bool:
    """
    Tell whether a name is a subscript of a private or constant array in a
    tree, as `_indexes_bounded_array` counts it.
    """
    if isinstance(node, (list, tuple)):
        return any(
            _subscripts_bounded_array(item, iterator, bindings) for item in node
        )
    if not isinstance(node, Base):
        return False

    kind = kind_of(node)
    if kind == "Block_Nonlabel_Do_Construct":
        header = find_part(node, "Nonlabel_Do_Stmt")
        control = header.items[1] if header is not None else None
        counted = control.items[1] if control is not None else None
        if counted and all(_names(bound, iterator) for bound in counted[1][:2]):
            return False
    if (
        kind == "Part_Ref"
        and isinstance(bindings.get(str(node.items[0]).lower()), _BoundedArray)
        and _selects(node.items[1], iterator, bindings)
    ):
        return True
    return _subscripts_bounded_array(
        getattr(node, "children", ()), iterator, bindings
    )


def _selects(
    node: object, iterator: str, bindings: Mapping[str, object]
) -> bool:
    """
    Tell whether a subscript names a loop's iterator so that the iterator's
    value says which element it is.

    It does not where the iterator only selects the element of an array of
    run-time values that the subscript reads, as `e(component(m))` does.
    """
    if isinstance(node, (list, tuple)):
        return any(_selects(item, iterator, bindings) for item in node)
    if not isinstance(node, Base):
        return False

    kind = kind_of(node)
    if kind == "Name":
        return str(node).lower() == iterator
    if kind == "Part_Ref":
        storage = bindings.get(str(node.items[0]).lower())
        if (
            storage is not None
            and not isinstance(storage, _BoundedArray)
            and getattr(storage, "rank", 0)
        ):
            return False
    return _selects(getattr(node, "children", ()), iterator, bindings)


@dataclass(frozen=True)
class _BoundedArray[Element]:
    """
    A Fortran array of constant bounds whose elements are known one by one.
    """

    # What the array is, as diagnostics name it.
    role: ClassVar[str]

    name: str
    dtype: ScalarType

    # The lower and upper bound of each axis, such as `((1, 3),)` for `w(3)`.
    bounds: tuple[tuple[int, int], ...]

    # The elements in Fortran's order, in which the first subscript changes
    # fastest.
    # A constant array has none until its initializer is lowered.
    elements: tuple[Element, ...]

    @property
    def rank(self) -> int:
        return len(self.bounds)

    def find_element(
        self, indices: Sequence[int], location: SourceLocation
    ) -> Element:
        """
        Find the element at constant subscripts, which must be within the
        bounds.

        For `w(0:2)`, the subscript 1 gives the second element.
        Raises an error for a constant array that has no elements yet.
        """
        offset, pitch = 0, 1
        for index, (lower, upper) in zip(indices, self.bounds, strict=True):
            if not lower <= index <= upper:
                raise CompilationError(
                    f"{self.role} array subscript outside bounds of {self.name}",
                    location,
                )

            offset += (index - lower) * pitch
            pitch *= max(0, upper - lower + 1)

        if offset >= len(self.elements):
            raise CompilationError(
                "PARAMETER arrays require dependency-ordered initializers",
                location,
            )
        return self.elements[offset]


@dataclass(frozen=True)
class _PrivateArray(_BoundedArray[Symbol]):
    """A private array, kept as one scalar variable per element."""

    role = "private"

    def lower_element(
        self, indices: Sequence[int], location: SourceLocation
    ) -> Expr:
        """
        Lower the element at constant subscripts to a reference to its scalar.
        """
        return Reference(self.find_element(indices, location))


@dataclass(frozen=True)
class _ConstantArray(_BoundedArray[Expr]):
    """
    A constant array, kept as one constant expression per element.

    It is no storage: reading an element gives the expression itself.
    """

    role = "constant"

    def lower_element(
        self, indices: Sequence[int], location: SourceLocation
    ) -> Expr:
        """
        Lower the element at constant subscripts to its constant expression.
        """
        return self.find_element(indices, location)


@dataclass(frozen=True)
class _FixedVector:
    """
    A fixed vector: the value of an array expression, as one scalar expression
    per element.

    It exists only while one statement is lowered and never reaches the IR.
    """

    dtype: ScalarType
    elements: tuple[Expr, ...]


# What a name stands for in a routine being inlined.
# Is either:
# - Symbol - a variable: a scalar, or an array of assumed shape
# - _PrivateArray - a private array
# - _ConstantArray - a constant array
_Storage = Symbol | _PrivateArray | _ConstantArray

# The value of an expression while it is lowered.
# Is either:
# - Expr - a scalar
# - _FixedVector - an array expression
#
# A `_PrivateArray` is storage, not a value.
_Value = Expr | _FixedVector


class _IteratorValues(NamedTuple):
    """
    The values that the iterator takes in a loop that Scalarization writes out.
    """

    # One value per iteration, such as 1, 2 and 3 for `do k = 1, 3`.
    iterations: list[int | Expr]

    # The value the iterator has after the loop, such as 4 for `do k = 1, 3`.
    after_loop: int | Expr


@dataclass(frozen=True)
class _Frame:
    """A routine being inlined, as one place of its body sees it."""

    routine: _Routine

    # What its names stand for and their declarations.
    # For an internal routine, these include its host's.
    bindings: dict[str, _Storage]
    declarations: dict[str, _Declaration]

    # The routines it is inlined into, itself last, such as "m::entry".
    # Used to reject recursion and to limit how deep calls nest.
    ancestors: tuple[str, ...]

    # The calls that lead to it, the entry's call first.
    # For example `entry`'s call of `outer`, then `outer`'s call of `inner`.
    # Empty for the entry.
    # Error messages name these calls.
    inlined_through_chain: tuple[InlinedThroughCall, ...]

    # The iterators of the loops around the place.
    active_iterators: frozenset[Symbol]

    def make_body_frame(self, iterator: Symbol) -> _Frame:
        """
        Make the frame of the body of a loop of the routine.

        `iterator` is the variable that the loop counts with.
        """
        return replace(
            self, active_iterators=self.active_iterators | {iterator}
        )


class _DeclarationScope(NamedTuple):
    """What a type declaration needs from its surrounding specification."""

    arguments: set[str]
    kinds: KindScope
    contiguous: set[str]


@dataclass(frozen=True)
class _DeclarationAttributes:
    """
    The type and attributes of one declaration statement, shared by the names
    it declares.

    For `real(8), intent(in), dimension(:) :: a, b`: type REAL, intent `in`
    and the shape `(:)`, for both `a` and `b`.

    Each name then gets a `_Declaration`, built from these and its own shape.
    """

    dtype: ScalarType

    # The INTENT, such as "in", "out" or "inout".
    # None when the statement has no INTENT.
    intent: str | None

    dimension: Base | None

    # True when the statement has CONTIGUOUS, which only an array may have.
    contiguous: bool

    # True when the statement has PARAMETER.
    # Each name is then a constant: a scalar or a constant array.
    constant: bool

    # True when the statement has VALUE.
    # The dummy argument is then passed by value.
    by_value: bool


@dataclass
class _Call:
    """
    A call to a helper being inlined, and what binding its arguments produces.

    The examples are for `call scale(w, a(i))`, where `w` is a private array
    and the helper is:

        pure subroutine scale(v, x)
            real(8), intent(inout) :: v(2)
            real(8), intent(inout) :: x
            x = x * v(1)
        end subroutine scale
    """

    callee: _Routine

    # The caller's frame at the call, and where the call stands.
    frame: _Frame
    location: SourceLocation

    # The calls that lead into the callee, this call last.
    inlined_through_chain: tuple[InlinedThroughCall, ...]

    # The declarations of the callee's names, its dummy arguments among them.
    dummy_declarations: dict[str, _Declaration]

    # The storage that each dummy argument stands for, by its name.
    # Here `v` is `w` itself, and `x` is a new scalar copy of `a(i)`.
    # The result variable of a function helper is added too.
    actuals: dict[str, _Storage] = field(default_factory=lambda: {})

    # Statements that go before the helper's statements.
    # Here `x = a(i)`, which gives the copy its value.
    prelude: list[Statement] = field(default_factory=lambda: [])

    # The scalar storage of each argument, one set per argument, in order.
    # Here the elements of `w`, then the copy `x`.
    storage: list[set[Symbol]] = field(default_factory=lambda: [])

    # The storage the helper may change.
    # Here the elements of `w` and the copy `x`.
    writable: set[Symbol] = field(default_factory=lambda: set())

    # Each element passed by Copy-back, with its copy.
    # Here `a(i)` with `x`: after the helper's statements, `a(i) = x`.
    copy_backs: list[tuple[ArrayAccess, Symbol]] = field(
        default_factory=lambda: []
    )

    # Elements of private arrays that the helper may not change.
    # They are passed to a dummy argument without INTENT from a variable that
    # the caller may not change.
    read_only: set[Symbol] = field(default_factory=lambda: set())

    def make_mismatch_error(
        self, dummy_name: str, what: str = "type or rank"
    ) -> CompilationError:
        """
        Make the error of an actual argument that does not match its dummy
        argument in `what`.
        """
        return CompilationError(
            f"{what} mismatch for argument {dummy_name} of {self.callee.name}",
            self.location,
        )

    def make_aliasing_error(self, dummy_name: str) -> CompilationError:
        """
        Make the error of an actual argument that may not be changed, passed to
        a dummy argument that the callee may change.
        """
        return CompilationError(
            f"writable argument {dummy_name} of {self.callee.name} aliases a read-only variable",
            self.location,
        )

    def is_unwritable(
        self, actual_node: Base, elements: Iterable[ArrayAccess]
    ) -> bool:
        """
        Tell whether the elements of the array that an actual argument names
        may not be changed.

        `actual_node` is the actual argument as written, such as `a(i)` or
        `a(1:2)`, and `elements` are the array elements it stands for.
        """
        array = self.frame.declarations[str(actual_node.items[0]).lower()]
        return array.read_only or any(
            element.symbol.intent == "in" for element in elements
        )


def _compute_extents(bounds: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    """
    Compute the number of elements along each axis of an array of constant
    bounds.

    For `w(0:2, 3)`, whose bounds are `((0, 2), (1, 3))`: `(3, 3)`.
    """
    return tuple(max(0, upper - lower + 1) for lower, upper in bounds)


def _count_elements(bounds: Sequence[tuple[int, int]]) -> int:
    """Count the elements of an array of constant bounds."""
    return prod(_compute_extents(bounds))


def _make_zero(dtype: ScalarType) -> Literal:
    """Make the zero of a numeric type: `0` for INTEGER, `0.0` for a REAL."""
    return Literal("0" if dtype is ScalarType.INTEGER else "0.0", dtype)


def _convert_to_expression(value: int | Expr) -> Expr:
    """
    Convert a value of the iterator of a loop that Scalarization writes out to
    an expression.

    A constant, such as 2, becomes the INTEGER literal `2`.
    """
    return make_integer(value) if isinstance(value, int) else value


def _are_constants(
    values: tuple[int | None, ...],
) -> TypeGuard[tuple[int, ...]]:
    """
    Tell whether all of the values of INTEGER expressions are constants.

    The value of an expression that is no constant is None.
    """
    return not any(value is None for value in values)


def _are_scalars(values: tuple[_Value, ...]) -> TypeGuard[tuple[Expr, ...]]:
    """Tell whether none of the values is a fixed vector."""
    return not any(isinstance(value, _FixedVector) for value in values)


def _evaluate_integer_value(
    value: _Value, location: SourceLocation
) -> int | None:
    """
    Evaluate a constant INTEGER expression, as `evaluate_integer` does.

    Gives None for a fixed vector too.
    """
    return (
        None
        if isinstance(value, _FixedVector)
        else evaluate_integer(value, location)
    )


def _are_assignable(
    values: tuple[Expr, ...],
) -> TypeGuard[tuple[Reference | ArrayAccess, ...]]:
    """
    Tell whether all of the values are variables or array elements, which an
    assignment can define.
    """
    return not any(
        not isinstance(item, (Reference, ArrayAccess)) for item in values
    )


def _read_target_name(target_node: Base) -> str:
    """
    Read the name that an assignment's left side writes, such as `a` for
    `a(i) = 0`.
    """
    return str(
        target_node if kind_of(target_node) == "Name" else target_node.items[0]
    ).lower()


class _Lowerer:
    """
    Lowers one entry of a source file, with the helpers that it calls.

    `discover` registers the routines of the file, and `lower_entry` lowers
    one of them.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)

        # Every symbol created so far, in the order of their `id`.
        self.symbols: list[Symbol] = []

        # The routines read so far, by routine key, see `get_routine`.
        self.routines: dict[tuple[str, str], _Routine] = {}

        # For every routine of the file, by routine key: the name of its module
        # as the source writes it, and its syntax node.
        self.routine_nodes: dict[tuple[str, str], tuple[str, Base]] = {}

        # What the names of the file's modules mean in their scopes.
        self.resolver = Resolver(lambda module: None)

        # The syntax node of each module, and the INTEGER constants of each, by
        # its name in lower case.
        self.module_nodes: dict[str, Base] = {}
        self.module_kinds: dict[str, KindScope] = {}

        # The INTEGER constants of the routine being lowered.
        self.active_kinds = KindScope()

        # For every routine key, the key of the routine it is written inside.
        # None for a routine written directly in a module.
        self.parents: dict[tuple[str, str], tuple[str, str] | None] = {}

        # The frames of the routines being lowered, the innermost last.
        # The body of a loop has a frame of its own, see `lower_do_loop`.
        self.active_frames: list[_Frame] = []

        # Elements of private arrays that are read-only while an inlined call
        # runs: passed to a dummy argument without INTENT from a variable the
        # caller may not change.
        self.read_only: set[Symbol] = set()

        # The statements that lowering an expression adds, to come before the
        # statement that holds the expression, see `lower_with_prelude`.
        self.pending: list[Statement] = []

        # The `id` of the syntax node of the assignment target being lowered.
        # None outside a target.
        # An element chosen at run time cannot be a target.
        self.target_node: int | None = None

        # How many calls are inlined and how many private arrays are created.
        self.inline_calls = 0
        self.private_array_groups = 0

        # The value of the iterator of each loop that Scalarization is writing
        # out, in the iteration being lowered.
        # It is a constant, or an expression such as `i - 1 + 2` in the third
        # iteration of `do ii = i - 1, i + 1` inside a loop over `i`.
        self.scalarized_iterator_values: dict[Symbol, int | Expr] = {}

        # How many iterations Scalarization wrote out and how many elements the
        # fixed vectors have, for the limits `SCALARIZED_ELEMENTS` and
        # `_SCALARIZED_TOTAL`.
        self.scalarized_iterations = 0
        self.vector_elements = 0

        # True while the initializer of a PARAMETER is lowered.
        self.constant_initialization = False

        self.requires_numerical_environment = False

    def read_file_line(self, node: Base) -> FileLine:
        """
        Read where a syntax node stands in the source.

        It is the first source line in the node, else that of the nearest node
        it stands in.
        Embedded actions (for example single-line IF assignments/calls) have no
        source lines of their own and take those of the enclosing parser node.
        """
        for candidate in chain(_walk_nodes(node), walk_ancestors(node)):
            first_line = get_first_line(candidate)
            if first_line is not None:
                return FileLine(self.path, first_line)
        return FileLine(self.path)

    def read_location(
        self,
        node: Base,
        inlined_through_chain: tuple[InlinedThroughCall, ...] = (),
    ) -> SourceLocation:
        """
        Read where a syntax node stands, and add the inlined-through chain.

        `inlined_through_chain` holds the calls through which Inlining reached
        the node.
        """
        return SourceLocation(self.read_file_line(node), inlined_through_chain)

    def make_error(
        self,
        message: str,
        node: Base,
        inlined_through_chain: tuple[InlinedThroughCall, ...] = (),
    ) -> CompilationError:
        return CompilationError(
            message, self.read_location(node, inlined_through_chain)
        )

    def discover(self, tree: Base) -> None:
        """
        Register every routine of the modules of a parsed file, and the INTEGER
        constants of each module.
        """
        modules = [
            node for node in list_children(tree) if kind_of(node) == "Module"
        ]
        self.module_nodes = {get_module_name(node): node for node in modules}
        self.resolver = Resolver(self.module_nodes.get)
        constants = ConstantEvaluator(self.resolver)
        for module in modules:
            module_name = get_module_name(module, lower=False)
            self.module_kinds[module_name.lower()] = KindScope(
                constants, (module,)
            )
            for subprogram in list_written_in(module):
                self.register_routine(subprogram, module_name, None)

    def register_routine(
        self,
        node: Base,
        module: str,
        parent: tuple[str, str] | None,
    ) -> None:
        statement = require_header(node)
        name = get_routine_name(statement)
        key = (module.lower(), (parent[1] + "::" if parent else "") + name)
        if key in self.routine_nodes:
            raise self.make_error(f"duplicate routine {name}", statement)

        self.routine_nodes[key] = (module, node)
        self.parents[key] = parent

        for child in list_written_in(node):
            self.register_routine(child, module, key)

    def get_routine(
        self,
        key: tuple[str, str],
        inlined_through_chain: tuple[InlinedThroughCall, ...] = (),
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
                        location.file_line, inlined_through_chain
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

        a pure Routine with the dummy argument `x`, the result `twice`, the
        declarations of `x` and `twice`, and one statement.
        """
        statement = require_header(node)
        name = get_routine_name(statement, lower=False)

        result_name = self.find_result_name(statement)
        prefix = self.read_prefix(statement)

        arguments = tuple(list_dummy_argument_names(statement))
        if len(set(arguments)) != len(arguments):
            raise self.make_error("duplicate dummy argument names", statement)

        # The kind constants that the declarations can use, such as `knd` in
        # `real(knd)`: the routine's own, then those of its parent routine or
        # of its module.
        parent = self.parents[key]
        parent_kinds = (
            self.get_routine(parent).kinds
            if parent
            else self.module_kinds[module.lower()]
        )
        kinds = parent_kinds.enter(node)

        declarations: list[_Declaration] = []
        execution: tuple[Base, ...] = ()
        for child in node.content:
            kind = kind_of(child)
            if kind == "Specification_Part":
                declarations.extend(
                    self.read_specification(child, set(arguments), kinds)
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
                raise self.make_error(
                    f"unsupported subroutine construct {kind}", child
                )

        names = [declaration.name for declaration in declarations]
        if len(set(names)) != len(names):
            raise self.make_error("duplicate declarations", statement)

        undeclared = set(arguments) - set(names)
        if undeclared:
            raise self.make_error(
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
            name,
            module,
            arguments,
            tuple(declarations),
            execution,
            self.read_file_line(statement),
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

        A header with an unsupported suffix is rejected.
        """
        self.check_header_suffix(statement)
        return (
            get_result_name(statement)
            if kind_of(statement) == "Function_Stmt"
            else None
        )

    def check_header_suffix(self, statement: Base) -> None:
        """Reject BIND in a routine header, including `result(y) bind(c)`."""
        if get_header_binding(statement) is not None:
            message = (
                "BIND function suffixes are unsupported"
                if kind_of(statement) == "Function_Stmt"
                else "BIND and other subroutine suffixes are unsupported"
            )
            raise self.make_error(message, statement)

    def read_prefix(self, statement: Base) -> _RoutinePrefix:
        """
        Read the prefix of a routine header into a `_RoutinePrefix`.

        The prefix may hold PURE, RECURSIVE, ELEMENTAL and the intrinsic type
        spec of a function's result.
        Anything else is rejected.
        """
        prefix = get_header_prefix(statement)
        spec = find_result_type_spec(statement)
        result_type = spec if kind_of(spec) == "Intrinsic_Type_Spec" else None

        words = {
            str(value).upper()
            for value in list_children(prefix)
            if value is not result_type
        }
        if words - {"PURE", "RECURSIVE", "ELEMENTAL"}:
            raise self.make_error(
                f"unsupported subroutine prefix {prefix}", statement
            )

        # An ELEMENTAL routine is PURE.
        # A nest calls it with scalars, element by element.
        return _RoutinePrefix(
            pure=bool(words & {"PURE", "ELEMENTAL"}),
            result_type=result_type,
        )

    def build_result_declaration(
        self,
        result_name: str,
        result_type: Base | None,
        kinds: KindScope,
        statement: Base,
    ) -> _Declaration:
        """
        Build the declaration of a function's result from the type spec in its
        header, for a result that the function's body does not declare.

        For `pure real(8) function twice(x)`: a REAL scalar `twice`.
        """
        if result_type is None:
            raise self.make_error(
                "function result requires an explicit scalar declaration",
                statement,
            )

        return _Declaration(
            result_name,
            self.convert_type_spec(
                result_type, kinds, self.read_location(statement)
            ),
            0,
            None,
            self.read_file_line(statement),
            result_name,
        )

    def read_specification(
        self, node: Base, arguments: set[str], kinds: KindScope
    ) -> list[_Declaration]:
        """
        Read the declarations of a routine's specification part, one record
        per variable.

        `arguments` holds the routine's dummy argument names, such as
        `{"a", "x"}`.
        Also accept CONTIGUOUS statements, IMPLICIT NONE and USE of an
        intrinsic module, such as `use iso_fortran_env`.
        """
        # Report an unsupported separate shape statement before treating
        # the CONTIGUOUS entity as a scalar based on its type alone.
        statements: list[Base] = []
        contiguous: set[str] = set()
        for child in node.content:
            kind = kind_of(child)
            if kind == "Type_Declaration_Stmt":
                type_node, attributes, entities = child.items

                # A named INTEGER constant, such as `n` in
                # `integer, parameter :: n = 3`, gets no record: `kinds` holds
                # its value.
                if (
                    kind_of(type_node) == "Intrinsic_Type_Spec"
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
                        raise self.make_error(
                            "dummy arguments cannot be PARAMETER constants",
                            child,
                        )
                    continue

                statements.append(child)
            elif kind == "Contiguous_Stmt":
                contiguous.update(read_attribute_entities(child))
            elif kind == "Use_Stmt" and (
                use := read_use_statement(child)
            ).module in {*INTRINSIC_CONSTANTS, *IEEE_MODULES}:
                if use.nature == "non_intrinsic":
                    raise self.make_error(
                        "non-intrinsic module imports are unsupported", child
                    )
            elif kind == "Implicit_Part":
                for item in child.content:
                    if kind_of(item) == "Comment":
                        continue
                    if kind_of(item) != "Implicit_Stmt" or read_implicit_types(
                        item
                    ):
                        raise self.make_error(
                            "only IMPLICIT NONE is supported", item
                        )
            elif kind != "Comment":
                raise self.make_error(
                    f"unsupported specification statement {kind}: {child}",
                    child,
                )

        scope = _DeclarationScope(arguments, kinds, contiguous)
        return [
            declaration
            for statement in statements
            for declaration in self.read_declaration(statement, scope)
        ]

    def read_declaration(
        self,
        node: Base,
        scope: _DeclarationScope,
    ) -> list[_Declaration]:
        """
        Read one type declaration statement into one record per declared name.

        For `real(8), intent(in) :: a(:), x`: the records of `a`, a REAL array
        of rank 1, and of `x`, a REAL scalar, both of intent `in`.
        """
        type_node, attribute_list, entities = node.items
        dtype = self.convert_type_spec(
            type_node, scope.kinds, self.read_location(node)
        )

        attributes = self.read_declaration_attributes(
            node, dtype, attribute_list
        )

        return [
            self.build_declared_name(node, entity, attributes, scope)
            for entity in entities.items
        ]

    @staticmethod
    def convert_type_spec(
        type_spec: Base, kinds: KindScope, location: SourceLocation
    ) -> ScalarType:
        """
        Convert a Fortran type spec into a scalar type.

        It alone decides which types the compiler supports.
        For example, `integer` gives `ScalarType.INTEGER`, `real` gives
        `ScalarType.REAL32`, and `real(8)` and `double precision` give
        `ScalarType.REAL`.
        Any other type, such as `integer(8)`, `complex` or `type(pair)`, is
        rejected.

        `kinds` resolves a named kind, such as `knd` in `real(knd)`.
        """
        dtype = (
            convert_intrinsic_type_spec(type_spec, kinds, location)
            if kind_of(type_spec) == "Intrinsic_Type_Spec"
            else None
        )
        if dtype is None:
            raise CompilationError(
                "only default INTEGER, LOGICAL, and REAL kinds 4 and 8 are supported",
                location,
            )
        return dtype

    def read_declaration_attributes(
        self, node: Base, dtype: ScalarType, attribute_list: Base | None
    ) -> _DeclarationAttributes:
        """
        Read the attributes of a declaration statement, such as
        `intent(in), dimension(:)` in `real(8), intent(in), dimension(:) :: a`.
        """
        intent: str | None = None
        dimension = None
        contiguous = False
        constant = False
        by_value = False
        for attribute in getattr(attribute_list, "items", ()):
            match kind_of(attribute), str(attribute).upper():
                case "Intent_Attr_Spec", _:
                    if intent is not None:
                        raise self.make_error(
                            "duplicate INTENT attributes", node
                        )

                    intent = read_intent(attribute)
                case "Dimension_Attr_Spec", _:
                    dimension = attribute
                case "Attr_Spec", "CONTIGUOUS":
                    contiguous = True
                case "Attr_Spec", "TARGET":
                    # TARGET lets a Fortran pointer point at the variable.
                    # The compiler supports no pointers, so TARGET changes
                    # nothing.
                    pass
                case "Attr_Spec", "PARAMETER":
                    constant = True
                case "Attr_Spec", "VALUE":
                    by_value = True
                case _:
                    raise self.make_error(
                        f"unsupported declaration attribute {attribute}", node
                    )

        return _DeclarationAttributes(
            dtype=dtype,
            intent=intent,
            dimension=dimension,
            contiguous=contiguous,
            constant=constant,
            by_value=by_value,
        )

    def build_declared_name(
        self,
        node: Base,
        entity: Base,
        attributes: _DeclarationAttributes,
        scope: _DeclarationScope,
    ) -> _Declaration:
        """
        Check one name of a declaration statement and build its record.

        For `x` in `real(8), intent(in) :: a(:), x`: a REAL scalar of intent
        `in`.

        `entity` is the name as declared, with its own shape and initializer
        if it has them, such as `c(2) = (/ 0.5d0, 2.0d0 /)`.
        """
        arguments = scope.arguments
        name_node, entity_dimensions, length, initializer = entity.items
        name = str(name_node).lower()
        if length is not None or (
            initializer is not None and not attributes.constant
        ):
            raise self.make_error(
                "initialized variables, PARAMETER declarations, and character lengths are unsupported",
                node,
            )

        if attributes.dimension is not None and entity_dimensions is not None:
            raise self.make_error(
                f"duplicate array dimensions for {name}", node
            )

        shape = find_entity_shape(entity, attributes.dimension)
        rank = 0
        bounds: tuple[tuple[int, int], ...] = ()
        if shape is not None:
            rank = len(shape.items)
            if attributes.dtype is ScalarType.LOGICAL:
                raise self.make_error("LOGICAL arrays are unsupported", node)

            bounds = self.read_array_bounds(
                node, shape, name, arguments, scope.kinds
            )
        elif attributes.contiguous or name in scope.contiguous:
            raise self.make_error("CONTIGUOUS requires an array", node)

        intent = attributes.intent
        if name in arguments:
            # A dummy argument declared without INTENT, such as `a` in
            # `real(8) :: a(:)`, is read and written if it is an array.
            # A scalar one is only read, and a write to it is an error.
            # This is the policy of direct compilation.
            # Any other pass takes such a scalar for one that a call may
            # change (see `dummies.Passing`).
            if intent is None:
                intent = "inout" if rank else "in"
        elif attributes.intent is not None:
            raise self.make_error(
                f"INTENT is only valid for dummy arguments: {name}", node
            )

        if attributes.constant and (
            name in arguments
            or initializer is None
            or rank
            and (rank != 1 or not bounds)
        ):
            raise self.make_error(
                "PARAMETER declarations require initialized scalars or bounded rank-one vectors",
                node,
            )

        if attributes.by_value and (
            name not in arguments or rank or intent != "in"
        ):
            raise self.make_error(
                "VALUE currently requires a read-only scalar dummy", node
            )

        return _Declaration(
            name=name,
            dtype=attributes.dtype,
            rank=rank,
            intent=intent,
            var_decl_file_line=self.read_file_line(node),
            source_name=str(name_node),
            inferred_intent=name in arguments and attributes.intent is None,
            bounds=bounds,
            initializer=initializer.items[1] if initializer else None,
            constant=attributes.constant,
            by_value=attributes.by_value,
        )

    def read_array_bounds(
        self,
        node: Base,
        shape: Base,
        name: str,
        arguments: set[str],
        kinds: KindScope,
    ) -> tuple[tuple[int, int], ...]:
        """
        Read the lower and upper bound of each axis of a declared array.

        For `w(0:2, 3)`, a private array: `((0, 2), (1, 3))`.
        For `a(:, :)`, a dummy argument of assumed shape: `()`, because its
        bounds are known only when the program runs.
        Only a dummy argument may have an assumed shape.
        """
        if kind_of(shape) == "Explicit_Shape_Spec_List":
            bounds = tuple(
                (
                    1
                    if item.items[0] is None
                    else kinds.evaluate_constant(
                        item.items[0], self.read_location(node)
                    ),
                    kinds.evaluate_constant(
                        item.items[1], self.read_location(node)
                    ),
                )
                for item in shape.items
            )
            if _count_elements(bounds) > SCALARIZED_ELEMENTS:
                raise self.make_error(
                    f"private fixed array exceeds the {SCALARIZED_ELEMENTS}-element scalarization budget",
                    node,
                )
            return bounds

        if kind_of(shape) != "Assumed_Shape_Spec_List" or any(
            value.items != (None, None) for value in shape.items
        ):
            raise self.make_error(
                "arrays require assumed shape ':' or bounded constant explicit shape",
                node,
            )

        if name not in arguments:
            raise self.make_error(f"local arrays are unsupported: {name}", node)
        return ()

    def select_element(
        self, symbol: _PrivateArray, index: Expr, location: SourceLocation
    ) -> Reference:
        """
        Select the element of a one-dimensional private array at an index known
        only when the code runs.

        The statements that select it go to `pending`: they compare the index
        with that of each element and copy the element into a temporary.
        Returns a reference to the temporary.
        For `w(k)` with `real(8) :: w(2)`:

            fort_element_index_7 = k
            if (fort_element_index_7 == 1) then
                fort_element_value_8 = w_0
            else
                fort_element_value_8 = w_1
            end if

        An index outside the bounds, which Fortran leaves undefined, gives the
        last element.
        """
        lower, upper = symbol.bounds[0]
        index_symbol = self.create_temporary(
            ScalarType.INTEGER, location, "fort_element_index"
        )
        value_symbol = self.create_temporary(
            symbol.dtype, location, "fort_element_value"
        )
        self.pending.append(
            Assignment(Reference(index_symbol), index, location)
        )

        # The chain of comparisons is built from its end.
        # The last element needs no comparison: it is what an index that
        # matches no earlier element gives.
        selected = Block(
            (
                Assignment(
                    Reference(value_symbol),
                    Reference(symbol.find_element((upper,), location)),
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
                            make_integer(position),
                        ),
                        Block(
                            (
                                Assignment(
                                    Reference(value_symbol),
                                    Reference(
                                        symbol.find_element(
                                            (position,), location
                                        )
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

    def create_private_array(self, declaration: _Declaration) -> _PrivateArray:
        """
        Create a private array of the declaration's bounds, with a new scalar
        variable per element.

        For `real(8) :: w(3)`, the scalars are named `w_0`, `w_1` and `w_2`.
        """
        group_id = self.private_array_groups
        self.private_array_groups += 1
        elements = tuple(
            self.create_symbol(
                replace(
                    declaration,
                    source_name=f"{declaration.source_name}_{index}",
                    rank=0,
                    intent=None,
                ),
                private_array_origin=PrivateArrayOrigin(
                    group_id, declaration.bounds, index
                ),
            )
            for index in range(_count_elements(declaration.bounds))
        )
        return _PrivateArray(
            declaration.name, declaration.dtype, declaration.bounds, elements
        )

    def create_symbol(
        self,
        declaration: _Declaration,
        dummy_argument: bool = False,
        *,
        private_array_origin: PrivateArrayOrigin | None = None,
    ) -> Symbol:
        """
        Create the symbol of a declared variable.

        `dummy_argument` is True for a dummy argument of the entry.
        `private_array_origin` says which element of which private array the
        symbol is, and is None for any other symbol.
        """
        symbol = Symbol(
            len(self.symbols),
            declaration.source_name,
            declaration.dtype,
            declaration.rank,
            declaration.intent,
            dummy_argument,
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
            ancestors=(),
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
        # An entry is not inlined, so its chain is empty.
        location = SourceLocation(routine.header_file_line, ())

        if routine.result is not None or routine.parent is not None:
            raise CompilationError(
                "entries must be module subroutines", location
            )

        declarations = {
            declaration.name: declaration
            for declaration in routine.declarations
        }
        if any(declarations[name].bounds for name in routine.arguments):
            raise CompilationError(
                "entry arrays must have assumed shape ':' in every dimension",
                location,
            )

        if any(
            not declarations[name].rank and declarations[name].intent != "in"
            for name in routine.arguments
        ):
            raise CompilationError(
                "writable scalar entry dummy arguments are unsupported",
                location,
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
            name: self.create_symbol(declarations[name], dummy_argument=True)
            for name in routine.arguments
        }

    def lower_routine_body(
        self,
        routine: _Routine,
        dummy_argument_bindings: Mapping[str, _Storage],
        ancestors: tuple[str, ...],
        inlined_through_chain: tuple[InlinedThroughCall, ...],
        active_iterators: frozenset[Symbol],
    ) -> Block:
        """
        Lower a routine whose dummy arguments already have storage.

        `dummy_argument_bindings` holds that storage. For a function, it also
        holds the storage of the result variable.

        The routine's own variables get their storage here.
        `ancestors` are the routines that it is inlined into, without itself.
        """
        bindings: dict[str, _Storage] = dict(dummy_argument_bindings)
        declarations = {
            declaration.name: declaration
            for declaration in routine.declarations
        }

        # A routine written inside another one also sees the names of the outer
        # routine, except those that it declares itself.
        if routine.parent is not None:
            host = next(
                (
                    frame
                    for frame in reversed(self.active_frames)
                    if frame.routine.key == routine.parent
                ),
                None,
            )
            if host is None:
                raise CompilationError(
                    "internal helper requires its lexical host activation",
                    SourceLocation(
                        routine.header_file_line, inlined_through_chain
                    ),
                )

            bindings = {**host.bindings, **bindings}
            declarations = {
                **{
                    name: replace(value, intent="in") if routine.pure else value
                    for name, value in host.declarations.items()
                },
                **declarations,
            }

        for declaration in routine.declarations:
            if declaration.name not in dummy_argument_bindings:
                bindings[declaration.name] = self.create_local_storage(
                    declaration
                )

        # The frame holds this dict, not a copy, so it also sees the elements
        # that `lower_initializers` puts in `bindings`.
        frame = _Frame(
            routine,
            bindings,
            declarations,
            (*ancestors, "::".join(routine.key)),
            inlined_through_chain,
            active_iterators,
        )

        previous_kinds = self.active_kinds
        self.active_kinds = routine.kinds
        self.active_frames.append(frame)
        try:
            initializers = self.lower_initializers(frame)
            body = self.lower_statements(routine.execution, frame)
            return Block(tuple(initializers) + body.statements)
        finally:
            self.active_frames.pop()
            self.active_kinds = previous_kinds

    def create_local_storage(self, declaration: _Declaration) -> _Storage:
        """
        Create the storage of a variable that a routine declares itself.

        A constant array has no elements yet, see `lower_initializers`.
        """
        if declaration.constant and declaration.rank:
            return _ConstantArray(
                declaration.name, declaration.dtype, declaration.bounds, ()
            )
        if declaration.bounds:
            return self.create_private_array(declaration)
        return self.create_symbol(declaration)

    def lower_initializers(self, frame: _Frame) -> list[Statement]:
        """
        Lower the initializers in a routine's declarations, top to bottom.

        For a scalar, returns an assignment, after the statements that compute
        its value. They come before the routine's statements.
        For `real(8), parameter :: h = 0.5d0`:

            h = 0.5d0

        For a constant array, returns nothing. It fills the array instead: it
        puts the array with its elements in `frame.bindings`.
        """
        initializers: list[Statement] = []
        for declaration in frame.routine.declarations:
            if declaration.initializer is None:
                continue

            location = SourceLocation(
                declaration.var_decl_file_line, frame.inlined_through_chain
            )

            previous_constant = self.constant_initialization
            self.constant_initialization = declaration.constant
            try:
                value, prelude = self.lower_with_prelude(
                    declaration.initializer, frame.bindings, location
                )
            finally:
                self.constant_initialization = previous_constant
            if declaration.rank:
                frame.bindings[declaration.name] = self.evaluate_constant_array(
                    declaration, value, prelude, frame, location
                )
                continue
            if isinstance(value, _FixedVector):
                raise CompilationError(
                    "scalar PARAMETER initializer requires a scalar expression",
                    location,
                )

            # Only a PARAMETER has an initializer, and a scalar one is a
            # symbol (see `create_local_storage`).
            symbol = frame.bindings[declaration.name]
            assert isinstance(symbol, Symbol)
            initializers.extend(prelude)
            initializers.append(Assignment(Reference(symbol), value, location))
        return initializers

    def evaluate_constant_array(
        self,
        declaration: _Declaration,
        value: _Value,
        prelude: tuple[Statement, ...],
        frame: _Frame,
        location: SourceLocation,
    ) -> _ConstantArray:
        """
        Fill one constant array with the elements of its initializer.

        For `real(8), parameter :: c(2) = (/ 0.5d0, 2.0d0 /)`, they are `0.5d0`
        and `2.0d0`.
        For `real(8), parameter :: c(2) = 0.5d0`, both are `0.5d0`.

        The initializer can use a constant array that is declared above this
        one, because `frame.bindings` already holds its elements.
        """
        bindings = frame.bindings
        constant = bindings[declaration.name]
        assert isinstance(constant, _ConstantArray)
        count = _compute_extents(declaration.bounds)[0]
        values = (
            value.elements
            if isinstance(value, _FixedVector)
            else (value,) * count
        )
        if len(values) != count:
            raise CompilationError(
                "PARAMETER vector initializer extent differs from its declaration",
                location,
            )

        # The only variables that an element may use are scalar constants, such
        # as `h` in `real(8), parameter :: c(2) = (/ h, 2 * h /)`.
        constant_symbols = {
            bindings[name]
            for name, item in frame.declarations.items()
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
                location,
            )

        logical_conversion_error_message = "constant initialization requires compatible logical or numeric types"
        return replace(
            constant,
            elements=tuple(
                self.convert(
                    expression,
                    declaration.dtype,
                    logical_conversion_error_message,
                    location,
                )
                for expression in values
            ),
        )

    def lower_with_prelude(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> tuple[_Value, tuple[Statement, ...]]:
        """
        Lower an expression, with the statements that must come before it.

        Returns the value of the expression and those statements, such as the
        statements of a helper function that the expression calls.
        They go right before the statement that holds the expression, so that
        the helper's work is done exactly where the expression is evaluated.
        """
        previous = self.pending
        self.pending = []
        try:
            expression = self.lower_checked_expression(node, bindings, location)
            return expression, tuple(self.pending)
        finally:
            self.pending = previous

    def store_in_temporary(
        self,
        value: Expr,
        dtype: ScalarType,
        location: SourceLocation,
        prefix: str,
        statements: list[Statement],
    ) -> Reference:
        """
        Store a value in a new temporary, to read in the value's place.

        The assignment to the temporary is added to `statements`.
        The temporary has the type `dtype` and a name that starts with
        `prefix`, such as `fort_snapshot_7`.
        Returns a reference to it.
        """
        symbol = self.create_temporary(dtype, location, prefix)
        statements.append(Assignment(Reference(symbol), value, location))
        return Reference(symbol)

    def lower_statements(self, nodes: Sequence[Base], frame: _Frame) -> Block:
        """Lower a list of statements, each with the method for its kind."""
        statements: list[Statement] = []
        for node in nodes:
            kind = kind_of(node)
            if kind in {"Comment", "Continue_Stmt"}:
                continue

            location = self.read_location(node, frame.inlined_through_chain)
            lowered: Sequence[Statement]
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

    def lower_selected_element_assignment(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement] | None:
        """
        Lower an assignment to an element of a one-dimensional private array at
        an index known only when the code runs.

        Returns None for any other assignment.
        The array has at most `_SELECTED_ELEMENTS` elements.
        Each element is assigned where the index is its own.
        An index outside the bounds, which Fortran leaves undefined, assigns
        none.
        For `w(k) = x` with `real(8) :: w(2)`:

            fort_element_index_7 = k
            fort_element_value_8 = x
            if (fort_element_index_7 == 1) w_0 = fort_element_value_8
            if (fort_element_index_7 == 2) w_1 = fort_element_value_8
        """
        target_node, _, value_node = node.items
        if kind_of(target_node) != "Part_Ref":
            return None

        symbol = frame.bindings.get(str(target_node.items[0]).lower())
        subscripts = target_node.items[1].items
        if (
            not isinstance(symbol, _PrivateArray)
            or symbol.rank != 1
            or len(subscripts) != 1
            or kind_of(subscripts[0]) == "Subscript_Triplet"
            or symbol.bounds[0][1] - symbol.bounds[0][0] >= _SELECTED_ELEMENTS
        ):
            return None

        subscript, prelude = self.lower_with_prelude(
            subscripts[0], frame.bindings, location
        )
        index = self.require_scalar(
            subscript,
            ScalarType.INTEGER,
            "array subscripts must be INTEGER expressions",
            location,
        )
        if self.evaluate_subscript(index, location) is not None:
            return None

        name = str(target_node.items[0]).lower()
        if frame.declarations[name].read_only:
            raise CompilationError(
                f"cannot write INTENT(IN) variable {name}", location
            )

        value, value_prelude = self.lower_with_prelude(
            value_node, frame.bindings, location
        )
        if isinstance(value, _FixedVector):
            raise CompilationError(
                "scalar assignment requires a scalar expression", location
            )

        if (symbol.dtype is ScalarType.LOGICAL) != (
            self.infer_dtype(value) is ScalarType.LOGICAL
        ):
            raise CompilationError(
                "assignment requires compatible logical or numeric types",
                location,
            )

        statements: list[Statement] = [*prelude, *value_prelude]
        chosen = self.store_in_temporary(
            index,
            ScalarType.INTEGER,
            location,
            "fort_element_index",
            statements,
        )
        assigned = self.store_in_temporary(
            value, symbol.dtype, location, "fort_element_value", statements
        )

        # One IF per element, which assigns it where the index is its own.
        lower, upper = symbol.bounds[0]
        statements.extend(
            If(
                Binary("==", chosen, make_integer(position)),
                Block(
                    (
                        Assignment(
                            Reference(
                                symbol.find_element((position,), location)
                            ),
                            assigned,
                            location,
                        ),
                    )
                ),
                Block(()),
                location,
            )
            for position in range(lower, upper + 1)
        )
        return statements

    def lower_assignment(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement]:
        """
        Lower an assignment, such as `a(i) = f(x)`.

        Statements that compute the two sides come first, such as those of the
        helper `f`.
        """
        indexed = self.lower_selected_element_assignment(node, frame, location)
        if indexed is not None:
            return indexed

        target_node, _, value_node = node.items

        # fparser reads `f(x) = 1` for a Helper function `f` as an array
        # element, and lowering the left side would inline `f`.
        name = _read_target_name(target_node)
        if name not in frame.declarations:
            raise CompilationError(
                f"unknown or undeclared variable {name}", location
            )

        self.target_node = id(target_node)
        try:
            target, target_prelude = self.lower_with_prelude(
                target_node, frame.bindings, location
            )
        finally:
            self.target_node = None

        targets = (
            target.elements if isinstance(target, _FixedVector) else (target,)
        )
        if not _are_assignable(targets):
            raise CompilationError(
                "assignment targets must be scalar variables or array elements",
                location,
            )

        self.check_targets_writable(target_node, targets, frame, location)

        value, value_prelude = self.lower_with_prelude(
            value_node, frame.bindings, location
        )
        if (self.infer_dtype(target) is ScalarType.LOGICAL) != (
            self.infer_dtype(value) is ScalarType.LOGICAL
        ):
            raise CompilationError(
                "assignment requires compatible logical or numeric types",
                location,
            )

        statements: list[Statement] = [*target_prelude, *value_prelude]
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
        name = _read_target_name(target_node)
        if frame.declarations[name].read_only or any(
            item.symbol.intent == "in" or item.symbol in self.read_only
            for item in targets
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
        if isinstance(value, _FixedVector):
            if len(targets) != len(value.elements):
                raise CompilationError(
                    "array assignment vector extents differ", location
                )

            # Fortran computes the whole right side before it changes the left.
            # Without the temporaries, `w(2:3) = w(1:2)` would change `w(2)`
            # before reading it.
            saved = [
                self.store_in_temporary(
                    expression, dtype, location, "fort_snapshot", statements
                )
                for expression in value.elements
            ]
        else:
            saved = [
                self.store_in_temporary(
                    value, dtype, location, "fort_broadcast", statements
                )
            ] * len(targets)

        statements.extend(
            Assignment(target, expression, location)
            for target, expression in zip(targets, saved, strict=True)
        )
        return statements

    def lower_if_statement(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> list[Statement]:
        """Lower a one-line IF, such as `if (x > 0) y = x`."""
        value, prelude = self.lower_with_prelude(
            node.items[0], frame.bindings, location
        )
        then_body = self.lower_statements((node.items[1],), frame)
        condition = self.require_scalar(
            value, ScalarType.LOGICAL, "IF condition must be LOGICAL", location
        )
        return [*prelude, If(condition, then_body, Block(()), location)]

    def lower_if_construct(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> tuple[Statement, ...]:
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
        branch_nodes = list(node.content)
        while kind_of(branch_nodes[0]) == "Comment":
            branch_nodes.pop(0)

        # Lower the statements of each branch.
        # A header is the line that starts a branch, such as `else if (q) then`.
        branches: list[tuple[Base, Block]] = []
        children: list[Base] = []
        header = branch_nodes[0]
        for child in branch_nodes[1:]:
            if kind_of(child) in {"Else_If_Stmt", "Else_Stmt", "End_If_Stmt"}:
                branches.append(
                    (header, self.lower_statements(tuple(children), frame))
                )
                header, children = child, []
            else:
                children.append(child)

        # Nest the branches, the last one first,
        # because each IF holds the branches after it.
        # So the temporaries of a later condition are numbered before those of
        # an earlier one.
        else_body = Block(())
        for header, branch_body in reversed(branches):
            if kind_of(header) == "Else_Stmt":
                else_body = branch_body
            else:
                branch_location = self.read_location(
                    header, frame.inlined_through_chain
                )
                value, prelude = self.lower_with_prelude(
                    header.items[0], frame.bindings, branch_location
                )
                condition = self.require_scalar(
                    value,
                    ScalarType.LOGICAL,
                    "IF condition must be LOGICAL",
                    branch_location,
                )
                else_body = Block(
                    prelude
                    + (If(condition, branch_body, else_body, branch_location),)
                )
        return else_body.statements

    def lower_do_loop(self, node: Base, frame: _Frame) -> list[Statement]:
        """
        Lower a DO loop, such as `do i = 1, n`.

        It becomes one `Loop`, or one copy of its body per iteration when it
        indexes a private or constant array, see `lower_scalarized_loop`.
        """
        loop_nodes = [
            child for child in node.content if kind_of(child) != "Comment"
        ]

        # The lines `do i = 1, n` and `end do` are not part of the body.
        header, body_nodes = loop_nodes[0], tuple(loop_nodes[1:-1])
        location = self.read_location(header, frame.inlined_through_chain)

        # Reject the other forms of DO, such as `do while (x > 0)`.
        control = header.items[1]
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

        lower, prelude = self.lower_with_prelude(
            ranges[0], frame.bindings, location
        )
        statements.extend(prelude)
        upper, prelude = self.lower_with_prelude(
            ranges[1], frame.bindings, location
        )
        statements.extend(prelude)
        lower, upper = (
            self.require_scalar(
                value,
                ScalarType.INTEGER,
                "loop bounds must be INTEGER expressions",
                location,
            )
            for value in (lower, upper)
        )

        # Inside the body, the iterator is active, so the body cannot change it.
        body_frame = frame.make_body_frame(iterator)

        # A function reference in the body takes the last frame of
        # `active_frames`, so that frame must also have the iterator.
        self.active_frames.append(body_frame)
        try:
            if _indexes_bounded_array(
                body_nodes, str(iterator_node).lower(), frame.bindings
            ):
                values = self.list_iterator_values(
                    lower, upper, step, frame, location
                )
                statements.extend(
                    self.lower_scalarized_loop(
                        iterator, values, body_nodes, body_frame, location
                    )
                )
            else:
                body = self.lower_statements(body_nodes, body_frame)
                statements.append(
                    Loop(iterator, lower, upper, body, location, step)
                )
        finally:
            self.active_frames.pop()
        return statements

    def resolve_iterator(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> Symbol:
        """
        Find the variable that a DO loop counts with.

        For `do i = 1, n`, it is `i`.

        It must be an INTEGER scalar that the routine may change and that no
        loop around this one counts with.
        """
        iterator = self.lookup(node, frame.bindings, location)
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
            or frame.declarations[str(node).lower()].intent == "in"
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
        value, prelude = self.lower_with_prelude(
            step_node, frame.bindings, location
        )
        step = self.require_scalar(
            value,
            ScalarType.INTEGER,
            "loop strides must be INTEGER expressions",
            location,
        )
        if evaluate_integer(step, location) == 0:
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
        List the values that the iterator takes in a loop that Scalarization
        writes out.

        For `do k = 1, 3`: 1, 2 and 3, and 4 after the loop.

        For `do ii = i - 1, i + 1` inside a loop over `i`:
        `i - 1`, `i - 1 + 1` and `i - 1 + 2`, and `i - 1 + 3` after the loop.

        The iterations count towards the limit on all iterations that
        Scalarization writes out for the entry.
        `step` is 1 where the DO statement writes none.
        `frame` is the one outside the loop.
        """
        start = evaluate_integer(lower, location)
        stop = evaluate_integer(upper, location)
        stride = (
            step if isinstance(step, int) else evaluate_integer(step, location)
        )

        # The bounds of a loop such as `do ii = i - 1, i + 1` are not constants,
        # but the number of its iterations is, because `i` is in both bounds.
        # Then `start` and `stop` are the distances from `i`: -1 and 1.
        is_relative = False
        if (start is None or stop is None) and stride:
            lower_terms, lower_offset = self.collect_integer_terms(
                lower, location
            )
            upper_terms, upper_offset = self.collect_integer_terms(
                upper, location
            )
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

        if start is None or stop is None or stride is None:
            raise CompilationError(
                "private array indexing loops require bounded constant ranges",
                location,
            )

        trip_count = max(0, (stop - start) // stride + 1)
        if self.scalarized_iterations + trip_count > SCALARIZED_ELEMENTS:
            raise CompilationError(
                f"private array indexing loop exceeds the {SCALARIZED_ELEMENTS}-iteration unrolling budget",
                location,
            )

        self.scalarized_iterations += trip_count

        # Raises an error when the value after the loop does not fit an INTEGER.
        # For `do ii = i - 1, i + 1`, it checks only the distance from `i`.
        parse_integer_literal(str(start + trip_count * stride), location)

        values: list[int | Expr] = []
        for ordinal in range(trip_count + 1):
            distance = ordinal * stride
            if not is_relative:
                values.append(start + distance)
            elif ordinal == 0:
                values.append(lower)
            else:
                values.append(Binary("+", lower, make_integer(distance)))
        return _IteratorValues(iterations=values[:-1], after_loop=values[-1])

    def lower_scalarized_loop(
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
        previous_values = dict(self.scalarized_iterator_values)
        try:
            for value in values.iterations:
                statements.append(
                    Assignment(
                        Reference(iterator),
                        _convert_to_expression(value),
                        location,
                    )
                )

                # While the body is lowered, the iterator stands for `value`.
                self.scalarized_iterator_values[iterator] = value
                statements.extend(
                    self.lower_statements(body_nodes, body_frame).statements
                )
        finally:
            self.scalarized_iterator_values = previous_values

        statements.append(
            Assignment(
                Reference(iterator),
                _convert_to_expression(values.after_loop),
                location,
            )
        )
        return statements

    def lower_call_statement(
        self, node: Base, frame: _Frame, location: SourceLocation
    ) -> tuple[Statement, ...]:
        """Lower a CALL, such as `call bump(x)`, to the helper's statements."""
        name_node, argument_list = node.items
        if kind_of(name_node) != "Name":
            raise CompilationError(
                "only direct calls to module subroutines are supported",
                location,
            )

        callee = self.find_callee(str(name_node), frame.routine, location)
        if callee.result is not None:
            raise CompilationError("function used as a subroutine", location)

        block, _ = self.inline_call(callee, argument_list, frame, location)
        return block.statements

    def find_callee_key(
        self, name: str, routine: _Routine
    ) -> tuple[str, str] | None:
        """
        Find the routine key of the routine that `routine` calls by `name`.

        For `call scale(x)` in the routine `outer` of the module `flow`, it is
        `(flow, outer::scale)` if `scale` is written inside `outer`, and
        `(flow, scale)` if it is written directly in the module.

        It is `None` if `name` means no routine of the module there, or may
        mean another one, as a generic name may.
        """
        module, name = routine.module.lower(), name.lower()

        # The routine and the routines around it, by their syntax nodes.
        keys: dict[int, tuple[str, str]] = {}
        chain: list[Base] = []
        scope: tuple[str, str] | None = routine.key
        while scope is not None:
            _, node = self.routine_nodes[scope]
            keys[id(node)] = scope
            chain.append(node)
            scope = self.parents[scope]
        chain.append(self.module_nodes[module])

        found = self.resolver.find_meaning(chain, name)
        if (
            not isinstance(found, Declared)
            or found.module is not None
            or self.resolver.is_generic(found)
        ):
            return None

        # A function names its own result.
        holder = keys.get(id(found.node))
        if (
            holder is not None
            and get_routine_name(require_header(self.routine_nodes[holder][1]))
            == found.name
        ):
            return holder

        key = (module, f"{holder[1]}::{found.name}" if holder else found.name)
        return key if key in self.routine_nodes else None

    def find_callee(
        self, name: str, routine: _Routine, location: SourceLocation
    ) -> _Routine:
        """
        Find the routine that `routine` calls by `name` at `location`.

        Raises an error if it can call no routine of the module by that name.
        """
        inlined_through_chain = (
            *location.inlined_through_chain,
            InlinedThroughCall(routine.name, location.file_line, name),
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
        # Inlining a routine into itself would never end.
        if "::".join(callee.key) in frame.ancestors:
            raise CompilationError(
                f"recursive kernel call to {callee.name} is unsupported",
                location,
            )

        inlined_through_chain = (
            *frame.inlined_through_chain,
            InlinedThroughCall(
                frame.routine.name, location.file_line, callee.name
            ),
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

        actual_nodes = self.order_actual_arguments(
            callee, argument_list, location
        )
        if (
            self.active_frames
            and self.active_frames[-1].routine.pure
            and not callee.pure
        ):
            raise CompilationError(
                f"PURE routine cannot call non-pure helper {callee.name}",
                location,
            )

        call = _Call(
            callee,
            frame,
            location,
            inlined_through_chain,
            {
                declaration.name: declaration
                for declaration in callee.declarations
            },
        )
        for dummy_name, actual_node in zip(
            callee.arguments, actual_nodes, strict=True
        ):
            self.bind_argument(call, dummy_name, actual_node)

        # Only the arguments of a PURE helper are checked.
        if callee.pure:
            self.check_writable_storage_disjoint(call)

        if callee.result is not None:
            call.actuals[callee.result] = self.create_function_result(call)

        self.save_copy_back_subscripts(call)

        # The helper's statements may not change the elements in
        # `call.read_only`.
        # Those that were not read-only before are writable again afterwards.
        read_only = call.read_only - self.read_only
        self.read_only |= read_only
        try:
            body = self.lower_routine_body(
                callee,
                call.actuals,
                frame.ancestors,
                inlined_through_chain,
                frame.active_iterators,
            )
        finally:
            self.read_only -= read_only

        self.check_outputs_defined(call, body)

        back = tuple(
            Assignment(element, Reference(copy), location)
            for element, copy in call.copy_backs
        )
        result = (
            call.actuals.get(callee.result)
            if callee.result is not None
            else None
        )
        return Block(tuple(call.prelude) + body.statements + back), result

    @staticmethod
    def check_writable_storage_disjoint(call: _Call) -> None:
        """
        Check that no two arguments share storage that the helper may change.

        For `call swap(x, x)`, where `swap` changes both of its dummy
        arguments, both would stand for the same variable `x`.
        Fortran does not allow that.
        """
        for index, symbols in enumerate(call.storage):
            if symbols & call.writable and any(
                symbols & other for other in call.storage[index + 1 :]
            ):
                raise CompilationError(
                    "pure helper arguments have overlapping writable storage",
                    call.location,
                )

    @staticmethod
    def order_actual_arguments(
        callee: _Routine, argument_list: Base | None, location: SourceLocation
    ) -> tuple[Base, ...]:
        """
        Order the actual arguments of a call by the helper's header.

        Each takes the place of its dummy argument.
        For the helper `subroutine scale(v, x)`, both `call scale(w, x=a(i))`
        and `call scale(x=a(i), v=w)` give `w` and `a(i)`.

        Keyword arguments must come after the positional ones, and every dummy
        argument must get exactly one actual argument.
        """
        actual_nodes = list_children(argument_list)

        try:
            ordered = pair_arguments(
                callee.arguments, actual_nodes
            ).require_matched()
        except MisplacedArgument as error:
            raise CompilationError(
                error.describe(callee.name), location
            ) from error

        if len(ordered) != len(callee.arguments):
            raise CompilationError(
                f"call to {callee.name} has the wrong number of arguments",
                location,
            )
        return tuple(ordered[name] for name in callee.arguments)

    def bind_argument(
        self, call: _Call, dummy_name: str, actual_node: Base
    ) -> None:
        """
        Bind one dummy argument of the helper to its actual argument.

        `actual_node` is the actual argument as written.
        The kind of the actual argument decides which method binds it:
        - `bind_private_array_copy`: an array expression, such as
          `(/ x, y /)`, for an INTENT(IN) dummy array of constant bounds, or
          an array section for one that a PURE helper may change
        - `fit_array_to_dummy`: an array passed whole, such as `w`
        - `bind_copy_back`: an array element, such as `a(i)`, for a scalar
          dummy argument that a PURE helper may change
        - `bind_value`: any other expression, such as `a(i) + 1`, for a scalar
          dummy argument
        A scalar variable passed whole is bound to itself.
        """
        callee, location, bindings = (
            call.callee,
            call.location,
            call.frame.bindings,
        )
        dummy = call.dummy_declarations[dummy_name]
        if (
            not dummy.rank
            and dummy.intent in {"out", "inout"}
            and not callee.pure
        ):
            raise CompilationError(
                "writable scalar helper arguments require a PURE numerical closure",
                SourceLocation(
                    dummy.var_decl_file_line, call.inlined_through_chain
                ),
            )

        name = (
            str(actual_node).lower() if kind_of(actual_node) == "Name" else None
        )
        actual = bindings.get(name) if name is not None else None
        if name is None and not callee.pure:
            raise CompilationError(
                "call arguments must be positional whole variables for non-pure helpers",
                location,
            )

        section = (
            dummy.intent in {"out", "inout"}
            and callee.pure
            and kind_of(actual_node) == "Part_Ref"
        )
        if (
            dummy.rank
            and actual is None
            and dummy.bounds
            and (dummy.intent == "in" or section)
        ):
            actual = self.bind_private_array_copy(
                call, dummy_name, actual_node, section
            )
        if dummy.rank:
            actual = self.fit_array_to_dummy(call, dummy_name, actual)
        elif (
            (actual is None or actual.rank)
            and dummy.intent in {"out", "inout"}
            and kind_of(actual_node) == "Part_Ref"
            and callee.pure
        ):
            actual = self.bind_copy_back(call, dummy_name, actual_node)
        elif actual is None or actual.rank:
            actual = self.bind_value(call, dummy_name, actual_node)

        if actual.rank != dummy.rank or actual.dtype != dummy.dtype:
            raise call.make_mismatch_error(dummy_name)

        symbols = (
            set(actual.elements)
            if isinstance(actual, _PrivateArray)
            else {
                value.symbol
                for expression in actual.elements
                for value in walk_expr(expression)
                if isinstance(value, Reference)
            }
            if isinstance(actual, _ConstantArray)
            else {actual}
        )
        actual_declaration = (
            call.frame.declarations.get(name) if name is not None else None
        )
        actual_readonly = (
            isinstance(actual, _ConstantArray)
            or (actual_declaration is not None and actual_declaration.read_only)
            or any(
                symbol.intent == "in" or symbol in call.frame.active_iterators
                for symbol in symbols
            )
        )

        modifies = (
            dummy.intent in {"out", "inout"} and not dummy.inferred_intent
        )
        if modifies:
            if actual_readonly:
                raise call.make_aliasing_error(dummy_name)

            if not dummy.rank and (
                not callee.pure or any(symbol.parameter for symbol in symbols)
            ):
                raise CompilationError(
                    "writable scalar helper arguments require pure calls and private storage",
                    location,
                )

            call.writable.update(symbols)
        elif (
            dummy.inferred_intent
            and actual_readonly
            and isinstance(actual, _PrivateArray)
        ):
            call.read_only.update(actual.elements)

        call.storage.append(symbols)
        call.actuals[dummy_name] = actual

    def bind_private_array_copy(
        self, call: _Call, dummy_name: str, actual_node: Base, section: bool
    ) -> _PrivateArray:
        """
        Bind an array expression to a new private array.

        The dummy argument is an array of constant bounds.
        The values go into a new private array of the dummy's shape before the
        helper's statements.
        For `call show((/ x, 2 * x /))`, where `show` has the dummy argument
        `v(2)`:

            v_0 = x
            v_1 = 2 * x

        With `section`, the expression is an array section, such as `a(1:2)`,
        for a dummy argument that the helper may change.
        Then each element of the copy also goes back by Copy-back, as in
        `bind_copy_back`.
        """
        location, dummy = call.location, call.dummy_declarations[dummy_name]
        value, prefix = self.lower_with_prelude(
            actual_node, call.frame.bindings, location
        )
        copy = self.create_private_array(replace(dummy, intent=None))
        if (
            not isinstance(value, _FixedVector)
            or len(value.elements) != len(copy.elements)
            or value.dtype is not dummy.dtype
        ):
            raise call.make_mismatch_error(dummy_name, "type or shape")

        call.prelude.extend(prefix)
        if section:
            elements = [
                item for item in value.elements if isinstance(item, ArrayAccess)
            ]
            if len(elements) != len(value.elements) or call.is_unwritable(
                actual_node, elements
            ):
                raise call.make_aliasing_error(dummy_name)

            call.copy_backs.extend(zip(elements, copy.elements, strict=True))
        if dummy.intent != "out":
            call.prelude.extend(
                Assignment(Reference(element), item, location)
                for element, item in zip(
                    copy.elements, value.elements, strict=True
                )
            )
        return copy

    @staticmethod
    def fit_array_to_dummy(
        call: _Call, dummy_name: str, actual: _Storage | None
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
        location, dummy = call.location, call.dummy_declarations[dummy_name]
        if actual is None or not actual.rank:
            if actual is not None:
                raise call.make_mismatch_error(dummy_name)

            raise CompilationError(
                "array call arguments must be positional whole variables",
                location,
            )

        if dummy.bounds:
            if not isinstance(actual, _BoundedArray):
                raise CompilationError(
                    "explicit-shape numerical helpers require private fixed arrays",
                    location,
                )

            if _compute_extents(dummy.bounds) != _compute_extents(
                actual.bounds
            ):
                raise CompilationError(
                    "private array helper shape mismatch", location
                )
            return replace(actual, bounds=dummy.bounds)
        if isinstance(actual, _BoundedArray):
            return replace(
                actual,
                bounds=tuple(
                    (1, extent) for extent in _compute_extents(actual.bounds)
                ),
            )
        return actual

    def bind_copy_back(
        self, call: _Call, dummy_name: str, actual_node: Base
    ) -> Symbol:
        """
        Bind an array element by Copy-back.

        The dummy argument is a scalar that a PURE helper may change.
        The helper works on a new scalar copy.
        After the helper's statements, the copy goes back to the element it
        came from.
        For `call bump(a(i))`, where `bump` has the INTENT(INOUT) dummy
        argument `x`:

            x = a(i)
            x = x + 1
            a(i) = x

        The first line is only there for INTENT(INOUT), and the second is the
        helper's statement.
        A conforming call cannot reach the element by another way while the
        copy is changed.
        """
        location, dummy = call.location, call.dummy_declarations[dummy_name]
        element, element_prelude = self.lower_with_prelude(
            actual_node, call.frame.bindings, location
        )
        if not isinstance(element, ArrayAccess) or call.is_unwritable(
            actual_node, (element,)
        ):
            raise call.make_aliasing_error(dummy_name)

        if self.infer_dtype(element) is not dummy.dtype:
            raise call.make_mismatch_error(dummy_name)

        call.prelude.extend(element_prelude)
        actual = self.create_symbol(replace(dummy, intent=None, rank=0))
        if dummy.intent == "inout":
            call.prelude.append(
                Assignment(Reference(actual), element, location)
            )
        call.copy_backs.append((element, actual))
        return actual

    def bind_value(
        self, call: _Call, dummy_name: str, actual_node: Base
    ) -> Symbol:
        """
        Bind the value of an expression to a scalar INTENT(IN) dummy argument.

        The value goes into a new scalar before the helper's statements.
        For `twice(a(i) + 1)`, where `twice` has the dummy argument `y`:

            y = a(i) + 1
        """
        location, dummy = call.location, call.dummy_declarations[dummy_name]
        if dummy.intent != "in":
            raise CompilationError(
                "writable scalar helper arguments require private whole variables",
                location,
            )

        value, prefix = self.lower_with_prelude(
            actual_node, call.frame.bindings, location
        )
        if isinstance(value, _FixedVector):
            raise CompilationError(
                "scalar helper argument requires a scalar expression", location
            )

        call.prelude.extend(prefix)
        actual = self.create_symbol(replace(dummy, intent=None, rank=0))
        call.prelude.append(Assignment(Reference(actual), value, location))
        if self.infer_dtype(value) is not dummy.dtype:
            raise call.make_mismatch_error(dummy_name)
        return actual

    def create_function_result(self, call: _Call) -> _Storage:
        """
        Create the result variable of a function helper.

        It is a new scalar, or a new private array for a result of constant
        bounds.
        For `y = twice(x)`, the helper's statements assign the new variable
        `twice`, and `y = twice` comes after them.

        A function helper must be PURE, and each of its dummy arguments
        INTENT(IN).
        """
        callee, location = call.callee, call.location
        if not callee.pure:
            raise CompilationError(
                "numerical helper functions must be PURE", location
            )

        if any(
            call.dummy_declarations[name].intent != "in"
            for name in callee.arguments
        ):
            raise CompilationError(
                "pure numerical function arguments must have INTENT(IN)",
                location,
            )

        # Only a function helper has a result.
        assert callee.result is not None
        declaration = call.dummy_declarations[callee.result]
        if declaration.rank and not declaration.bounds:
            raise CompilationError(
                "numerical helper function results must be scalars or fixed arrays",
                location,
            )
        return (
            self.create_private_array(replace(declaration, intent=None))
            if declaration.rank
            else self.create_symbol(replace(declaration, intent=None))
        )

    def save_copy_back_subscripts(self, call: _Call) -> None:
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
        changing = call.writable | {
            element.symbol for element, _copy in call.copy_backs
        }
        for position, (element, copy) in enumerate(call.copy_backs):
            # No other argument passes the element's array.
            if any(element.symbol in symbols for symbols in call.storage):
                raise CompilationError(
                    f"an element passed to {call.callee.name} may not be the same one after the call",
                    call.location,
                )

            # What the call, or a copy going back before this one, changes may
            # select another element after the call: the copy goes back to the
            # element the call was given, whose subscripts are taken before it.
            if {
                value.symbol
                for index in element.indices
                for value in walk_expr(index)
                if isinstance(value, (Reference, ArrayAccess))
            } & changing:
                indices = tuple(
                    index
                    if isinstance(index, Literal)
                    else self.store_in_temporary(
                        index,
                        ScalarType.INTEGER,
                        call.location,
                        "fort_idx",
                        call.prelude,
                    )
                    for index in element.indices
                )
                call.copy_backs[position] = (
                    replace(element, indices=indices),
                    copy,
                )

    def check_outputs_defined(self, call: _Call, body: Block) -> None:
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
        for dummy_name, actual in call.actuals.items():
            if (
                call.dummy_declarations[dummy_name].intent == "out"
                or dummy_name == call.callee.result
            ):
                output_symbols.update(
                    actual.elements
                    if isinstance(actual, _PrivateArray)
                    else (actual,)
                    if isinstance(actual, Symbol) and not actual.rank
                    else ()
                )
        if output_symbols:
            defined = validate_block(
                body,
                set(self.symbols) - output_symbols,
                call.frame.active_iterators,
            )
            if not output_symbols <= defined:
                raise CompilationError(
                    "private INTENT(OUT) helper results require complete ordered definitions",
                    call.location,
                )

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

    def lower_checked_expression(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower an expression, and check every INTEGER constant in it.

        It rejects, for example, an INTEGER literal too large for the INTEGER
        kind, or an INTEGER division by the constant zero.
        """
        expression = self.lower_expression(node, bindings, location)
        for value in (
            expression.elements
            if isinstance(expression, _FixedVector)
            else (expression,)
        ):
            evaluate_integer(value, location)
        return expression

    def create_temporary(
        self, dtype: ScalarType, location: SourceLocation, prefix: str
    ) -> Symbol:
        name = prefix + "_" + str(len(self.symbols))
        return self.create_symbol(
            _Declaration(name, dtype, 0, None, location.file_line, name)
        )

    def make_fixed_vector(
        self,
        dtype: ScalarType,
        elements: Iterable[Expr],
        location: SourceLocation,
    ) -> _FixedVector:
        """
        Make a fixed vector of the elements, which count towards the limits on
        the elements of fixed vectors.
        """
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
        # new vector arithmetic, conversions or assignments.
        # Address metadata alone (for example SIZE of a real array) is not a
        # floating value.
        if (
            dtype in REAL_TYPES
            or any(self.has_floating_value(value) for value in elements)
            or self.has_floating_work(self.pending)
        ):
            self.requires_numerical_environment = True
        return _FixedVector(dtype, elements)

    @staticmethod
    def has_floating_value(expression: Expr) -> bool:
        return any(
            (
                isinstance(item, (Literal, IntrinsicCall))
                and item.dtype in REAL_TYPES
            )
            or (
                isinstance(item, (Reference, ArrayAccess))
                and item.symbol.dtype in REAL_TYPES
            )
            for item in walk_expr(expression)
        )

    def has_floating_work(self, statements: Iterable[Statement]) -> bool:
        """
        Tell whether the statements, or those in their blocks, read or define a
        REAL value.
        """
        for statement in walk_statements(Block(tuple(statements))):
            defined = (
                (statement.target,) if isinstance(statement, Assignment) else ()
            )
            if any(
                self.has_floating_value(expression)
                for expression in (*list_read_expressions(statement), *defined)
            ):
                return True
        return False

    def convert(
        self,
        expression: Expr,
        dtype: ScalarType,
        logical_conversion_error_message: str,
        location: SourceLocation,
    ) -> Expr:
        """
        Convert `expression` to `dtype`.

        For `1` and REAL32: `real(1, 4)`.
        `logical_conversion_error_message` is for a conversion between LOGICAL
        and a number, which Fortran does not have.
        """
        source = self.infer_dtype(expression)
        if source is dtype:
            return expression
        if ScalarType.LOGICAL in {source, dtype}:
            raise CompilationError(logical_conversion_error_message, location)

        return make_conversion(expression, source, dtype)

    def apply_elementwise(
        self,
        arguments: Sequence[_Value],
        operation: Callable[..., Expr],
        dtype: ScalarType,
        location: SourceLocation,
        *,
        scalar_arguments: frozenset[int] = frozenset(),
    ) -> _Value:
        """
        Apply `operation` to the arguments, element by element where any of
        them is a fixed vector.

        Without a fixed vector, the value is `operation` of the arguments.
        With one, it is a fixed vector of the type `dtype`, and a scalar
        argument goes to every element.
        For `w + x` with `real(8) :: w(2)`, the elements are
        `w_0 + fort_broadcast_7` and `w_1 + fort_broadcast_7`, after this
        statement in `pending`:

            fort_broadcast_7 = x

        A literal needs no temporary: `w + 1.0` is `w_0 + 1.0` and `w_1 + 1.0`.

        `scalar_arguments` holds the positions of the arguments that must be
        scalars, such as 1 for the KIND argument of `real(w, 8)`.
        Fixed vectors of different lengths are rejected.
        """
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
                evaluate_integer(value, location)
                values.append(
                    (
                        self.store_in_temporary(
                            value,
                            self.infer_dtype(value),
                            location,
                            "fort_broadcast",
                            self.pending,
                        ),
                    )
                    * extent
                )

        return self.make_fixed_vector(
            dtype,
            (operation(*items) for items in zip(*values, strict=True)),
            location,
        )

    def evaluate_subscript(
        self, index: Expr, location: SourceLocation
    ) -> int | None:
        """
        Evaluate a subscript that is a constant, also once equal variables
        cancel.

        They do in `w(ii - i)` inside `do ii = i-3, i+3`, where each
        iteration's `ii` is written as `i` and a constant.
        Returns None for a subscript that is no constant.
        """
        value = evaluate_integer(index, location)
        if value is None and any(
            not isinstance(known, int)
            for known in self.scalarized_iterator_values.values()
        ):
            try:
                terms, offset = self.collect_integer_terms(index, location)
            except CompilationError:
                return None
            return None if terms else offset
        return value

    @staticmethod
    def collect_integer_terms(
        expression: Expr, location: SourceLocation
    ) -> LinearTerms[Expr]:
        """
        Collect the terms of an INTEGER expression and its constant, so that
        equal terms of two expressions cancel.

        For `i - 1 + 2`: the term `i`, with the factor 1, and the constant 1.
        A part whose value is known only when the code runs is a term of its
        own; no runtime bound is evaluated.
        More than `_BOUND_TERMS` terms are rejected.
        """
        # Every constant in the expression is checked once, as the INTEGER ABI
        # has it.
        evaluate_integer(expression, location)

        def convert_leaf(node: Expr) -> LinearTerms[Expr]:
            value = evaluate_integer(node, location)
            return (
                LinearTerms({node: 1}, 0)
                if value is None
                else LinearTerms({}, value)
            )

        value = collect_linear_terms(expression, convert_leaf)

        # Every part has terms, and so has the expression.
        assert value is not None
        if len(value.terms) > _BOUND_TERMS:
            raise CompilationError(
                "fixed vector bound expression exceeds its term budget",
                location,
            )
        return value

    def lower_array_section(
        self,
        array: _Storage,
        subscripts: Sequence[Base | None],
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _FixedVector:
        """
        Lower an array section, such as `a(i, 1:3)`, to a fixed vector of its
        elements.

        For `a(i, 1:3)`: the elements `a(i, 1)`, `a(i, 2)` and `a(i, 3)`.

        `subscripts` has one subscript per axis, and None stands for `:`, the
        whole axis.
        A whole array of rank 1, such as `w` in `w + 1.0`, comes here as
        `w(:)`.
        Exactly one axis varies.
        """
        # The subscript of each fixed axis, and None for the varying axis.
        axes: list[Expr | None] = []

        # The subscripts of the varying axis, one per element of the section.
        varying_subscripts: tuple[Expr, ...] = ()
        vector_axis: int | None = None

        for axis, subscript in enumerate(subscripts):
            if (
                subscript is not None
                and kind_of(subscript) != "Subscript_Triplet"
            ):
                axes.append(
                    self.lower_fixed_subscript(
                        array, subscript, bindings, location
                    )
                )
                continue

            if vector_axis is not None:
                raise CompilationError(
                    "fixed vector sections require exactly one varying axis",
                    location,
                )

            vector_axis = axis
            varying_subscripts = self.lower_varying_subscripts(
                array, axis, subscript, bindings, location
            )
            axes.append(None)

        elements = self.make_section_elements(
            array, axes, varying_subscripts, location
        )
        return self.make_fixed_vector(array.dtype, elements, location)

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
        index = self.require_scalar(
            self.lower_expression(subscript, bindings, location),
            ScalarType.INTEGER,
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
        So `w(::-1)` of a private array `w(3)` is empty, and `w(3:1:-1)` is
        `w` reversed.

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
            else _evaluate_integer_value(
                self.lower_expression(stride_node, bindings, location),
                location,
            )
        )
        if stride is None or stride == 0:
            raise CompilationError(
                "fixed vector sections require a constant nonzero stride",
                location,
            )

        lower = make_integer(array.bounds[axis][0] if bounded else 1)
        upper = (
            make_integer(array.bounds[axis][1])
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
        start, stop = (
            self.require_scalar(
                item,
                ScalarType.INTEGER,
                "fixed vector bounds require scalar INTEGER expressions",
                location,
            )
            for item in (start, stop)
        )

        # The start and the stop as their variable terms and a constant.
        # `j + 2` is the term `j`, with factor 1, and the constant 2.
        start_terms, start_offset = self.collect_integer_terms(start, location)
        stop_terms, stop_offset = self.collect_integer_terms(stop, location)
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
            else Binary("+", start, make_integer(index * stride))
            for index in range(extent)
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
        A subscript of a private array or a constant array is a constant, so
        an assignment cannot change it.
        """
        if (
            isinstance(array, _BoundedArray)
            or self.target_node is None
            or isinstance(subscript, Literal)
        ):
            return subscript

        return self.store_in_temporary(
            subscript, ScalarType.INTEGER, location, "fort_idx", self.pending
        )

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
        An element of a private array or a constant array is its scalar
        variable or its value, so every subscript must be a constant.
        """
        elements: list[Expr] = []
        for varying_subscript in varying_subscripts:
            indices = tuple(
                varying_subscript if subscript is None else subscript
                for subscript in axes
            )
            if isinstance(array, _BoundedArray):
                constants = tuple(
                    self.evaluate_subscript(index, location)
                    for index in indices
                )
                if not _are_constants(constants):
                    raise CompilationError(
                        "private sections require constant subscripts and bounds",
                        location,
                    )

                elements.append(array.lower_element(constants, location))
            else:
                elements.append(ArrayAccess(array, indices))
        return elements

    def lower_array_constructor(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _FixedVector:
        """
        Lower an array constructor, such as `(/ x, y /)`, to a fixed vector.

        A constructor may write the type of its elements, as in
        `[real(4) :: 1, 2]`, and each element is then converted to that type.
        Without a type, all elements must have the same type.
        An element that is itself a fixed vector gives all of its elements.
        """
        constructor = node.items[1]
        dtype: ScalarType | None = None
        if kind_of(constructor) == "Ac_Spec":
            type_node, constructor = constructor.items
            dtype = self.convert_type_spec(
                type_node, self.active_kinds, location
            )

        elements: list[Expr] = []
        for item in getattr(constructor, "items", ()):
            value = self.lower_expression(item, bindings, location)
            if dtype is None:
                dtype = self.infer_dtype(value)
            if (
                kind_of(node.items[1]) != "Ac_Spec"
                and self.infer_dtype(value) is not dtype
            ):
                raise CompilationError(
                    "untyped array constructor elements require matching kinds",
                    location,
                )

            logical_conversion_error_message = (
                f"typed array constructor of type {TYPE_SPEC_OF[dtype]} cannot "
                f"convert an element of type {TYPE_SPEC_OF[self.infer_dtype(value)]}"
            )
            elements.extend(
                self.convert(
                    element, dtype, logical_conversion_error_message, location
                )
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
        return self.make_fixed_vector(dtype, elements, location)

    def order_intrinsic_arguments(
        self, name: str, argument_list: Base | None, location: SourceLocation
    ) -> tuple[Any, ...]:
        """
        Order the actual arguments of an intrinsic by its dummy arguments.

        The arguments are not lowered here: the result holds their syntax
        nodes.
        For `size(dim=1, array=a)`: `a` and `1`.
        An optional argument that the reference leaves out is None, and those
        left out at the end are dropped.
        MIN and MAX take any number of arguments.
        """
        signature = INTRINSICS.get(name)
        if signature is None:
            raise CompilationError(f"unsupported intrinsic {name}", location)

        source = list_children(argument_list)
        dummies = signature.keywords
        if name in _EXTREMA:
            dummies = tuple(f"a{index + 1}" for index in range(len(source)))

        try:
            given = pair_arguments(dummies, source).require_matched()
        except MisplacedArgument as error:
            raise CompilationError(
                error.describe(name, intrinsic=True), location
            ) from error

        arguments: list[Any] = [given.get(dummy) for dummy in dummies]
        required = signature.minimum_arguments
        if len(arguments) < required or any(
            argument is None for argument in arguments[:required]
        ):
            raise CompilationError(
                f"missing required argument for intrinsic {name.upper()}",
                location,
            )

        while arguments and arguments[-1] is None:
            arguments.pop()
        if name in _EXTREMA and any(argument is None for argument in arguments):
            raise CompilationError(
                f"missing required argument for intrinsic {name.upper()}",
                location,
            )
        return tuple(arguments)

    def lower_kind_argument(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Literal:
        """
        Lower the KIND argument of an intrinsic, such as `8` in `real(x, 8)`.

        It must be a constant INTEGER expression.
        It may be a named constant, such as `dp` in `real(x, dp)`.
        """
        if kind_of(node) == "Name" and str(node).lower() not in bindings:
            value = self.active_kinds.evaluate_constant(node, location)
        else:
            value = _evaluate_integer_value(
                self.lower_expression(node, bindings, location), location
            )
        if value is None:
            raise CompilationError(
                "KIND must be a constant INTEGER expression", location
            )
        return make_integer(value)

    def lower_array_inquiry(
        self,
        name: str,
        args: tuple[Any, ...],
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower an array inquiry: SIZE, LBOUND or UBOUND of a whole array.

        `args` are the syntax nodes of the arguments: the array, then DIM and
        KIND where the reference has them.
        LBOUND and UBOUND need DIM.

        For a private array or a constant array, the value is a constant:
        `size(w)` is `3` for `w(3)`.
        For an array of assumed shape, the lower bound is `1` and the size is
        known only when the code runs: `size(a, 1)` is the IR node
        `Size(a, 1)`, and `size(a)` is the product of the sizes of all axes.
        """
        if kind_of(args[0]) != "Name":
            raise CompilationError(
                f"{name.upper()} requires a whole array", location
            )

        symbol = self.lookup(args[0], bindings, location)
        if not symbol.rank:
            raise CompilationError(
                f"{name.upper()} requires an array", location
            )

        if len(args) == 3 and self.lower_kind_argument(
            args[2], bindings, location
        ).value != str(DEFAULT_KIND):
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
                return make_integer(_count_elements(symbol.bounds))

            total: Expr = Size(symbol, 1)
            for dimension in range(2, symbol.rank + 1):
                total = Binary("*", total, Size(symbol, dimension))
            return total

        dim = self.require_scalar(
            self.lower_expression(args[1], bindings, location),
            ScalarType.INTEGER,
            f"{name.upper()} dimension must be INTEGER",
            location,
        )
        dimension = evaluate_integer(dim, location)
        one = make_integer(1)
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
                return make_integer(value)
            return one if name == "lbound" else Size(symbol, dimension)

        if isinstance(symbol, _BoundedArray):
            raise CompilationError(
                "private array inquiries require constant DIM", location
            )

        # Assumed-shape dummy bounds start at 1.
        # Select runtime dimensions from existing extent nodes so dependence
        # and memory analyses see metadata.
        result: Expr = one if name == "lbound" else Size(symbol, symbol.rank)
        for dimension in range(max(1, symbol.rank - 1), 0, -1):
            result = IntrinsicCall(
                "merge",
                (
                    one if name == "lbound" else Size(symbol, dimension),
                    result,
                    Binary("==", dim, make_integer(dimension)),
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
        """
        Lower both operands of a binary operator.

        An integer literal with a kind next to a REAL operand is converted to
        that operand's kind before anything else is done with it, so it is the
        REAL literal of its value.
        """

        def has_kind(node: Base) -> bool:
            """Tell whether a node is an integer literal with a kind."""
            return (
                kind_of(node) == "Int_Literal_Constant"
                and get_literal_kind(node) is not None
            )

        left_literal = has_kind(left_node)
        if left_literal != has_kind(right_node):
            other = self.lower_expression(
                right_node if left_literal else left_node, bindings, location
            )
            dtype = self.infer_dtype(other)
            if dtype in REAL_TYPES:
                literal = left_node if left_literal else right_node
                digits, selector = literal.items
                self.active_kinds.check_integer_literal_kind(selector, location)
                value = Literal(f"{int(digits)}.0", dtype)
                return (value, other) if left_literal else (other, value)

        return (
            self.lower_expression(left_node, bindings, location),
            self.lower_expression(right_node, bindings, location),
        )

    def lower_norm2(
        self,
        argument_list: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower NORM2 of a fixed vector of REALs, the way GNU Fortran computes it.

        A running scale keeps the squares from overflowing: each nonzero
        element either becomes the new scale, which rescales the sum, or adds
        its square relative to the scale.
        The order of the operations is GNU Fortran's, so the result agrees with
        the host's to the last bit.
        The statements that compute it go to `pending`.
        """
        argument = find_sole_actual(argument_list, "x")
        if argument is None:
            raise CompilationError(
                "NORM2 supports one fixed real vector without DIM", location
            )

        vector = self.lower_expression(argument, bindings, location)
        if (
            not isinstance(vector, _FixedVector)
            or vector.dtype not in REAL_TYPES
        ):
            raise CompilationError(
                "NORM2 requires a fixed real vector", location
            )

        self.requires_numerical_environment = True
        dtype = vector.dtype
        scale, total, size, ratio = (
            Reference(self.create_temporary(dtype, location, prefix))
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

    def lower_sum(
        self,
        argument_list: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower SUM of one fixed vector of numbers, without DIM or MASK.

        The value is the sum of its elements, added one by one to zero:
        `sum(w)` with `real(8) :: w(3)` is `((0.0 + w_0) + w_1) + w_2`.
        """
        argument = find_sole_actual(argument_list, "array")
        if argument is None:
            raise CompilationError(
                "short SUM supports only one fixed numeric vector without DIM or MASK",
                location,
            )

        vector = self.lower_expression(argument, bindings, location)
        if (
            not isinstance(vector, _FixedVector)
            or vector.dtype is ScalarType.LOGICAL
        ):
            raise CompilationError(
                "short SUM requires a fixed numeric vector", location
            )
        return self.build_ordered_sum(vector.dtype, vector.elements)

    def lower_dot_product(
        self,
        argument_list: Base | None,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower DOT_PRODUCT of two fixed vectors of numbers of one kind and one
        length.

        The value is the sum of the products of their elements, added one by one
        to zero: `dot_product(u, v)` with `real(8) :: u(2), v(2)` is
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

        products = (
            Binary("*", a, b)
            for a, b in zip(left.elements, right.elements, strict=True)
        )
        return self.build_ordered_sum(left.dtype, products)

    def build_ordered_sum(
        self, dtype: ScalarType, terms: Iterable[Expr]
    ) -> Expr:
        """
        Build the sum of the terms, added one by one to a zero of the type
        `dtype`, the first term first.

        The supported native backend's bounded serial SUM uses this
        zero-seeded order.
        This is not an OpenMP reduction contract.
        """
        if dtype in REAL_TYPES:
            self.requires_numerical_environment = True
        zero: Expr = _make_zero(dtype)
        return reduce(partial(Binary, "+"), terms, zero)

    def lower_intrinsic_call(
        self,
        node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a call of an intrinsic function, such as `abs(x)`, `size(a, 1)` or
        `sum(w)`.

        SUM, DOT_PRODUCT and NORM2 have methods of their own, and so have the
        array inquiries, such as `size(a, 1)`.
        A model inquiry, such as `huge(x)`, is a constant that depends only on
        the type of `x`.
        Any other intrinsic applies to each element of a fixed vector: `abs(w)`
        is `abs(w_0)`, `abs(w_1)`, and so on.
        """
        name_node, argument_list = node.items
        name = str(name_node).lower()
        if name == "sum":
            return self.lower_sum(argument_list, bindings, location)
        if name == "dot_product":
            return self.lower_dot_product(argument_list, bindings, location)
        if name == "norm2":
            return self.lower_norm2(argument_list, bindings, location)

        args = self.order_intrinsic_arguments(name, argument_list, location)
        if name in ARRAY_INQUIRIES:
            return self.lower_array_inquiry(name, args, bindings, location)
        if name in MODEL_INQUIRIES:
            # Whole arrays and undefined scalars are valid inquiry operands.
            if kind_of(args[0]) == "Name" and str(args[0]).lower() in bindings:
                dtype = self.lookup(args[0], bindings, location).dtype
            else:
                dtype = self.infer_dtype(
                    self.lower_expression(args[0], bindings, location)
                )
            return evaluate_model_inquiry(name, dtype, location)

        arguments = tuple(
            self.lower_kind_argument(arg, bindings, location)
            if name in KIND_ARGUMENT and index == 1
            else self.lower_expression(arg, bindings, location)
            for index, arg in enumerate(args)
        )
        kinds = {self.infer_dtype(arg) for arg in arguments}
        if name in _EXTREMA and kinds == REAL_TYPES and _are_scalars(arguments):
            # GNU Fortran takes REAL arguments of two kinds, each in the wider
            # kind: a single precision constant is the double of its single
            # precision value.
            arguments = tuple(
                arg
                if self.infer_dtype(arg) is ScalarType.REAL
                else IntrinsicCall("dble", (arg,), ScalarType.REAL)
                for arg in arguments
            )

        dtype = infer_intrinsic_type(
            name,
            tuple(self.infer_dtype(arg) for arg in arguments),
            location,
            kind=evaluate_intrinsic_kind(name, arguments, location),
        )
        if (
            name in _EXTREMA
            and len(arguments) > 2
            and dtype in REAL_TYPES
            and any(
                isinstance(argument, _FixedVector) for argument in arguments
            )
        ):
            raise CompilationError(
                "real vector MIN/MAX supports only two operands until native NaN ordering is proved",
                location,
            )

        def make_call(*values: Expr) -> IntrinsicCall:
            check_bit_operands(name, values, location)
            return IntrinsicCall(name, values, dtype)

        return self.apply_elementwise(
            arguments,
            make_call,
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
        For an array expression, such as `w + 1.0` with a private array `w(3)`,
        it is a fixed vector of one value per element.
        """
        kind = kind_of(node)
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
            return self.lower_array_constructor(node, bindings, location)
        if kind == "Part_Ref":
            return self.lower_array_reference(node, bindings, location)
        if kind == "Intrinsic_Function_Reference":
            return self.lower_intrinsic_reference(node, bindings, location)

        # A structure constructor, such as `twice(y=a(i))`, that names a Helper
        # is a function reference (see `KEYWORD_ARGUMENTS`).
        if kind == "Structure_Constructor" and self.is_helper_name(
            get_reference_name(node)
        ):
            return self.lower_function_reference(node, location)

        # fparser gives each operator its own kind of node, such as
        # `Level_2_Expr` for `a + b` and `Or_Operand` for `a .and. b`.
        # So an operator is found by its items: `-x` has ("-", x), and `a + b`
        # has (a, "+", b).
        items = getattr(node, "items", ())
        if len(items) == 2 and str(items[0]).lower() in UNARY_OPERATORS:
            return self.lower_unary_operator(
                str(items[0]).lower(), items[1], bindings, location
            )
        if len(items) == 3:
            left_node, operator, right_node = items
            operator = str(operator).lower()
            operator = _COMPARISONS.get(operator, operator)
            if operator == "**":
                return self.lower_power(
                    left_node, right_node, bindings, location
                )
            if operator in BINARY_OPERATORS:
                return self.lower_binary_operator(
                    operator, left_node, right_node, bindings, location
                )
        raise CompilationError(
            f"unsupported expression {kind}: {node}", location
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
        - a whole array, such as `w` in `w + 1.0`: a fixed vector of its
          elements
        - the iterator of a loop that Scalarization writes out once per
          iteration: its value in this iteration, such as `2`
        - any other variable: a reference to it
        """
        name = str(node).lower()
        if name not in bindings and self.active_kinds.names_default_integer(
            name
        ):
            return make_integer(
                self.active_kinds.evaluate_constant(node, location)
            )
        symbol = self.lookup(node, bindings, location)
        if isinstance(symbol, _BoundedArray) or symbol.rank:
            return self.lower_array_section(
                symbol, (None,) * symbol.rank, bindings, location
            )
        if symbol in self.scalarized_iterator_values:
            return _convert_to_expression(
                self.scalarized_iterator_values[symbol]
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
        value, literal_kind = node.items
        kind = kind_of(node)
        if kind == "Logical_Literal_Constant":
            if literal_kind is not None:
                raise CompilationError(
                    "logical literal kinds are unsupported", location
                )
            return Literal(str(value).lower(), ScalarType.LOGICAL)
        if kind == "Int_Literal_Constant" and literal_kind is not None:
            raise CompilationError(
                "integer literal kinds are unsupported; only default INTEGER is supported",
                location,
            )

        if kind == "Int_Literal_Constant":
            parse_integer_literal(str(value), location, source_token=True)
            dtype = ScalarType.INTEGER
        elif literal_kind is not None:
            dtype = self.active_kinds.resolve_real_type(literal_kind, location)
        elif is_double_literal(str(value)):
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

        A section, such as `a(i, 1:3)`, is a fixed vector of its elements.
        An element of a dummy argument of assumed shape, such as `a(i, j)` for
        `real(8) :: a(:, :)`, is an IR array access.

        fparser reads a function reference such as `f(x)` in the same way,
        because it cannot tell it from an array element.
        So a name that is not a variable here is lowered as a function
        reference.
        """
        if str(node.items[0]).lower() not in bindings:
            return self.lower_function_reference(node, location)
        symbol = self.lookup(node.items[0], bindings, location)
        subscripts = node.items[1].items
        if not symbol.rank or len(subscripts) != symbol.rank:
            raise CompilationError(
                f"array access rank mismatch for {symbol.name}", location
            )

        if any(kind_of(index) == "Subscript_Triplet" for index in subscripts):
            return self.lower_array_section(
                symbol, subscripts, bindings, location
            )
        values = tuple(
            self.lower_expression(index, bindings, location)
            for index in subscripts
        )
        indices = tuple(
            self.require_scalar(
                value,
                ScalarType.INTEGER,
                "array subscripts must be INTEGER expressions",
                location,
            )
            for value in values
        )
        if isinstance(symbol, _BoundedArray):
            return self.lower_bounded_array_element(
                node, symbol, indices, location
            )
        return ArrayAccess(symbol, indices)

    def lower_bounded_array_element(
        self,
        node: Base,
        symbol: _PrivateArray | _ConstantArray,
        indices: tuple[Expr, ...],
        location: SourceLocation,
    ) -> Expr:
        """
        Lower one element of a private array or a constant array.

        The subscripts must be constants, once the iterators of loops that
        Scalarization writes out have their values.
        For `w(2)` with `real(8) :: w(3)`, the value is the element's own
        variable, `w_1`.
        For `c(2)` with `real(8), parameter :: c(2) = (/ 0.5d0, 2.0d0 /)`, it
        is the literal `2.0e0`.

        One case allows a subscript known only when the code runs: reading,
        not writing, a one-dimensional private array of at most 16
        (`_SELECTED_ELEMENTS`) elements.
        The element is then chosen by comparing the subscript with each index.
        """
        constants = tuple(
            self.evaluate_subscript(index, location) for index in indices
        )
        if _are_constants(constants):
            return symbol.lower_element(constants, location)

        if (
            isinstance(symbol, _PrivateArray)
            and symbol.rank == 1
            and id(node) != self.target_node
            and symbol.bounds[0][1] - symbol.bounds[0][0] < _SELECTED_ELEMENTS
        ):
            return self.select_element(symbol, indices[0], location)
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

        A Helper of the same name hides the intrinsic, so the reference is
        then a function reference.
        A variable of the same name is rejected.
        """
        name = str(node.items[0]).lower()
        if name in bindings:
            raise CompilationError(
                "intrinsic name is shadowed by local storage: " + name,
                location,
            )

        if self.is_helper_name(name):
            return self.lower_function_reference(node, location)
        return self.lower_intrinsic_call(node, bindings, location)

    def is_helper_name(self, name: str) -> bool:
        """Tell whether the routine being lowered can call a Helper `name`."""
        return (
            self.find_callee_key(name, self.active_frames[-1].routine)
            is not None
        )

    def lower_unary_operator(
        self,
        operator: str,
        operand_node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a unary operator: `-x` or `+x` of a number, or `.not. l` of a
        LOGICAL.

        On a fixed vector, the operator applies to each element.
        """
        operand = self.lower_expression(operand_node, bindings, location)
        logical = self.infer_dtype(operand) is ScalarType.LOGICAL
        if (operator == ".not.") != logical:
            raise CompilationError(
                "invalid operand type for unary operator", location
            )
        return self.apply_elementwise(
            (operand,),
            lambda value: Unary(operator, value),
            self.infer_dtype(operand),
            location,
        )

    def lower_power(
        self,
        left_node: Base,
        right_node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a power `x**y`.

        An INTEGER constant exponent from 0 through `_POWER` gives products:
        - `x**3` is `x * x * x`
        - `x**0` is `1`, or `1.0` for a REAL `x`

        On a fixed vector, this applies to each element.

        A REAL power of a REAL scalar, such as `x**y`, is POW of the two in the
        wider kind: `pow(dble(x), y)` for a REAL32 `x` and a REAL `y`.
        Any other exponent is rejected.
        """
        left = self.lower_expression(left_node, bindings, location)
        right = self.lower_expression(right_node, bindings, location)
        exponent = _evaluate_integer_value(right, location)
        if (
            exponent is None
            and self.infer_dtype(left) in REAL_TYPES
            and self.infer_dtype(right) in REAL_TYPES
            and not isinstance(left, _FixedVector)
            and not isinstance(right, _FixedVector)
        ):
            # A REAL power of a REAL is POW of the two, in the kind of the wider
            # one.
            self.requires_numerical_environment = True
            dtype = promote(self.infer_dtype(left), self.infer_dtype(right))
            widened = [
                value
                if self.infer_dtype(value) is dtype
                else IntrinsicCall("dble", (value,), dtype)
                for value in (left, right)
            ]
            return IntrinsicCall("pow", tuple(widened), dtype)
        if (
            exponent is None
            or not 0 <= exponent <= _POWER
            or self.infer_dtype(left) is ScalarType.LOGICAL
        ):
            raise CompilationError(
                f"numerical powers require an INTEGER constant exponent from 0 through {_POWER}",
                location,
            )

        def multiply_out(value: Expr) -> Expr:
            if exponent == 0:
                return Literal(
                    "1"
                    if self.infer_dtype(left) is ScalarType.INTEGER
                    else "1.0",
                    self.infer_dtype(left),
                )
            result = value
            for _ in range(exponent - 1):
                result = Binary("*", result, value)
            return result

        return self.apply_elementwise(
            (left,), multiply_out, self.infer_dtype(left), location
        )

    def lower_binary_operator(
        self,
        operator: str,
        left_node: Base,
        right_node: Base,
        bindings: Mapping[str, _Storage],
        location: SourceLocation,
    ) -> _Value:
        """
        Lower a binary operator of `BINARY_OPERATORS`, such as `a + b`, `a < b`
        or `l .and. m`.

        A logical operator, such as `.and.`, needs LOGICAL operands.
        Every other operator needs numbers.
        On a fixed vector, the operator applies to each element: `w + 1.0` is
        `w_0 + 1.0`, `w_1 + 1.0`, and so on.
        """
        left, right = self.lower_operands(
            left_node, right_node, bindings, location
        )
        logical_operator = operator in LOGICAL_OPERATORS
        if any(
            (self.infer_dtype(operand) is ScalarType.LOGICAL)
            != logical_operator
            for operand in (left, right)
        ):
            raise CompilationError(
                "invalid operand types for operator " + operator, location
            )

        dtype = self.infer_operation_dtype(operator, left, right)
        return self.apply_elementwise(
            (left, right), lambda a, b: Binary(operator, a, b), dtype, location
        )

    def lower_function_reference(
        self, node: Base, location: SourceLocation
    ) -> _Value:
        """
        Lower a function reference, such as `f(x)` in `y = f(x) + 1`.

        The statements of `f` go to `pending`, so they come before the statement
        that contains the reference.

        The value is the result variable of `f`, or a fixed vector of its
        elements if it is an array.
        """
        frame = self.active_frames[-1]
        callee = self.find_callee(str(node.items[0]), frame.routine, location)
        if callee.result is None:
            raise CompilationError("subroutine used as a function", location)

        body, result = self.inline_call(callee, node.items[1], frame, location)
        self.pending.extend(body.statements)
        if isinstance(result, _PrivateArray):
            # A private array result is the fixed vector of its elements.
            return self.make_fixed_vector(
                result.dtype,
                tuple(Reference(element) for element in result.elements),
                location,
            )

        # Any other result is a symbol (see `create_function_result`).
        assert isinstance(result, Symbol)
        return Reference(result)

    def require_scalar(
        self,
        value: _Value,
        dtype: ScalarType,
        message: str,
        location: SourceLocation,
    ) -> Expr:
        """
        Require that a value is one scalar of the type `dtype`, and return it.

        `message` is the error message for a value that is not.
        """
        if (
            isinstance(value, _FixedVector)
            or self.infer_dtype(value) is not dtype
        ):
            raise CompilationError(message, location)
        return value

    def infer_dtype(self, expression: _Value) -> ScalarType:
        if isinstance(expression, (Literal, IntrinsicCall, _FixedVector)):
            return expression.dtype
        if isinstance(expression, (Reference, ArrayAccess)):
            return expression.symbol.dtype
        if isinstance(expression, Size):
            return ScalarType.INTEGER
        if isinstance(expression, Unary):
            return self.infer_dtype(expression.operand)
        return self.infer_operation_dtype(
            expression.operator, expression.left, expression.right
        )

    def infer_operation_dtype(
        self, operator: str, left: _Value, right: _Value
    ) -> ScalarType:
        """
        Infer the type of `left` `operator` `right`, LOGICAL where `operator`
        compares or is logical.
        """
        if operator not in ARITHMETIC_OPERATORS:
            return ScalarType.LOGICAL
        return promote(self.infer_dtype(left), self.infer_dtype(right))


def _parse_file(path: Path) -> Program:
    try:
        return run_parser(lambda: open_file_reader(str(path)))
    except OSError as error:
        raise CompilationError(
            f"cannot read source: {error}",
            SourceLocation(FileLine(str(path)), ()),
        ) from error
    except FortranSyntaxError as error:
        raise CompilationError(
            f"invalid Fortran syntax: {error}",
            SourceLocation(FileLine(str(path)), ()),
        ) from error


def lower_file(path: str | Path, entry_name: str) -> FunctionIR:
    """
    Lower an entry and its reachable same-module helpers into typed IR.

    Select `module::routine` to disambiguate a multi-module file.
    Unreachable routines are parsed but their unsupported semantics are ignored.
    """
    path = Path(path)
    lowerer = _Lowerer(path)
    lowerer.discover(_parse_file(path))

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
            SourceLocation(FileLine(str(path)), ()),
        )
    return lowerer.lower_entry(lowerer.get_routine(matches[0]))
