"""Immutable computation IR shared by lowering, analysis, and code generation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from operator import attrgetter

# The length a symbol's name in the generated code is kept within: the Fortran C interface allows 63 characters, of
# which the "_handle" suffix that the names of arrays share takes seven.
_NAME_LENGTH = 56


class ScalarType(Enum):
    INTEGER = "integer"
    REAL = "real"
    REAL32 = "real32"
    LOGICAL = "logical"


@dataclass(frozen=True)
class SourceLocation:
    path: str
    line: int = 1
    call_stack: tuple[str, ...] = ()

    def __str__(self) -> str:
        origin = f"{self.path}:{self.line}"
        return origin + (
            f" (inlined through {' -> '.join(self.call_stack)})"
            if self.call_stack
            else ""
        )


class CompilationError(Exception):
    def __init__(self, message: str, location: SourceLocation | None = None):
        self.message = message
        self.location = location
        super().__init__(f"{location}: {message}" if location else message)


@dataclass(frozen=True)
class PrivateArrayOrigin:
    """Which element of original fixed private storage a scalarized symbol holds.

    ``group_id`` is local to the lowered function, including its inlined helper
    activations. Bounds describe the original declared storage, before a helper's
    dummy association rebases coordinates. This provenance proves no numerical
    legality.
    """

    group_id: int
    bounds: tuple[tuple[int, int], ...]
    element_offset: int


@dataclass(frozen=True)
class Symbol:
    id: int
    name: str
    dtype: ScalarType
    rank: int = 0
    intent: str | None = None
    parameter: bool = False
    # Provenance must not change numerical symbol identity or legality.
    private_array_origin: PrivateArrayOrigin | None = field(
        default=None, compare=False
    )
    # VALUE scalar dummies are defined on entry, including on untaken paths.
    by_value: bool = False

    @property
    def cpp_name(self) -> str:
        # The identity prefix prevents truncation collisions even for long, similarly named arrays.
        prefix = f"fort_v{self.id}_"
        return prefix + self.name.lower()[: _NAME_LENGTH - len(prefix)]


@dataclass(frozen=True)
class Literal:
    value: str
    dtype: ScalarType


@dataclass(frozen=True)
class Reference:
    symbol: Symbol


@dataclass(frozen=True)
class ArrayAccess:
    symbol: Symbol
    indices: tuple[Expr, ...]


# The operators of one operand, as the IR spells them.
UNARY_OPERATORS = frozenset({"+", "-", ".not."})
# The operators of two operands, but for the power: those of numbers, those of LOGICAL values, the comparisons, and
# all of them.
ARITHMETIC_OPERATORS = frozenset({"+", "-", "*", "/"})
LOGICAL_OPERATORS = frozenset({".and.", ".or.", ".eqv.", ".neqv."})
COMPARISON_OPERATORS = frozenset({"==", "/=", "<", "<=", ">", ">="})
BINARY_OPERATORS = (
    ARITHMETIC_OPERATORS | LOGICAL_OPERATORS | COMPARISON_OPERATORS
)


@dataclass(frozen=True)
class Unary:
    operator: str
    operand: Expr


@dataclass(frozen=True)
class Binary:
    operator: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Size:
    symbol: Symbol
    dimension: int


@dataclass(frozen=True)
class IntrinsicCall:
    name: str
    arguments: tuple[Expr, ...]
    dtype: ScalarType


Expr = Literal | Reference | ArrayAccess | Unary | Binary | Size | IntrinsicCall


@dataclass(frozen=True)
class Assignment:
    target: Reference | ArrayAccess
    value: Expr
    location: SourceLocation


@dataclass(frozen=True)
class Block:
    statements: tuple[Statement, ...]


@dataclass(frozen=True)
class Loop:
    iterator: Symbol
    lower: Expr
    upper: Expr
    body: Block
    location: SourceLocation
    step: Expr | int = 1

    def header_expressions(self) -> tuple[Expr, ...]:
        """The expressions of the DO statement: its bounds, and its step where one is written."""
        return (self.lower, self.upper) + (
            () if isinstance(self.step, int) else (self.step,)
        )

    def step_expression(self) -> Expr:
        """The step as an expression, the default 1 included."""
        return (
            Literal(str(self.step), ScalarType.INTEGER)
            if isinstance(self.step, int)
            else self.step
        )


@dataclass(frozen=True)
class If:
    condition: Expr
    then_body: Block
    else_body: Block
    location: SourceLocation


Statement = Assignment | Loop | If


@dataclass(frozen=True)
class FunctionIR:
    name: str
    module: str
    parameters: tuple[Symbol, ...]
    symbols: tuple[Symbol, ...]
    body: Block
    source: str
    # Lowering can erase short real reductions into ordinary scalar operators.
    # Preserve their host-environment precondition independently of that IR.
    requires_numerical_environment: bool = False


def walk_expr(expression: Expr) -> Iterator[Expr]:
    """Yield expression nodes in source order, including the root."""
    yield expression
    if isinstance(expression, Binary):
        yield from walk_expr(expression.left)
        yield from walk_expr(expression.right)
    elif isinstance(expression, Unary):
        yield from walk_expr(expression.operand)
    elif isinstance(expression, IntrinsicCall):
        for argument in expression.arguments:
            yield from walk_expr(argument)
    elif isinstance(expression, ArrayAccess):
        for index in expression.indices:
            yield from walk_expr(index)


def referenced_symbols(expression: Expr) -> frozenset[Symbol]:
    return frozenset(
        node.symbol
        for node in walk_expr(expression)
        if isinstance(node, (Reference, ArrayAccess, Size))
    )


def walk_statements(block: Block) -> Iterator[Statement]:
    """Every statement of the block and of the blocks inside it, in source order."""
    for statement in block.statements:
        yield statement
        if isinstance(statement, If):
            yield from walk_statements(statement.then_body)
            yield from walk_statements(statement.else_body)
        elif isinstance(statement, Loop):
            yield from walk_statements(statement.body)


def read_expressions(statement: Statement) -> tuple[Expr, ...]:
    """The expressions that the statement itself reads, not those of its blocks: the value of an assignment and
    the subscripts of its target, a condition, the header of a loop."""
    if isinstance(statement, Assignment):
        target = statement.target
        return (
            (statement.value, *target.indices)
            if isinstance(target, ArrayAccess)
            else (statement.value,)
        )
    if isinstance(statement, If):
        return (statement.condition,)
    return statement.header_expressions()


def block_read_expressions(block: Block) -> Iterator[Expr]:
    """The expressions that the statements of the block and of the blocks inside it read, in source order."""
    return (
        expression
        for statement in walk_statements(block)
        for expression in read_expressions(statement)
    )


def statement_reads(statement: Statement) -> frozenset[Symbol]:
    return block_reads(Block((statement,)))


def block_reads(block: Block) -> frozenset[Symbol]:
    return frozenset[Symbol]().union(
        *map(referenced_symbols, block_read_expressions(block))
    )


def block_sized(block: Block) -> frozenset[Symbol]:
    """The arrays of whose extents the statements make a value: a loop bound, a count, a condition."""
    return frozenset(
        node.symbol
        for expression in block_read_expressions(block)
        for node in walk_expr(expression)
        if isinstance(node, Size)
    )


def block_writes(block: Block) -> frozenset[Symbol]:
    return frozenset(
        statement.target.symbol
        if isinstance(statement, Assignment)
        else statement.iterator
        for statement in walk_statements(block)
        if not isinstance(statement, If)
    )


def format_expr(
    expression: Expr, name: Callable[[Symbol], str] = attrgetter("cpp_name")
) -> str:
    """The expression as Fortran-like text, with every operation in parentheses and each symbol as ``name``
    writes it."""
    if isinstance(expression, Literal):
        return expression.value
    if isinstance(expression, Reference):
        return name(expression.symbol)
    if isinstance(expression, ArrayAccess):
        return f"{name(expression.symbol)}({', '.join(format_expr(index, name) for index in expression.indices)})"
    if isinstance(expression, Size):
        return f"size({name(expression.symbol)}, {expression.dimension})"
    if isinstance(expression, IntrinsicCall):
        return f"{expression.name}({', '.join(format_expr(argument, name) for argument in expression.arguments)})"
    if isinstance(expression, Unary):
        return f"({expression.operator}{format_expr(expression.operand, name)})"
    return f"({format_expr(expression.left, name)} {expression.operator} {format_expr(expression.right, name)})"


def format_ir(function: FunctionIR) -> str:
    def block(value: Block, depth: int) -> Iterator[str]:
        for statement in value.statements:
            prefix = "  " * depth
            if isinstance(statement, Assignment):
                yield f"{prefix}{format_expr(statement.target)} = {format_expr(statement.value)}"
            elif isinstance(statement, If):
                yield f"{prefix}if ({format_expr(statement.condition)}) then"
                yield from block(statement.then_body, depth + 1)
                if statement.else_body.statements:
                    yield prefix + "else"
                    yield from block(statement.else_body, depth + 1)
                yield prefix + "end if"
            else:
                step = (
                    str(statement.step)
                    if isinstance(statement.step, int)
                    else format_expr(statement.step)
                )
                yield f"{prefix}do {statement.iterator.cpp_name} = {format_expr(statement.lower)}, {format_expr(statement.upper)}, {step}"
                yield from block(statement.body, depth + 1)
                yield prefix + "end do"

    return "\n".join(
        [
            f"function {function.module}::{function.name}",
            *block(function.body, 1),
        ]
    )
