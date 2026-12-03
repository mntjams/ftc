"""Target-independent signatures and model inquiries for supported intrinsics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from .integers import INTEGER_MAX, constant_integer
from .kinds import DEFAULT_KIND, KIND_OF, REAL_OF_KIND, REAL_TYPES
from .nodes import CompilationError, Expr, Literal, ScalarType, SourceLocation


@dataclass(frozen=True)
class IntrinsicSignature:
    """What an intrinsic takes: the keywords of its arguments in order, how many it needs, and their types.

    A ``variadic`` intrinsic takes A3, A4, ... after its keywords. An inquiry has no types: the frontend answers it
    from what it asks about.
    """

    keywords: tuple[str, ...]
    minimum_arguments: int
    types: frozenset[ScalarType] = frozenset()
    variadic: bool = False

    @property
    def maximum_arguments(self) -> int | None:
        return None if self.variadic else len(self.keywords)


_NUMERIC = frozenset((ScalarType.INTEGER, ScalarType.REAL32, ScalarType.REAL))
_INTEGER = frozenset((ScalarType.INTEGER,))
REAL_MATH = frozenset(
    (
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
    )
)
KIND_ARGUMENT = frozenset(("real", "int", "nint", "floor", "ceiling"))
MODEL_INQUIRIES = frozenset(("kind", "epsilon", "tiny", "huge"))
ARRAY_INQUIRIES = frozenset(("size", "lbound", "ubound"))


class _BitOperand(NamedTuple):
    """What the second argument of a bit intrinsic is, and the values that Fortran allows it for a default INTEGER."""

    what: str
    values: range


# The bits of a default INTEGER, the intrinsics whose second argument is the position of one of them, and those
# whose second argument Fortran limits.
_BIT_SIZE = 32
_BIT_POSITIONS = frozenset(("btest", "ibset", "ibclr"))
_BIT_OPERANDS = {
    **{
        name: _BitOperand("bit position", range(_BIT_SIZE))
        for name in _BIT_POSITIONS
    },
    "ishft": _BitOperand("shift", range(-_BIT_SIZE, _BIT_SIZE + 1)),
}
INTRINSICS = {
    "abs": IntrinsicSignature(("a",), 1, _NUMERIC),
    **{
        name: IntrinsicSignature(("a1", "a2"), 2, _NUMERIC, variadic=True)
        for name in ("min", "max")
    },
    **{name: IntrinsicSignature(("x",), 1, REAL_TYPES) for name in REAL_MATH},
    "atan2": IntrinsicSignature(("y", "x"), 2, REAL_TYPES),
    # Not a Fortran intrinsic, so no source names it: the form a REAL power of a REAL takes.
    "pow": IntrinsicSignature(("x", "y"), 2, REAL_TYPES),
    **{
        name: IntrinsicSignature(("a", "p"), 2, _NUMERIC)
        for name in ("mod", "modulo")
    },
    **{
        name: IntrinsicSignature(("a", "b"), 2, _NUMERIC)
        for name in ("sign", "dim")
    },
    **{
        name: IntrinsicSignature(("a", "kind"), 1, _NUMERIC)
        for name in ("real", "int")
    },
    **{
        name: IntrinsicSignature(("a", "kind"), 1, REAL_TYPES)
        for name in ("nint", "floor", "ceiling")
    },
    "dble": IntrinsicSignature(("a",), 1, _NUMERIC),
    "merge": IntrinsicSignature(
        ("tsource", "fsource", "mask"), 3, frozenset(ScalarType)
    ),
    "hypot": IntrinsicSignature(("x", "y"), 2, REAL_TYPES),
    **{
        name: IntrinsicSignature(("i", "pos"), 2, _INTEGER)
        for name in _BIT_POSITIONS
    },
    **{
        name: IntrinsicSignature(("i", "j"), 2, _INTEGER)
        for name in ("iand", "ior", "ieor")
    },
    "not": IntrinsicSignature(("i",), 1, _INTEGER),
    "ishft": IntrinsicSignature(("i", "shift"), 2, _INTEGER),
    **{name: IntrinsicSignature(("x",), 1) for name in MODEL_INQUIRIES},
    **{
        name: IntrinsicSignature(("array", "dim", "kind"), 1)
        for name in ARRAY_INQUIRIES
    },
}


def intrinsic_kind(
    name: str, arguments: Sequence[object], location: SourceLocation | None
) -> int | None:
    """The KIND an intrinsic that takes one is given; its other argument may be of any form, such as a fixed vector."""
    if name.lower() not in KIND_ARGUMENT or len(arguments) != 2:
        return None
    kind = (
        constant_integer(arguments[1], location)
        if isinstance(arguments[1], Expr)
        else None
    )
    if kind is None:
        raise CompilationError(
            f"{name.upper()} KIND must be a constant INTEGER expression",
            location,
        )
    return kind


def check_bit_operands(
    name: str, arguments: Sequence[Expr], location: SourceLocation | None
) -> None:
    """Refuse a constant bit position or shift outside what Fortran allows for a default INTEGER, as GNU Fortran
    does; one known only when the code runs is the program's to keep within them."""
    operand = _BIT_OPERANDS.get(name)
    value = (
        None if operand is None else constant_integer(arguments[1], location)
    )
    if (
        operand is not None
        and value is not None
        and value not in operand.values
    ):
        raise CompilationError(
            f"{name.upper()} {operand.what} {value} is outside {operand.values.start}..{operand.values[-1]}",
            location,
        )


def intrinsic_type(
    name: str,
    types: tuple[ScalarType, ...],
    location: SourceLocation | None,
    *,
    kind: int | None = None,
) -> ScalarType:
    name = name.lower()
    signature = INTRINSICS.get(name)
    if signature is None or not signature.types:
        raise CompilationError(f"unsupported intrinsic {name}", location)
    if len(types) < signature.minimum_arguments or (
        signature.maximum_arguments is not None
        and len(types) > signature.maximum_arguments
    ):
        raise CompilationError(
            f"wrong number of arguments for intrinsic {name.upper()}", location
        )
    if name == "merge":
        valid = types[0] == types[1] and types[2] is ScalarType.LOGICAL
    elif name in KIND_ARGUMENT:
        valid = types[0] in signature.types and (
            len(types) == 1 or types[1] is ScalarType.INTEGER
        )
    else:
        valid = len(set(types)) == 1 and types[0] in signature.types
    if not valid:
        raise CompilationError(
            f"invalid argument types for intrinsic {name.upper()}", location
        )
    if name in KIND_ARGUMENT:
        if len(types) == 2 and kind is None:
            raise CompilationError(
                f"{name.upper()} KIND must be a constant INTEGER expression",
                location,
            )
        kind = DEFAULT_KIND if kind is None else kind
        supported = set(REAL_OF_KIND) if name == "real" else {DEFAULT_KIND}
        if kind not in supported:
            raise CompilationError(
                f"unsupported {name.upper()} result kind {kind}", location
            )
        return REAL_OF_KIND[kind] if name == "real" else ScalarType.INTEGER
    if name == "dble":
        return ScalarType.REAL
    if name == "btest":
        return ScalarType.LOGICAL
    return types[0]


def model_inquiry(
    name: str, dtype: ScalarType, location: SourceLocation
) -> Literal:
    """Inquiries depend on the declared type, never on the argument's value."""
    if name == "kind":
        return Literal(str(KIND_OF[dtype]), ScalarType.INTEGER)
    if name == "huge" and dtype is ScalarType.INTEGER:
        return Literal(str(INTEGER_MAX), dtype)
    if dtype not in REAL_TYPES:
        raise CompilationError(
            f"invalid argument types for intrinsic {name.upper()}", location
        )
    binary32 = dtype is ScalarType.REAL32
    values = {
        "epsilon": 2.0 ** (-23 if binary32 else -52),
        "tiny": 2.0 ** (-126 if binary32 else -1022),
        "huge": float.fromhex(
            "0x1.fffffep+127" if binary32 else "0x1.fffffffffffffp+1023"
        ),
    }
    return Literal(repr(values[name]), dtype)
