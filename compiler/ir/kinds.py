"""The kinds of the scalar types under the supported ABI."""

from __future__ import annotations

from .nodes import ScalarType

# The kind of a default INTEGER, REAL or LOGICAL, the kind of DOUBLE PRECISION and that of a default CHARACTER.
DEFAULT_KIND = 4
DOUBLE_KIND = 8
CHARACTER_KIND = 1
KIND_OF = {
    ScalarType.INTEGER: DEFAULT_KIND,
    ScalarType.REAL32: DEFAULT_KIND,
    ScalarType.REAL: DOUBLE_KIND,
    ScalarType.LOGICAL: DEFAULT_KIND,
}
REAL_TYPES = frozenset({ScalarType.REAL32, ScalarType.REAL})
# The REAL type of each supported REAL kind.
REAL_OF_KIND = {
    KIND_OF[dtype]: dtype for dtype in (ScalarType.REAL32, ScalarType.REAL)
}


def promoted(*types: ScalarType) -> ScalarType:
    """The type of arithmetic on operands of these types: the widest REAL among them, else INTEGER."""
    if ScalarType.REAL in types:
        return ScalarType.REAL
    return (
        ScalarType.REAL32 if ScalarType.REAL32 in types else ScalarType.INTEGER
    )
