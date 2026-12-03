"""Whether two array sections with symbolic bounds must share an element."""

from __future__ import annotations

from collections.abc import Iterable

import islpy as isl

from compiler.analysis.dependence import Affine, free_affine
from compiler.ir import Binary, Expr, walk_expr

from .analysis import Box


def _divides(expression: Expr) -> bool:
    return any(
        isinstance(node, Binary) and node.operator == "/"
        for node in walk_expr(expression)
    )


def _differences(ranges: Iterable[tuple[Expr, Expr]]) -> list[Affine] | None:
    """``upper - lower`` for each range ``(lower, upper)``; None where a bound is not affine.

    A bound that divides is not taken as affine, even where it divides two constants.
    """
    result: list[Affine] = []
    for lower, upper in ranges:
        high, low = free_affine(upper), free_affine(lower)
        if high is None or low is None or _divides(upper) or _divides(lower):
            return None
        result.append(high.add(low.scale(-1)))
    return result


def must_overlap(
    first: Box, second: Box, nonempty: Iterable[tuple[Expr, Expr]] = ()
) -> bool:
    """Whether the boxes ``first`` and ``second`` of one array share an element whatever their bounds are.

    ``nonempty`` lists ``(lower, upper)`` ranges known to hold a value, as the
    loops of a nest that runs do; they are what relates the symbols in the
    bounds to each other. The answer is True as well when it cannot be
    decided because a bound is not an affine integer expression.
    """
    facts = _differences(nonempty)
    # Two boxes share an element where, along each dimension, each starts before the other ends.
    wanted = _differences(
        pair
        for dimension in range(len(first.lower))
        for pair in (
            (first.lower[dimension], second.upper[dimension]),
            (second.lower[dimension], first.upper[dimension]),
        )
    )
    if facts is None or wanted is None:
        return True
    names = sorted(
        {name for item in (*facts, *wanted) for name, _ in item.terms}
    )
    prefix = "[" + ", ".join(names) + "] -> { : "
    known = isl.Set(
        prefix
        + " and ".join(f"{item} >= 0" for item in facts or [Affine()])
        + " }"
    )
    overlap = isl.Set(
        prefix + " and ".join(f"{item} >= 0" for item in wanted) + " }"
    )
    return known.is_subset(overlap)
