"""What a relation reaches from given items, in turn: the calls of procedures, the parents of types."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import TypeVar

_T = TypeVar("_T", bound=Hashable)


def closure(
    seeds: Iterable[_T], step: Callable[[_T], Iterable[_T]]
) -> list[_T]:
    """The seeds and what ``step`` reaches from them in turn, each once, in the order they are taken up.

    The items wait on a stack: the last seed is taken up first, and the last
    of what ``step`` gives for an item next.
    """
    found: dict[_T, None] = {}
    pending = list(seeds)
    while pending:
        item = pending.pop()
        if item not in found:
            found[item] = None
            pending += step(item)
    return list(found)


def inverse(edges: Mapping[_T, Iterable[_T]]) -> dict[_T, set[_T]]:
    """The edges the other way round: by each item they lead to, the items they lead from."""
    found: dict[_T, set[_T]] = {}
    for source, targets in edges.items():
        for target in targets:
            found.setdefault(target, set()).add(source)
    return found
