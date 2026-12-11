"""What a relation reaches from given items, in turn: the calls of procedures, the parents of types."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping


def closure[T: Hashable](
    seeds: Iterable[T], step: Callable[[T], Iterable[T]]
) -> list[T]:
    """The seeds and what ``step`` reaches from them in turn, each once, in the order they are taken up.

    The items wait on a stack: the last seed is taken up first, and the last
    of what ``step`` gives for an item next.
    """
    found: dict[T, None] = {}
    pending = list(seeds)
    while pending:
        item = pending.pop()
        if item not in found:
            found[item] = None
            pending += step(item)
    return list(found)


def inverse[T: Hashable](edges: Mapping[T, Iterable[T]]) -> dict[T, set[T]]:
    """The edges the other way round: by each item they lead to, the items they lead from."""
    found: dict[T, set[T]] = {}
    for source, targets in edges.items():
        for target in targets:
            found.setdefault(target, set()).add(source)
    return found
