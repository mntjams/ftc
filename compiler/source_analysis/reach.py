"""
What a relation reaches from given items, in turn: the calls of routines, the
parents of types.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping


def compute_closure[T: Hashable](
    seeds: Iterable[T], step: Callable[[T], Iterable[T]]
) -> list[T]:
    """
    List the seeds and what ``step`` reaches from them in turn.

    Each item is listed once, in the order the items are taken up. The items
    wait on a stack: the last seed is taken up first, and the last of what
    ``step`` gives for an item next.

    For the seeds ``a`` and ``b``, where ``step`` gives ``c`` and ``d`` for
    ``b`` and nothing for the others, the result is ``[b, d, c, a]``.
    """
    return list(walk_closure(seeds, step))


def walk_closure[T: Hashable](
    seeds: Iterable[T], step: Callable[[T], Iterable[T]]
) -> Iterator[T]:
    """Yield each item of ``compute_closure`` before following its edges."""
    found: set[T] = set()
    pending = list(seeds)
    while pending:
        item = pending.pop()
        if item not in found:
            found.add(item)
            yield item
            pending.extend(step(item))


def invert_edges[T: Hashable](
    edges: Mapping[T, Iterable[T]],
) -> dict[T, set[T]]:
    """
    Turn the edges the other way round.

    ``edges`` maps an item to the items it leads to. The result maps each item
    that an edge leads to, to the items that lead to it: for the calls
    ``{"a": ["b", "c"], "b": ["c"]}`` it gives the callers
    ``{"b": {"a"}, "c": {"a", "b"}}``.
    """
    found: dict[T, set[T]] = {}
    for source, targets in edges.items():
        for target in targets:
            found.setdefault(target, set()).add(source)
    return found
