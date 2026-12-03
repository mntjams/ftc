"""Drop the assignments in loops to scalars whose values nothing reads.

Every scalar that a function assigns is its own: a dummy argument that it
could write is not accepted, and it names no variable of a module. What it
leaves in one is lost when it returns. An assignment whose value no later
statement reads, in this pass of a loop or a later one, then changes
nothing the function does; nor does a branch left with nothing in it. Such
dead code may still read arrays, and a nest whose iterations read what
others write is no region even where the values read go nowhere. The
assignments outside loops stay: what they read takes no part in a nest.

    if (n > 0) then
      a(i) = t / n
    else
      t = a(i - 1) + a(i + 1)   ! t is not read again
    end if
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import replace

from compiler.analysis.effects import header_reads
from compiler.ir import (
    Assignment,
    Block,
    FunctionIR,
    If,
    Loop,
    Reference,
    Statement,
    Symbol,
    referenced_symbols,
    statement_reads,
)


def without_dead_assignments(function: FunctionIR) -> FunctionIR:
    """The function without the assignments to scalars whose values nothing reads; the function itself where
    there are none."""
    body, _live = _block(function.body, frozenset(), looped=False)
    return function if body is function.body else replace(function, body=body)


def _block(
    block: Block, live: AbstractSet[Symbol], *, looped: bool
) -> tuple[Block, frozenset[Symbol]]:
    """The block without its dead assignments, given what is read after it, and what is read before it; only
    a block in a loop, ``looped``, loses its assignments."""
    kept: list[Statement] = []
    changed = False
    current = frozenset(live)
    for statement in reversed(block.statements):
        rewritten, current = _statement(statement, current, looped=looped)
        changed |= rewritten is not statement
        if rewritten is not None:
            kept.append(rewritten)
    if not changed:
        return block, current
    return Block(tuple(reversed(kept))), current


def _statement(
    statement: Statement, live: frozenset[Symbol], *, looped: bool
) -> tuple[Statement | None, frozenset[Symbol]]:
    """The statement without its dead assignments, None where nothing is left of it, and what is read before
    it, given what is read after it."""
    if isinstance(statement, Assignment):
        target = statement.target
        if isinstance(target, Reference) and not target.symbol.rank:
            if looped and target.symbol not in live:
                return None, live
            return statement, (live - {target.symbol}) | statement_reads(
                statement
            )
        return statement, live | statement_reads(statement)
    if isinstance(statement, If):
        then_body, then_live = _block(statement.then_body, live, looped=looped)
        else_body, else_live = _block(statement.else_body, live, looped=looped)
        if looped and not then_body.statements and not else_body.statements:
            return None, live
        rewritten = (
            statement
            if then_body is statement.then_body
            and else_body is statement.else_body
            else replace(statement, then_body=then_body, else_body=else_body)
        )
        return rewritten, then_live | else_live | referenced_symbols(
            statement.condition
        )
    return _loop(statement, live)


def _loop(
    loop: Loop, live: frozenset[Symbol]
) -> tuple[Loop | None, frozenset[Symbol]]:
    """The loop without its dead assignments, None where nothing is left of it, and what is read before it."""
    header = header_reads(loop)
    # What the body reads before it assigns it in one iteration may be what it assigned in the last.
    after = live | {loop.iterator}
    carried = frozenset[Symbol]()
    while True:
        body, start = _block(loop.body, after | carried, looped=True)
        if start <= carried:
            break
        carried = carried | start
    if not body.statements and loop.iterator not in live:
        return None, live
    rewritten = loop if body is loop.body else replace(loop, body=body)
    # The loop may run no iteration: what is read after it may be what came before.
    return rewritten, ((start | live) - {loop.iterator}) | header
