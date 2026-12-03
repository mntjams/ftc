"""Scalar liveness and structural effects, independent of dependence mathematics."""

from __future__ import annotations

from collections.abc import Iterator

from compiler.ir import (
    ArrayAccess,
    Assignment,
    Block,
    If,
    Loop,
    Reference,
    Symbol,
    block_writes,
    referenced_symbols,
    statement_reads,
    walk_expr,
)
from compiler.ir.nodes import block_read_expressions, walk_statements


def header_reads(loop: Loop) -> frozenset[Symbol]:
    return frozenset().union(
        *(
            referenced_symbols(expression)
            for expression in loop.header_expressions()
        )
    )


def header_values(loop: Loop) -> frozenset[Symbol]:
    """The variables whose values the loop's header reads: not the arrays of which it takes an extent alone."""
    return frozenset(
        node.symbol
        for expression in loop.header_expressions()
        for node in walk_expr(expression)
        if isinstance(node, (Reference, ArrayAccess))
    )


def all_loops(block: Block) -> Iterator[Loop]:
    return (
        statement
        for statement in walk_statements(block)
        if isinstance(statement, Loop)
    )


def assignments(block: Block) -> Iterator[Assignment]:
    return (
        statement
        for statement in walk_statements(block)
        if isinstance(statement, Assignment)
    )


def mapped_prefix(loop: Loop) -> tuple[tuple[Loop, ...], Block]:
    """Map a rectangular perfect prefix; retain the remaining ordered body."""
    loops, body = [loop], loop.body
    written = block_writes(body)
    while len(body.statements) == 1 and isinstance(body.statements[0], Loop):
        inner = body.statements[0]
        if header_values(inner) & (written | {item.iterator for item in loops}):
            break
        loops.append(inner)
        body = inner.body
    return tuple(loops), body


def definite_writes(block: Block) -> frozenset[Symbol]:
    """Scalars defined on every control-flow path, excluding possibly empty loops."""
    defined: set[Symbol] = set()
    for statement in block.statements:
        if isinstance(statement, Assignment) and isinstance(
            statement.target, Reference
        ):
            defined.add(statement.target.symbol)
        elif isinstance(statement, If):
            defined.update(
                definite_writes(statement.then_body)
                & definite_writes(statement.else_body)
            )
        elif isinstance(statement, Loop):
            defined.add(statement.iterator)
    return frozenset(defined)


def upward_reads(block: Block) -> frozenset[Symbol]:
    reads, defined = set[Symbol](), set[Symbol]()
    for statement in block.statements:
        if isinstance(statement, Assignment):
            reads.update(statement_reads(statement) - defined)
            if isinstance(statement.target, Reference):
                defined.add(statement.target.symbol)
        elif isinstance(statement, If):
            incoming = (
                referenced_symbols(statement.condition)
                | upward_reads(statement.then_body)
                | upward_reads(statement.else_body)
            )
            reads.update(incoming - defined)
            defined.update(
                definite_writes(statement.then_body)
                & definite_writes(statement.else_body)
            )
        else:
            incoming = header_reads(statement) | (
                upward_reads(statement.body) - {statement.iterator}
            )
            reads.update(incoming - defined)
            defined.add(statement.iterator)
    return frozenset(reads)


def array_effects(
    block: Block,
) -> tuple[tuple[Symbol, ...], tuple[Symbol, ...]]:
    """Read data, excluding SIZE metadata; writes conservatively union branches."""
    reads = {
        node.symbol
        for expression in block_read_expressions(block)
        for node in walk_expr(expression)
        if isinstance(node, ArrayAccess)
    }
    writes = {
        statement.target.symbol
        for statement in assignments(block)
        if isinstance(statement.target, ArrayAccess)
    }
    return tuple(sorted(reads, key=lambda s: s.id)), tuple(
        sorted(writes, key=lambda s: s.id)
    )
