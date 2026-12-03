"""Fuse equal-domain independent nests after checked scalar setup motion.

For individually independent regions with equal domains, concatenating their
bodies preserves the order of every same-coordinate operation. A fresh proof
that the combined body has no cross-coordinate conflicts therefore certifies
both source-pass order preservation and its proposed parallel schedule.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from typing import NamedTuple, overload

from compiler.analysis import (
    Affine,
    ParallelizationError,
    build_execution_plan,
    plan_function,
)
from compiler.analysis.dependence import free_affine
from compiler.analysis.planning import ProofCache
from compiler.driver.options import DEFAULT_OPTIONS, CompilerOptions
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    ConditionalRegion,
    ExecutionPlan,
    Expr,
    FunctionIR,
    HostBlock,
    If,
    Loop,
    ParallelRegion,
    Reference,
    Statement,
    Symbol,
    block_reads,
    block_writes,
    referenced_symbols,
    statement_reads,
    walk_expr,
)
from compiler.ir.integers import INTEGER_MAX, constant_integer

from .dead import without_dead_assignments


@overload
def _substitute(value: Block, bindings: Mapping[Symbol, Expr]) -> Block: ...
@overload
def _substitute(value: object, bindings: Mapping[Symbol, Expr]) -> object: ...
def _substitute(value: object, bindings: Mapping[Symbol, Expr]) -> object:
    """Translate the reads of the bound symbols into their expressions; the symbols themselves, as declarations
    and loop variables name them, stay."""
    if isinstance(value, Reference):
        return bindings.get(value.symbol, value)
    if isinstance(value, Symbol):
        return value
    if isinstance(value, tuple):
        return tuple(_substitute(item, bindings) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                field.name: _substitute(getattr(value, field.name), bindings)
                for field in fields(value)
            },
        )
    return value


def _domain_bindings(
    left: ParallelRegion, right: ParallelRegion
) -> dict[Symbol, Expr] | None:
    if len(left.loops) != len(right.loops):
        return None
    bindings: dict[Symbol, Expr] = {}
    mapped = {loop.iterator for loop in (*left.loops, *right.loops)}
    for a, b in zip(left.loops, right.loops, strict=True):
        stride = constant_integer(a.step_expression())
        if (
            stride is None
            or stride == 0
            or stride != constant_integer(b.step_expression())
        ):
            return None
        bounds = (a.lower, a.upper, b.lower, b.upper)
        # Header references denote values before iteration starts. Renaming a
        # self-referential lower/upper bound would conflate distinct snapshots.
        if any(referenced_symbols(bound) & mapped for bound in bounds):
            return None
        if any(
            isinstance(node, ArrayAccess)
            for bound in bounds
            for node in walk_expr(bound)
        ):
            return None
        if a.lower == b.lower and a.upper == b.upper:
            bindings[b.iterator] = Reference(a.iterator)
            continue
        # Equal constant-width, ascending intervals may have different origins.
        # Reconstruct the second iterator through a nonnegative ordinal. Its
        # subtraction fits INTEGER, and its addition stays inside the original
        # second loop's interval. Do not form a potentially overflowing delta
        # between two distant origins or generalize this to runtime trip counts.
        if stride != 1:
            return None
        widths: list[Affine] = []
        for loop in (a, b):
            upper, lower = free_affine(loop.upper), free_affine(loop.lower)
            if upper is None or lower is None:
                return None
            widths.append(upper.add(lower.scale(-1)))
        if (
            widths[0] != widths[1]
            or widths[0].terms
            or not 0 <= widths[0].constant <= INTEGER_MAX
        ):
            return None
        # Shifted-origin reconstruction references a.lower and b.lower inside
        # the fused body; if either body writes a bound symbol, substituting it
        # would read the overwritten value instead of the loop-entry value.
        if (referenced_symbols(a.lower) | referenced_symbols(b.lower)) & (
            block_writes(left.body) | block_writes(right.body)
        ):
            return None
        bindings[b.iterator] = Binary(
            "+", b.lower, Binary("-", Reference(a.iterator), a.lower)
        )
    return bindings


def _can_hoist(assignments: Sequence[Statement], crossed: Statement) -> bool:
    reads = statement_reads(crossed)
    writes = block_writes(Block((crossed,)))
    for assignment in assignments:
        if not isinstance(assignment, Assignment) or not isinstance(
            assignment.target, Reference
        ):
            return False
        if (
            assignment.target.symbol.parameter
            or assignment.target.symbol in reads | writes
        ):
            return False
        if any(
            isinstance(node, ArrayAccess)
            for node in walk_expr(assignment.value)
        ):
            return False
        if statement_reads(assignment) & writes:
            return False
    # Assignments keep their relative order. Semantic validation of the
    # candidate checks availability at the destination as well.
    return True


def _merge(
    left: ParallelRegion, right: ParallelRegion, bindings: Mapping[Symbol, Expr]
) -> Loop:
    body = Block(
        (*left.body.statements, *_substitute(right.body, bindings).statements)
    )
    for loop in reversed(left.loops):
        merged = replace(loop, body=body)
        body = Block((merged,))
    return merged


def _regions(plan: ExecutionPlan, block: Block) -> dict[int, ParallelRegion]:
    """The regions of a plan by the identity of the loop statement of ``block`` that each was made of.

    The planner makes a step of each statement but the assignments, in
    order, and plans the branches of a condition apart. A region's own loops
    may be new ones: an interchange builds the nest anew.
    """
    found: dict[int, ParallelRegion] = {}
    steps = [step for step in plan.steps if not isinstance(step, HostBlock)]
    statements = [
        statement
        for statement in block.statements
        if not isinstance(statement, Assignment)
    ]
    for step, statement in zip(steps, statements, strict=True):
        if isinstance(step, ConditionalRegion) and isinstance(statement, If):
            found.update(_regions(step.then_plan, statement.then_body))
            found.update(_regions(step.else_plan, statement.else_body))
        elif isinstance(step, ParallelRegion):
            found[id(statement)] = step
    return found


def _host_blocks(block: Block) -> Iterator[Block]:
    """Visit host branch bodies, never the bodies of loops."""
    yield block
    for statement in block.statements:
        if isinstance(statement, If):
            yield from _host_blocks(statement.then_body)
            yield from _host_blocks(statement.else_body)


class _Pair(NamedTuple):
    """Two nests of one block of host statements, with nothing but assignments between them."""

    block: Block
    first: int
    second: int


def _candidate_pairs(
    block: Block, regions: Mapping[int, ParallelRegion]
) -> Iterator[_Pair]:
    for current in _host_blocks(block):
        statements = current.statements
        for index, statement in enumerate(statements):
            if id(statement) not in regions:
                continue
            next_index = index + 1
            while next_index < len(statements) and isinstance(
                statements[next_index], Assignment
            ):
                next_index += 1
            if (
                next_index < len(statements)
                and id(statements[next_index]) in regions
            ):
                yield _Pair(current, index, next_index)


def _replace_host_block(block: Block, old: Block, new: Block) -> Block:
    """Replace one branch while retaining all unaffected source-loop identities."""
    if block is old:
        return new
    statements: list[Statement] = []
    changed = False
    for statement in block.statements:
        if isinstance(statement, If):
            then_body = _replace_host_block(statement.then_body, old, new)
            else_body = _replace_host_block(statement.else_body, old, new)
            if (
                then_body is not statement.then_body
                or else_body is not statement.else_body
            ):
                statement = replace(
                    statement, then_body=then_body, else_body=else_body
                )
                changed = True
        statements.append(statement)
    return replace(block, statements=tuple(statements)) if changed else block


def optimize_function(
    function: FunctionIR, *, options: CompilerOptions = DEFAULT_OPTIONS
) -> tuple[FunctionIR, ExecutionPlan]:
    """Return a transformed function and freshly checked execution plan."""
    proofs = ProofCache()
    function = without_dead_assignments(function)
    # The nests that are no region as they stand are split first: the passes join what may be joined again.
    function, plan = plan_function(function, options=options, proofs=proofs)
    if not options.opt_level:
        return function, replace(
            plan,
            reports=(
                *plan.reports,
                "optimization: disabled (source regions retained)",
            ),
        )

    # Only parallel-proof failures are optimization skip reasons.
    reports: list[str] = list(plan.reports)
    while True:
        regions = _regions(plan, function.body)
        changed = False
        for block, index, next_index in _candidate_pairs(
            function.body, regions
        ):
            statements = block.statements
            statement = statements[index]
            left, right = (
                regions[id(statement)],
                regions[id(statements[next_index])],
            )
            label = f"fusion at {statement.location} and {statements[next_index].location}"
            bindings = _domain_bindings(left, right)
            if bindings is None:
                reports.append(
                    f"{label}: skipped (different domains, runtime strides, or iterator/array-valued bounds)"
                )
                continue
            # Reusing the first nest's induction identities must not capture
            # a private scalar or retained serial induction in the second body.
            if {loop.iterator for loop in left.loops} & set(
                right.private_symbols
            ):
                reports.append(
                    f"{label}: skipped (mapped iterator conflicts with second-region private scalar)"
                )
                continue
            setup = statements[index + 1 : next_index]
            if not _can_hoist(setup, statement):
                reports.append(
                    f"{label}: skipped (intervening effects prevent scalar motion)"
                )
                continue
            # A scalar value escaping either original body must not become a
            # per-point value merely because two source passes are combined.
            # The original right-region proof already establishes that each
            # private scalar is defined before every per-iteration read and
            # has no escaping value. Reusing such a temporary's source name
            # does not carry a value between passes.
            if block_writes(left.body) & block_reads(right.body) - {
                s for s in function.symbols if s.rank
            } - set(right.private_symbols):
                reports.append(
                    f"{label}: skipped (scalar lifetime crosses source passes)"
                )
                continue
            fused = _merge(left, right, bindings)
            candidate_block = Block(
                (
                    *statements[:index],
                    *setup,
                    fused,
                    *statements[next_index + 1 :],
                )
            )
            candidate: FunctionIR = replace(
                function,
                body=_replace_host_block(function.body, block, candidate_block),
            )
            try:
                checked = build_execution_plan(
                    candidate, options=options, proofs=proofs
                )
            except ParallelizationError as error:
                reports.append(f"{label}: skipped ({error.message})")
                continue
            candidate_regions = _regions(checked, candidate.body)
            preserved = set(regions) - {
                id(statement),
                id(statements[next_index]),
            }
            if id(fused) not in candidate_regions or not preserved <= set(
                candidate_regions
            ):
                reports.append(
                    f"{label}: skipped (combined parallel independence not proved)"
                )
                continue
            # Combined, the passes must not run fewer of their loops in parallel than each did.
            if len(candidate_regions[id(fused)].loops) != len(left.loops):
                reports.append(
                    f"{label}: skipped (combined parallel independence holds for fewer loops)"
                )
                continue
            # Passes that are independent whatever their scalars are stay so: combined, they must not come
            # to depend on a condition that the entry would then have to check, and could fail.
            if set(candidate_regions[id(fused)].assumptions) - {
                *left.assumptions,
                *right.assumptions,
            }:
                reports.append(
                    f"{label}: skipped (combined independence holds only for some scalar values)"
                )
                continue
            reports.append(
                f"{label}: applied; moved {len(setup)} scalar setup assignment(s)"
            )
            function, plan = candidate, checked
            changed = True
            break
        if not changed:
            return function, replace(
                plan, reports=tuple(dict.fromkeys((*plan.reports, *reports)))
            )
