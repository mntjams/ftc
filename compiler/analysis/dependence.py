"""
Scalar lifetime checks and conservative ISL parallel-legality analysis.

The original execution order is retained. Ordered memory conflicts are
sufficient for proving independence; no value-based dependence removal or
scheduling is done.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from functools import reduce
from types import MappingProxyType
from typing import NamedTuple

import islpy as isl

from compiler.driver.options import (
    NO_CHECKED_TUPLES,
    CheckedTuples,
    IndependentLoop,
)
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    Expr,
    If,
    IntrinsicCall,
    Literal,
    Loop,
    ParallelRegion,
    Reference,
    RegionReport,
    ScalarType,
    Size,
    SourceLocation,
    Symbol,
    Unary,
    block_reads,
    block_writes,
    list_referenced_symbols,
    statement_reads,
    substitute_reads,
    walk_expr,
)
from compiler.ir.integers import (
    evaluate_integer,
    fits_integer,
    make_integer,
)
from compiler.ir.intrinsics import make_conversion
from compiler.ir.nodes import walk_statements

from . import effects
from .affine import (
    _SIZE,
    Affine,
    Constraints,
    convert_to_model,
    name_value,
)
from .affine import (
    convert_to_affine as convert_to_affine,
)
from .affine import (
    convert_to_free_affine as convert_to_free_affine,
)
from .affine import (
    name_size as name_size,
)
from .proof import ParallelizationError
from .semantics import check_expression_type

# The first letters of the names in the relations of a region: of the axis of a
# loop and of the term that orders its iterations, of an event, of an array, and
# of a subscript that is not known.
# For example ``q0``, ``r0``, ``S3``, ``A7`` and ``u1``.
_AXIS, _ORDER, _EVENT, _ARRAY, _ANY = "q", "r", "S", "A", "u"

# The first letter of the value of an element of another array, as a coordinate
# of an array's elements.
_VALUE = "w"

# The kinds of conflict between two accesses to one element, by which of them
# comes first.
CONFLICT_KINDS = ("RAW", "WAR", "WAW")

# No loop of which the source promised that its iterations are independent (see
# ``prove_region``).
NO_PROMISES: Mapping[int, IndependentLoop] = MappingProxyType({})


def _read_event_index(relation: isl.Map, side: isl.dim_type) -> int:
    """
    Read the index of the event whose instances are on one side of a relation
    of the model.

    For a side whose instances are named ``S3``: 3.
    """
    return int(relation.get_tuple_name(side).removeprefix(_EVENT))


def find_ordered_conflicts(
    reads: isl.UnionMap, writes: isl.UnionMap, schedule: isl.UnionMap
) -> dict[str, isl.UnionMap]:
    """
    Find the pairs of statement instances that conflict, by kind of conflict.

    Each relation maps earlier statement instances to later conflicting
    instances.

    Only statements that touch the same array can conflict, so only their order
    is worked out: a body with many statements (inlined routines, say) would
    otherwise order every pair of them.
    """
    schedule = schedule.intersect_domain(reads.domain().union(writes.domain()))
    meeting = {
        "RAW": writes.apply_range(reads.reverse()),
        "WAR": reads.apply_range(writes.reverse()),
        "WAW": writes.apply_range(writes.reverse()),
    }
    before = _order_related_pairs(schedule, meeting.values())
    return {
        kind: relation.intersect(before) for kind, relation in meeting.items()
    }


def _select_agreeing(pairs: isl.Map, axes: Iterable[int]) -> isl.Map:
    """
    Select the pairs of instances of a relation whose coordinates are the same
    on each of the axes.
    """
    return reduce(
        lambda kept, axis: kept.equate(
            isl.dim_type.in_, axis, isl.dim_type.out, axis
        ),
        axes,
        pairs,
    )


def _measure_rows(iterations: isl.Set) -> list[isl.Set]:
    """
    Measure the distances between the iterations of each loop within one row,
    where the counters of the loops around it stay fixed.

    For ``do i = 1, n``: 1 to ``n - 1``.
    """
    pairs = isl.Map.from_domain_and_range(iterations, iterations)
    depth = iterations.dim(isl.dim_type.set)
    return [
        _select_agreeing(pairs, range(axis))
        .order_lt(isl.dim_type.in_, axis, isl.dim_type.out, axis)
        .deltas()
        .project_out(isl.dim_type.set, axis + 1, depth - axis - 1)
        .project_out(isl.dim_type.set, 0, axis)
        for axis in range(depth)
    ]


def _is_capped(spans: isl.Set) -> bool:
    """
    Tell whether a loop runs at most a constant number of iterations per row.

    ``spans`` holds each distance between two iterations of a row, together with
    the loop's step. The number is constant where each step has a greatest
    distance, whatever the parameters are.

    For ``do i = 1, n, s``, it is where ``n <= 4`` or ``n <= 4*s``, but not
    where ``n >= m``.
    """
    spans = spans.project_out(
        isl.dim_type.param, 0, spans.dim(isl.dim_type.param)
    )

    # ISL looks for a bound at each value of a parameter, here the step.
    # It would also want one for each unknown that the projection leaves.
    return (
        spans.move_dims(isl.dim_type.param, 0, isl.dim_type.set, 1, 1)
        .remove_divs()
        .is_bounded()
    )


def _list_pieces(relation: isl.UnionMap) -> list[isl.Map]:
    """
    List the maps of a relation, one for each pair of statements it relates.
    """
    maps = relation.get_map_list()
    return [maps.get_at(index) for index in range(maps.n_map())]


def _read_statement_key(
    piece: isl.Map, side: isl.dim_type
) -> tuple[str | None, int]:
    """
    Read what tells the statement on one side of a map from the others.

    That is its name and its number of coordinates.
    """
    return piece.get_tuple_name(side), piece.dim(side)


def _order_related_pairs(
    schedule: isl.UnionMap, relations: Iterable[isl.UnionMap]
) -> isl.UnionMap:
    """
    Order the instances of each pair of statements that some relation relates.

    Returns the pairs of instances of which the first runs before the second.

    Statements that share no element need no order, and most pairs of the
    statements of a large body share none: ordering every pair takes time by
    the square of their number.
    """
    times = {
        _read_statement_key(piece, isl.dim_type.in_): isl.UnionMap.from_map(
            piece
        )
        for piece in _list_pieces(schedule)
    }

    sinks: dict[tuple[str | None, int], set[tuple[str | None, int]]] = {}
    for relation in relations:
        for piece in _list_pieces(relation):
            sinks.setdefault(
                _read_statement_key(piece, isl.dim_type.in_), set()
            ).add(_read_statement_key(piece, isl.dim_type.out))

    before: isl.UnionMap | None = None
    for source, later in sinks.items():
        ends = [times[sink] for sink in sorted(later, key=str) if sink in times]
        if source not in times or not ends:
            continue

        order = times[source].lex_lt_union_map(reduce(isl.UnionMap.union, ends))
        before = order if before is None else before.union(order)
    return schedule.lex_lt_union_map(schedule) if before is None else before


class _Fact(NamedTuple):
    """
    What a branch knows of an element of an integer array that the region does
    not write.

    Where ``mask(i, j) > 0`` holds, the element ``mask(i, j)`` is at least 1.
    """

    mask: Symbol

    # The affine values of the subscripts of the element.
    subscripts: tuple[Affine, ...]

    # The least and the greatest value the element may have.
    # None where unbounded.
    low: int | None
    high: int | None


@dataclass(frozen=True)
class _Event:
    """
    What one statement of a parallel iteration reads and writes of arrays.

    The statement is an assignment, or the header of a loop or the condition
    of a branch that reads an array.
    """

    origin: Assignment | Loop | If

    # The loops and the branches around the event.
    frame: _Frame

    reads: tuple[ArrayAccess, ...]
    writes: tuple[ArrayAccess, ...]

    # What is known of the scalars before the event: the affine values of the
    # integers, and the expressions that scalars stand for.
    environment: dict[Symbol, Affine]
    expressions: dict[Symbol, Expr]


@dataclass(frozen=True)
class _AffineRegionModel:
    """
    The model of a region: its events in their original order, and the
    relations between their instances.

    The model is not accepted yet: it never is the authority to run the region
    in parallel.
    """

    region: ParallelRegion
    events: tuple[_Event, ...]

    # The elements that the instances of the events read, and those they write.
    reads: isl.UnionMap
    writes: isl.UnionMap

    # The parts of the two relations of the accesses whose every subscript the
    # model knows.
    # None for a relation all of whose accesses are those.
    exact_reads: tuple[str, ...] | None
    exact_writes: tuple[str, ...] | None

    # When each instance runs.
    schedule: isl.UnionMap

    # The parallel iteration that each instance belongs to.
    parallel: isl.UnionMap

    # The loops around one parallel iteration.
    iteration: _Frame

    # The conflict relations, each with its kind, in the order of
    # ``CONFLICT_KINDS``.
    conflicts: tuple[tuple[str, isl.UnionMap], ...]

    # What a parameter of the relations stands for, where that is a value known
    # when the region starts.
    known: tuple[tuple[str, Expr], ...]

    # How the model's sets are written, for the instances that the loops around
    # an event run.
    space: _Space

    def select_apart(self, relation: isl.UnionMap) -> isl.UnionMap:
        """
        Select the pairs of a conflict relation whose instances stand in
        different parallel iterations.

        Only the statements that the relation names are paired by their
        iteration: a body of many scalar statements (inlined routines, say)
        would otherwise pair every two of its statements, which takes memory by
        the square of their number and says nothing.
        """
        involved = self.parallel.intersect_domain(
            relation.domain().union(relation.range())
        )
        return relation.subtract(involved.apply_range(involved.reverse()))

    def find_independence_condition(self) -> tuple[isl.Set, Expr] | None:
        """
        Find a condition on the values the region starts with under which no
        iteration conflicts with another.

        The conflict relations say for which parameter values two iterations
        touch the same element. Outside those values the region is independent.
        Each case is judged alone, and three kinds are left out:

        - A loop of the region has at most one iteration in every row, where the
          counters of the loops around it stay fixed. The case only says that
          the loop is too short to conflict with itself. Where ``n`` is 2, that
          is so for ``do i = 1+mod(j+k,2), n, 2``.
        - The case caps a loop of the region at a constant number of iterations
          per row, although the loop's own bounds do not. Only tiny grids meet
          it. For ``do i = 1, n``, that is so where ``n <= 4``. In
          ``do i = 1, 2``, no case does that.
        - A statement that takes part in a conflict does not run, because a loop
          around it has no iteration. The case only says that the region does
          not do the work that conflicts.

        Returns the condition as a set of parameter values and as an expression,
        or None when nothing is left, or when the condition needs a value that
        is not known when the region starts.

        For ``a(n + i) = a(i)`` in ``do i = 1, k``, the expression says that
        ``n`` is 0, or at least 1 and at least ``k``, or at most -1 and at most
        ``-k``.
        """
        conflicting, parties = None, set[int]()
        for _kind, relation in self.conflicts:
            bad = self.select_apart(relation)
            if not bad.is_empty():
                conflicting = (
                    bad.params()
                    if conflicting is None
                    else conflicting.union(bad.params())
                )
                maps = bad.get_map_list()
                parties.update(
                    _read_event_index(maps.get_at(index), side)
                    for index in range(maps.n_map())
                    for side in (isl.dim_type.in_, isl.dim_type.out)
                )
        if conflicting is None:
            return None

        free = (
            isl.Set.universe(conflicting.get_space())
            .subtract(conflicting)
            .coalesce()
        )
        if free.is_empty():
            return None

        known = dict(self.known)

        # Per loop of the region with several iterations in a row that run a
        # statement: the distances between them.
        apart = [
            distances
            for distances in _measure_rows(
                isl.Set.from_union_set(self.parallel.range())
            )
            if not distances.is_empty()
        ]

        # Per loop of the region that its own bounds do not cap: the distances
        # between the iterations of a row, each with the loop's step.
        uncapped = list[isl.Set]()
        for distances, step in zip(
            _measure_rows(self.space.build_run_set(self.iteration)),
            self.iteration.steps,
            strict=True,
        ):
            assert step is not None
            spans = distances.flat_product(self.space.build_step_set(step))
            if not _is_capped(spans):
                uncapped.append(spans)

        # Per statement of a conflict, the instances that the loops around it
        # run.
        runs = [
            self.space.build_run_set(self.events[index].frame)
            for index in sorted(parties)
        ]

        cases, expressions = list[isl.Set](), list[Expr]()
        for basic in free.get_basic_sets():
            case = isl.Set.from_basic_set(basic)
            if any(
                distances.intersect_params(case).is_empty()
                for distances in apart
            ):
                continue
            if any(
                _is_capped(spans.intersect_params(case)) for spans in uncapped
            ):
                continue
            if any(
                instances.intersect_params(case).is_empty()
                for instances in runs
            ):
                continue

            names = [
                basic.get_dim_name(isl.dim_type.param, index)
                for index in range(basic.dim(isl.dim_type.param))
            ]
            terms = list[Expr]()
            for constraint in basic.get_constraints():
                if basic.dim(isl.dim_type.div) and constraint.involves_dims(
                    isl.dim_type.div, 0, basic.dim(isl.dim_type.div)
                ):
                    return None

                coefficients: list[tuple[str, int]] = []
                for index, name in enumerate(names):
                    value = constraint.get_coefficient_val(
                        isl.dim_type.param, index
                    ).to_python()
                    if not value:
                        continue
                    if name is None or name not in known:
                        return None

                    coefficients.append((name, value))

                constant = constraint.get_constant_val().to_python()
                if not fits_integer(constant) or any(
                    not fits_integer(value) for _name, value in coefficients
                ):
                    return None

                total: Expr = make_integer(constant)
                for name, value in coefficients:
                    total = Binary(
                        "+",
                        total,
                        Binary("*", make_integer(value), known[name]),
                    )
                terms.append(
                    Binary(
                        "==" if constraint.is_equality() else ">=",
                        total,
                        make_integer(0),
                    )
                )
            if not terms:
                return None

            cases.append(case)
            expressions.append(
                reduce(lambda left, right: Binary(".and.", left, right), terms)
            )
        if not expressions:
            return None
        return (
            reduce(isl.Set.union, cases),
            reduce(
                lambda left, right: Binary(".or.", left, right), expressions
            ),
        )

    def report_within(self, condition: isl.Set) -> RegionReport:
        """
        Report the region where its starting values satisfy the condition.

        The report holds the model's relations restricted to those values.
        """

        def format_within(relation: isl.UnionSet | isl.UnionMap) -> str:
            return str(relation.intersect_params(condition))

        return RegionReport(
            format_within(self.parallel.domain()),
            format_within(self.reads),
            format_within(self.writes),
            format_within(self.schedule),
            *(format_within(relation) for _kind, relation in self.conflicts),
            conservative=self.region.report.conservative,
        )

    def has_no_conflict_along(self, axis: int) -> bool:
        """
        Tell whether every two instances that conflict have the same coordinate
        on the axis of a loop of the prefix.

        That loop then carries no conflict, whatever loops run inside it.
        """
        return all(
            piece.order_lt(
                isl.dim_type.in_, axis, isl.dim_type.out, axis
            ).is_empty()
            and piece.order_gt(
                isl.dim_type.in_, axis, isl.dim_type.out, axis
            ).is_empty()
            for _kind, relation in self.conflicts
            for piece in _list_pieces(relation)
        )

    def has_unpromised_conflict(self, loops: int) -> bool:
        """
        Tell whether two parallel iterations conflict where a promise does not
        say they do not.

        The promise is that the iterations of the first ``loops`` loops are
        independent. It speaks of the conflicts that the model cannot decide:
        those through an access with a subscript the model does not know,
        between two iterations of those loops. A conflict between accesses
        whose subscripts it knows stands, and so does one within an iteration
        of the promised loops, between iterations of the loops inside them.
        """
        if self.exact_reads is None and self.exact_writes is None:
            return True

        reads = (
            self.reads
            if self.exact_reads is None
            else self.space.build_union_map(self.exact_reads)
        )
        writes = (
            self.writes
            if self.exact_writes is None
            else self.space.build_union_map(self.exact_writes)
        )

        exact = find_ordered_conflicts(reads, writes, self.schedule)
        if any(
            not self.select_apart(exact[kind]).is_empty()
            for kind in CONFLICT_KINDS
        ):
            return True

        if loops >= len(self.region.loops):
            return False
        return any(
            not _select_agreeing(piece, range(loops)).is_empty()
            for _kind, relation in self.conflicts
            for piece in _list_pieces(self.select_apart(relation))
        )

    def require_unconditional(self) -> ParallelRegion:
        """
        Check that no two parallel iterations conflict, and return the region.

        Raises ParallelizationError for the first conflict found, with its
        kind, the arrays of the two statements, where they are, and a witness.
        """
        for kind, relation in self.conflicts:
            bad = self.select_apart(relation)
            if not bad.is_empty():
                mapping = bad.get_map_list().get_at(0)
                source = self.events[
                    _read_event_index(mapping, isl.dim_type.in_)
                ]
                sink = self.events[_read_event_index(mapping, isl.dim_type.out)]
                names = ", ".join(
                    sorted(
                        {
                            access.symbol.name
                            for access in (
                                *source.reads,
                                *source.writes,
                                *sink.reads,
                                *sink.writes,
                            )
                        }
                    )
                )
                conservative = self.region.report.conservative
                raise ParallelizationError(
                    f"Cannot parallelize: {kind} {'possible ' if conservative else ''}loop-carried conflict involving {names}; "
                    + (
                        "conservative dependence model; "
                        if conservative
                        else ""
                    )
                    + f"accesses at {source.origin.location} and {sink.origin.location}; "
                    f"relation {mapping}; witness {mapping.wrap().sample_point()}",
                    self.region.loops[0].location,
                    witness=str(mapping.wrap().sample_point()),
                    conservative=conservative,
                )
        return self.region


@dataclass(frozen=True)
class _Scope:
    """
    The loops whose iterations a region runs in parallel, what one iteration
    runs, and the scalars it owns.
    """

    loops: tuple[Loop, ...]
    body: Block

    # The assignments of the body, those inside its loops and branches too.
    assignments: tuple[Assignment, ...]

    # The variables of the loops that run in parallel.
    mapped: frozenset[Symbol]

    # The scalars that every iteration has for itself: those the body assigns
    # and the variables of its loops.
    private: frozenset[Symbol]


def _build_scope(loop: Loop, live: AbstractSet[Symbol], depth: int) -> _Scope:
    """
    Build the scope of the region that runs ``depth`` loops of the nest's
    prefix in parallel.

    ``live`` are the symbols that the statements after the nest read before
    they assign them: no scalar of the region may be one of them.
    Raises ParallelizationError where one is, and CompilationError where the
    body assigns the variable of a mapped loop.
    """
    loops, body = effects.split_mapped_prefix(loop)
    if depth < len(loops):
        # The prefix's inner loops run inside each parallel iteration, in their
        # order.
        loops, body = loops[:depth], loops[depth - 1].body

    assignments = tuple(effects.walk_assignments(body))
    mapped = {item.iterator for item in loops}
    scalar_writes = {
        stmt.target.symbol
        for stmt in assignments
        if isinstance(stmt.target, Reference)
    }
    private = scalar_writes | {
        item.iterator for item in effects.walk_loops(body)
    }
    if scalar_writes & mapped:
        raise CompilationError(
            "Assignments to induction variables are unsupported", loop.location
        )

    live_out = (private | mapped) & live
    if live_out:
        symbol = min(live_out, key=lambda s: s.id)
        raise ParallelizationError(
            f"Loop-written scalar '{symbol.name}' is live after the region",
            loop.location,
        )
    return _Scope(
        loops, body, assignments, frozenset(mapped), frozenset(private)
    )


class _Axis(NamedTuple):
    """
    One loop as a coordinate of the events inside it.

    For ``do i = 1, n``, with ``n`` as the parameter ``p3``: the name ``q0``,
    the constraints ``q0 >= (1)`` and ``q0 <= (0 + 1*p3)``, and the order
    ``q0``.
    """

    name: str

    # The constraints that keep the coordinate inside the loop's bounds.
    constraints: tuple[str, ...]

    # The term that orders the loop's iterations, and the constraints that
    # define it where it is a name of its own.
    order: str
    order_conditions: tuple[str, ...]

    # The value of the loop's step.
    # None where it is not known, which happens only inside an iteration.
    step: Affine | None


@dataclass(frozen=True)
class _Frame:
    """Where a statement stands: the loops and the branches around it."""

    # The value of each loop variable around the statement, as its axis.
    active: Mapping[Symbol, Affine]

    # The names of the axes of the loops around the statement, outermost first.
    coordinates: tuple[str, ...] = ()

    # The constraints of the loops and the branches around the statement.
    # A branch whose predicate is not affine has none.
    conditions: tuple[str, ...] = ()

    # The constraints of the loops alone.
    extent: tuple[str, ...] = ()

    # The step of each loop, or None where it is not known.
    steps: tuple[Affine | None, ...] = ()

    # The terms of the time at which the statement runs, outermost first: the
    # order of each loop around it and its position in each block.
    # For the first statement of the body of one loop: ``("q0", "0")``.
    order: tuple[str, ...] = ()

    # The constraints that define the orders that are names of their own.
    order_conditions: tuple[str, ...] = ()

    # What the branches around the statement know of elements of integer arrays.
    facts: tuple[_Fact, ...] = ()

    def descend_to(self, *position: str) -> _Frame:
        """
        Make the frame of what stands at the position inside this one, in
        execution order.
        """
        return replace(self, order=(*self.order, *position))

    def add_condition(self, predicate: str | None) -> _Frame:
        """
        Make the frame of a branch that the predicate selects.

        A predicate that is not known, None, selects everything.
        """
        return (
            self
            if predicate is None
            else replace(self, conditions=(*self.conditions, predicate))
        )

    def add_facts(self, facts: Sequence[_Fact]) -> _Frame:
        """Make the frame of a branch that knows the facts of elements."""
        return replace(self, facts=(*self.facts, *facts)) if facts else self

    def enter_loop(self, iterator: Symbol, axis: _Axis) -> _Frame:
        """
        Make the frame of the body of a loop with the iterator, whose
        coordinate is the axis.
        """
        return _Frame(
            {**self.active, iterator: Affine.make_variable(axis.name)},
            (*self.coordinates, axis.name),
            (*self.conditions, *axis.constraints),
            (*self.extent, *axis.constraints),
            (*self.steps, axis.step),
            (*self.order, axis.order),
            (*self.order_conditions, *axis.order_conditions),
            self.facts,
        )

    def make_event(
        self,
        origin: Assignment | Loop | If,
        reads: tuple[ArrayAccess, ...],
        writes: tuple[ArrayAccess, ...],
        scalars: _Scalars,
    ) -> _Event:
        """
        Make the event of a statement in this frame, with what is known of the
        scalars before it.
        """
        return _Event(
            origin,
            self,
            reads,
            writes,
            dict(scalars.values),
            dict(scalars.definitions),
        )


@dataclass
class _Scalars:
    """
    What is known of the scalars before a statement of one parallel iteration.
    """

    # The integers that are affine in the parameters and the axes.
    values: dict[Symbol, Affine]

    # The expressions that scalars stand for, with the definitions before them
    # substituted.
    # Each has the scalar type of its scalar: where an assignment converts the
    # value, the expression converts it too.
    # Where ``k = x`` sets an INTEGER from a REAL, ``k`` stands for ``int(x)``.
    definitions: dict[Symbol, Expr]

    # The scalars that have a value on every path to the statement.
    available: set[Symbol]

    def copy(self) -> _Scalars:
        return _Scalars(
            dict(self.values), dict(self.definitions), set(self.available)
        )

    def drop_readers(self, symbols: AbstractSet[Symbol]) -> None:
        """
        Forget the definitions that read one of the symbols, which has changed.
        """
        for key in [
            k
            for k, expr in self.definitions.items()
            if list_referenced_symbols(expr) & symbols
        ]:
            self.definitions.pop(key, None)

    def forget(self, symbols: AbstractSet[Symbol]) -> None:
        """
        Forget the values of the symbols and what reads them: a branch or a loop
        may have changed them.
        """
        for symbol in symbols:
            self.values.pop(symbol, None)
            self.definitions.pop(symbol, None)
        self.drop_readers(symbols)

    def enter_loop(self, loop: Loop) -> _Scalars:
        """
        Keep what is known in every iteration of the loop's body.

        Returns it as a new record: this one stays as it is.

        Scalar recurrences run sequentially within one mapped iteration, but
        their values cannot be modeled as one affine substitution reused for
        every iteration of the loop.
        """
        carried = block_writes(loop.body) & effects.collect_upward_reads(
            loop.body
        )
        changing = carried | {loop.iterator}
        return _Scalars(
            {
                symbol: value
                for symbol, value in self.values.items()
                if symbol not in carried
            },
            {
                symbol: value
                for symbol, value in self.definitions.items()
                if symbol not in changing
                and not (list_referenced_symbols(value) & changing)
            },
            self.available | {loop.iterator},
        )


class _Access(NamedTuple):
    """One access of an event to an array."""

    # The index of the event among the events of the model.
    event: int

    # "read" or "write".
    kind: str

    symbol: Symbol

    # The subscripts with the scalar definitions before the event substituted.
    subscripts: tuple[Expr, ...]

    # The affine value of each subscript.
    # None where it has none.
    values: tuple[Affine | None, ...]

    # The value of each loop variable around the event, as its axis.
    active: Mapping[Symbol, Affine]


def _list_array_reads(expressions: Iterable[Expr]) -> tuple[ArrayAccess, ...]:
    return tuple(
        node
        for expression in expressions
        for node in walk_expr(expression)
        if isinstance(node, ArrayAccess)
    )


def _may_trap(node: Expr) -> bool:
    """
    Tell whether the node is a division or remainder that may trap.

    It may where its divisor may be 0, or -1 under the most negative dividend.
    Only a divisor that is an integer literal over 1 rules both out.
    """
    if isinstance(node, Binary) and node.operator == "/":
        divisor = node.right
    elif isinstance(node, IntrinsicCall) and node.name.lower() in {
        "mod",
        "modulo",
    }:
        divisor = node.arguments[-1]
    else:
        return False

    return not (
        isinstance(divisor, Literal)
        and divisor.dtype is ScalarType.INTEGER
        and re.fullmatch(r"\d+", divisor.value)
        and int(divisor.value) > 1
    )


def _is_fixed(expression: Expr, start_values: AbstractSet[Symbol]) -> bool:
    """
    Tell whether the expression is built from nothing but total integer
    operations on values the region starts with.
    """
    nodes = tuple(walk_expr(expression))
    if any(isinstance(node, (ArrayAccess, Size)) for node in nodes):
        return False
    if any(_may_trap(node) for node in nodes):
        return False
    return (
        bool(list_referenced_symbols(expression))
        and list_referenced_symbols(expression) <= start_values
    )


# The relations of an affine predicate, by the operators that state them.
_RELATIONS = {"==": "=", "/=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}

# The words of ISL for the logical operators of Fortran.
_CONNECTIVES = {".and.": "and", ".or.": "or"}

# The relation with its operands swapped, and the one that holds where it fails.
_REVERSED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
_NEGATED = {"=": "!=", "!=": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}


class _EventModel:
    """
    The statements of one parallel iteration of a region as events: each with
    the loops and branches around it, the arrays it reads and writes, and what
    is known of the scalars before it.

    Building it names every axis and every parameter that the relations of the
    region are stated in, and notes where the model is wider than the source.
    """

    def __init__(self, scope: _Scope, defined: AbstractSet[Symbol]) -> None:
        self.scope, self.defined = scope, defined
        self.events: list[_Event] = []

        # The symbols that the region takes from outside.
        self.captured: set[Symbol] = set()

        # The names of the parameters that the relations of the region are
        # stated in.
        self.parameters: set[str] = set()

        # Whether a bound, a stride, a predicate or a subscript is modeled wider
        # than it is.
        self.conservative = False

        # The names of the subscripts that are one unknown value while the
        # region runs.
        self.unknown: dict[Expr, str] = {}

        # The number of the axes named so far.
        self._axes = 0

    def check_reads(
        self,
        symbols: AbstractSet[Symbol],
        available: AbstractSet[Symbol],
        location: SourceLocation,
    ) -> None:
        """
        Check that each scalar among the symbols has a value where it is read.

        ``available`` are the scalars that have a value there. Arrays, and
        scalars whose value comes from before the region, are noted as taken
        from outside.
        Raises ParallelizationError for a scalar of the iteration that is read
        before the iteration defines it, and CompilationError for a scalar
        that nothing defined.
        """
        for symbol in sorted(symbols, key=lambda s: s.id):
            if symbol.rank:
                self.captured.add(symbol)
            elif symbol in self.scope.private:
                if symbol not in available:
                    raise ParallelizationError(
                        f"Scalar '{symbol.name}' is read before its per-iteration definition (reduction or carried value)",
                        location,
                    )
            elif symbol not in available:
                if symbol not in self.defined:
                    raise CompilationError(
                        f"Scalar '{symbol.name}' is read before definition",
                        location,
                    )
                self.captured.add(symbol)

    def convert_and_note_parameters(
        self,
        expression: Expr,
        values: Mapping[Symbol, Affine],
        active: Mapping[Symbol, Affine],
    ) -> Affine | None:
        """
        Convert an expression as ``convert_to_model`` does, and note the
        parameters that its value names.
        """
        value = convert_to_model(expression, values, active)
        if value is not None:
            self.parameters.update(
                name
                for name in value.list_names()
                if not name.startswith(_AXIS)
            )
        return value

    def write_affine_predicate(
        self,
        expression: Expr,
        values: Mapping[Symbol, Affine],
        active: Mapping[Symbol, Affine],
    ) -> str | None:
        """
        Write the condition of a branch as a constraint of ISL.

        Exact integer predicates constrain the events in each branch. Returns
        None where the predicate is not one: array/real/unknown predicates
        retain the enclosing domain. Predicate reads themselves are always
        evaluated in that enclosing domain.

        For ``i < n .and. k /= 2``, with ``i`` as ``q0``, ``n`` as ``p3`` and
        ``k`` as ``p5``:

            ((0 + 1*q0) < (0 + 1*p3)) and ((0 + 1*p5) != (2))
        """
        if isinstance(expression, Unary) and expression.operator == ".not.":
            operand = self.write_affine_predicate(
                expression.operand, values, active
            )
            return None if operand is None else "not (" + operand + ")"

        if not isinstance(expression, Binary):
            return None

        if expression.operator in _CONNECTIVES:
            left = self.write_affine_predicate(expression.left, values, active)
            right = (
                None
                if left is None
                else self.write_affine_predicate(
                    expression.right, values, active
                )
            )
            if left is None or right is None:
                return None
            return (
                "("
                + left
                + ") "
                + _CONNECTIVES[expression.operator]
                + " ("
                + right
                + ")"
            )

        relation = _RELATIONS.get(expression.operator)
        if relation is None:
            return None

        lower = convert_to_model(expression.left, values, active)
        upper = (
            None
            if lower is None
            else convert_to_model(expression.right, values, active)
        )
        if lower is None or upper is None:
            return None

        self.parameters.update(
            name
            for value in (lower, upper)
            for name in value.list_names()
            if not name.startswith(_AXIS)
        )
        terms = Constraints()
        return terms.bind(
            f"({terms.render(lower)}) {relation} ({terms.render(upper)})"
        )

    def make_axis(
        self,
        item: Loop,
        values: Mapping[Symbol, Affine],
        active: Mapping[Symbol, Affine],
        is_mapped: bool,
    ) -> _Axis:
        """
        Name the next axis and state the loop's bounds on it.

        A bound of a mapped loop that is not affine is a parameter: it is
        evaluated once, before the region. So is one of a loop inside an
        iteration that reads nothing the iteration computes.

        Such an upper bound of axis ``q1`` is the parameter ``bq1_upper``.
        """
        axis = f"{_AXIS}{self._axes}"
        order_axis = f"{_ORDER}{self._axes}"
        self._axes += 1

        axes: list[str] = []
        bounds: list[Affine | None] = []
        for suffix, expression in (
            ("lower", item.lower),
            ("upper", item.upper),
            ("step", item.make_step_expression()),
        ):
            value = self.convert_and_note_parameters(expression, values, active)
            if value is None and (
                is_mapped
                or not (
                    list_referenced_symbols(expression)
                    & (set(active) | self.scope.private)
                )
            ):
                name = f"b{axis}_{suffix}"
                self.parameters.add(name)
                value = Affine.make_variable(name)
            bounds.append(value)

        terms = Constraints()
        low, high, step = bounds
        lower = terms.render(low) if low is not None else None
        upper = terms.render(high) if high is not None else None
        self.conservative |= any(value is None for value in bounds)

        # The stride is a constant: its sign says whether the axis counts up or
        # down.
        if step is not None and not step.terms and not step.remainders:
            if step.constant == 0:
                raise CompilationError(
                    "DO stride cannot be zero", item.location
                )

            sign = 1 if step.constant > 0 else -1
            if lower is not None:
                axes.append(f"{axis} {'>=' if sign > 0 else '<='} ({lower})")
                if abs(step.constant) > 1:
                    axes.append(
                        f"({axis} - ({lower})) mod {abs(step.constant)} = 0"
                    )
            if upper is not None:
                axes.append(f"{axis} {'<=' if sign > 0 else '>='} ({upper})")
            return _Axis(
                axis,
                (terms.bind(" and ".join(axes)),)
                if terms.names
                else tuple(axes),
                axis if sign > 0 else f"-{axis}",
                (),
                step,
            )

        # The stride is affine but its sign is not known: the bounds are stated
        # for either sign.
        if step is not None:
            self.conservative = True
            stride = terms.render(step)
            positive = [f"({stride}) > 0"]
            negative = [f"({stride}) < 0"]
            if lower is not None:
                positive.append(f"{axis} >= ({lower})")
                negative.append(f"{axis} <= ({lower})")
            if upper is not None:
                positive.append(f"{axis} <= ({upper})")
                negative.append(f"{axis} >= ({upper})")
            axes.append(
                f"(({' and '.join(positive)}) or ({' and '.join(negative)}))"
            )
            return _Axis(
                axis,
                (terms.bind(axes[0]),),
                order_axis,
                (
                    terms.bind(
                        f"((({stride}) > 0 and {order_axis} = {axis}) or (({stride}) < 0 and {order_axis} = -{axis}))"
                    ),
                ),
                step,
            )

        # An unknown sequential stride/bound only widens this thread's domain.
        # Across-thread order is determined by the mapped prefix before it.
        return _Axis(axis, tuple(axes), axis, (), step)

    def build_iteration_frame(
        self, environment: Mapping[Symbol, Affine]
    ) -> tuple[_Frame, set[Symbol]]:
        """
        Build the frame of one parallel iteration.

        Also returns the loop variables that have their values in it.
        """
        frame = _Frame({})
        for item in self.scope.loops:
            self.captured.update(effects.collect_header_reads(item))
            frame = frame.enter_loop(
                item.iterator,
                self.make_axis(item, environment, frame.active, True),
            )
        return frame, {item.iterator for item in self.scope.loops}

    def visit(
        self, block: Block, scalars: _Scalars, frame: _Frame
    ) -> set[Symbol]:
        """
        Add the events of the block's statements.

        Returns the scalars that have a value after the block.
        """
        scalars = scalars.copy()
        for index, statement in enumerate(block.statements):
            here = frame.descend_to(str(index))
            if isinstance(statement, Assignment):
                self._visit_assignment(statement, scalars, here)
            elif isinstance(statement, If):
                self._visit_branch(statement, scalars, here)
            else:
                self._visit_loop(statement, scalars, here)
        return scalars.available

    def _visit_assignment(
        self, statement: Assignment, scalars: _Scalars, frame: _Frame
    ) -> None:
        self.check_reads(
            statement_reads(statement), scalars.available, statement.location
        )

        target = statement.target
        if isinstance(target, ArrayAccess):
            self.captured.add(target.symbol)
            self.events.append(
                frame.make_event(
                    statement,
                    _list_array_reads((statement.value, *target.indices)),
                    (target,),
                    scalars,
                )
            )
            scalars.drop_readers({target.symbol})
            return

        self.events.append(
            frame.make_event(
                statement, _list_array_reads((statement.value,)), (), scalars
            )
        )

        symbol = target.symbol
        scalars.available.add(symbol)
        resolved = substitute_reads(statement.value, scalars.definitions)
        scalars.drop_readers({symbol})
        scalars.definitions[symbol] = make_conversion(
            resolved,
            check_expression_type(statement.value, statement.location),
            symbol.dtype,
        )

        if symbol.dtype is ScalarType.INTEGER:
            value = self.convert_and_note_parameters(
                statement.value, scalars.values, frame.active
            )
            if value is None:
                scalars.values.pop(symbol, None)
            else:
                scalars.values[symbol] = value

    def _visit_branch(
        self, statement: If, scalars: _Scalars, frame: _Frame
    ) -> None:
        predicate = self.write_affine_predicate(
            statement.condition, scalars.values, frame.active
        )
        self.conservative |= predicate is None
        self.check_reads(
            list_referenced_symbols(statement.condition),
            scalars.available,
            statement.location,
        )

        predicate_reads = _list_array_reads((statement.condition,))
        if predicate_reads:
            self.events.append(
                frame.descend_to("0").make_event(
                    statement, predicate_reads, (), scalars
                )
            )

        then_frame = frame.descend_to("1").add_condition(
            None if predicate is None else f"({predicate})"
        )
        else_frame = frame.descend_to("2").add_condition(
            None if predicate is None else f"not ({predicate})"
        )

        then_available = self.visit(
            statement.then_body,
            scalars,
            then_frame.add_facts(
                self.collect_facts(statement.condition, True, scalars, frame)
            ),
        )
        else_available = self.visit(
            statement.else_body,
            scalars,
            else_frame.add_facts(
                self.collect_facts(statement.condition, False, scalars, frame)
            ),
        )
        scalars.available.update(then_available & else_available)

        # Branch-local values cannot be substituted after the join.
        scalars.forget(
            block_writes(statement.then_body)
            | block_writes(statement.else_body)
        )

    def collect_facts(
        self, condition: Expr, holds: bool, scalars: _Scalars, frame: _Frame
    ) -> list[_Fact]:
        """
        Collect what the condition says of elements of integer arrays where it
        ``holds``, or where it does not.

        A comparison of an element with an integer constant bounds the element's
        value. Where a conjunction holds, each of its terms does; where a
        disjunction fails, each of its terms fails. Other conditions say
        nothing.

        For ``mask(i, j) > 0`` where it holds: ``mask(i, j)`` is at least 1.
        Where it does not: ``mask(i, j)`` is at most 0.
        """
        if isinstance(condition, Unary) and condition.operator == ".not.":
            return self.collect_facts(
                condition.operand, not holds, scalars, frame
            )

        if not isinstance(condition, Binary):
            return []

        if condition.operator == (".and." if holds else ".or."):
            return [
                *self.collect_facts(condition.left, holds, scalars, frame),
                *self.collect_facts(condition.right, holds, scalars, frame),
            ]

        relation = _RELATIONS.get(condition.operator)
        if relation is None:
            return []

        element, other = condition.left, condition.right
        if not isinstance(element, ArrayAccess):
            element, other = other, element
            relation = _REVERSED.get(relation, relation)
        if (
            not isinstance(element, ArrayAccess)
            or element.symbol.dtype is not ScalarType.INTEGER
        ):
            return []

        try:
            value = evaluate_integer(other)
        except CompilationError:
            return []
        if value is None:
            return []

        if not holds:
            relation = _NEGATED[relation]
        bounds = {
            "=": (value, value),
            "<": (None, value - 1),
            "<=": (None, value),
            ">": (value + 1, None),
            ">=": (value, None),
        }.get(relation)

        subscripts = tuple(
            convert_to_model(index, scalars.values, frame.active)
            for index in element.indices
        )
        if bounds is None or any(item is None for item in subscripts):
            return []
        return [
            _Fact(
                element.symbol,
                tuple(item for item in subscripts if item is not None),
                *bounds,
            )
        ]

    def _visit_loop(
        self, statement: Loop, scalars: _Scalars, frame: _Frame
    ) -> None:
        self.check_reads(
            effects.collect_header_reads(statement),
            scalars.available,
            statement.location,
        )

        reads = _list_array_reads(statement.list_header_expressions())
        if reads:
            self.events.append(
                frame.descend_to("0").make_event(statement, reads, (), scalars)
            )

        axis = self.make_axis(statement, scalars.values, frame.active, False)
        body_available = self.visit(
            statement.body,
            scalars.enter_loop(statement),
            frame.descend_to("1").enter_loop(statement.iterator, axis),
        )

        # A loop with an iteration defines what its body defines on every path.
        # A zero-trip body cannot define a scalar.
        # Either way its iterator is assigned the initial value.
        if effects.has_iteration(statement):
            scalars.available.update(body_available)
        scalars.available.add(statement.iterator)

        # The final affine values of what the loop assigns are unknown.
        scalars.forget(block_writes(statement.body) | {statement.iterator})

    def list_accesses(self, start_values: AbstractSet[Symbol]) -> list[_Access]:
        """
        List every access of every event, with the affine value of each
        subscript where it has one.

        A subscript that is not affine but does not change while the region
        runs is one unknown value: accesses through the same expression meet,
        through another they may.
        """
        result: list[_Access] = []
        for index, event in enumerate(self.events):
            active = event.frame.active
            for kind, accesses in (
                ("read", event.reads),
                ("write", event.writes),
            ):
                for access in accesses:
                    resolved = tuple(
                        substitute_reads(expr, event.expressions)
                        for expr in access.indices
                    )
                    values = tuple(
                        self.convert_and_note_parameters(
                            expr, event.environment, active
                        )
                        for expr in access.indices
                    )
                    values = tuple(
                        value
                        if value is not None
                        or not _is_fixed(expression, start_values)
                        else self._make_unknown_value(expression)
                        for value, expression in zip(
                            values, resolved, strict=True
                        )
                    )

                    # A later injectivity certificate may use affine operands of
                    # this otherwise nonlinear expression.
                    # Collect their parameters before constructing any ISL
                    # spaces.
                    for expression in resolved:
                        for node in walk_expr(expression):
                            self.convert_and_note_parameters(
                                node, event.environment, active
                            )

                    result.append(
                        _Access(
                            index, kind, access.symbol, resolved, values, active
                        )
                    )
        return result

    def _make_unknown_value(self, expression: Expr) -> Affine:
        """
        Make the value of the parameter that stands for the expression, whose
        one value while the region runs is not known.

        The first such parameter is ``v0``.
        """
        name = self.unknown.setdefault(expression, f"v{len(self.unknown)}")
        self.parameters.add(name)
        return Affine.make_variable(name)


@dataclass(frozen=True)
class _Space:
    """
    How the sets and maps of a model are written for ISL: its parameters and the
    domains of its events.
    """

    # The declaration of the parameters that opens every set and map, such as
    # ``[d0_1,p3] -> ``.
    # Empty where there are no parameters.
    prefix: str

    # The constraints that say that the extents of arrays are not negative, such
    # as ``d0_1 >= 0``.
    sizes: tuple[str, ...]

    events: tuple[_Event, ...]

    @classmethod
    def make(
        cls, parameters: AbstractSet[str], events: Sequence[_Event]
    ) -> _Space:
        """Make the space of the parameters and the events of a model."""
        names = sorted(parameters)
        return cls(
            f"[{','.join(names)}] -> " if names else "",
            tuple(f"{name} >= 0" for name in names if name.startswith(_SIZE)),
            tuple(events),
        )

    def write_domain(self, event: _Event) -> str:
        """
        Write the constraints on the instances of an event.

        They are those of the loops and the branches around it, and those on
        the extents of arrays: ``true`` where there are none.
        """
        return " and ".join((*event.frame.conditions, *self.sizes)) or "true"

    def write_instance(self, index: int) -> str:
        """
        Write the instances of the event at ``index``, such as ``S3[q0,q1]``.
        """
        return (
            f"{_EVENT}{index}[{','.join(self.events[index].frame.coordinates)}]"
        )

    def build_union_map(self, parts: Iterable[str]) -> isl.UnionMap:
        """Build the union of the maps that the parts state."""
        return isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, self.prefix + "{ " + "; ".join(parts) + " }"
        )

    def build_points(
        self, coordinates: Iterable[str], constraint: str
    ) -> isl.Set:
        """
        Build the set of the points in the coordinates that satisfy the
        constraint.
        """
        return isl.Set.read_from_str(
            isl.DEFAULT_CONTEXT,
            self.prefix
            + "{ ["
            + ",".join(coordinates)
            + "] : "
            + constraint
            + " }",
        )

    def build_run_set(self, frame: _Frame) -> isl.Set:
        """
        Build the set of the points that the loops of a frame run, whatever the
        branches it is in decide.
        """
        return self.build_points(
            frame.coordinates,
            " and ".join((*frame.extent, *self.sizes)) or "true",
        )

    def build_step_set(self, step: Affine) -> isl.Set:
        """
        Build the set of the one value of a loop's step.

        For ``do i = 1, n, 2``: ``{ [step] : step = (2) }``.
        """
        terms = Constraints()
        value = terms.render(step)
        return self.build_points(("step",), terms.bind(f"step = ({value})"))


def _find_injective_squares(
    accesses: Sequence[_Access], space: _Space
) -> dict[tuple[Symbol, int], dict[int, str]]:
    """
    Find the dimensions of arrays that every access addresses through the same
    square, where the square tells its operand.

    Returns, per array and dimension, the axis that stands for the subscript
    in each event.

    An identical square of an affine expression is injective on a proven
    single-sign domain; in that case equality of addresses is exactly equality
    of its input axis.
    For ``a(i * i)`` in ``do i = 1, n``, the axis of ``i`` stands for the
    subscript.
    """
    groups: dict[tuple[Symbol, int], list[_Access]] = {}
    for access in accesses:
        for dimension in range(len(access.subscripts)):
            groups.setdefault((access.symbol, dimension), []).append(access)

    replacements: dict[tuple[Symbol, int], dict[int, str]] = {}
    for (symbol, dimension), entries in groups.items():
        expression = entries[0].subscripts[dimension]
        if not all(
            entry.subscripts[dimension] == expression for entry in entries
        ):
            continue
        if (
            not isinstance(expression, Binary)
            or expression.operator != "*"
            or expression.left != expression.right
        ):
            continue

        axes: list[_SignedAxis] = []
        for entry in entries:
            axis = _find_signed_axis(expression.left, entry, space)
            if axis is None:
                break
            axes.append(axis)
        if len(axes) == len(entries) and (
            all(axis.nonnegative for axis in axes)
            or all(axis.nonpositive for axis in axes)
        ):
            replacements[symbol, dimension] = {
                entry.event: axis.name
                for entry, axis in zip(entries, axes, strict=True)
            }
    return replacements


class _SignedAxis(NamedTuple):
    """
    The one axis that an operand follows in an event, and the signs it keeps
    there.
    """

    name: str
    nonnegative: bool
    nonpositive: bool


def _find_signed_axis(
    operand: Expr, access: _Access, space: _Space
) -> _SignedAxis | None:
    """
    Find the axis that the operand follows in the access's event.

    Returns None unless the operand is affine in exactly one axis.
    """
    event = space.events[access.event]
    value = convert_to_affine(operand, event.environment, access.active)
    if value is None:
        return None

    axes = [
        name for name, _coefficient in value.terms if name.startswith(_AXIS)
    ]
    if len(axes) != 1:
        return None

    coordinates = event.frame.coordinates
    domain = space.build_points(coordinates, space.write_domain(event))
    return _SignedAxis(
        axes[0],
        domain.is_subset(space.build_points(coordinates, f"({value}) >= 0")),
        domain.is_subset(space.build_points(coordinates, f"({value}) <= 0")),
    )


class _CertifiedTuples(NamedTuple):
    """
    The subscript tuples of an array whose accesses the caller's check covers.
    """

    tuples: list[tuple[Expr, ...]]

    # Those of ``tuples`` that the region only reads through.
    read_only: frozenset[tuple[Expr, ...]]

    # How many coordinates of a frame identify one writing iteration.
    depth: int


def _collect_certified_tuples(
    accesses: Sequence[_Access],
    events: Sequence[_Event],
    *,
    checked_tuples: CheckedTuples,
) -> dict[Symbol, _CertifiedTuples]:
    """
    Collect the subscript tuples of the arrays whose accesses the caller's
    check covers.

    A caller may check, before the region runs, that the subscript tuples an
    array is written through address a different element in every iteration, and
    different elements from one another, and that those it is only read through
    address no element that another iteration writes.
    When every write to that array in the region goes through such a tuple at
    one loop depth and every read through such a tuple inside those same loops,
    two writes touch the same element exactly when they use the same tuple in
    the same iteration, and a read meets a write of its own outer iteration
    only, whatever the index values are.

    The check covers the region's own statements and reads inside inlined
    helpers: a write inside an inlined helper is not certified.
    Nor is an array that the region also only reads through a tuple, unless the
    caller checks its reads too: a region may join a nest that writes the array
    to one that only reads it.

    ``checked_tuples`` is as ``prove_region`` says.
    """
    checked = checked_tuples.normalize()
    by_symbol: dict[Symbol, list[_Access]] = {}
    for access in accesses:
        by_symbol.setdefault(access.symbol, []).append(access)

    certified: dict[Symbol, _CertifiedTuples] = {}
    for symbol, symbol_accesses in by_symbol.items():
        writes = [
            access for access in symbol_accesses if access.kind == "write"
        ]
        if not writes or symbol.name.lower() not in checked.arrays:
            continue

        # Writes must share one frame coordinate tuple; reads may stand inside
        # deeper loops around those same coordinates.
        write_coordinates = events[writes[0].event].frame.coordinates
        depth = len(write_coordinates)
        if write_coordinates and all(
            (
                access.kind == "read"
                or not events[
                    access.event
                ].origin.location.inlined_through_chain
            )
            and any(value is None for value in access.values)
            and any(
                isinstance(node, ArrayAccess)
                for expression in access.subscripts
                for node in walk_expr(expression)
            )
            and (
                events[access.event].frame.coordinates == write_coordinates
                if access.kind == "write"
                else events[access.event].frame.coordinates[:depth]
                == write_coordinates
            )
            for access in symbol_accesses
        ):
            tuples: list[tuple[Expr, ...]] = []
            for access in symbol_accesses:
                if access.subscripts not in tuples:
                    tuples.append(access.subscripts)

            written = {access.subscripts for access in writes}
            read_only = frozenset(tuples) - written
            if not read_only or symbol.name.lower() in checked.reads:
                certified[symbol] = _CertifiedTuples(tuples, read_only, depth)
    return certified


class _Known(NamedTuple):
    """
    An array whose element a branch knows the value of, for the accesses to
    another array.
    """

    mask: Symbol

    # How far the subscripts of the element are from those of the accessed
    # array's element: the same for every access, whatever the iteration.
    offset: tuple[Affine, ...]


def _collect_known_values(
    accesses: Sequence[_Access],
    events: Sequence[_Event],
    certified: AbstractSet[Symbol],
) -> dict[Symbol, tuple[_Known, ...]]:
    """
    Collect, per array, the integer arrays that some branch knows the value of
    at an element that the array is accessed at, and that the region does not
    write.

    Such a value is one coordinate more of the array's elements: an access
    in a branch that knows it is to an element with that value, another to
    an element with any. Two accesses to an element then meet only where
    what their branches know of the other array's element agrees: a write
    where ``mask(i, j) > 0`` never meets a read where ``mask(i, j) <= 0``.
    The other array's element is the one at the accessed element's
    subscripts moved by an offset that no loop changes, as where the arrays
    have lower bounds of their own: every access to an element then names
    the same element of the other array.
    """
    written = {access.symbol for access in accesses if access.kind == "write"}
    known: dict[Symbol, set[_Known]] = {}
    for access in accesses:
        if access.symbol in certified:
            continue
        for fact, offset in _list_facts_of(access, events):
            if fact.mask not in written and fact.mask != access.symbol:
                known.setdefault(access.symbol, set()).add(
                    _Known(fact.mask, offset)
                )
    return {
        symbol: tuple(
            sorted(items, key=lambda item: (item.mask.id, str(item.offset)))
        )
        for symbol, items in known.items()
    }


def _list_facts_of(
    access: _Access, events: Sequence[_Event]
) -> list[tuple[_Fact, tuple[Affine, ...]]]:
    """
    List the facts of the access's event about an element of another array of
    the access's rank.

    Each comes with the offset of that element's subscripts from the access's.
    A fact whose offset a loop changes is left out, and so is every fact where
    a subscript of the access has no affine value.
    """
    values = access.values
    if any(value is None for value in values):
        return []

    found: list[tuple[_Fact, tuple[Affine, ...]]] = []
    for fact in events[access.event].frame.facts:
        if fact.mask.rank != len(values):
            continue

        offset = tuple(
            subscript.add(value.scale(-1))
            for subscript, value in zip(
                fact.subscripts,
                (value for value in values if value is not None),
                strict=True,
            )
        )
        if not any(
            name.startswith(_AXIS)
            for item in offset
            for name in item.list_names()
        ):
            found.append((fact, offset))
    return found


class _Accessed(NamedTuple):
    """The elements that the events read, or those they write."""

    relation: isl.UnionMap

    # The parts of the relation of the accesses whose every subscript the model
    # knows.
    # None where that is every access.
    exact: tuple[str, ...] | None

    # Whether some address stands for more than its element.
    wider: bool


def _build_access_relation(
    kind: str,
    accesses: Sequence[_Access],
    space: _Space,
    squares: Mapping[tuple[Symbol, int], Mapping[int, str]],
    certified: Mapping[Symbol, _CertifiedTuples],
    known: Mapping[Symbol, tuple[_Known, ...]],
) -> _Accessed:
    """
    Build the relation of the elements that the events read, or of those they
    write, as ``kind`` says: "read" or "write".

    Non-affine coordinates are conservatively unconstrained. An array of
    ``known`` has a coordinate more per array it names, the value of that
    array's element at the subscripts, as ``_collect_known_values`` says.

    The part of a write of ``a(i + 1)`` in ``do i = 1, n``, before ISL reads
    it:

        S0[q0] -> A0[1 + 1*q0] : q0 >= (1) and q0 <= (0 + 1*p3)
    """
    conservative = False
    parts, exact = list[str](), list[str]()
    for access in accesses:
        if access.kind != kind:
            continue

        event, symbol = space.events[access.event], access.symbol
        unknown = False
        bounds: list[str] = []
        if symbol in certified:
            # The write-loop coordinates and the tuple stand for the element;
            # they are not its physical position.
            # A tuple that is only read may name the element of any write of its
            # outer iteration.
            conservative = True
            depth = certified[symbol].depth
            outputs = [
                *event.frame.coordinates[:depth],
                f"{_ANY}{depth}"
                if access.subscripts in certified[symbol].read_only
                else str(certified[symbol].tuples.index(access.subscripts)),
            ]
        else:
            outputs = []
            for dimension, value in enumerate(access.values):
                replacement = squares.get((symbol, dimension), {}).get(
                    access.event
                )
                if (
                    value is not None
                    and value.remainders
                    and replacement is None
                ):
                    terms = Constraints()
                    name = f"sub{dimension}"
                    outputs.append(name)
                    bounds.append(terms.bind(f"{name} = {terms.render(value)}"))
                    continue
                unknown |= replacement is None and value is None
                outputs.append(
                    replacement
                    if replacement is not None
                    else str(value)
                    if value is not None
                    else f"{_ANY}{dimension}"
                )
            conservative |= unknown

        facts = _list_facts_of(access, space.events)
        for position, item in enumerate(known.get(symbol, ())):
            name = f"{_VALUE}{position}"
            outputs.append(name)
            for fact, offset in facts:
                if (fact.mask, offset) == item:
                    bounds.extend(
                        (
                            *(
                                (f"{name} >= {fact.low}",)
                                if fact.low is not None
                                else ()
                            ),
                            *(
                                (f"{name} <= {fact.high}",)
                                if fact.high is not None
                                else ()
                            ),
                        )
                    )

        domain = " and ".join((space.write_domain(event), *bounds))
        parts.append(
            f"{space.write_instance(access.event)} -> {_ARRAY}{symbol.id}[{','.join(outputs)}] : {domain}"
        )
        if not unknown:
            exact.append(parts[-1])
    return _Accessed(
        space.build_union_map(parts),
        None if len(exact) == len(parts) else tuple(exact),
        conservative,
    )


def _build_schedule(space: _Space) -> isl.UnionMap:
    """
    Build the relation that says when each instance of each event runs.

    Every instance maps to a point of one time that orders them all: the first
    statement of the body of a loop ``q0`` runs at ``T[q0,0]``.
    """
    width = max((len(event.frame.order) for event in space.events), default=0)
    parts: list[str] = []
    for index, event in enumerate(space.events):
        order, conditions = event.frame.order, event.frame.order_conditions
        time = ",".join((*order, *("0",) * (width - len(order))))
        parts.append(
            f"{space.write_instance(index)} -> T[{time}] : {space.write_domain(event)}"
            + (" and " + " and ".join(conditions) if conditions else "")
        )
    return space.build_union_map(parts)


def _collect_start_values(environment: Mapping[Symbol, Affine]) -> set[Symbol]:
    """
    Collect the integer dummy arguments that still have the values the routine
    was called with.
    """
    return {
        symbol
        for symbol in environment
        if symbol.parameter
        and symbol.dtype is ScalarType.INTEGER
        and environment[symbol] == Affine.make_variable(name_value(symbol))
    }


def _region_model(
    region_id: int,
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    live: AbstractSet[Symbol],
    *,
    checked_tuples: CheckedTuples = NO_CHECKED_TUPLES,
    depth: int,
) -> _AffineRegionModel:
    """
    Build the model of the region that runs the first ``depth`` loops of the
    nest's prefix in parallel.

    ``environment`` gives the affine values of the integers before the nest,
    and ``defined`` are the scalars that have a value there. ``live`` are the
    symbols that the statements after the nest read before they assign them.
    ``checked_tuples`` is as ``prove_region`` says.
    """
    scope = _build_scope(loop, live, depth)
    model = _EventModel(scope, defined)
    iteration, available = model.build_iteration_frame(environment)
    model.visit(
        scope.body, _Scalars(dict(environment), {}, available), iteration
    )

    start_values = _collect_start_values(environment)
    accesses = model.list_accesses(start_values)
    space = _Space.make(model.parameters, model.events)
    squares = _find_injective_squares(accesses, space)
    certified = _collect_certified_tuples(
        accesses,
        model.events,
        checked_tuples=checked_tuples,
    )
    known = _collect_known_values(accesses, model.events, set(certified))

    read = _build_access_relation(
        "read", accesses, space, squares, certified, known
    )
    written = _build_access_relation(
        "write", accesses, space, squares, certified, known
    )
    reads, writes = read.relation, written.relation
    schedule = _build_schedule(space)
    parallel = space.build_union_map(
        f"{space.write_instance(index)} -> P[{','.join(iteration.coordinates)}] : {space.write_domain(event)}"
        for index, event in enumerate(space.events)
    )
    conflicts = find_ordered_conflicts(reads, writes, schedule)

    report = RegionReport(
        str(parallel.domain()),
        str(reads),
        str(writes),
        str(schedule),
        *(str(conflicts[kind]) for kind in CONFLICT_KINDS),
        conservative=model.conservative or read.wider or written.wider,
    )

    read_arrays, write_arrays = effects.collect_array_effects(Block((loop,)))
    region = ParallelRegion(
        region_id,
        scope.loops,
        scope.assignments,
        tuple(sorted(scope.private, key=lambda s: s.id)),
        tuple(
            sorted(
                model.captured - scope.private - scope.mapped,
                key=lambda s: s.id,
            )
        ),
        report,
        scope.body,
        read_arrays,
        write_arrays,
    )

    known = (
        *(
            (name_value(symbol), Reference(symbol))
            for symbol in sorted(start_values, key=lambda s: s.id)
        ),
        *((name, expression) for expression, name in model.unknown.items()),
    )
    return _AffineRegionModel(
        region,
        space.events,
        reads,
        writes,
        read.exact,
        written.exact,
        schedule,
        parallel,
        iteration,
        tuple(conflicts.items()),
        known,
        space,
    )


def _prove_under_condition(
    model: _AffineRegionModel,
) -> ParallelRegion | None:
    """
    Prove the model's region independent under a condition on its starting
    values.

    Returns None where no useful condition makes its iterations independent
    (see ``find_independence_condition``).

    The condition allows no parameter values for which a conflict pairs two
    iterations, and that is all that restricting the model to those values
    changes: the region is the model's, its report the model's relations
    under the condition.
    """
    condition = model.find_independence_condition()
    if condition is None:
        return None

    cases, expression = condition
    return replace(
        model.region,
        report=model.report_within(cases),
        assumptions=(expression,),
    )


def _interchange(
    loops: Sequence[Loop], body: Block, outer: Sequence[int]
) -> Loop | None:
    """
    Rebuild the nest with the loops at ``outer`` around the others, each group
    in its order.

    Returns None where that is not the same nest: where not all the loops are
    its mapped prefix any more.

    A header must stay inside every loop whose iterator it reads.
    A first loop whose header reads a value the
    body assigns reads it once, before the nest: it stays where it is.
    """
    order = (
        *outer,
        *(index for index in range(len(loops)) if index not in outer),
    )

    # The host snapshots skipped loops before evaluating the next mapped
    # header.
    # It has no row coordinate for a skipped loop with varying bounds.
    if any(
        index not in outer and effects.depends_on_outer(loops, index)
        for index in range(max(outer, default=0))
    ):
        return None

    pending = {loop.iterator for loop in loops}
    for index in order:
        pending.remove(loops[index].iterator)
        if effects.collect_header_values(loops[index]) & pending:
            return None

    nest: Loop | None = None
    for index in reversed(order):
        nest = replace(loops[index], body=body)
        body = Block((nest,))
    return (
        nest
        if nest is not None
        and len(effects.split_mapped_prefix(nest)[0]) == len(loops)
        else None
    )


def prove_region(
    region_id: int,
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    later: Block,
    *,
    checked_tuples: CheckedTuples = NO_CHECKED_TUPLES,
    promises: Mapping[int, IndependentLoop] = NO_PROMISES,
) -> ParallelRegion:
    """
    Prove that the iterations of a nest are independent.

    Returns the region of the nest, if need be under a condition on its
    starting values. Raises ParallelizationError with the evidence where the
    iterations are not independent. The nest has passed semantic validation.

    Its parallel iterations are those of the loops of the nest's perfect
    prefix. Where they are not independent, those of some of the loops may
    be: of every loop whose iterations are independent of each other with
    the other loops inside it. The others then run inside each parallel
    iteration, in their order, as a loop that sums into an element does, or
    one that hands a value on to the next element. That is the source's order
    for everything that depends on each other: what two different parallel
    iterations do is independent, and what one of them does keeps the order
    of the loops that are left. Where one of those encloses a loop of the region
    in the source, the region's ``source_loops`` keep the source's order.

    The first loop goes inside only where every other loop is parallel then.
    Otherwise the nest is no region: whoever asked may run that loop itself
    and ask for its body, whose loops may be independent in more ways once
    one iteration of the first is all there is.

    Fewer loops are taken only where they are independent whatever the
    scalars are: a condition would mostly say that the other loops are too
    short to conflict, which a condition on the whole prefix already leaves
    out. What fails is reported for the whole prefix.

    ``later`` holds the statements that follow the nest.
    ``checked_tuples`` names arrays whose **Checked tuples** the caller's
    **Index check** covers: ``arrays`` for written tuples, and ``reads`` for
    those of them whose read-only tuples are checked too.
    ``promises`` are the loops whose OpenMP directive promised their
    iterations independent, by the line of their DO statement: where the
    nest's loop is one, the promise answers for the conflicts the model
    cannot decide (see ``_AffineRegionModel.has_unpromised_conflict``), first
    for all the loops of the prefix, last for the promised loops alone. The
    first goes before a condition, as it holds whatever the scalars are.
    """
    loops, body = effects.split_mapped_prefix(loop)
    live = effects.collect_upward_reads(later)

    def build_model(nest: Loop, depth: int) -> _AffineRegionModel:
        """
        Build the model of the nest with its first ``depth`` loops as the
        region's.
        """
        return _region_model(
            region_id,
            nest,
            environment,
            defined,
            live,
            checked_tuples=checked_tuples,
            depth=depth,
        )

    model = build_model(loop, len(loops))
    try:
        return model.require_unconditional()
    except ParallelizationError as error:
        failure = error

    promise = _find_promise(loop, model, promises)
    if promise is not None and not model.has_unpromised_conflict(
        min(promise.loops, len(loops))
    ):
        return _note_promise(model.region, loop)

    region = _prove_under_condition(model)
    if region is None:
        region = _prove_fewer_loops(loop, model, build_model)
    if region is None and promise is not None and promise.loops < len(loops):
        region = _prove_promised_loops(loop, promise.loops, build_model)
    if region is None:
        raise failure
    return region


def _find_promise(
    loop: Loop,
    model: _AffineRegionModel,
    promises: Mapping[int, IndependentLoop],
) -> IndependentLoop | None:
    """
    Find the promise of independent iterations of the nest's loop.

    Returns None where there is none, or where it does not cover what the
    model holds.

    It covers the statements of the loop, and those of the pure routines that
    they call, which the frontend inlines and which hold no OpenMP construct to
    order the iterations: not those of a nest joined to it. An array that the
    directive made private is each thread's own, which the region's is not.
    """
    promise = promises.get(loop.location.file_line.line)
    if promise is None or loop.location.inlined_through_chain:
        return None

    entry_file_lines = [
        event.origin.location.get_entry_file_line() for event in model.events
    ]
    if any(
        file_line.path != loop.location.file_line.path
        or not promise.first <= file_line.line <= promise.last
        for file_line in entry_file_lines
    ):
        return None

    arrays = {
        symbol.name.lower()
        for symbol in (*model.region.read_symbols, *model.region.write_symbols)
    }
    return (
        None if arrays & {name.lower() for name in promise.private} else promise
    )


def _note_promise(region: ParallelRegion, loop: Loop) -> ParallelRegion:
    """
    Note in the region's report that its independence rests on the promise of
    the loop's directive.
    """
    return replace(
        region, report=replace(region.report, promised_by=str(loop.location))
    )


def _prove_fewer_loops(
    loop: Loop,
    model: _AffineRegionModel,
    build_model: Callable[[Loop, int], _AffineRegionModel],
) -> ParallelRegion | None:
    """
    Prove the region of the loops of the prefix that are independent with the
    others inside them.

    Returns None where there is no such region. ``model`` is that of the whole
    prefix, which failed, and ``build_model`` gives the model of a nest with
    its first loops as the region's.
    """
    loops, body = effects.split_mapped_prefix(loop)
    if len(loops) == 1:
        # The one loop alone is the whole prefix.
        return None

    # A loop outside the others pairs the same instances as the prefix does, in
    # another order: its iterations are independent where no two instances that
    # conflict differ along its axis.
    free: list[int] = []
    for index in range(len(loops)):
        if (
            model.has_no_conflict_along(index)
            and _interchange(loops, body, (*free, index)) is not None
        ):
            free.append(index)
    if not free or (free[0] and len(free) < len(loops) - 1):
        return None

    # Loops that are each independent with the others inside are independent
    # together: no two iterations that depend on each other differ in any of
    # them.
    if free == list(range(len(free))):
        nest, source_loops = loop, ()
    else:
        nest = _interchange(loops, body, free)
        source_loops = loops[: free[-1] + 1]
    if nest is None:
        return None

    try:
        region = build_model(nest, len(free)).require_unconditional()
    except ParallelizationError:
        return None

    return replace(region, source_loops=source_loops)


def _prove_promised_loops(
    loop: Loop,
    depth: int,
    build_model: Callable[[Loop, int], _AffineRegionModel],
) -> ParallelRegion | None:
    """
    Prove the region of the first ``depth`` loops, those a promise covers, with
    the loops inside them in each of their iterations.

    Returns None where neither the model nor the promise answers for its
    independence.
    """
    model = build_model(loop, depth)
    try:
        return model.require_unconditional()
    except ParallelizationError:
        return (
            None
            if model.has_unpromised_conflict(depth)
            else _note_promise(model.region, loop)
        )


def _collect_cuts(count: int, joined: Iterable[tuple[int, int]]) -> set[int]:
    """
    Collect the places between ``count`` statements where a loop may be cut.

    The cut ``k`` is before the statement ``k``. Each pair ``(first, last)`` of
    ``joined`` must stay in one part.
    For 4 statements of which 1 and 2 are joined: 1 and 3.
    """
    cuts = set(range(1, count))
    for first, last in joined:
        cuts.difference_update(range(first + 1, last + 1))
    return cuts


def _split(
    statements: Sequence[Assignment | Loop | If], cuts: AbstractSet[int]
) -> list[tuple[int, int]]:
    """
    Split the statements at ``cuts`` into parts.

    Returns the first and last statement of each part, by their indices.
    For 4 statements cut at 1 and 3: ``[(0, 0), (1, 2), (3, 3)]``.
    """
    starts = [0, *sorted(cuts)]
    return [
        (start, end - 1)
        for start, end in zip(
            starts, [*starts[1:], len(statements)], strict=True
        )
    ]


def _keep_cuts_safe_for_scalars(
    statements: Sequence[Assignment | Loop | If],
    cuts: set[int],
    outside: AbstractSet[Symbol],
) -> set[int]:
    """
    Keep the cuts that leave every scalar's values in the part that gives them.

    A scalar that one part assigns and another reads before assigning it
    would hand a value from one to the other; so would one that two parts
    assign and that ``outside`` reads: what reads it after the loop expects
    the value the last of them gave in the last iteration. Those parts stay
    together, with all between them.
    """
    while True:
        parts = _split(statements, cuts)
        blocks = [
            Block(tuple(statements[first : last + 1])) for first, last in parts
        ]
        writes = [
            {symbol for symbol in block_writes(block) if not symbol.rank}
            for block in blocks
        ]
        reads = [
            {
                symbol
                for symbol in effects.collect_upward_reads(block)
                if not symbol.rank
            }
            for block in blocks
        ]

        joined: list[tuple[int, int]] = []
        for symbol in set().union(*writes):
            writers = [
                index
                for index, written in enumerate(writes)
                if symbol in written
            ]
            readers = [
                index for index, read in enumerate(reads) if symbol in read
            ]
            if any(set(writers) - {reader} for reader in readers):
                together = writers + readers
            elif len(writers) > 1 and symbol in outside:
                together = writers
            else:
                continue
            joined.append((parts[min(together)][0], parts[max(together)][1]))
        if not joined:
            return cuts

        cuts = cuts & _collect_cuts(len(statements), joined)


def distribute_loop(
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    later: Block,
    *,
    checked_tuples: CheckedTuples = NO_CHECKED_TUPLES,
) -> tuple[Loop, ...] | None:
    """
    Distribute a loop into loops that do in order what it does, each the loop
    with a part of its body.

    Returns None where there are none.

    This loop becomes three loops over ``i``, one for each statement of its
    body:

        do i = 1, n
            b(i) = 0
            do j = 1, m
                b(i) = b(i) + a(j, i) * x(j)
            end do
            do j = 1, m
                y(j) = y(j) + a(j, i) * b(i)
            end do
        end do

    The loop runs all of an iteration before the next iteration; the loops
    run all iterations of one part before the next part. What a later part
    does in an iteration then comes after what an earlier part does in a
    later iteration, where it came before: that is the same wherever no
    element that the later part touches in one iteration is one that the
    earlier part touches in a later one, one of them writing it. Statements
    between which that fails stay in one part, with all statements between
    them, and so do statements that hand each other a scalar's value.

    A loop of the body is split the same way first, in one iteration of the
    loop around it: the parts of a body that is ``s(j) = s(j) + r(i) * a(i, j)``
    and ``q(i) = q(i) + a(i, j) * p(j)`` then become loops over ``i`` each.
    A loop whose header reads what its body writes is not split: each part
    would read the header anew. No sum is reordered: what touches an element
    keeps its order, whatever part does it.

    ``checked_tuples`` is as ``prove_region`` says.
    """
    models: dict[int, _Places | None] = {}

    def find_model_and_places(nest: Loop) -> _Places | None:
        """
        Find the model of the nest and the places of its statements, worked out
        once for each nest.
        """
        if id(nest) not in models:
            models[id(nest)] = _build_model_and_places(
                nest,
                environment,
                defined,
                checked_tuples=checked_tuples,
            )
        return models[id(nest)]

    body = _distribute_inner_loops(loop, later, find_model_and_places)
    parts = _split_body(
        replace(loop, body=body) if body is not None else loop,
        later,
        find_model_and_places,
    )
    if parts is not None:
        return tuple(replace(loop, body=part) for part in parts)
    return (replace(loop, body=body),) if body is not None else None


class _Places(NamedTuple):
    """
    The model of a loop that runs its iterations in parallel, without what
    follows it, and where each statement in its body stands.
    """

    model: _AffineRegionModel

    # Per statement in the body, by its ``id``: the index of the statement of
    # the body it stands in and, inside a loop of the body, of the statement of
    # that loop's body.
    # The second index is None for a statement that is in no such loop.
    places: dict[int, tuple[int, int | None]]


def _build_model_and_places(
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    *,
    checked_tuples: CheckedTuples,
) -> _Places | None:
    """
    Build the model of the loop and the places of the statements of its body.

    Returns None where there is no model: where the body is empty or writes
    what the loop's header reads, or where the region cannot be modeled.
    """
    if not loop.body.statements or block_writes(
        loop.body
    ) & effects.collect_header_values(loop):
        return None

    try:
        model = _region_model(
            -1,
            loop,
            environment,
            defined,
            frozenset(),
            checked_tuples=checked_tuples,
            depth=1,
        )
    except (ParallelizationError, CompilationError):
        return None

    places: dict[int, tuple[int, int | None]] = {}
    for index, statement in enumerate(loop.body.statements):
        for node in walk_statements(Block((statement,))):
            places[id(node)] = (index, None)
        if isinstance(statement, Loop):
            for inner, part in enumerate(statement.body.statements):
                for node in walk_statements(Block((part,))):
                    places[id(node)] = (index, inner)
    return _Places(model, places)


class _ConflictingPair(NamedTuple):
    """
    Two statements of a model, where an instance of the first conflicts with a
    later instance of the second.
    """

    source: _Event
    sink: _Event

    # Whether two such instances are in one iteration of the loop.
    together: bool


def _list_conflicting_pairs(
    model: _AffineRegionModel,
) -> Iterator[_ConflictingPair]:
    """
    List each pair of statements of the model with an instance that conflicts
    with a later instance of the other.
    """
    for _kind, relation in model.conflicts:
        for piece in _list_pieces(relation):
            source = model.events[_read_event_index(piece, isl.dim_type.in_)]
            sink = model.events[_read_event_index(piece, isl.dim_type.out)]
            together = isl.UnionMap.from_map(piece).subtract(
                model.select_apart(isl.UnionMap.from_map(piece))
            )
            yield _ConflictingPair(source, sink, not together.is_empty())


def _split_body(
    loop: Loop,
    later: Block,
    find_model_and_places: Callable[[Loop], _Places | None],
) -> list[Block] | None:
    """
    Split the loop's body into parts.

    Returns None where there are not two or more.
    """
    statements = loop.body.statements
    if len(statements) < 2:
        return None

    found = find_model_and_places(loop)
    if found is None:
        return None

    model, places = found
    joined = [
        (places[id(sink.origin)][0], places[id(source.origin)][0])
        for source, sink, _together in _list_conflicting_pairs(model)
        if places[id(source.origin)][0] > places[id(sink.origin)][0]
    ]
    cuts = _keep_cuts_safe_for_scalars(
        statements,
        _collect_cuts(len(statements), joined),
        effects.collect_upward_reads(later),
    )
    if not cuts:
        return None
    return [
        Block(tuple(statements[first : last + 1]))
        for first, last in _split(statements, cuts)
    ]


def _distribute_inner_loops(
    loop: Loop,
    later: Block,
    find_model_and_places: Callable[[Loop], _Places | None],
) -> Block | None:
    """
    Split each loop of the loop's body, in one iteration of the loop.

    Returns the body with the loops that a split gives in place of the loop
    they come from; None where no loop is split.
    """
    statements = loop.body.statements
    splittable = [
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, Loop)
        and len(statement.body.statements) > 1
        and not block_writes(statement.body)
        & effects.collect_header_values(statement)
    ]
    if not splittable:
        return None

    found = find_model_and_places(loop)
    if found is None:
        return None

    model, places = found
    joined: dict[int, list[tuple[int, int]]] = {
        index: [] for index in splittable
    }
    for source, sink, together in _list_conflicting_pairs(model):
        (outer, first), (sink_outer, second) = (
            places[id(source.origin)],
            places[id(sink.origin)],
        )
        if (
            together
            and outer == sink_outer
            and outer in joined
            and first is not None
            and second is not None
            and first > second
        ):
            joined[outer].append((second, first))

    rewritten: list[Assignment | Loop | If] = []
    changed = False
    for index, statement in enumerate(statements):
        if index not in joined or not isinstance(statement, Loop):
            rewritten.append(statement)
            continue

        inner = statement.body.statements

        # What reads a scalar of this loop after it: the other statements of the
        # body, its next iteration among them, the header, and what follows the
        # loop.
        others = Block(
            tuple(
                item
                for position, item in enumerate(statements)
                if position != index
            )
        )
        outside = (
            block_reads(others)
            | effects.collect_header_reads(loop)
            | effects.collect_upward_reads(later)
        )

        cuts = _keep_cuts_safe_for_scalars(
            inner, _collect_cuts(len(inner), joined[index]), outside
        )
        if not cuts:
            rewritten.append(statement)
            continue

        changed = True
        rewritten.extend(
            replace(statement, body=Block(tuple(inner[first : last + 1])))
            for first, last in _split(inner, cuts)
        )
    return Block(tuple(rewritten)) if changed else None
