"""Scalar lifetime checks and conservative ISL parallel-legality analysis.

The original execution order is retained. Ordered memory conflicts are sufficient
for proving independence; no value-based dependence removal or scheduling is done.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from functools import reduce
from types import MappingProxyType
from typing import NamedTuple, overload

import islpy as isl

from compiler.driver.options import IndependentLoop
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
    referenced_symbols,
    statement_reads,
    walk_expr,
)
from compiler.ir.integers import (
    LinearTerms,
    constant_integer,
    fits_integer,
    integer_of,
    linear_terms,
)
from compiler.ir.nodes import walk_statements

from . import effects
from .proof import ParallelizationError

# The first letters of the names in the relations of a region: of the axis of a loop and of the term that orders
# its iterations, of an event, of an array, and of a subscript that is not known.
_AXIS, _ORDER, _EVENT, _ARRAY, _ANY = "q", "r", "S", "A", "u"
# The first letter of the value of an element of another array, as a coordinate of an array's elements.
_VALUE = "w"
# The first letter of the extent of an array, which is never negative.
_SIZE = "d"


def value_name(symbol: Symbol) -> str:
    """The parameter that stands for the value an integer scalar has when the procedure starts."""
    return f"p{symbol.id}"


def size_name(symbol: Symbol, dimension: int) -> str:
    """The parameter that stands for the extent of an array along a dimension, counted from one."""
    return f"{_SIZE}{symbol.id}_{dimension}"


@dataclass(frozen=True)
class Affine:
    constant: int = 0
    terms: tuple[tuple[str, int], ...] = ()

    @classmethod
    def variable(cls, name: str) -> Affine:
        """The value of the parameter or the axis of that name."""
        return cls(terms=((name, 1),))

    def add(self, other: Affine) -> Affine:
        terms = dict(self.terms)
        for name, coefficient in other.terms:
            terms[name] = terms.get(name, 0) + coefficient
        return Affine(
            self.constant + other.constant,
            tuple(sorted((k, v) for k, v in terms.items() if v)),
        )

    def scale(self, factor: int) -> Affine:
        return Affine(
            self.constant * factor,
            tuple((k, v * factor) for k, v in self.terms if v * factor),
        )

    def __str__(self) -> str:
        return " + ".join(
            [
                str(self.constant),
                *(f"{value}*{name}" for name, value in self.terms),
            ]
        )


def affine_expression(
    expression: Expr,
    environment: Mapping[Symbol, Affine],
    iterators: Mapping[Symbol, Affine],
) -> Affine | None:
    """The value of an integer expression as affine in the parameters and the axes that ``environment`` and
    ``iterators`` give its scalars; None where it has none."""

    def leaf(node: Expr) -> LinearTerms | None:
        if isinstance(node, Literal):
            return (
                LinearTerms({}, int(node.value))
                if node.dtype is ScalarType.INTEGER
                else None
            )
        if (
            isinstance(node, Reference)
            and node.symbol.dtype is ScalarType.INTEGER
            and not node.symbol.rank
        ):
            value = iterators.get(node.symbol, environment.get(node.symbol))
            return (
                None
                if value is None
                else LinearTerms(dict(value.terms), value.constant)
            )
        if isinstance(node, Size):
            return LinearTerms({size_name(node.symbol, node.dimension): 1}, 0)
        return None

    value = linear_terms(expression, leaf)
    return (
        None
        if value is None
        else Affine(value.constant, tuple(sorted(value.terms.items())))
    )


def free_affine(expression: Expr) -> Affine | None:
    """The value of an integer expression as affine in the scalars it reads, each one a parameter of its own;
    None where it has none."""
    return affine_expression(
        expression,
        {
            symbol: Affine.variable(value_name(symbol))
            for symbol in referenced_symbols(expression)
        },
        {},
    )


# The kinds of conflict between two accesses to one element, by which of them comes first.
CONFLICT_KINDS = ("RAW", "WAR", "WAW")
# No loop of which the source promised that its iterations are independent (see ``prove_region``).
NO_PROMISES: Mapping[int, IndependentLoop] = MappingProxyType({})


def _event_index(relation: isl.Map, side: isl.dim_type) -> int:
    """The index of the event whose instances are on one side of a relation of the model."""
    return int(relation.get_tuple_name(side).removeprefix(_EVENT))


def ordered_conflicts(
    reads: isl.UnionMap, writes: isl.UnionMap, schedule: isl.UnionMap
) -> dict[str, isl.UnionMap]:
    """Relations map earlier statement instances to later conflicting instances.

    Only statements that touch the same array can conflict, so only their
    order is worked out: a body with many statements (inlined procedures, say)
    would otherwise order every pair of them.
    """
    schedule = schedule.intersect_domain(reads.domain().union(writes.domain()))
    meeting = {
        "RAW": writes.apply_range(reads.reverse()),
        "WAR": reads.apply_range(writes.reverse()),
        "WAW": writes.apply_range(writes.reverse()),
    }
    before = _order_of_pairs(schedule, meeting.values())
    return {
        kind: relation.intersect(before) for kind, relation in meeting.items()
    }


def _agreeing(pairs: isl.Map, axes: Iterable[int]) -> isl.Map:
    """The pairs of instances of a relation whose coordinates are the same on each of the axes."""
    return reduce(
        lambda kept, axis: kept.equate(
            isl.dim_type.in_, axis, isl.dim_type.out, axis
        ),
        axes,
        pairs,
    )


def _pieces(relation: isl.UnionMap) -> list[isl.Map]:
    """The maps of a relation, one for each pair of statements it relates."""
    maps = relation.get_map_list()
    return [maps.get_at(index) for index in range(maps.n_map())]


def _statement(piece: isl.Map, side: isl.dim_type) -> tuple[str | None, int]:
    """What tells the statement on one side of a map from the others: its name and its number of coordinates."""
    return piece.get_tuple_name(side), piece.dim(side)


def _order_of_pairs(
    schedule: isl.UnionMap, relations: Iterable[isl.UnionMap]
) -> isl.UnionMap:
    """The pairs of instances of which the first runs before the second, for the pairs of statements that
    some relation relates.

    Statements that share no element need no order, and most pairs of the
    statements of a large body share none: ordering every pair takes time by
    the square of their number.
    """
    times = {
        _statement(piece, isl.dim_type.in_): isl.UnionMap.from_map(piece)
        for piece in _pieces(schedule)
    }
    sinks: dict[tuple[str | None, int], set[tuple[str | None, int]]] = {}
    for relation in relations:
        for piece in _pieces(relation):
            sinks.setdefault(_statement(piece, isl.dim_type.in_), set()).add(
                _statement(piece, isl.dim_type.out)
            )
    before: isl.UnionMap | None = None
    for source, later in sinks.items():
        ends = [times[sink] for sink in sorted(later, key=str) if sink in times]
        if source not in times or not ends:
            continue
        order = times[source].lex_lt_union_map(reduce(isl.UnionMap.union, ends))
        before = order if before is None else before.union(order)
    return schedule.lex_lt_union_map(schedule) if before is None else before


class _Fact(NamedTuple):
    """What a branch knows of an element of an integer array that the region does not write: the element, by
    the affine values of its subscripts, and the least and greatest value it may have; None where unbounded."""

    mask: Symbol
    subscripts: tuple[Affine, ...]
    low: int | None
    high: int | None


@dataclass(frozen=True)
class _Event:
    origin: Assignment | Loop | If
    # The loops and the branches around the event.
    frame: _Frame
    reads: tuple[ArrayAccess, ...]
    writes: tuple[ArrayAccess, ...]
    environment: dict[Symbol, Affine]
    expressions: dict[Symbol, Expr]


@dataclass(frozen=True)
class _AffineRegionModel:
    """Unaccepted original event model, never parallel-execution authority."""

    region: ParallelRegion
    events: tuple[_Event, ...]
    # The elements that the events read and write, when each instance runs, and the iteration it belongs to.
    reads: isl.UnionMap
    writes: isl.UnionMap
    # The parts of the two relations of the accesses whose every subscript the model knows; None for a relation
    # all of whose accesses are those.
    exact_reads: tuple[str, ...] | None
    exact_writes: tuple[str, ...] | None
    schedule: isl.UnionMap
    parallel: isl.UnionMap
    conflicts: tuple[tuple[str, isl.UnionMap], ...]
    # What a parameter of the relations stands for, where that is a value known when the region starts.
    known: tuple[tuple[str, Expr], ...]
    # How the model's sets are written, for the instances that the loops around an event run.
    space: _Space

    def apart(self, relation: isl.UnionMap) -> isl.UnionMap:
        """The pairs of a conflict relation whose instances stand in different parallel iterations.

        Only the statements that the relation names are paired by their
        iteration: a body of many scalar statements (inlined procedures,
        say) would otherwise pair every two of its statements, which takes
        memory by the square of their number and says nothing.
        """
        involved = self.parallel.intersect_domain(
            relation.domain().union(relation.range())
        )
        return relation.subtract(involved.apply_range(involved.reverse()))

    def independence_condition(self) -> tuple[isl.Set, Expr] | None:
        """A condition on the values the region starts with under which no iteration conflicts with another.

        The conflict relations say for which parameter values two iterations
        touch the same element. Outside those values the region is independent.
        A case in which one of the region's loops has a single iteration is
        left out: such a condition would only say that a loop is too short to
        conflict with itself. So is a case in which a statement that takes part
        in a conflict does not run, because a loop around it has no iteration:
        such a condition would only say that the region does not do the work
        that conflicts.
        Returns the condition as a set of parameter values and as an expression,
        or None when nothing is left, or when the condition needs a value that
        is not known when the region starts.
        """
        conflicting, parties = None, set[int]()
        for _kind, relation in self.conflicts:
            bad = self.apart(relation)
            if not bad.is_empty():
                conflicting = (
                    bad.params()
                    if conflicting is None
                    else conflicting.union(bad.params())
                )
                maps = bad.get_map_list()
                parties.update(
                    _event_index(maps.get_at(index), side)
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
        iterations = isl.Set.from_union_set(self.parallel.range())
        pairs = isl.Map.from_domain_and_range(iterations, iterations)
        # Per loop of the region: the pairs of iterations that differ along it.
        apart = [
            pairs.order_lt(
                isl.dim_type.in_, axis, isl.dim_type.out, axis
            ).union(
                pairs.order_gt(isl.dim_type.in_, axis, isl.dim_type.out, axis)
            )
            for axis in range(iterations.dim(isl.dim_type.set))
        ]
        apart = [item for item in apart if not item.is_empty()]
        # Per statement of a conflict, the instances that the loops around it run.
        runs = [self.space.runs(index) for index in sorted(parties)]
        cases, expressions = list[isl.Set](), list[Expr]()
        for basic in free.get_basic_sets():
            case = isl.Set.from_basic_set(basic)
            if any(item.intersect_params(case).is_empty() for item in apart):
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
                coefficients = [
                    (
                        name,
                        constraint.get_coefficient_val(
                            isl.dim_type.param, index
                        ).to_python(),
                    )
                    for index, name in enumerate(names)
                ]
                coefficients = [
                    (name, value) for name, value in coefficients if value
                ]
                if any(name not in known for name, _value in coefficients):
                    return None
                constant = constraint.get_constant_val().to_python()
                if not fits_integer(constant) or any(
                    not fits_integer(value) for _name, value in coefficients
                ):
                    return None
                total: Expr = integer_of(constant)
                for name, value in coefficients:
                    total = Binary(
                        "+", total, Binary("*", integer_of(value), known[name])
                    )
                terms.append(
                    Binary(
                        "==" if constraint.is_equality() else ">=",
                        total,
                        integer_of(0),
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
        """The report of the region where its starting values satisfy the condition: its relations restricted to
        those values."""

        def within(relation: isl.UnionSet | isl.UnionMap) -> str:
            return str(relation.intersect_params(condition))

        return RegionReport(
            within(self.parallel.domain()),
            within(self.reads),
            within(self.writes),
            within(self.schedule),
            *(within(relation) for _kind, relation in self.conflicts),
            conservative=self.region.report.conservative,
        )

    def same_along(self, axis: int) -> bool:
        """Whether every two instances that conflict have the same coordinate on the axis of a loop of the
        prefix: that loop then carries no conflict, whatever loops run inside it."""
        return all(
            piece.order_lt(
                isl.dim_type.in_, axis, isl.dim_type.out, axis
            ).is_empty()
            and piece.order_gt(
                isl.dim_type.in_, axis, isl.dim_type.out, axis
            ).is_empty()
            for _kind, relation in self.conflicts
            for piece in _pieces(relation)
        )

    def unpromised(self, loops: int) -> bool:
        """Whether two parallel iterations conflict where a promise that the iterations of the first ``loops``
        loops are independent does not say they do not.

        The promise speaks of the conflicts that the model cannot decide: those
        through an access with a subscript the model does not know, between two
        iterations of those loops. A conflict between accesses whose subscripts
        it knows stands, and so does one within an iteration of the promised
        loops, between iterations of the loops inside them.
        """
        if self.exact_reads is None and self.exact_writes is None:
            return True
        reads = (
            self.reads
            if self.exact_reads is None
            else self.space.union_map(self.exact_reads)
        )
        writes = (
            self.writes
            if self.exact_writes is None
            else self.space.union_map(self.exact_writes)
        )
        exact = ordered_conflicts(reads, writes, self.schedule)
        if any(
            not self.apart(exact[kind]).is_empty() for kind in CONFLICT_KINDS
        ):
            return True
        if loops >= len(self.region.loops):
            return False
        return any(
            not _agreeing(piece, range(loops)).is_empty()
            for _kind, relation in self.conflicts
            for piece in _pieces(self.apart(relation))
        )

    def require_unconditional(self) -> ParallelRegion:
        for kind, relation in self.conflicts:
            bad = self.apart(relation)
            if not bad.is_empty():
                mapping = bad.get_map_list().get_at(0)
                source = self.events[_event_index(mapping, isl.dim_type.in_)]
                sink = self.events[_event_index(mapping, isl.dim_type.out)]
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


@overload
def resolve_definitions(
    expression: ArrayAccess, definitions: Mapping[Symbol, Expr]
) -> ArrayAccess: ...
@overload
def resolve_definitions(
    expression: Expr, definitions: Mapping[Symbol, Expr]
) -> Expr: ...
def resolve_definitions(
    expression: Expr, definitions: Mapping[Symbol, Expr]
) -> Expr:
    """The expression with every scalar that has a definition replaced by it."""
    if isinstance(expression, Reference):
        return definitions.get(expression.symbol, expression)
    if isinstance(expression, Unary):
        return replace(
            expression,
            operand=resolve_definitions(expression.operand, definitions),
        )
    if isinstance(expression, Binary):
        return replace(
            expression,
            left=resolve_definitions(expression.left, definitions),
            right=resolve_definitions(expression.right, definitions),
        )
    if isinstance(expression, (IntrinsicCall, ArrayAccess)):
        name = (
            "arguments" if isinstance(expression, IntrinsicCall) else "indices"
        )
        values = tuple(
            resolve_definitions(value, definitions)
            for value in getattr(expression, name)
        )
        return replace(expression, **{name: values})
    return expression


@dataclass(frozen=True)
class _Scope:
    """The loops whose iterations a region runs in parallel, what one iteration runs, and the scalars it owns."""

    loops: tuple[Loop, ...]
    body: Block
    assignments: tuple[Assignment, ...]
    mapped: frozenset[Symbol]
    # The scalars that every iteration has for itself: those the body assigns and the variables of its loops.
    private: frozenset[Symbol]


def _scope(loop: Loop, live: AbstractSet[Symbol], depth: int) -> _Scope:
    """The scope of the region that runs ``depth`` loops of the nest's prefix in parallel.

    ``live`` are the symbols that the statements after the nest read before
    they assign them: no scalar of the region may be one of them.
    """
    loops, body = effects.mapped_prefix(loop)
    if depth < len(loops):
        # The prefix's inner loops run inside each parallel iteration, in their order.
        loops, body = loops[:depth], loops[depth - 1].body
    assignments = tuple(effects.assignments(body))
    mapped = {item.iterator for item in loops}
    scalar_writes = {
        stmt.target.symbol
        for stmt in assignments
        if isinstance(stmt.target, Reference)
    }
    private = scalar_writes | {
        item.iterator for item in effects.all_loops(body)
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
    """One loop as a coordinate of the events inside it."""

    name: str
    # The constraints that keep the coordinate inside the loop's bounds.
    constraints: tuple[str, ...]
    # The term that orders the loop's iterations, and the constraints that define it where it is a name of
    # its own.
    order: str
    order_conditions: tuple[str, ...]


@dataclass(frozen=True)
class _Frame:
    """Where a statement stands: the loops and the branches around it."""

    # The value of each loop variable around the statement, as its axis.
    active: Mapping[Symbol, Affine]
    coordinates: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    # The constraints of the loops alone.
    extent: tuple[str, ...] = ()
    order: tuple[str, ...] = ()
    order_conditions: tuple[str, ...] = ()
    facts: tuple[_Fact, ...] = ()

    def at(self, *position: str) -> _Frame:
        """The frame of what stands at the position inside this one, in execution order."""
        return replace(self, order=(*self.order, *position))

    def where(self, predicate: str | None) -> _Frame:
        """The frame of a branch that the predicate selects; one that is not known selects everything."""
        return (
            self
            if predicate is None
            else replace(self, conditions=(*self.conditions, predicate))
        )

    def knowing(self, facts: Sequence[_Fact]) -> _Frame:
        """The frame of a branch that knows the facts of elements."""
        return replace(self, facts=(*self.facts, *facts)) if facts else self

    def inside(self, iterator: Symbol, axis: _Axis) -> _Frame:
        """The frame of the body of a loop with the iterator, whose coordinate is the axis."""
        return _Frame(
            {**self.active, iterator: Affine.variable(axis.name)},
            (*self.coordinates, axis.name),
            (*self.conditions, *axis.constraints),
            (*self.extent, *axis.constraints),
            (*self.order, axis.order),
            (*self.order_conditions, *axis.order_conditions),
            self.facts,
        )

    def event(
        self,
        origin: Assignment | Loop | If,
        reads: tuple[ArrayAccess, ...],
        writes: tuple[ArrayAccess, ...],
        scalars: _Scalars,
    ) -> _Event:
        """The event of a statement in this frame, with what is known of the scalars before it."""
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
    """What is known of the scalars before a statement of one parallel iteration."""

    # The integers that are affine in the parameters and the axes.
    values: dict[Symbol, Affine]
    # The expressions that scalars stand for, with the definitions before them substituted.
    definitions: dict[Symbol, Expr]
    # The scalars that have a value on every path to the statement.
    available: set[Symbol]

    def copy(self) -> _Scalars:
        return _Scalars(
            dict(self.values), dict(self.definitions), set(self.available)
        )

    def drop_readers(self, symbols: AbstractSet[Symbol]) -> None:
        """Forget the definitions that read one of the symbols, which has changed."""
        for key in [
            k
            for k, expr in self.definitions.items()
            if referenced_symbols(expr) & symbols
        ]:
            self.definitions.pop(key, None)

    def forget(self, symbols: AbstractSet[Symbol]) -> None:
        """Forget the values of the symbols and what reads them: a branch or a loop may have changed them."""
        for symbol in symbols:
            self.values.pop(symbol, None)
            self.definitions.pop(symbol, None)
        self.drop_readers(symbols)

    def entering(self, loop: Loop) -> _Scalars:
        """What is known in every iteration of the loop's body.

        Scalar recurrences are serial within one parallel iteration, but their
        values cannot be modeled as one affine substitution reused for every
        iteration of the loop.
        """
        carried = block_writes(loop.body) & effects.upward_reads(loop.body)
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
                and not (referenced_symbols(value) & changing)
            },
            self.available | {loop.iterator},
        )


class _Access(NamedTuple):
    """One access of an event to an array."""

    event: int
    kind: str
    symbol: Symbol
    # The subscripts with the scalar definitions before the event substituted.
    subscripts: tuple[Expr, ...]
    # Their affine values; None where there is none.
    values: tuple[Affine | None, ...]
    active: Mapping[Symbol, Affine]


def _array_reads(expressions: Iterable[Expr]) -> tuple[ArrayAccess, ...]:
    return tuple(
        node
        for expression in expressions
        for node in walk_expr(expression)
        if isinstance(node, ArrayAccess)
    )


def _may_trap(node: Expr) -> bool:
    """A division or remainder whose divisor may be 0, or -1 under the most negative dividend."""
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


def _fixed(expression: Expr, start_values: AbstractSet[Symbol]) -> bool:
    """Built from nothing but total integer operations on values the region starts with."""
    nodes = tuple(walk_expr(expression))
    if any(isinstance(node, (ArrayAccess, Size)) for node in nodes):
        return False
    if any(_may_trap(node) for node in nodes):
        return False
    return (
        bool(referenced_symbols(expression))
        and referenced_symbols(expression) <= start_values
    )


# The relations of an affine predicate, by the operators that state them.
_RELATIONS = {"==": "=", "/=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
# The words of ISL for the logical operators of Fortran.
_CONNECTIVES = {".and.": "and", ".or.": "or"}
# The relation with its operands swapped, and the one that holds where it fails.
_REVERSED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
_NEGATED = {"=": "!=", "!=": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}


class _EventModel:
    """The statements of one parallel iteration of a region as events: each with the loops and branches
    around it, the arrays it reads and writes, and what is known of the scalars before it.

    Building it names every axis and every parameter that the relations of the
    region are stated in, and notes where the model is wider than the source.
    """

    def __init__(
        self, region_id: int, scope: _Scope, defined: AbstractSet[Symbol]
    ) -> None:
        self.region_id, self.scope, self.defined = region_id, scope, defined
        self.events: list[_Event] = []
        # The symbols that the region takes from outside.
        self.captured: set[Symbol] = set()
        self.parameters: set[str] = set()
        # Whether a bound, a stride, a predicate or a subscript is modeled wider than it is.
        self.conservative = False
        # The names of the subscripts that are one unknown value while the region runs.
        self.unknown: dict[Expr, str] = {}
        self._axes = 0

    def check_reads(
        self,
        symbols: AbstractSet[Symbol],
        available: AbstractSet[Symbol],
        location: SourceLocation,
    ) -> None:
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

    def affine_or_unknown(
        self,
        expression: Expr,
        values: Mapping[Symbol, Affine],
        active: Mapping[Symbol, Affine],
    ) -> Affine | None:
        value = affine_expression(expression, values, active)
        if value is not None:
            self.parameters.update(
                name for name, _ in value.terms if not name.startswith(_AXIS)
            )
        return value

    def affine_predicate(
        self,
        expression: Expr,
        values: Mapping[Symbol, Affine],
        active: Mapping[Symbol, Affine],
    ) -> str | None:
        """Exact integer predicates constrain the events in each branch; None where the predicate is not one.

        Array/real/unknown predicates retain the enclosing domain. Predicate
        reads themselves are always evaluated in that enclosing domain.
        """
        if isinstance(expression, Unary) and expression.operator == ".not.":
            operand = self.affine_predicate(expression.operand, values, active)
            return None if operand is None else "not (" + operand + ")"
        if not isinstance(expression, Binary):
            return None
        if expression.operator in _CONNECTIVES:
            left = self.affine_predicate(expression.left, values, active)
            right = (
                None
                if left is None
                else self.affine_predicate(expression.right, values, active)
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
        lower = affine_expression(expression.left, values, active)
        upper = (
            None
            if lower is None
            else affine_expression(expression.right, values, active)
        )
        if lower is None or upper is None:
            return None
        self.parameters.update(
            name
            for value in (lower, upper)
            for name, _ in value.terms
            if not name.startswith(_AXIS)
        )
        return "(" + str(lower) + ") " + relation + " (" + str(upper) + ")"

    def axis(
        self,
        item: Loop,
        values: Mapping[Symbol, Affine],
        active: Mapping[Symbol, Affine],
        is_mapped: bool,
    ) -> _Axis:
        """Name the next axis and state the loop's bounds on it.

        A bound of a parallel loop that is not affine is a parameter: it is
        evaluated once, before the region. So is one of a loop inside an
        iteration that reads nothing the iteration computes.
        """
        axis = f"{_AXIS}{self._axes}"
        order_axis = f"{_ORDER}{self._axes}"
        self._axes += 1
        axes: list[str] = []
        bounds: list[Affine | None] = []
        for suffix, expression in (
            ("lower", item.lower),
            ("upper", item.upper),
            ("step", item.step_expression()),
        ):
            value = self.affine_or_unknown(expression, values, active)
            if value is None and (
                is_mapped
                or not (
                    referenced_symbols(expression)
                    & (set(active) | self.scope.private)
                )
            ):
                name = f"b{self.region_id}_{axis}_{suffix}"
                self.parameters.add(name)
                value = Affine.variable(name)
            bounds.append(value)
        lower, upper, step = bounds
        self.conservative |= any(value is None for value in bounds)
        if step is not None and not step.terms:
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
                axis, tuple(axes), axis if sign > 0 else f"-{axis}", ()
            )
        if step is not None:
            self.conservative = True
            positive = [f"({step}) > 0"]
            negative = [f"({step}) < 0"]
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
                tuple(axes),
                order_axis,
                (
                    f"((({step}) > 0 and {order_axis} = {axis}) or (({step}) < 0 and {order_axis} = -{axis}))",
                ),
            )
        # An unknown sequential stride/bound only widens this thread's domain.
        # Across-thread order is determined by the mapped prefix before it.
        return _Axis(axis, tuple(axes), axis, ())

    def prefix(
        self, environment: Mapping[Symbol, Affine]
    ) -> tuple[_Frame, set[Symbol]]:
        """The frame of one parallel iteration, and the loop variables that have their values in it."""
        frame = _Frame({})
        for item in self.scope.loops:
            self.captured.update(effects.header_reads(item))
            frame = frame.inside(
                item.iterator, self.axis(item, environment, frame.active, True)
            )
        return frame, {item.iterator for item in self.scope.loops}

    def visit(
        self, block: Block, scalars: _Scalars, frame: _Frame
    ) -> set[Symbol]:
        """Add the events of the block's statements; return the scalars that have a value after it."""
        scalars = scalars.copy()
        for index, statement in enumerate(block.statements):
            here = frame.at(str(index))
            if isinstance(statement, Assignment):
                self._assignment(statement, scalars, here)
            elif isinstance(statement, If):
                self._branch(statement, scalars, here)
            else:
                self._loop(statement, scalars, here)
        return scalars.available

    def _assignment(
        self, statement: Assignment, scalars: _Scalars, frame: _Frame
    ) -> None:
        self.check_reads(
            statement_reads(statement), scalars.available, statement.location
        )
        target = statement.target
        if isinstance(target, ArrayAccess):
            self.captured.add(target.symbol)
            self.events.append(
                frame.event(
                    statement,
                    _array_reads((statement.value, *target.indices)),
                    (target,),
                    scalars,
                )
            )
            scalars.drop_readers({target.symbol})
            return
        self.events.append(
            frame.event(
                statement, _array_reads((statement.value,)), (), scalars
            )
        )
        symbol = target.symbol
        scalars.available.add(symbol)
        resolved = resolve_definitions(statement.value, scalars.definitions)
        scalars.drop_readers({symbol})
        scalars.definitions[symbol] = resolved
        if symbol.dtype is ScalarType.INTEGER:
            value = self.affine_or_unknown(
                statement.value, scalars.values, frame.active
            )
            if value is None:
                scalars.values.pop(symbol, None)
            else:
                scalars.values[symbol] = value

    def _branch(self, statement: If, scalars: _Scalars, frame: _Frame) -> None:
        predicate = self.affine_predicate(
            statement.condition, scalars.values, frame.active
        )
        self.conservative |= predicate is None
        self.check_reads(
            referenced_symbols(statement.condition),
            scalars.available,
            statement.location,
        )
        predicate_reads = _array_reads((statement.condition,))
        if predicate_reads:
            self.events.append(
                frame.at("0").event(statement, predicate_reads, (), scalars)
            )
        then_frame = frame.at("1").where(
            None if predicate is None else f"({predicate})"
        )
        else_frame = frame.at("2").where(
            None if predicate is None else f"not ({predicate})"
        )
        then_available = self.visit(
            statement.then_body,
            scalars,
            then_frame.knowing(
                self.facts(statement.condition, True, scalars, frame)
            ),
        )
        else_available = self.visit(
            statement.else_body,
            scalars,
            else_frame.knowing(
                self.facts(statement.condition, False, scalars, frame)
            ),
        )
        scalars.available.update(then_available & else_available)
        # Branch-local values cannot be substituted after the join.
        scalars.forget(
            block_writes(statement.then_body)
            | block_writes(statement.else_body)
        )

    def facts(
        self, condition: Expr, holds: bool, scalars: _Scalars, frame: _Frame
    ) -> list[_Fact]:
        """What the condition says of elements of integer arrays where it ``holds``, or where it does not.

        A comparison of an element with an integer constant bounds the element's
        value. Where a conjunction holds, each of its terms does; where a
        disjunction fails, each of its terms fails. Other conditions say nothing.
        """
        if isinstance(condition, Unary) and condition.operator == ".not.":
            return self.facts(condition.operand, not holds, scalars, frame)
        if not isinstance(condition, Binary):
            return []
        if condition.operator == (".and." if holds else ".or."):
            return [
                *self.facts(condition.left, holds, scalars, frame),
                *self.facts(condition.right, holds, scalars, frame),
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
            value = constant_integer(other)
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
            affine_expression(index, scalars.values, frame.active)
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

    def _loop(self, statement: Loop, scalars: _Scalars, frame: _Frame) -> None:
        self.check_reads(
            effects.header_reads(statement),
            scalars.available,
            statement.location,
        )
        reads = _array_reads(statement.header_expressions())
        if reads:
            self.events.append(
                frame.at("0").event(statement, reads, (), scalars)
            )
        axis = self.axis(statement, scalars.values, frame.active, False)
        self.visit(
            statement.body,
            scalars.entering(statement),
            frame.at("1").inside(statement.iterator, axis),
        )
        # A zero-trip body cannot define a scalar. Its iterator is still
        # assigned the initial value, but its final affine value is unknown.
        scalars.available.add(statement.iterator)
        scalars.forget(block_writes(statement.body) | {statement.iterator})

    def accesses(self, start_values: AbstractSet[Symbol]) -> list[_Access]:
        """Every access of every event, with the affine value of each subscript where it has one.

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
                        resolve_definitions(expr, event.expressions)
                        for expr in access.indices
                    )
                    values = tuple(
                        self.affine_or_unknown(expr, event.environment, active)
                        for expr in access.indices
                    )
                    values = tuple(
                        value
                        if value is not None
                        or not _fixed(expression, start_values)
                        else self._unknown_value(expression)
                        for value, expression in zip(
                            values, resolved, strict=True
                        )
                    )
                    # A later injectivity certificate may use affine operands of
                    # this otherwise nonlinear expression. Collect their parameters
                    # before constructing any ISL spaces.
                    for expression in resolved:
                        for node in walk_expr(expression):
                            self.affine_or_unknown(
                                node, event.environment, active
                            )
                    result.append(
                        _Access(
                            index, kind, access.symbol, resolved, values, active
                        )
                    )
        return result

    def _unknown_value(self, expression: Expr) -> Affine:
        name = self.unknown.setdefault(
            expression, f"v{self.region_id}_{len(self.unknown)}"
        )
        self.parameters.add(name)
        return Affine.variable(name)


@dataclass(frozen=True)
class _Space:
    """How the sets and maps of a model are written for ISL: its parameters and the domains of its events."""

    # The declaration of the parameters that opens every set and map.
    prefix: str
    # That the extents of arrays are not negative.
    sizes: tuple[str, ...]
    events: tuple[_Event, ...]

    @classmethod
    def of(
        cls, parameters: AbstractSet[str], events: Sequence[_Event]
    ) -> _Space:
        names = sorted(parameters)
        return cls(
            f"[{','.join(names)}] -> " if names else "",
            tuple(f"{name} >= 0" for name in names if name.startswith(_SIZE)),
            tuple(events),
        )

    def domain(self, event: _Event) -> str:
        return " and ".join((*event.frame.conditions, *self.sizes)) or "true"

    def instance(self, index: int) -> str:
        return (
            f"{_EVENT}{index}[{','.join(self.events[index].frame.coordinates)}]"
        )

    def union_map(self, parts: Iterable[str]) -> isl.UnionMap:
        return isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, self.prefix + "{ " + "; ".join(parts) + " }"
        )

    def points(self, index: int, constraint: str) -> isl.Set:
        """The points in the coordinates of the event at ``index`` that satisfy the constraint."""
        coordinates = ",".join(self.events[index].frame.coordinates)
        return isl.Set.read_from_str(
            isl.DEFAULT_CONTEXT,
            self.prefix + "{ [" + coordinates + "] : " + constraint + " }",
        )

    def runs(self, index: int) -> isl.Set:
        """The instances of an event that the loops around it run, whatever the branches it is in decide."""
        constraint = (
            " and ".join((*self.events[index].frame.extent, *self.sizes))
            or "true"
        )
        return isl.Set.read_from_str(
            isl.DEFAULT_CONTEXT,
            self.prefix
            + "{ "
            + self.instance(index)
            + " : "
            + constraint
            + " }",
        )


def _injective_squares(
    accesses: Sequence[_Access], space: _Space
) -> dict[tuple[Symbol, int], dict[int, str]]:
    """The dimensions of arrays that every access addresses through the same square, where the square tells
    its operand: per array and dimension, the axis that stands for the subscript in each event.

    An identical square of an affine expression is injective on a proven
    single-sign domain; in that case equality of addresses is exactly equality
    of its input axis.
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
            axis = _signed_axis(expression.left, entry, space)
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
    """The one axis that an operand follows in an event, and the signs it keeps there."""

    name: str
    nonnegative: bool
    nonpositive: bool


def _signed_axis(
    operand: Expr, access: _Access, space: _Space
) -> _SignedAxis | None:
    """The axis that the operand follows in the access's event, if it is affine in exactly one."""
    event = space.events[access.event]
    value = affine_expression(operand, event.environment, access.active)
    if value is None:
        return None
    axes = [
        name for name, _coefficient in value.terms if name.startswith(_AXIS)
    ]
    if len(axes) != 1:
        return None
    domain = space.points(access.event, space.domain(event))
    return _SignedAxis(
        axes[0],
        domain.is_subset(space.points(access.event, f"({value}) >= 0")),
        domain.is_subset(space.points(access.event, f"({value}) <= 0")),
    )


def _certified_tuples(
    accesses: Sequence[_Access],
    events: Sequence[_Event],
    injective: AbstractSet[str],
) -> dict[Symbol, list[tuple[Expr, ...]]]:
    """The subscript tuples of the arrays whose accesses the caller's check covers.

    A caller may check, before the region runs, that the subscript tuples an
    array is written through address a different element in every iteration,
    and different elements from one another. When every access to that array
    in the region goes through such a tuple at the same loop depth, two
    accesses touch the same element exactly when they use the same tuple in
    the same iteration, whatever the index values are. A tuple that is only
    read is not covered: nothing was checked about the elements it names.
    """
    by_symbol: dict[Symbol, list[_Access]] = {}
    for access in accesses:
        by_symbol.setdefault(access.symbol, []).append(access)
    certified: dict[Symbol, list[tuple[Expr, ...]]] = {}
    for symbol, entries in by_symbol.items():
        coordinates = events[entries[0].event].frame.coordinates
        if (
            symbol.name.lower() in injective
            and coordinates
            and all(
                any(value is None for value in entry.values)
                and any(
                    isinstance(node, ArrayAccess)
                    for expression in entry.subscripts
                    for node in walk_expr(expression)
                )
                and events[entry.event].frame.coordinates == coordinates
                for entry in entries
            )
        ):
            tuples: list[tuple[Expr, ...]] = []
            for entry in entries:
                if entry.subscripts not in tuples:
                    tuples.append(entry.subscripts)
            if all(
                any(
                    entry.kind == "write" and entry.subscripts == item
                    for entry in entries
                )
                for item in tuples
            ):
                certified[symbol] = tuples
    return certified


# An array whose element a branch knows the value of, and how far its subscripts are from those of the
# accessed array's element: the same for every access, whatever the iteration.
_Known = tuple[Symbol, tuple[Affine, ...]]


def _known_values(
    accesses: Sequence[_Access],
    events: Sequence[_Event],
    certified: AbstractSet[Symbol],
) -> dict[Symbol, tuple[_Known, ...]]:
    """Per array, the integer arrays that some branch knows the value of at an element that the array is
    accessed at, and that the region does not write.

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
        for fact, offset in _facts_of(access, events):
            if fact.mask not in written and fact.mask != access.symbol:
                known.setdefault(access.symbol, set()).add((fact.mask, offset))
    return {
        symbol: tuple(
            sorted(items, key=lambda item: (item[0].id, str(item[1])))
        )
        for symbol, items in known.items()
    }


def _facts_of(
    access: _Access, events: Sequence[_Event]
) -> list[tuple[_Fact, tuple[Affine, ...]]]:
    """The facts of the access's event about an element of another array of the access's rank, each with the
    offset of that element's subscripts from the access's, where no loop changes it."""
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
            for name, _coefficient in item.terms
        ):
            found.append((fact, offset))
    return found


class _Accessed(NamedTuple):
    """The elements that the events read or write, and whether some address stands for more than its element."""

    relation: isl.UnionMap
    # The parts of the relation of the accesses whose every subscript the model knows; None where that is every
    # access.
    exact: tuple[str, ...] | None
    wider: bool


def _access_relation(
    kind: str,
    accesses: Sequence[_Access],
    space: _Space,
    squares: Mapping[tuple[Symbol, int], Mapping[int, str]],
    certified: Mapping[Symbol, Sequence[tuple[Expr, ...]]],
    known: Mapping[Symbol, tuple[_Known, ...]],
) -> _Accessed:
    """The elements that the events read or write.

    Non-affine coordinates are conservatively unconstrained. An array of
    ``known`` has a coordinate more per array it names, the value of that
    array's element at the subscripts, as ``_known_values`` says.
    """
    conservative = False
    parts, exact = list[str](), list[str]()
    for access in accesses:
        if access.kind != kind:
            continue
        event, symbol = space.events[access.event], access.symbol
        unknown = False
        if symbol in certified:
            # The coordinates and the tuple stand for the element; they are not its physical position.
            conservative = True
            outputs = [
                *event.frame.coordinates,
                str(certified[symbol].index(access.subscripts)),
            ]
        else:
            outputs = []
            for dimension, value in enumerate(access.values):
                replacement = squares.get((symbol, dimension), {}).get(
                    access.event
                )
                unknown |= replacement is None and value is None
                outputs.append(
                    replacement
                    if replacement is not None
                    else str(value)
                    if value is not None
                    else f"{_ANY}{dimension}"
                )
            conservative |= unknown
        bounds: list[str] = []
        facts = _facts_of(access, space.events)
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
        domain = " and ".join((space.domain(event), *bounds))
        parts.append(
            f"{space.instance(access.event)} -> {_ARRAY}{symbol.id}[{','.join(outputs)}] : {domain}"
        )
        if not unknown:
            exact.append(parts[-1])
    return _Accessed(
        space.union_map(parts),
        None if len(exact) == len(parts) else tuple(exact),
        conservative,
    )


def _schedule(space: _Space) -> isl.UnionMap:
    """When each instance of each event runs, as a point of one time that orders them all."""
    width = max((len(event.frame.order) for event in space.events), default=0)
    parts: list[str] = []
    for index, event in enumerate(space.events):
        order, conditions = event.frame.order, event.frame.order_conditions
        time = ",".join((*order, *("0",) * (width - len(order))))
        parts.append(
            f"{space.instance(index)} -> T[{time}] : {space.domain(event)}"
            + (" and " + " and ".join(conditions) if conditions else "")
        )
    return space.union_map(parts)


def _start_values(environment: Mapping[Symbol, Affine]) -> set[Symbol]:
    """The integer parameters that still have the values the procedure was called with."""
    return {
        symbol
        for symbol in environment
        if symbol.parameter
        and symbol.dtype is ScalarType.INTEGER
        and environment[symbol] == Affine.variable(value_name(symbol))
    }


def _region_model(
    region_id: int,
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    live: AbstractSet[Symbol],
    *,
    injective: AbstractSet[str] = frozenset(),
    depth: int,
) -> _AffineRegionModel:
    scope = _scope(loop, live, depth)
    model = _EventModel(region_id, scope, defined)
    iteration, available = model.prefix(environment)
    model.visit(
        scope.body, _Scalars(dict(environment), {}, available), iteration
    )
    start_values = _start_values(environment)
    accesses = model.accesses(start_values)
    space = _Space.of(model.parameters, model.events)
    squares = _injective_squares(accesses, space)
    certified = _certified_tuples(accesses, model.events, injective)
    known = _known_values(accesses, model.events, set(certified))
    read = _access_relation("read", accesses, space, squares, certified, known)
    written = _access_relation(
        "write", accesses, space, squares, certified, known
    )
    reads, writes = read.relation, written.relation
    schedule = _schedule(space)
    parallel = space.union_map(
        f"{space.instance(index)} -> P[{','.join(iteration.coordinates)}] : {space.domain(event)}"
        for index, event in enumerate(space.events)
    )
    conflicts = ordered_conflicts(reads, writes, schedule)
    report = RegionReport(
        str(parallel.domain()),
        str(reads),
        str(writes),
        str(schedule),
        *(str(conflicts[kind]) for kind in CONFLICT_KINDS),
        conservative=model.conservative or read.wider or written.wider,
    )
    read_arrays, write_arrays = effects.array_effects(Block((loop,)))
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
            (value_name(symbol), Reference(symbol))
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
        tuple(conflicts.items()),
        known,
        space,
    )


def _region_under_condition(model: _AffineRegionModel) -> ParallelRegion:
    """The model's region where its iterations are independent, else where they are under a condition on its
    starting values.

    The condition allows no parameter values for which a conflict pairs two
    iterations, and that is all that restricting the model to those values
    changes: the region is the model's, its report the model's relations
    under the condition.
    """
    try:
        return model.require_unconditional()
    except ParallelizationError:
        condition = model.independence_condition()
        if condition is None:
            raise
        cases, expression = condition
        return replace(
            model.region,
            report=model.report_within(cases),
            assumptions=(expression,),
        )


def _interchanged(
    loops: Sequence[Loop], body: Block, outer: Sequence[int]
) -> Loop | None:
    """The nest with the loops at ``outer`` around the others, each group in its order, where it is the same nest.

    The loops of a mapped prefix are perfectly nested and none of their
    headers reads what the nest computes, so the nest runs the same iterations
    whichever of them is outside. A first loop whose header reads a value the
    body assigns reads it once, before the nest: it stays where it is.
    """
    order = (
        *outer,
        *(index for index in range(len(loops)) if index not in outer),
    )
    nest: Loop | None = None
    for index in reversed(order):
        nest = replace(loops[index], body=body)
        body = Block((nest,))
    return (
        nest
        if nest is not None
        and len(effects.mapped_prefix(nest)[0]) == len(loops)
        else None
    )


def prove_region(
    region_id: int,
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    later: Block,
    *,
    injective: AbstractSet[str] = frozenset(),
    promises: Mapping[int, IndependentLoop] = NO_PROMISES,
) -> ParallelRegion:
    """The region when its iterations are independent, if need be under a condition on its starting values;
    where they are not, ParallelizationError with the evidence. The nest has passed semantic validation.

    Its parallel iterations are those of the loops of the nest's perfect
    prefix. Where they are not independent, those of some of the loops may
    be: of every loop whose iterations are independent of each other with
    the other loops inside it. The others then run inside each parallel
    iteration, in their order, as a loop that sums into an element does, or
    one that hands a value on to the next element. That is the source's order
    for everything that depends on each other: what two different parallel
    iterations do is independent, and what one of them does keeps the order
    of the loops that are left.

    The first loop goes inside only where every other loop is parallel then.
    Otherwise the nest is no region: whoever asked may run that loop itself
    and ask for its body, whose loops may be independent in more ways once
    one iteration of the first is all there is.

    Fewer loops are taken only where they are independent whatever the
    scalars are: a condition would mostly say that the other loops are too
    short to conflict, which a condition on the whole prefix already leaves
    out. What fails is reported for the whole prefix.

    ``injective`` names arrays whose subscript tuple the caller guarantees to
    address a different element in every iteration of a nest that uses it.
    ``promises`` are the loops whose OpenMP directive promised their
    iterations independent, by the line of their DO statement: where the
    nest's loop is one, the promise answers for the conflicts the model
    cannot decide (see ``_AffineRegionModel.unpromised``), first for all the
    loops of the prefix, last for the promised loops alone.
    """
    loops, body = effects.mapped_prefix(loop)
    live = effects.upward_reads(later)

    def modelled(nest: Loop, depth: int) -> _AffineRegionModel:
        """The model of the nest with its first ``depth`` loops as the region's."""
        return _region_model(
            region_id,
            nest,
            environment,
            defined,
            live,
            injective=injective,
            depth=depth,
        )

    model = modelled(loop, len(loops))
    try:
        return _region_under_condition(model)
    except ParallelizationError as error:
        failure = error
    promise = _promise(loop, model, promises)
    if promise is not None and not model.unpromised(
        min(promise.loops, len(loops))
    ):
        return _resting_on_promise(model.region, loop)
    region = _fewer_loops(loop, model, modelled)
    if region is None and promise is not None and promise.loops < len(loops):
        region = _promised_loops(loop, promise.loops, modelled)
    if region is None:
        raise failure
    return region


def _promise(
    loop: Loop,
    model: _AffineRegionModel,
    promises: Mapping[int, IndependentLoop],
) -> IndependentLoop | None:
    """The promise of independent iterations of the nest's loop, where it covers what the model holds.

    It covers the statements of the loop, and those of the pure procedures
    that they call, which the frontend inlines and which hold no OpenMP
    construct to order the iterations: not those of a nest joined to it. An
    array that the directive made private is each thread's own, which the
    region's is not.
    """
    promise = promises.get(loop.location.line)
    if promise is None or loop.location.call_stack:
        return None
    if any(
        not promise.first
        <= _line_in(event.origin.location, loop.location.path)
        <= promise.last
        for event in model.events
    ):
        return None
    arrays = {
        symbol.name.lower()
        for symbol in (*model.region.read_symbols, *model.region.write_symbols)
    }
    return (
        None if arrays & {name.lower() for name in promise.private} else promise
    )


# A call that the frontend inlined, as the location of the statements it brought keeps it: the caller, the path
# and line of the call, and the callee.
_INLINED_CALL = re.compile(r" at (?P<path>.+):(?P<line>\d+) -> ")


def _line_in(location: SourceLocation, path: str) -> int:
    """The line of the source at ``path`` that a statement stands for: its own, or that of the outermost call
    through which it was inlined; 0 where that is in another source."""
    if not location.call_stack:
        return location.line if location.path == path else 0
    call = _INLINED_CALL.search(location.call_stack[0])
    return (
        int(call.group("line"))
        if call is not None and call.group("path") == path
        else 0
    )


def _resting_on_promise(region: ParallelRegion, loop: Loop) -> ParallelRegion:
    """The region, whose report says that its independence rests on the promise of the loop's directive."""
    return replace(
        region, report=replace(region.report, promised_by=str(loop.location))
    )


def _fewer_loops(
    loop: Loop,
    model: _AffineRegionModel,
    modelled: Callable[[Loop, int], _AffineRegionModel],
) -> ParallelRegion | None:
    """The region of the loops of the prefix that are independent with the others inside them, where there is
    one; ``model`` is that of the whole prefix, which failed, and ``modelled`` gives the model of a nest with
    its first loops as the region's."""
    loops, body = effects.mapped_prefix(loop)
    if len(loops) == 1:
        # The one loop alone is the whole prefix.
        return None
    # A loop outside the others pairs the same instances as the prefix does, in another order: its iterations are
    # independent where no two instances that conflict differ along its axis.
    free = [
        index
        for index in range(len(loops))
        if model.same_along(index)
        and _interchanged(loops, body, (index,)) is not None
    ]
    if not free or (free[0] and len(free) < len(loops) - 1):
        return None
    # Loops that are each independent with the others inside are independent together: no two
    # iterations that depend on each other differ in any of them.
    nest = (
        loop
        if free == list(range(len(free)))
        else _interchanged(loops, body, free)
    )
    if nest is None:
        return None
    try:
        return modelled(nest, len(free)).require_unconditional()
    except ParallelizationError:
        return None


def _promised_loops(
    loop: Loop, depth: int, modelled: Callable[[Loop, int], _AffineRegionModel]
) -> ParallelRegion | None:
    """The region of the first ``depth`` loops, those a promise covers, with the loops inside them in each of
    their iterations, where the model or the promise answers for its independence."""
    model = modelled(loop, depth)
    try:
        return model.require_unconditional()
    except ParallelizationError:
        return (
            None
            if model.unpromised(depth)
            else _resting_on_promise(model.region, loop)
        )


def _cuts(count: int, joined: Iterable[tuple[int, int]]) -> set[int]:
    """The places between ``count`` statements where a loop may be cut, ``k`` before the statement ``k``, when
    each pair ``(first, last)`` of ``joined`` must stay in one part."""
    cuts = set(range(1, count))
    for first, last in joined:
        cuts.difference_update(range(first + 1, last + 1))
    return cuts


def _split(
    statements: Sequence[Assignment | Loop | If], cuts: AbstractSet[int]
) -> list[tuple[int, int]]:
    """The first and last statement of each part, cut at ``cuts``."""
    starts = [0, *sorted(cuts)]
    return [
        (start, end - 1)
        for start, end in zip(
            starts, [*starts[1:], len(statements)], strict=True
        )
    ]


def _scalar_parts(
    statements: Sequence[Assignment | Loop | If],
    cuts: set[int],
    outside: AbstractSet[Symbol],
) -> set[int]:
    """The cuts that leave every scalar's values in the part that gives them.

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
                for symbol in effects.upward_reads(block)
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
        cuts = cuts & _cuts(len(statements), joined)


def distribution(
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    later: Block,
    *,
    injective: AbstractSet[str] = frozenset(),
) -> tuple[Loop, ...] | None:
    """Loops that do in order what the loop does, each the loop with a part of its body; None where there are none.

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
    """
    models: dict[int, _Places | None] = {}

    def model_of(nest: Loop) -> _Places | None:
        """The model of the nest and the places of its statements, worked out once for each nest."""
        if id(nest) not in models:
            models[id(nest)] = _model_and_places(
                nest, environment, defined, injective
            )
        return models[id(nest)]

    body = _distributed_inner(loop, later, model_of)
    parts = _parts(
        replace(loop, body=body) if body is not None else loop, later, model_of
    )
    if parts is not None:
        return tuple(replace(loop, body=part) for part in parts)
    return (replace(loop, body=body),) if body is not None else None


class _Places(NamedTuple):
    """The model of a loop that runs its iterations in parallel, without what follows it, and per statement in
    its body the index of the statement of the body it stands in and, inside a loop of the body, of the statement
    of that loop's body."""

    model: _AffineRegionModel
    places: dict[int, tuple[int, int | None]]


def _model_and_places(
    loop: Loop,
    environment: Mapping[Symbol, Affine],
    defined: AbstractSet[Symbol],
    injective: AbstractSet[str],
) -> _Places | None:
    """The model of the loop and the places of the statements of its body; None where there is no model."""
    if not loop.body.statements or block_writes(
        loop.body
    ) & effects.header_values(loop):
        return None
    try:
        model = _region_model(
            -1,
            loop,
            environment,
            defined,
            frozenset(),
            injective=injective,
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


def _conflicting(
    model: _AffineRegionModel,
) -> Iterator[tuple[_Event, _Event, bool]]:
    """Each pair of statements of the model with an instance that conflicts with a later instance of the other:
    the earlier and the later, and whether two such instances are in one iteration of the loop."""
    for _kind, relation in model.conflicts:
        for piece in _pieces(relation):
            source = model.events[_event_index(piece, isl.dim_type.in_)]
            sink = model.events[_event_index(piece, isl.dim_type.out)]
            together = isl.UnionMap.from_map(piece).subtract(
                model.apart(isl.UnionMap.from_map(piece))
            )
            yield source, sink, not together.is_empty()


def _parts(
    loop: Loop, later: Block, model_of: Callable[[Loop], _Places | None]
) -> list[Block] | None:
    """The parts of the loop's body, where there are two or more."""
    statements = loop.body.statements
    if len(statements) < 2:
        return None
    found = model_of(loop)
    if found is None:
        return None
    model, places = found
    joined = [
        (places[id(sink.origin)][0], places[id(source.origin)][0])
        for source, sink, _together in _conflicting(model)
        if places[id(source.origin)][0] > places[id(sink.origin)][0]
    ]
    cuts = _scalar_parts(
        statements, _cuts(len(statements), joined), effects.upward_reads(later)
    )
    if not cuts:
        return None
    return [
        Block(tuple(statements[first : last + 1]))
        for first, last in _split(statements, cuts)
    ]


def _distributed_inner(
    loop: Loop, later: Block, model_of: Callable[[Loop], _Places | None]
) -> Block | None:
    """The loop's body with each loop of it split in one iteration of the loop; None where none is."""
    statements = loop.body.statements
    splittable = [
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, Loop)
        and len(statement.body.statements) > 1
        and not block_writes(statement.body) & effects.header_values(statement)
    ]
    if not splittable:
        return None
    found = model_of(loop)
    if found is None:
        return None
    model, places = found
    joined: dict[int, list[tuple[int, int]]] = {
        index: [] for index in splittable
    }
    for source, sink, together in _conflicting(model):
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
        # What reads a scalar of this loop after it: the other statements of the body, its next iteration among
        # them, the header, and what follows the loop.
        others = Block(
            tuple(
                item
                for position, item in enumerate(statements)
                if position != index
            )
        )
        outside = (
            block_reads(others)
            | effects.header_reads(loop)
            | effects.upward_reads(later)
        )
        cuts = _scalar_parts(inner, _cuts(len(inner), joined[index]), outside)
        if not cuts:
            rewritten.append(statement)
            continue
        changed = True
        rewritten.extend(
            replace(statement, body=Block(tuple(inner[first : last + 1])))
            for first, last in _split(inner, cuts)
        )
    return Block(tuple(rewritten)) if changed else None
