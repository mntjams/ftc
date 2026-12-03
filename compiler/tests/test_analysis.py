"""Dependence mathematics and scalar lifetime checks, independent of emission."""

from itertools import product

import islpy as isl
import pytest

from compiler.analysis import build_execution_plan, ordered_conflicts
from compiler.frontend import lower_file
from compiler.ir import (
    ArrayAccess,
    Assignment,
    Binary,
    Block,
    CompilationError,
    FunctionIR,
    Literal,
    Loop,
    Reference,
    ScalarType,
    SourceLocation,
    Symbol,
)

LOCATION = SourceLocation("analysis_fixture.f90", 12)


def integer(value):
    return Literal(str(value), ScalarType.INTEGER)


def function_with_body(body, symbols, parameters):
    return FunctionIR(
        "kernel",
        "kernel_module",
        tuple(parameters),
        tuple(symbols),
        Block(tuple(body)),
        LOCATION.path,
    )


def one_loop(assignments, *, after=(), before=(), upper=None):
    arr = Symbol(0, "arr", ScalarType.REAL, 1, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    i = Symbol(2, "i", ScalarType.INTEGER)
    temp = Symbol(3, "temp", ScalarType.REAL)
    body = assignments(arr, i, temp)
    loop = Loop(
        i, integer(1), upper or Reference(n), Block(tuple(body)), LOCATION
    )
    return function_with_body(
        (*before, loop, *after), (arr, n, i, temp), (arr, n)
    )


@pytest.mark.parametrize(("offset", "kind"), [(-1, "RAW"), (1, "WAR")])
def test_neighbor_recurrences_report_relation_and_witness(offset, kind):
    def body(arr, i, temp):
        return [
            Assignment(
                ArrayAccess(arr, (Reference(i),)),
                ArrayAccess(arr, (Binary("+", Reference(i), integer(offset)),)),
                LOCATION,
            )
        ]

    with pytest.raises(CompilationError, match=kind) as error:
        build_execution_plan(one_loop(body))
    assert "witness" in str(error.value)
    assert "analysis_fixture.f90:12" in str(error.value)
    assert "arr" in str(error.value)


def test_constant_element_writes_are_not_parallel():
    with pytest.raises(CompilationError, match="WAW"):
        build_execution_plan(
            one_loop(
                lambda arr, i, temp: [
                    Assignment(
                        ArrayAccess(arr, (integer(1),)), integer(0), LOCATION
                    )
                ]
            )
        )


def test_same_iteration_order_and_private_temporaries_are_allowed():
    def body(arr, i, temp):
        return [
            Assignment(
                Reference(temp), ArrayAccess(arr, (Reference(i),)), LOCATION
            ),
            Assignment(
                ArrayAccess(arr, (Reference(i),)),
                Binary("*", Reference(temp), integer(2)),
                LOCATION,
            ),
            Assignment(
                ArrayAccess(arr, (Reference(i),)),
                ArrayAccess(arr, (Reference(i),)),
                LOCATION,
            ),
        ]

    region = build_execution_plan(one_loop(body)).regions[0]
    assert [symbol.name for symbol in region.private_symbols] == ["temp"]
    assert "S1" in region.report.raw
    assert "S2" in region.report.raw


def test_scalar_reduction_is_not_privatized():
    def body(arr, i, temp):
        return [
            Assignment(
                Reference(temp),
                Binary("+", Reference(temp), ArrayAccess(arr, (Reference(i),))),
                LOCATION,
            )
        ]

    with pytest.raises(
        CompilationError, match="read before its per-iteration definition"
    ):
        build_execution_plan(one_loop(body))


def test_scalar_liveout_and_final_induction_value_are_rejected():
    for symbol in (
        Symbol(3, "temp", ScalarType.REAL),
        Symbol(2, "i", ScalarType.INTEGER),
    ):
        after = Assignment(
            Reference(Symbol(4, "result", ScalarType.REAL)),
            Reference(symbol),
            LOCATION,
        )
        with pytest.raises(CompilationError, match="live after"):
            build_execution_plan(
                one_loop(
                    lambda arr, i, temp: [
                        Assignment(Reference(temp), integer(2), LOCATION)
                    ],
                    after=(after,),
                )
            )


def test_redefinition_after_region_kills_previous_private_value():
    temp = Symbol(3, "temp", ScalarType.REAL)
    result = Symbol(4, "result", ScalarType.REAL)
    after = (
        Assignment(Reference(temp), integer(3), LOCATION),
        Assignment(Reference(result), Reference(temp), LOCATION),
    )
    plan = build_execution_plan(
        one_loop(
            lambda arr, i, temp: [
                Assignment(Reference(temp), integer(2), LOCATION)
            ],
            after=after,
        )
    )
    assert len(plan.regions) == 1


def test_an_inner_dimension_dependence_runs_its_loop_inside_each_parallel_iteration():
    arr = Symbol(0, "arr", ScalarType.REAL, 2, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    j = Symbol(2, "j", ScalarType.INTEGER)
    i = Symbol(3, "i", ScalarType.INTEGER)

    def plan(read):
        assignment = Assignment(
            ArrayAccess(arr, (Reference(i), Reference(j))),
            ArrayAccess(arr, read),
            LOCATION,
        )
        inner = Loop(
            i, integer(2), Reference(n), Block((assignment,)), LOCATION
        )
        outer = Loop(j, integer(2), Reference(n), Block((inner,)), LOCATION)
        return outer, build_execution_plan(
            function_with_body((outer,), (arr, n, j, i), (arr, n))
        )

    # Each column depends on itself only: the columns are parallel, the loop down a column is not.
    outer, along = plan((Binary("-", Reference(i), integer(1)), Reference(j)))
    (region,) = along.regions
    assert region.loops == (outer,)
    # Each row depends on itself only, column after column: the rows are parallel, with the loop over the
    # columns inside each of them.
    outer, across = plan((Reference(i), Binary("-", Reference(j), integer(1))))
    (region,) = across.regions
    assert [item.iterator for item in region.loops] == [i]
    (inside,) = region.body.statements
    assert isinstance(inside, Loop)
    assert (inside.iterator, inside.body) == (j, outer.body.statements[0].body)
    # An element that depends on the one before in both directions can run in parallel neither way.
    with pytest.raises(CompilationError, match="RAW"):
        plan(
            (
                Binary("-", Reference(i), integer(1)),
                Binary("-", Reference(j), integer(1)),
            )
        )


def test_every_loop_that_carries_nothing_is_parallel_wherever_it_stands_in_the_nest():
    arr = Symbol(0, "arr", ScalarType.REAL, 3, "inout", True)
    flux = Symbol(1, "flux", ScalarType.REAL, 3, "in", True)
    n = Symbol(2, "n", ScalarType.INTEGER, intent="in", parameter=True)
    k, j, i = (
        Symbol(3 + number, name, ScalarType.INTEGER)
        for number, name in enumerate("kji")
    )

    def plan(*neighbour):
        """Each iteration takes a flux from its element and gives it to a neighbour."""
        here = ArrayAccess(arr, (Reference(i), Reference(j), Reference(k)))
        there = ArrayAccess(arr, neighbour)
        moved = ArrayAccess(flux, (Reference(i), Reference(j), Reference(k)))
        body = Block(
            (
                Assignment(here, Binary("-", here, moved), LOCATION),
                Assignment(there, Binary("+", there, moved), LOCATION),
            )
        )
        loops = [Loop(i, integer(1), Reference(n), body, LOCATION)]
        loops.insert(
            0, Loop(j, integer(1), Reference(n), Block((loops[0],)), LOCATION)
        )
        loops.insert(
            0, Loop(k, integer(1), Reference(n), Block((loops[0],)), LOCATION)
        )
        return body, build_execution_plan(
            function_with_body(
                (loops[0],), (arr, flux, n, k, j, i), (arr, flux, n)
            )
        )

    # The neighbour is the next one along the middle loop: only that loop hands anything on. The two around
    # and inside it are parallel, and it runs in each of their iterations.
    body, middle = plan(
        Reference(i), Binary("+", Reference(j), integer(1)), Reference(k)
    )
    (region,) = middle.regions
    assert [item.iterator for item in region.loops] == [k, i]
    (inside,) = region.body.statements
    assert isinstance(inside, Loop)
    assert (inside.iterator, inside.body) == (j, body)
    # Along the first loop: it goes inside, since every other loop is parallel then.
    _, first = plan(
        Reference(i), Reference(j), Binary("+", Reference(k), integer(1))
    )
    (region,) = first.regions
    assert [item.iterator for item in region.loops] == [j, i]
    # Along the first and the last: the middle loop alone could be parallel with the first inside, but the
    # body of the first may do better on its own, so the nest as a whole is refused.
    with pytest.raises(CompilationError, match="WAW|RAW|WAR"):
        plan(
            Binary("+", Reference(i), integer(1)),
            Reference(j),
            Binary("+", Reference(k), integer(1)),
        )


def test_unknown_indirect_write_and_undefined_bound_are_rejected():
    def body(arr, i, temp):
        return [
            Assignment(
                ArrayAccess(arr, (ArrayAccess(arr, (Reference(i),)),)),
                integer(2),
                LOCATION,
            )
        ]

    with pytest.raises(CompilationError, match="subscripts must be INTEGER"):
        build_execution_plan(one_loop(body))
    i = Symbol(2, "i", ScalarType.INTEGER)
    with pytest.raises(CompilationError, match="read before definition"):
        build_execution_plan(
            one_loop(lambda arr, i, temp: [], upper=Reference(i))
        )


def test_affine_host_integer_and_size_bounds():
    arr = Symbol(0, "arr", ScalarType.REAL, 1, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    i = Symbol(2, "i", ScalarType.INTEGER)
    limit = Symbol(3, "limit", ScalarType.INTEGER)
    host = Assignment(
        Reference(limit), Binary("+", Reference(n), integer(1)), LOCATION
    )
    stmt = Assignment(ArrayAccess(arr, (Reference(i),)), integer(1), LOCATION)
    loop = Loop(i, integer(1), Reference(limit), Block((stmt,)), LOCATION)
    report = (
        build_execution_plan(
            function_with_body((host, loop), (arr, n, i, limit), (arr, n))
        )
        .regions[0]
        .report
    )
    assert "p1" in report.domain


# Each specification describes (storage name, subscript offset); None is constant 0.
ACCESS_CASES = [
    ([[("A", 0)]], [[("A", 0)]]),
    ([[("A", -1)]], [[("A", 0)]]),
    ([[("A", 1)]], [[("A", 0)]]),
    ([[]], [[("A", None)]]),
    ([[("B", 1)]], [[("A", 0)]]),
    ([[("A", 0)], [("T", 0)]], [[("T", 0)], [("A", 0)]]),
    ([[], [("A", -1)]], [[("A", 0)], [("B", 0)]]),
]


@pytest.mark.parametrize(("reads_spec", "writes_spec"), ACCESS_CASES)
@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_isl_conflict_relations_match_brute_force(reads_spec, writes_spec, n):
    def memory_accesses(spec):
        clauses = []
        for statement, accesses in enumerate(spec):
            for storage, offset in accesses:
                index = "0" if offset is None else f"i + {offset}"
                clauses.append(
                    f"S{statement}[i] -> {storage}[{index}] : 0 <= i < n"
                )
        return isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, "[n] -> { " + "; ".join(clauses) + " }"
        )

    schedule = isl.UnionMap.read_from_str(
        isl.DEFAULT_CONTEXT,
        "[n] -> { "
        + "; ".join(
            f"S{s}[i] -> T[i,{s}] : 0 <= i < n" for s in range(len(reads_spec))
        )
        + " }",
    )
    actual = ordered_conflicts(
        memory_accesses(reads_spec), memory_accesses(writes_spec), schedule
    )
    instances = [(s, i) for i in range(n) for s in range(len(reads_spec))]

    def accesses(spec, instance):
        s, i = instance
        return {
            (storage, 0 if offset is None else i + offset)
            for storage, offset in spec[s]
        }

    parameter = isl.Set.read_from_str(
        isl.DEFAULT_CONTEXT, f"[n] -> {{ : n = {n} }}"
    )
    for kind, source, sink in (
        ("RAW", writes_spec, reads_spec),
        ("WAR", reads_spec, writes_spec),
        ("WAW", writes_spec, writes_spec),
    ):
        expected_pairs = [
            (a, b)
            for a, b in product(instances, repeat=2)
            if (a[1], a[0]) < (b[1], b[0])
            and accesses(source, a) & accesses(sink, b)
        ]
        expected = isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT,
            "[n] -> { "
            + "; ".join(
                f"S{a[0]}[{a[1]}] -> S{b[0]}[{b[1]}] : n = {n}"
                for a, b in expected_pairs
            )
            + " }",
        )
        assert actual[kind].intersect_params(parameter).is_equal(expected), kind


@pytest.mark.parametrize(
    "bound_source", ["private", "outer_iterator", "inner_iterator"]
)
def test_inner_bounds_cannot_change_even_with_a_prior_host_definition(
    bound_source,
):
    arr = Symbol(0, "arr", ScalarType.REAL, 2, "inout", True)
    i = Symbol(1, "i", ScalarType.INTEGER)
    j = Symbol(2, "j", ScalarType.INTEGER)
    limit = Symbol(3, "limit", ScalarType.INTEGER)
    symbol = {"private": limit, "outer_iterator": j, "inner_iterator": i}[
        bound_source
    ]
    host = Assignment(Reference(symbol), integer(3), LOCATION)
    body = [
        Assignment(
            ArrayAccess(arr, (Reference(i), Reference(j))), integer(1), LOCATION
        )
    ]
    if bound_source == "private":
        body.insert(0, Assignment(Reference(limit), integer(1), LOCATION))
    inner = Loop(i, integer(1), Reference(symbol), Block(tuple(body)), LOCATION)
    outer = Loop(j, integer(1), integer(3), Block((inner,)), LOCATION)
    function = function_with_body((host, outer), (arr, i, j, limit), (arr,))
    if bound_source == "outer_iterator":
        region = build_execution_plan(function).regions[0]
        assert len(region.loops) == 1
        assert region.body.statements == (inner,)
    else:
        with pytest.raises(CompilationError, match="per-iteration definition"):
            build_execution_plan(function)


def test_nonaffine_host_integer_is_a_frozen_invariant_parameter():
    arr = Symbol(0, "arr", ScalarType.REAL, 1, "inout", True)
    n = Symbol(1, "n", ScalarType.INTEGER, intent="in", parameter=True)
    i = Symbol(2, "i", ScalarType.INTEGER)
    limit = Symbol(3, "limit", ScalarType.INTEGER)
    host = Assignment(
        Reference(limit), Binary("/", Reference(n), integer(2)), LOCATION
    )
    stmt = Assignment(ArrayAccess(arr, (Reference(i),)), integer(1), LOCATION)
    loop = Loop(i, integer(1), Reference(limit), Block((stmt,)), LOCATION)
    function = function_with_body((host, loop), (arr, n, i, limit), (arr, n))
    region = build_execution_plan(function).regions[0]
    assert "h0_3" in region.report.domain
    assert limit in region.captured_symbols


def parsed_plan(tmp_path, declarations, body, arguments="a,n"):
    source = tmp_path / "generalized.f90"
    source.write_text(
        "! kernels\nmodule generalized\ninteger,parameter :: knd=kind(1.d0)\ncontains\n! kernel\n"
        f"subroutine entry({arguments})\n{declarations}\n{body}\nend subroutine\nend module\n"
    )
    return build_execution_plan(lower_file(source, "entry"))


@pytest.mark.parametrize("step", [2, -2, 3, -3])
def test_exact_constant_stride_can_remove_neighbor_conflict(tmp_path, step):
    first, last = (1, 9) if step > 0 else (9, 1)
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:)\ninteger,intent(in)::n\ninteger::i",
        f"do i={first},{last},{step}\na(i)=a(i-1)\nenddo",
    )
    assert len(plan.regions) == 1
    assert "mod" in plan.regions[0].report.domain


@pytest.mark.parametrize("step", [2, -2, 3, -3])
def test_real_dependence_follows_signed_stride_order(tmp_path, step):
    first, last = (1, 9) if step > 0 else (9, 1)
    with pytest.raises(CompilationError, match="RAW"):
        parsed_plan(
            tmp_path,
            "real(knd),intent(inout)::a(:)\ninteger,intent(in)::n\ninteger::i",
            f"do i={first},{last},{step}\na(i)=a(i-({step}))\nenddo",
        )


def test_variable_stride_schedule_keeps_both_execution_directions(tmp_path):
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:)\ninteger,intent(in)::n,step\ninteger::i",
        "do i=1,n,step\na(i)=a(i)+1.0_knd\nenddo",
        "a,n,step",
    )
    schedule = plan.regions[0].report.schedule
    assert "q0" in schedule
    assert "-q0" in schedule


def test_carried_sequential_integer_cannot_be_frozen_to_first_iteration(
    tmp_path,
):
    with pytest.raises(CompilationError, match="WAW"):
        parsed_plan(
            tmp_path,
            "real(knd),intent(inout)::a(:)\ninteger,intent(in)::n\ninteger::i,j,t",
            "do i=1,n\nt=i\ndo j=1,2\nt=t+1\na(t)=1.0_knd\nenddo\nenddo",
        )


def test_reused_sequential_iterator_keeps_each_lexical_coordinate(tmp_path):
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:,:)\ninteger,intent(in)::n\ninteger::i,j",
        "do i=1,n\na(i,1)=0.0_knd\ndo j=1,3\na(i,j)=a(i,j)+1.0_knd\nenddo\n"
        "do j=3,1,-1\na(i,j)=a(i,j)+2.0_knd\nenddo\nenddo",
    )
    region = plan.regions[0]
    assert len(region.loops) == 1
    assert "q1" in region.report.writes
    assert "q2" in region.report.writes


def test_zero_trip_sequential_body_does_not_define_a_private_scalar(tmp_path):
    with pytest.raises(CompilationError, match="per-iteration definition"):
        parsed_plan(
            tmp_path,
            "real(knd),intent(inout)::a(:,:)\ninteger,intent(in)::n\ninteger::i,j\nreal(knd)::t",
            "do i=1,n\na(i,1)=0.0_knd\ndo j=2,1\nt=1.0_knd\nenddo\na(i,1)=t\nenddo",
        )


def test_square_certificate_collects_invariant_operand_parameters(tmp_path):
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:)\ninteger,intent(in)::n,shift\ninteger::i,t",
        "do i=1-shift,n-shift\nt=i+shift\na(t*t)=a(t*t)+1.0_knd\nenddo",
        "a,n,shift",
    )
    assert len(plan.regions) == 1
    assert "p2" in plan.regions[0].report.domain


def test_readonly_indirect_gather_can_be_parallel(tmp_path):
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(out)::a(:)\nreal(knd),intent(in)::src(:)\ninteger,intent(in)::indices(:),n\ninteger::i",
        "do i=1,n\na(i)=src(indices(i))\nenddo",
        "a,src,indices,n",
    )
    assert len(plan.regions) == 1


def test_size_bounds_stay_rectangular_when_array_data_is_written(tmp_path):
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:,:)\ninteger,intent(in)::n\ninteger::i,j",
        "do j=1,size(a,2)\ndo i=1,size(a,1)\na(i,j)=1.0_knd\nenddo\nenddo",
    )
    assert len(plan.regions[0].loops) == 2


def test_constant_integer_stride_expression_keeps_exact_congruence(tmp_path):
    plan = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:)\ninteger,intent(in)::n\ninteger::i",
        "do i=1,9,4/2\na(i)=a(i-1)\nenddo",
    )
    assert not plan.regions[0].report.conservative


def test_structured_conflicts_match_bruteforce_lexical_execution(tmp_path):
    region = parsed_plan(
        tmp_path,
        "real(knd),intent(inout)::a(:,:)\ninteger,intent(in)::n\ninteger::i,j",
        "do i=1,3\na(i,1)=a(i,1)+1.0_knd\ndo j=3,1,-1\na(i,j)=a(i,j)+2.0_knd\nenddo\na(i,2)=a(i,1)\nenddo",
    ).regions[0]
    instances = []
    for i in range(1, 4):
        instances.append((f"S0[{i}]", {(i, 1)}, {(i, 1)}))
        instances.extend(
            (f"S1[{i},{j}]", {(i, j)}, {(i, j)}) for j in (3, 2, 1)
        )
        instances.append((f"S2[{i}]", {(i, 1)}, {(i, 2)}))
    for kind, source, sink in (("raw", 2, 1), ("war", 1, 2), ("waw", 2, 2)):
        clauses = [
            f"{earlier[0]} -> {later[0]}"
            for index, earlier in enumerate(instances)
            for later in instances[index + 1 :]
            if earlier[source] & later[sink]
        ]
        expected = isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, "{ " + "; ".join(clauses) + " }"
        )
        actual = isl.UnionMap.read_from_str(
            isl.DEFAULT_CONTEXT, getattr(region.report, kind)
        )
        assert actual.is_equal(expected), kind
