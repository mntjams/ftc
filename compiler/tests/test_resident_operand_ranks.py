"""Ranks of assignment operands before any Host access is generated."""

from textwrap import dedent, indent

import pytest
from fparser.two.Fortran2003 import Call_Stmt

from compiler.frontend.syntax import (
    list_actual_arguments,
    parse_fortran,
    walk_nodes,
)
from compiler.source_analysis.callees import make_value_types
from compiler.source_analysis.change_summaries import read_call_model
from compiler.source_analysis.value_types import (
    OperandRank,
    ValueType,
    ValueTypes,
)


def infer_rank(
    expression, *, imports="", declarations="", functions="", result_type=None
) -> OperandRank:
    """Infer rank with an optional resolved type for the whole expression."""
    source = dedent(f"""\
        subroutine step()
          {imports}
          implicit none
          integer :: i, v(2), a(2, 2), cube(2, 2, 2)
          {indent(declarations, " " * 10).lstrip()}
          call consume({expression})
          {functions and "contains"}
          {indent(functions, " " * 10).lstrip()}
        end subroutine
        """)
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    (call,) = walk_nodes(tree, Call_Stmt)
    (value,) = list_actual_arguments(call)

    scopes = model.scopes["$external::step"]
    values = make_value_types(scopes, model.routines)
    if result_type is not None:
        values = ValueTypes(
            scopes, lambda operand: result_type if operand is value else None
        )
    return values.infer_rank(value)


@pytest.mark.parametrize(
    ("argument", "keyword", "expected"),
    [
        ("1", "dim", 1),
        ("exponent(1.0)", "dim", 1),
        ("ubound(v, 1) - 1", "dim", 1),
        ("merge(1, 2, i > 0)", "dim", 1),
        (".true.", "mask", 0),
        ("parity(v > 0)", "mask", 0),
        ("merge(.true., .false., i > 0)", "mask", 0),
        ("a > 0", "mask", 0),
    ],
)
def test_sum_distinguishes_dimension_from_mask(argument, keyword, expected):
    for actual in (argument, f"{keyword}={argument}"):
        assert infer_rank(f"sum(a, {actual})") == OperandRank(expected)


@pytest.mark.parametrize(
    ("positional", "keyword", "expected"),
    [
        ("count(a > 0, 1)", "count(mask=a > 0, dim=1)", 1),
        ("findloc(v, 1, 1)", "findloc(v, 1, dim=1)", 0),
        ("findloc(v, 1, v > 0)", "findloc(v, 1, mask=v > 0)", 1),
        ("maxloc(cube, 1)", "maxloc(cube, dim=1)", 2),
        ("maxloc(cube, .true.)", "maxloc(cube, mask=.true.)", 1),
        ("ubound(a, 2)", "ubound(a, dim=2)", 0),
        ("transfer(v, i)", "transfer(mold=i, source=v)", 0),
        ("transfer(v, a)", "transfer(mold=a, source=v)", 1),
        ("transfer(v, i, 2)", "transfer(v, i, size=2)", 1),
        ("reshape(v, [1, 2])", "reshape(shape=[1, 2], source=v)", 2),
        ("reshape(a, shape(a))", "reshape(a, shape=shape(source=a))", 2),
        ("spread(a, 1, 2)", "spread(dim=1, ncopies=2, source=a)", 3),
        ("matmul(a, v)", "matmul(matrix_b=v, matrix_a=a)", 1),
        ("matmul(a, a)", "matmul(matrix_b=a, matrix_a=a)", 2),
    ],
)
def test_positional_and_keyword_calls_have_same_rank(
    positional, keyword, expected
):
    assert infer_rank(positional) == OperandRank(expected)
    assert infer_rank(keyword) == OperandRank(expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("a(i, i)", 0),
        ("a(:, i)", 1),
        ("a(i, v)", 1),
        ("a(v, :)", 2),
        ("a(:, pack(v, v > 0))", 2),
        ("abs(i)", 0),
        ("abs(v)", 1),
        ("i + v", 1),
        ("v + i", 1),
        ("max(i, pack(v, v > 0))", 1),
        ("max(pack(v, v > 0), i)", 1),
        ("ubound(a)", 1),
        ("sum(a)", 0),
    ],
)
def test_known_operand_rank(expression, expected):
    assert infer_rank(expression) == OperandRank(expected)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("x", OperandRank(0, exact=False)),
        ("a(:, x)", OperandRank(1, exact=False)),
        ("sum(a, x)", OperandRank(0, exact=False)),
        ("sum(a, dim=x)", OperandRank(1)),
        ("sum(a, mask=x)", OperandRank(0)),
        ("sum(v, x)", OperandRank(0)),
        ("maxloc(cube, x)", OperandRank(1, exact=False)),
        ("maxloc(a, x)", OperandRank(1)),
        ("spread(x, 1, 2)", OperandRank(1, exact=False)),
        ("transfer(v, x)", OperandRank(0, exact=False)),
        ("transfer(v, x, size=1)", OperandRank(1)),
        ("reshape(a, [1, 1, x])", OperandRank(2, exact=False)),
    ],
)
def test_unknown_import_preserves_proven_axes(expression, expected):
    assert infer_rank(expression, imports="use data, only: x") == expected


def test_defined_addition_can_return_scalar_for_vector_operand():
    declarations = dedent("""\
        type box
          integer :: value
        end type
        type(box) :: b
        interface operator(+)
          function add(left, right) result(total)
            import :: box
            type(box), intent(in) :: left
            integer, intent(in) :: right(:)
            type(box) :: total
          end function
        end interface""")

    # Without a resolved result type the vector alone cannot prove rank one.
    assert infer_rank("b + v", declarations=declarations) == OperandRank(
        0, exact=False
    )
    scalar = ValueType(rank=0)
    assert infer_rank(
        "b + v", declarations=declarations, result_type=scalar
    ) == OperandRank(0)
    assert infer_rank("i + v", declarations=declarations) == OperandRank(1)


OBJECTS = dedent("""\
    type holder
      real :: c(1)
    end type
    type group
      type(holder) :: values(2)
    end type
    type(group) :: s
    type(holder) :: values(2), other
    integer :: idx(2), matrix(2, 1), n""")

FUNCTIONS_OF_OBJECTS = dedent("""\
    elemental function combine(x, y) result(res)
      integer, intent(in) :: x, y
      type(holder) :: res
    end function
    function indices() result(res)
      integer :: res(2)
    end function""")


@pytest.mark.parametrize(
    "expression",
    [
        "values(:)",
        "values(idx)",
        "values([1, 2])",
        "values(3 - idx)",
        "values(abs(idx))",
        "values(pack(idx, idx > 0))",
        "s%values(pack(idx, idx > 0))",
        "values(shape(idx))",
        "values(pack(idx, idx > 0) + 0)",
        "values([integer :: 1, 2])",
        "values(maxloc(idx))",
        "values(maxloc(reshape(idx, [2, 1]), dim=1))",
        "values(maxloc(reshape(idx, [2, 1]), 1))",
        "values(minloc(array=matrix, dim=1))",
        "values(findloc(matrix, 1, 1))",
        "values(sum(reshape(idx, [1, 2]), dim=1))",
        "values(sum(reshape(idx, [1, size(idx)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1])]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], mask=.true.)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], dim=1)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], 1)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], .true.)]), dim=1))",
        "values(sum(reshape(idx, [1, maxval([2])]), dim=1))",
        "values(sum(reshape(idx, [1 + 0, n]), dim=1))",
        "values(sum(reshape(idx, ([1, 2])), dim=1))",
        "values(sum(reshape(idx, [(1), 2]), dim=1))",
        "values(sum(reshape(idx, [integer :: 1, 2]), dim=1))",
        "values(sum(matrix, 1))",
        "values(count(matrix > 0, int(1)))",
        "values(count(matrix > 0, dim=int(1)))",
        "values(sum(matrix, int(1)))",
        "values(sum(matrix, +int(1)))",
        "values(sum(matrix, dim=+int(1)))",
        "values(sum(matrix, sum([1])))",
        "values(sum(matrix, dim=sum([1])))",
        "values(sum(matrix, abs(1)))",
        "values(sum(matrix, popcnt(1)))",
        "values(sum(matrix, exponent(1.0)))",
        "values(sum(matrix, dim=exponent(1.0)))",
        "values(sum(matrix, ubound(idx, 1) - 1))",
        "values(sum(matrix, ubound(matrix, 2)))",
        "values(sum(matrix, dim=ubound(matrix, 2)))",
        "values(sum(matrix, dim=popcnt(1)))",
        "values(sum(matrix, trailz(2)))",
        "values(sum(matrix, dim=trailz(2)))",
        "values(maxloc(idx, btest(1, 0)))",
        "values(maxloc(idx, mask=btest(1, 0)))",
        "values(sum(matrix, len_trim('x')))",
        "values(sum(matrix, dim=len_trim('x')))",
        "values(sum(matrix, merge(1, 1, n > 0)))",
        "values(sum(matrix, dim=merge(1, 1, n > 0)))",
        "values(sum(matrix, merge(mask=n > 0, fsource=1, tsource=1)))",
        "values(sum(matrix, transfer(1, 1)))",
        "values(maxloc(idx, merge(.true., .false., n > 0)))",
        "values(maxloc(idx, mask=merge(.true., .false., n > 0)))",
        "values(maxloc(idx, .not. logical(.false.)))",
        "values(maxloc(idx, all([.true.])))",
        "values(sum(matrix, dim=int(1)))",
        "values(maxloc(idx, logical(.true.)))",
        "values(maxloc(idx, parity(idx > 0)))",
        "values(maxloc(idx, mask=parity(idx > 0)))",
        "values(maxloc(idx, mask=logical(.true.)))",
        "values(minloc(idx))",
        "values(findloc(idx, 1))",
        "values(maxloc(idx, idx > 0))",
        "values(maxloc(idx, mask=idx > 0))",
        "values(minloc(idx, .true.))",
        "values(minloc(idx, mask=.true.))",
        "values(findloc(idx, 1, idx > 0))",
        "values(findloc(idx, 1, mask=idx > 0))",
        "values(len_trim(['a ', 'ab']))",
        "values(lbound(idx))",
        "values(ubound(idx, kind=4))",
        "values(reshape(idx, [2]))",
        "values(cshift(idx, 1))",
        "values(eoshift(idx, 1, 1))",
        "values(eoshift(shift=1, boundary=1, array=idx))",
        "values(sum(transpose(matrix), dim=1))",
        "values(matmul(matrix, [1]))",
        "values(matmul(matrix_b=[1], matrix_a=matrix))",
        "values(matmul([1, 1], matrix))",
        "values(sum(matmul(matrix, transpose(matrix)), dim=1))",
        "values(sum(reshape(idx, shape(matrix)), dim=1))",
        "values(sum(reshape(shape=shape(source=matrix), source=idx), dim=1))",
        "values(sum(transpose(matrix=matrix), dim=1))",
        "values(sum(spread(idx, 1, 1), dim=1))",
        "values(sum(spread(dim=1, source=idx, ncopies=1), dim=1))",
        "values(sum(unpack(idx, matrix > 0, 1), dim=2))",
        "values(sum(unpack(field=1, mask=matrix > 0, vector=idx), dim=2))",
        "values(transfer(idx, idx))",
        "values(transfer(idx, 1, size=2))",
        "merge(other, other, idx == [1, 2])",
        "values(indices())",
        "combine(sum(idx), idx)",
        "combine(idx, sum(idx))",
        "combine(pack(idx, idx > 0), sum(idx))",
        "combine(idx(pack(idx, idx > 0)), sum(idx))",
        "combine(sum(idx), idx(pack(idx, idx > 0)))",
        "combine(matrix(pack(idx, idx > 0), 1), sum(idx))",
        "combine(sum(idx), pack(idx, idx > 0))",
        "merge(other, other, idx > 0)",
        "merge(values, values, n > 1)",
        "merge(mask=n > 1, fsource=values, tsource=values)",
    ],
)
def test_array_expression_of_objects_has_rank_one(expression):
    rank = infer_rank(
        expression, declarations=OBJECTS, functions=FUNCTIONS_OF_OBJECTS
    )
    assert rank.minimum == 1


@pytest.mark.parametrize(
    "subscript",
    [
        "size(idx)",
        "lbound(idx, dim=1)",
        "ubound(idx,1)",
        "sum(pack(idx, idx > 0)) - 1",
        "maxval(eoshift(idx, 1, 1))",
        "maxval(transpose(matrix))",
        "maxval(matmul(matrix, [1]))",
        "idx(maxval(pack(idx, idx > 0)))",
        "sum(reshape(idx, shape(idx)), dim=1) - 1",
        "maxval(spread(idx, 1, 1))",
        "maxval(unpack(idx, matrix > 0, 1))",
        "maxloc(idx, dim=1)",
        "maxloc(idx, 1)",
        "maxloc(idx, int(1))",
        "count(idx > 0, int(1))",
        "sum(matrix, logical(.true.))",
        "sum(matrix, parity(idx > 0))",
        "sum(matrix, merge(.true., .false., n > 0))",
        "maxloc(idx, len_trim('x'))",
        "maxloc(idx, popcnt(1))",
        "maxloc(idx, exponent(1.0))",
        "maxloc(idx, ubound(matrix, 2))",
        "sum(matrix, btest(1, 0))",
        "sum(matrix, .not. logical(.false.))",
        "maxloc(idx, sum([1]))",
        "maxloc(reshape(idx, [2]), dim=1)",
        "sum(reshape(idx, [1,2]), reshape(idx, [1,2]) > 0) - 1",
        "minloc(idx, 1)",
        "findloc(idx, 1, 1)",
    ],
)
def test_element_has_no_rank(subscript):
    element = f"values({subscript})"
    assert infer_rank(element, declarations=OBJECTS).is_scalar()
