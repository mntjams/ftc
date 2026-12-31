"""Ranks of assignment operands before any Host access is generated."""

from textwrap import dedent, indent

import pytest
from fparser.two.Fortran2003 import Call_Stmt

from compiler.frontend.call_bindings import OriginalActualType
from compiler.frontend.syntax import (
    list_actual_arguments,
    parse_fortran,
    walk_nodes,
)
from compiler.source_analysis.callees import OperandRank, OperandRanks
from compiler.source_analysis.change_summaries import read_call_model


def infer_rank(
    expression, *, imports="", declarations="", result_type=None
) -> OperandRank:
    """Infer rank with an optional resolved type for the whole expression."""
    source = dedent(f"""\
        subroutine step()
          {imports}
          implicit none
          integer :: i, v(2), a(2, 2), cube(2, 2, 2)
          {indent(declarations, " " * 10).lstrip()}
          call consume({expression})
        end subroutine
        """)
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    (call,) = walk_nodes(tree, Call_Stmt)
    (value,) = list_actual_arguments(call)

    def find_source_type(operand):
        return result_type if operand is value else None

    ranks = OperandRanks(model.scopes["$external::step"], find_source_type)
    return ranks.infer_rank(value)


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
    scalar = OriginalActualType("type(box)", kind=None, rank=0)
    assert infer_rank(
        "b + v", declarations=declarations, result_type=scalar
    ) == OperandRank(0)
    assert infer_rank("i + v", declarations=declarations) == OperandRank(1)
