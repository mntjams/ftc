"""One inference of the type, kind and rank of values."""

from textwrap import dedent
from typing import NamedTuple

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
    IntrinsicType,
    ValueType,
    match_arguments_by_type,
)

UNKNOWN = ValueType()


class Row(NamedTuple):
    """An expression, its type and kind as ``real 8``, and its rank."""

    text: str
    type_and_kind: str | None
    rank: int | None


ROWS = [
    Row("i", "integer 4", 0),
    Row("idx", "integer 4", 1),
    Row("x", "real 8", 0),
    # Kinds have values, however they are written.
    Row("single", "real 4", 0),
    Row("double", "real 8", 0),
    Row("starred", "real 8", 0),
    Row("a(:, 1)", "real 8", 1),
    Row("a(idx, 1)", "real 8", 1),
    Row("a(i, i)", "real 8", 0),
    Row("p", "type(point)", 0),
    Row("points", "type(point)", 1),
    Row("points(i)%at", "real 8", 0),
    Row("points%at", "real 8", 1),
    Row("1.0_rp", "real 8", 0),
    Row("1.0", "real 4", 0),
    Row("2 * x", "real 8", 0),
    Row("i * 0.5", "real 4", 0),
    Row("-a", "real 8", 2),
    Row("x > 0", "logical 4", 0),
    # The standard leaves this to GNU Fortran, which takes the larger kind.
    Row("x > 0 .and. .true._8", "logical 8", 0),
    Row("[1, 2]", "integer 4", 1),
    Row("[real(rp) :: 1, 2]", "real 8", 1),
    Row("[p, p]", "type(point)", 1),
    Row("real(i, rp)", "real 8", 0),
    # A constant of an intrinsic module, and a value of unknown type.
    Row("real(x, real32)", "real 4", 0),
    Row("real(secret, kind=real64)", "real 8", None),
    Row("nint(x, int64)", "integer 8", 0),
    Row("max(i, 1)", "integer 4", 0),
    Row("abs(a)", "real 8", 2),
    Row("sqrt(x)", "real 8", 0),
    Row("nint(a(:, 1))", "integer 4", 1),
    Row("sum(a)", "real 8", 0),
    Row("sum(a, 1)", "real 8", 1),
    Row("size(a)", "integer 4", 0),
    Row("size(a, kind=8)", "integer 8", 0),
    Row("bit_size(1_8)", "integer 8", 0),
    Row("digits(1_8)", "integer 4", 0),
    Row("maxval(idx) + 1", "integer 4", 0),
    # The sources show these results too.
    Row("half(x)", "real 8", 0),
    Row("half(a)", "real 8", 2),
    Row("point(1d0)", "type(point)", 0),
    # Two kinds together, or a kind that only the processor knows.
    Row("x * 1.0", "real 8", 0),
    Row("odd", "real None", 0),
    Row("odd * x", "real None", 0),
    # A name of a module that no source holds.
    Row("secret", None, None),
    Row("secret + 1", None, None),
    Row("a(:, secret)", "real 8", None),
    Row("hidden(x)", None, None),
]

DECLARATIONS = dedent("""\
    module shapes
      use, intrinsic :: iso_fortran_env, only: int64, real32, real64
      implicit none
      integer, parameter :: rp = kind(1.0d0)
      type :: point
        real(rp) :: at
      end type
      type, extends(point) :: corner
        integer :: side
      end type
      interface take
        module procedure take_reals, take_integers, take_vector, take_points
        module procedure take_any
      end interface
    contains
      elemental function half(v) result(h)
        real(rp), intent(in) :: v
        real(rp) :: h
        h = v / 2
      end function
      subroutine take_reals(v)
        real(real64), intent(in) :: v
      end subroutine
      subroutine take_integers(v)
        integer, intent(in) :: v
      end subroutine
      subroutine take_vector(v)
        double precision, intent(in) :: v(:)
      end subroutine
      subroutine take_points(v)
        class(point), intent(in) :: v
      end subroutine
      subroutine take_any(v, n)
        class(*), intent(in) :: v
        integer, intent(in) :: n
      end subroutine
      elemental subroutine take_each(v)
        real(rp), intent(inout) :: v
        v = 0
      end subroutine
      subroutine take_exactly(v)
        type(point), intent(in) :: v
      end subroutine
      subroutine take_allocated(v)
        real(rp), allocatable, intent(in) :: v(:)
      end subroutine
      subroutine step()
        use outside, only: secret, hidden
        real(selected_real_kind(rp + 0 * max(1, 2))) :: odd
        real(real32) :: single
        double precision :: double
        real*8 :: starred
        real(rp) :: x, a(4, 4)
        real(rp), pointer :: view(:)
        real(rp), allocatable :: kept(:)
        integer :: i, idx(2)
        type(point) :: p, points(3)
        class(point), allocatable :: some
        type(corner) :: c
        {statement}
      end subroutine
    end module
    """)


def read_call(statement: str):
    """Read the call model of a routine with one statement, and its call."""
    source = DECLARATIONS.format(statement=statement)
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    (call,) = walk_nodes(tree, Call_Stmt)
    return model, model.scopes["shapes::step"], call


def takes_value(model, routine: str, call) -> bool | None:
    """Tell whether a routine takes the one argument of a call in `step`."""
    (value,) = list_actual_arguments(call)
    return match_arguments_by_type(
        {"v": value},
        call,
        model.routines.signatures[f"shapes::{routine}"],
        make_value_types(model.scopes["shapes::step"], model.routines),
        model.routines.types,
    )


def write_type(found: ValueType) -> str | None:
    if found.intrinsic is not None:
        return f"{found.intrinsic.base} {found.intrinsic.kind}"
    if found.derived is not None:
        assert found.derived.definition is not None
        return f"type({found.derived.name})"
    return None


@pytest.mark.parametrize("row", ROWS, ids=[row.text for row in ROWS])
def test_type_kind_and_rank_of_value(row: Row) -> None:
    model, scopes, call = read_call(f"call consume({row.text})")
    (value,) = list_actual_arguments(call)
    found = make_value_types(scopes, model.routines).read_type(value)
    assert (write_type(found), found.rank) == (row.type_and_kind, row.rank)


class Match(NamedTuple):
    """A routine, an Actual argument, and whether the one takes the other."""

    routine: str
    actual: str
    takes: bool | None


MATCHES = [
    # Each of these is a REAL of kind 8.
    *(
        Match("take_reals", actual, True)
        for actual in ("x", "double", "starred", "1d0", "a(1, 1)", "half(x)")
    ),
    Match("take_reals", "single", False),
    Match("take_reals", "i", False),
    Match("take_reals", "a(:, 1)", False),
    Match("take_reals", "p", False),
    Match("take_reals", "odd", None),
    Match("take_reals", "secret", None),
    # The rank rules it out, whatever the type.
    Match("take_reals", "[secret, secret]", False),
    Match("take_vector", "a(:, 1)", True),
    Match("take_vector", "x", False),
    # CLASS also takes the types that extend its own.
    Match("take_points", "p", True),
    Match("take_points", "some", True),
    Match("take_points", "c", True),
    Match("take_points", "points", False),
    Match("take_exactly", "some", True),
    Match("take_exactly", "c", False),
    # A required argument is missing.
    Match("take_any", "x", False),
    # The non-elemental routine of a generic interface comes first.
    Match("take_each", "x", True),
    Match("take_each", "a", None),
    # Another specific routine may differ by ALLOCATABLE alone.
    Match("take_allocated", "kept", None),
    Match("take_allocated", "view", False),
]


@pytest.mark.parametrize(
    "match", MATCHES, ids=[f"{m.routine}({m.actual})" for m in MATCHES]
)
def test_unknown_stays_apart_from_mismatch(match: Match) -> None:
    model, _, call = read_call(f"call {match.routine}({match.actual})")
    assert takes_value(model, match.routine, call) is match.takes


def test_sequence_types_of_two_scopes_may_be_one() -> None:
    source = dedent("""\
        module shapes
          type :: pair
            sequence
            integer :: a, b
          end type
        contains
          subroutine take(v)
            type(pair), intent(in) :: v
          end subroutine
          subroutine step()
            type :: pair
              sequence
              integer :: a, b
            end type
            type(pair) :: p
            call take(p)
          end subroutine
        end module
        """)
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    (call,) = walk_nodes(tree, Call_Stmt)
    assert takes_value(model, "take", call) is None


def test_kind_that_only_constant_names_is_one_kind() -> None:
    odd = "real(odd_kind)"
    source = dedent(f"""\
        module shapes
          integer, parameter :: odd_kind = max(4, 8)
        contains
          subroutine take(v)
            {odd}, intent(in) :: v
          end subroutine
          subroutine step()
            {odd} :: x
            call take(x)
          end subroutine
        end module
        """)
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    (call,) = walk_nodes(tree, Call_Stmt)
    (value,) = list_actual_arguments(call)
    scopes = model.scopes["shapes::step"]
    found = make_value_types(scopes, model.routines).read_type(value)
    assert isinstance(found.intrinsic, IntrinsicType)
    assert not isinstance(found.intrinsic.kind, int)
    assert takes_value(model, "take", call)


@pytest.mark.parametrize(
    ("header", "declaration"),
    [
        ("real(rp) function total()", ""),
        ("function total()", "real(rp) :: total"),
        ("real(rp) function measure() result(total)", ""),
    ],
)
def test_result_has_type_of_header(header: str, declaration: str) -> None:
    source = dedent(f"""\
        module shapes
          integer, parameter :: rp = kind(1d0)
        contains
          {header}
            {declaration}
            total = 1
            call consume(total)
          end function
        end module
        """)
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    (call,) = walk_nodes(tree, Call_Stmt)
    (value,) = list_actual_arguments(call)
    (scopes,) = model.scopes.values()
    found = make_value_types(scopes, model.routines).read_type(value)
    assert (write_type(found), found.rank) == ("real 8", 0)
