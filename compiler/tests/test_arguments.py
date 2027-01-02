"""Actual arguments in written order, including those with no known dummy."""

from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Call_Stmt, Expr
from fparser.two.utils import walk

from compiler.frontend.arguments import (
    Misplaced,
    MisplacedArgument,
    pair_arguments,
)
from compiler.frontend.syntax import list_actual_arguments, parse_alone
from compiler.ir import CompilationError
from compiler.scopes.helper_closure import resolve_helper_actuals
from compiler.scopes.resident_calls import list_call_sites
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.change_summaries import summarize_changes
from compiler.source_analysis.source_effects import SourceEffects


class Pair(NamedTuple):
    value: str
    dummy: str | None


class Call(NamedTuple):
    source: str
    pairs: list[Pair]
    error: Misplaced | None = None
    dummies: tuple[str, ...] = ("a", "b", "c")
    missing: tuple[str, ...] = ()


@pytest.mark.parametrize(
    "call",
    [
        Call(
            "call s(x, c=z)", [Pair("x", "a"), Pair("z", "c")], missing=("b",)
        ),
        # fparser reads this reference with Component_Spec arguments.
        Call("s(C=z, a=x)", [Pair("z", "c"), Pair("x", "a")], missing=("b",)),
        Call(
            "call s(x, a=y)",
            [Pair("x", "a"), Pair("y", None)],
            Misplaced.DUPLICATE,
            missing=("b", "c"),
        ),
        Call(
            "call s(x, d=z)",
            [Pair("x", "a"), Pair("z", None)],
            Misplaced.UNKNOWN_KEYWORD,
            missing=("b", "c"),
        ),
        Call(
            "call s(d=x, b=y)",
            [Pair("x", None), Pair("y", "b")],
            Misplaced.UNKNOWN_KEYWORD,
            missing=("a", "c"),
        ),
        Call(
            "call s(a=x, y)",
            [Pair("x", "a"), Pair("y", None)],
            Misplaced.POSITIONAL_AFTER_KEYWORD,
            missing=("b", "c"),
        ),
        Call(
            "sum(array=a, b)",
            [Pair("a", "array"), Pair("b", None)],
            Misplaced.POSITIONAL_AFTER_KEYWORD,
            ("array", "dim", "mask"),
            ("dim", "mask"),
        ),
        Call(
            "call s(x,y,z,w)",
            [Pair("x", "a"), Pair("y", "b"), Pair("z", "c"), Pair("w", None)],
            Misplaced.TOO_MANY,
        ),
    ],
)
def test_match_actual_arguments(call: Call):
    syntax = Call_Stmt if call.source.startswith("call ") else Expr
    actuals = list_actual_arguments(parse_alone(syntax, call.source))
    pairing = pair_arguments(call.dummies, actuals)
    pairs = [Pair(str(value), dummy) for value, dummy in pairing.actuals]
    assert pairs == call.pairs
    assert pairing.missing == call.missing

    matched = pairing.find_matched()
    if call.error is None:
        assert matched is not None
        assert [
            Pair(str(value), dummy) for dummy, value in matched.items()
        ] == call.pairs
        assert pairing.require_matched() == matched
    else:
        assert matched is None
        with pytest.raises(MisplacedArgument) as failure:
            pairing.require_matched()
        assert failure.value.reason is call.error


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ("x, c=z", None),
        ("x, a=z", "association is ambiguous"),
        ("x, d=z", "association is ambiguous"),
        ("a=x, z", "association is unsupported"),
        ("x, x, z, z", "association is unsupported"),
        ("x", "requires all original arguments"),
    ],
)
def test_helper_allows_omitted_optional_argument(tmp_path, arguments, error):
    path = tmp_path / "source.f90"
    path.write_text(
        dedent(f"""\
        module m
        contains
        subroutine caller(x, z)
          integer :: x, z
          call s({arguments})
        end subroutine
        pure subroutine s(a, b, c)
          integer, intent(in) :: a, c
          integer, intent(in), optional :: b
        end subroutine
        end module
        """)
    )
    analysis = SourceEffects([path])
    caller = analysis.routines["m::caller"]
    (call,) = walk(caller.execution, Call_Stmt)
    if error is not None:
        with pytest.raises(CompilationError, match=error):
            resolve_helper_actuals(
                analysis, caller, call, allow_omitted_optional=True
            )
        return

    _, actuals = resolve_helper_actuals(
        analysis, caller, call, allow_omitted_optional=True
    )
    assert [str(value) if value is not None else None for value in actuals] == [
        "x",
        None,
        "z",
    ]


class Targets(NamedTuple):
    """The routines that a call may run, and why it may run another."""

    call: str
    routines: tuple[str, ...]
    reason: str | None = None


SHAPES = dedent("""\
    module shapes
      implicit none
      interface fill
        module procedure fill_one, fill_two
      end interface
      type :: shape
      contains
        procedure :: grow
        procedure, pass(self) :: move
      end type
      real(8), allocatable :: u(:)
      type(shape) :: s
    contains
      subroutine fill_one(a)
        real(8), intent(inout) :: a(:)
        a = 1
      end subroutine
      subroutine fill_two(a, n, by)
        real(8), intent(inout) :: a(:)
        integer, intent(in) :: n
        real(8), optional, intent(in) :: by
        a(n) = 2
      end subroutine
      subroutine grow(self, a)
        class(shape), intent(in) :: self
        real(8), intent(inout) :: a(:)
        a = 3
      end subroutine
      subroutine move(a, self)
        real(8), intent(inout) :: a(:)
        class(shape), intent(in) :: self
        a = 4
      end subroutine
      subroutine step()
        {call}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "expected",
    [
        Targets("call fill_one(u)", ("fill_one",)),
        Targets("call fill_two(u, 1)", ("fill_two",)),
        Targets("call s%grow(u)", ("grow",)),
        Targets("call s%move(a=u)", ("move",)),
        # The arguments decide which specific routine a generic name means.
        Targets("call fill(u)", ("fill_one",)),
        Targets("call fill(u, n=1)", ("fill_two",)),
        # Where they fit none, the call may run what the sources do not show.
        Targets(
            "call fill_one(u, 1)",
            ("fill_one",),
            "too many arguments in call to shapes::fill_one",
        ),
        Targets(
            "call fill_two(u)",
            ("fill_two",),
            "missing argument n in call to shapes::fill_two",
        ),
        Targets(
            "call s%grow(b=u)",
            ("grow",),
            "unknown keyword b in call to shapes::grow",
        ),
        Targets(
            "call s%move(u, u)",
            ("move",),
            "too many arguments in call to shapes::move",
        ),
        Targets(
            "call fill(u, 1, by=2d0, to=3)",
            ("fill_one", "fill_two"),
            "too many arguments in call to shapes::fill_one",
        ),
    ],
    ids=lambda expected: expected.call,
)
def test_mismatched_call_gives_reason_and_keeps_its_targets(tmp_path, expected):
    path = tmp_path / "shapes.f90"
    path.write_text(SHAPES.format(call=expected.call))
    facts = ExportFacts(SourceEffects([path]))
    step = facts.analysis.routines["shapes::step"]
    (site,) = list_call_sites(facts, step)
    callees = site.call.callees
    assert callees.reason == expected.reason
    assert {target.routine for target in callees.routines} == {
        f"shapes::{name}" for name in expected.routines
    }

    # The change summaries follow the same calls.
    summaries = summarize_changes([path.read_text()])
    assert summaries["shapes::step"].is_known() == (expected.reason is None)
