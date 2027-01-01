"""INTEGER constant expressions have one value for every pass that asks."""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.utils import walk

from compiler.frontend.lowering import _Lowerer, _parse_file
from compiler.ir import CompilationError, SourceLocation
from compiler.resident.forms import evaluate_step
from compiler.source_analysis.change_summaries import read_call_model
from compiler.source_analysis.named_constants import IntegerConstants
from compiler.source_analysis.routines import Loop
from compiler.source_analysis.source_effects import SourceEffects


class Expression(NamedTuple):
    """An INTEGER constant expression and its value, None where unknown."""

    text: str
    value: int | None


# ``rp``, ``n`` and ``wide`` are constants of a used module.
EXPRESSIONS = [
    Expression("7", 7),
    Expression("n + 1", 7),
    Expression("7 / 2", 3),
    Expression("-(n - 10)", 4),
    Expression("2**3", 8),
    Expression("power", 8),
    Expression("2_8 * n", 12),
    Expression("wide", 5),
    Expression("stated", 9),
    Expression("kind(1.0d0)", 8),
    Expression("rp", 8),
    Expression("kind(1.0_rp)", 8),
    Expression("selected_real_kind(15)", 8),
    Expression("selected_int_kind(9)", 4),
    Expression("chosen", 8),
    Expression("int16", 2),
    Expression("c_int", 4),
    # The evaluator folds no other intrinsic function.
    Expression("max(2, 3)", None),
    Expression("largest", None),
    # Not constants.
    Expression("variable", None),
    Expression("missing", None),
    Expression("several(2)", None),
    # Values that a default INTEGER cannot hold.
    Expression("2147483647 + 1", None),
    Expression("2**31", None),
]


def write_source(expression: str) -> str:
    return dedent(f"""\
        module sizes
          implicit none
          integer, parameter :: rp = kind(1.0d0), n = 2 * 3
          integer, parameter :: power = 2**3, largest = max(2, 3)
          integer, parameter :: chosen = selected_real_kind(15)
          integer(8), parameter :: wide = 5_8
          integer, parameter :: several(2) = [1, 2]
          integer :: stated
          parameter (stated = n + 3)
          integer :: variable = 3
        end module

        module flow
          use, intrinsic :: iso_fortran_env, only: int16
          use, intrinsic :: iso_c_binding
          use sizes
          implicit none
        contains
          subroutine step(a, m)
            integer, intent(in) :: m
            real(8), contiguous, intent(inout) :: a(:)
            real(8) :: w({expression})
            integer :: i
            do i = 1, m, {expression}
              a(i) = i
            end do
          end subroutine
        end module
        """)


class Answers(NamedTuple):
    """The value that each way of asking gives."""

    direct: int | None
    entries: int | None
    bounds: int | None
    loops: int | None


def ask(tmp_path: Path, expression: str) -> Answers:
    path = tmp_path / "flow.f90"
    path.write_text(write_source(expression))

    lowerer = _Lowerer(path)
    lowerer.discover(_parse_file(path))
    analysis = SourceEffects([path], shares_trees=True)
    routine = analysis.routines["flow::step"]
    bound = routine.scope.bindings["w"].shape_nodes[0].items[1]
    try:
        direct = lowerer.module_kinds["flow"].evaluate_constant(
            bound, SourceLocation(lowerer.read_file_line(bound), ())
        )
    except CompilationError:
        direct = None
    try:
        entries = routine.scope.evaluate_constant(bound)
    except CompilationError:
        entries = None

    model = read_call_model(analysis.texts, analysis.trees, [])
    scopes = model.scopes["flow::step"]
    (loop,) = filter(None, map(Loop.match, walk(scopes.routine.node)))
    return Answers(
        direct,
        entries,
        IntegerConstants(model.modules.resolver).evaluate_bound(
            bound, scopes.routine
        ),
        evaluate_step(loop, scopes),
    )


@pytest.mark.parametrize(
    ("text", "value"), EXPRESSIONS, ids=[each.text for each in EXPRESSIONS]
)
def test_passes_agree_on_value(
    tmp_path: Path, text: str, value: int | None
) -> None:
    assert ask(tmp_path, text) == Answers(value, value, value, value)
