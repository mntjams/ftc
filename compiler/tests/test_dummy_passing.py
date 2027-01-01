"""Whether a call may read or change an Actual argument, by one table."""

from pathlib import Path
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.frontend.dummies import Passing, read_passing
from compiler.scopes.resident_calls import may_change_actual
from compiler.source_analysis.callees import list_changed_dummies
from compiler.source_analysis.routines import list_interface_bodies
from compiler.source_analysis.source_effects import SourceEffects


class Row(NamedTuple):
    """The declaration of a dummy argument ``x``, and what a call may do."""

    declaration: str
    changes: bool
    reads: bool


ROWS = [
    # A routine may do anything with an argument it says nothing of.
    Row("real :: x", changes=True, reads=True),
    Row("real, intent(in) :: x", changes=False, reads=True),
    Row("real, intent(out) :: x", changes=True, reads=False),
    Row("real, intent(inout) :: x", changes=True, reads=True),
    Row("real, intent(in out) :: x", changes=True, reads=True),
    # A copy.
    Row("real, value :: x", changes=False, reads=True),
    Row("real, value, intent(in) :: x", changes=False, reads=True),
    # INTENT(IN) keeps the pointer itself, not its target.
    Row("real, pointer, intent(in) :: x(:)", changes=True, reads=True),
    Row("real, pointer :: x(:)", changes=True, reads=True),
    Row("real, allocatable, intent(in) :: x(:)", changes=False, reads=True),
    Row("real, target, intent(in) :: x(:)", changes=False, reads=True),
    Row("real, optional, intent(in) :: x", changes=False, reads=True),
    # Attributes in statements of their own.
    Row("real :: x\nintent(in) :: x", changes=False, reads=True),
    Row("real :: x\nintent(in out) :: x", changes=True, reads=True),
    Row("real :: x\nintent(out) :: x", changes=True, reads=False),
    Row("real :: x\nvalue :: x", changes=False, reads=True),
    Row("real, intent(in) :: x(:)\npointer :: x", changes=True, reads=True),
    Row("real, intent(in) :: x(:)\ntarget :: x", changes=False, reads=True),
    # Implicitly typed.
    Row("intent(in) :: x", changes=False, reads=True),
    Row("dimension x(3)", changes=True, reads=True),
]


@pytest.fixture(params=ROWS, ids=[row.declaration for row in ROWS])
def row(request: pytest.FixtureRequest) -> Row:
    return request.param


def write_source(declaration: str) -> str:
    specification = indent(declaration, " " * 14).lstrip()
    return dedent(f"""\
        module calls
          interface
            subroutine seen(x)
              {specification}
            end subroutine
          end interface
          real, pointer :: y(:)
        contains
          subroutine step()
            call take(y)
          end subroutine
          subroutine take(x)
              {specification}
          end subroutine
        end module
        """)


def test_every_reader_of_declaration_gives_one_answer(
    tmp_path: Path, row: Row
) -> None:
    path = tmp_path / "calls.f90"
    path.write_text(write_source(row.declaration))
    analysis = SourceEffects([path])
    module = analysis.modules["calls"].node
    routine = analysis.routines["calls::take"]
    ((body, _),) = list_interface_bodies(module)

    # A routine and an interface body, by their statements.
    for node in (routine.scope.node, body):
        passing = read_passing(node)["x"]
        assert (passing.may_change(), passing.may_read()) == (
            row.changes,
            row.reads,
        )
        assert list_changed_dummies(node) == ({"x"} if row.changes else set())

    # The variables that the export binds.
    # It knows nothing of an implicitly typed scalar.
    dummy = routine.scope.bindings.get("x")
    if dummy is None:
        assert "::" not in row.declaration.replace("intent(in) ::", "")
        assert may_change_actual(dummy)
    else:
        assert dummy.passing == passing
        assert may_change_actual(dummy) == row.changes


def test_unknown_dummy_may_change() -> None:
    assert Passing().may_change()
    assert may_change_actual(None)
