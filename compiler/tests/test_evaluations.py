"""Whether an expression may be evaluated again, by each of four questions."""

from textwrap import dedent, indent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Assignment_Stmt, Call_Stmt
from fparser.two.utils import Base

from compiler.frontend.syntax import (
    get_actual_value,
    get_assignment_target,
    get_assignment_value,
    list_actual_arguments,
    list_children,
    parse_fortran,
    require_part,
    walk_nodes,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.change_summaries import summarize_changes
from compiler.source_analysis.evaluations import (
    Between,
    Evaluation,
    decides_ahead,
)
from compiler.source_analysis.names import Names
from compiler.source_analysis.routines import list_routines

# ``found`` gets the expression asked about, after what runs in between.
MODULE = dedent("""\
    module work
      implicit none
      type box
        integer :: n = 0, m = 0
        integer, allocatable :: v(:)
        integer, pointer :: p(:)
      end type
      integer, parameter :: two = 2
      integer :: width = 4, hits = 0
      integer, allocatable :: list(:)
      integer, target :: shared(9)
      real, target :: reals(9)
    contains
      subroutine step(x, n, m, flag, handed, missing)
        integer, intent(inout) :: x(:), n, m
        logical, intent(in) :: flag
        integer, target, intent(inout) :: handed
        integer, optional, intent(in) :: missing
        integer :: i, j, k, found, fixed(9)
        integer, allocatable :: own(:)
        integer, pointer :: p
        real :: r
        type(box) :: b
    {statements}
      contains
        pure integer function read_k()
          read_k = k
        end function
      end subroutine
      pure integer function double(a)
        integer, intent(in) :: a
        double = 2 * a
      end function
      integer function impure_double(a)
        integer, intent(in) :: a
        impure_double = 2 * a
      end function
      pure integer function read_width()
        read_width = width
      end function
      integer function count_hits(a)
        integer, intent(in) :: a
        hits = hits + 1
        count_hits = a
      end function
      subroutine widen()
        width = width + 1
      end subroutine
      pure subroutine set(a, b)
        integer, intent(inout) :: a
        integer, intent(in) :: b
        a = b
      end subroutine
      subroutine change(a, b)
        integer, intent(inout) :: a
        integer, intent(in) :: b
        a = b
      end subroutine
      subroutine grow(a)
        integer, allocatable, intent(inout) :: a(:)
        a = [a, 1]
      end subroutine
    end module
    """)


class _Asked(NamedTuple):
    evaluation: Evaluation
    between: Between
    routine: Base


def _ask(
    expression, between="continue", *, around=(), follow=True, helpers=False
) -> _Asked:
    """
    Ask about an expression of ``step`` after the statements ``between``.

    With ``around``, it stands in the construct that these two lines make.
    """
    statements = f"found = {expression}"
    if around:
        opening, closing = around
        statements = f"{opening}\n{statements}\n{closing}"
    statements = f"{dedent(between)}\n{statements}"
    text = MODULE.replace("{statements}", indent(statements, " " * 4))
    summaries = summarize_changes([text])
    (routine,) = (
        routine
        for routine in list_routines(parse_fortran(text))
        if routine.qualified == "work::step"
    )
    scopes = Scopes(routine, Names(routine, summaries.modules))
    *nodes, last = list_children(require_part(routine.node, "Execution_Part"))
    (assignment,) = (
        node
        for node in walk_nodes(last, Assignment_Stmt)
        if str(get_assignment_target(node)) == "found"
    )
    return _Asked(
        Evaluation(
            get_assignment_value(assignment),
            scopes,
            summaries if follow else None,
        ),
        Between(
            nodes,
            scopes,
            summaries=summaries if follow and not helpers else None,
            helpers=summaries.routines if helpers else None,
        ),
        routine.node,
    )


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("n + 2 * size(x)", None),
        ("double(n)", None),
        ("read_width()", None),
        ("count_hits(n)", "may call a function: count_hits(n)"),
        ("unseen(n)", "may call a function: unseen(n)"),
    ],
)
def test_effects(expression, reason):
    asked = _ask(expression)
    found = asked.evaluation.find_effect()
    assert (found and str(found)) == reason


def test_function_without_summaries_must_be_declared_pure():
    assert _ask("double(n)", follow=False).evaluation.find_effect() is None
    assert _ask("impure_double(n)", follow=False).evaluation.find_effect()

    # It sees no variable that only this routine can name.
    for between, seen in (
        ("m = 1", False),
        ("k = 1", True),
        ("width = 1", True),
    ):
        asked = _ask("double(n)", between, follow=False)
        assert bool(asked.evaluation.find_change(asked.between)) == seen


@pytest.mark.parametrize(
    ("condition", "decides"),
    [
        ("n > two", True),
        ("flag .and. abs(n) > 1", True),
        # The values of arrays may be on the device.
        ("fixed(1) > 1", False),
        ("size(x) > 1", False),
        ("b%n > 1", False),
        ("n / m > 1", False),
        ("double(n) > 1", False),
        ("j > 1", False),
    ],
)
def test_condition_that_host_asks_ahead(condition, decides):
    asked = _ask(f"merge(1, 0, {condition})", "do j = 1, 3\nend do")
    (mask,) = (
        get_actual_value(item)
        for item in list_actual_arguments(asked.evaluation.expression)[2:]
    )
    scopes = asked.evaluation.scopes
    assert decides_ahead(mask, scopes, asked.between) == decides


@pytest.mark.parametrize(
    "expression",
    [
        "n + 2 * width - two",
        "-n",
        "max(n, width)",
        "fixed(3) + fixed(two)",
        "b%n",
        "size(x) + ubound(fixed, 1)",
        "n / two + n / 3",
        "int(r / 2.0) + int(r / r)",
        "n ** 2",
        "mod(n, 2)",
        "(n + 1)",
        "kind(n)",
        "double(n)",
    ],
)
def test_safe_anywhere(expression):
    asked = _ask(expression)
    assert asked.evaluation.find_failure() is None


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("n / m", "may divide by zero"),
        ("mod(n, m)", "may divide by zero"),
        ("n ** m", "may divide by zero"),
        ("x(n)", "may be no element of its array"),
        ("fixed(x(1))", "may be no element of its array"),
        ("missing", "may not be there"),
        ("p", "may not be there"),
        ("own(1)", "may not be there"),
        ("size(own)", "may not be there"),
        ("b%v(1)", "may not be there"),
        ("maxval(x)", "may not work for other values"),
        ("double(n / m)", "may divide by zero"),
        ("unseen(n)", "may call a function that fails"),
    ],
)
def test_unsafe_elsewhere(expression, reason):
    asked = _ask(expression)
    found = asked.evaluation.find_failure()
    assert found is not None
    assert found.reason == reason


CHANGES = "changes in between"
BY_CALL = "may be changed by a call"
BY_NAME = "may be changed by another name"
SEEN = "calls a function that reads what changes in between"


@pytest.mark.parametrize("follow", [True, False])
@pytest.mark.parametrize(
    ("expression", "between", "reason"),
    [
        ("n", "m = 1", None),
        ("n", "n = 1", CHANGES),
        ("n", "if (flag) n = 1", CHANGES),
        ("i", "do i = 1, 3\nend do", CHANGES),
        ("n", "read (*, *) n", CHANGES),
        ("n", "call change(n, 1)", CHANGES),
        ("two", "call widen()", None),
        # A construct takes the value of its selector once.
        ("n", "associate (q => n)\nq = 1\nend associate", CHANGES),
        ("n", "associate (q => x(n))\nq = 1\nend associate", None),
        # The bounds change only with the storage, which calls that are followed
        # may give anew.
        ("size(x)", "x = 1", None),
        ("size(x)", "x(n) = 1", None),
        ("size(own)", "own = [1, 2]", CHANGES),
        ("size(own)", "deallocate (own)", CHANGES),
        ("size(own)", "call grow(own)", CHANGES),
        ("size(b%v)", "b%n = 1", None),
        ("size(b%v)", "b%v(1) = 1", None),
        ("size(b%v)", "b%v = [1]", CHANGES),
        ("size(b%v)", "b = box()", CHANGES),
        ("x(1)", "x(2) = 1", CHANGES),
        ("b%n", "b%m = 1", None),
        ("b%n", "b = box()", CHANGES),
        # Another name may stand for a variable.
        ("handed", "shared(1) = 1", BY_NAME),
        ("p", "shared(1) = 1", BY_NAME),
        ("handed", "p = 1", BY_NAME),
        ("n", "p = 1", None),
    ],
)
def test_changes(expression, between, reason, follow):
    asked = _ask(expression, between, follow=follow)
    found = asked.evaluation.find_change(asked.between)
    assert (found and found.reason) == reason


@pytest.mark.parametrize(
    ("expression", "between", "followed", "unfollowed"),
    [
        ("width", "call widen()", CHANGES, BY_CALL),
        ("n", "call widen()", None, None),
        ("n", "call change(m, n)", None, CHANGES),
        ("n", "call unseen()", None, None),
        ("n", "call unseen(n)", CHANGES, CHANGES),
        ("width", "call unseen()", BY_CALL, BY_CALL),
        # A routine declared PURE changes only what its INTENT says.
        ("width", "call set(m, n)", None, None),
        ("n", "call set(m, n)", None, None),
        ("m", "call set(b=n, a=m)", CHANGES, CHANGES),
        ("width", "m = double(n)", None, None),
        # An internal function names ``k``.
        ("k", "call widen()", None, BY_CALL),
        ("handed", "call widen()", None, BY_CALL),
    ],
)
def test_changes_by_calls(expression, between, followed, unfollowed):
    for follow, reason in ((True, followed), (False, unfollowed)):
        asked = _ask(expression, between, follow=follow)
        found = asked.evaluation.find_change(asked.between)
        assert (found and found.reason) == reason


def test_helper_changes_only_what_it_is_handed():
    for expression, changed in (("width", False), ("n", True)):
        asked = _ask(
            expression,
            "call change(n, width)",
            helpers=True,
        )
        found = asked.evaluation.find_change(asked.between)
        assert bool(found) == changed


@pytest.mark.parametrize(
    ("expression", "between", "reason"),
    [
        ("double(n)", "m = 1", None),
        ("double(n)", "n = 1", CHANGES),
        ("read_width()", "n = 1", None),
        ("read_width()", "width = 1", SEEN),
        (
            "read_width()",
            "shared(1) = 1",
            "calls a function that may read what changes in between",
        ),
        ("double(n)", "width = 1", None),
        ("read_k()", "n = 1", None),
        ("read_k()", "k = 1", SEEN),
        ("unseen(n)", "continue", "may call a function that reads more"),
    ],
)
def test_changes_that_functions_see(expression, between, reason):
    asked = _ask(expression, between)
    found = asked.evaluation.find_change(asked.between)
    assert (found and found.reason) == reason


ASSOCIATE = ("associate (q => m)", "end associate")
BLOCK = ("block\ninteger :: m", "end block")


@pytest.mark.parametrize(
    ("expression", "around", "other"),
    [
        ("n", ASSOCIATE, False),
        ("q", ASSOCIATE, True),
        ("n", ("associate (n => n)", "end associate"), False),
        ("x(1)", ("associate (x => x(2:))", "end associate"), True),
        ("n", BLOCK, False),
        ("m", BLOCK, True),
        ("m", (), False),
        ("sum([(j, j = 1, n)])", (), False),
    ],
)
def test_meaning_outside_construct(expression, around, other):
    asked = _ask(expression, around=around)
    found = asked.evaluation.find_other_meaning(asked.routine)
    assert bool(found) == other


def test_implied_do_gives_its_index():
    asked = _ask("sum([(x(j), j = 1, j)])")
    scopes, expression = asked.evaluation.scopes, asked.evaluation.expression
    (element, *_) = (
        node for node in walk_nodes(expression) if str(node) == "x(j)"
    )
    assert Evaluation(element, scopes).find_other_meaning(asked.routine)
    *_, bound = (node for node in walk_nodes(expression) if str(node) == "j")
    assert not Evaluation(bound, scopes).find_other_meaning(asked.routine)


@pytest.mark.parametrize(
    ("statements", "changed"),
    [
        # Nothing may change the variable of a loop that runs.
        ("do i = 1, 3\ncall change(i, 1)\nj = i\nend do", False),
        # A BLOCK in the loop has a variable of its own.
        (
            "do i = 1, 3\nblock\ninteger :: i\ncall change(i, 1)\nj = i\n"
            "end block\nend do",
            True,
        ),
    ],
)
def test_loop_around_keeps_its_variable(statements, changed):
    asked = _ask("n", statements, follow=False)
    scopes = asked.evaluation.scopes
    (call,) = walk_nodes(asked.routine, Call_Stmt)
    (reading,) = (
        node
        for node in walk_nodes(asked.routine, Assignment_Stmt)
        if str(node) == "j = i"
    )
    between = Between(call, scopes)
    found = Evaluation(get_assignment_value(reading), scopes).find_change(
        between
    )
    assert bool(found) == changed


@pytest.mark.parametrize(
    ("expression", "around"), [("q", ASSOCIATE), ("m", BLOCK)]
)
def test_construct_in_between_gives_name_anew(expression, around):
    asked = _ask(expression, around=around)
    between = Between([asked.routine], asked.evaluation.scopes)
    found = asked.evaluation.find_change(between)
    assert found is not None
    assert found.reason == "stands for something else in between"
