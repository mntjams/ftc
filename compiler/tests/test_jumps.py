"""Through which statements control may leave others, and where it goes."""

from textwrap import dedent

import pytest
from fparser.two.utils import walk

from compiler.frontend.control_flow import (
    UnknownPart,
    list_jumps,
    list_leaving_jumps,
)
from compiler.frontend.syntax import (
    get_source_line,
    kind_of,
    list_children,
    parse_fortran,
    require_part,
)

UNKNOWN = "unknown"


def _parse_statements(statements):
    text = "subroutine work(x, y, k)\n" + dedent(statements)
    (routine,) = list_children(parse_fortran(text + "\nend subroutine\n"))
    return list_children(require_part(routine, "Execution_Part"))


def _describe(jumps):
    """Write jumps as ``EXIT outer: do j = 1, k``, or as unknown."""
    if isinstance(jumps, UnknownPart):
        return UNKNOWN
    return [
        jump.kind.value
        + (
            ""
            if jump.target is None
            else f" {get_source_line(jump.target).strip()}"
        )
        for jump in jumps
    ]


def _find_body(statements):
    """Find what the innermost loop of ``statements`` repeats."""
    *_, loop = (
        node for node in walk(statements) if "_Do_Construct" in kind_of(node)
    )
    return [
        node
        for node in list_children(loop)
        if kind_of(node) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt"}
    ]


@pytest.mark.parametrize(
    ("statements", "leaving"),
    [
        pytest.param("x = y", [], id="assignment"),
        pytest.param("if (k > 2) x = y", [], id="condition"),
        pytest.param("return", ["RETURN"], id="return"),
        pytest.param("if (k > 2) return", ["RETURN"], id="conditional-return"),
        pytest.param("stop k", ["STOP"], id="stop"),
        pytest.param("error stop", ["STOP"], id="error-stop"),
        pytest.param(
            "do j = 1, k\n  if (j > 2) exit\n  if (j > 1) cycle\nend do",
            [],
            id="own-loop",
        ),
        pytest.param(
            "do j = 1, k\n  if (j > 2) return\nend do",
            ["RETURN"],
            id="return-in-loop",
        ),
        pytest.param(
            """\
            blk: block
              integer :: m
              do j = 1, k
                if (j > 2) exit blk
              end do
            end block blk
            """,
            [],
            id="own-block",
        ),
        pytest.param("goto 10\n10 continue", UNKNOWN, id="goto"),
        pytest.param("if (k) 10, 10, 20\n10 x = y\n20 y = x", UNKNOWN, id="if"),
        pytest.param("read (5, *, err=10) x\n10 continue", UNKNOWN, id="err"),
        pytest.param("call step(x, *10)\n10 continue", UNKNOWN, id="alternate"),
        pytest.param("read (5, *, iostat=k) x", [], id="read"),
        pytest.param("critical\nx = y\nend critical", UNKNOWN, id="critical"),
        pytest.param("x = y\n!$omp cancel do", UNKNOWN, id="cancel"),
        pytest.param("x = y\n!$omp barrier\n! cancel", [], id="comments"),
    ],
)
def test_jumps_leave_statements(statements, leaving):
    assert _describe(list_leaving_jumps(_parse_statements(statements))) == (
        leaving
    )


@pytest.mark.parametrize(
    ("statements", "leaving"),
    [
        pytest.param(
            "do j = 1, k\n  if (j > 2) exit\n  cycle\nend do",
            ["EXIT do j = 1, k", "CYCLE do j = 1, k"],
            id="unnamed",
        ),
        pytest.param(
            """\
            outer: do i = 1, k
              do j = 1, k
                if (j > 2) exit outer
                if (j > 1) CYCLE Outer
                exit
              end do
            end do outer
            """,
            [
                "EXIT outer: do i = 1, k",
                "CYCLE outer: do i = 1, k",
                "EXIT do j = 1, k",
            ],
            id="named",
        ),
        pytest.param(
            """\
            do j = 1, k
              select case (j)
              case (1)
                exit
              end select
            end do
            """,
            ["EXIT do j = 1, k"],
            id="past-select",
        ),
        pytest.param(
            """\
            do 10 i = 1, k
            do 10 j = 1, k
              if (j > 2) exit
            10 continue
            """,
            [],
            id="shared-end",
        ),
    ],
)
def test_jumps_leave_body_of_innermost_loop(statements, leaving):
    body = _find_body(_parse_statements(statements))
    assert _describe(list_leaving_jumps(body)) == leaving


def test_unnamed_jump_belongs_to_nearest_loop_that_shares_its_end():
    statements = """\
        do 10 i = 1, k
        do 10 j = 1, k
          if (j > 2) exit
        10 continue
        """
    assert _describe(list_jumps(_parse_statements(statements))) == [
        "EXIT do 10 j = 1, k"
    ]


def test_jumps_that_stay_inside_are_listed_too():
    statements = _parse_statements(
        """\
        do j = 1, k
          if (j > 2) exit
          if (j > 1) return
        end do
        """
    )
    assert _describe(list_jumps(statements)) == ["EXIT do j = 1, k", "RETURN"]


def test_unknown_part_is_no_empty_list():
    # A caller that forgets to ask whether the answer is known fails.
    unknown = list_leaving_jumps(_parse_statements("goto 10\n10 continue"))
    assert unknown
    assert str(unknown) == "has a branch to a label: GO TO 10"
    with pytest.raises(TypeError):
        # The type checker reports it before that.
        list(unknown)  # pyright: ignore[reportArgumentType]
