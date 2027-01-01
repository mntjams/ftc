"""
Loops that stand for an array assignment read what the assignment reads.

It reads its value, subscripts and bounds before it assigns an element, and
its loops read them again after they have assigned some.
"""

import re
from textwrap import dedent, indent
from typing import Any, NamedTuple

import pytest

from compiler.resident.array_statements import (
    lower_array_statements,
    lower_section_operations,
)
from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_fortran_program,
    run_twins,
)

HEAD = dedent("""\
    module work
      implicit none
      type grid
        integer :: nx = 3
        integer, pointer :: px
      contains
        procedure :: get => get_bound
      end type grid
      integer :: width = 4
      real(8), allocatable :: plain(:,:)
      real(8), allocatable, target :: pointed(:,:)
      real(8), target :: fixed(4,2), other(4,2)
    contains
    """)

ROUTINE = """\
  subroutine {name}(u, k, t, v, a, g, n)
    integer, intent(in) :: n
    integer, target, intent(inout) :: k(:,:)
    real(8), target, intent(inout) :: u(:,:)
    real(8), target, intent(in) :: t, v(:,:)
    real(8), intent(inout) :: a(:,:)
    class(grid), target, intent(in) :: g
    real(8), pointer :: s
    integer, pointer :: p
    type(grid), pointer :: h
    real(8), target :: own, row(4)
    integer :: j
    s => u(1,1)
    p => k(1,1)
    own = 3
    row(1) = 3
{statement}
  end subroutine {name}
"""

TAIL = dedent("""\
      pure integer function get_first(i)
        integer, intent(in) :: i(:,:)
        get_first = i(1,1)
      end function get_first
      pure integer function shorten(n)
        integer, intent(in) :: n
        shorten = n - 1
      end function shorten
      pure integer function get_width()
        get_width = width
      end function get_width
      pure integer function reach_width(n)
        integer, intent(in) :: n
        reach_width = min(n, get_width())
      end function reach_width
      pure integer function bound(g)
        class(grid), intent(in) :: g
        bound = g%get()
      end function bound
      pure integer function get_bound(g)
        class(grid), intent(in) :: g
        get_bound = min(g%nx, int(plain(1,1)))
      end function get_bound
      integer function count_calls()
        width = width + 1
        count_calls = width
      end function count_calls
    end module work
    """)


def write_source(statements):
    """Write the module `work` with a routine for each statement by its name."""
    return (
        HEAD
        + "".join(
            ROUTINE.format(name=name, statement=indent(statement, "    "))
            for name, statement in statements.items()
        )
        + indent(TAIL, "  ").replace("  end module", "end module")
    )


def write_main(names):
    """
    Write a program that calls each routine and prints the arrays it can change.

    They are `k` and `u` in two lines, and in the third the other arrays.
    """
    calls = "\n".join(
        dedent(f"""\
            k = 1
            u = 2
            a = 5
            plain = spread([6, 6, 6, 6], 2, 2)
            pointed = 7 + 0 * plain
            !$fort enter
            call {name}(u, k, u(1,1), u, a, g, 4)
            !$fort leave
            print '(8i2)', k, int(u)
            print '(24i4)', int(a), int(plain), int(pointed)""")
        for name in names
    )
    return dedent("""\
        program main
          use work
          implicit none
          integer, target :: k(4,2)
          real(8), target :: u(4,2)
          real(8) :: a(4,2)
          type(grid) :: g
        {calls}
          !$fort close
        end program main
        """).format(calls=indent(calls, "  "))


def split_lines(printed):
    """List the printed lines, each with single blanks between its numbers."""
    return [" ".join(line.split()) for line in printed.splitlines()]


def write_loop(statement):
    """Write a loop of one iteration around `statement`."""
    return f"do j = 1, 1\n{indent(statement, '  ')}\nend do"


class Lowered(NamedTuple):
    """The text of a source after both passes, and their records."""

    text: str
    records: list[Any]


def lower_statement(statement):
    """Run both passes over array assignments, in the order of a build."""
    text, operations = lower_section_operations(
        write_source({"step": statement}), ["work::step"]
    )
    text, statements = lower_array_statements(text, ["work::step"])
    return Lowered(text, [*operations, *statements])


ONES = "1 1 1 1 1 1 1 1"
TWOS = "2 2 2 2 2 2 2 2"


class Case(NamedTuple):
    """An assignment whose loops would read a value that they have changed."""

    statement: str
    reason: str

    # What the program prints for `k`, all ones before, and `u`, all twos.
    k: str = ONES
    u: str = TWOS

    # Whether `lower_section_operations` considers it in a loop.
    # It leaves whole and fixed sections there to the front end.
    considered: bool = True

    # The reason `lower_array_statements` gives in a loop, if any.
    in_loop: str | None = None


IN_SUBSCRIPT = "it reads k in a subscript while assigning to it"
POINTED = "is a pointer and may share storage with another array"

SECOND = "2 2 2 2 1 1 1 1"
DOUBLED = "4 4 4 4 2 2 2 2"

CASES = [
    Case("k(1:n,k(1,1)) = 2", IN_SUBSCRIPT, k=SECOND),
    Case("k(:,k(1,1)) = 2", IN_SUBSCRIPT, k=SECOND, considered=False),
    Case("k(1:4,k(1,1)) = 2", IN_SUBSCRIPT, k=SECOND, considered=False),
    Case("k(1:n,p) = 2", f"p {POINTED}", k=SECOND),
    Case("u(1:n,1) = u(1:n,1) * s", f"s {POINTED}", u=DOUBLED),
    Case("u(:,1) = u(:,1) * s", f"s {POINTED}", u=DOUBLED, considered=False),
    Case("u = u * s", f"s {POINTED}", u="4 4 4 4 4 4 4 4", considered=False),
    Case(
        "where (u(:,1) > 0) k(:,k(1,1)) = 2",
        IN_SUBSCRIPT,
        k=SECOND,
        considered=False,
        in_loop="no loops replace a one-line WHERE or FORALL in a nest",
    ),
    # The call hands `u(1,1)` to `t` and `u` to `v`.
    Case(
        "u(:,1) = u(:,1) * t",
        "t may share storage with u",
        u=DOUBLED,
        considered=False,
    ),
    Case(
        "u(1:n,1) = u(1:n,1) * v(1,1)",
        "v may share storage with u",
        u=DOUBLED,
    ),
    Case(
        "u(2:n,1) = 2 * v(1:n-1,1)",
        "v may share storage with u",
        u="2 4 4 4 2 2 2 2",
    ),
    # The inner loop would read its bounds again for the second column.
    Case("k(1:k(1,1)+1,1:2) = 3", IN_SUBSCRIPT, k="3 3 1 1 3 3 1 1"),
    Case("k(1:p+1,1:2) = 3", f"p {POINTED}", k="3 3 1 1 3 3 1 1"),
    Case("k(1:get_first(k)+1,1:2) = 3", IN_SUBSCRIPT, k="3 3 1 1 3 3 1 1"),
    # The dimension of an inquiry is read too.
    Case("k(1:size(k,k(1,1))-2,1:2) = 3", IN_SUBSCRIPT, k="3 3 1 1 3 3 1 1"),
    Case(
        "k(1:ubound(k,dim=k(1,1))-2,1:2) = 3",
        IN_SUBSCRIPT,
        k="3 3 1 1 3 3 1 1",
    ),
]


@pytest.mark.parametrize("write", [str, write_loop], ids=["outside", "in_loop"])
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.statement)
def test_assignment_stays_that_changes_what_its_loops_read(
    tmp_path, case, write
):
    statement = write(case.statement)
    lowered = lower_statement(statement)
    printed = run_fortran_program(
        tmp_path / "run", [lowered.text], main=write_main(["step"])
    )
    assert split_lines(printed)[:2] == [case.k, case.u]
    expected = case.reason if write is str or case.considered else case.in_loop
    assert [record.get("reason") for record in lowered.records] == (
        [] if expected is None else [expected]
    )
    assert lowered.text == write_source({"step": statement})


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("u({},j) * t", True),
        ("u({},j) * v(1,1)", True),
        ("u({},j) * other(1,1)", True),
        ("fixed({},j) * t", True),
        ("fixed({},j) * v(1,1)", True),
        # The array of the routine's own comes with the call.
        ("u({},j) * own", False),
        ("u({},j) * row(1)", False),
        ("fixed({},j) * row(1)", False),
        # Two variables of modules are apart.
        ("fixed({},j) * other(1,1)", False),
        # Only `t` is a target.
        ("a({},j) * t", False),
        ("a({},j) * v(1,1)", False),
        ("u({},j) + n", False),
    ],
)
@pytest.mark.parametrize("section", [":", "1:n"])
def test_one_rule_for_whole_and_other_sections(tmp_path, section, value, kept):
    # The front end writes the loops of whole sections.
    target = value.split("(", 1)[0]
    statement = f"{target}({section},j) = {value.format(section)}"
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "work.f90": write_source(
                {"step": f"do j = 1, 2\n  {statement}\nend do"}
            )
        },
        ("work::step",),
    )
    reasons = [
        record["reason"]
        for record in (
            *prepared["section_operations"],
            *prepared["selection"]["rejected"],
        )
        if "reason" in record
    ]
    assert prepared["selection"]["entries"] == (not kept)
    assert (
        any(f"may share storage with {target}" in reason for reason in reasons)
        is kept
    )


# What only looks like one of the cases above.
ORDINARY = [
    "a(1:n,1) = a(1:n,1) * t",
    "u(1:n,1) = u(1:n,1) * own",
    # The outermost loop reads its bounds once.
    "k(1:k(1,1)+1,2) = 3",
    # The loops leave the last bound of `v` out.
    "a(1:2,1) = 2 * v(1:k(2,1)+1,1)",
    # An inquiry reads no element.
    "k(1:size(k,1)-1,1:ubound(k,2)) = 3",
    # An INTEGER variable is no part of a REAL array.
    "u(1:g%nx,1:k(1,1)+1) = 3",
    # Two variables of modules are apart.
    "pointed(1:n,1) = pointed(1:n,1) + plain(1:n,2)",
    # Only the routine can name `a`, and `shorten` names no other variable.
    "a(1:get_width(),1:2) = 3",
    "plain(1:shorten(n),1:2) = 3",
]


# The bound of the inner loop is a variable that only the BLOCK construct has.
IN_BLOCK = dedent("""\
    block
      integer :: last
      last = n - 1
      do j = 1, 1
        a(1:last,1:last-1) = 3
      end do
    end block""")


def name_statements(statements):
    """Name each statement outside every loop and in one, for its routine."""
    return {
        f"{name}{number}": write(statement)
        for number, statement in enumerate(statements, 1)
        for name, write in (("outside", str), ("in_loop", write_loop))
    }


def test_ordinary_assignments_become_entries(tmp_path):
    statements = {**name_statements(ORDINARY), "in_block": IN_BLOCK}
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": write_source(statements)}, ("work::*",)
    )
    assert [
        record["reason"]
        for record in (
            *prepared["section_operations"],
            *prepared["array_statements"],
            *prepared["selection"]["rejected"],
        )
        if "reason" in record
    ] == []
    assert prepared["selection"]["entries"] == len(statements)


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        # A pointer component.
        ("k(1:g%px,1:2) = 0", f"g % px {POINTED}"),
        ("k(1:h%nx,1:2) = 0", f"h {POINTED}"),
        # The caller can hand over `objects(:)%nx` for `k`, and one of these
        # objects for `g`.
        ("k(1:g%nx,1:2) = 0", "g % nx may share storage with k"),
        # The first bound and the step of a section are read for each element.
        ("k(2:n,1) = int(a(p:n-1,1))", f"p {POINTED}"),
        ("k(2:n:p,1) = int(a(1:n-1:2,1))", f"p {POINTED}"),
        ("k(k(1,1):n,1) = int(a(1:n,1))", IN_SUBSCRIPT),
        # A variable of a module can be the actual argument.
        ("pointed(1:n,1) = v(1:n,2)", "v may share storage with pointed"),
        ("u(1:n,1) = pointed(1:n,2)", "pointed may share storage with u"),
        # Any function can read a variable of a module or a target.
        ("plain(1:get_width(),1:2) = 0", "it may call a function: get_width()"),
        ("u(1:get_width(),1:2) = 0", "it may call a function: get_width()"),
        # So can what the function calls, and a binding of its argument.
        (
            "plain(1:reach_width(n),1:2) = 0",
            "it may call a function: reach_width(n)",
        ),
        ("plain(1:bound(g),1:2) = 0", "it may call a function: bound(g)"),
        # Each call gives another value.
        ("a(1:count_calls(),1:2) = 0", "it may call a function: count_calls()"),
    ],
)
def test_assignment_stays_that_may_change_what_its_loops_read(
    statement, reason
):
    for write in (str, write_loop):
        lowered = lower_statement(write(statement))
        assert [record.get("reason") for record in lowered.records] == [reason]
        assert lowered.text == write_source({"step": write(statement)})


HIDDEN = "n has another meaning in a construct around it"


@pytest.mark.parametrize(
    ("opening", "end", "reason"),
    [
        ("associate (n => p)", "end associate", HIDDEN),
        ("block\ninteger, pointer :: n", "end block", HIDDEN),
        # The name keeps its meaning, and its declaration.
        ("associate (n => n)", "end associate", None),
        ("block\ninteger :: j", "end block", None),
    ],
)
def test_construct_can_give_name_another_meaning(opening, end, reason):
    lowered = lower_statement(write_loop(f"{opening}\nk(1:n,1:2) = j\n{end}"))
    assert [record.get("reason") for record in lowered.records] == [reason]


def test_array_can_have_name_of_intrinsic_function(tmp_path):
    source, main = (
        re.sub(r"\bk\b", "dim", text)
        for text in (
            write_source({"step": "k(1:n,k(1,1)) = 2"}),
            write_main(["step"]),
        )
    )
    text, records = lower_array_statements(source, ["work::step"])
    assert [record.get("reason") for record in records] == [
        "it reads dim in a subscript while assigning to it"
    ]
    printed = run_fortran_program(tmp_path / "run", [text], main=main)
    assert split_lines(printed)[0] == SECOND


def test_renamed_array_is_same_array():
    source = dedent("""\
        module data
          integer :: k(4,2)
        end module data
        module work
          use data, only: k, also => k
        contains
          subroutine step(n)
            integer, intent(in) :: n
            k(1:n,also(1,1)) = 2
            k(2:n,1) = also(1:n-1,1)
          end subroutine step
        end module work
        """)
    text, records = lower_array_statements(source, ["work::step"])
    assert [record.get("reason") for record in records] == [
        "also may share storage with k"
    ] * 2
    assert text == source


@pytest.mark.cuda
def test_device_gives_what_native_program_gives(tmp_path, resident_builder):
    # The preparation writes the selector in place of `x`.
    associate = "associate (x => k(1,1)); k(:,x) = 2; end associate"
    cases = [*CASES, Case(associate, IN_SUBSCRIPT, k=SECOND)]
    kept = name_statements([case.statement for case in cases])
    ordinary = {
        f"ordinary{number}": statement
        for number, statement in enumerate([*ORDINARY, IN_BLOCK])
    }
    statements = {**kept, **ordinary}
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": write_source(statements)},
        {"main": write_main(statements)},
        ("work::*",),
    )

    # In a loop, the front end takes one of the cases as it stands.
    # `k(1:4,k(1,1)) = 2` is a fixed vector whose subscript it reads once.
    entries = len(ordinary) + 1
    assert prepared["selection"]["entries"] == entries

    device, native = run_twins(binaries, "main")
    assert device.output == native.output
    assert count_launches(device.trace) == entries
    lines = split_lines(native.output)
    assert [lines[3 * place : 3 * place + 2] for place in range(len(kept))] == [
        [case.k, case.u] for case in cases for _write in range(2)
    ]
