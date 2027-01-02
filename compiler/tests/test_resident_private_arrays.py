"""
A private array of run-time size gets elements for each iteration of the loops
it is private to.
"""

import re
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.private_arrays import expand_private_arrays
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_execution_plans,
    require_fortran,
    run_before_and_after,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT

# A routine as the preparation leaves it: the loop's OpenMP directive is the
# comment at the end of its DO statement.
LINE = dedent("""\
    module lines
    implicit none
    integer :: nmod
    contains
    subroutine smooth(u, n, m)
    integer, intent(in) :: n, m
    real, intent(inout) :: u(0:n, m)
    real :: s
    real :: line({bounds})
    {more}integer :: i, j
    {first}do j = {loop}  !$fort private(i, j, line{private})
    {body}
    end do
    {after}end subroutine
    end module
    """)
BODY = """  line = u(:, j)
  do i = 1, n - 1
    u(i, j) = 0.5 * (line(i-1) + line(i+1))
  end do"""


def write_line_source(
    body=BODY,
    *,
    bounds="0:n",
    loop="1, m",
    more="",
    first="",
    private="",
    after="",
):
    """
    Write the module LINE with `body` as the body of its loop.

    Each keyword argument stands for the placeholder of its name in LINE.
    """
    return LINE.format(
        body=body,
        bounds=bounds,
        loop=loop,
        more=more,
        first=first,
        private=private,
        after=after,
    )


@pytest.mark.parametrize("bounds", ["*", "0:*", ":", "0:"])
def test_private_array_needs_explicit_bounds(bounds):
    source = write_line_source(bounds=bounds)
    assert expand_private_arrays(source, ["lines::smooth"]) == (source, [])


def test_renamed_unit_step_allows_openmp_private_arrays_to_expand():
    constants = dedent("""\
        module sizes
          integer, parameter :: stride = 1
        end module
        """)
    source = write_line_source(loop="1, m, width").replace(
        "implicit none",
        dedent("""\
            use sizes, only: width => stride
            implicit none"""),
    )

    _, records = expand_private_arrays(source, ["lines::smooth"], [constants])
    assert records[0].get("expanded")


def test_array_gets_dimension_for_loop_and_its_statements_get_loop_each_for_itself():
    text, records = expand_private_arrays(
        write_line_source(), ["lines::smooth"]
    )
    assert records == [
        {
            "routine": "lines::smooth",
            "array": "line",
            "line": 11,
            "expanded": True,
            "loops": 1,
        }
    ]
    assert "REAL, allocatable :: line(:, :)\n" in text
    assert "integer :: fort_prv1_1\n" in text

    # It is allocated around the loop, for the loop's iterations, and no longer
    # named as private.
    assert (
        """allocate(line(0:n, 1:m))
do j = 1, m  !$fort private(i, j)
  do fort_prv1_1 = lbound(line,1), ubound(line,1)
    line(fort_prv1_1, j) = u(fort_prv1_1 - (lbound(line,1)) + (lbound(u,1)), j)
  end do
end do
do j = 1, m  !$fort private(i, j)
  do i = 1, n - 1
    u(i, j) = 0.5 * (line(i-1, j) + line(i+1, j))
  end do
end do
deallocate(line)
"""
        in text
    )

    # A directive may name the array for a loop that never touches it: that loop
    # stays as it is.
    idle = dedent("""\
        do j = 1, m  !$fort private(i, j, line)
          u(0, j) = 0
        end do
        """)
    text, records = expand_private_arrays(
        write_line_source(after=idle), ["lines::smooth"]
    )
    assert len(records) == 1
    assert text.count("allocate(line(") == 1
    assert idle in text

    # Nothing of it for a routine that is not selected, nor for an array of
    # constant size.
    assert expand_private_arrays(write_line_source(), ["lines::other"]) == (
        write_line_source(),
        [],
    )
    assert expand_private_arrays(
        write_line_source(bounds="0:8"), ["lines::smooth"]
    ) == (
        write_line_source(bounds="0:8"),
        [],
    )


def test_two_loops_that_stand_directly_in_one_another_both_carry_array():
    body = """  do i = 1, n - 1
    line(0) = u(i, j)
    u(i, j) = line(0) + size(line) + ubound(line, 1)
  end do"""
    text, records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert "loops" in records[0]
    assert records[0]["loops"] == 2
    assert "REAL, allocatable :: line(:, :, :)\n" in text
    assert "allocate(line(0:n, 1:m, 1:n - 1))\n" in text

    # The bounds of its own dimension are what they were.
    assert (
        "    u(i, j) = line(0, j, i) + size(line, 1) + ubound(line, 1)\n"
        in text
    )

    # One statement gives the element its value and the next reads it.
    # The element is the iteration's own, so each statement gets the two loops.
    assert (
        """  do i = 1, n - 1
    line(0, j, i) = u(i, j)
  end do
end do
do j = 1, m  !$fort private(i, j)
  do i = 1, n - 1
    u(i, j) = line("""
        in text
    )


MASKED_MAIN = dedent("""\
    program main
      use lines
      implicit none
      real :: u(0:3, 2)
      u = reshape([1., -2., 3., -4., -5., 6., -7., 8.], [4, 2])
      call smooth(u, 3, 2)
      print '(4f6.1)', u
    end program
    """)


class MaskedCase(NamedTuple):
    """Statements that keep their WHERE or FORALL, and what they become."""

    statement: str
    expanded: str


@pytest.mark.parametrize(
    "case",
    [
        MaskedCase(
            "  where (u(:, j) > 0) line = u(:, j)",
            "  where (u(:, j) > 0) line(:, j) = u(:, j)",
        ),
        MaskedCase(
            "  where (u(1:n, j) > 0) line(1:n) = u(1:n, j)",
            "  where (u(1:n, j) > 0) line(1:n, j) = u(1:n, j)",
        ),
        MaskedCase(
            """\
  where (u(:, j) > 0)
    line = u(:, j)
  elsewhere
    line = 0
  end where""",
            """\
  where (u(:, j) > 0)
    line(:, j) = u(:, j)
  elsewhere
    line(:, j) = 0
  end where""",
        ),
        MaskedCase(
            "  if (j > 1) where (u(:, j) > 0) line = u(:, j)",
            "  if (j > 1) where (u(:, j) > 0) line(:, j) = u(:, j)",
        ),
        MaskedCase(
            "  forall (i = 0:n) line(i) = u(i, j)",
            "  forall (i = 0:n) line(i, j) = u(i, j)",
        ),
        MaskedCase(
            """\
  forall (i = 0:0)
    line(i:n) = u(i:n, j)
    where (u(:, j) > 0) line = 2 * u(:, j)
  end forall""",
            """\
  forall (i = 0:0)
    line(i:n, j) = u(i:n, j)
    where (u(:, j) > 0) line(:, j) = 2 * u(:, j)
  end forall""",
        ),
    ],
    ids=[
        "where",
        "where-section",
        "where-construct",
        "where-in-if",
        "forall",
        "forall-construct",
    ],
)
def test_where_and_forall_stay_around_expanded_array(
    tmp_path, case: MaskedCase
):
    # The array assignments around the statement still become their loops.
    body = f"""\
  line = -1
{case.statement}
  u(:, j) = 10 * line"""
    source = write_line_source(body)
    text, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")
    assert case.expanded in text
    assert "    line(fort_prv1_1, j) = - 1\n" in text
    before, after = run_before_and_after(tmp_path, source, MASKED_MAIN, text)
    assert before == after


def test_expanded_assignment_keeps_array_name_in_constant(tmp_path):
    source = write_line_source(
        """\
  line = merge(u(:, j), 2.0, name == 'line = u(:, j)')
  u(:, j) = 10 * line""",
        more="character(14) :: name\n",
        first="name = 'line = u(:, j)'\n",
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")
    assert "    line(fort_prv1_1, j) = MERGE(u(" in text
    assert "2.0, name == 'line = u(:, j)')\n" in text
    main = dedent("""\
        program main
          use lines
          implicit none
          real :: u(0:1, 2)
          u = reshape([3., 4., 5., 6.], [2, 2])
          call smooth(u, 1, 2)
          print '(4i4)', int(u)
        end program
        """)
    before, after = run_before_and_after(tmp_path, source, main, text)
    assert after == before == ["30", "40", "50", "60"]


def test_assignment_stays_that_changes_its_own_subscript(tmp_path):
    source = write_line_source(
        """\
  line = u(:, j) - 2
  u(:, int(u(0, 2))) = line""",
        loop="1, 1",
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")
    assert "    line(fort_prv1_1, j) = u(" in text
    assert "  u(:, int(u(0, 2))) = line(:, j)\n" in text
    main = dedent("""\
        program main
          use lines
          implicit none
          real :: u(0:1, 2)
          u = reshape([3., 4., 2., 6.], [2, 2])
          call smooth(u, 1, 2)
          print '(4i4)', int(u)
        end program
        """)
    before, after = run_before_and_after(tmp_path, source, main, text)
    assert after == before == ["3", "4", "1", "2"]


def test_logical_array_is_kept_as_ones_and_zeros():
    body = """  on = u(:, j) > 0
  if (j == 1) on(0:1) = .false.
  do i = 1, n - 1
    if (on(i) .and. .not. on(i-1)) u(i, j) = 0
    on(i) = on(i+1)
  end do"""
    text, records = expand_private_arrays(
        write_line_source(body, more="logical :: on(0:n)\n", private=", on"),
        ["lines::smooth"],
    )
    assert [
        (record["array"], record.get("expanded")) for record in records
    ] == [("on", True)]
    assert "integer, allocatable :: on(:, :)\n" in text
    assert (
        "    on(fort_prv1_1, j) = merge(1, 0, u(fort_prv1_1 - (lbound(on,1)) + (lbound(u,1)), j) > 0)\n"
        in text
    )
    assert (
        """\
  if (j == 1) then
    do fort_prv2_1 = 0, 1
      on(fort_prv2_1, j) = merge(1, 0, .FALSE.)
"""
        in text
    )
    assert (
        "    if ((on(i, j) /= 0) .and. .not. (on(i-1, j) /= 0)) u(i, j) = 0\n"
        in text
    )
    assert "    on(i, j) = merge(1, 0, (on(i+1, j) /= 0))\n" in text

    # A bit of each element is a value of each element.
    text, records = expand_private_arrays(
        write_line_source(
            "  on = btest(nint(u(:, j)), 0)\n  u(1, j) = merge(1., 0., on(1))",
            more="logical :: on(0:n)\n",
            private=", on",
        ),
        ["lines::smooth"],
    )
    assert records[0].get("expanded")
    assert (
        "    on(fort_prv1_1, j) = merge(1, 0, BTEST(NINT(u(fort_prv1_1 - (lbound(on,1)) + (lbound(u,1)), j)), 0))\n"
        in text
    )


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"after": "u(0, 1) = line(0)\n"}, "outside the loops"),
        ({"loop": "1, m, 2"}, "count by one"),
        ({"body": BODY + "\n  if (u(0, j) > 1) exit"}, None),
        (
            {
                "first": "contains_ = 0\n",
                "more": "integer :: contains_\n",
                "after": dedent("""\
                    contains
                    subroutine inner()
                    line = 0
                    end subroutine
                    """),
            },
            "internal routine",
        ),
        ({"more": "real :: other(size(line))\n"}, "another declaration"),
        ({"body": "  m = m\n" + BODY}, "bounds of a loop"),
        # Statements that give a name a value without assigning it.
        ({"body": BODY + "\n  write(6, *, iostat=m) j"}, "bounds of a loop"),
        ({"body": BODY + "\n  open(newunit=m, file='f')"}, "bounds of a loop"),
        (
            {"body": BODY + "\n  print *, (u(m, j), m = 1, 2)"},
            "bounds of a loop",
        ),
        (
            {"body": BODY + "\n  do 10 m = 1, 2\n10 continue"},
            "bounds of a loop",
        ),
        (
            {"body": BODY + "\n  associate(a => m)\n  a = 1\n  end associate"},
            "bounds of a loop",
        ),
    ],
)
def test_array_that_is_more_than_iterations_own_stays_as_it_is(changes, reason):
    source = write_line_source(**changes)
    text, records = expand_private_arrays(source, ["lines::smooth"])
    if reason is None:
        # Leaving the loop early is no reason: the statements only stay together
        # in it.
        assert records[0].get("expanded")
        assert text.count("do j = 1, m  !$fort private(i, j)") == 1
        return
    assert text == source
    assert [
        (record["array"], reason in record.get("reason", ""))
        for record in records
    ] == [("line", True)]


# A module whose namelist group ``cfg`` has the module's ``k`` as its object.
SETTINGS = dedent("""\
    module settings
    implicit none
    integer :: k = 4
    namelist /cfg/ k
    end module
    """)

# A routine whose inner loop counts to ``k`` and reads the group ``cfg``.
READING = dedent("""\
    module lines
    {used}implicit none
    {module}contains
    subroutine smooth(u, n, m)
    integer, intent(in) :: n, m
    real, intent(inout) :: u(0:n, m)
    real :: line(0:n)
    integer :: i, j
    {routine}do j = 1, m  !$fort private(i, j, line)
      do i = 1, k
        line(i) = u(i, j)
        read(5, {group})
      end do
    end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("where", "sources"),
    [
        ({"routine": "integer :: k\nnamelist /cfg/ k\n"}, ()),
        ({"module": "integer :: k = 4\nnamelist /cfg/ k\n"}, ()),
        ({"used": "use settings\n"}, (SETTINGS,)),
        # The sources do not show what the group holds.
        ({"used": "use settings\n"}, ()),
    ],
)
@pytest.mark.parametrize("group", ["nml=cfg", "cfg"])
def test_namelist_read_changes_objects_of_its_group(where, sources, group):
    source = READING.format(
        **{"used": "", "module": "", "routine": "", **where}, group=group
    )
    text, records = expand_private_arrays(source, ["lines::smooth"], sources)
    assert text == source
    assert [(record["array"], record.get("reason")) for record in records] == [
        (
            "line",
            "the bounds of a loop around it change while the loops run",
        )
    ]


def test_namelist_read_leaves_what_its_group_does_not_hold_alone():
    source = READING.format(
        used="",
        module="integer :: k = 4, w\nnamelist /cfg/ w\n",
        routine="",
        group="nml=cfg",
    )
    _text, records = expand_private_arrays(source, ["lines::smooth"])
    assert [record.get("expanded") for record in records] == [True]


def test_logical_array_that_is_used_as_whole_stays_and_others_do_not():
    body = """  on = u(:, j) > 0
  line = u(:, j)
  if (any(on)) u(1, j) = line(1)"""
    text, records = expand_private_arrays(
        write_line_source(body, more="logical :: on(0:n)\n", private=", on"),
        ["lines::smooth"],
    )
    assert {
        record["array"]: record.get("reason", "expanded") for record in records
    } == {
        "line": "expanded",
        "on": "the LOGICAL array is used other than by its elements",
    }
    assert "logical :: on(0:n)\n" in text
    assert "  on = u(:, j) > 0\n" in text
    assert "REAL, allocatable :: line(:, :)\n" in text


def test_changing_bounds_are_taken_at_routine_start():
    text, _records = expand_private_arrays(
        write_line_source(bounds="0:nmod", first="call resize()\n"),
        ["lines::smooth"],
    )

    # The array was declared with the value the module's variable had then.
    assert "integer :: fort_prvb1\n" in text
    assert (
        dedent("""\
            fort_prvb1 = nmod
            call resize()
            allocate(line(0:fort_prvb1, 1:m))
            """)
        in text
    )


def test_statements_stay_in_one_run_of_loop_where_one_needs_what_another_leaves():
    # A scalar carries a value from the second statement to the third.
    body = """  line = u(:, j)
  s = line(0)
  do i = 1, n - 1
    u(i, j) = line(i) - s
  end do"""
    text, _records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert text.count("do j = 1, m  !$fort private(i, j)") == 2
    assert (
        dedent("""\
            end do
            do j = 1, m  !$fort private(i, j)
              s = line(0, j)
              do i = 1, n - 1
            """)
        in text
    )

    # The array that is assigned belongs to another iteration than the one that
    # reads it.
    body = """  line = u(:, j)
  do i = 1, n - 1
    u(i, m + 1 - j) = line(i)
  end do"""
    text, _records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert text.count("do j = 1, m  !$fort private(i, j)") == 1

    # A routine may do anything.
    body = """  line = u(:, j)
  call other(u, j)"""
    text, _records = expand_private_arrays(
        write_line_source(body), ["lines::smooth"]
    )
    assert text.count("do j = 1, m  !$fort private(i, j)") == 1


def test_statement_alone_under_condition_loops_leave_alone_takes_it_outside_them():
    body = """  line = u(:, j)
  if (n > 3) line(0:1) = 0
  if (present(w)) line = line * w(:, j)
  if (j > 3) line(1:2) = 1
  do i = 1, n - 1
    u(i, j) = line(i)
  end do"""
    source = (
        write_line_source(body)
        .replace("subroutine smooth(u, n, m)", "subroutine smooth(u, n, m, w)")
        .replace(
            "real :: s\n",
            dedent("""\
                real :: s
                real, intent(in), optional :: w(0:n, m)
                """),
        )
    )
    text, _records = expand_private_arrays(source, ["lines::smooth"])

    # A scalar the loops give no value, and whether an optional argument is
    # there, are known before the loops.
    assert (
        """  if (n > 3) then
do j = 1, m  !$fort private(i, j)
    do fort_prv2_1 = 0, 1
      line(fort_prv2_1, j) = 0
    end do
end do
  end if
  if (PRESENT(w)) then
do j = 1, m  !$fort private(i, j)
    do fort_prv3_1 = lbound(line,1), ubound(line,1)
"""
        in text
    )

    # The loop's own variable is not.
    assert (
        dedent("""\
            do j = 1, m  !$fort private(i, j)
              if (j > 3) then
                do fort_prv4_1 = 1, 2
            """)
        in text
    )


ROWS = dedent("""\
    module lines
    implicit none
    contains
    subroutine rows(u, v, w, n, m, l)
    integer, intent(in) :: n, m, l
    real, intent(inout) :: u(m, 0:n, l)
    real, intent(in) :: v(0:n, m), w(l, 0:n, m)
    real :: line(0:ubound(u,2))
    logical :: on(0:ubound(u,2))
    integer :: i, j, k
    do k = 1, l  !$fort private(i, j, k, line, on)
      do j = 1, m
        line = u(j, :, k)
        on = {mask} > 0
        do i = lbound(line, 1) + 1, {last} - 2
          if (on(i)) u(j, i, k) = 0.5 * (line(i-1) + line(i+1))
        end do
      end do
    end do
    end subroutine
    end module
    """)


def expand_rows(mask="u(j, :, k)", last="size(line)"):
    """
    Expand the private arrays of ROWS, with `mask` and `last` for its
    placeholders, and return the text.
    """
    return expand_private_arrays(
        ROWS.format(mask=mask, last=last), ["lines::rows"]
    )[0]


def test_array_filled_from_section_of_another_is_laid_out_like_that_one():
    text = expand_rows()

    # The loops' dimensions stand where the section has their variables, around
    # the array's own.
    assert (
        dedent("""\
            allocate(line(1:m, 0:ubound(u,2), 1:l))
            allocate(on(1:m, 0:ubound(u,2), 1:l))
            """)
        in text
    )
    assert (
        """    do fort_prv1_1 = lbound(line,2), ubound(line,2)
      line(j, fort_prv1_1, k) = u(j, fort_prv1_1 - (lbound(line,2)) + (lbound(u,2)), k)
    end do
"""
        in text
    )

    # An inquiry about the array's own dimension asks about the place it has
    # now.
    assert (
        """    do i = lbound(line, 2) + 1, size(line, 2) - 2
      if ((on(j, i, k) /= 0)) u(j, i, k) = 0.5 * (line(j, i-1, k) + line(j, i+1, k))
    end do
"""
        in text
    )

    # A section that does not name every loop's variable says nothing of a
    # layout: the other one decides.
    assert "allocate(on(1:m, 0:ubound(u,2), 1:l))\n" in expand_rows(
        mask="v(:, j)"
    )
    assert (
        "on(j, fort_prv2_1, k) = merge(1, 0, v(fort_prv2_1 - (lbound(on,2)) + (lbound(v,1)), j) > 0)"
        in expand_rows(mask="v(:, j)")
    )


def test_loops_dimensions_follow_arrays_own_where_no_one_layout_is_named():
    # Two sections that disagree, and an inquiry whose dimension is no number.
    for text in (
        expand_rows(mask="w(k, :, j)"),
        expand_rows(last="ubound(line, dim=1)"),
    ):
        assert (
            dedent("""\
                allocate(line(0:ubound(u,2), 1:l, 1:m))
                allocate(on(0:ubound(u,2), 1:l, 1:m))
                """)
            in text
        )
        assert (
            "line(fort_prv1_1, k, j) = u(j, fort_prv1_1 - (lbound(line,1)) + (lbound(u,2)), k)"
            in text
        )
        assert "u(j, i, k) = 0.5 * (line(i-1, k, j) + line(i+1, k, j))" in text


FILTER = RESIDENT / "private_arrays/filters.f90"


def test_filter_with_line_buffer_becomes_entries_whose_loops_all_run_at_once(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path, (FILTER,), ("filters::smooth",)
    )
    assert [
        (record["array"], record["expanded"], record["loops"])
        for record in result["private_arrays"]
    ] == [
        ("tmp", True, 2),
        ("tmp", True, 2),
    ]

    # The copy of the lines and the filtering are nests of their own, and none
    # stays on the host.
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (4, [])
    plans = read_execution_plans(result)
    schedules = [
        names.split(",")
        for plan in plans
        for names in re.findall(r"schedule fastest-first \[(.*?)\]", plan)
    ]
    assert [len(names) for names in schedules] == [3, 3, 3, 3]

    # Each branch allocates the buffer for its own loops; the domain lends both.
    assert result["temporaries"] == [
        {"routine": "filters::smooth", "name": "tmp"}
    ]
    assert result["audit"] == []
    text = prepared_texts["filters.f90"]
    assert (
        text.count("call resident%work(")
        == text.count("call resident%work_done(tmp)")
        == 2
    )

    # The copy gives every element of the buffer a value, which the entry says:
    # what reads it next needs no more.
    for entry in result["entries"]:
        assert not re.search(
            r"fort_effect_\w*_tmp\.flags \|= FORT_SCOPE_WRITE_ALL;",
            (Path(entry) / "shared_entry.cu").read_text(),
        )


# The same work with the line handed to an internal routine, and with a
# LOGICAL buffer beside the REAL one.
EXCHANGE = RESIDENT / "private_arrays/exchange.f90"


def test_entries_filter_line_passed_to_internal_routine(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path,
        (EXCHANGE,),
        ("exchange::smooth",),
        inline=("*::smooth::line",),
    )
    assert [record.get("inlined") for record in result["inlined"]] == [
        True,
        True,
    ]
    assert [
        (record["array"], record["loops"])
        for record in result["private_arrays"]
    ] == [
        ("act", 2),
        ("tmp", 2),
        ("act", 2),
        ("tmp", 2),
    ]
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (10, [])

    # Both buffers are lent, the LOGICAL one as the INTEGER array it is kept as.
    assert result["temporaries"] == [
        {"routine": "exchange::smooth", "name": "act"},
        {"routine": "exchange::smooth", "name": "tmp"},
    ]
    text = prepared_texts["exchange.f90"]
    assert "INTEGER, POINTER, CONTIGUOUS :: act(:, :, :)\n" in text

    # The copies and the filtering run all their loops at once, and so do the
    # two that close a line at a boundary of the field: their conditions are
    # those of the whole call, and stand outside the loops.
    plans = read_execution_plans(result)
    schedules = [
        len(names.split(","))
        for plan in plans
        for names in re.findall(r"schedule fastest-first \[(.*?)\]", plan)
    ]
    assert schedules == [3] * 10


def write_counted_loop(
    limit, statement, *, routine="", internal=False, after="", **kwargs
):
    """Write nested loops with an optional module or internal routine."""
    if internal:
        after = dedent("""\
            contains
            {routine}""").format(routine=routine)

    source = write_line_source(
        dedent(f"""\
            do i = 1, {limit}
              line(i) = u(i, j)
              {statement}
            end do"""),
        after=after,
        **kwargs,
    )
    if internal:
        return source
    return source.replace("end module", f"{routine}end module")


def assert_refused(source, reason):
    """Expect the loop to stay unchanged for this reason."""
    text, records = expand_private_arrays(source, ["lines::smooth"])
    assert text == source
    assert records[0].get("reason") == reason


CHANGING = "the bounds of a loop around it change while the loops run"


def test_inner_bound_must_work_where_outer_loop_does_not_run():
    # The array is allocated before both loops, where ``k`` may still be zero.
    source = write_counted_loop("n / k", "", more="integer :: k\n")
    assert_refused(
        source, "a bound of a loop around it may divide by zero: n / k"
    )
    _, records = expand_private_arrays(
        source.replace("n / k", "n / 2"), ["lines::smooth"]
    )
    assert records[0].get("expanded")


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("changes_bound", [False, True])
def test_loop_call_may_change_module_or_host_bound(internal, changes_bound):
    limit = "k" if internal else "nmod"
    changed = limit if changes_bound else "other"
    source = write_counted_loop(
        limit,
        "call bump()",
        more="integer :: k\n",
        first="k = 1\n",
        routine=dedent(f"""\
            subroutine bump()
              integer :: other
              {changed} = 4
            end subroutine
            """),
        internal=internal,
    )
    if changes_bound:
        assert_refused(source, CHANGING)
    else:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")


def test_function_in_body_changes_module_bound():
    source = write_counted_loop(
        "nmod",
        "s = bump()",
        routine=dedent("""\
            integer function bump()
              nmod = nmod + 1
              bump = nmod
            end function
            """),
    )
    assert_refused(source, CHANGING)


@pytest.mark.parametrize(
    ("limit", "call", "expanded"),
    [
        ("nmod", "call missing()", False),
        ("k", "call missing(k)", False),
        ("k", "call missing()", True),
    ],
)
def test_unknown_call_may_change_only_bounds_it_reaches(limit, call, expanded):
    source = write_counted_loop(
        limit,
        call,
        more="integer :: k\n",
        first="k = n\n",
    )
    if expanded:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CHANGING)


def test_call_may_change_bound_through_pointer():
    source = write_counted_loop(
        "k",
        "call bump()",
        more=dedent("""\
            integer, target :: k
            integer, pointer :: p
            """),
        first=dedent("""\
            k = 1
            p => k
            """),
        internal=True,
        routine=dedent("""\
            subroutine bump()
              p = p + 1
            end subroutine
            """),
    )
    assert_refused(source, CHANGING)


CALLING = "a bound of a loop around it calls a function"


@pytest.mark.parametrize(
    ("effect", "expanded"),
    [
        ("", True),
        ("!$omp declare simd", True),
        ("nmod = 4", False),
        ("call missing()", False),
        ("p = 4", False),
        pytest.param(
            "!$ print *, 'oops'",
            False,
            id="bound_cannot_repeat_openmp_only_output",
        ),
    ],
)
def test_bound_function_needs_known_summary_without_changes(effect, expanded):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              {effect}
              width = 4
            end function
            """),
    ).replace(
        "integer :: nmod",
        dedent("""\
            integer :: nmod
            integer, pointer :: p"""),
    )
    if expanded:
        text, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
        assert "allocate(line(0:n, 1:m, 1:width()))" in text
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize("bound", ["width()", "wrapped()"])
def test_bound_keeps_saved_block_variable_distinct_from_result(bound):
    source = write_counted_loop(
        bound,
        "u(i,j) = line(i) * line(i)",
        routine=dedent("""\
            integer function width()
              integer :: count
              block
                integer, save :: width = 0
                width = width + 1
                count = width
              end block
              width = merge(2, 1, count == 1)
            end function
            integer function wrapped()
              wrapped = width()
            end function
            """),
    )
    assert_refused(source, CALLING)

    stable = source.replace(
        "integer, save :: width = 0",
        dedent("""\
            integer :: width
            width = 0"""),
    )
    _, records = expand_private_arrays(stable, ["lines::smooth"])
    assert records[0].get("expanded")


def assert_two_width_calls(tmp_path, text, *flags):
    """Run the two-column sample and count calls to width."""
    # Add I/O only after the compiler decides whether to split the loop.
    counted = text.replace(
        "width = ",
        dedent("""\
            print *, 'width'
            width = """),
    )
    printed = run_fortran_program(
        tmp_path / "counted",
        [counted],
        ["-std=f2018", "-O0", "-fcheck=bounds", *flags],
        main=RESIDENT / "private_arrays/synchronization.f90",
        timeout=5,
    )
    assert printed.split() == ["width", "width"]


@pytest.mark.parametrize("bound", ["width()", "wrapped()"])
@pytest.mark.parametrize("name", ["size", "sensor"])
@pytest.mark.parametrize(
    ("declaration", "value"),
    [
        ("", "{name}(1)"),
        ("integer :: work({name}(1))", "sum(shape(work))"),
    ],
    ids=["value", "extent"],
)
def test_bound_reads_asynchronous_import_once_per_column(
    tmp_path, bound, name, declaration, value
):
    expose = dedent(f"""\
        module expose
          integer, asynchronous :: {name}(1) = [1]
        end module
        """)
    source = expose + write_counted_loop(
        bound,
        "u(i,j) = line(i) * line(i)",
        routine=dedent(f"""\
            integer function width()
              use expose
              {declaration.format(name=name)}
              width = {value.format(name=name)}
            end function
            integer function wrapped()
              wrapped = width()
            end function
            """),
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])

    assert_two_width_calls(tmp_path, text)
    assert text == source
    assert records[0].get("reason") == CALLING

    stable = source.replace("integer, asynchronous", "integer")
    _, records = expand_private_arrays(stable, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize("name", ["size", "sensor"])
@pytest.mark.parametrize("sentinel", ["", "!$ "], ids=["always", "openmp"])
def test_bound_reads_asynchronous_actual_argument_once_per_column(
    tmp_path, name, sentinel
):
    expose = dedent(f"""\
        module expose
          integer :: {name}(1) = [1]
          {sentinel}asynchronous :: {name}
        end module
        """)
    source = expose + write_counted_loop(
        f"width({name}(1))",
        "u(i,j) = line(i) * line(i)",
        routine=dedent("""\
            integer function width(k)
              integer, intent(in) :: k
              width = k
            end function
            """),
    ).replace(
        "subroutine smooth(u, n, m)",
        dedent("""\
            subroutine smooth(u, n, m)
            use expose"""),
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])

    assert text == source
    assert records[0].get("reason") == CHANGING
    flags = ["-fopenmp"] if sentinel else []
    assert_two_width_calls(tmp_path, text, *flags)

    stable = source.replace(f"{sentinel}asynchronous :: {name}", "")
    _, records = expand_private_arrays(stable, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize("name", ["size", "sensor"])
@pytest.mark.parametrize("sentinel", ["", "!$ "], ids=["always", "openmp"])
def test_associate_bound_reads_host_array_made_asynchronous_in_routine(
    tmp_path, name, sentinel
):
    expose = dedent(f"""\
        module expose
          integer :: {name}(1) = [1]
        end module
        """)
    source = expose + write_counted_loop(
        "width(k)",
        "u(i,j) = line(i) * line(i)",
        more=f"{sentinel}asynchronous :: {name}\n",
        first=dedent(f"""\
            associate (k => {name}(1))
            block
              integer :: {name}
            """),
        after=dedent("""\
            end block
            end associate
            """),
        routine=dedent("""\
            integer function width(k)
              integer, intent(in) :: k
              width = k
            end function
            """),
    ).replace(
        "implicit none",
        dedent("""\
            use expose
            implicit none"""),
    )

    text, records = expand_private_arrays(source, ["lines::smooth"])
    assert text == source
    assert records[0].get("reason") == CHANGING
    flags = ["-fopenmp"] if sentinel else []
    assert_two_width_calls(tmp_path, text, *flags)

    stable = source.replace(f"{sentinel}asynchronous :: {name}", "")
    _, records = expand_private_arrays(stable, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize("name", ["size", "sensor"])
@pytest.mark.parametrize(
    ("opening", "limit", "closing"),
    [
        ("", "{name}(1)", ""),
        ("associate (k => {name}(1))\n", "k", "end associate\n"),
        ("associate (k => {name})\n", "k(1)", "end associate\n"),
        ("associate (k => get())\n", "k", "end associate\n"),
        ("associate (k => get_array())\n", "k(1)", "end associate\n"),
        (
            dedent("""\
                associate (values => get_array())
                associate (k => values(1))
                """),
            "k",
            dedent("""\
                end associate
                end associate
                """),
        ),
        (
            dedent("""\
                block
                use expose, only: k => {name}
                """),
            "k(1)",
            "end block\n",
        ),
    ],
)
def test_pointer_store_may_change_imported_array_bound(
    name, opening, limit, closing
):
    expose = dedent(f"""\
        module expose
          integer, target :: {name}(1) = [1]
          integer, pointer :: p
        end module
        """)
    source = expose + write_counted_loop(
        limit.format(name=name),
        "p = 2",
        first=opening.format(name=name),
        after=closing,
        routine=dedent(f"""\
            function get() result(r)
              integer, pointer :: r
              r => {name}(1)
            end function
            function get_array() result(r)
              integer, pointer :: r(:)
              r => {name}
            end function
            """),
    ).replace(
        "implicit none",
        dedent("""\
            use expose
            implicit none"""),
    )
    assert_refused(source, CHANGING)

    stable = source.replace("p = 2", "u(i,j) = line(i)")
    _, records = expand_private_arrays(stable, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize(
    ("opening", "limit", "closing"),
    [
        ("associate (k => 1)\n", "k", "end associate\n"),
        ("associate (k => size(u, dim=2))\n", "k", "end associate\n"),
        ("associate (k => get())\n", "k", "end associate\n"),
        ("associate (k => n - 1)\n", "k", "end associate\n"),
        ("associate (k => n)\n", "k", "end associate\n"),
        (
            dedent("""\
                block
                integer :: k
                k = n
                """),
            "k",
            "end block\n",
        ),
        ("", "size(u, dim=2)", ""),
        ("", "extent%value", ""),
    ],
)
def test_pointer_store_keeps_unrelated_bound_stable(opening, limit, closing):
    source = write_counted_loop(
        limit,
        "p = 2",
        more=dedent("""\
            integer, target :: k
            integer, pointer :: p
            type length
              integer :: value = 1
            end type
            type(length) :: extent
            """),
        first=dedent("""\
            p => k
            {opening}""").format(opening=opening),
        after=closing,
        routine=dedent("""\
            integer function get()
              get = 1
            end function
            """),
    )
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


def test_pointer_store_may_change_result_of_unresolved_selector():
    source = write_counted_loop(
        "k",
        "p = 2",
        first="associate (k => get())\n",
        after="end associate\n",
    ).replace(
        "implicit none",
        dedent("""\
            use expose, only: p, get
            implicit none"""),
    )
    assert_refused(source, CHANGING)


@pytest.mark.parametrize("name", ["size", "sensor"])
def test_bound_needs_stable_array_element(name):
    expose = dedent(f"""\
        module expose
          integer :: {name}(1) = [1]
        end module
        """)
    source = expose + write_counted_loop(
        f"{name}(1)", "u(i,j) = line(i)"
    ).replace(
        "implicit none",
        dedent("""\
            use expose
            implicit none"""),
    )

    assert_refused(
        source.replace("integer ::", "integer, asynchronous ::", 1), CHANGING
    )
    assert_refused(
        source.replace("u(i,j) = line(i)", f"{name}(1) = 2"), CHANGING
    )
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize(
    "body",
    [
        dedent("""\
            integer :: work(1)
            width = size(work, dim=1)
            """),
        dedent("""\
            associate (sensor => 1)
              width = sensor
            end associate
            """),
        dedent("""\
            integer, asynchronous :: unused
            width = 1
            """),
    ],
    ids=["keyword", "associate", "declaration"],
)
def test_bound_can_repeat_when_helper_leaves_asynchronous_storage_unused(body):
    expose = dedent("""\
        module expose
          integer, asynchronous :: dim = 1, sensor = 1
        end module
        """)
    source = expose + write_counted_loop(
        "width()",
        "u(i,j) = line(i) * line(i)",
        routine=dedent("""\
            integer function width()
              use expose
              {body}
            end function
            """).format(body=body),
    )
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize(
    ("use", "name"),
    [
        ("use expose", "sensor"),
        ("use expose, only: sensor", "sensor"),
        ("use expose, only: probe => sensor", "probe"),
    ],
)
def test_bound_distinguishes_block_import_from_asynchronous_read(use, name):
    expose = dedent("""\
        module expose
          integer, asynchronous :: sensor(1) = [1]
        end module
        """)
    source = expose + write_counted_loop(
        "width()",
        "u(i,j) = line(i) * line(i)",
        routine=dedent(f"""\
            integer function width()
              block
                {use}
                integer :: work(1)
                width = size(work)
              end block
            end function
            """),
    )

    assert_refused(source.replace("size(work)", f"{name}(1)"), CALLING)
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


def test_bound_checks_component_subscript_for_asynchronous_read():
    expose = dedent("""\
        module expose
          integer, asynchronous :: sensor(1) = [1]
          type box
            integer :: sensor(1) = [1]
          end type
        end module
        """)
    source = expose + write_counted_loop(
        "width()",
        "u(i,j) = line(i) * line(i)",
        routine=dedent("""\
            integer function width()
              use expose
              type(box) :: obj
              width = obj%sensor(1)
            end function
            """),
    )

    assert_refused(
        source.replace("obj%sensor(1)", "obj%sensor(sensor(1))"), CALLING
    )
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


def test_bound_checks_openmp_only_exposure_of_import():
    expose = dedent("""\
        module expose
          integer :: size(1) = [1]
          !$ asynchronous :: size
        end module
        """)
    source = expose + write_counted_loop(
        "width()",
        "u(i,j) = line(i) * line(i)",
        routine=dedent("""\
            integer function width()
              use expose
              integer :: work(1)
              width = size(1)
            end function
            """),
    )
    assert_refused(source, CALLING)

    inquiry = source.replace("use expose", "use expose, only: sensor => size")
    inquiry = inquiry.replace("width = size(1)", "width = size(work)")
    _, records = expand_private_arrays(inquiry, ["lines::smooth"])
    assert records[0].get("expanded")


@pytest.mark.parametrize("bound", ["width()", "wrapped()"])
@pytest.mark.parametrize(
    ("before", "after", "flag"),
    [
        ("!$omp barrier", "", "-fopenmp"),
        ("", "call co_sum(width)", "-fcoarray=single"),
    ],
    ids=["barrier", "collective"],
)
def test_bound_synchronizes_once_per_column(
    tmp_path, bound, before, after, flag
):
    source = write_counted_loop(
        bound,
        "u(i,j) = line(i) * line(i)",
        routine=dedent(f"""\
            integer function width()
              {before}
              width = 1
              {after}
            end function
            integer function wrapped()
              wrapped = width()
            end function
            """),
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])

    assert text == source
    assert records[0].get("reason") == CALLING

    assert_two_width_calls(tmp_path, text, flag)


@pytest.mark.parametrize(
    ("statement", "expanded"),
    [
        ("!$ width = width + 1", True),
        ("!$ call synchronize()", False),
        ("!$ call co_sum(width)", False),
    ],
)
def test_bound_checks_synchronization_in_openmp_only_lines(statement, expanded):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              width = 1
              {statement}
            end function
            subroutine synchronize()
              !$omp barrier
            end subroutine
            """),
    )
    if expanded:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize(
    "effect", ["print *, 4", "stop", "error stop", "flush(6)"]
)
def test_bound_cannot_repeat_input_output_or_stop_through_calls(effect):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              call report()
              width = 4
            end function
            subroutine report()
              if (nmod == 0) {effect}
            end subroutine
            """),
    )
    assert_refused(source, CALLING)


DISPATCH = RESIDENT / "private_arrays/dispatch.f90"


def write_imported_bound(bound="width()", use="use expose"):
    """Write a loop whose bound reaches the imported interface of stable."""
    return write_counted_loop(
        bound,
        "u(i,j) = line(i) * line(i)",
        routine=dedent(f"""\
            integer function width()
              {use}
              width = stable(1)
            end function
            integer function wrapped()
              wrapped = width()
            end function
            """),
    )


@pytest.mark.parametrize(
    ("bound", "use", "continued"),
    [
        ("width()", "use expose", False),
        ("width()", "use expose, only: stable", False),
        ("width()", "use expose", True),
        ("wrapped()", "use expose", False),
    ],
    ids=["plain", "only", "continued", "helper"],
)
@pytest.mark.parametrize("openmp", [False, True], ids=["serial", "openmp"])
def test_bound_keeps_call_count_for_imported_openmp_interface(
    tmp_path, bound, use, continued, openmp
):
    interface = DISPATCH.read_text()
    if continued:
        interface = interface.replace(
            "declare variant",
            dedent("""\
                declare &
                !$omp& variant"""),
        )
    source = interface + write_imported_bound(bound, use)
    text, records = expand_private_arrays(source, ["lines::smooth"])

    assert text == source
    assert records[0].get("reason") == CALLING

    flags = ["-fopenmp"] if openmp else []

    def count_calls(directory, program):
        printed = run_fortran_program(
            tmp_path / directory,
            [program],
            ["-std=f2018", "-O0", "-fcheck=bounds", *flags],
            main=RESIDENT / "private_arrays/count_calls.f90",
        )
        return int(printed)

    if not openmp:
        assert count_calls("serial", text) == 0
        return

    version = subprocess.check_output(
        [require_fortran(), "-dumpversion"], text=True
    )
    major = int(version.split(".")[0])
    if major < 12:
        pytest.skip("GNU Fortran 11 rejects OpenMP DECLARE VARIANT")

    # GNU Fortran 12–14 accept the directive but can call stable directly.
    expected = count_calls("original", source) if major < 15 else 2
    assert expected in (0, 2)
    assert count_calls("transformed", text) == expected


def test_bound_requires_known_dispatch_through_imported_interface():
    interface = DISPATCH.read_text().replace(
        "variant(counting)", "variant(missing)"
    )
    source = write_imported_bound()
    text, records = expand_private_arrays(
        source, ["lines::smooth"], [interface]
    )
    assert text == source
    assert records[0].get("reason") == CALLING

    stable = re.sub(r"!\$omp declare variant.*", "", interface)
    _, records = expand_private_arrays(source, ["lines::smooth"], [stable])
    assert records[0].get("expanded")


@pytest.mark.parametrize(
    "routine",
    [
        dedent("""\
            integer function width()
              logical :: flag
              call ieee_get_flag(ieee_overflow, flag)
              width = merge(2, 1, flag)
            end function
            """),
        dedent("""\
            integer function width()
              integer :: work(calc(1))
              width = size(work)
            end function
            pure integer function calc(m)
              integer, intent(in) :: m
              logical :: flag
              call ieee_get_flag(ieee_overflow, flag)
              calc = merge(m + 1, m, flag)
            end function
            """),
    ],
    ids=["direct", "specification"],
)
@pytest.mark.parametrize("renamed", [False, True])
def test_bound_observes_overflow_between_columns(tmp_path, routine, renamed):
    use = "use, intrinsic :: ieee_exceptions"
    if renamed:
        use += ", read_flag => ieee_get_flag"
        routine = routine.replace("ieee_get_flag", "read_flag")

    source = write_counted_loop(
        "width()", "u(i,j) = line(i) * line(i)", routine=routine
    ).replace(
        "module lines",
        dedent(f"""\
            module lines
            {use}"""),
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])
    printed = run_fortran_program(
        tmp_path / "overflow",
        [text],
        ["-std=f2018", "-O0", "-fcheck=bounds"],
        main=RESIDENT / "private_arrays/overflow.f90",
    )
    assert list(map(float, printed.split())) == [3, 9]
    assert text == source
    assert records[0].get("reason") == CALLING


@pytest.mark.parametrize("bound", ["width()", "wrapped()"])
def test_implied_do_bound_increments_counter_once_per_column(tmp_path, bound):
    source = write_counted_loop(
        bound,
        "u(i,j) = line(i) * line(i)",
        routine=dedent("""\
            integer function wrapped()
              wrapped = width()
            end function
            integer function width()
              integer :: i, y(1)
              y = [(i, i=1,counted(1))]
              width = y(1)
            end function
            integer function counted(n)
              integer, intent(in) :: n
              nmod = nmod + 1
              counted = n
            end function
            """),
    )
    text, records = expand_private_arrays(source, ["lines::smooth"])
    printed = run_fortran_program(
        tmp_path / "implied_do",
        [text],
        ["-std=f2018", "-O0", "-fcheck=bounds"],
        main=RESIDENT / "private_arrays/implied_do.f90",
    )
    assert list(map(float, printed.split())) == [2, 9, 3]
    assert text == source
    assert records[0].get("reason") == CALLING


@pytest.mark.parametrize("limit", ["stable(1)", "missing(1)"])
def test_implied_do_control_requires_known_function(limit):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              integer, external :: missing
              integer :: i, y(1)
              y = [(i, i=1,{limit})]
              width = y(1)
            end function
            integer function stable(n)
              integer, intent(in) :: n
              stable = n
            end function
            """),
    )
    if limit == "stable(1)":
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize(
    ("expression", "expanded"), [("m+1", True), ("read_width(m)", False)]
)
def test_bound_requires_known_specification_function(expression, expanded):
    source = write_counted_loop(
        "width()",
        "",
        routine=dedent(f"""\
            integer function width()
              integer :: work(calc(1))
              width = size(work)
            end function
            pure integer function calc(m)
              integer, intent(in) :: m
              interface
                pure integer function read_width(n)
                  integer, intent(in) :: n
                end function
              end interface
              calc = {expression}
            end function
            """),
    )

    if expanded:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize("bound", ["width()", "wrapped()"])
@pytest.mark.parametrize(
    "effect",
    [
        "call random_number(r)",
        "call random_seed()",
        "call random_init(.true., .false.)",
        'call execute_command_line("true")',
        "call cpu_time(r)",
        "call system_clock(count)",
        "call date_and_time(values=values)",
        "call ieee_get_flag(ieee_overflow, flag)",
        "call ieee_get_halting_mode(ieee_invalid, flag)",
        "call ieee_get_modes(modes)",
        "call ieee_get_rounding_mode(rounding)",
        "call ieee_get_status(state)",
        "call ieee_get_underflow_mode(flag)",
        "call ieee_set_flag(ieee_invalid, .false.)",
        "call ieee_set_halting_mode(ieee_invalid, .false.)",
        dedent("""\
            call ieee_get_modes(modes)
            call ieee_set_modes(modes)"""),
        "call ieee_set_rounding_mode(ieee_nearest)",
        dedent("""\
            call ieee_get_status(state)
            call ieee_set_status(state)"""),
        "call ieee_set_underflow_mode(.true.)",
    ],
)
def test_bound_cannot_repeat_intrinsic_with_external_state(bound, effect):
    source = write_counted_loop(
        bound,
        "",
        routine=dedent(f"""\
            integer function width()
              use, intrinsic :: ieee_arithmetic
              logical :: flag
              type(ieee_round_type) :: rounding
              type(ieee_modes_type) :: modes
              type(ieee_status_type) :: state
              real :: r
              integer :: count, values(8)
              {effect}
              width = 4
            end function
            integer function wrapped()
              wrapped = width()
            end function
            """),
    )
    assert_refused(source, CALLING)


def test_preparation_reports_why_random_bound_stays_in_original_loop(tmp_path):
    source = write_line_source(loop="1, pick(2)").replace(
        "end module",
        dedent("""\
                integer function pick(lo)
                  integer, intent(in) :: lo
                  real :: r
                  call random_number(r)
                  pick = lo + int(4 * r)
                end function
                end module"""),
    )
    result, texts = prepare_sources(
        tmp_path, {"lines.f90": source}, ("lines::smooth",)
    )
    (record,) = result["private_arrays"]
    assert record["reason"] == CALLING
    text = texts["lines.f90"]
    assert text.count("pick(2)") == 1
    assert "do j = 1, pick(2)  !$fort private(i, j, line)" in text


@pytest.mark.parametrize(
    ("statement", "expanded"), [("s = 0", True), ("k = 2", False)]
)
def test_internal_function_of_bound_must_read_no_change(statement, expanded):
    source = write_counted_loop(
        "width()",
        statement,
        more="integer :: k\n",
        first="k = n\n",
        internal=True,
        routine=dedent("""\
            integer function width()
              width = k
            end function
            """),
    )
    if expanded:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, CALLING)


@pytest.mark.parametrize(
    ("statement", "value", "reason"),
    [
        ("s = 0", "nmod", None),
        ("k = 2", "size", CHANGING),
        ("call reset()", "size", None),
        ("call reset()", "nmod", CALLING),
    ],
)
def test_bound_function_must_read_no_change(statement, value, reason):
    source = write_counted_loop(
        "width(k)",
        statement,
        more="integer :: k\n",
        first="k = n\n",
        routine=dedent(f"""\
            integer function width(size)
              integer, intent(in) :: size
              width = {value}
            end function
            subroutine reset()
              nmod = 2
            end subroutine
            """),
    )
    if reason is None:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
    else:
        assert_refused(source, reason)


@pytest.mark.parametrize(
    ("effect", "expanded"),
    [("call log_step()", True), ("k = k + 1", False), ("!$ k = k + 1", False)],
)
def test_prepare_follows_calls_across_sources_without_assumptions(
    tmp_path, effect, expanded
):
    sizes_text = dedent(f"""\
        module sizes
          integer :: k = 4
        contains
          subroutine report()
            {effect}
          end subroutine
        end module
        """)
    lines_text = dedent("""\
        module lines
          use sizes, only: width => k, report
          implicit none
        contains
          subroutine smooth(u, n, m)
            integer, intent(in) :: n, m
            real, intent(inout) :: u(0:n, m)
            real :: line(0:n)
            integer :: i, j
            !$omp parallel do private(i, j, line)
            do j = 1, m
              do i = 1, width
                line(i) = u(i, j)
                call report()
              end do
            end do
            !$omp end parallel do
          end subroutine
        end module
        """)
    result, _ = prepare_sources(
        tmp_path,
        {"sizes.f90": sizes_text, "lines.f90": lines_text},
        ("lines::smooth",),
        outside_code=("log_step",),
    )
    (record,) = result["private_arrays"]
    assert record["array"] == "line"
    assert record.get("expanded", False) == expanded


def test_unknown_function_may_change_bound_handed_by_associate_name():
    source = write_counted_loop(
        "k",
        dedent("""\
            associate (length => k)
              s = missing(arg=length)
            end associate"""),
        more=dedent("""\
            integer :: k
            interface
              real function missing(arg)
                integer :: arg
              end function
            end interface
            """),
        first="k = 1\n",
    )
    assert_refused(source, CHANGING)


def test_call_may_change_variable_that_associate_bound_names():
    source = write_counted_loop(
        "length",
        "call bump()",
        first="associate (length => nmod)\n",
        routine=dedent("""\
            subroutine bump()
              nmod = nmod + 1
            end subroutine
            """),
        after="end associate\n",
    )
    assert_refused(source, CHANGING)


def test_intrinsic_bound_stays_allowed_when_loop_changes_module_variable():
    source = write_counted_loop("min(n, size(u, 1))", "nmod = 1")
    _, records = expand_private_arrays(source, ["lines::smooth"])
    assert records[0].get("expanded")


def test_bound_function_must_leave_actual_argument_unchanged():
    source = write_counted_loop(
        "width(k)",
        "",
        more="integer :: k\n",
        first="k = 1\n",
        routine=dedent("""\
            integer function width(size)
              integer, intent(inout) :: size
              size = size + 1
              width = size
            end function
            """),
    )
    assert_refused(source, CALLING)


@pytest.mark.parametrize("statement", ["k = k + 1", "call bump(k)"])
@pytest.mark.parametrize("block", [False, True])
def test_loop_changes_implicit_or_block_bound(statement, block):
    source = write_counted_loop(
        "k",
        statement,
        first=dedent("""\
            block
            integer :: k
            k = 1
            """)
        if block
        else "k = 1\n",
        after="end block\n" if block else "",
        routine=dedent("""\
            subroutine bump(x)
              integer :: x
              x = x + 1
            end subroutine
            """),
    )
    if not block:
        source = source.replace("implicit none", "")

    assert_refused(source, CHANGING)


@pytest.mark.parametrize(
    ("statement", "effect", "changes_bound"),
    [
        ("!$ call bump()", "nmod = 2", True),
        ("call bump()", "!$ nmod = 2", True),
        ("!$ call bump()", "other = 2", False),
    ],
)
def test_loop_follows_openmp_only_changes(statement, effect, changes_bound):
    source = write_counted_loop(
        "nmod",
        statement,
        first="nmod = 1\n",
        routine=dedent(f"""\
            subroutine bump()
              integer :: other
              {effect}
            end subroutine
            """),
    )
    if changes_bound:
        assert_refused(source, CHANGING)
    else:
        _, records = expand_private_arrays(source, ["lines::smooth"])
        assert records[0].get("expanded")
