"""A private array of run-time size gets elements for each iteration of the loops it is private to."""

import json
import re
from pathlib import Path

import pytest

from compiler.resident.private_arrays import expand_private_arrays
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran

# A procedure as the preparation leaves it: the loop's OpenMP directive is the comment at the end of its DO statement.
LINE = """module lines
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
"""
BODY = """  line = u(:, j)
  do i = 1, n - 1
    u(i, j) = 0.5 * (line(i-1) + line(i+1))
  end do"""


def line(
    body=BODY,
    *,
    bounds="0:n",
    loop="1, m",
    more="",
    first="",
    private="",
    after="",
):
    return LINE.format(
        body=body,
        bounds=bounds,
        loop=loop,
        more=more,
        first=first,
        private=private,
        after=after,
    )


def test_the_array_gets_a_dimension_for_the_loop_and_its_statements_get_the_loop_each_for_itself():
    text, records = expand_private_arrays(line(), ["lines::smooth"])
    assert records == [
        {
            "procedure": "lines::smooth",
            "array": "line",
            "line": 11,
            "expanded": True,
            "loops": 1,
        }
    ]
    assert "REAL, allocatable :: line(:, :)\n" in text
    assert "integer :: fort_prv1_1\n" in text
    # It is allocated around the loop, for the loop's iterations, and no longer named as private.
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
    # A directive may name the array for a loop that never touches it: that loop stays as it is.
    idle = "do j = 1, m  !$fort private(i, j, line)\n  u(0, j) = 0\nend do\n"
    text, records = expand_private_arrays(line(after=idle), ["lines::smooth"])
    assert len(records) == 1
    assert text.count("allocate(line(") == 1
    assert idle in text
    # Nothing of it for a procedure that is not selected, nor for an array of constant size.
    assert expand_private_arrays(line(), ["lines::other"]) == (line(), [])
    assert expand_private_arrays(line(bounds="0:8"), ["lines::smooth"]) == (
        line(bounds="0:8"),
        [],
    )


def test_two_loops_that_stand_directly_in_one_another_both_carry_the_array():
    body = """  do i = 1, n - 1
    line(0) = u(i, j)
    u(i, j) = line(0) + size(line) + ubound(line, 1)
  end do"""
    text, records = expand_private_arrays(line(body), ["lines::smooth"])
    assert records[0]["loops"] == 2
    assert "REAL, allocatable :: line(:, :, :)\n" in text
    assert "allocate(line(0:n, 1:m, 1:n - 1))\n" in text
    # The bounds of its own dimension are what they were.
    assert (
        "    u(i, j) = line(0, j, i) + size(line, 1) + ubound(line, 1)\n"
        in text
    )
    # One statement gives the element its value and the next reads it. The element is the iteration's own, so
    # each statement gets the two loops.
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


def test_a_logical_array_is_kept_as_ones_and_zeros():
    body = """  on = u(:, j) > 0
  if (j == 1) on(0:1) = .false.
  do i = 1, n - 1
    if (on(i) .and. .not. on(i-1)) u(i, j) = 0
    on(i) = on(i+1)
  end do"""
    text, records = expand_private_arrays(
        line(body, more="logical :: on(0:n)\n", private=", on"),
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
        "  if (j == 1) then\n    do fort_prv2_1 = 0, 1\n      on(fort_prv2_1, j) = merge(1, 0, .FALSE.)\n"
        in text
    )
    assert (
        "    if ((on(i, j) /= 0) .and. .not. (on(i-1, j) /= 0)) u(i, j) = 0\n"
        in text
    )
    assert "    on(i, j) = merge(1, 0, (on(i+1, j) /= 0))\n" in text
    # A bit of each element is a value of each element.
    text, records = expand_private_arrays(
        line(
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
                "after": "contains\nsubroutine inner()\nline = 0\nend subroutine\n",
            },
            "internal procedure",
        ),
        ({"more": "real :: other(size(line))\n"}, "another declaration"),
        ({"body": "  m = m\n" + BODY}, "bounds of a loop"),
    ],
)
def test_an_array_that_is_more_than_an_iterations_own_stays_as_it_is(
    changes, reason
):
    source = line(**changes)
    text, records = expand_private_arrays(source, ["lines::smooth"])
    if reason is None:
        # Leaving the loop early is no reason: the statements only stay together in it.
        assert records[0]["expanded"]
        assert text.count("do j = 1, m  !$fort private(i, j)") == 1
        return
    assert text == source
    assert [
        (record["array"], reason in record["reason"]) for record in records
    ] == [("line", True)]


def test_a_logical_array_that_is_used_as_a_whole_stays_and_the_others_do_not():
    body = """  on = u(:, j) > 0
  line = u(:, j)
  if (any(on)) u(1, j) = line(1)"""
    text, records = expand_private_arrays(
        line(body, more="logical :: on(0:n)\n", private=", on"),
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


def test_bounds_that_may_change_are_taken_when_the_procedure_starts():
    text, _records = expand_private_arrays(
        line(bounds="0:nmod", first="call resize()\n"), ["lines::smooth"]
    )
    # The array was declared with the value the module's variable had then.
    assert "integer :: fort_prvb1\n" in text
    assert (
        "fort_prvb1 = nmod\ncall resize()\nallocate(line(0:fort_prvb1, 1:m))\n"
        in text
    )


def test_statements_stay_in_one_run_of_the_loop_where_one_needs_what_another_leaves():
    # A scalar carries a value from the second statement to the third.
    body = """  line = u(:, j)
  s = line(0)
  do i = 1, n - 1
    u(i, j) = line(i) - s
  end do"""
    text, _records = expand_private_arrays(line(body), ["lines::smooth"])
    assert text.count("do j = 1, m  !$fort private(i, j)") == 2
    assert (
        "end do\ndo j = 1, m  !$fort private(i, j)\n  s = line(0, j)\n  do i = 1, n - 1\n"
        in text
    )
    # The array that is assigned belongs to another iteration than the one that reads it.
    body = """  line = u(:, j)
  do i = 1, n - 1
    u(i, m + 1 - j) = line(i)
  end do"""
    text, _records = expand_private_arrays(line(body), ["lines::smooth"])
    assert text.count("do j = 1, m  !$fort private(i, j)") == 1
    # A procedure may do anything.
    body = """  line = u(:, j)
  call other(u, j)"""
    text, _records = expand_private_arrays(line(body), ["lines::smooth"])
    assert text.count("do j = 1, m  !$fort private(i, j)") == 1


def test_a_statement_alone_under_a_condition_the_loops_leave_alone_takes_it_outside_them():
    body = """  line = u(:, j)
  if (n > 3) line(0:1) = 0
  if (present(w)) line = line * w(:, j)
  if (j > 3) line(1:2) = 1
  do i = 1, n - 1
    u(i, j) = line(i)
  end do"""
    source = (
        line(body)
        .replace("subroutine smooth(u, n, m)", "subroutine smooth(u, n, m, w)")
        .replace(
            "real :: s\n",
            "real :: s\nreal, intent(in), optional :: w(0:n, m)\n",
        )
    )
    text, _records = expand_private_arrays(source, ["lines::smooth"])
    # A scalar the loops give no value, and whether an optional argument is there, are known before the loops.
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
        "do j = 1, m  !$fort private(i, j)\n  if (j > 3) then\n    do fort_prv4_1 = 1, 2\n"
        in text
    )


ROWS = """module lines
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
"""


def rows(mask="u(j, :, k)", last="size(line)"):
    return expand_private_arrays(
        ROWS.format(mask=mask, last=last), ["lines::rows"]
    )[0]


def test_an_array_filled_from_a_section_of_another_is_laid_out_like_that_one():
    text = rows()
    # The loops' dimensions stand where the section has their variables, around the array's own.
    assert (
        "allocate(line(1:m, 0:ubound(u,2), 1:l))\nallocate(on(1:m, 0:ubound(u,2), 1:l))\n"
        in text
    )
    assert (
        """    do fort_prv1_1 = lbound(line,2), ubound(line,2)
      line(j, fort_prv1_1, k) = u(j, fort_prv1_1 - (lbound(line,2)) + (lbound(u,2)), k)
    end do
"""
        in text
    )
    # An inquiry about the array's own dimension asks about the place it has now.
    assert (
        """    do i = lbound(line, 2) + 1, size(line, 2) - 2
      if ((on(j, i, k) /= 0)) u(j, i, k) = 0.5 * (line(j, i-1, k) + line(j, i+1, k))
    end do
"""
        in text
    )
    # A section that does not name every loop's variable says nothing of a layout: the other one decides.
    assert "allocate(on(1:m, 0:ubound(u,2), 1:l))\n" in rows(mask="v(:, j)")
    assert (
        "on(j, fort_prv2_1, k) = merge(1, 0, v(fort_prv2_1 - (lbound(on,2)) + (lbound(v,1)), j) > 0)"
        in rows(mask="v(:, j)")
    )


def test_the_loops_dimensions_follow_the_arrays_own_where_no_one_layout_is_named():
    # Two sections that disagree, and an inquiry whose dimension is no number.
    for text in (rows(mask="w(k, :, j)"), rows(last="ubound(line, dim=1)")):
        assert (
            "allocate(line(0:ubound(u,2), 1:l, 1:m))\nallocate(on(0:ubound(u,2), 1:l, 1:m))\n"
            in text
        )
        assert (
            "line(fort_prv1_1, k, j) = u(j, fort_prv1_1 - (lbound(line,1)) + (lbound(u,2)), k)"
            in text
        )
        assert "u(j, i, k) = 0.5 * (line(i-1, k, j) + line(i+1, k, j))" in text


FILTER = """module filters
implicit none
integer, parameter :: knd = 8
contains
subroutine smooth(u, flag, dir)
real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
integer, dimension(-2:,-2:,-2:), intent(in) :: flag
integer, intent(in) :: dir
real(knd), parameter :: w(-1:1) = [0.25_knd, 0.5_knd, 0.25_knd]
real(knd) :: s
integer :: i, j, k, ii, n1, n2, n3
real(knd) :: tmp(-2:ubound(u,dir))
n1 = ubound(u,1) - 3
n2 = ubound(u,2) - 3
n3 = ubound(u,3) - 3
if (dir == 1) then
  !$omp parallel do private(i, j, k, ii, s, tmp)
  do k = 1, n3
    do j = 1, n2
      tmp = u(:,j,k)
      do i = 1, n1
        if (flag(i,j,k) == 0) then
          s = 0
          do ii = i-1, i+1
            s = s + w(ii-i) * tmp(ii)
          end do
          u(i,j,k) = s
        end if
      end do
    end do
  end do
  !$omp end parallel do
else
  !$omp parallel do private(i, j, k, ii, s, tmp)
  do k = 1, n3
    do i = 1, n1
      tmp = u(i,:,k)
      do j = 1, n2
        if (flag(i,j,k) == 0) then
          s = 0
          do ii = j-1, j+1
            s = s + w(ii-j) * tmp(ii)
          end do
          u(i,j,k) = s
        end if
      end do
    end do
  end do
  !$omp end parallel do
end if
end subroutine
end module
"""


def test_a_filter_with_a_line_buffer_becomes_entries_whose_loops_all_run_at_once(
    tmp_path,
):
    source = tmp_path / "filters.f90"
    source.write_text(FILTER)
    result = prepare(
        ResidentProject((source,), Selection(("filters::smooth",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert [
        (record["array"], record["expanded"], record["loops"])
        for record in result["private_arrays"]
    ] == [
        ("tmp", True, 2),
        ("tmp", True, 2),
    ]
    # The copy of the lines and the filtering are nests of their own, and none stays on the host.
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (4, [])
    plans = [
        json.loads((Path(entry) / "compiler-report.json").read_text())[
            "execution_plan"
        ]
        for entry in result["entries"]
    ]
    schedules = [
        names.split(",")
        for plan in plans
        for names in re.findall(r"schedule fastest-first \[(.*?)\]", plan)
    ]
    assert [len(names) for names in schedules] == [3, 3, 3, 3]
    # Each branch allocates the buffer for its own loops; the domain lends both.
    assert result["temporaries"] == [
        {"procedure": "filters::smooth", "name": "tmp"}
    ]
    assert result["audit"] == []
    text = (tmp_path / "prepared/sources/filters.f90").read_text()
    assert (
        text.count("call resident%work(")
        == text.count("call resident%work_done(tmp)")
        == 2
    )
    # The copy gives every element of the buffer a value, which the entry says: what reads it next needs no more.
    for entry in result["entries"]:
        assert not re.search(
            r"fort_effect_\w*_tmp\.flags \|= FORT_SCOPE_WRITE_ALL;",
            (Path(entry) / "shared_entry.cu").read_text(),
        )


# The same work with the line handed to an internal procedure, and with a LOGICAL buffer beside the REAL one.
EXCHANGE = """module exchange
implicit none
integer, parameter :: knd = 8
integer :: btype(6) = [1, 0, 0, 1, 0, 0]
contains
subroutine smooth(u, flag, dir)
real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
integer, dimension(-2:,-2:,-2:), intent(in) :: flag
integer, intent(in) :: dir
real(knd), parameter :: w1 = 9._knd/32, w3 = -1._knd/32
integer :: i, j, k, n(3)
logical :: open_lo, open_hi
real(knd) :: tmp(-2:ubound(u,dir))
logical :: act(-2:ubound(u,dir))
n = ubound(u) - 3
open_lo = btype(2*dir-1) == 1
open_hi = btype(2*dir) == 1
if (dir == 1) then
  !$omp parallel do private(i, j, k, tmp, act)
  do k = 1, n(3)
    do j = 1, n(2)
      tmp = u(:,j,k)
      act = flag(:,j,k) <= 0
      call line(u(:,j,k), tmp, act)
    end do
  end do
  !$omp end parallel do
else
  !$omp parallel do private(i, j, k, tmp, act)
  do k = 1, n(3)
    do i = 1, n(1)
      tmp = u(i,:,k)
      act = flag(i,:,k) <= 0
      call line(u(i,:,k), tmp, act)
    end do
  end do
  !$omp end parallel do
end if
contains
  subroutine line(new, tmp, act)
    real(knd), intent(inout) :: new(-2:)
    real(knd), intent(in) :: tmp(-2:)
    logical, intent(inout) :: act(-2:)
    integer :: m
    real(knd) :: d
    if (.not. open_lo) act(-2:0) = .false.
    if (.not. open_hi) act(n(dir)+1:) = .false.
    do m = 1, n(dir)
      if (.not. act(m)) cycle
      d = 0
      if (act(m-1)) then
        d = d + w1 * (tmp(m-1) - tmp(m))
        if (act(m-2) .and. act(m-3)) d = d + w3 * (tmp(m-3) - tmp(m))
      end if
      if (act(m+1)) then
        d = d + w1 * (tmp(m+1) - tmp(m))
        if (act(m+2) .and. act(m+3)) d = d + w3 * (tmp(m+3) - tmp(m))
      end if
      new(m) = tmp(m) + d
    end do
  end subroutine line
end subroutine
end module
"""


def test_a_line_handed_to_an_internal_procedure_is_filtered_by_entries_too(
    tmp_path,
):
    source = tmp_path / "exchange.f90"
    source.write_text(EXCHANGE)
    selection = Selection(("exchange::smooth",), inline=("*::smooth::line",))
    result = prepare(
        ResidentProject((source,), selection),
        tmp_path / "prepared",
        fortran=required_fortran(),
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
        {"procedure": "exchange::smooth", "name": "act"},
        {"procedure": "exchange::smooth", "name": "tmp"},
    ]
    text = (tmp_path / "prepared/sources/exchange.f90").read_text()
    assert "INTEGER, POINTER, CONTIGUOUS :: act(:, :, :)\n" in text
    # The copies and the filtering run all their loops at once, and so do the two that close a line at a
    # boundary of the field: their conditions are those of the whole call, and stand outside the loops.
    plans = [
        json.loads((Path(entry) / "compiler-report.json").read_text())[
            "execution_plan"
        ]
        for entry in result["entries"]
    ]
    schedules = [
        len(names.split(","))
        for plan in plans
        for names in re.findall(r"schedule fastest-first \[(.*?)\]", plan)
    ]
    assert schedules == [3] * 10
