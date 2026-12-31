"""
Nests that only accumulate scalars are rewritten into nests that store
partial results.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.resident.configure import configure_sources
from compiler.resident.directives import expand_directives
from compiler.resident.reductions import DIRECT, FINAL, SLOTS, lower_reductions
from compiler.source_analysis.editing import rename_in_lines
from compiler.source_analysis.segments import parse_license, write_license_line
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    prepare_sources,
    read_routine_text,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = (RESIDENT / "reduction_rewrite/measures.f90").read_text()
LICENSED = SOURCE.replace("@LICENSE@", "!$fort reduction(+: amount)")
UNLICENSED = SOURCE.replace("    @LICENSE@\n", "")


def test_openmp_reduction_clause_becomes_statement_about_order():
    assert parse_license(
        "parallel do private(i, J) reduction(max:Top) reduction(+ : a,b) schedule(static)"
    ) == (
        {"top": "max", "a": "+", "b": "+"},
        {"i", "j"},
    )
    assert write_license_line(
        "parallel do private(i,j) reduction(max:top) reduction(+:a,b)"
    ) == ("!$fort reduction(max: top) reduction(+: a, b) private(i, j)")

    # A directive without a reduction clause says nothing about any order.
    assert (
        write_license_line("parallel do private(i,j) schedule(guided,5)")
        is None
    )

    # Clause names inside expressions do not declare private variables.
    assert parse_license("parallel do if(private(t)) private(i)") == ({}, {"i"})

    # FIRSTPRIVATE and LASTPRIVATE variables keep their values across the loop's
    # boundaries: they are not private.
    assert parse_license(
        "parallel do firstprivate(a) lastprivate(b) private(c)"
    ) == ({}, {"c"})


def test_reduction_marker_reaches_loop_across_ordinary_comments():
    source = SOURCE.replace(
        "@LICENSE@",
        dedent("""\
        !$fort reduction(+: amount)
        ! Sum terms in any order."""),
    )
    _, records = lower_reductions(source, ["measures::total"])
    (total,) = records
    assert "tag" in total


def test_renamed_variable_keeps_its_name_in_character_literals_comments_and_fields():
    assert rename_in_lines(
        [
            "  print *, 'i = ', i, \"i\", a%i ! i\n",
            "  x = 'it''s i' // trim(i)\n",
        ],
        {"i": "k"},
    ) == [
        "  print *, 'i = ', k, \"i\", a%i ! i\n",
        "  x = 'it''s i' // trim(k)\n",
    ]


def test_nest_that_only_accumulates_gets_partial_results_fold_and_its_original():
    text, records = lower_reductions(LICENSED, ["measures::*"])
    limits, total = records
    assert "tag" in limits
    assert "tag" in total
    assert (limits["routine"], limits["line"], limits["variables"]) == (
        "measures::limits",
        17,
        ["cells", "fastest", "nan"],
    )
    assert limits["tag"] == "fort_red1_"
    assert total["tag"] == "fort_red2_"
    body = read_routine_text(text, "limits")

    # The routine declares what the rewritten nests need after its own
    # declarations, and asks a directive whether the values are on the device:
    # nothing else in it names the domain.
    assert body.index("real(knd) :: p\n") < body.index(
        "logical, parameter :: fort_red1_compiled = .true."
    )
    assert (
        """\
    fort_red1_now = .false.
    !$fort active(fort_red1_now)
"""
        in body
    )
    assert "resident" not in body
    assert (
        f"REAL(KIND = knd), save, target :: fort_red1_p1({SLOTS}), fort_red1_q1({FINAL})"
        in body
    )

    # A logical is accumulated in one byte and stored as an integer; an integer
    # count stays one.
    assert "logical(1) :: fort_red1_a2\n" in body
    assert "integer, save, target :: fort_red1_p2(" in body

    # A short nest stores FINAL partial results directly; a long one stores
    # SLOTS and folds them once more.
    short, long = (
        body.index(f"if (fort_red1_total <= {DIRECT}) then"),
        body.index(f"fort_red1_used = min({SLOTS}, fort_red1_total)"),
    )
    assert (
        short
        < body.index(
            f"do fort_red1_t = fort_red1_slot, fort_red1_total, {FINAL}\n"
        )
        < long
    )
    assert long < body.index(
        f"do fort_red1_t = fort_red1_slot, fort_red1_total, {SLOTS}\n"
    )
    assert long < body.index(
        f"do fort_red1_t = fort_red1_slot, fort_red1_used, {FINAL}\n"
    )
    assert (
        "fort_red1_a1 = max(fort_red1_a1, fort_red1_p1(fort_red1_t))\n" in body
    )

    # Each slot takes every stride-th iteration, with the loop variables
    # computed from its position.
    assert (
        "fort_red1_v_i = fort_red1_l3 + mod(fort_red1_o, fort_red1_n3) * fort_red1_s3\n"
        in body
    )
    assert (
        "fort_red1_n3 = max(0, ((nx) - fort_red1_l3 + fort_red1_s3) / fort_red1_s3)\n"
        in body
    )
    assert "fort_red1_s3 = 2\n" in body

    # The body is the original one, on copies of what it assigns; its comment
    # stays.
    assert (
        body.count("""\
          fort_red1_v_p = abs(u(fort_red1_v_i,fort_red1_v_j,fort_red1_v_k)) / dx   ! speed over spacing
          fort_red1_a1 = max(fort_red1_a1, fort_red1_v_p)
          if (fort_red1_v_p /= fort_red1_v_p) fort_red1_a2 = .true.
          if (fort_red1_v_p > 1) fort_red1_a3 = fort_red1_a3 + 1
""")
        == 2
    )

    # A maximum starts from minus infinity, so that it is the same maximum
    # whatever the values are.
    assert (
        "fort_red1_i1 = fort_red_ieee_value(fastest, fort_red_negative_inf)\n"
        in body
    )

    # The host folds what came back and leaves the loop variables as a completed
    # DO would.
    fold = body.index(
        "!$fort observe(fort_red1_q1, fort_red1_q2, fort_red1_q3) if(fort_red1_on)"
    )
    assert fold < body.index(
        "fastest = max(fastest, fort_red1_q1(fort_red1_slot))"
    )
    assert "if (fort_red1_q2(fort_red1_slot) /= 0) nan = .true.\n" in body
    assert "cells = cells + fort_red1_q3(fort_red1_slot)\n" in body
    assert (
        "      i = fort_red1_l3 + fort_red1_n3 * fort_red1_s3\n" in body[fold:]
    )

    # The original nest follows for the other case: host code like a nest that
    # does not compile, which the preparation finds by its mark.
    rest = body[body.index("    else\n", fold) :]
    assert rest.startswith("""\
    else
    do k = 1, nz
      ! fort_red1_original
""")
    assert "          fastest = max(fastest, p)\n" in rest


def test_single_loop_and_function_result_take_short_form():
    text, records = lower_reductions(LICENSED, ["measures::total"])
    (record,) = records
    assert "tag" in record
    assert (record["routine"], record["variables"]) == (
        "measures::total",
        ["amount"],
    )
    body = read_routine_text(text, "total")
    assert (
        "fort_red1_v_q = fort_red1_l1 + (fort_red1_t - 1) * fort_red1_s1\n"
        in body
    )
    assert "fort_red1_a1 = fort_red1_a1 + mass(fort_red1_v_q)\n" in body
    assert "amount = amount + fort_red1_q1(fort_red1_slot)\n" in body

    # The line that stated the order is used up, and other routines are left
    # alone.
    assert "!$fort reduction" not in text
    assert read_routine_text(text, "limits") == read_routine_text(
        LICENSED, "limits"
    )

    # What is left expands like any source with residency directives.
    expanded, directives = expand_directives(text)
    assert [item["directive"] for item in directives] == [
        "active",
        "observe",
        "host",
    ]
    assert "fort_red1_now = resident%active" in expanded
    assert "!$fort" not in expanded


LISTED = (RESIDENT / "reduction_rewrite/listed.f90").read_text()


def test_loops_that_only_choose_array_run_every_sum_before_values_come_back():
    text, records = lower_reductions(LISTED, ["walls::through", "walls::whole"])
    assert [
        (
            record["routine"],
            record.get("variables"),
            record.get("listed", False),
        )
        for record in records
    ] == [
        ("walls::through", ["total"], True),
        ("walls::whole", ["total"], False),
    ]
    through = read_routine_text(text, "through")

    # Each element of faces has a list of its own: the host goes from list to
    # list, and the sum over one list is what the device takes, once for each.
    # The loops are written three times: they count the lists, they start the
    # sum of each, and after one trip for the values of all of them they add
    # each list's values.
    # The first and the last are host code that needs no **Host access**.
    loops = dedent("""\
        do j = 1, 2
              do i = 1, 6
        """)
    host_loops = dedent("""\
        do j = 1, 2
                !$fort host
              do i = 1, 6
                !$fort host
        """)
    assert (through.count(loops), through.count(host_loops)) == (1, 2)
    order = [
        "fort_red1_lists = fort_red1_list\n",
        "if (.not. allocated(fort_red1_q1)) allocate(fort_red1_q1(max(1, 256 * fort_red1_lists)))\n",
        "fort_red1_wide = -1\n",
        "fort_red1_n1 = max(0, ((SIZE(faces(i, j) % points)) - fort_red1_l1 + fort_red1_s1) / fort_red1_s1)\n",
        "fort_red1_wides(fort_red1_list) = fort_red1_wide\n",
        "fort_red1_a1 = fort_red1_a1 + faces(i, j)%points(fort_red1_v_k)%flux\n",
        # The values of a list stand behind those of the lists before it.
        "fort_red1_q1(fort_red1_base + fort_red1_slot) = fort_red1_a1\n",
        "if (fort_red1_on) fort_red1_base = fort_red1_base + fort_red1_last\n",
        "!$fort observe(fort_red1_q1) if(fort_red1_base > 0)\n",
        "fort_red1_wide = fort_red1_wides(fort_red1_list)\n",
        "total = total + fort_red1_q1(fort_red1_base + fort_red1_slot)\n",
        "!$fort publish if(fort_red1_wide /= 0)\n",
    ]
    assert [through.index(line) for line in order] == sorted(
        through.index(line) for line in order
    )
    assert through.count("!$fort observe") == 1
    assert "REAL(KIND = 8), allocatable, save :: fort_red1_q1(:)" in through
    assert "fort_red1_v_i" not in through

    # A larger table gets a larger array; the old one is released first.
    assert (
        """\
        !$fort release(fort_red1_q1)
        deallocate(fort_red1_q1)
"""
        in through
    )

    # Loops whose bounds the nest's own sum decides cannot be counted before it:
    # they stay around the nest.
    decided = LISTED.replace(
        dedent("""\
            do j = 1, 2
                  do i = 1, 6
                    do k = 1, size(faces(i, j)%points)"""),
        dedent("""\
            do j = 1, 2
                  do i = 1, int(total) + 1
                    do k = 1, size(faces(i, j)%points)"""),
    )
    text, records = lower_reductions(decided, ["walls::through"])
    assert "listed" not in records[0]
    assert "!$fort observe(fort_red1_q1) if(fort_red1_on)\n" in text

    # The loops over one array of two dimensions are one nest, as before.
    text, records = lower_reductions(LISTED, ["walls::through", "walls::whole"])
    whole = read_routine_text(text, "whole")
    assert (
        "do i = 1, size(plain, 2)"
        not in whole[
            : whole.rindex("else\n", 0, whole.index("! fort_red2_original"))
        ]
    )
    assert (
        "fort_red2_a1 = fort_red2_a1 + plain(fort_red2_v_k, fort_red2_v_i)\n"
        in whole
    )


def test_nests_that_follow_each_other_bring_their_values_back_together():
    twice = LICENSED.replace(
        """    do q = 1, size(mass)
      amount = amount + mass(q)
    end do
""",
        """    do q = 1, size(mass)
      amount = amount + mass(q)
    end do
    ! and once more, backwards
    !$fort reduction(+: amount)
    do q = size(mass), 1, -1
      amount = amount + mass(q)
    end do
""",
    )
    text, records = lower_reductions(twice, ["measures::total"])
    assert [record.get("tag") for record in records] == [
        "fort_red1_",
        "fort_red2_",
    ]
    body = read_routine_text(text, "total")

    # Both nests are started before the host asks for either result, and it asks
    # once.
    assert body.count("!$fort observe(") == 1
    observe = body.index(
        "!$fort observe(fort_red1_q1, fort_red2_q1) if(fort_red1_on .or. fort_red2_on)"
    )
    assert (
        body.index("fort_red2_a1 = fort_red2_a1 + mass(fort_red2_v_q)")
        < observe
    )
    first, second = (
        body.index(
            f"amount = amount + fort_red{number}_q1(fort_red{number}_slot)"
        )
        for number in (1, 2)
    )
    assert (
        observe
        < first
        < body.index("    ! and once more, backwards\n")
        < second
    )

    # A nest that reads what the one before it accumulates waits for that
    # result.
    chained = twice.replace(
        "do q = size(mass), 1, -1\n      amount = amount + mass(q)",
        "do q = size(mass), 1, -1\n      heavy = max(heavy, amount * mass(q))",
    ).replace(
        "    integer :: q\n    amount = 0",
        """\
    integer :: q
    real(knd) :: heavy
    amount = 0""",
    )
    text, records = lower_reductions(chained, ["measures::total"])
    assert [record.get("variables") for record in records] == [
        ["amount"],
        ["heavy"],
    ]
    assert text.count("!$fort observe(") == 2

    # So does one whose bounds read where the loop before it left its variable.
    bounded = twice.replace(
        "do q = size(mass), 1, -1\n      amount = amount + mass(q)",
        "do r = q - 1, 1, -1\n      amount = amount + mass(r)",
    ).replace(
        "    integer :: q\n    amount = 0",
        "    integer :: q, r\n    amount = 0",
    )
    assert (
        bounded.count(
            dedent("""\
                do r = q - 1, 1, -1
                      amount = amount + mass(r)
                """)
        )
        == 1
    )
    text, _records = lower_reductions(bounded, ["measures::total"])
    body = read_routine_text(text, "total")
    assert body.count("!$fort observe(") == 2
    assert body.index("    q = fort_red1_") < body.index("fort_red2_l1 = q - 1")


def test_sum_of_reals_is_rewritten_only_where_order_is_free():
    text, records = lower_reductions(
        UNLICENSED, ["measures::total", "measures::plain"]
    )
    assert text == UNLICENSED
    (record,) = records
    assert record["routine"] == "measures::total"
    assert "tag" not in record
    assert "reason" in record
    assert (
        "the sum amount depends on the order of its terms" in record["reason"]
    )

    # A nest that accumulates nothing is not mentioned at all.
    assert lower_reductions(UNLICENSED, ["measures::plain"]) == (UNLICENSED, [])

    # The description may leave the order of a routine's sums free.
    text, records = lower_reductions(
        UNLICENSED, ["measures::total"], unordered=["measures::total"]
    )
    (record,) = records
    assert "variables" in record
    assert record["variables"] == ["amount"]
    assert "fort_red1_a1 = fort_red1_a1 + " in text
    assert (
        lower_reductions(
            UNLICENSED, ["measures::total"], unordered=["measures::limits"]
        )[0]
        == UNLICENSED
    )


def test_temporary_that_what_follows_assigns_before_it_reads_it_is_nests_own():
    # p is named again after the nest, in a branch that assigns it first: no
    # value of the nest's reaches it.
    changed = UNLICENSED.replace(
        "  end subroutine limits",
        """\
    if (nx > 2) then
      p = 1
      fastest = fastest + p
    end if
  end subroutine limits""",
    )
    _text, records = lower_reductions(changed, ["measures::limits"])
    assert [record.get("reason") for record in records] == [None]
    assert records[0].get("variables")


def _write_cell_sum(temporary, following, directive=""):
    return dedent(f"""\
        module m
          implicit none
          type cell
            integer :: x = 0, y(4) = 0
          end type cell
          integer, allocatable :: a(:), idx(:)
          type(cell), allocatable :: p(:)
        contains
          subroutine work(n, s)
            integer, intent(in) :: n
            integer, intent(out) :: s
            integer :: i, {temporary}
            s = 0
            {temporary} = 1
            {directive}
            do i = 1, n
              {temporary} = idx(i)
              s = s + a({temporary})
            end do
            {following}
          end subroutine work
        end module m
        """)


@pytest.mark.parametrize(
    "following", ["p(k)%x = s", "p(1)%y(k) = s", "a(k) = s", "p(1)%x = k"]
)
def test_assignment_after_nest_reads_temporary_in_subscript_or_value(following):
    source = _write_cell_sum("k", following)
    text, (record,) = lower_reductions(source, ["m::*"])
    assert record.get("reason") == (
        "k is read after the nest and no private clause names it"
    )
    assert text == source


def test_component_name_after_nest_does_not_read_temporary():
    _, (record,) = lower_reductions(
        _write_cell_sum("x", "p(1)%x = s"), ["m::*"]
    )
    assert record.get("variables") == ["s"]


def test_private_clause_allows_rewrite_despite_later_subscript():
    source = _write_cell_sum(
        "k", "p(k)%x = s", "!$fort reduction(+: s) private(k)"
    )
    _, records = lower_reductions(source, ["m::*"])
    assert any(record.get("variables") == ["s"] for record in records)


class Change(NamedTuple):
    """
    A text of `UNLICENSED` to replace, its replacement, and why the nest of
    `limits` is then not rewritten.
    """

    old: str
    new: str
    reason: str


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        Change(
            "  end subroutine limits",
            """\
    if (nx > 2) fastest = fastest + p
    p = 1
  end subroutine limits""",
            "p is read after the nest and no private clause names it",
        ),
    ],
)
def test_temporary_stays_with_routine_if_one_path_reads_it_first_after_nest(
    old, new, reason
):
    text, records = lower_reductions(
        UNLICENSED.replace(old, new), ["measures::limits"]
    )
    assert [record.get("reason") for record in records] == [reason]


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        Change(
            "          if (p > 1) cells = cells + 1\n",
            """\
          if (p > 1) cells = cells + 1
          u(i,j,k) = 0
""",
            "an assignment to an array element or a field",
        ),
        Change(
            "          if (p > 1) cells = cells + 1\n",
            """\
          if (p > 1) cells = cells + 1
          call note(p)
""",
            "a statement other than assignments, IF and DO: Call_Stmt",
        ),
        Change(
            "  end subroutine limits",
            "    fastest = fastest + p\n  end subroutine limits",
            "p is read after the nest and no private clause names it",
        ),
        Change(
            "    logical, intent(out) :: nan\n",
            "    logical(1), intent(out) :: nan\n",
            "nan has a type its accumulation is not rewritten for",
        ),
        Change(
            "        do i = 1, nx, 2\n          p = ",
            """\
        do i = 1, nx, 2
          !$fort publish
          p = """,
            "a directive inside the nest",
        ),
        # Each iteration would compute in copies of its own, and see none of
        # what the one before it left.
        Change(
            "          p = abs(u(i,j,k)) / dx",
            "          if (p > 2) cells = cells + 1\n          p = abs(u(i,j,k)) / dx",
            "p carries a value from one iteration to the next",
        ),
        Change(
            "          p = abs(u(i,j,k)) / dx",
            "          if (u(i,j,k) > 0) p = abs(u(i,j,k)) / dx",
            "p carries a value from one iteration to the next",
        ),
    ],
)
def test_what_rewrite_cannot_keep_exact_stays_as_it_is(old, new, reason):
    assert old in UNLICENSED
    changed = UNLICENSED.replace(old, new)
    text, records = lower_reductions(changed, ["measures::limits"])
    (record,) = records
    assert text == changed
    assert "tag" not in record
    assert "reason" in record
    assert reason in record["reason"]


def test_private_clause_supplies_information_missing_from_routine():
    # The temporaries of an internal routine's nest belong to its host; only a
    # clause says they are free.
    hosted = UNLICENSED.replace(
        """    integer :: i, j, k
    real(knd) :: p
    fastest = 0
    nan = .false.
    cells = 0
    do k = 1, nz""",
        """    integer :: i, j, k
    real(knd) :: p
    fastest = 0
    nan = .false.
    cells = 0
    call search
  contains
    subroutine search
    @LICENSE@
    do k = 1, nz""",
    ).replace(
        "    end do\n  end subroutine limits",
        """\
    end do
    end subroutine search
  end subroutine limits""",
    )
    text, records = lower_reductions(
        hosted.replace("    @LICENSE@\n", ""), ["measures::limits::search"]
    )
    assert "reason" in records[0]
    assert (
        "p is not local to the routine and no private clause names it"
        in records[0]["reason"]
    )
    text, records = lower_reductions(
        hosted.replace(
            "@LICENSE@", "!$fort reduction(max: fastest) private(i, j, k, p)"
        ),
        ["measures::limits::search"],
    )
    assert "tag" in records[0]
    assert records[0]["variables"] == ["cells", "fastest", "nan"]

    # The internal routine declares the copies with the types its host gave
    # the variables.
    search = read_routine_text(text, "search")
    assert "REAL(KIND = knd) :: fort_red1_v_p\n" in search

    # A clause that names another operator than the nest uses is a mistake to
    # report, not to follow.
    text, records = lower_reductions(
        hosted.replace(
            "@LICENSE@", "!$fort reduction(min: fastest) private(i, j, k, p)"
        ),
        ["measures::limits::search"],
    )
    assert "reason" in records[0]
    assert (
        "fastest accumulates with max, not with the stated min"
        in records[0]["reason"]
    )


RESIDUAL = dedent("""\
    module solve
      implicit none
      real(8), allocatable :: r(:,:,:), a(:,:,:), b(:,:,:)
      integer :: nx, ny, nz
    contains
      subroutine residual(bnorm)
        real(8), intent(out) :: bnorm
        integer :: i, j, k
        real(8) :: t
        bnorm = 0
        !$fort reduction(max: bnorm) private(i, j, k, t)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              t = abs(b(i,j,k))
              r(i,j,k) = b(i,j,k) - a(i,j,k)
              bnorm = max(bnorm, t)
            end do
          end do
        end do
        bnorm = max(bnorm, tiny(1d0))
      end subroutine residual
    end module solve
    """)


def test_nest_that_accumulates_beside_other_assignments_is_split_in_two():
    text, records = lower_reductions(RESIDUAL, ["solve::residual"])
    split, rewritten = records
    assert split == {
        "routine": "solve::residual",
        "line": 12,
        "split": ["bnorm"],
    }
    assert "tag" in rewritten
    assert rewritten["variables"] == ["bnorm"]

    # The other assignments run in a nest of their own, before the accumulation;
    # the scalar that the accumulation reads is computed in both.
    assert (
        """\
    bnorm = 0
    do k = 1, nz  !$fort private(i, j, k, t)
      do j = 1, ny
        do i = 1, nx
          t = abs(b(i,j,k))
          r(i,j,k) = b(i,j,k) - a(i,j,k)
        end do
      end do
    end do
"""
        in text
    )
    original = text[text.index("if (fort_red1_on) then") :]
    assert "r(i,j,k)" not in original[: original.index("end subroutine")]
    assert "t = abs(b(i,j,k))" in original
    assert "bnorm = max(bnorm, t)" in original


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # Another iteration writes the element.
        ("          t = abs(b(i,j,k))", "          t = abs(r(i,j+1,k))"),
        # Without a stated reduction the nest says nothing of its accumulation.
        ("    !$fort reduction(max: bnorm) private(i, j, k, t)\n", ""),
        # The scalar is no accumulation where it is read in another way too.
        (
            "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
            "          r(i,j,k) = bnorm",
        ),
        # A copy of the loops would count from the bound the first nest left,
        # or begin from where it left the loop's variable.
        (
            "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
            """\
          r(i,j,k) = b(i,j,k) - a(i,j,k)
          nx = 1""",
        ),
        ("        do i = 1, nx", "        do i = i, nx"),
        ("      do j = 1, ny", "      do j = i, ny"),
        # Each nest would carry t on from where the other left it.
        ("          t = abs(b(i,j,k))", "          t = t + abs(b(i,j,k))"),
        # Another name may reach what the first nest writes.
        (
            "  real(8), allocatable :: r(:,:,:), a(:,:,:), b(:,:,:)",
            """\
  real(8), allocatable, target :: r(:,:,:)
  real(8), allocatable :: a(:,:,:), b(:,:,:)""",
        ),
        # Both nests would call the function that the copied assignment calls.
        ("          t = abs(b(i,j,k))", "          t = abs(b(i,j,k)) + tick()"),
    ],
)
def test_nest_whose_parts_depend_on_each_other_is_not_split(old, new):
    assert old in RESIDUAL
    changed = RESIDUAL.replace(old, new)
    text, records = lower_reductions(changed, ["solve::residual"])
    assert not any("split" in record for record in records)
    assert "r(i,j,k) = " in text[text.index("bnorm = 0") :]


def test_split_copies_each_commented_statement_once():
    commented = _edit(
        RESIDUAL,
        [
            ("do i = 1, nx", "do i = 1, nx  ! points"),
            ("t = abs(b(i,j,k))", "t = abs(b(i,j,k))  ! size"),
            (
                "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
                """\
          ! Update.
          r(i,j,k) = r(i,j,k) - a(i,j,k)  ! step""",
            ),
            ("bnorm = max(bnorm, t)", "bnorm = max(bnorm, t)  ! largest"),
        ],
    )
    text, records = lower_reductions(commented, ["solve::residual"])
    assert records[0].get("split") == ["bnorm"]
    assert (
        """\
    do k = 1, nz  !$fort private(i, j, k, t)
      do j = 1, ny
        do i = 1, nx  ! points
          t = abs(b(i,j,k))  ! size
          ! Update.
          r(i,j,k) = r(i,j,k) - a(i,j,k)  ! step
        end do
      end do
    end do
"""
        in text
    )
    assert text.count("bnorm = max(bnorm, t)  ! largest\n") == 1
    assert "tag" in records[1]


@pytest.mark.parametrize(
    "edits",
    [
        [
            ("do k = 1, nz", "planes: do k = 1, nz"),
            ("    end do\n    bnorm", "    end do planes\n    bnorm"),
        ],
        [("          t = abs", "       10 t = abs")],
        [("    end do\n    bnorm", " 10 end do\n    bnorm")],
    ],
    ids=["construct name", "label", "label of end"],
)
def test_nest_whose_copies_would_repeat_name_or_label_is_not_split(edits):
    assert not _is_split(_edit(RESIDUAL, edits))


# A loop that accumulates the maximum of x beside other assignments.
STEP = dedent("""\
    module sweep
      implicit none
    contains
      subroutine step(x, y, s)
        real(8), contiguous, intent(inout) :: x(:), y(:)
        real(8), intent(inout) :: s
        real(8) :: p, z(5)
        integer :: i
        !$fort reduction(max: s) private(i, p)
        do i = 1, size(x)
    @BODY@
        end do
      end subroutine
    end module
    """)

# Two sweeps, the first of which supplies the maximum, a start above every
# value, and no iterations.
STEP_MAIN = dedent("""\
    program main
      use sweep
      implicit none
      real(8) :: x(5), y(5), s
      x = [-4d0, 1d0, 2d0, -3d0, 0d0]
      y = [1d0, -1d0, 7d0, 0d0, 2d0]
      s = 0.5d0
      call step(x, y, s)
      print *, s, x, y
      call step(x, y, s)
      print *, s, x, y
      s = 100
      call step(x, y, s)
      print *, s, x, y
      call step(x(:0), y(:0), s)
      print *, s
    end program
    """)


def _write_step(body: str) -> str:
    return STEP.replace("@BODY@", indent(dedent(body).strip(), " " * 6))


def _list_loop_bodies(text: str) -> list[str]:
    """
    List the statements of each loop over ``i`` that a split left, without the
    comment that marks the original of a rewritten reduction.
    """
    return [
        dedent(re.sub(r"(?m)^ *! fort_red\d+_original\n", "", body)).strip()
        for body in re.findall(
            r"(?ms)^ *do i = 1, size\(x\)[^\n]*\n(.*?)^ {4}end do", text
        )
    ]


class SplitCase(NamedTuple):
    """The body of STEP's loop and those of the two nests it is split in."""

    body: str
    first: str
    second: str


ORDERED_SPLITS = {
    "read before write": SplitCase(
        """\
        s = max(s, abs(x(i)))
        x(i) = x(i) + 1
        """,
        "s = max(s, abs(x(i)))",
        "x(i) = x(i) + 1",
    ),
    "read after write": SplitCase(
        """\
        x(i) = x(i) + 1
        s = max(s, abs(x(i)))
        """,
        "x(i) = x(i) + 1",
        "s = max(s, abs(x(i)))",
    ),
    "read by copied scalar": SplitCase(
        """\
        p = abs(X( i ))
        s = max(s, p)
        x(i) = p + 1
        """,
        """\
        p = abs(X( i ))
        s = max(s, p)
        """,
        """\
        p = abs(X( i ))
        x(i) = p + 1
        """,
    ),
    "unwritten array read": SplitCase(
        """\
        s = max(s, abs(x(i)))
        y(i) = x(i) + 1
        """,
        "y(i) = x(i) + 1",
        "s = max(s, abs(x(i)))",
    ),
    "one array of two": SplitCase(
        """\
        s = max(s, x(i) + y(i))
        y(i) = x(i) + 1
        """,
        "s = max(s, x(i) + y(i))",
        "y(i) = x(i) + 1",
    ),
}

MASKED_SPLITS = {
    "masked update": SplitCase(
        """\
        s = max(s, abs(x(i)))
        if (x(i) > 0) x(i) = x(i) + 1
        """,
        "s = max(s, abs(x(i)))",
        "if (x(i) > 0) x(i) = x(i) + 1",
    ),
    "masked accumulation": SplitCase(
        """\
        x(i) = x(i) + 1
        if (x(i) < 2) s = max(s, abs(x(i)))
        """,
        "x(i) = x(i) + 1",
        "if (x(i) < 2) s = max(s, abs(x(i)))",
    ),
    "masked update of another array": SplitCase(
        """\
        s = max(s, abs(x(i)))
        if (x(i) > 0) y(i) = x(i) + 1
        """,
        "if (x(i) > 0) y(i) = x(i) + 1",
        "s = max(s, abs(x(i)))",
    ),
    # The nest of the accumulation keeps the headers that decide whether its
    # branch runs, and no later ones.
    "branches": SplitCase(
        """\
        if (x(i) > 1) then
          y(i) = 1
        else if (x(i) > 0) then
          s = max(s, x(i))
          y(i) = 2
        else if (x(i) > -1) then
          y(i) = 3
        else
          y(i) = 4
        end if
        """,
        """\
        if (x(i) > 1) then
          y(i) = 1
        else if (x(i) > 0) then
          y(i) = 2
        else if (x(i) > -1) then
          y(i) = 3
        else
          y(i) = 4
        end if
        """,
        """\
        if (x(i) > 1) then
        else if (x(i) > 0) then
          s = max(s, x(i))
        end if
        """,
    ),
    "branches apart": SplitCase(
        """\
        ! Which half.
        if (x(i) > 0) then  ! upper
          s = max(s, x(i))
        else
          ! Reset.
          x(i) = 0  ! none
        end if
        """,
        """\
        if (x(i) > 0) then  ! upper
          s = max(s, x(i))
        end if
        """,
        """\
        ! Which half.
        if (x(i) > 0) then  ! upper
        else
          ! Reset.
          x(i) = 0  ! none
        end if
        """,
    ),
    "nested": SplitCase(
        """\
        if (y(i) > 0) then
          if (x(i) > 0) then
            s = max(s, x(i))
          end if
          x(i) = x(i) - 1
        end if
        """,
        """\
        if (y(i) > 0) then
          if (x(i) > 0) then
            s = max(s, x(i))
          end if
        end if
        """,
        """\
        if (y(i) > 0) then
          x(i) = x(i) - 1
        end if
        """,
    ),
    "scalar of condition": SplitCase(
        """\
        p = x(i) * 2
        if (p > 1) s = max(s, y(i))
        x(i) = 0
        """,
        """\
        p = x(i) * 2
        if (p > 1) s = max(s, y(i))
        """,
        """\
        p = x(i) * 2
        x(i) = 0
        """,
    ),
    "scalar assigned in every branch": SplitCase(
        """\
        if (x(i) > 0) then
          p = x(i)
        else
          p = -2 * x(i)
        end if
        s = max(s, p)
        x(i) = p
        """,
        """\
        if (x(i) > 0) then
          p = x(i)
        else
          p = -2 * x(i)
        end if
        s = max(s, p)
        """,
        """\
        if (x(i) > 0) then
          p = x(i)
        else
          p = -2 * x(i)
        end if
        x(i) = p
        """,
    ),
    "scalar of one branch": SplitCase(
        """\
        if (x(i) > 0) then
          p = 3 * x(i)
          s = max(s, p)
          x(i) = p
        end if
        """,
        """\
        if (x(i) > 0) then
          p = 3 * x(i)
          s = max(s, p)
        end if
        """,
        """\
        if (x(i) > 0) then
          p = 3 * x(i)
          x(i) = p
        end if
        """,
    ),
}


@pytest.mark.parametrize(
    "case",
    [*ORDERED_SPLITS.values(), *MASKED_SPLITS.values()],
    ids=[*ORDERED_SPLITS, *MASKED_SPLITS],
)
def test_split_orders_nests_so_that_each_element_keeps_its_value(
    tmp_path, case
):
    source = _write_step(case.body)
    text, records = lower_reductions(source, ["sweep::step"])
    split, rewritten = records
    assert split == {"routine": "sweep::step", "line": 10, "split": ["s"]}
    assert "tag" in rewritten
    assert _list_loop_bodies(text) == [
        dedent(case.first).strip(),
        dedent(case.second).strip(),
    ]
    assert _run_step(tmp_path / "split", text) == _run_step(
        tmp_path / "whole", source
    )


def _run_step(directory: Path, text: str) -> str:
    return run_fortran_program(
        directory, [text], ["-O0", "-fcheck=bounds"], main=STEP_MAIN
    )


@pytest.mark.parametrize(
    "body",
    [
        # Another iteration writes the element that this one reads.
        """\
        s = max(s, abs(x(min(i + 1, size(x)))))
        x(i) = x(i) + 1
        """,
        """\
        s = max(s, x(i) + x(1))
        x(i) = x(i) + 1
        """,
        # One iteration writes two elements.
        """\
        s = max(s, abs(x(i)))
        x(i) = x(i) + 1
        x(size(x) + 1 - i) = 0
        """,
        # The value before the write and the one after it are both read.
        """\
        p = x(i)
        x(i) = x(i) + 1
        s = max(s, x(i) - p)
        """,
        # Either order would change a value: x is read before its write, y
        # after.
        """\
        s = max(s, abs(x(i)))
        x(i) = x(i) + 1
        y(i) = y(i) + 1
        s = max(s, abs(y(i)))
        """,
        # The accumulation reads the array as a whole.
        """\
        s = max(s, abs(x(i)) + maxval(x))
        x(i) = x(i) + 1
        """,
        # The i of the implied DO is another variable: x(i) is an element that
        # other iterations write.
        """\
        s = max(s, sum([(x(i), i=1,2)]))
        x(i) = x(i) + 1
        """,
        # Every iteration writes the whole array, and one element after that.
        """\
        z = y(i)
        z(i) = x(i)
        s = max(s, z(i))
        """,
        """\
        z = y(i)
        if (x(i) > 0) z(i) = x(i)
        s = max(s, z(i))
        """,
        # Every iteration writes one element.
        """\
        s = max(s, abs(x(1)))
        x(1) = x(1) + y(i)
        """,
        # The condition reads the element before its write, the accumulation
        # after it.
        """\
        if (x(i) > 0) then
          x(i) = x(i) - 5
          s = max(s, abs(x(i)))
        end if
        """,
        """\
        if (x(i) > 0) then
          x(i) = 0
        else if (y(i) > 0) then
          s = max(s, y(i))
        end if
        x(i) = x(i) + 1
        if (x(i) > 0) s = max(s, 1d0)
        """,
        # An iteration may read the scalar of an earlier one.
        """\
        if (x(i) > 0) p = x(i)
        s = max(s, p)
        y(i) = p
        """,
        """\
        if (x(i) > 0) then
          p = x(i)
        else if (x(i) < 0) then
          p = -x(i)
        end if
        s = max(s, p)
        y(i) = p
        """,
        """\
        if (p > 0) y(i) = 0
        p = x(i)
        s = max(s, p)
        """,
        # The accumulated scalar decides the update.
        """\
        s = max(s, x(i))
        if (s > 1) y(i) = 0
        """,
        # Both nests would hold the name of the construct.
        """\
        sign: if (x(i) > 0) then
          s = max(s, x(i))
          y(i) = 0
        end if sign
        """,
        # The iteration computes the subscript.
        """\
        p = i
        s = max(s, abs(x(int(p))))
        x(int(p)) = x(int(p)) + 1
        """,
    ],
)
def test_nest_without_order_that_keeps_each_value_is_not_split(body):
    _, records = lower_reductions(_write_step(body), ["sweep::step"])
    assert not any("split" in record for record in records)


@pytest.mark.parametrize(
    ("subscripts", "split"),
    [
        ("i,j,k", True),
        ("k,j,i", True),
        # Several iterations share an element.
        ("i,j,1", False),
        # Only bare iterators are known to give each iteration its own.
        ("i,j+k,k", False),
    ],
)
def test_nest_is_split_where_each_iteration_has_its_own_element(
    subscripts, split
):
    source = RESIDUAL.replace("r(i,j,k)", f"r({subscripts})").replace(
        "t = abs(b(i,j,k))", f"t = abs(r({subscripts}))"
    )
    assert _is_split(source) == split


@pytest.mark.parametrize(
    "body",
    [
        """\
        p = abs(x(i))
        s = max(s, p)
        """,
        """\
        p = abs(x(i))
        if (p > 1) s = max(s, p)
        """,
    ],
    ids=["plain", "masked"],
)
def test_nest_that_only_accumulates_stays_whole(body):
    _, (record,) = lower_reductions(_write_step(body), ["sweep::step"])
    assert "tag" in record


def test_flag_set_beside_masked_accumulation_stays_with_it():
    source = _write_step("""\
        if (x(i) > 1) s = max(s, x(i))
        if (y(i) > 6) found = .true.
        """).replace("integer :: i\n", "integer :: i\n    logical :: found\n")
    _, (record,) = lower_reductions(source, ["sweep::step"])
    assert record.get("variables") == ["found", "s"]


def test_masked_accumulation_is_split_from_scalar_needed_afterwards():
    source = _write_step("""\
        if (x(i) > 1) s = max(s, x(i))
        last = y(i)
        """).replace(
        "integer :: i\n", "integer :: i\n    real(8), save :: last\n"
    )
    text, records = lower_reductions(source, ["sweep::step"])
    assert _list_loop_bodies(text) == [
        "last = y(i)",
        "if (x(i) > 1) s = max(s, x(i))",
    ]
    assert records[0].get("split") == ["s"]
    assert "tag" in records[1]


@pytest.mark.parametrize(
    "body",
    [
        """\
        last = x(i)
        s = max(s, last)
        """,
        """\
        last = x(i)
        if (last > 1) s = max(s, last)
        """,
        """\
        last = x(i)
        if (last > 1) s = max(s, last)
        other = y(i)
        """,
    ],
    ids=["plain", "masked", "beside another scalar"],
)
def test_nest_without_elements_is_not_split_for_rejected_accumulation(body):
    # The value of last is needed after the nest.
    source = _write_step(body).replace(
        "integer :: i\n", "integer :: i\n    real(8), save :: last, other\n"
    )
    _, (record,) = lower_reductions(source, ["sweep::step"])
    assert "last may be read elsewhere" in record.get("reason", "")


@pytest.mark.parametrize("scalar", ["last", "p"])
def test_directive_in_nest_does_not_keep_accumulation_from_split(scalar):
    # The nest of the accumulation holds no comment lines.
    source = _write_step(f"""\
        !$acc cache(x)
        {scalar} = abs(x(i))
        s = max(s, abs(x(i)))
        """).replace(
        "integer :: i\n", "integer :: i\n    real(8), save :: last\n"
    )
    _, records = lower_reductions(source, ["sweep::step"])
    assert records[0].get("split") == ["s"]
    assert any(record.get("variables") == ["s"] for record in records)


def test_condition_that_does_more_than_compute_keeps_nest_whole():
    counting = _edit(
        INNER,
        [
            (
                "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
                "          if (width(i) > 1) r(i,j,k) = b(i,j,k)",
            )
        ],
    )
    assert _is_split(counting)
    assert not _is_split(counting.replace("(width(i)", "(counted(i)"))

    # Neither nest would hold the empty branch, and its condition counts.
    assert not _is_split(
        counting.replace(
            "          if (width(i) > 1) r(i,j,k) = b(i,j,k)",
            """\
          if (width(i) > 1) then
            r(i,j,k) = b(i,j,k)
          else if (counted(i) > 1) then
          end if""",
        )
    )


def test_bound_may_ask_extent_of_array_written_by_element_alone():
    # Assigning a whole allocatable array may change its extent, and an
    # element may decide the bound.
    whole = _edit(
        RESIDUAL,
        [
            ("do i = 1, nx", "do i = 1, size(c)"),
            ("integer :: nx, ny, nz", "integer, allocatable :: c(:)"),
            ("do k = 1, nz", "do k = 1, 3"),
            ("do j = 1, ny", "do j = 1, 3"),
            ("r(i,j,k) = b(i,j,k) - a(i,j,k)", "c(i) = k"),
        ],
    )
    assert _is_split(whole)
    assert not _is_split(whole.replace("c(i) = k", "c = [k]"))
    assert not _is_split(whole.replace("size(c)", "size(c) + c(1)"))


def test_subscript_that_nest_leaves_alone_may_stand_beside_iterators():
    # The time level of a leapfrog field.
    source = _edit(
        RESIDUAL.replace("(:,:,:)", "(:,:,:,:)")
        .replace("(i,j,k)", "(i,j,k,now)")
        .replace("t = abs(b(", "t = abs(r("),
        [("integer :: nx, ny, nz", "integer :: nx, ny, nz, now")],
    )
    assert _is_split(source)
    assert not _is_split(
        source.replace(
            "bnorm = max(bnorm, t)", "bnorm = max(bnorm, t)\nnow = 1"
        )
    )


# RESIDUAL with r a dummy argument, which no function written elsewhere sees,
# and an accumulation that calls a function written inside the routine that
# names nothing but its argument.
# Of the two functions for a loop bound, one only computes its result and the
# other counts its calls.
INNER = (
    RESIDUAL.replace(
        "  real(8), allocatable :: r(:,:,:), a(:,:,:), b(:,:,:)",
        "  real(8), allocatable :: a(:,:,:), b(:,:,:)",
    )
    .replace(
        "  integer :: nx, ny, nz\n", "  integer :: nx, ny, nz, calls = 0\n"
    )
    .replace(
        """\
  subroutine residual(bnorm)
    real(8), intent(out) :: bnorm
""",
        """\
  subroutine residual(bnorm, r)
    real(8), intent(out) :: bnorm
    real(8), intent(out) :: r(:,:,:)
""",
    )
    .replace(
        "          bnorm = max(bnorm, t)",
        "          bnorm = max(bnorm, half(t))",
    )
    .replace(
        "    bnorm = max(bnorm, tiny(1d0))\n",
        indent(
            dedent("""\
                  bnorm = max(bnorm, tiny(1d0))
                contains
                  real(8) function half(x)
                    real(8), intent(in) :: x
                    half = x / 2
                  end function
                  integer function width(n)
                    integer, intent(in) :: n
                    width = n
                  end function
                  integer function counted(n)
                    integer, intent(in) :: n
                    calls = calls + 1
                    counted = n
                  end function
                """),
            "  ",
        ),
    )
)

# The specification of half, to which a case adds a local.
HALF = """\
      real(8), intent(in) :: x
      half = x / 2
"""


@pytest.mark.parametrize(
    ("declaration", "value"),
    [("", "size(1)"), ("integer :: work(size(1))", "sum(shape(work))")],
    ids=["value", "extent"],
)
@pytest.mark.parametrize("direct", [True, False])
def test_reduction_calls_helper_reading_asynchronous_import_once(
    tmp_path, declaration, value, direct
):
    expose = dedent("""\
        module expose
          integer, asynchronous :: size(1) = [1]
        end module
        """)
    source = _edit(
        INNER,
        [
            ("half(t)", "t"),
            ("t = abs(b(i,j,k))", "t = half(abs(b(i,j,k)))"),
            (
                "half = x / 2",
                dedent("""\
                    real(8) :: y
                    call observe(y)
                    half = x / 2 + y"""),
            ),
            (
                "end module solve",
                dedent(f"""\
                    subroutine observe(y)
                      use expose
                      real(8), intent(out) :: y
                      {declaration}
                      y = {value}
                    end subroutine
                    end module solve"""),
            ),
        ],
    )
    if direct:
        source = _edit(
            source,
            [
                (
                    "function half(x)",
                    dedent("""\
                        function half(x)
                          use expose"""),
                ),
                (
                    "call observe(y)",
                    dedent(f"""\
                        {declaration}
                        y = {value}"""),
                ),
            ],
        )
    text, records = lower_reductions(
        source, ["solve::residual"], sources=[expose]
    )
    counted = text.replace(
        "half = x / 2 + y",
        dedent("""\
            calls = calls + 1
            half = x / 2 + y"""),
    )
    printed = run_fortran_program(
        tmp_path / "reduction",
        [expose, counted],
        ["-std=f2018", "-O0", "-fcheck=bounds"],
        main=RESIDENT / "reduction_rewrite/implied_do.f90",
    )
    assert list(map(float, printed.split())) == [1, 2.5]
    assert not any("split" in record for record in records)


@pytest.mark.parametrize("name", ["x", "half"], ids=["dummy", "result"])
@pytest.mark.parametrize("save", [", save", ""], ids=["explicit", "implicit"])
def test_split_preserves_counter_hiding_dummy_or_result(tmp_path, name, save):
    source = _edit(
        INNER,
        [
            ("half(t)", "t"),
            ("t = abs(b(i,j,k))", "t = half(abs(b(i,j,k)))"),
            (
                "half = x / 2",
                dedent(f"""\
                    integer :: count
                    block
                      integer{save} :: {name} = 0
                      {name} = {name} + 1
                      count = {name}
                    end block
                    half = x / 2 + count"""),
            ),
        ],
    )
    text, records = lower_reductions(source, ["solve::residual"])
    printed = run_fortran_program(
        tmp_path / "reduction",
        [text],
        ["-std=f2018", "-O0", "-fcheck=bounds"],
        main=RESIDENT / "reduction_rewrite/implied_do.f90",
    )
    assert list(map(float, printed.split())) == [0, 2.5]
    assert not any("split" in record for record in records)

    stable = source.replace(
        f"integer{save} :: {name} = 0",
        dedent(f"""\
            integer :: {name}
            {name} = 0"""),
    )
    assert _is_split(stable)


def test_implied_do_control_in_copied_assignment_runs_once(tmp_path):
    source = (
        INNER.replace("t = abs(b(i,j,k))", "t = half(abs(b(i,j,k)))")
        .replace("bnorm = max(bnorm, half(t))", "bnorm = max(bnorm, t)")
        .replace(
            HALF,
            indent(
                dedent("""\
                    real(8), intent(in) :: x
                    integer :: i, y(1)
                    y = [(i, i=1,counted(1))]
                    half = x / 2 + y(1) + calls
                    """),
                " " * 6,
            ),
        )
    )
    text, records = lower_reductions(source, ["solve::residual"])
    printed = run_fortran_program(
        tmp_path / "reduction",
        [text],
        ["-std=f2018", "-O0", "-fcheck=bounds"],
        main=RESIDENT / "reduction_rewrite/implied_do.f90",
    )
    assert list(map(float, printed.split())) == [1, 3.5]
    assert not any("split" in record for record in records)


def test_function_that_only_computes_its_result_may_be_called_where_nest_is_split():
    assert "subroutine residual(bnorm, r)" in INNER
    assert "allocatable :: r" not in INNER
    assert lower_reductions(INNER, ["solve::residual"])[1][0].get("split") == [
        "bnorm"
    ]

    # Each copy of the loops may call a function that only computes its result
    # in a bound.
    bounded = INNER.replace("do i = 1, nx", "do i = 1, width(nx)")
    assert "width(nx)" in bounded
    assert lower_reductions(bounded, ["solve::residual"])[1][0].get(
        "split"
    ) == ["bnorm"]

    # A function that changes a variable, or one that sees r, keeps the nest
    # whole; so does r as a module array, which any function may read.
    for changed in (
        INNER.replace(
            "      half = x / 2\n",
            """\
      half = x / 2
      nx = 1
""",
        ),
        INNER.replace(
            "      half = x / 2\n", "      half = x / 2 + r(1,1,1)\n"
        ),
        RESIDUAL.replace(
            "          bnorm = max(bnorm, t)",
            "          bnorm = max(bnorm, half(t))",
        ).replace(
            "    bnorm = max(bnorm, tiny(1d0))\n",
            indent(
                dedent("""\
                      bnorm = max(bnorm, tiny(1d0))
                    contains
                      real(8) function half(x)
                        real(8), intent(in) :: x
                        half = x / 2
                      end function
                    """),
                "  ",
            ),
        ),
    ):
        assert not any(
            "split" in record
            for record in lower_reductions(changed, ["solve::residual"])[1]
        )


@pytest.mark.parametrize(
    "edits",
    [
        # The second nest would read t, which only the first nest computes.
        [
            ("half(t)", "half(1d0)"),
            ("      half = x / 2\n", "      half = x / 2 + t\n"),
        ],
        # A local that lasts from call to call, or that another name shares.
        *(
            [
                (
                    HALF,
                    f"""\
      real(8), intent(in) :: x
      real(8) :: uses
      {storage}
      uses = uses + 1
      half = x / 2
""",
                )
            ]
            for storage in (
                "save uses",
                "data uses /0d0/",
            )
        ),
        # A counted DO assigns its variable, a variable of the module here.
        [
            (
                "      half = x / 2\n",
                """\
      half = x / 2
      do nx = 1, 1
      end do
""",
            )
        ],
        # A scalar with subscripts is a function written elsewhere.
        [
            ("half(t))", "half(t) + tick(1))"),
            ("    real(8) :: t\n", "    real(8) :: t, tick\n"),
        ],
        # Each copy of the loops would call a function that counts its calls.
        [("do i = 1, nx", "do i = 1, counted(nx)")],
        # A function reads through its pointer dummy the r that the first nest
        # writes: the call names pr, not r, but pr can point to r only where r
        # is a TARGET.
        [
            (
                "    real(8), intent(out) :: r(:,:,:)\n",
                "    real(8), intent(out), target :: r(:,:,:)\n",
            ),
            (
                "    real(8) :: t\n",
                """\
    real(8) :: t
    real(8), pointer :: pr(:,:,:)
""",
            ),
            (
                "    bnorm = 0\n",
                """\
    bnorm = 0
    pr => r
""",
            ),
            (
                "          bnorm = max(bnorm, half(t))",
                "          bnorm = max(bnorm, half(t) + at(pr, i, j, k))",
            ),
            (
                """\
      counted = n
    end function
""",
                indent(
                    dedent("""\
                          counted = n
                        end function
                        real(8) function at(p, i, j, k)
                          real(8), pointer, intent(in) :: p(:,:,:)
                          integer, intent(in) :: i, j, k
                          at = p(i, j, k)
                        end function
                        """),
                    "    ",
                ),
            ),
        ],
        # A type-bound function, which counts its calls, called through an
        # object: the assignment of t, which both nests hold, would call it
        # twice.
        [
            (
                "  integer :: nx, ny, nz, calls = 0\n",
                """\
  integer :: nx, ny, nz, calls = 0
  type counter
    integer :: n = 0
  contains
    procedure :: next => counter_next
  end type
""",
            ),
            (
                "    real(8) :: t\n",
                """\
    real(8) :: t
    type(counter) :: c
""",
            ),
            (
                "          t = abs(b(i,j,k))",
                "          t = abs(b(i,j,k)) + c%next(1)",
            ),
            (
                "end module solve\n",
                dedent("""\
                      integer function counter_next(c, k)
                        class(counter), intent(in) :: c
                        integer, intent(in) :: k
                        calls = calls + 1
                        counter_next = k
                      end function
                    end module solve
                    """),
            ),
        ],
        # An assignment through a pointer component writes what the component
        # points to: a variable of the module, as the copied object brings it.
        [
            (
                "  integer :: nx, ny, nz, calls = 0\n",
                """\
  integer :: nx, ny, nz, calls = 0
  type box
    real(8), pointer :: v => null()
  end type
  type(box) :: shared
""",
            ),
            (
                HALF,
                """\
      real(8), intent(in) :: x
      type(box) :: local
      local = shared
      local%v = x
      half = x / 2
""",
            ),
        ],
        # A function of the routine's own hides the intrinsic of its name: the
        # assignment of t, which both nests hold, would call it twice.
        [
            (
                "    integer function width(n)\n",
                indent(
                    dedent("""\
                        real(8) function abs(x)
                          real(8), intent(in) :: x
                          calls = calls + 1
                          abs = x
                        end function
                        integer function width(n)
                        """),
                    "    ",
                ),
            )
        ],
    ],
)
def test_function_that_does_more_than_compute_its_result_keeps_nest_whole(
    edits,
):
    changed = INNER
    for old, new in edits:
        assert changed.count(old) == 1
        changed = changed.replace(old, new)
    assert not any(
        "split" in record
        for record in lower_reductions(changed, ["solve::residual"])[1]
    )


def test_selected_routines_may_be_given_once_as_iterator():
    text, records = lower_reductions(
        RESIDUAL, (name for name in ["solve::residual"])
    )
    assert [sorted(record) for record in records] == [
        ["line", "routine", "split"],
        ["line", "routine", "tag", "variables"],
    ]


def _is_split(text: str, sources: Sequence[str] = ()) -> bool:
    """Tell whether the nest of the residual is split."""
    return any(
        "split" in record
        for record in lower_reductions(
            text, ["solve::residual"], sources=sources
        )[1]
    )


def _edit(text: str, edits: Sequence[tuple[str, str]]) -> str:
    """Make each edit of a text, each in the one place it fits."""
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def _call_from_residual(call: str, routines: str) -> str:
    """Replace half(t) with a call to a module function."""
    return _edit(
        INNER,
        [
            ("half(t)", call),
            ("end module solve", routines + "end module solve"),
        ],
    )


def test_split_reads_pruned_copy(tmp_path):
    text = _call_from_residual(
        "scale(t)",
        dedent("""\
            pure real(8) function scale(x, weight)
              real(8), intent(in) :: x
              real(8), optional, intent(in) :: weight
              scale = x
              if (present(weight)) scale = weight * x
            end function
            """),
    )
    prepared, _ = prepare_sources(
        tmp_path, {"solve.f90": text}, ("solve::residual",)
    )
    assert prepared["helpers"][0]["version"] == "scale_fort_1"
    assert prepared["reductions"][0]["split"] == ["bnorm"]


@pytest.mark.parametrize("depth", [4, 5])
def test_split_follows_function_chain(depth):
    routines = ""
    for i in range(1, depth + 1):
        value = f"f{i + 1}(x)" if i < depth else "x / 2"
        routines += dedent(f"""\
            real(8) function f{i}(x)
              real(8), intent(in) :: x
              f{i} = {value}
            end function
            """)
    assert _is_split(_call_from_residual("f1(t)", routines))


# A generic name whose routine for REAL(8) changes a variable of its module.
GENERIC = dedent("""\
    module counting
    implicit none
    real(8) :: total = 0
    interface f
      module procedure f, f_counted
    end interface
    contains
    real function f(x)
      real, intent(in) :: x
      f = 2 * x
    end function
    real(8) function f_counted(x)
      real(8), intent(in) :: x
      total = total + x
      f_counted = total
    end function
    end module
    """)


def test_split_requires_safe_generic_specifics():
    text = INNER.replace("half(t)", "f(t)").replace(
        "  implicit none",
        dedent("""\
            use counting
            implicit none"""),
    )
    assert not _is_split(text, [GENERIC])
    safe = _edit(GENERIC, [("  total = total + x\n", "")])
    assert _is_split(text, [safe])


def _write_type_bound_call() -> str:
    """Call a binding that computes only its result."""
    return (
        _call_from_residual(
            "o%scaled(t)",
            dedent("""\
                real(8) function scaled(self, x)
                  class(scaler), intent(in) :: self
                  real(8), intent(in) :: x
                  scaled = self%f * x
                end function
                """),
        )
        .replace(
            "  implicit none",
            indent(
                dedent("""\
                    implicit none
                    type scaler
                      real(8) :: f = 0.5d0
                    contains
                      procedure :: scaled
                    end type"""),
                "  ",
            ),
        )
        .replace(
            "    real(8) :: t",
            indent(
                dedent("""\
                    real(8) :: t
                    type(scaler) :: o"""),
                "    ",
            ),
        )
    )


def test_split_can_repeat_type_bound_function():
    text = _write_type_bound_call()
    assert _is_split(text)
    assert not _is_split(
        _edit(text, [("o%scaled(t)", "o%scaled(counted(1)*t)")])
    )


@pytest.mark.parametrize(
    "increment",
    [
        "call bump(obj%get(1))",
        dedent("""\
            associate (z => obj%get())
              call bump(z)
            end associate"""),
    ],
    ids=["direct", "associate"],
)
def test_split_keeps_single_write_through_type_bound_pointer_result(
    tmp_path, increment
):
    source = _edit(
        INNER,
        [
            ("half(t)", "t"),
            ("t = abs(b(i,j,k))", "t = half(abs(b(i,j,k)))"),
            (
                "calls = 0",
                dedent("""\
                    calls = 0
                    target :: calls
                    type box
                    contains
                      procedure :: get
                    end type
                    type(box) :: obj"""),
            ),
            (
                "half = x / 2",
                dedent(f"""\
                    {increment}
                    half = x / 2 + calls"""),
            ),
            (
                "end module solve",
                dedent("""\
                    function get(self, n) result(ptr)
                      class(box), intent(in) :: self
                      integer, optional, intent(in) :: n
                      integer, pointer :: ptr
                      ptr => calls
                    end function
                    subroutine bump(z)
                      integer, intent(inout) :: z
                      z = z + 1
                    end subroutine
                    end module solve"""),
            ),
        ],
    )
    text, records = lower_reductions(source, ["solve::residual"])
    printed = run_fortran_program(
        tmp_path / "reduction",
        [text],
        ["-std=f2018", "-O0", "-fcheck=bounds"],
        main=RESIDENT / "reduction_rewrite/implied_do.f90",
    )
    assert list(map(float, printed.split())) == [1, 2.5]
    assert not any("split" in record for record in records)


def _write_polymorphic_call() -> str:
    """Pass the object to residual so a caller can supply an extension."""
    return _edit(
        _write_type_bound_call(),
        [
            ("    type(scaler) :: o", ""),
            (
                "  subroutine residual(bnorm, r)",
                indent(
                    dedent("""\
                        subroutine residual(bnorm, r, o)
                          class(scaler), intent(in) :: o"""),
                    "  ",
                ),
            ),
            ("o%scaled(t)", "t"),
            ("t = abs(b(i,j,k))", "t = o%scaled(abs(b(i,j,k)))"),
        ],
    )


@pytest.mark.parametrize("indirect", [False, True])
def test_split_requires_fixed_binding_of_polymorphic_dummy(indirect):
    text = _write_polymorphic_call()
    if indirect:
        text = _edit(
            text,
            [
                ("o%scaled(abs(b(i,j,k)))", "half(abs(b(i,j,k)))"),
                ("half = x / 2", "half = o%scaled(x)"),
            ],
        )

    override = dedent("""\
        module user
          use solve
          type, extends(scaler) :: child
          contains
            !$ procedure :: scaled => counting
          end type
        contains
          real(8) function counting(self, x)
            class(child), intent(in) :: self
            real(8), intent(in) :: x
            calls = calls + 1
            counting = x / 2
          end function
        end module
        """)
    assert not _is_split(text, [override])
    assert not _is_split(text, [override.replace("!$ ", "")])
    assert not _is_split(text)
    assert _is_split(
        text.replace(
            "procedure :: scaled", "procedure, non_overridable :: scaled"
        )
    )


@pytest.mark.parametrize("release", ["", "deallocate(local)"])
def test_split_requires_known_finalization_of_local(release):
    # A source that the description leaves out may extend the type, and give
    # the extension a finalizer that counts calls.
    text = _edit(
        _write_polymorphic_call(),
        [
            ("o%scaled(abs(b(i,j,k)))", "half(abs(b(i,j,k)))"),
            (
                "half = x / 2",
                dedent(f"""\
                    class(scaler), allocatable :: local
                    allocate(local, source=o)
                    half = local%f * x + calls
                    {release}"""),
            ),
        ],
    )
    assert not _is_split(text)
    fixed = _edit(
        text,
        [
            ("class(scaler), intent(in) :: o", "type(scaler), intent(in) :: o"),
            ("class(scaler), allocatable", "type(scaler), allocatable"),
        ],
    )
    assert _is_split(fixed)


@pytest.mark.parametrize(
    ("binding", "value", "split"),
    [
        ("operator(*) => scaled", "o%scaled(x)", False),
        ("operator(*) => scaled", "o * x", False),
        ("operator(.scale.) => scaled", "o .scale. x", False),
        ("assignment(=) => read_scale", "o", False),
        ("operator(*) => scaled", "x * 0.5d0", True),
    ],
)
def test_split_keeps_overridable_calls_in_helper(binding, value, split):
    # A caller can allocate o with an extension that counts calls.
    source = dedent(f"""\
        module scales
          type scaler
          contains
            procedure :: scaled
            procedure, pass(self) :: read_scale
            generic :: {binding}
          end type
          class(scaler), allocatable :: o
        contains
          real(8) function scaled(self, x)
            class(scaler), intent(in) :: self
            real(8), intent(in) :: x
            scaled = x / 2
          end function
          subroutine read_scale(value, self)
            real(8), intent(out) :: value
            class(scaler), intent(in) :: self
            value = 0.5d0
          end subroutine
        end module
        """)
    text = INNER.replace(
        "    real(8) function half(x)",
        indent(
            dedent("""\
                real(8) function half(x)
                  use scales"""),
            "    ",
        ),
    )
    text = text.replace("half = x / 2", f"half = {value}")
    assert _is_split(text, [source]) is split


def test_split_keeps_deferred_binding_without_implementation():
    text = _write_polymorphic_call()
    abstract = _edit(
        text,
        [
            ("type scaler", "type, abstract :: scaler"),
            ("procedure :: scaled", "procedure(scaling), deferred :: scaled"),
            (
                "  end type",
                indent(
                    dedent("""\
                        end type
                        abstract interface
                          real(8) function scaling(self, x)
                            import scaler
                            class(scaler), intent(in) :: self
                            real(8), intent(in) :: x
                          end function
                        end interface"""),
                    "  ",
                ),
            ),
        ],
    )
    assert not _is_split(abstract)


@pytest.mark.parametrize(
    ("declaration", "assignment"),
    [
        ("type(c_funptr) :: p", "p = c_funloc(cb)"),
        ("procedure(), pointer :: p", "p => cb"),
    ],
)
def test_split_can_take_address_without_calling_routine(
    declaration, assignment
):
    text = (
        INNER.replace(
            "  implicit none",
            indent(
                dedent("""\
                    use iso_c_binding
                    implicit none"""),
                "  ",
            ),
        )
        .replace(
            "      half = x / 2",
            indent(
                dedent(f"""\
                    {declaration}
                    {assignment}
                    half = x / 2"""),
                "      ",
            ),
        )
        .replace(
            "end module solve",
            dedent("""\
                subroutine cb() bind(c)
                  calls = calls + 1
                end subroutine
                end module solve"""),
        )
    )
    assert _is_split(text)


def test_split_follows_subroutine_calls_on_locals():
    text = INNER.replace(
        "      half = x / 2",
        indent(
            dedent("""\
                real(8) :: y
                call twice(x, y)
                half = y / 4"""),
            "      ",
        ),
    ).replace(
        "  end subroutine residual",
        dedent("""\
            subroutine twice(arg, value)
              real(8), intent(in) :: arg
              real(8), intent(out) :: value
              value = 2 * arg
            end subroutine
          end subroutine residual"""),
    )
    assert _is_split(text)

    # Sibling routines can see both the array written in the other nest
    # and scalars that must be passed explicitly.
    for captured in ("r(1,1,1)", "t", "bnorm"):
        assert not _is_split(
            _edit(text, [("2 * arg", f"2 * arg + {captured}")])
        )


def test_split_keeps_renamed_ieee_flag_read_before_later_overflow():
    text = INNER.replace(
        "  implicit none",
        dedent("""\
            use, intrinsic :: ieee_exceptions, only: read_flag => ieee_get_flag, ieee_overflow
            implicit none"""),
    ).replace(
        "      half = x / 2",
        dedent("""\
            logical :: overflow
            call read_flag(ieee_overflow, overflow)
            half = merge(0d0, x / 2, overflow)"""),
    )
    assert not _is_split(text)


def test_split_rejects_conditional_import_hiding_intrinsic():
    sources = dedent("""\
        module observers
          integer :: seen = 0
        contains
          real(8) function observe(x)
            real(8), intent(in) :: x
            seen = seen + 1
            observe = abs(x)
          end function
        end module
        module settings
          !$ use observers, only: abs => observe
          integer :: limit
        end module
        """)
    text = INNER.replace(
        "  implicit none",
        dedent("""\
            use settings
            implicit none"""),
    )
    assert not _is_split(text, [sources])
    for unused in ("limit", "norm"):
        assert _is_split(
            text.replace("use settings", f"use settings, only: {unused}"),
            [sources.replace("limit", unused)],
        )
    renamed = text.replace("use settings", "use settings, only: abs => probe")
    assert not _is_split(renamed, [sources.replace("abs =>", "probe =>")])


@pytest.mark.parametrize("used", ["abs", "rk"])
def test_split_checks_intrinsic_and_literal_kind_in_conditional_import(used):
    sources = dedent("""\
        module settings
          intrinsic :: abs
          integer, parameter :: rk = 8
          !$ integer :: limit
        end module
        """)
    text = INNER.replace(
        "  implicit none",
        indent(
            dedent(f"""\
                use settings, only: {used}
                implicit none"""),
            "  ",
        ),
    )
    if used == "rk":
        text = text.replace("x / 2", "x / 2_rk")
    assert not _is_split(text, [sources])


# With OpenMP this routine hides the intrinsic ABS.
CONDITIONAL_ABS = dedent("""\
    !$ real(8) function abs(x)
    !$   real(8), intent(in) :: x
    !$   calls = calls + 1
    !$   abs = x / 2
    !$ end function
    """)


@pytest.mark.parametrize("following", ["  subroutine empty()", "end module"])
def test_split_checks_conditional_routines_of_used_modules(following):
    sources = dedent("""\
        module observers
          integer :: calls = 0
        contains
          subroutine empty()
          end subroutine
        end module
        module settings
          use observers
        contains
          subroutine copy(x, y)
            real(8), intent(in) :: x
            real(8), intent(out) :: y
            y = x
          end subroutine
        end module
        """)
    text = INNER.replace(
        HALF,
        indent(
            dedent("""\
                use settings
                real(8), intent(in) :: x
                real(8) :: y
                call copy(x, y)
                half = abs(y)
                """),
            "      ",
        ),
    )
    assert _is_split(text, [sources])
    conditional = sources.replace(following, CONDITIONAL_ABS + following, 1)
    assert not _is_split(text, [conditional])


@pytest.mark.parametrize(
    "following", ["integer function width(n)", "end subroutine residual"]
)
def test_split_checks_conditional_internal_routines(following):
    text = INNER.replace(following, CONDITIONAL_ABS + following)
    assert not _is_split(text)


@pytest.mark.parametrize("value", ["t + sensor", "half(t + sensor)"])
def test_split_keeps_asynchronous_read_in_expression(value):
    text = INNER.replace("half(t)", value)
    assert _is_split(text.replace("integer :: nx", "integer :: sensor, nx"))
    assert not _is_split(
        text.replace(
            "integer :: nx", "integer, asynchronous :: sensor\n  integer :: nx"
        )
    )


def test_split_keeps_generic_call_whose_automatic_array_reads_ieee_flag():
    # The subtraction between copies of evaluate can set the overflow flag.
    text = _edit(
        INNER,
        [
            ("half(t)", "t"),
            ("t = abs(b(i,j,k))", "t = evaluate(abs(b(i,j,k)))"),
            (
                "contains\n  subroutine residual",
                dedent("""\
                    interface evaluate
                      module procedure measure
                    end interface
                    contains
                    subroutine residual"""),
            ),
            (
                "end module solve",
                dedent("""\
                    real(8) function measure(x)
                      real(8), intent(in) :: x
                      real(8) :: work(extent(1))
                      measure = x / huge(x) + size(work)
                    end function
                    pure integer function extent(n)
                      use ieee_exceptions
                      integer, intent(in) :: n
                      logical :: overflow
                      call ieee_get_flag(ieee_overflow, overflow)
                      extent = merge(n, n+1, overflow)
                    end function
                    end module solve"""),
            ),
        ],
    )
    assert _is_split(text.replace("work(extent(1))", "work(2)"))
    assert not _is_split(text)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize(
    "directive",
    [
        "!$omp declare variant(counting) match(implementation={vendor(gnu)})",
        dedent("""\
            !$omp declare &
            !$omp& variant(counting) match(implementation={vendor(gnu)})"""),
    ],
)
def test_split_keeps_openmp_variant_in_explicit_interface(local, directive):
    interface = dedent("""\
        interface
          real(8) function stable(x)
            ! directive
            real(8), intent(in) :: x
          end function
        end interface
        """)
    sources = dedent("""\
        module observers
          integer :: seen = 0
          ! interface
        contains
          real(8) function counting(x)
            real(8), intent(in) :: x
            seen = seen + 1
            counting = x / 2 + seen
          end function
        end module
        real(8) function stable(x)
          real(8), intent(in) :: x
          stable = x / 2
        end function
        """)
    if local:
        declaration = "use observers, only: counting\n" + interface
    else:
        declaration = "use observers, only: stable\n"
        sources = sources.replace("! interface", interface)
    text = _edit(
        INNER,
        [
            ("half(t)", "t"),
            ("t = abs(b(i,j,k))", "t = half(abs(b(i,j,k)))"),
            (HALF, declaration + HALF.replace("x / 2", "stable(x)")),
        ],
    )
    assert _is_split(text, [sources])
    assert not _is_split(
        text.replace("! directive", directive),
        [sources.replace("! directive", directive)],
    )


@pytest.mark.parametrize(
    "status",
    ["image_status(1)", "size(failed_images())", "size(stopped_images())"],
)
def test_split_keeps_image_status_read_in_place(status):
    assert not _is_split(INNER.replace("half(t)", f"t + {status}"))
    assert not _is_split(INNER.replace("x / 2", f"x / 2 + {status}"))


def test_split_distinguishes_local_bit_copy_from_environment_read():
    text = INNER.replace(
        "half = x / 2",
        dedent("""\
            integer :: n
            n = 0
            call mvbits(1, 0, 1, n, 0)
            half = x / 2 + n"""),
    )
    assert _is_split(text)
    assert not _is_split(
        text.replace(
            "mvbits(1, 0, 1, n, 0)",
            "get_environment_variable('MODE', length=n)",
        )
    )


@pytest.mark.parametrize(
    "call",
    [
        "call random_number(x)",
        "call cpu_time(x)",
        "call unknown(x)",
        "call co_sum(x)",
        "!$omp barrier",
        "!$ calls = calls + 1",
        "print *, 1",
        "stop",
    ],
)
@pytest.mark.parametrize("in_bound", [True, False])
def test_split_rejects_transitive_effects(call, in_bound):
    observe = dedent(f"""\
        subroutine observe()
          real :: x
          x = 1
          {call}
        end subroutine
        end module solve""")
    text = INNER.replace("end module solve", observe)
    if in_bound:
        text = text.replace("do i = 1, nx", "do i = 1, width(nx)")
    assignment = "width = n" if in_bound else "half = x / 2"
    assert _is_split(text)
    body = dedent(f"""\
        call observe()
        {assignment}""")
    assert not _is_split(_edit(text, [(assignment, body)]))


@pytest.mark.parametrize(
    "edits",
    [
        # p is another name for nx: the first nest leaves nx at 1, and the
        # second would count to that.
        [
            (
                "  integer :: nx, ny, nz\n",
                """\
  integer, target :: nx
  integer :: ny, nz
""",
            ),
            (
                "    real(8) :: t\n",
                """\
    real(8) :: t
    integer, pointer :: p
""",
            ),
            (
                "    bnorm = 0\n",
                """\
    bnorm = 0
    p => nx
""",
            ),
            (
                "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
                """\
          r(i,j,k) = b(i,j,k) - a(i,j,k)
          p = 1""",
            ),
        ],
        # The nest assigns t through pt: the second nest, which takes no
        # assignment of t, would read the t that the first left.
        [
            (
                "    real(8) :: t\n",
                """\
    real(8), target :: t
    real(8), pointer :: pt
""",
            ),
            (
                "    bnorm = 0\n",
                """\
    bnorm = 0
    pt => t
""",
            ),
            ("          t = abs(b(i,j,k))", "          pt = abs(b(i,j,k))"),
        ],
        # u is another name for t, as the construct associates them.
        [
            (
                "    bnorm = 0\n",
                """\
    bnorm = 0
    associate (u => t)
""",
            ),
            (
                "    bnorm = max(bnorm, tiny(1d0))\n",
                """\
    end associate
    bnorm = max(bnorm, tiny(1d0))
""",
            ),
            (
                "          bnorm = max(bnorm, t)",
                "          bnorm = max(bnorm, u)",
            ),
        ],
        # p and nx are one variable of sizes, which two USE statements bring
        # under two names: the first nest leaves nx at 1.
        [
            (
                """\
module solve
  implicit none
""",
                dedent("""\
                    module sizes
                      implicit none
                      integer :: nx
                    end module sizes
                    module solve
                      use sizes, only: nx
                      implicit none
                    """),
            ),
            ("  integer :: nx, ny, nz\n", "  integer :: ny, nz\n"),
            (
                "  subroutine residual(bnorm)\n",
                """\
  subroutine residual(bnorm)
    use sizes, only: p => nx
""",
            ),
            (
                "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
                """\
          r(i,j,k) = b(i,j,k) - a(i,j,k)
          p = 1""",
            ),
        ],
        # v and w are one array of fields under two names: the second nest
        # would read through v what the first wrote through w.
        [
            (
                """\
module solve
  implicit none
""",
                dedent("""\
                    module fields
                      implicit none
                      real(8), allocatable :: w(:,:,:)
                    end module fields
                    module solve
                      use fields, only: w
                      implicit none
                    """),
            ),
            (
                "  subroutine residual(bnorm)\n",
                """\
  subroutine residual(bnorm)
    use fields, only: v => w
""",
            ),
            ("          t = abs(b(i,j,k))", "          t = abs(v(i,j,k))"),
            (
                "          r(i,j,k) = b(i,j,k) - a(i,j,k)",
                "          w(i,j,k) = b(i,j,k) - a(i,j,k)",
            ),
        ],
        # pr points to r, which the first nest writes and the second would read
        # through pr.
        # Only a TARGET may be pointed to, so r is one.
        [
            (
                "  real(8), allocatable :: r(:,:,:), a(:,:,:), b(:,:,:)",
                """\
  real(8), allocatable, target :: r(:,:,:)
  real(8), allocatable :: a(:,:,:), b(:,:,:)
  real(8), pointer :: pr(:,:,:)""",
            ),
            (
                "    bnorm = 0\n",
                """\
    bnorm = 0
    pr => r
""",
            ),
            ("          t = abs(b(i,j,k))", "          t = abs(pr(i,j,k))"),
        ],
        # u shares t's storage: the second nest, which takes no assignment of
        # t, would read the t that the first left.
        [
            (
                "    real(8) :: t\n",
                """\
    real(8) :: t, u
    equivalence (t, u)
""",
            ),
            (
                "          bnorm = max(bnorm, t)",
                "          bnorm = max(bnorm, u)",
            ),
        ],
    ],
)
def test_nest_that_another_name_reaches_into_is_not_split(edits):
    assert _is_split(RESIDUAL)
    assert not _is_split(_edit(RESIDUAL, edits))


# A module whose function counts its calls.
COUNTERS = dedent("""\
    module counters
      implicit none
      integer :: calls = 0
    contains
      real(8) function pick(x)
        real(8), intent(in) :: x
        calls = calls + 1
        pick = x
      end function
    end module counters
    """)


def test_routine_calls_function_its_own_use_statement_brings():
    # The host's pick only computes its result; the routine's USE statement
    # brings the pick of counters, which hides it, and both nests would call
    # that one.
    hidden = _edit(
        INNER,
        [
            (
                "  subroutine residual(bnorm, r)\n",
                """\
  subroutine residual(bnorm, r)
    use counters, only: pick
""",
            ),
            (
                "          t = abs(b(i,j,k))",
                "          t = pick(abs(b(i,j,k)))",
            ),
            (
                "end module solve\n",
                dedent("""\
                      real(8) function pick(x)
                        real(8), intent(in) :: x
                        pick = x
                      end function
                    end module solve
                    """),
            ),
        ],
    )
    assert not _is_split(hidden, [COUNTERS])

    # Without that USE statement the call is the host's.
    assert _is_split(
        hidden.replace("    use counters, only: pick\n", ""), [COUNTERS]
    )


def test_function_that_plain_use_statement_brings_hides_hosts_array():
    # The routine's USE statement, without ONLY, brings the pick of
    # counters, which counts its calls, and it hides the host's array pick:
    # both nests would call it.
    hidden = _edit(
        INNER,
        [
            (
                "  integer :: nx, ny, nz, calls = 0\n",
                """\
  integer :: nx, ny, nz, calls = 0
  real(8) :: pick(10) = 0
""",
            ),
            (
                "  subroutine residual(bnorm, r)\n",
                """\
  subroutine residual(bnorm, r)
    use counters
""",
            ),
            (
                "          t = abs(b(i,j,k))",
                "          t = abs(b(i,j,k)) + pick(1)",
            ),
        ],
    )
    assert not _is_split(hidden, [COUNTERS])

    # Without that USE statement pick(1) is an element of the host's array.
    assert _is_split(hidden.replace("    use counters\n", ""), [COUNTERS])


# A module with a defined assignment, and a variable to use without it.
OVERLOADS = dedent("""\
    module overloads
      implicit none
      integer :: calls = 0
      real(8) :: scale = 1
      type cell
        real(8) :: v
      end type
      interface assignment(=)
        module procedure assign
      end interface
    contains
      subroutine assign(c, x)
        type(cell), intent(out) :: c
        real(8), intent(in) :: x
        calls = calls + 1
        c%v = x
      end subroutine
    end module overloads
    """)

# The same assignment, bound by the type.
BOUND = dedent("""\
    module overloads
      implicit none
      integer :: calls = 0
      real(8) :: scale = 1
      type cell
        real(8) :: v
      contains
        procedure :: assign
        generic :: assignment(=) => assign
      end type
    contains
      subroutine assign(c, x)
        class(cell), intent(out) :: c
        real(8), intent(in) :: x
        calls = calls + 1
        c%v = x
      end subroutine
    end module overloads
    """)


def test_assignment_that_may_call_routine_keeps_nest_whole():
    # The assignment of t, which both nests would hold, calls assign.
    def write_using(listed: str) -> str:
        return _edit(
            RESIDUAL,
            [
                (
                    """\
module solve
  implicit none
""",
                    f"""\
module solve
  use overloads{listed}
  implicit none
""",
                ),
                ("    real(8) :: t\n", "    type(cell) :: t\n"),
                (
                    "          bnorm = max(bnorm, t)",
                    "          bnorm = max(bnorm, t%v)",
                ),
            ],
        )

    assert not _is_split(write_using(""), [OVERLOADS])
    assert not _is_split(
        write_using(", only: cell, assignment(=)"), [OVERLOADS]
    )

    # A type binds its assignment wherever its objects are.
    assert not _is_split(write_using(", only: cell"), [BOUND])

    # A generic interface that the ONLY list does not name is not accessible:
    # the assignments of real numbers are intrinsic.
    assert _is_split(
        _edit(
            RESIDUAL,
            [
                (
                    """\
module solve
  implicit none
""",
                    """\
module solve
  use overloads, only: scale
  implicit none
""",
                )
            ],
        ),
        [OVERLOADS],
    )


OPENMP = dedent("""\
    module sums
      implicit none
      real(8), allocatable :: mass(:)
    contains
      real(8) function total() result(amount)
        integer :: q
        amount = 0
        !$omp parallel do private(q) &
        !$omp& reduction(+: amount)
        do q = 1, size(mass)
          amount = amount + mass(q)
        end do
        !$omp end parallel do
      end function total

      real(8) function odd() result(amount)
        integer :: q
        amount = 0
        !$omp parallel do reduction(+: amount)
        do q = 1, size(mass)
          amount = amount + erf(mass(q))
        end do
      end function odd
    end module sums
    """)


def test_preparation_carries_openmp_clause_to_rewrite_and_reports_what_compiled(
    tmp_path,
):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")

    source = tmp_path / "sums.f90"
    source.write_text(OPENMP)
    record = configure_sources(
        [source], ["sums::total"], tmp_path / "configured", fortran=fortran
    )
    text = Path(record["sources"][0]["prepared"]["path"]).read_text()

    # The directive of the selected function is gone, its clause stays; the
    # other function is untouched.
    assert (
        """\
    !$fort reduction(+: amount) private(q)

    do q = 1, size(mass)"""
        in text
    )
    assert text.count("!$omp") == 1
    assert [
        row["routine"] for row in record["sources"][0]["serialized_directives"]
    ] == ["sums::total"] * 3

    prepared, prepared_texts = prepare_sources(
        tmp_path, (source,), ("sums::*",), fortran=fortran
    )
    compiled, kept = prepared["reductions"]
    assert (
        compiled["routine"],
        compiled["variables"],
        compiled["compiled"],
    ) == ("sums::total", ["amount"], True)

    # ERF is not among the functions a compiled nest may call, so that loop runs
    # on the host as before.
    assert (kept["routine"], kept["compiled"]) == ("sums::odd", False)
    assert "erf" in kept["reason"].lower()
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"]) == (2, 3)

    # Its original nest stays with the host, for why its rewritten nests do not
    # compile.
    (rejected,) = summary["rejected"]
    assert rejected["routine"] == "sums::odd"
    assert (
        rejected["reason"]
        == "its sums in parts do not compile: " + kept["reason"]
    )

    # The record of the entries the sources call holds none of the reduction
    # that stays on the host, though one of its nests compiled.
    (package,) = json.loads((tmp_path / "prepared/packages.json").read_text())
    assert [item["entry_nests"]["routine"] for item in package["entries"]] == [
        "sums::total"
    ] * 2
    text = prepared_texts["sums.f90"]
    assert "logical, parameter :: fort_red1_compiled = .true.\n" in text
    assert "logical, parameter :: fort_red2_compiled = .false.\n" in text
    odd = read_routine_text(text, "odd")

    # Its rewritten nests are left as plain text behind the switch; the original
    # asks for the array it reads.
    assert "fort_device_run" not in odd
    assert "call resident%publish()" not in odd
    asked = odd.index(
        "if (fort_host1) call resident%observe([ &\n          resident%held(mass)])"
    )
    assert asked < odd.index("amount = amount + erf(mass(q))")


@pytest.mark.parametrize(
    ("lower", "upper", "step", "final", "count"),
    [
        ("2147483640+3*j", "2147483646", 1, 2147483647, 5),
        ("-2147483640-3*j", "-2147483646", -1, -2147483647, 5),
        ("-1+(j-1)*2147483647", "1-(j-1)*2147483647", 1, 2147483646, 3),
    ],
)
def test_short_last_row_preserves_count_and_final_iterator(
    tmp_path, lower, upper, step, final, count
):
    source = dedent(f"""\
        module m
        implicit none
        contains
        subroutine count_points()
          integer s,j,i
          s=0
          do j=1,2
            do i={lower},{upper},{step}
              s=s+1
            end do
          end do
          print *,i,s
        end subroutine
        end module
        program main
          use m
          call count_points()
        end program
        """)
    text, (record,) = lower_reductions(source, ["m::count_points"])
    assert "tag" in record
    active = text.replace(
        "!$fort active(fort_red1_now)", "fort_red1_now = .true."
    )
    for name, program in [("original", source), ("slots", active)]:
        result = run_fortran_program(
            tmp_path / name, [program], ["-O0", "-ffree-line-length-none"]
        )
        assert list(map(int, result.split())) == [final, count]


def test_unused_openmp_library_does_not_hide_reduction_intrinsics():
    text = INNER.replace("  implicit none", "  !$ use omp_lib\n  implicit none")
    assert _is_split(text)
    assert not _is_split(
        text.replace("use omp_lib", "use omp_lib, only: abs => omp_get_wtime")
    )
    assert not _is_split(text, ["module omp_lib\nend module\n"])


@pytest.mark.parametrize("name", ["nx", "omp_threads", "openmp_version"])
def test_split_checks_names_from_conditional_openmp_import(name):
    settings = dedent("""\
        module settings
          !$ use OMP_LIB
          integer :: nx
        end module
        """)
    text = INNER.replace(
        "  implicit none", f"  use settings, only: {name}\n  implicit none"
    )
    text = text.replace("integer :: nx, ny", "integer :: ny").replace(
        "1, nx", f"1, {name}"
    )
    assert _is_split(text, [settings]) == (name == "nx")


def test_listed_reduction_folds_whole_triangular_domain(tmp_path):
    source = (
        LISTED.replace("real(8) :: flux", "real(8) :: flux = 1")
        .replace(
            "type(point), pointer :: points(:)", "type(point) :: points(3)"
        )
        .replace("integer :: i, j, k", "integer :: i, j, k, row")
        .replace(
            "do k = 1, size(faces(i, j)%points)",
            "do row = 1, 3\n          do k = row, 3",
        )
        .replace("points(k)%flux", "points(k)%flux\n          end do")
    )
    text, (record,) = lower_reductions(source, ["walls::through"])
    assert record.get("listed")
    active = text.replace(
        "!$fort active(fort_red1_now)", "fort_red1_now = .true."
    )
    main = RESIDENT / "reduction_rewrite/listed_main.f90"
    for name, program in [("original", source), ("slots", active)]:
        result = run_fortran_program(
            tmp_path / name, [program], ["-ffree-line-length-none"], main=main
        )
        assert float(result) == 12 * 6
