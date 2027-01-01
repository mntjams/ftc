"""
Resident preparation reports what it found at lines of the user's sources, not
of the copies it prepares from them.
"""

import re
from itertools import product
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.associations import expand_associations
from compiler.resident.helpers import prepare_helpers
from compiler.resident.project import Assumption
from compiler.source_analysis.line_maps import follow_line_map, trace_changes
from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.source_paths import RESIDENT

# A loop that accumulates a maximum of an element that another iteration
# updates: no pass rewrites the reduction, and the nest stays on the host.
MIXED_REDUCTION = dedent("""\
    module m
    implicit none
    contains
    subroutine step(x)
      real(8), contiguous, intent(inout) :: x(:)
      real(8) :: s
      integer :: i
      s = 0
      !$omp parallel do reduction(max:s)
      do i = 1, size(x)
        s = max(s, abs(x(1)))
        x(i) = x(i) + 1
      end do
      !$omp end parallel do
      print *, s
    end subroutine
    end module
    """)


def _read_span(record) -> tuple[str, int, int]:
    """Read a record's file name and its first and last line."""
    return (
        Path(record["source"]).name,
        record["first_line"],
        record["last_line"],
    )


def _read_line(record) -> tuple[str, int]:
    """Read a record's file name and line."""
    return Path(record["source"]).name, record["line"]


def _list_named_files(value) -> list[str]:
    """
    List what a report, or a part of it, names as a file: each ``source`` of a
    record, and each reason, which may begin with a file and line.
    """
    if isinstance(value, list):
        return [name for item in value for name in _list_named_files(item)]
    if not isinstance(value, dict):
        return []
    named = [
        str(found)
        for key, found in value.items()
        if key in {"source", "reason"}
    ]
    named += [str(reason) for reason in value.get("inside", ())]
    return named + [
        name
        for key, found in value.items()
        if key not in {"sources", "entries"}
        for name in _list_named_files(found)
    ]


def _assert_names_no_prepared_file(prepared, directory: Path) -> None:
    """No record or reason names a file the preparation wrote."""
    copies = str(directory / "prepared")
    assert [
        name for name in _list_named_files(prepared) if copies in name
    ] == []


def test_rejected_nest_and_declined_reduction_name_original_lines(
    tmp_path: Path,
) -> None:
    prepared = prepare_sources(
        tmp_path, {"m.f90": MIXED_REDUCTION}, ("m::step",)
    ).project

    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["source"] == str(tmp_path / "m.f90")
    assert _read_span(rejected) == ("m.f90", 10, 13)
    (reduction,) = prepared["reductions"]
    assert (reduction["source"], reduction["line"]) == (
        str(tmp_path / "m.f90"),
        10,
    )
    _assert_names_no_prepared_file(prepared, tmp_path)


def test_reduction_alone_names_its_loop_line(tmp_path: Path) -> None:
    source = MIXED_REDUCTION.replace("    x(i) = x(i) + 1\n", "")
    assert source != MIXED_REDUCTION
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))

    (reduction,) = prepared.project["reductions"]
    assert _read_line(reduction) == ("m.f90", 10)
    _assert_names_no_prepared_file(prepared.project, tmp_path)


def test_nests_after_splits_keep_their_loop_lines(tmp_path: Path) -> None:
    # Each split adds lines, so that those of the last loops lie past the end of
    # the source.
    loop = dedent("""\
        !$omp parallel do reduction(max:s)
        do i = 1, size(x)
          s = max(s, abs(x(i)))
          y(i) = x(i) + 1
        end do
        !$omp end parallel do
        """)
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x, y, s)
        real(8), contiguous, intent(inout) :: x(:), y(:)
        real(8), intent(inout) :: s
        integer :: i
        @LOOPS@
        end subroutine
        end module
        """).replace("@LOOPS@\n", loop * 3)
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))

    lines = [record["line"] for record in prepared.project["reductions"]]
    assert sorted(lines) == [9, 9, 15, 15, 21, 21]


def test_nests_stand_at_lines_of_their_files_around_includes(tmp_path: Path):
    # Each nest reads what the iteration before wrote: it stays on the host.
    (tmp_path / "sizes.h").write_text(
        dedent("""\
            integer, parameter :: a = 1
            integer, parameter :: b = 2
            integer, parameter :: c = 3
            """)
    )
    (tmp_path / "shift.h").write_text(
        dedent("""\
            subroutine shift(y)
              real(8), intent(inout) :: y(:)
              integer :: i
              do i = 2, size(y)
                y(i) = y(i - 1) * b
              end do
            end subroutine
            """)
    )
    source = dedent("""\
        module m
        implicit none
        #include "sizes.h"
        contains
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
          do i = 2, size(x)
            x(i) = x(i - 1) + a
          end do
        end subroutine
        #include "shift.h"
        end module
        """)
    prepared = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step", "m::shift")
    ).project

    assert sorted(
        _read_span(item) for item in prepared["selection"]["rejected"]
    ) == [("m.f90", 8, 10), ("shift.h", 4, 6)]
    _assert_names_no_prepared_file(prepared, tmp_path)


def test_lines_that_preprocessor_removes_leave_nest_at_its_line(
    tmp_path: Path,
):
    source = dedent("""\
        module m
        implicit none
        #define SCALE 2
        contains
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
        #ifdef UNUSED
          x = 0
          x = 1
        #endif
          do i = 2, size(x)
            x(i) = x(i - 1) * SCALE
          end do
        end subroutine
        end module
        """)
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    (rejected,) = prepared.project["selection"]["rejected"]
    assert _read_span(rejected) == ("m.f90", 12, 14)
    _assert_names_no_prepared_file(prepared.project, tmp_path)


def test_statements_of_shared_line_keep_it_and_lines_after_it(
    tmp_path: Path,
):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x, y)
          real(8), intent(inout) :: x(:), y(:)
          integer :: i
          real(8) :: a, b
          a = 1; b = 2; y = a
          do i = 2, size(x)
            x(i) = x(i - 1) + a + b
          end do
        end subroutine
        end module
        """)
    prepared = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    project = prepared.project

    (rejected,) = project["selection"]["rejected"]
    assert _read_span(rejected) == ("m.f90", 9, 11)
    assert [_read_line(item) for item in project["array_statements"]] == [
        ("m.f90", 8)
    ]
    _assert_names_no_prepared_file(project, tmp_path)


def test_nest_after_compiled_reduction_keeps_its_lines(tmp_path: Path):
    source = dedent("""\
        module r
        implicit none
        contains
        subroutine step(x, y)
          real(8), intent(inout) :: x(:), y(:)
          real(8) :: s
          integer :: i
          s = 0
          !$omp parallel do reduction(+:s)
          do i = 1, size(x)
            s = s + x(i)
          end do
          !$omp end parallel do
          do i = 2, size(y)
            y(i) = y(i - 1) + s
          end do
          print *, s
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"r.f90": source}, ("r::step",)).project

    (reduction,) = project["reductions"]
    assert _read_line(reduction) == ("r.f90", 10)
    assert reduction["compiled"] is True
    (rejected,) = project["selection"]["rejected"]
    assert _read_span(rejected) == ("r.f90", 14, 16)
    _assert_names_no_prepared_file(project, tmp_path)


@pytest.mark.parametrize("folder", ["plain", "with blank"])
def test_error_in_inlined_helper_names_its_line_and_call(
    tmp_path: Path, folder: str
):
    tmp_path = tmp_path / folder
    source = dedent("""\
        module h
        implicit none
        contains
        subroutine bump(v)
          real(8), intent(inout) :: v
          integer :: k
          v = v + 1; k = 2
          v = v * missing
        end subroutine
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
          do i = 1, size(x)
            call bump(x(i))
          end do
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"h.f90": source}, ("h::step",)).project

    (rejected,) = project["selection"]["rejected"]
    path = tmp_path / "h.f90"
    assert _read_span(rejected) == ("h.f90", 13, 15)
    assert rejected["reason"] == (
        f"{path}:8 (inlined through step at {path}:14 -> bump): "
        "unknown or undeclared variable missing"
    )


def test_nest_written_for_array_assignment_names_assignment_line(
    tmp_path: Path,
):
    # A 64-bit integer is not a type the entries take: the nest written for
    # the second assignment stays on the host, and the audit finds it.
    source = dedent("""\
        module sums
        integer :: n
        integer(8) :: wide
        contains
        subroutine step(a, b)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        integer :: i
        do i = 1, n
        a(i) = a(i) + 1
        enddo
        b = a
        a = a * wide
        end subroutine
        end module
        """)
    project = prepare_sources(
        tmp_path, {"sums.f90": source}, ("sums::step",)
    ).project

    copy, scaled = project["array_statements"]
    assert (copy["line"], scaled["line"], scaled["lowered"]) == (11, 12, False)
    (finding,) = project["audit"]
    assert _read_span(finding) == ("sums.f90", 12, 12)
    _assert_names_no_prepared_file(project, tmp_path)


def test_nest_written_for_assignment_before_another_keeps_its_line(
    tmp_path: Path,
):
    source = dedent("""\
        module sums
        integer(8) :: wide
        contains
        subroutine step(a, b)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        a = a * wide
        b = a
        end subroutine
        end module
        """)
    project = prepare_sources(
        tmp_path, {"sums.f90": source}, ("sums::step",)
    ).project

    assert [
        (item["line"], item.get("lowered"))
        for item in project["array_statements"]
    ] == [(6, False), (7, True)]
    (finding,) = project["audit"]
    assert _read_span(finding) == ("sums.f90", 6, 6)


def test_reduction_whose_parts_do_not_compile_stays_at_its_lines(
    tmp_path: Path,
):
    # A 64-bit integer is not a type the entries take: the sums in parts do not
    # compile, and the original nest is rejected.
    source = dedent("""\
        module m
        implicit none
        integer(8) :: wide
        contains
        subroutine step(x, y)
          real(8), contiguous, intent(inout) :: x(:), y(:)
          real(8) :: s
          integer :: i
          s = 0
          !$omp parallel do reduction(+:s)
          do i = 1, size(x)
            s = s + x(i) * wide
          end do
          !$omp end parallel do
          y = y + s
          print *, s
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",)).project

    (reduction,) = project["reductions"]
    assert (reduction["line"], reduction["compiled"]) == (11, False)
    assert [_read_span(item) for item in project["selection"]["rejected"]] == [
        ("m.f90", 11, 13)
    ]
    _assert_names_no_prepared_file(project, tmp_path)


# A nest that reads the lists of points through a routine of another source,
# and a nest beside that routine: gathering the first changes the other source
# before the second is gathered.
GATHERING = RESIDENT / "original_lines/gathering"


def test_gathers_name_lines_of_sources_another_gather_changed(
    tmp_path: Path,
):
    project = prepare_sources(
        tmp_path,
        (GATHERING / "user.f90", GATHERING / "walls.f90"),
        ("user::interpolate", "walls::local"),
    ).project

    assert sorted(_read_line(item) for item in project["gathered_lists"]) == [
        ("user.f90", 7),
        ("walls.f90", 25),
    ]
    _assert_names_no_prepared_file(project, tmp_path)


def test_malformed_directive_names_original_line(tmp_path: Path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x)
          real(8), intent(inout) :: x(:)
          integer :: i
          do i = 1, size(x)
            x(i) = x(i) + 1
          end do
          !$fort sync
        end subroutine
        end module
        """)
    place = f"line 10 of {tmp_path / 'm.f90'}"
    with pytest.raises(
        ValueError,
        match=re.escape(f"Unknown residency directive on {place}: sync"),
    ):
        prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))


def test_nest_of_specialization_names_lines_it_copies(tmp_path: Path):
    source = dedent("""\
        module m
        implicit none
        integer, parameter :: periodic = 1
        contains
        subroutine step(u, n, bc)
          real(8), intent(inout) :: u(0:)
          integer, intent(in) :: n, bc
          integer :: i
          if (bc == periodic) then
            u(0) = u(n)
          else
            u(0) = 0
          end if
          do i = 2, n
            u(i) = u(i - 1) + 1
          end do
        end subroutine
        end module
        """)
    assumption = Assumption(("m::step",), ("bc == periodic",))
    project = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step",), assumptions=(assumption,)
    ).project

    # The nest stands in the body and in its specialization.
    assert [_read_span(item) for item in project["selection"]["rejected"]] == [
        ("m.f90", 14, 16)
    ] * 2
    _assert_names_no_prepared_file(project, tmp_path)


def test_nest_of_pruned_copy_names_lines_it_copies(tmp_path: Path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine scale(x, f)
          real(8), intent(inout) :: x(:)
          real(8), optional, intent(in) :: f
          integer :: i
          do i = 2, size(x)
            x(i) = x(i - 1) + 1
          end do
          if (present(f)) x = x * f
        end subroutine
        subroutine run(x)
          real(8), intent(inout) :: x(:)
          call scale(x)
        end subroutine
        end module
        """)
    project = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::run", "m::scale")
    ).project

    assert [
        (item["routine"], *_read_span(item))
        for item in project["selection"]["rejected"]
    ] == [
        ("m::scale", "m.f90", 8, 10),
        ("m::scale_fort_1", "m.f90", 8, 10),
    ]


def test_nest_of_included_file_is_alternative_of_lines_around_include(
    tmp_path: Path,
):
    (tmp_path / "nest.h").write_text(
        dedent("""\
            do i = 2, size(x)
              x(i) = x(i - 1) + 1
            end do
            """)
    )
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine step(x, y)
          real(8), intent(inout) :: x(:), y(:)
          integer :: i
          y = 0
        #include "nest.h"
          do i = 2, size(y)
            y(i) = y(i - 1) + 1
          end do
        end subroutine
        end module
        """)
    project = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",)).project

    # The nests were one entry first, from ``y = 0`` to the last END DO; each
    # rejection is an alternative of it, in the file that holds it.
    rejected = project["selection"]["rejected"]
    assert [
        (
            *_read_span(item),
            [
                (
                    Path(span["source"]).name,
                    span["first_line"],
                    span["last_line"],
                )
                for span in item.get("alternative_of", ())
            ],
        )
        for item in rejected
    ] == [
        ("nest.h", 1, 3, [("m.f90", 7, 11)]),
        ("m.f90", 9, 11, [("m.f90", 7, 11)]),
    ]


ASSOCIATE = RESIDENT / "original_lines/associate.f90"


class Outcome(NamedTuple):
    """What a report says of a statement or construct in `associate.f90`."""

    routine: str
    line: int

    # The ``reason`` that the statement stays, or else the record's
    # ``lowered``, ``loops`` or ``names``.
    result: object


def _list_outcomes(records) -> list[Outcome]:
    """Read the outcome that each record gives."""
    return [
        Outcome(
            record["routine"].removeprefix("associate::"),
            record["line"],
            record.get("reason")
            or record.get("lowered")
            or record.get("loops")
            or record.get("names"),
        )
        for record in records
    ]


def test_statements_of_associate_keep_their_lines(tmp_path: Path):
    project = prepare_sources(tmp_path, (ASSOCIATE,), ("associate::*",)).project

    in_where = "it stands in a WHERE construct, which allows no loop"
    in_forall = "it stands in a FORALL statement, which allows no loop"
    assert _list_outcomes(project["array_statements"]) == [
        Outcome("sections", 8, True),
        Outcome("sections", 9, True),
        Outcome("whole", 17, True),
        Outcome("whole", 19, True),
        Outcome("nested", 35, True),
        Outcome("continued", 45, True),
        Outcome("where_construct", 54, in_where),
        Outcome("forall_statement", 64, in_forall),
        Outcome("conditional_where", 72, True),
        Outcome("no_associate_name", 80, True),
        Outcome("after_element", 89, True),
        Outcome("after_comment", 98, True),
    ]
    assert _list_outcomes(project["section_operations"]) == [
        Outcome("reduction", 26, ["sum"]),
        Outcome("in_loop", 108, ["sum"]),
        Outcome("comment_in_loop", 120, ["sum"]),
        Outcome("nested_in_loop", 132, ["sum"]),
        Outcome("continued_in_loop", 145, ["sum"]),
        Outcome("no_associate_name_in_loop", 156, ["sum"]),
    ]

    # The constructs in loops are named by their own lines.
    assert _list_outcomes(project["associations"]) == [
        Outcome("in_loop", 107, ["c"]),
        Outcome("comment_in_loop", 118, ["c"]),
        Outcome("nested_in_loop", 130, ["c"]),
        Outcome("nested_in_loop", 131, ["d"]),
        Outcome("continued_in_loop", 143, ["c", "d"]),
        Outcome("no_associate_name_in_loop", 155, ["c"]),
    ]

    # The host assigns the reduction's result at the line of the sum.
    assert ("associate.f90", 26, 26) in map(_read_span, project["audit"])
    sources = {
        record["source"]
        for report in (
            "array_statements",
            "section_operations",
            "associations",
            "audit",
        )
        for record in project[report]
    }
    assert sources == {str(ASSOCIATE)}
    _assert_names_no_prepared_file(project, tmp_path)


# An ASSOCIATE construct with blocks around and in it, and another routine with
# one.
# Each marked statement adds its own line number, which the rewrites keep.
MARKED = dedent("""\
    module work
    implicit none
    type :: cell
    integer :: v, w
    end type
    contains
    subroutine step(cells, a, b, k, n)
    integer, intent(in) :: k, n, b(n, n)
    integer, intent(inout) :: a(n, n)
    type(cell), intent(inout), target :: cells(n)
    type(cell), pointer :: p
    integer :: i
    @BESIDE@
    @ASSOCIATE@
    @BESIDE@
    a(:, 1) = b(:, 1) + @LINE@
    end subroutine step
    subroutine step_later(cells, a, b, k, n)
    integer, intent(in) :: k, n, b(n, n)
    integer, intent(inout) :: a(n, n)
    type(cell), intent(inout), target :: cells(n)
    type(cell), pointer :: p
    integer :: i
    @BESIDE@
    associate (c => b)
    a(:, 6) = c(:, 6) + @LINE@
    end associate
    end subroutine step_later
    end module work
    """)
PLAIN_ASSOCIATE = dedent("""\
    associate (c => b, d => a)
    @FIRST@
    d(:, 2) = c(:, 2) + @LINE@
    end associate""")
CONTINUED_ASSOCIATE = dedent("""\
    associate (c => b, &
      d => a)
    @FIRST@
    d(:, 2) = c(:, 2) + @LINE@
    end associate""")
NESTED_ASSOCIATE = dedent("""\
    associate (c => b)
    associate (d => a)
    @FIRST@
    d(:, 2) = c(:, 2) + @LINE@
    end associate
    end associate""")
LABELLED_ASSOCIATE = dedent("""\
    10 associate (c => b, d => a)
    @FIRST@
    d(:, 2) = c(:, 2) + @LINE@
    20 end associate""")
COMMENTED_ASSOCIATE = dedent("""\
    ! note
    associate (c => b, d => a)
    @FIRST@
    d(:, 2) = c(:, 2) + @LINE@
    end associate""")

LOOP = dedent("""\
    do i = 1, n
    @ASSOCIATE@
    end do""")
SELECT_CASE = dedent("""\
    select case (k)
    case (1)
    a(:, 3) = b(:, 3) + @LINE@
    case default
    a(:, 3) = 2 * b(:, 3) + @LINE@
    case (2)
    a(:, 3) = 3 * b(:, 3) + @LINE@
    a(:, 4) = 4 * b(:, 4) + @LINE@
    end select""")
LOOPS = dedent("""\
    do i = 1, n
    p => cells(i)
    p%v = p%w + @LINE@
    p%w = b(i, 1) + @LINE@
    end do
    do i = 1, n
    if (b(i, 1) > 3) cycle
    a(i, 1) = b(i, 1) + @LINE@
    end do""")
SECOND_ASSOCIATE = dedent("""\
    associate (e => b)
    a(:, 4) = e(:, 4) + @LINE@
    end associate""")


class RewriteCase(NamedTuple):
    """An ASSOCIATE construct and what the passes rewrite in and beside it."""

    construct: str
    place: str

    # What the body begins with, a key of ``FIRST``.
    first: str

    # What stands before and after the construct, a key of ``BESIDE``.
    beside: str


CONSTRUCTS = {
    "plain": PLAIN_ASSOCIATE,
    "continued": CONTINUED_ASSOCIATE,
    "nested": NESTED_ASSOCIATE,
    "commented": COMMENTED_ASSOCIATE,
    "labelled": LABELLED_ASSOCIATE,
}
PLACES = {"outside": "@ASSOCIATE@", "in_loop": LOOP}
FIRST = {
    "renamed": "a(:, 5) = c(:, 5) + @LINE@",
    "kept": "a(:, 5) = b(:, 5) + @LINE@",
    "comment": "! note",
    "cases": SELECT_CASE,
}
BESIDE = {
    "nothing": "",
    "cases": SELECT_CASE,
    "loops": LOOPS,
    "associate": SECOND_ASSOCIATE,
}
REWRITE_CASES = PairwiseCases(
    valid=(
        RewriteCase(*names)
        for names in product(CONSTRUCTS, PLACES, FIRST, BESIDE)
    ),
    defaults=(
        RewriteCase("plain", "in_loop", "renamed", "nothing"),
        RewriteCase("plain", "outside", "renamed", "cases"),
        RewriteCase("plain", "outside", "renamed", "loops"),
        RewriteCase("plain", "outside", "renamed", "associate"),
        RewriteCase("plain", "outside", "kept", "nothing"),
        RewriteCase("plain", "in_loop", "comment", "loops"),
        RewriteCase("plain", "outside", "cases", "associate"),
        RewriteCase("continued", "outside", "renamed", "cases"),
        RewriteCase("continued", "in_loop", "kept", "loops"),
        RewriteCase("continued", "outside", "comment", "associate"),
        RewriteCase("continued", "in_loop", "cases", "nothing"),
        RewriteCase("nested", "outside", "renamed", "loops"),
        RewriteCase("nested", "in_loop", "kept", "associate"),
        RewriteCase("nested", "outside", "comment", "nothing"),
        RewriteCase("nested", "in_loop", "cases", "cases"),
        RewriteCase("commented", "in_loop", "renamed", "associate"),
        RewriteCase("commented", "outside", "kept", "cases"),
        RewriteCase("commented", "in_loop", "comment", "nothing"),
        RewriteCase("commented", "outside", "cases", "loops"),
        RewriteCase("labelled", "outside", "renamed", "nothing"),
        RewriteCase("labelled", "in_loop", "kept", "cases"),
        RewriteCase("labelled", "outside", "comment", "cases"),
        RewriteCase("labelled", "in_loop", "comment", "associate"),
        RewriteCase("labelled", "outside", "cases", "loops"),
    ),
    exhaustive_env="FORT_TEST_ORIGINAL_LINES_EXHAUSTIVE",
)


def test_rewrite_cases_cover_pairs():
    # The helpers pass traces no step that rewrites a loop left by CYCLE.
    # What it traced before such a step is lost unless it notes all it changed.
    REWRITE_CASES.assert_coverage(
        required=[RewriteCase("plain", "outside", "renamed", "loops")]
    )


@pytest.mark.parametrize("case", REWRITE_CASES.select(), ids="-".join)
def test_written_out_associate_keeps_lines_beside_other_rewrites(case):
    construct = PLACES[case.place].replace(
        "@ASSOCIATE@", CONSTRUCTS[case.construct]
    )
    source = (
        MARKED.replace("@BESIDE@", BESIDE[case.beside])
        .replace("@ASSOCIATE@", construct)
        .replace("@FIRST@", FIRST[case.first])
    )
    marked = source.count("@LINE@")
    source = "".join(
        line.replace("@LINE@", str(number))
        for number, line in enumerate(source.splitlines(keepends=True), 1)
    )
    with trace_changes():
        text, _ = expand_associations(source, ["work::*"])
        text, _ = prepare_helpers(text, ["work::*"])
        lines = follow_line_map(
            source, range(1, len(source.splitlines()) + 1), text
        )
    assert "associate (" not in text

    marks = {
        line: int(written.rsplit("+ ", 1)[1])
        for line, written in zip(lines, text.splitlines(), strict=True)
        if written.startswith(("a(", "cells(i)%"))
    }
    assert len(marks) == marked
    assert all(line == mark for line, mark in marks.items()), marks


@pytest.mark.parametrize(
    "pointing",
    [
        "p => cells(i)",
        dedent("""\
            p => &
              cells(i)"""),
    ],
    ids=["one_line", "continued"],
)
def test_statement_after_element_pointer_keeps_its_line(
    tmp_path: Path, pointing
):
    source = dedent("""\
        module work
        implicit none
        type :: cell
        integer :: v, w
        end type
        contains
        subroutine step(cells, b, n)
        integer, intent(in) :: n, b(n, n)
        type(cell), intent(inout), target :: cells(n)
        type(cell), pointer :: p
        integer :: i
        do i = 1, n
        @POINTING@
        p%v = p%w
        p%w = sum(b)
        end do
        end subroutine step
        end module work
        """).replace("@POINTING@", pointing)
    project = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    ).project
    (record,) = project["section_operations"]
    line = source.splitlines().index("p%w = sum(b)") + 1
    assert _read_line(record) == ("work.f90", line)


def test_statements_of_select_case_keep_their_lines(tmp_path: Path):
    # The default moves behind the longer case.
    source = dedent("""\
        module work
        implicit none
        contains
        subroutine step(a, b, k, n)
        integer, intent(in) :: k, n, b(n, n)
        integer, intent(inout) :: a(n, n)
        select case (k)
        case default
        a(:, 1) = b(:, 1)
        case (1)
        a(:, 2) = b(:, 2)
        a(1, 1) = 0
        a(:, 3) = b(:, 3)
        end select
        end subroutine step
        end module work
        """)
    project = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    ).project
    assert sorted(map(_read_line, project["array_statements"])) == [
        ("work.f90", 9),
        ("work.f90", 11),
        ("work.f90", 13),
    ]
    (finding,) = project["audit"]
    assert _read_span(finding) == ("work.f90", 12, 12)


@pytest.mark.parametrize("default", ["", "case default"], ids=["", "default"])
def test_array_in_selector_keeps_line_of_select_case(tmp_path: Path, default):
    source = dedent("""\
        module work
        implicit none
        type :: cell
        integer :: v, w
        end type
        contains
        subroutine step(cells, a, n)
        integer, intent(in) :: n
        integer, intent(inout) :: a(n, n)
        type(cell), intent(inout), target :: cells(n)
        integer :: x
        do x = 1, n
        cells(x)%v = 2
        end do
        x = 0
        select case (cells(1)%v)
        @DEFAULT@
        case (1)
        x = 1
        case (2)
        x = 2
        end select
        a(1, 1) = x
        end subroutine step
        end module work
        """).replace("@DEFAULT@", default)
    project = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    ).project

    # Each branch reads the selector: from SELECT CASE to the last CASE.
    lines = source.splitlines()
    span = (
        "work.f90",
        lines.index("select case (cells(1)%v)") + 1,
        lines.index("case (2)") + 1,
    )
    assert span in map(_read_span, project["audit"])
