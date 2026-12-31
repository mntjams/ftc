"""
A line map follows a text through a change: each line keeps the place in the
user's sources of the line it came from.
"""

from textwrap import dedent

import pytest

from compiler.ir import FileLine
from compiler.source_analysis.editing import Edit, apply_edits
from compiler.source_analysis.line_maps import (
    carry_line_map,
    follow_line_map,
    locate_mentions,
    trace_changes,
)

NEST = dedent("""\
    s = 0

    do i = 1, n
      s = s + x(i)
    end do

    print *, s
    """)


def _carry(before: str, after: str) -> list[int]:
    """Carry the map of ``before`` as lines 11, 12, ... of ``a.f90``."""
    line_map = [
        FileLine("a.f90", 11 + index)
        for index in range(len(before.splitlines()))
    ]
    return [place.line for place in carry_line_map(before, line_map, after)]


def test_kept_and_changed_lines_keep_their_places():
    after = NEST.replace("x(i)", "x(i) * 2")
    assert _carry(NEST, after) == [11, 12, 13, 14, 15, 16, 17]


def test_lines_written_for_one_take_its_place():
    before = dedent("""\
        x = 0
        n = 1
        """)
    after = dedent("""\
        do i = 1, size(x)
          x(i) = 0
        end do
        n = 1
        """)
    assert _carry(before, after) == [11, 11, 11, 12]


def test_statements_split_from_shared_line_take_its_place():
    before = dedent("""\
        a = 1; b = 2
        c = 3
        """)
    after = dedent("""\
        a = 1
        b = 2
        c = 3
        """)
    assert _carry(before, after) == [11, 11, 12]


def test_lines_written_around_nest_belong_to_it():
    # A switch before the nest: the blank line before it does not take them.
    after = dedent("""\
        s = 0

        if (on) then
          call sum_parts(s)
        else
        do i = 1, n
          s = s + x(i)
        end do
        end if

        print *, s
        """)
    assert _carry(NEST, after) == [11, 12, 13, 13, 13, 13, 14, 15, 15, 16, 17]


def test_deleted_lines_leave_no_place():
    assert _carry(NEST, NEST.replace("print *, s\n", "")) == [
        11,
        12,
        13,
        14,
        15,
        16,
    ]


def test_map_of_another_text_is_refused():
    with pytest.raises(ValueError, match="line map"):
        carry_line_map("a = 1\n", (), "a = 2\n")


def test_mentions_of_lines_are_located():
    text = (
        "/work/x.f90:8 (inlined through run at /work/x.f90:3 -> f): "
        "accesses at /work/y.f90:4"
    )
    moved = locate_mentions(
        text, lambda place: FileLine(place.path + ".orig", place.line + 100)
    )
    assert moved == (
        "/work/x.f90.orig:108 (inlined through run at /work/x.f90.orig:103"
        " -> f): accesses at /work/y.f90.orig:104"
    )


def test_traced_edits_give_written_lines_their_statements():
    # Compared line by line, the nest would take the line after the
    # assignment too.
    before = dedent("""\
        a = a * w
        b = a
        print *, b
        """)
    nest = dedent("""\
        do i = 1, n
          a(i) = a(i) * w
        end do
        """)
    edits = [
        Edit(1, 1, nest.splitlines(keepends=True)),
        Edit.insert_after(2, ["end if\n"]),
    ]
    with trace_changes():
        after = "".join(apply_edits(before.splitlines(keepends=True), edits))
        followed = follow_line_map(before, (11, 12, 13), after)
    assert followed == (11, 11, 11, 12, 12, 13)


def test_mentions_of_paths_with_blanks_are_located():
    text = "/work/a b/x.f90:8: accesses at /work/a b/x.f90:9 and /other.f90:3"
    moved = locate_mentions(
        text,
        lambda place: (
            FileLine("/src/x.f90", place.line - 5)
            if place.path == "/work/a b/x.f90"
            else place
        ),
    )
    assert moved == "/src/x.f90:3: accesses at /src/x.f90:4 and /other.f90:3"
