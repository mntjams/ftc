"""
In a nest, an assignment of a section of an array component becomes the loops
it stands for.
"""

import sys
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.resident.array_statements import lower_section_operations
from compiler.resident.helpers import prepare_helpers
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    run_before_and_after,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT

FRAMES = RESIDENT / "section_operations/frames.f90"

FRAMES_MAIN = RESIDENT / "section_operations/frames_main.f90"

# The routines whose assignment becomes loops, with its line.
LOOPS = {
    "fill_whole": 19,
    "fill_part": 30,
    "fill_fixed": 41,
    "double": 52,
    "copy_in": 64,
    "copy_out": 76,
    "fill_nested": 87,
    "fill_associate": 99,
    "fill_type": 111,
    "fill_surface": 122,
    "fill_plain_part": 155,
}

# The routines whose assignment the front end takes as it stands.
KEPT = ("fill_constant", "fill_plain")

RECORDS = [
    *(
        {
            "routine": f"frames::{name}",
            "line": line,
            "loops": ["assignment"],
        }
        for name, line in LOOPS.items()
    ),
    {
        "routine": "frames::shift",
        "line": 166,
        "reason": "it reads other elements of d % u than it assigns",
    },
    {
        "routine": "frames::scale",
        "line": 177,
        "reason": "d % factor is a pointer and may share storage with another array: d % u",
    },
]


def test_component_sections_become_one_entry_each(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (FRAMES,), ("frames::*",))
    assert prepared["section_operations"] == [
        {**record, "source": str(FRAMES)} for record in RECORDS
    ]

    # What loops would give other values for stays on the host.
    assert prepared["selection"]["entries"] == len(LOOPS) + len(KEPT)
    assert [
        record["routine"] for record in prepared["selection"]["rejected"]
    ] == ["frames::shift", "frames::scale"]


class Changed(NamedTuple):
    """The array that a routine changes."""

    array: str

    # What then stands in it at `(:, 2, 2)`.
    # Every other element keeps the number that the program gave it.
    column: list[float]


CHANGED = {
    "fill_whole": Changed("d%u", [0, 0, 0, 0, 0, 0]),
    "fill_part": Changed("d%u", [25, 26, 0, 0, 0, 30]),
    "fill_fixed": Changed("d%v", [0, 0, 0]),
    "double": Changed("d%u", [50, 52, 54, 56, 58, 60]),
    "copy_in": Changed("d%u", [125, 126, 127, 128, 129, 130]),
    "copy_out": Changed("u", [25, 26, 27, 28, 29, 30]),
    "fill_nested": Changed("d%in%u", [0, 0, 0, 0]),
    "fill_associate": Changed("d%u", [0, 0, 0, 0, 0, 0]),
    "fill_type": Changed("d%u", [0, 0, 0, 0, 0, 0]),
    "fill_surface": Changed("d%surface(1)", [-sys.float_info.max] * 4),
    "fill_constant": Changed("d%u", [25, 26, 0, 0, 0, 30]),
    "fill_plain": Changed("u", [0, 0, 0, 0, 0, 0]),
    "fill_plain_part": Changed("u", [0, 0, 0, 128, 129, 130]),
    "shift": Changed("d%u", [25, 26, 27, 27, 28, 30]),
    "scale": Changed("d%u", [625, 650, 675, 700, 725, 750]),
}


def check_changed_columns(output):
    """Check what each routine wrote at `(:, 2, 2)`."""
    columns = {}
    for line in output.splitlines():
        routine, array, i, j, *values = line.split()
        columns[routine, array, int(i), int(j)] = list(map(float, values))
    assert {
        routine: changed._replace(column=columns[routine, changed.array, 2, 2])
        for routine, changed in CHANGED.items()
    } == CHANGED


def test_component_loops_give_native_values(tmp_path):
    source = FRAMES.read_text()

    # This writes out the ASSOCIATE around a nest.
    expanded, _ = prepare_helpers(source, ["frames::*"])
    lowered, records = lower_section_operations(expanded, ["frames::*"])
    assert [(record["routine"], record.get("loops")) for record in records] == [
        (record["routine"], record.get("loops")) for record in RECORDS
    ]
    before, after = (
        run_fortran_program(tmp_path / name, [text], main=FRAMES_MAIN)
        for name, text in (("before", source), ("after", lowered))
    )

    # The output has every element of every array after each call.
    assert after == before
    check_changed_columns(after)


@pytest.mark.cuda
def test_device_gives_component_values_host_gives(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FRAMES,),
        {"main": FRAMES_MAIN},
        ("frames::*",),
    )
    output = check_queue_modes(
        binaries, "main", tmp_path, launches=len(LOOPS) + len(KEPT)
    )
    check_changed_columns(output)


# The line of the first statement that `write_frame_source` takes.
FIRST_STATEMENT = 28


def write_frame_source(statements):
    """Write a module whose nest runs `statements`."""
    return dedent("""\
        module frames
          implicit none
          type cell
            real(8), allocatable :: u(:,:,:)
            real(8), pointer :: factor
          end type cell
          type, extends(cell) :: frame
            real(8), allocatable :: v(:,:,:)
            integer, allocatable :: k(:,:,:)
            real(8), pointer :: p(:,:,:)
            integer, pointer :: m
            type(cell) :: in
            type(cell), allocatable :: maybe
            type(cell), pointer :: far
            type(cell) :: parts(3,8,8)
            real(8) :: scale
          end type frame
        contains
          subroutine step(d, e, cells, u, n)
            class(frame), intent(inout), target :: d, e
            type(cell), intent(inout) :: cells(:)
            real(8), intent(inout) :: u(:,:,:)
            integer, intent(in) :: n
            real(8) :: w(3)
            integer :: i, j
            do j = 2, n
              do i = 2, n
        {body}
              end do
            end do
          end subroutine step
          elemental real(8) function halve(x)
            real(8), intent(in) :: x
            halve = x / 2
          end function halve
          integer function count_ones(d)
            class(frame), intent(in) :: d
            count_ones = count(d%k == 1)
          end function count_ones
        end module frames
        """).format(body=indent(dedent(statements), "        "))


def check_kept_section(statements, place, reason):
    """
    Check that the assignment at the line `place` of `statements` stays with
    its reason.
    """
    source = write_frame_source(statements)
    text, records = lower_section_operations(source, ["frames::step"])
    assert records == [
        {
            "routine": "frames::step",
            "line": FIRST_STATEMENT + place - 1,
            "reason": reason,
        }
    ]
    assert text == source


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        (
            "d%u(2:n,i,j) = d%cell%u(1:n-1,i,j)",
            "it reads other elements of d % u than it assigns",
        ),
        (
            "d%u(:,i,j) = d%u(:,i,j) / d%u(1,i,j)",
            "it reads scalar elements of d % u while assigning to it",
        ),
        (
            "d%k(:,d%k(1,1,1),j) = 0",
            "it reads d % k in a subscript while assigning to it",
        ),
        (
            "d%u(:,i,j) = e%u(:,i,j)",
            "e % u may share storage with d % u",
        ),
        (
            "d%p(:,i,j) = 0",
            "d % p is a pointer and may share storage with another array",
        ),
        (
            "u(:,i,j) = d%far%u(:,i,j)",
            "d % far % u belongs to the target of a pointer and may share storage with another array",
        ),
        (
            "cells(i)%u(:,i,j) = 0",
            "cells(i) % u belongs to an array of objects",
        ),
        (
            "d%parts(:,i,j) = d%in",
            "d % parts is of a derived type",
        ),
        (
            "w = d%u(:,i,j)",
            "it assigns no array of this file: d % u",
        ),
        (
            "d%u(:,i,j) = matmul(d%v(:,:,j), u(:,i,j))",
            "the intrinsic matmul is not applied element by element: d % u",
        ),
        (
            "d%u(:,i,j) = halve(d%u(:,i,j))",
            "it may call a function: halve(d % u(:, i, j))",
        ),
        (
            "10 d%u(:,i,j) = 0",
            "it is labelled or shares its line with another statement: d % u",
        ),
    ],
)
def test_unsafe_component_section_stays_and_is_named(statement, reason):
    check_kept_section(statement, 1, reason)


POINTED = "is a pointer and may share storage with another array"


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        # In the value.
        ("d%u(:,i,j) = d%u(:,i,j) * d%factor", f"d % factor {POINTED}: d % u"),
        ("u(:,i,j) = u(:,i,j) * d%factor", f"d % factor {POINTED}"),
        (
            "d%u(:,i,j) = min(u(:,i,j), -d%factor)",
            f"d % factor {POINTED}: d % u",
        ),
        (
            "d%u(:,i,j) = d%factor * sum(u(:,i,j))",
            f"d % factor {POINTED}: d % u",
        ),
        ("d%u(:,i,j) = d%in%factor", f"d % in % factor {POINTED}: d % u"),
        ("d%u(:,i,j) = d%maybe%factor", f"d % maybe % factor {POINTED}: d % u"),
        ("d%u(:,i,j) = e%factor", f"e % factor {POINTED}: d % u"),
        # In a subscript.
        ("d%k(:,d%m,j) = 0", f"d % m {POINTED}: d % k"),
        ("d%k(:,i,j) = int(u(:,d%m,j))", f"d % m {POINTED}: d % k"),
        # In a bound or a step.
        ("d%k(d%m:n,2:n,j) = 0", f"d % m {POINTED}: d % k"),
        ("d%k(1:d%m,2:n,j) = 0", f"d % m {POINTED}: d % k"),
        ("d%k(1:n:d%m,2:n,j) = 0", f"d % m {POINTED}: d % k"),
        ("d%k(1:n,2:n,j) = int(u(d%m:n,2:n,j))", f"d % m {POINTED}: d % k"),
        # A function may read them as well.
        (
            "d%k(1:count_ones(d),2:n,j) = 0",
            "it may call a function: count_ones(d): d % k",
        ),
    ],
)
def test_component_section_stays_beside_read_of_changed_value(
    statement, reason
):
    # The loops would read a value again after they have changed it.
    check_kept_section(statement, 1, reason)


# The program defines the assignment of a LOGICAL value to an INTEGER array, and
# what an object adds to an array.
DEFINING = dedent("""\
    module colors
      implicit none
      type color
        real(8) :: red = 5
      end type color
      type cell
        integer, allocatable :: k(:,:)
        real(8), allocatable :: u(:,:)
        character(2), allocatable :: c(:,:)
        logical, allocatable :: l(:,:)
      end type cell
      interface assignment(=)
        module procedure set_count, set_color
      end interface
      interface operator(+)
        module procedure add_color
      end interface
    contains
      subroutine set_count(k, flag)
        integer, intent(out) :: k(:)
        logical, intent(in) :: flag
        k = merge(size(k), 0, flag)
      end subroutine set_count
      subroutine set_color(u, c)
        real(8), intent(out) :: u(:)
        type(color), intent(in) :: c
        u = c%red * size(u)
      end subroutine set_color
      function add_color(u, c) result(total)
        real(8), intent(in) :: u(:)
        type(color), intent(in) :: c
        real(8) :: total(size(u))
        total = u + size(u) * c%red
      end function add_color
      subroutine step(d, flag, c, n)
        type(cell), intent(inout) :: d
        logical, intent(in) :: flag
        type(color), intent(in) :: c
        integer, intent(in) :: n
        integer :: j
        do j = 1, 2
          {}
        end do
      end subroutine step
    end module colors
    """)

DEFINING_MAIN = dedent("""\
    program main
      use colors
      implicit none
      type(cell) :: d
      allocate(d%k(3,2), d%u(3,2), d%c(3,2), d%l(3,2))
      d%k = 1; d%u = 2; d%c = 'ab'; d%l = .false.
      call step(d, .true., color(), 3)
      print '(6i3,6f6.1,6a3,6l2)', d%k, d%u, d%c, d%l
    end program main
    """)

NO_NUMBERS = "only numbers assigned to numbers and LOGICAL values to LOGICAL variables become loops"
CALLS = "it may call a function: d % u(1 : n, j) + c"


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        ("d%k(1:n,j) = flag", f"{NO_NUMBERS}: d % k"),
        ("d%k(:,j) = flag", f"{NO_NUMBERS}: d % k"),
        ("d%u(1:n,j) = c", f"{NO_NUMBERS}: d % u"),
        ("d%u(1:n,j) = d%u(1:n,j) + c", CALLS),
        ("d%c(1:n,j) = 'pq'", f"{NO_NUMBERS}: d % c"),
        ("d%u(1:n,j) = abs(d%u(1:n,j) + c)", CALLS),
        ("d%k(1:n,j) = int(d%u(1:n,j)) * 2", None),
        ("d%u(1:n,j) = d%k(1:n,j) * 0.5d0", None),
        ("d%l(1:n,j) = d%u(1:n,j) > 1 .or. flag", None),
    ],
)
def test_defined_assignment_of_component_stays(tmp_path, statement, reason):
    source = DEFINING.format(statement)
    text, records = lower_section_operations(source, ["colors::step"])
    assert [record.get("reason") for record in records] == [reason]
    before, after = run_before_and_after(tmp_path, source, DEFINING_MAIN, text)
    assert after == before


@pytest.mark.parametrize(
    ("statements", "reason"),
    [
        (
            """\
            where (u(:,i,j) > 0)
              d%u(:,i,j) = 0
            end where""",
            "it stands in a WHERE construct, which allows no loop: d % u",
        ),
        (
            """\
            associate (u => e%v)
              d%u(:,i,j) = u(:,i,j)
            end associate""",
            "u has another meaning in a construct around it: d % u",
        ),
        (
            """\
            block; real(8), pointer :: u(:,:,:)
              d%u(:,i,j) = u(:,i,j)
            end block""",
            "u has another meaning in a construct around it: d % u",
        ),
    ],
)
def test_construct_keeps_component_section(statements, reason):
    check_kept_section(statements, 2, reason)


@pytest.mark.parametrize(
    "statement",
    [
        "d%u(1:3,i,j) = 0",
        "d%u(i:i+2,1,j) = d%scale * d%v(1:3,i,j)",
        "u(1:3,i,j) = d%v(1:3,i,j)",
        "w = d%u(1:3,i,j)",
        "d%u(1:3,i,j) = w(:)",
        "d%u(1:3,i,j) = (/ 1, 2, 3 /)",
        "u(:,i,d%k(1,1,1)) = 0",
    ],
)
def test_front_end_keeps_assignment_it_takes(statement):
    source = write_frame_source(statement)
    assert lower_section_operations(source, ["frames::step"]) == (source, [])


@pytest.mark.parametrize(
    ("statement", "loops"),
    [
        ("d%u(n:1:-1,i,j) = u(1:n,i,j)", ["assignment"]),
        ("d%u(1:n:2,i,j) = d%scale * d%v(2:n+1:2,i,j)", ["assignment"]),
        ("d%cell%u(:,i,j) = 2 * d%u(:,i,j)", ["assignment"]),
        ("d%in%u(:,i,j) = d%u(:,i,d%k(i,j,1))", ["assignment"]),
        ("d%u(-1:4,i,j) = u(:,i,j)", ["assignment"]),
        ("d%v(:,:,j) = u(:,:,j) + d%u(:,:,i)", ["assignment"]),
        (
            "d%u(1:3,i,j) = u(1:n,i,j) * sum(u(:,i,j))",
            ["sum", "assignment"],
        ),
        (
            "if (i > 2) d%u(:,i,j) = d%v(:,i,j) * sum(u(:,i,j))",
            ["sum", "assignment"],
        ),
    ],
)
def test_component_operands_keep_their_places(tmp_path, statement, loops):
    source = write_frame_source(statement)
    text, records = lower_section_operations(source, ["frames::step"])
    assert records == [
        {"routine": "frames::step", "line": FIRST_STATEMENT, "loops": loops}
    ]

    before, after = run_before_and_after(
        tmp_path,
        source,
        RESIDENT / "section_operations/frame_step_main.f90",
        text,
    )
    assert after == before
