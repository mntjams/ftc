"""
Host code that runs between entries, at run time: the native results, and no
publication of every value.

An entry that declines every call (its index values repeat) runs its
statements on the host between entries that keep their arrays; a host
statement changes a field of the elements of an array of derived type between
entries that bind the field; a loop that control may leave changes an array
between entries that keep it. Each gets the arrays it touches and nothing
else: where nothing is let go, the device allocates no more for many steps
than for a few.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    count_launches,
    run_program,
)

pytestmark = pytest.mark.cuda

DECLINING = dedent("""\
    module work
      implicit none
      integer :: n
    contains
      subroutine step(a, b, idx)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        integer, contiguous, intent(in) :: idx(:)
        integer :: i
        do i = 1, n
          a(i) = a(i) + 1
        end do
        n = n + 0
        do i = 1, n
          b(idx(i)) = b(idx(i)) + a(i)
        end do
        n = n + 0
        do i = 1, n
          a(i) = 0.5d0 * a(i) + 0.01d0 * b(i)
        end do
      end subroutine
    end module
    """)

FIELDS = dedent("""\
    module work
      implicit none
      integer :: n
      type point
        real(8) :: x, w
      end type
      type(point), allocatable :: pts(:)
    contains
      subroutine step(a, b, idx)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        integer, contiguous, intent(in) :: idx(:)
        integer :: i
        do i = 1, size(pts)
          pts(i)%x = pts(i)%x + pts(i)%w
        end do
        pts(2)%x = 3 * pts(2)%x
        do i = 1, size(pts)
          pts(i)%w = 0.5d0 * pts(i)%w + 0.1d0 * pts(i)%x
        end do
        a(1) = a(1) + sum(b(idx(1:1)))
      end subroutine
    end module
    """)

LEAVING = dedent("""\
    module work
      implicit none
      integer :: n
    contains
      subroutine step(a, b, idx)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        integer, contiguous, intent(in) :: idx(:)
        integer :: i
        do i = 1, n
          a(i) = a(i) + b(i)
        end do
        n = n + 0
        do i = 1, n
          a(i) = 0.5d0 * a(i)
          if (a(i) > 1d30) stop 'too large'
        end do
        n = n + 0
        do i = 1, n
          b(i) = b(i) + 0.1d0 * a(i)
        end do
      end subroutine
    end module
    """)

# GNU Fortran stops with an internal error if the domain is asked about `words`.
CHARACTERS = dedent("""\
    module work
      implicit none
      integer :: n
      character(3) :: words(2) = 'old'
    contains
      subroutine step(a, b, idx)
        real(8), contiguous, intent(inout) :: a(:), b(:)
        integer, contiguous, intent(in) :: idx(:)
        call name_step(a, words)
        b(idx(1)) = a(1)
      end subroutine
      subroutine name_step(a, words)
        real(8), intent(inout) :: a(:)
        character(3), intent(inout) :: words(:)
        integer :: i
        do i = 1, size(a)
          a(i) = 0.5d0 * a(i)
        end do
        print *, words
        words(1) = 'new'
      end subroutine
    end module
    """)

MAIN = dedent("""\
    program main
      use work
      implicit none
      real(8), allocatable :: a(:), b(:)
      integer, allocatable :: idx(:)
      integer :: steps, s, i
      character(32) :: argument
      call get_command_argument(1, argument)
      read(argument, *) steps
      n = 64
      allocate(a(n), b(n), idx(n))
      do i = 1, n
        a(i) = sin(0.1d0 * i)
        b(i) = cos(0.2d0 * i)
        idx(i) = 1 + mod(i, 7)
      end do
      {setup}
      !$fort enter
      do s = 1, steps
        call step(a, b, idx)
      end do
      !$fort leave
      print '(2es24.16)', sum(a), sum(b)
      {report}
      !$fort close
    end program
    """)


class Case(NamedTuple):
    """The module of a case, and what the main program adds for it."""

    # The source of the module `work`, whose `step` the program calls.
    work: str

    # The statements that stand for `{setup}` in MAIN, before the stay.
    setup: str

    # The statements that stand for `{report}` in MAIN, after the stay.
    report: str


CASES = {
    "declining": Case(DECLINING, "", ""),
    "fields": Case(
        FIELDS,
        dedent("""\
            allocate(pts(n))
              do i = 1, n
                pts(i)%x = i
                pts(i)%w = 1d0 / i
              end do"""),
        "print '(2es24.16)', sum(pts%x), sum(pts%w)",
    ),
    "leaving": Case(LEAVING, "", ""),
    "characters": Case(CHARACTERS, "", ""),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_host_code_between_entries_takes_what_it_touches(
    tmp_path, case, resident_builder
):
    work, setup, report = CASES[case]
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": work},
        {"main": MAIN.replace("{setup}", setup).replace("{report}", report)},
        ("work::*",),
    )
    assert not any(
        "publish" in Path(row["resident"]).read_text()
        for row in prepared["sources"]
        if row["changed"]
    )

    few, short = run_program(
        binaries["main"], 3, FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    many, long = run_program(
        binaries["main"], 12, FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert few == run_program(binaries["main-native"], 3, cwd=tmp_path).output
    assert many == run_program(binaries["main-native"], 12, cwd=tmp_path).output
    assert count_launches(long) > 0
    if case != "fields":
        # Nothing is let go between the steps: the arrays keep their device
        # storage.
        assert count_events(short, "allocate") == count_events(long, "allocate")
