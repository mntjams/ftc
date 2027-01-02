"""
A **Nest** stays on the host where the **Routine** may read a value that an
**Entry** or a rewritten Nest would discard.
"""

import re
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.frontend import control_flow
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.resident_host_entries_support import (
    run_routines,
    write_module,
    write_nest,
    write_routine,
)
from compiler.tests.source_paths import RESIDENT

NESTS = {
    kind: write_nest(kind)
    for kind in ("PLAIN", "MAXIMUM", "HISTOGRAM", "MAXIMUM_AND_UPDATE")
} | {
    # From these bounds, the host can restore ``i``.
    "PRIVATE_ARRAY": write_nest("PLAIN", "w(2)").replace("size(x)", "5"),
}


class Example(NamedTuple):
    """
    A routine of ``statements``, where the keys of ``NESTS`` stand for a
    **Nest**.

    At first, ``k`` is 1, and ``n`` and ``w`` are 0.
    """

    statements: str

    # What the routine leaves in ``y(1)``, and how many Entries it runs.
    y: int = 5
    launches: int = 0

    declarations: str = "integer :: p"
    internal: str = ""

    def write(self, name: str) -> str:
        """Write the routine."""
        statements = dedent(self.statements)
        for nest, text in NESTS.items():
            pattern = rf"\b{nest}\n"
            statements = re.sub(pattern, text, statements)
        return write_routine(
            name,
            f"w = 0\n{statements}{self.internal}",
            dedent(self.declarations) + "\ninteger :: w(2)",
        )


_MODULES = [
    RESIDENT / "later_reads" / name
    for name in ("assignments.f90", "callbacks.f90", "generics.f90")
]
_DECLARATIONS = dedent("""\
    integer :: totals(5) = 0
    interface fetch
      module procedure fetch_total
    end interface
    """)
_CALLED = dedent("""\
    subroutine fetch_total(place, value)
      integer, intent(in) :: place
      integer, intent(out) :: value
      value = totals(place)
    end subroutine
    subroutine set_all(values)
      integer, intent(out) :: values(:)
      values = 3
    end subroutine
    subroutine set_value(value)
      integer, intent(out) :: value
      value = 3
    end subroutine
    subroutine store(value, y)
      integer, intent(in) :: value
      integer, intent(inout) :: y(:)
      y(1) = value
    end subroutine
    subroutine add_one(value, report)
      integer, intent(inout) :: value
      procedure(), optional :: report
      value = value + 1
    end subroutine
    subroutine set_some(n, values)
      integer, intent(in) :: n
      integer, intent(out) :: values(n)
      values = 3
    end subroutine
    integer function get_next(value)
      integer, intent(in) :: value
      get_next = value + 100
    end function
    """)

# Internal routines that name ``p``.
_SHOW = dedent("""\
    contains
    subroutine show()
      y(1) = p
    end subroutine
    """)
_ADD = dedent("""\
    contains
    integer function add(left, right)
      type(count), intent(in) :: left
      integer, intent(in) :: right
      add = p + left%value + right
    end function
    """)
_SET = dedent("""\
    contains
    subroutine set_from(left, right)
      integer, intent(out) :: left
      type(count), intent(in) :: right
      left = p + right%value
    end subroutine
    """)

# The module has a routine of this name too.
_STORE = dedent("""\
    contains
    subroutine set_value(value)
      integer, intent(inout) :: value
      y(1) = value
    end subroutine
    """)

# The values that a loop or another name still reads.
READ = {
    "case_of_first_trip": Example("""\
        do trip = 1, 2
          select case (trip)
          case (1)
            p = 3
          end select
          y(1) = p
          MAXIMUM
        end do
        """),
    # The bound of this Nest keeps the host from restoring its variable.
    "variable_of_loop": Example(
        """\
        i = 0
        do trip = 1, 2
          y(1) = i
          PLAIN
        end do
        """,
        y=6,
    ),
    "internal_routine": Example(
        """\
        p = 0
        MAXIMUM
        call show()
        """,
        internal=_SHOW,
    ),
    "routine_pointer": Example(
        """\
        p = 0
        run => show
        MAXIMUM
        call run()
        """,
        declarations="""\
        integer :: p
        procedure(), pointer :: run
        """,
        internal=_SHOW,
    ),
    "routine_of_defined_operator": Example(
        """\
        PLAIN
        y(1) = none + 0
        """,
        declarations="""\
        use counts, only: count
        integer :: p
        type(count) :: none
        interface operator(+)
          procedure add
        end interface
        """,
        internal=_ADD,
    ),
    "routine_of_defined_assignment": Example(
        """\
        PLAIN
        y(1) = none
        """,
        declarations="""\
        use counts, only: count
        integer :: p
        type(count) :: none
        interface assignment(=)
          procedure set_from
        end interface
        """,
        internal=_SET,
    ),
    "routine_of_generic_name": Example(
        """\
        PLAIN
        call get(p)
        """,
        declarations="""\
        integer :: p
        interface get
          procedure set_value
        end interface
        """,
        internal=_STORE,
    ),
    "routine_of_generic_name_from_other_module": Example(
        """\
        PLAIN
        call get(p)
        y(1) = p
        """,
        declarations="""\
        use numbers, only: set_value
        integer :: p
        interface get
          procedure set_value
        end interface
        """,
    ),
    # Both interfaces of ``put`` hold, and ``p`` is no LOGICAL.
    "generic_name_of_two_interfaces": Example(
        """\
        PLAIN
        call put(p)
        y(1) = p
        """,
        y=10,
        declarations="""\
        use doubling
        use flags, only: put_logical
        integer :: p
        interface put
          procedure put_logical
        end interface
        """,
    ),
    "generic_name_of_block_and_routine": Example(
        """\
        PLAIN
        block
          use flags
          call put(p)
        end block
        y(1) = p
        """,
        y=10,
        declarations="""\
        use doubling
        integer :: p
        """,
    ),
    # These run the ``fetch`` of the module.
    # The one that USE brings takes other arguments.
    "generic_name_with_other_arguments": Example(
        """\
        do i = 1, 5
          totals(i) = 3 * x(i)
        end do
        call fetch(2, p)
        y(1) = p
        """,
        y=3,
        launches=1,
        declarations="""\
        use ones
        integer :: p
        """,
    ),
    "generic_name_with_other_keywords": Example(
        """\
        do i = 1, 5
          totals(i) = 4 * x(i)
        end do
        block
          use switches
          call fetch(place=2, value=p)
        end block
        y(1) = p
        """,
        y=4,
        launches=1,
    ),
    "generic_name_after_other_loop": Example(
        """\
        do i = 1, 5
          totals(i) = 6 * x(i)
        end do
        do i = 1, 5
          hist(i) = 2
        end do
        call fetch(2, p)
        y(1) = p
        """,
        y=6,
        launches=1,
        declarations="""\
        use ones
        integer :: p
        """,
    ),
    "generic_name_in_other_branch": Example(
        """\
        if (k == 1) then
          do i = 1, 5
            totals(i) = 7 * x(i)
          end do
        else
          call fetch(2, p)
          y(1) = p
        end if
        """,
        y=0,
        launches=1,
        declarations="""\
        use ones
        integer :: p
        """,
    ),
    "routine_given_earlier": Example(
        """\
        call keep(show)
        PLAIN
        call call_kept()
        """,
        declarations="""\
        use callbacks
        integer :: p
        """,
        internal=_SHOW,
    ),
    "routine_that_pointer_kept": Example(
        """\
        kept => show
        PRIVATE_ARRAY
        call kept()
        """,
        declarations="""\
        use callbacks
        integer :: p
        """,
        internal=_SHOW.replace("= p", "= w(2)"),
    ),
    "saved": Example(
        """\
        y(1) = p
        MAXIMUM
        """,
        y=0,
        declarations="integer, save :: p = 0",
    ),
    "set_by_data": Example(
        """\
        y(1) = p
        HISTOGRAM
        """,
        y=0,
        declarations="""\
        integer :: p
        data p /0/
        """,
    ),
    "set_by_data_of_block": Example(
        """\
        block
          integer :: p
          data p /0/
          y(1) = p
          PLAIN
        end block
        """,
        y=0,
    ),
    "array_set_by_data_of_block": Example(
        """\
        block
          integer :: w(2)
          data w /2 * 0/
          y(1) = w(2)
          PRIVATE_ARRAY
        end block
        """,
        y=0,
    ),
    "saved_in_block": Example(
        """\
        block
          integer :: p, calls = 0
          save p
          if (calls > 0) y(1) = p
          calls = calls + 1
          PLAIN
        end block
        """,
        y=0,
    ),
    "array_saved_in_block": Example(
        """\
        block
          integer :: w(2), calls = 0
          save
          if (calls > 0) y(1) = w(2)
          calls = calls + 1
          PRIVATE_ARRAY
        end block
        """,
        y=0,
    ),
    "namelist": Example(
        """\
        p = 0
        MAXIMUM
        write (text, nml=group)
        if (any(index(text, '5') > 0)) y(1) = 5
        """,
        declarations="""\
        integer :: p
        character(40) :: text(3)
        namelist /group/ p
        """,
    ),
    "equivalence": Example(
        """\
        p = 0
        MAXIMUM
        y(1) = r
        """,
        declarations="""\
        integer :: p, r
        equivalence (p, r)
        """,
    ),
    "pointer": Example(
        """\
        p = 0
        r => p
        MAXIMUM
        y(1) = r
        """,
        declarations="""\
        integer, target :: p
        integer, pointer :: r
        """,
    ),
    "associate_name": Example("""\
        p = 0
        associate (r => p)
          MAXIMUM
          y(1) = r
        end associate
        """),
    "associate_name_beside_value": Example("""\
        associate (r => p, next => n + 1)
          PLAIN
          y(1) = r
        end associate
        """),
    "associate_name_of_section": Example("""\
        associate (r => w(1:2))
          PRIVATE_ARRAY
          y(1) = r(2)
        end associate
        """),
    "associate_name_in_construct_with_exit": Example("""\
        part: associate (r => w)
          PRIVATE_ARRAY
          if (k == 2) exit part
          y(1) = r(2)
        end associate part
        """),
    "associate_name_in_later_nest": Example(
        """\
        associate (r => p, next => n + 1)
          PLAIN
          do i = 1, 5
            hist(i) = r
          end do
          y(1) = hist(1)
        end associate
        """,
        launches=1,
    ),
    "associate_name_in_bound": Example("""\
        associate (r => p, next => n + 1)
          PLAIN
          y(1) = size([(n, n = 1, r)])
        end associate
        """),
    "associate_name_of_block_variable": Example("""\
        block
          integer :: p
          associate (r => p, next => n + 1)
            PLAIN
            y(1) = r
          end associate
        end block
        """),
    # The analysis follows no array of derived type in an array element.
    "variable_of_block_beside_unknown_object": Example(
        """\
        block
          integer :: p
          PLAIN
          y(1) = size(rows(k)%counts) * size([(n, n = 1, p)])
        end block
        """,
        declarations="""\
        use counts
        type row
          type(count) :: counts(1)
        end type
        type(row) :: rows(2)
        """,
    ),
    "name_in_nest": Example("""\
        n = 0
        associate (p => n)
          MAXIMUM
        end associate
        y(1) = n
        """),
    "other_variable_of_block": Example("""\
        p = 0
        MAXIMUM
        block
          integer :: p
          p = 3
        end block
        y(1) = p
        """),
    "part_of_array": Example("""\
        do trip = 1, 2
          y(1) = w(2)
          PRIVATE_ARRAY
          call set_some(1, w)
        end do
        """),
    "routine_that_block_names": Example("""\
        PLAIN
        block
          use numbers
          call set_value(p)
        end block
        y(1) = p
        """),
    # These assignments add to what ``p`` holds.
    "defined_assignment": Example(
        """\
        p = 0
        do trip = 1, 2
          y(1) = p
          PLAIN
          p = none
        end do
        """,
        declarations="""\
        use counts
        integer :: p
        type(count) :: none
        """,
    ),
    "defined_assignment_below_maximum": Example(
        """\
        MAXIMUM
        p = none
        y(1) = p
        """,
        declarations="""\
        use counts
        integer :: p
        type(count) :: none
        """,
    ),
    "result_of_either_module": Example(
        """\
        PLAIN
        block
          use numbers
          p = pick(k == 1)
        end block
        y(1) = p
        """,
        declarations="""\
        use counts
        integer :: p
        """,
    ),
}

# The next call reads what these keep.
READ |= {
    f"calls_{name}": Example(f"call {name}(x, y, s, hist, k)\n")
    for name in (
        "saved",
        "set_by_data",
        "set_by_data_of_block",
        "array_set_by_data_of_block",
        "saved_in_block",
        "array_saved_in_block",
    )
}

# The run of the routine above leaves 7 in ``totals``.
READ["calls_generic_name_in_other_branch"] = Example(
    """\
    x(2) = 2
    call generic_name_in_other_branch(x, y, s, hist, 1)
    call generic_name_in_other_branch(x, y, s, hist, 2)
    """,
    y=14,
    launches=1,
)

# Nothing reads the values that these Nests leave.
UNREAD = {
    "whole_array": Example(
        """\
        do trip = 1, 2
          y(1) = w(2)
          PRIVATE_ARRAY
          call set_all(w)
        end do
        """,
        y=3,
        launches=2,
    ),
    # No scope gives the generic name another routine, which sets p.
    "generic_name_of_one_routine": Example(
        """\
        PLAIN
        call fetch(2, p)
        y(1) = p
        """,
        y=0,
        launches=1,
    ),
    # FTC cannot match these arguments, but knows which routine runs.
    "routine_argument_left_out": Example(
        """\
        call add_one(n)
        PLAIN
        y(1) = n + x(2)
        """,
        y=3,
        launches=1,
    ),
    "name_declared_again": Example(
        """\
        associate (r => p, next => n + 1)
          PLAIN
          block
            integer :: r
            r = 3
            y(1) = r
          end block
        end associate
        """,
        y=3,
        launches=1,
    ),
    "variable_beside_one_set_by_data": Example(
        """\
        block
          integer :: p, calls
          data calls /0/
          PLAIN
        end block
        y(1) = x(2)
        """,
        y=2,
        launches=1,
    ),
    # The array ends with the BLOCK, before the epoch does.
    "array_beside_saved_variable": Example(
        """\
        block
          integer :: w(5), calls
          save calls
          do i = 1, 5
            w(i) = x(i) + 1
          end do
          do i = 1, 5
            x(i) = 2 * w(i)
          end do
        end block
        y(1) = x(2)
        """,
        y=4,
        launches=1,
    ),
    "other_variable_of_internal_routine": Example(
        """\
        PLAIN
        call show()
        """,
        y=3,
        launches=1,
        internal=_SHOW.replace("y(1)", "integer :: p\n  p = 3\n  y(1)"),
    ),
    # The module has a function of this name too, so the second Nest stays on
    # the host.
    "generic_name_in_later_nest": Example(
        """\
        if (k == 1) then
          PLAIN
          do i = 1, 5
            p = get(x(i))
            hist(i) = p
          end do
          y(1) = hist(1)
        else
          y(1) = p
        end if
        """,
        y=6,
        launches=1,
        declarations="""\
        integer :: p
        interface get
          procedure get_next
        end interface
        """,
        internal=dedent("""\
            contains
            pure integer function get_next(value)
              integer, intent(in) :: value
              get_next = value + 1
            end function
            """),
    ),
    "routine_that_sets_scalar": Example(
        """\
        PLAIN
        call set_value(p)
        y(1) = p
        """,
        y=3,
        launches=1,
    ),
    "routine_that_hides_generic_name": Example(
        """\
        PLAIN
        block
          use flags, only: put => put_three
          call put(p)
        end block
        y(1) = p
        """,
        y=3,
        launches=1,
        declarations="""\
        use doubling
        integer :: p
        """,
    ),
    "literal_beside_defined_assignment": Example(
        """\
        PLAIN
        p = 3
        y(1) = p
        """,
        y=3,
        launches=1,
        declarations="""\
        use counts
        integer :: p
        """,
    ),
    "result_beside_other_assignments": Example(
        """\
        PLAIN
        p = give_three()
        y(1) = p
        MAXIMUM
        p = give_three()
        y(1) = p
        """,
        y=3,
        launches=2,
        declarations="""\
        use points
        integer :: p
        """,
    ),
    # The assignment reads what the Nest left on the device.
    "array_read_by_defined_assignment": Example(
        """\
        do i = 1, 5
          base(i) = base(i) + x(i)
        end do
        p = 3
        block
          use numbers
          p = pick(k == 1)
        end block
        y(1) = p
        """,
        y=4,
        launches=1,
        declarations="""\
        use counts
        integer :: p
        """,
    ),
    # The loop runs on the host, with sums that the first Nest left on the
    # device.
    "histogram_in_case": Example(
        """\
        HISTOGRAM
        do trip = 1, 2
          select case (k + 1)
          case (2)
            HISTOGRAM
          end select
        end do
        y(1) = hist(5)
        """,
        y=3,
        launches=1,
    ),
    "array_beside_maximum": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        do trip = 1, 2
          associate (next => k + 1)
            MAXIMUM
            x(1) = x(1) + next
          end associate
        end do
        y(1) = x(1)
        """,
        y=1,
        launches=1,
    ),
    # **Host access** ahead of the inner loop has to name ``x``.
    "associate_name_in_access": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        associate (q => hist, before => s + 1)
          s = s + before
          do trip = 1, 2
            q(1) = q(1) + 1
            associate (q => x, next => s + 1)
              s = s + next
              q(2) = q(2) + next
            end associate
          end do
        end associate
        y(1) = x(2)
        """,
        y=8,
        launches=1,
    ),
    # The loop keeps its directive, in the branch of an IF.
    "observed_in_case": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        trip = 0
        do while (trip < 2)
          trip = trip + 1
          select case (k)
          case (1) ! One.
            !$fort observe(x)
            do i = 1, 5
              !$fort host
              hist(i) = hist(i) + x(i)
            end do
          end select
        end do
        y(1) = hist(5)
        """,
        y=12,
        launches=1,
    ),
    # This directive goes above the IF.
    "observed_above_case": Example(
        """\
        do i = 1, 5
          x(i) = x(i) + 1
        end do
        trip = 0
        do while (trip < 2)
          trip = trip + 1
          select case (k)
          !$fort observe(x)
          case (1)
            do i = 1, 5
              !$fort host
              hist(i) = hist(i) + x(i)
            end do
          end select
        end do
        y(1) = hist(5)
        """,
        y=12,
        launches=1,
    ),
    # The host restores the variable, which only the bounds decide.
    "variable_of_loop": Example(
        """\
        i = 0
        do trip = 1, 2
          y(1) = i
          do i = 1, 5
            x(i) = x(i) + 1
          end do
        end do
        """,
        y=6,
        launches=2,
    ),
}


# A split of these would leave both halves on the host.
WHOLE = {
    "read_below": Example("""\
        MAXIMUM_AND_UPDATE
        y(1) = p
        """),
    "read_in_loop": Example("""\
        do trip = 1, 2
          x(5) = 5
          MAXIMUM_AND_UPDATE
          y(1) = p
        end do
        """),
    "read_by_condition": Example("""\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          if (p > 1) s = max(s, x(i))
          x(i) = x(i) + 1
        end do
        y(1) = p
        """),
    "read_through_other": Example("""\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          n = p + 1
          s = max(s, n)
          x(i) = x(i) + 1
        end do
        y(1) = p
        """),
    "other_branch_sets": Example("""\
        if (k == 1) then
          MAXIMUM_AND_UPDATE
        else
          p = 3
        end if
        y(1) = p
        """),
}

# One half of these leaves the host, or may.
SPLIT = {
    "reduction_can_leave": Example(
        """\
        !$fort reduction(max: s) private(i)
        do i = 1, size(x)
          p = abs(x(i))
          s = max(s, x(i))
          x(i) = x(i) + 1
        end do
        y(1) = p
        """,
        launches=1,
    ),
    "set_before_read": Example(
        """\
        do trip = 1, 2
          MAXIMUM_AND_UPDATE
          p = 1
          y(1) = p
        end do
        """,
        y=1,
        launches=4,
    ),
    "unknown_read": Example("""\
        MAXIMUM_AND_UPDATE
        call store(p, y)
        """),
}


def _write_module(examples):
    routines = "".join(
        example.write(name) for name, example in examples.items()
    )
    modules = "".join(path.read_text() for path in _MODULES)
    return modules + write_module(_CALLED + routines, _DECLARATIONS)


@pytest.mark.native
@pytest.mark.parametrize(
    ("examples", "splits"),
    [(READ, False), (UNREAD, False), (WHOLE, False), (SPLIT, True)],
    ids=["read", "unread", "whole", "split"],
)
def test_program_with_entries_gives_original_values(
    tmp_path, host_runtime, examples, splits
):
    original, prepared, project = run_routines(
        tmp_path, _write_module(examples), [*examples], host_runtime
    )
    assert {name: run.values for name, run in prepared.items()} == {
        name: run.values for name, run in original.items()
    }
    assert {
        name: (run.values[0], run.launches) for name, run in prepared.items()
    } == {name: (each.y, each.launches) for name, each in examples.items()}
    assert {
        record["routine"]
        for record in project["reductions"]
        if "split" in record
    } == ({f"m::{name}" for name in examples} if splits else set())


def _collect_reasons(tmp_path, example, record):
    """Prepare one routine and collect the reasons that the report gives."""
    prepared, _ = prepare_sources(
        tmp_path,
        {"m.f90": _write_module({"step": example})},
        ("m::*",),
        minimum_nests=0,
    )
    records = {
        "entries": prepared["selection"]["rejected"],
        "reductions": prepared["reductions"],
    }
    return {item.get("reason") for item in records[record]}


UNKNOWN_READS = {
    "PLAIN": (
        "entries",
        "inline loop-written scalar is live after the entry nests",
    ),
    "PRIVATE_ARRAY": (
        "entries",
        "inline private array is live after the entry nests",
    ),
    "MAXIMUM": (
        "reductions",
        "p may be read after the nest and no private clause names it",
    ),
}


@pytest.mark.parametrize(
    ("example", "reason"),
    [
        (
            WHOLE["read_below"],
            "p is read after the nest and no private clause names it",
        ),
        (SPLIT["unknown_read"], UNKNOWN_READS["MAXIMUM"][1]),
    ],
    ids=["read", "call that may read"],
)
def test_report_names_scalar_of_reduction_that_stays(tmp_path, example, reason):
    assert reason in _collect_reasons(tmp_path, example, "reductions")


@pytest.mark.parametrize("nest", UNKNOWN_READS)
def test_unlisted_statement_keeps_nest_on_host(tmp_path, monkeypatch, nest):
    record, reason = UNKNOWN_READS[nest]
    example = Example(f"{nest}\nflush (6)\n")
    assert reason not in _collect_reasons(tmp_path / "listed", example, record)

    # FLUSH stands for a statement that nobody thought of.
    monkeypatch.setattr(
        control_flow, "_PLAIN", control_flow._PLAIN - {"Flush_Stmt"}
    )
    assert reason in _collect_reasons(tmp_path / "unlisted", example, record)


@pytest.mark.cuda
def test_device_run_gives_original_values(tmp_path, resident_builder):
    examples = {
        "case_of_first_trip": READ["case_of_first_trip"],
        "part_of_array": READ["part_of_array"],
        "generic_name_with_other_arguments": READ[
            "generic_name_with_other_arguments"
        ],
        "generic_name_with_other_keywords": READ[
            "generic_name_with_other_keywords"
        ],
        "variable_of_loop": UNREAD["variable_of_loop"],
        "whole_array": UNREAD["whole_array"],
    }
    calls = "\n".join(
        "x = [-4, 1, 2, -3, 5]; hist = 0; "
        f"call {name}(x, y, s, hist, 1); print '(11(i0, 1x))', y, x, hist"
        for name in examples
    )
    program = dedent(f"""\
        program main
          use m
          implicit none
          integer :: x(5), y(1), s, hist(5)
          s = 0
          !$fort enter
        {calls}
          !$fort leave
        end program
        """)
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": _write_module(examples)},
        {"main": program},
        tuple(f"m::{name}" for name in examples),
        minimum_nests=0,
    )
    output = check_queue_modes(
        binaries,
        "main",
        tmp_path,
        launches=sum(each.launches for each in examples.values()),
    )
    assert [int(line.split()[0]) for line in output.splitlines()] == [
        each.y for each in examples.values()
    ]
