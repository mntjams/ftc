"""
In a nest, an array operation of run-time extent becomes the loops it stands
for.
"""

from operator import itemgetter
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.array_statements import (
    _has_constant_extent,
    _read_affine_form,
    _Section,
    lower_array_statements,
    lower_section_operations,
)
from compiler.source_analysis.names import Modules, Names
from compiler.source_analysis.routines import list_routines
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    count_launches,
    find_fortran_compiler,
    prepare_sources,
    read_routine_text,
    run_before_and_after,
    run_twins,
    write_named_main,
    write_named_source,
)
from compiler.tests.source_paths import RESIDENT

FLOWS = (RESIDENT / "section_operations/flows.f90").read_text()


def test_reduction_of_run_time_extent_is_loop_that_adds_elements_in_order():
    text, records = lower_section_operations(FLOWS, ["flows::rate"])
    assert records == [
        {"routine": "flows::rate", "line": line, "loops": loops}
        for line, loops in (
            (15, ["sum"]),
            (19, ["sum"]),
            (23, ["assignment"]),
            (24, ["count"]),
            (28, ["sum"]),
        )
    ]
    rate = read_routine_text(text, "rate")

    # Each value is a scalar of the type of the elements, and each loop variable
    # an integer.
    assert (
        """\
  REAL(KIND = knd) :: fort_aop1
  REAL(KIND = knd) :: fort_aop2
  integer :: fort_aop4
"""
        in rate
    )
    assert (
        "  integer :: fort_aop1_1, fort_aop2_1, fort_aop2_2, fort_aop3_1, fort_aop4_1, fort_aop5_1, fort_aop5_2\n"
        in rate
    )
    assert (
        dedent("""\
            do k = 1, size(a, 2)
              fort_aop1 = 0
              do fort_aop1_1 = lbound(a,1), ubound(a,1)
                fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))
              end do
              r = r + fort_aop1 * dz(k)
            end do
            """)
    ) in rate

    # A SPREAD of a section is its element at the position without the dimension
    # it repeats along.
    assert (
        """\
  do fort_aop2_2 = 1, ny
    do fort_aop2_1 = 1, nx
      fort_aop2 = fort_aop2 + (rhs(fort_aop2_1, fort_aop2_2, k) * dx(fort_aop2_1) * dy(fort_aop2_2))
"""
    ) in rate

    # An assignment becomes the loop it stands for, under its condition.
    assert (
        """\
    if (kinds(nx, j, k) <= 0) then
      do fort_aop3_1 = nx, nx + ny
        u(fort_aop3_1, j, k) = u(fort_aop3_1, j, k) + 1
      end do
    end if
"""
    ) in rate
    assert (
        """\
    fort_aop4 = 0
    do fort_aop4_1 = 1, nx
      if (kinds(fort_aop4_1, j, k) > 0) fort_aop4 = fort_aop4 + 1
    end do
    n = fort_aop4
"""
    ) in rate

    # The front end takes a section of three elements.
    assert "    w(1) = sum(w(1:3))\n" in rate

    # Outside loops the sum is a nest of its own, which accumulates the scalar
    # in the order of the source.
    assert (
        dedent("""\
            fort_aop5 = 0
            do fort_aop5_2 = lbound(a,2), ubound(a,2)
              do fort_aop5_1 = lbound(a,1), ubound(a,1)
                fort_aop5 = fort_aop5 + (a(fort_aop5_1, fort_aop5_2))
              end do
            end do
            r = r + mean + n + fort_aop5
            """)
    ) in rate


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "sum(a(:,k))",
            "sum(a(:,k), mask=a(:,k) > 0)",
            "    if (a(fort_aop1_1, k) > 0) fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))\n",
        ),
        (
            "sum(a(:,k))",
            "dot_product(a(:,k), a(:,1))",
            "    fort_aop1 = fort_aop1 + (a(fort_aop1_1, k)) * (a(fort_aop1_1, 1))\n",
        ),
        (
            "sum(a(:,k))",
            "merge(1, 0, any(a(:,k) > 0))",
            "    if (a(fort_aop1_1, k) > 0) fort_aop1 = .true.\n",
        ),
        (
            "sum(a(:,k))",
            "merge(1, 0, all(a(:,k) > 0))",
            "    if (.not. (a(fort_aop1_1, k) > 0)) fort_aop1 = .false.\n",
        ),
    ],
)
def test_masked_sums_products_and_logical_reductions_are_loops_too(
    old, new, expected
):
    text, records = lower_section_operations(
        FLOWS.replace(old, new), ["flows::rate"]
    )
    assert records[0]["line"] == 15
    assert expected in read_routine_text(text, "rate")


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # A sum along a dimension is not taken, nor a sum of sums.
        (
            "sum(a(:,k))",
            "sum(a(:,k), dim=1)",
            "sum with DIM or KIND gives no scalar of its own type",
        ),
        (
            "sum(a(:,k))",
            "sum(sum(a, dim=1))",
            "the intrinsic sum is not applied element by element",
        ),
        # The elements are REAL, but no variable that they name is.
        (
            "sum(a(:,k))",
            "sum(kinds(1:nx,1,k) * 0.5)",
            "the elements have the type of no variable that they name",
        ),
        # A function of the elements that is not one element by element.
        (
            "sum(a(:,k))",
            "sum(a(:,k) * norm2(a(:,k)))",
            "the intrinsic norm2 is not applied element by element",
        ),
    ],
)
def test_what_loops_could_not_compute_as_statement_does_stays_with_its_reason(
    old, new, reason
):
    changed = FLOWS.replace(old, new)
    text, records = lower_section_operations(changed, ["flows::rate"])
    assert records[0] == {
        "routine": "flows::rate",
        "line": 15,
        "reason": reason,
    }
    assert "  r = r + " + new + " * dz(k)\n" in read_routine_text(text, "rate")


CALLED = RESIDENT / "section_operations/called.f90"

CALLED_MAIN = RESIDENT / "section_operations/called_main.f90"


class CalledLoops(NamedTuple):
    """What becomes loops in a routine with a CALL in a loop, by line."""

    routine: str
    line: int
    loops: tuple[str, ...] = ("assignment",)

    def write_place(self):
        return {
            "routine": f"called::{self.routine}",
            "line": self.line,
            "source": str(CALLED),
        }


# `lower_section_operations` writes the loops of these.
# They stand in a loop that can form a Nest, except the section of a component
# beside a CALL.
SECTION_LOOPS = [
    CalledLoops("fill_part", 27),
    CalledLoops("scale_part", 41),
    CalledLoops("sum_part", 56, ("sum",)),
    CalledLoops("sum_whole", 72, ("sum",)),
    CalledLoops("fill_one_loop", 86),
    CalledLoops("fill_component", 99),
    CalledLoops("fill_component_beside", 146),
    CalledLoops("fill_beside_helper", 183),
    CalledLoops("fill_beside_helper", 184, ("sum", "assignment")),
]

# `lower_array_statements` writes the loops of these, which stand beside a CALL
# that runs host code.
BESIDE_CALL = [
    CalledLoops("fill_beside", 127),
    CalledLoops("fill_whole_beside", 136),
    CalledLoops("fill_array_beside", 154),
    CalledLoops("mask_beside", 165),
]

# The front end takes the sections in these as they stand.
UNCHANGED = ["fill_constant", "scale_beside_helper"]

CALLED_ROUTINES = {
    *(found.routine for found in (*SECTION_LOOPS, *BESIDE_CALL)),
    *UNCHANGED,
}


def test_call_in_loop_leaves_sections_their_entries(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (CALLED,), ("called::*",))
    assert prepared["section_operations"] == [
        {**found.write_place(), "loops": list(found.loops)}
        for found in SECTION_LOOPS
    ]
    assert prepared["array_statements"] == [
        {**found.write_place(), "lowered": True} for found in BESIDE_CALL
    ]
    selection = prepared["selection"]
    assert (selection["entries"], selection["rejected"]) == (
        len(CALLED_ROUTINES),
        [],
    )

    # No section is left to the host.
    assert prepared["audit"] == []


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        (
            "u(1:n,1,k) = u(n:1:-1,1,k)",
            "it reads other elements of u than it assigns",
        ),
        (
            """\
where (u(1:n,1,k) > 0)
  u(1:n,1,k) = 0
end where""",
            "it stands in a WHERE construct, which allows no loop",
        ),
        (
            "u(1,1,k) = sum(u(:,2,k))",
            "the loops of sum beside a CALL would stay on the host",
        ),
        (
            """\
do i = 1, n
  where (u(1:n,i,k) > 0) u(1:n,i,k) = 0
end do""",
            "no loops replace a one-line WHERE or FORALL in a nest",
        ),
        (
            """\
do i = 1, n
  forall (l = 1:2) u(1:n,l,k) = i
end do""",
            "no loops replace a one-line WHERE or FORALL in a nest",
        ),
    ],
)
def test_section_that_stays_below_call_has_one_reason(
    tmp_path, statement, reason
):
    source = CALLED.read_text()
    old = "      u(1:n,1,k) = u(1:n,1,k) + ticks\n"
    assert old in source
    stated = indent(statement, " " * 6) + "\n"
    source = source.replace(old, stated).replace(
        "    integer :: k\n", "    integer :: i, k, l\n"
    )
    prepared, texts = prepare_sources(
        tmp_path, {"called.f90": source}, ("called::fill_beside",)
    )
    assert [
        record.get("reason")
        for name in ("section_operations", "array_statements")
        for record in prepared[name]
    ] == [reason]
    assert stated in texts["called.f90"]


def test_count_beside_call_is_reduction_on_device(tmp_path):
    source = CALLED.read_text().replace(
        "u(1:n,1,k) = u(1:n,1,k) + ticks", "u(1,1,k) = count(u(:,2,k) > 0)"
    )
    prepared, _ = prepare_sources(
        tmp_path, {"called.f90": source}, ("called::fill_beside",)
    )
    assert [record.get("compiled") for record in prepared["reductions"]] == [
        True
    ]


def test_call_of_version_runs_host_code_too(tmp_path):
    source = (
        CALLED.read_text()
        .replace(
            "subroutine tick(k)\n",
            "subroutine tick(k, more)\n    integer, intent(in), optional :: more\n",
        )
        .replace(
            "ticks = ticks + k\n",
            "ticks = ticks + k\n    if (present(more)) ticks = ticks + more\n",
        )
    )
    prepared, texts = prepare_sources(
        tmp_path, {"called.f90": source}, ("called::fill_whole_beside",)
    )

    # The call leaves the optional argument out.
    assert "call tick_fort_1(k)" in texts["called.f90"]
    assert [
        record.get("lowered") for record in prepared["array_statements"]
    ] == [True]
    assert prepared["selection"]["entries"] == 1


def write_calling_loop(call: str, statements: str) -> str:
    """Write a loop over `k` that holds a CALL ahead of the statements."""
    return dedent("""\
        module work
          use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
          implicit none
          real(8), bind(c) :: low = 0
        contains
        subroutine fail(what)
          character(*), intent(in) :: what
          print *, what
          error stop
        end subroutine
        subroutine clean(x)
          real(8), intent(inout) :: x
          if (ieee_is_nan(x)) x = 0
        end subroutine
        subroutine raise(x)
          real(8), intent(inout) :: x
          x = max(x, low)
        end subroutine
        subroutine step(u, w, n, m)
          real(8), intent(inout) :: u(:,:), w(:,:)
          integer, intent(in) :: n, m
          integer :: k
          real(8) :: t(3)
          do k = 1, m
        {call}
        {statements}
          end do
        end subroutine
        end module
        """).format(
        call=indent(call, " " * 4), statements=indent(statements, " " * 4)
    )


# The front end takes both sections as they stand.
FIXED_SECTIONS = dedent("""\
    t = u(1:3,k)
    w(1:3,k) = t*2""")


@pytest.mark.parametrize(
    "call",
    [
        "if (n < 1) call fail('n')",
        dedent("""\
            if (n < 1) then
              call fail('n')
            else if (k == 2) then
              w(1,k) = 1
            end if"""),
        "call clean(u(1,k))",
        "call raise(u(1,k))",
    ],
    ids=["fixed test", "fixed branch", "IEEE function", "BIND(C) variable"],
)
def test_call_that_entry_can_hold_or_leave_out_keeps_loop_whole(tmp_path, call):
    prepared, _ = prepare_sources(
        tmp_path,
        {"work.f90": write_calling_loop(call, FIXED_SECTIONS)},
        ("work::step",),
    )
    assert prepared["array_statements"] == []
    assert prepared["selection"]["entries"] == 1
    assert prepared["audit"] == []


@pytest.mark.parametrize("test", ["k > n", "w(1,1) > 9", "size(w, 1) < m"])
def test_call_under_test_that_entry_cannot_ask_keeps_loop_on_host(
    tmp_path, test
):
    source = write_calling_loop(f"if ({test}) call fail('k')", "u(:,k) = 0")
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    (record,) = prepared["array_statements"]
    assert record.get("lowered")
    assert prepared["selection"]["entries"] == 1


class ShortArray(NamedTuple):
    """A module's array of three elements that a nest reads as a whole."""

    declaration: str
    value: str = "u(1:n,k)*width"

    # Where another module declares the array.
    imported: bool = False

    target: str = "u(1:n,k)"


# An entry gets a descriptor of these, so loops can run over them.
WITH_DESCRIPTOR = {
    "TARGET": ShortArray("real(8), target :: width(3) = 2"),
    "LOGICAL": ShortArray(
        "logical :: width(3) = .true.", "merge(u(1:n,k), 0d0, width)"
    ),
    "renamed": ShortArray("real(8) :: weights(3) = 2", imported=True),
}


def prepare_short_array(directory, array):
    """Prepare a loop that assigns a section with the array in its value."""
    source = dedent("""\
        module sizes
          implicit none
        {imported}
        end module
        module work
          use sizes{renamed}
          implicit none
        {own}
        contains
        subroutine step(u, first, n, m)
          real(8), intent(inout) :: u(:,:)
          integer, intent(in) :: first(:), n, m
          integer :: k
          do k = 1, m
            {target} = {value}
          end do
        end subroutine
        end module
        """).format(
        target=array.target,
        imported=array.declaration if array.imported else "",
        renamed=", only: width => weights" if array.imported else "",
        own="" if array.imported else array.declaration,
        value=array.value,
    )
    prepared, _ = prepare_sources(
        directory, {"work.f90": source}, ("work::step",)
    )
    (record,) = prepared["section_operations"]
    return record, prepared["selection"]["entries"]


@pytest.mark.parametrize("array", WITH_DESCRIPTOR.values(), ids=WITH_DESCRIPTOR)
def test_short_array_with_descriptor_gets_loops(tmp_path, array):
    record, entries = prepare_short_array(tmp_path, array)
    assert record.get("loops") == ["assignment"]
    assert entries == 1


@pytest.mark.parametrize(
    "value",
    [
        "sum(width(1:nb*nb)*u(1:nb*nb,1))",
        "sum(width*u(1:nb*nb,1))",
        "sum(width)",
    ],
)
def test_reduction_outside_nests_gets_loops_whatever_it_reads(value):
    source = dedent(f"""\
        module work
          implicit none
          integer, parameter :: nb = 2
          integer :: width(nb*nb) = 2
        contains
        subroutine step(u, s)
          integer, intent(in) :: u(:,:)
          integer, intent(out) :: s
          s = {value}
        end subroutine
        end module
        """)
    _, records = lower_section_operations(source, ["work::step"])
    assert [record.get("loops") for record in records] == [["sum"]]


@pytest.mark.parametrize(
    "statement",
    [
        "x(1:nb*nb - 2,1:2,k) = g(1:2,1:2)",
        "x(1:2,1,k) = h(first(k):first(k) + 1)",
    ],
    ids=["two dimensions", "start at run time"],
)
def test_part_of_held_array_that_front_end_refuses_gets_loops(
    tmp_path, statement
):
    source = dedent(f"""\
        module work
          implicit none
          integer, parameter :: nb = 2
          real(8) :: g(2,2) = 1, h(3) = 1
        contains
        subroutine step(x, first, m)
          real(8), intent(inout) :: x(:,:,:)
          integer, intent(in) :: first(:), m
          integer :: k
          do k = 1, m
            {statement}
          end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    assert prepared["selection"]["entries"] == 1


# The entry gets `width` as values, so the loops of the SUM stay on the host.
# Those of the assignment are an Entry of their own.
@pytest.mark.parametrize("target", ["u(1:n,k)", "u(:,k)"])
def test_assignment_beside_reduction_of_held_array_is_entry(tmp_path, target):
    record, entries = prepare_short_array(
        tmp_path,
        ShortArray(
            "real(8) :: width(3) = 2",
            f"{target}*sum(width(1:3)*u(first(k):first(k) + 2,k))",
            target=target,
        ),
    )
    assert record.get("loops", [])[0] == "sum"
    assert entries == 1


@pytest.mark.parametrize(
    "statement",
    [
        "u(:,k) = w(first(k):first(k) + 2,k)",
        "u(first(k):first(k) + 1,2*k:2*k + 1) = 0",
        "w(1,k) = sum(u(first(k):first(k) + 1,first(k):first(k) + 1))",
        "u(max(k,1):max(1,k) + 2,k) = 0",
    ],
)
def test_short_section_beside_no_held_array_gets_loops(tmp_path, statement):
    source = write_calling_loop("", statement).replace(
        "integer :: k\n", "integer :: k, first(9) = 1\n"
    )
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    (record,) = prepared["section_operations"]
    assert "loops" in record
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize(
    ("section", "loops"),
    [("d%u(:,1,k)", ["maxval", "assignment"]), ("d%u(1:3,1,k)", ["maxval"])],
    ids=["whole dimension", "front end takes"],
)
def test_reduction_beside_nest_stays_nest_of_its_own(tmp_path, section, loops):
    old = "      d%u(:,1,k) = d%u(:,1,k) + ticks\n"
    new = f"""\
      do i = 1, 3
        d%u(i,2,k) = i
      end do
      {section} = {section}/maxval(scales(:,k))
"""
    source = CALLED.read_text()
    assert old in source
    source = (
        source.replace(old, new)
        .replace("    integer :: k\n", "    integer :: i, k\n")
        .replace(
            "  integer :: ticks = 0\n",
            "  integer :: ticks = 0\n  real(knd), allocatable :: scales(:,:)\n",
        )
    )
    prepared, _ = prepare_sources(
        tmp_path, {"called.f90": source}, ("called::fill_component_beside",)
    )
    (record,) = prepared["section_operations"]
    assert record.get("loops") == loops
    assert [found.get("compiled") for found in prepared["reductions"]] == [True]


def test_component_section_beside_call_and_nest_is_nest_too(tmp_path):
    old = "      d%u(:,1,k) = d%u(:,1,k) + ticks\n"
    nest = """\
      do i = 1, 3
        d%u(i,2,k) = i
      end do
"""
    source = CALLED.read_text()
    assert old in source
    source = source.replace(old, old + nest).replace(
        "    integer :: k\n", "    integer :: i, k\n"
    )
    prepared, _ = prepare_sources(
        tmp_path, {"called.f90": source}, ("called::fill_component_beside",)
    )
    assert prepared["selection"]["nests"] == 2
    assert prepared["selection"]["rejected"] == []
    assert prepared["audit"] == []


# None of these has an extent that only the run decides.
FIXED_BELOW_CALL = [
    "u(1:3,k) = d%u(1:3,k)*g",
    "d%u(1:3,k) = g",
    "d%u(first(k):first(k) + 2,k) = g(1:3)",
    "d%u(1:3,k) = d%u(1:3,k)*sum(g*w(first(k):first(k) + 2,k))",
    "u(1:3,k) = g*sum(w(first(k):first(k) + 2,k))",
    dedent("""\
        v(k) = sum(w(first(k):first(k) + 2,k))
        u(1:3,k) = g"""),
    "u((k - 1)*nb + 1:k*nb,i) = g",
    "u((k - 1)*np + 1:k*np,i) = g",
    "v(k) = sum(g*u((k - 1)*np + 1:k*np,i))",
    "u(first(k):first(k) + nb - 1,k) = g",
    "u(first(k) + 2:first(k):-1,k) = g",
    "u(1:3,k) = g*sum(g*w(first(k):first(k) + 2,k))/size(w, 1)",
    "u(1:3,k) = g*sum(g*w(first(k):first(k) + 2,k))*epsilon(w)",
    # `w` is also an array here.
    "u(d%w:d%w + 2,k) = g",
    # Terms that are equal, though not written alike.
    "u(first(k):first((k)) + 2,k) = g",
    "u(k/nb:k/3 + 2,k) = g",
    "u(k*k:k**2 + 2,k) = g",
    # The value of the inquiry is not known.
    "d%u(1:kind(1d0) - 5,k) = g",
    "d%u(k:k + kind(1d0) - 6,k) = g",
]

# Only the run decides an extent of these.
OPEN_BELOW_CALL = [
    "u(1:first(1),k) = 0",
    "u(1:m/2,k) = 0",
    "u(1:d%w,k) = 0",
    "u(first(k):first(k + 1) - 1,k) = 0",
    "u((k - 1)*m + 1:k*m,k) = 0",
    "u(max(1,k - 1):min(m,k + 1),k) = 0",
    # The keyword is no name of the constant.
    "u(1:size(u, dim=1),k) = 0",
    "u(2:,k) = 0",
    "u(:,k) = 2*d%v",
    "u(1:size(d%v),k) = 0",
    "u(1:nint(0.5d0*m),k) = 0",
    "u(int(half*m) + 1:m,k) = 0",
    "u(first(widest):m,k) = 0",
    "u(int(half*real(m, real64)) + 1:m,k) = 0",
    "u(count_ticks():m,k) = 0",
    "u(1:count_ticks(),k) = 0",
    # Inquiries about a type alone.
    "d%u(1:m,k) = max(d%u(1:m,k), tiny(1d0))",
    "d%u(:,k) = max(d%u(:,k), epsilon(1d0))",
    "u(1:m,k) = d%u(1:m,k)/(d%u(1:m,k) + epsilon(1d0))",
    "d%u(1:m,k) = real(k, kind(1d0))",
    "if (mode == 1) u(1:m,k) = 0",
    "if (s > 1.0_wp) u(1:m,k) = 0",
    # The front end knows these kinds too.
    "if (nth == 1) u(1:m,k) = 0",
    "if (rate > 1.0_r15) u(1:m,k) = 0",
    # The module of `level` alone knows the name of its kind.
    "if (level == 1) u(1:m,k) = 0",
]


@pytest.mark.parametrize("statements", FIXED_BELOW_CALL)
def test_fixed_extents_below_call_leave_nest_to_front_end(tmp_path, statements):
    prepared = prepare_below_call(tmp_path, statements)
    assert prepared["section_operations"] == []
    assert prepared["array_statements"] == []
    assert prepared["selection"]["entries"] == 1
    assert prepared["audit"] == []


@pytest.mark.parametrize("statement", OPEN_BELOW_CALL)
def test_open_extent_below_call_gets_loops(tmp_path, statement):
    prepared = prepare_below_call(tmp_path, statement)
    (record,) = prepared["section_operations"]
    assert record.get("loops") == ["assignment"]
    assert prepared["selection"]["entries"] == 1


# An entry takes neither the constant nor a kind that only Fortran evaluates.
@pytest.mark.parametrize(
    "condition",
    ["debug", "wide == 1", "far > 1", "s > 1.0_rk", "mode == 1_ik"],
)
def test_one_line_if_that_entry_must_leave_out_stays(tmp_path, condition):
    prepared = prepare_below_call(
        tmp_path,
        dedent(f"""\
            if ({condition}) u(1:m,k) = 0
            v(k) = 1"""),
    )
    (record,) = prepared["section_operations"]
    assert record.get("reason") == (
        "an entry may have to leave out its IF, and no loops can stand in a one-line IF"
    )
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize("mask", ["d%on(1:3,k)", "mask=d%on(1:3,k)"])
def test_mask_of_component_below_call_is_recorded(tmp_path, mask):
    prepared = prepare_below_call(tmp_path, f"v(k) = sum(u(1:3,k), {mask})")
    (record,) = prepared["section_operations"]
    assert record.get("reason") == (
        "a part of the statement is neither a scalar nor an array of this file: d % on(1 : 3, k)"
    )


def prepare_below_call(directory, statements):
    """Prepare a nest that stands in a loop with a CALL."""
    source = dedent("""\
        module state
          implicit none
          integer, parameter :: lk = 4
          integer(lk) :: level = 1
        end module
        module work
          use, intrinsic :: iso_fortran_env, only: real64
          use state, only: level
          implicit none
          integer, parameter :: nb = 3, dim = 3, ip = 4, wp = 8
          integer(4), parameter :: np = 3
          integer, parameter :: widest = max(2, 3)
          integer, parameter :: ik = max(1, 4)
          integer, parameter :: rk = max(4, 8)
          integer, parameter :: i9 = selected_int_kind(9)
          integer, parameter :: r15 = selected_real_kind(15)
          real(8), parameter :: half = 0.5d0
          logical, parameter :: debug = .false.
          real(8) :: g(nb) = 1
          integer :: ticks = 0
          type field
            real(8), allocatable :: u(:,:), v(:)
            logical, allocatable :: on(:,:)
            integer :: w = 1
          end type
        contains
        subroutine tick(i)
          integer, intent(in) :: i
          ticks = ticks + i
        end subroutine
        integer function count_ticks()
          count_ticks = ticks
        end function
        subroutine step(d, u, w, v, first, m, mode, wide, far, s, nth, rate)
          type(field), intent(inout) :: d
          real(8), intent(inout) :: u(:,:), w(:,:), v(:)
          integer, intent(in) :: first(:), m
          integer(ip), intent(in) :: mode
          integer(ik), intent(in) :: wide
          real(rk), intent(in) :: far
          real(8), intent(in) :: s
          integer(i9), intent(in) :: nth
          real(r15), intent(in) :: rate
          integer :: i, k
          do i = 1, 2
            call tick(i)
            do k = 1, m
        {statements}
            end do
          end do
        end subroutine
        end module
        """).format(statements=indent(statements, " " * 6))
    prepared, _ = prepare_sources(
        directory, {"work.f90": source}, ("work::step",)
    )
    return prepared


# The bounds of `t`, `c`, `g` and `h` are constant expressions with names, and
# `step` does not see `np`.
CONSTANT_SHAPE = dedent("""\
    module sizes
      implicit none
      integer, parameter :: np = 3
      real(8), parameter :: g(np) = [1, 2, 3]
      real(8) :: h(np) = 1
    end module
    module work
      use sizes, only: g, h
      implicit none
      integer, parameter :: nb = 2
      integer :: ticks = 0
    contains
    subroutine tick(k)
      integer, intent(in) :: k
      ticks = ticks + k
    end subroutine
    subroutine step(v, w, first, m)
      real(8), intent(inout) :: v(:)
      real(8), intent(in) :: w(:,:)
      integer, intent(in) :: first(:), m
      real(8) :: t(nb*nb), c(nb*nb,2)
      integer :: j, k
      do k = 1, 2
        call tick(k)
        do j = 1, m
          t(:) = w(1,j)
          c(:,2) = t
          v(j) = {value} + t(1)
        end do
      end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "value",
    [
        "sum(t)",
        "sum(g*w(1:3,j))",
        "dot_product(g, w(1:3,j))",
        "dot_product(g, w(first(j):first(j) + 2,j))",
        "sum(t*w(1:nb*nb,j))",
        "sum(c(:,2)*w(1:4,j))",
        "dot_product(t(1:3), w(first(j):first(j) + 2,j))",
        "sum(h)",
        "dot_product(h, w(1:3,j))",
    ],
)
def test_front_end_keeps_array_of_constant_shape_below_call(tmp_path, value):
    source = CONSTANT_SHAPE.format(value=value)
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    assert prepared["section_operations"] == []
    selection = prepared["selection"]
    assert (selection["entries"], selection["rejected"]) == (1, [])


# An intrinsic assignment of arrays, since the defined one takes scalars.
DEFINED_ASSIGNMENT = dedent("""\
    module work
      implicit none
      integer :: ticks = 0
      type cell
        integer :: v = 0
      end type
      interface assignment(=)
        module procedure set_cell
      end interface
    contains
    subroutine set_cell(a, b)
      type(cell), intent(out) :: a
      type(cell), intent(in) :: b
      a%v = b%v + 100
    end subroutine
    subroutine tick(k)
      integer, intent(in) :: k
      ticks = ticks + k
    end subroutine
    subroutine step(p, q, n)
      integer, intent(in) :: n
      type(cell), intent(inout) :: p(:)
      type(cell), intent(in) :: q(:)
      integer :: j, k
    {statements}
    end subroutine
    end module
    """)

DEFINED_MAIN = dedent("""\
    program main
      use work
      implicit none
      type(cell) :: p(3), q(3)
      q%v = 7
      call step(p, q, 3)
      print *, p%v
    end program
    """)


@pytest.mark.parametrize(
    "statements",
    [
        "p(1:n) = q(1:n)",
        """\
do k = 1, 2
  call tick(k)
  p = q
end do""",
        """\
do k = 1, 2
  p(1:n) = q(1:n)
end do""",
    ],
    ids=["outside loops", "beside call", "in loop"],
)
def test_assignment_defined_for_elements_leaves_arrays_to_fortran(
    tmp_path, statements
):
    source = DEFINED_ASSIGNMENT.format(statements=statements)
    text, section_records = lower_section_operations(source, ["work::step"])
    text, statement_records = lower_array_statements(text, ["work::step"])
    assert [
        record.get("reason")
        for record in (*section_records, *statement_records)
    ] == [
        "only numbers assigned to numbers and LOGICAL values to LOGICAL variables become loops"
    ]
    before, after = run_before_and_after(tmp_path, source, DEFINED_MAIN, text)
    assert after == before == ["7", "7", "7"]


def test_calls_and_section_loops_keep_order(tmp_path):
    text, _ = lower_section_operations(CALLED.read_text(), ["called::*"])
    text, _ = lower_array_statements(text, ["called::*"])
    before, after = run_before_and_after(
        tmp_path, CALLED.read_text(), CALLED_MAIN, text
    )
    assert after == before


@pytest.mark.cuda
def test_device_gives_values_of_loops_with_calls(tmp_path, resident_builder):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (CALLED,),
        {"main": CALLED_MAIN},
        ("called::*",),
    )
    assert prepared["selection"]["rejected"] == []

    # Each routine with host code launches in both iterations around the call,
    # and the two loops with a **Helper** launch once as a whole.
    check_queue_modes(binaries, "main", tmp_path, launches=12 * 2 + 2)


NORMS_SOURCE = RESIDENT / "section_operations/norms.f90"
NORMS = NORMS_SOURCE.read_text()


def test_maxval_and_minval_are_loops_that_start_from_what_no_element_gives():
    text, records = lower_section_operations(NORMS, ["norms::*"])
    assert records == [
        {"routine": routine, "line": line, "loops": loops}
        for routine, line, loops in (
            ("norms::maxabs", 9, ["maxval"]),
            ("norms::solve", 20, ["maxval", "minval"]),
            ("norms::solve", 21, ["sum"]),
            ("norms::solve", 22, ["sum"]),
        )
    ]

    # Outside every nest the loops are a nest of their own; no order of the
    # elements changes their maximum.
    assert "res = maxval(abs(a))" not in text
    assert (
        dedent("""\
            fort_aop1 = -huge(fort_aop1)
            !$fort reduction(max: fort_aop1)
            do fort_aop1_3 = lbound(a,3), ubound(a,3)
            """)
    ) in text

    # A NaN element is passed over, as MAXVAL passes it over.
    # Where the loops end on their first value, every element may have been a
    # NaN or minus infinity, and MAXVAL gives a NaN or minus infinity: it is
    # asked.
    assert (
        dedent("""\
                  if ((ABS(a(fort_aop1_1, fort_aop1_2, fort_aop1_3))) == (ABS(a(fort_aop1_1, fort_aop1_2, &
                    fort_aop1_3)))) fort_aop1 = max(fort_aop1, (ABS(a(fort_aop1_1, fort_aop1_2, fort_aop1_3))))
                end do
              end do
            end do
            if (fort_aop1 == -huge(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))
            res = fort_aop1
            """)
    ) in text

    # In a loop around nests, likewise.
    # A LOGICAL second argument is the mask; a section runs over its bounds.
    assert (
        """\
  fort_aop2 = -huge(fort_aop2)
  !$fort reduction(max: fort_aop2)
  do fort_aop2_3 = 1, n
"""
    ) in text
    assert (
        """\
  fort_aop3 = huge(fort_aop3)
  !$fort reduction(min: fort_aop3)
  do fort_aop3_3 = lbound(weight,3), ubound(weight,3)
"""
    ) in text
    assert (
        """\
        if ((weight(fort_aop3_1, fort_aop3_2, fort_aop3_3) > 0) .and. (1 - weight(fort_aop3_1, fort_aop3_2, &
          fort_aop3_3)) == (1 - weight(fort_aop3_1, fort_aop3_2, fort_aop3_3))) fort_aop3 = min(fort_aop3, &
          (1 - weight(fort_aop3_1, fort_aop3_2, fort_aop3_3)))
"""
    ) in text
    assert (
        """\
  if (fort_aop3 == huge(fort_aop3)) fort_aop3 = MINVAL(1 - weight, weight > 0)
  rnorm = MAX(fort_aop2, fort_aop3)
"""
    ) in text

    # A sum of reals adds in the order of the source, which only the source can
    # leave free; one of integers gives the same in any order.
    assert "  fort_aop4 = 0\n  do fort_aop4_3" in text
    assert (
        """\
    fort_aop5 = 0
    !$fort reduction(+: fort_aop5)
    do fort_aop5_1"""
        in text
    )
    assert "  if (rnorm < 1) then\n" in text

    # The maximum of no INTEGER element is one less than -huge; integers have no
    # NaN and no infinity.
    integers = NORMS.replace(
        "real(knd), allocatable :: r(:,:,:), weight",
        "integer, allocatable :: r(:,:,:), weight",
    )
    text = lower_section_operations(integers, ["norms::solve"])[0]
    assert (
        """\
  fort_aop1 = -huge(fort_aop1) - 1
  !$fort reduction(max: fort_aop1)
  do fort_aop1_3 = 1, n
    do fort_aop1_2 = 1, n
      do fort_aop1_1 = 1, n
        fort_aop1 = max(fort_aop1, (ABS(r(fort_aop1_1, fort_aop1_2, fort_aop1_3))))
      end do
    end do
  end do
  fort_aop2 = huge(fort_aop2)
"""
    ) in text
    assert "MAXVAL(" not in text


def test_maxval_of_reals_in_nest_stays_and_one_of_integers_is_its_loops():
    nested = NORMS.replace(
        "    r(i,1,1) = 2 * r(i,1,1)\n",
        "    r(i,1,1) = maxval(abs(r(1:n,i,1:n)))\n",
    )
    assert nested != NORMS

    # In a nest, the loops could not ask MAXVAL where they end on their first
    # value.
    text, records = lower_section_operations(nested, ["norms::solve"])
    assert records[0] == {
        "routine": "norms::solve",
        "line": 18,
        "reason": (
            "maxval of reals in a nest: its loops cannot give the NaN or the infinity it gives where it takes no other "
            "element"
        ),
    }
    assert "    r(i,1,1) = maxval(abs(r(1:n,i,1:n)))\n" in text

    integers = nested.replace(
        "real(knd), allocatable :: r(:,:,:), weight",
        "integer, allocatable :: r(:,:,:), weight",
    )
    text, records = lower_section_operations(integers, ["norms::solve"])
    assert records[0] == {
        "routine": "norms::solve",
        "line": 18,
        "loops": ["maxval"],
    }
    assert (
        """\
  do i = 1, n
    fort_aop1 = -huge(fort_aop1) - 1
    do fort_aop1_2 = 1, n
      do fort_aop1_1 = 1, n
        fort_aop1 = max(fort_aop1, (ABS(r(fort_aop1_1, i, fort_aop1_2))))
      end do
    end do
    r(i, 1, 1) = fort_aop1
  end do
"""
    ) in text


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # Along a dimension, the reduction is an array.
        (
            "maxval(abs(a))",
            "maxval(abs(a), dim=1)",
            "maxval with DIM or KIND gives no scalar of its own type",
        ),
        (
            "maxval(abs(a))",
            "maxval(abs(a), 1)",
            "maxval with DIM or KIND gives no scalar of its own type",
        ),
        # A function of the elements that is not one element by element.
        (
            "maxval(abs(a))",
            "maxval(abs(a) * norm2(a))",
            "the intrinsic norm2 is not applied element by element",
        ),
    ],
)
def test_maxval_loops_could_not_compute_stays_with_its_reason(old, new, reason):
    changed = NORMS.replace(old, new)
    text, records = lower_section_operations(changed, ["norms::maxabs"])
    assert records == [
        {"routine": "norms::maxabs", "line": 9, "reason": reason}
    ]
    assert "res = " + new + "\n" in text


def test_maximum_of_dummy_called_with_section_is_reduction_on_device(
    tmp_path,
):
    fortran = find_fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")

    prepared, _ = prepare_sources(
        tmp_path, (NORMS_SOURCE,), ("norms::maxabs",), fortran=fortran
    )

    # The nest of the maximum is rewritten as a reduction whose nests compile.
    # Left on the host is the statement that asks MAXVAL where the loops end on
    # their first value: it takes the array only where it runs.
    assert [record["loops"] for record in prepared["section_operations"]] == [
        ["maxval"]
    ]
    assert [
        (record["variables"], record.get("compiled"))
        for record in prepared["reductions"]
    ] == [(["fort_aop1"], True)]
    assert prepared["selection"]["rejected"] == []
    assert [(item["text"], item["arrays"]) for item in prepared["audit"]] == [
        (
            "IF (fort_aop1 == - HUGE(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))",
            ["a"],
        )
    ]


MASKED_SOURCE = RESIDENT / "section_operations/masked.f90"
MASKED = MASKED_SOURCE.read_text()

# The assignments that WHERE and FORALL constructs keep with a reason.
MASKED_ASSIGNMENTS = [
    {
        "routine": f"masked::{routine}",
        "line": line,
        "reason": f"it stands in a {construct} construct, which allows no loop",
    }
    for routine, line, construct in (
        ("where_section", 10, "WHERE"),
        ("elsewhere_section", 21, "WHERE"),
        ("elsewhere_section", 23, "WHERE"),
        ("where_sum", 34, "WHERE"),
        ("forall_sum", 45, "FORALL"),
        ("forall_section", 56, "FORALL"),
        ("forall_where", 68, "WHERE"),
        ("where_outside", 127, "WHERE"),
        ("forall_outside", 136, "FORALL"),
        ("where_beside_nest", 150, "WHERE"),
        ("section_beside_nest", 172, "WHERE"),
        ("maximum_beside_nest", 188, "WHERE"),
        ("where_in_if", 198, "WHERE"),
    )
]

# The assignments under a block IF and a one-line IF.
CONDITIONAL_ASSIGNMENTS = [
    {"routine": f"masked::{routine}", "line": line, "loops": loops}
    for routine, line, loops in (
        ("if_construct", 109, ["assignment"]),
        ("if_statement", 119, ["assignment"]),
        ("if_outside", 159, ["sum"]),
    )
]

MASKED_RECORDS = sorted(
    MASKED_ASSIGNMENTS + CONDITIONAL_ASSIGNMENTS, key=itemgetter("line")
)


def test_where_and_forall_constructs_keep_their_assignments(tmp_path):
    text, records = lower_section_operations(MASKED, ["masked::*"])
    assert records == MASKED_RECORDS

    # Neither a loop nor a declaration is added.
    # One-line forms and whole sections without a reduction stay too, without a
    # record.
    for routine in (
        *(record["routine"] for record in MASKED_ASSIGNMENTS),
        "masked::where_statement",
        "masked::forall_statement",
        "masked::where_whole",
    ):
        name = routine.removeprefix("masked::")
        assert read_routine_text(text, name) == read_routine_text(MASKED, name)

    # The same section under an IF becomes its loop.
    for number, routine in enumerate(("if_construct", "if_statement"), 1):
        variable = f"fort_aop{number}_1"
        assert f"""\
      if (b(1, j) > 0) then
        do {variable} = 1, n
          a({variable}, j) = b({variable}, j)
        end do
      end if
""" in read_routine_text(text, routine)

    before, after = run_before_and_after(
        tmp_path,
        MASKED,
        RESIDENT / "section_operations/masked_main.f90",
        text,
    )
    assert after == before


def test_preparation_completes_with_where_and_forall_constructs(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (MASKED_SOURCE,), ("masked::*",))
    assert prepared["section_operations"] == [
        {**record, "source": str(MASKED_SOURCE)} for record in MASKED_RECORDS
    ]


PLANE = RESIDENT / "section_operations/plane.f90"

MAIN = RESIDENT / "section_operations/main.f90"


def test_flow_rate_through_planes_is_entry(tmp_path):
    module = PLANE
    prepared, _ = prepare_sources(
        tmp_path, (module,), ("plane::flow",), reorder_sums=("*",)
    )
    assert prepared["selection"]["rejected"] == []

    # The line is that of the user's source.
    assert prepared["section_operations"] == [
        {
            "routine": "plane::flow",
            "line": 10,
            "loops": ["sum"],
            "source": str(module),
        }
    ]
    assert [record.get("compiled") for record in prepared["reductions"]] == [
        True
    ]


@pytest.mark.cuda
def test_device_gives_flow_rate_host_gives(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (PLANE,),
        {"main": MAIN},
        ("plane::flow",),
        reorder_sums=("*",),
    )
    device, native = run_twins(binaries, "main", tmp_path)

    # Every term is a multiple of an eighth, so that the order of the sum over
    # the planes does not show.
    assert device.output == native.output
    assert count_launches(device.trace)


def test_bound_of_kind_and_one_that_names_constant_are_read_as_front_end_reads_them():
    text = dedent("""\
        module m
        integer, parameter :: n = 8
        contains
        subroutine s(k)
        integer, intent(in) :: k
        end subroutine
        end module
        """)
    scope = next(list_routines(parse_fortran(text)))
    names = Names(scope, Modules.read(text, []))

    # The constant of a kind is its value: 1_8 is one, of kind 8.
    one = _read_affine_form("1_8", names)
    assert one is not None
    assert (one.terms, one.constant) == ({}, 1)

    # A named constant is a constant whose value is not known here.
    shifted = _read_affine_form("k + 2*n - 1_8", names)
    assert shifted is not None
    assert (shifted.terms, shifted.constant) == ({"k": 1}, -1)
    assert _read_affine_form("k / 2", names) is None
    assert _has_constant_extent(_Section("k", "k + n - 1_8", None), names)
    assert not _has_constant_extent(_Section("1", "k", None), names)


@pytest.mark.parametrize("local", [False, True], ids=["module", "routine"])
def test_sum_keeps_double_precision_when_wp_is_shadowed(tmp_path, local):
    wp = "integer, parameter :: wp = kind(1.0)"
    source = dedent(f"""\
        module kinds
          implicit none
          integer, parameter :: wp = kind(1.0d0)
        end module kinds

        module fields
          use kinds, only: wp
          implicit none
          real(wp), allocatable :: x(:)
        end module fields

        module m
          use fields, only: x
          implicit none
          {"" if local else wp}
        contains
          subroutine total(t)
            {wp if local else ""}
            real(kind(1.0d0)), intent(out) :: t
            t = sum(x)
          end subroutine total
        end module m
        """)
    prepared, texts = prepare_sources(
        tmp_path, {"fields.f90": source}, ("m::*",)
    )
    rewritten = texts["fields.f90"]
    before, after = run_before_and_after(
        tmp_path,
        source,
        RESIDENT / "section_operations/total.f90",
        rewritten,
    )
    assert after == before == ["1.0000000030000000E+00"]
    assert "t = sum(x)" in rewritten
    (record,) = prepared["section_operations"]
    assert record["routine"] == "m::total"
    assert "wp" in record["reason"]


@pytest.mark.parametrize(
    ("wp", "matches"),
    [
        ("use fields, only: wp", True),
        ("use iso_fortran_env, only: wp => real64", True),
        ("use iso_fortran_env, only: wp => real32", False),
        ("", False),
    ],
)
def test_section_reductions_require_matching_intrinsic_kinds(wp, matches):
    source = dedent(f"""\
        module fields
          use iso_fortran_env, only: wp => real64
          real(wp), allocatable :: x(:)
        end module
        module m
          use fields, only: x
          {wp}
        contains
          subroutine reduce(t)
            double precision :: t
            t = sum(x)
            t = maxval(x)
            t = minval(x)
            t = dot_product(x,x)
          end subroutine
        end module
        """)
    text, records = lower_section_operations(source, ["m::reduce"])
    if matches:
        assert [record.get("loops") for record in records] == [
            ["sum"],
            ["maxval"],
            ["minval"],
            ["dot_product"],
        ]
    else:
        assert text == source
        assert len(records) == 4
        assert all("wp" in record.get("reason", "") for record in records)


def test_reductions_check_both_declarations_with_same_type_spec():
    source = dedent("""\
        module fields
          integer, parameter :: wp = 8
          real(wp), allocatable :: x(:)
        end module
        module m
          use fields, only: x
          integer, parameter :: wp = 4
        contains
          subroutine reduce(y,t)
            real(wp) :: y(:)
            double precision :: t
            t = sum(x*y)
            t = dot_product(y,x)
            t = sum(y)
          end subroutine
        end module
        """)
    text, (summed, product, local) = lower_section_operations(
        source, ["m::reduce"]
    )
    assert "t = sum(x*y)" in text
    assert "t = dot_product(y,x)" in text
    assert "wp of x" in summed.get("reason", "")
    assert "wp of x" in product.get("reason", "")
    assert local.get("loops") == ["sum"]


QUOTED_CALL = "name == 'SUM(b(:, j))'"


def write_column_loop(statement):
    """Write a loop over the columns `j` around one statement."""
    return dedent(f"""\
        do j = 1, n
          {statement}
        end do""")


def write_column_statements(statement):
    """Write one statement for each of two columns `j`, outside every loop."""
    return dedent(f"""\
        j = 1
        {statement}
        j = 2
        {statement}""")


class QuotedCase(NamedTuple):
    """The right-hand side of `a(1, j) = ...` before and after lowering."""

    value: str
    lowered: str

    # What the program prints for `a`, with the name in the constant and with
    # another one.
    expected: str


@pytest.mark.parametrize(
    "write_body", [write_column_loop, write_column_statements]
)
@pytest.mark.parametrize(
    "case",
    [
        QuotedCase(
            f"merge(1.0, 0.0, {QUOTED_CALL}) * sum(b(:, j))",
            f"MERGE(1.0, 0.0, {QUOTED_CALL}) * fort_aop1",
            "7 0 11 0  0 0 0 0",
        ),
        QuotedCase(
            f"sum(b(:, j)) * merge(1.0, 0.0, {QUOTED_CALL})",
            f"fort_aop1 * MERGE(1.0, 0.0, {QUOTED_CALL})",
            "7 0 11 0  0 0 0 0",
        ),
        QuotedCase(
            f"merge(1.0, 0.0, {QUOTED_CALL}) * sum(b(:, j)) + sum(b(:, 1))",
            f"MERGE(1.0, 0.0, {QUOTED_CALL}) * fort_aop1 + fort_aop2",
            "14 0 18 0  7 0 7 0",
        ),
    ],
    ids=["constant-first", "call-first", "two-calls"],
)
def test_scalar_replaces_reduction_and_not_its_text_in_constant(
    tmp_path, case, write_body
):
    source = write_named_source(write_body(f"a(1, j) = {case.value}"))
    text, _records = lower_section_operations(source, ["work::step"])
    assert f"a(1, j) = {case.lowered}\n" in text
    before, after = run_before_and_after(
        tmp_path, source, write_named_main("'SUM(b(:, j))'"), text
    )
    assert after == before == case.expected.split()


def test_sum_mask_keeps_reference_in_constant(tmp_path):
    source = write_named_source(
        write_column_loop(
            "a(1, j) = sum(b(:, j), mask=b(:, j) > 3 .and. name == 'b(:, j)')"
        )
    )
    text, _records = lower_section_operations(source, ["work::step"])
    assert (
        "if (b(fort_aop1_1, j) > 3 .AND. name == 'b(:, j)') fort_aop1 = "
    ) in text
    before, after = run_before_and_after(
        tmp_path, source, write_named_main("'b(:, j)'"), text
    )
    assert after == before == ["4", "0", "11", "0", "0", "0", "0", "0"]


@pytest.mark.parametrize("call", ["CHECKSUM(b(:, j))", "s % SUM(b(:, j))"])
def test_scalar_replaces_no_call_of_longer_name_or_component(call):
    source = write_named_source(
        write_column_loop(f"a(1, j) = {call} * sum(b(:, j))")
    )
    text, _records = lower_section_operations(source, ["work::step"])
    assert f"a(1, j) = {call} * fort_aop1\n" in text


def test_equal_reductions_in_one_expression_stay():
    source = write_named_source(
        write_column_loop("a(1, j) = sum(b(:, j)) + sum(b(:, j))")
    )
    assert lower_section_operations(source, ["work::step"]) == (source, [])


def write_column_source(statement, *, imports=""):
    """Write a loop over the columns of two integer arrays."""
    return dedent("""\
        module columns
        implicit none
        contains
        subroutine step(a, b, n)
        {imports}  integer, intent(in) :: n, b(n,n)
          integer, intent(inout) :: a(n,n)
          integer :: i, j
          do j = 1, n
        {body}
          end do
        end subroutine
        end module
        """).format(
        imports=indent(imports, "  "), body=indent(statement, "    ")
    )


COLUMN_PRODUCT = "a(1:n, j) = b(1:n, j) * sum(b(:, j))"


def prepare_column_entry(tmp_path, source):
    """Prepare a column loop and check that it becomes one Entry."""
    prepared, _ = prepare_sources(
        tmp_path, {"columns.f90": source}, ("columns::step",)
    )
    assert prepared["selection"]["entries"] == 1
    assert prepared["selection"]["rejected"] == []
    return prepared


def compare_columns(tmp_path, source, rewritten):
    """Compare every element of the three columns before and after lowering."""
    before, after = run_before_and_after(
        tmp_path,
        source,
        RESIDENT / "section_operations/columns_main.f90",
        rewritten,
    )
    assert after == before
    return list(map(int, after))


@pytest.mark.parametrize(
    ("statement", "loops", "first_column"),
    [
        (COLUMN_PRODUCT, ["sum", "assignment"], [36, 27, 18]),
        ("if (j > 1) " + COLUMN_PRODUCT, ["sum", "assignment"], [1, 2, 3]),
        (
            "a(1:n, j) = b(1:n, j) * sum(a(:, j))",
            ["sum", "assignment"],
            [-24, -18, -12],
        ),
        (
            COLUMN_PRODUCT + " + count(b(:, j) > 0)",
            ["sum", "count", "assignment"],
            [36, 27, 18],
        ),
        (
            "a(:, j) = b(1:n, j) * sum(b(:, j))",
            ["sum", "assignment"],
            [36, 27, 18],
        ),
        ("a(1:n, j) = sum(b(:, j))", ["sum", "assignment"], [-9, -9, -9]),
        (
            "a(1:n, j) = b(1:n, max(1, count(b(:, j) > 0)))",
            ["count", "assignment"],
            [-4, -3, -2],
        ),
    ],
)
def test_section_assignment_with_reduction_becomes_one_entry(
    tmp_path, statement, loops, first_column
):
    source = write_column_source(statement)
    prepared = prepare_column_entry(tmp_path, source)
    assert prepared["section_operations"] == [
        {
            "source": str(tmp_path / "columns.f90"),
            "routine": "columns::step",
            "line": 9,
            "loops": loops,
        }
    ]

    text, _ = lower_section_operations(source, ["columns::step"])
    assert compare_columns(tmp_path, source, text)[:3] == first_column


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        (
            "a(1:n-1, j) = b(merge(1, 2, sum(a(1:2, j)) > 0):n-1, j) + sum(b(:, j))",
            "it reads a in a subscript while assigning to it",
        ),
        (
            "a(a(1, j):n, j) = b(:, j) + sum(a(:, j))",
            "it reads a in a subscript while assigning to it",
        ),
        (
            "a(sum(a(1:2, j)):n, j) = b(:, j) + sum(b(:, j))",
            "it reads a in a subscript while assigning to it",
        ),
        (
            "a(2:n, j) = sum(b(:, j)) + a(1:n-1, j)",
            "it reads other elements of a than it assigns",
        ),
        (
            "a(1:n, j) = sum(b(:, j)) + b(1:missing(), j)",
            "missing is not declared in the project's sources with all its attributes",
        ),
        (
            "a(1:n, j) = sum(b(:, j)) + 1_fort_aop1",
            "fort_aop1 is not declared in the project's sources with all its attributes",
        ),
        (
            "a(1:n, j) = b(1:n+0_missing, j) * sum(b(:, j))",
            "missing is not declared in the project's sources with all its attributes",
        ),
        (
            "a(1:n, j) = sum(b(:, j)) + b(1:missing, j)",
            "missing is not declared in the project's sources with all its attributes",
        ),
        (
            "a(1:n, j) = b(max(1, min(n, b(:, j) + sum(b(:, j)))), j)",
            "an array is used as a subscript: MAX(1, MIN(n, b(:, j) + SUM(b(:, j))))",
        ),
        (
            "a(1:n, j) = sum(b(:, j)) + missing",
            "missing is not declared in the project's sources with all its attributes",
        ),
        (
            "a(1:n, j) = sum(b(:, j)) + FORT_aop1",
            "fort_aop1 is not declared in the project's sources with all its attributes",
        ),
        (
            dedent("""\
                a(1:n, j) = sum(b(:, j)) + fort_&
                &aoP1"""),
            "fort_aop1 is not declared in the project's sources with all its attributes",
        ),
    ],
)
def test_rejected_section_keeps_reduction_and_names_source(statement, reason):
    source = write_column_source(statement)
    text, records = lower_section_operations(source, ["columns::step"])
    assert records == [
        {"routine": "columns::step", "line": 9, "reason": reason}
    ]
    assert text == source


@pytest.mark.parametrize(
    "statement",
    [
        "a(:, j) = b(:, j) * sum(b(:, j))",
        "a(1, j) = b(1, j) * sum(b(1:n, j))",
        dedent("""\
            i = sum(b(:, j))
            a(1:n, j) = b(1:n, j) * i"""),
    ],
)
def test_column_reduction_without_combined_loops_keeps_entry(
    tmp_path, statement
):
    prepare_column_entry(tmp_path, write_column_source(statement))


def check_column_reduction(tmp_path, source, line, module=""):
    """Check that the assignment gets both loops and prints the same columns."""
    text, records = lower_section_operations(
        source, ["columns::step"], [module] if module else []
    )
    assert records == [
        {
            "routine": "columns::step",
            "line": line,
            "loops": ["sum", "assignment"],
        }
    ]
    compare_columns(tmp_path, module + source, module + text)


def test_column_reduction_preserves_names_from_module(tmp_path):
    # Even a 63-character name must leave room for short loop counters.
    long_name = "fort_aop" + "9" * 55
    source = write_column_source(
        f"a(1:n, j) = sum(b(:, j)) + fort_aop1_1 + fort_aop3_1 + {long_name}"
    ).replace(
        "contains",
        dedent(f"""\
            integer :: FORT_aop1_1 = 2, FORT_aop3_1 = 5, {long_name} = 0
            contains"""),
    )
    check_column_reduction(tmp_path, source, line=10)


def test_column_reduction_preserves_kind_from_host(tmp_path):
    source = dedent(f"""\
        module columns
        implicit none
        integer, parameter :: fort_aop1_1 = 4
        integer(fort_aop1_1), allocatable :: b(:,:)
        contains
        subroutine step(a, values, n)
          integer, intent(in) :: n, values(n,n)
          integer, intent(inout) :: a(n,n)
          integer :: j
          b = values
          do j = 1, n
            {COLUMN_PRODUCT}
          end do
        end subroutine
        end module
        """)
    check_column_reduction(tmp_path, source, line=12)


def test_column_reduction_preserves_names_imported_from_another_file(tmp_path):
    kinds = dedent("""\
        module kinds
          integer, parameter :: fort_aop1 = 4, fort_aop3_1 = 7
        end module
        """)
    source = write_column_source(
        COLUMN_PRODUCT + " + 1_fort_aop1", imports="use kinds\n"
    )
    check_column_reduction(tmp_path, source, line=10, module=kinds)


def test_column_reduction_preserves_block_imports(tmp_path):
    kinds = dedent("""\
        module kinds
          integer, parameter :: fort_aop1 = 4
        end module
        """)
    source = write_column_source(
        dedent(f"""\
        block
          use kinds
          {COLUMN_PRODUCT}
        end block""")
    )
    check_column_reduction(tmp_path, source, line=11, module=kinds)


def test_column_reduction_preserves_intrinsic_kind(tmp_path):
    source = write_column_source(
        COLUMN_PRODUCT + " + 1.0_fort_aop1",
        imports="use iso_fortran_env, only: fort_aop1 => real32\n",
    )
    check_column_reduction(tmp_path, source, line=10)


@pytest.mark.parametrize("bound", ["size(b, dim=1)", "size(dim, 1)"])
def test_column_bound_inquiry_reads_no_element(tmp_path, bound):
    source = (
        write_column_source(f"dim(1:{bound}, j) = sum(b(:, j))")
        .replace("step(a,", "step(dim,")
        .replace(":: a(n,n)", ":: dim(n,n)")
    )
    check_column_reduction(tmp_path, source, line=9)
