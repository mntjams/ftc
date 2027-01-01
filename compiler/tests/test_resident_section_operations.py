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
    lower_section_operations,
)
from compiler.source_analysis.names import Modules, Names
from compiler.source_analysis.routines import list_routines
from compiler.tests.resident_application_support import (
    build_programs,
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


def test_loop_calling_routine_keeps_its_statements_on_host():
    called = FLOWS.replace(
        "  r = r + sum(a(:,k)) * dz(k)\n",
        """\
  r = r + sum(a(:,k)) * dz(k)
  call note(r)
""",
    )
    text, records = lower_section_operations(called, ["flows::rate"])
    assert [record["line"] for record in records] == [20, 24, 25, 29]
    assert (
        """\
  r = r + sum(a(:,k)) * dz(k)
  call note(r)
"""
    ) in read_routine_text(text, "rate")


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
