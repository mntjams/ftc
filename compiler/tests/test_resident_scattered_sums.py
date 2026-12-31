"""
A nest that sums into elements that its own values choose.

An **Entry** runs it only where every iteration adds to an element of its own.
A nest that adds to elements through several **Subscript tuples** is split into
one nest for each.
"""

import json
from textwrap import dedent

import pytest

from compiler.resident.reductions import split_scattered_sums
from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_program,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

# The stresses of the wall model, each point's added to the level of the profile
# that the point stands at.
STRESS = RESIDENT / "scattered_sums/stress.f90"
STRESS_MAIN = RESIDENT / "scattered_sums/main.f90"

# A histogram of cells, and a sum of weights by cell, into dummy arrays.
HISTOGRAM = RESIDENT / "scattered_sums/histogram.f90"
HISTOGRAM_MAIN = RESIDENT / "scattered_sums/histogram_main.f90"


def test_sum_into_shared_component_elements_stays_on_host(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path,
        (STRESS,),
        ("kernels::stress_profiles",),
        reorder_sums=("*",),
    )
    assert prepared["selection"]["entries"] == 0
    assert [
        "RAW possible loop-carried conflict" in item["reason"]
        for item in prepared["selection"]["rejected"]
    ] == [True, True]


def test_histogram_entry_checks_that_cells_differ(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path, (HISTOGRAM,), ("counts::histogram",)
    )
    assert prepared["selection"]["nests"] == 2
    assert prepared["selection"]["rejected"] == []
    (package,) = json.loads((tmp_path / "prepared/packages.json").read_text())
    (entry,) = package["entries"]
    assert [
        item["indices"] for item in entry["entry_nests"]["checked_tuples"]
    ] == [["int(cell(i), kind(c))"], ["cell(i)"]]


@pytest.mark.cuda
def test_host_sums_give_native_results(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (STRESS,),
        {"stress": STRESS_MAIN},
        ("kernels::stress_profiles",),
        reorder_sums=("*",),
    )
    device, native = run_twins(binaries, "stress", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 0


@pytest.mark.cuda
def test_histogram_runs_on_device_only_where_cells_differ(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (HISTOGRAM,),
        {"counting": HISTOGRAM_MAIN},
        ("counts::histogram",),
    )
    launches = {}
    for form in ("distinct", "shared"):
        device, native = (
            run_program(
                binaries[name], form, cwd=tmp_path, FORT_RUNTIME_TRACE="1"
            )
            for name in ("counting", "counting-native")
        )
        assert device.output == native.output
        launches[form] = count_launches(device.trace)
    assert launches["distinct"] > 0
    assert launches["shared"] == 0


# The mass sources of ELMM's immersed boundary: each point adds its flux to the
# cell on one side of its face and takes it from the cell on the other, so two
# points next to each other add to one cell.
SOURCES = dedent("""\
    module forcing
    implicit none
    type point
      integer :: xi, yj, zk
    end type
    type(point), allocatable :: up(:)
    real(8), allocatable :: dx(:)
    contains
    subroutine sources(q, u)
    real(8), intent(inout) :: q(0:,0:,0:)
    real(8), intent(in) :: u(-2:,-2:,-2:)
    integer :: i, xi, yj, zk
    do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)
      xi = up(i)%xi
      yj = up(i)%yj
      zk = up(i)%zk
      q(xi,yj,zk) = q(xi,yj,zk) + u(xi,yj,zk) / dx(xi)
      q(xi+1,yj,zk) = q(xi+1,yj,zk) - u(xi,yj,zk) / dx(xi+1)
    end do
    end subroutine
    end module
    """)


# The same, with functions that a nest may call and a loop bound to change: the
# functions are written inside the routine, as ELMM writes the velocity of a
# face, and one of them calls a function of another module.
WITH_FUNCTIONS = SOURCES.replace(
    "real(8), allocatable :: dx(:)\n",
    """\
real(8), allocatable :: dx(:)
integer :: last = 0
""",
).replace(
    """\
end subroutine
end module
""",
    dedent("""\
        contains
        integer function first(i)
        integer, intent(in) :: i
        first = up(i)%xi
        end function
        integer function counted(i)
        integer, intent(in) :: i
        last = last + 1
        counted = up(i)%xi
        end function
        real(8) function peek(i)
        integer, intent(in) :: i
        peek = q(i,1,1)
        end function
        integer function depth(i)
        integer, intent(in) :: i
        depth = zk + i
        end function
        real(8) function face(i, j, k)
        integer, intent(in) :: i, j, k
        face = merge(0d0, u(i,j,k), closed(i))
        end function
        end subroutine
        end module
        """),
)

# The module of the function that the face calls.
WALLS = dedent("""\
    module walls
    implicit none
    integer :: wall = 0
    contains
    logical function closed(i) result(res)
    integer, intent(in) :: i
    res = i == wall
    end function
    end module
    """)


def test_split_nest_may_call_functions_that_only_compute_their_results():
    with_face = WITH_FUNCTIONS.replace(
        """\
module forcing
implicit none
""",
        """\
module forcing
use walls
implicit none
""",
    ).replace("u(xi,yj,zk) / dx(xi+1)", "face(xi,yj,zk) / dx(xi+1)")
    assert "face(xi,yj,zk)" in with_face
    assert "use walls" in with_face
    text, records = split_scattered_sums(
        with_face, ["forcing::sources"], unordered=["*"], sources=[WALLS]
    )
    assert records[0].get("split") == 2

    # The assignments of the scalars, which every nest repeats, may call a
    # function that only computes its result too.
    first = with_face.replace("  xi = up(i)%xi\n", "  xi = first(i)\n")
    assert "xi = first(i)" in first
    assert (
        split_scattered_sums(
            first, ["forcing::sources"], unordered=["*"], sources=[WALLS]
        )[1][0].get("split")
        == 2
    )

    # Without the source of the module, the function it calls is unknown.
    assert split_scattered_sums(
        with_face, ["forcing::sources"], unordered=["*"]
    ) == (with_face, [])

    # A function that changes a variable does more than compute its result.
    changing = WALLS.replace(
        "res = i == wall\n",
        """\
res = i == wall
wall = wall + 1
""",
    )
    assert split_scattered_sums(
        with_face, ["forcing::sources"], unordered=["*"], sources=[changing]
    ) == (with_face, [])


def test_scattered_split_rejects_clock_read_in_copied_assignment():
    text = WITH_FUNCTIONS.replace("xi = up(i)%xi", "xi = first(i)").replace(
        "first = up(i)%xi",
        dedent("""\
            integer :: ticks
            call system_clock(ticks)
            first = up(i)%xi"""),
    )
    selected = ["forcing::sources"]
    safe = text.replace("call system_clock(ticks)", "ticks = 0")
    _, records = split_scattered_sums(safe, selected, unordered=["*"])
    assert records[0].get("split") == 2
    assert split_scattered_sums(text, selected, unordered=["*"]) == (text, [])


def test_nest_that_adds_to_elements_in_several_statements_is_split_in_one_nest_for_each():
    text, records = split_scattered_sums(
        SOURCES, ["forcing::sources"], unordered=["*"]
    )
    assert records == [
        {
            "routine": "forcing::sources",
            "line": 13,
            "arrays": ["q"],
            "split": 2,
        }
    ]
    head = "do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)  !$fort alone\n"
    scalars = "  xi = up(i)%xi\n  yj = up(i)%yj\n  zk = up(i)%zk\n"
    assert (
        head
        + scalars
        + "  q(xi,yj,zk) = q(xi,yj,zk) + u(xi,yj,zk) / dx(xi)\nend do\n"
        + head
        + scalars
        + "  q(xi+1,yj,zk) = q(xi+1,yj,zk) - u(xi,yj,zk) / dx(xi+1)\nend do\n"
        in text
    )

    # The order of the sums is that of the source unless something leaves it
    # free.
    assert split_scattered_sums(SOURCES, ["forcing::sources"]) == (SOURCES, [])
    licensed = SOURCES.replace("do i = 1", "!$fort reduction(+: q)\ndo i = 1")
    assert (
        split_scattered_sums(licensed, ["forcing::sources"])[1][0].get("split")
        == 2
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A value one iteration leaves for the next would start each nest anew.
        ("  zk = up(i)%zk\n", "  zk = zk + up(i)%zk\n"),
        # The first nest would have changed what the second reads.
        ("  zk = up(i)%zk\n", "  zk = up(i)%zk + int(q(1,1,1))\n"),
        ("u(xi,yj,zk) / dx(xi+1)", "q(xi,yj,zk) / dx(xi+1)"),
        # Not an addition.
        ("q(xi,yj,zk) + u(xi,yj,zk) / dx(xi)", "u(xi,yj,zk) / dx(xi)"),
        # Two additions to one element: one entry checks that tuple alone.
        ("q(xi+1,yj,zk) = q(xi+1,yj,zk)", "q(xi,yj,zk) = q(xi,yj,zk)"),
        # Elements that the loop's own variable chooses: the proof takes the
        # nest as it is, in one entry.
        (
            "q(xi+1,yj,zk) = q(xi+1,yj,zk) - u(xi,yj,zk) / dx(xi+1)",
            "q(i+1,1,1) = q(i+1,1,1) - u(xi,yj,zk) / dx(xi+1)",
        ),
        # A copy of the loop would count from the bound the first nest left,
        # begin from where it left the loop's variable, or call a function
        # that counts its calls again.
        (
            "do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)\n",
            """\
do i = 1, last  !$fort private(xi, yj, zk)
  last = 1
""",
        ),
        ("do i = 1, ubound(up, 1)", "do i = i, ubound(up, 1)"),
        ("do i = 1, ubound(up, 1)", "do i = 1, counted(1)"),
        # The function reads zk before the iteration assigns it: the second
        # nest would begin with the zk that the first one left.
        ("  xi = up(i)%xi\n", "  xi = up(i)%xi + depth(i)\n"),
        # Another name may reach q.
        (
            "real(8), intent(inout) :: q(0:,0:,0:)",
            "real(8), intent(inout), target :: q(0:,0:,0:)",
        ),
        # Every nest repeats the assignments of the scalars, and their calls:
        # one that counts its calls would count each twice.
        ("  xi = up(i)%xi\n", "  xi = counted(i)\n"),
        # The second nest's function would read what the first nest added.
        ("u(xi,yj,zk) / dx(xi+1)", "peek(xi) / dx(xi+1)"),
    ],
)
def test_nest_whose_additions_depend_on_each_other_is_not_split(old, new):
    assert old in WITH_FUNCTIONS
    changed = WITH_FUNCTIONS.replace(old, new)
    assert split_scattered_sums(
        changed, ["forcing::sources"], unordered=["*"]
    ) == (changed, [])


def test_scattered_split_leaves_nest_with_masked_addition_whole():
    masked = SOURCES.replace(
        "  q(xi+1,yj,zk) =", "  if (xi > 0) q(xi+1,yj,zk) ="
    )
    assert masked != SOURCES
    assert split_scattered_sums(
        masked, ["forcing::sources"], unordered=["*"]
    ) == (masked, [])


def test_nest_whose_copies_would_repeat_label_is_not_split():
    labelled = SOURCES.replace("  xi = up(i)%xi", "10 xi = up(i)%xi")
    assert labelled != SOURCES
    assert split_scattered_sums(
        labelled, ["forcing::sources"], unordered=["*"]
    ) == (labelled, [])


def test_nest_whose_bound_another_name_changes_is_not_split():
    # p is another name for last: the first nest leaves last at 1, and the
    # second would count to that.
    changed = WITH_FUNCTIONS
    for old, new in [
        ("integer :: last = 0\n", "integer, target :: last = 0\n"),
        (
            "integer :: i, xi, yj, zk\n",
            """\
integer :: i, xi, yj, zk
integer, pointer :: p
""",
        ),
        (
            "do i = 1, ubound(up, 1)  !$fort private(xi, yj, zk)\n",
            """\
p => last
do i = 1, last  !$fort private(xi, yj, zk)
  p = 1
""",
        ),
    ]:
        assert changed.count(old) == 1
        changed = changed.replace(old, new)
    assert split_scattered_sums(
        changed, ["forcing::sources"], unordered=["*"]
    ) == (changed, [])

    # Through its own name, as the bound reads it, the change shows.
    plain = changed.replace("  p = 1\n", "  last = 1\n")
    assert split_scattered_sums(
        plain, ["forcing::sources"], unordered=["*"]
    ) == (plain, [])


def test_each_nest_of_split_checks_only_its_own_elements(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path,
        {"forcing.f90": SOURCES},
        ("forcing::sources",),
        reorder_sums=("*",),
    )
    assert prepared["scattered_sums"][0]["split"] == 2
    assert prepared["selection"]["entries"] == 2
    assert prepared["selection"]["rejected"] == []

    # Each entry asks that the cells of its own addition differ.
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    entry_nests = [item["entry_nests"] for item in package[0]["entries"]]
    assert [
        [item["indices"] for item in nests["checked_tuples"]]
        for nests in entry_nests
    ] == [
        [
            [
                "int(up(i) % xi, kind(xi))",
                "int(up(i) % yj, kind(yj))",
                "int(up(i) % zk, kind(zk))",
            ]
        ],
        [
            [
                "int(up(i) % xi, kind(xi)) + 1",
                "int(up(i) % yj, kind(yj))",
                "int(up(i) % zk, kind(zk))",
            ]
        ],
    ]
