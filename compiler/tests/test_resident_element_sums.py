"""A nest that sums into array elements in a free order sums one iteration of its outer loops at a time first."""

import json
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.reductions import lower_element_sums
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)
from compiler.tests.resident_element_sums_support import SUMS

NEST = """do k = 1 + l, n - 1, 2
do j = 1, n
do i = 1, n
"""


def test_the_sum_into_an_element_goes_through_a_partial_sum_of_each_outer_iteration():
    text, (record,) = lower_element_sums(SUMS, ["sums::exchange"])
    assert record == {
        "procedure": "sums::exchange",
        "line": 12,
        "arrays": ["profile"],
    }
    # One partial sum for each iteration of the loops but the innermost, which runs along the first dimension.
    assert "  REAL(KIND = 8), allocatable, save :: fort_sum1_p1(:, :)\n" in text
    assert "fort_sum1_p1(j, k) = fort_sum1_p1(j, k) + part\n" in text
    assert "profile(k) = profile(k) + part" not in text
    # They are allocated where the loops leave what there is, with the bounds of the loops whichever way they run.
    allocation = text[
        text.index("if (allocated(fort_sum1_p1)) then") : text.index(
            "do k = 1 + l"
        )
    ]
    assert (
        "  if (any(lbound(fort_sum1_p1) > [min(1, n), min(1 + l, n - 1)]) .or. "
        "any(ubound(fort_sum1_p1) < [max(1, n), max(1 + l, n - 1)])) then\n"
        "    !$fort release(fort_sum1_p1)\n    deallocate(fort_sum1_p1)\n"
    ) in allocation
    assert (
        "if (.not. allocated(fort_sum1_p1)) "
        "allocate(fort_sum1_p1(min(1, n):max(1, n), min(1 + l, n - 1):max(1 + l, n - 1)))\n"
    ) in allocation
    # A nest sets them to zero before the nest, and one adds them to the elements after it; the directive
    # stays before the nest for what else it names.
    zero = "do k = 1 + l, n - 1, 2\n  do j = 1, n, 1\n    fort_sum1_p1(j, k) = 0\n  end do\nend do\n"
    fold = "do k = 1 + l, n - 1, 2\n  do j = 1, n, 1\n    profile(k) = profile(k) + fort_sum1_p1(j, k)\n  end do\nend do\n"
    assert (
        text.index(zero)
        < text.index("!$fort reduction(+: profile)\n" + NEST)
        < text.index(fold)
        < text.index("enddo\nend subroutine")
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # Nothing says the order is free.
        ("!$fort reduction(+: profile)\n", ""),
        # The element is chosen by the innermost loop: there is no loop left to sum along.
        ("profile(k) = profile(k) + part", "profile(i) = profile(i) + part"),
        # The array is used in another way as well.
        (
            "part = flux(i,j,k) * field(i,j,k)",
            "part = flux(i,j,k) * field(i,j,k) + profile(0)",
        ),
        # Two different elements.
        (
            "field(i,j,k) = field(i,j,k) - part",
            "profile(k+1) = profile(k+1) + part",
        ),
        # A single loop.
        (NEST, "do k = 1 + l, n - 1, 2\nj = 1\ni = 1\n"),
    ],
)
def test_a_nest_that_does_anything_else_with_the_array_stays_as_it_is(old, new):
    changed = SUMS.replace(old, new)
    if new.startswith("do k"):
        changed = changed.replace("enddo\nenddo\nenddo\nenddo", "enddo\nenddo")
    assert changed != SUMS
    assert lower_element_sums(changed, ["sums::exchange"]) == (changed, [])


def test_where_the_description_leaves_the_order_of_sums_free_a_nest_needs_no_directive():
    plain = SUMS.replace("!$fort reduction(+: profile)\n", "")
    # In the loop over l, the nest may be one that each iteration of an outer nest runs for itself: that takes
    # the directive still.
    assert lower_element_sums(plain, ["sums::exchange"], unordered=["*"]) == (
        plain,
        [],
    )
    alone = plain.replace("do l = 0, 1\n", "l = 0\n").replace(
        "enddo\nenddo\nenddo\nenddo", "enddo\nenddo\nenddo"
    )
    assert alone.count("enddo") == 3
    assert lower_element_sums(alone, ["sums::exchange"]) == (alone, [])
    text, records = lower_element_sums(
        alone, ["sums::exchange"], unordered=["sums::exchange"]
    )
    assert records == [
        {"procedure": "sums::exchange", "line": 11, "arrays": ["profile"]}
    ]
    assert "fort_sum1_p1(j, k) = fort_sum1_p1(j, k) + part\n" in text
    assert "!$fort" not in text.replace("!$fort release(fort_sum1_p1)", "")
    # Where the outer loops choose every element, each is summed in an iteration of its own already.
    chosen = alone.replace(
        "profile(k) = profile(k) + part",
        "profile(j + n * k) = profile(j + n * k) + part",
    )
    assert lower_element_sums(chosen, ["sums::exchange"], unordered=["*"]) == (
        chosen,
        [],
    )


def test_a_difference_and_a_sum_written_the_other_way_round_are_sums_too():
    for line in (
        "profile(k) = part + profile(k)",
        "profile(k) = profile(k) - part + 1",
    ):
        text, records = lower_element_sums(
            SUMS.replace("profile(k) = profile(k) + part", line),
            ["sums::exchange"],
        )
        assert len(records) == 1
        assert line.replace("profile(k)", "fort_sum1_p1(j, k)") in text


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_only_the_innermost_loop_is_left_to_run_inside_each_parallel_iteration(
    tmp_path,
):
    source = tmp_path / "sums.f90"
    source.write_text(SUMS)
    prepared = prepare(
        ResidentProject((source,), Selection(("sums::exchange",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        3,
        [],
    )
    # The line is that of the text the preparation had made of the source by then.
    assert prepared["element_sums"] == [
        {
            "procedure": "sums::exchange",
            "line": 14,
            "arrays": ["profile"],
            "source": str(source),
        }
    ]
    plan = json.loads(
        (Path(prepared["entries"][0]) / "compiler-report.json").read_text()
    )["execution_plan"]
    # The nest with its innermost loop inside each iteration, the partial sum of which it sets to zero first
    # (the two nests are fused), and the sums of each plane's partial sums.
    for region, shape in enumerate(
        [
            "2 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 1",
            "1 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 1",
        ]
    ):
        assert f"region {region}: {shape}" in plan
    assert "region 2" not in plan
