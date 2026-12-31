"""
An array whose elements all hold one constant is an array like any other.

`smooth` in `masks.f90` fills `use` with 1 and `on` with `.true.` before a Nest
reads them.
"""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

MASKS = RESIDENT / "constant_arrays/masks.f90"
MAIN = RESIDENT / "constant_arrays/main.f90"


def test_nests_with_constant_masks_become_entries(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (MASKS,), ("masks::smooth",))
    assert prepared["selection"]["nests"] == 4
    assert prepared["selection"]["rejected"] == []


def test_version_without_optional_argument_keeps_its_mask(tmp_path):
    # `el` is all `.true.` where the call leaves out `keep`.
    lines = dedent("""\
        module lines
        implicit none
        contains
        subroutine smooth(u, n, m, keep)
        integer, intent(in) :: n, m
        real(8), intent(inout) :: u(0:m+1, n)
        real(8), intent(in), optional :: keep(0:m+1, n)
        real(8) :: tmp(0:ubound(u,1))
        logical :: el(0:ubound(u,1))
        integer :: i, j
        !$omp parallel do private(i, j, tmp, el)
        do j = 1, n
          tmp = u(:, j)
          el = .true.
          if (present(keep)) el = keep(:, j) > 0
          do i = 1, m
            if (el(i-1) .and. el(i+1)) u(i, j) = 0.5d0 * (tmp(i-1) + tmp(i+1))
          end do
        end do
        end subroutine
        subroutine twice(u, n, m, keep)
        integer, intent(in) :: n, m
        real(8), intent(inout) :: u(0:m+1, n)
        real(8), intent(in) :: keep(0:m+1, n)
        call smooth(u, n, m)
        call smooth(u, n, m, keep)
        end subroutine
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"lines.f90": lines}, ("lines::smooth", "lines::twice")
    )
    assert [record["version"] for record in prepared["helpers"]] == [
        "smooth_fort_1"
    ]
    assert prepared["selection"]["nests"] == 7
    assert prepared["selection"]["rejected"] == []


@pytest.mark.cuda
def test_constant_masks_give_native_results(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path, resident_builder, (MASKS,), {"main": MAIN}, ("masks::smooth",)
    )
    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) > 0
