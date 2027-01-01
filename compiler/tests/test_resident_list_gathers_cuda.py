"""
A nest that reads the lists of the elements of a table, at run time: the
values are the native program's, also after the host changes a list.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.project import (
    PreparedProject,
)
from compiler.tests.resident_application_support import (
    build_programs,
    count_events,
    count_launches,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_list_gathers import (
    DUMMY_TABLE_SOURCE,
    ELEMENT_DRIVER_SOURCE,
    ELEMENT_WALLS_SOURCE,
    INTERPOLATING,
    INTERPOLATING_RANK_TWO,
    INTERPOLATIONS,
    WALLS,
    WALLS_HELPER_SOURCE,
    WALLS_RANK_TWO_SOURCE,
)

pytestmark = pytest.mark.cuda

WALLS_NESTED_HELPER = RESIDENT / "list_gathers/nested_helper.f90"


class _Run(NamedTuple):
    """A run of the program that interpolates, prepared and native."""

    # What ``prepare`` returned.
    prepared: PreparedProject

    # What the prepared build printed, and what the native one did.
    values: str
    native_values: str

    # The runtime's trace of the prepared build, one line an event.
    trace: list[str]


def _run_interpolating(
    tmp_path,
    resident_builder,
    walls: Path | str,
    program_text: Path | str = INTERPOLATING,
    *,
    also_select=(),
    driver: Path | None = None,
):
    """
    Prepare, build and run the program that interpolates with the module
    ``walls``, beside its native build.

    A ``driver``, the source of a module ``driver``, holds the selected
    ``interpolate`` in place of ``walls``.
    """
    modules = {"walls.f90": walls}
    selected = "walls::interpolate"
    if driver is not None:
        modules[driver.name] = driver
        selected = "driver::interpolate"
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        modules,
        {"interpolating": program_text},
        (selected, *also_select),
    )

    return _run_program(tmp_path, prepared, binaries, "interpolating")


def _run_program(tmp_path, prepared, binaries, name):
    traced, native = run_twins(binaries, name, tmp_path)
    return _Run(prepared, traced.output, native.output, traced.trace)


def run_interpolation(tmp_path, resident_builder, name: str) -> _Run:
    """Run a program of the group ``INTERPOLATIONS``."""
    built = INTERPOLATIONS.build(resident_builder, "interpolations", name)
    return _run_program(tmp_path, *built, name)


def test_interpolations_from_gathered_lists_are_native_ones(
    tmp_path, resident_builder
):
    run = run_interpolation(tmp_path, resident_builder, "interpolating")
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3

    # The three calls run on the device, each from the lists as they are then.
    assert count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_nest_that_changes_its_lists_unseen_runs_as_it_is_written(
    tmp_path,
    resident_builder,
):
    # A defined assignment changes a list where the nest names none.
    flagging = (
        WALLS.replace(
            "real(8), allocatable :: u(:), w(:)\n",
            dedent("""\
                real(8), allocatable :: u(:), w(:)
                interface assignment(=)
                  module procedure from_flag
                end interface
                """),
        )
        .replace("  real(8) :: s\n", "  real(8) :: s, t\n")
        .replace(
            "w(i) = s\n",
            dedent("""\
                w(i) = s
                t = s > 0
                w(i) = w(i) + t
                """),
        )
        .replace(
            "end module",
            dedent("""\
                subroutine from_flag(r, f)
                  real(8), intent(out) :: r
                  logical, intent(in) :: f
                  r = merge(1d0, 0d0, f)
                  points(4)%ip(1)%coef = points(4)%ip(1)%coef + 1
                end subroutine
                end module"""),
        )
    )
    run = _run_interpolating(tmp_path, resident_builder, flagging)
    assert run.values == run.native_values
    assert [record["reason"] for record in run.prepared["gathered_lists"]] == [
        "the nest may run a routine that an interface defines: t = s > 0"
    ]
    assert count_launches(run.trace) == 0


def test_rank_two_table_interpolations_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        WALLS_RANK_TWO_SOURCE,
        INTERPOLATING_RANK_TWO,
    )
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert len(run.values.splitlines()) == 3
    assert count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_multiline_list_reference_interpolations_are_native_ones(
    tmp_path, resident_builder
):
    multiline = WALLS.replace(
        "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
        dedent("""\
            s = s + points(i)%ip(j)% &
                coef * u(points(i)%ip(j)% &
                xi)
        """),
    )
    run = _run_interpolating(tmp_path, resident_builder, multiline)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_helper_list_read_interpolations_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(tmp_path, resident_builder, WALLS_HELPER_SOURCE)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_nested_element_version_helper_lists_are_native_ones(
    tmp_path, resident_builder
):
    run = _run_interpolating(tmp_path, resident_builder, WALLS_NESTED_HELPER)
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["points%ip"], True)]
    assert run.values == run.native_values
    assert count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_element_helper_of_another_source_interpolations_are_native(
    tmp_path, resident_builder
):
    program = INTERPOLATING.read_text().replace(
        "use walls\n", "use walls\nuse driver\n"
    )
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        ELEMENT_WALLS_SOURCE,
        program.replace("call interpolate()", "call interpolate(u)"),
        driver=ELEMENT_DRIVER_SOURCE,
    )
    assert not run.prepared["selection"]["rejected"]
    assert [
        (record["lists"], record["compiled"])
        for record in run.prepared["gathered_lists"]
    ] == [(["pp%ip"], True)]
    assert run.values == run.native_values
    assert count_launches(run.trace) == 3, "\n".join(run.trace[-40:])


def test_repeated_calls_without_list_change_upload_copies_once(
    tmp_path, resident_builder
):
    run = run_interpolation(tmp_path, resident_builder, "repeated")
    assert not run.prepared["selection"]["rejected"]
    assert run.values == run.native_values
    assert count_launches(run.trace) == 10, "\n".join(run.trace[-40:])

    # One upload each for u, points%n, start1, coef, and xi across all 10 calls.
    assert count_events(run.trace, "upload") == 5, "\n".join(
        line for line in run.trace if "upload" in line
    )


def test_refreshing_one_gather_does_not_invalidate_another(
    tmp_path, resident_builder
):
    loop = WALLS[WALLS.index("  do i =") : WALLS.index("end subroutine")]
    walls = WALLS.replace("end subroutine", loop + "end subroutine")
    program = RESIDENT / "list_gathers/repeated.f90"
    run = _run_interpolating(tmp_path, resident_builder, walls, program)
    assert run.values == run.native_values
    assert count_launches(run.trace) == 12

    # Each gather uploads three copies twice.
    # The entries share u and n, and the write to points invalidates n once.
    assert count_events(run.trace, "upload") == 15


def test_host_mutations_in_one_stay_without_bound_element_field(
    tmp_path, resident_builder
):
    walls = RESIDENT / "list_gathers/mutate_in_stay/walls.f90"
    program = RESIDENT / "list_gathers/mutate_in_stay/main.f90"
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        walls,
        program,
        also_select=("walls::run_stay",),
    )
    assert run.values == run.native_values
    assert count_launches(run.trace) == 4


def test_dummy_table_refreshes_when_different_tables_passed(
    tmp_path, resident_builder
):
    program = RESIDENT / "list_gathers/two_tables.f90"
    run = _run_interpolating(
        tmp_path, resident_builder, DUMMY_TABLE_SOURCE, program
    )
    assert run.values == run.native_values
    assert count_launches(run.trace) == 2


def test_table_built_anew_where_last_one_stood_is_gathered_again(
    tmp_path, resident_builder
):
    # Each step builds its table while it has none, and the table goes at the
    # end of the step: the next one may stand at the same address with the
    # same bounds.
    walls = RESIDENT / "list_gathers/rebuilt/walls.f90"
    program = RESIDENT / "list_gathers/rebuilt/main.f90"
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        walls,
        program,
        also_select=("walls::drive",),
    )
    assert (
        "host_gives_elements"
        in (tmp_path / "prepared/sources/walls.f90").read_text()
    )
    assert run.values == run.native_values
    assert count_launches(run.trace) == 2


def test_entry_writing_gathered_field_refuses_gather_and_matches_native(
    tmp_path,
    resident_builder,
):
    walls = WALLS.replace(
        "end module",
        dedent("""\
            subroutine update_coefs()
              integer :: j
              do j = 1, size(points(1)%ip)
                points(1)%ip(j)%coef = 2.0d0 * points(1)%ip(j)%coef
              end do
            end subroutine
            end module"""),
    )
    program = RESIDENT / "list_gathers/writer.f90"
    run = _run_interpolating(
        tmp_path,
        resident_builder,
        walls,
        program,
        also_select=("walls::update_coefs",),
    )
    assert [r["compiled"] for r in run.prepared["gathered_lists"]] == [False]
    assert run.values == run.native_values
