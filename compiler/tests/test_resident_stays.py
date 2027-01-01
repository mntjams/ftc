"""
Host code that runs while a stay is open is looked at, wherever the stay was
opened: in the source or by an edit, in the routine that runs it or in one
that it calls.
"""

import json
import re
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.directives import find_stay_holders
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    count_events,
    count_launches,
    prepare_sources,
    read_routine_text,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

WORK_SOURCE = RESIDENT / "stays/work/work.f90"
WORK = WORK_SOURCE.read_text()

MAIN_SOURCE = RESIDENT / "stays/work/main.f90"
MAIN = MAIN_SOURCE.read_text()


def test_directives_identify_routines_opening_stay():
    stays = find_stay_holders(
        [
            WORK,
            MAIN.replace(
                "allocate(x(100))\n", "allocate(x(100))\n!$fort stay\n"
            ),
        ]
    )
    assert stays.entering == {"work::step"}
    assert stays.staying == {"$program::main"}


class _Finding(NamedTuple):
    """What the audit says of one statement of host code."""

    # The routine the statement stands in, such as `$program::main`.
    routine: str

    # "arrays" where it takes arrays from the device, "publish" where it
    # brings every value back, "leave" where it ends the stay.
    access: str

    arrays: list[str]


def _audit_host_code(tmp_path, work, main, **options):
    """
    Prepare the module `work` and the program `main`, and read the audit.

    `work::scale` is selected, and `options` go to the project.
    The findings are keyed by the text of their statement, such as
    `x(1 : 50) = x(1 : 50) + 1`.
    """
    prepared, _ = prepare_sources(
        tmp_path,
        {"work.f90": work, "main.f90": main},
        ("work::scale",),
        project_options=options,
    )
    return {
        item["text"].strip(): _Finding(
            item["routine"],
            item["access"],
            item["arrays"],
        )
        for item in prepared["audit"]
    }


def test_host_code_of_caller_runs_in_stay_its_callee_opened(tmp_path):
    audit = _audit_host_code(tmp_path, WORK_SOURCE, MAIN_SOURCE)

    # The caller hands x to a call in which entries run: x may be on the device
    # when its statement runs.
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == (
        "$program::main",
        "arrays",
        ["x"],
    )


def test_host_code_runs_in_stay_that_edit_opens(tmp_path):
    def insert_enter_directive(texts):
        return {
            path: text.replace(
                "call scale(x, n)", "!$fort enter\ncall scale(x, n)"
            )
            for path, text in texts.items()
            if "call scale(x, n)" in text
        }

    audit = _audit_host_code(
        tmp_path,
        WORK.replace("!$fort enter\n", ""),
        MAIN_SOURCE,
        edit=insert_enter_directive,
    )
    assert audit["x(1 : 50) = x(1 : 50) + 1"] == (
        "$program::main",
        "arrays",
        ["x"],
    )


def test_host_code_outside_every_stay_is_not_looked_at(tmp_path):
    work = WORK.replace("!$fort enter\n", "")
    audit = _audit_host_code(
        tmp_path,
        work,
        MAIN.replace("!$fort leave\n", "").replace("!$fort close\n", ""),
    )
    assert audit == {}


@pytest.mark.cuda
def test_host_code_in_stay_opened_by_callee_sees_and_leaves_newest_values(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (WORK_SOURCE,),
        {"main": MAIN_SOURCE},
        ("work::scale",),
        minimum_nests=1,
    )

    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 3


REACHED = RESIDENT / "stays/grid.f90"


def test_selection_reaches_all_routines_called_by_selected_routine(tmp_path):
    source = REACHED
    named, _ = prepare_sources(
        tmp_path, (source,), ("grid::step",), output="named"
    )
    reached, _ = prepare_sources(
        tmp_path, (source,), (), reach=("step",), output="reached"
    )

    # Named alone, step compiles its own nest; relax and smooth are followed,
    # and their nests stay on the host.
    assert (named["selection"]["entries"], named["followed"]) == (
        1,
        ["grid::relax", "grid::smooth"],
    )

    # Reached from step, relax and what it calls are selected: smooth's carried
    # loop is rejected where it stands.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert [item["routine"] for item in reached["selection"]["rejected"]] == [
        "grid::smooth"
    ]

    # A loop of the root calls relax: relax launches entries once selected, so
    # the loop holds them, and relax and smooth are selected.
    staged, _ = prepare_sources(
        tmp_path, (source,), (), reach=("stages",), output="staged"
    )
    assert (staged["selection"]["entries"], staged["followed"]) == (1, [])

    # The loop of the root runs around relax's entries on the host.
    assert sorted(
        item["routine"] for item in staged["selection"]["rejected"]
    ) == ["grid::smooth", "grid::stages"]


SUMS = RESIDENT / "stays/sums/sums.f90"

# A routine the selection does not reach, whose threads call add.
TALLY = RESIDENT / "stays/sums/tally.f90"

SUMS_MAIN = RESIDENT / "stays/sums/main.f90"


def test_selection_reaches_into_what_threads_of_construct_it_reaches_call(
    tmp_path,
):
    reached, prepared_texts = prepare_sources(
        tmp_path, (SUMS,), (), reach=("advance",), output="reached"
    )
    text = prepared_texts["sums.f90"]

    # stage is selected, so one thread runs its construct; add, which only stage
    # calls, is selected with it and its loop is an entry.
    assert (reached["selection"]["entries"], reached["followed"]) == (2, [])
    assert "!$omp" not in read_routine_text(text, "stage")
    assert "!$omp" not in read_routine_text(text, "add")


def test_selection_leaves_to_threads_what_threads_elsewhere_call(tmp_path):
    reached, prepared_texts = prepare_sources(
        tmp_path,
        (
            SUMS,
            TALLY,
        ),
        (),
        reach=("advance",),
        output="reached",
    )
    text = prepared_texts["sums.f90"]

    # The threads of count call add too: add keeps its directive, and its loop
    # stays theirs.
    assert reached["selection"]["entries"] == 1
    assert "!$omp do" in read_routine_text(text, "add")


def test_selection_leaves_to_its_team_what_asks_which_thread_runs_it(
    tmp_path,
):
    reached, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "stays/noise.f90",),
        (),
        reach=("advance",),
        output="reached",
    )
    text = prepared_texts["noise.f90"]

    # One thread would compute what stir computes with the thread numbers of a
    # team: stir, and mix, whose construct runs it, keep their directives, and
    # only advance's loop is an entry.
    assert reached["selection"]["entries"] == 1
    assert "!$omp do" in read_routine_text(text, "stir")
    assert "!$omp parallel" in read_routine_text(text, "mix")


def test_component_arguments_select_specific_routine_for_generic_call(
    tmp_path,
):
    reached, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "stays/planes.f90",),
        (),
        reach=("advance",),
        output="reached",
    )
    text = prepared_texts["planes.f90"]

    # The team of generator_step calls set_2d, and advance calls set_3d.
    # Only set_3d is selected, but it stays on the host: any routine of a name
    # that threads call may be the one they run.
    rejected = reached["selection"]["rejected"]
    assert [item["routine"] for item in rejected] == ["planes::set_3d"]
    for name in ("set_2d", "set_3d"):
        assert "!$omp parallel do" in read_routine_text(text, name)


def test_selection_reaches_what_it_calls_where_entries_run_wherever_else_it_is_called(
    tmp_path,
):
    reached, _ = prepare_sources(
        tmp_path,
        (RESIDENT / "stays/points.f90",),
        (),
        reach=("advance",),
        output="reached",
    )

    # advance calls clear where entries may run: clear is selected, and its loop
    # is an entry.
    # That the loop of weigh calls it too, as host code, changes nothing about
    # that.
    assert (reached["selection"]["entries"], reached["followed"]) == (1, [])


# A loop over points that calls a Helper with a loop of its own.
POINTS = dedent("""\
    module walls
      implicit none
      real(8), allocatable :: profile(:)
    contains
      subroutine advance(u)
        real(8), contiguous, intent(inout) :: u(:)
        integer :: i
        do i = 1, size(u)
          call relax(u(i), i)
        end do
      end subroutine
      subroutine relax(x, i)
        real(8), intent(inout) :: x
        integer, intent(in) :: i
        integer :: k
        do k = 1, 3
          x = 0.5d0 * x + profile(k)
        end do
      end subroutine
    end module
    """)


def test_selection_leaves_out_what_loop_over_points_calls(tmp_path):
    reached, prepared_texts = prepare_sources(
        tmp_path, {"walls.f90": POINTS}, (), reach=("advance",)
    )

    # The loop is an entry with what it calls.
    # Selected as well, `relax` would get a refusal and Host access per point.
    assert reached["selection"]["entries"] == 1
    assert reached["selection"]["rejected"] == []
    relax = read_routine_text(prepared_texts["walls.f90"], "relax")
    assert "resident" not in relax


FRAMES = RESIDENT / "stays/frames/frames.f90"


def test_selection_reaches_what_loop_over_objects_calls_of_each(tmp_path):
    reached, prepared_texts = prepare_sources(
        tmp_path, (FRAMES,), (), reach=("advance",), output="reached"
    )
    text = prepared_texts["frames.f90"]

    # The loop of save_frames runs as often as there are frames, not as the
    # field is large: frame_save is selected, and asks for the field only where
    # a frame is due.
    assert reached["selection"]["entries"] == 1
    assert "resident" not in read_routine_text(text, "save_frames")
    saving = read_routine_text(text, "frame_save")
    assert (
        saving.index("if (due > this%written)")
        < saving.index("resident%observe")
        < saving.index("sum(field)")
    )


FRAMES_MAIN = RESIDENT / "stays/frames/main.f90"


@pytest.mark.cuda
def test_field_comes_back_only_for_frames_that_are_due(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FRAMES,),
        {"main": FRAMES_MAIN},
        (),
        reach=("advance",),
        minimum_nests=1,
    )

    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output

    # Of four steps, the second and the fourth save a frame: the field comes
    # back for those alone.
    # When the stay is left, the host holds its newest values already.
    assert count_events(device.trace, "download") == 2


# Writers as ELMM's frames are: each fills a buffer of its own and hands it to a
# routine that C may call as well, on a thread of its own, and keeps the times
# of what it wrote in a series that grows by a copy.
WRITERS = RESIDENT / "stays/writers/writers.f90"

WRITERS_MAIN = RESIDENT / "stays/writers/main.f90"


def test_writers_that_save_now_and_then_keep_stay_open(tmp_path):
    reached, prepared_texts = prepare_sources(
        tmp_path, (WRITERS,), (), reach=("advance",), output="reached"
    )
    text = prepared_texts["writers.f90"]

    # Nothing a writer does ends the stay: the calls it makes come to no entry.
    assert [
        finding["text"]
        for finding in reached["audit"]
        if finding["access"] == "leave"
    ] == []
    assert "resident" not in read_routine_text(text, "save_all")

    # C may call write_sums, on a thread of its own: it is not selected, and
    # nothing in it asks the domain.
    assert "resident" not in read_routine_text(text, "write_sums")


def test_selection_leaves_to_host_what_c_may_call(tmp_path):
    reached, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "stays/reports.f90",),
        (),
        reach=("advance",),
        output="reached",
    )
    text = prepared_texts["reports.f90"]

    # C may call report on a thread of its own, at any time: it is not selected,
    # and nothing in it asks the domain.
    # Its call from advance gets the array report reads.
    assert "resident" not in read_routine_text(text, "report")
    assert [
        (finding["text"], finding["arrays"]) for finding in reached["audit"]
    ] == [("CALL report", ["a"])]


@pytest.mark.cuda
def test_writers_bring_back_what_they_write_when_they_write_it(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (WRITERS,),
        {"main": WRITERS_MAIN},
        (),
        reach=("advance",),
        minimum_nests=1,
    )

    def check_writes(trace):
        # All four steps share one generation.
        assert (
            max(
                int(value)
                for value in re.findall(r"\bgeneration=(\d+)", "\n".join(trace))
            )
            == 1
        )

        # Download the field for both frames and one series element
        # after the series grew on the device.
        assert count_events(trace, "download") == 3

    check_queue_modes(
        binaries, "main", tmp_path, launches=5, check_trace=check_writes
    )


@pytest.mark.cuda
def test_what_threads_of_reached_construct_call_runs_on_device(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SUMS,),
        {"main": SUMS_MAIN},
        (),
        reach=("advance",),
        minimum_nests=2,
    )

    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output

    # Both loops of every step run on the device.
    assert count_launches(device.trace) == 8


def test_entry_has_same_names_wherever_it_is_prepared(tmp_path):
    names = []
    for place in ("one", "elsewhere/two"):
        directory = tmp_path / place
        directory.mkdir(parents=True)
        prepared, _ = prepare_sources(
            directory,
            {"grid.f90": REACHED.read_text()},
            ("grid::step", "grid::relax"),
        )
        packages = json.loads(
            (directory / "prepared/packages.json").read_text()
        )
        names.append(
            sorted(
                item["entry"]["fortran_module"]
                for package in packages
                for item in package["entries"]
            )
        )
        assert len(names[-1]) == prepared["selection"]["entries"] == 2
    assert names[0] == names[1]


# A writer that reaches the buffer it writes out through a C address.
# Only its caller can name that buffer.
ADDRESSED = RESIDENT / "stays/addressed/addressed.f90"


def list_writer_accesses(prepared):
    """List each Host access before `write_frame` by its kind and arrays."""
    return [
        (finding["access"], finding["arrays"])
        for finding in prepared["audit"]
        if finding["calls"] == ["addressed::write_frame"]
    ]


def test_values_come_back_before_writer_gets_address(tmp_path):
    reached, _ = prepare_sources(
        tmp_path, (ADDRESSED,), (), reach=("advance",), output="reached"
    )

    # Every call of write_frame hands over the address of a frame, and its
    # caller asks for what the writer reaches through it.
    assert reached["selection"]["entries"] == 2
    assert reached["selection"]["rejected"] == []
    assert list_writer_accesses(reached) == [("publish", ["last%buffer"])]


def test_values_come_back_for_buffer_handed_to_plain_dummy(tmp_path):
    source = (
        ADDRESSED.read_text()
        .replace("fill(this,", "fill(buffer,")
        .replace(
            "type(frame), intent(inout) :: this",
            "real(4), intent(inout) :: buffer(:)",
        )
        .replace("this%buffer(i)", "buffer(i)")
        .replace("fill(last,", "fill(last%buffer,")
    )
    report, _ = prepare_sources(
        tmp_path, {"addressed.f90": source}, (), reach=("advance",)
    )
    assert report["selection"]["entries"] == 2
    assert list_writer_accesses(report) == [("publish", ["last%buffer"])]


ADDRESSED_MAIN = RESIDENT / "stays/addressed/main.f90"


@pytest.mark.cuda
def test_buffer_that_host_code_reaches_through_address_has_its_values_there(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (ADDRESSED,),
        {"main": ADDRESSED_MAIN},
        (),
        reach=("advance",),
        minimum_nests=2,
    )
    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 6

    # One stay throughout: nothing brings every value back.
    assert (
        max(
            int(value)
            for value in re.findall(
                r"\bgeneration=(\d+)", "\n".join(device.trace)
            )
        )
        == 1
    )
