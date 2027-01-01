"""
Lent storage at run time: the same results as the native build, and no device
allocation per call.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    count_events,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_components import write_solver
from compiler.tests.test_resident_temporaries import (
    EXITS,
    SOURCE,
    write_epoch_exit,
    write_smooth_with_external,
    write_smooth_with_function,
    write_smooth_with_relay,
)

pytestmark = pytest.mark.cuda

MAIN = RESIDENT / "temporaries/smoother.f90"


def test_temporary_keeps_its_device_storage_from_call_to_call(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SOURCE,),
        {"smoother": MAIN},
        ("smooth::twice",),
        minimum_nests=2,
    )
    assert prepared["temporaries"] == [
        {"routine": "smooth::twice", "name": "old"}
    ]

    few, short = run_program(
        binaries["smoother"], 3, FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    many, long = run_program(
        binaries["smoother"], 12, FORT_RUNTIME_TRACE="1", cwd=tmp_path
    )
    assert (
        few == run_program(binaries["smoother-native"], 3, cwd=tmp_path).output
    )
    assert (
        many
        == run_program(binaries["smoother-native"], 12, cwd=tmp_path).output
    )

    # The device storage is made once, and no call waits for the queue to give
    # it back.
    assert count_events(short, "allocate") == count_events(long, "allocate") > 0
    assert count_events(long, "retire") == 0
    assert count_launches(long) == 2 * 12


def test_host_code_may_write_lent_temporary_before_any_entry_does(
    tmp_path, resident_builder
):
    # Host code that may read and change the array anywhere reads nothing of
    # storage no value of which was defined yet: it runs, and the results are
    # the native build's.
    module_text = SOURCE.read_text().replace(
        "allocate(old(0:n+1, n, n))\n",
        "allocate(old(0:n+1, n, n))\nold(0,1,1) = 0\n",
    )
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"smooth.f90": module_text},
        {"smoother": MAIN},
        ("smooth::twice",),
        minimum_nests=2,
    )
    assert prepared["temporaries"] == [
        {"routine": "smooth::twice", "name": "old"}
    ]
    assert [
        (finding["text"], finding["access"]) for finding in prepared["audit"]
    ] == [("old(0, 1, 1) = 0", "arrays")]
    device = run_program(binaries["smoother"], 3, cwd=tmp_path)
    native = run_program(binaries["smoother-native"], 3, cwd=tmp_path)
    assert device.output == native.output


@pytest.mark.parametrize("exit_kind", EXITS)
def test_nonempty_temporary_survives_epoch_end(
    tmp_path, resident_builder, exit_kind
):
    main = MAIN
    if exit_kind == "end stay":
        # The stay in twice must start its own epoch.
        main = (
            MAIN.read_text()
            .replace("!$fort enter", "")
            .replace("!$fort leave", "")
        )
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {SOURCE.name: write_epoch_exit(exit_kind)},
        {"smoother": main},
        ("smooth::twice",),
        minimum_nests=2,
    )
    check_queue_modes(binaries, "smoother", tmp_path, 1, launches=2)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(write_smooth_with_function(), id="function_component"),
        pytest.param(write_smooth_with_relay(), id="host"),
        pytest.param(write_smooth_with_external(), id="external"),
    ],
)
def test_function_may_end_epoch_before_deallocation(
    tmp_path, resident_builder, source
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {
            "solver.f90": write_solver("integer(kind(c_int))"),
            SOURCE.name: source,
        },
        {"smoother": MAIN},
        ("smooth::*", "fft_dp::write_values"),
    )
    check_queue_modes(binaries, "smoother", tmp_path, 1, launches=2)
