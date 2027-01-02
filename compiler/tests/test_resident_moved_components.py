"""
MOVE_ALLOC moves the allocation of an array component as it moves that of an
array: what is kept of it goes with it, and what the receiving component held
before is released first.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

FACES = RESIDENT / "moved_components/faces.f90"

MAIN = RESIDENT / "moved_components/main.f90"


def test_moving_allocation_of_component_releases_only_what_receiving_one_held(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path, (FACES,), ("faces::smooth", "faces::step")
    )
    text = prepared_texts["faces.f90"]
    assert result["followed"] == ["faces::swap"]
    swap = text[text.index("subroutine swap") :]

    # The allocations change their names; the values on the device stay with
    # them.
    # What a receiving component held before goes, and is released where the
    # statement stands.
    assert "host_modify" not in swap
    assert "observe" not in swap
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [
        ("CALL move_alloc(f % flux, tmp)", ["tmp"]),
        ("CALL move_alloc(f % next, f % flux)", ["f%flux"]),
        ("CALL move_alloc(from = tmp, to = f % next)", ["f%next"]),
        ("END SUBROUTINE", ["tmp"]),
    ]
    assert swap.index("call resident%release(f%flux)") < swap.index(
        "call move_alloc(f % next, f % flux)"
    )

    # Only what the routine's own array may hold goes at other places.
    assert "resident%release(tmp)" in swap
    assert "publish" not in swap


@pytest.mark.cuda
def test_moved_components_keep_their_values_on_device(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FACES,),
        {"main": MAIN},
        ("faces::smooth", "faces::step"),
        minimum_nests=1,
    )

    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output

    # Every step runs on the device: the swap hands nothing back.
    assert count_launches(device.trace) == 5
