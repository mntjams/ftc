"""What the host asks ahead of an entry has the value that its nest sees."""

import re

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "asked_ahead"
ROUTINES = tuple(
    f"work::{name}"
    for name in ("guard", "choose", "keep", "flushing", "mirror")
)


def test_host_asks_nothing_that_may_fail(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path, (SOURCE / "work.f90", SOURCE / "main.f90"), ROUTINES
    )
    assert prepared["selection"]["entries"] == 4
    asked = re.findall(r"= \.not\. \((.*)\)\n", texts["work.f90"])
    assert asked == ["m > 0", "n > 9", "n > 9", "n > 8"]
    (array,) = prepared["private_arrays"]
    assert array.get("reason") == (
        "a bound of a loop around it may divide by zero: n / k"
    )


@pytest.mark.cuda
def test_device_sees_values_of_source(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SOURCE / "work.f90",),
        {"ahead": SOURCE / "main.f90"},
        ROUTINES,
    )
    device, native = run_twins(binaries, "ahead")
    assert device.output == native.output
    assert count_launches(device.trace) == 4
