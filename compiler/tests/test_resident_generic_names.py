"""
Calls by generic names, of which a scope nearer to the call gives only some
routines.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "generic_names"


@pytest.mark.cuda
def test_routine_of_outer_interface_reads_device_values(
    tmp_path, resident_builder
):
    # Each call runs the routine of the module around it, which reads the array
    # that the Entry before changed.
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SOURCES / "work.f90",),
        {"main": SOURCES / "main.f90"},
        ("steps::call_*", "steps::reference_*"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=4)
    assert output.split() == ["2", "3", "8", "10"]
