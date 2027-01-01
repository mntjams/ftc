"""
Declarations of one meaning in several forms, at run time.

A Helper takes INTENT(IN OUT) and VALUE arguments, constants are powers and
literals of a stated kind, an array has the kind C_INT for a default INTEGER
dummy, and a host routine gives INTENT in a statement of its own.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

DECLARATIONS = RESIDENT / "declarations"


def test_equivalent_declarations_give_native_results(
    tmp_path, resident_builder
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (DECLARATIONS / "work.f90",),
        {"main": DECLARATIONS / "main.f90"},
        ("work::*",),
        minimum_nests=2,
    )
    assert prepared["selection"]["entries"] == 2
    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output

    # In each of the three rounds, one launch of advance and two of mark.
    assert count_launches(device.trace) == 3 * 3
