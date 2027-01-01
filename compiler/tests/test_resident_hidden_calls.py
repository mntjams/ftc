"""
Functions that run without a plain reference: through a defined operator, an
intrinsic operator that an interface redefines, or the name of an intrinsic
function.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_and_run,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

HIDDEN_CALLS = RESIDENT / "hidden_calls"
ROUTINES = (
    "work::count*",
    "work::decide",
    "work::double_by_helper",
    "work::bump",
)


def test_host_access_repeats_no_hidden_call(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path, [HIDDEN_CALLS / "work.f90"], ROUTINES
    )
    conditions = [
        line.partition("resident%active")[2].strip()
        for line in texts["work.f90"].splitlines()
        if "resident%active" in line
    ]

    # The Nests over `x` ask their own bounds, the loops on the host nothing.
    assert set(conditions) == {"", ".and. ((SIZE(x)) >= (1))"}

    # The Nests of `decide` and `double_by_helper` stay on the host.
    assert prepared["selection"]["entries"] == 4
    assert "if (a == b) print *, 'equal'" in texts["work.f90"]


@pytest.mark.cuda
def test_hidden_calls_run_as_often_as_native_ones(tmp_path, resident_builder):
    device, native = build_and_run(
        tmp_path,
        resident_builder,
        HIDDEN_CALLS / "work.f90",
        HIDDEN_CALLS / "main.f90",
        *ROUTINES,
    )
    assert device.output == native.output
    assert native.output.splitlines()[-2].split() == ["calls", "19"]
