"""
Programs whose output changes if FTC takes a generic reference for one that
runs another Routine than it does.
"""

import pytest

from compiler.tests.resident_application_support import (
    GroupedProgram,
    build_grouped,
    check_queue_modes,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "generic_references"

# The programs, and the kernels that each launches.
LAUNCHES = {
    "assignments": 9,
    "operators": 8,
    "private": 6,
    "references": 24,
    "rows": 6,
    "sequence": 1,
    "stay": 6,
}


def group_program(name: str) -> GroupedProgram:
    """Describe a program by its name."""
    return GroupedProgram(
        {f"{name}.f90": SOURCES / f"{name}.f90"},
        SOURCES / f"{name}_main.f90",
        ("flow::step", "frames::flatten") if name == "stay" else ("*::gpu_*",),
    )


@pytest.mark.cuda
@pytest.mark.parametrize("name", LAUNCHES)
def test_reference_runs_routine_of_native_program(
    tmp_path, resident_builder, name
):
    _, binaries = build_grouped(
        resident_builder,
        "generic_references",
        {name: group_program(name) for name in LAUNCHES},
        name,
        joint=False,
    )
    check_queue_modes(binaries, name, tmp_path, launches=LAUNCHES[name])
