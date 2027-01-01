"""
Host code between Entries gives native results, whatever name, pointer, type or
call it reaches the kept arrays by.
"""

import pytest

from compiler.resident.build import FORTRAN_OPTIONS
from compiler.tests.resident_application_support import (
    GroupedProgram,
    build_grouped,
    build_programs,
    check_queue_modes,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "host_access"

# The programs, and the kernels that each launches.
# Each has its own module, and its Routines named `gpu_*` are selected.
LAUNCHES = {
    "given": 13,
    "loops": 31,
    "boxes": 2,
    "copies": 3,
    "pointers": 24,
    "elements": 0,
    "types": 2,
    "stays": 7,
    "endings": 21,
    "unseen": 5,
    "operations": 2,
    "hidden": 21,
    "functions": 10,
    "chosen": 0,
}


def group_program(name: str) -> GroupedProgram:
    """Describe a program by its name."""
    files = ["work.f90", f"{name}.f90"]
    if name == "unseen":
        files.append("views.f90")
    return GroupedProgram(
        {file: SOURCES / file for file in files},
        SOURCES / f"{name}_main.f90",
        ("work::*", *([] if name == "stays" else [f"{name}::gpu_*"])),
    )


@pytest.mark.cuda
@pytest.mark.parametrize("name", LAUNCHES)
def test_host_code_sees_and_keeps_every_value(tmp_path, resident_builder, name):
    # Prepared together, one program could hide the fault of another.
    _, binaries = build_grouped(
        resident_builder,
        "host_access",
        {name: group_program(name) for name in LAUNCHES},
        name,
        joint=False,
    )
    check_queue_modes(binaries, name, tmp_path, launches=LAUNCHES[name])


@pytest.mark.cuda
def test_undefined_pointer_is_not_followed(tmp_path, resident_builder):
    # Without optimization, the pointer holds what the stack held before.
    program = group_program("addresses")
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        program.modules,
        {"addresses": program.text},
        program.routines,
        fortran_options=(*FORTRAN_OPTIONS, "-O0"),
    )
    check_queue_modes(binaries, "addresses", tmp_path, launches=2)
