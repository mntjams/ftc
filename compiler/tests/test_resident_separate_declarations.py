"""Host access to arrays declared across statements."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "separate_declarations/solver.f90"
ROUTINES = (
    "solver::run",
    "solver::update",
    "solver::update_implicit",
    "operations::fill",
    "operations::double_values",
)


@pytest.mark.cuda
def test_host_reads_and_writes_separately_declared_arrays(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        [SOURCE],
        {"example": RESIDENT / "run_solver.f90"},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "example", tmp_path, launches=11)
    assert list(map(int, output.split())) == [
        3,
        14,
        3,
        22,
        3,
        26,
        15,
        19,
    ]


def test_mixed_declarations_bind_only_arrays(tmp_path):
    prepared, text = prepare_sources(
        tmp_path, [SOURCE], ROUTINES
    ).select_source(SOURCE.name)
    assert prepared["selection"]["entries"] == 2
    for name, array in (
        ("update", "z"),
        ("run", "z"),
        ("update_implicit", "x"),
    ):
        routine = read_routine_text(text, name)
        read = f"total = {array}(1)"
        assert any(
            item["routine"] == f"solver::{name}"
            and item["text"] == read
            and item["arrays"] == [array]
            for item in prepared["audit"]
        )
        before_read = routine.split(f"call fill({array}, 64)", 1)[1].split(
            read, 1
        )[0]
        assert f"resident%held({array})" in before_read
    assert "REAL(KIND = 8) :: scalar" in text
    assert "REAL(KIND = 8) :: p" in text
    run = read_routine_text(text, "run")
    shadow = run.split("real(8) :: z", 1)[1].split("end block", 1)[0]
    assert "resident%" not in shadow
    for name in ("attr", "direct", "backing", "scratch"):
        assert f"resident%held({name})" in run
    assert "allocated(scratch)" in run
    check_prepared_fortran(tmp_path, prepared, preprocess=True)
