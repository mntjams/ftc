"""Host access to arrays named like intrinsic functions."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

ROUTINES = ("operations::fill", "operations::double_values")
SOURCE = RESIDENT / "intrinsic_names/work.f90"


def _write_program(name="all", imported="use data", local=""):
    return dedent(f"""\
        program main
          use operations
          {imported}
          implicit none
          real(8) :: total
          {local}
          {name} = 1
          !$fort enter
          call fill({name}, 64)
          total = {name}(1)
          {name}(1) = 7
          call increment({name}(2))
          call double_values({name}, 64)
          !$fort leave
          print *, int(total), int({name}(1)), int({name}(2))
          !$fort close
        end program
        """)


@pytest.mark.cuda
def test_host_reads_and_writes_imported_array_named_all(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": SOURCE},
        {"main": _write_program()},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output.split() == ["3", "14", "10"]


@pytest.mark.parametrize(
    ("name", "imported", "local"),
    [
        ("w", "use data", ""),
        ("all", "use data", ""),
        ("range", "use data", ""),
        ("size", "use data", ""),
        ("maxval", "use data", ""),
        ("all", "use data, only: all", ""),
        ("all", "use data, only: all => w", ""),
        ("w", "use data, only: w => all", ""),
        ("all", "", "real(8) :: all(64)"),
    ],
)
def test_host_access_follows_visible_array(tmp_path, name, imported, local):
    prepared, texts = prepare_sources(
        tmp_path,
        {"work.f90": SOURCE, "main.f90": _write_program(name, imported, local)},
        ROUTINES,
    )
    assert prepared["selection"]["entries"] == 2
    main = texts["main.f90"].lower()
    assert main.count(f"resident%held({name})") == 3
    assert main.count("resident%observe(") == 1
    assert main.count("resident%host_takes(") == 2


def test_imported_size_reads_subscript_array(tmp_path):
    program = RESIDENT / "intrinsic_names/indices.f90"
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "work.f90": SOURCE.read_text().replace("real(8)", "integer"),
            "main.f90": program,
        },
        ROUTINES,
    )
    assert any(
        set(item["arrays"]) == {"indices", "size"} for item in prepared["audit"]
    )


def test_genuine_intrinsic_calls_respect_local_scope(tmp_path):
    program = RESIDENT / "intrinsic_names/intrinsic.f90"
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": SOURCE, "main.f90": program}, ROUTINES
    )
    assert [(item["text"], item["arrays"]) for item in prepared["audit"]] == [
        ("total = MAXVAL(w)", ["w"])
    ]


def test_associate_name_hides_imported_array(tmp_path):
    program = RESIDENT / "intrinsic_names/associate.f90"
    _, texts = prepare_sources(
        tmp_path, {"work.f90": SOURCE, "main.f90": program}, ROUTINES
    )
    body = texts[program.name].split("associate (all => w(1:3))")[1]
    before = body.split("total = all(1)")[0]
    assert "call resident%publish()" in before
