"""Host access on entry to BLOCK and in its executable part."""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

WORK = RESIDENT / "block/work.f90"
MAIN = RESIDENT / "block/main.f90"
ROUTINES = ("work::fill", "work::set_values")


@pytest.mark.parametrize("initializer", ["", " = frame()"])
def test_block_declarations_stay_before_host_access(tmp_path, initializer):
    declaration = "type(frame) :: k"
    source = MAIN.read_text().replace(declaration, declaration + initializer)
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": WORK, "main.f90": source}, ROUTINES
    )
    check_prepared_fortran(tmp_path, prepared)
    before, after = texts["main.f90"].split("integer :: count")
    assert "k%s" not in before
    access, assignment = after.split("k = o")
    access = "".join(access.replace("&", "").split())
    assert "resident%host_takes([resident%held(k%s)])" in access
    assert "resident%observe([resident%held(o%s)])" in access
    assert "call fill(k, n)" in assignment


@pytest.mark.parametrize("loop", [False, True])
def test_block_bound_uses_local_import(tmp_path, loop):
    source = MAIN.read_text()
    if loop:
        source = (
            source.replace(
                "type(frame) :: o", "type(frame) :: o\n  integer :: i"
            )
            .replace(
                "  block\n    use work", "  do i = 1, 2\n  block\n    use work"
            )
            .replace("  !$fort leave", "  end do\n  !$fort leave")
        )
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": WORK, "main.f90": source}, ROUTINES
    )
    check_prepared_fortran(tmp_path, prepared)
    after = texts["main.f90"].rsplit("call set_values(w)", 1)[1]
    assert after.index("resident%publish()") < after.index("use work")


def test_block_inquiry_skips_host_access_until_nested_bound(tmp_path):
    _, texts = prepare_sources(tmp_path, (WORK, MAIN), ROUTINES)
    body = texts["main.f90"].lower().split("call set_values(w)")[1]
    inquiry, nested = body.split("print '(i0)', size(extent)")
    assert "resident%" not in inquiry
    assert nested.index("resident%held(w)") < nested.index("room(int(w(1)))")


@pytest.mark.cuda
def test_block_reads_see_device_writes(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path, resident_builder, (WORK,), {"main": MAIN}, ROUTINES
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=4)
    assert output.split() == ["5", "64", "3", "3"]
