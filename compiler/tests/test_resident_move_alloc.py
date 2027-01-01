"""Host access around MOVE_ALLOC while Entries keep other arrays."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.source_paths import RESIDENT

WORK = RESIDENT / "move_alloc/work.f90"


def write_move(arguments="box, other", *, dtype="type(token)"):
    """Vary the argument order and the declarations of both allocatables."""
    return (
        WORK.read_text()
        .replace("move_alloc(box, other)", f"move_alloc({arguments})")
        .replace("type(token), allocatable", f"{dtype}, allocatable")
    )


@pytest.mark.parametrize("dtype", ["integer", "type(token)"])
def test_move_alloc_leaves_unrelated_arrays_on_device(dtype, tmp_path):
    report, text = prepare_sources(
        tmp_path,
        {WORK.name: write_move(dtype=dtype)},
        ("work::step",),
        minimum_nests=1,
    ).select_source(WORK.name)
    assert report["audit"] == []
    assert "resident%end_epoch()" not in text


def test_values_come_back_before_object_of_any_type_is_moved(tmp_path):
    report, _ = prepare_sources(
        tmp_path,
        {WORK.name: write_move(dtype="class(*)")},
        ("work::step",),
        minimum_nests=1,
    )
    (finding,) = report["audit"]
    assert finding["access"] == "publish"


def test_move_alloc_preserves_status_write_before_destination(tmp_path):
    source = write_move("stat=a(1), from=box, to=other", dtype="integer")
    report, text = prepare_sources(
        tmp_path, {WORK.name: source}, ("work::step",), minimum_nests=1
    ).select_source(WORK.name)
    (finding,) = report["audit"]
    assert finding["arrays"] == ["a"]
    assert finding["access"] == "arrays"
    assert text.index(
        "resident%host_takes(", text.index("end do")
    ) < text.index("call move_alloc(")


def test_module_routine_named_move_alloc_keeps_its_own_effects(tmp_path):
    routine = dedent("""\
        subroutine move_alloc(x, y)
          type(token), allocatable :: x, y
        end subroutine
        end module
        """)
    report, _ = prepare_sources(
        tmp_path,
        {WORK.name: write_move().replace("end module", routine)},
        ("work::step",),
        minimum_nests=1,
    )
    assert report["audit"] == []
