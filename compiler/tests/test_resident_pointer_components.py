"""Host access follows pointer components to arrays kept by Entries."""

from pathlib import Path
from textwrap import dedent, indent

import pytest

from compiler.tests.resident_application_support import (
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "pointer_components/frames.f90"
ROUTINES = ("frames::*",)
MAIN = RESIDENT / "pointer_components/main.f90"
OUTSIDE = RESIDENT / "pointer_components/outside.f90"


def prepare_run(tmp_path, outside=("ext",), source: Path | str = SOURCE):
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES, outside_code=outside
    ).select_source("frames.f90")
    return read_routine_text(text, "run")


def test_values_come_back_before_use_of_pointer_target(tmp_path):
    run = "".join(prepare_run(tmp_path).lower().split()).split("h(2)%p=>")[0]
    show = "print*,int(one%p(1,1))"
    read, after_read = run.split("callfill_s(d,64)", 1)[1].split(show, 1)
    write, _ = after_read.split("one%p(1,1)=7", 1)
    rebound = run.rsplit("one%p=>d%s", 1)[1]
    guard = run.split("nullify(one%p)")[1]
    assert guard.index("if(associated(one%p))then") < guard.index(
        "resident%publish()"
    )
    assert guard.index(show) < guard.rindex("endif")
    for before in (read, write, rebound.split(show)[0], guard.split(show)[0]):
        assert "resident%publish()" in before
    assert "resident%end_epoch" not in run


@pytest.mark.parametrize("target", ["h(2)%p", "one%p"])
def test_uncertain_pointer_target_is_published(tmp_path, target):
    source = SOURCE
    if target == "one%p":
        source = source.read_text().replace("p(:,:) => null()", "p(:,:)")
    run = prepare_run(tmp_path, source=source).split(f"{target} =>")[1]
    read, write, _ = run.split(f"print *, int({target}(1,1))")
    assert "resident%publish" in read.split("call fill_s(d,64)")[1]
    assert "resident%publish" in write.split(f"{target}(1,1) = 7")[0]


@pytest.mark.parametrize("outside", [("ext",), ()], ids=["outside", "unknown"])
def test_handed_object_reaches_arrays_behind_pointer(tmp_path, outside):
    run = prepare_run(tmp_path, outside)
    before = run.rsplit("call fill_s(d,64)", 1)[1].split("call ext(link)")[0]
    assert "resident%publish" in before or "resident%end_epoch" in before


@pytest.mark.parametrize(
    ("declarations", "actual"),
    [
        (
            dedent("""\
                use iso_c_binding, only: device_ptr => c_ptr
                type(device_ptr) :: stream"""),
            "stream",
        ),
        (
            dedent("""\
                use fort_scoped_memory, only: request => fort_scope_access
                type(request) :: access"""),
            "access",
        ),
        (
            "use fort_resident_application, only: state => resident",
            "state%context",
        ),
    ],
)
def test_runtime_arguments_keep_device_handles_live(
    tmp_path, declarations, actual
):
    action = f"call ext({actual})"
    block = dedent("""\
        block
        {declarations}
          {action}
        end block""").format(
        declarations=indent(declarations, "  "), action=action
    )
    source = SOURCE.read_text().replace(
        "    call ext(link)", indent(block, "    ")
    )
    run = prepare_run(tmp_path, source=source)
    before = run.rsplit("call fill_s(d,64)", 1)[1].split(action)[0]
    assert "resident%publish" not in before
    assert "resident%end_epoch" not in before


def test_values_come_back_before_pointer_component_is_handed(tmp_path):
    run = prepare_run(
        tmp_path,
        source=SOURCE.read_text().replace("call ext(link)", "call ext(one)"),
    )
    before = run.rsplit("call fill_s(d,64)", 1)[1].split("call ext(one)")[0]
    assert "resident%publish()" in before


def test_table_pointer_keeps_precise_list_access(tmp_path):
    source = (RESIDENT / "application/walls.f90").read_text()
    source = (
        source.replace("faces(2)", "faces(2,2)")
        .replace("faces(i)", "faces(i,j)")
        .replace("integer :: i, k, n", "integer :: i, k, n, j")
        .replace("res = 0", "j = 1\nres = 0")
    )
    _, text = prepare_sources(
        tmp_path, {"walls.f90": source}, ("walls::fluxes", "walls::mean")
    ).select_source("walls.f90")
    mean = text.split("function mean")[1]
    assert "resident%publish" not in mean
    assert "resident%observe_field(c_loc(faces(fort_t1, fort_t2)%points" in mean


@pytest.mark.cuda
def test_pointer_components_and_outside_writes(tmp_path, resident_builder):
    project, _ = prepare_sources(
        tmp_path,
        {"frames.f90": SOURCE, "main.f90": MAIN},
        ROUTINES,
        outside_code=("ext",),
        fortran=resident_builder.get_fortran(),
    )
    # Outside code is available only when linking.
    library = OUTSIDE
    project["sources"].append(
        {"original": str(library), "resident": str(library), "changed": False}
    )
    binaries = resident_builder(
        project,
        tmp_path / "built",
        programs={"links": MAIN},
        name="links",
    )
    output = check_queue_modes(binaries, "links", tmp_path, launches=7)
    assert output.split() == ["2", "8", "-5", "2", "2", "8", "21"]


def test_associate_captures_pointer_component_target(tmp_path):
    body = dedent("""\
        associate (a => one%p)
          one%p => other%s
          call fill_s(d,64)
          print *, int(a(1,1))
        end associate""")
    source = SOURCE.read_text().replace(
        "    call fill_s(d,64)", indent(body, "    "), 1
    )
    run = prepare_run(tmp_path, source=source)
    before = run.split("call fill_s(d,64)")[1].split("print")[0]
    assert "resident%publish()" in before
    assert "resident%held(one%p)" not in before
