"""
A host statement whose calls come to entries keeps the values on the device
where all it does with the arrays entries keep is read them, or hand them whole
to routines that see to their own.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

FLOW = RESIDENT / "reaching_calls/flow/flow.f90"

MAIN = RESIDENT / "reaching_calls/flow/main.f90"

SELECTED = ("flow::axpy", "flow::grow", "flow::total", "flow::stage")


def _read_audit(tmp_path, source: Path | str = FLOW):
    prepared, _ = prepare_sources(tmp_path, {"flow.f90": source}, SELECTED)
    return {
        (item["routine"], item["text"]): (item["access"], item["arrays"])
        for item in prepared["audit"]
    }


@pytest.fixture(scope="module")
def read_flow_audit(tmp_path_factory):
    return _read_audit(tmp_path_factory.mktemp("flow"))


def test_function_referenced_without_arguments_is_call(read_flow_audit):
    # total's entry needs w on the device, and the statement writes w once it
    # returns: no hand-over of w to the host covers that.
    assert read_flow_audit["flow::stage", "w(2) = total()"] == ("leave", ["w"])


def test_array_statement_only_reads_comes_back_before_its_calls_and_stay_goes_on(
    read_flow_audit,
):
    # beta(k) is read for the argument before axpy runs; u and w are axpy's.
    assert read_flow_audit["flow::stage", "CALL axpy(u, w, beta(k))"] == (
        "arrays",
        ["beta"],
    )


def test_array_that_host_code_behind_call_reads_ends_stay(tmp_path):
    # OpenMP SINGLE keeps peek on the host without following its calls.
    source = FLOW.read_text().replace(
        "w(1) = beta(k)",
        dedent("""\
            !$omp single
            w(1) = beta(k)
            !$omp end single"""),
    )
    audit = _read_audit(tmp_path, source)

    # peek reads beta after its entry ran, where the call cannot see when.
    assert audit["flow::stage", "CALL peek(k)"][0] == "leave"


@pytest.mark.cuda
def test_values_statement_reads_before_its_calls_are_newest(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FLOW,),
        {"main": MAIN},
        SELECTED,
        minimum_nests=3,
    )

    # grow changes beta on the device in every stage; the argument of the next
    # call reads it on the host.
    assert (
        run_program(binaries["main"], cwd=tmp_path).output
        == run_program(binaries["main-native"], cwd=tmp_path).output
    )


PARTS = dedent("""\
    module parts
    implicit none
    contains
    subroutine double(v)
    real(8), intent(inout) :: v(:)
    integer :: i
    do i = 1, size(v)
      v(i) = 2 * v(i)
    end do
    end subroutine
    subroutine triple(v, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: v(n)
    integer :: i
    do i = 1, n
      v(i) = 3 * v(i)
    end do
    end subroutine
    subroutine run(line, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: line(:)
    call double(line)
    call double(line(2:n-1))
    call double(line(1:n:2))
    call triple(line(2:n-1), n-2)
    end subroutine
    end module
    """)


def test_assumed_shape_dummy_keeps_section_on_device(
    tmp_path,
):
    prepared, _ = prepare_sources(tmp_path, {"parts.f90": PARTS}, ("parts::*",))
    audit = {item["text"]: item["access"] for item in prepared["audit"]}

    # double's entry binds the part, or gives the values back first and runs its
    # loop where it cannot: the stay goes on.
    # triple's dummy of explicit shape may get a copy of the section, made from
    # host memory.
    assert audit == {"CALL triple(line(2 : n - 1), n - 2)": "leave"}


HELD = RESIDENT / "reaching_calls/held/held.f90"

HELD_MAIN = RESIDENT / "reaching_calls/held/main.f90"


def test_array_component_passed_whole_belongs_to_routine(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (HELD,), ("held::*",))
    audit = {item["text"]: item["access"] for item in prepared["audit"]}

    # A component of an object stands in memory as an array does: handed whole,
    # or as a section that stands there in one piece, it is the routine's, as a
    # whole array would be.
    assert audit == {}


@pytest.mark.cuda
def test_array_component_handed_whole_keeps_its_newest_values(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (HELD,),
        {"main": HELD_MAIN},
        ("held::*",),
        minimum_nests=1,
    )

    assert (
        run_program(binaries["main"], cwd=tmp_path).output
        == run_program(binaries["main-native"], cwd=tmp_path).output
    )
