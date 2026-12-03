"""Whole-source preparation for a resident build: anchors, preprocessing and entry guards."""

import shutil
from pathlib import Path

import pytest

from compiler.resident.anchors import (
    find_all_calls,
    find_call_span,
    find_routine_span,
    find_unique_span,
    parse_fortran,
)
from compiler.resident.configure import configure_sources
from compiler.resident.procedures import Selected
from compiler.scopes.resident_entries import (
    compile_resident_entry,
    export_resident_entries,
)

STEP = """module stepping
  implicit none
contains
  subroutine run_step(a, b, c)
    integer :: a, b, c
    call compute_flux( &
      a, &
      b, c)   ! fluxes first
    if (a > 0) then
      call finish(a)
    end if
  end subroutine run_step
  subroutine finish(a)
    integer :: a
    a = 0
  end subroutine finish
end module stepping
"""


def test_an_anchor_survives_reformatting_and_comments_but_must_be_unique():
    exact = "    if (a > 0) then\n"
    assert STEP[slice(*find_unique_span(STEP, exact))] == exact
    # Different spacing, case and a trailing comment still name the same statement.
    start, end = find_unique_span(STEP, "IF ( a>0 ) THEN   ! positive only\n")
    assert STEP[start:end].strip() == "if (a > 0) then"
    with pytest.raises(ValueError, match="exactly one occurrence"):
        find_unique_span(STEP, "integer :: a")
    with pytest.raises(ValueError, match="exactly one occurrence"):
        find_unique_span(STEP, "call missing()")
    with pytest.raises(ValueError, match="no flux call"):
        find_unique_span(STEP, "call missing()", message="no flux call")
    # The anchor's own text counts as code only: not inside a longer name, and not in a comment.
    assert find_unique_span("  max = 10\n  x = 1\n", "x = 1") == (13, 18)
    assert find_unique_span("  ! x = 1 was here\n  x = 1\n", "x = 1") == (
        21,
        26,
    )
    assert find_unique_span("  ! halo\n  x = 1\n", "! halo") == (2, 8)


def test_procedures_and_calls_are_located_through_the_parse():
    start, end = find_routine_span(STEP, "run_step")
    assert STEP[start:end].lstrip().startswith("subroutine run_step(a, b, c)")
    assert STEP[start:end].endswith("end subroutine run_step")
    call = find_call_span(STEP, "compute_flux")
    assert STEP[call.start : call.end] == call.text
    assert call.arguments == ["a", "b", "c"]
    assert len(find_all_calls(STEP, "finish")) == 1
    # A call without arguments ends with its name, whatever follows on the line; a call of a procedure bound
    # to an object of the name is none of the procedure.
    text = "  call start ! now\n  call start%run(1)\n  call stop; n = 1\n"
    assert [call.text for call in find_all_calls(text, "start")] == [
        "  call start"
    ]
    # A procedure that an element of an array binds is no call of the array.
    bound = "call cells(i)%update(x)\ncall cells(n)\n"
    assert [call.text for call in find_all_calls(bound, "cells")] == [
        "call cells(n)"
    ]
    assert find_call_span(text, "stop").text == "  call stop"
    with pytest.raises(ValueError, match="one complete original"):
        find_routine_span(STEP, "absent")


def test_a_procedure_is_found_in_text_that_still_has_preprocessor_lines():
    source = """module exchange
contains
  subroutine halo(a)
    real :: a(:)
#ifdef DISTRIBUTED
    call exchange_with_neighbours(a)
#else
    a(1) = a(size(a))
#endif
  end subroutine halo
end module exchange
"""
    # The preprocessor's lines are blanked, and the statements of every branch stay.
    tree = parse_fortran(source)
    assert "a(1) = a(SIZE(a))" in str(tree)
    assert "exchange_with_neighbours" in str(tree)
    start, end = find_routine_span(source, "halo")
    assert source[start:end].lstrip().startswith("subroutine halo(a)")
    # Where the branches do not parse together, the procedure is found by its first and last lines.
    unbalanced = source.replace(
        "exchange_with_neighbours(a)", "exchange_with_neighbours(a"
    )
    start, end = find_routine_span(unbalanced, "halo")
    assert unbalanced[start:end].lstrip().startswith("subroutine halo(a)")
    assert unbalanced[start:end].endswith("end subroutine halo")


def test_a_text_holds_a_selected_procedure_only_where_it_declares_one_of_its_name():
    text = "module walls\ncontains\nsubroutine stress(a)\nend subroutine\nend module\nprogram driver\nend program\n"
    assert Selected.of(["walls::stress"]).may_hold(text)
    assert Selected.of(["walls::*"]).may_hold(text)
    assert Selected.of(["*::stress"]).may_hold(text)
    assert Selected.of(["$program::driver"]).may_hold(text)
    # A pattern for whichever module does not hold in a text without the procedure, nor one for another module.
    assert not Selected.of(["*::viscosity"]).may_hold(text)
    assert not Selected.of(["flow::stress", "walls::viscosity"]).may_hold(text)
    # The procedures themselves, by their qualified names in whatever case the patterns were written.
    selected = Selected.of(["Walls::*", "$program::driver"])
    assert "walls::stress" in selected
    assert "flow::stress" not in selected
    assert [
        scope.qualified for scope in selected.within(parse_fortran(text))
    ] == ["walls::stress", "$program::driver"]
    assert "flow::stress" in selected.with_(["flow::*"])


CONFIGURED = """module numerics
contains
  subroutine selected(a)
    real(KIND_OF_REAL) :: a(:)
    integer :: i
    !$omp parallel do
    do i = 1, size(a)
      a(i) = a(i) + SHIFT
    end do
    !$omp end parallel do
  end subroutine selected
  subroutine other(a)
    real(KIND_OF_REAL) :: a(:)
    integer :: i
    !$omp parallel do
    do i = 1, size(a)
#include "body.inc"
    end do
    !$omp end parallel do
    a(1) = 0; a(2) = 0   ! ends
  end subroutine other
end module numerics
"""


def test_sources_are_preprocessed_and_only_selected_procedures_lose_their_directives(
    tmp_path,
):
    fortran = shutil.which("gfortran")
    if fortran is None:
        pytest.skip("GNU Fortran is required for preprocessing")
    source = tmp_path / "numerics.F90"
    source.write_text(CONFIGURED)
    (tmp_path / "body.inc").write_text("      a(i) = 2 * a(i)\n")
    record = configure_sources(
        [source],
        ["numerics::selected"],
        tmp_path / "configured",
        fortran=fortran,
        defines=["KIND_OF_REAL=8", "SHIFT=1.5d0"],
    )
    (item,) = record["sources"]
    assert item["original"]["path"] == str(source)
    prepared = Path(item["prepared"]["path"])
    assert prepared.parent == tmp_path / "configured"
    text = prepared.read_text()
    # Macros and includes are expanded; the original is untouched.
    assert "real(8) :: a(:)" in text
    assert "a(i) = a(i) + 1.5d0" in text
    assert "a(i) = 2 * a(i)" in text
    assert source.read_text() == CONFIGURED
    # Each statement stands on a line of its own, so that what a pass writes in place of one loses no other.
    assert "    a(1) = 0\n    a(2) = 0   ! ends\n" in text
    # Line numbers of the selected procedure are kept: its directives become empty lines.
    selected, other = text.split("subroutine other", 1)
    assert "!$omp" not in selected
    assert other.count("!$omp") == 2
    assert [row["procedure"] for row in item["serialized_directives"]] == [
        "numerics::selected"
    ] * 2
    assert record["procedures"] == ["numerics::selected"]
    with pytest.raises(FileExistsError):
        configure_sources(
            [source], [], tmp_path / "configured", fortran=fortran
        )


HALO = """module halo
integer :: nx
contains
subroutine wrap(a)
real(8),intent(inout)::a(-1:)
integer::i
do i=1,2
a(nx+i)=a(i)
enddo
end subroutine
end module
"""


def test_an_entry_checks_what_the_loop_bounds_do_not_show(tmp_path):
    source = tmp_path / "halo.f90"
    source.write_text(HALO)
    exported = export_resident_entries(
        [source], ["halo::wrap"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    # Whether the copied cells meet depends on nx, which the bounds do not constrain. The entry is
    # compiled for the values of nx for which they do not, and declines the others.
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )
    (condition,) = report["scoped"]["conditions"]
    assert "nx" in condition
    text = (tmp_path / "entry/shared_entry.cu").read_text()
    assert f"if (!{condition}) return FORT_SCOPE_DECLINED;" in text


GUARDED_SECTION = """module columns
contains
subroutine clear(a, b, n)
integer, intent(in) :: n
real(8), intent(inout) :: a(:, :)
real(8), intent(in) :: b(:)
integer :: j
do j = 1, n
  if (b(j) > 0) a(:, j) = 0
end do
end subroutine
end module
"""


def test_a_whole_section_that_an_if_statement_assigns_becomes_a_loop_inside_an_if_construct(
    tmp_path,
):
    # An IF statement takes one action; the loop the section becomes is none.
    source = tmp_path / "columns.f90"
    source.write_text(GUARDED_SECTION)
    exported = export_resident_entries(
        [source], ["columns::clear"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()
    assert (
        "IF (b((j) - fort_region_lb_b_1 + 1) > 0) THEN\n    DO fort_section_index_1 = "
        in text
    )
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )


RENAMED = """module fields
real(8) :: u(10)
end module
module other
real(8) :: u(10)
end module
module step
contains
subroutine copy(n)
use fields, only: u
use other, only: v => u
integer, intent(in) :: n
integer :: i
do i = 1, n
  u(i) = v(i) + 1
end do
end subroutine
end module
"""


def test_two_arrays_that_their_modules_name_alike_are_given_to_an_entry_under_names_of_their_own(
    tmp_path,
):
    source = tmp_path / "step.f90"
    source.write_text(RENAMED)
    exported = export_resident_entries(
        [source], ["step::copy"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()
    # The array that the procedure calls v is other's u: it gets a name of its own, and the nest reads it.
    assert "real(8), intent(in) :: fort_region_capture_2(:)\n" in text
    assert "u((i) - fort_region_lb_u_1 + 1) = fort_region_capture_2(" in text
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )


TIME_LOOP = """module march
contains
subroutine run(a, b, n, steps)
integer, intent(in) :: n, steps
real(8), intent(inout) :: a(:), b(:)
integer :: i, step
do step = 1, steps
  print *, step
  do i = 1, n
    a(i) = a(i) + 1
  end do
  do i = 1, n
    b(i) = a(i) * 2
  end do
end do
end subroutine
end module
"""


def test_nests_that_share_an_entry_inside_a_loop_the_host_runs_are_exported_one_by_one_again(
    tmp_path,
):
    # Where the shared entry does not compile, each nest is tried on its own, wherever the nests stand.
    source = tmp_path / "march.f90"
    source.write_text(TIME_LOOP)
    exported = export_resident_entries(
        [source], ["march::run"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    assert (
        entry["first_line"],
        entry["last_line"],
        len(entry["source_loop_spans"]),
    ) == (9, 14, 2)
    retried = exported["retry"]("march::run", 9, 14)
    assert [
        (item["first_line"], item["last_line"]) for item in retried["entries"]
    ] == [(9, 11), (12, 14)]


def test_a_form_feed_ends_no_line_of_a_prepared_source(tmp_path):
    from compiler.resident.project import ResidentProject, Selection, prepare
    from compiler.tests.resident_application_support import required_fortran

    # Python takes a form feed for the end of a line and the parser does not: the lines a pass edits must be
    # the lines of the tree's statements.
    source = tmp_path / "paged.f90"
    source.write_text(
        "module paged\n\x0c\ncontains\nsubroutine s(a, n)\ninteger, intent(in) :: n\n"
        "real(8), intent(inout) :: a(:)\ninteger :: i\n\x0c\ndo i = 1, n\n  a(i) = 2 * a(i)\nend do\n"
        "end subroutine\nend module\n"
    )
    prepared = prepare(
        ResidentProject((source,), Selection(("paged::s",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert prepared["selection"]["entries"] == 1
    text = (tmp_path / "prepared/sources/paged.f90").read_text()
    assert "\x0c" not in text
    assert text.index("call resident_require(fort_device_run(") < text.index(
        "do i = 1, n\n  a(i) = 2 * a(i)\nend do"
    )
