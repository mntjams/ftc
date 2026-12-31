"""
Whole-source preparation for a resident build: anchors, preprocessing and entry
guards.
"""

import shutil
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.resident.anchors import (
    AmbiguousAnchor,
    find_all_calls,
    find_routine_span,
    find_unique_span,
    parse_fortran,
)
from compiler.resident.configure import configure_sources
from compiler.scopes.resident_entries import (
    compile_resident_entry,
    export_resident_entries,
)
from compiler.source_analysis.routines import Selected
from compiler.source_analysis.syntax_queries import (
    DO_STATEMENT,
    collect_assigned_names,
    collect_assigned_scalars,
    find_target_base,
)
from compiler.tests.resident_application_support import (
    prepare_sources,
)

STEP = dedent("""\
    module stepping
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
    """)


def test_anchor_survives_reformatting_and_comments_but_must_be_unique():
    exact = "    if (a > 0) then\n"
    assert STEP[slice(*find_unique_span(STEP, exact))] == exact

    # Different spacing, case and a trailing comment still name the same
    # statement.
    start, end = find_unique_span(STEP, "IF ( a>0 ) THEN   ! positive only\n")
    assert STEP[start:end].strip() == "if (a > 0) then"
    with pytest.raises(ValueError, match="exactly one occurrence"):
        find_unique_span(STEP, "integer :: a")
    with pytest.raises(ValueError, match="exactly one occurrence"):
        find_unique_span(STEP, "call missing()")
    with pytest.raises(ValueError, match="no flux call"):
        find_unique_span(STEP, "call missing()", message="no flux call")

    # The anchor's own text counts as code only: not inside a longer name, and
    # not in a comment.
    assert find_unique_span(
        """\
  max = 10
  x = 1
""",
        "x = 1",
    ) == (13, 18)
    assert find_unique_span(
        """\
  ! x = 1 was here
  x = 1
""",
        "x = 1",
    ) == (21, 26)
    assert find_unique_span(
        """\
  ! halo
  x = 1
""",
        "! halo",
    ) == (2, 8)


def test_only_exact_anchor_distinguishes_statements_by_comment():
    text = dedent("""\
        x = 1 ! first
        x = 1 ! second
        """)
    assert find_unique_span(text, "x = 1 ! second") == (14, 28)
    with pytest.raises(AmbiguousAnchor, match="which assignment"):
        find_unique_span(text, "X=1 ! second\n", message="which assignment")


def test_layout_changes_keep_directive_continuation_and_unnamed_end():
    source = dedent("""\
        !$OMP parallel do
        do i = 1, n
          call log(0., & ! first
            & 'can''t!')
        end do
        end subroutine
        """)
    anchor = dedent("""\
        !$omp parallel   do
        DO i=1,n
        CALL log(0.,'can''t!')
        ENDDO
        """)
    start, end = find_unique_span(source, anchor)
    assert source[start:end] == source.removesuffix("end subroutine\n")
    start, end = find_unique_span(source, "ENDSUBROUTINE run\n")
    assert source[start:end] == "end subroutine\n"


def test_overlapping_anchors_are_ambiguous_even_after_reformatting():
    with pytest.raises(AmbiguousAnchor):
        find_unique_span("a + a + a", "A+A")


def test_parse_locates_routines_and_calls():
    start, end = find_routine_span(STEP, "run_step")
    assert STEP[start:end].lstrip().startswith("subroutine run_step(a, b, c)")
    assert STEP[start:end].endswith("end subroutine run_step")
    (call,) = find_all_calls(STEP, "compute_flux")
    assert STEP[call.start : call.end] == call.text
    assert len(find_all_calls(STEP, "finish")) == 1

    # A call without arguments ends with its name, whatever follows on the line;
    # a call of a routine bound to an object of the name is none of the
    # routine.
    text = """\
  call start ! now
  call start%run(1)
  call stop; n = 1
"""
    assert [call.text for call in find_all_calls(text, "start")] == [
        "  call start"
    ]

    # A routine that an element of an array binds is no call of the array.
    bound = dedent("""\
        call cells(i)%update(x)
        call cells(n)
        """)
    assert [call.text for call in find_all_calls(bound, "cells")] == [
        "call cells(n)"
    ]

    (stop,) = find_all_calls(text, "stop")
    assert stop.text == "  call stop"
    with pytest.raises(ValueError, match="one complete original"):
        find_routine_span(STEP, "absent")


def test_calls_skip_comments_and_quoted_text_and_keep_continued_literals():
    text = dedent("""\
        ! call log(0)
        print *, ') call log(1)'
        call log('a&
        &)!b', n)
        if (ok) call log & ! )
          & ("x""!)", & ! )
             f(g(i), 'a'')!')) ! end
        """)
    continued, nested = find_all_calls(text, "log")
    assert text[continued.start : continued.end] == "call log('a&\n&)!b', n)"
    assert (
        text[nested.start : nested.end]
        == text[text.index(" call log &") : text.index(" ! end")]
    )


def test_routine_is_found_among_preprocessor_lines():
    source = dedent("""\
        module exchange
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
        """)

    # The preprocessor's lines are blanked, and the statements of every branch
    # stay.
    tree = parse_fortran(source)
    assert "a(1) = a(SIZE(a))" in str(tree)
    assert "exchange_with_neighbours" in str(tree)
    start, end = find_routine_span(source, "halo")
    assert source[start:end].lstrip().startswith("subroutine halo(a)")

    # Where the branches do not parse together, the routine is found by its
    # first and last lines.
    unbalanced = source.replace(
        "exchange_with_neighbours(a)", "exchange_with_neighbours(a"
    )
    start, end = find_routine_span(unbalanced, "halo")
    assert unbalanced[start:end].lstrip().startswith("subroutine halo(a)")
    assert unbalanced[start:end].endswith("end subroutine halo")


def test_source_must_declare_selected_routine_by_name():
    text = """module walls
contains
subroutine stress(a)
end subroutine
end module
program driver
end program
"""
    assert Selected.make(["walls::stress"]).may_hold(text)
    assert Selected.make(["walls::*"]).may_hold(text)
    assert Selected.make(["*::stress"]).may_hold(text)
    assert Selected.make(["$program::driver"]).may_hold(text)

    # A pattern for whichever module does not hold in a text without the
    # routine, nor one for another module.
    assert not Selected.make(["*::viscosity"]).may_hold(text)
    assert not Selected.make(["flow::stress", "walls::viscosity"]).may_hold(
        text
    )

    # The routines themselves, by their qualified names in whatever case the
    # patterns were written.
    selected = Selected.make(["Walls::*", "$program::driver"])
    assert "walls::stress" in selected
    assert "flow::stress" not in selected
    assert [
        scope.qualified for scope in selected.select_from(parse_fortran(text))
    ] == ["walls::stress", "$program::driver"]
    assert "flow::stress" in selected.extend_with(["flow::*"])


CONFIGURED = dedent("""\
    module numerics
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
    """)


def test_only_selected_routines_lose_directives_after_preprocessing(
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

    # Each statement stands on a line of its own, so that what a pass writes in
    # place of one loses no other.
    assert (
        """\
    a(1) = 0
    a(2) = 0   ! ends
"""
        in text
    )

    # Line numbers of the selected routine are kept: its directives become
    # empty lines.
    selected, other = text.split("subroutine other", 1)
    assert "!$omp" not in selected
    assert other.count("!$omp") == 2
    assert [row["routine"] for row in item["serialized_directives"]] == [
        "numerics::selected"
    ] * 2
    assert record["routines"] == ["numerics::selected"]

    with pytest.raises(FileExistsError):
        configure_sources(
            [source], [], tmp_path / "configured", fortran=fortran
        )


def test_removed_directive_is_that_of_innermost_routine(tmp_path):
    fortran = shutil.which("gfortran")
    if fortran is None:
        pytest.skip("GNU Fortran is required for preprocessing")

    source = tmp_path / "nested.f90"
    source.write_text(
        dedent("""\
            subroutine outer
            !$omp barrier
            contains
            subroutine inner
            !$omp taskwait
            end subroutine
            end subroutine
            """)
    )
    record = configure_sources(
        [source], ["$external::outer"], tmp_path / "configured", fortran=fortran
    )
    assert [
        (row["directive"], row["routine"])
        for row in record["sources"][0]["serialized_directives"]
    ] == [
        ("!$omp barrier", "$external::outer"),
        ("!$omp taskwait", "$external::outer::inner"),
    ]


HALO = dedent("""\
    module halo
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
    """)


def test_entry_checks_what_loop_bounds_do_not_show(tmp_path):
    source = tmp_path / "halo.f90"
    source.write_text(HALO)
    exported = export_resident_entries(
        [source], ["halo::wrap"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]

    # Whether the copied cells meet depends on nx, which the bounds do not
    # constrain.
    # The entry is compiled for the values of nx for which they do not, and
    # declines the others.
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


GUARDED_SECTION = dedent("""\
    module columns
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
    """)


def test_whole_section_that_if_statement_assigns_becomes_loop_inside_if_construct(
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


@pytest.mark.parametrize(
    ("operand", "whole"),
    [("a", True), ("a(:)", True), ("a(1:)", False), ("a(::1)", False)],
)
def test_whole_section_matches_omitted_subscripts(tmp_path, operand, whole):
    source = tmp_path / "columns.f90"
    source.write_text(
        GUARDED_SECTION.replace("a(:, :)", "a(:)").replace(
            "a(:, j) = 0", f"a(:) = {operand} + 1"
        )
    )
    exported = export_resident_entries(
        [source], ["columns::clear"], tmp_path / "exported"
    )
    if whole:
        (entry,) = exported["entries"]
        assert (
            "DO fort_section_index_1 =" in Path(entry["input_path"]).read_text()
        )
    else:
        (kept,) = exported["rejected"]
        assert (
            kept["reason"]
            == "nested array operation requires full section axes"
        )


@pytest.mark.parametrize(
    ("statement", "kept"),
    [
        ("k(:, k(1, 1)) = 2", True),
        ("k(:, j) = list(:, k(1, 1))", True),
        ("k(:, j) = list(k(1, 1), 1)", True),
        ("k(:, read_first(k)) = 2", True),
        ("own(:, read_own()) = 2", True),
        ("k(:, list(1, 1)) = 2", False),
        ("k(:, size(k, 2)) = 2", False),
        ("k(:, read_first(list)) = 2", False),
        ("own(:, count_columns()) = 2", False),
    ],
)
def test_whole_section_stays_where_subscript_reads_assigned_array(
    tmp_path, statement, kept
):
    source = tmp_path / "columns.f90"
    source.write_text(
        dedent("""\
            module columns
            implicit none
            integer, allocatable :: own(:, :)
            contains
            subroutine mark(k, list)
            integer, intent(inout) :: k(:, :)
            integer, intent(in) :: list(:, :)
            integer :: j
            do j = 1, 1
              {statement}
            end do
            end subroutine
            pure integer function read_first(k)
            integer, intent(in) :: k(:, :)
            read_first = k(1, 1)
            end function
            pure integer function read_own()
            read_own = own(1, 1)
            end function
            pure integer function count_columns()
            count_columns = size(own, 2)
            end function
            end module
            """).format(statement=statement)
    )
    exported = export_resident_entries(
        [source], ["columns::mark"], tmp_path / "exported"
    )
    name = statement.partition("(")[0]
    assert [refused["reason"] for refused in exported["rejected"]] == (
        [
            f"nested array operation reads {name} in a subscript while assigning to it"
        ]
        if kept
        else []
    )
    assert len(exported["entries"]) == (not kept)


RENAMED = dedent("""\
    module fields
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
    """)


def test_two_arrays_that_their_modules_name_alike_are_given_to_entry_under_names_of_their_own(
    tmp_path,
):
    source = tmp_path / "step.f90"
    source.write_text(RENAMED)
    exported = export_resident_entries(
        [source], ["step::copy"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()

    # The array that the routine calls v is other's u: it gets a name of its
    # own, and the nest reads it.
    assert "real(8), intent(in) :: fort_region_capture_2(:)\n" in text
    assert "u((i) - fort_region_lb_u_1 + 1) = fort_region_capture_2(" in text
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert all(
        region["gpu_available"]
        for region in report["scoped"]["region_execution"]
    )


TIME_LOOP = dedent("""\
    module march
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
    """)


def test_nests_that_share_entry_inside_loop_host_runs_are_exported_one_by_one_again(
    tmp_path,
):
    # Where the shared entry does not compile, each nest is tried on its own,
    # wherever the nests stand.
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


def test_form_feed_ends_no_line_of_prepared_source(tmp_path):

    # Python takes a form feed for the end of a line and the parser does not:
    # the lines a pass edits must be the lines of the tree's statements.
    text = dedent("""\
            module paged
            {page_break}
            contains
            subroutine s(a, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(:)
            integer :: i
            {page_break}
            do i = 1, n
              a(i) = 2 * a(i)
            end do
            end subroutine
            end module
            """).format(page_break="\f")
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"paged.f90": text}, ("paged::s",)
    )
    assert prepared["selection"]["entries"] == 1
    text = prepared_texts["paged.f90"]
    assert "\x0c" not in text
    assert text.index("call resident_require(fort_device_run(") < text.index(
        dedent("""\
            do i = 1, n
              a(i) = 2 * a(i)
            end do""")
    )


def test_assignments_count_loop_variables_and_optionally_call_arguments():
    tree = parse_fortran(
        dedent("""\
        subroutine step(y)
          integer :: i, x, y
          do i = 1, 4
            x = i
            call visit(y)
          end do
        end subroutine
        """)
    )
    assert collect_assigned_scalars([tree]) == {"x", "i"}
    assert collect_assigned_scalars([tree], passed=True) == {"x", "i", "y"}


def test_uncounted_loop_has_no_variable_and_component_write_names_base():
    tree = parse_fortran(
        dedent("""\
        subroutine step
          do while (ready)
            points(i)%x = 0
          end do
        end subroutine
        """)
    )
    assert collect_assigned_scalars([tree]) == {None}
    assert collect_assigned_names(
        [tree], target=find_target_base, loops=DO_STATEMENT
    ) == {"points"}


def test_named_end_across_continuation_precedes_unnamed_end():
    source = dedent("""\
        subroutine task()
        end subroutine &
          & task
        subroutine other()
        end subroutine
        """)
    start, end = find_unique_span(source, "END SUBROUTINE task\n")
    assert source[start:end] == "end subroutine &\n  & task\n"


def test_named_end_skips_blank_and_comment_lines_before_continuation():
    source = dedent("""\
        subroutine task()
        end subroutine & ! note

          ! continued name
          & task
        subroutine other()
        end subroutine
        """)
    start, end = find_unique_span(source, "END SUBROUTINE task\n")
    assert start == source.index("end subroutine")
    assert end == source.index("subroutine other")


def test_reformatted_anchor_keeps_continued_literal():
    source = dedent("""\
        call log('a&
        &)!b', n)
        """)
    assert find_unique_span(source, source.replace("call", "CALL")) == (
        0,
        len(source),
    )


@pytest.mark.parametrize("quote", ["'", '"'])
def test_comment_between_literal_lines_keeps_both_calls_visible(quote):
    source = dedent(f"""\
        call update()
        call log({quote}a&
          ! don't edit "this
        &b{quote})
        call update()
        """)
    assert [call.text for call in find_all_calls(source, "update")] == [
        "call update()",
        "call update()",
    ]
    with pytest.raises(AmbiguousAnchor):
        find_unique_span(source, "call update()\n")


def test_apostrophe_in_preprocessor_message_keeps_both_calls_visible():
    source = dedent("""\
        call update()
        #ifdef INVALID
        #error don't compile
        #endif
        call update()
        """)
    with pytest.raises(AmbiguousAnchor):
        find_unique_span(source, "call update()\n")
    assert len(find_all_calls(source, "update")) == 2


@pytest.mark.parametrize("remark", [")", "isn't a directive"])
def test_inline_omp_comment_does_not_change_call_span(remark):
    source = dedent(f"""\
        call log(1,& !$omp {remark}
         & 2)""")
    (call,) = find_all_calls(source, "log")
    assert call.text == source


@pytest.mark.parametrize(
    "source",
    [
        dedent("""\
            call log('a&
            #define MSG 3
            &)!b', 1)"""),
        dedent("""\
            call log('a&
            #define MSG \\
              42
            &)b', 1)"""),
        dedent("""\
            call log('a&
            #ifdef DEBUG
            &debug&
            #endif
            &)!b', 1)"""),
    ],
)
def test_preprocessor_lines_inside_continued_literal_keep_full_call(source):
    (call,) = find_all_calls(source, "log")
    assert call.text == source
