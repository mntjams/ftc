"""
Resident extraction shares interfaces without crossing source control/effects.
"""

from pathlib import Path
from textwrap import dedent

import pytest
from fparser.two.utils import walk

from compiler.frontend.lowering import lower_file
from compiler.frontend.syntax import kind_of
from compiler.ir import CompilationError
from compiler.scopes.regions import extract_entry_nests
from compiler.scopes.resident_entries import export_resident_entries
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.source_effects import SourceEffects
from compiler.transforms.fusion import optimize_function


def export(tmp_path, body):
    """
    Export the entries of `grouped::step`, whose statements are `body`.

    Nothing of it may be rejected.
    """
    source = tmp_path / "input.f90"
    source.write_text(
        """module grouped
contains
subroutine step(a,b,n,flag)
real(8),intent(inout)::a(:),b(:)
integer,intent(in)::n
logical,intent(in)::flag
integer::i
"""
        + body
        + dedent("""
            end subroutine
            subroutine observe(n)
            integer,intent(in)::n
            if(n<0) print *,n
            end subroutine
            end module
            """)
    )
    result = export_resident_entries(
        [source], ["grouped::step"], tmp_path / "entries"
    )
    assert not result["rejected"]
    return result


FIRST = """\
do i=1,n
a(i)=a(i)+1
enddo
"""
SECOND = """\
do i=2,n
b(i)=a(i-1)
enddo
"""


def test_adjacent_nests_share_entry_but_keep_cross_point_dependency(tmp_path):
    result = export(tmp_path, FIRST + "! ordinary source comment\n" + SECOND)
    (entry,) = result["entries"]
    assert len(entry["source_loop_spans"]) == 2
    function = lower_file(Path(entry["input_path"]), entry["entry"])
    _, plan = optimize_function(function)
    assert len(plan.regions) == 2


def test_grouping_exposes_legal_same_coordinate_fusion(tmp_path):
    result = export(
        tmp_path,
        FIRST
        + dedent("""\
            do i=1,n
            b(i)=a(i)
            enddo
            """),
    )
    (entry,) = result["entries"]
    function = lower_file(Path(entry["input_path"]), entry["entry"])
    _, plan = optimize_function(function)
    assert len(plan.regions) == 1
    assert any("fusion" in text and "applied" in text for text in plan.reports)


def test_branch_alternatives_and_native_calls_separate_groups(tmp_path):
    result = export(
        tmp_path,
        "if(flag) then\n"
        + FIRST
        + SECOND
        + "else\n"
        + FIRST
        + "endif\ncall observe(n)\n"
        + FIRST
        + SECOND,
    )
    assert [len(entry["source_loop_spans"]) for entry in result["entries"]] == [
        2,
        1,
        2,
    ]
    for entry in result["entries"]:
        assert (
            "call observe" not in Path(entry["input_path"]).read_text().lower()
        )


def test_scalar_definition_ends_group(tmp_path):
    result = export(tmp_path, FIRST + "i=n\n" + SECOND)
    assert [len(entry["source_loop_spans"]) for entry in result["entries"]] == [
        1,
        1,
    ]


def test_many_nests_have_no_work_unit_count_cutoff(tmp_path):
    result = export(tmp_path, FIRST * 40)
    (entry,) = result["entries"]
    assert len(entry["source_loop_spans"]) == 40


@pytest.mark.parametrize(
    "body",
    [
        FIRST + "call observe(n)\n" + SECOND,
        FIRST + "i=n\n" + SECOND,
        "if(flag) then\n" + FIRST + "else\n" + SECOND + "endif\n",
    ],
)
def test_direct_extraction_cannot_skip_effect_or_branch_boundaries(
    tmp_path, body
):
    export(tmp_path, body)
    analysis = SourceEffects([tmp_path / "input.f90"])
    routine = analysis.routines["grouped::step"]
    assert routine.execution is not None
    loops = tuple(
        item
        for item in walk(routine.execution)
        if kind_of(item) == "Block_Nonlabel_Do_Construct"
    )
    with pytest.raises(
        CompilationError, match="consecutive original sibling loops"
    ):
        extract_entry_nests(
            analysis,
            routine,
            loops,
            scopes=ExportFacts(analysis).get_routine_scopes(routine),
        )


def test_assumed_size_array_stays_on_host(tmp_path):
    # The device copy of an array is as large as the array; a(*) does not say
    # how large it is.
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module sized
            contains
            subroutine step(a, b, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: a(*)
            real(8), intent(in) :: b(n)
            integer :: i
            do i = 1, n
            a(i) = 2*b(i)
            enddo
            do i = 1, n
            if (b(i) > 0) print *, i
            enddo
            end subroutine
            end module
            """)
    )
    result = export_resident_entries(
        [source], ["sized::step"], tmp_path / "entries"
    )
    assert not result["entries"]
    assert (
        result["rejected"][0]["reason"]
        == "an assumed-size array has no extent to keep on the device: a"
    )


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("!$omp parallel do", "!$omp end parallel do"),
        (
            dedent("""\
                !$omp parallel do &
                ! note
                !$omp& private(i)"""),
            dedent("""\
                !$omp end parallel &
                !$omp& do"""),
        ),
        (
            dedent("""\
                !$omp par&
                !$omp&allel do"""),
            "!$omp endparallel do",
        ),
    ],
)
def test_parallel_group_includes_complete_directives_and_associated_loop(
    tmp_path, opening, closing
):
    # fparser puts what stands ahead of a construct into it; the entry of the
    # loop starts at its DO statement, and an OpenMP group, with its directives,
    # is the work of a team.
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module grouped
            contains
            subroutine step(a,b,n,flag)
            real(8),intent(inout)::a(:),b(:)
            integer,intent(in)::n
            logical,intent(in)::flag
            integer::i
            if(flag) then
            ! the first sweep
            OPENING
            do i=1,n
            a(i)=a(i)+1
            enddo
            CLOSING
            ! the second sweep
            do i=1,n
            b(i)=b(i)*2
            enddo
            endif
            end subroutine
            end module
            """)
        .replace("OPENING", opening)
        .replace("CLOSING", closing)
    )
    result = export_resident_entries(
        [source], ["grouped::step"], tmp_path / "entries"
    )
    (entry,) = result["entries"]
    extra = opening.count("\n") + closing.count("\n")
    assert entry["source_loop_spans"] == [[16 + extra, 18 + extra]]
    (rejected,) = result["rejected"]
    assert (rejected["first_line"], rejected["last_line"]) == (10, 14 + extra)
    assert (
        rejected["reason"]
        == "inline OpenMP association requires its complete original source region"
    )
