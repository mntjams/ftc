"""
An entry binds the part of an array that the program hands on as an array of its
own.
"""

import re
from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
)
from compiler.tests.resident_parts_support import (
    ROUTINES,
    TRACERS,
    TRACERS_SOURCE,
)


def prepare_tracers(directory, text, routines=ROUTINES):
    """
    Prepare `text` as the module `tracers.f90` in `directory`.

    Check that no nest is rejected, and return the record of the preparation
    and the prepared source of the module.
    """
    sources = prepare_sources(directory, {"tracers.f90": text}, routines)
    assert sources.project["selection"]["rejected"] == []
    return sources.select_source("tracers.f90")


def test_nests_that_name_elements_of_part_handed_on_bind_that_part(tmp_path):
    prepared, text = prepare_tracers(tmp_path, TRACERS_SOURCE)
    assert prepared["selection"]["nests"] == 9
    sources = read_routine_text(text, "sources")
    assert sources.splitlines()[0].endswith("subroutine sources")

    # The part, with the lower bounds of the array, where the array is there and
    # has it.
    assert (
        dedent("""\
            fort_handle_fort_part_1=resident%bind_real64(change(:,:,s), &
                      [lbound(change,1), lbound(change,2)],.true., &
                      origin='tracers::advance::sources::change(:,:,s)',tolerant=.true.)
            """)
    ) in sources
    assert (
        """\
      if (fort_resident) fort_resident = allocated(tracer)
      if (fort_resident) fort_resident = (s) >= lbound(tracer,3) .and. (s) <= ubound(tracer,3)
      if (fort_resident) then
"""
    ) in sources
    assert not re.search(r"bind_real64\((change|tracer),", sources)

    # The entry is told where the part's elements begin as the array says it.
    assert (
        """\
          lbound(change,1), &
          lbound(change,2), &
          lbound(tracer,1), &
"""
        in sources
    )

    # Whether the points of the list are different elements is asked of the
    # array, with the part's subscript.
    assert (
        "if (any([wall_i(p), wall_j(p), s] < lbound(change)) .or. " in sources
    )

    # The routines that are handed the parts bind their dummies, and a nest
    # over all parts the array.
    tendency = read_routine_text(text, "tendency")
    assert tendency.splitlines()[0].endswith("subroutine tendency(c, t)")
    assert "resident%bind_real64(c,lbound(c),.true." in tendency
    average = read_routine_text(text, "average")
    assert average.splitlines()[0].endswith("subroutine average")
    assert "resident%bind_real64(tracer,lbound(tracer),.true." in average


def test_host_goes_from_part_to_part_where_parts_are_handed_on(
    tmp_path,
):
    _prepared, text = prepare_tracers(tmp_path, TRACERS_SOURCE)
    record = read_routine_text(text, "record")
    assert record.splitlines()[0].endswith("subroutine record(weight)")

    # A function is handed each tracer: the loop is the host's, and nothing in
    # it asks for the array.
    totals = record[
        record.index("do s = 1, count") : record.index("do fort_arr1_3")
    ]
    assert (
        " ".join(totals.split())
        == "do s = 1, count totals(s) = totals(s) + weight * volume(tracer(:,:,s)) end do"
    )

    # So is the last loop of the assignment of the whole arrays, whose nest
    # binds the tracer of each iteration, with the bounds the array has in the
    # tracer's own dimensions.
    assert record.index(
        "do fort_arr1_3 = lbound(sums,3), ubound(sums,3)"
    ) < record.index("resident%bind_real64(")
    assert (
        "fort_handle_fort_part_1=resident%bind_real64("
        "tracer(:,:,fort_arr1_3 - (LBOUND(sums, 3)) + (LBOUND(tracer, 3))), &\n"
        "          [lbound(tracer,1), lbound(tracer,2)],.true., &\n"
    ) in record
    assert "resident%bind_real64(sums,lbound(sums),.true." in record
    assert not re.search(r"bind_real64\(tracer,", record)
    assert (
        """\
          lbound(tracer,1), &
          lbound(tracer,2), &
          lbound(sums,1), &
"""
        in record
    )
    assert "resident%bind_real64(t,lbound(t),.true." in read_routine_text(
        text, "volume"
    )


def test_array_is_bound_whole_where_no_part_of_it_is_handed_on(tmp_path):
    # The same nests in a routine that hands nothing on: no other code keeps
    # the part.
    alone = TRACERS.replace(
        "call tendency(change(:,:,s), tracer(:,:,s))\n", ""
    ).replace("call add(tracer(:,:,s), change(:,:,s), dt)\n", "")
    _prepared, text = prepare_tracers(
        tmp_path, alone, ("tracers::advance", "tracers::advance::sources")
    )
    sources = read_routine_text(text, "sources")
    assert sources.splitlines()[0].endswith("subroutine sources")
    assert "resident%bind_real64(change,lbound(change),.true." in sources
    assert "fort_part" not in sources


# An element of another part, and the array's size: the entry needs the array.
@pytest.mark.parametrize(
    "line",
    [
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s - tracer(i,j,1)",
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s / size(tracer, 3)",
    ],
    ids=["another part", "array size"],
)
def test_array_is_bound_whole_where_nests_name_more_than_part(tmp_path, line):
    _prepared, text = prepare_tracers(
        tmp_path,
        TRACERS.replace(
            "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s",
            line,
        ),
    )
    sources = read_routine_text(text, "sources")
    assert sources.splitlines()[0].endswith("subroutine sources")
    assert "resident%bind_real64(tracer,lbound(tracer),.true." in sources
    assert "resident%bind_real64(change(:,:,s), &" in sources


def test_array_is_bound_whole_where_function_of_nests_names_it(
    tmp_path,
):
    # The entry takes in the function, which reads another part: one binding of
    # the array serves both.
    text = TRACERS.replace(
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s",
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s - first(i, j)",
    )
    text = text.replace(
        "subroutine tendency(c, t)",
        dedent("""\
            pure real(8) function first(i, j)
            integer, intent(in) :: i, j
            first = tracer(i,j,1)
            end function
            subroutine tendency(c, t)"""),
    )
    _prepared, text = prepare_tracers(tmp_path, text)
    sources = read_routine_text(text, "sources")
    assert sources.splitlines()[0].endswith("subroutine sources")
    assert "resident%bind_real64(tracer,lbound(tracer),.true." in sources
    assert "fort_part" not in sources


def test_part_handed_on_is_one_plane_and_not_planes_array_of_indices_names(
    tmp_path,
):
    from fparser.two.Fortran2003 import Call_Stmt, Part_Ref
    from fparser.two.utils import walk

    from compiler.scopes.resident_facts import ExportFacts
    from compiler.scopes.resident_parts import is_whole_part
    from compiler.source_analysis.source_effects import SourceEffects

    source = tmp_path / "planes.f90"
    source.write_text(
        dedent("""\
            module planes
            real(8), allocatable :: a(:, :, :)
            integer :: cells(2), one
            contains
            subroutine show(p)
            real(8), intent(in) :: p(:, :, :)
            print *, sum(p)
            end subroutine
            subroutine s()
            call show(a(:, :, one))
            call show(a(:, :, cells(one)))
            call show(a(:, :, cells))
            call show(a(:, :, [1, 2]))
            call show(a(:, :, abs(cells)))
            end subroutine
            end module
            """)
    )
    analysis = SourceEffects([source])
    facts = ExportFacts(analysis)
    routine = analysis.routines["planes::s"]
    binding = analysis.find_known_variable(routine.scope, "a")
    handed = [
        is_whole_part(facts, routine, binding, walk(call, Part_Ref)[0])
        for call in walk(routine.execution, Call_Stmt)
    ]

    # An index that is an array, or an expression of one, names a copy of
    # several planes.
    assert handed == [True, True, False, False, False]
