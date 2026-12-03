"""An entry binds the part of an array that the program hands on as an array of its own."""

import re

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran
from compiler.tests.resident_parts_support import PROCEDURES, TRACERS


def prepared_text(directory, text, procedures=PROCEDURES):
    module = directory / "tracers.f90"
    module.write_text(text)
    prepared = prepare(
        ResidentProject((module,), Selection(procedures)),
        directory / "prepared",
        fortran=required_fortran(),
    )
    assert prepared["selection"]["rejected"] == []
    return prepared, (directory / "prepared/sources/tracers.f90").read_text()


def procedure(text, name):
    return text[text.index("subroutine " + name + "\n") :].split(
        "end subroutine", 1
    )[0]


def test_nests_that_name_elements_of_a_part_handed_on_bind_that_part(tmp_path):
    prepared, text = prepared_text(tmp_path, TRACERS)
    assert prepared["selection"]["nests"] == 9
    sources = procedure(text, "sources")
    # The part, with the lower bounds of the array, where the array is there and has it.
    assert (
        "fort_handle_fort_part_1=resident%bind_real64(change(:,:,s), &\n"
        "          [lbound(change,1), lbound(change,2)],.true., &\n"
        "          origin='tracers::advance::sources::change(:,:,s)',tolerant=.true.)\n"
    ) in sources
    assert (
        "      if (fort_resident) fort_resident = allocated(tracer)\n"
        "      if (fort_resident) fort_resident = (s) >= lbound(tracer,3) .and. (s) <= ubound(tracer,3)\n"
        "      if (fort_resident) then\n"
    ) in sources
    assert not re.search(r"bind_real64\((change|tracer),", sources)
    # The entry is told where the part's elements begin as the array says it.
    assert (
        "          lbound(change,1), &\n          lbound(change,2), &\n          lbound(tracer,1), &\n"
        in sources
    )
    # Whether the points of the list are different elements is asked of the array, with the part's subscript.
    assert (
        "if (any([wall_i(p), wall_j(p), s] < lbound(change)) .or. " in sources
    )
    # The procedures that are handed the parts bind their dummies, and a nest over all parts the array.
    assert "resident%bind_real64(c,lbound(c),.true." in procedure(
        text, "tendency(c, t)"
    )
    assert "resident%bind_real64(tracer,lbound(tracer),.true." in procedure(
        text, "average"
    )


def test_the_host_goes_from_part_to_part_where_the_parts_are_handed_on(
    tmp_path,
):
    _prepared, text = prepared_text(tmp_path, TRACERS)
    record = procedure(text, "record(weight)")
    # A function is handed each tracer: the loop is the host's, and nothing in it asks for the array.
    totals = record[
        record.index("do s = 1, count") : record.index("do fort_arr1_3")
    ]
    assert (
        " ".join(totals.split())
        == "do s = 1, count totals(s) = totals(s) + weight * volume(tracer(:,:,s)) end do"
    )
    # So is the last loop of the assignment of the whole arrays, whose nest binds the tracer of each
    # iteration, with the bounds the array has in the tracer's own dimensions.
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
        "          lbound(tracer,1), &\n          lbound(tracer,2), &\n          lbound(sums,1), &\n"
        in record
    )
    assert (
        "resident%bind_real64(t,lbound(t),.true."
        in text[
            text.index("function volume") : text.index("subroutine tendency")
        ]
    )


def test_an_array_is_bound_whole_where_no_part_of_it_is_handed_on(tmp_path):
    # The same nests in a procedure that hands nothing on: no other code keeps the part.
    alone = TRACERS.replace(
        "call tendency(change(:,:,s), tracer(:,:,s))\n", ""
    ).replace("call add(tracer(:,:,s), change(:,:,s), dt)\n", "")
    _prepared, text = prepared_text(
        tmp_path, alone, ("tracers::advance", "tracers::advance::sources")
    )
    sources = procedure(text, "sources")
    assert "resident%bind_real64(change,lbound(change),.true." in sources
    assert "fort_part" not in sources


def test_an_array_is_bound_whole_where_the_nests_name_more_than_the_part(
    tmp_path,
):
    # An element of another part, and the array's size: the entry needs the array.
    for line in (
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s - tracer(i,j,1)",
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s / size(tracer, 3)",
    ):
        directory = tmp_path / str(len(line))
        directory.mkdir()
        _prepared, text = prepared_text(
            directory,
            TRACERS.replace(
                "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s",
                line,
            ),
        )
        sources = procedure(text, "sources")
        assert "resident%bind_real64(tracer,lbound(tracer),.true." in sources
        assert "resident%bind_real64(change(:,:,s), &" in sources


def test_an_array_is_bound_whole_where_a_function_of_the_nests_names_it(
    tmp_path,
):
    # The entry takes in the function, which reads another part: one binding of the array serves both.
    text = TRACERS.replace(
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s",
        "change(i,j,s) = change(i,j,s) - 0.25d0 * tracer(i,j,s) * s - first(i, j)",
    )
    text = text.replace(
        "subroutine tendency(c, t)",
        "pure real(8) function first(i, j)\ninteger, intent(in) :: i, j\n"
        "first = tracer(i,j,1)\nend function\nsubroutine tendency(c, t)",
    )
    _prepared, text = prepared_text(tmp_path, text)
    sources = procedure(text, "sources")
    assert "resident%bind_real64(tracer,lbound(tracer),.true." in sources
    assert "fort_part" not in sources


def test_a_part_handed_on_is_one_plane_and_not_the_planes_an_array_of_indices_names(
    tmp_path,
):
    from fparser.two.Fortran2003 import Call_Stmt, Part_Ref
    from fparser.two.utils import walk

    from compiler.frontend.source_effects import SourceEffects
    from compiler.scopes.resident_parts import whole_part

    source = tmp_path / "planes.f90"
    source.write_text("""module planes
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
    analysis = SourceEffects([source])
    routine = analysis.routines["planes::s"]
    binding = analysis._binding(routine.scope, "a")
    handed = [
        whole_part(analysis, routine.scope, binding, walk(call, Part_Ref)[0])
        for call in walk(routine.execution, Call_Stmt)
    ]
    # An index that is an array, or an expression of one, names a copy of several planes.
    assert handed == [True, True, False, False, False]
