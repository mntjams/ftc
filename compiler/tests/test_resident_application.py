"""A whole application is prepared for residency from a short description, without a device."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from compiler.resident.build import ENTRY_SOURCES
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    BOX,
    UNITS,
    box_project,
    fortran_compiler,
    required_fortran,
)

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

pytestmark = pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    directory = tmp_path_factory.mktemp("box") / "prepared"
    return directory, prepare(
        box_project(), directory, fortran=required_fortran()
    )


def test_the_box_is_prepared_from_its_description(box):
    directory, prepared = box
    assert json.loads((directory / "prepared.json").read_text()) == prepared
    assert prepared["selection"] == {"entries": 12, "nests": 16, "rejected": []}
    assert len(prepared["entries"]) == 12
    assert all(
        (Path(entry) / name).is_file()
        for entry in prepared["entries"]
        for name in ENTRY_SOURCES
    )
    # Four in the sources, and three that each of the three rewritten accumulating loops brings.
    assert prepared["directives"] == 13
    # The one array assignment outside a loop, in store, was written as its nest.
    assert [
        (Path(row["source"]).name, row["procedure"], row.get("lowered"))
        for row in prepared["array_statements"]
    ] == [("stepper.f90", "stepper::store", True)]
    # Its selected procedures hold nothing but loop nests. The main program runs in the stay it enters, and
    # its time loop hands the field to a report that the host makes.
    assert [
        (row["procedure"], row["text"], row["access"], row["arrays"])
        for row in prepared["audit"]
    ] == [("$program::box", "CALL report(step, u)", "arrays", ["u"])]
    sources = {Path(row["original"]).name: row for row in prepared["sources"]}
    assert list(sources) == [name + ".f90" for name in UNITS]
    # A source nothing touched is compiled from the original file; the others from prepared copies.
    assert sources["params.f90"] == {
        "original": str(BOX / "params.f90"),
        "resident": str(BOX / "params.f90"),
        "changed": False,
    }
    assert all(
        row["changed"] and Path(row["resident"]).parent == directory / "sources"
        for name, row in sources.items()
        if name != "params.f90"
    )
    assert all(
        (BOX / (name + ".f90")).read_text().count("resident%") == 0
        for name in UNITS
    )


def test_entries_are_called_while_resident_and_the_original_loops_run_otherwise(
    box,
):
    directory, _prepared = box
    stepper = (directory / "sources/stepper.f90").read_text()
    store = stepper[
        stepper.index("subroutine store(a, b)") : stepper.index(
            "end subroutine store"
        )
    ]
    # Where the nest has no iteration, the original statements have nothing to do either.
    assert "fort_resident = resident%active .and. ((nz) >= (1))\n" in store
    # An array that cannot be kept as it is bound here leaves the nest to the host as well.
    assert (
        "fort_resident = resident%kept([fort_handle_a, fort_handle_b])\n"
        in store
    )
    assert (
        "fort_handle_a=resident%bind_real64(a,lbound(a),.true., &\n          origin='stepper::store::a',tolerant=.true.)"
        in store
    )
    assert "call resident_require(fort_device_run(" in store
    # store is one array assignment in the source; the nest it stands for is what the entry replaces.
    assert "a(1:nx,1:ny,1:nz) = b(1:nx,1:ny,1:nz)" not in store
    assert (
        store.index("      else\n")
        < store.index(
            "a(fort_arr1_1, fort_arr1_2, fort_arr1_3) = b(fort_arr1_1, "
        )
        < store.rindex("      endif\n")
    )
    # The selected procedures run from one serial caller, so their directives are gone; the precision is fixed.
    assert "!$omp" not in stepper
    assert "#ifdef" not in (directory / "sources/fields.f90").read_text()
    # The halo copies of a direction meet in a box of one cell. Their entry was compiled for the other
    # sizes and says when it was called with that one; the original copies run then.
    boundaries = (directory / "sources/boundaries.f90").read_text()
    assert "fort_resident = fort_status /= FORT_SCOPE_DECLINED" in boundaries


def test_directives_in_the_source_place_the_epoch_and_the_host_reads(box):
    directory, _prepared = box
    main = (directory / "sources/main.f90").read_text()
    # The application states no budget: the domain takes what the device has free.
    enter = main.index(
        "if (min(nx, ny, nz) >= 2) call resident%begin_epoch(int(0, c_int))"
    )
    loop = main.index("do step = 1, steps")
    leave = main.index("if (resident%active) call resident%end_epoch()")
    write = main.index("write(unit) u")
    close = main.index("call resident%close()")
    assert (
        enter < loop < leave < write < close < main.index("deallocate(u, unew)")
    )
    assert "!$fort" not in main
    diagnostics = (directory / "sources/diagnostics.f90").read_text()
    observe = diagnostics.index("call resident%observe(fort_observed)")
    assert (
        "fort_observed(1) = resident%bind(a, lbound(a), .true., origin='diagnostics::a')"
        in diagnostics[:observe]
    )
    # One field of the source list is brought back through the domain's copy of it.
    field = diagnostics.index(
        "if (size(points) > 0) call resident%observe_field(c_loc(points(lbound(points,1))%seen), size(points))"
    )
    assert (
        observe
        < field
        < diagnostics.index("energy = energy + a(i,j,k)*a(i,j,k)")
    )
    # The energy loop was not selected: it stays host code and keeps no entry call.
    report = diagnostics[
        diagnostics.index("subroutine report") : diagnostics.index(
            "end subroutine report"
        )
    ]
    assert "fort_device_run" not in report


def test_loops_that_only_accumulate_scalars_run_as_two_nests_and_a_host_fold(
    box,
):
    directory, prepared = box
    assert prepared["reductions"] == [
        {
            "procedure": "sources::range",
            "line": 55,
            "variables": ["every", "lowest"],
            "source": str(BOX / "sources.f90"),
            "compiled": True,
        },
        {
            "procedure": "diagnostics::summary",
            "line": 38,
            "variables": ["broken", "warm", "weight"],
            "source": str(BOX / "diagnostics.f90"),
            "compiled": True,
        },
        {
            "procedure": "diagnostics::peak",
            "line": 61,
            "variables": ["peak"],
            "source": str(BOX / "diagnostics.f90"),
            "compiled": True,
        },
    ]
    diagnostics = (directory / "sources/diagnostics.f90").read_text()
    summary = diagnostics[
        diagnostics.index("subroutine summary") : diagnostics.index(
            "end subroutine summary"
        )
    ]
    # One entry stores the partial results of a short loop; another stores and folds those of a long
    # one. Either way only the folded values come back to the host.
    assert summary.count("call resident_require(fort_device_run(") == 2
    call = summary.rindex("call resident_require(fort_device_run(")
    observe = summary.index("call resident%observe(fort_observed)")
    fold = summary.index("warm = warm + fort_red1_q1(fort_red1_slot)")
    assert (
        call
        < observe
        < fold
        < summary.index(
            "if (fort_red1_q3(fort_red1_slot) /= 0) broken = .true."
        )
    )
    # The original loop is still there for the time the field is on the host.
    assert summary.index("\n    else\n", fold) < summary.index(
        "            warm = warm + 1", fold
    )
    assert "!$omp" not in summary
    assert "!$fort" not in diagnostics
    # A function's loop is rewritten the same way, with its result as the accumulated scalar.
    peak = diagnostics[
        diagnostics.index("function peak") : diagnostics.index(
            "end function peak"
        )
    ]
    assert "peak = max(peak, fort_red2_q1(fort_red2_slot))" in peak
    assert (
        "fort_red2_i1 = fort_red_ieee_value(peak, fort_red_negative_inf)"
        in peak
    )


def test_the_prepared_fortran_compiles_against_the_runtime_modules(
    box, tmp_path
):
    _directory, prepared = box
    fortran = fortran_compiler()
    units = [
        RUNTIME / "scoped_memory.f90",
        RUNTIME / "resident_domain.f90",
        RUNTIME / "resident_application.f90",
        *(
            Path(entry) / "shared_interface.f90"
            for entry in prepared["entries"]
        ),
        *(Path(row["resident"]) for row in prepared["sources"]),
    ]
    for index, unit in enumerate(units):
        result = subprocess.run(
            [
                fortran,
                "-c",
                "-cpp",
                "-DDOUBLE",
                "-fopenmp",
                "-ffree-line-length-none",
                "-Wall",
                "-Werror=implicit-interface",
                str(unit),
                "-o",
                f"unit{index}.o",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, unit.name + "\n" + result.stderr


PAIR = """module pair
integer :: n
contains
subroutine both(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, n
a(i) = a(i) + 1
enddo
{between}
do i = 1, n
b(i) = 2*b(i)
enddo
n = size(a)
do i = 2, n
{inside}
b(i) = b(i-1) + a(i)
enddo
end subroutine
end module
"""


def prepare_pair(tmp_path, *, between="", inside="", **selection):
    tmp_path.mkdir(exist_ok=True)
    source = tmp_path / "pair.f90"
    source.write_text(PAIR.format(between=between, inside=inside))
    project = ResidentProject(
        sources=(source,), selection=Selection(("pair::both",), **selection)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    return prepared, Path(prepared["sources"][0]["resident"]).read_text()


def test_adjacent_nests_share_an_entry_and_a_rejected_nest_gets_its_arrays_first(
    tmp_path,
):
    # The assignment to n ends the group, so the loop-carried nest is compiled, and rejected, on its own.
    prepared, text = prepare_pair(tmp_path)
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"]) == (1, 2)
    (rejection,) = summary["rejected"]
    assert "Cannot parallelize" in rejection["reason"]
    assert text.count("call resident_require(fort_device_run(") == 1
    # The loop-carried nest stays host code. Where it runs at all, the array it reads is brought up to
    # date, the one it changes is handed to the host for as long as the nest takes; nothing else moves.
    tail = text[text.index("fort_host = resident%active .and. ((n) >= (2))") :]
    observe = tail.index(
        "call resident%observe([ &\n          resident%held(a)])"
    )
    take = tail.index(
        "call resident%host_takes([ &\n          resident%held(b)])"
    )
    assert observe < take < tail.index("b(i) = b(i-1) + a(i)")
    assert "publish" not in text
    assert "host_done" not in text


def test_a_directive_between_two_nests_separates_their_entries_and_stays_in_place(
    tmp_path,
):
    prepared, text = prepare_pair(
        tmp_path, between="!$fort publish if(n > 100)"
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"]) == (2, 2)
    first = text.index("call resident_require(fort_device_run(")
    between = text.index(
        "if (resident%active .and. (n > 100)) call resident%publish()"
    )
    assert (
        first
        < between
        < text.index("call resident_require(fort_device_run(", between)
    )


def test_a_nest_with_a_directive_inside_is_left_to_the_host(tmp_path):
    prepared, text = prepare_pair(tmp_path, inside="!$fort observe(a)")
    summary = prepared["selection"]
    # It is neither exported nor counted as a rejection: its own directive keeps it coherent.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        2,
        [],
    )
    loop = text.index("do i = 2, n")
    assert text.index(
        "call resident%observe(fort_observed)", loop
    ) < text.index("b(i) = b(i-1) + a(i)", loop)
    assert "call resident%publish()" not in text[loop:]


def test_rejected_nests_may_be_declared_unreachable_and_coverage_is_enforced(
    tmp_path,
):
    prepared, text = prepare_pair(
        tmp_path / "unreachable", native_rejections=False
    )
    assert len(prepared["selection"]["rejected"]) == 1
    # The rejected nest is the source it was.
    assert text.rstrip().endswith(
        "n = size(a)\ndo i = 2, n\n\nb(i) = b(i-1) + a(i)\nenddo\nend subroutine\nend module"
    )
    with pytest.raises(
        ValueError, match="Entries cover 2 loop nests; at least 3 are required"
    ):
        prepare_pair(tmp_path / "floor", minimum_nests=3)


def test_a_description_that_cannot_be_followed_is_refused(tmp_path):
    source = tmp_path / "pair.f90"
    source.write_text(PAIR.format(between="", inside=""))
    selection = Selection(("pair::both",))
    with pytest.raises(ValueError, match="not project sources: .*other.f90"):
        prepare(
            ResidentProject(
                (source,),
                selection,
                rewrites={tmp_path / "other.f90": (str.lower,)},
            ),
            tmp_path / "rewrite",
            fortran=required_fortran(),
        )


def test_an_edit_can_add_directives_to_sources_the_application_does_not_own(
    tmp_path,
):
    source = tmp_path / "pair.f90"
    source.write_text(PAIR.format(between="", inside=""))

    def edit(texts):
        ((path, text),) = texts.items()
        assert path == source
        return {
            path: text.replace(
                "do i = 2, n\n", "!$fort observe(a, b)\ndo i = 2, n\n"
            ),
            "extra.f90": "module extra\ncontains\nsubroutine stop_here()\n!$fort leave\nend subroutine\nend module\n",
        }

    project = ResidentProject(
        (source,),
        Selection(("pair::both",), native_rejections=False),
        edit=edit,
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    text = Path(prepared["sources"][0]["resident"]).read_text()
    assert prepared["directives"] == 2
    assert (
        "fort_observed(2) = resident%bind(b, lbound(b), .true., origin='pair::b')"
        in text
    )
    assert source.read_text() == PAIR.format(between="", inside="")
    # A source the edit adds is written next to the others, with its directives expanded.
    extra = prepared["sources"][1]
    assert extra["original"] is None
    assert Path(extra["resident"]).name == "extra.f90"
    assert "call resident%end_epoch()" in Path(extra["resident"]).read_text()
    # What the edit cannot do is found before anything is exported.
    with pytest.raises(ValueError, match="plain file name"):
        prepare(
            ResidentProject(
                (source,),
                project.selection,
                edit=lambda texts: {"sub/extra.f90": ""},
            ),
            tmp_path / "nested",
            fortran=required_fortran(),
        )
    assert not (tmp_path / "nested/extracted").exists()


AUDITED = """module audited
integer :: n
contains
subroutine step(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, n
a(i) = a(i) + 1
enddo
{before}
b(1) = a(n)
call finish(a)
n = n + 1
end subroutine
subroutine finish(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, n
a(i) = 2*a(i)
enddo
end subroutine
subroutine untouched(c)
real(8), contiguous, intent(inout) :: c(:)
c(1) = 0
end subroutine
end module
"""


def audited(tmp_path, procedures, *, before="", **options):
    tmp_path.mkdir(exist_ok=True)
    source = tmp_path / "audited.f90"
    source.write_text(AUDITED.format(before=before))
    # These are about calls that are judged where they stand, as those of a procedure that cannot be followed.
    project = ResidentProject(
        (source,), Selection(procedures), **{"follow": False, **options}
    )
    return prepare(project, tmp_path / "prepared", fortran=required_fortran())[
        "audit"
    ]


def test_the_audit_reports_host_statements_that_touch_arrays_an_entry_binds(
    tmp_path,
):
    first, second = audited(tmp_path, ("audited::step",))
    # The element copy reads a on the host right after an entry updated it on the device. No entry of
    # this procedure uses b, but b is a dummy: its array may be one that an entry elsewhere keeps there.
    assert (
        first["procedure"],
        first["arrays"],
        first["text"],
        first["access"],
    ) == (
        "audited::step",
        ["a", "b"],
        "b(1) = a(n)",
        "arrays",
    )
    # The array then goes to a procedure that is not selected and so runs on the host.
    assert (second["arrays"], second["calls"], second["text"]) == (
        ["a"],
        ["audited::finish"],
        "CALL finish(a)",
    )
    # The line is that of the preprocessed source the entries were exported from.
    assert (
        Path(first["source"]).read_text().splitlines()[first["first_line"] - 1]
        == "b(1) = a(n)"
    )
    assert first["id"] != second["id"]
    # Statements that name no array are not reported. A selected procedure without a nest of its own
    # still answers for what it does to the arrays it is handed: its callers hand them over as they are.
    everything = audited(tmp_path / "all", ("audited::*",))
    assert not any("n = n + 1" in item["text"] for item in everything)
    assert [
        (item["text"], item["arrays"])
        for item in everything
        if item["procedure"] == "audited::untouched"
    ] == [("c(1) = 0", ["c"])]


def test_a_directive_or_a_selected_callee_answers_a_finding(tmp_path):
    # With finish selected, the call hands the array to code that manages it; the copy remains.
    (finding,) = audited(
        tmp_path / "callee", ("audited::step", "audited::finish")
    )
    assert finding["text"] == "b(1) = a(n)"
    # A directive directly before the statement says the host values are current there.
    assert (
        audited(
            tmp_path / "directive",
            ("audited::step", "audited::finish"),
            before="!$fort observe(a)",
        )
        == []
    )


def test_a_wrapper_that_only_passes_arrays_on_counts_as_what_it_calls(tmp_path):
    wrapped = AUDITED.replace("call finish(a)", "call twice(a)").replace(
        "subroutine untouched(c)",
        """subroutine twice(a)
real(8), contiguous, intent(inout) :: a(:)
call finish(a)
call finish(a)
end subroutine
subroutine untouched(c)""",
    )

    def findings(directory, procedures, source):
        directory.mkdir()
        (directory / "audited.f90").write_text(source.format(before=""))
        project = ResidentProject(
            (directory / "audited.f90",), Selection(procedures), follow=False
        )
        return [
            item["text"]
            for item in prepare(
                project, directory / "prepared", fortran=required_fortran()
            )["audit"]
        ]

    # The wrapper is host code, but everything it does with the array is done by a selected procedure.
    assert findings(
        tmp_path / "selected", ("audited::step", "audited::finish"), wrapped
    ) == ["b(1) = a(n)"]
    # With finish on the host as well, the array ends up in host loops: the call is reported.
    assert findings(tmp_path / "host", ("audited::step",), wrapped) == [
        "b(1) = a(n)",
        "CALL twice(a)",
    ]
    # A wrapper that also reads the array itself is no wrapper.
    reading = wrapped.replace(
        "call finish(a)\ncall finish(a)", "call finish(a)\nn = int(a(1))"
    )
    assert findings(
        tmp_path / "reading", ("audited::step", "audited::finish"), reading
    ) == [
        "b(1) = a(n)",
        "CALL twice(a)",
    ]
    # Passing a section hands over other storage than the array an entry binds: that is a use here.
    section = AUDITED.replace("call finish(a)", "call finish(a(2:n))")
    assert findings(
        tmp_path / "section", ("audited::step", "audited::finish"), section
    ) == [
        "b(1) = a(n)",
        "CALL finish(a(2 : n))",
    ]


def test_host_statements_get_their_access_generated(tmp_path):
    (finding,) = audited(
        tmp_path / "report", ("audited::step", "audited::finish")
    )
    assert finding["access"] == "arrays"
    text = (tmp_path / "report/prepared/sources/audited.f90").read_text()
    # The copy reads a and changes b: a is brought up to date and stays on the device, b is taken by the host
    # before the statement runs. Whether the domain holds either is asked at that moment.
    access = text[
        text.index("fort_host = resident%active") : text.index("call finish(a)")
    ]
    assert (
        "if (fort_host) call resident%observe([ &\n          resident%held(a)])"
        in access
    )
    assert (
        access.index("observe")
        < access.index(
            "call resident%host_takes([ &\n          resident%held(b)])"
        )
        < access.index("b(1) = a(n)")
    )
    # A directive in front of the statement says the source sees to it: then nothing is generated.
    assert (
        audited(
            tmp_path / "directive",
            ("audited::step", "audited::finish"),
            before="!$fort observe(a)",
        )
        == []
    )
    assert (
        "end block\nb(1) = a(n)\ncall finish(a)\nn = n + 1\n"
        in (tmp_path / "directive/prepared/sources/audited.f90").read_text()
    )


def test_a_call_into_host_code_hands_over_what_the_callee_may_change(tmp_path):
    first, second = audited(tmp_path, ("audited::step",))
    assert (first["access"], second["access"], second["calls"]) == (
        "arrays",
        "arrays",
        ["audited::finish"],
    )
    text = (tmp_path / "prepared/sources/audited.f90").read_text()
    call = text[text.index("b(1) = a(n)") : text.index("n = n + 1")]
    call = call[call.index("end block") :]
    # finish takes its array INTENT(INOUT): the host takes it before the call, and the device copy is stale.
    assert call.index("call resident%host_takes([ &") < call.index(
        "call finish(a)"
    )


def test_an_array_assignment_whose_nest_does_not_compile_is_the_host_statement_it_was(
    tmp_path,
):
    source = tmp_path / "sums.f90"
    source.write_text("""module sums
integer :: n
integer(8) :: wide
contains
subroutine step(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, n
a(i) = a(i) + 1
enddo
b = a
a = a * wide
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject((source,), Selection(("sums::step",), minimum_nests=2)),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    copy, scaled = prepared["array_statements"]
    # Lines are those of the preprocessed source, as in the audit.
    assert copy["lowered"]
    assert scaled["line"] == copy["line"] + 1
    # A 64-bit integer is not a type the entries take, so the second nest stays on the host.
    assert scaled["lowered"] is False
    assert "wide" in scaled["reason"]
    # It is not listed as a rejected nest but as the statement, for the audit too, and gets the statement's
    # access: its one array is read and changed.
    assert prepared["selection"] == {"entries": 2, "nests": 2, "rejected": []}
    (finding,) = prepared["audit"]
    assert (finding["arrays"], finding["text"], finding["access"]) == (
        ["a"],
        "a = a * wide",
        "arrays",
    )
    text = (tmp_path / "prepared/sources/sums.f90").read_text()
    nest = text.index("a(fort_arr2_1) = a(fort_arr2_1) * wide")
    assert text.rindex(
        "call resident%host_takes([ &\n          resident%held(a)])", 0, nest
    ) > text.rindex("fort_host = resident%active", 0, nest)


def test_an_array_assignment_that_stays_on_the_host_changes_the_array_its_dummy_is_associated_with(
    tmp_path,
):
    source = tmp_path / "scale.f90"
    source.write_text("""module scale
contains
subroutine p(a, b)
real(8), intent(inout), optional :: a(:)
real(8), intent(in) :: b(:)
a = b * 2
end subroutine
subroutine run(u, v, n)
real(8), intent(inout) :: u(:), v(:)
integer, intent(in) :: n
integer :: i
do i = 1, n
  u(i) = u(i) + 1
end do
call p(u, v)
do i = 1, n
  v(i) = u(i) * 2
end do
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject((source,), Selection(("scale::run", "scale::p"))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (statement,) = prepared["array_statements"]
    assert statement["lowered"] is False
    # Called with u, which the entries keep on the device, the nest changes u: the device hears of it, though no
    # entry binds an array that p calls a.
    (finding,) = prepared["audit"]
    assert (finding["arrays"], finding["text"], finding["access"]) == (
        ["a", "b"],
        "a = b * 2",
        "arrays",
    )
    text = (tmp_path / "prepared/sources/scale.f90").read_text()
    tail = text[text.index("subroutine p(a, b)") :]
    assert tail.index(
        "call resident%host_takes([ &\n          resident%held(a)])"
    ) < tail.index("a(fort_arr1_1) = b(")


def test_fields_of_an_array_of_derived_type_are_bound_through_the_domain(box):
    directory, _prepared = box
    text = (directory / "sources/sources.f90").read_text()
    sense = text[
        text.index("subroutine sense(a)") : text.index("end subroutine sense")
    ]
    # Each field the nest uses is one resource; the one it writes is marked so, and the array needs TARGET.
    assert (
        "resident%bind_field(c_loc(points(lbound(points,1))%seen), &\n"
        "          int(storage_size(points)/8,c_size_t),size(points,kind=c_size_t),FORT_SCOPE_REAL64, &\n"
        "          .true.,origin='sources::sense::points%seen')"
    ) in sense
    assert (
        "FORT_SCOPE_INTEGER32, &\n          .false.,origin='sources::sense::points%xi')"
        in sense
    )
    assert "TYPE(source), ALLOCATABLE, TARGET :: points(:)" in text
    # An empty list has no element whose fields could be bound, and leaves the nest without an iteration; one
    # that is not allocated has no size either.
    assert (
        "fort_resident = resident%active .and. ((SIZE(points)) >= (1))\n"
        "      if (fort_resident) fort_resident = allocated(points)\n"
        "      if (fort_resident) fort_resident = size(points) > 0\n"
    ) in sense
    # Reading through indices needs no check; only the scatter in inject has one.
    assert "fort_distinct" not in sense


def test_a_write_through_indices_is_checked_once_per_publication_and_falls_back(
    box,
):
    directory, _prepared = box
    text = (directory / "sources/sources.f90").read_text()
    inject = text[
        text.index("subroutine inject(a)") : text.index("end subroutine inject")
    ]
    check = inject.index(
        "if (any(fort_checked /= [resident%generation, resident%changed(["
    )
    # The index fields are made current on the host, then every source must name a cell of its own.
    observe = inject.index("call resident%observe([", check)
    loop = inject.index("DO q = 1, SIZE(points)", observe)
    seen = inject.index(
        "else if (fort_seen_1(points(q) % xi, points(q) % yj, points(q) % zk)) then",
        loop,
    )
    assert (
        check
        < observe
        < loop
        < seen
        < inject.index("fort_resident = fort_distinct")
    )
    assert (
        "any([points(q) % xi, points(q) % yj, points(q) % zk] < lbound(a))"
        in inject
    )
    # Sources that share a cell keep the original loop: the array it changes is taken by the host and the
    # fields it reads come up to date first; nothing else moves.
    call = inject.index("call resident_require(fort_device_run(")
    take = inject.index("if (fort_host) call resident%host_takes([", call)
    assert (
        call
        < take
        < inject.index("a(points(q)%xi, points(q)%yj, points(q)%zk) = ", take)
    )
    assert "publish" not in inject


def test_a_call_into_host_code_that_reaches_entries_ends_the_stay_on_the_device(
    tmp_path,
):
    source = tmp_path / "mixed.f90"
    source.write_text("""module mixed
integer :: n
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
call double(a)
call both(a)
end subroutine
subroutine double(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, n
a(i) = 2*a(i)
enddo
end subroutine
subroutine both(a)
real(8), contiguous, intent(inout) :: a(:)
call double(a)
if (a(1) > 0) a(1) = 0
end subroutine
end module
""")
    project = ResidentProject(
        (source,), Selection(("mixed::step", "mixed::double")), follow=False
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    # both is host code that touches the array itself and also calls a selected procedure with it: giving
    # it the array would take it from the entry inside. The values come home before the call instead.
    (finding,) = prepared["audit"]
    assert (finding["text"], finding["access"]) == ("CALL both(a)", "leave")
    text = (tmp_path / "prepared/sources/mixed.f90").read_text()
    step = text[
        text.index("subroutine step(a)") : text.index("subroutine double(a)")
    ]
    assert (
        step.index("call double(a)")
        < step.index("if (resident%active) call resident%end_epoch()")
        < step.index("call both(a)")
    )
    assert "host_modify" not in step


def test_generated_access_asks_whether_an_array_exists_and_knows_a_component_from_an_array(
    tmp_path,
):
    source = tmp_path / "sums.f90"
    source.write_text("""module sums
type record
real(8) :: total
end type
integer :: n
real(8), allocatable :: total(:)
type(record) :: kept
contains
subroutine step(a, with)
real(8), contiguous, intent(inout) :: a(:)
logical, intent(in) :: with
integer :: i
if (with) then
do i = 1, n
total(i) = total(i) + a(i)
enddo
end if
kept%total = a(1)
n = n + int(total(1))
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject((source,), Selection(("sums::step",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    component, array = prepared["audit"]
    # ELMM has both: a module array and a component of a derived type with the same name.
    assert (component["text"], component["arrays"]) == (
        "kept % total = a(1)",
        ["a"],
    )
    assert (array["text"], array["arrays"]) == (
        "n = n + INT(total(1))",
        ["total"],
    )
    text = (tmp_path / "prepared/sources/sums.f90").read_text()
    access = text[
        text.index("kept%total = a(1)") : text.index("n = n + int(total(1))")
    ]
    # The array is allocated only in runs that use it; binding it otherwise would stop the run.
    assert "logical :: fort_host, fort_host1\n" in access
    assert "fort_host1 = allocated(total)\n" in access
    assert "if (fort_host1) call resident%observe([ &\n" in access


def test_host_statements_that_shared_a_line_have_their_own_access(tmp_path):
    source = tmp_path / "pair.f90"
    source.write_text("""module pair
integer :: n
contains
subroutine both(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, n
a(i) = a(i) + b(i)
enddo
a(1) = b(n); b(1) = a(n)
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject((source,), Selection(("pair::both",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert [item["text"] for item in prepared["audit"]] == [
        "a(1) = b(n)",
        "b(1) = a(n)",
    ]
    text = (tmp_path / "prepared/sources/pair.f90").read_text()
    # The statements stand on lines of their own once the source is prepared, and each has its own access.
    assert text.count("a(1) = b(n)\n") == text.count("b(1) = a(n)\n") == 1
    first, second = (
        text[: text.index(statement)].rsplit("fort_host = resident%active", 1)[
            1
        ]
        for statement in ("a(1) = b(n)\n", "b(1) = a(n)\n")
    )
    assert "call resident%host_takes([ &\n          resident%held(a)])" in first
    assert (
        "call resident%host_takes([ &\n          resident%held(b)])" in second
    )


MARCH = """module march
integer :: n, steps
contains
subroutine run(a, b, c)
real(8), contiguous, intent(inout) :: a(:,:), b(:,:), c(:,:,:)
real(8) :: rate
integer :: step, i, j
rate = 0.1d0
do step = 1, steps
do j = 1, n
do i = 1, n
if (b(i,j) > 0) a(i,j) = a(i,j) + (b(i-1,j) + b(i+1,j) - 2 * a(i,j)) / rate
enddo
enddo
enddo
{more}
end subroutine
end module
"""


def marched(tmp_path, more=""):
    tmp_path.mkdir(exist_ok=True)
    source = tmp_path / "march.f90"
    source.write_text(MARCH.format(more=more))
    prepared = prepare(
        ResidentProject((source,), Selection(("march::run",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    return prepared, (tmp_path / "prepared/sources/march.f90").read_text()


def plans(prepared):
    return [
        json.loads((Path(entry) / "compiler-report.json").read_text())[
            "execution_plan"
        ]
        for entry in prepared["entries"]
    ]


def test_a_loop_that_repeats_one_nest_runs_inside_each_of_its_iterations(
    tmp_path,
):
    prepared, text = marched(tmp_path)
    summary = prepared["selection"]
    # The steps are no parallel dimension of the nest: each one assigns the same elements. But an element
    # takes nothing from another one's steps, so the elements are parallel and each runs its steps: one
    # entry, called once.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert summary.get("descended", []) == []
    (plan,) = plans(prepared)
    assert (
        "region 0: 2 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 1"
        in plan
    )
    call = text[: text.index("call resident_require(fort_device_run(")]
    assert "do step = 1, steps" not in call
    assert "fort_resident = resident%active .and. ((steps) >= (1))" in call


SWEEP = """do step = 2, steps
do j = 1, n
do i = 2, n - 1
c(i,j,step) = c(i-1,j,step-1) + c(i+1,j,step-1) + a(i,j)
enddo
enddo
enddo"""


def test_the_host_runs_a_sweep_through_planes_that_each_use_the_one_before(
    tmp_path,
):
    prepared, text = marched(tmp_path, more=SWEEP)
    summary = prepared["selection"]
    # The planes cannot be computed side by side, and inside the sweep an element would wait for its
    # neighbours' steps. Each plane on its own is parallel in both directions: the host walks through them.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        2,
        2,
        [],
    )
    # Next to each other the two loops are one entry at first; it does not compile, and each is looked at
    # on its own.
    assert [
        (item["first_line"], item["last_line"])
        for item in summary.get("descended", [])
    ] == [(11, 24), (18, 24)]
    assert [
        "retained sequential loops: 1" in plan for plan in plans(prepared)
    ] == [True, False]
    sweep = text[text.index("do step = 2, steps") :]
    assert sweep.index("call resident_require(fort_device_run(") < sweep.index(
        "\nenddo\n"
    )


def test_a_loop_is_rejected_as_a_whole_when_nothing_inside_it_compiles(
    tmp_path,
):
    # The plane depends on the row before as well: neither the sweep nor what it holds can be an entry. The
    # host gets the arrays once for the whole loop, not once per plane.
    prepared, text = marched(
        tmp_path,
        more="""do step = 2, steps
do j = 2, n
do i = 2, n
c(i,j,step) = c(i-1,j-1,step-1) + c(i-1,j,step) + c(i,j-1,step)
enddo
enddo
enddo""",
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"]) == (1, 1)
    (whole,) = summary["rejected"]
    assert (whole["first_line"], whole["last_line"]) == (18, 24)
    assert len(whole["inside"]) >= 1
    assert all("Cannot parallelize" in reason for reason in whole["inside"])
    assert [
        (item["first_line"], item["last_line"])
        for item in summary.get("descended", [])
    ] == [(11, 24)]
    assert text.count("call resident_require(fort_device_run(") == 1


def test_a_scalar_only_a_branch_reads_is_read_at_the_call_when_it_is_always_there(
    tmp_path,
):
    # Only a branch of the nest divides by rate. Read at the call, the scalar may be undefined where no
    # iteration takes the branch, but a variable that is always there can be loaded all the same: nothing
    # uses the value. That holds for a local, wherever it is assigned, and for a module variable.
    plain = MARCH.format(more="")
    module_scalar = (
        plain.replace("real(8) :: rate\n", "")
        .replace("rate = 0.1d0\n", "")
        .replace(
            "integer :: n, steps\n", "integer :: n, steps\nreal(8) :: rate\n"
        )
    )

    def rejected(name, text):
        directory = tmp_path / name
        directory.mkdir()
        source = directory / "march.f90"
        source.write_text(text)
        prepared = prepare(
            ResidentProject((source,), Selection(("march::run",))),
            directory / "prepared",
            fortran=required_fortran(),
        )
        return [
            reason
            for item in prepared["selection"]["rejected"]
            for reason in item["inside"]
        ]

    assert rejected("local", plain) == []
    assert (
        rejected(
            "branch", plain.replace("rate = 0.1d0", "if (n > 3) rate = 0.1d0")
        )
        == []
    )
    assert rejected("module", module_scalar) == []
    # An allocatable scalar may not be there at all: it is read only where the original statements read it.
    assert rejected(
        "allocatable",
        module_scalar.replace(
            "real(8) :: rate", "real(8), allocatable :: rate"
        ),
    ) == [
        "Resident GPU entry contains native-only regions: CUDA value capture would evaluate a protected scalar"
    ]


LEVELS = """module levels
integer :: n, steps
contains
subroutine run(u)
real(8), contiguous, intent(inout) :: u(0:,0:,:)
integer :: step, i, j, old, new
old = 1
new = 2
do step = 1, steps
do j = 1, n
do i = 1, n
u(i,j,new) = 0.25d0 * (u(i-1,j,old) + u(i+1,j,old) + u(i,j-1,old) + u(i,j+1,old))
enddo
enddo
old = new
new = 3 - old
enddo
end subroutine
end module
"""


def test_a_nest_that_is_independent_for_some_values_of_its_scalars_checks_them_when_it_is_called(
    tmp_path,
):
    source = tmp_path / "levels.f90"
    source.write_text(LEVELS)
    prepared = prepare(
        ResidentProject((source,), Selection(("levels::run",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    # The nest reads one level of the array and writes another: independent unless the two are the same.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    (entry,) = prepared["entries"]
    condition = (
        (Path(entry) / "shared_entry.cu")
        .read_text()
        .split("return FORT_SCOPE_DECLINED;")[0]
        .rsplit("if (!", 1)[1]
    )
    assert re.search(
        r"\(1LL \* static_cast<long long>\(fort_v\d+_new\)\)\) \+ \(\(-1LL\) \* static_cast<long long>\(fort_v\d+_old\)\)\) >= 0LL\)",
        condition,
    )
    text = (tmp_path / "prepared/sources/levels.f90").read_text()
    call = text[
        text.index("fort_status = fort_device_run(") : text.index("old = new")
    ]
    # Called with equal levels the entry does nothing and says so; the original statements run instead, with
    # the array they change taken by the host first.
    assert (
        call.index("fort_resident = fort_status /= FORT_SCOPE_DECLINED")
        < call.index("call resident_require(fort_status)")
        < call.index("if (.not. fort_resident) then")
        < call.index("fort_host = resident%active .and. ((n) >= (1))")
        < call.index("call resident%host_takes([")
        < call.index("u(i,j,new) = 0.25d0")
    )
    assert "publish" not in call


def test_a_condition_that_only_says_a_loop_is_too_short_is_no_condition(
    tmp_path,
):
    source = tmp_path / "levels.f90"
    source.write_text(
        LEVELS.replace(
            "u(i,j,new) = 0.25d0 * (u(i-1,j,old)",
            "u(i,j,old) = 0.25d0 * (u(i-1,j,old)",
        )
    )
    prepared = prepare(
        ResidentProject((source,), Selection(("levels::run",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    # In place the nest conflicts with itself whenever it has two iterations: that stays a rejection.
    assert summary["entries"] == 0
    assert "Cannot parallelize" in "".join(
        item["reason"] + "".join(item.get("inside", ()))
        for item in summary["rejected"]
    )


def test_a_condition_under_which_the_work_that_conflicts_never_runs_is_no_condition(
    tmp_path,
):
    source = tmp_path / "transposed.f90"
    source.write_text("""module transposed
integer :: n, m
contains
subroutine product(a, x, y, t)
real(8), intent(in) :: a(m, n), x(m)
real(8), intent(inout) :: y(m), t(n)
integer :: i, j
do i = 1, n
t(i) = 0
do j = 1, m
t(i) = t(i) + a(j, i) * x(j) * y(j)
enddo
do j = 1, m
y(j) = y(j) + a(j, i) * t(i)
enddo
enddo
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject((source,), Selection(("transposed::product",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    # Every iteration over i adds to all of y, which the next reads: they are independent only where the loops
    # over j have no iteration, that is where none of what conflicts runs. That is no entry that checks a
    # condition, but a rejection: the nest is the host's, and no part of it may run after the others, as each reads
    # what the other wrote. Of the loops over j that it runs, each tried on its own, the second is an entry; the
    # first sums in an order the source fixes.
    assert (summary["entries"], summary["nests"]) == (1, 1)
    (rejection,) = summary["rejected"]
    assert "Cannot parallelize" in rejection["reason"]
    text = (tmp_path / "prepared/sources/transposed.f90").read_text()
    assert (
        text.index("do i = 1, n")
        < text.index("t(i) = t(i) + a(j, i) * x(j) * y(j)")
        < text.index("fort_device_run(")
        < text.index("y(j) = y(j) + a(j, i) * t(i)")
    )


PRODUCTS = """module products
integer :: n
contains
subroutine product(a, x, y)
real(8), intent(in) :: a(n, n), y(n)
real(8), intent(inout) :: x(n)
integer :: i, j
do i = 1, n
do j = 1, n
x(i) = x(i) + a(j, i) * y(j)
enddo
enddo
end subroutine
end module
"""


def test_a_nest_one_of_whose_loops_sums_into_an_element_runs_the_other_in_parallel(
    tmp_path,
):
    def prepared(name, text):
        source = tmp_path / name / "products.f90"
        source.parent.mkdir()
        source.write_text(text)
        result = prepare(
            ResidentProject((source,), Selection(("products::product",))),
            tmp_path / name / "prepared",
            fortran=required_fortran(),
        )
        summary = result["selection"]
        return summary, [
            json.loads((Path(entry) / "compiler-report.json").read_text())[
                "execution_plan"
            ]
            for entry in result["entries"]
        ]

    # Each element of x sums over j: the loop over i is parallel, the one over j runs in each of its iterations.
    summary, (plan,) = prepared("rows", PRODUCTS)
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert (
        "region 0: 1 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 1"
        in plan
    )
    # With the loops the other way round it is the same nest: the loop over i is the parallel one wherever it
    # stands, and the host calls the entry once.
    summary, (plan,) = prepared(
        "columns",
        PRODUCTS.replace(
            "do i = 1, n\ndo j = 1, n", "do j = 1, n\ndo i = 1, n"
        ),
    )
    assert (
        summary["entries"],
        summary["nests"],
        len(summary.get("descended", [])),
    ) == (1, 1, 0)
    assert (
        "region 0: 1 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 1"
        in plan
    )


def test_an_entry_takes_an_assumed_shape_array_only_when_it_is_contiguous(
    tmp_path,
):
    source = tmp_path / "strides.f90"
    source.write_text("""module strides
integer :: n
contains
subroutine add(u, w)
real(8), intent(inout) :: u(:)
real(8), contiguous, intent(in) :: w(:)
integer :: i
do i = 1, n
u(i) = u(i) + w(i)
enddo
end subroutine
end module
""")
    prepare(
        ResidentProject(
            (source,), Selection(("strides::add",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    text = (tmp_path / "prepared/sources/strides.f90").read_text()
    # u may be every second element of its caller's array: bound by its first element and its extent, it
    # would be taken for the elements next to each other. The domain gives such a section no handle, and
    # the nest stays with the host.
    assert (
        "fort_handle_u=resident%bind_real64(u,lbound(u),.true., &\n          origin='strides::add::u',tolerant=.true.)"
        in text
    )
    assert (
        "fort_resident = resident%kept([fort_handle_u, fort_handle_w])\n"
        in text
    )
    call = text[text.index("fort_resident = resident%active") :]
    assert (
        call.index("call resident_require(fort_device_run(")
        < call.index("      else\n")
        < call.index(
            "if (fort_host) call resident%observe([ &\n              resident%held(w)])"
        )
        < call.index(
            "if (fort_host) call resident%host_takes([ &\n              resident%held(u)])"
        )
        < call.index("u(i) = u(i) + w(i)")
    )
    assert "publish" not in call


FRAMES = """module frames
integer :: n
type, abstract :: frame
  integer :: number = 0
contains
  procedure :: save => frame_save
  procedure(fill_interface), deferred :: fill
end type
abstract interface
  subroutine fill_interface(self, a)
    import :: frame
    class(frame), intent(inout) :: self
    real(8), contiguous, intent(in) :: a(:)
  end subroutine
end interface
type, extends(frame) :: plane
  real(8) :: kept = 0
contains
  procedure :: fill => plane_fill
end type
type(plane) :: planes(2)
type :: record
contains
  procedure :: save => record_save
  procedure :: fill => record_fill
end type
contains
subroutine step(a, due)
real(8), contiguous, intent(inout) :: a(:)
logical, intent(in) :: due
integer :: i
do i = 1, n
a(i) = a(i) + 1
enddo
call save_all(a, due)
end subroutine
subroutine save_all(a, due)
real(8), contiguous, intent(in) :: a(:)
logical, intent(in) :: due
integer :: i
do i = 1, size(planes)
call planes(i)%save(a, due)
enddo
end subroutine
subroutine frame_save(self, a, due)
class(frame), intent(inout) :: self
real(8), contiguous, intent(in) :: a(:)
logical, intent(in) :: due
if (due) then
self%number = self%number + 1
call self%fill(a)
end if
end subroutine
subroutine plane_fill(self, a)
class(plane), intent(inout) :: self
real(8), contiguous, intent(in) :: a(:)
self%kept = a(1)
end subroutine
subroutine record_save(self, a, due)
class(record), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
logical, intent(in) :: due
if (due) a(1) = 0
end subroutine
subroutine record_fill(self, a)
class(record), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
a(1) = 0
end subroutine
end module
"""


def test_a_call_through_a_type_bound_procedure_is_what_the_bound_procedures_are(
    tmp_path,
):
    source = tmp_path / "frames.f90"
    source.write_text(FRAMES)
    prepared = prepare(
        ResidentProject(
            (source,),
            Selection(
                ("frames::step", "frames::save_all", "frames::frame_save")
            ),
            follow=False,
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    # save is bound to a selected procedure: the calls through it hand nothing over, in every step. fill is
    # deferred; the one procedure an extending type binds under that name reads the array and is host code.
    # What an unrelated type binds under the same names, which would change the array, is not reached.
    (finding,) = prepared["audit"]
    assert (
        finding["procedure"],
        finding["text"],
        finding["calls"],
        finding["access"],
    ) == (
        "frames::frame_save",
        "CALL self % fill(a)",
        ["frames::plane_fill"],
        "arrays",
    )
    text = (tmp_path / "prepared/sources/frames.f90").read_text()
    save = text[
        text.index("subroutine frame_save") : text.index(
            "subroutine plane_fill"
        )
    ]
    # The array comes back where a frame is due and stays on the device: the bound procedure only reads it.
    assert (
        save.index("if (due) then")
        < save.index("call resident%observe([ &\n          resident%held(a)])")
        < save.index("call self%fill(a)")
    )
    assert "host_modify" not in text
    # The loop over the frames only hands the array on, to a selected procedure: nothing happens there. That
    # it names the list of frames, an array no entry keeps, is no use of an array that needs anything.
    assert (
        "resident"
        not in text[
            text.index("subroutine save_all") : text.index(
                "subroutine frame_save"
            )
        ]
    )


def test_a_call_through_a_component_is_bound_in_the_type_the_component_is_declared_with(
    tmp_path,
):
    source = tmp_path / "stores.f90"
    source.write_text("""module stores
type :: profile
  real(8) :: mean = 0
contains
  procedure :: save => profile_save
end type
type :: frame
contains
  procedure :: save => frame_save
end type
type :: store
  type(profile) :: profiles
end type
type :: output
  type(store) :: kept
end type
contains
subroutine step(self, a)
class(output), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = a(i) + 1
enddo
call self%kept%profiles%save(a)
end subroutine
subroutine profile_save(self, a)
class(profile), intent(inout) :: self
real(8), contiguous, intent(in) :: a(:)
self%mean = sum(a) / size(a)
end subroutine
subroutine frame_save(self, a)
class(frame), intent(inout) :: self
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 0
enddo
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject(
            (source,),
            Selection(("stores::step", "stores::frame_save")),
            follow=False,
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    # The object is two components deep in the dummy: its type is the one the declarations lead to, and the
    # procedure another type binds under the same name, which is selected and would change the array, is not
    # what the call may reach.
    (finding,) = prepared["audit"]
    assert (finding["text"], finding["calls"], finding["access"]) == (
        "CALL self % kept % profiles % save(a)",
        ["stores::profile_save"],
        "arrays",
    )
    assert (
        "host_modify"
        not in (tmp_path / "prepared/sources/stores.f90").read_text()
    )


def test_nests_left_to_the_host_together_get_their_arrays_only_where_one_of_them_runs(
    tmp_path,
):
    source = tmp_path / "lists.f90"
    source.write_text("""module lists
integer :: n, m
integer, allocatable :: counts(:)
contains
subroutine sweep(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, size(a)
a(i) = a(i) + b(i)
enddo
m = m + 1
do i = 2, n
a(i) = a(i-1) + 1
enddo
do i = 2, m
b(i) = b(i-1) + 1
enddo
m = m + 1
do i = 2, counts(1)
b(i) = b(i-1) + a(i)
enddo
end subroutine
end module
""")
    project = ResidentProject(
        sources=(source,), selection=Selection(("lists::sweep",))
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    text = Path(prepared["sources"][0]["resident"]).read_text()
    summary = prepared["selection"]
    assert [
        (item["first_line"], item["last_line"]) for item in summary["rejected"]
    ] == [(14, 19), (21, 23)]
    # Two nests that share a rejection share their access: nothing moves when neither has an iteration.
    assert (
        "fort_host = resident%active .and. ((n) >= (2) .or. (m) >= (2))\n"
        in text
    )
    # A bound that reads an array is not asked before the arrays are there: this nest always gets them.
    last = text[text.index("m = m + 1", text.index("b(i) = b(i-1) + 1")) :]
    assert "fort_host = resident%active\n" in last
    assert "counts(1)) >=" not in text


def test_a_procedure_whose_only_nest_is_rejected_still_gets_its_arrays(
    tmp_path,
):
    source = tmp_path / "apart.f90"
    source.write_text("""module apart
contains
subroutine scale(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 2 * a(i)
enddo
end subroutine
subroutine accumulate(b)
real(8), contiguous, intent(inout) :: b(:)
integer :: i
do i = 2, size(b)
b(i) = b(i-1) + b(i)
enddo
end subroutine
end module
""")
    project = ResidentProject(
        sources=(source,), selection=Selection(("apart::*",))
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    text = Path(prepared["sources"][0]["resident"]).read_text()
    # The array may be the one the other procedure's entry keeps on the device, whatever it is called here.
    nest = text[text.index("subroutine accumulate") :]
    assert (
        nest.index("fort_host = resident%active .and. ((SIZE(b)) >= (2))")
        < nest.index(
            "call resident%host_takes([ &\n          resident%held(b)])"
        )
        < nest.index("b(i) = b(i-1) + b(i)")
    )


def test_a_loop_around_calls_is_run_by_the_host_and_what_it_calls_is_followed(
    tmp_path,
):
    source = tmp_path / "reach.f90"
    source.write_text("""module reach
contains
subroutine scale(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 2 * a(i)
enddo
end subroutine
subroutine helper(a, k)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: k
a(k) = 0
call scale(a)
end subroutine
subroutine outer(a, steps)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: steps
integer :: i
do i = 1, steps
call helper(a, i)
enddo
end subroutine
subroutine twice(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, 2
call scale(a)
enddo
end subroutine
subroutine both(a, b)
real(8), contiguous, intent(inout) :: a(:), b(:)
integer :: i
do i = 1, 2
call scale(a)
call scale(b)
enddo
end subroutine
end module
""")
    project = ResidentProject(
        sources=(source,),
        selection=Selection(
            ("reach::scale", "reach::outer", "reach::twice", "reach::both")
        ),
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    text = Path(prepared["sources"][0]["resident"]).read_text()
    # The loop calls a host procedure that changes the array and then reaches an entry. The host runs the
    # loop as it is; the statement that changes the array has it for itself where it stands, in the procedure
    # that is followed, and the entry after it finds the array on the device again.
    assert prepared["followed"] == ["reach::helper"]
    outer = text[
        text.index("subroutine outer") : text.index("subroutine twice")
    ]
    assert "resident" not in outer
    assert "do i = 1, steps\ncall helper(a, i)\nenddo" in outer
    helper = text[
        text.index("subroutine helper") : text.index("subroutine outer")
    ]
    assert (
        helper.index(
            "call resident%host_takes([ &\n          resident%held(a)])"
        )
        < helper.index("a(k) = 0")
        < helper.index("call scale(a)")
    )
    assert "end_epoch" not in text
    # A loop that only hands arrays to a selected procedure needs nothing: the entries see to it.
    both = text[text.index("subroutine both") :]
    assert "resident" not in both
    assert "do i = 1, 2\ncall scale(a)\ncall scale(b)\nenddo" in both
    # One that repeats a single nest is that nest with one more loop, which runs inside each of its
    # iterations: an entry of its own.
    twice = text[text.index("subroutine twice") : text.index("subroutine both")]
    assert twice.count("call resident_require(fort_device_run(") == 1


STAGES = """module stages
integer :: n
contains
subroutine advance(a, b, rho, stage, dt)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in) :: b(:)
real(8), intent(in) :: rho(3), dt
integer, intent(in) :: stage
integer :: i
do i = 1, n
a(i) = a(i) + b(i) * rho(stage) * dt + rho(stage) * rho(1)
enddo
n = n + 0
do i = 1, n
if (b(i) > 0) a(i) = a(i) * rho(stage + 1)
enddo
n = n + 0
do i = 1, 3
a(i) = a(i) + rho(i) * rho(stage)
enddo
end subroutine
end module
"""


def test_an_element_that_is_one_value_for_the_entry_is_read_at_the_call(
    tmp_path,
):
    source = tmp_path / "stages.f90"
    source.write_text(STAGES)
    prepare(
        ResidentProject(
            (source,), Selection(("stages::advance",), minimum_nests=3)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    text = (tmp_path / "prepared/sources/stages.f90").read_text()
    first, second, third = text.split("n = n + 0\n")
    # The coefficients of a stage are two values for the whole nest. The call reads them, after asking for
    # the array's values in case an entry elsewhere keeps it on the device; the array itself is not bound.
    assert first.index(
        "call resident%observe([resident%held(rho)])"
    ) < first.index("resident%bind_real64(a,")
    assert (
        "          dt, &\n          rho(stage), &\n          rho(1), &\n          n))"
        in first
    )
    assert "bind_real64(rho," not in first
    # An element under a condition may not be reached, and one that changes with the loop is no single
    # value: these nests take the array.
    assert "bind_real64(rho," in second
    assert "rho(stage + 1), &" not in second
    assert "bind_real64(rho," in third
    assert "call resident%observe([resident%held(rho)])" not in third


def test_nests_that_share_an_entry_with_one_that_does_not_compile_are_entries_of_their_own(
    tmp_path,
):
    source = tmp_path / "three.f90"
    source.write_text("""module three
integer :: n
contains
subroutine all(a, b, c)
real(8), contiguous, intent(inout) :: a(:), b(:), c(:)
integer :: i
do i = 1, n
a(i) = a(i) + 1
enddo
do i = 2, n
b(i) = b(i-1) + a(i)
enddo
do i = 1, n
c(i) = 2 * c(i)
enddo
end subroutine
end module
""")
    prepared = prepare(
        ResidentProject((source,), Selection(("three::all",), minimum_nests=2)),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    # Next to each other the three nests are one entry at first. The second carries a dependence from one
    # iteration to the next, so the entry does not compile; the first and the third do on their own.
    assert (summary["entries"], summary["nests"]) == (2, 2)
    assert [
        (item["first_line"], item["last_line"])
        for item in summary.get("descended", [])
    ] == [(9, 17)]
    (rejection,) = summary["rejected"]
    assert (rejection["first_line"], rejection["last_line"]) == (12, 14)
    text = (tmp_path / "prepared/sources/three.f90").read_text()
    assert text.count("call resident_require(fort_device_run(") == 2
    middle = text[
        text.index("fort_host = resident%active .and. ((n) >= (2))") :
    ]
    assert (
        middle.index("resident%held(a)")
        < middle.index("host_takes")
        < middle.index("b(i) = b(i-1) + a(i)")
    )


GIVEN = """module sweeps
implicit none
abstract interface
subroutine ends(a)
real(8), contiguous, intent(inout) :: a(:)
end subroutine
end interface
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
call smooth(a, halo)
{more}end subroutine
subroutine smooth(a, boundary)
real(8), contiguous, intent(inout) :: a(:)
procedure(ends) :: boundary
call relax(a)
call boundary(a)
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i)
enddo
end subroutine
subroutine halo(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, 1
a(i) = a(i + 1)
enddo
end subroutine
subroutine fixed(a)
real(8), contiguous, intent(inout) :: a(:)
a(1) = 0
end subroutine
subroutine apply(a, work)
real(8), contiguous, intent(inout) :: a(:)
external :: work
call work(a, halo)
end subroutine
end module
"""


def test_a_call_through_a_dummy_procedure_is_what_the_calls_of_its_procedure_give_it(
    tmp_path,
):
    def findings(name, more):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "sweeps.f90").write_text(GIVEN.format(more=more))
        project = ResidentProject(
            (directory / "sweeps.f90",),
            Selection(
                (
                    "sweeps::step",
                    "sweeps::smooth",
                    "sweeps::relax",
                    "sweeps::halo",
                )
            ),
            follow=False,
        )
        return [
            (item["text"], item["calls"], item["access"])
            for item in prepare(
                project, directory / "prepared", fortran=required_fortran()
            )["audit"]
        ]

    # Every call of smooth gives it halo, a selected procedure: the call through the dummy hands the array on.
    assert findings("one", "") == []
    # Another call gives it a procedure that is host code: the array may end up there, or in an entry.
    assert findings("two", "call smooth(a, fixed)\n") == [
        ("CALL boundary(a)", ["sweeps::fixed", "sweeps::halo"], "leave")
    ]
    # smooth itself is given to a procedure, which may call it with anything.
    ((text, calls, _access),) = findings("handed", "call apply(a, smooth)\n")[
        -1:
    ]
    assert (text, calls) == (
        "CALL boundary(a)",
        ["$unresolved_procedure::sweeps::smooth::boundary"],
    )


WEIGHTED = """module sweeps
implicit none
contains
subroutine step(a, w)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in) :: w(:)
call smooth(a)
{more}end subroutine
subroutine smooth(a, w)
real(8), contiguous, intent(inout) :: a(:)
real(8), contiguous, intent(in), optional :: w(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i)
enddo
if (present(w)) then
do i = 2, size(a) - 1
a(i) = a(i) * w(i)
enddo
endif
end subroutine
end module
"""


def test_the_version_of_a_selected_procedure_without_its_optional_arguments_is_selected_too(
    tmp_path,
):
    def prepared(name, more):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "sweeps.f90").write_text(WEIGHTED.format(more=more))
        project = ResidentProject(
            (directory / "sweeps.f90",),
            Selection(("sweeps::step", "sweeps::smooth")),
        )
        result = prepare(
            project, directory / "prepared", fortran=required_fortran()
        )
        return result, (directory / "prepared/sources/sweeps.f90").read_text()

    # The call leaves the weights out and calls the version without them. The version is selected like the
    # procedure it is a copy of: its one nest is an entry, and nothing ends the stay on the device at the call.
    result, text = prepared("absent", "")
    assert [
        (record["callee"], record["version"])
        for record in result["helpers"]
        if "version" in record
    ] == [("sweeps::smooth", "smooth_fort_1")]
    assert "call smooth_fort_1(a)" in text
    assert result["audit"] == []
    assert "fort_device_run" in text[text.index("subroutine smooth_fort_1") :]
    assert "end_epoch" not in text
    summary = result["selection"]
    # The procedure itself reads the weights in a nest that runs only where they are there: an entry as well.
    assert (summary["nests"], summary["rejected"]) == (3, [])


FOLLOWED = """module sweeps
implicit none
integer :: kind_of_sweep = 1
real(8) :: total
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
call relax(a)
call sweep(a)
end subroutine
subroutine sweep(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: d
if (kind_of_sweep == 1) then
  do d = 1, 3
    call relax(a)
    call ends(a)
  end do
else
  call old(a)
end if
call report(d)
end subroutine
subroutine ends(a)
real(8), contiguous, intent(inout) :: a(:)
call relax(a)
end subroutine
subroutine old(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
total = 0
!$omp parallel do reduction(+: total)
do i = 1, size(a)
total = total + a(i)
enddo
!$omp end parallel do
a(1) = total
end subroutine
subroutine report(d)
integer, intent(in) :: d
print *, d
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i)
enddo
end subroutine
end module
"""


def test_what_selected_procedures_call_is_followed_and_given_access_where_it_stands(
    tmp_path,
):
    def prepared(name, **options):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "sweeps.f90").write_text(FOLLOWED)
        project = ResidentProject(
            (directory / "sweeps.f90",),
            Selection(("sweeps::step", "sweeps::relax")),
            **options,
        )
        return prepare(
            project, directory / "prepared", fortran=required_fortran()
        ), (directory / "prepared/sources/sweeps.f90").read_text()

    result, text = prepared("followed")
    # The procedure between the step and its work, with a loop and a branch around its calls, and what it
    # calls in turn. A procedure that has nothing to do with arrays is none of them.
    assert result["followed"] == [
        "sweeps::ends",
        "sweeps::old",
        "sweeps::sweep",
    ]
    # Nothing ends the stay on the device, at the call or in the loop over the directions: each statement of
    # the followed procedures that touches the array gets it where it stands, a loop nest like any other.
    assert "end_epoch" not in text
    assert [
        (finding["procedure"], finding["text"], finding["access"])
        for finding in result["audit"]
    ] == [
        (
            "sweeps::old",
            "!$omp parallel do reduction(+: total) DO i = 1, SIZE(a) total = total + a(i) END DO !$omp end parallel do",
            "arrays",
        ),
        ("sweeps::old", "a(1) = total", "arrays"),
    ]
    sweep = text[text.index("subroutine sweep") : text.index("subroutine ends")]
    assert "resident" not in sweep
    old = text[text.index("subroutine old") : text.index("subroutine report")]
    # The nest of the followed procedure stays on the host with the array brought to it. Its OpenMP
    # construct is whole inside the block, so the threads run the loop and not what asks the domain.
    assert (
        old.index("call resident%observe([ &\n          resident%held(a)])")
        < old.index("!$omp parallel do reduction(+: total)")
        < old.index("do i = 1, size(a)")
        < old.index("!$omp end parallel do")
        < old.index("end block")
    )
    assert "fort_device_run" not in old
    # Without following, the call is judged where it stands: it reaches an entry and host code, so the stay ends.
    result, text = prepared("judged", follow=False)
    assert result["followed"] == []
    assert [
        (finding["procedure"], finding["text"], finding["access"])
        for finding in result["audit"]
    ] == [("sweeps::step", "CALL sweep(a)", "leave")]
    assert "!$omp parallel do" in text


CALLED = """module sweeps
implicit none
real(8), allocatable :: weights(:)
real(8) :: total
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
call relax(a)
call clear(a(1:2))
call edge(a)
SERIAL
do i = 1, size(a)
a(i) = a(i) + weight(i)
enddo
END
end subroutine
subroutine clear(part)
real(8), intent(out) :: part(:)
part = 0
end subroutine
subroutine edge(a)
real(8), contiguous, intent(inout) :: a(:)
a(1) = a(1) + weight(1)
call relax(a)
end subroutine
real(8) function weight(i)
integer, intent(in) :: i
weight = weights(i)
end function
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + weights(i)
enddo
end subroutine
end module
"""


@pytest.mark.parametrize("threads", [False, True])
def test_a_procedure_that_a_loop_over_points_or_threads_call_is_not_followed(
    tmp_path, threads
):
    source = tmp_path / "sweeps.f90"
    source.write_text(
        CALLED.replace(
            "SERIAL", "!$omp parallel do" if threads else ""
        ).replace("END", "!$omp end parallel do" if threads else "")
    )
    project = ResidentProject(
        (source,), Selection(("sweeps::step", "sweeps::relax"))
    )
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    # weight is called for each element of a, in the second case by several threads where the host runs the
    # nest: its statements must not ask the domain, though edge calls it once as well. clear touches
    # nothing but what it is handed and reaches no entry; edge reaches one.
    assert result["followed"] == ["sweeps::clear", "sweeps::edge"]
    text = (tmp_path / "prepared/sources/sweeps.f90").read_text()
    weight = text[
        text.index("function weight") : text.index("subroutine relax")
    ]
    assert "resident" not in weight
    found = {
        (finding["procedure"], finding["text"]): (
            finding["arrays"],
            finding["access"],
        )
        for finding in result["audit"]
    }
    # The section is the host's for the call, which reaches no entry: nothing ends the stay on the device. The
    # procedure asks for what it is handed where its statements stand, and no array is held across the call:
    # the host takes it before the call.
    assert found["sweeps::step", "CALL clear(a(1 : 2))"] == (["a"], "arrays")
    assert "end_epoch" not in text
    call = text.index("call clear(a(1:2))")
    assert text.rindex("call resident%host_takes", 0, call) > text.rindex(
        "block", 0, call
    )
    assert "host_modify" not in text
    # The statement of the followed procedure gets its array and the one that the function it calls reads.
    assert found["sweeps::edge", "a(1) = a(1) + weight(1)"] == (
        ["a", "weights"],
        "arrays",
    )
    assert not any(procedure == "sweeps::weight" for procedure, _text in found)


def test_a_nest_of_a_followed_procedure_gets_its_arrays_once_around_all_its_loops(
    tmp_path,
):
    source = tmp_path / "planes.f90"
    source.write_text("""module planes
implicit none
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:,:)
call relax(a)
call carry(a)
end subroutine
subroutine carry(a)
real(8), contiguous, intent(inout) :: a(:,:)
integer :: i, k
do k = 2, size(a, 2)
do i = 1, size(a, 1)
a(i,k) = a(i,k) + a(i,k-1)
enddo
enddo
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:,:)
integer :: i, k
do k = 1, size(a, 2)
do i = 1, size(a, 1)
a(i,k) = 0.5d0 * a(i,k)
enddo
enddo
end subroutine
end module
""")
    project = ResidentProject(
        (source,), Selection(("planes::step", "planes::relax"))
    )
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    assert result["followed"] == ["planes::carry"]
    text = (tmp_path / "prepared/sources/planes.f90").read_text()
    carry = text[
        text.index("subroutine carry") : text.index("subroutine relax")
    ]
    # Each plane needs the one before it, which makes the outer loop no loop around nests that the host
    # would run with a block in each iteration: it works on the elements of the array like the inner one.
    assert carry.count("host_takes") == 1
    assert (
        carry.index("fort_host = resident%active .and. ((SIZE(a, 2)) >= (2))")
        < carry.index("host_takes")
        < carry.index("do k = 2, size(a, 2)")
        < carry.index("enddo\nenddo")
    )


def test_a_construct_of_a_followed_procedure_whose_loops_do_not_run_takes_no_array(
    tmp_path,
):
    source = tmp_path / "fills.f90"
    source.write_text("""module fills
implicit none
integer, allocatable :: cells(:)
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
a(i) = 0.5d0 * a(i)
enddo
call fill(a)
end subroutine
subroutine fill(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: l
!$omp parallel do private(l)
do l = 1, size(cells)
a(cells(l)) = a(cells(l) - 1)
enddo
!$omp end parallel do
!$omp parallel private(l)
!$omp do
do l = 1, size(cells)
a(cells(l)) = a(cells(l)) + 1
enddo
!$omp end do
!$omp single
a(1) = 0
!$omp end single
!$omp end parallel
end subroutine
end module
""")
    project = ResidentProject((source,), Selection(("fills::step",)))
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    assert result["followed"] == ["fills::fill"]
    text = (tmp_path / "prepared/sources/fills.f90").read_text()
    fill = text[text.index("subroutine fill") :]
    # The construct is its directives and one loop: where the list is empty, the array stays where it is.
    first, second = fill.split("!$omp end parallel do")
    assert (
        first.index(
            "fort_host = resident%active .and. ((SIZE(cells)) >= (1))\n"
        )
        < first.index("host_takes")
        < first.index("!$omp parallel do private(l)")
    )
    # A construct with a statement besides its loops always runs it.
    assert "fort_host = resident%active\n" in second
    assert "SIZE(cells)) >=" not in second


def test_a_loop_in_which_nothing_becomes_an_entry_is_host_code_as_a_whole(
    tmp_path,
):
    source = tmp_path / "strain.f90"
    source.write_text("""module strain
implicit none
contains
subroutine norms(u, v)
real(8), contiguous, intent(in) :: u(:,:)
real(8), contiguous, intent(inout) :: v(:,:)
real(8) :: a(2,2), s
integer :: i, j, ii, jj
do j = 2, size(u, 2) - 1
do i = 2, size(u, 1) - 1
a(1,1) = u(i+1,j) - u(i-1,j)
a(2,1) = u(i,j+1) - u(i,j-1)
a(1,2) = u(i+1,j+1) - u(i-1,j-1)
a(2,2) = u(i-1,j+1) - u(i+1,j-1)
s = 0
do jj = 1, 2
do ii = 1, 2
s = s + a(ii,jj)**2
end do
end do
if (s < 0) stop 'a negative norm'
v(i,j) = s
end do
end do
end subroutine
end module
""")
    project = ResidentProject(
        (source,), Selection(("strain::norms",), minimum_nests=0)
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    # The loops over the grid hold a nest of their own, over a table of four numbers. Were the host to run
    # them around it, every statement would ask the domain for its arrays at every point.
    summary = prepared["selection"]
    assert [
        (item["first_line"], item["last_line"], item["reason"])
        for item in summary["rejected"]
    ] == [(11, 26, "unsupported inline numerical statement: Stop_Stmt")]
    assert prepared["audit"] == []
    text = (tmp_path / "prepared/sources/strain.f90").read_text()
    # The STOP leaves the loops: the array they change is taken by the host before them, and nothing is to be
    # handed back after them.
    assert text.count("call resident%") == 2
    assert (
        text.index("call resident%observe([ &\n          resident%held(u)])")
        < text.index(
            "call resident%host_takes([ &\n          resident%held(v)])"
        )
        < text.index("do j = 2")
    )
    assert "publish" not in text


def test_a_branch_that_only_the_host_can_run_is_left_out_of_the_entry_and_guards_its_call(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text("""module walls
implicit none
real(8) :: viscosity = 1
integer :: model = 1
contains
subroutine fail(text)
character(*), intent(in) :: text
print *, text
stop 1
end subroutine
pure recursive subroutine gradient(g, depth)
real(8), intent(out) :: g
integer, intent(in) :: depth
g = depth
if (depth > 0) call gradient(g, depth - 1)
end subroutine
subroutine stress(u, v, rough)
real(8), contiguous, intent(in) :: u(:), rough(:)
real(8), contiguous, intent(inout) :: v(:)
real(8) :: g
integer :: i
do i = 1, size(u)
if (rough(i) > 0) then
v(i) = u(i) / rough(i)
else
if (viscosity <= 0) then
call fail('The wall needs a viscosity or a roughness.')
end if
if (model == 2) then
call gradient(g, 2)
v(i) = u(i) * viscosity + g
else if (model == 3) then
print *, 'model three'
v(i) = 0
else
v(i) = u(i) * viscosity
end if
end if
if (model < 0) stop 'no such model'
end do
end subroutine
subroutine checked(u, v)
real(8), contiguous, intent(in) :: u(:)
real(8), contiguous, intent(inout) :: v(:)
integer :: i
do i = 1, size(u)
if (u(i) < 0) call fail('A negative value.')
v(i) = sqrt(u(i))
end do
end subroutine
end module
""")
    project = ResidentProject(
        (source,),
        Selection(("walls::stress", "walls::checked"), minimum_nests=0),
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    summary = prepared["selection"]
    # A branch that the values of the grid decide stays where it is, and its nest with the host.
    assert [
        (item["procedure"], item["reason"]) for item in summary["rejected"]
    ] == [
        (
            "walls::checked",
            "inline numerical helper changes or keeps more than its own arguments and locals",
        )
    ]
    text = (tmp_path / "prepared/sources/walls.f90").read_text()
    stress = text[
        text.index("subroutine stress") : text.index("subroutine checked")
    ]
    # The call that stops the program, the procedure that calls itself and the output each stand in a
    # branch that scalars decide which the nest leaves alone: the entry is not called where one holds.
    order = [
        "fort_resident = resident%active .and. ((SIZE(u)) >= (1))",
        "if (fort_resident) fort_resident = .not. (viscosity <= 0)",
        "if (fort_resident) fort_resident = .not. (model == 2)",
        "if (fort_resident) fort_resident = .not. (model == 3)",
        "if (fort_resident) fort_resident = .not. (model < 0)",
        "fort_handle_rough=resident%bind_real64(",
        "call resident_require(fort_device_run(",
        # The statements the host runs then are the source's, which get what they need as host code.
        "call resident%host_takes([",
        "call fail('The wall needs a viscosity or a roughness.')",
        "call gradient(g, 2)",
        "print *, 'model three'",
        "if (model < 0) stop 'no such model'",
    ]
    assert [stress.index(item) for item in order] == sorted(
        stress.index(item) for item in order
    )


def test_nests_that_cannot_be_exported_are_tried_without_each_branch_that_scalars_decide(
    tmp_path,
):
    source = tmp_path / "laws.f90"
    source.write_text("""module laws
implicit none
integer :: model = 1
logical :: damped = .false.
contains
pure subroutine halved(v, u)
real(8), intent(out) :: v
real(8), intent(in) :: u
v = u
do while (v > 1)
v = v / 2
end do
end subroutine
subroutine apply(u, v)
real(8), contiguous, intent(in) :: u(:)
real(8), contiguous, intent(inout) :: v(:)
integer :: i
do i = 1, size(u)
if (damped) v(i) = 0.5d0 * v(i)
if (model == 2) then
call halved(v(i), u(i))
else
v(i) = v(i) + 2 * u(i)
end if
end do
end subroutine
end module
""")
    project = ResidentProject((source,), Selection(("laws::apply",)))
    prepared = prepare(
        project, tmp_path / "prepared", fortran=required_fortran()
    )
    assert prepared["selection"]["rejected"] == []
    text = (tmp_path / "prepared/sources/laws.f90").read_text()
    # The procedure that the second branch calls holds a loop no entry can take in, which nothing says
    # before the nest is looked at as a whole. The nest is an entry without that branch, and without it only.
    assert (
        "      if (fort_resident) fort_resident = .not. (model == 2)\n" in text
    )
    assert ".not. (damped)" not in text
    assert (
        text.index("call resident_require(fort_device_run(")
        < text.index("call resident%host_takes([")
        < text.index("call halved(v(i), u(i))")
    )
    assert "publish" not in text


def test_what_a_directive_makes_private_to_collapsed_loops_is_set_in_the_innermost_of_them(
    tmp_path,
):
    source = tmp_path / "sgs.f90"
    source.write_text("""module sgs
implicit none
integer :: tn = 8
contains
subroutine model(u, nu, n)
integer, intent(in) :: n
real(8), contiguous, intent(in) :: u(0:,0:)
real(8), contiguous, intent(inout) :: nu(:,:)
real(8) :: a(2,2), b(2,2), aa
integer :: i, j, bi, bj, ii, jj
!$omp parallel do private(a,b,aa,i,j,bi,bj,ii,jj) collapse(2)
do bj = 1, n, tn
do bi = 1, n, tn
do j = bj, min(bj+tn-1, n)
do i = bi, min(bi+tn-1, n)
a(1,1) = u(i+1,j) - u(i-1,j)
a(2,1) = u(i,j+1) - u(i,j-1)
a(1,2) = u(i+1,j+1) - u(i,j)
a(2,2) = u(i,j) - u(i-1,j-1)
do jj = 1, 2
  do ii = 1, 2
    b(ii,jj) = a(1,ii) * a(1,jj) + a(2,ii) * a(2,jj)
  end do
end do
aa = 0
do jj = 1, 2
  do ii = 1, 2
    aa = aa + a(ii,jj)**2
  end do
end do
nu(i,j) = sqrt(max(b(1,1) * b(2,2) - b(1,2)**2, 0d0) / max(aa, 1d-30))
end do
end do
end do
end do
!$omp end parallel do
end subroutine
end module
""")
    result = prepare(
        ResidentProject((source,), Selection(("sgs::model",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = result["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    # The loops over the tensors count their subscripts, so nothing says that they set every element that
    # the last statement reads, and the tensors are given values where an iteration starts. An iteration
    # is one of both loops over the grid: set between them, the values would make the inner loop wait for
    # the point before.
    entry = next((tmp_path / "prepared/extracted").glob("*.f90")).read_text()
    order = [
        "DO j = 1, n",
        "DO i = 1, n",
        "a(1,1) = 0",
        "b(2,2) = 0",
        "a(1, 1) = ",
    ]
    assert [entry.index(item) for item in order] == sorted(
        entry.index(item) for item in order
    )
    plan = json.loads(
        (Path(result["entries"][0]) / "compiler-report.json").read_text()
    )["execution_plan"]
    assert (
        "region 0: 2 mapped dimensions, parallel legality PROVEN\n  retained sequential loops: 0\n"
        in plan
    )


def test_only_a_loop_in_which_entries_run_is_entered(tmp_path):
    source = tmp_path / "passes.f90"
    source.write_text("""module passes
implicit none
real(8), allocatable :: w(:)
contains
subroutine step(a, n, s)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: n
real(8), intent(out) :: s
integer :: i
call relax(a)
call smooth(a, n)
call around(a, n)
s = 0
do i = 1, size(a)
s = 0.5d0 * s + at(i, a)
enddo
end subroutine
subroutine smooth(a, n)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: n
integer :: d, i
do d = 1, n
do i = 2, size(a)
a(i) = a(i) + a(i-1)
enddo
a(1) = a(size(a))
enddo
end subroutine
subroutine around(a, n)
real(8), contiguous, intent(inout) :: a(:)
integer, intent(in) :: n
integer :: d
do d = 1, n
a(1) = a(size(a))
call relax(a)
enddo
end subroutine
real(8) function at(i, a)
integer, intent(in) :: i
real(8), contiguous, intent(in) :: a(:)
at = a(i) * w(i)
end function
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + w(i)
enddo
end subroutine
end module
""")
    project = ResidentProject(
        (source,), Selection(("passes::step", "passes::relax"))
    )
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    text = (tmp_path / "prepared/sources/passes.f90").read_text()
    # The function is called for each element, with nothing in the loop that says so but what it does with
    # the variable it is handed. No entry runs in that loop, so it is one piece of host code: it gets its
    # arrays once, and the function, which a statement of its own would have asked the domain in, is not
    # followed.
    assert result["followed"] == ["passes::around", "passes::smooth"]
    assert (
        "resident"
        not in text[text.index("function at") : text.index("subroutine relax")]
    )
    step = text[text.index("subroutine step") : text.index("subroutine smooth")]
    assert step.count("resident%observe") == 2
    assert (
        step.index("fort_host = resident%active .and. ((SIZE(a)) >= (1))")
        < step.index("resident%held(w)])")
        < step.index("do i = 1, size(a)")
        < step.index("end block")
    )
    # Neither does one run in the loop of the followed procedure that goes around a nest and a statement.
    smooth = text[
        text.index("subroutine smooth") : text.index("subroutine around")
    ]
    assert smooth.count("host_takes") == 1
    assert (
        smooth.index("fort_host = resident%active .and. ((n) >= (1))")
        < smooth.index("host_takes")
        < smooth.index("do d = 1, n")
        < smooth.index("enddo\na(1) = a(size(a))\nenddo")
    )
    # A loop whose call comes to an entry is run by the host, and its statement has the array in between.
    around = text[
        text.index("subroutine around") : text.index("real(8) function at")
    ]
    assert (
        around.index("do d = 1, n")
        < around.index("host_takes")
        < around.index("a(1) = a(size(a))")
        < around.index("call relax(a)\nenddo")
    )
    assert "end_epoch" not in text
    assert [
        (finding["procedure"], finding["text"]) for finding in result["audit"]
    ] == [
        ("passes::around", "a(1) = a(SIZE(a))"),
        (
            "passes::smooth",
            "DO d = 1, n DO i = 2, SIZE(a) a(i) = a(i) + a(i - 1) END DO a(1) = a(SIZE(a)) END DO",
        ),
    ]


def test_moving_an_allocation_moves_what_is_kept_of_it_and_needs_no_values(
    tmp_path,
):
    source = tmp_path / "swaps.f90"
    source.write_text("""module swaps
implicit none
real(8), allocatable :: now(:), next(:)
contains
subroutine step()
integer :: i
do i = 2, size(now) - 1
next(i) = 0.5d0 * (now(i-1) + now(i+1))
enddo
call exchange(now, next)
end subroutine
subroutine exchange(a, b)
real(8), allocatable, intent(inout) :: a(:), b(:)
real(8), allocatable :: tmp(:)
call move_alloc(a, tmp)
call move_alloc(b, a)
call move_alloc(from=tmp, to=b)
end subroutine
end module
""")
    project = ResidentProject((source,), Selection(("swaps::step",)))
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    text = (tmp_path / "prepared/sources/swaps.f90").read_text()
    assert result["followed"] == ["swaps::exchange"]
    exchange = text[text.index("subroutine exchange") :]
    # The allocations change their names; the values on the device stay with the allocations. Only what
    # the receiving name held before would go, and that is asked where the statement stands.
    assert "host_modify" not in exchange
    assert "observe" not in exchange
    assert [
        (finding["text"], finding["arrays"]) for finding in result["audit"]
    ] == [
        ("CALL move_alloc(b, a)", ["a"]),
        ("CALL move_alloc(from = tmp, to = b)", ["b"]),
    ]
    assert exchange.index(
        "if (fort_host1) call resident%release(a)"
    ) < exchange.index("call move_alloc(b, a)")
    assert (
        "resident" not in exchange[: exchange.index("call move_alloc(a, tmp)")]
    )


def test_the_cases_of_a_select_construct_are_looked_at_each_for_itself(
    tmp_path,
):
    source = tmp_path / "kinds.f90"
    source.write_text("""module kinds
implicit none
integer :: mode = 0
real(8), allocatable :: w(:)
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + w(i)
enddo
select case (mode + 1)
case (1)
a(1) = a(2)
case (2)
print *, a(1)
case default
mode = 0
end select
end subroutine
end module
""")
    project = ResidentProject((source,), Selection(("kinds::step",)))
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    text = (tmp_path / "prepared/sources/kinds.f90").read_text()
    edge = text[text.index("select case (mode + 1)") :]
    # A case that touches nothing costs nothing: each statement has its array where it stands.
    assert [
        (finding["text"], finding["access"]) for finding in result["audit"]
    ] == [
        ("a(1) = a(2)", "arrays"),
        ("PRINT *, a(1)", "arrays"),
    ]
    assert (
        "resident"
        not in text[
            text.index("end block", text.index("fort_device_run")) : text.index(
                "case (1)"
            )
        ]
    )
    assert (
        edge.index("case (1)")
        < edge.index("host_takes")
        < edge.index("a(1) = a(2)")
        < edge.index("case (2)")
        < edge.index("resident%observe")
        < edge.index("print *, a(1)")
        < edge.index("case default")
    )
    assert "resident" not in edge[edge.index("case default") :]


def test_a_loop_through_a_table_or_through_the_fields_it_hands_on_is_run_by_the_host(
    tmp_path,
):
    source = tmp_path / "stages.f90"
    source.write_text("""module stages
implicit none
real(8), parameter :: alpha(3) = [0.5d0, 0.25d0, 0.25d0]
contains
subroutine march(fields)
real(8), contiguous, intent(inout) :: fields(:,:)
integer :: l, s
do l = 1, 3
do s = 1, size(fields, 2)
call start(fields(:, s), alpha(l))
call relax(fields(:, s))
enddo
enddo
end subroutine
subroutine start(a, weight)
real(8), contiguous, intent(inout) :: a(:)
real(8), intent(in) :: weight
a(1) = weight * a(2)
end subroutine
subroutine relax(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i)
enddo
end subroutine
end module
""")
    project = ResidentProject(
        (source,), Selection(("stages::march", "stages::relax"))
    )
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    text = (tmp_path / "prepared/sources/stages.f90").read_text()
    # The stages pick their coefficient from a table of three, and the inner loop picks the field that the
    # procedures get: neither works on points. Both are loops that the host runs around the entries in
    # relax, so what they call is followed and nothing ends the stay on the device.
    assert result["followed"] == ["stages::start"]
    assert "end_epoch" not in text
    # A field of several is handed on like an array: the call takes nothing for itself.
    assert (
        "resident"
        not in text[
            text.index("subroutine march") : text.index("subroutine start")
        ]
    )
    assert ("stages::start", "a(1) = weight * a(2)", "arrays") in [
        (finding["procedure"], finding["text"], finding["access"])
        for finding in result["audit"]
    ]
    assert not [
        finding for finding in result["audit"] if finding["access"] != "arrays"
    ]


def test_the_conditions_of_a_construct_do_not_take_what_its_branches_use(
    tmp_path,
):
    source = tmp_path / "sides.f90"
    source.write_text("""module sides
implicit none
integer, allocatable :: side(:)
contains
subroutine step(a)
real(8), contiguous, intent(inout) :: a(:)
integer :: i
do i = 2, size(a) - 1
a(i) = 0.5d0 * a(i) + side(1)
enddo
if (side(1) == 1) then
a(1) = a(2)
else if (side(2) == 2) then
a(1) = 0
else
print *, side(2)
end if
end subroutine
end module
""")
    project = ResidentProject((source,), Selection(("sides::step",)))
    prepare(project, tmp_path / "prepared", fortran=required_fortran())
    text = (tmp_path / "prepared/sources/sides.f90").read_text()
    rest = text[text.index("end block", text.index("fort_device_run")) :]
    # The conditions read the array of the sides, which comes up to date before the construct. The
    # statements of the branches stand between the conditions' lines; each keeps its own access.
    assert "publish" not in rest
    assert (
        rest.index("resident%held(side)])")
        < rest.index("if (side(1) == 1) then")
        < rest.index("host_takes")
        < rest.index("a(1) = a(2)")
        < rest.index("else if (side(2) == 2) then")
    )


def test_a_field_read_through_the_lists_of_a_table_is_brought_up_to_date(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text("""module walls
implicit none
type point
integer :: zk
real(8) :: ustar
end type
type list
type(point), pointer :: points(:) => null()
end type
type(point), allocatable, target :: lower(:), upper(:)
type(list) :: faces(2)
contains
subroutine fluxes()
integer :: k
do k = 1, size(lower)
lower(k)%ustar = 2 * lower(k)%ustar * lower(k)%zk
enddo
do k = 1, size(upper)
upper(k)%ustar = 3 * upper(k)%ustar
enddo
end subroutine
real(8) function mean() result(res)
integer :: i, k, n
res = 0
n = 0
if (.not. any(lower%zk == 1)) return
do i = 1, 2
do k = 1, size(faces(i)%points)
if (faces(i)%points(k)%zk == 1) then
res = res + faces(i)%points(k)%ustar
n = n + 1
endif
enddo
enddo
res = res / max(n, 1)
end function
end module
""")
    project = ResidentProject(
        (source,), Selection(("walls::fluxes", "walls::mean"))
    )
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    text = (tmp_path / "prepared/sources/walls.f90").read_text()
    summary = result["selection"]
    # The entries keep the friction velocity of each array of points on the device. The mean reaches the
    # same arrays through the pointers of a table, which no entry can bind: its loops stay on the host.
    assert [region["procedure"] for region in summary["rejected"]] == [
        "walls::mean"
    ]
    mean = text[text.index("function mean") :]
    # Each list of the table is asked for the two fields that the loops read, under whatever name an entry
    # bound them; nothing else comes back.
    assert "publish" not in mean
    one = "faces(fort_t1)%points"
    for field in ("ustar", "zk"):
        assert (
            f"if (size({one}) > 0) call resident%observe_field(c_loc({one}(lbound({one}, 1))%{field}), size({one}))"
            in mean
        )
    # So is the one field that a condition reads of all the elements of an array.
    assert mean.index(
        "if (size(lower) > 0) call resident%observe_field(c_loc(lower(lbound(lower, 1))%zk), size(lower))"
    ) < mean.index("any(lower%zk == 1)")
    nest = mean[mean.index("any(lower%zk == 1)") :]
    assert (
        nest.index("do fort_t1 = lbound(faces, 1), ubound(faces, 1)")
        < nest.index(f"if (associated({one})) then")
        < nest.index("observe_field")
        < nest.index("do i = 1, 2")
        < nest.rindex("end block")
    )


def test_a_field_of_every_element_of_the_lists_of_a_table_is_brought_up_to_date(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text("""module walls
implicit none
type point
integer :: zk
real(8) :: ustar
end type
type list
type(point), pointer :: points(:) => null()
end type
type(point), allocatable, target :: lower(:)
type(list) :: faces(2)
contains
subroutine fluxes()
integer :: k
do k = 1, size(lower)
lower(k)%ustar = 2 * lower(k)%ustar * lower(k)%zk
enddo
end subroutine
real(8) function mean() result(res)
integer :: i, n
res = 0
n = 0
do i = 1, 2
n = n + count(faces(i)%points%zk == 1)
res = res + sum(faces(i)%points%ustar, mask = (faces(i)%points%zk == 1))
enddo
res = res / max(n, 1)
end function
end module
""")
    project = ResidentProject(
        (source,), Selection(("walls::fluxes", "walls::mean"))
    )
    prepare(project, tmp_path / "prepared", fortran=required_fortran())
    mean = (tmp_path / "prepared/sources/walls.f90").read_text()
    mean = mean[mean.index("function mean") :]
    # The loop reads a field of every point of each list: each list of the table is asked for those fields, and
    # nothing else comes back.
    assert "publish" not in mean
    one = "faces(fort_t1)%points"
    for field in ("ustar", "zk"):
        assert (
            f"if (size({one}) > 0) call resident%observe_field(c_loc({one}(lbound({one}, 1))%{field}), size({one}))"
            in mean
        )


# An optional array that a nest reads only where an IF asks that it is there.
GHOSTS = """module ghosts
implicit none
integer :: kind_of_side = 1
contains
subroutine bound(a, side, inflow)
real(8), contiguous, intent(inout) :: a(0:,0:)
real(8), intent(in) :: side
real(8), contiguous, intent(in), optional :: inflow(0:)
integer :: j
if (present(inflow) .and. kind_of_side == 2) then
do j = 1, ubound(a, 2) - 1
a(0, j) = 2 * inflow(j) - a(1, j)
end do
else
do j = 1, ubound(a, 2) - 1
a(0, j) = 2 * side - a(1, j)
end do
end if
if (kind_of_side == 3) then
do j = 1, ubound(a, 2) - 1
a(0, j) = inflow(j)
end do
end if
end subroutine
end module
"""


def test_an_optional_array_is_an_entrys_where_an_if_around_the_nest_asks_that_it_is_present(
    tmp_path,
):
    source = tmp_path / "ghosts.f90"
    source.write_text(GHOSTS)
    result = prepare(
        ResidentProject((source,), Selection(("ghosts::bound",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = result["selection"]
    # The nest of the branch that asks is an entry that binds the array; the one that only trusts its caller stays.
    assert summary["nests"] == 2
    assert [item["reason"] for item in summary["rejected"]] == [
        "inline capture association is uncertain: argument::inflow"
    ]
    text = (tmp_path / "prepared/sources/ghosts.f90").read_text()
    assert (
        text.count("resident%bind_real64(inflow,lbound(inflow),.true., &") == 1
    )
