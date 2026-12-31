"""
A whole application is prepared for residency from a short description, without
a device.
"""

import json
import re
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.build import ENTRY_SOURCES
from compiler.resident.project import PreparedProject
from compiler.tests.entry_report_support import assert_gpu_entry_report
from compiler.tests.resident_application_support import (
    BOX,
    BOX_MAIN,
    BOX_MODULES,
    BOX_OPTIONS,
    BOX_SELECTION,
    UNITS,
    list_prepared_fortran,
    prepare_sources,
    read_compiler_report,
    read_entry_source,
    read_execution_plans,
    read_routine_text,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT


class PreparedBox(NamedTuple):
    """Where the box was prepared and what preparation found."""

    directory: Path
    project: PreparedProject


@pytest.fixture(scope="module", name="box")
def prepare_box(tmp_path_factory) -> PreparedBox:
    root = tmp_path_factory.mktemp("box")
    prepared, _ = prepare_sources(
        root,
        (*BOX_MODULES, BOX_MAIN),
        BOX_SELECTION,
        project_options=BOX_OPTIONS,
    )
    return PreparedBox(root / "prepared", prepared)


def test_box_is_prepared_from_its_description(box):
    directory, prepared = box
    assert json.loads((directory / "prepared.json").read_text()) == prepared
    assert prepared["selection"] == {"entries": 12, "nests": 16, "rejected": []}
    assert len(prepared["entries"]) == 12
    assert all(
        (Path(entry) / name).is_file()
        for entry in prepared["entries"]
        for name in ENTRY_SOURCES
    )

    # Four in the sources, and three that each of the three rewritten
    # accumulating loops brings.
    assert prepared["directives"] == 13

    # The one array assignment outside a loop, in store, was written as its
    # nest.
    assert [
        (Path(row["source"]).name, row["routine"], row.get("lowered"))
        for row in prepared["array_statements"]
    ] == [("stepper.f90", "stepper::store", True)]

    # Its selected routines hold nothing but nests.
    # The main program runs in the stay it enters, and its time loop hands the
    # field to a report that the host makes.
    # The report reads an element field of a module array, which an entry
    # writes.
    assert [
        (row["routine"], row["text"], row["access"], row["arrays"])
        for row in prepared["audit"]
    ] == [
        (
            "$program::box",
            "CALL report(step, u)",
            "arrays",
            ["u", "points%seen"],
        )
    ]

    sources = {Path(row["original"]).name: row for row in prepared["sources"]}
    assert list(sources) == [name + ".f90" for name in UNITS]

    # A source nothing touched is compiled from the original file; the others
    # from prepared copies.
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


def test_preparation_times_each_step(box):
    seconds = box.project["seconds"]
    assert list(seconds) == [
        "configure",
        "rewrite",
        "export",
        "compile",
        "host_access",
        "splice",
        "write",
    ]
    assert all(value >= 0 for value in seconds.values())
    assert seconds["compile"] > 0


def test_preparation_times_reach_before_other_steps(tmp_path):
    source = RESIDENT / "application/binding_pointer.f90"
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert list(result["seconds"])[:2] == ["reach", "configure"]


def test_preparation_reports_passes_in_public_order(box):
    report = json.loads((box.directory / "prepared.json").read_text())
    keys = list(report)
    assert keys[keys.index("audit") + 1 : keys.index("followed")] == [
        "inlined",
        "associations",
        "helpers",
        "section_operations",
        "array_statements",
        "reductions",
        "element_sums",
        "scattered_sums",
        "iteration_sums",
        "element_accumulators",
        "private_arrays",
        "gathered_lists",
        "strips",
        "automatic",
    ]
    for statement in report["array_statements"]:
        assert {"tag", "text", "arrays"}.isdisjoint(statement)
    for reduction in report["reductions"]:
        assert "tag" not in reduction


def test_box_packages_publish_each_scoped_entry_report(box):
    directory, prepared = box
    packages = json.loads((directory / "packages.json").read_text())
    entries = {
        item["directory"]: item["entry"]
        for package in packages
        for item in package["entries"]
    }
    assert set(entries) == set(prepared["entries"])
    for path, entry in entries.items():
        report = read_compiler_report(path)
        assert_gpu_entry_report(report)
        assert entry == report["scoped"]


def test_entries_are_called_while_resident_and_original_loops_run_otherwise(
    box,
):
    directory, _prepared = box
    stepper = (directory / "sources/stepper.f90").read_text()
    store = read_routine_text(stepper, "store")
    assert "subroutine store(a, b)" in store.splitlines()[0]

    # Where the nest has no iteration, the original statements have nothing to
    # do either.
    assert "fort_resident = resident%active .and. ((nz) >= (1))\n" in store

    # An array that cannot be kept as it is bound here leaves the nest to the
    # host as well.
    assert (
        "fort_resident = resident%kept([fort_handle_a, fort_handle_b])\n"
        in store
    )
    assert (
        "fort_handle_a=resident%bind_real64(a,lbound(a),.true., &\n          origin='stepper::store::a',tolerant=.true.)"
        in store
    )

    assert "call resident_require(fort_device_run(" in store

    # store is one array assignment in the source; the nest it stands for is
    # what the entry replaces.
    assert "a(1:nx,1:ny,1:nz) = b(1:nx,1:ny,1:nz)" not in store
    assert (
        store.index("      else\n")
        < store.index(
            "a(fort_arr1_1, fort_arr1_2, fort_arr1_3) = b(fort_arr1_1, "
        )
        < store.rindex("      endif\n")
    )

    # The selected routines run from one serial caller, so their directives
    # are gone; the precision is fixed.
    assert "!$omp" not in stepper
    assert "#ifdef" not in (directory / "sources/fields.f90").read_text()

    # The halo copies of a direction meet in a box of one cell.
    # Their entry was compiled for the other sizes and says when it was called
    # with that one; the original copies run then.
    boundaries = (directory / "sources/boundaries.f90").read_text()
    assert "fort_resident = fort_status /= FORT_SCOPE_DECLINED" in boundaries


def test_directives_in_source_place_epoch_and_host_reads(box):
    directory, _prepared = box
    main = (directory / "sources/main.f90").read_text()

    # The application states no budget: the domain takes what the device has
    # free.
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

    # One field of the source list is brought back through the domain's copy of
    # it.
    field = diagnostics.index(
        "if (size(points,kind=c_size_t) > 0) call resident%observe_field(c_loc(points(lbound(points, 1))%seen), size(points,kind=c_size_t))"
    )
    assert (
        observe
        < field
        < diagnostics.index("energy = energy + a(i,j,k)*a(i,j,k)")
    )

    # The energy loop was not selected: it stays host code and keeps no entry
    # call.
    report = read_routine_text(diagnostics, "report")
    assert "fort_device_run" not in report


def test_loops_that_only_accumulate_scalars_run_as_two_nests_and_host_fold(
    box,
):
    directory, prepared = box
    assert prepared["reductions"] == [
        {
            "routine": "sources::range",
            "line": 53,
            "variables": ["every", "lowest"],
            "source": str(BOX / "sources.f90"),
            "compiled": True,
        },
        {
            "routine": "diagnostics::summary",
            "line": 36,
            "variables": ["broken", "warm", "weight"],
            "source": str(BOX / "diagnostics.f90"),
            "compiled": True,
        },
        {
            "routine": "diagnostics::peak",
            "line": 59,
            "variables": ["peak"],
            "source": str(BOX / "diagnostics.f90"),
            "compiled": True,
        },
    ]

    # One entry stores the partial results of a short loop; another stores and
    # folds those of a long one.
    # Either way only the folded values come back to the host.
    diagnostics = (directory / "sources/diagnostics.f90").read_text()
    summary = read_routine_text(diagnostics, "summary")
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

    # A function's loop is rewritten the same way, with its result as the
    # accumulated scalar.
    peak = read_routine_text(diagnostics, "peak")
    assert "peak = max(peak, fort_red2_q1(fort_red2_slot))" in peak
    assert (
        "fort_red2_i1 = fort_red_ieee_value(peak, fort_red_negative_inf)"
        in peak
    )


def test_prepared_fortran_compiles_against_runtime_modules(box, tmp_path):
    _directory, prepared = box
    fortran = require_fortran()
    units = list_prepared_fortran(prepared)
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


PAIR = dedent("""\
    module pair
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
    """)


def prepare_pair(tmp_path, *, between="", inside="", **selection):
    """
    Prepare the module `pair` with its routine `both` selected.

    `between` is a line put between the first two nests of `both`, and `inside`
    one put inside its last nest.
    `selection` holds further options of the `Selection`.
    Returns what `prepare` returned and the text of the prepared source.
    """
    return prepare_sources(
        tmp_path,
        {"pair.f90": PAIR.format(between=between, inside=inside)},
        ("pair::both",),
        **selection,
    ).select_source("pair.f90")


def test_adjacent_nests_share_entry_and_rejected_nest_gets_its_arrays_first(
    tmp_path,
):
    # The assignment to n ends the group, so the loop-carried nest is compiled,
    # and rejected, on its own.
    prepared, text = prepare_pair(tmp_path)
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"]) == (1, 2)
    (rejection,) = summary["rejected"]
    assert "Cannot parallelize" in rejection["reason"]
    assert text.count("call resident_require(fort_device_run(") == 1

    # The loop-carried nest stays host code.
    # Where it runs at all, the array it reads is brought up to date, the one it
    # changes is handed to the host for as long as the nest takes; nothing else
    # moves.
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


def test_directive_between_two_nests_separates_their_entries_and_stays_in_place(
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


def test_nest_with_directive_inside_is_left_to_host(tmp_path):
    prepared, text = prepare_pair(tmp_path, inside="!$fort observe(a)")
    summary = prepared["selection"]

    # It is neither exported nor counted as a rejection: its own directive keeps
    # it coherent.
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


def test_rejected_nests_do_not_count_towards_minimum_coverage(tmp_path):
    with pytest.raises(
        ValueError, match="Entries cover 2 loop nests; at least 3 are required"
    ):
        prepare_pair(tmp_path / "floor", minimum_nests=3)


def test_description_that_cannot_be_followed_is_refused(tmp_path):

    with pytest.raises(ValueError, match="not project sources: .*other.f90"):
        prepare_sources(
            tmp_path,
            {"pair.f90": PAIR.format(between="", inside="")},
            ("pair::both",),
            project_options={
                "rewrites": {tmp_path / "other.f90": (str.lower,)}
            },
            output="rewrite",
        )


def test_edit_adds_directives_without_changing_original_sources(
    tmp_path,
):
    source = tmp_path / "pair.f90"
    stop = tmp_path / "stop.f90"
    inputs = {
        "pair.f90": PAIR.format(between="", inside=""),
        "stop.f90": dedent("""\
            module extra
            contains
            subroutine stop_here()
            end subroutine
            end module
            """),
    }

    def add_directives(texts):
        return {
            source: texts[source].replace(
                "n = size(a)",
                dedent("""\
                    !$fort observe(a, b)
                    n = size(a)"""),
            ),
            stop: texts[stop].replace(
                "end subroutine",
                dedent("""\
                    !$fort leave
                    end subroutine"""),
            ),
        }

    prepared, texts = prepare_sources(
        tmp_path,
        inputs,
        ("pair::both",),
        project_options={"edit": add_directives},
    )
    assert prepared["directives"] == 2
    assert (
        "fort_observed(2) = resident%bind(b, lbound(b), .true., origin='pair::b')"
        in texts["pair.f90"]
    )
    assert "call resident%end_epoch()" in texts["stop.f90"]
    assert [row["original"] for row in prepared["sources"]] == [
        str(source),
        str(stop),
    ]
    assert source.read_text() == inputs[source.name]
    assert stop.read_text() == inputs[stop.name]


@pytest.mark.parametrize("name", ["extra.f90", "sub/extra.f90"])
def test_edit_of_unknown_source_fails_before_export(tmp_path, name):
    with pytest.raises(ValueError, match="not a project source: .*extra.f90"):
        prepare_sources(
            tmp_path,
            {"pair.f90": PAIR.format(between="", inside="")},
            ("pair::both",),
            project_options={"edit": lambda texts: {name: ""}},
        )
    assert not (tmp_path / "prepared/extracted").exists()


AUDITED = dedent("""\
    module audited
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
    !$omp do
    do i = 1, n
    a(i) = 2*a(i)
    enddo
    !$omp end do
    end subroutine
    subroutine untouched(c)
    real(8), contiguous, intent(inout) :: c(:)
    c(1) = 0
    end subroutine
    end module
    """)


def list_audit_findings(tmp_path, routines, *, before=""):
    """
    Prepare the module `audited` and list the findings of its audit.

    `routines` are the selected ones, and `before` is a line put before the
    host statements of `step`.
    The OpenMP DO in `finish` keeps the audit at the call when only
    `step` is selected.
    """
    prepared, _ = prepare_sources(
        tmp_path,
        {"audited.f90": AUDITED.format(before=before)},
        routines,
    )
    return prepared["audit"]


def test_audit_reports_host_statements_that_touch_arrays_entry_binds(
    tmp_path,
):
    first, second = list_audit_findings(tmp_path, ("audited::step",))

    # The element copy reads a on the host right after an entry updated it on
    # the device.
    # No entry of this routine uses b, but b is a dummy argument: its array
    # may be one that an entry elsewhere keeps there.
    assert (
        first["routine"],
        first["arrays"],
        first["text"],
        first["access"],
    ) == (
        "audited::step",
        ["a", "b"],
        "b(1) = a(n)",
        "arrays",
    )

    # The array then goes to a routine that is not selected and so runs on the
    # host.
    assert (
        second["arrays"],
        second["calls"],
        second["text"],
        second["access"],
    ) == (
        ["a"],
        ["audited::finish"],
        "CALL finish(a)",
        "arrays",
    )

    # The line is that of the user's source.
    assert (
        Path(first["source"]).read_text().splitlines()[first["first_line"] - 1]
        == "b(1) = a(n)"
    )

    assert first["id"] != second["id"]

    text = (tmp_path / "prepared/sources/audited.f90").read_text()
    call = text[text.index("b(1) = a(n)") : text.index("n = n + 1")]
    call = call[call.index("end block") :]

    # finish takes its array INTENT(INOUT): the host takes it before the call,
    # and the device copy is stale.
    assert call.index("call resident%host_takes([ &") < call.index(
        "call finish(a)"
    )

    # Statements that name no array are not reported.
    # A selected routine without a nest of its own still answers for what it
    # does to the arrays it is handed: its callers hand them over as they are.
    everything = list_audit_findings(tmp_path / "all", ("audited::*",))
    assert not any("n = n + 1" in item["text"] for item in everything)
    assert [
        (item["text"], item["arrays"])
        for item in everything
        if item["routine"] == "audited::untouched"
    ] == [("c(1) = 0", ["c"])]


def test_wrapper_that_only_passes_arrays_on_counts_as_what_it_calls(tmp_path):
    wrapped = AUDITED.replace("call finish(a)", "call twice(a)").replace(
        "subroutine untouched(c)",
        dedent("""\
            subroutine twice(a)
            real(8), contiguous, intent(inout) :: a(:)
            call finish(a)
            !$omp barrier
            call finish(a)
            end subroutine
            subroutine untouched(c)"""),
    )

    def list_finding_texts(directory, routines, source):
        prepared, _ = prepare_sources(
            directory,
            {"audited.f90": source.format(before="")},
            routines,
        )
        return [item["text"] for item in prepared["audit"]]

    # The wrapper is host code, but everything it does with the array is done by
    # a selected routine.
    assert list_finding_texts(
        tmp_path / "selected", ("audited::step", "audited::finish"), wrapped
    ) == ["b(1) = a(n)"]

    # With finish on the host as well, the array ends up in host loops: the call
    # is reported.
    assert list_finding_texts(
        tmp_path / "host", ("audited::step",), wrapped
    ) == [
        "b(1) = a(n)",
        "CALL twice(a)",
    ]

    # A wrapper that also reads the array itself is no wrapper.
    reading = wrapped.replace(
        dedent("""\
            !$omp barrier
            call finish(a)"""),
        dedent("""\
            !$omp barrier
            n = int(a(1))"""),
    )
    assert list_finding_texts(
        tmp_path / "reading", ("audited::step", "audited::finish"), reading
    ) == [
        "b(1) = a(n)",
        "CALL twice(a)",
    ]

    # Passing a section hands over other storage than the array an entry binds:
    # that is a use here.
    section = AUDITED.replace("call finish(a)", "call finish(a(2:n))")
    assert list_finding_texts(
        tmp_path / "section", ("audited::step", "audited::finish"), section
    ) == [
        "b(1) = a(n)",
        "CALL finish(a(2 : n))",
    ]


def test_host_statements_get_their_access_generated(tmp_path):
    # With finish selected, only the copy needs Host access here.
    (finding,) = list_audit_findings(
        tmp_path / "report", ("audited::step", "audited::finish")
    )
    assert (finding["text"], finding["access"]) == ("b(1) = a(n)", "arrays")

    # The copy reads a and changes b: a is brought up to date and stays on the
    # device, b is taken by the host before the statement runs.
    # Whether the domain holds either is asked at that moment.
    text = (tmp_path / "report/prepared/sources/audited.f90").read_text()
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

    # A directive in front of the statement says the source sees to it: then
    # nothing is generated.
    assert (
        list_audit_findings(
            tmp_path / "directive",
            ("audited::step", "audited::finish"),
            before="!$fort observe(a)",
        )
        == []
    )
    assert (
        dedent("""\
            end block
            b(1) = a(n)
            call finish(a)
            n = n + 1
            """)
        in (tmp_path / "directive/prepared/sources/audited.f90").read_text()
    )


def test_array_assignment_whose_nest_does_not_compile_is_host_statement_it_was(
    tmp_path,
):
    text = dedent("""\
            module sums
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"sums.f90": text}, ("sums::step",), minimum_nests=2
    )
    copy, scaled = prepared["array_statements"]

    # Lines are those of the user's source, as in the audit.
    assert copy["lowered"]
    assert scaled["line"] == copy["line"] + 1

    # A 64-bit integer is not a type the entries take, so the second nest stays
    # on the host.
    assert scaled["lowered"] is False
    assert "wide" in scaled["reason"]

    # It is not listed as a rejected nest but as the statement, for the audit
    # too, and gets the statement's access: its one array is read and changed.
    assert prepared["selection"] == {"entries": 2, "nests": 2, "rejected": []}
    (finding,) = prepared["audit"]
    assert (finding["arrays"], finding["text"], finding["access"]) == (
        ["a"],
        "a = a * wide",
        "arrays",
    )
    text = prepared_texts["sums.f90"]
    nest = text.index("a(fort_arr2_1) = a(fort_arr2_1) * wide")
    assert text.rindex(
        "call resident%host_takes([ &\n          resident%held(a)])", 0, nest
    ) > text.rindex("fort_host = resident%active", 0, nest)


def test_array_assignment_that_stays_on_host_changes_array_its_dummy_is_associated_with(
    tmp_path,
):
    text = dedent("""\
            module scale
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"scale.f90": text}, ("scale::run", "scale::p")
    )
    (statement,) = prepared["array_statements"]
    assert statement["lowered"] is False

    # Called with u, which the entries keep on the device, the nest changes u:
    # the device hears of it, though no entry binds an array that p calls a.
    (finding,) = prepared["audit"]
    assert (finding["arrays"], finding["text"], finding["access"]) == (
        ["a", "b"],
        "a = b * 2",
        "arrays",
    )
    text = prepared_texts["scale.f90"]
    tail = text[text.index("subroutine p(a, b)") :]
    assert tail.index(
        "call resident%host_takes([ &\n          resident%held(a)])"
    ) < tail.index("a(fort_arr1_1) = b(")


def test_fields_of_array_of_derived_type_are_bound_through_domain(box):
    directory, _prepared = box
    text = (directory / "sources/sources.f90").read_text()
    sense = read_routine_text(text, "sense")
    assert "subroutine sense(a)" in sense.splitlines()[0]

    # Each field the nest uses is one resource; the one it writes is marked so,
    # and the array needs TARGET.
    assert (
        dedent("""\
            resident%bind_field(c_loc(points(lbound(points,1))%seen), &
                      int(storage_size(points)/8,c_size_t),size(points,kind=c_size_t),FORT_SCOPE_REAL64, &
                      .true.,origin='sources::sense::points%seen')""")
    ) in sense
    assert (
        "FORT_SCOPE_INTEGER32, &\n          .false.,origin='sources::sense::points%xi')"
        in sense
    )
    assert "TYPE(source), ALLOCATABLE, TARGET :: points(:)" in text

    # An empty list has no element whose fields could be bound, and leaves the
    # nest without an iteration; one that is not allocated has no size either.
    assert (
        dedent("""\
            fort_resident = resident%active .and. ((SIZE(points)) >= (1))
                  if (fort_resident) fort_resident = allocated(points)
                  if (fort_resident) fort_resident = size(points,kind=c_size_t) > 0
            """)
    ) in sense

    # Reading through indices needs no check; only the scatter in inject has
    # one.
    assert "fort_distinct" not in sense


def test_write_through_indices_is_checked_per_write_version_and_falls_back(
    box,
):
    directory, _prepared = box
    text = (directory / "sources/sources.f90").read_text()
    inject = read_routine_text(text, "inject")
    assert "subroutine inject(a)" in inject.splitlines()[0]
    check = inject.index(
        "if (any(fort_checked /= [resident%generation, resident%written(["
    )

    # The index fields are made current on the host, then every source must name
    # a cell of its own.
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

    # Sources that share a cell keep the original loop: the array it changes is
    # taken by the host and the fields it reads come up to date first; nothing
    # else moves.
    call = inject.index("call resident_require(fort_device_run(")
    take = inject.index("if (fort_host) call resident%host_takes([", call)
    assert (
        call
        < take
        < inject.index("a(points(q)%xi, points(q)%yj, points(q)%zk) = ", take)
    )
    assert "publish" not in inject


def test_call_into_host_code_that_reaches_entries_ends_stay_on_device(
    tmp_path,
):
    text = dedent("""\
            module mixed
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
            !$omp single
            call double(a)
            if (a(1) > 0) a(1) = 0
            !$omp end single
            end subroutine
            end module
            """)
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        {"mixed.f90": text},
        ("mixed::step", "mixed::double"),
    )

    # both is host code that touches the array itself and also calls a selected
    # routine with it: giving it the array would take it from the entry
    # inside.
    # The values come home before the call instead.
    (finding,) = prepared["audit"]
    assert (finding["text"], finding["access"]) == ("CALL both(a)", "leave")
    text = prepared_texts["mixed.f90"]
    step = text[
        text.index("subroutine step(a)") : text.index("subroutine double(a)")
    ]
    assert (
        step.index("call double(a)")
        < step.index("if (resident%active) call resident%end_epoch()")
        < step.index("call both(a)")
    )
    assert "host_modify" not in step


def test_generated_access_asks_whether_array_exists_and_knows_component_from_array(
    tmp_path,
):
    text = dedent("""\
            module sums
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"sums.f90": text}, ("sums::step",)
    )
    component, array = prepared["audit"]

    # ELMM has both: a module array and a component of a derived type with the
    # same name.
    assert (component["text"], component["arrays"]) == (
        "kept % total = a(1)",
        ["a"],
    )
    assert (array["text"], array["arrays"]) == (
        "n = n + INT(total(1))",
        ["total"],
    )

    # The array is allocated only in runs that use it; binding it otherwise
    # would stop the run.
    text = prepared_texts["sums.f90"]
    access = text[
        text.index("kept%total = a(1)") : text.index("n = n + int(total(1))")
    ]
    assert "logical :: fort_host, fort_host1\n" in access
    assert "fort_host1 = allocated(total)\n" in access
    assert "if (fort_host1) call resident%observe([ &\n" in access


def test_host_statements_that_shared_line_have_their_own_access(tmp_path):
    text = dedent("""\
            module pair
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"pair.f90": text}, ("pair::both",)
    )
    assert [item["text"] for item in prepared["audit"]] == [
        "a(1) = b(n)",
        "b(1) = a(n)",
    ]

    # The statements stand on lines of their own once the source is prepared,
    # and each has its own access.
    text = prepared_texts["pair.f90"]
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


MARCH = dedent("""\
    module march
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
    """)


def prepare_march(tmp_path, more=""):
    """
    Prepare the module `march` with its routine `run` selected.

    `more` is Fortran put after the loops of `run`.
    Returns what `prepare` returned and the text of the prepared source.
    """
    return prepare_sources(
        tmp_path, {"march.f90": MARCH.format(more=more)}, ("march::run",)
    ).select_source("march.f90")


def test_loop_that_repeats_one_nest_runs_inside_each_of_its_iterations(
    tmp_path,
):
    prepared, text = prepare_march(tmp_path)
    summary = prepared["selection"]

    # The steps are no parallel dimension of the nest: each one assigns the same
    # elements.
    # But an element takes nothing from another one's steps, so the elements are
    # parallel and each runs its steps: one entry, called once.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert summary.get("descended", []) == []
    (plan,) = read_execution_plans(prepared)
    assert (
        "region 0: 2 mapped loops, parallel legality PROVEN\n  sequential loops: 1"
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


def test_host_runs_sweep_through_planes_that_each_use_one_before(
    tmp_path,
):
    prepared, text = prepare_march(tmp_path, more=SWEEP)
    summary = prepared["selection"]

    # The planes cannot be computed side by side, and inside the sweep an
    # element would wait for its neighbours' steps.
    # Each plane on its own is parallel in both directions: the host walks
    # through them.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        2,
        2,
        [],
    )

    # Next to each other the two loops are one entry at first; it does not
    # compile, and each is looked at on its own.
    assert [
        (item["first_line"], item["last_line"])
        for item in summary.get("descended", [])
    ] == [(9, 22), (16, 22)]
    assert [
        "sequential loops: 1" in plan for plan in read_execution_plans(prepared)
    ] == [True, False]

    sweep = text[text.index("do step = 2, steps") :]
    assert sweep.index("call resident_require(fort_device_run(") < sweep.index(
        "\nenddo\n"
    )


def test_loop_is_rejected_as_whole_when_nothing_inside_it_compiles(
    tmp_path,
):
    # The plane depends on the row before as well: neither the sweep nor what it
    # holds can be an entry.
    # The host gets the arrays once for the whole loop, not once per plane.
    prepared, text = prepare_march(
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
    assert (whole["first_line"], whole["last_line"]) == (16, 22)

    # It stands for its part of the loop the host runs, as the user's lines say.
    assert [
        (Path(span["source"]).name, span["first_line"], span["last_line"])
        for span in whole["alternative_of"]
    ] == [("march.f90", 9, 22)]
    assert len(whole["inside"]) >= 1
    assert all("Cannot parallelize" in reason for reason in whole["inside"])
    assert [
        (item["first_line"], item["last_line"])
        for item in summary.get("descended", [])
    ] == [(9, 22)]
    assert text.count("call resident_require(fort_device_run(") == 1


def test_scalar_only_branch_reads_is_read_at_call_when_it_is_always_there(
    tmp_path,
):
    # Only a branch of the nest divides by rate.
    # Read at the call, the scalar may be undefined where no iteration takes the
    # branch, but a variable that is always there can be loaded all the same:
    # nothing uses the value.
    # That holds for a local, wherever it is assigned, and for a module
    # variable.
    plain = MARCH.format(more="")
    module_scalar = (
        plain.replace("real(8) :: rate\n", "")
        .replace("rate = 0.1d0\n", "")
        .replace(
            "integer :: n, steps\n", "integer :: n, steps\nreal(8) :: rate\n"
        )
    )

    def list_rejection_reasons(name, text):
        directory = tmp_path / name
        prepared, _ = prepare_sources(
            directory, {"march.f90": text}, ("march::run",)
        )
        return [
            reason
            for item in prepared["selection"]["rejected"]
            for reason in item["inside"]
        ]

    assert list_rejection_reasons("local", plain) == []
    assert (
        list_rejection_reasons(
            "branch", plain.replace("rate = 0.1d0", "if (n > 3) rate = 0.1d0")
        )
        == []
    )
    assert list_rejection_reasons("module", module_scalar) == []

    # An allocatable scalar may not be there at all: it is read only where the
    # original statements read it.
    assert list_rejection_reasons(
        "allocatable",
        module_scalar.replace(
            "real(8) :: rate", "real(8), allocatable :: rate"
        ),
    ) == [
        "Resident GPU entry contains native-only regions: CUDA value capture would evaluate a protected scalar"
    ]


LEVELS = dedent("""\
    module levels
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
    """)


def test_nest_that_is_independent_for_some_values_of_its_scalars_checks_them_when_it_is_called(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"levels.f90": LEVELS}, ("levels::run",)
    )
    summary = prepared["selection"]

    # The nest reads one level of the array and writes another: independent
    # unless the two are the same.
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

    # Called with equal levels the entry does nothing and says so; the original
    # statements run instead, with the array they change taken by the host
    # first.
    text = prepared_texts["levels.f90"]
    call = text[
        text.index("fort_status = fort_device_run(") : text.index("old = new")
    ]
    assert (
        call.index("fort_resident = fort_status /= FORT_SCOPE_DECLINED")
        < call.index("call resident_require(fort_status)")
        < call.index("if (.not. fort_resident) then")
        < call.index("fort_host = resident%active .and. ((n) >= (1))")
        < call.index("call resident%host_takes([")
        < call.index("u(i,j,new) = 0.25d0")
    )
    assert "publish" not in call


def test_condition_that_only_says_loop_is_too_short_is_no_condition(
    tmp_path,
):
    text = LEVELS.replace(
        "u(i,j,new) = 0.25d0 * (u(i-1,j,old)",
        "u(i,j,old) = 0.25d0 * (u(i-1,j,old)",
    )
    prepared, _ = prepare_sources(
        tmp_path, {"levels.f90": text}, ("levels::run",)
    )
    summary = prepared["selection"]

    # In place the nest conflicts with itself whenever it has two iterations:
    # that stays a rejection.
    assert summary["entries"] == 0
    assert "Cannot parallelize" in "".join(
        item["reason"] + "".join(item.get("inside", ()))
        for item in summary["rejected"]
    )


def test_condition_under_which_work_that_conflicts_never_runs_is_no_condition(
    tmp_path,
):
    text = dedent("""\
            module transposed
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"transposed.f90": text}, ("transposed::product",)
    )
    summary = prepared["selection"]

    # Every iteration over i adds to all of y, which the next reads: they are
    # independent only where the loops over j have no iteration, that is where
    # none of what conflicts runs.
    # That is no entry that checks a condition, but a rejection: the nest is the
    # host's, and no part of it may run after the others, as each reads what the
    # other wrote.
    # Of the loops over j that it runs, each tried on its own, the second is an
    # entry; the first sums in an order the source fixes.
    assert (summary["entries"], summary["nests"]) == (1, 1)
    (rejection,) = summary["rejected"]
    assert "Cannot parallelize" in rejection["reason"]
    text = prepared_texts["transposed.f90"]
    assert (
        text.index("do i = 1, n")
        < text.index("t(i) = t(i) + a(j, i) * x(j) * y(j)")
        < text.index("fort_device_run(")
        < text.index("y(j) = y(j) + a(j, i) * t(i)")
    )


PRODUCTS = dedent("""\
    module products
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
    """)


def test_nest_one_of_whose_loops_sums_into_element_runs_other_in_parallel(
    tmp_path,
):
    def prepare_products(name, text):
        result, _ = prepare_sources(
            tmp_path / name, {"products.f90": text}, ("products::product",)
        )
        return result

    # Each element of x sums over j: the loop over i is parallel, the one over j
    # runs in each of its iterations.
    result = prepare_products("rows", PRODUCTS)
    summary = result["selection"]
    (plan,) = read_execution_plans(result)
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert (
        "region 0: 1 mapped loops, parallel legality PROVEN\n  sequential loops: 1"
        in plan
    )

    # With the loops the other way round it is the same nest: the loop over i is
    # the parallel one wherever it stands, and the host calls the entry once.
    result = prepare_products(
        "columns",
        PRODUCTS.replace(
            "do i = 1, n\ndo j = 1, n", "do j = 1, n\ndo i = 1, n"
        ),
    )
    summary = result["selection"]
    (plan,) = read_execution_plans(result)
    assert (
        summary["entries"],
        summary["nests"],
        len(summary.get("descended", [])),
    ) == (1, 1, 0)
    assert (
        "region 0: 1 mapped loops, parallel legality PROVEN\n  sequential loops: 1"
        in plan
    )


def test_entry_takes_assumed_shape_array_only_when_it_is_contiguous(
    tmp_path,
):
    text = dedent("""\
            module strides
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
    _, prepared_texts = prepare_sources(
        tmp_path, {"strides.f90": text}, ("strides::add",), minimum_nests=1
    )
    text = prepared_texts["strides.f90"]

    # u may be every second element of its caller's array: bound by its first
    # element and its extent, it would be taken for the elements next to each
    # other.
    # The domain gives such a section no handle, and the nest stays with the
    # host.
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


def test_type_bound_call_takes_host_access_from_reachable_bindings(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/frames.f90",),
        ("frames::step", "frames::save_all", "frames::frame_save"),
    )

    # The unrelated record also binds both names and writes a.
    # Neither Receiver can be one.
    (call,) = prepared["audit"]
    assert (call["text"], call["calls"]) == (
        "CALL self % fill(a)",
        ["frames::plane_fill"],
    )
    text = prepared_texts["frames.f90"]
    assert "resident%observe" in read_routine_text(text, "frame_save")
    for routine in ("frame_save", "save_all"):
        assert "resident%host_takes" not in read_routine_text(text, routine)


@pytest.mark.parametrize(
    ("argument", "writer_dummy", "writes"),
    [("a", "other", True), ("a=a", "a", True), ("a=a", "other", False)],
)
def test_binding_keyword_controls_host_access(
    tmp_path, argument, writer_dummy, writes
):
    # A name that SELECT TYPE binds does not narrow the bindings.
    source = (
        (RESIDENT / "application/frames.f90")
        .read_text()
        .replace(
            "call self%fill(a)",
            dedent(f"""\
                select type (one => self)
                class default
                call one%fill({argument})
                end select"""),
        )
    )
    writer = read_routine_text(source, "record_fill")
    source = source.replace(writer, re.sub(r"\ba\b", writer_dummy, writer))
    prepared, texts = prepare_sources(
        tmp_path,
        {"frames.f90": source},
        ("frames::step", "frames::save_all", "frames::frame_save"),
    )
    (call,) = prepared["audit"]
    caller = read_routine_text(texts["frames.f90"], "frame_save")
    if writes:
        assert call["calls"] == ["frames::plane_fill", "frames::record_fill"]
        assert "resident%host_takes" in caller
    else:
        assert call["calls"] == ["frames::plane_fill"]
        assert "resident%observe" in caller
        assert "resident%host_takes" not in caller


def test_call_through_component_runs_binding_of_its_type(tmp_path):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/stores.f90",),
        ("stores::step", "stores::frame_save"),
    )

    (finding,) = prepared["audit"]
    assert (finding["text"], finding["calls"]) == (
        "CALL self % kept % profiles % save(a)",
        ["stores::profile_save"],
    )
    step = read_routine_text(prepared_texts["stores.f90"], "step")
    assert "resident%observe" in step
    assert "resident%end_epoch()" not in step


def test_call_through_polymorphic_component_includes_overriding_entry(
    tmp_path,
):
    source = (RESIDENT / "application/stores.f90").read_text()
    for old, new in (
        ("type :: frame\n", "type, extends(profile) :: frame\n"),
        ("type(profile) :: profiles", "class(profile), pointer :: profiles"),
        (
            "real(8), contiguous, intent(in) :: a(:)",
            "real(8), contiguous, intent(inout) :: a(:)",
        ),
    ):
        assert source.count(old) == 1
        source = source.replace(old, new)
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        {"stores.f90": source},
        ("stores::step", "stores::frame_save"),
    )

    # The override runs an Entry and writes the array, so publication alone
    # would leave it active.
    (finding,) = prepared["audit"]
    assert (finding["calls"], finding["access"]) == (
        ["stores::frame_save", "stores::profile_save"],
        "leave",
    )
    assert "resident%end_epoch()" in read_routine_text(
        prepared_texts["stores.f90"], "step"
    )


@pytest.mark.parametrize(
    ("bound", "comparison"),
    [
        ("pick()", ""),
        ("pick(2)", ""),
        ("draw(2)", ""),
        ("draw()", ""),
        ("n", " .and. ((n) >= (1))"),
        ("storage_size(box())", " .and. ((STORAGE_SIZE(box())) >= (1))"),
    ],
)
def test_host_access_does_not_repeat_function_call_in_loop_bound(
    tmp_path, bound, comparison
):
    dummy = "base" if bound == "pick(2)" else ""
    source = dedent(f"""\
            module work
            implicit none
            type box
              integer :: value = 0
            end type
            contains
            integer function pick({dummy})
            integer :: base
            real(8) :: r
            call random_number(r)
            pick = 2 + int(4 * r)
            end function

            subroutine scale(u, n)
            integer, intent(in) :: n
            real(8), intent(inout) :: u(0:n)
            integer :: i
            integer, external :: draw
            do i = 1, {bound}
              u(i) = 2 * u(i-1)
            end do
            end subroutine
            end module
            """)
    _, texts = prepare_sources(
        tmp_path,
        {"work.f90": source, "host_bound.f90": RESIDENT / "host_bound.f90"},
        ("work::scale",),
    )
    text = texts["work.f90"]
    scale = read_routine_text(text, "scale")
    if bound.startswith("draw("):
        assert "call resident%publish()" in scale
    else:
        assert f"fort_host = resident%active{comparison}\n" in scale
    assert f"do i = 1, {bound}" in scale
    if bound.startswith(("pick(", "draw(")):
        assert scale.count(bound) == 1


def test_nests_left_to_host_together_get_their_arrays_only_where_one_of_them_runs(
    tmp_path,
):
    text = dedent("""\
            module lists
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"lists.f90": text}, ("lists::sweep",)
    )
    text = prepared_texts["lists.f90"]
    summary = prepared["selection"]
    assert [
        (item["first_line"], item["last_line"]) for item in summary["rejected"]
    ] == [(12, 17), (19, 21)]

    # Two nests that share a rejection share their access: nothing moves when
    # neither has an iteration.
    assert (
        "fort_host = resident%active .and. ((n) >= (2) .or. (m) >= (2))\n"
        in text
    )

    # A bound that reads an array is not asked before the arrays are there: this
    # nest always gets them.
    last = text[text.index("m = m + 1", text.index("b(i) = b(i-1) + 1")) :]
    assert "fort_host = resident%active\n" in last
    assert "counts(1)) >=" not in text


def test_routine_gets_arrays_even_if_only_nest_is_rejected(
    tmp_path,
):
    text = dedent("""\
            module apart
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"apart.f90": text}, ("apart::*",)
    )
    text = prepared_texts["apart.f90"]

    # The array may be the one the other routine's entry keeps on the device,
    # whatever it is called here.
    nest = text[text.index("subroutine accumulate") :]
    assert (
        nest.index("fort_host = resident%active .and. ((SIZE(b)) >= (2))")
        < nest.index(
            "call resident%host_takes([ &\n          resident%held(b)])"
        )
        < nest.index("b(i) = b(i-1) + b(i)")
    )


def test_loop_around_calls_is_run_by_host_and_what_it_calls_is_followed(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/reach.f90",),
        ("reach::scale", "reach::outer", "reach::twice", "reach::both"),
    )
    text = prepared_texts["reach.f90"]

    # The loop calls a host routine that changes the array and then reaches an
    # entry.
    # The host runs the loop as it is; the statement that changes the array has
    # it for itself where it stands, in the routine that is followed, and the
    # entry after it finds the array on the device again.
    assert prepared["followed"] == ["reach::helper"]
    outer = text[
        text.index("subroutine outer") : text.index("subroutine twice")
    ]
    assert "resident" not in outer
    assert (
        dedent("""\
            do i = 1, steps
            call helper(a, i)
            enddo""")
        in outer
    )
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

    # A loop that only hands arrays to a selected routine needs nothing: the
    # entries see to it.
    both = text[text.index("subroutine both") :]
    assert "resident" not in both
    assert (
        dedent("""\
            do i = 1, 2
            call scale(a)
            call scale(b)
            enddo""")
        in both
    )

    # One that repeats a single nest is that nest with one more loop, which runs
    # inside each of its iterations: an entry of its own.
    twice = text[text.index("subroutine twice") : text.index("subroutine both")]
    assert twice.count("call resident_require(fort_device_run(") == 1


STAGES = dedent("""\
    module stages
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
    """)


def test_element_that_is_one_value_for_entry_is_read_at_call(
    tmp_path,
):
    _, prepared_texts = prepare_sources(
        tmp_path, {"stages.f90": STAGES}, ("stages::advance",), minimum_nests=3
    )
    text = prepared_texts["stages.f90"]
    first, second, third = text.split("n = n + 0\n")

    # The coefficients of a stage are two values for the whole nest.
    # The call reads them, after asking for the array's values in case an entry
    # elsewhere keeps it on the device; the array itself is not bound.
    assert first.index(
        "call resident%observe([resident%held(rho)])"
    ) < first.index("resident%bind_real64(a,")
    assert (
        """\
          dt, &
          rho(stage), &
          rho(1), &
          n))"""
        in first
    )
    assert "bind_real64(rho," not in first

    # An element under a condition may not be reached, and one that changes with
    # the loop is no single value: these nests take the array.
    assert "bind_real64(rho," in second
    assert "rho(stage + 1), &" not in second
    assert "bind_real64(rho," in third
    assert "call resident%observe([resident%held(rho)])" not in third


def test_nests_that_share_entry_with_one_that_does_not_compile_are_entries_of_their_own(
    tmp_path,
):
    text = dedent("""\
            module three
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"three.f90": text}, ("three::all",), minimum_nests=2
    )
    summary = prepared["selection"]

    # Next to each other the three nests are one entry at first.
    # The second carries a dependence from one iteration to the next, so the
    # entry does not compile; the first and the third do on their own.
    assert (summary["entries"], summary["nests"]) == (2, 2)
    assert [
        (item["first_line"], item["last_line"])
        for item in summary.get("descended", [])
    ] == [(7, 15)]
    (rejection,) = summary["rejected"]
    assert (rejection["first_line"], rejection["last_line"]) == (10, 12)

    text = prepared_texts["three.f90"]
    assert text.count("call resident_require(fort_device_run(") == 2
    middle = text[
        text.index("fort_host = resident%active .and. ((n) >= (2))") :
    ]
    assert (
        middle.index("resident%held(a)")
        < middle.index("host_takes")
        < middle.index("b(i) = b(i-1) + a(i)")
    )


GIVEN = dedent("""\
    module sweeps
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
    {boundary}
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
    pure subroutine fixed(a)
    real(8), contiguous, intent(inout) :: a(:)
    a(1) = 0
    end subroutine
    subroutine apply(a, work)
    real(8), contiguous, intent(inout) :: a(:)
    external :: work
    call work(a, halo)
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "boundary",
    [
        "procedure(ends) :: boundary",
        dedent("""\
            interface
            subroutine boundary(a)
            real(8), contiguous, intent(inout) :: a(:)
            end subroutine
            end interface"""),
    ],
    ids=["routine", "interface body"],
)
def test_call_through_dummy_argument_tracks_routines_passed_by_callers(
    tmp_path, boundary
):
    class Finding(NamedTuple):
        text: str
        calls: list[str]
        access: str

    def list_findings(name, more):
        directory = tmp_path / name
        prepared, _ = prepare_sources(
            directory,
            {"sweeps.f90": GIVEN.format(more=more, boundary=boundary)},
            (
                "sweeps::step",
                "sweeps::smooth",
                "sweeps::relax",
                "sweeps::halo",
            ),
        )
        return [
            Finding(item["text"], item["calls"], item["access"])
            for item in prepared["audit"]
        ]

    # Even where callers name a routine, another can use a pointer.
    opaque = Finding(
        "CALL boundary(a)", ["$unresolved", "sweeps::halo"], "leave"
    )
    assert list_findings("one", "") == [opaque]
    assert list_findings("two", "call smooth(a, fixed)\n") == [
        Finding(
            "CALL boundary(a)",
            ["$unresolved", "sweeps::fixed", "sweeps::halo"],
            "leave",
        )
    ]

    # Calling apply here makes it a Followed routine.
    # Both callbacks now have Host access where they run.
    assert list_findings("handed", "call apply(a, smooth)\n") == [
        Finding("CALL boundary(a)", ["$unresolved", "sweeps::halo"], "publish"),
        Finding(
            "CALL work(a, halo)", ["$unresolved", "sweeps::smooth"], "publish"
        ),
    ]


WEIGHTED = dedent("""\
    module sweeps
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
    """)


def test_pruned_copy_of_selected_routine_is_also_selected(
    tmp_path,
):
    def prepare_weighted(name, more):
        directory = tmp_path / name
        return prepare_sources(
            directory,
            {"sweeps.f90": WEIGHTED.format(more=more)},
            ("sweeps::step", "sweeps::smooth"),
        ).select_source("sweeps.f90")

    # The call leaves the weights out and calls the version without them.
    # The version is selected like the routine it is a copy of: its one nest
    # is an entry, and nothing ends the stay on the device at the call.
    result, text = prepare_weighted("absent", "")
    assert [
        (record["callee"], record["version"])
        for record in result["helpers"]
        if "version" in record
    ] == [("sweeps::smooth", "smooth_fort_1")]
    assert "call smooth_fort_1(a)" in text
    assert result["audit"] == []
    assert "fort_device_run" in text[text.index("subroutine smooth_fort_1") :]
    assert "end_epoch" not in text

    # The routine itself reads the weights in a nest that runs only where they
    # are there: an entry as well.
    summary = result["selection"]
    assert (summary["nests"], summary["rejected"]) == (3, [])


def test_array_assignments_in_selected_versions_become_nests(tmp_path):
    source = WEIGHTED.format(more="").replace(
        dedent("""\
            do i = 2, size(a) - 1
            a(i) = 0.5d0 * a(i)
            enddo"""),
        "a(:) = 0.5d0 * a(:)",
    )
    prepared, _ = prepare_sources(
        tmp_path,
        {"sweeps.f90": source},
        ("sweeps::step", "sweeps::smooth"),
    )
    assert [
        (row["routine"], row["lowered"]) for row in prepared["array_statements"]
    ] == [("sweeps::smooth", True), ("sweeps::smooth_fort_1", True)]


FOLLOWED = RESIDENT / "application/sweeps.f90"


def test_calls_from_selected_routines_get_host_access_in_followed_routines(
    tmp_path,
):
    def prepare_followed(name, source):
        directory = tmp_path / name
        return prepare_sources(
            directory,
            {"sweeps.f90": source},
            ("sweeps::step", "sweeps::relax"),
        ).select_source("sweeps.f90")

    result, text = prepare_followed("followed", FOLLOWED)

    # The routine between the step and its work, with a loop and a branch
    # around its calls, and what it calls in turn.
    # A routine that has nothing to do with arrays is none of them.
    assert result["followed"] == [
        "sweeps::ends",
        "sweeps::old",
        "sweeps::sweep",
    ]

    # Nothing ends the stay on the device, at the call or in the loop over the
    # directions: each statement of the followed routines that touches the
    # array gets it where it stands, a nest like any other.
    assert "end_epoch" not in text
    assert [
        (finding["routine"], finding["text"], finding["access"])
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

    # The nest of the followed routine stays on the host with the array
    # brought to it.
    # Its OpenMP construct is whole inside the block, so the threads run the
    # loop and not what asks the domain.
    old = text[text.index("subroutine old") : text.index("subroutine report")]
    assert (
        old.index("call resident%observe([ &\n          resident%held(a)])")
        < old.index("!$omp parallel do reduction(+: total)")
        < old.index("do i = 1, size(a)")
        < old.index("!$omp end parallel do")
        < old.index("end block")
    )
    assert "fort_device_run" not in old

    # When sweep belongs to an OpenMP team, its call gets the access for
    # both the entry and the host code it reaches.
    threaded = FOLLOWED.read_text().replace(
        "call report(d)",
        dedent("""\
            !$omp single
            call report(d)
            !$omp end single"""),
    )
    result, text = prepare_followed("judged", threaded)
    assert result["followed"] == []
    assert [
        (finding["routine"], finding["text"], finding["access"])
        for finding in result["audit"]
    ] == [("sweeps::step", "CALL sweep(a)", "leave")]
    assert "!$omp parallel do" in text


CALLED = dedent("""\
    module sweeps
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
    """)


@pytest.mark.parametrize("threads", [False, True])
def test_routine_called_in_loop_over_points_or_threads_is_not_followed(
    tmp_path, threads
):
    text = CALLED.replace(
        "SERIAL", "!$omp parallel do" if threads else ""
    ).replace("END", "!$omp end parallel do" if threads else "")
    result, prepared_texts = prepare_sources(
        tmp_path, {"sweeps.f90": text}, ("sweeps::step", "sweeps::relax")
    )

    # weight is called for each element of a, in the second case by several
    # threads where the host runs the nest: its statements must not ask the
    # domain, though edge calls it once as well.
    # clear touches nothing but what it is handed and reaches no entry; edge
    # reaches one.
    assert result["followed"] == ["sweeps::clear", "sweeps::edge"]
    text = prepared_texts["sweeps.f90"]
    weight = text[
        text.index("function weight") : text.index("subroutine relax")
    ]
    assert "resident" not in weight

    found = {
        (finding["routine"], finding["text"]): (
            finding["arrays"],
            finding["access"],
        )
        for finding in result["audit"]
    }

    # The section is the host's for the call, which reaches no entry: nothing
    # ends the stay on the device.
    # The routine asks for what it is handed where its statements stand, and
    # no array is held across the call: the host takes it before the call.
    assert found["sweeps::step", "CALL clear(a(1 : 2))"] == (["a"], "arrays")
    assert "end_epoch" not in text
    call = text.index("call clear(a(1:2))")
    assert text.rindex("call resident%host_takes", 0, call) > text.rindex(
        "block", 0, call
    )
    assert "host_modify" not in text

    # The statement of the followed routine gets its array and the one that
    # the function it calls reads.
    assert found["sweeps::edge", "a(1) = a(1) + weight(1)"] == (
        ["a", "weights"],
        "arrays",
    )
    assert not any(routine == "sweeps::weight" for routine, _text in found)


def test_followed_routine_gets_arrays_once_around_all_loops_of_nest(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/planes.f90",),
        ("planes::step", "planes::relax"),
    )
    assert result["followed"] == ["planes::carry"]
    text = prepared_texts["planes.f90"]
    carry = text[
        text.index("subroutine carry") : text.index("subroutine relax")
    ]

    # Each plane needs the one before it, which makes the outer loop no loop
    # around nests that the host would run with a block in each iteration: it
    # works on the elements of the array like the inner one.
    assert carry.count("host_takes") == 1
    assert (
        carry.index("fort_host = resident%active .and. ((SIZE(a, 2)) >= (2))")
        < carry.index("host_takes")
        < carry.index("do k = 2, size(a, 2)")
        < carry.index("enddo\nenddo")
    )


def test_followed_routine_takes_no_array_when_construct_loops_do_not_run(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path, (RESIDENT / "application/fills.f90",), ("fills::step",)
    )
    assert result["followed"] == ["fills::fill"]
    text = prepared_texts["fills.f90"]
    fill = text[text.index("subroutine fill") :]

    # The construct is its directives and one loop: where the list is empty, the
    # array stays where it is.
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


def test_loop_in_which_nothing_becomes_entry_is_host_code_as_whole(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/strain.f90",),
        ("strain::norms",),
        minimum_nests=0,
    )

    # The loops over the grid hold a nest of their own, over a table of four
    # numbers.
    # Were the host to run them around it, every statement would ask the domain
    # for its arrays at every point.
    summary = prepared["selection"]
    assert [
        (item["first_line"], item["last_line"], item["reason"])
        for item in summary["rejected"]
    ] == [(9, 24, "unsupported inline numerical statement: Stop_Stmt")]
    assert prepared["audit"] == []

    # The STOP leaves the loops: the array they change is taken by the host
    # before them, and nothing is to be handed back after them.
    text = prepared_texts["strain.f90"]
    assert text.count("call resident%") == 2
    assert (
        text.index("call resident%observe([ &\n          resident%held(u)])")
        < text.index(
            "call resident%host_takes([ &\n          resident%held(v)])"
        )
        < text.index("do j = 2")
    )
    assert "publish" not in text


def test_branch_that_only_host_can_run_is_left_out_of_entry_and_guards_its_call(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/host_branch.f90",),
        ("walls::stress", "walls::checked"),
        minimum_nests=0,
    )
    summary = prepared["selection"]

    # A branch that the values of the grid decide stays where it is, and its
    # nest with the host.
    assert [
        (item["routine"], item["reason"]) for item in summary["rejected"]
    ] == [
        (
            "walls::checked",
            "inline numerical helper changes or keeps more than its own arguments and locals",
        )
    ]

    # The call that stops the program, the routine that calls itself and the
    # output each stand in a branch that scalars decide which the nest leaves
    # alone: the entry is not called where one holds.
    text = prepared_texts["host_branch.f90"]
    stress = text[
        text.index("subroutine stress") : text.index("subroutine checked")
    ]
    order = [
        "fort_resident = resident%active .and. ((SIZE(u)) >= (1))",
        "if (fort_resident) fort_resident = .not. (viscosity <= 0)",
        "if (fort_resident) fort_resident = .not. (model == 2)",
        "if (fort_resident) fort_resident = .not. (model == 3)",
        "if (fort_resident) fort_resident = .not. (model < 0)",
        "fort_handle_rough=resident%bind_real64(",
        "call resident_require(fort_device_run(",
        # The statements the host runs then are the source's, which get what
        # they need as host code.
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
    text = dedent("""\
            module laws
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
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"laws.f90": text}, ("laws::apply",)
    )
    assert prepared["selection"]["rejected"] == []
    text = prepared_texts["laws.f90"]

    # The routine that the second branch calls holds a loop no entry can take
    # in, which nothing says before the nest is looked at as a whole.
    # The nest is an entry without that branch, and without it only.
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


def test_what_directive_makes_private_to_collapsed_loops_is_set_in_innermost_of_them(
    tmp_path,
):
    result, _ = prepare_sources(
        tmp_path, (RESIDENT / "application/sgs.f90",), ("sgs::model",)
    )
    summary = result["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )

    # The loops over the tensors count their subscripts, so nothing says that
    # they set every element that the last statement reads, and the tensors are
    # given values where an iteration starts.
    # An iteration is one of both loops over the grid: set between them, the
    # values would make the inner loop wait for the point before.
    entry_source = read_entry_source(result["entries"][0])
    order = [
        "DO j = 1, n",
        "DO i = 1, n",
        "a(1,1) = 0",
        "b(2,2) = 0",
        "a(1, 1) = ",
    ]
    assert [entry_source.index(item) for item in order] == sorted(
        entry_source.index(item) for item in order
    )

    (plan,) = read_execution_plans(result)
    assert (
        "region 0: 2 mapped loops, parallel legality PROVEN\n  sequential loops: 0\n"
        in plan
    )


def test_only_loop_in_which_entries_run_is_entered(tmp_path):
    result, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/passes.f90",),
        ("passes::step", "passes::relax"),
    )
    text = prepared_texts["passes.f90"]

    # The function is called for each element, with nothing in the loop that
    # says so but what it does with the variable it is handed.
    # No entry runs in that loop, so it is one piece of host code: it gets its
    # arrays once, and the function, which a statement of its own would have
    # asked the domain in, is not followed.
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

    # Neither does one run in the loop of the followed routine that goes
    # around a nest and a statement.
    smooth = text[
        text.index("subroutine smooth") : text.index("subroutine around")
    ]
    assert smooth.count("host_takes") == 1
    assert (
        smooth.index("fort_host = resident%active .and. ((n) >= (1))")
        < smooth.index("host_takes")
        < smooth.index("do d = 1, n")
        < smooth.index(
            dedent("""\
                enddo
                a(1) = a(size(a))
                enddo""")
        )
    )

    # A loop whose call comes to an entry is run by the host, and its statement
    # has the array in between.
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
        (finding["routine"], finding["text"]) for finding in result["audit"]
    ] == [
        ("passes::around", "a(1) = a(SIZE(a))"),
        (
            "passes::smooth",
            "DO d = 1, n DO i = 2, SIZE(a) a(i) = a(i) + a(i - 1) END DO a(1) = a(SIZE(a)) END DO",
        ),
    ]


def test_moving_allocation_moves_what_is_kept_of_it_and_needs_no_values(
    tmp_path,
):
    text = dedent("""\
            module swaps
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
    result, prepared_texts = prepare_sources(
        tmp_path, {"swaps.f90": text}, ("swaps::step",)
    )
    text = prepared_texts["swaps.f90"]
    assert result["followed"] == ["swaps::exchange"]
    exchange = text[text.index("subroutine exchange") :]

    # The allocations change their names; the values on the device stay with the
    # allocations.
    # Only what the receiving name held before would go, and that is asked where
    # the statement stands.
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


def test_cases_of_select_construct_are_looked_at_each_for_itself(
    tmp_path,
):
    text = dedent("""\
            module kinds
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
    result, prepared_texts = prepare_sources(
        tmp_path, {"kinds.f90": text}, ("kinds::step",)
    )
    text = prepared_texts["kinds.f90"]
    edge = text[text.index("select case (mode + 1)") :]

    # A case that touches nothing costs nothing: each statement has its array
    # where it stands.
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


def test_loop_through_table_or_through_fields_it_hands_on_is_run_by_host(
    tmp_path,
):
    text = dedent("""\
            module stages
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
    result, prepared_texts = prepare_sources(
        tmp_path, {"stages.f90": text}, ("stages::march", "stages::relax")
    )
    text = prepared_texts["stages.f90"]

    # The stages pick their coefficient from a table of three, and the inner
    # loop picks the field that the routines get: neither works on points.
    # Both are loops that the host runs around the entries in relax, so what
    # they call is followed and nothing ends the stay on the device.
    assert result["followed"] == ["stages::start"]
    assert "end_epoch" not in text

    # A field of several is handed on like an array: the call takes nothing for
    # itself.
    assert (
        "resident"
        not in text[
            text.index("subroutine march") : text.index("subroutine start")
        ]
    )

    assert ("stages::start", "a(1) = weight * a(2)", "arrays") in [
        (finding["routine"], finding["text"], finding["access"])
        for finding in result["audit"]
    ]
    assert not [
        finding for finding in result["audit"] if finding["access"] != "arrays"
    ]


def test_conditions_of_construct_do_not_take_what_its_branches_use(
    tmp_path,
):
    text = dedent("""\
            module sides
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
    _, prepared_texts = prepare_sources(
        tmp_path, {"sides.f90": text}, ("sides::step",)
    )
    text = prepared_texts["sides.f90"]
    rest = text[text.index("end block", text.index("fort_device_run")) :]

    # The conditions read the array of the sides, which comes up to date before
    # the construct.
    # The statements of the branches stand between the conditions' lines; each
    # keeps its own access.
    assert "publish" not in rest
    assert (
        rest.index("resident%held(side)])")
        < rest.index("if (side(1) == 1) then")
        < rest.index("host_takes")
        < rest.index("a(1) = a(2)")
        < rest.index("else if (side(2) == 2) then")
    )


def test_field_read_through_lists_of_table_is_brought_up_to_date(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/walls.f90",),
        ("walls::fluxes", "walls::mean"),
    )
    text = prepared_texts["walls.f90"]
    summary = result["selection"]

    # The entries keep the friction velocity of each array of points on the
    # device.
    # The mean reaches the same arrays through the pointers of a table, which no
    # entry can bind: its loops stay on the host.
    assert [region["routine"] for region in summary["rejected"]] == [
        "walls::mean"
    ]

    # Each list of the table is asked for the two fields that the loops read,
    # under whatever name an entry bound them; nothing else comes back.
    mean = text[text.index("function mean") :]
    assert "publish" not in mean
    one = "faces(fort_t1)%points"
    for field in ("ustar", "zk"):
        assert (
            f"if (size({one},kind=c_size_t) > 0) call resident%observe_field(c_loc({one}(lbound({one}, 1))%{field}), size({one},kind=c_size_t))"
            in mean
        )

    # So is the one field that a condition reads of all the elements of an
    # array.
    assert mean.index(
        "if (size(lower,kind=c_size_t) > 0) call resident%observe_field(c_loc(lower(lbound(lower, 1))%zk), size(lower,kind=c_size_t))"
    ) < mean.index("any(lower%zk == 1)")

    nest = mean[mean.index("any(lower%zk == 1)") :]
    assert (
        nest.index("do fort_t1 = lbound(faces, 1), ubound(faces, 1)")
        < nest.index(f"if (associated({one})) then")
        < nest.index("observe_field")
        < nest.index("do i = 1, 2")
        < nest.rindex("end block")
    )


def test_field_of_every_element_of_lists_of_table_is_brought_up_to_date(
    tmp_path,
):
    _, prepared_texts = prepare_sources(
        tmp_path,
        (RESIDENT / "application/table_fields.f90",),
        ("walls::fluxes", "walls::mean"),
    )
    mean = prepared_texts["table_fields.f90"]
    mean = mean[mean.index("function mean") :]

    # The loop reads a field of every point of each list: each list of the table
    # is asked for those fields, and nothing else comes back.
    assert "publish" not in mean
    one = "faces(fort_t1)%points"
    for field in ("ustar", "zk"):
        assert (
            f"if (size({one},kind=c_size_t) > 0) call resident%observe_field(c_loc({one}(lbound({one}, 1))%{field}), size({one},kind=c_size_t))"
            in mean
        )


# An optional array that a nest reads only where an IF asks that it is there.
GHOSTS = dedent("""\
    module ghosts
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
    """)


def test_optional_array_is_entrys_where_if_around_nest_asks_that_it_is_present(
    tmp_path,
):
    result, prepared_texts = prepare_sources(
        tmp_path, {"ghosts.f90": GHOSTS}, ("ghosts::bound",)
    )
    summary = result["selection"]

    # The nest of the branch that asks is an entry that binds the array; the one
    # that only trusts its caller stays.
    assert summary["nests"] == 2
    assert [item["reason"] for item in summary["rejected"]] == [
        "inline capture association is uncertain: argument::inflow"
    ]
    text = prepared_texts["ghosts.f90"]
    assert (
        text.count("resident%bind_real64(inflow,lbound(inflow),.true., &") == 1
    )
