"""
Exported resident entries are compiled in process, exactly as the command line
compiles them.
"""

import json
import os
import re
from pathlib import Path
from textwrap import dedent
from typing import Any, NamedTuple

import pytest

from compiler.ir import CompilationError
from compiler.scopes import resident_compile
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compile_resident_entry,
    export_resident_entries,
    make_compiling_pool,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.source_effects import SourceEffects
from compiler.tests.cli_support import ROOT, run_compiler
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_compiler_report,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "entry_compilation/fields.f90"


def export(tmp_path, routines=("fields::step", "fields::carried")):
    """
    Export the entries of `routines` in SOURCE.

    Nothing of it may be rejected.
    """
    result = export_resident_entries(
        [SOURCE], list(routines), tmp_path / "exported"
    )
    assert not result["rejected"]
    return result


def test_supported_entries_are_written_and_rejected_span_stays_with_caller(
    tmp_path,
):
    exported = export(tmp_path)
    record = compile_resident_entries(exported, tmp_path / "entries")
    assert json.loads(
        (tmp_path / "entries/device-entries.json").read_text()
    ) == json.loads(json.dumps(record))
    (item,) = record["entries"]
    assert item["entry_nests"]["routine"] == "fields::step"
    directory = Path(item["directory"])
    assert directory.name == item["entry_nests"]["source_identity"][:16]

    # The entry's own files: the scoped runtime they include is the one the
    # application builds once.
    assert {path.name for path in directory.iterdir()} == {
        "shared_entry.cu",
        "shared_interface.f90",
        "runtime.hpp",
        "compiler-report.json",
    }

    report = read_compiler_report(directory)
    assert report["supported"]
    assert report["scoped"] == json.loads(json.dumps(item["entry"]))
    assert all(
        region["gpu_available"] for region in item["entry"]["region_execution"]
    )
    assert item["entry"]["argument_order"][:2] == ["context", "mode"]

    # The loop-carried nest is the compiler's rejection, with the span the
    # caller keeps native.
    (rejection,) = record["rejected"]
    original = next(
        entry
        for entry in exported["entries"]
        if entry["routine"] == "fields::carried"
    )
    assert (
        rejection["routine"],
        rejection["first_line"],
        rejection["last_line"],
    ) == (
        "fields::carried",
        original["first_line"],
        original["last_line"],
    )
    assert "Cannot parallelize" in rejection["reason"]
    assert not (
        tmp_path / "entries" / original["source_identity"][:16]
    ).exists()


class _Build(NamedTuple):
    """The record and the files of compiled entries, the same in any folder."""

    record: dict[str, Any]
    files: dict[str, str]


def compile_serial_and_pooled(tmp_path, exported) -> _Build:
    """
    Compile the entries of an export one by one and with a pool.

    Both must give the same record and files. Returns them.
    """

    def expand(entry_nests):
        return exported["retry"](
            entry_nests["routine"],
            entry_nests["first_line"],
            entry_nests["last_line"],
        )

    def build(name, pool) -> _Build:
        folder = tmp_path / name
        record = compile_resident_entries(
            exported, folder, expand=expand, pool=pool
        )
        return _Build(
            json.loads(json.dumps(record).replace(str(folder), "@")),
            {
                str(path.relative_to(folder)): path.read_text().replace(
                    str(folder), "@"
                )
                for path in folder.rglob("*")
                if path.is_file()
            },
        )

    serial = build("serial", None)
    pool = make_compiling_pool(2)
    assert pool is not None
    with pool:
        pooled = build("pooled", pool)
    assert pooled == serial
    return serial


def test_entries_compiled_at_same_time_are_those_compiled_one_by_one(
    tmp_path,
):
    build = compile_serial_and_pooled(tmp_path, export(tmp_path))
    assert len(build.record["entries"]) == 1
    assert len(build.record["rejected"]) == 1


SWEEPS = RESIDENT / "entry_compilation/sweeps.f90"

# The first lines of the nests of ``both`` and ``last``.
# The second nest of ``both`` does not compile, so neither does their entry.
FIRST_NEST, SECOND_NEST, LAST_NEST = 8, 11, 18


def export_sweeps(tmp_path, *, sharing=(), unused=False):
    """
    Export the entries of SWEEPS: one that splits into its two nests, and a
    later one.

    The nests at the lines ``sharing`` get the ``source_identity`` of the later
    entry, which names the directory, so they share it.
    An ``unused`` later entry stands for part of the first nest, which
    compiles.
    """
    exported = export_resident_entries(
        [SWEEPS], ["sweeps::both", "sweeps::last"], tmp_path / "exported"
    )
    both, last = exported["entries"]
    assert (both["first_line"], last["first_line"]) == (FIRST_NEST, LAST_NEST)
    if unused:
        first_span = both["source_loop_spans"][0]
        last = {**last, "routine": both["routine"]}
        last["alternative_of"] = [first_span]

    def retry(*span):
        more = exported["retry"](*span)
        return {
            **more,
            "entries": [
                {**item, "source_identity": last["source_identity"]}
                if item["first_line"] in sharing
                else item
                for item in more["entries"]
            ],
        }

    return {**exported, "entries": [both, last], "retry": retry}


def list_kept_lines(build):
    return [
        item["entry_nests"]["first_line"] for item in build.record["entries"]
    ]


def list_directories(build):
    """List the directories of entries that hold files."""
    return {
        Path(path).parts[0]
        for path in build.files
        if path != "device-entries.json"
    }


def test_entry_split_into_nests_keeps_source_order(tmp_path):
    build = compile_serial_and_pooled(tmp_path, export_sweeps(tmp_path))
    assert list_kept_lines(build) == [FIRST_NEST, LAST_NEST]
    assert [item["first_line"] for item in build.record["rejected"]] == [
        SECOND_NEST
    ]
    assert list_directories(build) == {
        item["entry_nests"]["source_identity"][:16]
        for item in build.record["entries"]
    }


def assert_shared_directory_holds_last(build):
    """All kept entries share a directory, which must hold the last one."""
    entries = build.record["entries"]
    (directory,) = {Path(item["directory"]).name for item in entries}
    report = json.loads(build.files[f"{directory}/compiler-report.json"])
    assert report["scoped"] == entries[-1]["entry"]
    assert report["scoped"] != entries[-2]["entry"]


def test_job_of_each_entry_is_prepared_once(tmp_path, monkeypatch):
    prepared = []
    make_job = resident_compile._make_job

    def record_job(entry_nests, *arguments):
        prepared.append(entry_nests["first_line"])
        return make_job(entry_nests, *arguments)

    monkeypatch.setattr(resident_compile, "_make_job", record_job)
    exported = export_sweeps(tmp_path)
    compile_resident_entries(
        exported,
        tmp_path / "entries",
        expand=lambda item: exported["retry"](
            item["routine"], item["first_line"], item["last_line"]
        ),
    )

    # The entry of both nests, the later entry, then each nest on its own.
    assert prepared == [FIRST_NEST, LAST_NEST, FIRST_NEST, SECOND_NEST]


def test_later_of_entries_sharing_directory_leaves_its_files(tmp_path):
    exported = export_sweeps(tmp_path)
    last = exported["entries"][1]
    (other,) = export_resident_entries(
        [SWEEPS], ["sweeps::other"], tmp_path / "other"
    )["entries"]
    shared = {**other, "source_identity": last["source_identity"]}

    # The jobs differ, so neither takes the result of the other.
    for entries in ([shared, last], [last, shared], [last, shared, last]):
        folder = tmp_path / "-".join(
            item["routine"].removeprefix("sweeps::") for item in entries
        )
        folder.mkdir()
        build = compile_serial_and_pooled(
            folder, {**exported, "entries": entries}
        )
        assert [
            item["entry_nests"]["entry"] for item in build.record["entries"]
        ] == [item["entry"] for item in entries]
        assert_shared_directory_holds_last(build)


def test_later_entry_leaves_its_files_after_nest_sharing_its_directory(
    tmp_path,
):
    # The pool starts the later entry before the split adds the nest.
    exported = export_sweeps(tmp_path, sharing=(FIRST_NEST,))
    build = compile_serial_and_pooled(tmp_path, exported)
    assert list_kept_lines(build) == [FIRST_NEST, LAST_NEST]
    assert_shared_directory_holds_last(build)


def test_unused_later_entry_leaves_no_files_for_nest_that_fails(tmp_path):
    exported = export_sweeps(tmp_path, sharing=(SECOND_NEST,), unused=True)
    build = compile_serial_and_pooled(tmp_path, exported)
    assert list_kept_lines(build) == [FIRST_NEST]
    (kept,) = build.record["entries"]
    assert list_directories(build) == {Path(kept["directory"]).name}


def test_in_process_compilation_writes_entry_as_command_line_writes_it(
    tmp_path,
):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "direct"
    )
    result = run_compiler(
        "--input",
        entry["input_path"],
        "--kernel",
        entry["entry"],
        "--opt-level",
        "1",
        "--json",
        "--output-dir",
        str(tmp_path / "cli"),
        "--common-header",
        "runtime.hpp",
        "--host-threads",
        "4",
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=None,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    # The command line writes the scoped runtime beside the entry as well, for a
    # consumer that does not have it.
    standalone = json.loads(result.stdout)
    assert set(standalone.pop("outputs")) >= set(report.pop("outputs"))
    assert standalone == json.loads(json.dumps(report))
    for path in (tmp_path / "direct").iterdir():
        if path.name != "compiler-report.json":
            assert (
                path.read_bytes() == (tmp_path / "cli" / path.name).read_bytes()
            ), path.name


def test_entry_needs_positive_thread_budget(tmp_path):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    with pytest.raises(CompilationError, match="thread budget"):
        compile_resident_entry(
            entry["input_path"],
            entry["entry"],
            tmp_path / "invalid",
            host_threads=0,
        )
    assert not (tmp_path / "invalid").exists()


def test_lower_bounds_and_scalars_that_are_always_there_are_value_arguments(
    tmp_path,
):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    text = Path(entry["input_path"]).read_text()
    assert "integer, value, intent(in) :: fort_region_lb_a_1" in text
    assert "integer, value, intent(in) :: nx" in text
    assert "real(8), value, intent(in) :: dx" in text

    # The entry compiles and takes the scalars by value.
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    passing = {
        item["name"]: item["passing"]
        for item in report["scoped"]["scalar_parameters"]
    }
    assert passing == {
        "fort_region_lb_a_1": "value",
        "dx": "value",
        "nx": "value",
    }


def test_helper_whose_array_argument_has_lower_bound_is_copied_from_position_one(
    tmp_path,
):
    source = RESIDENT / "entry_compilation/stencil.f90"
    exported = export_resident_entries(
        [source], ["stencil::slope"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()
    helper = text[text.index("contains", text.index("contains") + 1) :]

    # The embedded helper starts the array at one and shifts each index
    # by the original lower bound.
    assert "a(:)" in helper.replace(" ", "").lower()
    assert "-2:" not in helper.replace(" ", "")
    compact = helper.replace(" ", "")
    assert "a((i+1)-(-2)+1)" in compact
    assert "a((i-1)-(-2)+1)" in compact

    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert report["supported"]

    # A helper that uses such an array as a whole is not copied: its bounds
    # would differ.
    (rejection,) = export_resident_entries(
        [source], ["stencil::scaled"], tmp_path / "whole"
    )["rejected"]
    assert "require element references" in rejection["reason"]


BOUNDED = RESIDENT / "entry_compilation/bounded.f90"


def test_element_that_bounds_loop_is_passed_as_scalar(tmp_path):
    exported = export_resident_entries(
        [BOUNDED], ["m::s"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]

    # Each bound, which the DO statement's control holds, is a scalar input that
    # stands for its element.
    assert entry["spelled"] == {
        "m::s::fort_fixed_1": "n(3)",
        "m::s::fort_fixed_2": "n(2)",
        "m::s::fort_fixed_3": "n(1)",
    }
    text = Path(entry["input_path"]).read_text().lower()
    assert "do k = 1, fort_fixed_1" in text
    assert "n(3)" not in text
    assert compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )["supported"]

    # The routine's tree is as it was: a second export finds the same
    # elements.
    (again,) = export_resident_entries([BOUNDED], ["m::s"], tmp_path / "again")[
        "entries"
    ]
    assert again["spelled"] == entry["spelled"]


CONSTANTS = RESIDENT / "entry_compilation/constants.f90"


def test_named_constant_of_called_routine_is_evaluated_at_entry_call(
    tmp_path,
):
    exported = export_resident_entries(
        [CONSTANTS], ["sgs::model"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]

    # Only Fortran evaluates ACOS: the call passes each constant as its
    # initializer, in the constant's type.
    assert entry["spelled"] == {
        "sgs::third::pi_s": "real(ACOS(- 1._8), 8)",
        "sgs::third::third_pi": "real(real(ACOS(- 1._8), 8) / 3, 8)",
    }
    text = Path(entry["input_path"]).read_text()
    assert "acos" not in text.lower()
    assert "pi_s" not in text
    assert (
        text.count("real(8), value, intent(in) :: fort_region_parameter_") == 2
    )
    assert compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )["supported"]

    # A name that may not be the intrinsic where the entry is called keeps the
    # nest on the host.
    shadowed = tmp_path / "shadowed.f90"
    shadowed.write_text(
        CONSTANTS.read_text().replace(
            "integer :: i\n",
            dedent("""\
                integer :: i
                real(knd) :: acos(2)
                """),
            1,
        )
    )
    (rejection,) = export_resident_entries(
        [shadowed], ["sgs::model"], tmp_path / "shadowed"
    )["rejected"]
    assert "not surely intrinsic" in rejection["reason"]


BRANCHES = RESIDENT / "entry_compilation/branches.f90"


def test_private_scalar_that_every_branch_sets_needs_no_first_value(tmp_path):
    exported = export_resident_entries(
        [BRANCHES], ["sgs::model"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()

    # Nothing stands between the two loops, so both of them run in parallel.
    assert (
        dedent("""\
            DO j = 1, m
              !$fort private(i, j, d)
              DO i = 1, n
            """)
        in text
    )
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert "schedule fastest-first [i,j]" in report["execution_plan"]

    # Set in one branch only, it may be read as the loop's OpenMP directive left
    # it: each iteration of that loop gives it a value first, and that loop
    # alone runs in parallel.
    partly = tmp_path / "partly.f90"
    partly.write_text(
        BRANCHES.read_text().replace(
            """\
    else
      d = 0
""",
            "",
        )
    )
    exported = export_resident_entries(
        [partly], ["sgs::model"], tmp_path / "partly"
    )
    (entry,) = exported["entries"]
    assert (
        dedent("""\
            DO j = 1, m
            d = 0
              !$fort private(i, j, d)
              DO i = 1, n
            """)
        in Path(entry["input_path"]).read_text()
    )
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "partly-entry"
    )
    assert "schedule fastest-first [j]" in report["execution_plan"]


def test_scalar_that_one_loop_makes_private_keeps_value_another_loop_leaves(
    tmp_path,
):
    # The second loop shares d, and the statement after it reads what its last
    # iteration left there.
    source = tmp_path / "sgs.f90"
    source.write_text(
        BRANCHES.read_text().replace(
            "end do\nend subroutine",
            """end do
do j = 1, m
  d = strain(1, j)
  visc(1, j) = 2 * d
end do
visc(1, 1) = d
end subroutine""",
        )
    )
    exported = export_resident_entries(
        [source], ["sgs::model"], tmp_path / "exported"
    )

    # The loop that makes d private is an entry; the one that shares it stays on
    # the host.
    assert [
        (item["first_line"], item["last_line"]) for item in exported["entries"]
    ] == [(11, 21)]
    assert [
        (item["first_line"], item["reason"]) for item in exported["rejected"]
    ] == [(22, "inline loop-written scalar is live after the entry nests")]


def test_named_loop_gives_its_private_scalars_their_first_values(tmp_path):
    source = tmp_path / "named.f90"
    source.write_text(
        dedent("""\
            module m
            contains
            subroutine s(a, n)
            integer :: n, i
            real :: a(n), t
            outer: do i = 1, n  !$fort private(t)
              if (a(i) > 0) t = a(i)
              a(i) = t
            end do outer
            end subroutine
            end module
            """)
    )
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    assert (
        dedent("""\
            outer:DO i = 1, n
            t = 0
            """)
        in Path(entry["input_path"]).read_text()
    )


@pytest.mark.parametrize("result", ["", " result(r)"])
def test_nest_that_sets_result_of_its_function_stays_with_function(
    tmp_path, result
):
    # The caller reads the result where the function returns: a nest that leaves
    # it there gives it back.
    value = "r" if result else "f"
    source = tmp_path / "f.f90"
    source.write_text(
        dedent(f"""\
            module m
            contains
            function f(a, n){result}
            integer :: n, i
            real :: a(n), {value}
            {value} = 0
            do i = 1, n
              {value} = a(i) * 2
            end do
            end function
            end module
            """)
    )
    exported = export_resident_entries(
        [source], ["m::f"], tmp_path / "exported"
    )
    assert exported["entries"] == []
    assert [item["reason"] for item in exported["rejected"]] == [
        "inline loop-written scalar is live after the entry nests"
    ]

    # One that only reads the result is an entry like any other.
    source.write_text(
        dedent(f"""\
            module m
            contains
            function f(a, n){result}
            integer :: n, i
            real :: a(n), {value}
            {value} = 2
            do i = 1, n
              a(i) = a(i) * {value}
            end do
            end function
            end module
            """)
    )
    exported = export_resident_entries([source], ["m::f"], tmp_path / "reading")
    assert [
        (item["first_line"], item["last_line"]) for item in exported["entries"]
    ] == [(7, 9)]


LIMITS = dedent("""\
    module limits
    implicit none
    contains
    subroutine sweep(a, dir, closed)
    real(8), intent(inout) :: a(:,:,:)
    integer, intent(in) :: dir
    logical, intent(in) :: closed
    integer :: i, j, k, n(3)
    n(1) = ubound(a, 1) - 1
    n(2) = ubound(a, 2)
    n(3) = ubound(a, 3)
    do k = 1, n(3)
      do j = 1, n(2)
        if (closed) then
          do i = n(dir) + 1, ubound(a, 1)
            a(i, j, k) = 0
          end do
        end if
      end do
    end do
    {then}end subroutine
    end module
    """)


def test_short_array_of_limits_that_nests_only_read_reaches_them_whatever_reads_it_next(
    tmp_path,
):
    def compile_limits(name, then):
        """
        Compile the entry of LIMITS, with the statements `then` after its nest.

        Return the source of the entry and the loops of each schedule of its
        plan, such as `["j,k"]`.
        """
        directory = tmp_path / name
        directory.mkdir()
        source = directory / "limits.f90"
        source.write_text(LIMITS.format(then=then))
        exported = export_resident_entries(
            [source], ["limits::sweep"], directory / "exported"
        )
        assert not exported["rejected"]
        (entry,) = exported["entries"]
        report = compile_resident_entry(
            entry["input_path"], entry["entry"], directory / "entry"
        )
        return Path(entry["input_path"]).read_text(), re.findall(
            r"schedule fastest-first \[(.*?)\]", report["execution_plan"]
        )

    # A host statement reads the array after the nest.
    # The nest only reads it too, so it takes the values: the bounds of the
    # loops ahead of where its own copy is filled are the values themselves.
    text, schedules = compile_limits("one", "a(1, 1, 1) = n(1)\n")
    assert (
        dedent("""\
            DO k = 1, fort_region_value_5
              DO j = 1, fort_region_value_4
            n(1) = fort_region_value_3
            n(2) = fort_region_value_4
            n(3) = fort_region_value_5
                IF (closed) THEN
                  DO i = n(dir) + 1, """)
        in text
    )
    assert schedules == ["j,k"]

    # A second nest reads the element n(dir) in every iteration, so the one
    # under the condition may be read ahead of the nests like it: each element
    # is a scalar of the entry, and nothing stands between the loops.
    text, schedules = compile_limits(
        "both",
        dedent("""\
            do k = 1, n(3)
              do j = 1, n(2)
                do i = 1, n(dir)
                  a(i, j, k) = 2 * a(i, j, k)
                end do
              end do
            end do
            """),
    )
    assert " n(" not in text
    assert "      DO i = fort_fixed_3 + 1, " in text
    assert "    DO i = 1, fort_fixed_3\n" in text
    assert schedules == ["j,k", "i,j,k"]


def test_trace_ids_of_entry_are_same_wherever_it_stands(tmp_path):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    ids = []
    for place in ("one", "two"):
        (tmp_path / place).mkdir()
        source = tmp_path / place / Path(entry["input_path"]).name
        source.write_text(Path(entry["input_path"]).read_text())
        compile_resident_entry(
            str(source), entry["entry"], tmp_path / place / "entry"
        )
        text = (tmp_path / place / "entry" / "shared_entry.cu").read_text()
        ids.append(
            re.findall(
                r"TracePosition \w+\(fort_context, (\"\w+\".*?)\);", text
            )
        )
    assert ids[0]
    assert ids[0] == ids[1]


def test_pointer_component_does_not_hide_binding_from_selection(tmp_path):
    source = RESIDENT / "application/binding_pointer.f90"
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert result["selection"]["entries"] == 1
    (call,) = result["audit"]
    assert set(call["calls"]) == {"$unresolved", "work::touch"}
    assert call["access"] == "leave"


def test_export_lists_bindings_of_receiver_types(tmp_path):
    result = export_resident_entries(
        [RESIDENT / "application/frames.f90"],
        ["frames::save_all", "frames::frame_save"],
        tmp_path / "export",
    )
    assert result["callees"]["frames::save_all"] == ["frames::frame_save"]
    assert result["callees"]["frames::frame_save"] == ["frames::plane_fill"]


@pytest.mark.parametrize("narrows", [True, False])
def test_receiver_and_keyword_limit_selection_and_export(tmp_path, narrows):
    source = RESIDENT / "application/set_rest.f90"
    if not narrows:
        text = source.read_text()
        source = tmp_path / "set_rest.f90"
        source.write_text(
            re.sub(
                r"call d(%SetRest\(.*\))",
                r"associate (one => d); call one\1; end associate",
                text,
            )
        )
    unrelated = {"frames::surface_setrest", "frames::vtk_setrest"}
    keyword = "frames::by_keyword"
    positional = "frames::by_position"
    result = export_resident_entries(
        [source], [keyword, positional], tmp_path / "export"
    )
    assert set(result["callees"][positional]) == {
        "frames::staggered_setrest"
    } | (set() if narrows else unrelated)
    assert result["callees"][keyword] == ["frames::staggered_setrest"]

    for caller, entries in ((keyword, 1), (positional, 1 if narrows else 3)):
        reached, _ = prepare_sources(
            tmp_path / caller, (source,), (), reach=(caller,)
        )
        assert reached["selection"]["entries"] == entries


@pytest.mark.parametrize("narrows", [True, False])
def test_bound_function_follows_receiver_and_visible_keywords(
    tmp_path, narrows
):
    source = RESIDENT / "application/binding_interface.f90"
    if not narrows:
        text = source.read_text()
        source = tmp_path / "binding_interface.f90"
        source.write_text(
            re.sub(
                r"result = c(%update\(.*\))",
                r"associate (one => c); result = one\1; end associate",
                text,
            )
        )
    result = export_resident_entries(
        [source], ["counters::advance", "counters::clear"], tmp_path / "export"
    )
    assert set(result["callees"]["counters::advance"]) == {
        "$external::increment",
        *([] if narrows else ["counters::record"]),
    }

    # dest names a dummy argument in the body of increment and the
    # passed object of record.
    # Only reset accepts it as a keyword.
    assert result["callees"]["counters::clear"] == ["counters::reset"]


@pytest.mark.parametrize(
    ("imported", "declaration"),
    [
        ("put", ""),
        ("update_interface", "procedure(update_interface) :: put"),
    ],
)
def test_missing_binding_interface_keeps_possible_external_writer(
    tmp_path, imported, declaration
):
    source = tmp_path / "work.f90"
    source.write_text(
        dedent(f"""\
        module work
          use api, only: {imported}
          {declaration}
          type box
          contains
            procedure, nopass :: update => put
          end type
        contains
          subroutine step(b, a)
            type(box) :: b
            integer :: a
            call b%update(values=a)
          end subroutine
        end module
        subroutine put(dest)
          integer :: dest
          dest = 1
        end subroutine
        """)
    )
    result = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    assert result["callees"]["work::step"] == ["$external::put"]
    (call,) = result["host_statements"]
    assert call["unseen"]


@pytest.mark.parametrize("binding", ["bind(c)", ""])
def test_binding_keyword_excludes_writer_with_visible_interface(
    tmp_path, binding
):
    source = tmp_path / "work.f90"
    template = RESIDENT / "application/outside_binding.f90"
    source.write_text(template.read_text().replace("bind(c)", binding))
    result = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    keyword, positional = [
        item
        for item in result["host_statements"]
        if item["routine"] == "work::step"
    ]
    assert keyword["calls"] == ["work::get"]
    assert keyword["arrays"][0]["access"] == "read"
    assert set(positional["calls"]) == {"work::get", "$unresolved"}
    assert positional["arrays"][0]["access"] == "write"


def test_selection_and_export_follow_defined_operator(tmp_path):
    source = RESIDENT / "application/defined_operator.f90"
    selected = ["ops::step"]
    reached, _ = prepare_sources(
        tmp_path, (source,), (), reach=tuple(selected), outside_code=("mpi_*",)
    )
    result = export_resident_entries(
        [source], selected, tmp_path / "export", outside_code=("mpi_*",)
    )
    assert reached["selection"]["entries"] == 2
    assert result["callees"]["ops::step"] == ["ops::touch"]
    assert [
        (item["text"], item.get("unseen", False))
        for item in result["host_statements"]
    ] == [
        ("k = .FOO. 1", False),
        ("CALL mpi_ping", False),
        ("CALL missing", True),
        ("DO i = 1, SIZE(a) a(i) = x END DO", False),
    ]


def test_selection_and_export_follow_block_local_binding(tmp_path):
    source = RESIDENT / "entry_compilation/block_binding.f90"
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert result["selection"]["entries"] == 1
    export = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    assert export["callees"]["work::step"] == ["work::touch"]


def test_separate_dimension_keeps_array_specific_reachable(tmp_path):
    source = RESIDENT / "entry_compilation/separate_dimension.f90"
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert result["selection"]["entries"] == 1
    export = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    assert "work::vector" in export["callees"]["work::step"]


def test_runtime_module_mention_in_comment_does_not_import(tmp_path):
    source = tmp_path / "work.f90"
    source.write_text(
        dedent("""\
        module work
          ! No USE fort_scoped_memory here.
        end module
        """)
    )
    facts = ExportFacts(SourceEffects([source]))
    assert (
        facts.get_call_model().modules.resolver.find_module(
            "fort_scoped_memory"
        )
        is None
    )
