"""
An application described in TOML: its edits, the checks of a description, and
the examples under benchmarks/.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
from textwrap import dedent, indent

import pytest

from compiler.resident import build as resident_build
from compiler.resident.__main__ import main
from compiler.resident.application import (
    PHASE_CLOCK,
    Edit,
    GpuBuild,
    NativeBuild,
    PreparedApplication,
    _list_sources,
    _write_mains,
    apply_edit,
    check_inputs,
    find_source_of,
    load,
    make_native_options,
    prepare,
    remove_generated,
    snapshot_inputs,
)
from compiler.resident.build import (
    Library,
    Toolchain,
    configure_and_compile,
    write_cmake_lists,
)
from compiler.resident.project import Assumption, Selection, _qualify
from compiler.tests.native_support import require_cxx
from compiler.tests.resident_application_support import (
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

ROOT = Path(__file__).resolve().parents[2]

SOURCE = dedent("""\
    module m
    contains
      subroutine first(a)
        real :: a
        call helper(a)
        a = a + 1
      end subroutine first

      subroutine second(a)
        real :: a
        a = a + 1
      end subroutine second
    end module m
    """)


def apply_edit_to_source(**fields):
    return apply_edit(SOURCE, Edit(file="m.f90", **fields))


def test_edit_inserts_around_unique_anchor_in_routine():
    # "a = a + 1" occurs in both routines: confined to one, it is found once.
    text = apply_edit_to_source(
        routine="second",
        at="    a = a + 1\n",
        action="after",
        text="    a = 2 * a\n",
    )
    assert (
        """\
    a = a + 1
    a = 2 * a
  end subroutine second"""
        in text
    )
    with pytest.raises(ValueError, match="expected one"):
        apply_edit_to_source(at="    a = a + 1\n", action="after", text="x")


def test_replacement_keeps_what_it_replaces_where_it_says_original():
    # A CALL statement is replaced from the start of its line.
    text = apply_edit_to_source(
        routine="first",
        call="helper",
        action="replace",
        text="""\
    if (on) then
{original}
    end if""",
    )
    assert (
        """\
    if (on) then
    call helper(a)
    end if
"""
        in text
    )
    text = apply_edit_to_source(
        routine="first",
        between=["call helper", "a = a + 1"],
        action="replace",
        text="! gone",
    )
    assert "    ! gone\n  end subroutine first" in text


def test_between_keeps_source_layout_at_both_ends():
    source = dedent("""\
        ! start
          ELSE IF (ready) THEN ! first
            call helper( &
              a, b)
          ENDIF ! last
        ! done
        """)
    edit = Edit(
        file="m.f90",
        action="replace",
        between=("elseif(ready)then\n", "end if\n"),
        text="! before\n{original}! after\n",
    )
    assert apply_edit(source, edit) == dedent("""\
        ! start
        ! before
          ELSE IF (ready) THEN ! first
            call helper( &
              a, b)
          ENDIF ! last
        ! after
        ! done
        """)


def test_edit_adds_routine_before_another_or_at_module_end():
    text = apply_edit_to_source(
        routine="second",
        action="before",
        text=indent(
            dedent("""\
                subroutine third
                end subroutine third

                """),
            "  ",
        ),
    )
    assert text.index("subroutine third") < text.index("subroutine second(a)")
    text = apply_edit_to_source(
        module_end="m",
        action="before",
        text="""
  ! last
""",
    )
    assert text.endswith(
        dedent("""\
              end subroutine second

              ! last
            end module m
            """)
    )

    # Right before END MODULE, after the blank lines before it.
    spaced = apply_edit(
        SOURCE.replace("\nend module m", "\n\n\nend module m"),
        Edit(file="m.f90", module_end="m", action="before", text="  ! last\n"),
    )
    assert spaced.endswith(
        dedent("""\
              end subroutine second


              ! last
            end module m
            """)
    )


def test_what_compiler_writes_stands_on_lines_of_its_own_beside_place_and_indented_like_it():
    # Before the first line of the place, also where the place starts inside
    # that line.
    text = apply_edit_to_source(
        routine="first", at="a + 1", action="before", lines=("!$fort enter",)
    )
    assert (
        """\
    call helper(a)
    !$fort enter
    a = a + 1
  end subroutine first"""
        in text
    )

    # After its last line.
    text = apply_edit_to_source(
        routine="first",
        call="helper",
        action="after",
        lines=("x = 1", "y = 2"),
    )
    assert (
        """\
    call helper(a)
    x = 1
    y = 2
    a = a + 1
"""
        in text
    )

    # The END statement of a routine is a place.
    text = apply_edit_to_source(
        routine_end="first", action="before", lines=("!$fort end stay",)
    )
    assert (
        """\
    a = a + 1
  !$fort end stay
  end subroutine first"""
        in text
    )

    # A CALL statement is found in a function as in a subroutine, and only in
    # the routine the edit names.
    function = dedent("""\
        module m
        contains
          function f(a)
            call helper(a)
            f = a
          end function f
          subroutine s(a)
            call helper(a)
          end subroutine s
        end module m
        """)
    text = apply_edit(
        function,
        Edit(
            file="m.f90",
            action="before",
            routine="f",
            function=True,
            call="helper",
            lines=("!$fort enter",),
        ),
    )
    assert (
        """\
  function f(a)
    !$fort enter
    call helper(a)
"""
        in text
    )
    with pytest.raises(ValueError, match="m.f90: expected one call to helper"):
        apply_edit(
            function,
            Edit(
                file="m.f90",
                action="before",
                call="helper",
                lines=("!$fort enter",),
            ),
        )

    # No line goes into a statement that goes on, after its first line or before
    # its last.
    with pytest.raises(ValueError, match="a statement that goes on"):
        apply_edit(
            dedent("""\
                a = b + &
                    c
                """),
            Edit(file="m.f90", action="after", at="a = b", lines=("x = 1",)),
        )
    with pytest.raises(
        ValueError, match="a statement that goes on from the line before"
    ):
        apply_edit(
            dedent("""\
                if (on) &
                    call helper(a)
                """),
            Edit(
                file="m.f90",
                action="before",
                call="helper",
                lines=("!$fort enter",),
            ),
        )


def write_description(
    directory,
    text,
    *,
    sources=("m.f90",),
    program=None,
    variants=True,
    name="a",
) -> Path:
    """Write app.toml with the given sources and description tables."""
    path = directory / "app.toml"
    header = dedent(f"""\
        name = "{name}"
        sources = {json.dumps(sources)}
        program = "{program or sources[0]}"
        """)
    if variants:
        header += "[variants.default]\n"
    path.write_text(header + text)
    return path


def load_description(directory, text):
    return load(write_description(directory, text))


def load_build(directory, text):
    return load_description(directory, text).build


def test_description_names_what_compiler_writes_at_place(tmp_path):
    place = dedent("""\
        [[edit]]
        file = "m.f90"
        call = "helper"
        action = "before"
        """)

    # Preparation supplies automatic ends once the routines are known.
    opened = load_description(
        tmp_path,
        place
        + dedent("""\
            routine = "work"
            directive = "stay  if(on)"
            """),
    ).edits
    assert [(edit.lines, edit.routine_end) for edit in opened] == [
        (("!$fort stay if(on)",), None),
    ]
    ended = dedent("""\
        [[edit]]
        file = "m.f90"
        routine_end = "work"
        directive = "end stay"
        """)
    assert (
        len(
            load_description(
                tmp_path,
                place
                + dedent("""\
                    routine = "work"
                    directive = "stay"
                    """)
                + ended,
            ).edits
        )
        == 2
    )
    with pytest.raises(ValueError, match="no edit ends it"):
        load_description(tmp_path, place + 'directive = "stay"\n')
    assert load_description(tmp_path, place + 'checksum = ["A", "b"]\n').edits[
        0
    ].lines == (
        "write(*, '(a, es24.16)') 'checksum a: ', sum([real(A, kind=8)])",
        "write(*, '(a, es24.16)') 'checksum b: ', sum([real(b, kind=8)])",
    )
    assert not load_description(
        tmp_path, place + 'directive = "enter"\n'
    ).clocked
    assert load_description(tmp_path, place + 'phase = "loop"\n').clocked

    # A piece of code is a file of its own.
    (tmp_path / "piece.f90").write_text("    a = 2 * a\n")
    assert (
        load_description(tmp_path, place + 'template = "piece.f90"\n')
        .edits[0]
        .text
        == "    a = 2 * a\n"
    )
    for wrong, message in (
        ('text = "a = 2 * a"\n', "Unknown keys in edit: text"),
        ('directive = "entre"\n', "no residency directive"),
        ('phase = "a \\"quoted\\" one"\n', "a phase has a name"),
        ('report = "times"\n', "what is reported is the phases"),
        (
            dedent("""\
                directive = "enter"
                dump = ["a"]
                """),
            "needs one of",
        ),
        ("", "needs one of"),
    ):
        with pytest.raises(ValueError, match=message):
            load_description(tmp_path, place + wrong)
    with pytest.raises(ValueError, match="needs an action: before or after"):
        load_description(
            tmp_path,
            dedent("""\
                [[edit]]
                file = "m.f90"
                call = "helper"
                action = "replace"
                directive = "enter"
                """),
        )

    # Without a file, an edit applies to the one source its place is in; a
    # directive goes before its place.
    assert [
        (edit.file, edit.action)
        for edit in load_description(
            tmp_path,
            dedent("""\
                [[edit]]
                call = "helper"
                directive = "enter"
                """),
        ).edits
    ] == [("", "before")]

    # An edit of an option is one of the main program, whatever its file.
    assert load_description(
        tmp_path,
        dedent("""\
            [[edit]]
            option = "timing"
            call = "helper"
            action = "after"
            report = "phases"
            """),
    ).clocked


def prepare_stays(tmp_path, edits):
    for path in (RESIDENT / "stay_edits").glob("*.f90"):
        shutil.copy(path, tmp_path)
    description = write_description(
        tmp_path, edits, sources=("*.f90",), program="main.f90", name="stays"
    )
    prepared = prepare(
        load(description),
        {},
        tmp_path / "build",
        variant="default",
        fortran=require_fortran(),
    )
    return next(
        Path(row["resident"]).read_text()
        for row in prepared["sources"]
        if (row["original"] or "").endswith("m.f90")
    )


@pytest.mark.parametrize(
    "closing",
    [
        'routine = "step"\ncall = "output"',
        'file = "m.f90"\nroutine = "step"\ncall = "output"',
        'call = "output"',
        'at = "call output(a, n)"',
    ],
)
def test_stay_ends_once_in_routine_of_edit(tmp_path, closing):
    text = prepare_stays(
        tmp_path,
        dedent("""\
            [[edit]]
            routine = "run"
            at = "do t = 1, steps"
            directive = "stay"
            [[edit]]
            file = "m.f90"
            routine = "step"
            call = "solve"
            directive = "stay"
            [[edit]]
            directive = "end stay"
            """)
        + closing,
    )
    outer, inner = text.split("end subroutine run")
    for routine in (outer, inner):
        assert routine.count("call resident%begin_stay(") == 1
        assert routine.count("call resident%end_stay()") == 1
    assert outer.index("end do") < outer.index("call resident%end_stay()")
    assert (
        inner.index("end do")
        < inner.index("call resident%end_stay()")
        < inner.index("call output")
    )


def test_stay_ends_before_reduction_made_serial_in_another_routine(tmp_path):
    text = prepare_stays(
        tmp_path,
        dedent("""\
            [[edit]]
            routine = "outer"
            call = "inner"
            directive = "stay"
            [[edit]]
            call = "inner"
            action = "after"
            directive = "end stay"
            [[edit]]
            file = "m.f90"
            serial_reductions = ["s"]
            """),
    )
    assert text.count("call resident%end_stay()") == 1
    assert text.index("call inner") < text.index("call resident%end_stay()")
    assert "!$omp master" in text


@pytest.mark.parametrize(
    ("closing", "message"),
    [
        ('call = "step"', "no edit ends it in m::step"),
        (
            'file = "other.f90"\nroutine_end = "step"',
            "no edit ends it in m::step",
        ),
        ('call = "output"', "in 2 sources"),
        ('routine_end = "step"', "in 2 sources"),
        (
            'file = "m.f90"\nroutine_end = "step"\naction = "after"',
            "outside any routine",
        ),
    ],
)
def test_stay_without_named_routine_needs_unique_end_in_same_routine(
    tmp_path, closing, message
):
    (tmp_path / "other.f90").write_text(
        dedent("""\
            module other
            contains
              subroutine step
                call output()
              end subroutine
            end module
            """)
    )
    with pytest.raises(ValueError, match=message):
        prepare_stays(
            tmp_path,
            dedent("""\
                [[edit]]
                call = "solve"
                directive = "stay"
                [[edit]]
                directive = "end stay"
                """)
            + closing,
        )


def test_automatic_end_uses_source_found_by_opening_call(tmp_path):
    (tmp_path / "other.f90").write_text(
        dedent("""\
            module other
            contains
              subroutine step
                call other_work()
              end subroutine
            end module
            """)
    )
    text = prepare_stays(
        tmp_path,
        dedent("""\
            [[edit]]
            routine = "step"
            call = "solve"
            directive = "stay"
            [[edit]]
            call = "other_work"
            directive = "stay"
            [[edit]]
            file = "other.f90"
            routine_end = "step"
            directive = "end stay"
            """),
    )
    assert text.count("call resident%end_stay()") == 1
    assert text.index("call output") < text.index("call resident%end_stay()")


def test_automatic_end_precedes_contains_and_stays_inside_internal_routine(
    tmp_path,
):
    text = prepare_stays(
        tmp_path,
        dedent("""\
            [[edit]]
            routine = "outer"
            call = "inner"
            directive = "stay"
            [[edit]]
            routine = "outer"
            call = "compute"
            directive = "stay"
            """),
    )
    outer, inner = text.split("subroutine outer", 1)[1].split("contains", 1)
    assert outer.index("call inner") < outer.index("call resident%end_stay()")
    assert (
        inner.index("call compute")
        < inner.index("call resident%end_stay()")
        < inner.index("end subroutine inner")
    )


@pytest.mark.parametrize("call", ["step", "solve"])
def test_explicit_end_requires_preceding_stay_in_same_routine(tmp_path, call):
    with pytest.raises(ValueError, match="unmatched end stay"):
        prepare_stays(
            tmp_path,
            dedent(f"""\
                [[edit]]
                routine = "step"
                call = "output"
                directive = "stay"
                [[edit]]
                call = "{call}"
                directive = "end stay"
                """),
        )


@pytest.mark.parametrize("place", ['call = "output"', 'at = "call output"'])
def test_end_stay_rejects_repeated_place_in_another_source(tmp_path, place):
    (tmp_path / "other.f90").write_text(
        dedent("""\
            subroutine other
              call output()
              call output()
            end subroutine
            """)
    )
    with pytest.raises(ValueError, match="expected one .*output"):
        prepare_stays(
            tmp_path,
            dedent(f"""\
                [[edit]]
                call = "solve"
                directive = "stay"
                [[edit]]
                {place}
                directive = "end stay"
                """),
        )


def test_edit_says_who_gets_it(tmp_path):
    place = dedent("""\
        call = "helper"
        action = "before"
        checksum = ["a"]
        """)

    # The GPU build alone, unless the edit lists both builds, by name or by
    # pattern.
    for builds, both in (
        ("", False),
        ('builds = ["gpu"]\n', False),
        ('builds = ["native", "gpu"]\n', True),
        ('builds = ["gpu", "native"]\n', True),
        ('builds = ["*"]\n', True),
    ):
        application = load_description(tmp_path, "[[edit]]\n" + builds + place)
        assert (len(application.patches), len(application.edits)) == (
            (1, 0) if both else (0, 1)
        )

    # Or the executables that list the option it names: the edits of an option
    # keep their order.
    application = load_description(
        tmp_path,
        dedent("""\
            [[edit]]
            option = "sums"
            """)
        + place
        + "[[edit]]\n"
        + place
        + dedent("""\
            [[edit]]
            option = "sums"
            call = "helper"
            action = "after"
            checksum = ["a"]
            """),
    )
    assert (len(application.patches), len(application.edits)) == (0, 1)
    assert [edit.action for edit in application.option_edits["sums"]] == [
        "before",
        "after",
    ]
    for wrong, message in (
        (
            'builds = ["native"]\n',
            "an edit of the native build is one of both builds",
        ),
        (
            'builds = ["cpu", "gpu"]\n',
            "builds lists native and gpu, or patterns of them: cpu",
        ),
        ("builds = []\n", "builds lists native and gpu"),
        ('builds = "gpu"\n', "edit: builds is a list of strings"),
        (
            dedent("""\
                builds = ["gpu"]
                option = "sums"
                """),
            "executables that list an option get its edits",
        ),
        ('option = ""\n', "edit needs option, a string"),
        (
            dedent("""\
                option = "sums"
                action = "replace"
                """),
            "edit of the option sums needs an action",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            load_description(
                tmp_path,
                "[[edit]]\n"
                + wrong
                + (
                    dedent("""\
                        call = "helper"
                        checksum = ["a"]
                        """)
                    if "action" in wrong
                    else place
                ),
            )


def test_build_table_is_of_both_builds_and_its_gpu_table_adds_for_gpu_build_alone(
    tmp_path,
):
    build = load_build(
        tmp_path,
        dedent("""\
            [build]
            extra_sources = ["c.c"]
            link = ["m"]
            [build.gpu]
            extra_sources = ["adapter.f90"]
            link = ["CUDA::cudart"]
            """),
    )
    assert (build.extra_sources, build.link) == (("c.c",), ("m",))
    assert build.gpu == GpuBuild(("adapter.f90",), ("CUDA::cudart",))
    assert (
        load_build(
            tmp_path,
            dedent("""\
                [build]
                link = ["m"]
                """),
        ).gpu
        == GpuBuild()
    )
    for wrong, message in (
        (
            dedent("""\
                [build.native]
                link = ["m"]
                """),
            "the native build has nothing of its own",
        ),
        (
            dedent("""\
                [build]
                gpu = ["m"]
                """),
            "build.gpu is a table",
        ),
        (
            dedent("""\
                [build.gpu]
                libraries = ["m"]
                """),
            "Unknown keys in build.gpu: libraries",
        ),
        (
            dedent("""\
                [build.gpu]
                link = "m"
                """),
            "build.gpu: link is a list of strings",
        ),
        (
            dedent("""\
                [build.gpu]
                extra_sources = ["solver:src/binding.f90"]
                """),
            "not described",
        ),
        (
            dedent("""\
                [build]
                gpu_link = ["m"]
                """),
            "Unknown keys in build: gpu_link",
        ),
        (
            dedent("""\
                [build]
                extra = ["c.c"]
                """),
            "Unknown keys in build: extra",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            load_build(tmp_path, wrong)


def test_native_build_has_options_of_release_build_where_build_is_not_strict(
    tmp_path,
):
    build = load_build(
        tmp_path,
        dedent("""\
            [build]
            fortran_options = ["-O3", "-fopenmp"]
            [build.native]
            fortran_options = ["-O3", "-ffast-math", "-flto=auto"]
            c_options = ["-O3", "-flto=auto"]
            link_options = ["-ffast-math", "-flto=auto"]
            """),
    )
    assert build.native == NativeBuild(
        ("-O3", "-ffast-math", "-flto=auto"),
        ("-O3", "-flto=auto"),
        ("-ffast-math", "-flto=auto"),
    )
    assert (
        load_build(
            tmp_path,
            dedent("""\
                [build]
                fortran_options = ["-O3"]
                """),
        ).native
        == NativeBuild()
    )
    for wrong, message in (
        (
            dedent("""\
                [build]
                native = ["-O3"]
                """),
            "build.native is a table",
        ),
        (
            dedent("""\
                [build.native]
                fortran_options = "-O3"
                """),
            "build.native: fortran_options is a list",
        ),
        (
            dedent("""\
                [build.native]
                extra_sources = ["c.c"]
                """),
            "Unknown keys in build.native: extra_sources",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            load_build(tmp_path, wrong)

    # A strict build compiles the control like the GPU build; one that is not,
    # as the application's own does.
    assert make_native_options(build, strict_fp=True) == {}
    assert make_native_options(
        load_build(
            tmp_path,
            dedent("""\
                [build]
                fortran_options = ["-O3"]
                """),
        ),
        strict_fp=False,
    ) == {
        "fortran_options": None,
        "c_options": None,
        "link_options": (),
    }
    sources = (tmp_path / "a.f90", tmp_path / "c.c")
    text = write_cmake_lists(
        "a",
        [
            Library(
                "native", sources, **make_native_options(build, strict_fp=False)
            ),
            Library("resident", sources),
        ],
        [
            resident_build.Executable(
                "app-native", tmp_path / "n.f90", "native"
            ),
            resident_build.Executable("app", tmp_path / "m.f90", "resident"),
        ],
        fortran_options=build.fortran_options,
        strict_fp=False,
    )
    native, resident = (
        next(
            line
            for line in text.splitlines()
            if line.startswith(f"target_compile_options({name}")
        )
        for name in ("native_objects", "resident_objects")
    )
    assert "Fortran>:-cpp;-O3;-ffast-math;-flto=auto>" in native
    assert "C,CXX>:-O3;-flto=auto>" in native
    assert "Fortran>:-cpp;-O3;-fopenmp>" in resident
    assert "-ffast-math" not in resident
    assert "-flto" not in resident
    assert (
        "target_compile_options(app-native PRIVATE -cpp -O3 -ffast-math -flto=auto)"
        in text
    )
    assert (
        "target_link_options(app-native PRIVATE -ffast-math -flto=auto)" in text
    )
    assert "target_compile_options(app PRIVATE -cpp -O3 -fopenmp)" in text
    assert "target_link_options(app " not in text


def test_edit_without_file_applies_to_source_its_place_is_in(tmp_path):
    texts = {
        tmp_path / "a.f90": dedent("""\
            subroutine work
            call helper
            end subroutine
            """),
        tmp_path / "b.f90": dedent("""\
            subroutine rest
            call other
            end subroutine
            """),
    }
    edit = Edit(
        file="",
        action="before",
        routine="work",
        call="helper",
        lines=("!$fort enter",),
    )
    assert find_source_of(texts, edit) == tmp_path / "a.f90"
    assert (
        find_source_of(
            texts,
            Edit(
                file="", action="before", call="other", lines=("!$fort close",)
            ),
        )
        == tmp_path / "b.f90"
    )

    # A place that no source has, or that two have, needs the file named.
    with pytest.raises(ValueError, match="in 0 sources"):
        find_source_of(
            texts,
            Edit(
                file="",
                action="before",
                call="nothing",
                lines=("!$fort close",),
            ),
        )
    texts[tmp_path / "c.f90"] = dedent("""\
        subroutine again
        call helper
        end subroutine
        """)
    with pytest.raises(ValueError, match="in 2 sources: a.f90, c.f90"):
        find_source_of(
            texts,
            Edit(
                file="", action="before", call="helper", lines=("!$fort enter",)
            ),
        )


def test_directive_among_edits_of_main_program_becomes_code_in_resident_executable(
    tmp_path,
):
    (tmp_path / "main.f90").write_text(
        dedent("""\
            program p
            call work
            end program
            """)
    )
    description = write_description(
        tmp_path,
        dedent("""\
            [[executable]]
            name = "a"
            kind = "gpu"
            options = ["stay"]
            [[executable]]
            name = "a-native"
            kind = "native"
            options = ["stay"]
            [[edit]]
            option = "stay"
            call = "work"
            action = "before"
            directive = "enter"
            """),
        sources=("main.f90",),
    )
    program = str(tmp_path / "main.f90")
    # Writing the mains reads only the program and its source.
    prepared: PreparedApplication = {
        "version": 1,
        "application": "",
        "variant": "",
        "inputs": {},
        "sources": [
            {
                "original": program,
                "resident": program,
                "changed": False,
                "sha256": "",
            }
        ],
        "program": program,
        "entry_directories": [],
        "packages": "",
        "yields": {
            "compiled": {},
            "host": {},
            "sequential": {},
            "accesses": {},
            "gather_accesses": {},
            "leaves": [],
            "publishes": [],
            "rejected": [],
        },
    }
    mains = _write_mains(load(description), prepared, tmp_path)

    # The native executable keeps the comment; the resident one starts its stay
    # on the device there.
    assert (
        dedent("""\
            !$fort enter
            call work
            """)
        in mains["a-native"].read_text()
    )
    assert "!$fort" not in mains["a"].read_text()
    assert "begin_epoch" in mains["a"].read_text()


def test_serial_reduction_reads_complete_directive():
    source = dedent("""\
        !$omp do red& ! sum
        ! ordinary comment
        !$omp&uction(+:s)
        do i = 1, n
          s = s + a(i)
        end do
        !$omp end &
        !$omp& do
        """)
    text = apply_edit(
        source, Edit(file="m.f90", action="replace", serial=("s",))
    )
    assert "!$omp master" in text
    assert "!$fort reduction(+: s)" in text
    assert "! ordinary comment" in text
    assert "!$omp barrier" in text
    assert "!$omp&" not in text


def test_openmp_loops_that_sum_scalar_are_run_by_one_thread_on_request(
    tmp_path,
):
    source = dedent("""\
        subroutine mean(a, n, s, t)
          !$omp parallel
          !$omp do reduction(+:s)
          do i = 1, n
            s = s + a(i)
          end do
          !$omp end do
          !$omp do reduction(max: t)
          do i = 1, n
            t = max(t, a(i))
          end do
          !$omp end do
          !$omp end parallel
        end subroutine mean
        """)
    text = apply_edit(
        source,
        Edit(file="m.f90", action="replace", routine="mean", serial=("S",)),
    )
    assert text == source.replace(
        "  !$omp do reduction(+:s)\n",
        """\
  !$omp master
  !$fort reduction(+: s)
""",
    ).replace(
        "  !$omp end do\n  !$omp do",
        """\
  !$omp end master
  !$omp barrier
  !$omp do""",
    )
    with pytest.raises(ValueError, match="no OpenMP loop sums u"):
        apply_edit(source, Edit(file="m.f90", action="replace", serial=("u",)))
    with pytest.raises(ValueError, match="more clauses than its reduction"):
        apply_edit(
            source.replace("reduction(+:s)", "reduction(+:s) schedule(static)"),
            Edit(file="m.f90", action="replace", serial=("s",)),
        )
    description = write_description(
        tmp_path,
        dedent("""\
            [[edit]]
            builds = ["native", "gpu"]
            file = "m.f90"
            routine = "mean"
            serial_reductions = ["s"]
            """),
    )
    assert load(description).patches[0].serial == ("s",)


def test_program_prints_time_of_phases_that_its_description_names(
    tmp_path,
):
    (tmp_path / "main.f90").write_text(
        dedent("""\
            program p
            integer :: step
            print *, 'start'
            do step = 1, 3
              print *, 'work'
              print *, 'rest'
            end do
            print *, 'done'
            end program
            """)
    )
    description = write_description(
        tmp_path,
        dedent("""\
            [[executable]]
            name = "a"
            kind = "native"
            options = ["timing"]
            """)
        + "".join(
            dedent(f"""\
                [[edit]]
                option = "timing"
                at = "print *, '{place}'"
                action = "{action}"
                {what}
                """)
            for place, action, what in (
                ("start", "before", 'phase = "setup"'),
                ("work", "before", 'phase = "work"'),
                ("rest", "before", 'phase = "rest"'),
                ("done", "after", 'report = "phases"'),
            )
        ),
        sources=("main.f90",),
    )
    text = (tmp_path / "main.f90").read_text()
    for edit in load(description).option_edits["timing"]:
        text = apply_edit(text, edit)
    (tmp_path / "timed.f90").write_text(text)
    clock = ROOT / "compiler/runtime" / PHASE_CLOCK
    subprocess.run(
        [require_fortran(), str(clock), "timed.f90", "-o", "timed"],
        cwd=tmp_path,
        check=True,
    )
    printed = subprocess.run(
        ["./timed"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.splitlines()

    # Each phase once, in the order they first began, after everything the
    # program prints itself.
    assert [line.split(":")[0].strip() for line in printed[-3:]] == [
        "Wall clock time for setup",
        "Wall clock time for work",
        "Wall clock time for rest",
    ]
    assert all(float(line.split(":")[1]) >= 0 for line in printed[-3:])
    assert printed[-4].strip() == "done"


def test_edit_can_list_arrays_to_write_out_whole_where_they_are_allocated(
    tmp_path,
):
    (tmp_path / "fields.f90").write_text(
        dedent("""\
            module fields
            real(8), allocatable :: average(:,:)
            end module
            """)
    )
    (tmp_path / "main.f90").write_text(
        dedent("""\
            program p
            use fields
            real, allocatable :: u(:), unused(:)
            allocate(u(-1:2), average(2,3))
            u = [1., 2., 3., 4.]
            average = 0.5d0
            print *, 'done'
            end program
            """)
    )
    description = write_description(
        tmp_path,
        dedent("""\
            [[executable]]
            name = "a"
            kind = "native"
            options = ["fields"]
            [[edit]]
            option = "fields"
            file = "main.f90"
            at = "print *, 'done'"
            action = "before"
            dump = ["u", "unused", "fields::average"]
            """),
        sources=("fields.f90", "main.f90"),
        program="main.f90",
    )
    (edit,) = load(description).option_edits["fields"]
    text = apply_edit((tmp_path / "main.f90").read_text(), edit)
    assert "  use fields, only: fort_dump_average => average\n" in text
    assert text.index("end block") < text.index("print *, 'done'")
    (tmp_path / "dumping.f90").write_text(text)
    subprocess.run(
        [require_fortran(), "fields.f90", "dumping.f90", "-o", "dumping"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./dumping"], cwd=tmp_path, check=True)

    # Each allocated array as its bytes, beside its storage size, shape and
    # bounds; nothing of the others.
    assert sorted(path.name for path in tmp_path.glob("fields-*")) == [
        "fields-average.bin",
        "fields-average.shape",
        "fields-u.bin",
        "fields-u.shape",
    ]
    assert (tmp_path / "fields-u.shape").read_text().split() == [
        "32",
        "4",
        "-1",
        "2",
    ]
    assert (tmp_path / "fields-average.shape").read_text().split() == [
        "64",
        "2",
        "3",
        "1",
        "1",
        "2",
        "3",
    ]
    assert (tmp_path / "fields-average.bin").stat().st_size == 6 * 8

    # An edit says what it inserts in one way.
    description.write_text(description.read_text() + 'directive = "close"\n')
    with pytest.raises(ValueError, match="needs one of template, directive"):
        load(description)


def test_module_that_application_build_generates_goes_with_calls_of_what_it_imports():
    source = dedent("""\
        program p
          use BuildInfo, only: PrintBuildInfo
          use, intrinsic :: iso_fortran_env, only: output_unit
          if (master) call PrintBuildInfo(output_unit)
          call PrintBuildInfo( &
             6)
          print *, 'PrintBuildInfo'
          call work
        end program
        """)
    assert remove_generated(source, ["buildinfo"], "p.f90") == dedent("""\
        program p
          use, intrinsic :: iso_fortran_env, only: output_unit
          print *, 'PrintBuildInfo'
          call work
        end program
        """)

    # An imported routine is called by the name the USE statement gives it.
    renamed = dedent("""\
        program p
        use BuildInfo, only: show => PrintBuildInfo
        call show(6)
        end program
        """)
    assert remove_generated(renamed, ["BuildInfo"], "p.f90") == dedent("""\
        program p
        end program
        """)

    # Sources that do not use the module, as at a revision from before it, stay
    # as they are.
    assert remove_generated(
        dedent("""\
            program p
            call work
            end program
            """),
        ["BuildInfo"],
        "p.f90",
    ) == dedent("""\
        program p
        call work
        end program
        """)
    for wrong, message in (
        ("use BuildInfo\n", "USE BuildInfo lists nothing it imports"),
        (
            dedent("""\
                use BuildInfo, only: text
                print *, text
                """),
            "text of the generated module BuildInfo stands elsewhere than in a CALL statement",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            remove_generated(
                f"""\
program p
{wrong}end program
""",
                ["BuildInfo"],
                "p.f90",
            )


def test_description_is_checked_where_it_is_read(tmp_path):
    write = partial(
        write_description,
        tmp_path,
        sources=("a.f90",),
        variants=False,
        name="app",
    )
    assert load(write("[variants.default]\n")).sources == ("a.f90",)

    # The routines of assumed conditions are selected like those that are only
    # named.
    described = load(
        write(
            dedent("""\
                [selection]
                routines = ["step", "grid::*"]
                inline = ["halo"]
                [[assume]]
                routines = ["walls"]
                conditions = ["kind == 1"]
                """)
        )
    )
    assert described.selection == Selection(
        ("step", "grid::*"),
        ("halo",),
        (Assumption(("walls",), ("kind == 1",)),),
    )
    assert "walls" in described.selection.selected
    assert load(
        write(
            dedent("""\
                [selection]
                reach = ["step"]
                """)
        )
    ).selection == Selection((), reach=("step",))
    assert load(
        write(
            dedent("""\
                [selection]
                reorder_sums = ["*"]
                """)
        )
    ).selection == Selection((), reorder_sums=("*",))
    assert load(write('generated = ["BuildInfo"]\n')).generated == (
        "BuildInfo",
    )
    assert load(write('outside_code = ["MPI_*"]\n')).selection == Selection(
        (), outside_code=("MPI_*",)
    )

    (tmp_path / "bare.toml").write_text(
        dedent("""\
            sources = ["a.f90"]
            program = "a.f90"
            """)
    )
    with pytest.raises(ValueError, match="bare.toml needs name, a string"):
        load(tmp_path / "bare.toml")


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        pytest.param(
            '[selection]\nprocedures = ["step"]\n',
            "Unknown keys in selection: procedures",
            id="old selection key",
        ),
        pytest.param(
            '[[assume]]\nprocedures = ["step"]\nconditions = ["mode == 1"]\n',
            "Unknown keys in assume: procedures",
            id="old assumption key",
        ),
        pytest.param(
            '[[edit]]\nprocedure = "step"\n',
            "Unknown keys in edit: procedure",
            id="old edit scope",
        ),
        pytest.param(
            '[[edit]]\nprocedure_end = "step"\n',
            "Unknown keys in edit: procedure_end",
            id="old edit location",
        ),
        pytest.param(
            dedent("""\
                [selection]
                routines = []
                floor = 3
                """),
            "Unknown keys in selection",
            id="unknown selection key",
        ),
        pytest.param(
            dedent("""\
                [[assume]]
                routines = ["step"]
                """),
            "assume names routines and the conditions",
            id="missing conditions",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "a.f90"
                action = "after"
                directive = "enter"
                """),
            "locates no place",
            id="missing edit location",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "a.f90"
                module_end = "m"
                action = "after"
                directive = "enter"
                """),
            "goes before its END MODULE",
            id="after module end",
        ),
        pytest.param(
            dedent("""\
                [build]
                include = ["solver:include"]
                """),
            "not described",
            id="unknown include input",
        ),
        pytest.param(
            dedent("""\
                [inputs.suite]
                sha256 = "0"
                revision = "0"
                """),
            "a digest, not a revision",
            id="digest and revision",
        ),
        # A list is a list of strings, and what has to be there is.
        pytest.param(
            dedent("""\
                [selection]
                routines = "step"
                """),
            "selection: routines is a list of strings",
            id="routines string",
        ),
        pytest.param(
            dedent("""\
                [variants.dp]
                define = ["DOUBLE"]
                """),
            "Unknown keys in variants.dp: define",
            id="unknown variant key",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                builds = ["*"]
                file = "a.f90"
                call = "f"
                action = "after"
                checksum = "ab"
                """),
            "edit: checksum is a list of strings",
            id="checksum string",
        ),
        pytest.param(
            dedent("""\
                [[executable]]
                name = "a"
                kind = "native"
                [[executable]]
                name = "a"
                kind = "gpu"
                """),
            "Two executables are called a",
            id="duplicate executable",
        ),
        pytest.param(
            dedent("""\
                [[executable]]
                name = "a"
                kind = "resident"
                """),
            "needs its kind: native or gpu",
            id="executable kind",
        ),
        pytest.param(
            dedent("""\
                [[executable]]
                name = "a"
                kind = "gpu"
                options = ["timing"]
                """),
            "list options that no edit is of: timing",
            id="unused option",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "solver:x.f90"
                call = "f"
                action = "after"
                directive = "close"
                """),
            "not described: solver",
            id="unknown edit input",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "a.f90"
                call = "f"
                action = "after"
                directive = "enter budget"
                """),
            "no residency directive: 'enter budget'",
            id="unknown directive",
        ),
        pytest.param(
            dedent("""\
                [inputs.suite]
                clean = "no"
                """),
            "inputs.suite: clean is true or false",
            id="clean string",
        ),
        pytest.param(
            dedent("""\
                [selection]
                minimum_nests = "131"
                """),
            "selection: minimum_nests is a whole number",
            id="minimum nests string",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "a.f90"
                call = "f"
                action = "replace"
                template = 3
                """),
            "edit needs template, a string",
            id="numeric template",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "a.f90"
                between = "ab"
                directive = "enter"
                """),
            "edit: between is a list of strings",
            id="between string",
        ),
        pytest.param(
            dedent("""\
                [[edit]]
                file = "a.f90"
                call = "f"
                function = "yes"
                directive = "enter"
                """),
            "edit: function is true or false",
            id="function string",
        ),
    ],
)
def test_description_rejects_invalid_table(tmp_path, wrong, message):
    path = write_description(
        tmp_path, wrong, sources=("a.f90",), variants=False, name="app"
    )
    with pytest.raises(ValueError, match=message):
        load(path)


def test_archive_input_is_checked_against_its_digest_and_unpacked_without_its_top_directory(
    tmp_path,
):
    tree = tmp_path / "tree"
    for name, text in (
        ("suite-1.0/src/a.f90", "! kept\n"),
        ("suite-1.0/src/notes.txt", "suffix not copied\n"),
        ("suite-1.0/doc/b.f90", "not in the copy list\n"),
    ):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    archive = tmp_path / "suite.tar.gz"
    with tarfile.open(archive, "w:gz") as members:
        members.add(tree / "suite-1.0", arcname="suite-1.0")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    def snapshot_suite(given, sha256=digest):
        path = tmp_path / "app.toml"
        path.write_text(
            dedent(f"""\
                name = "app"
                sources = ["suite:src/a.f90"]
                program = "suite:src/a.f90"
                [inputs.suite]
                sha256 = "{sha256}"
                copy = ["src"]
                suffixes = [".f90"]
                """)
        )
        output = tmp_path / "snapshot"
        shutil.rmtree(output, ignore_errors=True)
        return snapshot_inputs(load(path), {"suite": given}, output, ["suite"])

    paths, records = snapshot_suite(archive)
    assert sorted(
        path.relative_to(paths["suite"]).as_posix()
        for path in paths["suite"].rglob("*")
        if path.is_file()
    ) == ["src/a.f90"]
    assert records["suite"][0]["original"]["path"] == f"{archive}:src/a.f90"
    with pytest.raises(ValueError, match="must be the archive with sha256"):
        snapshot_suite(archive, sha256="0" * 64)
    with pytest.raises(ValueError, match="must be the archive"):
        snapshot_suite(tree)

    # A member that would land outside the directory it is unpacked into is
    # refused.
    unsafe = tmp_path / "unsafe.tar"
    with tarfile.open(unsafe, "w") as members:
        members.add(tree / "suite-1.0/src/a.f90", arcname="../a.f90")
    with pytest.raises(ValueError, match="unpacks safely"):
        snapshot_suite(
            unsafe, sha256=hashlib.sha256(unsafe.read_bytes()).hexdigest()
        )


def test_routine_in_main_program_is_selected_alone_with_header_from_include_directory(
    tmp_path, capsys
):
    (tmp_path / "include").mkdir()
    (tmp_path / "include/sizes.h").write_text("#define N 64\n")
    (tmp_path / "main.F90").write_text(
        dedent("""\
            #include <sizes.h>
            program scale
              implicit none
              real(8), allocatable :: a(:)
              allocate(a(N))
              a = 1
              call twice(N, a)
              print *, sum(a)
            contains
              subroutine twice(n, a)
                integer :: n
                real(8) :: a(n)
                integer :: i
                do i = 1, n
                  a(i) = 2 * a(i)
                end do
              end subroutine twice
            end program scale
            """)
    )

    def describe(routine, include='include = ["include"]\n'):
        path = tmp_path / "scale.toml"
        path.write_text(
            f"""\
name = "scale"
sources = ["main.F90"]
program = "main.F90"
[variants.default]
[selection]
routines = ["{routine}"]
minimum_nests = 1
[build]
{include}"""
        )
        return path

    prepare(
        load(describe("$program::scale::twice")),
        {},
        tmp_path / "prepared",
        variant="default",
        fortran=require_fortran(),
    )

    # A routine is also named by its name alone, or after the routine it
    # stands in.
    for number, name in enumerate(("twice", "scale::twice")):
        prepared = prepare(
            load(describe(name)),
            {},
            tmp_path / f"named-{number}",
            variant="default",
            fortran=require_fortran(),
        )
        assert prepared["yields"]["compiled"] == {"scale::twice": 1}
    with pytest.raises(RuntimeError, match="Preprocessing failed"):
        prepare(
            load(describe("$program::scale::twice", include="")),
            {},
            tmp_path / "unfound",
            variant="default",
            fortran=require_fortran(),
        )

    # The driver reports a compiler error in one line.
    with pytest.raises(SystemExit):
        main(
            [
                str(describe("$program::scale::thrice")),
                "--output",
                str(tmp_path / "missing"),
                "--fortran",
                require_fortran(),
                "--prepare-only",
            ]
        )
    assert (
        capsys.readouterr().err
        == "error: Resident routine is unavailable: $program::scale::thrice\n"
    )

    # Even with --compare the output must be new.
    earlier = tmp_path / "prepared"
    record = (earlier / "prepared.json").read_bytes()
    with pytest.raises(SystemExit):
        main(
            [
                str(describe("$program::scale::twice")),
                "--output",
                str(earlier),
                "--fortran",
                require_fortran(),
                "--prepare-only",
                "--compare",
                str(earlier),
            ]
        )
    assert "File exists" in capsys.readouterr().err
    assert (earlier / "prepared.json").read_bytes() == record

    # It compares a preparation with an earlier one where asked to.
    main(
        [
            str(describe("$program::scale::twice")),
            "--output",
            str(tmp_path / "again"),
            "--fortran",
            require_fortran(),
            "--prepare-only",
            "--compare",
            str(tmp_path / "prepared"),
        ]
    )
    assert (
        f"The preparation yields what the one in {tmp_path / 'prepared'} does\n"
        in capsys.readouterr().out
    )
    with pytest.raises(SystemExit):
        main(
            [
                str(describe("$program::scale::twice")),
                "--output",
                str(tmp_path / "again"),
                "--fortran",
                require_fortran(),
                "--build-prepared",
                "--compare",
                str(tmp_path / "prepared"),
            ]
        )
    assert (
        capsys.readouterr().err
        == "error: Only a preparation is compared with an earlier one\n"
    )


def test_name_matches_qualified_names_of_routine():
    units = {"$program", "$external", "walls"}
    programs = {
        "box": dedent("""\
            contains
              subroutine report(a)
              pure function mean(a)
            """)
    }
    elsewhere = dedent("""\
        module walls
        contains
        subroutine stress(a)
        contains
        subroutine face(a)
        subroutine mean(a)
        """)

    def qualify_name(name):
        return _qualify(name, units, programs, elsewhere)

    # Whichever module holds it, and whichever routine holds its host.
    assert (qualify_name("Stress"), qualify_name("stress::face")) == (
        "*::Stress",
        "*::stress::face",
    )

    # A name that begins with a module, a pattern or what stands for no module
    # is taken as it is.
    for name in (
        "walls::stress",
        "walls::*",
        "*::face",
        "$external::solve",
        "$program::box::report",
    ):
        assert qualify_name(name) == name

    # The main program itself, and a routine that only the main program holds.
    assert (qualify_name("box"), qualify_name("report")) == (
        "$program::box",
        "$program::box::report",
    )
    assert qualify_name("mean") == "*::mean"


def test_source_is_one_file_however_description_spells_its_path(tmp_path):
    for name, module in (
        ("app/one/util.f90", "one"),
        ("app/two/util.f90", "two"),
        ("shared/grid.f90", "grid"),
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(
            dedent(f"""\
                module {module}
                contains
                subroutine s()
                  call work()
                end subroutine s
                end module {module}
                """)
        )
    (tmp_path / "app/main.f90").write_text(
        dedent("""\
            program p
            end program
            """)
    )
    (tmp_path / "app/note.f90").write_text("  ! rewritten\n")
    (tmp_path / "app/app.toml").write_text(
        dedent("""\
            name = "a"
            sources = ["one/util.f90", "two/util.f90", "../shared/grid.f90", "main.f90"]
            program = "main.f90"
            [variants.default]
            """)
        # Of two sources of one name, the one the rewrite names by its path.
        + dedent("""\
            [[rewrite]]
            file = "one/util.f90"
            call = "work"
            action = "before"
            template = "note.f90"
            """)
        # A source beside the description's directory, by its name.
        + dedent("""\
            [[edit]]
            file = "grid.f90"
            call = "work"
            action = "before"
            directive = "publish"
            """)
    )
    prepare(
        load(tmp_path / "app/app.toml"),
        {},
        tmp_path / "prepared",
        variant="default",
        fortran=require_fortran(),
    )
    sources = json.loads(
        (tmp_path / "prepared/resident/prepared.json").read_text()
    )["sources"]
    changed = {
        Path(row["original"]).relative_to(tmp_path).as_posix(): Path(
            row["resident"]
        ).read_text()
        for row in sources
        if row["changed"]
    }
    assert set(changed) == {"app/one/util.f90", "shared/grid.f90"}
    assert "  ! rewritten\n  call work()" in changed["app/one/util.f90"]
    assert "resident%publish()" in changed["shared/grid.f90"]


def test_compiler_is_path_or_name_looked_up_on_path_as_shell_would(
    tmp_path, monkeypatch
):
    tools, work = tmp_path / "tools", tmp_path / "work"
    for directory in (tools, work / "bin"):
        directory.mkdir(parents=True)
    for tool in (
        tools / "fc",
        tools / "cxx",
        tools / "nvcc",
        work / "bin" / "cxx",
        work / "cxx",
    ):
        tool.write_text("#!/bin/sh\n")
        tool.chmod(0o755)
    (tools / "wrapper").symlink_to(tools / "cxx")
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.chdir(work)

    def resolve(cxx):
        return Toolchain.resolve(
            fortran="fc", cxx=cxx, nvcc="nvcc", architecture="86"
        )

    # Only a bare name searches PATH.
    assert resolve("cxx").cxx == tools / "cxx"
    assert resolve("bin/cxx").cxx == work / "bin/cxx"
    assert resolve("./cxx").cxx == work / "cxx"
    with pytest.raises(FileNotFoundError, match="No such compiler: missing"):
        resolve("missing")

    # Keep a wrapper's name for ccache, even when PATH changes before the build.
    toolchain = resolve("wrapper")
    monkeypatch.setenv("PATH", "")

    # CMake, which runs in the build directory, is given each compiler's path.
    commands = []
    monkeypatch.setattr(
        resident_build,
        "run_logged",
        lambda argv, *rest, **options: commands.append(argv),
    )
    configure_and_compile(tmp_path / "project", toolchain=toolchain)
    assert {
        f"-DCMAKE_Fortran_COMPILER={tools / 'fc'}",
        f"-DCMAKE_CXX_COMPILER={tools / 'wrapper'}",
        f"-DCMAKE_CUDA_COMPILER={tools / 'nvcc'}",
        f"-DCMAKE_CUDA_HOST_COMPILER={tools / 'wrapper'}",
    } <= set(commands[0])


def test_build_step_that_runs_too_long_is_stopped_and_says_where_it_was(
    tmp_path,
):
    with pytest.raises(RuntimeError) as raised:
        resident_build.run_logged(
            [
                "sh",
                "-c",
                "echo '-- Detecting CUDA compiler ABI info'; echo; exec sleep 30",
            ],
            tmp_path,
            "configure",
            timeout=1,
        )
    assert str(raised.value) == (
        f"configure took more than 1 seconds; inspect {tmp_path / 'configure.log'}; "
        "its last line: -- Detecting CUDA compiler ABI info"
    )
    receipt = json.loads((tmp_path / "configure-command.json").read_text())
    assert receipt["status"] == "failed"
    assert receipt["seconds"] < 10


def test_driver_refuses_compiler_it_cannot_find_before_it_prepares(
    tmp_path, capsys
):
    with pytest.raises(SystemExit):
        main(
            [
                str(ROOT / "benchmarks/cdu/cdu.toml"),
                "--output",
                str(tmp_path / "cdu"),
                "--fortran",
                require_fortran(),
                "--cxx",
                "no-such-cxx",
                "--nvcc",
                "no-such-nvcc",
                "--architecture",
                "86",
            ]
        )
    assert capsys.readouterr().err == "error: No such compiler: no-such-cxx\n"
    assert not (tmp_path / "cdu").exists()


def test_cxx_extra_source_gets_its_options_in_generated_project(
    tmp_path, monkeypatch
):
    (tmp_path / "geometry/src").mkdir(parents=True)
    (tmp_path / "geometry/src/main.f90").write_text(
        dedent("""\
            program p
            end program p
            """)
    )
    (tmp_path / "geometry/src/shape.cc").write_text("")
    (tmp_path / "app").mkdir()
    description = write_description(
        tmp_path / "app",
        dedent("""\
            [inputs.geometry]
            copy = ["src"]
            [build]
            extra_sources = ["geometry:src/shape.cc"]
            link = ["stdc++"]
            [build.source_options]
            "geometry:src/shape.cc" = ["-std=c++17", "-frounding-math"]
            [[executable]]
            name = "app"
            kind = "gpu"
            [[executable]]
            name = "app-native"
            kind = "native"
            """),
        sources=("geometry:src/main.f90",),
    )

    # Stands in for CMake: leaves the files that the build reads afterwards.
    (tmp_path / "tools").mkdir()
    cmake = tmp_path / "tools/cmake"
    cmake.write_text(
        dedent("""\
            #!/bin/sh
            mkdir -p build
            touch build/CMakeCache.txt build/app build/app-native
            """)
    )
    cmake.chmod(0o755)
    monkeypatch.setenv(
        "PATH", f"{tmp_path / 'tools'}{os.pathsep}{os.environ['PATH']}"
    )

    output = tmp_path / "out"
    main(
        [
            str(description),
            "--input",
            f"geometry={tmp_path / 'geometry'}",
            "--output",
            str(output),
            "--fortran",
            require_fortran(),
            "--cxx",
            "sh",
            "--nvcc",
            "sh",
            "--architecture",
            "86",
        ]
    )
    project = (output / "CMakeLists.txt").read_text()
    source = output / "application/geometry/src/shape.cc"
    assert (
        f'set_source_files_properties("{source}" PROPERTIES '
        'COMPILE_OPTIONS "-std=c++17;-frounding-math")\n'
    ) in project

    # Both programs compile it and link the C++ library.
    for name in ("native", "resident"):
        library = project[project.index(f"add_library({name}_objects OBJECT") :]
        assert f'"{source}"' in library[: library.index("\n)")]
        [link] = [
            line
            for line in project.splitlines()
            if line.startswith(f"target_link_libraries({name}_objects ")
        ]
        assert "native_libraries" in link
    assert (
        "target_link_libraries(native_libraries INTERFACE stdc++)\n" in project
    )


def test_missing_header_stops_build_before_preparation(
    tmp_path, monkeypatch, capsys
):
    # `CPATH` leads to one of the two headers.
    (tmp_path / "include/shapes").mkdir(parents=True)
    (tmp_path / "include/shapes/box.hpp").write_text("")
    monkeypatch.setenv("CPATH", str(tmp_path / "include"))

    (tmp_path / "app").mkdir()
    (tmp_path / "app/main.f90").write_text(
        dedent("""\
            program p
            end program p
            """)
    )
    description = write_description(
        tmp_path / "app",
        dedent("""\
            [build.cxx_headers]
            "shapes/box.hpp" = "install Shapes"
            "meshes/no_such_mesh.hpp" = "install Meshes, or use the image"
            """),
        sources=("main.f90",),
    )
    output = tmp_path / "out"
    preparation = [
        str(description),
        "--output",
        str(output),
        "--fortran",
        require_fortran(),
    ]
    build = [
        *preparation,
        "--cxx",
        require_cxx(),
        "--nvcc",
        "sh",
        "--architecture",
        "86",
    ]
    message = (
        f"error: {require_cxx()} finds no header meshes/no_such_mesh.hpp: "
        "install Meshes, or use the image\n"
    )

    with pytest.raises(SystemExit):
        main(build)
    assert capsys.readouterr().err == message
    assert not output.exists()

    # `--prepare-only` needs no header.
    # `--build-prepared` does.
    main([*preparation, "--prepare-only"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main([*build, "--build-prepared"])
    assert capsys.readouterr().err == message


def test_input_is_checkout_of_its_revision_or_of_descendant(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def run_git(*arguments):
        return subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                *arguments,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    run_git("init", "-q")
    (checkout / "a.f90").write_text("! pinned\n")
    run_git("add", "a.f90")
    run_git("commit", "-qm", "pinned")
    pinned = run_git("rev-parse", "HEAD")

    def check(clean, revision=pinned):
        path = tmp_path / f"app-{clean}.toml"
        path.write_text(
            dedent(f"""\
                name = "app"
                sources = ["in:a.f90"]
                program = "in:a.f90"
                [variants.default]
                [inputs.in]
                revision = "{revision}"
                clean = {str(clean).lower()}
                """)
        )
        return snapshot_inputs(
            load(path), {"in": checkout}, tmp_path / "snapshot", ["in"]
        )

    check(clean=True)
    (checkout / "a.f90").write_text("! a local change\n")
    run_git("commit", "-qam", "local")
    check(clean=False)
    with pytest.raises(ValueError, match="clean checkout"):
        check(clean=True)
    with pytest.raises(ValueError, match="based on"):
        check(clean=False, revision="0" * 40)


def test_wrong_input_is_named_with_what_to_pass(tmp_path):
    application = load(ROOT / "benchmarks/elmm/master.toml")
    pinned = application.inputs["elmm"]

    with pytest.raises(ValueError, match="Missing") as missing:
        check_inputs(application, {}, ["elmm"])
    assert str(missing.value) == (
        f"Missing --input elmm=PATH, the path of a checkout of "
        f"{pinned.revision} or of a descendant, from {pinned.url}"
    )

    absent = tmp_path / "elmm"
    with pytest.raises(ValueError, match="does not exist") as error:
        check_inputs(application, {"elmm": absent}, ["elmm"])
    assert str(error.value) == f"Input elmm does not exist: {absent}"

    # A directory that is no checkout.
    absent.mkdir()
    with pytest.raises(ValueError, match="Input elmm must be a git checkout"):
        check_inputs(application, {"elmm": absent}, ["elmm"])


@pytest.mark.parametrize(
    "description",
    sorted((ROOT / "benchmarks").glob("*/*.toml")),
    ids=lambda path: path.parent.name,
)
def test_every_example_description_reads(description):
    application = load(description)

    # The program is one of the sources, by its name or by a pattern of its
    # directory.
    assert application.program in application.sources or any(
        fnmatchcase(application.program, pattern)
        for pattern in application.sources
    )
    assert application.variants


def test_pattern_of_sources_stands_for_files_that_are_there(tmp_path):
    (tmp_path / "src").mkdir()
    for name in (
        "walls.f90",
        "flow.f90",
        "flow-inc.f90",
        "main.f90",
        "notes.txt",
        "flow_mpi.f90",
    ):
        (tmp_path / "src" / name).write_text("")
    (tmp_path / "app.toml").write_text(
        dedent("""\
            name = "app"
            sources = ["src/main.f90", "src/*.f90", "src/walls.f90"]
            program = "src/main.f90"
            exclude = ["src/*-inc.f90", "src/*mpi*"]
            [variants.default]
            defines = []
            """)
    )
    application = load(tmp_path / "app.toml")

    # In the order of their names, without what is excluded; a file listed by
    # name stays where its name is.
    assert [path.name for path in _list_sources(application, {})] == [
        "main.f90",
        "flow.f90",
        "walls.f90",
    ]
    (tmp_path / "src/grid.f90").write_text("")
    assert [path.name for path in _list_sources(application, {})] == [
        "main.f90",
        "flow.f90",
        "grid.f90",
        "walls.f90",
    ]
    (tmp_path / "app.toml").write_text(
        (tmp_path / "app.toml").read_text().replace('"src/*.f90"', '"src/*.f"')
    )
    with pytest.raises(ValueError, match="matches no file"):
        _list_sources(load(tmp_path / "app.toml"), {})


def test_driver_refuses_to_build_inside_directory_of_description(
    tmp_path, capsys
):
    shutil.copytree(ROOT / "benchmarks/cdu", tmp_path / "cdu")

    # The build copies that directory into its own.
    # Refused before anything is prepared.
    with pytest.raises(SystemExit):
        main(
            [
                str(tmp_path / "cdu/cdu.toml"),
                "--output",
                str(tmp_path / "cdu/out"),
                "--fortran",
                "sh",
                "--cxx",
                "sh",
                "--nvcc",
                "sh",
                "--architecture",
                "86",
            ]
        )
    assert "lies in the description's" in capsys.readouterr().err
    assert not (tmp_path / "cdu/out").exists()


def test_kernel_example_prepares_its_entries_and_keeps_fields_on_device(
    tmp_path,
):
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    prepared = prepare(
        application,
        {},
        tmp_path / "build",
        variant="default",
        fortran=require_fortran(),
    )
    summary = json.loads(
        (tmp_path / "build/resident/prepared.json").read_text()
    )["selection"]
    assert summary["nests"] >= 4
    assert not summary["rejected"]
    main = next(
        Path(row["resident"])
        for row in prepared["sources"]
        if (row["original"] or "").endswith("main.f90")
    )

    # The edits' directives became the domain's calls around the warm-up and the
    # timed loop.
    text = main.read_text().lower()
    assert "begin_epoch" in text
    assert "end_epoch" in text
    assert "!$fort" not in text
