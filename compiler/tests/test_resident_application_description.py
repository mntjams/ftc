"""An application described in TOML: its edits, the checks of a description, and the examples under benchmarks/."""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from compiler.resident import build as resident_build
from compiler.resident.__main__ import main
from compiler.resident.application import (
    PHASE_CLOCK,
    Edit,
    GpuBuild,
    NativeBuild,
    _mains,
    _sources,
    apply_edit,
    load,
    native_options,
    placed_in,
    prepare,
    snapshot_inputs,
    without_generated,
)
from compiler.resident.build import (
    ObjectLibrary,
    cmake_lists,
    compiler_path,
    configure_and_compile,
)
from compiler.resident.project import Assumption, Selection, _qualified
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

ROOT = Path(__file__).resolve().parents[2]

SOURCE = """module m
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
"""


def edited(**fields):
    return apply_edit(SOURCE, Edit(file="m.f90", **fields))


def test_an_edit_inserts_before_or_after_an_anchor_found_once_in_its_procedure():
    # "a = a + 1" occurs in both procedures: confined to one, it is found once.
    text = edited(
        procedure="second",
        at="    a = a + 1\n",
        action="after",
        text="    a = 2 * a\n",
    )
    assert "    a = a + 1\n    a = 2 * a\n  end subroutine second" in text
    with pytest.raises(ValueError, match="expected one"):
        edited(at="    a = a + 1\n", action="after", text="x")


def test_a_replacement_keeps_what_it_replaces_where_it_says_original():
    # A CALL statement is replaced from the start of its line.
    text = edited(
        procedure="first",
        call="helper",
        action="replace",
        text="    if (on) then\n{original}\n    end if",
    )
    assert "    if (on) then\n    call helper(a)\n    end if\n" in text
    text = edited(
        procedure="first",
        between=["call helper", "a = a + 1"],
        action="replace",
        text="! gone",
    )
    assert "    ! gone\n  end subroutine first" in text


def test_an_edit_can_add_a_procedure_before_another_or_at_the_end_of_a_module():
    text = edited(
        procedure="second",
        action="before",
        text="  subroutine third\n  end subroutine third\n\n",
    )
    assert text.index("subroutine third") < text.index("subroutine second(a)")
    text = edited(module_end="m", action="before", text="\n  ! last\n")
    assert text.endswith("  end subroutine second\n\n  ! last\nend module m\n")
    # Right before END MODULE, after the blank lines before it.
    spaced = apply_edit(
        SOURCE.replace("\nend module m", "\n\n\nend module m"),
        Edit(file="m.f90", module_end="m", action="before", text="  ! last\n"),
    )
    assert spaced.endswith(
        "  end subroutine second\n\n\n  ! last\nend module m\n"
    )


def test_what_the_compiler_writes_stands_on_lines_of_its_own_beside_the_place_and_indented_like_it():
    # Before the first line of the place, also where the place starts inside that line.
    text = edited(
        procedure="first", at="a + 1", action="before", lines=("!$fort enter",)
    )
    assert (
        "    call helper(a)\n    !$fort enter\n    a = a + 1\n  end subroutine first"
        in text
    )
    # After its last line.
    text = edited(
        procedure="first",
        call="helper",
        action="after",
        lines=("x = 1", "y = 2"),
    )
    assert "    call helper(a)\n    x = 1\n    y = 2\n    a = a + 1\n" in text
    # The END statement of a procedure is a place.
    text = edited(
        procedure_end="first", action="before", lines=("!$fort end stay",)
    )
    assert "    a = a + 1\n  !$fort end stay\n  end subroutine first" in text
    # A CALL statement is found in a function as in a subroutine, and only in the procedure the edit names.
    function = (
        "module m\ncontains\n  function f(a)\n    call helper(a)\n    f = a\n  end function f\n"
        "  subroutine s(a)\n    call helper(a)\n  end subroutine s\nend module m\n"
    )
    text = apply_edit(
        function,
        Edit(
            file="m.f90",
            action="before",
            procedure="f",
            function=True,
            call="helper",
            lines=("!$fort enter",),
        ),
    )
    assert "  function f(a)\n    !$fort enter\n    call helper(a)\n" in text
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
    # No line goes into a statement that goes on, after its first line or before its last.
    with pytest.raises(ValueError, match="a statement that goes on"):
        apply_edit(
            "a = b + &\n    c\n",
            Edit(file="m.f90", action="after", at="a = b", lines=("x = 1",)),
        )
    with pytest.raises(
        ValueError, match="a statement that goes on from the line before"
    ):
        apply_edit(
            "if (on) &\n    call helper(a)\n",
            Edit(
                file="m.f90",
                action="before",
                call="helper",
                lines=("!$fort enter",),
            ),
        )


def test_a_description_names_what_the_compiler_writes_at_a_place(tmp_path):
    def edits(text):
        (tmp_path / "app.toml").write_text(
            'name = "a"\nsources = ["m.f90"]\nprogram = "m.f90"\n[variants.default]\n'
            + text
        )
        return load(tmp_path / "app.toml")

    place = '[[edit]]\nfile = "m.f90"\ncall = "helper"\naction = "before"\n'
    # A stay that an edit opens in a procedure ends with it, unless an edit ends it there.
    opened = edits(
        place + 'procedure = "work"\ndirective = "stay  if(on)"\n'
    ).edits
    assert [(edit.lines, edit.procedure_end) for edit in opened] == [
        (("!$fort stay if(on)",), None),
        (("!$fort end stay",), "work"),
    ]
    ended = '[[edit]]\nfile = "m.f90"\nprocedure_end = "work"\ndirective = "end stay"\n'
    assert (
        len(
            edits(
                place + 'procedure = "work"\ndirective = "stay"\n' + ended
            ).edits
        )
        == 2
    )
    with pytest.raises(ValueError, match="no edit ends it"):
        edits(place + 'directive = "stay"\n')
    assert edits(place + 'checksum = ["A", "b"]\n').edits[0].lines == (
        "write(*, '(a, es24.16)') 'checksum a: ', sum([real(A, kind=8)])",
        "write(*, '(a, es24.16)') 'checksum b: ', sum([real(b, kind=8)])",
    )
    assert not edits(place + 'directive = "enter"\n').clocked
    assert edits(place + 'phase = "loop"\n').clocked
    # A piece of code is a file of its own.
    (tmp_path / "piece.f90").write_text("    a = 2 * a\n")
    assert (
        edits(place + 'template = "piece.f90"\n').edits[0].text
        == "    a = 2 * a\n"
    )
    for wrong, message in (
        ('text = "a = 2 * a"\n', "Unknown keys in edit: text"),
        ('directive = "entre"\n', "no residency directive"),
        ('phase = "a \\"quoted\\" one"\n', "a phase has a name"),
        ('report = "times"\n', "what is reported is the phases"),
        ('directive = "enter"\ndump = ["a"]\n', "needs one of"),
        ("", "needs one of"),
    ):
        with pytest.raises(ValueError, match=message):
            edits(place + wrong)
    with pytest.raises(ValueError, match="needs an action: before or after"):
        edits(
            '[[edit]]\nfile = "m.f90"\ncall = "helper"\naction = "replace"\ndirective = "enter"\n'
        )
    # Without a file, an edit applies to the one source its place is in; a directive goes before its place.
    assert [
        (edit.file, edit.action)
        for edit in edits(
            '[[edit]]\ncall = "helper"\ndirective = "enter"\n'
        ).edits
    ] == [("", "before")]
    # An edit of an option is one of the main program, whatever its file.
    assert edits(
        '[[edit]]\noption = "timing"\ncall = "helper"\naction = "after"\nreport = "phases"\n'
    ).clocked


def test_an_edit_says_who_gets_it(tmp_path):
    def described(text):
        (tmp_path / "app.toml").write_text(
            'name = "a"\nsources = ["m.f90"]\nprogram = "m.f90"\n[variants.default]\n'
            + text
        )
        return load(tmp_path / "app.toml")

    place = 'call = "helper"\naction = "before"\nchecksum = ["a"]\n'
    # The GPU build alone, unless the edit lists both builds, by name or by pattern.
    for builds, both in (
        ("", False),
        ('builds = ["gpu"]\n', False),
        ('builds = ["native", "gpu"]\n', True),
        ('builds = ["gpu", "native"]\n', True),
        ('builds = ["*"]\n', True),
    ):
        application = described("[[edit]]\n" + builds + place)
        assert (len(application.patches), len(application.edits)) == (
            (1, 0) if both else (0, 1)
        )
    # Or the executables that list the option it names: the edits of an option keep their order.
    application = described(
        '[[edit]]\noption = "sums"\n'
        + place
        + "[[edit]]\n"
        + place
        + '[[edit]]\noption = "sums"\ncall = "helper"\naction = "after"\nchecksum = ["a"]\n'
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
            'builds = ["gpu"]\noption = "sums"\n',
            "executables that list an option get its edits",
        ),
        ('option = ""\n', "edit needs option, a string"),
        (
            'option = "sums"\naction = "replace"\n',
            "edit of the option sums needs an action",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            described(
                "[[edit]]\n"
                + wrong
                + (
                    'call = "helper"\nchecksum = ["a"]\n'
                    if "action" in wrong
                    else place
                )
            )


def test_the_build_table_is_of_both_builds_and_its_gpu_table_adds_for_the_gpu_build_alone(
    tmp_path,
):
    def described(text):
        (tmp_path / "app.toml").write_text(
            'name = "a"\nsources = ["m.f90"]\nprogram = "m.f90"\n[variants.default]\n'
            + text
        )
        return load(tmp_path / "app.toml").build

    build = described(
        '[build]\nextra_sources = ["c.c"]\nlink = ["m"]\n'
        '[build.gpu]\nextra_sources = ["adapter.f90"]\nlink = ["CUDA::cudart"]\n'
    )
    assert (build.extra_sources, build.link) == (("c.c",), ("m",))
    assert build.gpu == GpuBuild(("adapter.f90",), ("CUDA::cudart",))
    assert described('[build]\nlink = ["m"]\n').gpu == GpuBuild()
    for wrong, message in (
        (
            '[build.native]\nlink = ["m"]\n',
            "the native build has nothing of its own",
        ),
        ('[build]\ngpu = ["m"]\n', "build.gpu is a table"),
        (
            '[build.gpu]\nlibraries = ["m"]\n',
            "Unknown keys in build.gpu: libraries",
        ),
        ('[build.gpu]\nlink = "m"\n', "build.gpu: link is a list of strings"),
        (
            '[build.gpu]\nextra_sources = ["solver:src/binding.f90"]\n',
            "not described",
        ),
        ('[build]\ngpu_link = ["m"]\n', "Unknown keys in build: gpu_link"),
        ('[build]\nextra = ["c.c"]\n', "Unknown keys in build: extra"),
    ):
        with pytest.raises(ValueError, match=message):
            described(wrong)


def test_the_native_build_has_the_options_of_a_release_build_where_the_build_is_not_strict(
    tmp_path,
):
    def described(text):
        (tmp_path / "app.toml").write_text(
            'name = "a"\nsources = ["m.f90"]\nprogram = "m.f90"\n[variants.default]\n'
            + text
        )
        return load(tmp_path / "app.toml").build

    build = described(
        '[build]\nfortran_options = ["-O3", "-fopenmp"]\n'
        '[build.native]\nfortran_options = ["-O3", "-ffast-math", "-flto=auto"]\n'
        'c_options = ["-O3", "-flto=auto"]\nlink_options = ["-ffast-math", "-flto=auto"]\n'
    )
    assert build.native == NativeBuild(
        ("-O3", "-ffast-math", "-flto=auto"),
        ("-O3", "-flto=auto"),
        ("-ffast-math", "-flto=auto"),
    )
    assert (
        described('[build]\nfortran_options = ["-O3"]\n').native
        == NativeBuild()
    )
    for wrong, message in (
        ('[build]\nnative = ["-O3"]\n', "build.native is a table"),
        (
            '[build.native]\nfortran_options = "-O3"\n',
            "build.native: fortran_options is a list",
        ),
        (
            '[build.native]\nextra_sources = ["c.c"]\n',
            "Unknown keys in build.native: extra_sources",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            described(wrong)

    # A strict build compiles the control like the GPU build; one that is not, as the application's own does.
    assert native_options(build, strict_fp=True) == {}
    assert native_options(
        described('[build]\nfortran_options = ["-O3"]\n'), strict_fp=False
    ) == {
        "fortran_options": None,
        "c_options": None,
        "link_options": (),
    }
    sources = (tmp_path / "a.f90", tmp_path / "c.c")
    text = cmake_lists(
        "a",
        [
            ObjectLibrary(
                "native", sources, **native_options(build, strict_fp=False)
            ),
            ObjectLibrary("resident", sources),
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


def test_an_edit_without_a_file_applies_to_the_source_its_place_is_in(tmp_path):
    texts = {
        tmp_path / "a.f90": "subroutine work\ncall helper\nend subroutine\n",
        tmp_path / "b.f90": "subroutine rest\ncall other\nend subroutine\n",
    }
    edit = Edit(
        file="",
        action="before",
        procedure="work",
        call="helper",
        lines=("!$fort enter",),
    )
    assert placed_in(texts, edit) == tmp_path / "a.f90"
    assert (
        placed_in(
            texts,
            Edit(
                file="", action="before", call="other", lines=("!$fort close",)
            ),
        )
        == tmp_path / "b.f90"
    )
    # A place that no source has, or that two have, needs the file named.
    with pytest.raises(ValueError, match="in 0 sources"):
        placed_in(
            texts,
            Edit(
                file="",
                action="before",
                call="nothing",
                lines=("!$fort close",),
            ),
        )
    texts[tmp_path / "c.f90"] = (
        "subroutine again\ncall helper\nend subroutine\n"
    )
    with pytest.raises(ValueError, match="in 2 sources: a.f90, c.f90"):
        placed_in(
            texts,
            Edit(
                file="", action="before", call="helper", lines=("!$fort enter",)
            ),
        )


def test_a_directive_among_the_edits_of_a_main_program_becomes_code_in_the_resident_executable(
    tmp_path,
):
    (tmp_path / "main.f90").write_text("program p\ncall work\nend program\n")
    (tmp_path / "app.toml").write_text(
        'name = "a"\nsources = ["main.f90"]\nprogram = "main.f90"\n[variants.default]\n'
        '[[executable]]\nname = "a"\nkind = "gpu"\noptions = ["stay"]\n'
        '[[executable]]\nname = "a-native"\nkind = "native"\noptions = ["stay"]\n'
        '[[edit]]\noption = "stay"\ncall = "work"\naction = "before"\ndirective = "enter"\n'
    )
    program = str(tmp_path / "main.f90")
    mains = _mains(
        load(tmp_path / "app.toml"),
        {
            "program": program,
            "sources": [
                {
                    "original": program,
                    "resident": program,
                    "changed": False,
                    "sha256": "",
                }
            ],
        },
        tmp_path,
    )
    # The native executable keeps the comment; the resident one starts its stay on the device there.
    assert "!$fort enter\ncall work\n" in mains["a-native"].read_text()
    assert "!$fort" not in mains["a"].read_text()
    assert "begin_epoch" in mains["a"].read_text()


def test_the_openmp_loops_that_sum_a_scalar_are_run_by_one_thread_on_request(
    tmp_path,
):
    source = """subroutine mean(a, n, s, t)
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
"""
    text = apply_edit(
        source,
        Edit(file="m.f90", action="replace", procedure="mean", serial=("S",)),
    )
    assert text == source.replace(
        "  !$omp do reduction(+:s)\n",
        "  !$omp master\n  !$fort reduction(+: s)\n",
    ).replace(
        "  !$omp end do\n  !$omp do",
        "  !$omp end master\n  !$omp barrier\n  !$omp do",
    )
    with pytest.raises(ValueError, match="no OpenMP loop sums u"):
        apply_edit(source, Edit(file="m.f90", action="replace", serial=("u",)))
    with pytest.raises(ValueError, match="more clauses than its reduction"):
        apply_edit(
            source.replace("reduction(+:s)", "reduction(+:s) schedule(static)"),
            Edit(file="m.f90", action="replace", serial=("s",)),
        )
    (tmp_path / "app.toml").write_text(
        'name = "a"\nsources = ["m.f90"]\nprogram = "m.f90"\n[variants.default]\n'
        '[[edit]]\nbuilds = ["native", "gpu"]\nfile = "m.f90"\nprocedure = "mean"\n'
        'serial_reductions = ["s"]\n'
    )
    assert load(tmp_path / "app.toml").patches[0].serial == ("s",)


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required to run the program",
)
def test_a_program_prints_the_time_of_the_phases_that_its_description_names(
    tmp_path,
):
    (tmp_path / "main.f90").write_text(
        "program p\ninteger :: step\nprint *, 'start'\ndo step = 1, 3\n"
        "  print *, 'work'\n  print *, 'rest'\nend do\nprint *, 'done'\nend program\n"
    )
    (tmp_path / "app.toml").write_text(
        'name = "a"\nsources = ["main.f90"]\nprogram = "main.f90"\n[variants.default]\n'
        '[[executable]]\nname = "a"\nkind = "native"\noptions = ["timing"]\n'
        + "".join(
            f'[[edit]]\noption = "timing"\nat = "print *, \'{place}\'"\naction = "{action}"\n{what}\n'
            for place, action, what in (
                ("start", "before", 'phase = "setup"'),
                ("work", "before", 'phase = "work"'),
                ("rest", "before", 'phase = "rest"'),
                ("done", "after", 'report = "phases"'),
            )
        )
    )
    text = (tmp_path / "main.f90").read_text()
    for edit in load(tmp_path / "app.toml").option_edits["timing"]:
        text = apply_edit(text, edit)
    (tmp_path / "timed.f90").write_text(text)
    clock = ROOT / "compiler/runtime" / PHASE_CLOCK
    subprocess.run(
        [required_fortran(), str(clock), "timed.f90", "-o", "timed"],
        cwd=tmp_path,
        check=True,
    )
    printed = subprocess.run(
        ["./timed"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    # Each phase once, in the order they first began, after everything the program prints itself.
    assert [line.split(":")[0].strip() for line in printed[-3:]] == [
        "Wall clock time for setup",
        "Wall clock time for work",
        "Wall clock time for rest",
    ]
    assert all(float(line.split(":")[1]) >= 0 for line in printed[-3:])
    assert printed[-4].strip() == "done"


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required to run the program",
)
def test_an_edit_can_list_arrays_to_write_out_whole_where_they_are_allocated(
    tmp_path,
):
    (tmp_path / "fields.f90").write_text(
        "module fields\nreal(8), allocatable :: average(:,:)\nend module\n"
    )
    (tmp_path / "main.f90").write_text(
        "program p\nuse fields\nreal, allocatable :: u(:), unused(:)\n"
        "allocate(u(-1:2), average(2,3))\nu = [1., 2., 3., 4.]\naverage = 0.5d0\n"
        "print *, 'done'\nend program\n"
    )
    (tmp_path / "app.toml").write_text(
        'name = "a"\nsources = ["fields.f90", "main.f90"]\nprogram = "main.f90"\n[variants.default]\n'
        '[[executable]]\nname = "a"\nkind = "native"\noptions = ["fields"]\n'
        '[[edit]]\noption = "fields"\nfile = "main.f90"\nat = "print *, \'done\'"\naction = "before"\n'
        'dump = ["u", "unused", "fields::average"]\n'
    )
    (edit,) = load(tmp_path / "app.toml").option_edits["fields"]
    text = apply_edit((tmp_path / "main.f90").read_text(), edit)
    assert "  use fields, only: fort_dump_average => average\n" in text
    assert text.index("end block") < text.index("print *, 'done'")
    (tmp_path / "dumping.f90").write_text(text)
    subprocess.run(
        [required_fortran(), "fields.f90", "dumping.f90", "-o", "dumping"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./dumping"], cwd=tmp_path, check=True)
    # Each allocated array as its bytes, beside its storage size, shape and bounds; nothing of the others.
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
    (tmp_path / "app.toml").write_text(
        (tmp_path / "app.toml").read_text() + 'directive = "close"\n'
    )
    with pytest.raises(ValueError, match="needs one of template, directive"):
        load(tmp_path / "app.toml")


def test_a_module_that_the_application_build_generates_goes_with_the_calls_of_what_it_imports():
    source = (
        "program p\n  use BuildInfo, only: PrintBuildInfo\n  use, intrinsic :: iso_fortran_env, only: output_unit\n"
        "  if (master) call PrintBuildInfo(output_unit)\n  call PrintBuildInfo( &\n     6)\n"
        "  print *, 'PrintBuildInfo'\n  call work\nend program\n"
    )
    assert without_generated(source, ["buildinfo"], "p.f90") == (
        "program p\n  use, intrinsic :: iso_fortran_env, only: output_unit\n  print *, 'PrintBuildInfo'\n  call work\n"
        "end program\n"
    )
    # An imported procedure is called by the name the USE statement gives it.
    renamed = "program p\nuse BuildInfo, only: show => PrintBuildInfo\ncall show(6)\nend program\n"
    assert (
        without_generated(renamed, ["BuildInfo"], "p.f90")
        == "program p\nend program\n"
    )
    # Sources that do not use the module, as at a revision from before it, stay as they are.
    assert (
        without_generated(
            "program p\ncall work\nend program\n", ["BuildInfo"], "p.f90"
        )
        == "program p\ncall work\nend program\n"
    )
    for wrong, message in (
        ("use BuildInfo\n", "USE BuildInfo lists nothing it imports"),
        (
            "use BuildInfo, only: text\nprint *, text\n",
            "text of the generated module BuildInfo stands elsewhere than in a CALL statement",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            without_generated(
                f"program p\n{wrong}end program\n", ["BuildInfo"], "p.f90"
            )


def test_a_description_is_checked_where_it_is_read(tmp_path):
    def write(text):
        path = tmp_path / "app.toml"
        path.write_text(
            'name = "app"\nsources = ["a.f90"]\nprogram = "a.f90"\n' + text
        )
        return path

    assert load(write("[variants.default]\n")).sources == ("a.f90",)
    with pytest.raises(ValueError, match="Unknown keys in selection"):
        load(write("[selection]\nprocedures = []\nfloor = 3\n"))
    with pytest.raises(
        ValueError, match="assume names procedures and the conditions"
    ):
        load(write('[[assume]]\nprocedures = ["step"]\n'))
    with pytest.raises(ValueError, match="locates no place"):
        load(
            write(
                '[[edit]]\nfile = "a.f90"\naction = "after"\ndirective = "enter"\n'
            )
        )
    with pytest.raises(ValueError, match="goes before its END MODULE"):
        load(
            write(
                '[[edit]]\nfile = "a.f90"\nmodule_end = "m"\naction = "after"\ndirective = "enter"\n'
            )
        )
    # The procedures of assumed conditions are selected like those that are only named.
    described = load(
        write(
            '[selection]\nprocedures = ["step", "grid::*"]\ninline = ["halo"]\n'
            '[[assume]]\nprocedures = ["walls"]\nconditions = ["kind == 1"]\n'
        )
    )
    assert described.selection == Selection(
        ("step", "grid::*"),
        ("halo",),
        (Assumption(("walls",), ("kind == 1",)),),
    )
    assert "walls" in described.selection.selected
    assert load(
        write('[selection]\nreach = ["step"]\n')
    ).selection == Selection((), reach=("step",))
    assert load(
        write('[selection]\nreorder_sums = ["*"]\n')
    ).selection == Selection((), reorder_sums=("*",))
    assert load(write('generated = ["BuildInfo"]\n')).generated == (
        "BuildInfo",
    )
    with pytest.raises(ValueError, match="not described"):
        load(write('[build]\ninclude = ["solver:include"]\n'))
    with pytest.raises(ValueError, match="a digest, not a revision"):
        load(write('[inputs.suite]\nsha256 = "0"\nrevision = "0"\n'))
    # A list is a list of strings, and what has to be there is.
    for wrong, message in (
        (
            '[selection]\nprocedures = "step"\n',
            "selection: procedures is a list of strings",
        ),
        (
            '[variants.dp]\ndefine = ["DOUBLE"]\n',
            "Unknown keys in variants.dp: define",
        ),
        (
            '[[edit]]\nbuilds = ["*"]\nfile = "a.f90"\ncall = "f"\naction = "after"\nchecksum = "ab"\n',
            "edit: checksum is a list of strings",
        ),
        (
            '[[executable]]\nname = "a"\nkind = "native"\n[[executable]]\nname = "a"\nkind = "gpu"\n',
            "Two executables are called a",
        ),
        (
            '[[executable]]\nname = "a"\nkind = "resident"\n',
            "needs its kind: native or gpu",
        ),
        (
            '[[executable]]\nname = "a"\nkind = "gpu"\noptions = ["timing"]\n',
            "list options that no edit is of: timing",
        ),
        (
            '[[edit]]\nfile = "solver:x.f90"\ncall = "f"\naction = "after"\ndirective = "close"\n',
            "not described: solver",
        ),
        (
            '[[edit]]\nfile = "a.f90"\ncall = "f"\naction = "after"\ndirective = "enter budget"\n',
            "no residency directive: 'enter budget'",
        ),
        (
            '[inputs.suite]\nclean = "no"\n',
            "inputs.suite: clean is true or false",
        ),
        (
            '[selection]\nminimum_nests = "131"\n',
            "selection: minimum_nests is a whole number",
        ),
        (
            '[[edit]]\nfile = "a.f90"\ncall = "f"\naction = "replace"\ntemplate = 3\n',
            "edit needs template, a string",
        ),
        (
            '[[edit]]\nfile = "a.f90"\nbetween = "ab"\ndirective = "enter"\n',
            "edit: between is a list of strings",
        ),
        (
            '[[edit]]\nfile = "a.f90"\ncall = "f"\nfunction = "yes"\ndirective = "enter"\n',
            "edit: function is true or false",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            load(write(wrong))
    (tmp_path / "bare.toml").write_text(
        'sources = ["a.f90"]\nprogram = "a.f90"\n'
    )
    with pytest.raises(ValueError, match="bare.toml needs name, a string"):
        load(tmp_path / "bare.toml")


def test_an_archive_input_is_checked_against_its_digest_and_unpacked_without_its_top_directory(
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

    def snapshot(given, sha256=digest):
        path = tmp_path / "app.toml"
        path.write_text(
            'name = "app"\nsources = ["suite:src/a.f90"]\nprogram = "suite:src/a.f90"\n'
            f'[inputs.suite]\nsha256 = "{sha256}"\ncopy = ["src"]\nsuffixes = [".f90"]\n'
        )
        output = tmp_path / "snapshot"
        shutil.rmtree(output, ignore_errors=True)
        return snapshot_inputs(load(path), {"suite": given}, output, ["suite"])

    paths, records = snapshot(archive)
    assert sorted(
        path.relative_to(paths["suite"]).as_posix()
        for path in paths["suite"].rglob("*")
        if path.is_file()
    ) == ["src/a.f90"]
    assert records["suite"][0]["original"]["path"] == f"{archive}:src/a.f90"
    with pytest.raises(ValueError, match="must be the archive with sha256"):
        snapshot(archive, sha256="0" * 64)
    with pytest.raises(ValueError, match="must be the archive"):
        snapshot(tree)
    # A member that would land outside the directory it is unpacked into is refused.
    unsafe = tmp_path / "unsafe.tar"
    with tarfile.open(unsafe, "w") as members:
        members.add(tree / "suite-1.0/src/a.f90", arcname="../a.f90")
    with pytest.raises(ValueError, match="unpacks safely"):
        snapshot(unsafe, sha256=hashlib.sha256(unsafe.read_bytes()).hexdigest())


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_procedure_inside_a_main_program_is_selected_by_itself_with_its_header_from_an_include_directory(
    tmp_path, capsys
):
    (tmp_path / "include").mkdir()
    (tmp_path / "include/sizes.h").write_text("#define N 64\n")
    (tmp_path / "main.F90").write_text("""#include <sizes.h>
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

    def describe(procedure, include='include = ["include"]\n'):
        path = tmp_path / "scale.toml"
        path.write_text(
            f'name = "scale"\nsources = ["main.F90"]\nprogram = "main.F90"\n[variants.default]\n'
            f'[selection]\nprocedures = ["{procedure}"]\nminimum_nests = 1\n'
            f"[build]\n{include}"
        )
        return path

    prepare(
        load(describe("$program::scale::twice")),
        {},
        tmp_path / "prepared",
        variant="default",
        fortran=required_fortran(),
    )
    # A procedure is also named by its name alone, or after the procedure it stands in.
    for number, name in enumerate(("twice", "scale::twice")):
        prepared = prepare(
            load(describe(name)),
            {},
            tmp_path / f"named-{number}",
            variant="default",
            fortran=required_fortran(),
        )
        assert prepared["yields"]["compiled"] == {"scale::twice": 1}
    with pytest.raises(RuntimeError, match="Preprocessing failed"):
        prepare(
            load(describe("$program::scale::twice", include="")),
            {},
            tmp_path / "unfound",
            variant="default",
            fortran=required_fortran(),
        )
    # The driver reports a compiler error in one line.
    with pytest.raises(SystemExit):
        main(
            [
                str(describe("$program::scale::thrice")),
                "--output",
                str(tmp_path / "missing"),
                "--fortran",
                required_fortran(),
                "--prepare-only",
            ]
        )
    assert (
        capsys.readouterr().err
        == "error: Resident procedure is unavailable: $program::scale::thrice\n"
    )
    # It compares a preparation with an earlier one where asked to.
    main(
        [
            str(describe("$program::scale::twice")),
            "--output",
            str(tmp_path / "again"),
            "--fortran",
            required_fortran(),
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
                required_fortran(),
                "--build-prepared",
                "--compare",
                str(tmp_path / "prepared"),
            ]
        )
    assert (
        capsys.readouterr().err
        == "error: Only a preparation is compared with an earlier one\n"
    )


def test_a_name_stands_for_the_qualified_names_of_its_procedure():
    units = {"$program", "$external", "walls"}
    programs = {
        "box": "contains\n  subroutine report(a)\n  pure function mean(a)\n"
    }
    elsewhere = "module walls\ncontains\nsubroutine stress(a)\ncontains\nsubroutine face(a)\nsubroutine mean(a)\n"

    def qualified(name):
        return _qualified(name, units, programs, elsewhere)

    # Whichever module holds it, and whichever procedure holds its host.
    assert (qualified("Stress"), qualified("stress::face")) == (
        "*::Stress",
        "*::stress::face",
    )
    # A name that begins with a module, a pattern or what stands for no module is taken as it is.
    for name in (
        "walls::stress",
        "walls::*",
        "*::face",
        "$external::solve",
        "$program::box::report",
    ):
        assert qualified(name) == name
    # The main program itself, and a procedure that only the main program holds.
    assert (qualified("box"), qualified("report")) == (
        "$program::box",
        "$program::box::report",
    )
    assert qualified("mean") == "*::mean"


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_source_is_one_file_however_the_description_spells_its_path(tmp_path):
    for name, module in (
        ("app/one/util.f90", "one"),
        ("app/two/util.f90", "two"),
        ("shared/grid.f90", "grid"),
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(
            f"module {module}\ncontains\nsubroutine s()\n  call work()\nend subroutine s\nend module {module}\n"
        )
    (tmp_path / "app/main.f90").write_text("program p\nend program\n")
    (tmp_path / "app/note.f90").write_text("  ! rewritten\n")
    (tmp_path / "app/app.toml").write_text(
        'name = "a"\nsources = ["one/util.f90", "two/util.f90", "../shared/grid.f90", "main.f90"]\n'
        'program = "main.f90"\n[variants.default]\n'
        # Of two sources of one name, the one the rewrite names by its path.
        '[[rewrite]]\nfile = "one/util.f90"\ncall = "work"\naction = "before"\ntemplate = "note.f90"\n'
        # A source beside the description's directory, by its name.
        '[[edit]]\nfile = "grid.f90"\ncall = "work"\naction = "before"\ndirective = "publish"\n'
    )
    prepare(
        load(tmp_path / "app/app.toml"),
        {},
        tmp_path / "prepared",
        variant="default",
        fortran=required_fortran(),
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


def test_a_compiler_is_a_path_or_a_name_looked_up_on_path_as_a_shell_would(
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
    # A bare name is found on PATH, even where the working directory has a file of that name.
    assert compiler_path("cxx") == tools / "cxx"
    # A name with a directory is a path, relative to the working directory.
    assert compiler_path("bin/cxx") == Path.cwd() / "bin/cxx"
    assert compiler_path("./cxx") == Path.cwd() / "cxx"
    # A symbolic link stays the name it is called by, as a wrapper such as ccache needs.
    assert compiler_path("wrapper") == tools / "wrapper"
    with pytest.raises(FileNotFoundError, match="No such compiler: missing"):
        compiler_path("missing")
    # CMake, which runs in the build directory, is given each compiler's path.
    commands = []
    monkeypatch.setattr(
        resident_build,
        "run_logged",
        lambda argv, *rest, **options: commands.append(argv),
    )
    configure_and_compile(
        tmp_path / "project",
        fortran="fc",
        cxx="wrapper",
        nvcc="nvcc",
        architecture="86",
    )
    assert {
        f"-DCMAKE_Fortran_COMPILER={tools / 'fc'}",
        f"-DCMAKE_CXX_COMPILER={tools / 'wrapper'}",
        f"-DCMAKE_CUDA_COMPILER={tools / 'nvcc'}",
        f"-DCMAKE_CUDA_HOST_COMPILER={tools / 'wrapper'}",
    } <= set(commands[0])


def test_a_build_step_that_runs_too_long_is_stopped_and_says_where_it_was(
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


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_the_driver_refuses_a_compiler_it_cannot_find_before_it_prepares(
    tmp_path, capsys
):
    with pytest.raises(SystemExit):
        main(
            [
                str(ROOT / "benchmarks/cdu/cdu.toml"),
                "--output",
                str(tmp_path / "cdu"),
                "--fortran",
                required_fortran(),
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


def test_an_input_is_a_checkout_of_its_revision_or_of_a_descendant(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*arguments):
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

    git("init", "-q")
    (checkout / "a.f90").write_text("! pinned\n")
    git("add", "a.f90")
    git("commit", "-qm", "pinned")
    pinned = git("rev-parse", "HEAD")

    def check(clean, revision=pinned):
        path = tmp_path / f"app-{clean}.toml"
        path.write_text(
            f'name = "app"\nsources = ["in:a.f90"]\nprogram = "in:a.f90"\n[variants.default]\n'
            f'[inputs.in]\nrevision = "{revision}"\nclean = {str(clean).lower()}\n'
        )
        return snapshot_inputs(
            load(path), {"in": checkout}, tmp_path / "snapshot", ["in"]
        )

    check(clean=True)
    (checkout / "a.f90").write_text("! a local change\n")
    git("commit", "-qam", "local")
    check(clean=False)
    with pytest.raises(ValueError, match="clean checkout"):
        check(clean=True)
    with pytest.raises(ValueError, match="based on"):
        check(clean=False, revision="0" * 40)


@pytest.mark.parametrize(
    "description",
    sorted((ROOT / "benchmarks").glob("*/*.toml")),
    ids=lambda path: path.parent.name,
)
def test_every_example_description_reads(description):
    application = load(description)
    # The program is one of the sources, by its name or by a pattern of its directory.
    assert application.program in application.sources or any(
        fnmatchcase(application.program, pattern)
        for pattern in application.sources
    )
    assert application.variants


def test_a_pattern_of_sources_stands_for_the_files_that_are_there(tmp_path):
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
        'name = "app"\nsources = ["src/main.f90", "src/*.f90", "src/walls.f90"]\nprogram = "src/main.f90"\n'
        'exclude = ["src/*-inc.f90", "src/*mpi*"]\n[variants.default]\ndefines = []\n'
    )
    application = load(tmp_path / "app.toml")
    # In the order of their names, without what is excluded; a file listed by name stays where its name is.
    assert [path.name for path in _sources(application, {})] == [
        "main.f90",
        "flow.f90",
        "walls.f90",
    ]
    (tmp_path / "src/grid.f90").write_text("")
    assert [path.name for path in _sources(application, {})] == [
        "main.f90",
        "flow.f90",
        "grid.f90",
        "walls.f90",
    ]
    (tmp_path / "app.toml").write_text(
        (tmp_path / "app.toml").read_text().replace('"src/*.f90"', '"src/*.f"')
    )
    with pytest.raises(ValueError, match="matches no file"):
        _sources(load(tmp_path / "app.toml"), {})


def test_the_driver_refuses_to_build_inside_the_directory_of_the_description(
    tmp_path, capsys
):
    shutil.copytree(ROOT / "benchmarks/cdu", tmp_path / "cdu")
    # The build copies that directory into its own. Refused before anything is prepared.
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


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_the_kernel_example_prepares_its_entries_and_keeps_the_fields_on_the_device(
    tmp_path,
):
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    prepared = prepare(
        application,
        {},
        tmp_path / "build",
        variant="default",
        fortran=required_fortran(),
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
    # The edits' directives became the domain's calls around the warm-up and the timed loop.
    text = main.read_text().lower()
    assert "begin_epoch" in text
    assert "end_epoch" in text
    assert "!$fort" not in text
