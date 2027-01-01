"""
A call that would hand a routine that sees to its arrays a copy hands it the
array itself, or ends the stay on the device first.

A CONTIGUOUS dummy, or one of explicit shape, takes an array that is not
known to be contiguous through a copy that the caller makes and unpacks
again; gfortran 11 makes it for a CONTIGUOUS dummy even where the array is
contiguous. A selected routine handed the copy keeps the copy's values on
the device, where they are lost when the copy is unpacked. The call asks
whether the array is contiguous when it runs: if it is, a CONTIGUOUS pointer
hands it over as it stands.
"""

import shutil
import subprocess
from pathlib import Path
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    list_resident_modules,
    prepare_sources,
    read_routine_text,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

# scale doubles an array with an entry; middle hands its dummy on whole, as
# PostPoisson hands Phi to the masked velocity correction in ELMM.
WORK = dedent("""\
    module work
      implicit none
      real(8), pointer :: shared(:, :) => null()
    contains
      subroutine scale(x)
        real(8), contiguous, intent(inout) :: x(-1:, -1:)
        integer :: i, j
        do j = lbound(x, 2), ubound(x, 2)
          do i = lbound(x, 1), ubound(x, 1)
            x(i, j) = 2 * x(i, j)
          end do
        end do
      end subroutine
      subroutine middle(y)
        real(8), intent(inout) :: y(-1:, -1:)
        call scale(y)
      end subroutine
    {more}
    end module
    """)

MAIN = dedent("""\
    program main
      use work
      implicit none
      real(8), allocatable, target :: a(:, :)
      allocate(a(-1:10, -1:10))
      a = 1
      !$fort enter
      {calls}
      !$fort leave
      print *, sum(a)
      !$fort close
    end program
    """)

# The call as it is written anew: through a CONTIGUOUS pointer where the array
# is contiguous when it runs, and after the end of the stay otherwise.
TESTED = """    if (is_contiguous(y)) then
      block
        real(kind(y)), pointer, contiguous :: fort_contig1(:, :)
        fort_contig1 => y
        call scale(fort_contig1)
      end block
    else
      block
        use fort_resident_application, only: resident
        if (resident%active) call resident%end_epoch()
      end block
      call scale(y)
    end if
"""


def prepare_work(
    tmp_path,
    calls,
    *,
    more="",
    routines=("work::scale", "work::middle"),
    work=WORK,
):
    return prepare_sources(
        tmp_path,
        {
            "work.f90": work.format(more=more),
            "main.f90": MAIN.format(calls=calls),
        },
        routines,
    ).select_source("work.f90")


def dump_compiled_tree(result, tmp_path, name):
    """
    Dump the tree that gfortran makes of a resident source before it optimizes.

    The tree shows where the compiler packs arrays.
    It is gfortran 11's where there is one, which packs for a CONTIGUOUS dummy
    whatever the array is when the program runs.
    The argument result is what prepare returned, and name is the file name of
    the resident source, such as work.f90.
    """
    fortran = shutil.which("gfortran-11") or require_fortran()
    units = list_resident_modules(result["entries"])
    build = tmp_path / "build"
    build.mkdir()
    for index, unit in enumerate(units):
        subprocess.run(
            [
                fortran,
                "-c",
                "-fopenmp",
                "-ffree-line-length-none",
                str(unit),
                "-o",
                f"unit{index}.o",
            ],
            cwd=build,
            check=True,
            capture_output=True,
            text=True,
        )
    source = next(
        Path(row["resident"])
        for row in result["sources"]
        if Path(row["resident"]).name == name
    )
    return subprocess.run(
        [
            fortran,
            "-c",
            "-fopenmp",
            "-ffree-line-length-none",
            "-Wall",
            "-Werror=implicit-interface",
            "-fdump-tree-original=/dev/stdout",
            str(source),
            "-o",
            "source.o",
        ],
        cwd=build,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def find_body(tree, name):
    """Find what the compiler makes of one routine in its tree."""
    found = tree[tree.index(f"void {name} (") :]
    return found[: found.index("\n}\n")]


def packs_array(code):
    """
    Tell whether the compiler packs an array into a temporary: with a pack call,
    or, as gfortran 11 does, with an allocation of its own.
    """
    return "_gfortran_internal_pack" in code or "__builtin_malloc" in code


def test_copy_and_pointer_numbers_advance_past_separate_highest_suffixes(
    tmp_path,
):
    source = (
        WORK.replace(
            "    call scale(y)",
            indent(
                dedent("""\
                integer :: fort_copy1, FORT_COPY3, fort_contig6
                integer :: old_fort_copy8, fort_contig9_old
                call scale(y)
                call scale(2 * y)"""),
                "    ",
            ),
        )
        .replace("intent(inout) :: x", "intent(in) :: x")
        .replace("x(i, j) = 2", "shared(i, j) = 2")
        .replace(
            "pointer :: shared(:, :) => null()", "allocatable :: shared(:, :)"
        )
    )
    _, text = prepare_work(tmp_path, "call middle(a)", work=source)
    middle = read_routine_text(text, "middle")
    assert "call scale(fort_copy4)" in middle
    assert "call scale(fort_contig7)" in middle


def test_call_that_hands_array_of_assumed_shape_asks_whether_it_is_contiguous(
    tmp_path,
):
    # Whatever the callers hand middle, its call of scale asks when it runs.
    # The dummy stays as it is.
    result, text = prepare_work(
        tmp_path, "call middle(a)\n  call middle(a(1:10:2, :))"
    )
    assert [
        {
            key: row[key]
            for key in (
                "routine",
                "callees",
                "text",
                "arrays",
                "leave",
                "tested",
                "statements",
            )
        }
        for row in result["copies"]
    ] == [
        {
            "routine": "work::middle",
            "callees": ["work::scale"],
            "text": "CALL scale(y)",
            "arrays": ["y"],
            "leave": "y may not be contiguous",
            "tested": "is_contiguous(y)",
            "statements": 1,
        }
    ]
    middle = read_routine_text(text, "middle")
    assert "REAL(KIND = 8), INTENT(INOUT), TARGET :: y(- 1 :, - 1 :)" in middle
    assert TESTED in middle

    # Where the test fails, the stay ends: the finding says so.
    assert [
        (
            row["routine"],
            row["text"],
            row["arrays"],
            row["calls"],
            row["access"],
            row.get("unless"),
        )
        for row in result["audit"]
    ] == [
        (
            "work::middle",
            "CALL scale(y)",
            ["y"],
            ["work::scale"],
            "leave",
            "is_contiguous(y)",
        )
    ]

    # The pointer is CONTIGUOUS: the call hands it over as it is, and nothing is
    # packed before the ELSE.
    tested = find_body(
        dump_compiled_tree(result, tmp_path, "work.f90"), "middle"
    ).split("\n    else\n")[0]
    assert "scale (&fort_contig1);" in tested
    assert not packs_array(tested)


def test_arrays_handed_whole_are_tested_together(tmp_path):
    more = indent(
        dedent("""\
            subroutine both(x, z)
              real(8), contiguous, intent(inout) :: x(:, :), z(:, :)
              x = x + z
            end subroutine
            subroutine pair(y, w)
              real(8), intent(inout) :: y(:, :), w(:, :)
              call both(y, w)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "call pair(a, a)",
        more=more,
        routines=("work::both", "work::pair"),
    )
    assert [row["tested"] for row in result["copies"]] == [
        "is_contiguous(y) .and. is_contiguous(w)"
    ]
    pair = read_routine_text(text, "pair")
    assert "call both(fort_contig1, fort_contig2)" in pair
    assert pair.index("resident%end_epoch()") < pair.index("call both(y, w)")


def test_array_and_value_are_replaced_together(tmp_path):
    more = indent(
        dedent("""\
            subroutine weigh(x, w)
              real(8), contiguous, intent(inout) :: x(:, :)
              real(8), intent(in) :: w(:)
              integer :: i
              do i = 1, size(w)
                x(i, 1) = w(i) * x(i, 1)
              end do
            end subroutine
            subroutine hand(y, w)
              real(8), intent(inout) :: y(:, :), w(:)
              call weigh(y, 2 * w)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "call hand(a, a(:, 1))",
        more=more,
        routines=("work::weigh", "work::hand"),
    )
    hand = read_routine_text(text, "hand")
    assert (
        hand.index("if (is_contiguous(y)) then")
        < hand.index("call weigh(fort_contig1, fort_copy1)")
        < hand.index("resident%release(fort_copy1)")
        < hand.index("resident%end_epoch()")
        < hand.index("call weigh(y, 2 * w)")
    )
    dump_compiled_tree(result, tmp_path, "work.f90")


def declare_middle_argument(declaration):
    """Replace the declaration of y and leave the call to scale in place."""
    return WORK.replace(
        "    real(8), intent(inout) :: y(-1:, -1:)", indent(declaration, "    ")
    )


@pytest.mark.parametrize(
    "declaration",
    [
        "real(8), target :: y(:,:)",
        dedent("""\
            real(8) :: y(:,:), w
            TaRgEt :: w(4), Y"""),
        "real(8), pointer :: y(:,:)",
        dedent("""\
            real(8) :: y(:,:)
            PoInTeR :: y"""),
    ],
)
def test_target_or_pointer_allows_contiguity_test(tmp_path, declaration):
    work = declare_middle_argument(declaration)
    calls = dedent("""\
        shared => a
        call middle(shared)""")
    result, text = prepare_work(tmp_path, calls, work=work)
    middle = read_routine_text(text, "middle")
    assert "is_contiguous(y)" in middle
    assert "fort_contig1 => y" in middle
    dump_compiled_tree(result, tmp_path, "work.f90")


@pytest.mark.parametrize("bound", [None, "4", "size(y,1)"])
def test_stay_ends_before_call_with_array_that_is_no_pointer_or_target(
    tmp_path, bound
):
    # A dummy without INTENT gets no TARGET, even when it gives w its size.
    declaration = "real(8) :: y(-1:, -1:)"
    if bound is not None:
        declaration = dedent(f"""\
            {declaration}
            real(8) :: w
            target :: w({bound})""")

    untargeted = declare_middle_argument(declaration)
    result, text = prepare_work(tmp_path, "call middle(a)", work=untargeted)
    dump_compiled_tree(result, tmp_path, "work.f90")
    assert [row["leave"] for row in result["copies"]] == [
        "y is neither a pointer nor a target"
    ]
    middle = read_routine_text(text, "middle")
    assert "is_contiguous" not in middle
    assert "=> y" not in middle
    assert middle.index("resident%end_epoch()") < middle.index("call scale(y)")
    assert "unless" not in result["audit"][0]


def test_dummy_that_hands_on_to_such_dummy_is_left_as_it_is(tmp_path):
    # top hands middle an array of assumed shape, which middle takes as it
    # stands: only middle's call is tested.
    more = indent(
        dedent("""\
            subroutine top(z)
              real(8), intent(inout) :: z(-1:, -1:)
              call middle(z)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "call top(a)",
        more=more,
        routines=("work::scale", "work::middle", "work::top"),
    )
    assert [row["routine"] for row in result["copies"]] == ["work::middle"]
    assert "call middle(z)\n" in read_routine_text(text, "top")
    assert "CONTIGUOUS" not in read_routine_text(
        text, "top"
    ) + read_routine_text(text, "middle")


def test_each_call_of_one_text_is_written_anew(tmp_path):
    twice = WORK.replace(
        "    call scale(y)\n",
        """\
    call scale(y)
    call scale(y)
""",
    )
    result, text = prepare_work(tmp_path, "call middle(a)", work=twice)
    middle = read_routine_text(text, "middle")
    assert [row["statements"] for row in result["copies"]] == [2]
    assert middle.count("if (is_contiguous(y)) then") == 2
    assert "call scale(fort_contig1)" in middle
    assert "call scale(fort_contig2)" in middle


def test_condition_of_rewritten_call_keeps_blanks_of_character_constant(
    tmp_path,
):
    named = WORK.replace(
        "    call scale(y)\n", "    if (name   == 'a  b') call scale(y)\n"
    ).replace("contains\n", "  character(4) :: name\ncontains\n", 1)
    _result, text = prepare_work(tmp_path, "call middle(a)", work=named)
    assert "    if (name == 'a  b') then\n" in read_routine_text(text, "middle")


def test_pointer_is_tested_inside_condition_of_its_call(tmp_path):
    # A pointer may point at a section with a stride.
    # The call of a one-line IF becomes an IF construct.
    more = indent(
        dedent("""\
            subroutine filler(x)
              real(8), contiguous, intent(out) :: x(:, :)
              integer :: i, j
              do j = 1, size(x, 2)
                do i = 1, size(x, 1)
                  x(i, j) = i + j
                end do
              end do
            end subroutine
            subroutine pointed(flag)
              logical, intent(in) :: flag
              if (flag) call filler(shared)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "shared => a(:, 1:10:2)\n  call pointed(.true.)",
        more=more,
        routines=("work::filler", "work::pointed"),
    )
    assert [(row["text"], row["tested"]) for row in result["copies"]] == [
        ("IF (flag) CALL filler(shared)", "is_contiguous(shared)"),
    ]
    pointed = read_routine_text(text, "pointed").lower()
    assert (
        pointed.index("if (flag) then")
        < pointed.index("if (is_contiguous(shared)) then")
        < pointed.index("fort_contig1 => shared")
        < pointed.index("call filler(fort_contig1)")
        < pointed.index("call resident%end_epoch()")
        < pointed.index("call filler(shared)")
        < pointed.index("""\
      end if
    end if
""")
    )
    dump_compiled_tree(result, tmp_path, "work.f90")


def test_stay_ends_before_routine_with_entries_reads_section(tmp_path):
    # The copy of a section stands at an address the domain would keep a
    # registration of after it is freed, and the next copy of another section
    # may stand there again.
    # One handed to a routine without entries is not bound at all, and a section
    # that is simply contiguous is handed over as it stands.
    # A section asks nothing when the call runs.
    more = indent(
        dedent("""\
            subroutine reader(x, z)
              real(8), intent(in) :: x(6, 6)
              real(8), contiguous, intent(inout) :: z(:, :)
              integer :: i, j
              do j = 1, 6
                do i = 1, 6
                  z(i, j) = x(i, j)
                end do
              end do
            end subroutine
            subroutine quiet(x)
              real(8), intent(in) :: x(6, *)
              print *, x(1, 1)
            end subroutine
            subroutine sections(w, z)
              real(8), contiguous, intent(inout) :: w(-1:, -1:), z(:, :)
              call reader(w(1:11:2, :), z)
              call quiet(w(1:11:2, :))
              call scale(w(1:11:2, :))
              call reader(w(:, 2:5), z)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "call sections(a, a)",
        more=more,
        routines=(
            "work::scale",
            "work::reader",
            "work::quiet",
            "work::sections",
        ),
    )
    assert [
        (row["text"], row["arrays"], row["leave"]) for row in result["copies"]
    ] == [
        (
            "CALL reader(w(1 : 11 : 2, :), z)",
            ["w(1 : 11 : 2, :)"],
            "it hands a section of w",
        ),
        (
            "CALL scale(w(1 : 11 : 2, :))",
            ["w(1 : 11 : 2, :)"],
            "it hands a section of w",
        ),
    ]
    sections = read_routine_text(text, "sections")
    assert sections.index("resident%end_epoch()") < sections.index(
        "call reader(w(1:11:2, :), z)"
    )
    assert "is_contiguous" not in sections
    assert [
        (row["text"], row["access"])
        for row in result["audit"]
        if row["routine"] == "work::sections"
    ] == [
        ("CALL reader(w(1 : 11 : 2, :), z)", "leave"),
        ("CALL quiet(w(1 : 11 : 2, :))", "arrays"),
        ("CALL scale(w(1 : 11 : 2, :))", "leave"),
    ]
    assert "call quiet(w(1:11:2, :))" in sections
    assert "call scale(w(1:11:2, :))" in sections
    assert "call reader(w(:, 2:5), z)" in sections


def test_function_is_tested_and_optional_dummy_ends_stay(tmp_path):
    # A function reference is written once with a pointer and once after the end
    # of the stay; an optional dummy may be absent, which no test may ask, and
    # the stay ends before its call as it stands.
    more = indent(
        dedent("""\
            real(8) function total_of(x)
              real(8), contiguous, intent(in) :: x(:, :)
              integer :: i, j
              total_of = 0
              do j = 1, size(x, 2)
                do i = 1, size(x, 1)
                  total_of = total_of + x(i, j)
                end do
              end do
            end function
            subroutine either(v, o)
              real(8), intent(inout), target :: v(-1:, -1:)
              real(8), optional, intent(inout) :: o(-1:, -1:)
              real(8) :: s
              s = total_of(v)
              if (present(o)) call scale(o)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "call either(a(1:10:2, :), a(1:10:2, :))",
        more=more,
        routines=("work::scale", "work::total_of", "work::either"),
    )
    assert [
        (row["text"], row["leave"], row.get("tested"))
        for row in result["copies"]
    ] == [
        ("s = total_of(v)", "v may not be contiguous", "is_contiguous(v)"),
        ("IF (PRESENT(o)) CALL scale(o)", "o may be absent", None),
    ]
    either = read_routine_text(text, "either")
    ending = "if (resident%active) call resident%end_epoch()\n"
    assert (
        either.index("if (is_contiguous(v)) then")
        < either.index("fort_contig1 => v")
        < either.index("s = total_of(fort_contig1)")
        < either.index("    else\n")
        < either.index(ending)
        < either.index("      s = total_of(v)")
        < either.index("    end if\n")
        < either.lower().index("if (present(o)) then")
        < either.rindex(ending)
        < either.lower().index("call scale(o)")
        < either.rindex("end if")
    )
    assert [
        (row["text"], row["access"], row.get("unless"))
        for row in result["audit"]
    ] == [
        ("s = total_of(v)", "leave", "is_contiguous(v)"),
        ("IF (PRESENT(o)) CALL scale(o)", "leave", None),
    ]
    dump_compiled_tree(result, tmp_path, "work.f90")


VALUE_ROUTINES = ("values::divide*", "values::double", "values::step")


class ValueForm(NamedTuple):
    """A case of `step` in `values.f90` and what stands in for its copy."""

    form: str

    # Whether the call manages a temporary, or the stay on the device ends
    # before it.
    # Neither where the callee gets the array itself.
    temporary: bool = False
    leaves: bool = False

    # The kernels that the call launches while the stay lasts.
    launches: int = 1


VALUE_FORMS = [
    # Values that no variable holds.
    ValueForm("constructor", temporary=True),
    ValueForm("implied do", temporary=True),
    ValueForm("operation", temporary=True),
    ValueForm("parentheses", temporary=True),
    ValueForm("intrinsic", temporary=True),
    ValueForm("keywords", temporary=True),
    ValueForm("explicit shape", temporary=True),
    ValueForm("no intent", temporary=True),
    ValueForm("mask", temporary=True),
    #
    # Element fields.
    ValueForm("field", temporary=True),
    ValueForm("field section", temporary=True),
    ValueForm("nested field", temporary=True),
    ValueForm("field by keyword", temporary=True),
    #
    # Copies that no temporary can stand in for.
    ValueForm("function", leaves=True),
    ValueForm("unknown rank", leaves=True),
    ValueForm("changed field", leaves=True),
    ValueForm("guarded component", leaves=True),
    #
    # Storage that lasts longer than the call.
    ValueForm("whole array"),
    ValueForm("column"),
    ValueForm("slice"),
    ValueForm("pointer function"),
]


@pytest.fixture(scope="module")
def value_calls(tmp_path_factory):
    """Split the resident text of `step` by the form of its argument."""
    directory = tmp_path_factory.mktemp("values")
    result, text = prepare_sources(
        directory,
        [RESIDENT / "copies/values.f90", RESIDENT / "copies/values_main.f90"],
        VALUE_ROUTINES,
    ).select_source("values.f90")

    # Any temporary has a type, kind and rank that a compiler accepts.
    dump_compiled_tree(result, directory, "values.f90")

    _, *branches = read_routine_text(text, "step").split("if (form == ('")
    return dict(branch.split("')) then\n", 1) for branch in branches)


@pytest.mark.parametrize("row", VALUE_FORMS, ids=lambda row: row.form)
def test_entry_keeps_no_copy_of_value(value_calls, row):
    call = value_calls[row.form]
    assert ("resident%release(fort_copy" in call) is row.temporary
    assert ("resident%end_epoch()" in call) is row.leaves


def test_complex_part_is_handed_over_as_written(tmp_path):
    # GNU Fortran 11 takes no temporary with `source=(z%re)`.
    more = indent(
        dedent("""\
            subroutine halve(z)
              complex(8), intent(inout) :: z(-1:, -1:)
              call scale(z%re)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path, "", more=more, routines=("work::scale", "work::halve")
    )
    (copied,) = result["copies"]
    assert copied["leave"] == "z % re may stand in a copy"
    assert "call scale(z%re)" in read_routine_text(text, "halve")
    dump_compiled_tree(result, tmp_path, "work.f90")


@pytest.mark.parametrize("writes", ["", "print *, i"], ids=["entry", "host"])
def test_epoch_ends_for_value_only_where_entry_runs(tmp_path, writes):
    # As ELMM's `Solver = PoisFFT_Solver([Prnx, Prny, Prnz], ...)`, whose
    # function has no Entry.
    more = indent(
        dedent(f"""\
            real(8) function measure(x)
              real(8), intent(in) :: x(:)
              integer :: i
              do i = 1, size(x)
                shared(i, 1) = x(i)
                {writes}
              end do
              measure = 1
            end function
            subroutine relate(y)
              real(8), contiguous, intent(inout) :: y(:, :)
              y(1, 1) = measure(2 * y(:, 1))
            end subroutine"""),
        "  ",
    )
    result, _ = prepare_work(
        tmp_path,
        "",
        work=WORK.replace(
            "pointer :: shared(:, :) => null()", "allocatable :: shared(:, :)"
        ),
        more=more,
        routines=("work::measure", "work::relate"),
    )
    assert [row["leave"] for row in result["copies"]] == (
        [] if writes else ["a function reference hands 2 * y(:, 1)"]
    )


class CopyCase(NamedTuple):
    target: str
    reasons: list[str]


@pytest.mark.parametrize(
    ("target", "reasons"),
    [
        CopyCase(
            ", target",
            ["the statement cannot be written in a branch of its own"] * 2,
        ),
        CopyCase(
            "",
            [
                "v is neither a pointer nor a target",
                "w is neither a pointer nor a target",
            ],
        ),
    ],
)
def test_statement_with_two_references_that_hand_copies_is_not_tested(
    tmp_path,
    target,
    reasons,
):
    # Each reference would be written anew in a branch of its own: the statement
    # stays, and the stay ends before it once.
    more = indent(
        dedent(f"""\
            real(8) function total_of(x)
              real(8), contiguous, intent(in) :: x(:, :)
              total_of = sum(x)
            end function
            subroutine two(v, w)
              real(8), intent(inout){target} :: v(-1:, -1:), w(-1:, -1:)
              real(8) :: s
              s = total_of(v) + total_of(w)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        "call two(a, a)",
        more=more,
        routines=("work::total_of", "work::two"),
    )
    assert [row["leave"] for row in result["copies"]] == reasons
    two = read_routine_text(text, "two")
    assert two.count("call resident%end_epoch()") == 1
    assert "is_contiguous" not in two


def test_host_calls_passing_contiguous_arrays_or_routines_stay_unchanged(
    tmp_path,
):
    # An allocatable array is handed over as it is, a CONTIGUOUS dummy too, and
    # a routine that is not selected runs on the host: the audit gives the
    # array to the host around its call.
    more = indent(
        dedent("""\
            subroutine report(r)
              real(8), contiguous, intent(in) :: r(:, :)
              !$omp single
              print *, sum(r)
              !$omp end single
            end subroutine
            subroutine plain(y)
              real(8), contiguous, intent(inout) :: y(-1:, -1:)
              call scale(y)
            end subroutine
            subroutine host(y)
              real(8), intent(inout) :: y(-1:, -1:)
              call report(y)
            end subroutine"""),
        "  ",
    )
    result, text = prepare_work(
        tmp_path,
        """call scale(a)
  call plain(a)
  call host(a(1:10:2, :))""",
        more=more,
        routines=("work::scale", "work::plain", "work::host"),
    )
    assert result["copies"] == []
    assert "fort_copy" not in text
    assert "is_contiguous" not in text
    assert [
        (row["text"], row["arrays"], row["access"]) for row in result["audit"]
    ] == [("CALL report(y)", ["y"], "arrays")]


def test_binding_passes_object_at_named_dummy_and_tests_other_arguments(
    tmp_path,
):
    for binding, args in (
        ("", "self, x"),
        (", pass(self)", "x, self"),
        (", nopass", "x"),
    ):
        receiver = "class(box) :: self" if "self" in args else ""
        work = (
            WORK.replace(
                "real(8), pointer",
                dedent(f"""\
                    type box
                    contains
                      procedure{binding} :: scale
                    end type
                    type(box) :: b
                    real(8), pointer"""),
            )
            .replace(
                "subroutine scale(x)",
                dedent(f"""\
                    subroutine scale({args})
                      {receiver}"""),
            )
            .replace("call scale(y)", "call b%scale(y)")
        )
        result, text = prepare_work(
            tmp_path / args, "call middle(a)", work=work
        )
        (copy,) = result["copies"]
        assert copy["arrays"] == ["y"]
        middle = read_routine_text(text, "middle")
        assert "call b % scale(fort_contig1)" in middle


@pytest.mark.parametrize(
    ("intent", "statement"),
    [
        ("in", "shared(i, j) = 2 * x(i, j)"),
        ("out", "x(i, j) = 2"),
        ("inout", "x(i, j) = 2 * x(i, j)"),
    ],
)
def test_ambiguous_binding_cannot_replace_writers_argument(
    tmp_path, intent, statement
):
    work = write_two_bindings("box", intent, statement, narrows=False)
    result, text = prepare_work(tmp_path, "call middle(a(::2,:))", work=work)
    (copy,) = result["copies"]
    assert "leave" in copy
    middle = read_routine_text(text, "middle")
    assert middle.index("resident%end_epoch()") < middle.index(
        "call one%scale(y)"
    )
    assert "fort_copy" not in middle


def test_receiver_type_selects_descriptor_or_copy(tmp_path):
    def prepare_receiver(type_name):
        work = write_two_bindings(
            type_name, "inout", "x(i, j) = 2 * x(i, j)", narrows=True
        )
        result, text = prepare_work(
            tmp_path / type_name, "call middle(a(::2,:))", work=work
        )
        return result["copies"], read_routine_text(text, "middle")

    # write_y takes the descriptor of y.
    copies, middle = prepare_receiver("box")
    assert copies == []
    assert "fort_copy" not in middle
    assert "resident%end_epoch()" not in middle

    (copy,), middle = prepare_receiver("unrelated")
    assert copy["callees"] == ["work::scale"]
    assert "call b % scale(fort_contig1)" in middle


def test_keyword_excludes_unrelated_writer_from_copy_plan(tmp_path):
    work = write_two_bindings(
        "unrelated",
        "inout",
        "x(i, j) = 2 * x(i, j)",
        narrows=False,
        writer_dummy="dest",
    ).replace("call one%scale(y)", "call one%scale(x=y)")
    result, text = prepare_work(tmp_path, "call middle(a(::2,:))", work=work)
    (copy,) = result["copies"]
    assert copy["callees"] == ["work::scale"]
    middle = read_routine_text(text, "middle")
    assert "call one % scale(x=fort_contig1)" in middle


def write_two_bindings(
    type_name, intent, statement, *, narrows, writer_dummy="x"
):
    """
    One binding writes through a descriptor. Another takes a copy.

    Unless ``narrows``, SELECT TYPE binds the Receiver, which may run both.
    """
    if narrows:
        receiver = f"type({type_name})"
        call = "call b%scale(y)"
    else:
        receiver = f"class({type_name}), allocatable"
        call = dedent("""\
            if (.not. allocated(b)) allocate(b)
            select type (one => b)
            class default
            call one%scale(y)
            end select""")
    declarations = dedent(f"""\
        type box
        contains
          procedure, nopass :: scale => write_y
        end type
        type unrelated
        contains
          procedure, nopass :: scale
        end type
        {receiver} :: b
        real(8), pointer""")
    writer = dedent(f"""\
        subroutine write_y({writer_dummy})
          real(8), intent(inout) :: {writer_dummy}(:, :)
          {writer_dummy}(1,1) = 3
        end subroutine""")
    work = (
        WORK.replace("real(8), pointer", declarations)
        .replace("call scale(y)", call)
        .replace("intent(inout) :: x", f"intent({intent}) :: x")
        .replace("x(i, j) = 2 * x(i, j)", statement)
    )
    return work.format(more=writer)


def test_defined_operator_cannot_keep_temporary_after_call(tmp_path):
    operation = dedent("""\
        real(8) :: n
        n = .measure. y""")
    work = (
        WORK.replace(
            "pointer :: shared(:, :) => null()", "allocatable :: shared(:, :)"
        )
        .replace(
            "contains",
            """\
interface operator(.measure.)
  module procedure measure
end interface
contains""",
        )
        .replace("call scale(y)", indent(operation, "    ").lstrip())
    )
    measure = dedent("""\
        real(8) function measure(x)
          real(8), contiguous, intent(in) :: x(:,:)
          integer :: i, j
          do j = 1, size(x, 2)
            do i = 1, size(x, 1)
              shared(i,j) = x(i,j)
            end do
          end do
          measure = 1
        end function""")
    result, text = prepare_work(
        tmp_path,
        "call middle(a(::2,:))",
        work=work,
        more=measure,
        routines=("work::middle", "work::measure"),
    )
    assert result["selection"]["entries"] == 1
    middle = read_routine_text(text, "middle")
    assert middle.index("resident%end_epoch()") < middle.index(".measure. y")


def test_identical_calls_in_different_blocks_preserve_writes(tmp_path):
    result, text = prepare_work(
        tmp_path,
        "call middle(a(::2,:))",
        work=(RESIDENT / "copies/block_calls.f90").read_text(),
        routines=("readers::scale", "work::middle"),
    )
    assert result["selection"]["entries"] == 1
    middle = read_routine_text(text, "middle")
    assert "fort_copy" not in middle.split("use writers")[1]
    assert middle.count("resident%end_epoch()") == 2
