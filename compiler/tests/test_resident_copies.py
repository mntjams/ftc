"""A call that would hand a procedure that sees to its arrays a copy hands it the array itself, or a copy it manages.

A CONTIGUOUS dummy, or one of explicit shape, takes an array that is not
known to be contiguous through a copy that the caller makes and unpacks
again; gfortran 11 makes it for a CONTIGUOUS dummy even where the array is
contiguous. A selected procedure handed the copy keeps the copy's values on
the device, where they are lost when the copy is unpacked. The call asks
whether the array is contiguous when it runs: if it is, a CONTIGUOUS pointer
hands it over as it stands.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

pytestmark = pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)

# scale doubles an array with an entry; middle hands its dummy on whole, as PostPoisson hands Phi to the
# masked velocity correction in ELMM.
WORK = """module work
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
"""

MAIN = """program main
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
"""

# The call as it is written anew: through a CONTIGUOUS pointer where the array is contiguous when it runs, and
# through a temporary of its own, which the domain knows, otherwise.
TESTED = """    if (is_contiguous(y)) then
      block
        real(kind(y)), pointer, contiguous :: fort_contig1(:, :)
        fort_contig1 => y
        call scale(fort_contig1)
      end block
    else
      block
        use fort_resident_application, only: resident
        real(kind(y)), allocatable :: fort_copy1(:, :)
        if (resident%active) call resident%observe(resident%held(y))
        allocate(fort_copy1, source=y)
        call scale(fort_copy1)
        if (resident%active) call resident%observe(resident%held(fort_copy1))
        if (resident%active) call resident%host_takes(resident%held(y))
        y = fort_copy1
        if (resident%active) call resident%release(fort_copy1)
        deallocate(fort_copy1)
      end block
    end if
"""


def prepared(
    tmp_path,
    calls,
    *,
    more="",
    procedures=("work::scale", "work::middle"),
    work=WORK,
    **options,
):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "work.f90").write_text(work.format(more=more))
    (tmp_path / "main.f90").write_text(MAIN.format(calls=calls))
    project = ResidentProject(
        (tmp_path / "work.f90", tmp_path / "main.f90"),
        Selection(procedures),
        **options,
    )
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    return result, (tmp_path / "prepared/sources/work.f90").read_text()


def procedure(text, name):
    """The text of one subroutine of a source."""
    start = text.index(f"subroutine {name}(")
    return text[start : text.index("end subroutine", start)]


def compiled_tree(result, tmp_path, name):
    """The tree that the compiler makes of a resident source before it optimizes, where it packs arrays: gfortran
    11's where there is one, which packs for a CONTIGUOUS dummy whatever the array is when the program runs."""
    fortran = shutil.which("gfortran-11") or required_fortran()
    units = [
        RUNTIME / "scoped_memory.f90",
        RUNTIME / "resident_domain.f90",
        RUNTIME / "resident_application.f90",
        *(Path(entry) / "shared_interface.f90" for entry in result["entries"]),
    ]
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


def body(tree, name):
    """What the compiler makes of one procedure."""
    found = tree[tree.index(f"void {name} (") :]
    return found[: found.index("\n}\n")]


def packs(code):
    """Whether the compiler packs an array into a temporary: with a pack call, or, as gfortran 11 does, with an
    allocation of its own."""
    return "_gfortran_internal_pack" in code or "__builtin_malloc" in code


def test_a_call_that_hands_an_array_of_assumed_shape_asks_whether_it_is_contiguous(
    tmp_path,
):
    # Whatever the callers hand middle, its call of scale asks when it runs. The dummy stays as it is.
    result, text = prepared(
        tmp_path, "call middle(a)\n  call middle(a(1:10:2, :))"
    )
    assert [
        {
            key: row[key]
            for key in (
                "procedure",
                "callees",
                "text",
                "arrays",
                "temporaries",
                "tested",
                "statements",
            )
        }
        for row in result["copies"]
    ] == [
        {
            "procedure": "work::middle",
            "callees": ["work::scale"],
            "text": "CALL scale(y)",
            "arrays": ["y"],
            "temporaries": True,
            "tested": "is_contiguous(y)",
            "statements": 1,
        }
    ]
    middle = procedure(text, "middle")
    assert "REAL(KIND = 8), INTENT(INOUT), TARGET :: y(- 1 :, - 1 :)" in middle
    assert TESTED in middle
    # Where the test fails, the call brings the array back and hands it to the host: the finding says so.
    assert [
        (
            row["procedure"],
            row["text"],
            row["arrays"],
            row["calls"],
            row["access"],
            row["unless"],
        )
        for row in result["audit"]
    ] == [
        (
            "work::middle",
            "CALL scale(y)",
            ["y"],
            ["work::scale"],
            "arrays",
            "is_contiguous(y)",
        )
    ]
    # The pointer is CONTIGUOUS: the call hands it over as it is, and nothing is packed before the ELSE.
    tested = body(compiled_tree(result, tmp_path, "work.f90"), "middle").split(
        "\n    else\n"
    )[0]
    assert "scale (&fort_contig1);" in tested
    assert not packs(tested)


def test_arrays_handed_whole_are_tested_together(tmp_path):
    more = """  subroutine both(x, z)
    real(8), contiguous, intent(inout) :: x(:, :), z(:, :)
    x = x + z
  end subroutine
  subroutine pair(y, w)
    real(8), intent(inout) :: y(:, :), w(:, :)
    call both(y, w)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "call pair(a, a)",
        more=more,
        procedures=("work::both", "work::pair"),
    )
    assert [row["tested"] for row in result["copies"]] == [
        "is_contiguous(y) .and. is_contiguous(w)"
    ]
    pair = procedure(text, "pair")
    assert "call both(fort_contig1, fort_contig2)" in pair
    assert "call both(fort_copy1, fort_copy2)" in pair


def test_an_array_that_is_neither_a_pointer_nor_a_target_keeps_its_temporary_alone(
    tmp_path,
):
    # A dummy without INTENT gets no TARGET in the resident source: no pointer may point at it.
    untargeted = WORK.replace(
        "    real(8), intent(inout) :: y(-1:, -1:)\n",
        "    real(8) :: y(-1:, -1:)\n",
    )
    result, text = prepared(tmp_path, "call middle(a)", work=untargeted)
    assert [
        (row["untested"], row["temporaries"]) for row in result["copies"]
    ] == [("y is neither a pointer nor a target", True)]
    middle = procedure(text, "middle")
    assert "is_contiguous" not in middle
    assert "call scale(fort_copy1)" in middle
    assert "unless" not in result["audit"][0]


def test_a_dummy_that_hands_on_to_such_a_dummy_is_left_as_it_is(tmp_path):
    # top hands middle an array of assumed shape, which middle takes as it stands: only middle's call is tested.
    more = """  subroutine top(z)
    real(8), intent(inout) :: z(-1:, -1:)
    call middle(z)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "call top(a)",
        more=more,
        procedures=("work::scale", "work::middle", "work::top"),
    )
    assert [row["procedure"] for row in result["copies"]] == ["work::middle"]
    assert "call middle(z)\n" in procedure(text, "top")
    assert "CONTIGUOUS" not in procedure(text, "top") + procedure(
        text, "middle"
    )


def test_each_call_of_one_text_is_written_anew(tmp_path):
    twice = WORK.replace(
        "    call scale(y)\n", "    call scale(y)\n    call scale(y)\n"
    )
    result, text = prepared(tmp_path, "call middle(a)", work=twice)
    middle = procedure(text, "middle")
    assert [row["statements"] for row in result["copies"]] == [2]
    assert middle.count("if (is_contiguous(y)) then") == 2
    assert "call scale(fort_contig1)" in middle
    assert "call scale(fort_contig2)" in middle


def test_a_pointer_is_pointed_at_and_its_temporary_follows_the_dummy(tmp_path):
    # A pointer may point at a section with a stride. Where it does, a callee that only reads gets a temporary
    # it does not give back, one that only defines it one that takes nothing in, and the temporary holds on to
    # the pointer's target, which the callee may point the pointer away from. The call of a one-line IF becomes
    # an IF construct.
    more = """  subroutine reader(x, total)
    real(8), intent(in) :: x(12, *)
    real(8), intent(out) :: total
    integer :: i, j
    total = 0
    do j = 1, 6
      do i = 1, 12
        total = total + x(i, j)
      end do
    end do
  end subroutine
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
    real(8) :: total
    call reader(shared, total)
    if (flag) call filler(shared)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "shared => a(:, 1:10:2)\n  call pointed(.true.)",
        more=more,
        procedures=("work::reader", "work::filler", "work::pointed"),
    )
    assert [(row["text"], row["tested"]) for row in result["copies"]] == [
        ("CALL reader(shared, total)", "is_contiguous(shared)"),
        ("IF (flag) CALL filler(shared)", "is_contiguous(shared)"),
    ]
    pointed = procedure(text, "pointed")
    read = pointed[: pointed.index("if (flag) then")]
    assert (
        read.index("fort_contig1 => shared")
        < read.index("call reader(fort_contig1, total)")
        < read.index("    else\n")
    )
    assert (
        read.index("fort_copy1_target => shared")
        < read.index("allocate(fort_copy1, source=fort_copy1_target)")
        < read.index("call reader(fort_copy1, total)")
        < read.index("call resident%release(fort_copy1)")
        < read.index("deallocate(fort_copy1)")
    )
    assert "= fort_copy1\n" not in read
    defined = pointed[pointed.index("if (flag) then") :]
    assert defined.index("if (is_contiguous(shared)) then") < defined.index(
        "call filler(fort_contig2)"
    )
    assert (
        "call resident%observe(resident%held(fort_copy2_target))" not in defined
    )
    assert (
        defined.index("allocate(fort_copy2, mold=fort_copy2_target)")
        < defined.index("call filler(fort_copy2)")
        < defined.index("fort_copy2_target = fort_copy2")
        < defined.index("      end if\n    end if\n")
    )
    compiled_tree(result, tmp_path, "work.f90")


def test_a_section_that_a_procedure_with_entries_only_reads_is_copied_and_released(
    tmp_path,
):
    # The copy of a section stands at an address the domain would keep a registration of after it is freed,
    # and the next copy of another section may stand there again. One the callee may change makes the stay
    # end before the call already, one handed to a procedure without entries is not bound at all, and a section
    # that is simply contiguous is handed over as it stands. A section asks nothing when the call runs.
    more = """  subroutine reader(x, total)
    real(8), intent(in) :: x(6, *)
    real(8), intent(out) :: total
    integer :: i, j
    total = 0
    do j = 1, 6
      do i = 1, 6
        total = total + x(i, j)
      end do
    end do
  end subroutine
  subroutine quiet(x)
    real(8), intent(in) :: x(6, *)
    print *, x(1, 1)
  end subroutine
  subroutine sections(w)
    real(8), contiguous, intent(inout) :: w(-1:, -1:)
    real(8) :: total
    call reader(w(1:11:2, :), total)
    call quiet(w(1:11:2, :))
    call scale(w(1:11:2, :))
    call reader(w(:, 2:5), total)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "call sections(a)",
        more=more,
        procedures=(
            "work::scale",
            "work::reader",
            "work::quiet",
            "work::sections",
        ),
    )
    assert [
        (row["text"], row["arrays"], row.get("temporaries"), row["untested"])
        for row in result["copies"]
    ] == [
        (
            "CALL reader(w(1 : 11 : 2, :), total)",
            ["w(1 : 11 : 2, :)"],
            True,
            "it hands sections alone",
        )
    ]
    sections = procedure(text, "sections")
    assert "real(kind(w)), allocatable :: fort_copy1(:, :)" in sections
    copied = sections[
        sections.index("allocate(fort_copy1, source=w(1 : 11 : 2, :))") :
    ]
    assert copied.index("call reader(fort_copy1, total)") < copied.index(
        "call resident%release(fort_copy1)"
    )
    # The audit sees the array used at the call and brings it back there; the call does not ask again.
    assert "resident%held(w(1 : 11 : 2, :))" not in sections
    assert "is_contiguous" not in sections
    assert [
        (row["text"], row["access"])
        for row in result["audit"]
        if row["procedure"] == "work::sections"
    ] == [
        ("CALL reader(w(1 : 11 : 2, :), total)", "arrays"),
        ("CALL quiet(w(1 : 11 : 2, :))", "arrays"),
        ("CALL scale(w(1 : 11 : 2, :))", "leave"),
        ("CALL reader(w(:, 2 : 5), total)", "arrays"),
    ]
    assert "call quiet(w(1:11:2, :))" in sections
    assert "call scale(w(1:11:2, :))" in sections
    assert "call reader(w(:, 2:5), total)" in sections


def test_where_no_temporary_can_stand_in_the_stay_ends_where_the_test_fails(
    tmp_path,
):
    # A function reference is written once with a pointer and once after the end of the stay; an optional
    # dummy may be absent, which no test may ask, and the stay ends before its call as it stands.
    more = """  real(8) function total_of(x)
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
    real(8), intent(inout) :: v(-1:, -1:)
    real(8), optional, intent(inout) :: o(-1:, -1:)
    real(8) :: s
    s = total_of(v)
    if (present(o)) call scale(o)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "call either(a(1:10:2, :), a(1:10:2, :))",
        more=more,
        procedures=("work::scale", "work::total_of", "work::either"),
    )
    assert [
        (row["text"], row["leave"], row.get("tested"), row.get("untested"))
        for row in result["copies"]
    ] == [
        (
            "s = total_of(v)",
            "a function reference hands them",
            "is_contiguous(v)",
            None,
        ),
        (
            "IF (PRESENT(o)) CALL scale(o)",
            "o may be absent",
            None,
            "o may be absent",
        ),
    ]
    either = procedure(text, "either")
    ending = "if (resident%active) call resident%end_epoch()\n"
    assert (
        either.index("if (is_contiguous(v)) then")
        < either.index("fort_contig1 => v")
        < either.index("s = total_of(fort_contig1)")
        < either.index("    else\n")
        < either.index(ending)
        < either.index("      s = total_of(v)")
        < either.index("    end if\n")
        < either.rindex(ending)
        < either.index("if (present(o)) call scale(o)")
    )
    assert [
        (row["text"], row["access"], row.get("unless"))
        for row in result["audit"]
    ] == [
        ("s = total_of(v)", "leave", "is_contiguous(v)"),
        ("IF (PRESENT(o)) CALL scale(o)", "leave", None),
    ]
    compiled_tree(result, tmp_path, "work.f90")


def test_a_statement_with_two_references_that_hand_copies_is_not_tested(
    tmp_path,
):
    # Each reference would be written anew in a branch of its own: the statement stays, and the stay ends
    # before it once.
    more = """  real(8) function total_of(x)
    real(8), contiguous, intent(in) :: x(:, :)
    total_of = sum(x)
  end function
  subroutine two(v, w)
    real(8), intent(inout) :: v(-1:, -1:), w(-1:, -1:)
    real(8) :: s
    s = total_of(v) + total_of(w)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "call two(a, a)",
        more=more,
        procedures=("work::total_of", "work::two"),
    )
    assert [row["untested"] for row in result["copies"]] == [
        "the statement cannot be written in a branch of its own"
    ] * 2
    two = procedure(text, "two")
    assert two.count("call resident%end_epoch()") == 1
    assert "is_contiguous" not in two


def test_calls_that_hand_contiguous_arrays_or_procedures_on_the_host_are_left_as_they_are(
    tmp_path,
):
    # An allocatable array is handed over as it is, a CONTIGUOUS dummy too, and a procedure that is not
    # selected runs on the host: the audit gives the array to the host around its call.
    more = """  subroutine report(r)
    real(8), contiguous, intent(in) :: r(:, :)
    print *, sum(r)
  end subroutine
  subroutine plain(y)
    real(8), contiguous, intent(inout) :: y(-1:, -1:)
    call scale(y)
  end subroutine
  subroutine host(y)
    real(8), intent(inout) :: y(-1:, -1:)
    call report(y)
  end subroutine"""
    result, text = prepared(
        tmp_path,
        "call scale(a)\n  call plain(a)\n  call host(a(1:10:2, :))",
        more=more,
        procedures=("work::scale", "work::plain", "work::host"),
        follow=False,
    )
    assert result["copies"] == []
    assert "fort_copy" not in text
    assert "is_contiguous" not in text
    assert [
        (row["text"], row["arrays"], row["access"]) for row in result["audit"]
    ] == [("CALL report(y)", ["y"], "arrays")]
