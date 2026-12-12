"""An array that every assignment gives one constant is read as that constant."""

import subprocess
from pathlib import Path

from compiler.resident.constant_arrays import fold_constant_arrays
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran

MASKS = """module masks
implicit none
contains
subroutine smooth(u, t, n, m, open)
integer, intent(in) :: n, m
logical, intent(in) :: open
real(8), intent(inout) :: u(0:m, n)
real(8), intent(in) :: t(0:m, n)
integer :: i, j
integer, allocatable :: use(:, :), act(:, :)
logical, allocatable :: on(:)
allocate(use(0:m, 1:n))
allocate(act(0:m, 1:n))
allocate(on(n))
do j = 1, n
  on(j) = .true.
  do i = 0, m
    use(i, j) = merge(1, 0, .TRUE.)
  end do
end do
do j = 1, n
  do i = 0, m
    act(i, j) = merge(1, 0, t(i, j) > 0)
  end do
end do
if (.not. open) then
  do j = 1, n
    act(0, j) = 0
  end do
end if
do j = 1, n
  do i = 1, m
    if (use(i - 1, j) /= 0 .and. act(i - 1, j) /= 0 .and. on(j)) u(i, j) = u(i, j) + t(i - 1, j)
  end do
end do
deallocate(use)
deallocate(act)
deallocate(on)
end subroutine
end module
"""


def folded(text, procedure="masks::smooth"):
    return fold_constant_arrays(text, [procedure])


def test_reads_become_the_constant_and_what_made_the_array_goes():
    text, records = folded(MASKS)
    assert [
        (record["array"], record.get("constant")) for record in records
    ] == [("on", ".true."), ("use", "1")]
    # The array that takes two values stays, with all that makes it.
    for kept in (
        "INTEGER, ALLOCATABLE :: act(:, :)",
        "allocate(act(0:m, 1:n))",
        "act(0, j) = 0",
    ):
        assert kept in text
    for gone in ("use", "on(", "allocatable :: on"):
        assert gone not in text.lower()
    assert (
        "if (1 /= 0 .and. act(i - 1, j) /= 0 .and. .true.) u(i, j) = u(i, j) + t(i - 1, j)"
        in text
    )
    # The loop over j that also assigned the other array is gone with its inner loop.
    assert (text.count("do j = 1, n"), text.count("do i = ")) == (3, 2)


def test_the_folded_procedure_computes_what_the_original_did(tmp_path):
    fortran = required_fortran()
    text, _records = folded(MASKS)
    (tmp_path / "masks.f90").write_text(MASKS)
    (tmp_path / "folded.f90").write_text(
        text.replace("module masks", "module folded")
    )
    (tmp_path / "check.f90").write_text("""program check
use masks, only: smooth
use folded, only: smooth_folded => smooth
implicit none
integer, parameter :: n = 7, m = 9
real(8) :: u(0:m, n), v(0:m, n), t(0:m, n)
integer :: pass
call random_number(t)
t = t - 0.3d0
do pass = 1, 2
  call random_number(u)
  v = u
  call smooth(u, t, n, m, pass == 1)
  call smooth_folded(v, t, n, m, pass == 1)
  if (any(u /= v)) error stop 'differs'
end do
print *, 'same'
end program
""")
    subprocess.run(
        [
            fortran,
            "-O0",
            "-fcheck=all",
            "masks.f90",
            "folded.f90",
            "check.f90",
            "-o",
            "check",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        ["./check"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "same" in result.stdout


def changed(old, new):
    assert old in MASKS
    return MASKS.replace(old, new)


def test_an_array_stays_where_something_else_could_give_it_a_value_or_uses_it_whole():
    for text, array, reason in (
        (
            changed("deallocate(use)\n", "call other(use)\ndeallocate(use)\n"),
            "use",
            "it is used by more than its elements",
        ),
        (
            changed(
                "allocate(on(n))\n", "allocate(on(n))\nprint *, size(on)\n"
            ),
            "on",
            "it is used by more than its elements",
        ),
        (
            changed("and. on(j)) u", "and. all(on(j:j))) u"),
            "on",
            "it is read by sections",
        ),
        (
            changed("and. on(j)) u", "and. taken(on(j))) u"),
            "on",
            "it is an argument of a function",
        ),
        (
            changed(
                "allocate(use(0:m, 1:n))\n", "allocate(use(0:m, 1:n), stat=i)\n"
            ),
            "use",
            "a statement allocates it with other arrays, or with options",
        ),
        (
            changed("allocate(on(n))\n", "allocate(on(extent(n)))\n"),
            "on",
            "its bounds call a function",
        ),
        (
            changed("  on(j) = .true.\n", "  on(j) = .true.; i = 0\n"),
            "on",
            "a statement that names it shares its lines, or has a label",
        ),
        # The loop that only fills the array would go, and the statement after it reads where it stopped.
        (
            changed(
                "if (.not. open) then\n", "u(0, 1) = i\nif (.not. open) then\n"
            ),
            "use",
            "a loop that would go leaves i to a later statement",
        ),
    ):
        result, records = folded(text)
        assert {
            record["array"]: record.get("reason") for record in records
        }.get(array) == reason, (array, records)
        assert f"allocate({array}(" in result
    # An array that is given two values, or values by sections, is none of them: it has no record.
    for text in (
        changed(
            "    use(i, j) = merge(1, 0, .TRUE.)\n",
            "    use(i, j) = merge(1, 0, .TRUE.)\n    use(0, j) = 2\n",
        ),
        changed("  on(j) = .true.\n", "  on(j:j) = .true.\n"),
    ):
        assert len(folded(text)[1]) == 1


def test_an_array_of_the_caller_or_of_another_kind_is_not_looked_at():
    kept = MASKS.replace(
        "integer, allocatable :: use(:, :), act(:, :)",
        "integer(8), allocatable :: use(:, :), act(:, :)",
    )
    assert [record["array"] for record in folded(kept)[1]] == ["on"]
    text = """module m
contains
subroutine fill(a, n)
integer, intent(in) :: n
integer, allocatable, intent(inout) :: a(:)
integer :: i
do i = 1, n
  a(i) = 1
end do
end subroutine
end module
"""
    assert folded(text, "m::fill") == (text, [])


LINES = """module lines
implicit none
contains
subroutine smooth(u, n, m, keep)
integer, intent(in) :: n, m
real(8), intent(inout) :: u(0:m+1, n)
real(8), intent(in), optional :: keep(0:m+1, n)
real(8) :: tmp(0:ubound(u,1))
logical :: el(0:ubound(u,1))
integer :: i, j
!$omp parallel do private(i, j, tmp, el)
do j = 1, n
  tmp = u(:, j)
  el = .true.
  if (present(keep)) el = keep(:, j) > 0
  do i = 1, m
    if (el(i-1) .and. el(i+1)) u(i, j) = 0.5d0 * (tmp(i-1) + tmp(i+1))
  end do
end do
end subroutine
subroutine twice(u, n, m, keep)
integer, intent(in) :: n, m
real(8), intent(inout) :: u(0:m+1, n)
real(8), intent(in) :: keep(0:m+1, n)
call smooth(u, n, m)
call smooth(u, n, m, keep)
end subroutine
end module
"""


def test_a_version_without_an_optional_argument_loses_the_mask_the_argument_would_have_set(
    tmp_path,
):
    source = tmp_path / "lines.f90"
    source.write_text(LINES)
    prepared = prepare(
        ResidentProject(
            (source,), Selection(("lines::smooth", "lines::twice"))
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert prepared["selection"]["rejected"] == []
    constant = [
        (record["procedure"], record["array"], record.get("constant"))
        for record in prepared["constant_arrays"]
    ]
    assert [record[1:] for record in constant] == [("el", "1")]
    name = constant[0][0].removeprefix("lines::")
    assert name.startswith("smooth_")
    text = (
        Path(next(row["resident"] for row in prepared["sources"]))
        .read_text(encoding="utf-8")
        .lower()
    )
    # The version with the argument keeps its mask; the one without names none.
    before, _heading, version = text.partition("subroutine " + name)
    version = version[: version.index("end subroutine")]
    assert "el(" in before
    assert "el(" not in version
    assert "tmp(" in version
