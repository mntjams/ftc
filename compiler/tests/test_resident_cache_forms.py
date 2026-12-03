"""A nest written for a CPU's cache: its scratch array is read as what defines it, and its strips are joined."""

import subprocess

import pytest

from compiler.resident.cache_forms import forward_scratch_arrays, join_strips
from compiler.resident.configure import serialize_openmp
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran

STRIPS = """module tiles
implicit none
integer :: strip = 5
contains
subroutine diff(v, u, n)
integer, intent(in) :: n
real(8), intent(in) :: u(-1:n+2)
real(8), intent(inout) :: v(n)
real(8) :: line(0:strip+1), wide(-1:strip+2), sq
integer :: bi, i, li
!$omp parallel private(bi, i, li, sq, line, wide)
!$omp do schedule(runtime)
do bi = 1, n, strip
  do i = bi - 1, min(bi + strip - 1, n) + 1
    li = i - bi + 1
    sq = u(i) * u(i)
    line(li) = sq + 1
  end do
  do i = bi, min(bi + strip - 1, n)
    li = i - bi + 1
    if (u(i) > 0) then
      v(i) = v(i) + line(li + 1) - line(li - 1)
    end if
  end do
end do
!$omp end do
!$omp do
do bi = 1, n, strip
  do i = bi - 2, min(bi + strip, n) + 1
    li = i - bi + 1
    wide(li) = u(i) + 0.5d0
  end do
  do i = bi, min(bi + strip - 1, n)
    li = i - bi + 1
    v(i) = v(i) * wide(li + 1) - wide(li - 2)
  end do
end do
!$omp end do
!$omp end parallel
end subroutine
end module
"""


def serialized(text):
    lines = text.splitlines(keepends=True)
    serialize_openmp(lines, 0, len(lines))
    return "".join(lines)


def test_what_a_parallel_construct_makes_private_reaches_the_loops_it_stands_in_only():
    text = serialized(STRIPS)
    # The construct's clause speaks for both loops: each name stands in them and nowhere else in the construct.
    assert (
        text.count(
            "do bi = 1, n, strip  !$fort private(bi, i, li, line, sq, wide)\n"
        )
        == 2
    )
    # A name that the construct also uses between its loops keeps its value into them, and a collapse
    # clause says how many loops the directive spoke of.
    text = serialized(
        STRIPS.replace(
            "!$omp do schedule(runtime)",
            "sq = 0\n!$omp do collapse(2) private(v)",
        )
    )
    assert (
        "do bi = 1, n, strip  !$fort private(bi, i, li, line, v, wide) collapse(2)\n"
        in text
    )
    assert (
        "do bi = 1, n, strip  !$fort private(bi, i, li, line, wide)\n" in text
    )


def test_a_scratch_array_is_read_as_what_defines_it_and_the_strips_are_joined():
    text, records = forward_scratch_arrays(serialized(STRIPS), ["tiles::diff"])
    assert records == [
        {
            "procedure": "tiles::diff",
            "array": "line",
            "line": 13,
            "forwarded": True,
        },
        {
            "procedure": "tiles::diff",
            "array": "wide",
            "line": 13,
            "forwarded": True,
        },
    ]
    body = text[text.index("integer :: bi") :]
    # The nests that assigned the arrays are gone, and each read is the expression of its element.
    assert "line(" not in body
    assert "wide(" not in body
    assert (
        "v(i) = v(i) + ((u((i+1)) * u((i+1))) + 1) - ((u((i-1)) * u((i-1))) + 1)"
        in body
    )
    assert "v(i) = v(i) * (u((i+1)) + 0.5D0) - (u((i-2)) + 0.5D0)" in body
    assert "!$fort private(bi, i, li, sq)\n" in body
    text, records = join_strips(text, ["tiles::diff"])
    assert records == [
        {"procedure": "tiles::diff", "line": 13, "loops": 1},
        {"procedure": "tiles::diff", "line": 23, "loops": 1},
    ]
    body = text[text.index("integer :: bi") :]
    # Nothing names a strip any more: the scalar that did is read by nothing. A step of less than one
    # runs no strip, which is asked once for the two nests that stand next to each other.
    assert "bi" not in body.replace("integer :: bi", "")
    assert "li =" not in body
    assert body.count("if (strip >= 1) then\n") == 1
    assert body.count("end if\n") == 2
    assert body.count("do i = 1, n  !$fort private(i, li, sq)\n") == 2


def test_a_joined_bound_keeps_the_quotient_it_multiplies():
    # In Fortran 2*n/2 is (2*n)/2: the joined loop must say 2*(n/2), as the strips did.
    source = STRIPS.replace(
        "!$omp do\ndo bi = 1, n, strip\n  do i = bi - 2, min(bi + strip, n) + 1\n",
        "!$omp do\ndo bi = 1, 2*(n/2), strip\n  do i = bi - 2, min(bi + strip, 2*(n/2)) + 1\n",
    )
    source = source.replace(
        "  do i = bi, min(bi + strip - 1, n)\n    li = i - bi + 1\n    v(i) = v(i) * wide",
        "  do i = bi, min(bi + strip - 1, 2*(n/2))\n    li = i - bi + 1\n    v(i) = v(i) * wide",
    )
    assert source.count("2*(n/2)") == 3
    text, _records = forward_scratch_arrays(serialized(source), ["tiles::diff"])
    text, records = join_strips(text, ["tiles::diff"])
    assert [record["line"] for record in records] == [13, 23]
    assert "do i = 1, 2*(n/2)  !$fort private(i, li, sq)\n" in text


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        # One element more than the nest before assigned.
        (
            ("line(li + 1) - line(li - 1)", "line(li + 2) - line(li - 1)"),
            "line may be read where the nest before did not assign it",
        ),
        (
            ("line(li) = sq + 1", "line(li) = sq + v(i)"),
            "what line is assigned from changes in the block",
        ),
        (
            (
                "    line(li) = sq + 1\n",
                "    line(li) = sq + 1\n    line(li) = 2 * line(li)\n",
            ),
            "line is assigned twice",
        ),
        (
            ("line(li) = sq + 1", "line(2 * li) = sq + 1"),
            "a subscript of line is not one variable of the loops and what is added to it",
        ),
        (
            (
                "end do\n!$omp end do\n!$omp do\n",
                "print *, line(1)\nend do\n!$omp end do\n!$omp do\n",
            ),
            "a Print_Stmt follows the nest that assigns it",
        ),
    ],
)
def test_a_scratch_array_stays_where_a_read_is_not_shown_to_be_what_the_nest_assigned(
    change, reason
):
    source = serialized(STRIPS.replace(*change))
    assert source != serialized(STRIPS)
    text, records = forward_scratch_arrays(source, ["tiles::diff"])
    assert {
        "procedure": "tiles::diff",
        "array": "line",
        "reason": reason,
    } in records
    assert "line(li) =" in text or "line(2 * li) =" in text


def test_strips_stay_where_something_but_the_bounds_names_them_or_their_order_was_not_free():
    source, _records = forward_scratch_arrays(
        serialized(STRIPS), ["tiles::diff"]
    )
    # A statement that reads the strip's start.
    kept = source.replace(
        "v(i) = v(i) * (u((i+1))", "v(i) = bi * v(i) * (u((i+1))"
    )
    assert kept != source
    assert [
        record["line"] for record in join_strips(kept, ["tiles::diff"])[1]
    ] == [13]
    # Loops that no directive spoke of run their strips one after another.
    plain = (
        STRIPS.replace("!$omp do schedule(runtime)\n", "")
        .replace("!$omp do\n", "")
        .replace("!$omp end do\n", "")
    )
    assert join_strips(serialized(plain), ["tiles::diff"])[1] == []
    # A constant step needs no question.
    constant, records = join_strips(
        source.replace(", strip  !$fort", ", 4  !$fort").replace(
            "strip - 1", "4 - 1"
        ),
        ["tiles::diff"],
    )
    assert len(records) == 2
    assert "if (" not in constant[constant.index("integer :: bi") :].replace(
        "if (u(i) > 0)", ""
    )


DRIVER = """program check
use tiles, only: diff, strip
use joined, only: diff_joined => diff, strip_joined => strip
implicit none
integer, parameter :: n = 23
real(8) :: u(-1:n+2), v(n), w(n)
integer :: width
call random_number(u)
u = u - 0.3d0
do width = -1, 9
  if (width == 0) cycle
  strip = width
  strip_joined = width
  call random_number(v)
  w = v
  call diff(v, u, n)
  call diff_joined(w, u, n)
  if (any(v /= w)) error stop 'differs'
end do
print *, 'same'
end program
"""


def test_the_rewritten_nest_computes_what_the_original_did(tmp_path):
    fortran = required_fortran()
    text, _records = forward_scratch_arrays(serialized(STRIPS), ["tiles::diff"])
    text, _records = join_strips(text, ["tiles::diff"])
    (tmp_path / "tiles.f90").write_text(STRIPS)
    (tmp_path / "joined.f90").write_text(
        text.replace("module tiles", "module joined")
    )
    (tmp_path / "check.f90").write_text(DRIVER)
    subprocess.run(
        [
            fortran,
            "-O0",
            "-fcheck=all",
            "tiles.f90",
            "joined.f90",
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


def test_a_preparation_compiles_the_nests_and_records_what_it_took_back(
    tmp_path,
):
    source = tmp_path / "tiles.f90"
    source.write_text(STRIPS)
    prepared = prepare(
        ResidentProject((source,), Selection(("tiles::diff",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["nests"], summary["rejected"]) == (2, [])
    assert [
        (record["array"], record.get("forwarded"))
        for record in prepared["private_arrays"]
    ] == [
        ("line", True),
        ("wide", True),
    ]
    assert [record["loops"] for record in prepared["strips"]] == [1, 1]
