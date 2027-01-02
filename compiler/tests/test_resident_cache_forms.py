"""
A nest written for a CPU's cache: its scratch array is read as what defines it,
and its strips are joined.
"""

import re
import subprocess
from textwrap import dedent

import pytest

from compiler.resident.cache_forms import forward_scratch_arrays, join_strips
from compiler.resident.configure import serialize_openmp
from compiler.tests.resident_application_support import (
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

STRIPS_SOURCE = RESIDENT / "cache_forms/tiles.f90"
STRIPS = STRIPS_SOURCE.read_text()


def serialize(text):
    lines = text.splitlines(keepends=True)
    serialize_openmp(lines, 0, len(lines))
    return "".join(lines)


@pytest.mark.parametrize(
    "between", ["x = 0", "!$omp simd", "!$ x = 1", "!$acc loop"]
)
def test_loop_directive_stops_at_code_or_another_directive(between):
    source = dedent(f"""\
        !$omp parallel do private(t)
        {between}
        do i = 1, n
        end do
        """)
    assert "!$fort" not in serialize(source)


@pytest.mark.parametrize(
    "opening",
    [
        "outer: do i = 1, n",
        "123 do i = 1, n",
        dedent("""\
            do i = 1, &
              & n"""),
    ],
)
def test_private_names_follow_complete_do_statement(opening):
    source = dedent("""\
        !$omp parallel do private(t)
        OPENING
        end do
        """).replace("OPENING", opening)
    assert opening + "  !$fort private(t)" in serialize(source)


@pytest.mark.parametrize(
    ("directive", "statement"),
    [
        ("parallel do private(t)", "do = 1"),
        ("parallel shared(do) private(t)", "do i = 1, n"),
        ("parallel do reduction(+:s)", "!$omp barrier"),
    ],
)
def test_unassociated_directive_leaves_no_loop_marker(directive, statement):
    source = dedent(f"""\
        !$omp {directive}
        {statement}
        do i = 1, n
        end do
        """)
    assert "!$fort" not in serialize(source)


def test_continued_construct_keeps_inherited_private_names():
    source = STRIPS.replace(
        "!$omp parallel private",
        dedent("""\
            !$omp parallel &
            !$omp& private"""),
    )
    assert (
        serialize(source).count("!$fort private(bi, i, li, line, sq, wide)")
        == 2
    )


@pytest.mark.parametrize(
    "text", ["parallel do private(t", "parallel private(t", "do private(t u)"]
)
def test_malformed_clause_names_its_line(text):
    with pytest.raises(ValueError, match="OpenMP.*line 1"):
        serialize(
            dedent(f"""\
                !$omp {text}
                do i = 1, n
                end do
                """)
        )


def test_unfinished_directive_names_its_line():
    with pytest.raises(ValueError, match="OpenMP continuation at line 1"):
        serialize(
            dedent("""\
            !$omp parallel do &
            do i = 1, n
            end do
            """)
        )


def test_what_parallel_construct_makes_private_reaches_loops_it_stands_in_only():
    text = serialize(STRIPS)

    # The construct's clause speaks for both loops: each name stands in them and
    # nowhere else in the construct.
    assert (
        text.count(
            "do bi = 1, n, strip  !$fort private(bi, i, li, line, sq, wide)\n"
        )
        == 2
    )

    # A name that the construct also uses between its loops keeps its value into
    # them, and a collapse clause says how many loops the directive spoke of.
    text = serialize(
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


def test_scratch_array_is_read_as_what_defines_it_and_strips_are_joined():
    text, records = forward_scratch_arrays(serialize(STRIPS), ["tiles::diff"])
    assert records == [
        {
            "routine": "tiles::diff",
            "array": "line",
            "line": 13,
            "forwarded": True,
        },
        {
            "routine": "tiles::diff",
            "array": "wide",
            "line": 13,
            "forwarded": True,
        },
    ]
    body = text[text.index("integer :: bi") :]

    # The nests that assigned the arrays are gone, and each read is the
    # expression of its element.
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
        {"routine": "tiles::diff", "line": 13, "loops": 1},
        {"routine": "tiles::diff", "line": 23, "loops": 1},
    ]
    body = text[text.index("integer :: bi") :]

    # Nothing names a strip any more: the scalar that did is read by nothing.
    # A step of less than one runs no strip, which is asked once for the two
    # nests that stand next to each other.
    assert "bi" not in body.replace("integer :: bi", "")
    assert "li =" not in body
    assert body.count("if (strip >= 1) then\n") == 1
    assert body.count("end if\n") == 2
    assert body.count("do i = 1, n  !$fort private(i, li, sq)\n") == 2


def write_point_step(source, step):
    """Give each point loop its explicit step."""
    return re.sub(r"(?m)^(  do i = .*)$", rf"\g<1>, {step}", source)


@pytest.mark.parametrize("step", ["1", "1_8", "2 - 1", "width", "width + 0"])
def test_proven_step_of_one_allows_forwarding_and_joining(step):
    source = STRIPS.replace(
        "integer :: strip",
        dedent("""\
            integer, parameter :: two = 2_8
            integer :: strip"""),
    ).replace(
        "integer :: bi",
        dedent("""\
            integer, parameter :: width = two - 1
            integer :: bi"""),
    )
    source = write_point_step(source, step)

    text, arrays = forward_scratch_arrays(serialize(source), ["tiles::diff"])
    assert [item.get("forwarded") for item in arrays] == [True, True]
    text, joins = join_strips(text, ["tiles::diff"])
    assert len(joins) == 2
    assert text.count("do i = 1, n  !$fort private") == 2


@pytest.mark.parametrize("step", ["2", "strip", "n - n + 1", "f() - f() + 1"])
def test_unproven_step_keeps_point_loop(step):
    text, _ = forward_scratch_arrays(serialize(STRIPS), ["tiles::diff"])
    source = write_point_step(text, step)
    assert join_strips(source, ["tiles::diff"]) == (source, [])


def test_user_function_named_kind_cannot_prove_unit_step():
    text, _ = forward_scratch_arrays(serialize(STRIPS), ["tiles::diff"])
    prefix = dedent("""\
        module kinds
        contains
          integer function kind(x)
            integer :: x
            kind = 5
          end function
        end module
        module tiles
        use kinds""")
    source = write_point_step(
        text.replace("module tiles", prefix), "kind(1) - 3"
    )
    assert join_strips(source, ["tiles::diff"]) == (source, [])


def test_joined_bound_keeps_quotient_it_multiplies():
    # In Fortran 2*n/2 is (2*n)/2: the joined loop must say 2*(n/2), as the
    # strips did.
    source = STRIPS.replace(
        dedent("""\
            !$omp do
            do bi = 1, n, strip
              do i = bi - 2, min(bi + strip, n) + 1
            """),
        dedent("""\
            !$omp do
            do bi = 1, 2*(n/2), strip
              do i = bi - 2, min(bi + strip, 2*(n/2)) + 1
            """),
    )
    source = source.replace(
        """\
  do i = bi, min(bi + strip - 1, n)
    li = i - bi + 1
    v(i) = v(i) * wide""",
        """\
  do i = bi, min(bi + strip - 1, 2*(n/2))
    li = i - bi + 1
    v(i) = v(i) * wide""",
    )
    assert source.count("2*(n/2)") == 3
    text, _records = forward_scratch_arrays(serialize(source), ["tiles::diff"])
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
                """\
    line(li) = sq + 1
    line(li) = 2 * line(li)
""",
            ),
            "line is assigned twice",
        ),
        (
            ("line(li) = sq + 1", "line(2 * li) = sq + 1"),
            "a subscript of line is not one variable of the loops and what is added to it",
        ),
        (
            (
                dedent("""\
                    end do
                    !$omp end do
                    !$omp do
                    """),
                dedent("""\
                    print *, line(1)
                    end do
                    !$omp end do
                    !$omp do
                    """),
            ),
            "a Print_Stmt follows the nest that assigns it",
        ),
    ],
)
def test_scratch_array_stays_where_read_is_not_shown_to_be_what_nest_assigned(
    change, reason
):
    source = serialize(STRIPS.replace(*change))
    assert source != serialize(STRIPS)
    text, records = forward_scratch_arrays(source, ["tiles::diff"])
    assert {
        "routine": "tiles::diff",
        "array": "line",
        "reason": reason,
    } in records
    assert "line(li) =" in text or "line(2 * li) =" in text


def test_strips_stay_where_something_but_bounds_names_them_or_their_order_was_not_free():
    source, _records = forward_scratch_arrays(
        serialize(STRIPS), ["tiles::diff"]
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
    assert join_strips(serialize(plain), ["tiles::diff"])[1] == []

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


@pytest.mark.parametrize(("prefix", "joined"), [("pure", 1), ("", 0)])
def test_strips_are_joined_only_where_no_call_may_change_their_bounds(
    prefix, joined
):
    source = dedent(f"""\
        module tiles
          implicit none
          integer :: m = 100
        contains
          subroutine scale(v, strip)
            real(8), intent(inout) :: v(:)
            integer, intent(in) :: strip
            integer :: bi, i
            !$omp parallel do private(i)
            do bi = 1, m, strip
              do i = bi, min(bi + strip - 1, m)
                call double(v(i))
              end do
            end do
          end subroutine
          {prefix} subroutine double(x)
            real(8), intent(inout) :: x
            x = 2 * x
          end subroutine
        end module
        """)
    _, records = join_strips(serialize(source), ["tiles::scale"])
    assert len(records) == joined


DRIVER = RESIDENT / "cache_forms/check.f90"


def test_rewritten_nest_computes_what_original_did(tmp_path):
    fortran = require_fortran()
    text, _records = forward_scratch_arrays(serialize(STRIPS), ["tiles::diff"])
    text, _records = join_strips(text, ["tiles::diff"])
    (tmp_path / "joined.f90").write_text(
        text.replace("module tiles", "module joined")
    )
    subprocess.run(
        [
            fortran,
            "-O0",
            "-fcheck=all",
            str(STRIPS_SOURCE),
            "joined.f90",
            str(DRIVER),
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


def test_preparation_compiles_nests_and_records_what_it_took_back(
    tmp_path,
):
    prepared, _ = prepare_sources(tmp_path, (STRIPS_SOURCE,), ("tiles::diff",))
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


def test_nested_construct_keeps_private_and_reduction_clauses_separate():
    source = dedent("""\
        !$omp parallel private(i) reduction(max:su,sv,sw)
        !$omp parallel private(j) reduction(+:t)
        !$omp do
        do j = 1, n
          t = t + x(j)
        end do
        !$omp end do
        !$omp end parallel
        !$omp do private(p) collapse(2)
        do i = 1, n
          do k = 1, n
            su = max(su, x(i))
          end do
        end do
        !$omp end do
        !$omp end parallel
        """)
    text = serialize(source)
    assert "!$fort reduction(+: t) private(j)" in text
    assert "!$fort reduction(max: su, sv, sw) private(i, p)" in text
    assert "do i = 1, n  !$fort private(i, p) collapse(2)" in text
