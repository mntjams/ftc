"""Join OpenMP strips that visit one colour of a red-black sweep."""

import re
import subprocess
from textwrap import dedent

import pytest

from compiler.resident.cache_forms import join_strips
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_execution_plans,
    run_before_and_after,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_cache_forms import serialize

ROUTINES = ("m::sweep",)
SWEEP = (RESIDENT / "cache_forms/sweep.f90").read_text()
WITH_TWO = SWEEP.replace(
    "integer :: n", "integer, parameter :: two = 2\n  integer :: n"
)
DRIVER = RESIDENT / "cache_forms/check_sweep.f90"
START = "bi+mod(bi+j+k-1,2)"
VALUE = "2d0 * u(i,j,k)"
NEIGHBOURS = "u(i+1,j,k)+u(i-1,j,k)+u(i,j+1,k)+u(i,j-1,k)+u(i,j,k+1)+u(i,j,k-1)"
IN_PLACE = NEIGHBOURS.replace("u(", "x(")


@pytest.mark.parametrize("value", [VALUE, NEIGHBOURS, IN_PLACE])
@pytest.mark.parametrize("combined", [True, False])
def test_prepare_one_entry_for_each_sweep(tmp_path, value, combined):
    source = SWEEP.replace(VALUE, value)
    if not combined:
        source = source.replace(
            "parallel do private(i,j,k,p)",
            "parallel private(i,j,k,p)\n  !$omp do",
        ).replace("end parallel do", "end do\n  !$omp end parallel")

    text, records = join_strips(serialize(source), ROUTINES)
    assert records == [
        {"routine": "m::sweep", "line": 9 if combined else 10, "loops": 3}
    ]
    assert "do k = 1, n  !$fort private(i, j, k, p) collapse(3)" in text
    assert "do j = 1, n" in text
    assert "do i = 1+mod(1+j+k-1,2), n, 2" in text

    project, texts = prepare_sources(tmp_path, {"m.f90": source}, ROUTINES)
    (plan,) = read_execution_plans(project)
    host = texts["m.f90"].split("call resident_require(fort_device_run(")[0]
    assert "if (tn >= 1) then" in host
    assert not re.findall(r"do (\w+) =", host)
    assert "fastest-first [i,j,k]" in plan
    assert "sequential loops: 0" in plan


@pytest.mark.parametrize("step", ["1+1", "two"])
def test_join_equivalent_integer_expressions(step):
    source = WITH_TWO.replace(START, "mod((k+j)+bi-1,two) + bi").replace(
        "n), 2", f"n), {step}"
    )
    text, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1
    assert "do i = 1+mod((k+j)+1-1,two), n, 2" in text


@pytest.mark.parametrize("width", ["3", "two"])
def test_constant_width_needs_no_guard(width):
    source = (
        WITH_TWO.replace("bi = 1", "bi = 2")
        .replace("n, tn\n", f"n, {width}\n")
        .replace("+tn-", f"+{width}-")
    )
    text, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1
    assert "do i = 2+mod(2+j+k-1,2), n, 2" in text
    assert ">= 1" not in text


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("n), 2", "n), 3"),
        ("n), 2", "n), n"),
        ("-1,2)", "-1,3)"),
        ("-1,2)", "-1,n)"),
        ("-1,2)", "-1,n-n+2)"),
        (START, "bi"),
        (START, "bi+1+mod(bi+j+k-1,2)"),
        (START, "mod(bi+j+k-1,2)"),
        (START, "bi+mod(j+k,2)"),
        ("integer :: n", "integer, external :: mod\n  integer :: n"),
        ("integer :: n", "integer :: mod(100,2)\n  integer :: n"),
        ("integer :: n", "integer :: min(100,100)\n  integer :: n"),
        ("j+k-1", "bj+j"),
        ("j+k-1", "n"),
        ("j+k-1", "k-j"),
        ("j+k-1", "j+k-4"),
        ("j+k-1", "j+k+f()-f()"),
        ("!$omp parallel do private(i,j,k,p) collapse(3)", ""),
        ("collapse(3)", "collapse(2)"),
        ("bi+tn-1", "bi+tn"),
        ("= p\n", "= p+bi\n"),
    ],
)
def test_keep_unproven_strips(old, new):
    assert old in SWEEP
    source = serialize(SWEEP.replace(old, new))
    assert join_strips(source, ROUTINES) == (source, [])


def test_keep_colour_that_reads_assigned_scalar():
    source = (
        SWEEP.replace("bi, bj, bk", "bi, bj, bk, c")
        .replace("j+k-1", "j+k+c")
        .replace("p = 2d0", "c = i\n                p = 2d0")
    )
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


@pytest.mark.parametrize("colour", ["j+k-3", "j+k-1", "j+k"])
def test_each_point_visited_once_or_skipped(tmp_path, colour):
    source = SWEEP.replace("j+k-1", colour).replace(VALUE, "x(i,j,k)+1")
    text, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1
    tiled, joined = run_before_and_after(tmp_path, source, DRIVER, text)
    assert tiled == joined
    assert set(joined) == {"-1", "0"}


def test_negative_remainder_visits_point_twice(tmp_path):
    source = (
        SWEEP.replace("j+k-1", "k-j")
        .replace(VALUE, "x(i,j,k)+1")
        .replace("t(i,j,k) <= 0", ".true.")
    )
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])
    # At (j,k) = (6,1) the second strip starts at 4 + mod(-1,2) = 3.
    main = RESIDENT / "cache_forms/count_visits.f90"
    single_strip = source.replace("n, tn\n", "n, n\n").replace("+tn-", "+n-")
    assert run_before_and_after(tmp_path, source, main, single_strip) == [
        ["2"],
        ["1"],
    ]


@pytest.mark.cuda
@pytest.mark.parametrize("value", [VALUE, NEIGHBOURS, IN_PLACE])
@pytest.mark.parametrize("colour", [0, 1])
def test_gpu_updates_only_unmasked_points_of_one_colour(
    tmp_path, resident_builder, value, colour
):
    source = SWEEP.replace(VALUE, value).replace("j+k-1", f"j+k-{colour}")
    sizes = (5, 6)
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": source},
        {
            f"size{n}": DRIVER.read_text()
            .replace("check_sweep", f"check_sweep{n}")
            .replace("n = 6", f"n = {n}")
            for n in sizes
        },
        ROUTINES,
    )
    for n in sizes:
        output = check_queue_modes(binaries, f"size{n}", tmp_path, launches=4)
        values = list(map(int, output.split()))
        assert len(values) == 4 * n**3
        for index, result in enumerate(values):
            i, j, k = (index // stride % n + 1 for stride in (1, n, n * n))
            assert (result == -1) == (i == 2 or (i + j + k) % 2 != colour)


def test_named_constants_bound_dividend_at_zero():
    source = SWEEP.replace(
        "integer :: n",
        "integer, parameter :: one = 1, three = 3\n  integer :: n",
    )
    source = source.replace("= 1, n, tn", "= one, n, tn").replace(
        "j+k-1", "j+k-three"
    )
    text, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1
    assert "do i = 1+mod(1+j+k-three,2), n, 2" in text


@pytest.mark.parametrize("arguments", ["a=bi+j+k-1,p=2", "p=2,a=bi+j+k-1"])
def test_match_mod_arguments_by_keyword(arguments):
    source = SWEEP.replace("bi+j+k-1,2", arguments)
    _, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            SWEEP.replace("bi+j+k-1,2", "bi+j+k+2147483647_8,2_8"),
            id="wide-literal",
        ),
        pytest.param(
            SWEEP.replace("bi+j+k-1,2", "bi+(2147483647-10*j),2")
            .replace("bj = 1, n", "bj = 1, 6")
            .replace("bj+tn-1,n", "bj+tn-1,6"),
            id="grouped-sum",
        ),
        pytest.param(
            SWEEP.replace("i, j, k, bi", "i, bi")
            .replace("integer :: t(", "integer(8) :: j, k\n  integer :: t(")
            .replace("-1,2)", "-1,2_8)"),
            id="wide-points",
        ),
        pytest.param(
            SWEEP.replace("k, bi, bj", "k, bj")
            .replace("integer :: t(", "integer(8) :: bi\n  integer :: t(")
            .replace("-1,2)", "-1,2_8)")
            .replace("bi = 1, n", "bi = 1, int(n,8)")
            .replace("bi+tn-1,n", "bi+tn-1,int(n,8)"),
            id="wide-strip",
        ),
    ],
)
def test_preserve_arithmetic_in_mod(tmp_path, source):
    text, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1
    outputs = [
        run_fortran_program(
            tmp_path / name, [program], ["-std=f2018"], main=DRIVER
        )
        for name, program in (("tiled", source), ("joined", text))
    ]
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize(
    ("declarations", "two"),
    [
        ("integer :: two\n  parameter(two = 2)", "two"),
        ("integer(4), parameter :: two = 2", "two"),
        ("integer :: unused", "1_4+1_4"),
    ],
)
def test_step_and_divisor_share_constant_rules(declarations, two):
    source = SWEEP.replace("integer :: n", f"{declarations}\n  integer :: n")
    source = source.replace("-1,2)", f"-1,{two})").replace(
        "n), 2", f"n), {two}"
    )
    _, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1


PARITY_BOUNDS = f"{START}, min(bi+tn-1,n), 2"
UNIT_SWEEP = SWEEP.replace(PARITY_BOUNDS, "bi, min(bi+tn-1,n)")


@pytest.mark.parametrize(
    "value",
    [VALUE, NEIGHBOURS, IN_PLACE],
    ids=["double", "neighbours", "in-place"],
)
@pytest.mark.parametrize(
    "source",
    [SWEEP, SWEEP.replace("j+k-1", "j+k"), UNIT_SWEEP],
    ids=["parity-j+k-1", "parity-j+k", "unit"],
)
def test_join_preserves_masked_sweep_across_widths(tmp_path, source, value):
    assert PARITY_BOUNDS in SWEEP
    assert VALUE in source
    source = source.replace(VALUE, value)
    joined, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1
    assert records[0]["loops"] == 3

    try:
        output = run_fortran_program(
            tmp_path / "compare",
            [source, joined.replace("module m", "module m_joined")],
            ["-fcheck=bounds"],
            main=RESIDENT / "cache_forms/compare_sweeps.f90",
        )
    except subprocess.CalledProcessError as error:
        if error.stdout:
            error.add_note(error.stdout.splitlines()[-1])
        error.add_note(error.stderr)
        raise

    # Each size has n + 2 positive widths and three negative widths.
    assert len(output.splitlines()) == 102 + 36


@pytest.fixture(
    name="sweep", params=[SWEEP, UNIT_SWEEP], ids=["parity", "unit"]
)
def select_sweep(request):
    return request.param


def assert_sweep_stays_tiled(tmp_path, source):
    text = serialize(source)
    rewritten, records = join_strips(text, ROUTINES)
    tiled, joined = run_before_and_after(tmp_path, source, DRIVER, rewritten)
    assert joined == tiled
    assert (rewritten, records) == (text, [])


def test_exit_stops_only_current_strip(tmp_path, sweep):
    source = sweep.replace("if (t(", "if (i == 1) exit\n              if (t(")
    assert_sweep_stays_tiled(tmp_path, source)


@pytest.mark.parametrize("jump", ["return", "error stop"])
def test_jump_out_of_all_strips_keeps_them(sweep, jump):
    # Joined loops would come to it after other points.
    source = sweep.replace(
        "if (t(", f"if (i == 1) {jump}\n              if (t("
    )
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


@pytest.mark.parametrize(
    "action",
    [
        "cycle",
        dedent("""\
            do
              exit
            end do"""),
    ],
)
def test_keep_join_when_control_stays_in_current_point(sweep, action):
    source = sweep.replace("if (t(", f"{action}\n              if (t(")
    _, records = join_strips(serialize(source), ROUTINES)
    assert len(records) == 1


@pytest.mark.parametrize(
    ("sweep", "name"),
    [(SWEEP, "mod"), (SWEEP, "min"), (UNIT_SWEEP, "min")],
    ids=["mod", "min-parity", "min-unit"],
)
def test_associated_array_hides_intrinsic_in_strip_bounds(sweep, name):
    source = sweep.replace(
        "  !$omp parallel",
        dedent(f"""\
            integer :: data(100,100)
            data = 0
            associate({name} => data)
            !$omp parallel"""),
    ).replace("end subroutine", "end associate\nend subroutine")
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


@pytest.mark.parametrize("counter", ["i", "j", "bi"])
def test_keep_named_loop_with_its_end_do(sweep, counter):
    source = sweep.replace(f"do {counter} =", f"points: do {counter} =")
    source = replace_closing(source, counter, "end do points")
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


def replace_closing(source, counter, replacement):
    """Select the END DO at the same indentation as the loop header."""
    opening = next(
        line for line in source.splitlines() if f"do {counter} =" in line
    )
    indent = opening[: len(opening) - len(opening.lstrip())]
    return source.replace(f"\n{indent}end do", f"\n{indent}{replacement}", 1)


def test_keep_subscript_order_when_max_is_associated_array(tmp_path, sweep):
    source = (
        sweep.replace(
            "  !$omp parallel",
            dedent("""\
                integer :: data(100,100)
                data = 1
                data(6,1) = 6
                associate(max => data)
                !$omp parallel"""),
        )
        .replace("end subroutine", "end associate\nend subroutine")
        .replace("bi = 1, n, tn", "bi = 1, max(n,1), tn")
        .replace("bi+tn-1,n", "bi+tn-1,max(n,1)")
    )
    assert_sweep_stays_tiled(tmp_path, source)


@pytest.mark.parametrize("call", ["f()", "f(n)"])
def test_keep_function_calls_that_cancel_in_strip_bound(sweep, call):
    source = sweep.replace(
        "integer :: n", "integer, external :: f\n  integer :: n"
    ).replace("bi+tn-1", f"bi+tn-1+{call}-{call}")
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


@pytest.fixture(name="private_index_sweep")
def add_private_index(sweep):
    return sweep.replace("bi, bj, bk", "bi, bj, bk, li").replace(
        "private(i,", "private(li,i,"
    )


def test_keep_function_call_in_unread_assignment(private_index_sweep):
    source = private_index_sweep.replace(
        "integer :: n", "integer, external :: f\n  integer :: n"
    ).replace("if (t(", "li = bi + f()\n              if (t(")
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


@pytest.mark.parametrize("last", ["len('a b c ')", "n+iachar('A')-65"])
def test_keep_spaces_and_case_in_strip_limits(sweep, last):
    source = sweep.replace("bi = 1, n, tn", f"bi = 1, {last}, tn").replace(
        "bi+tn-1,n", f"bi+tn-1,{last}"
    )
    text = serialize(source)
    assert join_strips(text, ROUTINES) == (text, [])


@pytest.mark.cuda
def test_short_and_empty_rows_match_native(tmp_path, resident_builder):
    folder = RESIDENT / "rows"
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (folder / "rows.f90",),
        {"main": folder / "main.f90"},
        ("rows::fill",),
    )
    plans = "".join(read_execution_plans(prepared))
    assert plans.count("fastest-first [i,j]") == 3
    assert "fastest-first [i,j,k]" in plans
    check_queue_modes(binaries, "main", tmp_path, launches=19)
