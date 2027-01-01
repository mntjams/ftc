"""OpenMP reductions shared by the loops of one parallel construct."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT


def write_sums(tiled=False, local=False):
    clause = " reduction(+:s)"
    opening = "do i = bi, min(bi+tn-1, n)" if tiled else "do i = 1, n"
    strip = "do bi = 1, n, tn" if tiled else ""
    close = "end do" if tiled else ""
    return dedent(f"""\
        module m
        implicit none
        contains
        subroutine step(a,b,n,tn,s)
        integer, intent(in) :: n,tn
        real(8), intent(in) :: a(n),b(n)
        real(8), intent(inout) :: s
        integer i,bi
        !$omp parallel private(bi,i){"" if local else clause}
        !$omp do{clause if local else ""}
        {strip}
        {opening}
          s = s + a(i)
        end do
        {close}
        !$omp end do
        !$omp do{clause if local else ""}
        {strip}
        {opening}
          s = s + b(i)
        end do
        {close}
        !$omp end do
        !$omp end parallel
        end subroutine
        end module
        """)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("tiled", [False, True])
def test_both_sums_compile(tmp_path, local, tiled):
    report, _ = prepare_sources(
        tmp_path,
        {"m.f90": write_sums(tiled, local)},
        ("m::step",),
        minimum_nests=0,
    )
    assert len(report["strips"]) == (2 if tiled else 0)
    assert [r.get("variables") for r in report["reductions"]] == [["s"], ["s"]]
    assert all(r["compiled"] for r in report["reductions"])


def test_only_covered_loops_can_reorder_real_sums(tmp_path):
    source = (
        write_sums().replace(" private(bi,i)", "").replace("!$omp end do", "")
    )
    source = source.replace(
        "!$omp do",
        """\
!$omp parallel
!$omp do
do i = 1, n
  s = s + a(i)
end do
!$omp end parallel
!$omp do""",
        1,
    )
    source = source.replace(
        "end subroutine",
        """\
!$omp parallel reduction(+:s)
!$omp end parallel
do i = 1, n
  s = s + a(i)
end do
end subroutine""",
    )
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    assert [r.get("variables") for r in report["reductions"]] == [
        None,
        ["s"],
        ["s"],
        None,
    ]
    for record in report["reductions"][::3]:
        assert "depends on the order" in record["reason"]


@pytest.mark.cuda
@pytest.mark.parametrize("tiled", [False, True])
def test_shared_initial_sum_counts_once(tmp_path, resident_builder, tiled):
    main = RESIDENT / "diffusion/sums.f90"
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": write_sums(tiled)},
        {"main": main},
        ("m::step",),
    )
    assert (
        float(check_queue_modes(binaries, "main", tmp_path, launches=2)) == 168
    )


def test_loop_local_sum_does_not_carry_over(tmp_path):
    source = (
        write_sums().replace("n,tn,s)", "n,tn,s,t)").replace(":: s", ":: s,t")
    )
    source = source.replace("!$omp do", "!$omp do reduction(+:t)", 1)
    source = source.replace("s = s + a(i)", "s = s + a(i)\nt = t + b(i)")
    source = source.replace("s = s + b(i)", "t = t + b(i)")
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    first, second = report["reductions"]
    assert first["compiled"]
    assert first["variables"] == ["s", "t"]
    assert "the sum t depends" in second["reason"]


def test_nonreducing_loop_leaves_sum_for_next_loop(tmp_path):
    source = write_sums().replace("intent(in) :: a", "intent(inout) :: a")
    source = source.replace("s = s + a(i)", "a(i) = 2*a(i)")
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    (record,) = report["reductions"]
    assert record["variables"] == ["s"]
    assert record["compiled"]


def test_constant_width_keeps_both_reductions(tmp_path):
    source = (
        write_sums(tiled=True).replace("n, tn", "n, 3").replace("bi+tn", "bi+3")
    )
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    assert len(report["strips"]) == 2
    assert [
        r["variables"] for r in report["reductions"] if r.get("compiled")
    ] == [["s"], ["s"]]
