"""In a nest, an array operation of run-time extent becomes the loops it stands for."""

import os
import subprocess

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.array_statements import (
    _affine,
    _constant_extent,
    _Section,
    lower_section_operations,
)
from compiler.resident.build import build
from compiler.resident.names import Modules, Names
from compiler.resident.procedures import procedures_of
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    fortran_compiler,
    required_fortran,
)

FLOWS = """module flows
implicit none
integer, parameter :: knd = kind(1d0)
real(knd), allocatable :: rhs(:,:,:), dx(:), dy(:), dz(:), u(:,:,:)
integer, allocatable :: kinds(:,:,:)
contains
subroutine rate(a, r, nx, ny, nz)
real(knd), intent(in) :: a(:,:)
real(knd), intent(out) :: r
integer, intent(in) :: nx, ny, nz
real(knd) :: w(3), mean
integer :: j, k, n
r = 0
do k = 1, size(a, 2)
  r = r + sum(a(:,k)) * dz(k)
end do
mean = 0
do k = 1, nz
  mean = mean + sum(rhs(1:nx,1:ny,k) * spread(dx(1:nx),2,ny) * spread(dy(1:ny),1,nx)) * dz(k)
end do
do k = 1, nz
  do j = 1, ny
    if (kinds(nx,j,k) <= 0) u(nx:nx+ny,j,k) = u(nx:nx+ny,j,k) + 1
    n = count(kinds(1:nx,j,k) > 0)
    w(1) = sum(w(1:3))
  end do
end do
r = r + mean + n + sum(a)
end subroutine
end module
"""


def body(text: str) -> str:
    return text[text.index("subroutine rate") : text.index("end subroutine")]


def test_a_reduction_of_run_time_extent_is_a_loop_that_adds_the_elements_in_order():
    text, records = lower_section_operations(FLOWS, ["flows::rate"])
    assert records == [
        {"procedure": "flows::rate", "line": line, "loops": loops}
        for line, loops in (
            (15, ["sum"]),
            (19, ["sum"]),
            (23, ["assignment"]),
            (24, ["count"]),
            (28, ["sum"]),
        )
    ]
    rate = body(text)
    # Each value is a scalar of the type of the elements, and each loop variable an integer.
    assert (
        "  REAL(KIND = knd) :: fort_aop1\n  REAL(KIND = knd) :: fort_aop2\n  integer :: fort_aop4\n"
        in rate
    )
    assert (
        "  integer :: fort_aop1_1, fort_aop2_1, fort_aop2_2, fort_aop3_1, fort_aop4_1, fort_aop5_1, fort_aop5_2\n"
        in rate
    )
    assert (
        "do k = 1, size(a, 2)\n  fort_aop1 = 0\n  do fort_aop1_1 = lbound(a,1), ubound(a,1)\n"
        "    fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))\n  end do\n  r = r + fort_aop1 * dz(k)\nend do\n"
    ) in rate
    # A SPREAD of a section is its element at the position without the dimension it repeats along.
    assert (
        "  do fort_aop2_2 = 1, ny\n    do fort_aop2_1 = 1, nx\n      fort_aop2 = fort_aop2 + "
        "(rhs(fort_aop2_1, fort_aop2_2, k) * dx(fort_aop2_1) * dy(fort_aop2_2))\n"
    ) in rate
    # An assignment becomes the loop it stands for, under its condition.
    assert (
        "    if (kinds(nx, j, k) <= 0) then\n      do fort_aop3_1 = nx, nx + ny\n"
        "        u(fort_aop3_1, j, k) = u(fort_aop3_1, j, k) + 1\n      end do\n    end if\n"
    ) in rate
    assert (
        "    fort_aop4 = 0\n    do fort_aop4_1 = 1, nx\n      if (kinds(fort_aop4_1, j, k) > 0) fort_aop4 = fort_aop4 + 1\n"
        "    end do\n    n = fort_aop4\n"
    ) in rate
    # The front end takes a section of three elements.
    assert "    w(1) = sum(w(1:3))\n" in rate
    # Outside loops the sum is a nest of its own, which accumulates the scalar in the order of the source.
    assert (
        "fort_aop5 = 0\ndo fort_aop5_2 = lbound(a,2), ubound(a,2)\n  do fort_aop5_1 = lbound(a,1), ubound(a,1)\n"
        "    fort_aop5 = fort_aop5 + (a(fort_aop5_1, fort_aop5_2))\n  end do\nend do\n"
        "r = r + mean + n + fort_aop5\n"
    ) in rate


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "sum(a(:,k))",
            "sum(a(:,k), mask=a(:,k) > 0)",
            "    if (a(fort_aop1_1, k) > 0) fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))\n",
        ),
        (
            "sum(a(:,k))",
            "dot_product(a(:,k), a(:,1))",
            "    fort_aop1 = fort_aop1 + (a(fort_aop1_1, k)) * (a(fort_aop1_1, 1))\n",
        ),
        (
            "sum(a(:,k))",
            "merge(1, 0, any(a(:,k) > 0))",
            "    if (a(fort_aop1_1, k) > 0) fort_aop1 = .true.\n",
        ),
        (
            "sum(a(:,k))",
            "merge(1, 0, all(a(:,k) > 0))",
            "    if (.not. (a(fort_aop1_1, k) > 0)) fort_aop1 = .false.\n",
        ),
    ],
)
def test_masked_sums_products_and_logical_reductions_are_loops_too(
    old, new, expected
):
    text, records = lower_section_operations(
        FLOWS.replace(old, new), ["flows::rate"]
    )
    assert records[0]["line"] == 15
    assert expected in body(text)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # A sum along a dimension is not taken, nor a sum of sums.
        (
            "sum(a(:,k))",
            "sum(a(:,k), dim=1)",
            "sum with DIM or KIND gives no scalar of its own type",
        ),
        (
            "sum(a(:,k))",
            "sum(sum(a, dim=1))",
            "the intrinsic sum is not applied element by element",
        ),
        # The elements combine reals of two kinds.
        (
            "sum(a(:,k))",
            "sum(a(:,k) * real(k, 4))",
            "the type of what the intrinsic real gives is not followed",
        ),
        # A function of the elements that is not one element by element.
        (
            "sum(a(:,k))",
            "sum(a(:,k) * norm2(a(:,k)))",
            "the intrinsic norm2 is not applied element by element",
        ),
    ],
)
def test_what_the_loops_could_not_compute_as_the_statement_does_stays_with_its_reason(
    old, new, reason
):
    changed = FLOWS.replace(old, new)
    text, records = lower_section_operations(changed, ["flows::rate"])
    assert records[0] == {
        "procedure": "flows::rate",
        "line": 15,
        "reason": reason,
    }
    assert "  r = r + " + new + " * dz(k)\n" in body(text)


def test_a_loop_that_calls_a_procedure_is_host_code_and_keeps_its_statements():
    called = FLOWS.replace(
        "  r = r + sum(a(:,k)) * dz(k)\n",
        "  r = r + sum(a(:,k)) * dz(k)\n  call note(r)\n",
    )
    text, records = lower_section_operations(called, ["flows::rate"])
    assert [record["line"] for record in records] == [20, 24, 25, 29]
    assert "  r = r + sum(a(:,k)) * dz(k)\n  call note(r)\n" in body(text)


NORMS = """module norms
implicit none
integer, parameter :: knd = kind(1d0)
real(knd), allocatable :: r(:,:,:), weight(:,:,:)
integer, allocatable :: counts(:)
contains
real(knd) function maxabs(a) result(res)
real(knd), intent(in) :: a(:,:,:)
res = maxval(abs(a))
end function
subroutine solve(n, rnorm, low, total)
integer, intent(in) :: n
real(knd), intent(out) :: rnorm, low
integer, intent(out) :: total
integer :: it, i
do it = 1, 10
  do i = 1, n
    r(i,1,1) = 2 * r(i,1,1)
  end do
  rnorm = max(maxval(abs(r(1:n,1:n,1:n))), minval(1 - weight, weight > 0))
  low = sum(r)
  if (rnorm < 1) total = sum(counts)
end do
end subroutine
end module
"""


def test_maxval_and_minval_are_loops_that_start_from_what_no_element_gives():
    text, records = lower_section_operations(NORMS, ["norms::*"])
    assert records == [
        {"procedure": procedure, "line": line, "loops": loops}
        for procedure, line, loops in (
            ("norms::maxabs", 9, ["maxval"]),
            ("norms::solve", 20, ["maxval", "minval"]),
            ("norms::solve", 21, ["sum"]),
            ("norms::solve", 22, ["sum"]),
        )
    ]
    # Outside every nest the loops are a nest of their own; no order of the elements changes their maximum.
    assert "res = maxval(abs(a))" not in text
    assert (
        "fort_aop1 = -huge(fort_aop1)\n!$fort reduction(max: fort_aop1)\ndo fort_aop1_3 = lbound(a,3), ubound(a,3)\n"
    ) in text
    # A NaN element is passed over, as MAXVAL passes it over. Where the loops end on their first value, every
    # element may have been a NaN or minus infinity, and MAXVAL gives a NaN or minus infinity: it is asked.
    assert (
        "      if ((ABS(a(fort_aop1_1, fort_aop1_2, fort_aop1_3))) == (ABS(a(fort_aop1_1, fort_aop1_2, &\n"
        "        fort_aop1_3)))) fort_aop1 = max(fort_aop1, (ABS(a(fort_aop1_1, fort_aop1_2, fort_aop1_3))))\n"
        "    end do\n  end do\nend do\n"
        "if (fort_aop1 == -huge(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))\nres = fort_aop1\n"
    ) in text
    # In a loop around nests, likewise. A LOGICAL second argument is the mask; a section runs over its bounds.
    assert (
        "  fort_aop2 = -huge(fort_aop2)\n  !$fort reduction(max: fort_aop2)\n  do fort_aop2_3 = 1, n\n"
    ) in text
    assert (
        "  fort_aop3 = huge(fort_aop3)\n  !$fort reduction(min: fort_aop3)\n"
        "  do fort_aop3_3 = lbound(weight,3), ubound(weight,3)\n"
    ) in text
    assert (
        "        if ((weight(fort_aop3_1, fort_aop3_2, fort_aop3_3) > 0) .and. (1 - weight(fort_aop3_1, fort_aop3_2, &\n"
        "          fort_aop3_3)) == (1 - weight(fort_aop3_1, fort_aop3_2, fort_aop3_3))) fort_aop3 = min(fort_aop3, &\n"
        "          (1 - weight(fort_aop3_1, fort_aop3_2, fort_aop3_3)))\n"
    ) in text
    assert (
        "  if (fort_aop3 == huge(fort_aop3)) fort_aop3 = MINVAL(1 - weight, weight > 0)\n"
        "  rnorm = MAX(fort_aop2, fort_aop3)\n"
    ) in text
    # A sum of reals adds in the order of the source, which only the source can leave free; one of integers
    # gives the same in any order.
    assert "  fort_aop4 = 0\n  do fort_aop4_3" in text
    assert (
        "    fort_aop5 = 0\n    !$fort reduction(+: fort_aop5)\n    do fort_aop5_1"
        in text
    )
    assert "  if (rnorm < 1) then\n" in text
    # The maximum of no INTEGER element is one less than -huge; integers have no NaN and no infinity.
    integers = NORMS.replace(
        "real(knd), allocatable :: r(:,:,:), weight",
        "integer, allocatable :: r(:,:,:), weight",
    )
    text = lower_section_operations(integers, ["norms::solve"])[0]
    assert (
        "  fort_aop1 = -huge(fort_aop1) - 1\n  !$fort reduction(max: fort_aop1)\n  do fort_aop1_3 = 1, n\n"
        "    do fort_aop1_2 = 1, n\n      do fort_aop1_1 = 1, n\n"
        "        fort_aop1 = max(fort_aop1, (ABS(r(fort_aop1_1, fort_aop1_2, fort_aop1_3))))\n"
        "      end do\n    end do\n  end do\n  fort_aop2 = huge(fort_aop2)\n"
    ) in text
    assert "MAXVAL(" not in text


def test_a_maxval_of_reals_in_a_nest_stays_and_one_of_integers_is_its_loops():
    nested = NORMS.replace(
        "    r(i,1,1) = 2 * r(i,1,1)\n",
        "    r(i,1,1) = maxval(abs(r(1:n,i,1:n)))\n",
    )
    assert nested != NORMS
    # In a nest, the loops could not ask MAXVAL where they end on their first value.
    text, records = lower_section_operations(nested, ["norms::solve"])
    assert records[0] == {
        "procedure": "norms::solve",
        "line": 18,
        "reason": (
            "maxval of reals in a nest: its loops cannot give the NaN or the infinity it gives where it takes no other "
            "element"
        ),
    }
    assert "    r(i,1,1) = maxval(abs(r(1:n,i,1:n)))\n" in text
    integers = nested.replace(
        "real(knd), allocatable :: r(:,:,:), weight",
        "integer, allocatable :: r(:,:,:), weight",
    )
    text, records = lower_section_operations(integers, ["norms::solve"])
    assert records[0] == {
        "procedure": "norms::solve",
        "line": 18,
        "loops": ["maxval"],
    }
    assert (
        "  do i = 1, n\n    fort_aop1 = -huge(fort_aop1) - 1\n    do fort_aop1_2 = 1, n\n"
        "      do fort_aop1_1 = 1, n\n        fort_aop1 = max(fort_aop1, (ABS(r(fort_aop1_1, i, fort_aop1_2))))\n"
        "      end do\n    end do\n    r(i, 1, 1) = fort_aop1\n  end do\n"
    ) in text


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # Along a dimension, the reduction is an array.
        (
            "maxval(abs(a))",
            "maxval(abs(a), dim=1)",
            "maxval with DIM or KIND gives no scalar of its own type",
        ),
        (
            "maxval(abs(a))",
            "maxval(abs(a), 1)",
            "maxval with DIM or KIND gives no scalar of its own type",
        ),
        # A function of the elements that is not one element by element.
        (
            "maxval(abs(a))",
            "maxval(abs(a) * norm2(a))",
            "the intrinsic norm2 is not applied element by element",
        ),
    ],
)
def test_a_maxval_the_loops_could_not_compute_stays_with_its_reason(
    old, new, reason
):
    changed = NORMS.replace(old, new)
    text, records = lower_section_operations(changed, ["norms::maxabs"])
    assert records == [
        {"procedure": "norms::maxabs", "line": 9, "reason": reason}
    ]
    assert "res = " + new + "\n" in text


def test_the_maximum_of_a_dummy_called_with_a_section_is_a_reduction_on_the_device(
    tmp_path,
):
    fortran = fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")
    source = tmp_path / "norms.f90"
    source.write_text(NORMS)
    project = ResidentProject(
        sources=(source,), selection=Selection(("norms::maxabs",))
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    # The nest of the maximum is rewritten as a reduction whose nests compile. Left on the host is the statement
    # that asks MAXVAL where the loops end on their first value: it takes the array only where it runs.
    assert [record["loops"] for record in prepared["section_operations"]] == [
        ["maxval"]
    ]
    assert [
        (record["variables"], record.get("compiled"))
        for record in prepared["reductions"]
    ] == [(["fort_aop1"], True)]
    assert prepared["selection"]["rejected"] == []
    assert [(item["text"], item["arrays"]) for item in prepared["audit"]] == [
        (
            "IF (fort_aop1 == - HUGE(fort_aop1)) fort_aop1 = MAXVAL(ABS(a))",
            ["a"],
        )
    ]


PLANE = """module plane
implicit none
real(8), allocatable :: a(:,:), dz(:)
contains
subroutine flow(rate)
real(8), intent(out) :: rate
integer :: k
rate = 0
do k = 1, size(a, 2)
  rate = rate + sum(a(:,k)) * dz(k)
end do
end subroutine
end module
"""

MAIN = """program main
use plane
implicit none
real(8) :: rate
integer :: i, k
allocate(a(37, 23), dz(23))
do k = 1, 23
  dz(k) = 0.25d0 * mod(k, 5)
  do i = 1, 37
    a(i, k) = 0.5d0 * mod(3 * i + 7 * k, 9)
  end do
end do
!$fort enter
call flow(rate)
!$fort leave
print '(es25.17)', rate
!$fort close
end program
"""


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_flow_rate_through_planes_is_an_entry(tmp_path):
    module = tmp_path / "plane.f90"
    module.write_text(PLANE)
    prepared = prepare(
        ResidentProject(
            (module,), Selection(("plane::flow",), reorder_sums=("*",))
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert prepared["selection"]["rejected"] == []
    # The line is that of the text the preparation had made of the source by then.
    assert prepared["section_operations"] == [
        {
            "procedure": "plane::flow",
            "line": 12,
            "loops": ["sum"],
            "source": str(module),
        }
    ]
    assert [record.get("compiled") for record in prepared["reductions"]] == [
        True
    ]


@pytest.mark.cuda
def test_the_device_gives_the_flow_rate_the_host_gives(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "plane.f90", tmp_path / "main.f90"
    module.write_text(PLANE)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("plane::flow",), reorder_sums=("*",))
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FORT_")
    }
    environment.update(OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE")
    outputs = [
        subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env={**environment, **extra},
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for name, extra in (
            ("main", {"FORT_RUNTIME_TRACE": "1"}),
            ("main-native", {}),
        )
    ]
    # Every term is a multiple of an eighth, so that the order of the sum over the planes does not show.
    assert outputs[0].stdout == outputs[1].stdout
    assert any(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in outputs[0].stderr.splitlines()
    )


def test_a_bound_of_a_kind_and_one_that_names_a_constant_are_read_as_the_front_end_reads_them():
    text = """module m
integer, parameter :: n = 8
contains
subroutine s(k)
integer, intent(in) :: k
end subroutine
end module
"""
    scope = next(procedures_of(parse_fortran(text)))
    names = Names(scope, Modules(text, []))
    # The constant of a kind is its value: 1_8 is one, of kind 8.
    one = _affine("1_8", names)
    assert one is not None
    assert (one.terms, one.constant) == ({}, 1)
    # A named constant is a constant whose value is not known here.
    shifted = _affine("k + 2*n - 1_8", names)
    assert shifted is not None
    assert (shifted.terms, shifted.constant) == ({"k": 1}, -1)
    assert _affine("k / 2", names) is None
    assert _constant_extent(_Section("k", "k + n - 1_8", None), names)
    assert not _constant_extent(_Section("1", "k", None), names)
