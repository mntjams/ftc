"""Procedures that a loop nest calls are written in a form the nest can take in, and are inlined into it."""

from pathlib import Path

import pytest

from compiler.resident.helpers import prepare_helpers
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

pytestmark = pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)

# A wall law in the style of an application's: a point loop over a list, and procedures that are not declared
# PURE, leave out optional results, return early and iterate to convergence with a cap.
WALLS = """module walls
implicit none
integer, parameter :: knd = 8
real(knd) :: viscosity = 1e-5_knd
integer :: calls = 0
type point
  integer :: xi
  real(knd) :: distx, disty, distz, ustar
end type
type(point), allocatable :: points(:)
real(knd), allocatable :: visc(:)
contains
subroutine viscs(u)
real(knd), intent(in) :: u(:)
integer :: i, xi
real(knd) :: dist(3), vel(3), wall
do i = 1, size(points)
  xi = points(i)%xi
  dist = [points(i)%distx, points(i)%disty, points(i)%distz]
  vel = [u(xi), 0.5_knd * u(xi), 0._knd]
  call flat_visc(wall, points(i)%ustar, dist, vel)
  visc(i) = wall
end do
end subroutine

subroutine flat_visc(wall, ustar, distvect, uvect)
real(knd), intent(out) :: wall
real(knd), intent(inout) :: ustar
real(knd), intent(in) :: distvect(3), uvect(3)
real(knd) :: vel, dist
if (viscosity <= 0) then
  ustar = 0
  wall = 0
  return
end if
call flat_stress(ustar, distvect, uvect, vel, dist)
if (vel > 0) then
  wall = ustar**2 * dist / vel
else
  wall = viscosity
end if
end subroutine

subroutine flat_stress(ustar, distvect, uvect, tan_vel, distance, tan_vect)
real(knd), intent(inout) :: ustar
real(knd), intent(in) :: distvect(3), uvect(3)
real(knd), optional, intent(out) :: tan_vel, distance, tan_vect(3)
real(knd) :: vel, dist
dist = norm2(distvect)
vel = norm2(uvect)
if (vel /= 0) call flat_ustar(ustar, vel, dist)
if (present(tan_vel)) tan_vel = vel
if (present(distance)) distance = dist
if (present(tan_vect)) tan_vect = uvect
end subroutine

subroutine flat_ustar(ustar, vel, dist)
real(knd), intent(inout) :: ustar
real(knd), intent(in) :: vel, dist
real(knd) :: previous
integer :: i
i = 0
do
  i = i + 1
  previous = ustar
  ustar = vel / (log(dist * previous / viscosity) / 0.4_knd + 5.5_knd)
  if (abs(ustar - previous) / abs(ustar) < 1e-4_knd) exit
  if (i >= 50) then
    ustar = 0
    exit
  end if
end do
end subroutine

subroutine counted(wall)
real(knd), intent(out) :: wall
calls = calls + 1
wall = 0
end subroutine
end module
"""


def test_the_procedures_a_nest_calls_are_written_so_that_they_can_be_inlined():
    text, records = prepare_helpers(WALLS, ["walls::viscs"])
    # The call that leaves out tan_vect calls a version without it, in which present() was decided.
    assert {
        "caller": "walls::flat_visc",
        "callee": "walls::flat_stress",
        "absent": ["tan_vect"],
        "version": "flat_stress_fort_1",
    }.items() <= next(item for item in records if "version" in item).items()
    version = text[text.index("subroutine flat_stress_fort_1(") :]
    version = version[: version.index("end subroutine")]
    assert "tan_vect" not in version.split("\n", 1)[1]
    assert "present" not in version.lower()
    assert "tan_vel = vel" in version
    assert "distance = dist" in version
    assert "call flat_stress_fort_1(ustar, distvect, uvect, vel, dist)" in text
    # The early RETURN ends a branch; what followed it is the ELSE.
    visc = text[
        text.index("subroutine flat_visc(") : text.index(
            "end subroutine", text.index("subroutine flat_visc(")
        )
    ]
    assert "return" not in visc.lower()
    assert (
        visc.index("wall = 0")
        < visc.index("else")
        < visc.index("call flat_stress_fort_1(")
    )
    # The iteration to convergence counts to its cap; each EXIT clears the flag that guards what follows.
    ustar = text[text.index("subroutine flat_ustar(") :]
    assert "do fort_trip_1 = 2, 50" in ustar
    assert "exit" not in ustar.lower().split("end subroutine")[0]
    assert ustar.index("fort_go_1 = .false.") < ustar.index(
        "if (fort_go_1) then", ustar.index("fort_go_1 = .false.")
    )
    assert (
        next(item for item in records if "loop" in item)["procedure"]
        == "walls::flat_ustar"
    )
    # The selected procedure and what it does not reach keep their statements.
    assert (
        text[: text.index("subroutine flat_visc(")]
        == WALLS[: WALLS.index("subroutine flat_visc(")]
    )
    assert text.endswith(WALLS[WALLS.index("subroutine counted(") :])


def test_a_point_loop_that_calls_them_is_an_entry(tmp_path):
    source = tmp_path / "walls.f90"
    source.write_text(WALLS)
    prepared = prepare(
        ResidentProject(
            (source,), (Selection("all", ("walls::viscs",), minimum_nests=1),)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (summary,) = prepared["selections"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert sorted(
        (
            item.get("procedure") or item["caller"],
            next(key for key in ("version", "returns", "loop") if key in item),
        )
        for item in prepared["helpers"]
    ) == [
        ("walls::flat_ustar", "loop"),
        ("walls::flat_visc", "returns"),
        ("walls::flat_visc", "version"),
    ]
    text = Path(prepared["sources"][0]["resident"]).read_text()
    assert text.count("call resident_require(fort_device_run(") == 1


def test_a_procedure_that_changes_a_module_variable_is_not_inlined(tmp_path):
    source = tmp_path / "walls.f90"
    source.write_text(
        WALLS.replace(
            "  call flat_visc(wall, points(i)%ustar, dist, vel)\n",
            "  call flat_visc(wall, points(i)%ustar, dist, vel)\n  call counted(wall)\n",
        )
    )
    prepared = prepare(
        ResidentProject((source,), (Selection("all", ("walls::viscs",)),)),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (rejection,) = prepared["selections"][0]["rejected"]
    assert (
        rejection["reason"]
        == "inline numerical helper changes or keeps more than its own arguments and locals"
    )


# The same wall law with a counted iteration that two EXIT statements leave, in a loop that skips points.
COUNTED = (
    WALLS.replace(
        """integer :: i
i = 0
do
  i = i + 1
  previous = ustar""",
        """integer :: i
! A constant of its own that only Fortran evaluates: the entry is given its value.
real(knd), parameter :: shift = 5 + exp(-0.6931471805599453_knd)
do i = 1, 50
  previous = ustar""",
    )
    .replace("/ 0.4_knd + 5.5_knd)", "/ 0.4_knd + shift)")
    .replace(
        """  if (i >= 50) then
    ustar = 0
    exit
  end if""",
        """  if (ustar < 1e-3_knd) then
    ustar = 1e-3_knd
    exit
  end if""",
    )
    .replace(
        """do i = 1, size(points)
  xi = points(i)%xi""",
        """do i = 1, size(points)
  visc(i) = 0
  if (points(i)%distz > 0.1_knd) cycle
  xi = points(i)%xi""",
    )
)
assert (
    COUNTED.count("exit"),
    COUNTED.count("cycle"),
    COUNTED.count("do i = 1, 50"),
    COUNTED.count("shift"),
) == (
    2,
    1,
    1,
    2,
)

LEFT = """module m
contains
subroutine top(a, act)
real(8), intent(inout) :: a(:)
logical, intent(in) :: act(:)
integer :: i
do i = 1, size(a)
  call newton(a(i))
end do
do i = 2, size(a) - 1
  ! inactive points keep their values
  if (.not. act(i)) cycle
  a(i) = 2 * a(i)
end do
end subroutine
subroutine newton(x)
real(8), intent(inout) :: x
real(8) :: z, z_new
integer :: i
z = x
do i = 1, 100
  z_new = z - (z*z - 2) / (2*z)
  if (z_new < 0) exit
  if (abs(z_new - z) <= 1d-12 * z) then
    z = z_new
    exit
  end if
  z = z_new
end do
x = z
end subroutine
subroutine search(x, found)
real(8), intent(in) :: x(:)
integer, intent(out) :: found
integer :: i
do i = 1, size(x)
  if (x(i) > 0) exit
end do
found = i
end subroutine
end module
"""


def test_a_counted_loop_that_exit_or_cycle_leave_runs_every_iteration_to_its_end():
    text, records = prepare_helpers(LEFT, ["m::top"])
    assert records == [
        {"procedure": "m::newton", "left": 21},
        {"procedure": "m::top", "left": 10},
    ]
    # A CYCLE under a condition is the condition, negated, around what follows; the comment stays.
    skipping = text[text.index("do i = 2") : text.index("end subroutine")]
    assert skipping == (
        "do i = 2, size(a) - 1\n  ! inactive points keep their values\n"
        "  if (.not. (.NOT. act(i))) then\n  a(i) = 2 * a(i)\n  end if\nend do\n"
    )
    # An EXIT clears the flag that guards the body; one that ends a branch also skips what follows the construct.
    newton = text[
        text.index("subroutine newton") : text.index("subroutine search")
    ]
    assert "exit" not in newton
    assert (
        newton.index("fort_go_1 = .true.")
        < newton.index("do i = 1, 100")
        < newton.index("if (fort_go_1) then")
        < newton.index("if (z_new < 0) then")
        < newton.index("  fort_go_1 = .false.\n  else")
        < newton.index("fort_on_1 = .true.")
        < newton.index("fort_on_1 = .false.; fort_go_1 = .false.")
        < newton.index("if (fort_on_1) then")
        < newton.index("z = z_new\n  end if\n  end if\n  end if\nend do")
    )
    assert "  logical :: fort_go_1\n  logical :: fort_on_1\n" in newton
    # A loop whose variable is read after it keeps its EXIT: the rewritten loop would count on.
    searching, records = prepare_helpers(
        LEFT.replace("call newton(a(i))", "call search(a, i)"), ["m::top"]
    )
    assert (
        searching[searching.index("subroutine search") :]
        == LEFT[LEFT.index("subroutine search") :]
    )
    assert [record["procedure"] for record in records] == ["m::top"]


def test_a_point_loop_that_skips_points_and_iterates_a_counted_loop_is_an_entry(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text(COUNTED)
    prepared = prepare(
        ResidentProject(
            (source,), (Selection("all", ("walls::viscs",), minimum_nests=1),)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (summary,) = prepared["selections"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert sorted(
        (
            item.get("procedure") or item["caller"],
            next(key for key in ("version", "returns", "left") if key in item),
        )
        for item in prepared["helpers"]
    ) == [
        ("walls::flat_ustar", "left"),
        ("walls::flat_visc", "returns"),
        ("walls::flat_visc", "version"),
        ("walls::viscs", "left"),
    ]
    # The wall law's own constant is evaluated where the entry is called, by Fortran, and passed by value.
    text = Path(prepared["sources"][0]["resident"]).read_text()
    assert (
        "real(5 + EXP(- 0.6931471805599453_8), 8)"
        in text[text.index("fort_device_run(") :]
    )


# The same wall law over points that keep a mean velocity: a vector field that a called procedure relaxes, and a
# LOGICAL field that says whether it has one yet, which the procedure sets.
VECTORS = (
    WALLS.replace(
        "  real(knd) :: distx, disty, distz, ustar\n",
        "  real(knd) :: distx, disty, distz, ustar\n  real(knd) :: mean(3) = 0\n  logical :: seen = .false.\n",
    )
    .replace(
        "  vel = [u(xi), 0.5_knd * u(xi), 0._knd]\n",
        "  vel = [u(xi), 0.5_knd * u(xi), 0._knd]\n  call relax(points(i)%mean, points(i)%seen, vel)\n"
        "  if (points(i)%seen) vel = points(i)%mean\n  if (vel(1) > 1.45_knd) points(i)%seen = .false.\n",
    )
    .replace("  visc(i) = wall\n", "  visc(i) = wall + points(i)%mean(2)\n")
    .replace(
        "subroutine counted(wall)\n",
        """subroutine relax(mean, seen, vel)
real(knd), intent(inout) :: mean(3)
logical, intent(inout) :: seen
real(knd), intent(in) :: vel(3)
if (seen) then
  mean = mean + 0.25_knd * (vel - mean)
else
  mean = vel
  seen = .true.
end if
end subroutine

subroutine counted(wall)
""",
    )
)
assert (
    VECTORS.count("mean(3)"),
    VECTORS.count("points(i)%mean"),
    VECTORS.count("points(i)%seen"),
) == (2, 3, 3)


def test_a_vector_field_of_the_points_is_an_array_of_two_axes_that_a_called_procedure_may_change(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text(VECTORS)
    prepared = prepare(
        ResidentProject(
            (source,), (Selection("all", ("walls::viscs",), minimum_nests=1),)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (summary,) = prepared["selections"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    text = Path(prepared["sources"][0]["resident"]).read_text()
    # The field is bound with the number of values each point holds, and its own lower bound comes first.
    assert (
        "bind_field(c_loc(points(lbound(points,1))%mean), &\n"
        "          int(storage_size(points)/8,c_size_t),size(points,kind=c_size_t),FORT_SCOPE_REAL64, &\n"
        "          .true.,origin='walls::viscs::points%mean', &\n"
        "          extent=size(points(lbound(points,1))%mean,kind=c_size_t))"
    ) in text
    assert "lbound(points(lbound(points,1))%mean,1)" in text
    entry = Path(prepared["entries"][0]).parent.parent / "all-values"
    region = next(entry.glob("*.f90")).read_text()
    # The entry takes the field as an array of two axes, and the whole vector as a section along the first.
    assert region.count("(:,:)") == 1
    # The LOGICAL field is the words it is stored in: a flag of the entry's own stands for it in the call that
    # may set it, and an assignment stores one or zero.
    compact = region.replace("&", "").replace(" ", "").replace("\n", "")
    assert "logical :: fort_region_flag_0\n" in region
    assert compact.count("ELSEfort_region_field_") == 2
    # The line may be continued anywhere: compare without its layout.
    assert "(3)-fort_region_lb_fort_region_field_" in region.replace(
        "&", ""
    ).replace(" ", "").replace("\n", "")


MATRICES = """module sgs
implicit none
integer, parameter :: knd = 8
contains
subroutine model(a, b)
real(knd), intent(in) :: a(:)
real(knd), intent(out) :: b(:)
real(knd) :: g(2,2), h(2,2)
integer :: i
do i = 1, size(a)
  g = a(i)
  h = 2 * g + 1
  call sigmas(b(i), h)
end do
h = 0
end subroutine
pure subroutine sigmas(s, grads)
real(knd), intent(out) :: s
real(knd), intent(in) :: grads(2,2)
integer, parameter :: wide = 8
real(wide) :: gr(2,2), v(2), scale
scale = 2
gr = real(grads, wide) * scale
v = gr(:,1)
gr = gr * gr(1,1)
gr = matmul(gr, gr)
s = real(gr(1,1) + v(2), knd)
end subroutine
end module
"""


def test_an_assignment_of_a_small_matrix_becomes_the_assignments_of_its_elements(
    tmp_path,
):
    text, records = prepare_helpers(MATRICES, ["sgs::model"])
    assert [
        (record["procedure"], record["elements"]) for record in records
    ] == [
        ("sgs::model", 11),
        ("sgs::model", 15),
        ("sgs::sigmas", 29),
    ]
    model = text[
        text.index("subroutine model") : text.index("pure subroutine sigmas")
    ]
    # In the order of the array's elements; a scalar on the right side is the same for each.
    assert (
        "  g(1, 1) = a(i)\n  g(2, 1) = a(i)\n  g(1, 2) = a(i)\n  g(2, 2) = a(i)\n"
        "  h(1, 1) = 2 * g(1, 1) + 1\n  h(2, 1) = 2 * g(2, 1) + 1\n"
    ) in model
    # Outside loops, an array assignment of a selected procedure becomes a loop nest elsewhere.
    assert "end do\nh = 0\n" in model
    sigmas = text[text.index("pure subroutine sigmas") :]
    assert "gr(2, 2) = REAL(grads(2, 2), wide) * scale\n" in sigmas
    # A vector, an element of the array itself and a function of whole arrays stay as they are.
    assert "v = gr(:,1)\ngr = gr * gr(1,1)\ngr = matmul(gr, gr)\n" in sigmas
    # The nest that calls the procedure is an entry with the matrices as scalars.
    source = tmp_path / "sgs.f90"
    source.write_text(
        MATRICES.replace("gr = gr * gr(1,1)\ngr = matmul(gr, gr)\n", "")
    )
    prepared = prepare(
        ResidentProject(
            (source,), (Selection("all", ("sgs::model",), minimum_nests=1),)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (summary,) = prepared["selections"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )


def test_what_follows_an_early_return_keeps_the_directive_that_closes_it():
    text = """module m
contains
subroutine top(a)
real(8), intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
call inner(a(i))
end do
end subroutine
subroutine inner(x)
real(8), intent(inout) :: x
if (x > 1) then
x = 0
return
end if
!$omp parallel
x = 2 * x
!$omp end parallel
! Done.
end subroutine
end module
"""
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert records == [{"procedure": "m::inner", "returns": 1}]
    inner = rewritten[rewritten.index("subroutine inner(") :]
    assert "return" not in inner
    # The region that opens in the ELSE closes in it: the END IF comes after the directive, ahead of the comment.
    assert (
        inner.index("else")
        < inner.index("!$omp parallel")
        < inner.index("!$omp end parallel")
        < inner.index("end if")
        < inner.index("! Done.")
    )


def test_a_return_or_an_exit_that_cannot_be_taken_out_stays():
    text = """module m
contains
subroutine top(a)
real(8), intent(inout) :: a(:)
integer :: i
do i = 1, size(a)
call inner(a(i))
end do
end subroutine
subroutine inner(x)
real(8), intent(inout) :: x
integer :: k
do k = 1, 3
if (x > 1) return
x = 2 * x
end do
do
x = x - 1
if (x < 0) exit
end do
end subroutine
end module
"""
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert rewritten == text
    assert records == [
        {
            "procedure": "m::inner",
            "reason": "a RETURN inside a loop or another construct cannot be taken out",
        }
    ]


ROUGH = """module rough
implicit none
real(8) :: nu = 1d-5
type point
  integer :: xi
  real(8) :: ustar
  logical :: fixed
end type
type(point), allocatable :: points(:)
real(8), allocatable :: visc(:)
contains
subroutine step(u)
real(8), intent(in) :: u(:)
integer :: i, xi
do i = 1, size(points)
  xi = points(i)%xi
  call rough_ustar(points(i)%ustar, u(xi))
  if (u(xi) > 1) then
    continue
  else
    visc(xi) = nu * points(i)%ustar
  end if
end do
end subroutine
subroutine rough_ustar(ustar, vel)
real(8), intent(inout) :: ustar
real(8), intent(in) :: vel
real(8) :: previous, zl
integer :: i
if (nu > 0) then
  ustar = sqrt(nu * vel)
  if (ustar > 1) return
end if
i = 0
zl = 0
do
  i = i + 1
  previous = ustar
  zl = zl + (vel - zl) / 2
  ustar = ustar + (vel * 0.4d0 / log(2 + zl) - ustar) / 2
  if (abs(ustar - previous) < 1d-6) exit
  if (i >= 30 .or. zl > 1d4) exit
end do
if (i >= 30) ustar = 0
end subroutine
end module
"""


def test_a_return_inside_a_branch_sets_a_flag_and_a_cap_may_be_one_side_of_an_or(
    tmp_path,
):
    text, records = prepare_helpers(ROUGH, ["rough::step"])
    assert [
        (item.get("procedure"), "returns" in item, "loop" in item)
        for item in records
    ] == [
        ("rough::rough_ustar", True, False),
        ("rough::rough_ustar", False, True),
    ]
    ustar = text[text.index("subroutine rough_ustar(") :]
    # What follows the RETURN runs where the flag is clear; the loop counts to the cap of its OR.
    assert (
        ustar.index("if (ustar > 1) fort_left_1 = .true.")
        < ustar.index("if (.not. fort_left_1) then")
        < ustar.index("do fort_trip_1 = 2, 30")
    )
    source = tmp_path / "rough.f90"
    source.write_text(ROUGH)
    prepared = prepare(
        ResidentProject(
            (source,), (Selection("all", ("rough::step",), minimum_nests=1),)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (summary,) = prepared["selections"]
    # The visc write goes through xi, which the iteration sets from the list: it is checked like a write
    # through points(i)%xi. The CONTINUE does nothing.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    entry = Path(prepared["sources"][0]["resident"]).read_text()
    assert "fort_seen_1((points(i)%xi))" in entry.replace(" ", "")
