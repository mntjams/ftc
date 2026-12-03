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


def test_a_call_that_an_if_statement_guards_keeps_its_optional_arguments_absent():
    guarded = WALLS.replace(
        "call flat_stress(ustar, distvect, uvect, vel, dist)",
        "if (dist > 0) call flat_stress(ustar, distvect, uvect, vel, dist)",
    )
    assert guarded != WALLS
    text, records = prepare_helpers(guarded, ["walls::viscs"])
    record = next(
        item for item in records if item.get("callee") == "walls::flat_stress"
    )
    assert record["reason"] == "the call is not a statement of its own"
    assert (
        "if (dist > 0) call flat_stress(ustar, distvect, uvect, vel, dist)"
        in text
    )


def test_a_version_keeps_an_undecided_if_that_shares_a_line_and_says_why_it_cannot_fold_a_decided_one():
    source = """module m
contains
subroutine helper(a, s)
real :: a
real, optional :: s
if (a > 0) then; a = 2
end if
if (present(s)) a = a * s
end subroutine
subroutine caller(a)
real :: a(3)
integer :: i
do i = 1, 3
  call helper(a(i))
end do
end subroutine
end module
"""
    text, records = prepare_helpers(source, ["m::caller"])
    assert (
        next(item for item in records if item.get("callee") == "m::helper")[
            "version"
        ]
        == "helper_fort_1"
    )
    version = text[text.index("subroutine helper_fort_1") :]
    assert "if (a > 0) then; a = 2\n" in version
    # What present(s) decides shares its line: the call keeps its arguments, and the record says why.
    shared = source.replace(
        "if (present(s)) a = a * s\n",
        "if (present(s)) then; a = a * s\nend if\n",
    )
    _text, records = prepare_helpers(shared, ["m::caller"])
    assert next(item for item in records if item.get("callee") == "m::helper")[
        "reason"
    ].startswith("A decided IF shares a line with another statement")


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
            (source,), Selection(("walls::viscs",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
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
        ResidentProject((source,), Selection(("walls::viscs",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    (rejection,) = prepared["selection"]["rejected"]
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
            (source,), Selection(("walls::viscs",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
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
            (source,), Selection(("walls::viscs",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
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
    entry = Path(prepared["entries"][0]).parent.parent / "extracted"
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


def test_a_flag_stands_for_a_logical_field_that_a_call_hands_with_the_dummys_keyword(
    tmp_path,
):
    source = tmp_path / "walls.f90"
    source.write_text(
        VECTORS.replace(
            "call relax(points(i)%mean, points(i)%seen, vel)",
            "call relax(vel=vel, seen=points(i)%seen, mean=points(i)%mean)",
        )
    )
    prepared = prepare(
        ResidentProject(
            (source,), Selection(("walls::viscs",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    entry = Path(prepared["entries"][0]).parent.parent / "extracted"
    region = next(entry.glob("*.f90")).read_text()
    assert "seen=fort_region_flag_0" in region.replace("&", "").replace(
        " ", ""
    ).replace("\n", "")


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
    # The kind a value is converted to is a constant wherever it is declared, such as in the module; a
    # variable from there could be an array.
    outside = MATRICES.replace(
        "integer, parameter :: knd = 8\n",
        "integer, parameter :: knd = 8, wide = 8\nreal(wide) :: scale\n",
    ).replace(
        "integer, parameter :: wide = 8\nreal(wide) :: gr(2,2), v(2), scale\n",
        "real(wide) :: gr(2,2), v(2)\n",
    )
    assert outside.count("wide = 8") == 1
    text, _records = prepare_helpers(
        outside.replace(" * scale", ""), ["sgs::model"]
    )
    assert "gr(2, 2) = REAL(grads(2, 2), wide)\n" in text
    text, _records = prepare_helpers(outside, ["sgs::model"])
    assert "gr = real(grads, wide) * scale\n" in text
    # The nest that calls the procedure is an entry with the matrices as scalars.
    source = tmp_path / "sgs.f90"
    source.write_text(
        MATRICES.replace("gr = gr * gr(1,1)\ngr = matmul(gr, gr)\n", "")
    )
    prepared = prepare(
        ResidentProject((source,), Selection(("sgs::model",), minimum_nests=1)),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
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


def test_the_exit_of_a_loop_inside_a_loop_without_control_leaves_the_inner_loop_only():
    text = """module m
contains
subroutine top(a)
real(8), intent(inout) :: a(:)
integer :: j
do j = 1, size(a)
call capped(a(j))
end do
end subroutine
subroutine capped(x)
real(8), intent(inout) :: x
integer :: i, k
i = 0
do
  i = i + 1
  do k = 1, 4
    if (x > k) exit
    x = x + 1
  end do
  x = x / k
  if (i >= 3) exit
end do
end subroutine
end module
"""
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert records == [{"procedure": "m::capped", "loop": 14}]
    capped = rewritten[rewritten.index("subroutine capped(") :]
    # The inner loop keeps its EXIT in the first iteration and in the counted loop over the others.
    assert capped.count("    if (x > k) exit\n") == 2
    assert "do fort_trip_1 = 2, 3" in capped
    assert capped.count("if (i >= 3) fort_go_1 = .false.") == 2


def test_a_do_while_loop_beside_a_pointer_at_the_elements_of_a_list_is_no_loop_over_them():
    text = """module m
type point
  real(8) :: v
end type
type(point), allocatable, target :: points(:)
contains
subroutine top(n)
integer, intent(in) :: n
integer :: i
type(point), pointer :: p
i = 0
do while (i < n)
  i = i + 1
end do
do i = 1, size(points)
  p => points(i)
  p%v = 2 * p%v
end do
end subroutine
end module
"""
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert records == [{"procedure": "m::top", "pointer": 16}]
    assert "  points(i)%v = 2 * points(i)%v\n" in rewritten
    assert "=>" not in rewritten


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
            (source,), Selection(("rough::step",), minimum_nests=1)
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    summary = prepared["selection"]
    # The visc write goes through xi, which the iteration sets from the list: it is checked like a write
    # through points(i)%xi. The CONTINUE does nothing.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    entry = Path(prepared["sources"][0]["resident"]).read_text()
    assert "fort_seen_1((points(i)%xi))" in entry.replace(" ", "")


FUNCTIONS = """module slopes
implicit none
contains
subroutine limit(s, a)
real(8), intent(out) :: s(:)
real(8), intent(in) :: a(:)
integer :: i
do i = 2, size(a) - 1
s(i) = limited(a(i) - a(i-1), a(i+1) - a(i)) + steep(a(i)) * limited(a(i), a(i+1), 1.5d0)
end do
end subroutine
pure real(8) function limited(sl, sr, delta) result(res)
real(8), intent(in) :: sl, sr
real(8), intent(in), optional :: delta
real(8) :: d
d = 2
if (present(delta)) d = delta
res = min(d * abs(sl), abs(sr))
end function
pure real(8) function steep(x, factor)
real(8), intent(in) :: x
real(8), intent(in), optional :: factor
steep = x
if (present(factor)) steep = factor * x
end function
end module
"""


def test_a_function_that_a_statement_gives_fewer_arguments_gets_a_version_without_them():
    text, records = prepare_helpers(FUNCTIONS, ["slopes::limit"])
    # One statement names limited with and without its optional argument: a name stands for one of the two.
    (kept,) = (record for record in records if "reason" in record)
    assert (kept["callee"], kept["absent"], kept["reason"]) == (
        "slopes::limited",
        ["delta"],
        "one statement leaves out different arguments of it",
    )
    assert (
        "s(i) = limited(a(i) - a(i-1), a(i+1) - a(i)) + steep_fort_1(a(i)) * limited(a(i), a(i+1), 1.5d0)"
        in text
    )
    # The version's result goes by the version's name, and what the absent argument decided is folded away.
    version = text[
        text.index("function steep_fort_1(x)") : text.index(
            "end function", text.index("function steep_fort_1(x)")
        )
    ]
    assert "steep_fort_1 = x" in version
    assert "factor" not in version
    alone, records = prepare_helpers(
        FUNCTIONS.replace(" * limited(a(i), a(i+1), 1.5d0)", ""),
        ["slopes::limit"],
    )
    assert sorted(
        record["version"] for record in records if "version" in record
    ) == ["limited_fort_1", "steep_fort_1"]
    assert (
        "s(i) = limited_fort_1(a(i) - a(i-1), a(i+1) - a(i)) + steep_fort_1(a(i))"
        in alone
    )
    assert "d = delta" not in alone[alone.index("function limited_fort_1") :]


ASSOCIATED = """module sources
implicit none
type volume
integer :: xi, zk
real(8) :: flux
end type
type(volume), allocatable :: volumes(:)
contains
subroutine add(temperature, k)
real(8), dimension(-2:,-2:), intent(inout) :: temperature
integer, intent(inout) :: k
integer :: i
associate (x => temperature, src => volumes)
do i = 1, size(src)
associate (xi => src(i)%xi, zk => src(i)%zk)
x(xi, zk) = x(xi, zk) + src(i) % flux
end associate
end do
end associate
associate (first => temperature(k, 1))
k = k + 1
first = 0
end associate
associate (part => temperature(1:2, 1))
part = 1
end associate
associate (n => k, cell => temperature(k, 2))
n = n + 1
cell = 0
end associate
end subroutine
end module
"""


def test_an_associate_construct_that_only_names_variables_is_written_out():
    text, records = prepare_helpers(ASSOCIATED, ["sources::add"])
    assert sorted(
        key
        for record in records
        for key in record
        if key not in {"procedure", "line"}
    ) == [
        "associate",
        "associate",
    ]
    # The outer construct first, then the inner one, whose selectors it names: the inner names stand for
    # components that are called the same.
    assert (
        "temperature(volumes(i)%xi, volumes(i)%zk) = temperature(volumes(i)%xi, volumes(i)%zk) "
        "+ volumes(i) % flux" in text
    )
    # A statement that changes what a selector reads would move the name, and a section is no variable with
    # the bounds its name has: both constructs stay.
    assert "associate (first => temperature(k, 1))" in text
    assert "associate (part => temperature(1:2, 1))" in text
    # So does one that changes it by another of its names.
    assert "associate (n => k, cell => temperature(k, 2))" in text


def test_an_associate_name_that_a_statement_assigns_is_written_out_and_a_keyword_stays():
    source = """module m
type t
  real :: total
  real :: a(3)
end type
contains
subroutine s(obj, i, out)
type(t) :: obj
integer :: i
real :: out
associate (x => obj%total, y => obj%a(i))
  x = x + y
  out = f(v=x)
end associate
end subroutine
real function f(v)
real :: v
f = v
end function
end module
"""
    text, records = prepare_helpers(source, ["m::s"])
    assert {"procedure": "m::s", "associate": 11} in records
    assert (
        "  obj%total = obj%total + obj%a(i)\n  out = f(v=obj%total)\n" in text
    )


CHANGES_THROUGH_A_CALL = """module tally
real(8) :: total(4)
contains
subroutine add(t, x)
  real(8), intent(inout) :: t
  real(8), intent(in) :: x
  t = t + x
end subroutine
subroutine note(x)
  real(8), intent(in) :: x
  call add(total(1), x)
end subroutine
subroutine own(x, y)
  real(8), intent(in) :: x
  real(8), intent(inout) :: y
  real(8) :: t
  t = 0
  call add(t, x)
  call add(y, t)
end subroutine
subroutine s(a, b, n)
  integer, intent(in) :: n
  real(8), intent(inout) :: a(:), b(:)
  integer :: i
  do i = 1, n
    call note(a(i))
  end do
  do i = 1, n
    call own(a(i), b(i))
  end do
end subroutine
end module
"""


def test_a_helper_that_hands_a_module_variable_to_be_changed_changes_more_than_its_own(
    tmp_path,
):
    from compiler.scopes.resident_entries import export_resident_entries

    # What a call may change of what it is handed, the caller changes: note changes a module variable, which an
    # entry's copy of it could not; own changes only its local and its INOUT dummy.
    source = tmp_path / "tally.f90"
    source.write_text(CHANGES_THROUGH_A_CALL)
    exported = export_resident_entries(
        [source], ["tally::s"], tmp_path / "exported"
    )
    assert [entry["first_line"] for entry in exported["entries"]] == [28]
    (rejected,) = exported["rejected"]
    assert (rejected["first_line"], rejected["reason"]) == (
        25,
        "inline numerical helper changes or keeps more than its own arguments and locals",
    )


DAMPING = """module damping
implicit none
real(8), allocatable :: z(:), factor(:)
contains
elemental real(8) function damped(x)
real(8), intent(in) :: x
damped = 1 - x * x * (3 - 2 * x)
end function
subroutine profile()
integer :: k
real(8) :: zb
do k = 1, size(z)
  zb = z(k) / z(size(z))
  factor(k) = damped(zb)
end do
end subroutine
end module
"""


def test_an_elemental_function_that_a_nest_calls_with_scalars_is_inlined(
    tmp_path,
):
    source = tmp_path / "damping.f90"
    source.write_text(DAMPING)
    result = prepare(
        ResidentProject((source,), Selection(("damping::profile",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    # ELEMENTAL is PURE: the nest takes the function in.
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])
