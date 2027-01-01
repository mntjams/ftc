"""
Routines that a nest calls are written in a form the nest can take in,
and are inlined into it.
"""

from itertools import product
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.helpers import (
    HelperRecord,
    prepare_helpers,
    prepare_helpers_across,
)
from compiler.resident.project import (
    PreparedProject,
)
from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import (
    find_fortran_compiler,
    prepare_sources,
    read_entry_source,
    read_routine_text,
    run_before_and_after,
    run_fortran_program,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.skipif(
    find_fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)

# A wall law in the style of an application's: a point loop over a list, and
# routines that are not declared PURE, leave out optional results, return
# early and iterate to convergence with a cap.
WALLS_SOURCE = RESIDENT / "helpers/walls.f90"
WALLS = WALLS_SOURCE.read_text()


def test_duplicate_argument_gets_no_pruned_copy():
    source = RESIDENT / "helpers/repeated_calls/optional.f90"
    call = "call scale(a(i), x=b(i))"
    text, records = prepare_helpers(
        source.read_text().replace("call scale(a(i))", call), ["work::run"]
    )

    assert call in text
    assert "call scale_fort_1(b(i))" in text
    assert len(records) == 1


def test_two_calls_leaving_out_same_argument_share_version(tmp_path):
    source = RESIDENT / "helpers/repeated_calls/optional.f90"
    prepared, _ = prepare_sources(tmp_path, (source,), ("work::run",))

    lines = source.read_text().splitlines()
    assert [
        (lines[item["line"] - 1].strip(), item["absent"], item["version"])
        for item in prepared["helpers"]
        if item.get("caller") == "work::run" and item["callee"] == "work::scale"
    ] == [
        ("call scale(a(i))", ["f"], "scale_fort_1"),
        ("call scale(b(i))", ["f"], "scale_fort_1"),
    ]


def test_two_refused_element_calls_keep_one_record_each_as_lines_move():
    directory = RESIDENT / "helpers/repeated_calls"
    work = (directory / "work.f90").read_text()
    other = (directory / "other.f90").read_text()

    # The local pruned copy moves both calls of move once.
    # Adding a USE for the other module's pruned copy moves both again.
    # Each record still names the line of its call in the text as given.
    texts, records = prepare_helpers_across(
        {"work": work, "other": other}, ["work::run"]
    )

    assert "subroutine scale_fort_1(x)" in texts["work"]
    assert "use other, only: add_fort_1" in texts["work"]
    refused = [
        item for _, item in records if item.get("callee") == "work::move"
    ]
    assert [item.get("line") for item in refused] == [21, 26]
    assert all(
        item.get("reason", "").startswith("p of work::move is not only read")
        for item in refused
    )
    assert [
        item.get("line")
        for _, item in records
        if item.get("callee") == "other::add"
    ] == [23, 27]


def test_call_that_if_statement_guards_keeps_its_optional_arguments_absent():
    guarded = WALLS.replace(
        "call flat_stress(ustar, distvect, uvect, vel, dist)",
        "if (dist > 0) call flat_stress(ustar, distvect, uvect, vel, dist)",
    )
    assert guarded != WALLS
    text, records = prepare_helpers(guarded, ["walls::viscs"])
    record = next(
        item for item in records if item.get("callee") == "walls::flat_stress"
    )
    assert "reason" in record
    assert record["reason"] == "the call is not a statement of its own"
    assert (
        "if (dist > 0) call flat_stress(ustar, distvect, uvect, vel, dist)"
        in text
    )


def test_version_keeps_undecided_if_that_shares_line_and_says_why_it_cannot_fold_decided_one():
    source = dedent("""\
        module m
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
        """)
    text, records = prepare_helpers(source, ["m::caller"])
    assert (
        next(item for item in records if item.get("callee") == "m::helper").get(
            "version"
        )
        == "helper_fort_1"
    )
    version = text[text.index("subroutine helper_fort_1") :]
    assert "if (a > 0) then; a = 2\n" in version

    # What present(s) decides shares its line: the call keeps its arguments, and
    # the record says why.
    shared = source.replace(
        "if (present(s)) a = a * s\n",
        dedent("""\
            if (present(s)) then; a = a * s
            end if
            """),
    )
    _text, records = prepare_helpers(shared, ["m::caller"])
    record = next(item for item in records if item.get("callee") == "m::helper")
    assert "reason" in record
    assert record["reason"].startswith(
        "A decided IF shares a line with another statement"
    )


def test_helpers_called_by_nest_allow_inlining():
    text, records = prepare_helpers(WALLS, ["walls::viscs"])

    # The call that leaves out tan_vect calls a version without it, in which
    # present() was decided.
    assert {
        "caller": "walls::flat_visc",
        "callee": "walls::flat_stress",
        "absent": ["tan_vect"],
        "version": "flat_stress_fort_1",
    }.items() <= next(item for item in records if "version" in item).items()
    version = read_routine_text(text, "flat_stress_fort_1")
    assert "tan_vect" not in version.split("\n", 1)[1]
    assert "present" not in version.lower()
    assert "tan_vel = vel" in version
    assert "distance = dist" in version
    assert "call flat_stress_fort_1(ustar, distvect, uvect, vel, dist)" in text

    # The early RETURN ends a branch; what followed it is the ELSE.
    visc = read_routine_text(text, "flat_visc")
    assert "return" not in visc.lower()
    assert (
        visc.index("wall = 0")
        < visc.index("else")
        < visc.index("call flat_stress_fort_1(")
    )

    # The iteration to convergence counts to its cap; each EXIT clears the flag
    # that guards what follows.
    ustar = read_routine_text(text, "flat_ustar")
    assert "do fort_trip_1 = 2, 50" in ustar
    assert "exit" not in ustar.lower()
    assert ustar.index("fort_go_1 = .false.") < ustar.index(
        "if (fort_go_1) then", ustar.index("fort_go_1 = .false.")
    )
    assert (
        next(item for item in records if "loop" in item)["routine"]
        == "walls::flat_ustar"
    )

    # The selected routine and what it does not reach keep their statements.
    assert (
        text[: text.index("subroutine flat_visc(")]
        == WALLS[: WALLS.index("subroutine flat_visc(")]
    )
    assert text.endswith(WALLS[WALLS.index("subroutine counted(") :])


def test_point_loop_that_calls_them_is_entry(tmp_path):
    prepared, prepared_texts = prepare_sources(
        tmp_path, (WALLS_SOURCE,), ("walls::viscs",), minimum_nests=1
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert sorted(
        (
            item.get("routine") or item["caller"],
            next(key for key in ("version", "returns", "loop") if key in item),
        )
        for item in prepared["helpers"]
    ) == [
        ("walls::flat_ustar", "loop"),
        ("walls::flat_visc", "returns"),
        ("walls::flat_visc", "version"),
    ]
    text = prepared_texts["walls.f90"]
    assert text.count("call resident_require(fort_device_run(") == 1


def test_routine_changing_module_variable_is_not_inlined(tmp_path):
    text = WALLS.replace(
        "  call flat_visc(wall, points(i)%ustar, dist, vel)\n",
        """\
  call flat_visc(wall, points(i)%ustar, dist, vel)
  call counted(wall)
""",
    )
    prepared, _ = prepare_sources(
        tmp_path, {"walls.f90": text}, ("walls::viscs",)
    )
    (rejection,) = prepared["selection"]["rejected"]
    assert (
        rejection["reason"]
        == "inline numerical helper changes or keeps more than its own arguments and locals"
    )


# The same wall law with a counted iteration that two EXIT statements leave, in
# a loop that skips points.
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

LEFT = (RESIDENT / "helpers/left.f90").read_text()


def test_counted_loop_that_exit_or_cycle_leave_runs_every_iteration_to_its_end():
    text, records = prepare_helpers(LEFT, ["m::top"])
    assert records == [
        {"routine": "m::newton", "left": 21},
        {"routine": "m::top", "left": 10},
    ]

    # A CYCLE under a condition is the condition, negated, around what follows;
    # the comment stays.
    skipping = text[text.index("do i = 2") : text.index("end subroutine")]
    assert skipping == (
        dedent("""\
            do i = 2, size(a) - 1
              ! inactive points keep their values
              if (.not. (.NOT. act(i))) then
              a(i) = 2 * a(i)
              end if
            end do
            """)
    )

    # An EXIT clears the flag that guards the body; one that ends a branch also
    # skips what follows the construct.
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
        < newton.index(
            dedent("""\
                z = z_new
                  end if
                  end if
                  end if
                end do""")
        )
    )
    assert (
        """\
  logical :: fort_go_1
  logical :: fort_on_1
"""
        in newton
    )

    # A loop whose variable is read after it keeps its EXIT: the rewritten loop
    # would count on.
    searching, records = prepare_helpers(
        LEFT.replace("call newton(a(i))", "call search(a, i)"), ["m::top"]
    )
    assert (
        searching[searching.index("subroutine search") :]
        == LEFT[LEFT.index("subroutine search") :]
    )
    assert [record.get("routine") for record in records] == ["m::top"]


# Lines that hold more than one thing: a comment after a statement, and two
# statements.
SHARED = dedent("""\
    module m
    contains
    subroutine count(a, n, c)
    real(8), intent(inout) :: a(:,:)
    integer, intent(in) :: n
    integer, intent(inout) :: c
    integer :: i, k
    do k = 1, n  ! the planes
      c = c + 1  ! all of them
      c = c + 1; a(1,k) = 0  ! twice
      if (k > 3) cycle  ! the first three only
      do i = 2, n
        a(i,k) = 1  ! set
      end do  ! i
    end do  ! k
    end subroutine
    end module
    """)


def test_line_of_loop_that_cycle_leaves_is_written_once():
    text, records = prepare_helpers(SHARED, ["m::count"])
    assert records == [{"routine": "m::count", "left": 8}]
    assert text[text.index("do k") : text.index("end subroutine")] == (
        dedent("""\
            do k = 1, n  ! the planes
              c = c + 1  ! all of them
              c = c + 1; a(1,k) = 0  ! twice
              if (.not. (k > 3)) then
              do i = 2, n
                a(i,k) = 1  ! set
              end do  ! i
              end if
            end do  ! k
            """)
    )

    # A CYCLE that shares its line with another statement stays, and the loop
    # with it.
    for line in ("c = c + 1; if (k > 3) cycle", "if (k > 3) cycle; c = c + 1"):
        shared = SHARED.replace(
            "if (k > 3) cycle  ! the first three only", line
        )
        assert prepare_helpers(shared, ["m::count"]) == (shared, [])


def test_point_loop_that_skips_points_and_iterates_counted_loop_is_entry(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"walls.f90": COUNTED}, ("walls::viscs",), minimum_nests=1
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert sorted(
        (
            item.get("routine") or item["caller"],
            next(key for key in ("version", "returns", "left") if key in item),
        )
        for item in prepared["helpers"]
    ) == [
        ("walls::flat_ustar", "left"),
        ("walls::flat_visc", "returns"),
        ("walls::flat_visc", "version"),
        ("walls::viscs", "left"),
    ]

    # The wall law's own constant is evaluated where the entry is called, by
    # Fortran, and passed by value.
    text = prepared_texts["walls.f90"]
    assert (
        "real(5 + EXP(- 0.6931471805599453_8), 8)"
        in text[text.index("fort_device_run(") :]
    )


# The same wall law over points that keep a mean velocity: a vector field that a
# called routine relaxes, and a LOGICAL field that says whether it has one
# yet, which the routine sets.
VECTORS = (
    WALLS.replace(
        "  real(knd) :: distx, disty, distz, ustar\n",
        """\
  real(knd) :: distx, disty, distz, ustar
  real(knd) :: mean(3) = 0
  logical :: seen = .false.
""",
    )
    .replace(
        "  vel = [u(xi), 0.5_knd * u(xi), 0._knd]\n",
        """\
  vel = [u(xi), 0.5_knd * u(xi), 0._knd]
  call relax(points(i)%mean, points(i)%seen, vel)
  if (points(i)%seen) vel = points(i)%mean
  if (vel(1) > 1.45_knd) points(i)%seen = .false.
""",
    )
    .replace("  visc(i) = wall\n", "  visc(i) = wall + points(i)%mean(2)\n")
    .replace(
        "subroutine counted(wall)\n",
        dedent("""\
            subroutine relax(mean, seen, vel)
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
            """),
    )
)
assert (
    VECTORS.count("mean(3)"),
    VECTORS.count("points(i)%mean"),
    VECTORS.count("points(i)%seen"),
) == (2, 3, 3)


def test_called_routine_can_change_vector_field_as_two_dimensional_array(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"walls.f90": VECTORS}, ("walls::viscs",), minimum_nests=1
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    text = prepared_texts["walls.f90"]

    # The field is bound with the number of values each point holds, and its own
    # lower bound comes first.
    assert (
        dedent("""\
            bind_field(c_loc(points(lbound(points,1))%mean), &
                      int(storage_size(points)/8,c_size_t),size(points,kind=c_size_t),FORT_SCOPE_REAL64, &
                      .true.,origin='walls::viscs::points%mean', &
                      extent=size(points(lbound(points,1))%mean,kind=c_size_t))""")
        in text
    )
    assert "lbound(points(lbound(points,1))%mean,1)" in text
    entry_source = read_entry_source(prepared["entries"][0])

    # The entry takes the field as an array of two axes, and the whole vector as
    # a section along the first.
    assert entry_source.count("(:,:)") == 1

    # The LOGICAL field is the words it is stored in: a flag of the entry's own
    # stands for it in the call that may set it, and an assignment stores one or
    # zero.
    compact = entry_source.replace("&", "").replace(" ", "").replace("\n", "")
    assert "logical :: fort_region_flag_0\n" in entry_source
    assert compact.count("ELSEfort_region_field_") == 2

    # The line may be continued anywhere: compare without its layout.
    assert "(3)-fort_region_lb_fort_region_field_" in entry_source.replace(
        "&", ""
    ).replace(" ", "").replace("\n", "")


def test_flag_stands_for_logical_field_that_call_hands_with_dummys_keyword(
    tmp_path,
):
    text = VECTORS.replace(
        "call relax(points(i)%mean, points(i)%seen, vel)",
        "call relax(vel=vel, seen=points(i)%seen, mean=points(i)%mean)",
    )
    prepared, _ = prepare_sources(
        tmp_path, {"walls.f90": text}, ("walls::viscs",), minimum_nests=1
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    entry_source = read_entry_source(prepared["entries"][0])
    assert "seen=fort_region_flag_0" in entry_source.replace("&", "").replace(
        " ", ""
    ).replace("\n", "")


MATRICES = dedent("""\
    module sgs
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
    """)


def test_assignment_of_small_matrix_becomes_assignments_of_its_elements(
    tmp_path,
):
    text, records = prepare_helpers(MATRICES, ["sgs::model"])
    assert [
        (record.get("routine"), record.get("elements")) for record in records
    ] == [
        ("sgs::model", 11),
        ("sgs::model", 15),
        ("sgs::sigmas", 29),
    ]
    model = text[
        text.index("subroutine model") : text.index("pure subroutine sigmas")
    ]

    # In the order of the array's elements; a scalar on the right side is the
    # same for each.
    assert (
        """\
  g(1, 1) = a(i)
  g(2, 1) = a(i)
  g(1, 2) = a(i)
  g(2, 2) = a(i)
  h(1, 1) = 2 * g(1, 1) + 1
  h(2, 1) = 2 * g(2, 1) + 1
"""
        in model
    )

    # Outside loops, an array assignment of a selected routine becomes a nest
    # elsewhere.
    assert (
        dedent("""\
            end do
            h = 0
            """)
        in model
    )

    sigmas = text[text.index("pure subroutine sigmas") :]
    assert "gr(2, 2) = REAL(grads(2, 2), wide) * scale\n" in sigmas

    # A vector, an element of the array itself and a function of whole arrays
    # stay as they are.
    assert (
        dedent("""\
            v = gr(:,1)
            gr = gr * gr(1,1)
            gr = matmul(gr, gr)
            """)
        in sigmas
    )

    # The kind a value is converted to is a constant wherever it is declared,
    # such as in the module; a variable from there could be an array.
    outside = MATRICES.replace(
        "integer, parameter :: knd = 8\n",
        dedent("""\
            integer, parameter :: knd = 8, wide = 8
            real(wide) :: scale
            """),
    ).replace(
        dedent("""\
            integer, parameter :: wide = 8
            real(wide) :: gr(2,2), v(2), scale
            """),
        "real(wide) :: gr(2,2), v(2)\n",
    )
    assert outside.count("wide = 8") == 1
    text, _records = prepare_helpers(
        outside.replace(" * scale", ""), ["sgs::model"]
    )
    assert "gr(2, 2) = REAL(grads(2, 2), wide)\n" in text
    text, _records = prepare_helpers(outside, ["sgs::model"])
    assert "gr = real(grads, wide) * scale\n" in text

    # The nest that calls the routine is an entry with the matrices as
    # scalars.
    text = MATRICES.replace(
        dedent("""\
                gr = gr * gr(1,1)
                gr = matmul(gr, gr)
                """),
        "",
    )
    prepared, _ = prepare_sources(
        tmp_path, {"sgs.f90": text}, ("sgs::model",), minimum_nests=1
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )


def test_what_follows_early_return_keeps_directive_that_closes_it():
    text = dedent("""\
        module m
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
        """)
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert records == [{"routine": "m::inner", "returns": 1}]
    inner = rewritten[rewritten.index("subroutine inner(") :]
    assert "return" not in inner

    # The region that opens in the ELSE closes in it: the END IF comes after the
    # directive, ahead of the comment.
    assert (
        inner.index("else")
        < inner.index("!$omp parallel")
        < inner.index("!$omp end parallel")
        < inner.index("end if")
        < inner.index("! Done.")
    )


def test_return_or_exit_that_cannot_be_taken_out_stays():
    text = dedent("""\
        module m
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
        """)
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert rewritten == text
    assert records == [
        {
            "routine": "m::inner",
            "reason": "a RETURN inside a loop or another construct cannot be taken out",
        }
    ]


def test_exit_of_loop_inside_loop_without_control_leaves_inner_loop_only():
    text = dedent("""\
        module m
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
        """)
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert records == [{"routine": "m::capped", "loop": 14}]
    capped = rewritten[rewritten.index("subroutine capped(") :]

    # The inner loop keeps its EXIT in the first iteration and in the counted
    # loop over the others.
    assert capped.count("    if (x > k) exit\n") == 2
    assert "do fort_trip_1 = 2, 3" in capped
    assert capped.count("if (i >= 3) fort_go_1 = .false.") == 2


@pytest.mark.parametrize(
    ("first", "inside", "counted"),
    [
        ("call note(x)", "call note(x)", True),
        # Another part than the addition may change ``i``.
        ("", "if (x > 1) call restart(i)", False),
        ("", "if (x > 1) read (*, *) i", False),
        ("", "x = x + reset(i)", False),
        ("", "if (x > 1) pointed = 0", False),
        # So may a statement between the loop and ``i = 0``.
        ("call restart(i)", "", False),
        ("if (x > 1) read (*, *) i", "", False),
    ],
)
def test_loop_without_control_needs_counter_that_only_addition_changes(
    first, inside, counted
):
    pointed = "pointed" in inside
    text = dedent(f"""\
        module m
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
        {"integer, target :: i" if pointed else "integer :: i"}
        integer, pointer :: pointed
        {"pointed => i" if pointed else ""}
        i = 0
        {first}
        do
          i = i + 1
          {inside}
          if (i >= 3) exit
        end do
        end subroutine
        subroutine note(x)
        real(8), intent(inout) :: x
        x = x + 1
        end subroutine
        subroutine restart(i)
        integer, intent(out) :: i
        i = 0
        end subroutine
        integer function reset(i)
        integer, intent(inout) :: i
        i = 0
        reset = 1
        end function
        end module
        """)
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert ("fort_trip_1" in rewritten) == counted
    assert [record.get("reason") for record in records] == [
        None if counted else _UNCOUNTED
    ]


OUTER_EXITS = RESIDENT / "helpers/outer_exits"


_UNCOUNTED = "a loop without control whose iterations are not counted"


@pytest.mark.parametrize(
    ("caller", "helper", "reason"),
    [
        ("step", "drain", _UNCOUNTED),
        ("step_skipping", "skip", _UNCOUNTED),
        (
            "step_searching",
            "search",
            "an EXIT that is not the last statement of a branch",
        ),
    ],
)
def test_loop_without_control_that_jump_leaves_from_afar_stays(
    caller, helper, reason
):
    text = (OUTER_EXITS / "work.f90").read_text()
    assert prepare_helpers(text, [f"work::{caller}"]) == (
        text,
        [{"routine": f"work::{helper}", "reason": reason}],
    )


def test_do_while_loop_beside_pointer_at_elements_of_list_is_no_loop_over_them():
    text = dedent("""\
        module m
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
          if (p%v < 0) print *, 'p%v &
            &p%v', p%v
        end do
        end subroutine
        end module
        """)
    rewritten, records = prepare_helpers(text, ["m::top"])
    assert records == [{"routine": "m::top", "pointer": 16}]
    assert "  points(i)%v = 2 * points(i)%v\n" in rewritten
    assert "'p%v &\n    &p%v', points(i)%v\n" in rewritten
    assert "=>" not in rewritten


ROUGH_SOURCE = RESIDENT / "helpers/rough.f90"
ROUGH = ROUGH_SOURCE.read_text()


def test_return_inside_branch_sets_flag_and_cap_may_be_one_side_of_or(
    tmp_path,
):
    text, records = prepare_helpers(ROUGH, ["rough::step"])
    assert [
        (item.get("routine"), "returns" in item, "loop" in item)
        for item in records
    ] == [
        ("rough::rough_ustar", True, False),
        ("rough::rough_ustar", False, True),
    ]
    ustar = text[text.index("subroutine rough_ustar(") :]

    # What follows the RETURN runs where the flag is clear; the loop counts to
    # the cap of its OR.
    assert (
        ustar.index("if (ustar > 1) fort_left_1 = .true.")
        < ustar.index("if (.not. fort_left_1) then")
        < ustar.index("do fort_trip_1 = 2, 30")
    )

    prepared, prepared_texts = prepare_sources(
        tmp_path, (ROUGH_SOURCE,), ("rough::step",), minimum_nests=1
    )
    summary = prepared["selection"]

    # The visc write goes through xi, which the iteration sets from the list: it
    # is checked like a write through points(i)%xi.
    # The CONTINUE does nothing.
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    entry = prepared_texts["rough.f90"]
    assert "fort_seen_1(int(points(i)%xi,kind(xi)))" in entry.replace(" ", "")


FUNCTIONS = dedent("""\
    module slopes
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
    """)


def test_two_references_in_one_statement_share_pruned_copy():
    source = FUNCTIONS.replace("steep(a(i))", "steep(a(i)) + steep(a(i+1))")
    text, records = prepare_helpers(source, ["slopes::limit"])
    assert "steep_fort_1(a(i)) + steep_fort_1(a(i+1))" in text
    assert [item.get("version") for item in records if "version" in item] == [
        "steep_fort_1",
        "steep_fort_1",
    ]


@pytest.mark.parametrize("prefix", ["", "steep(a(i)) + "])
def test_continued_function_reference_reports_one_refusal(prefix):
    continued = dedent("""\
        steep &
         &(a(i+1))""")
    source = FUNCTIONS.replace("steep(a(i))", prefix + continued)
    text, records = prepare_helpers(source, ["slopes::limit"])
    calls = [item for item in records if item.get("callee") == "slopes::steep"]
    assert continued in text
    assert len(calls) == (2 if prefix else 1)
    (kept,) = (item for item in calls if "reason" in item)
    assert "continuation" in kept["reason"]
    assert "version" not in kept
    if prefix:
        assert "steep_fort_1(a(i))" in text
        assert calls[0].get("version") == "steep_fort_1"


def test_function_that_statement_gives_fewer_arguments_gets_version_without_them():
    text, records = prepare_helpers(FUNCTIONS, ["slopes::limit"])

    # One statement names limited with and without its optional argument: a name
    # stands for one of the two.
    (kept,) = (record for record in records if "reason" in record)
    assert "absent" in kept
    assert (kept["callee"], kept["absent"], kept["reason"]) == (
        "slopes::limited",
        ["delta"],
        "one statement leaves out different arguments of it",
    )
    assert (
        "s(i) = limited(a(i) - a(i-1), a(i+1) - a(i)) + steep_fort_1(a(i)) * limited(a(i), a(i+1), 1.5d0)"
        in text
    )

    # The version's result goes by the version's name, and what the absent
    # argument decided is folded away.
    version = read_routine_text(text, "steep_fort_1")
    assert "function steep_fort_1(x)" in version.splitlines()[0]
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


ASSOCIATED = (RESIDENT / "helpers/associated.f90").read_text()


def test_associate_construct_that_only_names_variables_is_written_out():
    text, records = prepare_helpers(ASSOCIATED, ["sources::add"])
    assert sorted(
        key
        for record in records
        for key in record
        if key not in {"routine", "line"}
    ) == [
        "associate",
        "associate",
    ]

    # The outer construct first, then the inner one, whose selectors it names:
    # the inner names stand for components that are called the same.
    assert (
        "temperature(volumes(i)%xi, volumes(i)%zk) = temperature(volumes(i)%xi, volumes(i)%zk) "
        "+ volumes(i) % flux" in text
    )

    # A statement that changes what a selector reads would move the name, and a
    # section is no variable with the bounds its name has: both constructs stay.
    assert "associate (first => temperature(k, 1))" in text
    assert "associate (part => temperature(1:2, 1))" in text

    # So does one that changes it by another of its names.
    assert "associate (n => k, cell => temperature(k, 2))" in text


def test_associate_name_that_statement_assigns_is_written_out_and_keyword_stays():
    source = dedent("""\
        module m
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
        """)
    text, records = prepare_helpers(source, ["m::s"])
    assert {"routine": "m::s", "associate": 11} in records
    assert (
        """\
  obj%total = obj%total + obj%a(i)
  out = f(v=obj%total)
"""
        in text
    )


def test_element_of_array_of_another_source_is_written_out():
    tables = dedent("""\
        module tables
        real(8) :: weights(8)
        end module
        """)
    scaled = dedent("""\
        module scaled
        use tables
        contains
        subroutine s(a)
        real(8), intent(inout) :: a(8)
        associate (w => weights(1))
        a(1) = w * a(1)
        end associate
        end subroutine
        end module
        """)
    texts, records = prepare_helpers_across(
        {"tables": tables, "scaled": scaled}, ["scaled::s"]
    )
    assert "a(1) = weights(1) * a(1)\n" in texts["scaled"]
    assert records == [("scaled", {"routine": "scaled::s", "associate": 6})]


def test_helper_that_hands_module_variable_to_be_changed_changes_more_than_its_own(
    tmp_path,
):
    from compiler.scopes.resident_entries import export_resident_entries

    # What a call may change of what it is handed, the caller changes: note
    # changes a module variable, which an entry's copy of it could not; own
    # changes only its local and its INOUT dummy.
    source = RESIDENT / "helpers/tally.f90"
    exported = export_resident_entries(
        [source], ["tally::s"], tmp_path / "exported"
    )
    assert [entry["first_line"] for entry in exported["entries"]] == [28]
    (rejected,) = exported["rejected"]
    assert (rejected["first_line"], rejected["reason"]) == (
        25,
        "inline numerical helper changes or keeps more than its own arguments and locals",
    )


DAMPING = dedent("""\
    module damping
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
    """)


def test_elemental_function_that_nest_calls_with_scalars_is_inlined(
    tmp_path,
):
    result, _ = prepare_sources(
        tmp_path, {"damping.f90": DAMPING}, ("damping::profile",)
    )

    # ELEMENTAL is PURE: the nest takes the function in.
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])


# A function named like the intrinsic SCALE, which takes two arguments where
# this one takes one.
SCALE = dedent("""\
    pure real(8) function scale(x)
    real(8), intent(in) :: x
    scale = 2 * x
    end function
    """)

# A routine that returns early, so that the helpers pass writes it anew and
# parses it without its module, and calls a function in `{reference}`.
TWICE = dedent("""\
    subroutine twice(y)
    real(8), intent(inout) :: y
    if (y < 0) return
    y = {reference}
    end subroutine
    """)


def _write_scaling_module(
    statement: str,
    before: str,
    after: str,
    *,
    specification: str = "implicit none\n",
    arguments: str = "a",
    declarations: str = "",
) -> str:
    """
    Write a module whose routine `step` runs `statement` for each element of
    `a`, with the routines `before` and `after` around `step`.

    `specification` is what the module declares, IMPLICIT NONE by default.
    `arguments` are the dummy arguments of `step`, and `declarations` declares
    those but `a`.
    """
    return f"""module scaling
{specification}contains
{before}subroutine step({arguments})
real(8), intent(inout) :: a(:)
{declarations}integer :: i
do i = 1, size(a)
  {statement}
end do
end subroutine
{after}end module
"""


def _prepare_scaling_module(
    text: str, directory: Path, libraries: tuple[Path, ...] = ()
) -> PreparedProject:
    """
    Prepare the routine `step` of a module as the only selected one, with the
    sources `libraries` before it.
    """
    prepared, _ = prepare_sources(
        directory,
        {**{path.name: path for path in libraries}, "scaling.f90": text},
        ("scaling::step",),
    )
    return prepared


class _Selection(NamedTuple):
    """What a preparation selected."""

    entries: int

    # Why it rejected each nest it rejected.
    reasons: list[str]


def _read_selection(result: PreparedProject) -> _Selection:
    """Read what a preparation selected."""
    selection = result["selection"]
    return _Selection(
        selection["entries"],
        [nest["reason"] for nest in selection["rejected"]],
    )


@pytest.mark.parametrize(
    ("statement", "before", "after"),
    [
        pytest.param("a(i) = scale(a(i))", "", SCALE, id="after"),
        pytest.param("a(i) = scale(a(i))", SCALE, "", id="before"),
        pytest.param(
            "call twice(a(i))",
            "",
            SCALE + TWICE.format(reference="scale(y)"),
            id="through_rewritten_helper",
        ),
    ],
)
def test_function_named_like_intrinsic_taking_other_arguments_is_inlined(
    statement, before, after, tmp_path
):
    text = _write_scaling_module(statement, before, after)
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])

    # The entry has the function's statement.
    assert "= 2 * x" in read_entry_source(result["entries"][0])


# A function named like the intrinsic SCALE that takes its two arguments.
SCALE_TWO = dedent("""\
    pure real(8) function scale(x, n)
    real(8), intent(in) :: x
    integer, intent(in) :: n
    scale = n * x
    end function
    """)


@pytest.mark.parametrize(
    ("statement", "after"),
    [
        pytest.param("a(i) = scale(a(i), 2)", SCALE_TWO, id="direct"),
        pytest.param(
            "call twice(a(i))",
            SCALE_TWO + TWICE.format(reference="scale(y, 2)"),
            id="through_rewritten_helper",
        ),
    ],
)
def test_function_named_like_intrinsic_taking_its_arguments_is_inlined(
    statement, after, tmp_path
):
    text = _write_scaling_module(statement, "", after)
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])

    # The entry has the function's statement.
    assert "= n * x" in read_entry_source(result["entries"][0])


# The function of issue #18's example.
DOUBLED = dedent("""\
    pure real(8) function twice(y)
    real(8), intent(in) :: y
    twice = 2 * y
    end function
    """)


def test_function_referenced_with_keyword_is_inlined(tmp_path):
    text = _write_scaling_module("a(i) = twice(y=a(i))", "", DOUBLED)
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])
    assert "= 2 * y" in read_entry_source(result["entries"][0])


# A function of two arguments, whose order matters.
SUBTRACT = dedent("""\
    pure real(8) function subtract(x, y)
    real(8), intent(in) :: x, y
    subtract = x - y
    end function
    """)


@pytest.mark.parametrize(
    ("statement", "after"),
    [
        pytest.param("a(i) = subtract(y=1d0, x=a(i))", SUBTRACT, id="keywords"),
        pytest.param("a(i) = subtract(a(i), y=1d0)", SUBTRACT, id="mixed"),
        pytest.param("a(i) = subtract(a(i), 1d0)", SUBTRACT, id="real_literal"),
        pytest.param(
            "call twice(a(i))",
            SUBTRACT + TWICE.format(reference="subtract(y=1d0, x=y)"),
            id="through_rewritten_helper",
        ),
    ],
)
def test_function_read_as_structure_constructor_is_inlined(
    statement, after, tmp_path
):
    text = _write_scaling_module(statement, "", after)
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])

    # The entry has the function's statement.
    assert "= x - y" in read_entry_source(result["entries"][0])


def test_keyword_named_like_named_constant_stays_keyword(tmp_path):
    text = _write_scaling_module(
        "a(i) = subtract(a(i), y=y)",
        "",
        SUBTRACT,
        specification="""implicit none
real(8), parameter :: y = 1d0
""",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param("real(8), intent(in) :: y(*)\n", id="assumed_size"),
        pytest.param("real(8), intent(in) :: y(:)\n", id="assumed_shape"),
    ],
)
def test_keyword_named_like_variable_is_no_use_of_it(declaration, tmp_path):
    text = _write_scaling_module(
        "a(i) = subtract(a(i), y=1d0)",
        "",
        SUBTRACT,
        arguments="a, y",
        declarations=declaration,
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])

    # The entry is not handed the array `y`.
    assert "fort_region_lb_y_1" not in read_entry_source(result["entries"][0])


# A function that changes its argument, and `h`, which hands it a module
# variable as `{argument}`.
BUMP = dedent("""\
    real(8) function bump(x)
    real(8), intent(inout) :: x
    x = x + 1
    bump = x
    end function
    real(8) function h(y)
    real(8), intent(in) :: y
    h = y + bump({argument})
    end function
    """)


@pytest.mark.parametrize("argument", ["g", "x=g"])
def test_helper_changing_module_variable_through_function_is_rejected(
    argument, tmp_path
):
    text = _write_scaling_module(
        "a(i) = h(a(i))",
        "",
        BUMP.format(argument=argument),
        specification="""implicit none
real(8) :: g = 0d0
""",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (
        0,
        [
            "inline numerical helper changes or keeps more than its own"
            " arguments and locals"
        ],
    )


# A function that asks the size of its array dummy argument, which `step`
# hands an array of another name.
TOTAL = dedent("""\
    pure real(8) function total(arr, k)
    real(8), intent(in) :: arr(:)
    integer, intent(in) :: k
    total = arr(k) * size(arr)
    end function
    """)


@pytest.mark.parametrize("argument", ["i", "k=i"])
def test_size_of_dummy_handed_other_array_is_rejected(argument, tmp_path):
    text = _write_scaling_module(
        f"a(i) = total(b, {argument}) + arr(i)",
        "",
        TOTAL,
        arguments="a, arr, b",
        declarations="real(8), intent(in) :: arr(:), b(:)\n",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (
        0,
        [
            "inline array inquiry of a helper's dummy needs the array of that name"
        ],
    )


# A function whose array dummy argument starts at zero, which it hands whole to
# another function in `{reference}`.
SHIFTED = dedent("""\
    pure real(8) function first(v, k)
    real(8), intent(in) :: v(:)
    integer, intent(in) :: k
    first = v(k)
    end function
    pure real(8) function shifted(arr, k)
    real(8), intent(in) :: arr(0:)
    integer, intent(in) :: k
    shifted = {reference}
    end function
    """)


@pytest.mark.parametrize(
    "reference", ["first(arr, k + 1)", "first(v=arr, k=k + 1)"]
)
def test_array_starting_at_zero_handed_on_is_inlined(reference, tmp_path):
    text = _write_scaling_module(
        "a(i) = shifted(b, i - 1)",
        "",
        SHIFTED.format(reference=reference),
        arguments="a, b",
        declarations="real(8), intent(in) :: b(:)\n",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])


# A subroutine whose array dummy argument starts at zero, which it hands whole
# to another subroutine in `call {call}`.
SHIFTING = dedent("""\
    pure subroutine take(v, k, r)
    real(8), intent(in) :: v(:)
    integer, intent(in) :: k
    real(8), intent(out) :: r
    r = v(k)
    end subroutine
    pure subroutine shift(arr, k, r)
    real(8), intent(in) :: arr(0:)
    integer, intent(in) :: k
    real(8), intent(out) :: r
    call {call}
    end subroutine
    """)


@pytest.mark.parametrize(
    "call", ["take(arr, k + 1, r)", "take(v=arr, k=k + 1, r=r)"]
)
def test_array_starting_at_zero_handed_on_by_call_is_inlined(call, tmp_path):
    text = _write_scaling_module(
        "call shift(b, i - 1, a(i))",
        "",
        SHIFTING.format(call=call),
        arguments="a, b",
        declarations="real(8), intent(in) :: b(:)\n",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])


def test_function_of_used_module_referenced_with_keywords_is_inlined(
    tmp_path,
):
    library = tmp_path / "library.f90"
    library.write_text(f"""module library
contains
{SUBTRACT}end module
""")
    text = _write_scaling_module(
        "a(i) = subtract(y=1d0, x=a(i))",
        "",
        "",
        specification="""use library
implicit none
""",
    )
    result = _prepare_scaling_module(text, tmp_path, (library,))
    assert _read_selection(result) == (1, [])
    assert "= x - y" in read_entry_source(result["entries"][0])


@pytest.mark.parametrize(
    "reference", ["ieee_is_nan(a(i))", "ieee_is_nan(x=a(i))"]
)
def test_nan_test_of_intrinsic_module_is_comparison(reference, tmp_path):
    text = _write_scaling_module(
        f"if ({reference}) a(i) = 0",
        "",
        "",
        specification="""use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
implicit none
""",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (1, [])
    assert "/=" in read_entry_source(result["entries"][0])


def test_derived_type_constructor_with_keyword_stays_rejected(tmp_path):
    text = _write_scaling_module(
        "p = point(x=a(i))",
        "",
        "",
        specification="""implicit none
type point
  real(8) :: x
end type point
""",
        declarations="type(point) :: p\n",
    )
    result = _prepare_scaling_module(text, tmp_path)
    assert _read_selection(result) == (
        0,
        ["unsupported inline private scalar type: scaling::step::p"],
    )


# A wall law in a module of its own source, and the forces of a list of points
# in another: the forces call the law under another name and without one of its
# optional results, and a function of the law's module.
LAW = (RESIDENT / "helpers/force/law.f90").read_text()
FORCES = (RESIDENT / "helpers/force/forces.f90").read_text()
FORCES_MAIN = (RESIDENT / "helpers/force/main.f90").read_text()


def test_call_into_another_source_is_followed_and_calls_version_without_its_absent_arguments(
    tmp_path,
):
    texts, records = prepare_helpers_across(
        {"law": LAW, "forces": FORCES}, ["forces::force"]
    )

    # The law's routines are rewritten as those of a source's own helpers are,
    # and the version with them.
    assert [
        (source, {key: value for key, value in record.items() if key != "line"})
        for source, record in records
    ] == [
        ("law", {"routine": "law::speed", "left": 42}),
        ("law", {"routine": "law::stress", "left": 13}),
        ("law", {"routine": "law::stress", "returns": True}),
        ("law", {"routine": "law::stress_fort_1", "left": 31}),
        ("law", {"routine": "law::stress_fort_1", "returns": True}),
        (
            "forces",
            {
                "caller": "forces::force",
                "callee": "law::stress",
                "absent": ["distance"],
                "version": "stress_fort_1",
            },
        ),
    ]

    # The module offers the version, and the caller names it in a USE statement
    # of its own.
    assert (
        dedent("""\
            public :: stress, speed
              public :: stress_fort_1
            contains
            """)
        in texts["law"]
    )
    assert "subroutine stress_fort_1(u, s, tangent)\n" in texts["law"]
    assert (
        dedent("""\
            subroutine force(f, u)
              use law, only: stress_fort_1
            """)
        in texts["forces"]
    )
    assert "  call stress_fort_1(u(1:3,m), s, tangent = t)\n" in texts["forces"]

    # Rewriting what is rewritten already changes nothing.
    assert prepare_helpers_across(texts, ["forces::force"])[0] == texts

    # One source alone follows no call out of it.
    assert prepare_helpers(FORCES, ["forces::force"]) == (FORCES, [])

    # A routine that is selected itself keeps its one name for the callers of
    # other sources.
    kept, found = prepare_helpers_across(
        {"law": LAW, "forces": FORCES}, ["forces::force", "law::stress"]
    )
    assert "stress_fort_1" not in kept["law"] + kept["forces"]
    assert [
        record.get("reason") for _source, record in found if "caller" in record
    ] == [
        "the routine is selected, in another source: the edits of a description name it there"
    ]

    printed = [
        run_fortran_program(tmp_path / name, [*sources, FORCES_MAIN])
        for name, sources in (
            ("before", (LAW, FORCES)),
            ("after", (texts["law"], texts["forces"])),
        )
    ]
    assert printed[0] == printed[1]
    assert printed[0].split() == ["13.5000", "5.5000", "17.0000", "318.0000"]


def test_name_that_more_than_one_module_may_bring_and_one_caller_declares_are_not_followed():
    twin = LAW.replace("module law", "module twin")
    forces = FORCES.replace(
        "use law, only: wall_stress => stress, speed", "use law\nuse twin"
    ).replace("wall_stress", "stress")
    texts = {"law": LAW, "twin": twin, "forces": forces}
    assert prepare_helpers_across(texts, ["forces::force"]) == (texts, [])

    # An array of the caller that is called like a function of the module is the
    # array.
    forces = FORCES.replace(
        "real(8) :: s, t(3)", "real(8) :: s, t(3), speed(3)"
    ).replace("speed(u(1:3,m))", "speed(1)")
    _texts, records = prepare_helpers_across(
        {"law": LAW, "forces": forces}, ["forces::force"]
    )
    assert "law::speed" not in {
        record.get("routine") for _source, record in records
    }


# A flat law, and two sources that call it without its optional argument.
# The first has a flat law of its own, which it calls so too.
FLAT = dedent("""\
    module shapes
    implicit none
    contains
    subroutine flat(a, b)
      real(8), intent(inout) :: a(:)
      real(8), intent(in), optional :: b
      integer :: i
      do i = 1, size(a)
        if (present(b)) then
          a(i) = a(i) + b
        else
          a(i) = a(i) + 1
        end if
      end do
    end subroutine
    end module
    """)
OWN_FLAT = dedent("""\
    module user1
    use shapes, only: sflat => flat
    implicit none
    real(8), allocatable :: v(:)
    contains
    subroutine flat(x, y)
      real(8), intent(inout) :: x(:)
      real(8), intent(in), optional :: y
      integer :: i
      do i = 1, size(x)
        if (present(y)) then
          x(i) = x(i) * y
        else
          x(i) = x(i) * 2
        end if
      end do
    end subroutine

    subroutine run1()
      call flat(v)
      call sflat(v)
    end subroutine
    end module
    """)
FLAT_USER = dedent("""\
    module user2
    use shapes, only: flat
    implicit none
    real(8), allocatable :: q(:)
    contains
    subroutine run2()
      call flat(q)
    end subroutine
    end module
    """)
FLAT_MAIN = """\
program main
use user1, only: v, run1
use user2, only: q, run2
implicit none
allocate(v(3), q(3))
v = [1d0, 2d0, 3d0]
q = [10d0, 20d0, 30d0]
call run1()
call run2()
print '(6f8.1)', v, q
end program
"""


def test_version_for_callers_in_other_sources_takes_name_that_no_source_has(
    tmp_path,
):
    texts = {"shapes": FLAT, "user1": OWN_FLAT, "user2": FLAT_USER}
    rewritten, records = prepare_helpers_across(
        texts, ["user1::run1", "user2::run2"]
    )

    # The first source's own version has the first name.
    assert sorted(
        (record["caller"], record["callee"], record.get("version"))
        for _source, record in records
        if "caller" in record
    ) == [
        ("user1::run1", "shapes::flat", "flat_fort_2"),
        ("user1::run1", "user1::flat", "flat_fort_1"),
        ("user2::run2", "shapes::flat", "flat_fort_2"),
    ]

    printed = [
        run_fortran_program(tmp_path / name, [*sources.values(), FLAT_MAIN])
        for name, sources in (("before", texts), ("after", rewritten))
    ]
    assert [item.split() for item in printed] == [
        ["3.0", "5.0", "7.0", "11.0", "21.0", "31.0"]
    ] * 2


# A SELECT CASE on a field of the point that a loop is at.
COMPONENTS = dedent("""\
    module m
    implicit none
    type point
      integer :: component, i
    end type
    type(point), allocatable :: points(:)
    contains
    subroutine add(u, v, w, f)
    real(8), intent(inout) :: u(:), v(:), w(:)
    real(8), intent(in) :: f(:)
    integer :: m
    do m = 1, size(points)
      select case (points(m)%component)
        case (1)
          u(points(m)%i) = u(points(m)%i) + f(m)
        case (2)
          v(points(m)%i) = v(points(m)%i) + f(m)
        case default
          w(points(m)%i) = w(points(m)%i) + f(m)
      end select
    end do
    end subroutine
    integer function first(m)
    integer, intent(in) :: m
    first = m
    end function
    end module
    """)


def test_select_case_on_field_of_element_becomes_if_construct():
    text, records = prepare_helpers(COMPONENTS, ["m::add"])
    assert records == [{"routine": "m::add", "cases": 13}]
    assert (
        text[text.index("do m") : text.index("end subroutine")]
        == """do m = 1, size(points)
  if (points(m) % component == (1)) then
      u(points(m)%i) = u(points(m)%i) + f(m)
  else if (points(m) % component == (2)) then
      v(points(m)%i) = v(points(m)%i) + f(m)
  else
      w(points(m)%i) = w(points(m)%i) + f(m)
  end if
end do
"""
    )

    # An element that a function selects would be asked for once per condition:
    # it stays.
    computed = COMPONENTS.replace(
        "select case (points(m)%component)",
        "select case (points(first(m))%component)",
    )
    assert prepare_helpers(computed, ["m::add"]) == (computed, [])

    # Above an IF, the directive would speak of the loop.
    stated = COMPONENTS.replace("case (1)", "!$fort host\n    case (1)")
    assert prepare_helpers(stated, ["m::add"]) == (stated, [])


def test_point_loop_that_calls_into_another_source_is_entry(tmp_path):
    # The law reads a variable of its module in a branch, which the forces'
    # module does not name: the entry takes it by value all the same, since the
    # variable is there whether the branch runs or not.
    law = (
        LAW.replace(
            "public :: stress, speed\n",
            dedent("""\
                public :: stress, speed, kappa
                real(8) :: kappa = 0.4d0
                """),
        )
        .replace("s = s + 1\n", "if (s > 2) s = s + kappa\n")
        .replace("if (s > 100) return\n", "")
    )
    assert "kappa" in law.split("contains")[0]
    assert "s + kappa" in law
    prepared, _ = prepare_sources(
        tmp_path,
        {"law.f90": law, "forces.f90": FORCES},
        ("forces::force",),
        minimum_nests=1,
    )
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"], summary["rejected"]) == (
        1,
        1,
        [],
    )
    assert [
        (item["caller"], item["callee"], item["version"])
        for item in prepared["helpers"]
        if "version" in item
    ] == [("forces::force", "law::stress", "stress_fort_1")]


def _write_scaled_module(statements: str, routines: str, uses: str = "") -> str:
    """
    Write the module `example`, whose routine `step` opens with the USE
    statements `uses` and runs `statements` for each element of `a`, followed
    by `routines`.
    """
    return dedent("""\
        module example
        implicit none
        contains
        subroutine step(a, n)
        {uses}
          real(8), intent(inout) :: a(:)
          integer, intent(in) :: n
          integer :: i
          do i = 1, n
        {statements}
          end do
        end subroutine
        {routines}
        end module
        """).format(uses=uses, statements=statements, routines=routines)


# The program that sets `a` to three ones, calls `step` and prints `a`.
SCALED_MAIN = dedent("""\
    program main
    use example, only: step
    implicit none
    real(8) :: a(3)
    a = 1
    call step(a, 3)
    print '(3f6.1)', a
    end program
    """)


def _run_with_main(directory: Path, texts: list[str], main: str) -> list[str]:
    """
    Build `texts` with the program `main`, run it, and return the words it
    prints.
    """
    return run_fortran_program(directory, [*texts, main]).split()


# A function that counts its calls in a local that keeps its value.
SAVED_COUNTER = dedent("""\
    real(8) function scaled(x, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: factor
      integer, save :: calls = 0
      calls = calls + 1
      scaled = x * calls
      if (present(factor)) scaled = scaled * factor
    end function
    """)


@pytest.mark.parametrize(
    "kept",
    [
        pytest.param("  integer, save :: calls = 0\n", id="save_attribute"),
        pytest.param("  integer :: calls = 0\n", id="initialized"),
        pytest.param(
            """\
  integer :: calls
  save :: calls
  data calls /0/
""",
            id="save_and_data_statements",
        ),
    ],
)
def test_helper_keeping_values_gets_no_pruned_copy(kept):
    text = _write_scaled_module(
        """\
    a(i) = scaled(a(i))
    a(i) = scaled(a(i), 2.0d0)
""",
        SAVED_COUNTER.replace("  integer, save :: calls = 0\n", kept),
    )
    prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("reason") for record in records] == [
        "example::scaled keeps values between calls"
    ]
    assert prepared == text


# `step` calls `advance` without `src`, and then with it.
# `finish` is an internal routine of `advance`.
ADVANCED = dedent("""\
    module example
    implicit none
    contains
    subroutine step(a, n)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
      call advance(a, n, factor=2.0d0)
      call advance(a, n, 2 * a, 3.0d0)
    end subroutine
    subroutine advance(a, n, src, factor)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
      real(8), intent(in), optional :: src(n), factor
      integer :: i
      logical :: ready
      do i = 1, n
        if (present(src)) a(i) = a(i) + src(i)
      end do
      call finish(4.0d0)
      {last}
    contains
      subroutine finish({dummy})
        real(8), intent(in), optional :: {dummy}
        {declared}
        {statement}
      end subroutine
    end subroutine
    end module
    """)


# PRESENT over four lines, with comments and an empty line.
SPLIT_PRESENT = "present( & ! why\n! only a comment\n\nfactor)"


def _write_advanced(
    statement: str = "",
    *,
    declared: str = "",
    last: str = "",
    dummy: str = "unused",
) -> str:
    """Write the module with `statement` in the internal routine `finish`."""
    return ADVANCED.format(
        statement=statement, declared=declared, last=last, dummy=dummy
    )


def _list_reasons(records: list[HelperRecord]) -> list[str | None]:
    """List why the calls of `advance` get no copy."""
    return [
        record.get("reason")
        for record in records
        if record.get("callee") == "example::advance"
    ]


@pytest.mark.parametrize(
    "declared", ["integer, save :: calls = 0", "integer :: calls = 0"]
)
def test_routine_whose_internal_routine_keeps_values_gets_no_pruned_copy(
    declared,
):
    text = _write_advanced(
        "calls = calls + 1; a(1) = a(1) + calls", declared=declared
    )
    prepared, records = prepare_helpers(text, ["example::step"])
    assert _list_reasons(records) == [
        "example::advance keeps values between calls"
    ]
    assert prepared == text


@pytest.mark.parametrize(
    "changes",
    [
        {"statement": "if (present(factor)) a(1) = a(1) * factor"},
        {"statement": "if (present(a=factor)) a(1) = a(1) * factor"},
        {"statement": "if (.not. present(src)) a(1) = a(1) + 1"},
        # The argument of the internal routine itself.
        {
            "statement": "if (present(factor)) a(1) = a(1) * factor",
            "dummy": "factor",
            "last": "call finish()",
        },
        {"last": "!$ if (present(factor)) a(1) = a(1) * factor"},
        {"last": "if (a(1) < 0) print *, 'present(src)'"},
        # What follows a character constant that goes on over lines.
        {"last": "if (a(1) < 0) print *, 'it''s &\n  &here', present(factor)"},
        {
            "last": "if (len('one &\n! it's\n\n&two') > 3 .and. "
            "present(factor)) a(1) = a(1) * factor"
        },
        # A component of the name.
        {
            "declared": "type :: marks; logical :: present(9); end type\n"
            "type(marks) :: held\ninteger :: factor",
            "statement": "held % present = .true.; factor = 1\n"
            "if (held % present(factor)) a(1) = a(1) + 1",
        },
        {"last": f"if ({SPLIT_PRESENT} .and. n > 0) a(1) = a(1) * factor"},
        # What stands before and after the reference has lines of its own.
        {
            "last": f"if (n > 0 .and. & ! more\n{SPLIT_PRESENT} & ! more\n"
            ") a(1) = a(1) * factor"
        },
        # The reference ends its statement.
        {"last": f"ready = {SPLIT_PRESENT}\nif (ready) a(1) = a(1) * factor"},
        {
            "last": "!$ if (n > 0 .and. &\n"
            f"!$ {SPLIT_PRESENT.replace('factor', '!$ factor')} &\n"
            "!$ ) a(1) = a(1) * factor"
        },
    ],
)
def test_pruned_copy_knows_present_arguments_everywhere(tmp_path, changes):
    text = _write_advanced(**changes)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert "advance_fort_1" in [record.get("version") for record in records]
    before, after = run_before_and_after(
        tmp_path, text, SCALED_MAIN, prepared, ["-fopenmp"]
    )
    assert before == after


@pytest.mark.parametrize(
    ("last", "lost"),
    [
        (
            """\
if (present(src)) then
  999 format (f6.1)
end if
write (*, 999) a(1)""",
            "999",
        ),
        (
            """\
check: if (present(factor)) then
  if (n > 8) exit check
  a(1) = 7
end if check""",
            "check",
        ),
    ],
)
def test_label_in_use_on_folded_branch_prevents_pruned_copy(last, lost):
    text = _write_advanced(last=last)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert _list_reasons(records) == [
        f"a statement names {lost}, which goes with a folded branch"
    ]
    assert prepared == text


@pytest.mark.parametrize(
    "last",
    [
        # The lines that go on begin with no label and no construct name.
        """\
if (present(src)) a(1) = max(a(1), &
  1.0d0, a(2))
a(1) = a(1) + 1""",
        """\
if (present(src)) a( &
  n:n) = 1
a(n) = a(n) + 1""",
        # Nothing names the label.
        "999 if (present(factor)) a(1) = 7",
        """\
check: if (present(factor)) then
  a(1) = 7
end if check""",
    ],
)
def test_pruned_copy_is_made_beside_labels(tmp_path, last):
    text = _write_advanced(last=last)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert _list_reasons(records) == [None]
    before, after = run_before_and_after(tmp_path, text, SCALED_MAIN, prepared)
    assert before == after


def test_pruned_copy_may_begin_with_format(tmp_path):
    text = dedent("""\
        module example
        implicit none
        contains
        subroutine step(a, n)
          integer, intent(in) :: n
          real(8), intent(inout) :: a(n)
          call show(a)
        end subroutine
        subroutine show(a, src)
          real(8), intent(inout) :: a(:)
          real(8), intent(in), optional :: src
          character(9) :: line
          if (present(src)) a(1) = src
          30 format(f9.3)
          write (line, 30) a(1)
          read (line, 30) a(2)
        end subroutine
        end module
        """)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("reason") for record in records] == [None]
    before, after = run_before_and_after(tmp_path, text, SCALED_MAIN, prepared)
    assert before == after


def test_openmp_line_that_names_absent_argument_prevents_pruned_copy():
    text = _write_advanced(last="!$ if (present(src)) a(1) = src(1)")
    prepared, records = prepare_helpers(text, ["example::step"])
    assert _list_reasons(records) == ["the statements name an absent dummy"]
    assert prepared == text


# `run` calls `step` without its optional arguments and with them.
# `step`, or its internal routine `inner`, calls `advance` or `scaled` without
# `src`.
# Some tests let it call `count_up` or `own`, which calls `count_up`.
HANDING = dedent("""\
    module example
    implicit none
    type holder
      real(8), allocatable :: part
      real(8) :: plain = 2
    end type
    type, extends(holder) :: wide
      real(8) :: more = 3
      real(8), allocatable :: rest
    end type
    type loose
      real(8), allocatable :: plain
    end type
    enum, bind(c)
      enumerator :: wall = 2
    end enum
    interface operator(.first.)
      module procedure first
    end interface
    contains
    subroutine run(a)
      real(8), intent(inout) :: a(3)
      call step(a, 3)
      call step(a, 3, 5.0d0, 6.0d0)
    end subroutine
    subroutine step(a, n, w, v)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
      real(8), intent(in), optional :: w
      real(8), intent(in) :: v
      optional :: v
      real(8), allocatable :: unset
      real(8), pointer :: aside
      type(holder) :: held
      real(8) :: local(2)
      integer :: i
      nullify(aside)
      local = 3
      {call}
    contains
      subroutine inner(plain)
        real(8), intent(in) :: plain
        {inner}
      end subroutine
    end subroutine
    function first(from) result(r)
      type(holder), intent(in) :: from
      real(8), pointer :: r
      nullify(r)
      if (from%plain > 9) allocate(r)
    end function
    function aim(i) result(r)
      integer, intent(in) :: i
      real(8), pointer :: r
      nullify(r)
      if (i > 9) allocate(r)
    end function
    subroutine advance(a, n, src, factor)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
      real(8), intent(in), optional :: src(n)
      {declared}
      integer :: i
      do i = 1, n
        if (present(src)) a(i) = a(i) + src(i)
        a(i) = a(i) + 1
      end do
      if (present(factor)) a(1) = a(1) * 2
    end subroutine
    subroutine count_up(a, n, src, amount)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
      real(8), intent(in), optional :: src
      integer, intent(in), optional :: amount
      if (present(src)) a(1) = src
      if (present(amount)) a(1) = a(1) + amount
    end subroutine
    integer function own(a, n)
      integer, intent(in) :: n
      real(8), intent(inout) :: a(n)
      own = 2
      call count_up(a, n, amount=own)
    end function
    real(8) function scaled(x, src, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: src
      {declared}
      scaled = x
      if (present(src)) scaled = src
      if (present(factor)) scaled = scaled * 2
    end function
    end module
    """)
HANDING_MAIN = SCALED_MAIN.replace("step", "run").replace(", 3)", ")")


def _write_handing(
    call: str,
    inner: str = "",
    declared: str = "real(8), intent(in), optional :: factor",
) -> str:
    return HANDING.format(call=call, inner=inner, declared=declared)


class HandingCase(NamedTuple):
    # What the call gives for `factor`.
    actual: str

    # The attributes of `factor`.
    dummy: str

    # The IF around the call.
    # It asks for the optional argument that the call gives, or for `w`.
    guard: str

    # Where the call stands.
    place: str

    # What is called.
    callee: str

    def is_valid(self) -> bool:
        return self.actual in TAKEN.get(self.dummy, ACTUALS)

    def is_undecided(self) -> bool:
        if self.actual in {"w", "v"}:
            return self.guard not in {"then", "else"}
        return ACTUALS[self.actual] and self.dummy not in TAKEN

    def write(self) -> str:
        call = (
            f"call advance(a, n, factor={self.actual})"
            if self.callee == "subroutine"
            else f"a(2) = scaled(a(2), factor={self.actual})"
        )
        asked = self.actual if self.actual in {"w", "v"} else "w"
        call = GUARDS[self.guard].format(call=call, asked=asked)
        return _write_handing(
            *(
                ("call inner(1.0d0)", call)
                if self.place == "internal"
                else (call,)
            ),
            declared=DUMMIES[self.dummy],
        )


# Whether each may be absent although no IF asks for it.
ACTUALS = {
    "w": True,
    "v": True,
    "unset": True,
    "aside": True,
    "held%part": True,
    "null()": True,
    "aim(n)": True,
    "held%plain": False,
    "local(1)": False,
    "(n + 1.0d0)": False,
}
DUMMIES = {
    "attribute": "real(8), intent(in), optional :: factor",
    "statement": "real(8), intent(in) :: factor\noptional :: factor",
    "allocatable": "real(8), allocatable, intent(in), optional :: factor",
    "pointer": "real(8), intent(in) :: factor\noptional factor\npointer factor",
}

# What gfortran takes for a dummy that may be unallocated or point at nothing.
TAKEN = {
    "allocatable": {"unset", "held%part"},
    "pointer": {"aside", "null()", "aim(n)"},
}
GUARDS = {
    "none": "{call}",
    "then": "if (present({asked}) .and. n > 0) then\n{call}\nend if",
    "else": dedent("""\
        if (.not. present({asked})) then
          a(3) = 7
        else
          do i = 1, 2
            {call}
          end do
        end if"""),
    # Neither branch shows that the argument is there.
    "other": dedent("""\
        if (n > 8 .or. present({asked})) then
          {call}
        else if (n > 0) then
          {call}
        end if"""),
}

# A component given to a function by keyword was taken for present, and the
# result of a function for possibly absent where the dummy is a pointer.
FAILED_HANDINGS = [
    HandingCase("held%part", "attribute", "none", "routine", "function"),
    HandingCase("aim(n)", "pointer", "none", "routine", "subroutine"),
]
HANDINGS = PairwiseCases(
    valid=(
        case
        for values in product(
            ACTUALS,
            DUMMIES,
            GUARDS,
            ("routine", "internal"),
            ("subroutine", "function"),
        )
        if (case := HandingCase(*values)).is_valid()
    ),
    defaults=[
        *FAILED_HANDINGS,
        HandingCase("w", "attribute", "then", "internal", "subroutine"),
        HandingCase("w", "attribute", "else", "routine", "subroutine"),
        HandingCase("w", "attribute", "other", "routine", "subroutine"),
        HandingCase("w", "statement", "none", "routine", "function"),
        HandingCase("v", "attribute", "none", "routine", "subroutine"),
        HandingCase("v", "attribute", "then", "routine", "subroutine"),
        HandingCase("v", "attribute", "other", "internal", "function"),
        HandingCase("v", "statement", "else", "routine", "subroutine"),
        HandingCase("unset", "attribute", "none", "routine", "subroutine"),
        HandingCase("unset", "attribute", "else", "routine", "subroutine"),
        HandingCase("unset", "statement", "other", "internal", "function"),
        HandingCase("unset", "allocatable", "none", "routine", "subroutine"),
        HandingCase("unset", "allocatable", "then", "routine", "subroutine"),
        HandingCase("unset", "allocatable", "other", "routine", "subroutine"),
        HandingCase("aside", "attribute", "else", "routine", "function"),
        HandingCase("aside", "statement", "then", "routine", "subroutine"),
        HandingCase("aside", "pointer", "none", "internal", "subroutine"),
        HandingCase("aside", "pointer", "else", "routine", "subroutine"),
        HandingCase("aside", "pointer", "other", "routine", "subroutine"),
        HandingCase("held%part", "attribute", "other", "routine", "subroutine"),
        HandingCase("held%part", "statement", "then", "routine", "subroutine"),
        HandingCase("held%part", "allocatable", "else", "internal", "function"),
        HandingCase("null()", "attribute", "none", "internal", "subroutine"),
        HandingCase("null()", "attribute", "other", "routine", "subroutine"),
        HandingCase("null()", "statement", "else", "routine", "subroutine"),
        HandingCase("null()", "pointer", "then", "routine", "function"),
        HandingCase("aim(n)", "attribute", "none", "internal", "function"),
        HandingCase("aim(n)", "attribute", "else", "routine", "subroutine"),
        HandingCase("aim(n)", "attribute", "other", "routine", "subroutine"),
        HandingCase("aim(n)", "statement", "then", "routine", "subroutine"),
        HandingCase("held%plain", "attribute", "none", "routine", "subroutine"),
        HandingCase("held%plain", "attribute", "else", "routine", "subroutine"),
        HandingCase(
            "held%plain", "attribute", "other", "routine", "subroutine"
        ),
        HandingCase("held%plain", "statement", "then", "internal", "function"),
        HandingCase("local(1)", "attribute", "none", "routine", "subroutine"),
        HandingCase("local(1)", "attribute", "else", "routine", "subroutine"),
        HandingCase("local(1)", "attribute", "other", "routine", "subroutine"),
        HandingCase("local(1)", "statement", "then", "internal", "function"),
        HandingCase(
            "(n + 1.0d0)", "attribute", "none", "routine", "subroutine"
        ),
        HandingCase(
            "(n + 1.0d0)", "attribute", "else", "routine", "subroutine"
        ),
        HandingCase(
            "(n + 1.0d0)", "attribute", "other", "routine", "subroutine"
        ),
        HandingCase("(n + 1.0d0)", "statement", "then", "internal", "function"),
    ],
    exhaustive_env="FORT_TEST_HANDINGS_EXHAUSTIVE",
)


def test_handings_cover_pairs():
    HANDINGS.assert_coverage(required=FAILED_HANDINGS)


@pytest.mark.parametrize("case", HANDINGS.select(), ids="-".join)
def test_pruned_copy_asks_for_argument_that_may_be_absent(tmp_path, case):
    text = case.write()
    prepared, records = prepare_helpers(text, ["example::step*"])
    made = [record for record in records if "version" in record]
    undecided = ["factor"] if case.is_undecided() else None
    assert made
    assert all(record.get("undecided") == undecided for record in made)
    asked = text.count("present(factor)")
    copies = len({record["version"] for record in made})
    assert prepared.count("present(factor)") == asked + (
        copies if undecided else 0
    )
    before, after = run_before_and_after(tmp_path, text, HANDING_MAIN, prepared)
    assert before == after


@pytest.mark.parametrize(
    ("call", "undecided"),
    [
        # The two calls need copies of their own.
        (
            "call advance(a, n, factor=w)\ncall advance(a, n, factor=2.0d0)",
            [["factor"], None],
        ),
        # The statement calls one copy for both.
        (
            "a(1) = scaled(a(1), factor=2.0d0) + scaled(a(2), factor=w)",
            [["factor"], ["factor"]],
        ),
        ("if (present(w)) a(1) = scaled(a(1), factor=w)", [None]),
        # The condition is there before the IF runs what it holds.
        (
            "if (scaled(a(1), factor=w) > 1 .and. present(w)) a(1) = 7",
            [["factor"]],
        ),
        # The block has variables of its own under these names.
        (
            """\
block
  real(8), allocatable :: local
  type(loose) :: held
  real(8) :: w
  w = 1
  call advance(a, n, factor=local)
  call advance(a, n, factor=held%plain)
  call advance(a, n, factor=w)
end block""",
            [["factor"], ["factor"], None],
        ),
        # An associate name is there, and `w` names an element here.
        (
            """\
associate (w => local(1), kept => held)
  call advance(a, n, factor=w)
  call advance(a, n, factor=kept%plain)
  call advance(a, n, factor=kept%part)
  if (n > 8) call advance(a, n, factor=w)
end associate""",
            [None, None, ["factor"]],
        ),
        # The type of the guard has components that `holder` has not.
        (
            """\
block
  class(holder), allocatable :: any
  allocate(wide :: any)
  select type (any)
  type is (wide)
    call advance(a, n, factor=any%more)
    call advance(a, n, factor=any%plain)
    call advance(a, n, factor=any%rest)
  end select
end block""",
            [None, None, ["factor"]],
        ),
        # An enumerator and a function's own result are there.
        ("call count_up(a, n, amount=wall)", [None]),
        ("a(1) = own(a, n)", [None]),
        # Three ways to call a function whose result points at nothing.
        (
            """\
call advance(a, n, factor=.first. held)
call advance(a, n, factor=first(held))
call advance(a, n, factor=first(from=held))""",
            [["factor"], ["factor"], ["factor"]],
        ),
        # Nothing but the allocation of `unset` tells that it is there.
        (
            "allocate(unset)\nunset = 1\ncall advance(a, n, factor=unset)",
            [["factor"]],
        ),
    ],
)
def test_calls_decide_for_themselves_what_may_be_absent(
    tmp_path, call, undecided
):
    text = _write_handing(call)
    prepared, records = prepare_helpers(text, ["example::step"])
    made = [record for record in records if "version" in record]
    assert [record.get("undecided") for record in made] == undecided
    before, after = run_before_and_after(tmp_path, text, HANDING_MAIN, prepared)
    assert before == after


def test_variable_without_declaration_is_present(tmp_path):
    text = _write_handing("other = 2\ncall advance(a, n, factor=other)")
    text = text.replace("implicit none", "implicit real(8) (o)")
    prepared, records = prepare_helpers(text, ["example::step"])
    (record,) = [item for item in records if "version" in item]
    assert "undecided" not in record
    before, after = run_before_and_after(tmp_path, text, HANDING_MAIN, prepared)
    assert before == after


@pytest.mark.parametrize(
    ("declared", "undecided"),
    [
        ("real(8) :: outer", None),
        ("real(8), external :: outer", None),
        ("real(8) :: outer; external :: outer", None),
        # Only an interface can tell of a pointer.
        (
            dedent("""\
                interface
                  function outer(i) result(r)
                    integer, intent(in) :: i
                    real(8), pointer :: r
                  end function
                end interface"""),
            ["factor"],
        ),
    ],
)
def test_result_of_function_with_type_declaration_is_present(
    declared, undecided
):
    text = _write_handing("call advance(a, n, factor=outer(n))")
    old = "real(8), allocatable :: unset"
    assert text.count(old) == 1
    text = text.replace(old, declared)
    _, records = prepare_helpers(text, ["example::step"])
    (record,) = [item for item in records if "version" in item]
    assert record.get("undecided") == undecided


def test_name_that_hides_optional_argument_of_host_is_present(tmp_path):
    text = _write_handing(
        "call inner(1.0d0)", "call advance(a, n, factor=w)"
    ).replace("plain", "w")
    prepared, records = prepare_helpers(text, ["example::step*"])
    (record,) = [item for item in records if "version" in item]
    assert "undecided" not in record
    before, after = run_before_and_after(tmp_path, text, HANDING_MAIN, prepared)
    assert before == after


@pytest.mark.parametrize(
    ("statement", "references"),
    [
        # The CALL and the function in its argument each leave out `src`.
        ("call advance(a, n, factor=scaled(2.0d0, factor=3.0d0))", 2),
        (
            dedent("""\
                call advance(a, n, & ! why
                  factor=scaled(scaled(2.0d0, factor=3.0d0), factor=n + 0.0d0))"""),
            3,
        ),
        # A character constant is no reference.
        ("if (scaled(a(1), src=2.0d0) > 1) print *, 'scaled (1)'", 1),
        (
            dedent("""\
                if (len('scaled (1) &
                  &scaled (1)') > 2) a(1) = scaled(a(1), factor=2.0d0)"""),
            1,
        ),
        # Nor is a component.
        (
            dedent("""\
                block
                  type :: scales
                    real(8) :: scaled(1) = 2
                  end type
                  type(scales) :: held
                  a(1) = scaled(a(1), factor=2.0d0) + held % scaled(1) + held % &
                    scaled(1)
                end block"""),
            1,
        ),
    ],
)
def test_every_reference_of_statement_calls_copy(
    tmp_path, statement, references
):
    text = _write_handing(statement)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert ["version" in record for record in records] == [True] * references
    before, after = run_before_and_after(tmp_path, text, HANDING_MAIN, prepared)
    assert before == after


def test_pruned_copy_for_other_source_asks_for_argument_that_may_be_absent(
    tmp_path,
):
    caller = dedent("""\
        module callers
        use example, only: advance
        implicit none
        contains
        subroutine step(a, n, w)
          integer, intent(in) :: n
          real(8), intent(inout) :: a(n)
          real(8), intent(in), optional :: w
          call advance(a, n, factor=w)
          call advance(a, n, factor=2.0d0)
        end subroutine
        end module
        """)
    texts = {"example": _write_handing("a(1) = 0"), "callers": caller}
    prepared, records = prepare_helpers_across(texts, ["callers::step"])
    made = [record for _source, record in records if "version" in record]
    assert [record.get("undecided") for record in made] == [["factor"], None]
    before, after = run_before_and_after(
        tmp_path,
        "".join(texts.values()),
        SCALED_MAIN.replace("example", "callers"),
        "".join(prepared.values()),
    )
    assert before == after


# A module whose `scaled` negates, beside the plain `scaled` of `example`.
OTHER_SCALED = dedent("""\
    module other
    implicit none
    contains
    real(8) function scaled(x, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: factor
      scaled = -x
      if (present(factor)) scaled = scaled * factor
    end function
    end module
    """)

PLAIN_SCALED = dedent("""\
    real(8) function scaled(x, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: factor
      scaled = x
      if (present(factor)) scaled = scaled * factor
    end function
    """)

# `step` of `example` with a function `scaled` as a **Dummy argument**.
HANDED_SCALED = dedent("""\
    module example
    implicit none
    contains
    subroutine step(a, n, scaled)
      real(8), intent(inout) :: a(:)
      integer, intent(in) :: n
      interface
        real(8) function scaled(x, factor)
          real(8), intent(in) :: x
          real(8), intent(in), optional :: factor
        end function
      end interface
      integer :: i
      do i = 1, n
        a(i) = scaled(a(i))
      end do
    end subroutine
    real(8) function scaled(x, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: factor
      scaled = x
      if (present(factor)) scaled = scaled * factor
    end function
    end module
    """)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            _write_scaled_module(
                "    a(i) = scaled(a(i))\n",
                PLAIN_SCALED,
                "  use other, only: scaled\n",
            ),
            id="use_statement",
        ),
        pytest.param(HANDED_SCALED, id="dummy_argument"),
        pytest.param(
            _write_scaled_module(
                """\
    block
      use other, only: scaled
      a(i) = scaled(a(i))
    end block
""",
                PLAIN_SCALED,
            ),
            id="block_use_statement",
        ),
        pytest.param(
            _write_scaled_module(
                """\
    associate (scaled => -a)
      a(i) = scaled(i)
    end associate
""",
                PLAIN_SCALED,
            ),
            id="associate_name",
        ),
    ],
)
def test_caller_giving_name_another_meaning_gets_no_pruned_copy(text):
    prepared, records = prepare_helpers(
        text, ["example::step"], others=[OTHER_SCALED]
    )
    assert [record.get("reason") for record in records] == [
        "example::step gives scaled a meaning of its own"
    ]
    assert prepared == text


# A function that hands its result to a function whose dummy has its name.
KEYWORD_SCALED = dedent("""\
    real(8) function scaled(x, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: factor
      scaled = x
      scaled = keep(scaled=scaled)
      if (present(factor)) scaled = scaled * factor
    end function
    real(8) function keep(scaled)
      real(8), intent(in) :: scaled
      keep = 3 * scaled
    end function
    """)

# A function that tests a variable against a character constant that holds
# its name.
NAMED_IN_CONSTANT = dedent("""\
    real(8) function scaled(x, factor)
      real(8), intent(in) :: x
      real(8), intent(in), optional :: factor
      character(len=6) :: mode
      mode = 'scaled'
      scaled = x
      if (mode == 'scaled') scaled = 2 * x
      if (mode == 'sca&
        &led') scaled = 2 * x
      if (present(factor)) scaled = scaled * factor
    end function
    """)


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("scaled = keep(scaled=scaled)", id="plain"),
        pytest.param("!$ scaled = keep(scaled=scaled)", id="openmp_only"),
        pytest.param(
            "scaled = keep( & ! on\n\n  & scaled &\n  = scaled)", id="continued"
        ),
    ],
)
def test_function_naming_itself_as_keyword_gets_no_pruned_copy(statement):
    text = _write_scaled_module(
        "    a(i) = scaled(a(i))\n",
        KEYWORD_SCALED.replace("scaled = keep(scaled=scaled)", statement),
    )
    prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("reason") for record in records] == [
        "example::scaled names itself as a keyword"
    ]

    # A copy would rename the keyword, which `keep` does not take.
    assert prepared == text


@pytest.mark.parametrize("sentinel", ["", "!$ "])
def test_result_after_list_that_ends_in_constant_is_no_keyword(sentinel):
    text = _write_scaled_module(
        "    a(i) = scaled(a(i))\n",
        PLAIN_SCALED.replace(
            "  scaled = ",
            f"  {sentinel}if (x < 0) print *, x, ' K'\n  scaled = ",
            1,
        ),
    )
    _prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("version") for record in records] == ["scaled_fort_1"]


@pytest.mark.parametrize(
    ("options", "printed"), [([], "1.0"), (["-fopenmp"], "4.0")]
)
def test_pruned_copy_names_itself_on_lines_that_only_openmp_compiles(
    tmp_path, options, printed
):
    scaled = dedent("""\
        real(8) function scaled(x, factor)
          real(8), intent(in) :: x
          real(8), intent(in), optional :: factor
          scaled = x
          !$ scaled = scaled + 1  ! scaled
          !$ scaled = 2 * &
          !$ & scaled
          if (present(factor)) scaled = scaled * factor
        end function
        """)
    text = _write_scaled_module("    a(i) = scaled(a(i))\n", scaled)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("version") for record in records] == ["scaled_fort_1"]
    assert "\n  !$ scaled_fort_1 = scaled_fort_1 + 1  ! scaled\n" in prepared

    before, after = run_before_and_after(
        tmp_path, text, SCALED_MAIN, prepared, options
    )
    assert before == after == [printed] * 3


@pytest.mark.parametrize(
    ("multiplier", "uses_factor"),
    [
        ("2", False),
        ("factor", True),
        ("merge(2.0d0, factor, 'one &\n  &two' > ' ')", True),
        ("merge(2, 3, 'one &\n  &factor' > ' ')", False),
    ],
)
def test_pruned_copy_checks_absent_dummy_in_internal_routine(
    multiplier, uses_factor
):
    scaled = dedent(f"""\
        real(8) & ! function scaled(fake)
          function scaled(x, factor)
          real(8), intent(in) :: x
          real(8), intent(in), optional :: factor
          scaled = multiply()
        contains
          real(8) function multiply()
            multiply = x * {multiplier}
          end function
        end function scaled
        """)
    text = _write_scaled_module("    a(i) = scaled(a(i))", scaled)
    prepared, (record,) = prepare_helpers(text, ["example::step"])
    if uses_factor:
        assert record.get("reason") == "the statements name an absent dummy"
        assert prepared == text
    else:
        assert record.get("version") == "scaled_fort_1"
        assert "function scaled_fort_1(x)" in prepared
        assert "scaled_fort_1 = multiply()" in prepared
        assert prepared.count("function multiply()") == 2


def test_pruned_copy_keeps_name_in_character_constant(tmp_path):
    text = _write_scaled_module("    a(i) = scaled(a(i))\n", NAMED_IN_CONSTANT)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("version") for record in records] == ["scaled_fort_1"]
    assert "if (mode == 'scaled') scaled_fort_1 = 2 * x" in prepared
    assert "&led') scaled_fort_1 = 2 * x" in prepared

    for directory, built in (("before", text), ("after", prepared)):
        assert _run_with_main(tmp_path / directory, [built], SCALED_MAIN) == [
            "2.0",
            "2.0",
            "2.0",
        ]


@pytest.mark.parametrize(
    ("statement", "scaled", "printed"),
    [
        pytest.param(
            "    a(i) = scaled(a(i))\n",
            dedent("""\
                pure real(8) function scaled(x, factor) bind(c, name='x')
                  real(8), intent(in) :: x
                  real(8), intent(in), optional :: factor
                  scaled = 2 * x
                  if (present(factor)) scaled = scaled * factor
                end function
                """),
            ["2.0", "2.0", "2.0"],
            id="function",
        ),
        pytest.param(
            "    a(i) = scaled(a(i))\n",
            dedent("""\
                pure function scaled(x, factor) result(r) bind(c, name='x')
                  real(8), intent(in) :: x
                  real(8), intent(in), optional :: factor
                  real(8) :: r
                  r = 2 * x
                  if (present(factor)) r = r * factor
                end function
                """),
            ["2.0", "2.0", "2.0"],
            id="result",
        ),
        pytest.param(
            "    call scaled(a(i))\n",
            dedent("""\
                pure subroutine scaled(r, factor) bind(c, name='x')
                  real(8), intent(inout) :: r
                  real(8), intent(in), optional :: factor
                  r = r + 2
                  if (present(factor)) r = r * factor
                end subroutine
                """),
            ["3.0", "3.0", "3.0"],
            id="subroutine",
        ),
        pytest.param(
            "    a(i) = scaled(a(i))\n",
            dedent("""\
                pure real(8) function scaled(x, factor) bind(c)
                  real(8), intent(in) :: x
                  real(8), intent(in), optional :: factor
                  scaled = 2 * x
                  if (present(factor)) scaled = scaled * factor
                end function
                """),
            ["2.0", "2.0", "2.0"],
            id="lone_bind",
        ),
        pytest.param(
            "    a(i) = scaled(a(i))\n",
            dedent("""\
                pure real(8) function scaled(x, factor) &
                    bind(c, name='x')
                  real(8), intent(in) :: x
                  real(8), intent(in), optional :: factor
                  scaled = 2 * x
                  if (present(factor)) scaled = scaled * factor
                end function
                """),
            ["2.0", "2.0", "2.0"],
            id="continued",
        ),
        pytest.param(
            "    a(i) = scaled(a(i))\n",
            dedent("""\
                pure function scaled(x, factor) &
                    & bind(c, name='x') &
                    & result(r)
                  real(8), intent(in) :: x
                  real(8), intent(in), optional :: factor
                  real(8) :: r
                  r = 2 * x
                  if (present(factor)) r = r * factor
                end function
                """),
            ["2.0", "2.0", "2.0"],
            id="continued_before_result",
        ),
        pytest.param(
            "    a(i) = scaled(a(i))\n",
            dedent("""\
                pure function scaled(x, factor) result(r) & ! the C name (x) isn't Fortran's
                    ! as bind(c) alone would give
                    bind(c, name='x')
                  real(8), intent(in) :: x
                  real(8), intent(in), optional :: factor
                  real(8) :: r
                  r = 2 * x
                  if (present(factor)) r = r * factor
                end function
                """),
            ["2.0", "2.0", "2.0"],
            id="commented",
        ),
    ],
)
def test_pruned_copy_leaves_c_name_to_original(
    tmp_path, statement, scaled, printed
):
    text = _write_scaled_module(statement, scaled)
    prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("version") for record in records] == ["scaled_fort_1"]

    # The original stays as it is, with the BIND clause for its C callers, and
    # the copy after it has none.
    _before, copy = prepared.split(scaled)
    assert "bind(" not in copy

    for directory, built in (("before", text), ("after", prepared)):
        assert (
            _run_with_main(tmp_path / directory, [built], SCALED_MAIN)
            == printed
        )


# A generic name of a module, which one of its routines has too.
STRETCHING = dedent("""\
    module stretching
    implicit none
    interface stretch
      module procedure stretch, stretch_whole
    end interface
    contains
    subroutine stretch(x, factor)
      real(8), intent(inout) :: x
      real(8), intent(in), optional :: factor
      x = 2 * x
      if (present(factor)) x = x * factor
    end subroutine
    subroutine stretch_whole(k, factor)
      integer, intent(inout) :: k
      real(8), intent(in), optional :: factor
      k = -k
      if (present(factor)) k = int(k * factor)
    end subroutine
    end module
    """)

# `step` in another source, whose call of the generic name chooses the routine
# for an INTEGER.
STRETCHING_CALLER = dedent("""\
    module example
    use stretching, only: stretch
    implicit none
    contains
    subroutine step(a, n)
      real(8), intent(inout) :: a(:)
      integer, intent(in) :: n
      integer :: i, k
      do i = 1, n
        k = i
        call stretch(k)
        a(i) = k
      end do
    end subroutine
    end module
    """)


def test_generic_name_in_another_source_gets_no_pruned_copy():
    # If reached, stretch would have its ASSOCIATE written out.
    source = STRETCHING.replace(
        "x = 2 * x",
        dedent("""\
            associate (value => x)
              value = 2 * value
            end associate"""),
    )
    texts = {"stretching": source, "example": STRETCHING_CALLER}
    prepared, records = prepare_helpers_across(texts, ["example::step"])
    assert [record.get("reason") for _source, record in records] == [
        "stretch is a generic name of stretching, which may mean another "
        "routine"
    ]
    assert prepared == texts


# A module whose generic name `scaled` takes an INTEGER.
GENERIC_SCALED = dedent("""\
    module third
    implicit none
    interface scaled
      module procedure scaled_whole
    end interface
    contains
    real(8) function scaled_whole(k)
      integer, intent(in) :: k
      scaled_whole = -k
    end function
    end module
    """)


def test_record_names_generic_that_caller_brings():
    text = _write_scaled_module(
        "    a(i) = scaled(a(i))\n", PLAIN_SCALED, "  use third\n"
    )
    _prepared, records = prepare_helpers(
        text, ["example::step"], others=[GENERIC_SCALED]
    )
    assert [record.get("reason") for record in records] == [
        "scaled is a generic name of third, which may mean another routine"
    ]


@pytest.mark.parametrize(
    ("module", "reason"),
    [
        # It may bring a routine `scaled` of its own.
        (
            "foreign",
            "the sources do not show what scaled means in example::step",
        ),
        # The OpenMP library brings none.
        ("omp_lib", None),
    ],
)
def test_module_that_caller_uses_without_only_may_hide_helper(module, reason):
    text = _write_scaled_module(
        "    a(i) = scaled(a(i))\n", PLAIN_SCALED, f"  use {module}\n"
    )
    _prepared, records = prepare_helpers(text, ["example::step"])
    assert [record.get("reason") for record in records] == [reason]


def test_block_use_selects_reached_helper():
    def write_module(name):
        return dedent(f"""\
            module {name}
            implicit none
            contains
            subroutine step(v)
              integer :: v(:), i
              do i = 1, size(v)
                if (v(i) < 0) cycle
                v(i) = 1
              end do
            end subroutine
            end module
            """)

    sources = {
        "other": write_module("other"),
        "third": write_module("third"),
        "config": dedent("""\
            module config
            implicit none
            contains
            subroutine run(v)
              use other, only: step
              integer :: v(:)
              block
                use third, only: step
                call step(v)
              end block
            end subroutine
            end module
            """),
    }
    text, _records = prepare_helpers_across(sources, ["config::run"])
    assert text["other"] == sources["other"]
    assert "cycle" not in text["third"]
