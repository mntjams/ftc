"""
An OpenMP PARALLEL DO promises that the iterations of its loops are independent:
the dependence proof takes the promise for the conflicts its model cannot
decide, through subscripts it does not know, and for nothing else.
"""

import json
from textwrap import dedent

import pytest

from compiler.resident.configure import find_routines_without_openmp
from compiler.tests.resident_application_support import (
    read_execution_plans,
)
from compiler.tests.resident_index_support import prepare_source
from compiler.tests.source_paths import LANGUAGE

# The temperature of a list of solid cells: each cell takes the mean of its free
# neighbours (ELMM's FillSolidTemperature).
# Which cells the list holds, and that no cell is the free neighbour of another,
# the model cannot know.
FILL = dedent("""\
    module solid
    implicit none
    integer, allocatable :: prtype(:,:,:)
    integer, allocatable :: cells(:,:)
    contains
    subroutine fill(temperature)
    real(8), contiguous, intent(inout) :: temperature(-2:,-2:,-2:)
    integer :: i, j, k, l, n
    real(8) :: t
    {directive}
    do l = 1, size(cells, 2)
      i = cells(1,l)
      j = cells(2,l)
      k = cells(3,l)
      t = 0
      n = 0
      if (prtype(i-1,j,k) <= 0) then
        t = t + temperature(i-1,j,k)
        n = n + 1
      end if
      if (prtype(i+1,j,k) <= 0) then
        t = t + temperature(i+1,j,k)
        n = n + 1
      end if
    {update}  temperature(i,j,k) = t / n
    end do
    {closing}
    end subroutine
    end module
    """)

DIRECTIVE = "!$omp parallel do private(i, j, k, n, t)"


def write_fill_source(
    directive=DIRECTIVE, update="", closing="!$omp end parallel do"
):
    return FILL.format(directive=directive, update=update, closing=closing)


def list_reasons(result):
    return [item["reason"] for item in result["selection"]["rejected"]]


def write_fill_with_pure_function():
    # As ELMM's FillSolidTemperature asks ScalarSolid whether a neighbour is
    # solid: the frontend inlines the function, whose statements stand on its
    # own lines.
    return (
        write_fill_source()
        .replace("prtype(i-1,j,k) <= 0", ".not. solid(i-1,j,k)")
        .replace("prtype(i+1,j,k) <= 0", ".not. solid(i+1,j,k)")
        .replace(
            "end module",
            dedent("""\
                pure logical function solid(i, j, k)
                integer, intent(in) :: i, j, k
                solid = prtype(i,j,k) > 0
                end function
                end module"""),
        )
    )


@pytest.mark.parametrize(
    "source",
    [
        *[
            pytest.param(write_fill_source(directive), id=directive)
            for directive in [
                DIRECTIVE,
                dedent(f"""\
                    {DIRECTIVE}
                    ! 1
                    ! 2
                    ! 3
                    ! 4
                    ! 5
                    ! 6
                    ! 7
                    ! 8
                    ! 9
                    ! 10"""),
                DIRECTIVE + " ! if(.false.)",
            ]
        ],
        pytest.param(
            write_fill_with_pure_function(),
            id="promise_covers_what_pure_function_of_loop_reads",
        ),
    ],
)
def test_list_loop_runs_on_device_on_promise_of_its_directive(tmp_path, source):
    result = prepare_source(tmp_path, source, "solid::fill")
    assert result["selection"]["entries"] == 1
    assert list_reasons(result) == []
    (plan,) = read_execution_plans(result)
    assert "1 mapped loops" in plan
    assert (
        "independence: promised by the OpenMP directive of the loop at" in plan
    )


@pytest.mark.parametrize(
    ("directive", "update"),
    [
        ("", ""),
        (DIRECTIVE, "  !$omp atomic write\n"),
        (DIRECTIVE + " lastprivate(l)", ""),
        (
            dedent("""\
                !$omp parallel do private(i, j, k, n, t) & ! continued
                ! The last iteration sets l.
                !$omp& lastprivate(l)"""),
            "",
        ),
        (
            dedent(f"""\
                {DIRECTIVE} &
                ! ordinary comment
                !$omp& lastprivate(l)"""),
            "",
        ),
    ],
    ids=[
        "no directive",
        "atomic",
        "lastprivate",
        "inline",
        "continued",
    ],
)
def test_no_promise_without_directive_or_with_lastprivate_or_atomic(
    tmp_path, directive, update
):
    result = prepare_source(
        tmp_path,
        write_fill_source(
            directive,
            update,
            "!$omp end parallel do" if directive else "",
        ),
        "solid::fill",
    )
    # No promise is taken.
    # The nest reads the free neighbours through the index values the cells
    # give, which the call checks: no read may name a cell that another
    # iteration writes.
    assert result["selection"]["entries"] == 1
    assert list_reasons(result) == []
    (plan,) = read_execution_plans(result)
    assert "promised by the OpenMP directive" not in plan
    package = json.loads((tmp_path / "prepared/packages.json").read_text())
    (entry,) = package[0]["entries"]
    assert {
        item.get("read_only", False)
        for item in entry["entry_nests"]["checked_tuples"]
    } == {False, True}


SHIFT = dedent("""\
    module shift
    implicit none
    contains
    subroutine step(a, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: a(:)
    integer :: i
    !$omp parallel do private(i)
    do i = 1, n - 1
      a(i + 1) = a(i)
    end do
    !$omp end parallel do
    end subroutine
    end module
    """)


# Each row takes the element after each of its elements, through an index array:
# the rows may run at once, the elements of one row one after another (the index
# array may well send one to the next).
ROWS = dedent("""\
    module rows
    implicit none
    integer, allocatable :: chosen(:,:)
    contains
    subroutine add(a, n, m)
    integer, intent(in) :: n, m
    real(8), intent(inout) :: a(:)
    integer :: i, j
    !$omp parallel do private(i, j){collapse}
    do i = 1, n
      do j = 1, m
        a(chosen(j, i)) = a(chosen(j, i) + 1)
      end do
    end do
    !$omp end parallel do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("collapse", "mapped"),
    [("", 1), (" collapse(2)", 2)],
    ids=["one loop", "collapse(2)"],
)
def test_promise_covers_loops_directive_covers(tmp_path, collapse, mapped):
    result = prepare_source(
        tmp_path, ROWS.format(collapse=collapse), "rows::add"
    )
    (plan,) = read_execution_plans(result)
    assert f"{mapped} mapped loops" in plan
    assert "independence: promised by the OpenMP directive" in plan


# Two list loops: the second reads what the first wrote, at other cells.
# Each loop's promise speaks of its own iterations, not of those of the two
# loops joined, where an iteration of the second would read a cell before an
# iteration of the first wrote it.
PAIR = dedent("""\
    module pair
    implicit none
    integer, allocatable :: cells(:)
    contains
    subroutine both(a, b)
    real(8), intent(inout) :: a(:), b(:)
    integer :: l
    !$omp parallel do private(l)
    do l = 1, size(cells)
      a(cells(l)) = a(cells(l) + 1) + b(cells(l))
    end do
    !$omp end parallel do
    !$omp parallel do private(l)
    do l = 1, size(cells)
      b(cells(l)) = b(cells(l) + 1) + a(cells(l) - 1)
    end do
    !$omp end parallel do
    end subroutine
    end module
    """)


def test_promised_loops_are_not_joined_on_their_promises(tmp_path):
    result = prepare_source(tmp_path, PAIR, "pair::both")
    (plan,) = read_execution_plans(result)
    assert plan.count("parallel legality PROVEN") == 2
    assert plan.count("independence: promised by the OpenMP directive") == 2


# The directive makes the scratch array each thread's own, which the entry's
# array is not: no promise is taken.
SCRATCH = dedent("""\
    module scratch
    implicit none
    integer, allocatable :: cells(:)
    real(8), allocatable :: work(:)
    contains
    subroutine smooth(a)
    real(8), intent(inout) :: a(:)
    integer :: l
    !$omp parallel do private(l, work)
    do l = 1, size(cells)
      work(cells(l)) = a(cells(l) + 1)
      a(cells(l)) = work(cells(l) - 1)
    end do
    !$omp end parallel do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("source", "routine", "reason"),
    [
        pytest.param(
            SHIFT,
            "shift::step",
            "Cannot parallelize: RAW loop-carried conflict involving a;",
            id="conflict_between_exactly_modelled_accesses_keeps_loop_on_host",
        ),
        pytest.param(
            SCRATCH,
            "scratch::smooth",
            "possible loop-carried conflict",
            id="no_promise_where_directive_makes_array_private",
        ),
    ],
)
def test_directive_leaves_conflicting_loop_on_host(
    tmp_path, source, routine, reason
):
    result = prepare_source(tmp_path, source, routine)
    assert result["selection"]["entries"] == 0
    (diagnostic,) = list_reasons(result)
    assert reason in diagnostic


def write_fill_calling_store(body, helpers=""):
    return (
        write_fill_source()
        .replace(
            "  temperature(i,j,k) = t / n\n",
            "  call store(temperature, i, j, k, t / n)\n",
        )
        .replace(
            "end subroutine\nend module",
            dedent("""\
                end subroutine
                subroutine store(temperature, i, j, k, value)
                real(8), intent(inout) :: temperature(-2:,-2:,-2:)
                integer, intent(in) :: i, j, k
                real(8), intent(in) :: value
                {body}
                end subroutine
                {helpers}
                end module""").format(body=body, helpers=helpers),
        )
    )


def test_call_in_loop_leaves_no_promise_for_what_its_callee_may_synchronize(
    tmp_path,
):
    source = write_fill_calling_store(
        dedent("""\
            !$omp critical
            temperature(i,j,k) = value
            !$omp end critical""")
    )
    result = prepare_source(tmp_path, source, "solid::fill")
    (configured,) = (tmp_path / "prepared" / "configured").glob("*.f90")
    assert "!$fort private(i, j, k, n, t)" in configured.read_text()
    assert "!$fort independent" not in configured.read_text()
    assert result["selection"]["entries"] == 0


def test_call_to_routine_without_openmp_keeps_promise(tmp_path):
    # The same callee without its CRITICAL construct, reached through another
    # routine that holds none either.
    source = write_fill_calling_store(
        "call put(temperature(i,j,k), value)",
        helpers=dedent("""\
            subroutine put(element, value)
            real(8), intent(out) :: element
            real(8), intent(in) :: value
            element = value
            end subroutine"""),
    )
    result = prepare_source(tmp_path, source, "solid::fill")
    (configured,) = (tmp_path / "prepared" / "configured").glob("*.f90")
    assert (
        "!$fort private(i, j, k, n, t) !$fort independent(1)"
        in configured.read_text()
    )
    assert (result["selection"]["entries"], list_reasons(result)) == (1, [])


@pytest.mark.parametrize(
    "directive",
    [
        "!$omp threadprivate(c, &\n! note\n!$omp& d)",
        # Python also ends a line at a form feed, the parser does not.
        "!$omp threadprivate(c, &\n! note\f more\n!$omp& d)",
        "!$omp \f threadprivate(c, d)",
    ],
)
def test_no_promise_beside_threadprivate_variable(tmp_path, directive):
    source = write_fill_source().replace(
        "contains\n",
        dedent("""\
            real(8), save :: c = 0, d = 0
            {directive}
            contains
            """).format(directive=directive),
        1,
    )
    prepare_source(tmp_path, source, "solid::fill")
    (configured,) = (tmp_path / "prepared" / "configured").glob("*.f90")
    assert "!$fort private(i, j, k, n, t)" in configured.read_text()
    assert "!$fort independent" not in configured.read_text()


def test_routines_without_openmp_neither_contain_nor_call_openmp():
    text = (LANGUAGE / "openmp_promise.f90").read_text()
    assert find_routines_without_openmp([text]) == {
        "plain",
        "twice",
        "chain",
        "twice_over",
    }
