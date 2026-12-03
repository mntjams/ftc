"""Calls to a small procedure are replaced by its statements, so that its nests join the caller's."""

import pytest

from compiler.resident.inlining import inline_calls
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.specialize import integer_parameters
from compiler.tests.resident_application_support import fortran_compiler

SOURCE = """module halos
  implicit none
  integer, parameter :: knd = kind(1.0d0)
  integer :: unx, vnx
contains
  subroutine edge(a, component)
    real(knd), intent(inout) :: a(-1:)
    integer, intent(in) :: component
    integer :: i, n

    if (component==1) then
      n = unx
    else
      n = vnx
    end if
    ! what the field's own cells hold, doubled
    do i = 1, n
      a(i) = 2 * a(i)
    end do
  end subroutine edge

  subroutine both(u, v, w)
    real(knd), intent(inout) :: u(-1:), v(-1:), w(0:)
    integer :: i
    call edge(u, 1)
    call edge(v, 2)   ! the other component
    do i = 1, vnx
      w(i) = u(i) + v(i)
    end do
  end subroutine both
end module halos
"""


def inlined(source=SOURCE, callers=("halos::both",)):
    return inline_calls(source, callers, ["halos::edge"])


def test_each_call_becomes_the_statements_its_arguments_select():
    text, records = inlined()
    assert records == [
        {
            "caller": "halos::both",
            "callee": "halos::edge",
            "line": line,
            "inlined": True,
        }
        for line in (25, 26)
    ]
    body = text[
        text.index("subroutine both") : text.index("end subroutine both")
    ]
    # The constant argument decides the branch on it, and the one value the branch assigned is put in
    # its place: nothing but the loop is left of each call, on the caller's array.
    assert (
        "    ! what the field's own cells hold, doubled\n"
        "    do fort_inl1_i = 1, unx\n"
        "      u(fort_inl1_i) = 2 * u(fort_inl1_i)\n"
        "    end do\n"
    ) in body
    assert (
        "    do fort_inl2_i = 1, vnx\n      v(fort_inl2_i) = 2 * v(fort_inl2_i)\n"
        in body
    )
    assert "call edge" not in body
    assert "component" not in body
    assert "fort_inl1_n" not in body
    # The callee, like the caller, may be named by a pattern, such as one for whichever module it stands in.
    assert inline_calls(SOURCE, ("*::both",), ["*::edge"]) == (text, records)
    # The callee's loop variable gets a name of its own per call, declared after the caller's declarations.
    assert (
        body.index("    integer :: i\n")
        < body.index("    INTEGER :: fort_inl1_i\n")
        < body.index("    INTEGER :: fort_inl2_i\n")
        < body.index("    ! what the field's own cells hold")
    )
    # The callee itself, and procedures that were not asked for, stay as they are.
    assert (
        text[: text.index("subroutine both")]
        == SOURCE[: SOURCE.index("subroutine both")]
    )
    assert inlined(callers=("halos::edge",)) == (SOURCE, [])


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "    call edge(u, 1)\n",
            "    call edge(u(1:), 1)\n",
            "u(1 :) is less than whole lines of u",
        ),
        (
            "    call edge(u, 1)\n",
            "    call edge(u + 1, 1)\n",
            "u + 1 is not a whole array declared with the bounds of a",
        ),
        (
            "    call edge(u, 1)\n",
            "    call edge(u, component=1)\n",
            "the arguments are not all given, by position",
        ),
        (
            "    integer, intent(in) :: component\n",
            "    integer :: component\n",
            "its scalar argument component is not INTENT(IN)",
        ),
        (
            "    integer :: i, n\n",
            "    integer :: i, n\n    real(knd) :: work(4)\n",
            "its local work is more than a plain scalar",
        ),
        (
            "    do i = 1, n\n      a(i)",
            "    if (n < 1) return\n    do i = 1, n\n      a(i)",
            "it has a RETURN statement",
        ),
        (
            SOURCE[
                SOURCE.index("    if (component==1)") : SOURCE.index(
                    "  end subroutine edge"
                )
            ],
            "",
            "it is not a subroutine with statements",
        ),
    ],
)
def test_a_call_that_text_substitution_would_not_reproduce_stays_a_call(
    old, new, reason
):
    assert old in SOURCE
    changed = SOURCE.replace(old, new)
    text, records = inlined(changed)
    assert "reason" in records[0]
    assert reason in records[0]["reason"]
    assert "call edge(u" in text


CAPTURED = """module m
implicit none
integer :: n = 3
contains
subroutine callee(a, lo)
integer, intent(in) :: lo
real :: a(lo:)
integer :: i
do i = lo, n
  a(i) = 0
end do
end subroutine
subroutine caller(y, lo)
integer :: lo
real :: y(lo:10)
call callee(y, 1)
end subroutine
end module
"""


def test_the_bounds_of_an_array_dummy_are_read_in_the_callers_names():
    # a(lo:) with lo = 1 starts where y does: a(i) is y(i - 1 + lo), whatever lo is in the caller.
    text, records = inline_calls(CAPTURED, ["m::caller"], ["m::callee"])
    assert records[0].get("inlined")
    body = text[text.index("subroutine caller") :]
    assert "y(fort_inl1_i - (1) + (lo)) = 0" in body


def test_a_name_of_the_callees_module_that_the_caller_declares_itself_stays_a_call():
    shadowed = CAPTURED.replace(
        "integer :: lo\nreal :: y", "integer :: lo, n\nreal :: y"
    )
    assert shadowed != CAPTURED
    text, records = inline_calls(shadowed, ["m::caller"], ["m::callee"])
    assert records[0]["reason"] == "the caller declares n itself"
    assert "call callee(y, 1)" in text


def test_a_call_that_an_if_statement_guards_stays_a_call():
    guarded = SOURCE.replace(
        "    call edge(u, 1)\n", "    if (n > 0) call edge(u, 1)\n"
    )
    assert guarded != SOURCE
    text, records = inlined(guarded)
    assert records[0]["reason"] == "the call is not a statement of its own"
    assert "if (n > 0) call edge(u, 1)" in text


LINES = """module halos
  implicit none
  integer :: n
contains
  subroutine sweep(u, total)
    real, intent(inout) :: u(0:, -2:, :)
    real, intent(inout) :: total(:)
    integer :: j, k
    do k = 1, n
      do j = 1, n
        call line(u(:, j, k), total, k)
      end do
    end do
  contains
    subroutine line(a, sums, k)
      real, intent(inout) :: a(-1:)
      real, intent(inout) :: sums(0:)
      integer, intent(in) :: k
      integer :: i
      do i = 1, n
        if (a(i) < 0) cycle
        a(i) = a(i - 1) + sum(a(i:)) + sum(a)
        sums(k - 1) = sums(k - 1) + size(a) + maxval(sums(:k))
      end do
    end subroutine line
  end subroutine sweep
end module halos
"""


def test_a_dummy_that_takes_its_shape_from_the_call_is_written_as_the_elements_it_stands_for():
    text, records = inline_calls(LINES, ["halos::sweep"], ["*::line"])
    # The internal procedure is the caller's own, and its CYCLE goes on in its own loop.
    assert records == [
        {
            "caller": "halos::sweep",
            "callee": "halos::sweep::line",
            "line": 11,
            "inlined": True,
        }
    ]
    body = text[
        text.index("    do k = 1, n\n") : text.index(
            "  contains\n    subroutine line"
        )
    ]
    # A line of the field: the dummy's subscript, moved by the two lower bounds, stands where the call has the
    # colon, in an element, in a section and in the whole of it.
    assert (
        "          if (u(fort_inl1_i - (-1) + (0), j, k) < 0) cycle\n" in body
    )
    assert (
        "          u(fort_inl1_i - (-1) + (0), j, k) = u(fort_inl1_i - 1 - (-1) + (0), j, k)"
        " + sum(u(fort_inl1_i - (-1) + (0):, j, k)) + sum(u(:, j, k))\n"
    ) in body
    # A whole array with another lower bound.
    assert (
        "          total(k - 1 - (0) + (1)) = total(k - 1 - (0) + (1)) + size(u(:, j, k))"
        " + maxval(total(:k - (0) + (1)))\n"
    ) in body
    # The array is the caller's with the dummy's bounds: its name is all that changes.
    same = LINES.replace("u(0:, -2:, :)", "u(-1:, -2:, :)")
    text, _records = inline_calls(same, ["halos::sweep"], ["*::line"])
    assert "          if (u(fort_inl1_i, j, k) < 0) cycle\n" in text
    # The line has the field's bounds, not those the dummy would have.
    asked = LINES.replace(
        "        if (a(i) < 0) cycle\n",
        "        if (i == ubound(a, 1)) cycle\n",
    )
    text, records = inline_calls(asked, ["halos::sweep"], ["*::line"])
    assert (text, records[0]["reason"]) == (
        asked,
        "the bounds of a are asked for",
    )


def test_an_argument_the_statements_change_is_not_substituted():
    # n is assigned in the callee; a caller variable of that name passed for a scalar would change meaning.
    changed = SOURCE.replace(
        "    integer, intent(in) :: component\n    integer :: i, n\n",
        "    integer, intent(in) :: component\n    integer :: i, n\n",
    ).replace(
        "    integer :: i\n    call edge(u, 1)",
        "    integer :: i, n\n    n = 1\n    call edge(u, n)",
    )
    text, records = inlined(changed)
    assert "reason" in records[0]
    assert (
        "the statements change what the argument n names"
        in records[0]["reason"]
    )
    assert "call edge(u, n)" in text
    assert records[1] == {
        "caller": "halos::both",
        "callee": "halos::edge",
        "line": 27,
        "inlined": True,
    }


def test_the_nests_of_inlined_calls_share_the_callers_entry(tmp_path):
    fortran = fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")
    source = tmp_path / "halos.f90"
    source.write_text(SOURCE)

    def summary(name, **options):
        project = ResidentProject(
            sources=(source,),
            selection=Selection(("halos::both", "halos::edge"), **options),
        )
        prepared = prepare(project, tmp_path / name, fortran=fortran)
        row = prepared["selection"]
        return prepared, (row["entries"], row["nests"], row["rejected"])

    # As calls, the callee's nest and the caller's are entries of their own procedures.
    assert summary("calls")[1] == (2, 2, [])
    # In place of the calls, the two copied nests and the caller's own form one entry.
    prepared, counts = summary("inlined", inline=("halos::edge",))
    assert [item.get("inlined") for item in prepared["inlined"]] == [True, True]
    assert counts == (2, 4, [])
    text = (tmp_path / "inlined/sources/halos.f90").read_text()
    both = text[
        text.index("subroutine both") : text.index("end subroutine both")
    ]
    assert both.count("fort_device_run(") == 1
    assert "call edge" not in both


ROWS = """module rows
  implicit none
  integer, parameter :: width = 8
contains
  subroutine twice(a)
    real, intent(inout) :: a(:)
    integer :: i
    do i = 1, size(a)
      a(i) = 2 * a(i)
    end do
  end subroutine twice

  subroutine sweep(u, m)
    real, intent(inout) :: u(:, :)
    integer, intent(in) :: m
    integer :: j
    real :: line(m), fixed(width)
    do j = 1, size(u, 2)  !$fort private(j, line, fixed)
      call half(u(:, j))
    end do
  contains
    subroutine half(a)
      real, intent(inout) :: a(:)
      integer :: i
      do i = 1, size(a)
        a(i) = a(i) / 2
      end do
    end subroutine half
  end subroutine sweep
end module rows
"""


def unasked(source):
    return inline_calls(
        source, ["rows::sweep"], [], integer_parameters([source])
    )


@pytest.mark.parametrize(
    ("call", "body"),
    [
        # A line of the field: an entry passes whole arrays only.
        (
            "call half(u(:, j))",
            "      do fort_inl1_i = 1, size(u(:, j))\n        u(fort_inl1_i, j) = u(fort_inl1_i, j) / 2\n",
        ),
        # An array of the caller's that the loop makes private, of a size the run decides: an entry has none.
        (
            "call half(line)",
            "      do fort_inl1_i = 1, size(line)\n        line(fort_inl1_i) = line(fort_inl1_i) / 2\n",
        ),
    ],
)
def test_a_call_in_a_loop_that_passes_what_an_entry_cannot_is_replaced_unasked(
    call, body
):
    source = ROWS.replace("call half(u(:, j))", call)
    text, records = unasked(source)
    assert records == [
        {
            "caller": "rows::sweep",
            "callee": "rows::sweep::half",
            "line": 19,
            "inlined": True,
        }
    ]
    assert (
        f"    do j = 1, size(u, 2)  !$fort private(j, line, fixed)\n{body}      end do\n    end do\n"
        in text
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A private array of the size the source fixes is one an entry holds itself.
        ("call half(u(:, j))", "call half(fixed)"),
        # A procedure of the module is replaced where the description names it.
        ("call half(u(:, j))", "call twice(u(:, j))"),
        # Outside loops a call keeps no nest on the host.
        (
            "    do j = 1, size(u, 2)  !$fort private(j, line, fixed)\n      call half(u(:, j))\n    end do\n",
            "    call half(u(:, 1))\n",
        ),
    ],
)
def test_a_call_that_an_entry_can_make_stays_a_call_unless_its_procedure_is_named(
    old, new
):
    assert old in ROWS
    source = ROWS.replace(old, new)
    assert unasked(source) == (source, [])


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "call half(u(:, j))",
            "call half(u(1:2, j))",
            "u(1 : 2, j) is less than whole lines of u",
        ),
        (
            "      integer :: i\n      do i",
            "      integer :: i\n      if (size(a) == 0) return\n      do i",
            "it has a RETURN statement",
        ),
    ],
)
def test_a_call_that_keeps_its_nest_on_the_host_and_does_not_fit_stays_with_its_reason(
    old, new, reason
):
    assert old in ROWS
    source = ROWS.replace(old, new)
    assert unasked(source) == (
        source,
        [
            {
                "caller": "rows::sweep",
                "callee": "rows::sweep::half",
                "line": 19,
                "reason": reason,
            }
        ],
    )


FILTERS = """module filters
  implicit none
  integer, parameter :: knd = kind(1.0d0)
contains
  subroutine filter5(u, dir)
    real(knd), dimension(-2:,-2:,-2:), intent(inout) :: u
    integer, intent(in) :: dir
    integer :: i, j, k, n(3)
    real(knd) :: tmp(-4:ubound(u,dir)+2)
    logical :: act(-4:ubound(u,dir)+2)
    n = ubound(u) - 3
    !$omp parallel do private(i, j, k, tmp, act)
    do k = 1, n(3)
      do j = 1, n(2)
        tmp(1:n(1)) = u(1:n(1),j,k)
        act(1:n(1)) = u(1:n(1),j,k) > 0
        call line(u(:,j,k), tmp, act)
      end do
    end do
    !$omp end parallel do
  contains
    subroutine line(l, tmp, act)
      real(knd), intent(inout) :: l(-2:)
      real(knd), intent(inout) :: tmp(-4:)
      logical, intent(inout) :: act(-4:)
      integer :: m, nd
      nd = n(dir)
      act(-4:0) = .false.
      act(nd+1:nd+5) = .false.
      do m = 1, nd
        if (.not. act(m)) cycle
        l(m) = tmp(m) + 0.5_knd * (tmp(m-1) - tmp(m))
      end do
    end subroutine line
  end subroutine filter5

  subroutine gradient(u, s)
    real(knd), intent(in) :: u(:,:,:)
    real(knd), intent(inout) :: s(:,:,:)
    real(knd) :: g(3)
    integer :: i, j, k
    !$omp parallel do private(i, j, k, g)
    do k = 2, size(u,3) - 1
      do j = 2, size(u,2) - 1
        do i = 2, size(u,1) - 1
          call differences(g, i, j, k)
          s(i,j,k) = g(1) + g(2) + g(3)
        end do
      end do
    end do
    !$omp end parallel do
  contains
    pure subroutine differences(g, i, j, k)
      real(knd), intent(out) :: g(3)
      integer, intent(in) :: i, j, k
      g(1) = u(i+1,j,k) - u(i-1,j,k)
      g(2) = u(i,j+1,k) - u(i,j-1,k)
      g(3) = u(i,j,k+1) - u(i,j,k-1)
    end subroutine differences
  end subroutine gradient
end module filters
"""


def test_a_filter_whose_line_procedure_takes_private_arrays_of_run_time_size_compiles_unasked(
    tmp_path,
):
    fortran = fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")
    source = tmp_path / "filters.f90"
    source.write_text(FILTERS)
    project = ResidentProject(
        sources=(source,),
        selection=Selection(("filters::filter5", "filters::gradient")),
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    row = prepared["selection"]
    # In place of the call, the line's statements work on elements of the private arrays, which get elements for
    # each iteration: the filter's three nests are entries. The gradient's call passes scalars and a private array
    # of fixed size, which the entry takes in as they stand: it stays a call.
    assert (row["entries"], row["nests"], row["rejected"]) == (2, 4, [])
    assert [
        (item["callee"], item.get("inlined")) for item in prepared["inlined"]
    ] == [("filters::filter5::line", True)]
    assert sorted(
        (item["array"], item.get("expanded"))
        for item in prepared["private_arrays"]
    ) == [
        ("act", True),
        ("tmp", True),
    ]
    text = (tmp_path / "prepared/sources/filters.f90").read_text()
    assert "call line(" not in text
    assert "call differences(g, i, j, k)" in text
