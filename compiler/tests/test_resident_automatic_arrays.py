"""
An automatic array that a loop of a selected routine uses lives from one call
to the next.
"""

import re
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.helpers import (
    prepare_helpers,
    prepare_helpers_across,
)
from compiler.resident.storage import keep_automatic_arrays
from compiler.source_analysis.named_constants import collect_integer_constants
from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import (
    check_program,
    count_events,
    prepare_sources,
    run_before_and_after,
)
from compiler.tests.source_paths import RESIDENT

COLUMNS = dedent("""\
    module columns
    implicit none
    integer, parameter :: levels = 8, twice = 2 * levels
    contains
    {prefix}subroutine diffuse(u, dz, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: u(0:n+1)
    real(8), intent(in) :: dz(0:n+1)
    {declared}
    integer :: k
    az = 1 / dz
    do k = 1, n  {marker}
      u(k) = u(k) + az(k) * (u(k+1) - 2 * u(k) + u(k-1))
    end do
    end subroutine
    end module
    """)


def write_columns(declared="real(8) :: az(0:n+1)", *, prefix="", marker=""):
    return COLUMNS.format(declared=declared, prefix=prefix, marker=marker)


def test_array_is_allocated_with_bounds_of_call_and_kept():
    text, records = keep_automatic_arrays(write_columns(), ["columns::diffuse"])
    assert records == [
        {"routine": "columns::diffuse", "array": "az", "line": 9}
    ]

    # It is allocated before the first statement, and anew where a call comes
    # with other bounds; what an entry keeps of the old one is released first.
    assert (
        """REAL(KIND = 8), allocatable, save :: az(:)
integer :: k
if (allocated(az)) then
  if (any(lbound(az) /= [integer :: 0]) .or. any(ubound(az) /= [integer :: n + 1])) then
    !$fort release(az)
    deallocate(az)
  end if
end if
if (.not. allocated(az)) allocate(az(0:n + 1))
az = 1 / dz
"""
        in text
    )


def test_each_array_of_declaration_is_judged_for_itself():
    declared = (
        "real(8) :: az(0:n+1), weights(levels), plane(n, 2:n), idle(n), s"
    )
    body = write_columns(declared).replace(
        "az(k) *", "az(k) * weights(1) * plane(1, 2) *"
    )
    text, records = keep_automatic_arrays(
        body, ["columns::diffuse"], collect_integer_constants([body])
    )
    assert [record["array"] for record in records] == ["az", "plane"]

    # What the loop does not name, and what has the bounds of constants, stays
    # on the stack.
    assert "REAL(KIND = 8) :: weights(levels), idle(n), s\n" in text
    assert "REAL(KIND = 8), allocatable, save :: az(:)\n" in text
    assert "REAL(KIND = 8), allocatable, save :: plane(:, :)\n" in text
    assert (
        "if (any(lbound(plane) /= [integer :: 1, 2]) .or. any(ubound(plane) /= [integer :: n, n])) then\n"
        in text
    )
    assert "if (.not. allocated(plane)) allocate(plane(1:n, 2:n))\n" in text


@pytest.mark.parametrize(
    "changes",
    [
        # The bounds are constants, and the declaration keeps the array private.
        {"declared": "real(8) :: az(0:levels+1)"},
        {"declared": "real(8), dimension(0:levels+1) :: az"},
        {"declared": "real(8), dimension(0:n+1) :: az(0:levels+1)"},
        {"declared": "real(8), dimension(0:twice/2+1) :: az"},
        {
            "declared": "integer, parameter :: rows = 3 * (levels - 1)\n"
            "real(8), dimension(0:rows) :: az"
        },
        # No automatic array.
        {"declared": "real(8), allocatable :: az(:)"},
        {"declared": "real(8), dimension(:), allocatable :: az"},
        # No REAL array.
        {"declared": "integer :: az(0:n+1)"},
        # Each iteration has its own.
        {"marker": "!$fort private(k, az)"},
        {
            "declared": "real(8), dimension(0:n+1) :: az",
            "marker": "!$fort private(k, az)",
        },
        # Each call needs its own.
        {"prefix": "recursive "},
        {"prefix": "pure "},
    ],
)
def test_array_that_is_not_one_calls_own_storage_of_real_values_stays(
    changes,
):
    source = write_columns(**changes)
    constants = collect_integer_constants([source])
    assert keep_automatic_arrays(source, ["columns::diffuse"], constants) == (
        source,
        [],
    )


# Calls `scale` with the bounds of the call before, and with others.
CALLS = dedent("""\
    program calls
    use scaling
    implicit none
    integer, parameter :: sizes(5) = [4, 4, 2, 6, 6]
    real(8) :: a(6, 3)
    integer :: call
    a = 1
    do call = 1, size(sizes)
      call scale(a(:sizes(call), :), sizes(call), int(sizes(call), 8))
      print *, a
    end do
    end program
    """)


# Loops of `scale` fill and read the declared array `w`.
SCALING = dedent("""\
    module scaling
    implicit none
    integer, parameter :: long = 8
    contains
    subroutine scale(a, n, n8)
    integer, intent(in) :: n
    integer(long), intent(in) :: n8
    real(8), intent(inout) :: a(:,:)
    {declared}
    integer :: i
    do i = 1, n
      w(i, 1) = 2 * a(i, 1)
      {also}
    end do
    do i = 1, n
      a(i, 1) = a(i, 1) + w(i, 1)
    end do
    end subroutine
    end module
    """)


def write_scaling(declared, *, also=""):
    return SCALING.format(declared=declared, also=also)


def check_kept(tmp_path, source, arrays):
    """`scale` keeps the arrays, and its results stay."""
    text, records = keep_automatic_arrays(source, ["scaling::scale"])
    assert [record["array"] for record in records] == arrays

    before, after = run_before_and_after(tmp_path, source, CALLS, text)
    assert before == after


COLON_BOUNDS = "size(a(:, 1)) - n:2 * n, size(a(1, :))"

# The bounds of `w` with those that it is allocated with, or None where it stays
# since they are literals.
BOUNDS = {
    "n, 1": "1:n, 1:1",
    # Elements of an array constructor without a type need one kind.
    "0:n, 1_long:n8": "0:n, 1_long:n8",
    # A colon that stands for a whole dimension separates no bounds.
    COLON_BOUNDS: "SIZE(a(:, 1)) - n:2 * n, 1:SIZE(a(1, :))",
    "max(6, 2), 1": "1:MAX(6, 2), 1:1",
    "6, 1": None,
}

# Where the bounds of `w` stand.
PLACES = {
    "name": "{dtype} :: w({bounds})",
    "attribute": "{dtype}, dimension({bounds}) :: w",
    # Bounds after the name win.
    "both": "{dtype}, dimension(3) :: w({bounds})",
}

# What stands after `w`.
# The size of what stays on the stack is read before the routine could allocate
# `w`.
OTHERS = {"none": "", "idle": ", idle(3)", "sized": ", other(size(w))"}


class DeclarationCase(NamedTuple):
    dtype: str
    place: str
    bounds: str
    other: str

    def write(self):
        declared = PLACES[self.place].format(**self._asdict())
        return declared + OTHERS[self.other]

    def find_allocated_shape(self):
        return None if self.other == "sized" else BOUNDS[self.bounds]


# Those that failed before: only a type spec with REAL counted, the bounds were
# read as text after the name alone, and an array was allocated whatever needs
# it.
FAILED_DECLARATIONS = [
    DeclarationCase("real(8)", "attribute", "n, 1", "none"),
    DeclarationCase("double precision", "name", "n, 1", "none"),
    DeclarationCase("real(8)", "name", "0:n, 1_long:n8", "none"),
    DeclarationCase("real(8)", "name", COLON_BOUNDS, "none"),
    DeclarationCase("real(8)", "name", "n, 1", "sized"),
]

DECLARATIONS = PairwiseCases(
    valid=(
        DeclarationCase(*values)
        for values in product(
            ("real(8)", "double precision"), PLACES, BOUNDS, OTHERS
        )
    ),
    defaults=[
        *FAILED_DECLARATIONS,
        DeclarationCase("real(8)", "attribute", "6, 1", "sized"),
        DeclarationCase("real(8)", "attribute", COLON_BOUNDS, "idle"),
        DeclarationCase("real(8)", "both", "n, 1", "idle"),
        DeclarationCase("real(8)", "both", "0:n, 1_long:n8", "sized"),
        DeclarationCase("real(8)", "both", "max(6, 2), 1", "idle"),
        DeclarationCase("real(8)", "name", "6, 1", "idle"),
        DeclarationCase("real(8)", "name", "max(6, 2), 1", "none"),
        DeclarationCase(
            "double precision", "attribute", "0:n, 1_long:n8", "idle"
        ),
        DeclarationCase(
            "double precision", "attribute", "max(6, 2), 1", "sized"
        ),
        DeclarationCase("double precision", "both", COLON_BOUNDS, "sized"),
        DeclarationCase("double precision", "both", "6, 1", "none"),
    ],
    exhaustive_env="FORT_TEST_AUTOMATIC_ARRAY_EXHAUSTIVE",
)


def test_declarations_cover_pairs():
    DECLARATIONS.assert_coverage(required=FAILED_DECLARATIONS)


@pytest.mark.parametrize("case", DECLARATIONS.select(), ids="-".join)
def test_array_is_kept_with_bounds_of_any_declaration(tmp_path, case):
    source = write_scaling(case.write())
    text, records = keep_automatic_arrays(source, ["scaling::scale"])
    shape = case.find_allocated_shape()
    if shape is None:
        assert (text, records) == (source, [])
        return

    assert [record["array"] for record in records] == ["w"]
    assert f"if (.not. allocated(w)) allocate(w({shape}))\n" in text

    before, after = run_before_and_after(tmp_path, source, CALLS, text)
    assert before == after


@pytest.mark.parametrize(
    "declared",
    [
        "real(8) :: w(n, 1)\nreal(8), dimension(size(w)) :: other",
        "real(8) :: w(n, 1)\ninteger :: other(size(w))",
        "real(8) :: w(n, 1)\ncharacter(len=size(w)) :: other",
        "real(8) :: w(n, 1)\ncharacter :: other*(size(w))",
        # The bounds are constant: the array may have storage or values that
        # no allocatable array has.
        "real(8) :: w(max(6, 2), 1)\ncommon /shared/ w",
        "real(8) :: w(max(6, 2), 1)\ndata w /6 * 0/",
    ],
)
def test_array_that_other_specifications_need_stays(declared):
    source = write_scaling(declared)
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


# What `scale` sees under the names of intrinsic functions that ask an array for
# no more than its type or rank.
OWN_MEANINGS = [
    "integer, parameter :: rank(8) = 8\ncontains\n",
    dedent("""\
        contains
        pure integer function rank(k)
        integer, intent(in) :: k
        rank = 2 * k
        end function
        """),
]


@pytest.mark.parametrize("own", OWN_MEANINGS, ids=["constant", "function"])
def test_array_that_own_function_or_constant_needs_stays(own):
    source = write_scaling(
        "real(8) :: w(n, 1)\ninteger :: other(rank(size(w)))"
    ).replace("contains\n", own, 1)
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


# Declarations of `w` with constant bounds that FTC cannot evaluate.
CONSTANT_SIZES = [
    "real(8), dimension(max(8, 2), 1) :: w",
    "integer rows\nparameter (rows = 8)\nreal(8) :: w(rows, 1)",
    "enum, bind(c)\nenumerator :: rows = 8\nend enum\nreal(8) :: w(rows, 1)",
    "integer, parameter :: rows(8) = 1\nreal(8) :: w(size(rows), 1)",
]


@pytest.mark.parametrize("declared", CONSTANT_SIZES)
@pytest.mark.parametrize(
    ("beside", "also"),
    [
        # Each of these may need a constant.
        ("\ntype :: row\nreal(8) :: v(size(w))\nend type", ""),
        ("", "select case (n); case (size(w)); a(1, 2) = 2; end select"),
        (
            "",
            "block; integer, parameter :: k = size(w); a(1, 2) = k; end block",
        ),
        ("", "block; real(8), save :: b(ubound(w, 1)); b = 2; end block"),
        (
            "",
            "block; real(8) :: b(6) = [real(8) :: shape(w), 1, 2, 3, 4]; end block",
        ),
        ("", "a(1, 2) = sum([real(size(w)) :: 1, 2])"),
        (
            "\nclass(*), allocatable :: any",
            "allocate(real(size(w)) :: any); deallocate(any)",
        ),
        ("", "a(1, 2) = size([character(kind=size(w) / 2) :: 'a'])"),
        (
            dedent("""
                type :: grid(precision)
                integer, kind :: precision
                real(precision) :: v
                end type
                class(*), allocatable :: any"""),
            "allocate(grid(size(w)) :: any); deallocate(any)",
        ),
    ],
)
def test_array_whose_size_may_have_to_be_constant_stays(declared, beside, also):
    source = write_scaling(declared + beside, also=also)
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


@pytest.mark.parametrize("declared", CONSTANT_SIZES)
def test_array_of_constant_size_is_kept_where_any_size_serves(declared):
    source = write_scaling(declared, also="a(i, 2) = size(w)")
    _, records = keep_automatic_arrays(source, ["scaling::scale"])
    assert [record["array"] for record in records] == ["w"]


@pytest.mark.parametrize("declared", CONSTANT_SIZES)
@pytest.mark.parametrize(
    ("beside", "also"),
    [
        # Each of these asks for the size of another array `w`.
        (
            dedent("""
                interface
                  subroutine weigh(w, v)
                    real(8) :: w(:), v(size(w))
                  end subroutine
                end interface"""),
            "",
        ),
        ("", "block; real(8) :: w(2), v(size(w)); v = 2; end block"),
        ("", "call fill(a(:, 2))"),
    ],
    ids=["interface", "block", "internal"],
)
def test_size_of_other_array_with_name_leaves_array_kept(
    tmp_path, declared, beside, also
):
    source = write_scaling(declared + beside, also=also).replace(
        "end subroutine\nend module",
        dedent("""\
            contains
            subroutine fill(w)
            real(8), intent(inout) :: w(:)
            real(8) :: v(size(w))
            v = 2
            w = v
            end subroutine
            end subroutine
            end module"""),
    )
    check_kept(tmp_path, source, ["w"])


def test_constant_of_interface_body_leaves_array_kept(tmp_path):
    # The bound `n` is a dummy argument, so any place may ask for the size.
    source = write_scaling(
        dedent("""\
            real(8) :: w(n, 1)
            interface
              subroutine weigh(v)
                integer n
                parameter (n = 2)
                real(8) :: v(n)
              end subroutine
            end interface"""),
        also="block; real(8) :: v(size(w)); v = 2; end block",
    )
    check_kept(tmp_path, source, ["w"])


def test_array_that_staying_array_needs_stays():
    # `sized` stays for `other`, and then `w` for `sized`.
    source = write_scaling(
        "real(8) :: w(n, 1), sized(size(w))\ninteger :: other(size(sized))",
        also="sized(i) = 1",
    )
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


@pytest.mark.parametrize(
    "declared",
    [
        # What an array's type gives needs no allocated array.
        "real(8) :: w(n, 1)\nreal(kind(w)) :: other",
        "real(8) :: w(n, 1), other(kind(w))",
        "real(8) :: w(n, 1)\ninteger :: other(rank(w))",
        "real(8) :: w(n, 1)\nreal(8), parameter :: other = epsilon(w)",
        "real(8) :: w(n, 1)\nreal(w%kind) :: other(kind(w(1:1, 1)))",
        "real(8) :: w(n, 1)\nreal(w(1:1, 1)%kind) :: other",
        # A component with the name of the routine is no call of it.
        "real(8) :: w(n, 1)\n"
        "type :: view\n"
        "real(8), pointer :: scale(:) => null()\n"
        "end type",
        # Keywords of arguments and components are no arrays.
        "real(8) :: w(n, 1)\ninteger :: other(count_rows(w=n))",
        "real(8) :: w(n, 1)\ntype(weight) :: other = weight(w=1)",
    ],
)
def test_specifications_that_need_no_allocation_leave_array_kept(
    tmp_path, declared
):
    source = write_scaling(declared).replace(
        "contains\n",
        dedent("""\
            type :: weight
              integer :: w
            end type
            contains
            pure integer function count_rows(w)
            integer, intent(in) :: w
            count_rows = w
            end function
            """),
        1,
    )
    check_kept(tmp_path, source, ["w"])


def test_array_is_not_saved_twice(tmp_path):
    source = write_scaling("save\nreal(8), dimension(n, 1) :: w")
    text, _ = keep_automatic_arrays(source, ["scaling::scale"])
    assert "REAL(KIND = 8), allocatable :: w(:, :)\n" in text

    before, after = run_before_and_after(tmp_path, source, CALLS, text)
    assert before == after


def test_array_sized_by_kept_array_is_kept_after_it(tmp_path):
    source = write_scaling(
        "real(8) :: w(n, 1), sized(size(w))",
        also="sized(i) = 1; a(i, 2) = size(sized)",
    )
    check_kept(tmp_path, source, ["w", "sized"])


def test_names_of_other_scopes_need_no_array():
    # A component, a dummy argument of another routine and the name that a
    # module gives what the routine calls `width` are not the routine's `w`.
    declared = dedent("""\
        type :: weights
          real(8) :: w(3)
        end type
        interface
          subroutine weigh(w)
            real(8) :: w(*)
          end subroutine
        end interface
        real(8) :: w(n, 1)""")
    source = write_scaling(declared).replace(
        "integer, intent(in) :: n\n",
        "use sizes, only: width => w\ninteger, intent(in) :: n\n",
    )
    _, records = keep_automatic_arrays(source, ["scaling::scale"])
    assert [record["array"] for record in records] == ["w"]


@pytest.mark.parametrize(
    "call",
    [
        "if (n > 1) call scale(a, n - 1, n8)",
        # Another routine may call back what it gets.
        "call apply(scale)",
        "block; integer :: k; call scale(a, k, n8); end block",
    ],
)
def test_arrays_of_routine_that_calls_itself_stay(call):
    # Fortran 2018 lets a routine do so without RECURSIVE.
    source = write_scaling("real(8) :: w(n, 1)", also=call)
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


def test_arrays_of_routine_that_its_internal_routine_calls_stay():
    # The parser puts what follows the declarations after a statement function
    # in another execution part.
    internal = dedent("""\
        contains
        subroutine again
        real(8) :: half, x
        half(x) = x / 2
        integer :: k
        k = 1
        call scale(a, k, n8)
        end subroutine
        end subroutine
        """)
    source = write_scaling("real(8) :: w(n, 1)").replace(
        "end subroutine\n", internal
    )
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


@pytest.mark.parametrize(
    "associated",
    [
        "procedure(scaled), pointer :: again => scale",
        dedent("""\
            type :: hook
            procedure(scaled), pointer, nopass :: again => scale
            end type
            type(hook) :: hooked"""),
        "type(hooks) :: hooked = hooks(scale)",
        "type(hooks) :: hooked = hooks(again=scale)",
        "type(hooks) :: hooked\ndata hooked /hooks(scale)/",
        "interface again\nmodule procedure scale\nend interface",
        dedent("""\
            type :: hook
            contains
            procedure, nopass :: again => scale
            end type
            type(hook) :: hooked"""),
        dedent("""\
            type :: hook
            contains
            procedure, nopass :: scale
            end type
            type(hook) :: hooked"""),
    ],
)
@pytest.mark.parametrize("place", ["routine", "internal"])
def test_arrays_of_routine_that_gives_itself_another_name_stay(
    associated, place
):
    # Each `associated` lets the routine call itself by another name, such as
    # `again` or `hooked%scale`.
    in_routine, in_internal = (
        (associated, "") if place == "routine" else ("", associated)
    )
    internal = dedent("""\
        contains
        subroutine twice
        {declared}
        end subroutine
        end subroutine
        """)
    source = (
        write_scaling(f"real(8) :: w(n, 1)\n{in_routine}")
        .replace(
            "contains\n",
            dedent("""\
                type :: hooks
                  procedure(scaled), pointer, nopass :: again
                end type
                contains
                """),
            1,
        )
        .replace("end subroutine\n", internal.format(declared=in_internal))
    )
    assert keep_automatic_arrays(source, ["scaling::scale"]) == (source, [])


# `total` calls itself, and each call needs its own `w`.
TOTALS = dedent("""\
    module totals
    implicit none
    integer :: n = 3
    contains
    function total({dummy}) result(sum_of)
    {declared}
    real(8) :: sum_of
    real(8), dimension(n) :: w
    integer :: i
    do i = 1, n
      w(i) = n
    end do
    sum_of = 0
    n = n - 1
    if (n > 0) sum_of = total({actual})
    do i = 1, size(w)
      sum_of = sum_of + w(i)
    end do
    end function
    end module
    """)


@pytest.mark.parametrize(
    ("declared", "dummy", "actual"),
    [("", "", ""), ("integer, intent(in) :: q", "q", "q + 1")],
)
def test_arrays_of_function_that_calls_itself_stay(declared, dummy, actual):
    source = TOTALS.format(declared=declared, dummy=dummy, actual=actual)
    assert keep_automatic_arrays(source, ["totals::total"]) == (source, [])


def test_arrays_of_external_function_named_like_intrinsic_that_calls_itself_stay():
    source = dedent("""\
        function scale(x, n) result(r)
        integer :: n, i
        real :: x, r, w(n)
        do i = 1, n
          w(i) = x
        end do
        r = w(n)
        if (n > 1) r = r + scale(x, n - 1)
        end function
        """)
    assert keep_automatic_arrays(source, ["*"]) == (source, [])

    # Without the call the array is kept.
    alone = source.replace(" + scale(x, n - 1)", "")
    _, records = keep_automatic_arrays(alone, ["*"])
    assert [record["array"] for record in records] == ["w"]


@pytest.mark.parametrize(
    "other",
    [
        # Keywords of an argument and of a component.
        "a(1, 2) = count_rows(scale=2)",
        "a(1, 2) = size([weight(scale=2)])",
        # A pointer component.
        "block; type(view) :: b(2); b(1)%scale => null(); end block",
        "block; type(view), target :: b; b%scale(1:1) => b%room; end block",
        # Names of a BLOCK construct and of an internal routine.
        "block; integer :: scale; scale = 2; a(1, 2) = scale; end block",
        "call twice(a(1, 2))",
    ],
)
def test_other_meaning_of_routine_name_is_no_call(tmp_path, other):
    source = (
        write_scaling("real(8) :: w(n, 1)", also=other)
        .replace(
            "contains\n",
            dedent("""\
                type :: weight
                  integer :: scale
                end type
                type :: view
                  real(8) :: room(1)
                  real(8), pointer :: scale(:)
                end type
                contains
                pure integer function count_rows(scale)
                integer, intent(in) :: scale
                count_rows = scale
                end function
                """),
            1,
        )
        .replace(
            "end subroutine\n",
            dedent("""\
                contains
                subroutine twice(x)
                real(8), intent(inout) :: x
                integer :: scale
                scale = 2
                x = scale * x
                end subroutine
                end subroutine
                """),
        )
    )
    check_kept(tmp_path, source, ["w"])


@pytest.mark.parametrize(
    ("attributed", "named"),
    [
        ("real(8), dimension(n, 2:n) :: plane", "real(8) :: plane(n, 2:n)"),
        (
            "real(8), asynchronous, dimension(0:n+1) :: az",
            "real(8), asynchronous :: az(0:n+1)",
        ),
    ],
)
def test_dimension_attribute_gives_bounds_like_name(attributed, named):
    used = "plane(1, 2)" if "plane" in named else "az(k)"

    def keep(declared):
        source = write_columns(declared).replace("+ az(k)", f"+ {used}")
        return keep_automatic_arrays(source, ["columns::diffuse"])

    text, records = keep(attributed)
    assert (text, records) == keep(named)
    assert len(records) == 1


@pytest.mark.parametrize(
    "declared",
    [
        "double precision :: az(0:n+1)",
        "DoublePrecision, dimension(0:n+1) :: az",
    ],
)
def test_double_precision_array_is_kept_like_real(declared):
    text, records = keep_automatic_arrays(
        write_columns(declared), ["columns::diffuse"]
    )
    assert [record["array"] for record in records] == ["az"]
    assert "DOUBLE PRECISION, allocatable, save :: az(:)\n" in text


def test_dimension_attribute_leaves_arrays_of_caller():
    source = dedent("""\
        module m
        contains
        function f(a, n) result(r)
        integer :: n, i
        real, dimension(n) :: a, r
        do i = 1, n
          r(i) = a(i)
        end do
        end function
        end module
        """)
    assert keep_automatic_arrays(source, ["m::f"]) == (source, [])


# Another module's `n` is a constant; that of `diffuse` is its dummy argument.
SIZES = dedent("""\
    module sizes
    integer, parameter :: n = 8
    end module
    """)


def test_bound_names_constant_only_where_routine_sees_one():
    source = SIZES + write_columns()
    text, records = keep_automatic_arrays(
        source, ["columns::diffuse"], collect_integer_constants([source])
    )
    assert [record["array"] for record in records] == ["az"]


def test_unselected_routine_keeps_its_arrays():
    assert keep_automatic_arrays(write_columns(), ["columns::other"]) == (
        write_columns(),
        [],
    )
    assert keep_automatic_arrays(write_columns(), ["*::diffuse"])[1] != []


# A limited advection step: an automatic array, a function that is left an
# optional argument out of, a minimum of three values and a default LOGICAL
# mask.
TRANSPORT = RESIDENT / "transport/transport.f90"


def test_step_with_automatic_array_shorter_reference_and_mask_becomes_entries(
    tmp_path,
):
    prepared, texts = prepare_sources(
        tmp_path,
        (TRANSPORT,),
        ("transport::advect", "transport::take"),
        minimum_nests=3,
    )
    summary = prepared["selection"]
    assert summary["rejected"] == []
    assert [
        (record["routine"], record["array"]) for record in prepared["automatic"]
    ] == [("transport::advect", "az")]
    assert [
        record["version"]
        for record in prepared["helpers"]
        if "version" in record
    ] == ["limited_fort_1"]

    # The statement that fills the kept array is a nest too: the array has the
    # shape of its declaration.
    assert [
        record.get("lowered") for record in prepared["array_statements"]
    ] == [True]
    text = texts["transport.f90"]

    # The kept array is released where the bounds of a call differ, as a
    # statement of the domain.
    assert re.search(
        r"if \(any\(lbound\(az\) /= \[integer :: 0\]\)[^\n]*\n\s*block\n(?:[^\n]*\n){2}\s*call resident%release\(az\)",
        text,
    )

    # The mask is bound as the words a default LOGICAL is stored in, and an
    # entry reads a word for what it says.
    assert re.search(r"resident%bind_logical32\(open_face\b", text)
    entries = [
        (Path(entry) / "shared_entry.cu").read_text()
        for entry in prepared["entries"]
    ]
    masked = [entry for entry in entries if "open_face" in entry]
    (masked,) = (entry for entry in entries if "open_face" in entry)
    assert re.search(r"if \(\(\w*open_face\[.*\] != 0\)\) \{", masked)

    # The smallest of three values is taken two at a time, in the order they are
    # written in.
    assert (
        "numeric::minimum(::generated_kernels::numeric::minimum((2 * ::fabs("
        in masked
    )


def test_function_result_stays_and_product_in_bound_is_no_assumed_size():
    source = dedent("""\
        module m
        contains
        function f(a, n) result(r)
        integer :: n, i
        real :: a(n), r(n)
        do i = 1, n
          r(i) = a(i)
        end do
        end function
        subroutine s(a, n)
        integer :: n, i
        real :: a(n), w(2*n), v(1:2*n)
        do i = 1, n
          w(i) = a(i)
          v(i) = a(i)
        end do
        end subroutine
        end module
        """)
    text, records = keep_automatic_arrays(source, ["m::f", "m::s"])

    # The result is the caller's; w(2*n) is as automatic as v(1:2*n).
    assert [(record["routine"], record["array"]) for record in records] == [
        ("m::s", "w"),
        ("m::s", "v"),
    ]
    assert "real :: a(n), r(n)" in text


# Each iteration of `add` needs its own `w`.
SUMS = dedent("""\
    module sizes
    integer, parameter :: half = 2
    end module
    module sums
    use sizes, only: quarter => half
    implicit none
    contains
    subroutine add(a, n)
    use iso_fortran_env, only: int32
    integer, intent(in) :: n
    integer, parameter :: terms = 2 * quarter
    integer, parameter :: bytes = kind(1.0d0)
    real(8), contiguous, intent(inout) :: a(:,:)
    {declared}
    integer :: i
    do i = 1, n
      w(1) = a(i,1)
      w(2) = a(i,2)
      a(i,3) = w(1) + w(2)
    end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "declared",
    [
        "real(8), dimension(terms) :: w",
        "real(8), dimension(3) :: w(terms)",
        "double precision :: w(terms)",
        "real(8) :: w(quarter)",
        "REAL(8) :: W(QUARTER)",
        "real(8), dimension(0:quarter + 1) :: w",
        "real(8) :: w(0:quarter + 1)",
        "real(8), dimension(bytes) :: w",
        "real(8), dimension(int32) :: w",
    ],
)
def test_array_with_constant_bounds_stays_private(tmp_path, declared):
    prepared, _ = prepare_sources(
        tmp_path,
        {"sums.f90": SUMS.format(declared=declared)},
        ("sums::add",),
        minimum_nests=1,
    )
    assert prepared["automatic"] == []
    assert prepared["selection"]["rejected"] == []


def test_large_array_of_constant_size_is_kept_inside_one_iteration(tmp_path):
    # A private array cannot have as many elements as `flux`.
    source = dedent("""\
        module columns
        implicit none
        integer, parameter :: rows = 16, layers = 26, faces = layers + 1
        contains
        subroutine step(q, n, m)
        integer, intent(in) :: n, m
        real(8), contiguous, intent(inout) :: q(:,:,:)
        real(8) :: flux(rows, faces)
        integer :: i, k, l
        do l = 1, m
          do k = 1, faces
            do i = 1, n
              flux(i,k) = 2*q(i,k,l)
            end do
          end do
          do k = 1, layers
            do i = 1, n
              q(i,k,l) = q(i,k,l) + flux(i,k+1) - flux(i,k)
            end do
          end do
        end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"columns.f90": source}, ("columns::step",), minimum_nests=2
    )
    check_one_entry(prepared, "columns::step", "flux")


# Two routines whose loops fill and read an automatic array with a DIMENSION
# attribute, and a program that calls the first.
STEP = RESIDENT / "automatic_arrays/step.f90"
SETTLING = RESIDENT / "automatic_arrays/settling.f90"
STEPPING = RESIDENT / "automatic_arrays/stepping.f90"


def check_one_entry(prepared, routine, array):
    """The routine's nests are one entry, and the array is kept once."""
    assert [
        (record["routine"], record["array"]) for record in prepared["automatic"]
    ] == [(routine, array)]
    assert prepared["selection"]["rejected"] == []
    assert len(prepared["entries"]) == 1


@pytest.mark.parametrize(
    "declared",
    [
        # No private array can have these bounds.
        "real(8), dimension(max(41, 2)) :: f",
        # These it could have, but not in loops that run to `n`.
        "real(8) :: f(5 * kind(1.0d0) + 1)",
        "integer, parameter :: rows = 40 + 1\nreal(8) :: f(rows)",
        "integer, parameter :: rows = 7**2\nreal(8) :: f(rows)",
        "integer, parameter :: rows = 41_8\nreal(8) :: f(rows)",
        "integer rows\nparameter (rows = 41)\nreal(8) :: f(rows)",
    ],
)
def test_array_of_constant_size_that_loops_share_is_kept(tmp_path, declared):
    source = STEP.read_text().replace("real(8), dimension(n) :: f", declared)
    prepared, _ = prepare_sources(
        tmp_path, {"step.f90": source}, ("steps::step",), minimum_nests=2
    )
    check_one_entry(prepared, "steps::step", "f")


def test_names_share_dimension_attribute_or_have_own_bounds(tmp_path):
    source = (
        STEP.read_text()
        .replace("dimension(n) :: f\n", "dimension(n) :: f, g(m), idle\n")
        .replace("do l = 1, m\n", "do l = 1, m\n  g(l) = l\n")
        .replace("f(k) = 2*", "f(k) = g(l)*")
    )
    text, records = keep_automatic_arrays(source, ["steps::step"])
    assert [record["array"] for record in records] == ["f", "g"]
    assert "if (.not. allocated(f)) allocate(f(1:n))\n" in text
    assert "if (.not. allocated(g)) allocate(g(1:m))\n" in text
    assert (
        """REAL(KIND = 8), allocatable, save :: f(:)
REAL(KIND = 8), allocatable, save :: g(:)
REAL(KIND = 8), DIMENSION(n) :: idle
"""
        in text
    )

    before, after = run_before_and_after(tmp_path, source, STEPPING, text)
    assert before == after


@pytest.mark.parametrize(
    ("declared", "allocated"),
    [
        ("real(8), dimension(n) :: f", "f(1:n)"),
        ("real(8), dimension(0:n) :: f", "f(0:n)"),
        ("real(8), dimension(3) :: f(n)", "f(1:n)"),
        ("real(8) :: f(n)", "f(1:n)"),
        ("double precision, dimension(n) :: f", "f(1:n)"),
    ],
)
def test_loops_through_array_become_one_entry(tmp_path, declared, allocated):
    source = STEP.read_text().replace("real(8), dimension(n) :: f", declared)
    assert declared in source
    prepared, texts = prepare_sources(
        tmp_path, {"step.f90": source}, ("steps::step",), minimum_nests=2
    )
    check_one_entry(prepared, "steps::step", "f")
    text = texts["step.f90"]
    assert ", ALLOCATABLE, SAVE, TARGET :: f(:)\n" in text
    assert f"allocate({allocated})\n" in text


def test_loops_through_array_of_three_dimensions_become_one_entry(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path, (SETTLING,), ("settling::settle",), minimum_nests=2
    )
    check_one_entry(prepared, "settling::settle", "flux")
    text = texts["settling.f90"]
    assert (
        "REAL(KIND = 8), ALLOCATABLE, SAVE, TARGET :: flux(:, :, :)\n" in text
    )
    assert "allocate(flux(1:nx, 1:ny, 1:nz))\n" in text


# `step` calls `advance` with its optional argument and without.
# What follows `opening` may belong to an internal routine of `advance`.
FORCED = dedent("""\
    module steps
    implicit none
    real(8) :: gains(41,3) = 0.5d0
    contains
    subroutine step(s, n, m)
    integer, intent(in) :: n, m
    real(8), contiguous, intent(inout) :: s(:,:)
    call advance(s, n, m)
    call advance(s, n, m, gains)
    end subroutine
    subroutine advance(s, n, m, src)
    integer, intent(in) :: n, m
    real(8), contiguous, intent(inout) :: s(:,:)
    real(8), contiguous, intent(in), optional :: src(:,:)
    {declared}
    integer :: k, l
    do l = 1, m
      do k = 1, n
        s(k,l) = 0.5d0*s(k,l)
        if (present(src)) s(k,l) = s(k,l) + src(k,l)
      end do
    end do
    {opening}
    f = s(2:n+1,1)
    do l = 1, m
      do k = 1, n
        s(k,l) = s(k,l) + f(k)
      end do
    end do
    end subroutine
    {closing}
    end module
    """)


def keep_arrays(text):
    """
    Keep the automatic arrays of the module `steps`.

    Return the text and the `(routine, array)` pairs of the kept arrays.
    """
    text, records = keep_automatic_arrays(text, ["steps::*"])
    return text, {(record["routine"], record["array"]) for record in records}


def write_forced(declared, *, internal):
    """
    Write the source with `f` declared as `declared`: by `advance`, or by its
    `internal` routine.
    """
    if not internal:
        return FORCED.format(declared=declared, opening="", closing="")

    opening = dedent(f"""\
        call spread()
        contains
        subroutine spread()
        {declared}
        integer :: k, l
        """)
    return FORCED.format(
        declared="",
        opening=opening,
        closing="end subroutine",
    )


# The forms of an automatic array that both tests below keep.
FORCED_FORMS = [
    "real(8), dimension(n) :: f",
    "double precision :: f(n)",
    "real(8) :: f(n)",
]


@pytest.mark.parametrize("declared", FORCED_FORMS)
def test_pruned_copy_has_kept_arrays_of_its_own_internal_routines(
    tmp_path, declared
):
    source = write_forced(declared, internal=True)
    prepared, texts = prepare_sources(
        tmp_path / "project",
        {"steps.f90": source},
        ("steps::*",),
        minimum_nests=5,
    )

    # Only the nest that asks for `src` stays, and only in the routine itself.
    # All others become entries, also the one of the statement that fills `f`:
    # the kept array has the shape of its declaration.
    summary = prepared["selection"]
    assert (summary["entries"], summary["nests"]) == (3, 5)
    assert [
        (item["routine"], item["reason"]) for item in summary["rejected"]
    ] == [
        (
            "steps::advance",
            "inline capture association is uncertain: argument::src",
        )
    ]
    assert "subroutine advance_fort_1(s, n, m)" in texts["steps.f90"].lower()

    # The bounds change between calls of the routine and of the copy.
    text, kept = keep_arrays(source)
    text, _ = prepare_helpers(text, ["steps::*"], kept=kept)
    assert "advance_fort_1" in text
    before, after = run_before_and_after(tmp_path, source, STEPPING, text)
    assert before == after


@pytest.mark.parametrize("declared", FORCED_FORMS)
def test_routine_with_kept_array_gets_no_pruned_copy(tmp_path, declared):
    prepared, _ = prepare_sources(
        tmp_path,
        {"steps.f90": write_forced(declared, internal=False)},
        ("steps::*",),
    )
    (record,) = [item for item in prepared["helpers"] if "callee" in item]
    assert record["reason"] == "steps::advance keeps values between calls"

    # The nest that asks for `src` stays, and those of `f` become entries.
    summary = prepared["selection"]
    assert [item["routine"] for item in summary["rejected"]] == [
        "steps::advance"
    ]
    assert summary["nests"] == 2


# `step` hands its automatic array `w` to an optional argument of `add`, which
# another source or the same module holds.
ADD = dedent("""\
    subroutine add(u, n, source, factor)
    integer, intent(in) :: n
    real(8), intent(inout) :: u(n)
    real(8), intent(in), optional :: source(n), factor
    integer :: k
    do k = 1, n
      if (present(source)) u(k) = u(k) + source(k)
      if (present(factor)) u(k) = u(k)*factor
    end do
    end subroutine
    """)
ADDING = f"""\
module adding
implicit none
contains
{ADD}
end module
"""
HANDED = dedent("""\
    module steps
    {use}
    implicit none
    contains
    subroutine step(u, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: u(n)
    real(8) :: w(n)
    integer :: k
    do k = 1, n
      w(k) = 0.5d0*u(k)
    end do
    {call}
    end subroutine
    {add}
    end module
    """)
HANDED_MAIN = dedent("""\
    program main
    use steps
    implicit none
    integer, parameter :: sizes(4) = [9, 9, 5, 7]
    real(8) :: u(9)
    integer :: call
    u = 1
    do call = 1, size(sizes)
      call step(u, sizes(call))
      print '(es24.16)', u
    end do
    end program
    """)
CALL_ADD = "call add(u, n, source=w)"


@pytest.mark.parametrize(
    "call",
    [
        CALL_ADD,
        dedent(f"""\
            call inner()
            contains
            subroutine inner()
            {CALL_ADD}
            end subroutine"""),
        f"block; {CALL_ADD}; end block",
    ],
    ids=["routine", "internal", "block"],
)
@pytest.mark.parametrize("sources", ["one", "two"])
def test_kept_array_that_call_gives_is_present(tmp_path, call, sources):
    files = (
        {"steps.f90": HANDED.format(use="", call=call, add=ADD)}
        if sources == "one"
        else {
            "adding.f90": ADDING,
            "steps.f90": HANDED.format(use="use adding", call=call, add=""),
        }
    )
    prepared, _ = prepare_sources(
        tmp_path / "project", files, ("steps::step*",), minimum_nests=1
    )
    (record,) = [item for item in prepared["helpers"] if "callee" in item]
    assert record["version"] == "add_fort_1"
    assert "undecided" not in record

    kept_texts = {}
    kept = set()
    for name, text in files.items():
        kept_texts[name], arrays = keep_arrays(text)
        kept |= arrays
    assert kept == {("steps::step", "w")}
    copied, _ = prepare_helpers_across(kept_texts, ["steps::step*"], kept)
    before, after = run_before_and_after(
        tmp_path,
        "".join(files.values()),
        HANDED_MAIN,
        "".join(copied.values()),
    )
    assert before == after


def test_allocatable_that_hides_kept_array_may_be_absent():
    call = dedent(f"""\
        block
          real(8), allocatable :: w(:)
          {CALL_ADD}
        end block""")
    source = HANDED.format(use="", call=call, add=ADD)
    text, kept = keep_arrays(source)
    assert kept == {("steps::step", "w")}
    _, copies = prepare_helpers(text, ["steps::step"], kept=kept)
    assert [record.get("undecided") for record in copies] == [["source"]]


# A profile that the routine fills and only a loop of its internal routine
# reads.
STAGES = dedent("""\
    module stages
    implicit none
    contains
    subroutine stage(u, v, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: u(n), v(n)
    real(8) :: g(n), w(n)
    g = 1
    call advance(u)
    g = 2
    call advance(v)
    contains
    subroutine advance(x)
    real(8), intent(inout) :: x(:)
    real(8) :: w(3)
    integer :: k
    do k = 1, size(x)
      x(k) = x(k) - g(k) + w(1)
    end do
    end subroutine
    end subroutine
    end module
    """)


def test_array_used_only_by_internal_routine_loop_is_kept():
    # The loop's entry binds the array where it stands, and may read it after
    # the call that owns it has returned.
    text, records = keep_automatic_arrays(
        STAGES, ["stages::stage", "stages::stage::advance"]
    )
    assert records == [{"routine": "stages::stage", "array": "g", "line": 7}]
    assert "REAL(KIND = 8), allocatable, save :: g(:)\n" in text

    # A name that the internal routine declares for itself is not the host's
    # array.
    assert "REAL(KIND = 8) :: w(n)\n" in text


def test_array_is_released_only_where_bounds_change(tmp_path, host_builder):
    def check_storage(trace: Sequence[str]) -> None:
        # The field and the array get device storage once, and the array anew
        # where the size changes from 40 to 24 and from 24 to 32: the old
        # storage goes first.
        kinds = [
            kind
            for line in trace
            for kind in ("allocate", "retire")
            if count_events([line], kind)
        ]
        assert kinds == ["allocate"] * 2 + ["retire", "allocate"] * 2

    # Six steps launch two nests for each of three columns.
    prepared, _ = check_program(
        tmp_path,
        host_builder,
        (STEP,),
        STEPPING,
        ("steps::step",),
        launches=6 * 3 * 2,
        check_trace=check_storage,
    )
    check_one_entry(prepared, "steps::step", "f")
