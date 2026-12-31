"""
ASSOCIATE constructs in the loops of selected routines are written out as the
variables they name.
"""

from pathlib import Path
from textwrap import dedent, indent

import pytest

from compiler.resident.helpers import prepare_helpers
from compiler.source_analysis.associations import expand_associations
from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    prepare_sources,
    run_fortran_program,
    run_twins,
)

HEAD = """module lists
  implicit none
  type point
    integer :: i, k
    real(8) :: weight
    real(8) :: x(3)
  end type
  type(point), allocatable :: points(:)
  real(8), allocatable :: flux(:), a(:), b(:,:)
contains
  subroutine step(n)
    integer, intent(in) :: n
    integer :: j, m
"""
TAIL = """  end subroutine
end module
"""


def write_out_associations(body):
    return expand_associations(HEAD + body + TAIL, ["lists::step"])


@pytest.mark.parametrize(
    ("opening", "continued"), [("obj%", "tmp(i)"), ("f(", "tmp=i)")]
)
def test_associate_preserves_continued_component_and_keyword(
    opening, continued
):
    source = dedent(f"""\
        module m
        implicit none
        type pair
          real :: tmp(10), a(10)
        end type
        contains
        subroutine fill(x, a, obj)
          real :: x(:), a(10)
          type(pair) :: obj
          integer :: i
            do i = 1, 10
              associate (tmp => a)
                tmp(i) = {opening} &
                  &{continued}
              end associate
            end do
        end subroutine
        real function f(tmp)
          integer :: tmp
          f = tmp
        end function
        end module
        """)
    written, _ = expand_associations(source, ["m::fill"])
    assert f"&{continued}" in written


INNER_CALL = indent(
    dedent("""\
          do j = 1, n
            associate(p => a(m))
              associate(take => take(m))
                flux(j) = take
              end associate
              flux(j) = flux(j) + p
            end associate
          end do
        contains
          integer function take(k)
            integer, intent(inout) :: k
            k = k - 1
            take = 0
          end function
        """),
    "  ",
)

INNER_CHANGE = indent(
    dedent("""\
          m = 1
          do j = 1, n
            associate(p => a(m))
              associate(m => bump(m))
                flux(j) = m
              end associate
              p = 9
            end associate
          end do
        contains
          integer function bump(k)
            integer, intent(inout) :: k
            k = k + 1
            bump = k
          end function
        """),
    "  ",
)


@pytest.mark.parametrize(
    ("body", "expected_body", "records"),
    [
        pytest.param(
            """    do j = 1, n
      associate(p => points(j), w => a(j))
        if (p%k > 0) flux(p%i) = flux(p%i) + p%weight * w ! p stays p in a comment
        w = w + p%x(2)
      end associate
    end do
""",
            """    do j = 1, n
        if (points(j)%k > 0) flux(points(j)%i) = flux(points(j)%i) + points(j)%weight * a(j) ! p stays p in a comment
        a(j) = a(j) + points(j)%x(2)
    end do
""",
            [{"routine": "lists::step", "line": 15, "names": ["p", "w"]}],
            id="names_of_construct_in_loop_become_variables_they_stand_for",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => a(j))
        if (p > 0) print *, 'p &
          &p', p
      end associate
    end do
""",
            """    do j = 1, n
        if (a(j) > 0) print *, 'p &
          &p', a(j)
    end do
""",
            [{"routine": "lists::step", "line": 15, "names": ["p"]}],
            id="name_after_string_that_goes_on_over_lines_is_written_out",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => points(j))
        associate(c => p%x(m))
          c = c + 1
        end associate
      end associate
    end do
""",
            """    do j = 1, n
          points(j)%x(m) = points(j)%x(m) + 1
    end do
""",
            [
                {"routine": "lists::step", "line": 15, "names": ["p"]},
                {"routine": "lists::step", "line": 16, "names": ["c"]},
            ],
            id="inner_construct_is_written_out_with_names_of_outer_one",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => a(j))
        associate(p => flux(j))
          p = p + 1
        end associate
      end associate
    end do
""",
            """    do j = 1, n
          flux(j) = flux(j) + 1
    end do
""",
            [
                {"routine": "lists::step", "line": 15, "names": ["p"]},
                {"routine": "lists::step", "line": 16, "names": ["p"]},
            ],
            id="name_that_inner_construct_hides_stands_for_inner_variable",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => points(j))
        associate(p => p%x(m))
          p = 2 * p
        end associate
      end associate
    end do
""",
            """    do j = 1, n
          points(j)%x(m) = 2 * points(j)%x(m)
    end do
""",
            [
                {"routine": "lists::step", "line": 15, "names": ["p"]},
                {"routine": "lists::step", "line": 16, "names": ["p"]},
            ],
            id="inner_selector_that_names_outer_associate_name_reads_outer_one",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => a(m))
        associate(m => j)
          p = p + m
        end associate
      end associate
    end do
""",
            """    do j = 1, n
      associate(p => a(m))
          p = p + j
      end associate
    end do
""",
            [
                {
                    "routine": "lists::step",
                    "line": 15,
                    "reason": "the selector of p reads m, which an inner scope hides",
                },
                {"routine": "lists::step", "line": 16, "names": ["m"]},
            ],
            id="construct_whose_selector_reads_name_inner_one_hides_stays",
        ),
        # The selector reads the routine's ``m``, unchanged by ``m = 9``.
        pytest.param(
            """    do j = 1, n
      associate(m => a(m))
        m = 9
      end associate
    end do
""",
            """    do j = 1, n
        a(m) = 9
    end do
""",
            [{"routine": "lists::step", "line": 15, "names": ["m"]}],
            id="associate_name_changes_only_variable_it_stands_for",
        ),
        # Only ``m%k`` stands where the inner construct hides ``m``.
        pytest.param(
            """    do j = 1, n
      associate(k => a(m))
        associate(m => points(j))
          m%k = 1
        end associate
        k = 0
      end associate
    end do
""",
            """    do j = 1, n
          points(j)%k = 1
        a(m) = 0
    end do
""",
            [
                {"routine": "lists::step", "line": 15, "names": ["k"]},
                {"routine": "lists::step", "line": 16, "names": ["m"]},
            ],
            id="component_named_like_outer_associate_name_is_no_use_of_it",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => a(j))
        call report(p, p = 1, label = 'p')
      end associate
    end do
""",
            """    do j = 1, n
        call report(a(j), p = 1, label = 'p')
    end do
""",
            [{"routine": "lists::step", "line": 15, "names": ["p"]}],
            id="keyword_and_string_are_no_uses_of_name",
        ),
        pytest.param(
            """    do j = 1, n
      ! The weight of the point.
      associate(w => a(j))
        w = 2 * w
      end associate
    end do
""",
            """    do j = 1, n
      ! The weight of the point.
        a(j) = 2 * a(j)
    end do
""",
            [{"routine": "lists::step", "line": 16, "names": ["w"]}],
            id="comment_before_construct_stays_before_its_statements",
        ),
        pytest.param(
            """    do j = 1, n
      associate(p => points(j), k => m)
        p % k = k
      end associate
    end do
""",
            """    do j = 1, n
        points(j) % k = m
    end do
""",
            [{"routine": "lists::step", "line": 15, "names": ["p", "k"]}],
            id="component_after_blank_is_no_use_of_name",
        ),
        pytest.param(
            indent(
                dedent("""\
                      do j = 1, n
                        associate(p => a(j))
                          flux(j) = take(j) + p
                        end associate
                      end do
                    contains
                      integer function take(k)
                        integer, intent(in) :: k
                        take = k
                      end function
                    """),
                "  ",
            ),
            indent(
                dedent("""\
                      do j = 1, n
                          flux(j) = take(j) + a(j)
                      end do
                    contains
                      integer function take(k)
                        integer, intent(in) :: k
                        take = k
                      end function
                    """),
                "  ",
            ),
            [{"routine": "lists::step", "line": 15, "names": ["p"]}],
            id="function_that_is_handed_variable_of_loop_changes_no_subscript",
        ),
        # The inner construct's selector calls the function ``take``, which its
        # associate name hides only in its body.
        pytest.param(
            INNER_CALL,
            INNER_CALL,
            [
                {
                    "routine": "lists::step",
                    "line": 15,
                    "reason": "the construct changes m, which a selector's subscripts read",
                },
                {
                    "routine": "lists::step",
                    "line": 16,
                    "reason": "the selector of take may call a function: take(m)",
                },
            ],
            id="construct_whose_inner_selector_calls_function_it_hides_stays",
        ),
        # The inner selector hands ``bump`` the outer ``m``.
        # The inner construct's own ``m`` hides it only in the inner body.
        pytest.param(
            INNER_CHANGE,
            INNER_CHANGE,
            [
                {
                    "routine": "lists::step",
                    "line": 16,
                    "reason": "the construct changes m, which a selector's subscripts read",
                },
                {
                    "routine": "lists::step",
                    "line": 17,
                    "reason": "the selector of m may call a function: bump(m)",
                },
            ],
            id="construct_stays_where_inner_selector_changes_name_it_hides",
        ),
        # The outer construct stands outside the loop and stays: its associate
        # name is the array it stands for.
        pytest.param(
            """    associate (list => points)
    do j = 1, n
      associate (k => list(j)%k)
        k = 0
      end associate
    end do
    end associate
""",
            """    associate (list => points)
    do j = 1, n
        list(j)%k = 0
    end do
    end associate
""",
            [{"routine": "lists::step", "line": 16, "names": ["k"]}],
            id="element_of_outer_associate_name_is_written_out",
        ),
        # The array is a dummy argument of the internal routine alone.
        pytest.param(
            indent(
                dedent("""\
                      call scale(a)
                    contains
                    subroutine scale(list)
                      real(8), intent(inout) :: list(:)
                      integer :: i
                      do i = 1, size(list)
                        associate (w => list(i))
                          w = 2 * w
                        end associate
                      end do
                    end subroutine
                    """),
                "  ",
            ),
            indent(
                dedent("""\
                      call scale(a)
                    contains
                    subroutine scale(list)
                      real(8), intent(inout) :: list(:)
                      integer :: i
                      do i = 1, size(list)
                          list(i) = 2 * list(i)
                      end do
                    end subroutine
                    """),
                "  ",
            ),
            [{"routine": "lists::step", "line": 20, "names": ["w"]}],
            id="construct_of_internal_routine_reads_names_of_that_routine",
        ),
        # The EXIT needs the name of the outer construct alone.
        pytest.param(
            """    do j = 1, n
      outer: associate(p => a(j))
        inner: associate(w => flux(j))
          if (w > 0) exit outer
          p = w
        end associate inner
      end associate outer
    end do
""",
            """    do j = 1, n
      outer: associate(p => a(j))
          if (flux(j) > 0) exit outer
          p = flux(j)
      end associate outer
    end do
""",
            [
                {
                    "routine": "lists::step",
                    "line": 15,
                    "reason": "an EXIT leaves the construct",
                },
                {"routine": "lists::step", "line": 16, "names": ["w"]},
            ],
            id="construct_that_exit_names_stays",
        ),
    ],
)
def test_write_out_associations(body, expected_body, records):
    written, actual = write_out_associations(body)
    assert written == HEAD + expected_body + TAIL
    assert actual == records


@pytest.mark.parametrize("inner", ["p", "c"])
def test_construct_stays_where_inner_name_changes_what_its_selector_reads(
    inner,
):
    text, records = write_out_associations(f"""    do j = 1, n
      associate(p => a(m))
        associate({inner} => m)
          {inner} = {inner} + 1
        end associate
        p = 0
      end associate
    end do
""")
    assert (
        text
        == HEAD
        + """    do j = 1, n
      associate(p => a(m))
          m = m + 1
        p = 0
      end associate
    end do
"""
        + TAIL
    )
    assert records == [
        {
            "routine": "lists::step",
            "line": 15,
            "reason": "the construct changes m, which a selector's subscripts read",
        },
        {"routine": "lists::step", "line": 16, "names": [inner]},
    ]


# In each, a scope inside the construct gives anew the associate name, or a
# name that its selector reads.
@pytest.mark.parametrize(
    ("body", "reason"),
    [
        # A SELECT TYPE construct gives the associate name anew.
        (
            """    class(*), allocatable :: o
    do j = 1, n
      associate(p => a(j))
        select type (p => o)
        type is (real(8))
          flux(j) = p
        end select
      end associate
    end do
""",
            "an inner scope hides p",
        ),
        # So does one that selects it by its name alone.
        (
            """    class(*), allocatable :: items(:)
    do j = 1, n
      associate(p => items(j))
        select type (p)
        type is (real(8))
          flux(j) = p
        end select
      end associate
    end do
""",
            "an inner scope hides p",
        ),
        # A SELECT TYPE construct gives a name that the selector reads anew.
        (
            """    class(*), allocatable :: o
    do j = 1, n
      associate(p => a(m))
        select type (m => o)
        type is (real(8))
          flux(j) = p + m
        end select
      end associate
    end do
""",
            "the selector of p reads m, which an inner scope hides",
        ),
        # A name of a SELECT TYPE construct changes what a subscript reads.
        (
            """    class(point), allocatable :: here
    do j = 1, n
      associate(p => a(here%k))
        select type (q => here)
        class is (point)
          q%k = j
        end select
        flux(j) = p
      end associate
    end do
""",
            "the construct changes here, which a selector's subscripts read",
        ),
        # A BLOCK construct declares a variable of the associate name.
        (
            """    do j = 1, n
      associate(p => a(j))
        block
          real(8) :: p
          p = 3
          flux(j) = a(1) + p
        end block
      end associate
    end do
""",
            "an inner scope hides p",
        ),
        # A BLOCK construct declares a constant of a name the selector reads.
        (
            """    do j = 1, n
      associate(p => a(m))
        block
          integer, parameter :: m = 3
          flux(j) = p + m
        end block
      end associate
    end do
""",
            "the selector of p reads m, which an inner scope hides",
        ),
        # Or its USE statement brings one.
        (
            """    do j = 1, n
      associate(p => a(m))
        block
          use iso_fortran_env, only: m => int32
          flux(j) = p + m
        end block
      end associate
    end do
""",
            "the selector of p reads m, which an inner scope hides",
        ),
        # A DO CONCURRENT counts with an index of a name the selector reads.
        (
            """    do j = 1, n
      associate(p => a(m))
        do concurrent (m = 1:n)
          flux(m) = p
        end do
      end associate
    end do
""",
            "the selector of p reads m, which an inner scope hides",
        ),
        # So does a FORALL statement.
        (
            """    do j = 1, n
      associate(p => a(m))
        forall (m = 1:n) flux(m) = p
      end associate
    end do
""",
            "the selector of p reads m, which an inner scope hides",
        ),
        # And an implied DO in an array constructor.
        (
            """    do j = 1, n
      associate(p => a(m))
        flux(1:2) = [(p + m, m = 1, 2)]
      end associate
    end do
""",
            "the selector of p reads m, which an inner scope hides",
        ),
        # A DO CONCURRENT counts with an index of the associate name.
        (
            """    do j = 1, n
      associate(p => points(j)%k)
        do concurrent (p = 1:n)
          flux(p) = 0
        end do
      end associate
    end do
""",
            "an inner scope hides p",
        ),
    ],
)
def test_construct_whose_names_inner_scope_hides_stays(body, reason):
    text, records = write_out_associations(body)
    assert text == HEAD + body + TAIL
    assert [record.get("reason") for record in records] == [reason]


COUNTERS = dedent("""\
    module counters
      implicit none
      integer :: m = 2
    end module
    """)


# A USE statement without a list brings every public name of its module, and
# one of a module that no source holds may bring any, the associate name too.
@pytest.mark.parametrize(
    ("module", "reason"),
    [
        ("counters", "the selector of p reads m, which an inner scope hides"),
        ("extlib", "an inner scope hides p"),
    ],
)
def test_construct_whose_names_inner_use_statement_may_hide_stays(
    module, reason
):
    body = f"""    do j = 1, n
      associate(p => a(m))
        block
          use {module}
          flux(j) = p + m
        end block
      end associate
    end do
"""
    text, records = expand_associations(
        HEAD + body + TAIL, ["lists::step"], [COUNTERS]
    )
    assert text == HEAD + body + TAIL
    assert [record.get("reason") for record in records] == [reason]


# In each, a statement of a construct's body shares a line with the construct's
# ASSOCIATE or END ASSOCIATE statement.
@pytest.mark.parametrize(
    "body",
    [
        """    do j = 1, n
      associate(p => a(j)); flux(j) = p
        b(j, 1) = p
      end associate
    end do
""",
        """    do j = 1, n
      associate(p => a(j))
        associate(p => flux(j) * 2); b(j, 1) = p
        end associate
      end associate
    end do
""",
        """    do j = 1, n
      associate(p => a(j))
        associate(p => flux(j) * 2)
          b(j, 1) = p; end associate
      end associate
    end do
""",
    ],
)
def test_construct_that_shares_line_with_statement_stays(body):
    text, records = write_out_associations(body)
    assert text == HEAD + body + TAIL
    assert records[0] == {
        "routine": "lists::step",
        "line": 15,
        "reason": "another statement shares a line with an ASSOCIATE or END ASSOCIATE statement",
    }


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            """    do j = 1, n
      associate(c => b(:, j))
        c(1) = 0
      end associate
    end do
""",
            "the selector of c is no variable with scalar subscripts: b(:, j)",
        ),
        (
            """    do m = 1, n
      associate(p => points(j))
        j = j + 1
        p%k = 0
      end associate
    end do
""",
            "the construct changes j, which a selector's subscripts read",
        ),
        (
            """    do j = 1, n
      associate(w => a(j))
        deallocate(a)
      end associate
    end do
""",
            "the construct gives a other storage",
        ),
        (
            """    do j = 1, n
      associate(c => m, w => a(m))
        c = c + 1
        w = 0
      end associate
    end do
""",
            "the construct changes m, which a selector's subscripts read",
        ),
        (
            """    do m = 1, n
      associate(p => points(j))
        do j = 1, 2
          p%k = 0
        end do
      end associate
    end do
""",
            "the construct changes j, which a selector's subscripts read",
        ),
        # An implied DO in an output list counts with the routine's variable.
        (
            """    do j = 1, n
      associate(p => a(m))
        print *, (p + m, m = 1, 2)
      end associate
    end do
""",
            "the construct changes m, which a selector's subscripts read",
        ),
    ],
)
def test_construct_whose_names_could_mean_other_variables_stays(body, reason):
    text, records = write_out_associations(body)
    assert text == HEAD + body + TAIL
    assert records == [{"routine": "lists::step", "line": 15, "reason": reason}]


# In each, a statement assigns ``m`` by a specifier, or gives it other storage.
@pytest.mark.parametrize(
    "change",
    [
        "allocate(b(2, 2), stat=m)",
        "deallocate(b, stat=m)",
        "write(*, *, iostat=m) p",
        "open(newunit=m, file='flux.txt')",
        "inquire(unit=10, number=m)",
        "inquire(iolength=m) p",
        "allocate(m)",
        "m => j",
    ],
)
def test_construct_whose_specifier_or_allocation_changes_subscript_stays(
    change,
):
    body = f"""    integer, pointer :: m
    integer, target :: j
    allocate(m)
    do j = 1, n
      associate(p => a(m))
        {change}
        flux(j) = p
      end associate
    end do
"""
    text, records = expand_associations(
        HEAD.replace("    integer :: j, m\n", "") + body + TAIL,
        ["lists::step"],
    )
    assert [record.get("reason") for record in records] == [
        "the construct changes m, which a selector's subscripts read"
    ]


# A WRITE statement changes the internal file that it writes into, and a
# function may change its argument.
@pytest.mark.parametrize(
    ("selector", "change", "changed"),
    [
        ("a(len_trim(text))", "write(text, '(i1)') j", "text"),
        ("a(m)", "flux(j) = take(m)", "m"),
    ],
)
def test_construct_whose_statement_changes_what_its_subscript_reads_stays(
    selector, change, changed
):
    body = indent(
        dedent("""\
              character(8) :: text
              text = 'ab'
              do j = 1, n
                associate(p => {selector})
                  {change}
                  flux(j) = p
                end associate
              end do
            contains
              integer function take(k)
                integer, intent(inout) :: k
                k = k - 1
                take = 0
              end function
            """),
        "  ",
    ).format(selector=selector, change=change)
    text, records = write_out_associations(body)
    assert text == HEAD + body + TAIL
    assert [record.get("reason") for record in records] == [
        f"the construct changes {changed}, which a selector's subscripts read"
    ]


# An input statement changes what it reads into, and no name it only reads.
@pytest.mark.parametrize(
    ("read", "reason"),
    [
        (
            "read(text, *) m",
            "the construct changes m, which a selector's subscripts read",
        ),
        (
            "read(text, *) (flux(m), m = 1, 2)",
            "the construct changes m, which a selector's subscripts read",
        ),
        ("read(text, *) flux(m)", None),
        ("read(text, *) (flux(i), i = 1, m)", None),
    ],
)
def test_read_changes_variables_it_reads_into(read, reason):
    body = f"""    character(8) :: text
    integer :: i
    text = '1'
    do j = 1, n
      associate(p => a(m))
        {read}
        flux(j) = p
      end associate
    end do
"""
    _, records = write_out_associations(body)
    assert [record.get("reason") for record in records] == [reason]


SHARED = dedent("""\
    module shared
      implicit none
      integer :: k = 2
      integer, target :: kept = 2
      integer, pointer :: kept_alias => null()
      integer, parameter :: two = 2
      integer :: v(0:3) = [0, 10, 20, 30]
    contains
      subroutine bump()
        k = k - 1
      end subroutine
      integer function lower()
        k = k - 1
        lower = 0
      end function
    end module
    """)

SHARED_HEAD = """module m
  use shared
  implicit none
contains
  subroutine step(a, b, n)
    integer, intent(inout) :: a(2), b(2)
    integer, intent(in) :: n
    integer :: i, m
"""

SHARED_TAIL = """  end subroutine
end module
"""


# In each, something that the construct does not name changes the variable that
# the subscript reads: a call, a function, a pointer or an internal routine.
@pytest.mark.parametrize(
    ("body", "reached"),
    [
        (
            """    do i = 1, 2
      associate (p => v(k))
        a(i) = p
        call bump()
        b(i) = p
      end associate
    end do
""",
            "k",
        ),
        (
            """    do i = 1, 2
      associate (p => v(k))
        a(i) = p + lower()
        b(i) = p
      end associate
    end do
""",
            "k",
        ),
        (
            """    kept_alias => kept
    do i = 1, 2
      associate (p => v(kept))
        a(i) = p
        kept_alias = 1
        b(i) = p
      end associate
    end do
""",
            "kept",
        ),
        (
            indent(
                dedent("""\
                      m = 2
                      do i = 1, 2
                        associate (p => v(m))
                          a(i) = p
                          call lower_m()
                          b(i) = p
                        end associate
                      end do
                    contains
                      subroutine lower_m()
                        m = m - 1
                      end subroutine
                    """),
                "  ",
            ),
            "m",
        ),
    ],
)
def test_construct_whose_subscript_something_else_may_change_stays(
    body, reached
):
    text, records = expand_associations(
        SHARED_HEAD + body + SHARED_TAIL, ["m::step"], [SHARED]
    )
    assert text == SHARED_HEAD + body + SHARED_TAIL
    assert [record.get("reason") for record in records] == [
        f"a call or another name may change {reached}, which a selector's subscripts read"
    ]


# No call changes a named constant, the variable of a loop around the
# construct, a dummy argument or a variable of the routine's own.
@pytest.mark.parametrize("subscript", ["two", "i", "n", "m"])
def test_element_that_no_call_may_move_is_written_out(subscript):
    body = f"""    m = 2
    do i = 1, 2
      associate (p => v({subscript}))
        a(i) = p
        call bump()
        b(i) = p
      end associate
    end do
"""
    text, records = expand_associations(
        SHARED_HEAD + body + SHARED_TAIL, ["m::step"], [SHARED]
    )
    assert f"        b(i) = v({subscript})\n" in text
    assert [record.get("names") for record in records] == [["p"]]


def test_subscript_that_dimension_statement_shapes_is_routine_s_own():
    # ``idx`` is an array of the routine, which no call and no other name
    # changes.
    text = dedent("""\
        module m
          implicit none
        contains
          subroutine step(a)
            integer, intent(inout) :: a(4)
            integer :: idx, i
            dimension idx(2)
            idx = [3, 4]
            do i = 1, 2
              associate (p => a(idx(i)))
                p = p + 10
              end associate
            end do
          end subroutine
        end module
        """)
    written, records = expand_associations(text, ["m::step"])
    assert "        a(idx(i)) = a(idx(i)) + 10\n" in written
    assert [record.get("names") for record in records] == [["p"]]


def test_element_that_only_call_may_move_is_written_out_where_none_runs():
    body = """    do i = 1, 2
      associate (p => v(k))
        a(i) = p
        b(i) = p + 1
      end associate
    end do
"""
    text, records = expand_associations(
        SHARED_HEAD + body + SHARED_TAIL, ["m::step"], [SHARED]
    )
    assert "        b(i) = v(k) + 1\n" in text
    assert [record.get("names") for record in records] == [["p"]]


POINTERS = dedent("""\
    module pointers
      implicit none
      type holder
        integer, pointer :: q(:) => null()
      end type
      integer, target :: t1(2) = [1, 2], t2(2) = [10, 20]
      integer, pointer :: q(:) => null()
      type(holder) :: h
    contains
      subroutine repoint()
        q => t2
        h%q => t2
      end subroutine
      integer function repointed()
        q => t2
        repointed = 0
      end function
    end module
    """)

POINTERS_HEAD = """module m
  use pointers
  implicit none
contains
  subroutine step(a)
    integer, intent(inout) :: a(2)
    integer :: i
    q => t1
    h%q => t1
"""


# In each, a call points the pointer that the selector goes through elsewhere,
# while the associate name stands for an element of ``t1``.
@pytest.mark.parametrize(
    ("selector", "change"),
    [
        ("q(i)", "call repoint()"),
        ("h%q(i)", "call repoint()"),
        ("q(i)", "a(i) = repointed()"),
    ],
)
def test_construct_whose_pointer_call_may_point_elsewhere_stays(
    selector, change
):
    text = (
        POINTERS_HEAD
        + f"""    do i = 1, 2
      associate (p => {selector})
        {change}
        a(i) = a(i) + p
      end associate
    end do
"""
        + SHARED_TAIL
    )
    written, records = expand_associations(text, ["m::step"], [POINTERS])
    assert written == text
    assert [record.get("reason") for record in records] == [
        "the selector of p goes through a pointer, which a call may point elsewhere"
    ]


# In each, a statement of the construct gives ``h%q`` another target, while the
# associate name stands for an element of ``t1``.
# ``hp`` is another name of ``h``, and assigning ``g`` copies its pointer.
@pytest.mark.parametrize(
    "change", ["hp%q => t2", "nullify(hp%q)", "allocate(hp%q(2))", "h = g"]
)
def test_construct_that_may_point_its_selector_s_pointer_elsewhere_stays(
    change,
):
    text = dedent("""\
        module m
          use pointers, only: holder, t1, t2
          implicit none
        contains
          subroutine step(a)
            integer, intent(inout) :: a(2)
            type(holder), target :: h
            type(holder), pointer :: hp
            type(holder) :: g
            integer :: i
            hp => h
            g%q => t2
            do i = 1, 2
              h%q => t1
              associate (p => h%q(i))
                {change}
                a(i) = p
              end associate
            end do
          end subroutine
        end module
        """).format(change=change)
    written, records = expand_associations(text, ["m::step"], [POINTERS])
    assert written == text
    assert [record.get("reason") for record in records] == [
        "the selector of p goes through a pointer, which the construct may point elsewhere"
    ]


# An assignment to a variable of an intrinsic type gives no pointer another
# target: to ``a``, or to what ``p`` stands for.
@pytest.mark.parametrize(
    ("assignment", "written_out"),
    [("a(i) = a(i) + p", "a(i) = a(i) + q(i)"), ("p = a(i)", "q(i) = a(i)")],
)
def test_element_through_pointer_is_written_out_where_no_call_runs(
    assignment, written_out
):
    text = (
        POINTERS_HEAD
        + f"""    do i = 1, 2
      associate (p => q(i))
        {assignment}
      end associate
    end do
"""
        + SHARED_TAIL
    )
    written, records = expand_associations(text, ["m::step"], [POINTERS])
    assert f"        {written_out}\n" in written
    assert [record.get("names") for record in records] == [["p"]]


def test_parent_component_of_object_is_no_pointer():
    # ``e%holder`` is the part of ``e`` that ``holder`` declares, which no call
    # points elsewhere.
    text = dedent("""\
        module m
          use pointers
          use extended
          implicit none
        contains
          subroutine step(a)
            integer, intent(inout) :: a(2)
            integer :: i
            do i = 1, 2
              associate (p => e%holder)
                call repoint()
                a(i) = size(p%q)
              end associate
            end do
          end subroutine
        end module
        """)
    extended = dedent("""\
        module extended
          use pointers
          implicit none
          type, extends(holder) :: counted
            integer :: n = 0
          end type
          type(counted) :: e
        end module
        """)
    written, records = expand_associations(
        text, ["m::step"], [POINTERS, extended]
    )
    assert "        a(i) = size(e%holder%q)\n" in written
    assert [record.get("names") for record in records] == [["p"]]


ASSIGNED = dedent("""\
    module assigned
      use shared
      implicit none
      type counted
        integer :: n = 0
      contains
        procedure :: assign_counted
        generic :: assignment(=) => assign_counted
      end type
    contains
      subroutine assign_counted(left, right)
        class(counted), intent(out) :: left
        class(counted), intent(in) :: right
        left%n = right%n
        k = k - 1
      end subroutine
    end module
    """)


def test_construct_whose_assignment_may_call_routine_stays():
    # The assignment of ``d`` to ``c`` calls ``assign_counted``.
    body = """    type(counted) :: c, d
    do i = 1, 2
      associate (p => v(k))
        a(i) = p
        c = d
        b(i) = p
      end associate
    end do
"""
    text = (
        SHARED_HEAD.replace("use shared", "use assigned") + body + SHARED_TAIL
    )
    written, records = expand_associations(
        text, ["m::step"], [SHARED, ASSIGNED]
    )
    assert written == text
    assert [record.get("reason") for record in records] == [
        "a call or another name may change k, which a selector's subscripts read"
    ]


COUNTER = dedent("""\
    module counter
      implicit none
      integer :: hits = 0, factor = 1
    contains
      integer function get(i)
        integer, intent(in) :: i
        hits = hits + 1
        get = hits
      end function
      pure integer function times_factor(i)
        integer, intent(in) :: i
        times_factor = factor * i
      end function
      subroutine step(a, b)
        integer, intent(inout) :: a(2), b(2)
        integer :: i
    """)
COUNTER_TAIL = """  end subroutine
end module
"""
REPEATED_CALLS = """    do i = 1, 2
      associate (p => get(i))
        a(i) = p
        b(i) = p
      end associate
    end do
"""


# Each use of the name would call the function again: one that counts its
# calls, one that reads what the construct changes, and one that a subscript
# calls.
@pytest.mark.parametrize(
    ("body", "selector"),
    [
        (REPEATED_CALLS, "get(i)"),
        (
            """    do i = 1, 2
      associate (p => times_factor(i))
        factor = 2
        a(i) = p
      end associate
    end do
""",
            "times_factor(i)",
        ),
        (
            """    do i = 1, 2
      associate (p => b(get(i)))
        a(i) = p + p
      end associate
    end do
""",
            "b(get(i))",
        ),
    ],
)
def test_construct_whose_selector_calls_function_stays(body, selector):
    text = COUNTER + body + COUNTER_TAIL
    assert expand_associations(text, ["counter::step"]) == (
        text,
        [
            {
                "routine": "counter::step",
                "line": 18,
                "reason": f"the selector of p may call a function: {selector}",
            }
        ],
    )


def test_associate_construct_whose_selector_calls_function_stays():
    # Each use of the name would call the function again.
    source = dedent("""\
        module m
        integer :: hits = 0
        contains
        integer function get(i)
        integer, intent(in) :: i
        hits = hits + 1
        get = hits
        end function
        subroutine s(a, b)
        integer, intent(inout) :: a(2), b(2)
        associate (p => get(1))
        a(1) = p
        b(1) = p
        end associate
        end subroutine
        end module
        """)
    assert prepare_helpers(source, ["m::s"]) == (source, [])


def test_preparation_keeps_construct_whose_selector_calls_function(
    tmp_path: Path,
):
    # Neither this pass nor the rewrites of helpers, which rewrite the selected
    # routines too, write it out.
    result, prepared_texts = prepare_sources(
        tmp_path,
        {"counter.f90": COUNTER + REPEATED_CALLS + COUNTER_TAIL},
        ("counter::step",),
    )
    assert [record["reason"] for record in result["associations"]] == [
        "the selector of p may call a function: get(i)"
    ]
    assert "    associate (p => get(i))\n" in prepared_texts["counter.f90"]


TABLES = dedent("""\
    module tables
      implicit none
      real(8) :: weights(8)
    end module
    """)

SCALED = dedent("""\
    module scaled
      use tables
      implicit none
    contains
      subroutine step(a, n)
        integer, intent(in) :: n
        real(8), intent(inout) :: a(n)
        integer :: i
        do i = 1, n
          associate (w => weights(i))
            a(i) = w * a(i)
          end associate
        end do
      end subroutine
    end module
    """)


def test_element_of_array_of_another_source_is_written_out():
    text, records = expand_associations(SCALED, ["scaled::step"], [TABLES])
    assert "        a(i) = weights(i) * a(i)\n" in text
    assert records == [{"routine": "scaled::step", "line": 10, "names": ["w"]}]

    # Without the source that declares it, the name may be a function's.
    assert expand_associations(SCALED, ["scaled::step"]) == (
        SCALED,
        [
            {
                "routine": "scaled::step",
                "line": 10,
                "reason": "the selector of w may call a function: weights(i)",
            }
        ],
    )


def test_preparation_writes_out_element_of_array_of_another_source(
    tmp_path: Path,
):
    result, _ = prepare_sources(
        tmp_path,
        {"tables.f90": TABLES, "scaled.f90": SCALED},
        ("scaled::step",),
    )
    assert [
        (record["routine"], record["names"])
        for record in result["associations"]
    ] == [("scaled::step", ["w"])]


# A statement besides the type declaration gives the array its shape, or
# storage that only a variable has.
@pytest.mark.parametrize(
    "body",
    [
        """    real(8) :: w(8)
    target :: w
    do j = 1, n
      associate (p => w(j))
        p = 0
      end associate
    end do
""",
        """    real(8) :: w
    dimension w(8)
    do j = 1, n
      associate (p => w(j))
        p = 0
      end associate
    end do
""",
        """    real(8) :: w(:)
    allocatable :: w
    allocate(w(n))
    do j = 1, n
      associate (p => w(j))
        p = 0
      end associate
    end do
""",
    ],
)
def test_element_of_array_that_statement_shapes_is_written_out(body):
    text, records = write_out_associations(body)
    assert "        w(j) = 0\n" in text
    assert [record.get("names") for record in records] == [["p"]]


def test_element_of_target_array_of_another_source_is_written_out():
    targets = dedent("""\
        module tables
          implicit none
          real(8) :: weights(8)
          target :: weights
        end module
        """)
    text, _records = expand_associations(SCALED, ["scaled::step"], [targets])
    assert "        a(i) = weights(i) * a(i)\n" in text


ARRAY_V = dedent("""\
    module arrays
      implicit none
      integer :: v(2) = [10, 20]
    end module
    """)

FUNCTION_V = dedent("""\
    module functions
      implicit none
      integer :: hits = 0
    contains
      integer function v(i)
        integer, intent(in) :: i
        hits = hits + 1
        v = hits
      end function
    end module
    """)

PRIVATE_V = dedent("""\
    module hidden
      implicit none
      private
      integer :: v(2) = [10, 20]
    end module
    """)


SELECTOR_MODULE = dedent("""\
    use arrays
    implicit none""")
SELECTOR_DECLARATIONS = dedent("""\
    integer, intent(inout) :: a(2)
    integer :: i""")


def write_selector(
    module_line=SELECTOR_MODULE,
    routine_line=SELECTOR_DECLARATIONS,
    *,
    arguments="a",
    internal="",
    block="",
):
    """Write a loop whose selector v(i) may name a function."""
    selector = dedent("""\
        associate (p => v(i))
          a(i) = p + p
        end associate
        """)
    if block:
        selector = block.format(selector=indent(selector, "  "))

    return dedent("""\
        module m
        {module_line}
        contains
          subroutine step({arguments})
        {routine_line}
            do i = 1, 2
        {selector}    end do
        {internal}  end subroutine
        end module
        """).format(
        module_line=indent(module_line, "  "),
        arguments=arguments,
        routine_line=indent(routine_line, "    "),
        selector=indent(selector, "      "),
        internal=indent(internal, "  "),
    )


# In each, a scope nearer to the construct than the array ``v`` makes ``v`` a
# function.
@pytest.mark.parametrize(
    "text",
    [
        # An internal function of the routine.
        write_selector(
            internal=dedent("""\
                contains
                  integer function v(i)
                    use functions, only: hits
                    integer, intent(in) :: i
                    hits = hits + 1
                    v = hits
                  end function
                """)
        ),
        # The routine's USE statement, against the module's own array.
        write_selector(
            module_line=dedent("""\
                implicit none
                integer :: v(2)"""),
            routine_line=dedent("""\
                use functions, only: v
                integer, intent(inout) :: a(2)
                integer :: i"""),
        ),
        # The routine's USE statement, against an array that the module uses.
        write_selector(
            routine_line=dedent("""\
                use functions, only: v
                integer, intent(inout) :: a(2)
                integer :: i""")
        ),
        # A PROCEDURE declaration for a dummy argument.
        write_selector(
            module_line=dedent("""\
                use arrays
                implicit none
                abstract interface
                  integer function counted(i)
                    integer, intent(in) :: i
                  end function
                end interface"""),
            routine_line=dedent("""\
                integer, intent(inout) :: a(2)
                procedure(counted) :: v
                integer :: i"""),
            arguments="a, v",
        ),
        # A dummy argument that an interface body declares.
        write_selector(
            routine_line=dedent("""\
                integer, intent(inout) :: a(2)
                interface
                  integer function v(i)
                    integer, intent(in) :: i
                  end function
                end interface
                integer :: i"""),
            arguments="a, v",
        ),
        # An EXTERNAL statement.
        write_selector(
            module_line="use arrays",
            routine_line=dedent("""\
                integer, intent(inout) :: a(2)
                integer :: i
                external v"""),
        ),
        # A BLOCK construct around the construct.
        write_selector(
            module_line=dedent("""\
                use arrays
                implicit none
                abstract interface
                  integer function counted(i)
                    integer, intent(in) :: i
                  end function
                end interface"""),
            routine_line=dedent("""\
                integer, intent(inout) :: a(2)
                procedure(counted) :: f
                integer :: i"""),
            arguments="a, f",
            block=dedent("""\
                block
                  procedure(counted), pointer :: v
                  v => f
                {selector}end block
                """),
        ),
        # A module whose array is private beside one whose function is not.
        write_selector(
            module_line="implicit none",
            routine_line=dedent("""\
                use hidden
                use functions
                integer, intent(inout) :: a(2)
                integer :: i"""),
        ),
    ],
)
def test_construct_whose_selector_nearer_scope_makes_call_stays(text):
    written, records = expand_associations(
        text, ["m::step"], [ARRAY_V, FUNCTION_V, PRIVATE_V]
    )
    assert written == text
    assert [record.get("reason") for record in records] == [
        "the selector of p may call a function: v(i)"
    ]


def test_array_that_use_statement_renames_hides_no_function():
    # The routine's USE statements bring the array of ``arrays`` as ``w``
    # alone, the one without a list too: ``v`` is the function of the module.
    text = write_selector(
        module_line=dedent("""\
            use functions
            implicit none"""),
        routine_line=dedent("""\
            use arrays, only: w => v
            use arrays
            integer, intent(inout) :: a(2)
            integer :: i"""),
    )
    written, records = expand_associations(
        text, ["m::step"], [ARRAY_V, FUNCTION_V]
    )
    assert written == text
    assert [record.get("reason") for record in records] == [
        "the selector of p may call a function: v(i)"
    ]


HOLDERS = dedent("""\
    module holders
      implicit none
      type holder
        integer :: x(2) = [10, 20]
      end type
    end module
    """)


def write_step_using(module, selector):
    return dedent(f"""\
        module m
          use arrays
          use holders
          implicit none
          type(holder) :: one
        contains
          subroutine step(a)
            use {module}
            integer, intent(inout) :: a(2)
            integer :: i
            do i = 1, 2
              associate (p => {selector})
                a(i) = p + p
              end associate
            end do
          end subroutine
        end module
        """)


# ``extlib`` is no source of the project: it may bring a function of any name,
# which hides the array ``v``, the variable ``one`` or the intrinsic ``count``.
# ``omp_lib`` brings only names such as ``omp_get_max_threads``.
@pytest.mark.parametrize(
    ("module", "selector", "reason"),
    [
        ("extlib", "v(i)", "v(i)"),
        ("extlib", "one%x(i)", "one % x(i)"),
        ("extlib", "v(count(i))", "v(COUNT(i))"),
        ("omp_lib", "omp_get_max_threads()", "omp_get_max_threads()"),
    ],
)
def test_selector_stays_where_module_outside_sources_may_hide_its_names(
    module, selector, reason
):
    text = write_step_using(module, selector)
    written, records = expand_associations(
        text, ["m::step"], [ARRAY_V, HOLDERS]
    )
    assert written == text
    assert [record.get("reason") for record in records] == [
        f"the selector of p may call a function: {reason}"
    ]


# An intrinsic module brings only names of its own.
@pytest.mark.parametrize(
    "module",
    ["iso_fortran_env", "iso_c_binding", "ieee_arithmetic", "omp_lib"],
)
def test_use_of_intrinsic_module_hides_no_array(module):
    text = write_step_using(module, "v(i)")
    written, records = expand_associations(
        text, ["m::step"], [ARRAY_V, HOLDERS]
    )
    assert "        a(i) = v(i) + v(i)\n" in written
    assert [record.get("names") for record in records] == [["p"]]


# A USE statement that says INTRINSIC means no module of the sources: ``v`` is
# the function of ``functions``, which ``m`` uses.
# One that says NON_INTRINSIC means no intrinsic module: the module outside the
# sources may bring a function ``v``.
# So may an intrinsic module that no standard defines.
@pytest.mark.parametrize(
    ("module_line", "routine_line"),
    [
        ("use functions", "use, intrinsic :: iso_fortran_env"),
        ("use arrays", "use, non_intrinsic :: iso_c_binding"),
        ("use arrays", "use, intrinsic :: extlib"),
    ],
)
def test_use_statement_means_module_of_its_nature(module_line, routine_line):
    environment = dedent("""\
        module iso_fortran_env
          implicit none
          integer :: v(2) = [10, 20]
        end module
        """)
    text = write_selector(
        module_line=dedent("""\
            {module_line}
            implicit none"""),
        routine_line=dedent("""\
            {routine_line}
            integer, intent(inout) :: a(2)
            integer :: i"""),
    ).format(module_line=module_line, routine_line=routine_line)
    written, records = expand_associations(
        text, ["m::step"], [ARRAY_V, FUNCTION_V, environment]
    )
    assert written == text
    assert [record.get("reason") for record in records] == [
        "the selector of p may call a function: v(i)"
    ]


BOUND_X = dedent("""\
    module bound
      implicit none
      type counted
        integer :: k = 0
      contains
        procedure :: x => count_x
      end type
      type(counted) :: one
    contains
      integer function count_x(self, i)
        class(counted), intent(in) :: self
        integer, intent(in) :: i
        count_x = i
      end function
    end module
    """)


# The routine's USE statement brings a ``one`` whose ``x`` is a function bound
# to its type, which hides the module's ``one``, whose ``x`` is an array.
@pytest.mark.parametrize(
    ("loop", "selector"),
    [
        (
            """    do i = 1, 2
      associate (p => one%x(i))
        a(i) = p + p
      end associate
    end do
""",
            "one % x(i)",
        ),
        (
            """    associate (o => one)
    do i = 1, 2
      associate (p => o%x(i))
        a(i) = p + p
      end associate
    end do
    end associate
""",
            "o % x(i)",
        ),
    ],
)
def test_component_is_looked_up_in_type_of_innermost_declaration(
    loop, selector
):
    text = dedent("""\
        module m
          use holders
          implicit none
          type(holder) :: one
        contains
          subroutine step(a)
            use bound, only: one
            integer, intent(inout) :: a(2)
            integer :: i
        {loop}  end subroutine
        end module
        """).format(loop=loop)
    written, records = expand_associations(
        text, ["m::step"], [HOLDERS, BOUND_X]
    )
    assert written == text
    assert [record.get("reason") for record in records] == [
        f"the selector of p may call a function: {selector}"
    ]


def test_selector_that_calls_function_named_like_intrinsic_one_stays():
    # MAX is the intrinsic function, which gives the same value at each use.
    # The parser writes the name of an intrinsic function in upper case, and
    # that of the module's function `count` as the source has it.
    text, records = expand_associations(
        dedent("""\
            module m
              use arrays
              implicit none
            contains
              integer function count(i)
                use functions, only: hits
                integer, intent(in) :: i
                hits = hits + 1
                count = hits
              end function
              subroutine step(a)
                integer, intent(inout) :: a(2)
                integer :: i
                do i = 1, 2
                  associate (p => v(max(i, 1)))
                    a(i) = p + p
                  end associate
                  associate (p => v(count(i)))
                    a(i) = a(i) + p + p
                  end associate
                end do
              end subroutine
            end module
            """),
        ["m::step"],
        [ARRAY_V, FUNCTION_V],
    )
    assert "        a(i) = v(MAX(i, 1)) + v(MAX(i, 1))\n" in text
    assert records == [
        {"routine": "m::step", "line": 15, "names": ["p"]},
        {
            "routine": "m::step",
            "line": 18,
            "reason": "the selector of p may call a function: v(count(i))",
        },
    ]


# Prints what ``m::step`` makes of ``a = [10, 20, 30]``.
STEPPING = dedent("""\
    program main
      use m
      integer :: a(3) = [10, 20, 30], b(2)
      call step(a, b)
      print '(2i4)', b
    end program
    """)

NAMELIST_STEP = dedent("""\
    module m
      implicit none
    contains
      subroutine step(a, b)
        integer, intent(inout) :: a(3), b(2)
        integer :: i, k, x
        character(len=20) :: buf
        namelist /grp/ k
        namelist /other/ x
        k = 1
        buf = '{record}'
        do i = 1, 2
          associate (p => a(k))
            {read}
            b(i) = p
          end associate
        end do
      end subroutine
    end module
    """)


# The objects of a namelist group are what a READ statement of the group
# reads into: ``k`` changes, and the selector designates another element.
@pytest.mark.parametrize("read", ["read (buf, nml=grp)", "read (buf, grp)"])
def test_construct_whose_namelist_read_changes_subscript_stays(read):
    module = NAMELIST_STEP.format(record="&grp k=3 /", read=read)
    written, records = expand_associations(module, ["m::step"])
    assert written == module
    assert records == [
        {
            "routine": "m::step",
            "line": 13,
            "reason": "the construct changes k, which a selector's subscripts read",
        }
    ]


def test_construct_whose_namelist_read_changes_no_subscript_is_written_out(
    tmp_path: Path,
):
    module = NAMELIST_STEP.format(
        record="&other x=3 /", read="read (buf, nml=other)"
    )
    written, records = expand_associations(module, ["m::step"])
    assert "        b(i) = a(k)\n" in written
    assert records == [{"routine": "m::step", "line": 13, "names": ["p"]}]
    assert (
        run_fortran_program(tmp_path / "original", [module, STEPPING])
        == "  10  10\n"
    )
    assert (
        run_fortran_program(tmp_path / "written", [written, STEPPING])
        == "  10  10\n"
    )


# A routine that the construct calls may read the group: ``rd`` names ``grp``
# but not ``k``, which the group holds.
def test_construct_whose_internal_routine_reads_namelist_into_subscript_stays():
    module = dedent("""\
        module m
          implicit none
        contains
          subroutine step(a, b)
            integer, intent(inout) :: a(3), b(2)
            integer :: i, k
            character(len=20) :: buf
            namelist /grp/ k
            k = 1
            buf = '&grp k=3 /'
            do i = 1, 2
              associate (p => a(k))
                call rd()
                b(i) = p
              end associate
            end do
          contains
            subroutine rd()
              read (buf, nml=grp)
            end subroutine
          end subroutine
        end module
        """)
    written, records = expand_associations(module, ["m::step"])
    assert written == module
    assert records == [
        {
            "routine": "m::step",
            "line": 12,
            "reason": "a call or another name may change k, which a selector's subscripts read",
        }
    ]


# ``rd`` reads a group of its own, which holds its own ``k`` and hides the
# group of ``step``.
def test_construct_whose_internal_routine_reads_own_namelist_is_written_out(
    tmp_path: Path,
):
    module = dedent("""\
        module m
          implicit none
        contains
          subroutine step(a, b)
            integer, intent(inout) :: a(3), b(2)
            integer :: i, k
            namelist /grp/ k
            k = 1
            do i = 1, 2
              associate (p => a(k))
                call rd()
                b(i) = p
              end associate
            end do
          contains
            subroutine rd()
              integer :: k
              character(len=20) :: buf
              namelist /grp/ k
              buf = '&grp k=3 /'
              read (buf, nml=grp)
            end subroutine
          end subroutine
        end module
        """)
    written, records = expand_associations(module, ["m::step"])
    assert "        b(i) = a(k)\n" in written
    assert records == [{"routine": "m::step", "line": 10, "names": ["p"]}]
    assert (
        run_fortran_program(tmp_path / "original", [module, STEPPING])
        == "  10  10\n"
    )
    assert (
        run_fortran_program(tmp_path / "written", [written, STEPPING])
        == "  10  10\n"
    )


# The group of a host holds the host's ``k``, which the internal routine reads.
def test_construct_whose_read_of_host_namelist_changes_subscript_stays():
    module = dedent("""\
        module m
          implicit none
        contains
          subroutine step(a, b)
            integer, intent(inout) :: a(3), b(2)
            integer :: k
            character(len=20) :: buf
            namelist /grp/ k
            k = 1
            buf = '&grp k=3 /'
            call inner()
          contains
            subroutine inner()
              integer :: i
              do i = 1, 2
                associate (p => a(k))
                  read (buf, nml=grp)
                  b(i) = p
                end associate
              end do
            end subroutine
          end subroutine
        end module
        """)
    written, records = expand_associations(module, ["m::step"])
    assert written == module
    assert records == [
        {
            "routine": "m::step",
            "line": 16,
            "reason": "the construct changes k, which a selector's subscripts read",
        }
    ]


SETTINGS = dedent("""\
    module settings
      implicit none
      integer :: k = 1
      namelist /grp/ k
    end module
    """)

USING_STEP = dedent("""\
    module m
      use {use}
      implicit none
    contains
      subroutine step(a, b)
        integer, intent(inout) :: a(3), b(2)
        integer :: i{declared}
        character(len=20) :: buf
        buf = '&grp k=3 /'
        do i = 1, 2
          associate (p => a({subscript}))
            read (buf, nml=grp)
            b(i) = p
          end associate
        end do
      end subroutine
    end module
    """)


# The objects of a module's group are the module's variables, by whatever name
# the routine sees them.
# The objects of a group of a module outside the sources are not known.
@pytest.mark.parametrize(
    ("use", "declared", "subscript", "reason"),
    [
        (
            "settings, only: grp, kk => k",
            "",
            "kk",
            "the construct changes kk, which a selector's subscripts read",
        ),
        (
            "outside, only: grp",
            ", k",
            "k",
            "the construct reads the namelist group grp, whose objects the sources do not show",
        ),
    ],
)
def test_construct_whose_namelist_read_of_module_may_change_subscript_stays(
    use, declared, subscript, reason
):
    text = USING_STEP.format(use=use, declared=declared, subscript=subscript)
    assert expand_associations(text, ["m::step"], [SETTINGS]) == (
        text,
        [{"routine": "m::step", "line": 11, "reason": reason}],
    )


SUBSCRIPTED_STEP = dedent("""\
    module m
      implicit none
    contains
      subroutine step(a, b)
        integer, intent(inout) :: a(3), b(2)
        integer :: i, idx(2)
        idx = [3, 1]
        do i = 1, 2
          associate (p => a({subscript}))
            b(i) = {use}
          end associate
        end do
      end subroutine
    end module
    """)


# An array as a subscript makes the selector a section: ``p(i)`` written out
# would be ``a(idx)(i)``, which is no Fortran.
def test_construct_whose_selector_has_vector_subscript_stays():
    module = SUBSCRIPTED_STEP.format(subscript="idx", use="p(i)")
    written, records = expand_associations(module, ["m::step"])
    assert written == module
    assert records == [
        {
            "routine": "m::step",
            "line": 9,
            "reason": "the selector of p is no variable with scalar subscripts: a(idx)",
        }
    ]


@pytest.mark.parametrize(
    ("subscript", "written", "printed"),
    [
        ("idx(1)", "a(idx(1))", "  30  30\n"),
        ("max(idx(2), i) - 1 + 1", "a(MAX(idx(2), i) - 1 + 1)", "  10  20\n"),
        (
            "lbound(a, 1) + size(idx)",
            "a(LBOUND(a, 1) + SIZE(idx))",
            "  30  30\n",
        ),
        ("sum(idx) - 3", "a(SUM(idx) - 3)", "  10  10\n"),
        ("len_trim('ab')", "a(LEN_TRIM('ab'))", "  20  20\n"),
        ("ichar('3') - 48", "a(ICHAR('3') - 48)", "  30  30\n"),
        ("kind(1) - 3", "a(KIND(1) - 3)", "  10  10\n"),
        (
            "dot_product(idx, idx) - 9",
            "a(DOT_PRODUCT(idx, idx) - 9)",
            "  10  10\n",
        ),
    ],
)
def test_construct_whose_selector_has_scalar_subscripts_is_written_out(
    subscript, written, printed, tmp_path: Path
):
    module = SUBSCRIPTED_STEP.format(subscript=subscript, use="p")
    text, records = expand_associations(module, ["m::step"])
    assert f"        b(i) = {written}\n" in text
    assert records == [{"routine": "m::step", "line": 9, "names": ["p"]}]
    assert (
        run_fortran_program(tmp_path / "original", [module, STEPPING])
        == printed
    )
    assert (
        run_fortran_program(tmp_path / "written", [text, STEPPING]) == printed
    )


# The parser takes ``size(idx)`` for the intrinsic function, where the module
# ``arrays`` makes ``size`` an array.
def test_construct_whose_subscript_is_array_named_like_intrinsic_stays():
    module = dedent("""\
        module arrays
          implicit none
          integer :: size(3) = [1, 2, 3]
        end module
        module m
          use arrays
          implicit none
        contains
          subroutine step(a, b)
            integer, intent(inout) :: a(3), b(2)
            integer :: i, idx(2)
            idx = [3, 1]
            do i = 1, 2
              associate (p => a(size(idx)))
                b(i) = p(i)
              end associate
            end do
          end subroutine
        end module
        """)
    written, records = expand_associations(module, ["m::step"])
    assert written == module
    assert [record.get("reason") for record in records] == [
        "the selector of p is no variable with scalar subscripts: a(SIZE(idx))"
    ]


# ``pts%i`` is an **Element field**: ``p(i)`` written out would be
# ``pts%i(i)``, the element of a scalar component.
def test_construct_whose_selector_goes_through_whole_array_stays():
    module = dedent("""\
        module m
          implicit none
          type point
            integer :: i
          end type
        contains
          subroutine step(a, b)
            integer, intent(inout) :: a(3), b(2)
            type(point) :: pts(2)
            integer :: i
            pts%i = [3, 1]
            do i = 1, 2
              associate (p => pts%i)
                b(i) = a(p(i))
              end associate
            end do
          end subroutine
        end module
        """)
    written, records = expand_associations(module, ["m::step"])
    assert written == module
    assert [record.get("reason") for record in records] == [
        "the selector of p is no variable with scalar subscripts: pts % i"
    ]


def test_construct_outside_loops_and_other_routines_stay_unchanged():
    body = """    associate(p => points(1))
      p%k = 0
    end associate
"""
    assert write_out_associations(body) == (HEAD + body + TAIL, [])
    looped = """\
    do j = 1, n
      associate(p => points(j))
        p%k = 0
      end associate
    end do
"""
    assert expand_associations(HEAD + looped + TAIL, ["lists::other"]) == (
        HEAD + looped + TAIL,
        [],
    )


def test_loop_over_points_that_associates_each_is_entry(tmp_path: Path):
    text = (
        HEAD
        + """    do j = 1, size(points)
      associate(p => points(j))
        if (p%k > 0) a(p%i) = 2 * p%weight
      end associate
    end do
"""
        + TAIL
    )
    result, _ = prepare_sources(tmp_path, {"lists.f90": text}, ("lists::step",))
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])
    assert [
        (record["routine"], record["names"])
        for record in result["associations"]
    ] == [("lists::step", ["p"])]


MAIN = dedent("""\
    program main
    use lists
    implicit none
    integer :: j
    allocate(points(40), a(60), flux(60), b(2, 2))
    do j = 1, 40
      points(j) = point(mod(7 * j, 60) + 1, mod(j, 3), 0.1d0 * j, [1d0, 2d0, 3d0])
    end do
    a = 0
    !$fort enter
    call step(40)
    !$fort leave
    print '(es25.17)', sum(a)
    !$fort close
    end program
    """)


@pytest.mark.cuda
def test_loop_over_points_that_associates_each_runs_on_device(
    tmp_path: Path,
    resident_builder,
):
    module_text = (
        HEAD
        + """    do j = 1, size(points)
      associate(p => points(j))
        if (p%k > 0) a(p%i) = 2 * p%weight
      end associate
    end do
"""
        + TAIL
    )
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"lists.f90": module_text},
        {"main": MAIN},
        ("lists::step",),
        minimum_nests=1,
    )

    device, native = run_twins(binaries, "main", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) == 1
