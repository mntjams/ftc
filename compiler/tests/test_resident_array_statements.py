"""
Array assignments outside loops are written as the nests they stand for.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.array_statements import (
    lower_array_statements,
    lower_section_operations,
)
from compiler.tests.resident_application_support import (
    build_programs,
    prepare_sources,
    run_before_and_after,
    run_fortran_program,
    run_twins,
    write_named_main,
    write_named_source,
)
from compiler.tests.source_paths import RESIDENT

HEAD = """module work
  implicit none
  integer :: n
  real(8), allocatable :: total(:,:), other(:,:)
  real(8), pointer :: view(:,:)
contains
  subroutine step(a, b, w, list)
    real(8), intent(inout) :: a(:,:)
    real(8), dimension(0:,0:), intent(in) :: b
    real(8), intent(in) :: w
    integer, intent(in) :: list(:)
    integer :: j
"""
TAIL = """  end subroutine
end module
"""


def lower_statement(statement):
    text, records = lower_array_statements(
        HEAD + "    " + statement + "\n" + TAIL, ["work::step"]
    )
    body = text.split("    integer :: j\n", 1)[1].split("  end subroutine", 1)[
        0
    ]
    return body, records


def test_whole_array_statement_becomes_nest_over_assigned_array():
    body, records = lower_statement("a = a + b * w")
    assert records == [
        {
            "routine": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["a", "b"],
            "text": "a = a + b * w",
        }
    ]

    # One loop per dimension, the last outermost; the other array is read at the
    # same position of its own bounds.
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2
    do fort_arr1_2 = lbound(a,2), ubound(a,2)
      do fort_arr1_1 = lbound(a,1), ubound(a,1)
        a(fort_arr1_1, fort_arr1_2) = a(fort_arr1_1, fort_arr1_2) + b(fort_arr1_1 - (lbound(a,1)) + &
          (lbound(b,1)), fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))) * w
      end do
    end do
"""
    )


def prepare_assignment(tmp_path, bounds):
    source = dedent(f"""\
        module work
          implicit none
        contains
          subroutine run(a, n, m)
            integer, intent(in) :: n, m
            real(8), intent(inout) :: a({bounds})
            a = 2 * a + 1
          end subroutine
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::run",)
    )
    return prepared


@pytest.mark.parametrize("bounds", ["2*n", "0:2*n", "max(2*n,m)", "m"])
def test_assignment_with_explicit_bounds_becomes_entry(tmp_path, bounds):
    prepared = prepare_assignment(tmp_path, bounds)
    row = prepared["selection"]
    assert (row["entries"], row["nests"]) == (1, 1)
    text = (tmp_path / "prepared" / "sources" / "work.f90").read_text()
    assert "do fort_arr1_1 = lbound(a,1), ubound(a,1)" in text
    assert "a(fort_arr1_1) = 2 * a(fort_arr1_1) + 1" in text


@pytest.mark.parametrize("bounds", ["n,*", "n,0:*"])
def test_assignment_to_assumed_size_array_stays_on_host(tmp_path, bounds):
    prepared = prepare_assignment(tmp_path, bounds)
    assert prepared["selection"]["nests"] == 0
    assert (
        prepared["array_statements"][0]["reason"] == "a has no declared extent"
    )


def test_sections_run_over_their_own_bounds_and_scalar_subscripts_stay():
    body, _records = lower_statement(
        "a(2:n, j) = sqrt(b(1:n-1, j)) + a(2:n, j) - max(b(0, 0), w)"
    )
    assert body == (
        """\
    integer :: fort_arr1_1
    do fort_arr1_1 = 2, n
      a(fort_arr1_1, j) = SQRT(b(fort_arr1_1 - (2) + (1), j)) + a(fort_arr1_1, j) - MAX(b(0, 0), w)
    end do
"""
    )

    # A step is the loop's step; a section with another step is read at the
    # matching element.
    body, _records = lower_statement("a(n:1:-1, 1) = b(1:2*n:2, 1)")
    assert "do fort_arr1_1 = n, 1, - 1\n" in body
    assert (
        "a(fort_arr1_1, 1) = b((1) + ((fort_arr1_1 - (n)) / (- 1)) * (2), 1)\n"
        in body
    )

    # A scalar on the right is assigned to every element.
    body, _records = lower_statement("total = 0")
    assert "do fort_arr1_2 = lbound(total,2), ubound(total,2)" in body
    assert "total(fort_arr1_1, fort_arr1_2) = 0\n" in body


def test_one_line_if_keeps_its_condition_around_nest():
    body, _records = lower_statement("if (w > 0) a(:, 1) = b(:, 1)")
    assert body == (
        """\
    integer :: fort_arr1_1
    if (w > 0) then
      do fort_arr1_1 = lbound(a,1), ubound(a,1)
        a(fort_arr1_1, 1) = b(fort_arr1_1 - (lbound(a,1)) + (lbound(b,1)), 1)
      end do
    end if
"""
    )


NAMED = dedent("""\
    module work
      implicit none
    contains
      subroutine step(a, name)
        real(8), intent(inout) :: a(:,:)
        character(*), intent(in) :: name
        a(:,1) = merge(1d0,   2d0, name == 'a  b')
      end subroutine
    end module
    """)

NAMED_MAIN = dedent("""\
    program main
      use work
      implicit none
      real(8) :: a(2,1)
      call step(a, 'a  b')
      print '(2f4.1)', a
      call step(a, 'a b')
      print '(2f4.1)', a
    end program
    """)


def test_nest_keeps_blanks_of_character_constant(tmp_path):
    text, _records = lower_array_statements(NAMED, ["work::step"])
    assert "a(fort_arr1_1, 1) = MERGE(1D0, 2D0, name == 'a  b')\n" in text
    assert (
        run_before_and_after(tmp_path, NAMED, NAMED_MAIN, text)
        == [["1.0", "1.0", "2.0", "2.0"]] * 2
    )


@pytest.mark.parametrize(
    "constant",
    ["'b'", '"b"', "'use b now'", "'it''s b!'", "'bb'", "'B'", "'n'"],
)
def test_nest_indexes_array_and_keeps_its_name_in_constant(tmp_path, constant):
    source = write_named_source(f"a = merge(b, 2.0, name == {constant})")
    text, _records = lower_array_statements(source, ["work::step"])
    assert (
        "a(fort_arr1_1, fort_arr1_2) = MERGE(b(fort_arr1_1 - (lbound(a,1)) + (lbound(b,1)), "
        "fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))), "
        f"2.0, name == {constant})\n"
    ) in text
    expected = ["3", "4", "5", "6", "2", "2", "2", "2"]
    assert run_before_and_after(
        tmp_path, source, write_named_main(constant), text
    ) == [expected, expected]


def test_array_named_like_exponent_leaves_number_alone():
    source = HEAD.replace(
        "dimension(0:,0:), intent(in) :: b", "dimension(:,:), intent(in) :: D0"
    )
    source = source.replace("step(a, b,", "step(a, D0,")
    text, _records = lower_array_statements(
        source + "    a(:, 1) = D0(:, 1) * 1.D0\n    a = D0 * 1.D0\n" + TAIL,
        ["work::step"],
    )
    assert text.count(" * 1.D0\n") == 2


def test_prepared_source_keeps_array_name_in_constant(tmp_path):
    source = write_named_source("a = merge(b, 2.0, name == 'b')")
    _prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    assert "do fort_arr1_1 = " in texts["work.f90"]
    assert "2.0, name == 'b')\n" in texts["work.f90"]


@pytest.mark.cuda
def test_prepared_program_compares_name_with_constant(
    tmp_path, resident_builder
):
    built = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": write_named_source("a = merge(b, 2.0, name == 'b')")},
        {"main": write_named_main("'b'")},
        ("work::step",),
    )
    device, native = run_twins(built.binaries, "main")
    assert device.output == native.output
    assert native.output.split() == ["3", "4", "5", "6", "2", "2", "2", "2"]


@pytest.mark.parametrize(
    ("statement", "constant", "expected"),
    [
        (
            "a(:, 1) = merge(b(:, 1), 2.0, name == 'b(:, 1)')",
            "'b(:, 1)'",
            "3 4 0 0 2 2 0 0",
        ),
        (
            "where (b > 3 .and. name == 'b') a = b",
            "'b'",
            "0 4 5 6 0 0 0 0",
        ),
    ],
    ids=["section", "where"],
)
def test_nest_keeps_reference_in_constant(
    tmp_path, statement, constant, expected
):
    source = write_named_source(statement)
    text, records = lower_array_statements(source, ["work::step"])
    assert records[0].get("lowered")
    assert f"name == {constant})" in text
    assert (
        run_before_and_after(tmp_path, source, write_named_main(constant), text)
        == [expected.split()] * 2
    )


def test_where_statement_asks_its_mask_of_each_element():
    body, records = lower_statement(
        "where (b(1:2, :) > w) a(3:4, :) = 2 * a(3:4, :)"
    )
    assert "arrays" in records[0]
    assert records[0]["arrays"] == ["a", "b"]
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2
    do fort_arr1_2 = lbound(a,2), ubound(a,2)
      do fort_arr1_1 = 3, 4
        if (b(fort_arr1_1 - (3) + (1), fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))) > w) a(fort_arr1_1, &
          fort_arr1_2) = 2 * a(fort_arr1_1, fort_arr1_2)
      end do
    end do
"""
    )

    # An allocatable array keeps its shape under a mask: none is given anew.
    assert lower_statement("where (total > 0) total = other")[1][0].get(
        "lowered"
    )


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        # The statement evaluates its right-hand side first; a nest would read
        # what it has just assigned.
        (
            "a(2:n:2, 1) = a(1:n-1:2, 1)",
            "it reads other elements of a than it assigns",
        ),
        (
            "a = view",
            "view is a pointer and may share storage with another array",
        ),
        (
            "view = 0",
            "view is a pointer and may share storage with another array",
        ),
        (
            "total = total(n:1:-1, :)",
            "it reads other elements of total than it assigns",
        ),
        (
            "a = scale * b",
            "scale is not declared in the project's sources with all its attributes",
        ),
        ("a(:, 1) = a(list, 1)", "an array is used as a subscript: list"),
        (
            "a = spread(w, 1, n)",
            "the intrinsic spread is not applied element by element",
        ),
        (
            "a(:, 1) = b(:, 1); j = 1",
            "it is labelled or shares its line with another statement",
        ),
        # The mask is evaluated before any element is assigned.
        (
            "where (a(1:n-1, 1) > 0) a(2:n, 1) = 0",
            "it reads other elements of a than it assigns",
        ),
        (
            "if (n > 1) where (a(1:n-1, 1) > 0) a(2:n, 1) = 0",
            "it reads other elements of a than it assigns",
        ),
    ],
)
def test_statement_that_nest_would_not_repeat_exactly_stays(statement, reason):
    body, records = lower_statement(statement)
    assert body == "    " + statement + "\n"
    assert records == [{"routine": "work::step", "line": 13, "reason": reason}]


def test_copy_between_sections_of_one_array_is_nest_where_they_share_no_element():
    # The layers at one side of a field, copied to the ghost layers at the
    # other: the statement reads all of them first, and a nest reads what it has
    # not assigned as long as the two sections are apart.
    body, records = lower_statement("a(1:2, j:n) = a(n-1:n, j:n) * w")
    assert records == [
        {
            "routine": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["a"],
            "text": "a(1 : 2, j : n) = a(n - 1 : n, j : n) * w",
        }
    ]
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_apart
    fort_arr1_apart = 0
    if (((2) < (n - 1) .or. (n) < (1))) fort_arr1_apart = 1
    if (fort_arr1_apart == 1) then
      do fort_arr1_2 = j, n
        do fort_arr1_1 = 1, 2
          a(fort_arr1_1, fort_arr1_2) = a(fort_arr1_1 - (1) + (n - 1), fort_arr1_2) * w
        end do
      end do
    else
      a(1:2, j:n) = a(n-1:n, j:n) * w
    end if
"""
    )

    # Each section that is read has to be apart; one at another place of a
    # dimension is, where the places differ.
    body, _records = lower_statement("a(:, 1) = a(:, n) + a(:, j)")
    assert "    if ((1 /= n) .and. (1 /= j)) fort_arr1_apart = 1\n" in body

    # Without a bound the section runs to the array's.
    body, _records = lower_statement("a(:2, 1) = a(n:, 1)")
    assert (
        "    if (((2) < (n) .or. ubound(a,1) < lbound(a,1))) fort_arr1_apart = 1\n"
        in body
    )


def test_such_copy_gives_what_statement_gives_where_sections_overlap_too(
    tmp_path,
):
    main = RESIDENT / "array_statements/overlap.f90"
    source = (
        HEAD
        + """\
    a(1:2, :) = a(n-1:n, :) * w
    a(2:n, 1) = a(1:n-1, 1)
"""
        + TAIL
    )
    text, _records = lower_array_statements(source, ["work::step"])
    assert "fort_arr2_apart" in text
    before, after = (
        run_fortran_program(tmp_path / name, [version], main=main)
        for name, version in (("before", source), ("after", text))
    )
    assert before == after
    assert len(set(before.splitlines())) == 4


def test_allocatable_array_that_source_declares_with_its_bounds_keeps_its_shape():
    # Such an array was an automatic one: what a statement assigns to it as a
    # whole has its shape.
    source = HEAD + "    total = other * w\n" + TAIL
    assert "fort_arr1_fit" in lower_array_statements(source, ["work::step"])[0]
    assert (
        "fort_arr1_fit"
        in lower_array_statements(
            source, ["work::step"], shaped={("work::other", "total")}
        )[0]
    )
    text, records = lower_array_statements(
        source, ["work::step"], shaped={("work::step", "total")}
    )
    assert "arrays" in records[0]
    assert records[0]["arrays"] == ["other", "total"]
    assert "fort_arr1_fit" not in text
    assert (
        "        total(fort_arr1_1, fort_arr1_2) = other(fort_arr1_1 - (lbound(total,1)) + (lbound(other,1)), &\n"
        "          fort_arr1_2 - (lbound(total,2)) + (lbound(other,2))) * w\n"
    ) in text


def test_allocatable_array_assigned_as_whole_is_nest_where_it_has_shape_it_gets():
    # Assigned as a whole, an allocatable array gets the shape of the right-hand
    # side, allocated anew where it has another or none.
    # The nest runs where it is allocated with that shape; the statement as it
    # stands elsewhere.
    body, records = lower_statement("total = other * w")
    assert records == [
        {
            "routine": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["other", "total"],
            "text": "total = other * w",
        }
    ]
    assert body == (
        """\
    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_fit
    fort_arr1_fit = 0
    if (allocated(total)) then
      if (size(total,1) == size(other,1) .and. size(total,2) == size(other,2)) fort_arr1_fit = 1
    end if
    if (fort_arr1_fit == 1) then
      do fort_arr1_2 = lbound(total,2), ubound(total,2)
        do fort_arr1_1 = lbound(total,1), ubound(total,1)
          total(fort_arr1_1, fort_arr1_2) = other(fort_arr1_1 - (lbound(total,1)) + (lbound(other,1)), &
            fort_arr1_2 - (lbound(total,2)) + (lbound(other,2))) * w
        end do
      end do
    else
      total = other * w
    end if
"""
    )

    # A section has the extents its bounds give, and a one-line IF holds the
    # whole of it.
    body, records = lower_statement("if (w > 0) total = b(1:n, :)")
    assert (
        "      if (size(total,1) == max(0, (n) - (1) + 1) .and. size(total,2) == size(b,2)) fort_arr1_fit = 1\n"
        in body
    )
    assert body.startswith("""\
    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_fit
    if (w > 0) then
""")
    assert body.endswith("""\
    else
        total = b(1 : n, :)
      end if
    end if
""")

    # Under a mask, or with itself on the right as a whole, the array keeps its
    # shape: no question is asked.
    assert (
        "fort_arr1_fit"
        not in lower_statement("where (total > 0) total = other")[0]
    )
    assert "fort_arr1_fit" not in lower_statement("total = total + other")[0]
    assert "fort_arr1_fit" not in lower_statement("total = 0")[0]

    # Where the statement runs only while the array is not allocated, it
    # allocates it every time: it stays.
    # lower_statement indents the first line of a statement, and only that one.
    for statement in (
        "if (.not. allocated(total)) total = other",
        """\
if (.not. (allocated(total) .or. w > 0)) then
      total = b(1:n, :)
    end if""",
        """\
if (w > 0) then
    else if (.not. allocated(total)) then
      total = other
    end if""",
    ):
        body, records = lower_statement(statement)
        assert body == "    " + statement + "\n"
        assert [record.get("reason") for record in records] == [
            "it may give total a new shape"
        ]


def test_routine_working_storage_is_ignored():
    # A small array that the routine declares for itself belongs to the host
    # statements around it.
    source = (
        HEAD.replace(
            "    integer :: j\n",
            """\
    integer :: j
    real(8) :: flux(6)
""",
        )
        + "    flux = 0\n"
        + TAIL
    )
    assert lower_array_statements(source, ["work::step"]) == (source, [])

    # One that outlives the call is storage like any other.
    saved = source.replace("real(8) :: flux(6)", "real(8), save :: flux(6)")
    text, records = lower_array_statements(saved, ["work::step"])
    assert "flux(fort_arr1_1) = 0" in text
    assert "lowered" in records[0]
    assert records[0]["lowered"]


def test_name_from_another_module_is_looked_up_where_it_is_declared():
    data = dedent("""\
        module store
          use sizes, only: count => n
          real(8), allocatable :: mean(:,:)
          real(8) :: weight
        end module
        """)
    sizes = dedent("""\
        module sizes
          integer :: n
          real(8) :: other(4)
        end module
        """)
    source = dedent("""\
        module work
          use store
        contains
          subroutine add(a)
            real(8), intent(in) :: a(:,:)
            mean = mean + a * weight
            mean(1:count, 1) = 0
            mean(:, 1) = other
          end subroutine
        end module
        """)
    text, records = lower_array_statements(
        data + source, ["work::add"], [sizes]
    )

    # mean and weight come from the module in the same file; count is n of a
    # module in another source.
    assert [record.get("lowered") for record in records[:2]] == [True, True]
    assert (
        "mean(fort_arr1_1, fort_arr1_2) = mean(fort_arr1_1, fort_arr1_2) + a("
        in text
    )
    assert "do fort_arr2_1 = 1, count\n" in text

    # The ONLY list of store does not pass other on, and nothing else declares
    # it here.
    assert "reason" in records[2]
    assert (
        records[2]["reason"]
        == "other is not declared in the project's sources with all its attributes"
    )

    # Without the other source the module that declares mean is still found, in
    # the same text.
    assert lower_array_statements(data + source, ["work::add"])[1][0].get(
        "lowered"
    )


def test_module_declarations_after_type_bindings_are_found():
    fields, source = (
        (RESIDENT / "array_statements/late_declarations" / name).read_text()
        for name in ("fields.f90", "work.f90")
    )

    # The CONTAINS of the type does not end the module's declarations: late is
    # declared after it.
    _text, records = lower_array_statements(source, ["work::step"], [fields])
    assert [record.get("lowered") for record in records] == [True, True]


def test_other_statements_and_routines_stay_unchanged():
    # A scalar assignment, an element, an assignment inside a loop (the front
    # end's), a field of a type.
    source = (
        HEAD
        + """\
    j = 1
    a(1, 1) = w
    do j = 1, n
      a(:, j) = b(:, j)
    end do
"""
        + TAIL
    )
    assert lower_array_statements(source, ["work::step"]) == (source, [])
    source = HEAD + "    a = 0\n" + TAIL
    assert lower_array_statements(source, ["work::other", "elsewhere::*"]) == (
        source,
        [],
    )


MASKED = RESIDENT / "array_statements/masked.f90"


def test_assignment_that_may_allocate_its_array_anew_is_entry_where_shape_holds(
    tmp_path,
):
    prepared, _ = prepare_sources(tmp_path, (MASKED,), ("masked::solve",))
    row = prepared["selection"]

    # Both statements are nests that compile, beside the routine's own.
    assert (row["entries"], row["nests"], row["rejected"]) == (3, 3, [])
    assert [
        record.get("lowered") for record in prepared["array_statements"]
    ] == [True, True]

    # Where the array gets a new shape, the statement runs as it stands: host
    # code there, and only there.
    assert [
        (finding["text"], finding["arrays"]) for finding in prepared["audit"]
    ] == [
        ("p = z", ["p", "z"]),
        ("phi = stages(:, :, :, stage)", ["phi", "stages"]),
    ]


CONSTRUCTS_SOURCE = RESIDENT / "array_statements/constructs.f90"
CONSTRUCTS = CONSTRUCTS_SOURCE.read_text()

IN_WHERE = "it stands in a WHERE construct, which allows no loop"
IN_FORALL = "it stands in a FORALL construct, which allows no loop"
IN_FORALL_STATEMENT = "it stands in a FORALL statement, which allows no loop"


class KeptAssignment(NamedTuple):
    """An assignment that a WHERE or FORALL in `constructs` keeps."""

    routine: str
    line: int
    reason: str

    def write_record(self):
        """Write the record that a pass makes of the assignment."""
        return {
            "routine": f"constructs::{self.routine}",
            "line": self.line,
            "reason": self.reason,
        }


ARRAY_STATEMENTS = [
    KeptAssignment("where_construct", 8, IN_WHERE),
    KeptAssignment("elsewhere_branches", 16, IN_WHERE),
    KeptAssignment("elsewhere_branches", 17, IN_WHERE),
    KeptAssignment("elsewhere_branches", 20, IN_WHERE),
    KeptAssignment("elsewhere_branches", 22, IN_WHERE),
    KeptAssignment("where_in_if", 31, IN_WHERE),
    KeptAssignment("forall_construct", 41, IN_FORALL),
    KeptAssignment("forall_statement", 49, IN_FORALL_STATEMENT),
    KeptAssignment("forall_statement_in_if", 56, IN_FORALL_STATEMENT),
    KeptAssignment("where_in_forall", 65, IN_WHERE),
    KeptAssignment("where_in_forall", 67, IN_FORALL),
    KeptAssignment("statements_in_constructs", 76, IN_WHERE),
    KeptAssignment("statements_in_constructs", 79, IN_FORALL_STATEMENT),
    KeptAssignment("reductions_in_where", 87, IN_WHERE),
    KeptAssignment("reductions_in_where", 88, IN_WHERE),
    KeptAssignment("reduction_in_forall_statement", 97, IN_FORALL_STATEMENT),
    KeptAssignment("beside_nest", 109, IN_WHERE),
    KeptAssignment("beside_nest", 112, IN_WHERE),
]

# The assignments whose reductions or sections `lower_section_operations`
# records.
# It leaves out line 88, whose sum has a constant extent.
SECTION_OPERATIONS = [
    KeptAssignment("reductions_in_where", 87, IN_WHERE),
    KeptAssignment(
        "reductions_in_where",
        89,
        "sum with DIM or KIND gives no scalar of its own type",
    ),
    KeptAssignment("beside_nest", 115, IN_WHERE),
    KeptAssignment("beside_nest_and_call", 130, IN_WHERE),
]


def test_where_and_forall_keep_array_assignments_with_reason():
    text, operations = lower_section_operations(CONSTRUCTS, ["constructs::*"])
    text, statements = lower_array_statements(text, ["constructs::*"])
    assert operations == [kept.write_record() for kept in SECTION_OPERATIONS]
    assert statements == [kept.write_record() for kept in ARRAY_STATEMENTS]

    # Neither a loop nor a declaration is added.
    assert text == CONSTRUCTS


def test_preparation_records_assignments_that_where_and_forall_keep(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path, (CONSTRUCTS_SOURCE,), ("constructs::*",)
    )
    source = {"source": str(CONSTRUCTS_SOURCE)}
    assert prepared["section_operations"] == [
        {**kept.write_record(), **source} for kept in SECTION_OPERATIONS
    ]
    assert prepared["array_statements"] == [
        {**kept.write_record(), **source} for kept in ARRAY_STATEMENTS
    ]

    # Only the two loops over k are Nests.
    row = prepared["selection"]
    assert (row["entries"], row["nests"], row["rejected"]) == (2, 2, [])
    assert "fort_arr" not in texts["constructs.f90"]
    assert "fort_aop" not in texts["constructs.f90"]
    assert CONSTRUCTS_SOURCE.read_text() == CONSTRUCTS


def write_integer_source(statement):
    """Write the module `work` with `statement` from line 7 on."""
    return dedent("""\
        module work
          implicit none
        contains
          subroutine step(a, b, n)
            integer, intent(in) :: n, b(n, n)
            integer, intent(inout) :: a(n, n)
        @STATEMENT@
          end subroutine step
        end module work
        """).replace("@STATEMENT@", statement)


def test_kept_construct_leaves_lowering_around_it_unchanged(tmp_path):
    source = write_integer_source(
        dedent("""\
            a(1, 1) = sum(b)
            a = a - b
            where (b > 0)
              a = b
            end where
            where (b < 0) a = 2 * b""")
    )
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    assert [
        (record["line"], record["loops"])
        for record in prepared["section_operations"]
    ] == [(7, ["sum"])]

    # The loops of the sum move the lines below it.
    # The records still name Original lines.
    assert [
        (record["line"], record.get("lowered", record.get("reason")))
        for record in prepared["array_statements"]
    ] == [(8, True), (10, IN_WHERE), (12, True)]


@pytest.mark.parametrize(
    "statement",
    [
        "forall (j = 1:n) a(j, 1) = b(j, 1)",
        dedent("""\
            forall (j = 1:n)
              a(j, 1) = b(j, 1)
            end forall"""),
        dedent("""\
            real(8) :: own(3, 3)
            where (own > w)
              own = w
            end where
            forall (j = 1:3) own(1:3, j) = w"""),
        dedent("""\
            do j = 1, n
              where (b(:, j) > w)
                a(:, j) = b(:, j)
              end where
            end do"""),
    ],
    ids=["element", "element_in_construct", "working_array", "in_nest"],
)
def test_where_and_forall_record_only_array_assignments_outside_nests(
    statement,
):
    source = HEAD + statement + "\n" + TAIL
    assert lower_array_statements(source, ["work::step"]) == (source, [])


def test_unselected_routine_keeps_constructs_without_record():
    assert lower_array_statements(CONSTRUCTS, ["constructs::negate"]) == (
        CONSTRUCTS,
        [],
    )


@pytest.mark.parametrize(
    ("statement", "line"),
    [
        ("if (n > 1) where (b > 0) a = b", 7),
        (
            dedent("""\
                if (n > 1) &
                  where (b > 0) &
                  a = b"""),
            7,
        ),
        ("if (n > 1) where (b(:,1) > 0) a(:,1) = b(:,1)", 7),
        (
            dedent("""\
                if (n > 1) then
                  where (b > 0) a = b
                end if"""),
            8,
        ),
        ("if (n > 1) a = b", 7),
        ("where (b > 0) a = b", 7),
    ],
    ids=["whole", "continued", "section", "block", "assignment", "where"],
)
def test_one_line_statement_becomes_entry_with_record(
    tmp_path, statement, line
):
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": write_integer_source(statement)}, ("work::step",)
    )
    row = prepared["selection"]
    assert (row["entries"], row["nests"], row["rejected"]) == (1, 1, [])
    (record,) = prepared["array_statements"]
    assert (record["line"], record["lowered"]) == (line, True)
    assert prepared["section_operations"] == []


@pytest.mark.parametrize("condition", ["", "if (n > 1) "])
def test_where_statement_that_reads_what_it_assigns_stays_with_one_reason(
    tmp_path, condition
):
    statement = f"{condition}where (a(1:n-1,1) > 0) a(2:n,1) = 0"
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": write_integer_source(statement)}, ("work::step",)
    )
    assert prepared["selection"]["entries"] == 0
    (record,) = prepared["array_statements"]
    assert (record["line"], record["reason"]) == (
        7,
        "it reads other elements of a than it assigns",
    )
    assert prepared["section_operations"] == []


# Assigning any element changes the second condition.
@pytest.mark.parametrize("condition", ["n > 1", "all(a == 9) .and. n > 1"])
def test_condition_is_evaluated_once_around_nest_of_where_statement(
    tmp_path, condition
):
    source = write_integer_source(f"if ({condition}) where (b > 0) a = b")
    rewritten, (record,) = lower_array_statements(source, ["work::step"])
    assert record.get("lowered")

    main = dedent("""\
        program main
          use work
          implicit none
          integer :: a(2, 2), single(1, 1)
          a = 9
          call step(a, reshape([2, 0, -1, 4], [2, 2]), 2)
          print *, a
          single = 9
          call step(single, reshape([5], [1, 1]), 1)
          print *, single
        end program
        """)
    before, after = run_before_and_after(tmp_path, source, main, rewritten)
    assert before == after == ["2", "9", "9", "4", "9"]


MEANINGS = RESIDENT / "array_statements/meanings"


def test_statements_stay_whose_loops_mean_something_else(tmp_path):
    source = (MEANINGS / "work.f90").read_text()
    main = (MEANINGS / "main.f90").read_text()
    text, operations = lower_section_operations(source, ["steps::gpu_step"])
    text, statements = lower_array_statements(text, ["steps::gpu_step"])
    before, after = run_before_and_after(tmp_path, source, main, text)
    assert before == after

    # The statement is left as it stands in each case.
    plain = "only numbers assigned to numbers and LOGICAL values to LOGICAL variables become loops"
    assert [row.get("reason") for row in [*operations, *statements]] == [
        "the elements have the type of no variable that they name",
        *["its loops would run elsewhere: has another meaning there: j"] * 2,
        "its loops would run elsewhere: may call a function: next()",
        "its bounds may call a function",
        *[plain] * 3,
    ]


@pytest.mark.cuda
def test_device_keeps_meaning_of_array_statements(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (MEANINGS / "work.f90",),
        {"meanings": MEANINGS / "main.f90"},
        ("steps::gpu_step",),
        minimum_nests=0,
    )
    device, native = run_twins(binaries, "meanings")
    assert device.output == native.output
