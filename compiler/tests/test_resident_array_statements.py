"""Array assignments outside loops are written as the loop nests they stand for."""

import pytest

from compiler.resident.array_statements import lower_array_statements
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import fortran_compiler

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


def lowered(statement):
    text, records = lower_array_statements(
        HEAD + "    " + statement + "\n" + TAIL, ["work::step"]
    )
    body = text.split("    integer :: j\n", 1)[1].split("  end subroutine", 1)[
        0
    ]
    return body, records


def test_a_whole_array_statement_becomes_a_nest_over_the_assigned_array():
    body, records = lowered("a = a + b * w")
    assert records == [
        {
            "procedure": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["a", "b"],
            "text": "a = a + b * w",
        }
    ]
    # One loop per dimension, the last outermost; the other array is read at the same position of its own bounds.
    assert body == (
        "    integer :: fort_arr1_1, fort_arr1_2\n"
        "    do fort_arr1_2 = lbound(a,2), ubound(a,2)\n"
        "      do fort_arr1_1 = lbound(a,1), ubound(a,1)\n"
        "        a(fort_arr1_1, fort_arr1_2) = a(fort_arr1_1, fort_arr1_2) + b(fort_arr1_1 - (lbound(a,1)) + &\n"
        "          (lbound(b,1)), fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))) * w\n"
        "      end do\n"
        "    end do\n"
    )


def test_sections_run_over_their_own_bounds_and_scalar_subscripts_stay():
    body, _records = lowered(
        "a(2:n, j) = sqrt(b(1:n-1, j)) + a(2:n, j) - max(b(0, 0), w)"
    )
    assert body == (
        "    integer :: fort_arr1_1\n"
        "    do fort_arr1_1 = 2, n\n"
        "      a(fort_arr1_1, j) = SQRT(b(fort_arr1_1 - (2) + (1), j)) + a(fort_arr1_1, j) - MAX(b(0, 0), w)\n"
        "    end do\n"
    )
    # A step is the loop's step; a section with another step is read at the matching element.
    body, _records = lowered("a(n:1:-1, 1) = b(1:2*n:2, 1)")
    assert "do fort_arr1_1 = n, 1, - 1\n" in body
    assert (
        "a(fort_arr1_1, 1) = b((1) + ((fort_arr1_1 - (n)) / (- 1)) * (2), 1)\n"
        in body
    )
    # A scalar on the right is assigned to every element.
    body, _records = lowered("total = 0")
    assert "do fort_arr1_2 = lbound(total,2), ubound(total,2)" in body
    assert "total(fort_arr1_1, fort_arr1_2) = 0\n" in body


def test_a_one_line_if_keeps_its_condition_around_the_nest():
    body, _records = lowered("if (w > 0) a(:, 1) = b(:, 1)")
    assert body == (
        "    integer :: fort_arr1_1\n"
        "    if (w > 0) then\n"
        "      do fort_arr1_1 = lbound(a,1), ubound(a,1)\n"
        "        a(fort_arr1_1, 1) = b(fort_arr1_1 - (lbound(a,1)) + (lbound(b,1)), 1)\n"
        "      end do\n"
        "    end if\n"
    )


def test_a_where_statement_asks_its_mask_of_each_element():
    body, records = lowered("where (b(1:2, :) > w) a(3:4, :) = 2 * a(3:4, :)")
    assert records[0]["arrays"] == ["a", "b"]
    assert body == (
        "    integer :: fort_arr1_1, fort_arr1_2\n"
        "    do fort_arr1_2 = lbound(a,2), ubound(a,2)\n"
        "      do fort_arr1_1 = 3, 4\n"
        "        if (b(fort_arr1_1 - (3) + (1), fort_arr1_2 - (lbound(a,2)) + (lbound(b,2))) > w) a(fort_arr1_1, &\n"
        "          fort_arr1_2) = 2 * a(fort_arr1_1, fort_arr1_2)\n"
        "      end do\n"
        "    end do\n"
    )
    # An allocatable array keeps its shape under a mask: none is given anew.
    assert lowered("where (total > 0) total = other")[1][0].get("lowered")


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        # The statement evaluates its right-hand side first; a nest would read what it has just assigned.
        (
            "a(2:n, 1) = a(1:n-1, 1)",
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
    ],
)
def test_a_statement_that_a_nest_would_not_repeat_exactly_stays(
    statement, reason
):
    body, records = lowered(statement)
    assert body == "    " + statement + "\n"
    assert records == [
        {"procedure": "work::step", "line": 13, "reason": reason}
    ]


def test_an_allocatable_array_that_the_source_declares_with_its_bounds_keeps_its_shape():
    # Such an array was an automatic one: what a statement assigns to it as a whole has its shape.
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
    assert records[0]["arrays"] == ["other", "total"]
    assert "fort_arr1_fit" not in text
    assert (
        "        total(fort_arr1_1, fort_arr1_2) = other(fort_arr1_1 - (lbound(total,1)) + (lbound(other,1)), &\n"
        "          fort_arr1_2 - (lbound(total,2)) + (lbound(other,2))) * w\n"
    ) in text


def test_an_allocatable_array_assigned_as_a_whole_is_a_nest_where_it_has_the_shape_it_gets():
    # Assigned as a whole, an allocatable array gets the shape of the right-hand side, allocated anew where it has
    # another or none. The nest runs where it is allocated with that shape; the statement as it stands elsewhere.
    body, records = lowered("total = other * w")
    assert records == [
        {
            "procedure": "work::step",
            "line": 13,
            "lowered": True,
            "tag": "fort_arr1_",
            "arrays": ["other", "total"],
            "text": "total = other * w",
        }
    ]
    assert body == (
        "    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_fit\n"
        "    fort_arr1_fit = 0\n"
        "    if (allocated(total)) then\n"
        "      if (size(total,1) == size(other,1) .and. size(total,2) == size(other,2)) fort_arr1_fit = 1\n"
        "    end if\n"
        "    if (fort_arr1_fit == 1) then\n"
        "      do fort_arr1_2 = lbound(total,2), ubound(total,2)\n"
        "        do fort_arr1_1 = lbound(total,1), ubound(total,1)\n"
        "          total(fort_arr1_1, fort_arr1_2) = other(fort_arr1_1 - (lbound(total,1)) + (lbound(other,1)), &\n"
        "            fort_arr1_2 - (lbound(total,2)) + (lbound(other,2))) * w\n"
        "        end do\n"
        "      end do\n"
        "    else\n"
        "      total = other * w\n"
        "    end if\n"
    )
    # A section has the extents its bounds give, and a one-line IF holds the whole of it.
    body, records = lowered("if (w > 0) total = b(1:n, :)")
    assert (
        "      if (size(total,1) == max(0, (n) - (1) + 1) .and. size(total,2) == size(b,2)) fort_arr1_fit = 1\n"
        in body
    )
    assert body.startswith(
        "    integer :: fort_arr1_1, fort_arr1_2, fort_arr1_fit\n    if (w > 0) then\n"
    )
    assert body.endswith(
        "    else\n        total = b(1 : n, :)\n      end if\n    end if\n"
    )
    # Under a mask, or with itself on the right as a whole, the array keeps its shape: no question is asked.
    assert "fort_arr1_fit" not in lowered("where (total > 0) total = other")[0]
    assert "fort_arr1_fit" not in lowered("total = total + other")[0]
    assert "fort_arr1_fit" not in lowered("total = 0")[0]
    # Where the statement runs only while the array is not allocated, it allocates it every time: it stays.
    for statement in (
        "if (.not. allocated(total)) total = other",
        "if (.not. (allocated(total) .or. w > 0)) then\n      total = b(1:n, :)\n    end if",
        "if (w > 0) then\n    else if (.not. allocated(total)) then\n      total = other\n    end if",
    ):
        body, records = lowered(statement)
        assert body == "    " + statement + "\n"
        assert [record["reason"] for record in records] == [
            "it may give total a new shape"
        ]


def test_working_storage_of_the_procedure_is_not_looked_at():
    # A small local array belongs to the host statements around it.
    source = (
        HEAD.replace(
            "    integer :: j\n", "    integer :: j\n    real(8) :: flux(6)\n"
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


def test_a_name_from_another_module_is_looked_up_where_it_is_declared():
    data = """module store
  use sizes, only: count => n
  real(8), allocatable :: mean(:,:)
  real(8) :: weight
end module
"""
    sizes = "module sizes\n  integer :: n\n  real(8) :: other(4)\nend module\n"
    source = """module work
  use store
contains
  subroutine add(a)
    real(8), intent(in) :: a(:,:)
    mean = mean + a * weight
    mean(1:count, 1) = 0
    mean(:, 1) = other
  end subroutine
end module
"""
    text, records = lower_array_statements(
        data + source, ["work::add"], [sizes]
    )
    # mean and weight come from the module in the same file; count is n of a module in another source.
    assert [record.get("lowered") for record in records[:2]] == [True, True]
    assert (
        "mean(fort_arr1_1, fort_arr1_2) = mean(fort_arr1_1, fort_arr1_2) + a("
        in text
    )
    assert "do fort_arr2_1 = 1, count\n" in text
    # The ONLY list of store does not pass other on, and nothing else declares it here.
    assert "reason" in records[2]
    assert (
        records[2]["reason"]
        == "other is not declared in the project's sources with all its attributes"
    )
    # Without the other source the module that declares mean is still found, in the same text.
    assert lower_array_statements(data + source, ["work::add"])[1][0].get(
        "lowered"
    )


def test_a_module_with_a_type_bound_procedure_is_looked_up_whole():
    fields = """module fields
  integer, parameter :: m = 4
  real(8) :: grid(m, m)
  type frame
    integer :: count = 0
  contains
    procedure :: next
  end type
  real(8) :: late(m, m)
contains
  subroutine next(self)
    class(frame), intent(inout) :: self
    self%count = self%count + 1
  end subroutine
end module
"""
    source = """module work
  use fields, only: grid, late
contains
  subroutine step(a)
    real(8), intent(inout) :: a(:,:)
    a = grid
    a = late
  end subroutine
end module
"""
    # The CONTAINS of the type does not end the module's declarations: late is declared after it.
    _text, records = lower_array_statements(source, ["work::step"], [fields])
    assert [record.get("lowered") for record in records] == [True, True]


def test_other_statements_and_other_procedures_are_left_alone():
    # A scalar assignment, an element, an assignment inside a loop (the front end's), a field of a type.
    source = (
        HEAD
        + "    j = 1\n    a(1, 1) = w\n    do j = 1, n\n      a(:, j) = b(:, j)\n    end do\n"
        + TAIL
    )
    assert lower_array_statements(source, ["work::step"]) == (source, [])
    source = HEAD + "    a = 0\n" + TAIL
    assert lower_array_statements(source, ["work::other", "elsewhere::*"]) == (
        source,
        [],
    )


MASKED = """module masked
  implicit none
  integer, parameter :: knd = kind(1.0d0)
  real(knd), allocatable :: p(:,:,:), z(:,:,:), phi(:,:,:), stages(:,:,:,:)
  logical :: saved(3) = .false.
contains
  subroutine solve(stage)
    integer, intent(in) :: stage
    integer :: i, j, k
    p = z
    if (saved(stage)) phi = stages(:,:,:,stage)
    do k = 1, size(p, 3)
      do j = 1, size(p, 2)
        do i = 1, size(p, 1)
          p(i,j,k) = 2 * p(i,j,k)
        end do
      end do
    end do
  end subroutine
end module
"""


def test_an_assignment_that_may_allocate_its_array_anew_is_an_entry_where_the_shape_holds(
    tmp_path,
):
    fortran = fortran_compiler()
    if fortran is None:
        pytest.skip("gfortran is required")
    source = tmp_path / "masked.f90"
    source.write_text(MASKED)
    project = ResidentProject(
        sources=(source,), selection=Selection(("masked::solve",))
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    row = prepared["selection"]
    # Both statements are nests that compile, beside the procedure's own.
    assert (row["entries"], row["nests"], row["rejected"]) == (3, 3, [])
    assert [
        record.get("lowered") for record in prepared["array_statements"]
    ] == [True, True]
    # Where the array gets a new shape, the statement runs as it stands: host code there, and only there.
    assert [
        (finding["text"], finding["arrays"]) for finding in prepared["audit"]
    ] == [
        ("p = z", ["p", "z"]),
        ("phi = stages(:, :, :, stage)", ["phi", "stages"]),
    ]
