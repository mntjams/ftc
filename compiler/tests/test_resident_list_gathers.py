"""
A nest that reads the lists of the elements of a table where it chooses the
element reads gathered copies of them.
"""

import json
import subprocess
from textwrap import dedent, indent

import pytest

from compiler.resident.list_gathers import gather_lists
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    export_resident_entries,
)
from compiler.tests.resident_application_support import (
    ProgramGroup,
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT


def _gather_one(text, routines, others=()):
    """
    Gather lists in the source ``text`` of a project with the sources
    ``others``, and return its new text and the records.
    """
    texts, records = gather_lists(
        {0: text, **dict(enumerate(others, 1))}, routines
    )
    return texts[0], [record for _source, record in records]


# Each point interpolates from the points of its own list.
WALLS_SOURCE = RESIDENT / "list_gathers/walls.f90"
WALLS = WALLS_SOURCE.read_text()


# Lists of several lengths, one of which starts at zero, with an element the
# nest does not read; then the host gives a point a longer list, and in the
# same stay on the device changes a coefficient and an index.
INTERPOLATING = RESIDENT / "list_gathers/interpolating.f90"


INTERPOLATIONS = ProgramGroup(
    WALLS_SOURCE,
    ("walls::interpolate",),
    {
        "interpolating": INTERPOLATING,
        "repeated": RESIDENT / "list_gathers/repeated_calls.f90",
    },
)


def test_grouping_interpolations_preserves_preparation(tmp_path):
    INTERPOLATIONS.check_preparation(tmp_path)


def test_nest_that_chooses_element_reads_gathered_copies_of_its_list(
    tmp_path,
):
    prepared, prepared_texts = prepare_sources(
        tmp_path, (WALLS_SOURCE,), ("walls::interpolate",)
    )

    # The original nest, which runs only where the nest that reads the copies
    # does not compile, is no rejected nest.
    assert (
        prepared["selection"]["entries"],
        prepared["selection"]["nests"],
        prepared["selection"]["rejected"],
    ) == (1, 1, [])

    # The line is that of the source as the pass reads it.
    assert [
        {
            key: value
            for key, value in record.items()
            if key not in {"source", "line"}
        }
        for record in prepared["gathered_lists"]
    ] == [
        {
            "routine": "walls::interpolate",
            "lists": ["points%ip"],
            "compiled": True,
        }
    ]

    # The nest reads the copies, which the routine allocates and the routines
    # written inside it count and fill right before.
    text = prepared_texts["walls.f90"]
    assert (
        "      s = s + fort_gath1_1_coef(fort_gath1_start1(i) + (j)) * "
        "u(fort_gath1_1_xi(fort_gath1_start1(i) + (j)))\n"
    ) in text
    assert text.index("call fort_gath1_count(fort_gath1_n1)") < text.index(
        "allocate(fort_gath1_1_coef(max(fort_gath1_n1, 1_c_size_t)))"
    )
    assert text.index("call fort_gath1()") < text.index(
        "do i = 1, size(points)"
    )
    assert (
        "fort_gath1_1_coef(fort_gath1_n) = "
        "points(fort_gath1_e)%ip(fort_gath1_k)%coef"
    ) in text


def test_nest_whose_gathered_copies_do_not_compile_reads_its_lists(
    tmp_path,
):
    # No entry takes a BLOCK construct.
    blocked = WALLS.replace(
        "    w(i) = s\n",
        dedent("""\
            w(i) = s
            block
              real(8), parameter :: half = 0.5d0
              w(i) = w(i) * half
            end block
        """),
    )
    prepared, prepared_texts = prepare_sources(
        tmp_path, {"walls.f90": blocked}, ("walls::interpolate",)
    )
    assert prepared["selection"]["entries"] == 0
    assert [
        (record["lists"], record["compiled"], record["reason"])
        for record in prepared["gathered_lists"]
    ] == [
        (
            ["points%ip"],
            False,
            "the nest that reads gathered copies does not compile: "
            "unsupported inline numerical statement: Block_Construct",
        )
    ]

    # The original statements run, and the original nest is the one that the
    # selection rejects.
    text = prepared_texts["walls.f90"]
    assert "logical, parameter :: fort_gath1_compiled = .false.\n" in text
    assert len(prepared["selection"]["rejected"]) == 1


# Routines that the nests of the cases below call.
CALLED = dedent("""\
    subroutine touch(i)
      integer :: i
    end subroutine
    impure elemental real(8) function f(x)
      real(8), intent(in) :: x
      f = x
    end function
    pure real(8) function first_coef(k)
      integer, intent(in) :: k
      first_coef = points(k)%ip(1)%coef
    end function
    pure real(8) function twice_first_coef(k)
      integer, intent(in) :: k
      twice_first_coef = 2 * first_coef(k)
    end function
    """)

# A type whose sum with a number and whose assignment to one are routines of the
# module, which a nest calls without naming them.
VECTORS = {
    "real(8), allocatable :: u(:), w(:)\n": dedent("""\
        real(8), allocatable :: u(:), w(:)
        type vec
          real(8) :: x = 0
        end type
        type(vec) :: v
        interface operator(+)
          module procedure add
        end interface
        interface assignment(=)
          module procedure set
        end interface
        """),
    "end module": dedent("""\
        real(8) function add(a, b)
          type(vec), intent(in) :: a
          real(8), intent(in) :: b
          add = a%x + b
        end function
        subroutine set(r, a)
          real(8), intent(out) :: r
          type(vec), intent(in) :: a
          r = a%x
        end subroutine
        pure type(vec) function make(x)
          real(8), intent(in) :: x
          make%x = x
        end function
        end module"""),
}


@pytest.mark.parametrize(
    ("edits", "reason"),
    [
        # The nest changes an element: the copies would not see it.
        (
            {
                "w(i) = s\n": dedent("""\
                    w(i) = s
                    points(i)%n = 0
                    """)
            },
            "the nest assigns the table of the lists: points",
        ),
        # A pointer to the elements of a list writes one of them.
        (
            {
                "real(8), allocatable :: u(:), w(:)\n": dedent("""\
                    real(8), allocatable :: u(:), w(:)
                    type(stencil_point), pointer :: last(:)
                    """),
                "w(i) = s\n": dedent("""\
                    w(i) = s
                    last(1)%coef = s
                    """),
            },
            "the nest may write the lists through another name: last(1)",
        ),
        # So may a pointer to a field of one, where the table is a TARGET.
        (
            {
                "type(point), allocatable :: points(:)\n": dedent("""\
                    type(point), allocatable, target :: points(:)
                    real(8), pointer :: coef
                    """),
                "w(i) = s\n": dedent("""\
                    w(i) = s
                    coef = s
                    """),
            },
            "the table points is a TARGET",
        ),
        # A READ statement writes what it names.
        (
            {
                "s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)": (
                    "read(*, *) points(i)%ip(j)%coef"
                )
            },
            "the nest does input or output",
        ),
        # A routine may change the lists.
        (
            {
                "w(i) = s\n": dedent("""\
                    w(i) = s
                    call touch(i)
                    """)
            },
            "the nest may change what the lists hold: CALL touch(i)",
        ),
        # An ELEMENTAL function that says it is IMPURE may too.
        (
            {"w(i) = s": "w(i) = f(s)"},
            "the nest calls a function that may change what the lists hold: f",
        ),
        # So may one that has the name of an intrinsic function.
        (
            {
                "w(i) = s": "w(i) = fraction(s)",
                "end module": dedent("""\
                    real(8) function fraction(x)
                      real(8), intent(in) :: x
                      fraction = x
                    end function
                    end module"""),
            },
            "the nest calls a function that may change what the lists hold: "
            "fraction",
        ),
        # So may one that a type binds or an operator stands for.
        (
            {
                "real(8), allocatable :: u(:), w(:)\n": dedent("""\
                    real(8), allocatable :: u(:), w(:)
                    type counter
                      integer :: k = 0
                    contains
                      procedure :: next
                    end type
                    type(counter) :: tally
                    """),
                "w(i) = s": "w(i) = s + tally%next(i)",
                "end module": dedent("""\
                    integer function next(self, i)
                      class(counter), intent(inout) :: self
                      integer, intent(in) :: i
                      self%k = self%k + i
                      next = self%k
                    end function
                    end module"""),
            },
            "the nest names what the sources do not declare: tally % next(i)",
        ),
        (
            {
                "real(8), allocatable :: u(:), w(:)\n": dedent("""\
                    real(8), allocatable :: u(:), w(:)
                    interface operator(.twice.)
                      module procedure f
                    end interface
                    """),
                "w(i) = s": "w(i) = .twice. s",
            },
            "the nest calls a function through an operator: .TWICE. s",
        ),
        # So may an intrinsic operator or an assignment, for an object or a
        # function result of derived type.
        (
            {**VECTORS, "w(i) = s": "w(i) = v + s"},
            "the nest uses an object of derived type: v",
        ),
        (
            {**VECTORS, "w(i) = s": "s = v"},
            "the nest uses an object of derived type: v",
        ),
        (
            {**VECTORS, "w(i) = s": "w(i) = make(s) + s"},
            "the nest calls a function whose result is of derived type: make",
        ),
        # A helper that reads a list that cannot be gathered is still refused.
        (
            {
                "type(point), allocatable :: points(:)\n": dedent("""\
                    type point_ptr
                      type(stencil_point), pointer :: ip(:) => null()
                    end type
                    type(point), allocatable :: points(:)
                    type(point_ptr), allocatable :: ptr_points(:)
                    """),
                "w(i) = s": "w(i) = s + ptr_first_coef(i)",
                "end module": dedent("""\
                    pure real(8) function ptr_first_coef(k)
                      integer, intent(in) :: k
                      ptr_first_coef = ptr_points(k)%ip(1)%coef
                    end function
                    end module"""),
            },
            "the nest calls a function that may read a list: ptr_first_coef",
        ),
        # The list is named for its size.
        (
            {"do j = 1, points(i)%n": "do j = 1, size(points(i)%ip)"},
            "the nest names a list in another way",
        ),
        # A section of a list is no element of it.
        (
            {"w(i) = s": "w(i) = s + sum(points(i)%ip(:)%coef)"},
            "the nest names a list in another way",
        ),
        # A token split over two lines cannot be rewritten in place.
        (
            {
                "s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n": (
                    dedent("""\
                        s = s + points(i)%ip(j)%coef * u(poi&
                                                         &nts(i)%ip(j)%xi)
                        """)
                )
            },
            "a read of a list cannot be rewritten in place",
        ),
        # A read in the subscript of another would be written as it stands.
        (
            {
                "s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)": (
                    "s = s + points(points(i)%ip(1)%xi)%ip(j)%coef"
                )
            },
            "a read of a list stands in a subscript of another: "
            "points(i)%ip(1)%xi",
        ),
        # An entry binds INTEGER only of the default kind, by number or by a
        # name that the module gives the number.
        (
            {"  integer :: xi\n": "  integer(8) :: xi\n"},
            "the field xi of points%ip is INTEGER(KIND = 8), of a kind that "
            "an entry does not bind",
        ),
        (
            {
                "implicit none\n": dedent("""\
                    implicit none
                    integer, parameter :: wide = 8
                    """),
                "  integer :: xi\n": "  integer(wide) :: xi\n",
            },
            "the field xi of points%ip is INTEGER(KIND = wide), of a kind "
            "that an entry does not bind",
        ),
        # The original nest beside the one that reads the copies would repeat
        # a label or a construct name.
        (
            {"  do i = 1, size(points)": "10 do i = 1, size(points)"},
            "the nest has a label or a construct name: 10",
        ),
        (
            {
                "    do j = 1, points(i)%n\n": (
                    "    inner: do j = 1, points(i)%n\n"
                ),
                "    end do\n": "    end do inner\n",
            },
            "the nest has a label or a construct name: inner",
        ),
        # Fortran allows no routines inside a routine written inside another.
        (
            {
                "subroutine interpolate()\n": dedent("""\
                    subroutine outer()
                      call interpolate()
                    contains
                    subroutine interpolate()
                    """),
                "end subroutine\n": dedent("""\
                    end subroutine
                    end subroutine
                    """),
            },
            "walls::outer::interpolate is written inside another routine",
        ),
    ],
)
def test_nest_that_may_do_more_than_read_its_lists_reads_them_as_they_are(
    edits, reason
):
    text = WALLS
    for old, new in edits.items():
        assert text.count(old) == 1
        text = text.replace(old, new)
    text = text.replace("end module", CALLED + "end module")
    changed, records = _gather_one(
        text, ["walls::interpolate", "walls::outer::interpolate"]
    )
    assert changed == text
    (record,) = records
    assert "reason" in record
    assert record["reason"].startswith(reason)


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("k", None),
        ("missing(k)", "recursive helper reads a list: walls::probe"),
        ("points(k)%ip(1)%coef", "recursive helper reads a list: walls::probe"),
    ],
)
def test_recursive_helper_needs_to_rule_out_list_reads(value, reason):
    helper = dedent(f"""\
        pure recursive real(8) function probe(k) result(v)
          integer, intent(in) :: k
          v = {value}
          if (k > 1) v = v + probe(k - 1)
        end function
        """)
    source = WALLS.replace("w(i) = s", "w(i) = s + probe(i)").replace(
        "end module", helper + "end module"
    )
    changed, records = _gather_one(source, ["walls::interpolate"])
    (record,) = records
    if reason is None:
        assert record.get("lists") == ["points%ip"]
    else:
        assert changed == source
        assert record.get("reason") == reason


# The types of WALLS in a module of their own, with a kind of its own.
TYPES = dedent("""\
    module types
    implicit none
    integer, parameter :: wp = 8
    type stencil_point
      integer :: xi
      real(wp) :: coef
    end type
    type point
      integer :: n
      type(stencil_point), allocatable :: ip(:)
    end type
    end module
    """)


@pytest.mark.parametrize(
    ("declaration", "type_spec"),
    [
        ("real(wp) :: coef", "REAL(KIND = wp)"),
        # A literal constant of the kind names it too.
        ("real(kind(0.0_wp)) :: coef", "REAL(KIND = KIND(0.0_wp))"),
    ],
)
def test_copy_is_declared_where_its_kind_is_that_of_its_field(
    declaration, type_spec
):
    # The copy is declared with the field's type spec in the routine.
    types = TYPES.replace("real(wp) :: coef", declaration)
    using = (
        WALLS[: WALLS.index("type stencil_point")].replace(
            "implicit none\n",
            dedent("""\
                use types
                implicit none
                """),
        )
        + WALLS[WALLS.index("type(point), allocatable") :]
    )
    changed, records = _gather_one(using, ["walls::interpolate"], [types])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert (
        f"{type_spec}, allocatable, save :: fort_gath1_1_coef(:)\n" in changed
    )

    # Where the routine's module gives wp a constant of its own, that copy
    # would be single precision.
    shadowing = using.replace(
        dedent("""\
            use types
            implicit none
            """),
        dedent("""\
            use types, only: point, stencil_point
            implicit none
            integer, parameter :: wp = 4
            """),
    )
    changed, records = _gather_one(shadowing, ["walls::interpolate"], [types])
    assert changed == shadowing
    assert [record.get("reason") for record in records] == [
        "the kind wp of the field coef is another constant in "
        "walls::interpolate than in types"
    ]


@pytest.mark.parametrize(
    ("brought", "declaration", "replacement"),
    [
        ("", "real(8) :: coef", "real(kind(1.0d0)) :: coef"),
        ("", "real(8) :: coef", "real(kind=selected_real_kind(15)) :: coef"),
        ("", "real(8) :: coef", "real(selected_real_kind(p=15)) :: coef"),
        (
            "use iso_fortran_env, only: real64\n",
            "real(8) :: coef",
            "real(real64) :: coef",
        ),
        ("use iso_c_binding\n", "real(8) :: coef", "real(c_double) :: coef"),
        ("use iso_fortran_env\n", "integer :: xi", "integer(int32) :: xi"),
    ],
)
def test_field_of_kind_that_no_name_of_sources_gives_is_gathered(
    brought, declaration, replacement
):
    # An intrinsic function or module gives the kind.
    text = WALLS.replace("implicit none\n", brought + "implicit none\n")
    text = text.replace(declaration, replacement)
    changed, records = _gather_one(text, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]


def test_field_whose_kind_enumerator_of_routine_hides_is_left_alone():
    # The copy would be declared in the routine, where wp is 4.
    hiding = (
        WALLS.replace(
            "implicit none\n",
            dedent("""\
                use iso_fortran_env, only: wp => real64
                implicit none
                """),
        )
        .replace("real(8) :: coef", "real(wp) :: coef")
        .replace(
            "integer :: i, j\n",
            dedent("""\
                integer :: i, j
                  enum, bind(c)
                    enumerator :: wp = 4
                  end enum
                """),
        )
    )
    changed, records = _gather_one(hiding, ["walls::interpolate"])
    assert changed == hiding
    assert [record.get("reason") for record in records] == [
        "the kind wp of the field coef is another constant in "
        "walls::interpolate than in walls"
    ]


def test_character_constant_holds_no_read():
    named = WALLS.replace(
        "real(8) :: s\n",
        dedent("""\
            real(8) :: s
            character(32) :: note
            """),
    ).replace(
        "w(i) = s\n",
        dedent("""\
            w(i) = s
            note = 'points(i)%ip(j)%coef'
            """),
    )
    changed, records = _gather_one(named, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert "note = 'points(i)%ip(j)%coef'\n" in changed


def test_list_whose_element_nest_does_not_choose_is_left_alone():
    # The element is the same in every iteration: it is bound as it is.
    fixed = WALLS.replace(
        "subroutine interpolate()\n",
        dedent("""\
            subroutine interpolate(m)
              integer, intent(in) :: m
            """),
    ).replace("points(i)%ip(j)", "points(m)%ip(j)")
    assert _gather_one(fixed, ["walls::interpolate"]) == (fixed, [])


def test_list_that_pointer_component_holds_is_left_alone():
    # Gathering asks every element whether its list is there, and a pointer
    # whose target went has no answer.
    pointed = WALLS.replace(
        "type(stencil_point), allocatable :: ip(:)",
        "type(stencil_point), pointer :: ip(:) => null()",
    )
    assert _gather_one(pointed, ["walls::interpolate"]) == (pointed, [])


def test_table_of_assumed_size_is_left_alone():
    # Gathering goes to the last element, which such a table does not know.
    assumed = WALLS.replace(
        "subroutine interpolate()\n",
        dedent("""\
            subroutine interpolate(points, m)
              type(point), intent(in) :: points(*)
              integer, intent(in) :: m
            """),
    ).replace("do i = 1, size(points)", "do i = 1, m")
    assert _gather_one(assumed, ["walls::interpolate"]) == (assumed, [])


def test_lists_are_counted_in_wide_kind():
    # A default INTEGER counts 2**31 elements as fewer than none.
    changed, _ = _gather_one(WALLS, ["walls::interpolate"])
    assert (
        "subroutine interpolate()\n"
        "  use, intrinsic :: iso_c_binding, only: c_size_t\n"
    ) in changed
    assert "  integer(c_size_t) :: fort_gath1_n1\n" in changed
    assert "integer(c_size_t), intent(out) :: fort_gath1_n1\n" in changed
    assert (
        "fort_gath1_n1 = fort_gath1_n1 + "
        "size(points(fort_gath1_e)%ip, kind=c_size_t)\n"
    ) in changed
    assert (
        "if (size(fort_gath1_1_coef, kind=c_size_t) /= "
        "max(fort_gath1_n1, 1_c_size_t)) then\n"
    ) in changed


def test_gathering_nest_computes_what_original_did(tmp_path):
    # The table has the name of a variable that the routines which gather could
    # declare, the fields have the names of the variables that say where each
    # list stands in the copies, and one field is DOUBLE PRECISION.
    renames = {"points": "e", "xi": "n", "coef": "start"}
    original, program = WALLS, INTERPOLATING.read_text()
    for old, new in renames.items():
        original, program = (
            original.replace(old, new),
            program.replace(old, new),
        )
    original = original.replace("real(8) :: start", "double precision :: start")
    gathered, records = _gather_one(original, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["e%ip"]]

    fortran = require_fortran()
    printed = []
    for name, text in (("original", original), ("gathered", gathered)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "walls.f90").write_text(text)
        (tmp_path / name / "interpolating.f90").write_text(program)
        subprocess.run(
            [
                fortran,
                "-O0",
                "-fcheck=all",
                "walls.f90",
                "interpolating.f90",
                "-o",
                "interpolating",
            ],
            cwd=tmp_path / name,
            check=True,
            capture_output=True,
            text=True,
        )
        result = subprocess.run(
            ["./interpolating"],
            cwd=tmp_path / name,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        printed.append(result.stdout)
    assert printed[0] == printed[1]
    assert len(printed[0].splitlines()) == 3


@pytest.mark.parametrize("function", ["adjust", "fraction"])
def test_use_hides_pure_function_of_host(function):
    source = WALLS.replace(
        "subroutine interpolate()",
        dedent(f"""\
            pure real(8) function {function}(x)
              real(8), intent(in) :: x
              {function} = x
            end function
            subroutine interpolate()
              use other, only: {function}"""),
    ).replace("w(i) = s", f"w(i) = {function}(s)")
    text, records = _gather_one(source, ["walls::interpolate"])
    assert text == source
    assert "reason" in records[0]
    assert records[0]["reason"].endswith(
        f"may change what the lists hold: {function}"
    )


def test_imported_index_kind_hides_default_kind_of_host():
    types = TYPES.replace("integer :: xi", "integer(wp) :: xi")
    source = (
        dedent("""\
        module walls
        use types, only: point
        implicit none
        integer, parameter :: wp = 4
        """)
        + WALLS[WALLS.index("type(point), allocatable") :]
    )
    source = source.replace(
        "subroutine interpolate()",
        dedent("""\
            subroutine interpolate()
              use types, only: wp"""),
    )
    text, records = _gather_one(source, ["walls::interpolate"], [types])
    assert text == source
    assert "reason" in records[0]
    assert "of a kind that an entry does not bind" in records[0]["reason"]


WALLS_RANK_TWO_SOURCE = RESIDENT / "list_gathers/rank_two/walls.f90"
WALLS_RANK_TWO = WALLS_RANK_TWO_SOURCE.read_text()

INTERPOLATING_RANK_TWO = RESIDENT / "list_gathers/rank_two/interpolating.f90"


def test_gathers_rank_two_table_with_column_major_loops():
    changed, records = _gather_one(WALLS_RANK_TWO, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert "integer, allocatable, save :: fort_gath1_start1(:, :)\n" in changed
    assert (
        "if (any(lbound(fort_gath1_start1) /= lbound(points)) .or. "
        "any(ubound(fort_gath1_start1) /= ubound(points))) then\n"
    ) in changed
    assert (
        "allocate(fort_gath1_start1(lbound(points, 1):ubound(points, 1), "
        "lbound(points, 2):ubound(points, 2)))"
    ) in changed
    assert "fort_gath1_1_coef(fort_gath1_start1(i, k) + (j))" in changed
    assert (
        "fort_gath1_start1(fort_gath1_e1, fort_gath1_e2) = "
        "fort_gath1_n + 1 - lbound(points(fort_gath1_e1, fort_gath1_e2)%ip, 1)"
    ) in changed
    assert changed.index(
        "do fort_gath1_e2 = lbound(points, 2), ubound(points, 2)"
    ) < changed.index("do fort_gath1_e1 = lbound(points, 1), ubound(points, 1)")


def test_gathers_list_reference_split_over_lines_with_comments():
    source = WALLS.replace(
        "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
        dedent("""\
            s = s + points(i)%ip(j)% &  ! first comment
                coef * u(points(i + &  ! second comment
                0)% &  ! third comment
                ip(j)%xi)
        """),
    )
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert (
        "fort_gath1_1_coef( &! first comment\n"
        "  fort_gath1_start1(i) + (j)) * u(fort_gath1_1_xi( &! second comment\n"
        "! third comment\n"
        "  fort_gath1_start1(i + 0) + (j)))"
    ) in changed


def test_gathered_reads_across_several_lines_match_original(
    tmp_path,
):
    source = WALLS.replace(
        "      s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)\n",
        dedent("""\
            s = s + points(i)%ip(j)%coef * u(points(i)% &
              ip(j)% & ! the index
              xi)
        """),
    )
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert "! the index" in changed
    fortran = require_fortran()
    for name, text in (("original", source), ("gathered", changed)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "walls.f90").write_text(text)
        subprocess.run(
            [
                fortran,
                "-O0",
                "-fcheck=all",
                "walls.f90",
                str(INTERPOLATING),
                "-o",
                "interpolating",
            ],
            cwd=tmp_path / name,
            check=True,
            capture_output=True,
            text=True,
        )
    orig = subprocess.run(
        ["./interpolating"],
        cwd=tmp_path / "original",
        capture_output=True,
        text=True,
        check=True,
    )
    gath = subprocess.run(
        ["./interpolating"],
        cwd=tmp_path / "gathered",
        capture_output=True,
        text=True,
        check=True,
    )
    assert orig.stdout == gath.stdout


WALLS_HELPER_SOURCE = RESIDENT / "list_gathers/helper.f90"
WALLS_HELPER = WALLS_HELPER_SOURCE.read_text()


def test_elemental_helper_keeps_its_scalar_arguments_and_runs_on_host(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path,
        {"walls.f90": WALLS_HELPER.replace("pure real", "pure elemental real")},
        ("walls::interpolate",),
    )
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "a helper chooses the list" in rejected["reason"]


def _check_helper_compiles(tmp_path, source):
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    module = tmp_path / "walls.f90"
    module.write_text(changed)
    subprocess.run(
        [require_fortran(), "-ffree-line-length-none", "-fsyntax-only", module],
        cwd=tmp_path,
        check=True,
    )


def test_copy_arguments_do_not_fill_omitted_optional_argument(tmp_path):
    source = WALLS_HELPER.replace("interp(p)", "interp(p, scale)").replace(
        "  integer :: j",
        "  real(8), optional, intent(in) :: scale\n  integer :: j",
    )
    _check_helper_compiles(tmp_path, source)


def test_helper_can_choose_both_varying_and_fixed_points(tmp_path):
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "walls.f90": WALLS_HELPER.replace(
                "interp(i)", "interp(i) + interp(1)"
            )
        },
        ("walls::interpolate",),
    )
    assert prepared["selection"]["entries"] == 1
    assert [r["compiled"] for r in prepared["gathered_lists"]] == [True]


def test_long_helper_name_leaves_room_for_version(tmp_path):
    source = WALLS_HELPER.replace("interp(", "interp" + "x" * 57 + "(")
    _check_helper_compiles(tmp_path, source)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("x" * 52, "x" * 52 + "_fort_gath1"),
        ("x" * 53, "fort_gath1_helper1"),
    ],
)
def test_gathered_version_allows_exactly_63_characters(name, expected):
    source = WALLS_HELPER.replace("interp(", f"{name}(")
    changed, _ = _gather_one(source, ["walls::interpolate"])
    assert f"function {expected}(p, " in changed


def test_gathers_lists_read_inside_helper():
    changed, records = _gather_one(WALLS_HELPER, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert "interp_fort_gath1(" in changed
    assert "fort_gath1_start1" in changed
    assert "lbound(fort_gath1_start1, 1)" in changed
    assert "fort_gath1_1_coef" in changed
    assert "fort_gath1_1_xi" in changed
    assert (
        "fort_gath1_1_coef(fort_gath1_start1((p) - fort_gath1_start1_lb1 + 1)"
        " + (j))"
    ) in changed


def test_gathered_version_leaves_binding_to_original():
    source = WALLS_HELPER.replace("result(s)", "bind(c) result(s)")
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert "function interp(p) bind(c) result(s)" in changed
    assert changed.count("bind(c)") == 1
    assert "function interp_fort_gath1(p, " in changed
    assert changed.count("result(s)") == 2


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "result(s)",
            "result(s) bind(c, name='interp_c')",
            "has a BIND(C, NAME=...) clause and cannot be versioned",
        ),
        (
            "end function",
            dedent("""\
                contains
                  pure subroutine other
                  end subroutine
                end function"""),
            "holds internal routines and cannot be versioned",
        ),
        (
            "result(s)\n  integer",
            "result(s); integer",
            "has a header sharing a line with another statement",
        ),
        (
            ":: p\n  integer",
            ":: p; integer",
            "has a declaration or END statement sharing a line with another statement",
        ),
    ],
)
def test_gathering_keeps_helper_without_version(old, new, reason):
    source = WALLS_HELPER.replace(old, new)
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert changed == source
    assert [record.get("reason") for record in records] == [
        f"walls::interp {reason}"
    ]


def test_gathers_lists_read_in_direct_and_nested_helpers():
    for call in ("first_coef(i)", "twice_first_coef(i)"):
        source = WALLS.replace("w(i) = s", f"w(i) = s + {call}").replace(
            "subroutine interpolate()",
            CALLED + "subroutine interpolate()",
        )
        changed, records = _gather_one(source, ["walls::interpolate"])
        assert [record.get("lists") for record in records] == [["points%ip"]]
        assert "first_coef_fort_gath1(" in changed
        if "twice_" in call:
            assert "twice_first_coef_fort_gath1(" in changed


def test_refuses_helper_whose_table_is_shadowed_in_caller():
    shadowed = WALLS_HELPER.replace(
        "  integer :: i\n",
        "  integer :: i\n  type(point), allocatable :: points(:)\n",
    )
    changed, records = _gather_one(shadowed, ["walls::interpolate"])
    assert changed == shadowed
    assert "not visible in walls::interpolate" in records[0].get("reason", "")


def test_gathers_rank_two_table_read_inside_helper():
    source = (RESIDENT / "list_gathers/rank_two/helper.f90").read_text()
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert "lbound(fort_gath1_start1, 1)" in changed
    assert "lbound(fort_gath1_start1, 2)" in changed
    assert (
        "fort_gath1_start1((p) - fort_gath1_start1_lb1 + 1, "
        "(q) - fort_gath1_start1_lb2 + 1)"
    ) in changed


WALLS_WITH_WRITER = WALLS.replace(
    "end module",
    dedent("""\
        subroutine update_coefs(n)
          integer, intent(in) :: n
          integer :: j
          do j = 1, n
            points(1)%ip(j)%coef = 2.0d0 * points(1)%ip(j)%coef
          end do
        end subroutine
        end module"""),
)


def test_refuses_gather_when_another_entry_writes_gathered_field(tmp_path):
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        {"walls.f90": WALLS_WITH_WRITER},
        ("walls::interpolate", "walls::update_coefs"),
    )
    (record,) = prepared["gathered_lists"]
    assert record["compiled"] is False
    assert (
        "an entry writes a gathered field on the device: stencil_point%coef"
        in record["reason"]
    )
    text = prepared_texts["walls.f90"]
    assert "logical, parameter :: fort_gath1_compiled = .false.\n" in text

    # The original nest stays with the host because an entry writes a
    # gathered field on the device, not because its statements choose its
    # list.
    assert [
        (item["routine"], item["reason"])
        for item in prepared["selection"]["rejected"]
    ] == [
        (
            "walls::interpolate",
            "an entry writes a gathered field on the device: "
            "stencil_point%coef",
        )
    ]


@pytest.mark.parametrize("renamed", [False, True])
def test_device_writer_matches_declared_list_type(tmp_path, renamed):
    declaration = (
        "use walls, only: sample => stencil_point"
        if renamed
        else dedent("""\
            type stencil_point
              real(8) :: coef
            end type
            """)
    )
    writer = dedent("""\
        module other
        {declaration}
        contains
        subroutine change(values)
          type({type_name}), intent(inout), contiguous :: values(:)
          integer :: j
          do j = 1, size(values)
            values(j)%coef = 2.0d0
          end do
        end subroutine
        end module
        """).format(
        declaration=declaration,
        type_name="sample" if renamed else "stencil_point",
    )
    prepared, _ = prepare_sources(
        tmp_path,
        {"walls.f90": WALLS + writer},
        ("walls::interpolate", "other::change"),
    )
    (record,) = prepared["gathered_lists"]
    assert record["compiled"] == (not renamed)
    assert prepared["selection"]["entries"] >= 1


@pytest.mark.parametrize(
    ("gathered", "written", "same"),
    [
        ("walls::point%n", "walls::point%n", True),
        ("walls::point%n", "other::point%n", False),
        ("walls::point%n", "point%n", True),
        # A type that a main program declares has no module of its own.
        ("::point%n", "$program::point%n", True),
        ("::point%n", "walls::point%xi", False),
    ],
)
def test_device_writer_of_type_outside_module_matches_by_type_name(
    gathered, written, same
):
    from compiler.resident.project import _is_same_field

    assert _is_same_field(gathered, written) == same


def test_host_writes_to_gathered_table_without_bound_field_emit_access(
    tmp_path,
):
    source = RESIDENT / "list_gathers/host_writes/walls.f90"
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        (source,),
        ("walls::interpolate", "walls::drive"),
    )
    assert [r["compiled"] for r in prepared["gathered_lists"]] == [True]
    text = prepared_texts["walls.f90"]
    assert "fort_gath1_key" in text
    _, drive = text.split("subroutine drive()")
    assert drive.count("call resident%publish()") == 4
    before, _ = text.split("allocate(points(1)%ip, source=")
    assert (
        "call resident%publish()"
        in before.split("deallocate(points(1)%ip)")[-1]
    )


DUMMY_TABLE_SOURCE = RESIDENT / "list_gathers/dummy_table.f90"
DUMMY_TABLE = DUMMY_TABLE_SOURCE.read_text()


def test_guard_list_gathers_handles_dummy_and_skips_local_table():
    from compiler.resident.list_gathers import guard_list_gathers

    changed, records = _gather_one(DUMMY_TABLE, ["walls::interpolate"])
    guarded = guard_list_gathers(changed, records)
    assert "fort_gath1_key" in guarded
    assert "fort_gath1_cacheable" in guarded
    assert "if (allocated(points)) then" in guarded
    assert "if (size(points) > 0) then" in guarded
    assert "if (is_contiguous(points)) then" in guarded
    assert "allocated(points) .and. size(points)" not in guarded

    local_source = DUMMY_TABLE.replace(
        "subroutine interpolate(points)\n"
        "  type(point), allocatable, intent(in) :: points(:)",
        "subroutine interpolate()\n  type(point), allocatable :: points(:)",
    )
    changed_local, records_local = _gather_one(
        local_source, ["walls::interpolate"]
    )
    assert guard_list_gathers(changed_local, records_local) == changed_local


def test_change_of_unallocated_table_moves_key_of_gathered_copies(tmp_path):
    # A routine outside the sources builds each step's table while it has
    # none: the table may stand where the last step's did.
    walls = DUMMY_TABLE.replace(
        "contains",
        dedent("""\
            interface
              subroutine build(t, v)
                import :: point
                type(point), allocatable, intent(inout) :: t(:)
                real(8), intent(in) :: v
              end subroutine
            end interface
            contains
            subroutine step(v)
              real(8), intent(in) :: v
              type(point), allocatable :: a(:)
              call build(a, v)
              call interpolate(a)
            end subroutine
            subroutine drive()
              !$fort enter
              call step(1.0d0)
              call step(2.0d0)
              !$fort leave
            end subroutine"""),
        1,
    )
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        {"walls.f90": walls},
        ("walls::interpolate", "walls::drive"),
        outside_code=("build",),
    )
    assert [r["compiled"] for r in prepared["gathered_lists"]] == [True]
    text = prepared_texts["walls.f90"]
    step = text[text.index("subroutine step") : text.index("call build(a, v)")]
    lines = [line.strip() for line in step.splitlines()]
    assert "fort_host1 = allocated(a)" in lines
    assert "if (fort_host1) then" in lines
    assert "call resident%host_objects(.true., c_loc(a)" in step
    assert lines[-2] == (
        "if (fort_host .and. .not. fort_host1) call resident%host_gives_elements()"
    )


def test_guard_list_gathers_does_not_cache_unallocated_module_table():
    from compiler.resident.list_gathers import guard_list_gathers

    changed, records = _gather_one(WALLS, ["walls::interpolate"])
    guarded = guard_list_gathers(changed, records)
    assert "if (.not. allocated(points)) fort_gath1_cacheable = .false." in (
        guarded
    )


def test_forwarding_helper_must_see_same_field_kind():
    wrapper = dedent("""\
        pure real(8) function outer(p) result(s)
          integer, parameter :: wp = 4
          integer, intent(in) :: p
          s = interp(p)
        end function
        """)
    source = (
        WALLS_HELPER.replace(
            "implicit none", "implicit none\ninteger, parameter :: wp = 8"
        )
        .replace("real(8) :: coef", "real(wp) :: coef")
        .replace(
            "subroutine interpolate()", wrapper + "subroutine interpolate()"
        )
        .replace("w(i) = interp(i)", "w(i) = outer(i)")
    )
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert "another constant in walls::outer" in records[0].get("reason", "")
    assert changed == source


def test_refuses_helper_whose_field_kind_differs_from_defining_module():
    source = (RESIDENT / "list_gathers/shadowed_kind.f90").read_text()
    changed, records = _gather_one(source, ["walls::interpolate"], [TYPES])
    assert changed == source
    assert "another constant in walls::interp than in types" in records[0].get(
        "reason", ""
    )


def test_gathers_helper_whose_table_is_use_renamed():
    source = (RESIDENT / "list_gathers/renamed_table.f90").read_text()
    changed, records = _gather_one(source, ["walls::interpolate"])
    assert [record.get("lists") for record in records] == [["points%ip"]]
    assert (
        "fort_gath1_1_coef(fort_gath1_start1((p) - fort_gath1_start1_lb1 + 1)"
        " + (j))"
    ) in changed


# The Helper of WALLS_HELPER, with the table, in a source of its own.
SPLIT_WALLS = (RESIDENT / "list_gathers/split/walls.f90").read_text()

# The selected routine of WALLS_HELPER, in another source.
SPLIT_DRIVER = (RESIDENT / "list_gathers/split/driver.f90").read_text()


def _prepare_sources(tmp_path, texts, routines):
    """
    Prepare paths or generated sources with the selected ``routines``.
    """
    return prepare_sources(
        tmp_path,
        {f"{name}.f90": source for name, source in texts.items()},
        routines,
        minimum_nests=0,
    )


def _run_split(directory, texts):
    """
    Build the sources ``texts`` with INTERPOLATING, which also uses the module
    ``driver``, run it, and return what it prints.
    """
    directory.mkdir()
    program = INTERPOLATING.read_text().replace(
        "use walls\n", "use walls\nuse driver\n"
    )
    files = []
    for name, text in [*texts.items(), ("interpolating", program)]:
        (directory / f"{name}.f90").write_text(text)
        files.append(f"{name}.f90")
    subprocess.run(
        [require_fortran(), "-O0", "-fcheck=all", *files, "-o", "run"],
        cwd=directory,
        check=True,
        capture_output=True,
        text=True,
    )
    return subprocess.run(
        ["./run"], cwd=directory, check=True, capture_output=True, text=True
    ).stdout


def _check_same_output(tmp_path, texts, gathered):
    """Gathered sources print what the original ones do."""
    original = _run_split(tmp_path / "original", texts)
    assert _run_split(tmp_path / "gathered", gathered) == original
    assert len(original.splitlines()) == 3


def _list_gathered(records):
    """List the source, the lists and the Versions of each gathering."""
    return [
        (source, record.get("lists"), record.get("versions"))
        for source, record in records
    ]


def test_generic_call_does_not_reach_module_helper():
    walls = SPLIT_WALLS.replace(
        "contains",
        dedent("""\
            interface interp
              module procedure interp
            end interface
            contains"""),
    )
    texts = {"walls": walls, "driver": SPLIT_DRIVER}
    assert gather_lists(texts, ["driver::interpolate"]) == (texts, [])


def test_gathered_version_skips_names_in_caller_and_callee():
    texts = {
        "walls": SPLIT_WALLS.replace(
            "integer :: j", "integer :: j, INTERP_fort_GATH1"
        ),
        "driver": SPLIT_DRIVER.replace(
            "integer :: i",
            "integer :: i, fort_gath1_helper1, fort_gath1_helper1_3",
        ),
    }
    _, records = gather_lists(texts, ["driver::interpolate"])
    assert _list_gathered(records) == [
        ("driver", ["points%ip"], ["walls::fort_gath1_helper1_2"])
    ]


def test_gathers_lists_that_helper_of_another_source_reads(tmp_path):
    texts = {"walls": SPLIT_WALLS, "driver": SPLIT_DRIVER}
    gathered, records = gather_lists(texts, ["driver::interpolate"])
    assert _list_gathered(records) == [
        ("driver", ["points%ip"], ["walls::interp_fort_gath1"])
    ]

    # The Version stands beside the Helper, and the selected routine uses it.
    assert "  public :: interp_fort_gath1\n" in gathered["walls"]
    assert (
        "function interp_fort_gath1(p, fort_gath1_start1" in gathered["walls"]
    )
    assert "use walls, only: interp_fort_gath1\n" in gathered["driver"]
    assert "w(i) = interp_fort_gath1(i, fort_gath1_start1" in gathered["driver"]
    _check_same_output(tmp_path, texts, gathered)


# A Helper that reads no list but calls interp, which does.
TWICE = dedent("""\
    pure real(8) function twice(p) result(s)
      integer, intent(in) :: p
      s = 2 * interp(p)
    end function
    """)


def test_gathers_lists_that_nested_helper_of_another_source_reads(tmp_path):
    texts = {
        "walls": SPLIT_WALLS.replace("end module", TWICE + "end module"),
        "driver": SPLIT_DRIVER.replace("w, interp", "w, twice").replace(
            "interp(i)", "twice(i)"
        ),
    }
    gathered, records = gather_lists(texts, ["driver::interpolate"])
    assert _list_gathered(records) == [
        ("driver", ["points%ip"], ["walls::twice_fort_gath1"])
    ]
    assert "s = 2 * interp_fort_gath1(p, fort_gath1_start1" in gathered["walls"]
    assert "public :: interp_fort_gath1" not in gathered["walls"]
    _check_same_output(tmp_path, texts, gathered)


# The table of SPLIT_WALLS without its Helper.
TABLE_WALLS = (RESIDENT / "list_gathers/table/walls.f90").read_text()

# The Helper that reads the lists of walls.
STENCILS = (RESIDENT / "list_gathers/table/stencils.f90").read_text()

# The Helper that the selected routine calls.
OUTER = (RESIDENT / "list_gathers/table/outer.f90").read_text()

OUTER_DRIVER = (RESIDENT / "list_gathers/table/driver.f90").read_text()


def test_gathers_lists_that_helper_of_third_module_reads(tmp_path):
    texts = {
        "walls": TABLE_WALLS,
        "stencils": STENCILS,
        "outer": OUTER,
        "driver": OUTER_DRIVER,
    }
    gathered, records = gather_lists(texts, ["driver::interpolate"])
    assert _list_gathered(records) == [
        (
            "driver",
            ["points%ip"],
            ["outer::twice_fort_gath1", "stencils::interp_fort_gath1"],
        )
    ]
    assert "  public :: interp_fort_gath1\n" in gathered["stencils"]
    assert "  use stencils, only: interp_fort_gath1\n" in gathered["outer"]
    assert "use outer, only: twice_fort_gath1\n" in gathered["driver"]
    _check_same_output(tmp_path, texts, gathered)


# The kind of the field coef, which walls names wp.
KIND_WALLS = SPLIT_WALLS.replace(
    "implicit none\n", "implicit none\ninteger, parameter :: wp = 8\n", 1
).replace("real(8) :: coef", "real(wp) :: coef")


@pytest.mark.parametrize(
    ("walls", "driver", "reason"),
    [
        (
            SPLIT_WALLS,
            SPLIT_DRIVER.replace(
                "use walls, only: points, w, interp",
                "use walls, only: point, w, interp\n"
                "  type(point), allocatable :: points(:)",
            ),
            "the table points read in walls::interp is not visible in "
            "driver::interpolate",
        ),
        (
            KIND_WALLS,
            SPLIT_DRIVER.replace(
                "implicit none\n",
                "implicit none\ninteger, parameter :: wp = 4\n",
            ),
            "the kind wp of the field coef is another constant in "
            "driver::interpolate than in walls",
        ),
        (
            SPLIT_WALLS,
            SPLIT_DRIVER.replace(
                "w(i) = interp(i)",
                "w(i) = interp(i)\n    points(i)%ip(1)%coef = 0",
            ),
            "the nest assigns the table of the lists: points",
        ),
        (
            SPLIT_WALLS,
            SPLIT_DRIVER.replace("  integer :: i\n", "  integer :: i, walls\n"),
            "driver::interpolate names walls otherwise, and could not use the "
            "module of a version",
        ),
    ],
    ids=[
        "shadowed table",
        "kind",
        "assigned list",
        "module named",
    ],
)
def test_nest_calling_helper_of_another_source_keeps_reason(
    walls, driver, reason
):
    texts = {"walls": walls, "driver": driver}
    gathered, records = gather_lists(texts, ["driver::interpolate"])
    assert gathered == texts
    assert [record.get("reason") for _source, record in records] == [reason]


def test_nest_calling_writing_helper_of_another_source_is_left_alone():
    # Only a PURE Helper gets a Version that reads copies.
    texts = {
        "walls": SPLIT_WALLS.replace(
            "pure real(8) function interp", "real(8) function interp"
        ).replace("  s = 0\n", "  points(p)%ip(1)%coef = 0\n  s = 0\n"),
        "driver": SPLIT_DRIVER,
    }
    assert gather_lists(texts, ["driver::interpolate"]) == (texts, [])


# The Helper takes the point itself and stands in another source than the
# selected routine, which knows it, and the table, by other names.
ELEMENT_WALLS_SOURCE = RESIDENT / "list_gathers/element/walls.f90"
ELEMENT_WALLS = ELEMENT_WALLS_SOURCE.read_text()

ELEMENT_DRIVER_SOURCE = RESIDENT / "list_gathers/element/driver.f90"
ELEMENT_DRIVER = ELEMENT_DRIVER_SOURCE.read_text()


@pytest.mark.parametrize(
    "header",
    [
        "pure real(8) function interp_point(p, f) result(s)",
        "pure function interp_point(p, f) result(s)\n  real(8) :: s",
    ],
    ids=["typed header", "typed result"],
)
def test_nest_calling_element_helper_of_another_source_becomes_entry(
    tmp_path, header
):
    texts = {
        "walls": ELEMENT_WALLS.replace(
            "pure real(8) function interp_point(p, f) result(s)", header
        ),
        "driver": ELEMENT_DRIVER,
    }
    prepared, _ = _prepare_sources(tmp_path, texts, ("driver::interpolate",))
    assert prepared["selection"]["rejected"] == []
    assert prepared["selection"]["entries"] == 1
    assert [
        (record["routine"], record["lists"], record["compiled"])
        for record in prepared["gathered_lists"]
    ] == [("driver::interpolate", ["pp%ip"], True)]

    # The element Version of the Helper has the gathering Version beside it.
    sources = tmp_path / "prepared/sources"
    version = "interp_point_fort_1_fort_gath1"
    assert f"public :: {version}\n" in (sources / "walls.f90").read_text()
    assert (
        f"use walls, only: {version}\n" in (sources / "driver.f90").read_text()
    )


def test_element_and_gathered_versions_keep_trailing_header_comment(tmp_path):
    suffix = "result(s)  ! no bind(c) here"
    texts = {
        "walls": ELEMENT_WALLS.replace("result(s)", suffix),
        "driver": ELEMENT_DRIVER,
    }
    prepared, _ = _prepare_sources(tmp_path, texts, ("driver::interpolate",))
    assert prepared["selection"]["entries"] == 1
    walls = (tmp_path / "prepared/sources/walls.f90").read_text()
    assert walls.count(suffix) == 3


# The point's Helper hands it on to the Helper beside it that reads its list,
# as ELMM's TIBPoint_Viscosity does to TIBPoint_Interpolate.
NESTED_ELEMENT_WALLS = ELEMENT_WALLS.replace(
    "end module",
    dedent("""\
        pure real(8) function scaled_point(p, f) result(s)
          type(point), intent(in) :: p
          real(8), intent(in) :: f(:)
          s = 2 * interp_point(p, f)
        end function
        end module
        """),
)


def test_nest_calling_nested_element_helper_of_another_source_becomes_entry(
    tmp_path,
):
    texts = {
        "walls": NESTED_ELEMENT_WALLS,
        "driver": ELEMENT_DRIVER.replace(
            "interpolate_one => interp_point", "interpolate_one => scaled_point"
        ),
    }
    prepared, _ = _prepare_sources(tmp_path, texts, ("driver::interpolate",))
    assert prepared["selection"]["rejected"] == []
    assert prepared["selection"]["entries"] == 1
    assert [
        (record["lists"], record["compiled"], record["versions"])
        for record in prepared["gathered_lists"]
    ] == [(["pp%ip"], True, ["walls::scaled_point_fort_1_fort_gath1"])]


def test_nest_after_statement_and_directive_is_gathered(tmp_path):
    # The directive's line goes to the switch around the nest when the parser
    # reads the gathered text.
    text = WALLS_HELPER.replace(
        "  do i = 1, size(points)\n",
        "  w = 0\n  !$omp parallel do\n  do i = 1, size(points)\n",
    )
    prepared, _ = prepare_sources(
        tmp_path, {"walls.f90": text}, ("walls::interpolate",), minimum_nests=0
    )
    assert [
        (record["lists"], record["compiled"])
        for record in prepared["gathered_lists"]
    ] == [(["points%ip"], True)]


# ELMM's kind module, as its immersed-boundary routines use it.
IB_KINDS = RESIDENT / "list_gathers/immersed_boundary/kinds.f90"

# ELMM's immersed boundaries (src/immersedboundary.f90 at ddb426f): each point
# interpolates from a list of its own, of a type that a module of the same
# source declares, and ImmersedBoundary keeps its names PRIVATE unless it says
# otherwise.
IB_MODULES = RESIDENT / "list_gathers/immersed_boundary/immersedboundary.f90"

# ELMM's IBMomentum (src/tsteps.f90 at ddb426f), whose nests stand after
# statements and directive lines.
IB_TIMESTEPS = RESIDENT / "list_gathers/immersed_boundary/tsteps.f90"

# A routine that reaches the lists through TIBPoint_Viscosity, as ELMM's
# SubgridStresses (src/dynamics.f90 at ddb426f) does.
# SubgridStresses writes the viscosity it reads at other points, so its nest
# stays with the host; this one writes another array.
IB_DYNAMICS = RESIDENT / "list_gathers/immersed_boundary/dynamics.f90"


def test_elmm_immersed_boundary_nests_gather_lists_that_helpers_read(tmp_path):
    prepared, prepared_texts = _prepare_sources(
        tmp_path,
        {
            "kinds": IB_KINDS,
            "immersedboundary": IB_MODULES,
            "tsteps": IB_TIMESTEPS,
            "dynamics": IB_DYNAMICS,
        },
        ("timesteps::ibmomentum", "dynamics::viscous"),
    )
    assert prepared["selection"]["rejected"] == []

    # The six nests of IBMomentum and the one of viscous.
    assert prepared["selection"]["entries"] == 7
    assert [
        (
            record["routine"],
            record["lists"],
            record["compiled"],
            record["versions"],
        )
        for record in prepared["gathered_lists"]
    ] == [
        (
            "timesteps::ibmomentum",
            ["up%intpoints"],
            True,
            ["immersedboundary::tibpoint_interpolate_fort_1_fort_gath1"],
        ),
        (
            "timesteps::ibmomentum",
            ["vp%intpoints"],
            True,
            ["immersedboundary::tibpoint_interpolate_fort_2_fort_gath2"],
        ),
        (
            "timesteps::ibmomentum",
            ["wp%intpoints"],
            True,
            ["immersedboundary::tibpoint_interpolate_fort_3_fort_gath3"],
        ),
        (
            "dynamics::viscous",
            ["up%intpoints"],
            True,
            ["immersedboundary::tibpoint_viscosity_fort_1_fort_gath1"],
        ),
    ]

    # The PRIVATE module publishes each Version that another module calls, and
    # the Version for viscous calls one of TIBPoint_Interpolate beside it.
    published = prepared_texts["immersedboundary.f90"]
    for version in (
        "tibpoint_interpolate_fort_1_fort_gath1",
        "tibpoint_interpolate_fort_2_fort_gath2",
        "tibpoint_interpolate_fort_3_fort_gath3",
        "tibpoint_viscosity_fort_1_fort_gath1",
    ):
        assert f"public :: {version}\n" in published
    assert "src = tibpoint_interpolate_fort_" in published


def test_nest_whose_gathered_copies_do_not_compile_says_why(tmp_path):
    # ELMM's SubgridStresses writes the viscosity that TIBPoint_Viscosity
    # reads at the point's interpolation points, in a loop outside OpenMP.
    writing = (
        IB_DYNAMICS.read_text()
        .replace("  !$omp parallel do\n", "")
        .replace("  !$omp end parallel do\n", "")
        .replace(
            "sv(i) = TIBPoint_Viscosity(Up(i), visc)",
            "visc(Up(i)%xi, Up(i)%yj, Up(i)%zk) = "
            "TIBPoint_Viscosity(Up(i), visc)",
        )
    )
    prepared, _ = _prepare_sources(
        tmp_path,
        {
            "kinds": IB_KINDS,
            "immersedboundary": IB_MODULES,
            "dynamics": writing,
        },
        ("dynamics::viscous",),
    )
    (record,) = prepared["gathered_lists"]
    assert record["compiled"] is False

    # The original nest stays with the host because its gathered copies do
    # not compile, not because a helper chooses its list.
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["reason"].startswith(
        "the nest that reads gathered copies does not compile:"
    )
    assert "loop-carried conflict involving" in rejected["reason"]
    assert "visc" in rejected["reason"]
    assert "a helper chooses the list it uses" not in rejected["reason"]


def _add_sibling_loop(walls, assignment):
    """Repeat the interpolation loop and a second loop over v together."""
    start = walls.index("  do i = 1, size(points)")
    end = walls.index("end subroutine", start)
    stepped = dedent("""\
        integer :: t
        do t = 1, 3
        {interpolation}
          do i = 2, size(v)
            {assignment}
          end do
        end do
        """).format(
        interpolation=walls[start:end].rstrip(), assignment=assignment
    )
    return (
        walls[:start].replace("u(:), w(:)", "u(:), w(:), v(:)")
        + indent(stepped, "  ")
        + walls[end:]
    )


LIST_CHOICES = [
    pytest.param(
        WALLS,
        "the statements change which list they use: points(i)%ip",
        id="direct",
    ),
    pytest.param(
        WALLS_HELPER,
        "a helper chooses the list it uses: points(p)%ip",
        id="helper",
    ),
]


@pytest.mark.parametrize(("walls", "choice"), LIST_CHOICES)
def test_list_choice_rejection_matches_saved_device_entries(
    tmp_path, walls, choice
):
    source = tmp_path / "walls.f90"
    source.write_text(walls)
    exported = export_resident_entries(
        [source], ["walls::interpolate"], tmp_path / "exported"
    )
    record = compile_resident_entries(exported, tmp_path / "entries")
    (rejected,) = record["rejected"]
    assert rejected["reason"] == choice
    saved = json.loads((tmp_path / "entries/device-entries.json").read_text())
    assert saved == json.loads(json.dumps(record))


@pytest.mark.parametrize(("walls", "choice"), LIST_CHOICES)
def test_pieces_of_nest_whose_gathered_copies_do_not_compile_keep_reasons(
    tmp_path, walls, choice
):
    native_reasons = {}

    def record_reason(rejected, original):
        native_reasons[rejected["first_line"]] = rejected["reason"]

    prepared, _ = prepare_sources(
        tmp_path,
        {"walls.f90": _add_sibling_loop(walls, "v(i) = v(i-1) + 1")},
        ("walls::interpolate",),
        project_options={"native": record_reason},
        minimum_nests=0,
    )
    (record,) = prepared["gathered_lists"]
    assert record["compiled"] is False

    assert "RAW loop-carried conflict involving v;" in record["reason"]
    selection = prepared["selection"]
    assert "descended" not in selection
    choosing, dependent = selection["rejected"]
    assert choosing["reason"] == f"{choice} ({record['reason']})"
    assert "RAW loop-carried conflict involving v;" in dependent["reason"]
    assert record["reason"] not in dependent["reason"]

    # Only the selection summary adds the failure of the whole gather.
    assert native_reasons == {
        choosing["first_line"]: choice,
        dependent["first_line"]: dependent["reason"],
    }


def test_piece_that_chooses_list_reports_device_writer(tmp_path):
    stepped = _add_sibling_loop(WALLS_WITH_WRITER, "v(i) = u(i) + 1")
    prepared, _ = _prepare_sources(
        tmp_path,
        {"walls": stepped},
        ("walls::interpolate", "walls::update_coefs"),
    )
    (record,) = prepared["gathered_lists"]
    assert record["compiled"] is False
    assert record["reason"] == (
        "an entry writes a gathered field on the device: stencil_point%coef"
    )

    selection = prepared["selection"]
    assert "descended" not in selection

    # The sibling loop and update_coefs both compile.
    assert selection["entries"] == 2
    (choosing,) = selection["rejected"]
    assert choosing["reason"] == (
        "the statements change which list they use: points(i)%ip "
        f"({record['reason']})"
    )
