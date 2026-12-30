"""
Entries over **Owned arrays**, such as `phi(l)%arr`, and the host statements
that share those arrays.
"""

from itertools import product
from textwrap import dedent, indent

import pytest

from compiler.resident.build import FORTRAN_OPTIONS
from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

ROUTINES = ("levels::*",)
SOURCES = RESIDENT / "owned_arrays"


def write_levels(body, *, variables="", declarations="", routines=""):
    """
    Write a module whose routine `run` has `body`.

    The elements of `phi` and `grid` own the arrays `arr` and `rhs`. The
    module also gets `variables` and `routines`, and `run` gets `declarations`.
    """
    return dedent("""\
        module levels
          implicit none
          type lev
            real(8), allocatable :: arr(:,:), rhs(:,:)
          end type
          type(lev), allocatable :: phi(:), grid(:,:)
          type(lev) :: one
        {variables}
        contains
        {routines}
          subroutine run(l, m, n)
            integer, intent(in) :: l, m, n
            integer :: i, j, k, q
        {declarations}
        {body}
          end subroutine
        end module
        """).format(
        variables=indent(dedent(variables), "  "),
        routines=indent(dedent(routines), "  "),
        declarations=indent(dedent(declarations), "    "),
        body=indent(dedent(body), "    "),
    )


def write_user(body, *, names):
    """Write a module whose routine `step` uses `names` of `levels`."""
    return dedent("""\
        module users
          use levels, only: {names}
          implicit none
        contains
          subroutine step(b, l, n)
            real(8), intent(inout) :: b(:,:)
            integer, intent(in) :: l, n
            integer :: i, j
        {body}
          end subroutine
        end module
        """).format(names=names, body=indent(dedent(body), "    "))


def write_nest(array, value=None):
    """Write a Nest over a rank-two array, by default adding one."""
    return dedent(f"""\
        do j = 1, n
          do i = 1, n
            {array}(i,j) = {value or f"{array}(i,j) + 1"}
          end do
        end do
        """)


def write_association(selector, body):
    return dedent("""\
        associate (a => {selector})
        {body}
        end associate
        """).format(selector=selector, body=indent(body, "  "))


def prepare_levels(tmp_path, source):
    """Prepare the module and check that its Fortran compiles."""
    prepared, text = prepare_sources(
        tmp_path, {"levels.f90": source}, ROUTINES
    ).select_source("levels.f90")
    check_prepared_fortran(tmp_path, prepared)
    return prepared, text


def prepare_user(tmp_path, user, **levels):
    """Prepare a module that uses `levels`."""
    prepared, text = prepare_sources(
        tmp_path,
        {"levels.f90": write_levels("", **levels), "users.f90": user},
        ("users::*",),
    ).select_source("users.f90")
    check_prepared_fortran(tmp_path, prepared)
    assert prepared["selection"]["entries"] == 1
    return prepared, text


def check_stays_on_host(tmp_path, source, reason):
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert reason in rejected["reason"]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(write_nest("phi(l)%arr"), id="name"),
        pytest.param(write_nest("phi(1)%arr"), id="literal"),
        pytest.param(write_nest("grid(l,1)%arr"), id="two_indices"),
        pytest.param(
            write_association("phi(l)%arr", write_nest("a")), id="associate"
        ),
        pytest.param(
            write_association(
                "phi(l)%arr", write_nest("a", "phi(l)%arr(i,j) + 1")
            ),
            id="both_names",
        ),
        pytest.param(write_nest("one%arr"), id="scalar_owner"),
    ],
)
def test_nest_over_array_of_one_owner_is_entry(tmp_path, body):
    prepared, _ = prepare_levels(tmp_path, write_levels(body))
    selection = prepared["selection"]
    assert not selection["rejected"]
    assert selection["entries"] == selection["nests"] == 1


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            """\
            do i = 1, n
              q = 1 + mod(i, 2)
              phi(q)%arr(i,1) = 2
            end do
            """,
            "change which element owns the array they use: phi(q)%arr",
            id="assigned_index",
        ),
        pytest.param(
            """\
            do i = 1, n
              do k = 1, 2
                phi(k)%arr(i,1) = 2
              end do
            end do
            """,
            "change which element owns the array they use: phi(k)%arr",
            id="loop_variable",
        ),
        pytest.param(
            write_nest("phi(l)%arr", "phi(l-1)%arr(i,j)"),
            "needs an owner selected by plain scalars or integer literals",
            id="computed_index",
        ),
        pytest.param(
            write_nest("phi(l)%arr", "phi(m)%arr(i,j)"),
            "use the arrays of several elements: phi(l)%arr, phi(m)%arr",
            id="two_names",
        ),
        pytest.param(
            write_nest("phi(l)%arr", "phi(1)%arr(i,j)"),
            "use the arrays of several elements: phi(1)%arr, phi(l)%arr",
            id="name_and_literal",
        ),
        pytest.param(
            write_nest("grid(l,1)%arr", "grid(m,1)%arr(i,j)"),
            "use the arrays of several elements",
            id="two_names_of_two_indices",
        ),
        pytest.param(
            write_nest("b", "phi(1)%arr(i,j) + phi(2)%arr(i,j)"),
            "use the arrays of several elements: phi(1)%arr, phi(2)%arr",
            id="two_literals",
        ),
    ],
)
def test_uncertain_element_keeps_nest_on_host(tmp_path, body, reason):
    source = write_levels(body, declarations="real(8) :: b(n,n)")
    check_stays_on_host(tmp_path, source, reason)


@pytest.mark.parametrize(
    "index",
    ["resident", "resident_require", "fort_resident", "fort_iter_1", "c_short"],
)
def test_index_that_entry_block_hides_keeps_nest_on_host(tmp_path, index):
    """The block imports `c_short` with all of `iso_c_binding`."""
    source = write_levels(
        f"{index} = l\n" + write_nest(f"phi({index})%arr"),
        declarations=f"integer :: {index}",
    )
    check_stays_on_host(tmp_path, source, f"hides {index}, which its nests use")


@pytest.mark.parametrize(
    "declaration",
    ["integer :: c_int", "integer, parameter :: c_int = 3"],
    ids=["variable", "constant"],
)
def test_name_that_entry_block_imports_keeps_nest_on_host(
    tmp_path, declaration
):
    """`c_int` would be a kind in the block, also in the host's loops."""
    bound = "c_int" if "parameter" in declaration else "n"
    variable = "i" if "parameter" in declaration else "c_int"
    nest = dedent(f"""\
        do j = 1, n
          do {variable} = 1, {bound}
            phi(l)%arr({variable},j) = phi(l)%arr({variable},j) + 1
          end do
        end do
        """)
    source = write_levels(nest, declarations=declaration)
    check_stays_on_host(tmp_path, source, "hides c_int, which its nests use")


@pytest.mark.parametrize(
    "use",
    [
        "b(i,j) = shift(b(i,j))",
        "b(i,j) = c_short",
        "b(i,j) = rows(c_short)",
        "if (c_short > 3) print *, i, j",
    ],
    ids=["helper", "scalar", "fixed_element", "host_only_branch"],
)
def test_name_that_call_would_misread_keeps_nest_on_host(tmp_path, use):
    """The block would read its own `c_short` before the Entry starts."""
    nest = dedent(f"""\
        do j = 1, n
          do i = 1, n
            {use}
            phi(l)%arr(i,j) = 1
          end do
        end do
        """)
    shift = dedent("""\
        pure integer function shift(k)
          integer, intent(in) :: k
          shift = k + c_short
        end function
        """)
    variables = dedent("""\
        integer :: c_short = 5, rows(9)
        integer, allocatable :: b(:,:)
        """)
    source = write_levels(nest, variables=variables, routines=shift)
    check_stays_on_host(tmp_path, source, "hides c_short, which its nests use")


def test_helper_named_like_import_keeps_nest_on_host(tmp_path):
    """The block holds the original statements, which call `resident`."""
    helper = dedent("""\
        pure real(8) function resident(x)
          real(8), intent(in) :: x
          resident = x + 1
        end function
        """)
    source = write_levels(
        write_nest("phi(l)%arr", "resident(phi(l)%arr(i,j))"), routines=helper
    )
    check_stays_on_host(tmp_path, source, "hides resident, which its nests use")


def test_literal_kind_that_block_imports_keeps_nest_on_host(tmp_path):
    source = write_levels(
        write_nest("phi(l)%arr", "0.1_c_float"),
        variables="integer, parameter :: c_float = 8",
    )
    check_stays_on_host(tmp_path, source, "hides c_float, which its nests use")


def test_kind_from_iso_c_binding_allows_entry(tmp_path):
    source = write_levels(
        write_nest("phi(l)%arr", "0.1_c_double * real(i, c_double)")
    ).replace(
        "module levels\n", "module levels\n  use, intrinsic :: iso_c_binding\n"
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize("name", ["size", "ubound"])
def test_variable_named_like_intrinsic_of_block_stays_on_host(tmp_path, name):
    """The block asks for the bounds of `phi`, also where no Nest names it."""
    source = write_levels(
        write_nest("phi(l)%arr"), variables=f"integer :: {name} = 3"
    )
    check_stays_on_host(
        tmp_path, source, f"needs the intrinsic function {name}"
    )


def test_name_like_alias_of_helper_variable_keeps_nest_on_host(tmp_path):
    """The block imports `w` of `consts` as `fort_consts_w`."""
    consts = dedent("""\
        module consts
          implicit none
          integer :: w = 40
        contains
          pure integer function shift(k)
            integer, intent(in) :: k
            shift = k + w
          end function
        end module
        """)
    levels = write_levels(
        write_nest("phi(l)%arr", "shift(i) + fort_consts_w"),
        variables="integer :: fort_consts_w = 5",
    ).replace("module levels\n", "module levels\n  use consts, only: shift\n")
    check_stays_on_host(
        tmp_path, consts + levels, "hides fort_consts_w, which its nests use"
    )


@pytest.mark.parametrize(
    ("declaration", "bound", "statement"),
    [
        ("width", "width", ""),
        ("width(:)", "width(1)", ""),
        ("width", "n", "if (width > 3) print *, i, j"),
    ],
    ids=["scalar", "fixed_element", "host_only_branch"],
)
def test_target_value_beside_target_write_keeps_nest_on_host(
    tmp_path, declaration, bound, statement
):
    """The caller may pass a part of `marks` for `width`."""
    update = dedent("""\
        subroutine update(l, n, width)
          integer, intent(in) :: l, n
          integer, target :: {declaration}
          integer :: i, j
          do j = 1, n
            do i = 1, {bound}
              {statement}
              phi(l)%arr(i,j) = phi(l)%arr(i,j) + 1
              marks(i,j) = 7
            end do
          end do
        end subroutine
        """).format(declaration=declaration, bound=bound, statement=statement)
    source = write_levels(
        "",
        variables="integer, allocatable, target :: marks(:,:)",
        routines=update,
    )
    check_stays_on_host(
        tmp_path, source, "a write to a TARGET array may change width"
    )


@pytest.mark.parametrize("attribute", ["pointer", "volatile", "target"])
def test_uncertain_index_keeps_nest_on_host(tmp_path, attribute):
    source = write_levels(
        write_nest("phi(level)%arr"),
        declarations=f"integer, {attribute} :: level",
    )
    check_stays_on_host(tmp_path, source, "needs an owner selected by plain")


@pytest.mark.parametrize(
    "variables",
    [
        "type(lev), allocatable, target :: table(:)",
        "type(lev), pointer :: table(:)",
    ],
)
def test_table_that_pointer_may_reach_keeps_nest_on_host(tmp_path, variables):
    """A read through `p => table(l)%arr` would miss what the Entry wrote."""
    source = write_levels(write_nest("table(l)%arr"), variables=variables)
    check_stays_on_host(tmp_path, source, "uncertain: levels::table")


def test_polymorphic_table_keeps_nest_on_host(tmp_path):
    """In SELECT TYPE its name stands for an object that is not ALLOCATABLE."""
    source = write_levels(write_nest("phi(l)%arr")).replace(
        "type(lev), allocatable :: phi", "class(lev), allocatable :: phi"
    )
    check_stays_on_host(tmp_path, source, "ambiguous: class(lev)")


def write_update(header):
    """
    Write a module whose routine `update` has a Nest over its Dummy argument
    `table`, which `header` declares.
    """
    update = dedent("""\
        subroutine update(table, l, n)
          {header}
          integer, intent(in) :: l, n
          integer :: i, j
        {nest}
        end subroutine
        """).format(
        header=header, nest=indent(write_nest("table(l)%arr"), "  ")
    )
    return write_levels("", routines=update)


@pytest.mark.parametrize(
    "header",
    [
        "type(lev), intent(inout) :: table(:)",
        "type(lev), intent(inout), target :: table(:)",
        "class(lev), intent(inout) :: table(:)",
    ],
)
def test_table_of_caller_keeps_nest_on_host(tmp_path, header):
    """The caller may free its elements, or hand one table over twice."""
    check_stays_on_host(
        tmp_path, write_update(header), "uncertain: argument::table"
    )


def test_dummy_table_beside_module_named_argument_stays_on_host(tmp_path):
    """The resources of Dummy arguments begin with `argument::` too."""
    other = dedent("""\
        module argument
          integer :: unused
        end module
        """)
    source = other + write_update("type(lev), intent(inout) :: table(:)")
    check_stays_on_host(tmp_path, source, "uncertain: argument::table")


MOVES = dedent("""\
    subroutine renew(a)
      real(8), allocatable, intent(out) :: a(:,:)
      allocate(a(2,2), source=0d0)
    end subroutine

    subroutine take(a)
      real(8), allocatable :: a(:,:)
      if (allocated(a)) deallocate(a)
    end subroutine

    subroutine keep(a)
      real(8), allocatable, intent(in) :: a(:,:)
      print *, a(1,1)
    end subroutine

    subroutine resize(table)
      type(lev), allocatable, intent(inout) :: table(:)
      if (allocated(table)) deallocate(table)
    end subroutine
    """)


@pytest.mark.parametrize(
    ("statement", "moved"),
    [
        ("call move_alloc(phi(l)%arr, t)", "arr"),
        ("call move_alloc(to=phi(m)%arr, from=phi(l)%arr)", "arr"),
        ("call move_alloc(one%arr, t)", "arr"),
        ("call renew(phi(l)%arr)", "arr"),
        ("call take(a=phi(l)%arr)", "arr"),
        ("call move_alloc(phi, old)", "levels::phi"),
        ("call resize(phi)", "levels::phi"),
    ],
)
def test_moved_allocation_keeps_nest_on_host(tmp_path, statement, moved):
    """Its next owner can free the array where no Host access stands."""
    source = write_levels(
        write_nest("phi(l)%arr") + statement + "\n",
        declarations="""\
        real(8), allocatable :: t(:,:)
        type(lev), allocatable :: old(:)
        """,
        routines=MOVES,
    )
    prepared, _ = prepare_levels(tmp_path, source)
    reasons = [item["reason"] for item in prepared["selection"]["rejected"]]
    assert f"the sources hand on the allocation of {moved}" in reasons[0]


@pytest.mark.parametrize(
    "statement",
    ["call move_alloc(t, phi(l)%arr)", "call keep(phi(l)%arr)"],
)
def test_allocation_that_stays_with_element_allows_entry(tmp_path, statement):
    source = write_levels(
        write_nest("phi(l)%arr") + statement + "\n",
        declarations="real(8), allocatable :: t(:,:)",
        routines=MOVES,
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


def test_table_of_enclosing_routine_keeps_nest_on_host(tmp_path):
    outer = dedent("""\
        subroutine outer(l, n)
          integer, intent(in) :: l, n
          type(lev) :: table(2)
          allocate(table(l)%arr(n,n))
          call inner()
        contains
          subroutine inner()
            integer :: i, j
        {nest}
          end subroutine
        end subroutine
        """).format(nest=indent(write_nest("table(l)%arr"), "    "))
    source = write_levels("", routines=outer)
    check_stays_on_host(tmp_path, source, "uncertain: levels::outer::table")


@pytest.mark.parametrize("index", ["t", "current"])
def test_helper_that_chooses_element_keeps_nest_on_host(tmp_path, index):
    helper = dedent(f"""\
        pure real(8) function pick(t, i, j)
          integer, intent(in) :: t, i, j
          pick = phi({index})%rhs(i,j)
        end function
        """)
    source = write_levels(
        write_nest("phi(l)%arr", "pick(l, i, j)"),
        variables="integer :: current",
        routines=helper,
    )
    check_stays_on_host(tmp_path, source, "a helper chooses which element owns")


def test_write_overlapping_index_keeps_nest_on_host(tmp_path):
    shared = dedent("""\
        module shared
          implicit none
          integer :: level, marks(4)
          equivalence (level, marks(1))
        end module
        """)
    levels = write_levels(
        """\
        do i = 1, n
          marks(i) = 1
          phi(level)%arr(i,1) = 1
        end do
        """
    ).replace("module levels\n", "module levels\n  use shared\n", 1)
    check_stays_on_host(
        tmp_path, shared + levels, "marks may overlap shared::level"
    )


def test_host_loop_over_levels_leaves_entry_for_each_level(tmp_path):
    source = write_levels(
        """\
        do k = 1, 2
          do j = 1, n
            do i = 1, n
              phi(k)%arr(i,j) = phi(k)%arr(i,j) + 1
            end do
          end do
        end do
        """
    )
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    assert text.index("do k = 1, 2") < text.index("bind_real64(phi(k)%arr")


def test_nests_over_two_levels_become_two_entries(tmp_path):
    body = write_nest("phi(l)%arr") + write_nest("phi(m)%arr")
    prepared, _ = prepare_levels(tmp_path, write_levels(body))
    assert not prepared["selection"]["rejected"]
    assert prepared["selection"]["entries"] == 2


def read_entry_checks(text, use):
    """Read what a block checks before it first names `use`."""
    block = "".join(text.split("fort_resident = resident%active")[1].split())
    return block[: block.index(use)]


@pytest.mark.parametrize("value", ["b(i,j)", "phi(l)%arr(i,j) + 1"])
def test_entry_checks_owner_before_its_array(tmp_path, value):
    # Where `m` is not positive, `phi` need not be allocated nor hold `l`.
    source = write_levels(
        f"""\
        b = 1
        do j = 1, n
          do i = 1, n
            if (m > 0) phi(l)%arr(i,j) = {value}
          end do
        end do
        """,
        declarations="real(8) :: b(n,n)",
    )
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    checks = read_entry_checks(text, "allocated(phi(l)%arr)")
    there = checks.index("allocated(phi)")
    assert there < checks.index("(l)>=lbound(phi,1).and.(l)<=ubound(phi,1)")
    assert "bind_" not in checks


def test_entry_checks_every_index_of_owner(tmp_path):
    source = write_levels(write_nest("grid(l,2)%arr"))
    _, text = prepare_levels(tmp_path, source)
    checks = read_entry_checks(text, "allocated(grid(l,2)%arr)")
    assert "(l)>=lbound(grid,1).and.(l)<=ubound(grid,1)" in checks
    assert "(2)>=lbound(grid,2).and.(2)<=ubound(grid,2)" in checks


def test_helper_reads_array_of_literal_element(tmp_path):
    """The block checks the owner under the name that it has there."""
    helper = dedent("""\
        pure real(8) function pick(i, j)
          integer, intent(in) :: i, j
          pick = phi(2)%arr(i,j)
        end function
        """)
    user = write_user(write_nest("b", "pick(i, j)"), names="pick")
    _, text = prepare_user(tmp_path, user, routines=helper)
    checks = read_entry_checks(text, "(2)%arr")
    name = checks.split("allocated(")[1].split(")")[0]
    assert name != "phi"
    assert f"(2)>=lbound({name},1).and.(2)<=ubound({name},1)" in checks


def test_private_array_read_by_helper_keeps_nest_on_host(tmp_path):
    """The block that calls the Entry cannot name `phi(2)%hidden`."""
    module = dedent("""\
        module levels
          implicit none
          type lev
            real(8), allocatable, private :: hidden(:,:)
          end type
          type(lev), allocatable :: phi(:)
        contains
          pure real(8) function pick(i, j)
            integer, intent(in) :: i, j
            pick = phi(2)%hidden(i,j)
          end function
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "levels.f90": module,
            "users.f90": write_user(
                write_nest("b", "pick(i, j)"), names="pick"
            ),
        },
        ("users::*",),
    )
    check_prepared_fortran(tmp_path, prepared)
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "private in its defining module: hidden" in rejected["reason"]


def test_second_name_of_table_that_block_hides_stays_on_host(tmp_path):
    """The block could write either name of the table."""
    user = write_user(
        write_nest("resident(l)%arr", "phi(l)%arr(i,j) + 1"),
        names="phi, resident => phi",
    )
    prepared, _ = prepare_sources(
        tmp_path,
        {"levels.f90": write_levels(""), "users.f90": user},
        ("users::*",),
    )
    check_prepared_fortran(tmp_path, prepared)
    assert prepared["selection"]["entries"] == 0
    (rejected,) = prepared["selection"]["rejected"]
    assert "hides resident, which its nests use" in rejected["reason"]


def test_renamed_table_keeps_its_local_name(tmp_path):
    body = write_nest("table(l)%arr") + "print *, table(l)%arr(1,1)\n"
    prepared, text = prepare_user(
        tmp_path, write_user(body, names="table => phi")
    )
    checks = read_entry_checks(text, "allocated(table(l)%arr)")
    assert checks.index("allocated(table)") < checks.index("lbound(table,1)")

    (finding,) = prepared["audit"]
    assert finding["access"] == "arrays"
    assert finding["arrays"] == ["table(l)%arr"]
    assert "allocated(table)" in text.split("end do")[-1]


def audit_after_nest(tmp_path, statement, *, declarations=""):
    """Audit a host statement that follows a Nest over `phi(l)%arr`."""
    source = write_levels(
        write_nest("phi(l)%arr") + statement + "\n", declarations=declarations
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    return [(item["access"], item["arrays"]) for item in prepared["audit"]]


@pytest.mark.parametrize(
    ("statement", "array"),
    [
        ("print *, phi(l)%arr(1,1)", "phi(l)%arr"),
        ("phi(l)%arr(1,1) = 3", "phi(l)%arr"),
        ("print *, phi(m)%arr(1,1)", "phi(m)%arr"),
        ("phi(2)%arr(1,1) = 3", "phi(2)%arr"),
        ("deallocate(phi(l)%arr)", "phi(l)%arr"),
        (
            "associate (b => phi(l))\nb%arr(1,1) = 3\nend associate",
            "phi(l)%arr",
        ),
    ],
)
def test_host_statement_asks_for_array_of_its_element(
    tmp_path, statement, array
):
    assert audit_after_nest(tmp_path, statement) == [("arrays", [array])]


@pytest.mark.parametrize(
    "statement",
    [
        "one = phi(l)",
        "phi(l) = one",
        "phi = phi(2:1:-1)",
        "deallocate(phi)",
        "print *, phi(l+1)%arr(1,1)",
    ],
)
def test_statement_without_named_array_publishes(tmp_path, statement):
    ((access, _),) = audit_after_nest(tmp_path, statement)
    assert access == "publish"


@pytest.mark.parametrize("index", ["resident", "fort_host"])
def test_index_named_like_runtime_import_publishes(tmp_path, index):
    """The block of Host access hides the index behind a name of its own."""
    statement = f"{index} = 1\nprint *, phi({index})%arr(1,1)"
    assert audit_after_nest(
        tmp_path, statement, declarations=f"integer :: {index}"
    ) == [("publish", [])]


def test_other_component_needs_no_host_access(tmp_path):
    statement = "print *, one%arr(1,1), size(phi(l)%arr), allocated(phi)"
    assert audit_after_nest(tmp_path, statement) == []


def write_work(before="", after="deallocate(work)"):
    """Write Nests over a level and a local array `work`."""
    return dedent("""\
        allocate(work(n,n))
        {before}
        {fill}
        {store}
        {after}
        """).format(
        before=before,
        fill=write_nest("work", "3 * phi(l)%arr(i,j)"),
        store=write_nest("phi(l)%arr", "work(i,j)"),
        after=after,
    )


@pytest.mark.parametrize(
    "body",
    [
        write_work(after=""),
        write_work(after="if (n > 3) then\ndeallocate(work)\nend if"),
        write_work(before="if (n > 9) return"),
        write_work(after="read (5, *, end=9) q\ndeallocate(work)\n9 continue"),
        write_work(after="deallocate(work)\nwork = phi(l)%arr"),
        write_work(before="call renew(work)"),
        write_work()
        + dedent("""\
            call restore()
            contains
            subroutine restore()
              allocate(work(n,n))
            end subroutine
            """),
    ],
    ids=[
        "never",
        "sometimes",
        "not_after_return",
        "not_at_end",
        "again",
        "handed_on",
        "again_in_internal_routine",
    ],
)
def test_local_array_freed_unnoticed_keeps_nests_on_host(tmp_path, body):
    """A later level at its address would find the values of `work`."""
    source = write_levels(
        body,
        declarations="real(8), allocatable :: work(:,:)",
        routines=MOVES,
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 0
    reasons = [item["reason"] for item in prepared["selection"]["rejected"]]
    assert all(
        "may free work where no Host access" in reason for reason in reasons
    )


def test_local_array_with_paired_deallocation_allows_entry(tmp_path):
    source = write_levels(
        write_work(), declarations="real(8), allocatable :: work(:,:)"
    )
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    assert "resident%release(work)" in text


STORES = dedent("""\
    type store
      real(8), allocatable :: b(:,:)
    contains
      procedure :: reset
    end type
    type coef
      real(8) :: scale
    end type
    type shelf
      type(store) :: first
      type(coef) :: second
      real(8) :: weights(8,8)
    end type
    type(coef), allocatable :: coefs(:)
    type(store) :: fixed
    type(shelf) :: around
    real(8), allocatable :: work(:,:)
    """)


RESETS = dedent("""\
    subroutine reset(self)
      class(store), intent(out) :: self
      allocate(self%b(2,2), source=0d0)
    end subroutine

    subroutine renew(a)
      real(8), allocatable, intent(out) :: a(:,:)
      allocate(a(2,2), source=0d0)
    end subroutine

    subroutine clear(a)
      type(shelf), intent(out) :: a
    end subroutine

    subroutine start(a)
      type(coef), intent(out) :: a
      a%scale = 1
    end subroutine
    """)


@pytest.mark.parametrize(
    ("array", "statement"),
    [
        ("work", "call move_alloc(work, t)"),
        ("work", "call renew(work)"),
        ("fixed%b", "call move_alloc(fixed%b, t)"),
        ("fixed%b", "call fixed%reset()"),
        ("fixed%b", "call reset(fixed)"),
        ("around%first%b", "call reset(around%first)"),
        ("around%first%b", "call clear(around)"),
    ],
)
def test_module_array_that_call_frees_keeps_nest_on_host(
    tmp_path, array, statement
):
    """No Host access stands where the call frees it or hands it on."""
    source = write_levels(
        write_nest("phi(l)%arr", f"{array}(i,j)") + statement + "\n",
        variables=STORES,
        declarations="real(8), allocatable :: t(:,:)",
        routines=RESETS,
    )
    check_stays_on_host(tmp_path, source, f"may free {array} where no Host")


@pytest.mark.parametrize(
    "value",
    [
        "one%arr(i,j) + work(i,j)",
        "coefs(l)%scale",
        "around%weights(i,j)",
        "around%second%scale",
    ],
    ids=["other_type", "field_of_table", "fixed_size", "scalar_of_object"],
)
def test_module_array_that_no_call_frees_allows_entry(tmp_path, value):
    """INTENT(OUT) frees only ALLOCATABLE components of the object."""
    source = write_levels(
        write_nest("phi(l)%arr", value)
        + "call fixed%reset()\ncall start(coefs(l))\ncall clear(around)\n",
        variables=STORES,
        routines=RESETS,
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


def write_cells(variables="", declarations=""):
    """Write Nests over a level and the field `old` of `cells`."""
    copy = dedent("""\
        do i = 1, n
          cells(i)%old = phi(l)%arr(i,1)
        end do
        do i = 1, n
          phi(l)%arr(i,1) = 3 * cells(i)%old
        end do
        """)
    return write_levels(
        copy,
        variables="type cell\n  real(8) :: old\nend type\n" + variables,
        declarations=declarations,
    )


def test_field_of_local_objects_keeps_nests_on_host(tmp_path):
    source = write_cells(declarations="type(cell) :: cells(n)")
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 0


def test_field_of_module_objects_allows_entry(tmp_path):
    source = write_cells(variables="type(cell), allocatable :: cells(:)")
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


HOLDER = dedent("""\
    type cell
      real(8) :: x = 1, y = 2
    end type
    type holder
      real(8), allocatable :: b(:,:)
    contains
      procedure :: smooth
      procedure :: apply => smooth
    end type
    type(cell) :: cells(8,8)
    type(holder) :: fixed
    real(8), target :: plain(8,8)
    """)


def write_relax(call, *, dummy="b(:,:)"):
    """
    Write a Nest over a level and a Dummy array, which `relax` gives by `call`.

    `forward` hands its own Dummy array on. `smooth` is type-bound.
    """
    return dedent("""\
        subroutine relax(l, n)
          integer, intent(in) :: l, n
          real(8), allocatable, target :: work(:,:)
          real(8), pointer :: p(:,:)
          real(8), save :: kept(8,8)
          type(holder) :: h, several(2)
          integer :: q(n)
          procedure(update), pointer :: f
        {call}
        end subroutine

        function make(n) result(r)
          integer, intent(in) :: n
          real(8) :: r(n,n)
          r = 1
        end function

        subroutine forward(a, l, n)
          real(8), intent(in) :: a(:,:)
          integer, intent(in) :: l, n
          call update(a, l, n)
        end subroutine

        subroutine update(b, l, n)
          integer, intent(in) :: l, n
          real(8), intent(in) :: {dummy}
          integer :: i, j
        {nest}
        end subroutine

        subroutine smooth(self, l, n)
          class(holder), intent(in) :: self
          integer, intent(in) :: l, n
        end subroutine
        """).format(
        call=indent(dedent(call), "  "),
        dummy=dummy,
        nest=indent(write_nest("phi(l)%arr", "b(i,j)"), "  "),
    )


def count_entries_beside_dummy(tmp_path, call, **options):
    source = write_levels(
        "", variables=HOLDER, routines=write_relax(call, **options)
    )
    prepared, _ = prepare_levels(tmp_path, source)
    return prepared["selection"]["entries"]


@pytest.mark.parametrize(
    "call",
    [
        "call update((plain), l, n)",
        "call update(plain + 1, l, n)",
        "call update(make(n), l, n)",
        "call update(reshape([plain], [8, 8]), l, n)",
        "q = 1\ncall update(plain(q,:), l, n)",
        "allocate(work(n,n), source=0d0)\ncall forward(work, l, n)",
        "allocate(h%b(n,n), source=0d0)\ncall update(h%b, l, n)",
        """\
        allocate(work(n,n), source=0d0)
        p => work
        call update(p, l, n)
        """,
        """\
        allocate(work(n,n), source=0d0)
        f => update
        call f(work, l, n)
        """,
        """\
        allocate(several(1)%b(n,n), source=0d0)
        call update(several(1)%b, l, n)
        """,
        """\
        associate (a => plain + 1)
          call update(a, l, n)
        end associate
        """,
    ],
    ids=[
        "parentheses",
        "expression",
        "function_result",
        "intrinsic_result",
        "vector_subscript",
        "freed_at_return",
        "local_object",
        "pointer",
        "procedure_pointer",
        "local_objects",
        "associated_expression",
    ],
)
def test_dummy_array_that_may_vanish_keeps_nest_on_host(tmp_path, call):
    assert count_entries_beside_dummy(tmp_path, call) == 0


@pytest.mark.parametrize(
    ("actual", "entries"),
    [("phi(l+1)%arr(1:n,1:n)", 0), ("phi(1)%arr(1:n,1:n)", 1)],
)
def test_section_for_contiguous_dummy_needs_named_level(
    tmp_path, actual, entries
):
    """FTC copies a section, but only of an array that it can name."""
    call = f"call update({actual}, l, n)"
    assert count_entries_beside_dummy(tmp_path, call, dummy="b(n,n)") == entries


def test_packed_field_for_dummy_array_keeps_nest_on_host(tmp_path):
    """The compiler hands an explicit-shape Dummy argument a packed copy."""
    call = "call update(cells%x, l, n)"
    assert count_entries_beside_dummy(tmp_path, call, dummy="b(n,n)") == 0


@pytest.mark.parametrize("name", ["smooth", "apply"])
@pytest.mark.parametrize(
    ("passed", "rejected"),
    [("h", ["levels::smooth"]), ("fixed", [])],
    ids=["freed_at_return", "module_object"],
)
def test_nest_beside_passed_object_needs_one_that_lasts(
    tmp_path, name, passed, rejected
):
    routines = write_relax(f"""\
        allocate({passed}%b(n,n), source=0d0)
        call {passed}%{name}(l, n)
        """).replace(
        "  integer, intent(in) :: l, n\nend subroutine\n",
        "  integer, intent(in) :: l, n\n  integer :: i, j\n"
        + indent(write_nest("phi(l)%arr", "self%b(i,j)"), "  ")
        + "end subroutine\n",
    )
    source = write_levels("", variables=HOLDER, routines=routines)
    prepared, _ = prepare_levels(tmp_path, source)
    assert [
        item["routine"] for item in prepared["selection"]["rejected"]
    ] == rejected


def test_function_beside_array_that_lasts_allows_entry(tmp_path):
    """The name of the function is its result, which hides no call."""
    norm = dedent("""\
        real(8) function norm(b, l, n)
          real(8), intent(in) :: b(:,:)
          integer, intent(in) :: l, n
          integer :: i, j
          norm = 1
        {nest}
        end function
        """).format(nest=indent(write_nest("phi(l)%arr", "b(i,j)"), "  "))
    source = write_levels(
        "print *, norm(plain, l, n)",
        variables="real(8), allocatable :: plain(:,:)",
        routines=norm,
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize(
    "call",
    [
        "allocate(work(n,n))\ncall forward(work, l, n)\ndeallocate(work)",
        "call update(plain, l, n)",
        "call update(plain(:,1:n), l, n)",
        "call update(kept, l, n)",
        "call update(cells%x, l, n)",
        "call update(fixed%b, l, n)",
        "call update(phi(l+1)%arr, l, n)",
        """\
        associate (a => plain)
          call update(a, l, n)
        end associate
        """,
    ],
    ids=[
        "freed_by_statement",
        "module_array",
        "section",
        "saved",
        "field",
        "component",
        "level",
        "associate_name",
    ],
)
def test_dummy_array_that_lasts_allows_entry(tmp_path, call):
    assert count_entries_beside_dummy(tmp_path, call) == 1


HAND_OVER = [
    """\
    do i = 1, n
      call update(work, l, n)
      seen(i) = i
    end do
    """,
    "call update(work(1,1), l, n)",
    "if (work(1,1) < 1) call update(work, l, n)",
    "call update(work, l, int(work(1,1)) + n)",
]


@pytest.mark.parametrize(
    "call", HAND_OVER, ids=["point_loop", "first_element", "if", "argument"]
)
def test_local_array_is_released_however_entry_gets_it(tmp_path, call):
    """`relax` names `work` in no Entry of its own."""
    body = "integer :: i\nallocate(work(n,n), source=0d0)\n{}\ndeallocate(work)"
    source = write_levels(
        "",
        variables=HOLDER + "real(8), allocatable :: seen(:)\n",
        routines=write_relax(body.format(dedent(call)), dummy="b(n,n)"),
    )
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    assert "resident%release(work)" in text


def test_one_line_deallocation_elsewhere_allows_entry(tmp_path):
    """The one-line IF has no span of its own for its DEALLOCATE."""
    call = """\
        allocate(h%b(n,n), work(n,n))
        call show(work)
        if (allocated(work)) deallocate(work)
        call update(plain, l, n)
        """
    show = dedent("""\
        subroutine show(b)
          real(8), intent(inout) :: b(:,:)
          b(1,1) = 0
        end subroutine

        """)
    source = write_levels(
        "", variables=HOLDER, routines=show + write_relax(call)
    )
    prepared, _ = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1


def test_array_freed_by_unselected_routine_keeps_nest_on_host(tmp_path):
    """Its DEALLOCATE has no Host access."""
    drives = dedent("""\
        module drives
          use levels, only: update
          implicit none
        contains
          subroutine drive(l, n)
            integer, intent(in) :: l, n
            real(8), allocatable :: work(:,:)
            allocate(work(n,n), source=0d0)
            call update(work, l, n)
            deallocate(work)
          end subroutine
        end module
        """)
    levels = write_levels("", variables=HOLDER, routines=write_relax(""))
    prepared, _ = prepare_sources(
        tmp_path, {"levels.f90": levels, "drives.f90": drives}, ROUTINES
    ).select_source("levels.f90")
    assert prepared["selection"]["entries"] == 0


def write_visit(argument, free=""):
    """Write a Routine that gives another Entry a local array."""
    return dedent("""\
        subroutine visit(n)
          integer, intent(in) :: n
          real(8), allocatable :: work(:,:)
          allocate(work(n,n), source=7d0)
          call look({argument}, n)
          {free}
        end subroutine

        subroutine look(b, n)
          real(8), intent(in) :: b(:,:)
          integer, intent(in) :: n
          integer :: i, j
        {nest}
        end subroutine
        """).format(
        argument=argument,
        free=free,
        nest=indent(write_nest("plain", "b(i,j)"), "  "),
    )


@pytest.mark.parametrize(
    ("array", "visit", "tracks"),
    [
        ("phi(l)%arr", write_visit("work"), True),
        ("phi(l)%arr", write_visit("work + 1"), True),
        ("phi(l)%arr", write_visit("work", "deallocate(work)"), False),
        ("one%arr", write_visit("work"), False),
        (
            "phi(l)%arr",
            write_visit(
                "work", "deallocate(work)\n  call move_alloc(plain, t)"
            ).replace(":: work(:,:)", ":: work(:,:), t(:,:)"),
            True,
        ),
    ],
    ids=[
        "freed_at_return",
        "expression",
        "released",
        "no_owned_array",
        "moved_module_array",
    ],
)
def test_entry_over_level_forgets_array_that_may_have_stood_there(
    tmp_path, array, visit, tracks
):
    """`phi(l)%arr` may get the address that `work` had."""
    source = write_levels(
        write_nest(array),
        variables="real(8), allocatable :: plain(:,:)",
        routines=visit,
    )
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 2
    look, run = text.split("subroutine run")
    assert ("resident%mark_vanishing" in look) is tracks
    assert ("resident%forget_vanished" in run) is tracks


RESTRICT = dedent("""\
    subroutine restrict(fine, coarse, n)
      real(8), intent(in) :: fine(:,:)
      real(8), intent(inout) :: coarse(:,:)
      integer, intent(in) :: n
      integer :: i
      do i = 1, n
        coarse(i,1) = fine(2*i,1)
      end do
    end subroutine
    """)


RELAX = dedent("""\
    real(8) function relax(a, n)
      real(8), intent(inout) :: a(:,:)
      integer, intent(in) :: n
      integer :: i
      do i = 1, n
        a(i,1) = a(i,1) / 2
        plain(i) = plain(i) + 1
      end do
      relax = 1
    end function
    """)


def audit_epoch(
    tmp_path, body, *, own="phi(l)%arr(i,1) = 1", callee=RESTRICT, extra=""
):
    """
    Audit a Routine `down` beside two Entries. One is in `callee`, which gets
    levels, and the other one uses the field `phi%n`. `extra` may have a third.

    Tell whether `down` ends the epoch and whether it publishes.
    """
    down = dedent("""\
        subroutine down(l, m, s, t)
          integer, intent(in) :: l, m
          real(8), intent(inout) :: s, t(:)
          integer :: k
        {body}
        end subroutine
        """).format(body=indent(dedent(body), "  "))
    nest = f"do i = 1, phi(l)%n\n  {own}\nend do\n"
    source = write_levels(
        nest,
        routines=callee + extra + down,
        variables="""\
        type part
          real(8) :: weight
        end type
        type store
          real(8), allocatable :: b(:)
        end type
        type(part) :: parts(8)
        type(store) :: fixed
        real(8), allocatable :: plain(:), seen(:)
        """,
    ).replace("  type lev\n", "  type lev\n    integer :: n\n")
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 2 + bool(extra)
    down = text.split("subroutine down")[1].split("end subroutine")[0]
    return "resident%end_epoch" in down, "resident%publish" in down


@pytest.mark.parametrize(
    ("body", "publishes"),
    [
        ("call restrict(phi(l)%arr, phi(l+1)%arr, m)", True),
        (
            """\
            do k = 1, m
              call restrict(phi(k)%arr, phi(k+1)%arr, 2)
            end do
            """,
            True,
        ),
        ("call restrict(phi(l)%arr, phi(m)%arr, size(phi(l)%arr, 1))", False),
        (
            """\
            do k = lbound(phi(l)%arr, 1), ubound(phi(l)%arr, 1)
              call restrict(phi(l)%arr, phi(m)%arr, k)
            end do
            """,
            False,
        ),
        (
            """\
            do k = 1, phi(l)%n
              call restrict(phi(l)%arr, phi(m)%arr, k)
            end do
            """,
            False,
        ),
    ],
    ids=["computed_level", "level_loop", "inquiry", "bounds", "field_bound"],
)
def test_calls_between_levels_keep_epoch(tmp_path, body, publishes):
    """Only the arrays of the levels are handed on, not the levels."""
    assert audit_epoch(tmp_path, body) == (False, publishes)


@pytest.mark.parametrize("own", ["phi(l)%arr(i,1) = 1", "plain(i) = 1"])
def test_loop_bound_read_from_array_keeps_epoch(tmp_path, own):
    """It does so too where no Entry binds an Owned array."""
    body = """\
        do k = 1, phi(1)%n
          call restrict(phi(k)%arr, phi(m)%arr, 2)
        end do
        """
    ends, _ = audit_epoch(tmp_path, body, own=own)
    assert not ends


READ_AFTER_ENTRY = [
    """\
    do while (phi(l+1)%arr(1,1) < 10)
      call restrict(phi(l)%arr, phi(l+1)%arr, m)
    end do
    """,
    """\
    do k = 1, m
      call restrict(phi(k)%arr, phi(k+1)%arr, 2)
      seen(k) = phi(k+1)%arr(1,1)
    end do
    """,
    """\
    do k = 1, m
      call restrict(phi(k)%arr, phi(k+1)%arr, 2)
      seen(k) = phi(1)%arr(1,1)
    end do
    """,
]


READ_AFTER_CALL = [
    "if (relax(phi(l+1)%arr, m) > 0) s = plain(1)",
    """\
    if (relax(phi(l+1)%arr, m) < 0) then
      s = 0
    else if (plain(1) > 2) then
      s = 1
    end if
    """,
    """\
    do k = 1, m
      s = s + relax(phi(l+1)%arr, m)
      seen(k) = plain(1)
    end do
    """,
    """\
    do k = 1, m
      s = s + relax(phi(1)%arr, m)
      seen(k) = plain(1)
    end do
    """,
    """\
    do k = 1, m
      call sweep(l, m)
      seen(k) = plain(1)
    end do
    """,
]


SWEEP = dedent("""\
    subroutine sweep(l, n)
      integer, intent(in) :: l, n
      real(8) :: norm
      norm = relax(phi(l)%arr, n)
    end subroutine
    """)


@pytest.mark.parametrize(
    "body",
    READ_AFTER_CALL,
    ids=["if", "else_if", "computed_level", "fixed_level", "nested_call"],
)
def test_read_of_array_that_entry_behind_call_changes_ends_epoch(
    tmp_path, body
):
    """`relax` changes `plain` after the values are published."""
    ends, _ = audit_epoch(tmp_path, body, callee=RELAX + SWEEP)
    assert ends


@pytest.mark.parametrize("levels", ["1 2", "k k+1"])
def test_read_of_array_that_no_entry_behind_call_changes_keeps_epoch(
    tmp_path, levels
):
    fine, coarse = levels.split()
    body = f"""\
        do k = 1, m
          call restrict(phi({fine})%arr, phi({coarse})%arr, 2)
          seen(k) = plain(1)
        end do
        """
    ends, _ = audit_epoch(tmp_path, body, own="phi(l)%arr(i,1) = plain(i)")
    assert not ends


OBJECTS = dedent("""\
    subroutine double(level)
      type(lev), intent(inout) :: level
      integer :: i
      do i = 1, level%n
        level%arr(i,1) = 2 * level%arr(i,1)
      end do
    end subroutine
    """)


HAND_LEVELS = [
    "call double(phi(l))\ncall double(phi(m))",
    """\
    do k = 1, m
      call double(phi(k))
      seen(k) = k
    end do
    """,
    """\
    do k = 1, m
      call double(phi(k))
      seen(k) = seen(k) + plain(1)
    end do
    """,
    """\
    do k = 1, m
      associate (level => phi(k))
        call double(level)
      end associate
      seen(k) = k
    end do
    """,
]


@pytest.mark.parametrize("own", ["phi(l)%arr(i,1) = 1", "plain(i) = 1"])
@pytest.mark.parametrize(
    "body",
    HAND_LEVELS,
    ids=["calls", "loop", "loop_reading_array", "associate"],
)
@pytest.mark.parametrize("intent", [", intent(inout)", "", ", intent(out)"])
def test_level_handed_whole_keeps_epoch(tmp_path, body, own, intent):
    """`double` asks for what it uses of the level. An Entry binds `phi%n`."""
    callee = OBJECTS.replace(", intent(inout)", intent)
    assert audit_epoch(tmp_path, body, own=own, callee=callee) == (False, True)


def test_unrelated_field_behind_call_keeps_epoch(tmp_path):
    """`flux` binds a field of its Dummy table, which gets no levels."""
    callee = dedent("""\
        subroutine flux(c)
          type(part), intent(inout) :: c(:)
          integer :: i
          do i = 1, size(c)
            c(i)%weight = c(i)%weight + 1
          end do
        end subroutine

        subroutine double(level)
          type(lev), intent(inout) :: level
          call flux(parts)
          level%arr(1,1) = 2 * level%arr(1,1)
        end subroutine
        """)
    body = "do k = 1, m\n  call double(phi(k))\nend do"
    assert audit_epoch(tmp_path, body, callee=callee) == (False, True)


STALE_BEHIND_CALLS = {
    "component": "call restrict(phi(m)%arr, phi(m+1)%arr, 2)",
    "object": "k = m\ncall double(phi(k))",
}


@pytest.mark.parametrize(
    "call", STALE_BEHIND_CALLS.values(), ids=STALE_BEHIND_CALLS.keys()
)
@pytest.mark.parametrize(
    ("read", "expected"),
    [("phi(2)%arr(1,1)", True), ("size(phi(2)%arr, 1)", False)],
    ids=["value", "inquiry"],
)
def test_loop_reads_level_that_routine_behind_call_hands_on(
    tmp_path, call, read, expected
):
    """`up` changes a level that no Host access can name for the loop."""
    up = dedent("""\
        subroutine up(m)
          integer, intent(in) :: m
          integer :: k
        {call}
        end subroutine
        """).format(call=indent(call, "  "))
    body = f"""\
        do k = 1, 3
          call up(1)
          seen(k) = {read}
        end do
        """
    callee = RESTRICT if "restrict" in call else OBJECTS
    ends, _ = audit_epoch(tmp_path, body, callee=callee + up)
    assert ends is expected


def test_loop_reads_component_that_calls_do_not_change(tmp_path):
    """`fixed` is an object of its own, with an array that an Entry binds."""
    body = """\
        do k = 1, m
          call restrict(phi(k)%arr, phi(k+1)%arr, 2)
          seen(k) = fixed%b(1)
        end do
        """
    assert audit_epoch(tmp_path, body, own="phi(l)%arr(i,1) = fixed%b(i)") == (
        False,
        True,
    )


CONDITIONAL_STATEMENTS = {
    "if": "if (mask(l) > 0) s = phi(l)%arr(1,1)",
    "where": "where (t < mask(l)) t = phi(l)%arr(:,1)",
    "forall": "forall (k = 1:int(mask(l))) t(k) = phi(l)%arr(k,1)",
    "where_in_if": "if (m > 1) where (t < mask(l)) t = phi(l)%arr(:,1)",
}


@pytest.mark.parametrize(
    "body", CONDITIONAL_STATEMENTS.values(), ids=CONDITIONAL_STATEMENTS.keys()
)
def test_statement_that_function_in_its_condition_changes(tmp_path, body):
    """Fortran lets `mask` change what the rest of these statements reads."""
    mask = dedent("""\
        real(8) function mask(l)
          integer, intent(in) :: l
          mask = relax(phi(l)%arr, 2)
        end function
        """)
    ends, _ = audit_epoch(tmp_path, body, callee=RELAX + mask)
    assert ends or "if (" in body


def test_function_of_level_beside_call_that_changes_it(tmp_path):
    """The actual arguments of a CALL come before its Entry."""
    norm = dedent("""\
        pure real(8) function norm(x)
          type(lev), intent(in) :: x
          norm = sum(x%arr)
        end function
        """)
    body = "call restrict(phi(l)%arr, phi(m)%arr, int(norm(phi(m))))"
    ends, _ = audit_epoch(tmp_path, body, callee=RESTRICT + norm)
    assert not ends


def test_while_condition_beside_other_entry_over_component(tmp_path):
    """`double` binds `level%arr`, so host code counts as reaching any `arr`."""
    body = """\
        do while (phi(l)%arr(1,1) < 5)
          call restrict(phi(m)%arr, phi(l)%arr, 2)
        end do
        """
    down = audit_epoch(tmp_path, body, callee=RESTRICT, extra=OBJECTS)
    assert down[0]


def test_named_level_read_after_objects_are_handed_on_ends_epoch(tmp_path):
    body = """\
        do k = 1, m
          call double(phi(k))
          seen(k) = phi(1)%arr(1,1)
        end do
        """
    ends, _ = audit_epoch(tmp_path, body, callee=OBJECTS)
    assert ends


def test_level_read_only_before_launch_keeps_epoch(tmp_path):
    body = "if (phi(l+1)%arr(1,1) > 0) s = relax(phi(l)%arr, m)"
    assert audit_epoch(tmp_path, body, callee=RELAX) == (False, True)


READ_THROUGH_ASSOCIATE = [
    """\
    do while (a(1,1) < 10)
      call restrict(phi(m)%arr, phi(l)%arr, m)
    end do
    """,
    """\
    do k = 1, m
      call restrict(phi(m)%arr, phi(l)%arr, m)
      s = s + t(k) * a(1,1)
    end do
    """,
]


@pytest.mark.parametrize("body", READ_THROUGH_ASSOCIATE, ids=["while", "loop"])
def test_level_read_by_associate_name_after_entry_ends_epoch(tmp_path, body):
    ends, _ = audit_epoch(
        tmp_path, write_association("phi(l)%arr", dedent(body))
    )
    assert ends


@pytest.mark.parametrize(
    "body", READ_AFTER_ENTRY, ids=["while", "loop", "named_level"]
)
@pytest.mark.parametrize("own", ["phi(l)%arr(i,1) = 1", "plain(i) = 1"])
def test_read_of_computed_level_after_entry_ends_epoch(tmp_path, body, own):
    """It does so too where no Entry binds an Owned array."""
    ends, _ = audit_epoch(tmp_path, body, own=own)
    assert ends


WRAPPED = {
    "forwards_level": (
        "type(lev), intent(inout) :: x\ncall smooth(x, n)",
        "phi(k)",
        False,
    ),
    "forwards_levels": (
        "type(lev), intent(inout) :: x(:)\ncall smooth(x(1), n)",
        "phi",
        False,
    ),
    "reads_level_later": (
        """\
        type(lev), intent(inout) :: x
        call smooth(x, n)
        norm = norm + x%arr(1,1)
        """,
        "phi(k)",
        True,
    ),
    "gets_object_without_arrays": (
        """\
        type(source), intent(inout) :: x
        x%parts(1)%weight = size(x%parts)
        call smooth(phi(1), n)
        """,
        "sources(k)",
        False,
    ),
}


def prepare_wrapper(tmp_path, body, call):
    """
    Prepare `drive`, which calls the unselected Routine `wrap` with `body`, and
    return its text.
    """
    smooth = dedent("""\
        subroutine smooth(x, n)
          type(lev), intent(inout) :: x
          integer, intent(in) :: n
          integer :: i, j
        {nest}
        end subroutine
        """).format(nest=indent(write_nest("x%arr"), "  "))
    levels = write_levels(
        write_nest("phi(l)%arr"),
        routines=smooth,
        variables="""\
        type part
          real(8) :: weight
        end type
        type source
          type(part), allocatable :: parts(:)
        end type
        type(source), allocatable :: sources(:)
        """,
    )
    wraps = dedent("""\
        module wraps
          use levels, only: lev, source, phi, smooth
          implicit none
          real(8) :: norm = 0
        contains
          subroutine wrap(x, n)
            integer, intent(in) :: n
        {body}
          end subroutine
        end module
        """).format(body=indent(dedent(body), "    "))
    drives = dedent("""\
        module drives
          use levels, only: phi, sources
          use wraps, only: wrap
          implicit none
        contains
          subroutine drive(m, n)
            integer, intent(in) :: m, n
            integer :: k
        {call}
          end subroutine
        end module
        """).format(call=indent(dedent(call), "    "))
    prepared, texts = prepare_sources(
        tmp_path,
        {"levels.f90": levels, "wraps.f90": wraps, "drives.f90": drives},
        ("levels::*", "drives::*"),
    )
    check_prepared_fortran(tmp_path, prepared)
    assert prepared["selection"]["entries"] == 2
    return texts["drives.f90"].split("subroutine drive")[1]


@pytest.mark.parametrize(
    ("body", "actual", "ends"), WRAPPED.values(), ids=WRAPPED.keys()
)
def test_loop_hands_objects_to_unselected_routine(tmp_path, body, actual, ends):
    """Only a Routine that uses a level itself has to end the epoch."""
    loop = f"do k = 1, m\n  call wrap({actual}, n)\nend do"
    drive = prepare_wrapper(tmp_path, body, loop)
    assert ("resident%end_epoch" in drive) is ends
    assert ("resident%publish" in drive) is not ends


@pytest.mark.parametrize("jump", ["", "if (norm < 9) goto 10"])
def test_unselected_routine_reads_level_again_after_jump(tmp_path, jump):
    """
    The read stands before the call of `smooth`.

    FTC does not follow `wrap`, since a loop calls it too.
    """
    body = f"""\
        type(lev), intent(inout) :: x
        10 norm = norm + x%arr(1,1)
        call smooth(x, n)
        {jump}
        """
    call = """\
        call wrap(phi(m), n)
        do k = 1, m
          call wrap(phi(k), n)
        end do
        """
    first, _, loop = prepare_wrapper(tmp_path, body, call).partition(
        "call wrap"
    )
    assert ("resident%end_epoch" in first) is bool(jump)
    assert "resident%end_epoch" in loop


def test_read_of_level_behind_unselected_routine_ends_epoch(tmp_path):
    visits = dedent("""\
        module visits
          use levels, only: phi, run
          implicit none
          real(8) :: norm = 0
        contains
          subroutine visit(l, n)
            integer, intent(in) :: l, n
            call run(l + 1, 1, n)
            norm = norm + phi(l+1)%arr(1,1)
          end subroutine
        end module
        """)
    drive = dedent("""\
        module drives
          use visits, only: visit
          implicit none
        contains
          subroutine drive(order, m, n)
            integer, intent(in) :: order(:), m, n
            integer :: k
            do k = 1, m - 1
              call visit(order(k), n)
            end do
          end subroutine
        end module
        """)
    prepared, texts = prepare_sources(
        tmp_path,
        {
            "levels.f90": write_levels(write_nest("phi(l)%arr")),
            "visits.f90": visits,
            "drives.f90": drive,
        },
        ("levels::*", "drives::*"),
    )
    check_prepared_fortran(tmp_path, prepared)
    assert prepared["selection"]["entries"] == 1
    before = texts["drives.f90"].split("subroutine drive")[1].split("do k")[0]
    assert "resident%end_epoch" in before


def write_level_loop(statement):
    """Write a loop that runs an Entry on each level before a statement."""
    return dedent(f"""\
        do k = 1, 2
          call run(k, m, n)
          {statement}
        end do
        """)


def prepare_level_loop(tmp_path, statement):
    """Prepare a host loop beside the Routine `run`, which has an Entry."""
    routine = dedent("""\
        subroutine sweep(m, n, s, t)
          integer, intent(in) :: m, n
          real(8), intent(inout) :: s, t(:)
          integer :: k
        {loop}
        end subroutine
        """).format(loop=indent(write_level_loop(statement), "  "))
    source = write_levels(write_nest("phi(l)%arr"), routines=routine)
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    return prepared, text.split("subroutine sweep")[1]


@pytest.mark.parametrize(
    "statement", ["s = s + phi(k)%arr(1,1)", "print *, phi(k)%arr(1,1)"]
)
def test_loop_over_levels_reads_each_after_its_entry(tmp_path, statement):
    prepared, sweep = prepare_level_loop(tmp_path, statement)
    (finding,) = prepared["audit"]
    assert finding["access"] == "arrays"
    assert finding["arrays"] == ["phi(k)%arr"]
    assert sweep.index("call run(k, m, n)") < sweep.index("resident%observe")


@pytest.mark.parametrize(
    "statement", ["t(k) = phi(k)%arr(1,1)", "t(k) = phi(3-k)%arr(1,1)"]
)
def test_loop_with_one_host_access_ends_epoch_before_entries(
    tmp_path, statement
):
    """No access inside the loop can follow the Entry that `run` launches."""
    _, sweep = prepare_level_loop(tmp_path, statement)
    assert sweep.index("resident%end_epoch") < sweep.index("do k = 1, 2")


def test_reduction_reads_bounds_of_level_only_where_outer_loops_run(tmp_path):
    # With `m` zero, `phi` need not be allocated, whatever `n` is.
    source = write_levels(
        """\
        s = 0
        do k = 1, m
          do j = 1, n
            do i = lbound(phi(l)%arr,1), ubound(phi(l)%arr,1)
              s = max(s, k * abs(phi(l)%arr(i,j)))
            end do
          end do
        end do
        print *, s
        """,
        declarations="real(8) :: s",
    )
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] >= 1
    prologue = "".join(text.lower().split())
    outer = prologue.index("if(fort_red1_n1>0)then")
    inner = prologue.index("if(fort_red1_n2>0)then")
    assert outer < inner < prologue.index("lbound(phi(l)%arr,1)")


@pytest.mark.parametrize(
    "condition",
    ["corner(l) < 5", "corner_of(phi(l)) < 5", "phi(l+1)%arr(1,1) < 5"],
)
def test_while_condition_on_level_ends_epoch(tmp_path, condition):
    """Each iteration tests what the Entry before it wrote."""
    converge = dedent("""\
        subroutine converge(l, m, n)
          integer, intent(in) :: l, m, n
          do while ({condition})
            call run(l, m, n)
          end do
        end subroutine

        pure real(8) function corner(l)
          integer, intent(in) :: l
          corner = phi(l)%arr(1,1)
        end function

        pure real(8) function corner_of(level)
          type(lev), intent(in) :: level
          corner_of = level%arr(1,1)
        end function
        """).format(condition=condition)
    source = write_levels(write_nest("phi(l)%arr"), routines=converge)
    prepared, text = prepare_levels(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    before = text.split("subroutine converge")[1].split("do while")[0]
    assert "resident%end_epoch" in before


@pytest.mark.parametrize(
    ("condition", "access"),
    [
        ("l > size(phi)", "resident%publish"),
        ("renewed(l, m, n)", "resident%end_epoch"),
    ],
)
def test_later_condition_names_no_level_before_first(
    tmp_path, condition, access
):
    """The first condition may launch an Entry or rule the level out."""
    choose = dedent("""\
        subroutine choose(l, m, n)
          integer, intent(in) :: l, m, n
          if ({condition}) then
            print *, 'none'
          else if (phi(l)%arr(1,1) > 1) then
            print *, 'large'
          end if
        end subroutine

        logical function renewed(l, m, n)
          integer, intent(in) :: l, m, n
          call run(l, m, n)
          renewed = .false.
        end function
        """).format(condition=condition)
    source = write_levels(write_nest("phi(l)%arr"), routines=choose)
    _, text = prepare_levels(tmp_path, source)
    before = text.split("subroutine choose")[1].split("then")[0]
    assert access in before
    assert "phi(l)%arr" not in before


def write_final_iterator(bound):
    """Write a module that reads `i` after a loop from one to `bound`."""
    routines = dedent("""\
        pure integer function width(l)
          integer, intent(in) :: l
          width = phi(l)%n
        end function

        subroutine show(part)
          real(8), intent(in) :: part(:)
          print *, part(1)
        end subroutine
        """)
    return write_levels(
        f"""\
        do i = 1, {bound}
          phi(l)%arr(i,1) = b(i,l)
        end do
        print *, i
        call show(b(:,l))
        """,
        variables="""\
        integer :: rows(4) = 3
        integer, allocatable :: count(:)
        integer, parameter :: c_short = 3
        real(8), allocatable :: b(:,:)
        """,
        routines=routines,
    ).replace(
        "  type lev\n",
        "  type lev\n    integer :: n\n    integer, allocatable :: counts(:)\n",
    )


@pytest.mark.parametrize(
    "bound",
    [
        "phi(l)%n",
        "phi(l)%counts(1)",
        "rows(l)",
        "2*rows(1)",
        # An array named like an intrinsic function.
        "count(l)",
        "width(l)",
        "command_argument_count()",
        # The block imports another `c_short`.
        "c_short",
    ],
)
def test_final_iterator_that_reads_more_keeps_nest_on_host(tmp_path, bound):
    """The host could read another value when it evaluates the bound again."""
    prepared, _ = prepare_levels(tmp_path, write_final_iterator(bound))
    assert prepared["selection"]["entries"] == 0


def test_final_iterator_reads_array_named_like_intrinsic(tmp_path):
    """The outer loop chooses the element of `count`, an array."""
    source = write_levels(
        """\
        do j = 1, n
          do i = 1, count(j)
            phi(l)%arr(i,j) = phi(l)%arr(i,j) + 1
          end do
        end do
        print *, i
        """,
        variables="integer, allocatable :: count(:)",
    )
    check_stays_on_host(
        tmp_path,
        source,
        "a bound read again after the entry is more than scalars and inquiries",
    )


@pytest.mark.parametrize(
    "bound",
    [
        "n",
        "min(n, m) + 1",
        "2*(n - m)",
        "ubound(phi(l)%rhs,1)",
        "size(b, dim=1) - 1",
    ],
)
def test_final_iterator_of_scalars_and_inquiries_allows_entry(tmp_path, bound):
    """The program hands on `b(:,l)`, which an Entry can bind as an array."""
    prepared, text = prepare_levels(tmp_path, write_final_iterator(bound))
    assert prepared["selection"]["entries"] == 1
    after = text.split("call resident_require(")[1].split("else")[0]
    assert "do i = 1," in after


def check_levels(tmp_path, resident_builder, source, *, launches):
    """Compare a program with its native twin, both with checked bounds."""
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"levels.f90": source},
        {"main": SOURCES / "main.f90"},
        ROUTINES,
        fortran_options=(*FORTRAN_OPTIONS, "-fcheck=bounds"),
    )

    # Only the driver `run` has loops for the host.
    rejected = prepared["selection"]["rejected"]
    assert {item["routine"] for item in rejected} <= {"levels::run"}
    return check_queue_modes(binaries, "main", tmp_path, launches=launches)


@pytest.mark.cuda
def test_entries_and_host_share_array_of_each_level(tmp_path, resident_builder):
    # Eight fills, thirteen calls of `smooth`, two of `shift`, one of
    # `shift_if` whose level is there, one of `look` and two of `add`.
    # The calls of `smooth` in the last loop run on the host.
    check_levels(
        tmp_path, resident_builder, SOURCES / "levels.f90", launches=27
    )


TYPE_SPECS = ("integer", "real(4)", "real(8)")
RANKS = (1, 2, 3, 4)


def write_kind_nest(number, rank):
    """Write a Nest that updates `a` of level `l` from `b` of that level."""
    indices = ",".join(f"i{axis}" for axis in range(1, rank + 1))
    array = f"phi(l)%a{number}"
    nest = f"{array}({indices}) = 2 * {array}({indices})"
    nest += f" + phi(l)%b{number}({indices})"
    for axis in range(1, rank + 1):
        nest = dedent("""\
            do i{axis} = lbound({array},{axis}), ubound({array},{axis})
            {nest}
            end do""").format(axis=axis, array=array, nest=indent(nest, "  "))
    return nest


def write_kinds():
    """
    Write one routine for each type spec and rank, and `run`, which calls them.

    The bounds of dimension `d` are `-1` and `d + 1`.
    """
    components, routines, calls = [], [], []
    for number, (type_spec, rank) in enumerate(product(TYPE_SPECS, RANKS)):
        axes = range(1, rank + 1)
        shape = ",".join(":" for _ in axes)
        bounds = ",".join(f"-1:{axis + 1}" for axis in axes)
        corner = ",".join("-1" for _ in axes)
        components.append(
            f"{type_spec}, allocatable :: a{number}({shape}), b{number}({shape})"
        )
        routines.append(
            dedent("""\
            subroutine update{number}(l)
              integer, intent(in) :: l
              integer :: {indices}
            {nest}
            end subroutine""").format(
                number=number,
                indices=", ".join(f"i{axis}" for axis in axes),
                nest=indent(write_kind_nest(number, rank), "  "),
            )
        )
        calls.append(
            dedent(f"""\
            allocate(phi(1)%a{number}({bounds}), phi(1)%b{number}({bounds}))
            allocate(phi(2)%a{number}({bounds}), phi(2)%b{number}({bounds}))
            phi(1)%a{number}({corner}) = 3
            phi(2)%a{number} = 6
            phi(2)%b{number} = 2
            call update{number}(2)
            print *, int(phi(2)%a{number})
            phi(2)%a{number} = 5
            call update{number}(2)
            print *, int(phi(1)%a{number}({corner})), int(phi(2)%a{number})""")
        )
    return dedent("""\
        module levels
          implicit none
          type lev
        {components}
          end type
          type(lev), allocatable :: phi(:)
        contains
        {routines}
          subroutine run()
            allocate(phi(2))
        {calls}
          end subroutine
        end module
        """).format(
        components=indent("\n".join(components), "    "),
        routines=indent("\n".join(routines), "  "),
        calls=indent("\n".join(calls), "    "),
    )


def test_each_kind_and_rank_becomes_entry(tmp_path):
    prepared, _ = prepare_levels(tmp_path, write_kinds())
    assert not prepared["selection"]["rejected"]
    assert prepared["selection"]["entries"] == len(TYPE_SPECS) * len(RANKS)


@pytest.mark.cuda
def test_each_kind_and_rank_matches_native_result(tmp_path, resident_builder):
    launches = 2 * len(TYPE_SPECS) * len(RANKS)
    output = check_levels(
        tmp_path, resident_builder, write_kinds(), launches=launches
    )

    # Twice six and twice five, each plus two, and the untouched level one.
    assert set(output.split()) == {"14", "12", "3"}


@pytest.mark.parametrize("defines", [(), ("DOUBLE",)])
def test_multigrid_nest_with_bounds_of_level_is_entry(tmp_path, defines):
    prepared, _ = prepare_sources(
        tmp_path,
        (SOURCES / "multigrid2d.f90",),
        ("Multigrid2D::*",),
        project_options={"defines": defines},
    )
    assert not prepared["selection"]["rejected"]
    assert prepared["selection"]["entries"] == 1
