"""
Which access host code gets: to the single arrays that a plain statement names,
to every value, or none because the epoch ends before it.
"""

from textwrap import dedent

import pytest

from compiler.ir import CompilationError
from compiler.resident.host_access import HostAudit
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
    run_fortran_program,
)

# The Entry of `launch` keeps `x`, `d%u` and the component `w` of all cells.
FIELDS = dedent("""\
    module fields
      implicit none
      type frame
        real(8), allocatable :: u(:)
      end type
      type cell
        real(8) :: w = 1
      end type
      real(8), allocatable, target :: x(:)
      type(frame), target :: d, frames(2)
      type(cell), allocatable, target :: cells(:)
    contains
      subroutine launch()
        integer :: i
        do i = 1, size(x)
          x(i) = d%u(i) + cells(i)%w
          d%u(i) = x(i)
          cells(i)%w = 0
        end do
      end subroutine
    end module
    """)

# Each statement comes after a call that runs the Entry.
WORK = dedent("""\
    module work
      use fields
      implicit none
      real(8), allocatable :: y(:)
      real(8), pointer :: p(:) => null()
      type(frame), pointer :: f => null()
      procedure(launch), pointer :: chosen => null()
      real(8) :: total
      integer :: i, status
      namelist /state/ x
    contains
      function view(values) result(part)
        real(8), target, intent(in) :: values(:)
        real(8), pointer :: part(:)
        part => values
      end function
      real(8) function run()
        call launch()
        run = 1
      end function
      pure real(8) function pick(values)
        real(8), intent(in) :: values(:)
        pick = values(1)
      end function
      subroutine step()
        call launch()
        {}
      end subroutine
    end module
    """)


def list_accesses(tmp_path, statements):
    """List each Host access in `step` by its kind and arrays."""
    source = WORK.format(statements.replace("\n", "\n    "))
    prepared, _ = prepare_sources(
        tmp_path,
        {"fields.f90": FIELDS, "work.f90": source},
        ("fields::launch", "work::step"),
    )
    assert prepared["selection"]["entries"] == 1
    return [
        (finding["access"], finding["arrays"])
        for finding in prepared["audit"]
        if finding["routine"] == "work::step"
    ]


@pytest.mark.parametrize(
    ("statement", "access", "arrays"),
    [
        ("total = x(1)", "arrays", ["x"]),
        ("x(1) = 7", "arrays", ["x"]),
        ("total = d%u(1) + x(2)", "arrays", ["d%u", "x"]),
        ("cells(2)%w = 3", "arrays", ["cells%w"]),
        ("total = pick(x)", "arrays", ["x"]),
        ("where (y > 0) x = 1", "arrays", ["x"]),
        ("forall (i = 1:4) y(i) = x(i)", "arrays", ["x"]),
        ("if (x(1) > 0) total = 1", "arrays", ["x"]),
        ("print *, x(1)", "arrays", ["x"]),
        ("write (10, nml=state)", "arrays", ["x"]),
        ("deallocate(x)", "release", ["x"]),
        ("deallocate(x, stat=status)", "arrays", ["x"]),
    ],
)
def test_plain_statement_asks_for_arrays_it_names(
    tmp_path, statement, access, arrays
):
    assert list_accesses(tmp_path, statement) == [(access, arrays)]


@pytest.mark.parametrize(
    "statement",
    [
        # Input, and what asks a file.
        "read (10) x",
        "read (10, nml=state)",
        "inquire (file='a', size=cells(1)%w)",
        # Pointers and other names.
        "total = p(1)",
        "total = f%u(1)",
        "associate (a => x(2:4))\n  a(1) = 7\nend associate",
        # The selector's value is a pointer.
        "associate (a => view(x))\n  total = a(1)\nend associate",
        # Elements of another array of the same type.
        "total = frames(2)%u(1)",
        "d = frames(1)",
    ],
)
def test_other_statement_brings_every_value_back(tmp_path, statement):
    accesses = list_accesses(tmp_path, statement)
    assert [access for access, _ in accesses] == ["publish"]


@pytest.mark.parametrize("module", ["outside", "passes"])
@pytest.mark.parametrize(
    "statement",
    [
        "total = x(1)",
        "total = sum(d%u)",
        "x(1) = 7",
        "print *, cells(1)%w",
        "deallocate(x)",
        "associate (a => x(2:4))\n  total = a(1)\nend associate",
    ],
)
def test_name_that_any_module_may_bring_counts_as_any_array(
    tmp_path, module, statement
):
    # No source holds `outside`, so each name below its USE is unknown.
    hidden = WORK.replace(
        "subroutine step()",
        f"subroutine hide()\n  use {module}\n"
        + statement
        + "\nend subroutine\nsubroutine step()",
    ).format("call hide()")
    passes = "module passes\n  use outside\nend module\n"
    prepared, _ = prepare_sources(
        tmp_path,
        {"fields.f90": FIELDS, "passes.f90": passes, "work.f90": hidden},
        ("fields::launch", "work::step"),
    )
    assert [
        (finding["text"], finding["access"]) for finding in prepared["audit"]
    ] == [("CALL hide", "publish")]


def test_called_routine_without_description_raises():
    code = {"arrays": [], "kind": "Call_Stmt", "routine": "work::step"}
    calls = ["$unresolved", "work::step", "work::lost"]
    extracted = {
        "asking": ["work::step"],
        "host_statements": [{**code, "calls": calls}],
    }
    with pytest.raises(ValueError, match="found none of work::lost"):
        HostAudit(extracted, [])


def test_open_that_names_no_array_leaves_output_plain(tmp_path):
    loop = dedent("""\
        do i = 1, 2
          open (10, file='a')
          write (10, *) x(i)
          close (10)
        end do""")
    source = WORK.format(loop.replace("\n", "\n    "))
    _, texts = prepare_sources(
        tmp_path,
        {"fields.f90": FIELDS, "work.f90": source},
        ("fields::launch", "work::step"),
    )
    step = read_routine_text(texts["work.f90"], "step")
    assert "resident%publish" not in step
    assert "resident%held(x)" in step


@pytest.mark.parametrize(
    "statement",
    [
        # The Entry runs before the array is changed, or read again.
        "x(1) = run()",
        "do while (x(1) < 8)\n  call launch()\nend do",
        # The sources do not show what the Routine does.
        "call unknown(x)",
    ],
)
def test_epoch_ends_before_code_that_also_runs_entry(tmp_path, statement):
    accesses = list_accesses(tmp_path, statement)
    assert [access for access, _ in accesses] == ["leave"]


# Fortran reads `b = u(1:2, 1:2)` as `call assign(b, (u(1:2, 1:2)))`.
# The program prints whether the Routine gets each right side in its place.
RIGHT_SIDES = dedent("""\
    module assigning
      use iso_c_binding
      implicit none
      interface assignment(=)
        module procedure assign
      end interface
      integer(c_intptr_t) :: place
    contains
      subroutine assign(b, a)
        real(4), intent(out) :: b(:)
        real(8), intent(in) :: a(:, :)
        place = loc(a(1, 1))
        b = reshape(real(a), [size(b)])
      end subroutine
      subroutine fill(b, u)
        real(4), intent(out) :: b(:)
        real(8), intent(in) :: u(-1:, -1:)
        b(1:4) = u(1:2, 1:2)
        print '(l1)', place == loc(u(1, 1))
        b(1:4) = u(::2, ::2)
        print '(l1)', place == loc(u(-1, -1))
        b = u
        print '(l1)', place == loc(u(-1, -1))
      end subroutine
    end module
    program main
      use assigning
      implicit none
      real(4) :: b(16)
      real(8) :: u(4, 4) = 1
      call fill(b, u)
    end program
    """)


@pytest.mark.parametrize("optimization", ["-O0", "-O3"])
def test_compiler_copies_no_right_side_of_defined_assignment(
    tmp_path, optimization
):
    output = run_fortran_program(
        tmp_path / "run", [RIGHT_SIDES], [optimization]
    )
    assert output.split() == ["T", "T", "T"]


STAY = dedent("""\
    module stays
      implicit none
      real(8) :: x(4) = 1
    contains
      subroutine gpu_double()
        integer :: i
        do i = 1, 4
          x(i) = 2 * x(i)
        end do
      end subroutine
      subroutine begin()
        !$fort enter
        return
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("declaration", "statements", "reason"),
    [
        (
            "procedure(begin), pointer :: run",
            "run => begin\ncall run()\ncall gpu_double()",
            "stays::begin opens a stay that lasts, and may be called through a"
            " procedure pointer or an argument",
        ),
        (
            "",
            dedent("""\
                do while (x(1) < 8)
                  !$fort enter
                  call gpu_double()
                end do"""),
            "a stay opens in a DO WHILE loop whose condition reads an array",
        ),
    ],
    ids=["pointer", "condition"],
)
def test_stay_that_host_code_cannot_follow_is_refused(
    tmp_path, declaration, statements, reason
):
    main = dedent("""\
        program main
          use stays
          implicit none
          {}
          {}
          !$fort close
        end program
        """).format(declaration, statements.replace("\n", "\n  "))
    with pytest.raises(CompilationError, match=reason):
        prepare_sources(
            tmp_path,
            {"stays.f90": STAY, "main.f90": main},
            ("stays::gpu_double",),
        )
