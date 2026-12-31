"""
A routine gets a second body with the branches that assumed conditions decide
folded away.
"""

import os
import re
import subprocess
from dataclasses import dataclass
from textwrap import dedent, indent

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.project import (
    Assumption,
)
from compiler.resident.specialize import read_body_span, specialize
from compiler.source_analysis.change_summaries import summarize_changes
from compiler.source_analysis.named_constants import (
    NO_CONSTANTS,
    collect_integer_constants,
)
from compiler.source_analysis.routines import list_routines
from compiler.tests.resident_application_support import (
    prepare_sources,
    require_fortran,
)

CONSTANTS = dedent("""\
    module kinds
      integer, parameter :: WALL = 1, PERIODIC = 3, &  ! boundary kinds
                            INLET = 4
      integer, parameter :: west = 1, east = 2
      integer, parameter :: shifted = WALL + 1
      real, parameter :: half = 0.5
    end module
    module other
      integer, parameter :: INLET = 4, east = 7
    end module
    """)

SOURCE = dedent("""\
    module faces
      use kinds
      implicit none
      integer :: bc(2), mode
    contains
      subroutine apply(u, n)
        real, intent(inout) :: u(0:)
        integer, intent(in) :: n
        integer :: i
        ! West.
        if (bc(west)==INLET .and. mode/=2) then
          u(0) = 1
        else if (bc(west)==WALL .or. (bc(west)==INLET .and. mode==2)) then
          u(0) = -u(1)
        else if (bc(west)==PERIODIC) then
          do i = 0, 0
            u(i) = u(n)
          end do
        else
          u(0) = u(1)
        end if
        if (bc(east)==PERIODIC) then
          do i = n+1, n+1
            u(i) = u(1)
          end do
        end if
        if (mode==2) then
          u(1) = 0
        else if (bc(west)/=PERIODIC) then
          u(1) = 2
        else
          u(1) = 3
        end if
        if (.not. bc(west)==PERIODIC) u(2) = 0
      end subroutine
    end module
    """)


def find_constant_values(routine, *texts):
    """
    Find the values of the named constants that `routine`, of the last of
    `texts`, sees.
    """
    scope = next(
        scope
        for scope in list_routines(parse_fortran(texts[-1]))
        if scope.qualified == routine
    )
    return collect_integer_constants(texts).find_values(scope)


def test_routine_sees_integer_constants_of_modules_it_uses():
    # The module `other` gives east another value, but `faces` does not use it.
    # shifted is not a literal, half is not an integer.
    assert find_constant_values("faces::apply", CONSTANTS, SOURCE) == {
        "wall": 1,
        "periodic": 3,
        "inlet": 4,
        "west": 1,
        "east": 2,
    }


def test_named_constant_is_read_from_its_declaration_whatever_lines_it_spans():
    # A comment line inside a continued declaration, as ELMM's config_types.f90
    # has one.
    modes = dedent("""\
        module modes
          integer, parameter :: A = 1, &
          ! the masked solver
            B = -4
        contains
          subroutine solve()
          end subroutine
        end module
        """)
    assert find_constant_values("modes::solve", modes) == {"a": 1, "b": -4}


def write_config(module_line, routine_line=""):
    """
    Write the module `config`, whose routine `step` tests `flag`.

    `module_line` comes first in the specification part of `config`, and
    `routine_line` in that of `step`.
    """
    return dedent("""\
        module config
          {module_line}
        contains
          subroutine step(mode, v)
            {routine_line}
            integer, intent(in) :: mode
            integer, intent(out) :: v
            if (mode == flag) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """).format(module_line=module_line, routine_line=routine_line)


def specialize_step(
    *sources, routine="config::step", conditions=("mode == 1",), outside_code=()
):
    """Specialize the last source with all sources in scope."""
    return specialize(
        sources[-1],
        [routine],
        conditions,
        collect_integer_constants(sources),
        summarize_changes(sources, outside_code),
    )


def fold_step(source):
    """Write the body of `config::step` that `specialize` folds for mode 1."""
    text = specialize_step(source)
    return text[
        text.index("if ((mode == 1)) then\n") : text.index("    else\n")
    ]


# Two modules give the name `flag` a value; the module of `step` gives it one
# that is no literal.
UNRELATED = dedent("""\
    module unrelated
      integer, parameter :: flag = 1
    end module
    """)

CONFIG = write_config("integer, parameter :: flag = 1 + 1")


@pytest.mark.parametrize("modules", [(UNRELATED, CONFIG), (CONFIG, UNRELATED)])
def test_constant_of_another_module_does_not_decide_branch(modules):
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step("".join(modules))


NO_BRANCH = "decide no branch of config::step"


@pytest.mark.parametrize(
    "statement",
    [
        "integer :: flag",
        "integer, parameter :: flag = 1 + 1",
        "parameter (flag = 2)",
        "save :: flag",
        "use computed",
        # A module that no source holds may bring any name, also through a
        # module that passes its names on.
        "use outside",
        "use passing",
    ],
)
def test_name_of_no_known_value_hides_constant_of_outer_scope(statement):
    modules = dedent("""\
        module computed
          integer, parameter :: flag = 1 + 1
        end module
        module passing
          use outside
        end module
        """)
    config = write_config("integer, parameter :: flag = 1", statement)
    with pytest.raises(ValueError, match=NO_BRANCH):
        fold_step(modules + config)


@pytest.mark.parametrize(
    "statement",
    ["use iso_fortran_env", "use ieee_exceptions", "use iso_c_binding"],
)
def test_intrinsic_module_brings_only_its_own_names(statement):
    # `flag` is no name of an intrinsic module.
    config = write_config("integer, parameter :: flag = 2", statement)
    assert fold_step(config).endswith("then\n      v = 2\n")


def test_name_of_intrinsic_module_hides_outer_constant():
    # `int32` is a name of `iso_fortran_env`.
    config = write_config(
        "integer, parameter :: int32 = 1", "use iso_fortran_env"
    ).replace("mode == flag", "mode == int32")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(config)


def test_use_statement_with_intrinsic_uses_no_module_that_source_holds():
    # The intrinsic module, not this one, would bring `int32`.
    environment = dedent("""\
        module iso_fortran_env
          integer, parameter :: flag = 1, int32 = 1
        end module
        """)
    config = write_config(
        "integer, parameter :: flag = 2", "use, intrinsic :: iso_fortran_env"
    )
    assert fold_step(environment + config).endswith("then\n      v = 2\n")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(environment + config.replace("mode == flag", "mode == int32"))


@pytest.mark.parametrize(
    "statement",
    [
        "asynchronous :: flag",
        "bind(c) :: flag",
        "data flag /5/",
        "namelist /names/ flag",
        "protected :: flag",
        "public :: flag",
        "save :: flag",
    ],
)
def test_variable_that_used_module_gives_no_type_hides_outer_constant(
    statement,
):
    # Without IMPLICIT NONE, each of these statements makes `flag` a variable.
    variables = f"""module variables
  {statement}
end module
"""
    config = write_config("integer, parameter :: flag = 1", "use variables")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        fold_step(variables + config)


def test_constant_brought_under_another_name_decides_with_its_value():
    settings = dedent("""\
        module settings
          integer, parameter :: two = 2
        end module
        """)
    config = write_config("use settings, only: flag => two")
    assert fold_step(UNRELATED + settings + config).endswith(
        "then\n      v = 2\n"
    )


# Modules that pass on the `flag` of `unrelated`, or keep a `flag` to
# themselves.
ACCESS = dedent("""\
    module forwarding
      use unrelated
    end module
    module public_listed
      use unrelated
      private
      public :: flag
    end module
    module private_default
      use unrelated
      private
    end module
    module private_statement
      private :: flag
      integer, parameter :: flag = 1
    end module
    module private_attribute
      integer, parameter, private :: flag = 1
    end module
    module private_outside
      use outside
      private
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "assigned"),
    [
        # What a USE statement of the routine brings hides its module's name.
        ("use unrelated", "v = 1"),
        ("use forwarding", "v = 1"),
        ("use public_listed", "v = 1"),
        # A renamed constant comes by the new name alone, also where another USE
        # statement of its module has no list.
        ("use unrelated, only: one => flag", "v = 2"),
        ("use unrelated, one => flag", "v = 2"),
        ("use unrelated, only: one => flag; use unrelated", "v = 2"),
        # A private constant stays in its module.
        ("use private_default", "v = 2"),
        ("use private_statement", "v = 2"),
        ("use private_attribute", "v = 2"),
        # A module that is PRIVATE by default passes on no name that a module no
        # source holds may bring.
        ("use private_outside", "v = 2"),
        # A constant that a DATA statement reads stays one.
        ("integer :: k; data k /flag/", "v = 2"),
        ("real :: a(2); data (a(i), i = 1, flag) /flag*0.0/", "v = 2"),
    ],
)
def test_routine_sees_constant_that_its_scopes_give_name(statement, assigned):
    config = write_config("integer, parameter :: flag = 2", statement)
    assert fold_step(UNRELATED + ACCESS + config).endswith(
        f"then\n      {assigned}\n"
    )


def test_without_constants_each_module_that_routine_uses_may_bring_any_name():
    # The `flag` of `unrelated` hides that of `config`.
    config = write_config("integer, parameter :: flag = 2", "use unrelated")
    with pytest.raises(ValueError, match="decide no branch of config::step"):
        specialize(
            UNRELATED + config,
            ["config::step"],
            ("mode == 1",),
            NO_CONSTANTS,
            summarize_changes([UNRELATED + config]),
        )


def test_decided_branches_are_folded_in_copy_of_body():
    constants = collect_integer_constants([CONSTANTS])
    result = specialize(
        SOURCE,
        ["faces::apply"],
        ("bc(west) == PERIODIC", "bc(east) == PERIODIC"),
        constants,
        summarize_changes([CONSTANTS, SOURCE]),
    )
    head, rest = result.split("""\
    if ((bc(west) == PERIODIC) .and. &
        (bc(east) == PERIODIC)) then
""")
    folded, original = rest.split(
        """\
    else
    if (bc(west)==INLET .and. mode/=2) then
""",
        1,
    )

    # Declarations and the comment before the first statement come first,
    # unchanged; the original body follows.
    first = "    if (bc(west)==INLET .and. mode/=2) then\n"
    assert head == SOURCE.split(first)[0]
    assert (
        original
        == SOURCE.split(first)[1].split("  end subroutine")[0]
        + """\
    end if
  end subroutine
end module
"""
    )

    # The two decided chains leave their periodic nests next to each other.
    assert folded.startswith("""\
      do i = 0, 0
        u(i) = u(n)
      end do
      do i = n+1, n+1
        u(i) = u(1)
      end do
""")

    # An undecided branch stays, a decided false one goes, and a decided true
    # one becomes the ELSE.
    assert (
        """\
    if (mode==2) then
      u(1) = 0
    else
      u(1) = 3
    end if
"""
        in folded
    )
    assert "u(1) = 2" not in folded

    # A one-line IF is left as it is.
    assert folded.rstrip().endswith("if (.not. bc(west)==PERIODIC) u(2) = 0")


def test_else_if_that_becomes_first_branch_is_if():
    constants = collect_integer_constants([CONSTANTS])
    result = specialize(
        SOURCE,
        ["faces::apply"],
        ("bc(west) == WALL",),
        constants,
        summarize_changes([CONSTANTS, SOURCE]),
    )
    folded = result.split("    if ((bc(west) == WALL)) then\n")[1].split(
        """\
    else
    if (bc(west)==INLET .and. mode/=2) then
"""
    )[0]

    # The inlet branch needs another kind and goes; the wall branch after it is
    # decided and replaces the chain.
    assert folded.startswith("""\
      u(0) = -u(1)
    if (bc(east)==PERIODIC) then
""")

    # In the third chain the first branch is undecided, so the decided one after
    # it becomes its ELSE.
    assert (
        """\
    if (mode==2) then
      u(1) = 0
    else
      u(1) = 2
    end if
"""
        in folded
    )

    # With the first branch dropped and the second undecided, an ELSE IF would
    # have to open the construct.
    result = specialize(
        SOURCE.replace("mode/=2) then", "mode==9) then"),
        ["faces::apply"],
        ("mode == 2",),
        collect_integer_constants([CONSTANTS]),
        summarize_changes([CONSTANTS, SOURCE]),
    )
    folded = result.split("    if ((mode == 2)) then\n")[1].split(
        "    else\n    if (bc(west)==INLET"
    )[0]
    assert folded.startswith(
        "    if (bc(west)==WALL .or. (bc(west)==INLET .and. mode==2)) then\n"
    )


def test_order_comparison_of_known_values_is_decided_too():
    # ELMM tells its ordinary boundary kinds from the parallel ones by a range.
    source = SOURCE.replace(
        "    else if (bc(west)==PERIODIC) then\n",
        "    else if (bc(west) < INLET .or. bc(west) >= 9) then\n",
    )
    constants = collect_integer_constants([CONSTANTS])
    folded = specialize(
        source,
        ["faces::apply"],
        ("bc(west) == PERIODIC",),
        constants,
        summarize_changes([CONSTANTS, source]),
    ).split("    else\n    if (bc(west)==INLET")[0]
    assert (
        """\
      do i = 0, 0
        u(i) = u(n)
      end do
    if (bc(east)==PERIODIC) then
"""
        in folded
    )

    folded = specialize(
        source.replace("< INLET", "> INLET"),
        ["faces::apply"],
        ("bc(west) == PERIODIC",),
        constants,
        summarize_changes([CONSTANTS, source]),
    ).split("    else\n    if (bc(west)==INLET")[0]
    assert (
        """\
      u(0) = u(1)
    if (bc(east)==PERIODIC) then
"""
        in folded
    )
    assert "u(i) = u(n)" not in folded


@pytest.mark.parametrize(
    ("conditions", "message"),
    [
        (
            ("mode == 2 .or. mode == 3",),
            "has the form <expression> <relation> <integer constant>",
        ),
        (
            ("mode /= 2",),
            "has the form <expression> <relation> <integer constant>",
        ),
        (("bc(west) == shifted",), "no known integer value"),
        (("bc(west) == WALL", "bc(west) == PERIODIC"), "contradict each other"),
        (("n == 5",), "decide no branch of faces::apply"),
    ],
)
def test_conditions_that_cannot_be_used_are_refused(conditions, message):
    with pytest.raises(ValueError, match=message):
        specialize(
            SOURCE,
            ["faces::apply"],
            conditions,
            collect_integer_constants([CONSTANTS]),
            summarize_changes([CONSTANTS, SOURCE]),
        )


def test_body_that_cannot_be_written_twice_is_refused():
    named = SOURCE.replace(
        "      do i = 0, 0\n", "      halo: do i = 0, 0\n"
    ).replace(
        """\
        u(i) = u(n)
      end do
""",
        """\
        u(i) = u(n)
      end do halo
""",
    )
    with pytest.raises(ValueError, match="cannot be written twice"):
        specialize(
            named,
            ["faces::apply"],
            ("bc(west) == PERIODIC",),
            collect_integer_constants([CONSTANTS]),
            summarize_changes([CONSTANTS, named]),
        )

    with pytest.raises(ValueError, match="Expected the routine faces::missing"):
        specialize(
            SOURCE,
            ["faces::missing"],
            ("bc(west) == PERIODIC",),
            collect_integer_constants([CONSTANTS]),
            summarize_changes([CONSTANTS, SOURCE]),
        )


def test_bound_decides_comparisons_it_settles_also_inside_loops():
    source = dedent("""\
        module walls
          implicit none
          real :: viscosity
        contains
          subroutine visc(u, n)
            real, intent(inout) :: u(:)
            integer, intent(in) :: n
            integer :: i
            do i = 1, n   ! every point

              if (viscosity <= 0) then
                stop 1
              else if (u(i) > 0) then
                u(i) = viscosity * u(i)
              end if
              if (viscosity < 1) u(i) = 2 * u(i)
            end do
          end subroutine
        end module
        """)
    text = specialize(
        source,
        ["walls::visc"],
        ("viscosity > 0",),
        NO_CONSTANTS,
        summarize_changes([source]),
    )
    folded = text[
        text.index("if ((viscosity > 0)) then") : text.index(
            "    else\n    do i"
        )
    ]

    # The bound settles the first comparison, not the second; what lies between
    # the statements stays.
    assert "stop 1" not in folded
    assert (
        """\
      if (u(i) > 0) then
        u(i) = viscosity * u(i)
      end if
"""
        in folded
    )
    assert "if (viscosity < 1) u(i) = 2 * u(i)" in folded
    assert (
        """\
    do i = 1, n   ! every point

      if (u(i) > 0) then"""
        in folded
    )


def test_logical_variable_or_its_negation_decides_branches_on_it():
    source = dedent("""\
        module flags
          implicit none
          logical :: buoyant, moist
        contains
          subroutine step(u, n)
            real, intent(inout) :: u(:)
            integer, intent(in) :: n
            integer :: i
            do i = 1, n
              if (buoyant .and. u(i) > 0) then
                u(i) = 2 * u(i)
              else if (moist) then
                u(i) = 0
              end if
            end do
          end subroutine
        end module
        """)
    text = specialize(
        source,
        ["flags::step"],
        (".not. buoyant",),
        NO_CONSTANTS,
        summarize_changes([source]),
    )
    folded = text[
        text.index("if ((.not. buoyant)) then") : text.index(
            "    else\n    do i"
        )
    ]
    assert "2 * u(i)" not in folded
    assert (
        """\
      if (moist) then
        u(i) = 0
      end if
"""
        in folded
    )


def test_assumed_conditions_select_routine_in_any_module(
    tmp_path,
):
    sources = {"kinds.f90": CONSTANTS, "faces.f90": SOURCE}
    conditions = ("bc(west) == PERIODIC", "bc(east) == PERIODIC")
    _, texts = prepare_sources(
        tmp_path,
        sources,
        ("*::apply",),
        assumptions=(Assumption(("*::apply",), conditions),),
    )
    text = texts["faces.f90"]
    assert (
        "if ((bc(west) == PERIODIC) .and. &\n        (bc(east) == PERIODIC)) then"
        in text
    )

    # The conditions are assumed of one routine: a pattern that names two says
    # too little.
    sources["twice.f90"] = SOURCE.replace("module faces", "module others")
    with pytest.raises(
        ValueError, match=r"need the name of one routine: \*::apply names 2"
    ):
        prepare_sources(
            tmp_path,
            sources,
            ("*::apply",),
            assumptions=(Assumption(("*::apply",), conditions),),
            output="ambiguous",
        )


def test_prepare_specializes_test_of_array_of_another_source(
    tmp_path,
):
    kinds_text = dedent("""\
            module kinds
              implicit none
              integer, parameter :: west = 1, PERIODIC = 3
              integer :: bc(2)
            end module
            """)
    faces_text = dedent("""\
            module faces
              use kinds
              implicit none
            contains
              subroutine apply(u, n)
                real, intent(inout) :: u(:)
                integer, intent(in) :: n
                integer :: i
                if (bc(west) == PERIODIC) then
                  do i = 1, n
                    u(i) = u(i) + 1.0
                  end do
                else
                  do i = 1, n
                    u(i) = 0.0
                  end do
                end if
              end subroutine
            end module
            """)
    _, texts = prepare_sources(
        tmp_path,
        {"kinds.f90": kinds_text, "faces.f90": faces_text},
        ("*::apply",),
        assumptions=(Assumption(("*::apply",), ("bc(west) == PERIODIC",)),),
    )
    text = texts["faces.f90"]
    assert "if ((bc(west) == PERIODIC)) then" in text


def test_prepare_observes_array_before_specialized_entry_test(tmp_path):
    text = dedent("""\
            module config
              implicit none
            contains
              subroutine step(v, flags)
                integer, intent(out) :: v(:)
                integer, intent(in) :: flags(:)
                integer :: i
                v(1) = 0
                !$fort observe(flags)
                if (flags(1) == 1) then
                  do i = 1, 2
                    v(i) = flags(i)
                  end do
                end if
              end subroutine
            end module
            """)
    prepared, prepared_texts = prepare_sources(
        tmp_path,
        {"config.f90": text},
        ("config::step",),
        assumptions=(Assumption(("config::step",), ("flags(1) == 1",)),),
    )
    text = prepared_texts["config.f90"]
    before = text[: text.index("if ((flags(1) == 1)) then")]
    assert (
        "call resident%observe([ &\n          resident%held(flags)])" in before
    )


def test_prepare_refuses_routine_whose_call_into_another_source_changes_its_test(
    tmp_path,
):
    kinds = tmp_path / "kinds.f90"
    kinds.write_text(
        dedent("""\
            module kinds
              implicit none
              integer, parameter :: west = 1, PERIODIC = 3
              integer :: bc(2)
            contains
              subroutine reset()
                bc = 0
              end subroutine
            end module
            """)
    )
    faces = tmp_path / "faces.f90"
    faces.write_text(
        dedent("""\
            module faces
              use kinds
              implicit none
            contains
              subroutine apply(u)
                real, intent(inout) :: u(:)
                call reset()
                if (bc(west) == PERIODIC) then
                  u = 1.0
                end if
              end subroutine
            end module
            """)
    )
    with pytest.raises(ValueError, match="kinds::reset: bc = 0"):
        prepare_sources(
            tmp_path,
            (
                kinds,
                faces,
            ),
            ("*::apply",),
            assumptions=(Assumption(("*::apply",), ("bc(west) == PERIODIC",)),),
        )


# Soundness of **Specialization**: each program below changes, only reads, or
# hides under its name a variable that the conditions of its routine test.
# `specialize` must refuse the routine, or keep what the program prints.
# `PROGRAMS` joins the groups of cases below.
# A newly found hole becomes one more case of a group, or a new group.
# A case that `specialize` still gets wrong carries `fail_until(<issue>)`, which
# names the sub-issue of #153 that fixes it.


# `step` sets `v` by what `mode` is after `{statement}`, with `buf` holding
# `{buffer}`.
STEP_AFTER_STATEMENT = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout) :: mode
        integer, intent(out) :: v
        character(len=64) :: buf
        integer :: k, w(2)
        integer, allocatable :: a(:)
        w = 0
        buf = '{buffer}'
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP = dedent("""\
    program check
      use config
      implicit none
      integer :: mode, v
      mode = 1
      call step(mode, v)
      print *, v
    end program
    """)


def run_program(directory, *texts, openmp=False):
    """
    Build and run the program with gfortran and return its output words.

    With ``openmp``, gfortran builds it with ``-fopenmp`` and it runs on two
    threads.
    """
    directory.mkdir()
    (directory / "all.f90").write_text("".join(texts))
    built = subprocess.run(
        [require_fortran(), "all.f90", "-o", "run"]
        + (["-fopenmp"] if openmp else []),
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
    )
    if built.returncode != 0:
        pytest.fail(built.stderr)
    return subprocess.run(
        ["./run"],
        cwd=directory,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "2"} if openmp else None,
    ).stdout.split()


@dataclass(frozen=True)
class Program:
    """
    A program whose routine `routine`, in the last of `sources`, tests
    `conditions`.

    `main` calls the routine, and the original prints `prints`.
    The modules of `outside` come before `sources` in the program, but they are
    code that no source holds: `specialize` does not see them.

    `outside_code` holds the patterns of the names that the modules of
    `outside` may bring, as a description's `outside_code` gives them.

    Where `must_specialize` is set, `specialize` must keep the routine: the
    program leaves what the conditions test unchanged, and a check that
    refused it would refuse too much.
    Where `refusal` is set, the routine must be refused with that message.
    `openmp` builds and runs it as `run_program` does with `openmp`, and
    `serial` also without it.
    """

    sources: tuple[str, ...]
    prints: str
    main: str = CALL_STEP
    routine: str = "config::step"
    conditions: tuple[str, ...] = ("mode == 1",)
    outside: tuple[str, ...] = ()
    outside_code: tuple[str, ...] = ()
    must_specialize: bool = False
    refusal: str | None = None
    openmp: bool = False
    serial: bool = False


def list_program(name, *sources, prints, marks=(), **options):
    """List `Program(sources, prints, **options)` as the case `name`."""
    return pytest.param(
        Program(sources, prints, **options), id=name, marks=marks
    )


def fail_until(issue):
    """
    Mark a case that `specialize` gets wrong until `issue` lands.

    Only the comparison of what the two texts print counts: a program that
    gfortran cannot build, or whose original prints other words than the case
    says, fails the test.
    """
    return pytest.mark.xfail(
        raises=AssertionError,
        strict=True,
        reason=f"specialize keeps the routine until #{issue}",
    )


def write_namelist_step(statement, buffer):
    """
    Write `step` of `STEP_AFTER_STATEMENT` where the group `settings` holds
    `mode` and the group `others` holds `k`.
    """
    return STEP_AFTER_STATEMENT.format(
        buffer=buffer, statement=statement
    ).replace(
        "    integer :: k, w(2)\n",
        """\
    integer :: k, w(2)
    namelist /settings/ mode
    namelist /others/ k
""",
    )


# A NAMELIST read of a group that a module gives, under a renamed object.
NAMELIST_OF_MODULE = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
      namelist /inputs/ mode
    end module
    module config
      use settings, only: inputs, chosen => mode
      implicit none
    contains
      subroutine step(v)
        integer, intent(out) :: v
        character(len=64) :: buf
        buf = '&inputs mode=2 /'
        read (buf, nml=inputs)
        if (chosen == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

STEP_WITH_FUNCTION = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout) :: mode
        integer, intent(out) :: v
        integer :: k, w(2)
        w = 0
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine

      integer function bump(m)
        integer, intent(inout) :: m
        m = 2
        bump = 1
      end function
    end module
    """)

DEFINED_OPERATION = dedent("""\
    module config
      implicit none
      integer :: mode
      interface operator(.bump.)
        module procedure bump
      end interface
    contains
      subroutine step(v)
        integer, intent(out) :: v
        integer :: k
        k = .bump. mode
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine

      integer function bump(m)
        integer, intent(in) :: m
        mode = m + 1
        bump = 1
      end function
    end module
    """)

# Sets the module variable `mode` of `config` before the call.
SET_MODE_AND_CALL_STEP = dedent("""\
    program check
      use config
      implicit none
      integer :: v
      mode = 1
      call step(v)
      print *, v
    end program
    """)

SHADOWED_INTRINSIC = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout) :: mode
        integer, intent(out) :: v
        integer :: k
        k = abs(mode)
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine

      integer function abs(m)
        integer, intent(inout) :: m
        m = 2
        abs = 1
      end function
    end module
    """)

TABLES = dedent("""\
    module tables
      implicit none
      integer :: table(2) = (/ 10, 20 /)
    end module
    """)

STEP_READING_TABLE = dedent("""\
    module config
      use tables
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout) :: mode
        integer, intent(out) :: v
        integer :: k
        k = table(mode)
        if (mode == 1) then
          v = k
        else
          v = 0
        end if
      end subroutine
    end module
    """)

STEP_WITH_POINTER = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(inout), target :: mode
        integer, intent(out) :: v
        integer, pointer :: p
        integer :: k
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

# `p` and `obj%p` point at the TARGET `mode`.
STEP_WITH_HOLDER = dedent("""\
    module config
      implicit none
      type holder
        integer, pointer :: p => null()
        integer :: x = 0
      end type
    contains
      subroutine step(mode, p, obj, v)
        integer, intent(inout), target :: mode
        integer, pointer, intent(inout) :: p
        type(holder), intent(inout) :: obj
        integer, intent(out) :: v
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_HOLDER = dedent("""\
    program check
      use config
      implicit none
      integer, target :: mode
      integer, pointer :: p
      type(holder) :: obj
      integer :: v
      mode = 1
      p => mode
      obj%p => mode
      call step(mode, p, obj, v)
      print *, v
    end program
    """)

# `get_ptr` and `obj%p` give the TARGET `mode`.
STEP_WITH_POINTER_RESULT = dedent("""\
    module config
      implicit none
      integer, target :: mode
      type holder
        integer, pointer :: p => null()
      end type
    contains
      function get_ptr(k) result(res)
        integer, intent(in), optional :: k
        integer, pointer :: res
        res => mode
      end function

      subroutine mutate_val(x)
        integer, intent(inout) :: x
        x = 2
      end subroutine

      integer function bump_val(x)
        integer, intent(inout) :: x
        x = 2
        bump_val = 0
      end function

      subroutine mutate_holder(h)
        type(holder), intent(in) :: h
        h%p = 2
      end subroutine

      subroutine step(obj, v)
        type(holder), intent(in) :: obj
        integer, intent(out) :: v
        integer :: k
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_POINTER_RESULT = dedent("""\
    program check
      use config
      implicit none
      type(holder) :: obj
      integer :: v
      mode = 1
      obj%p => mode
      call step(obj, v)
      print *, v
    end program
    """)

STEP_WITH_TYPE_BOUND = dedent("""\
    module config
      implicit none
      type holder
        integer, pointer :: p => null()
      contains
        procedure :: mutate => holder_mutate
      end type
    contains
      integer function holder_mutate(self, a)
        class(holder), intent(inout) :: self
        integer, intent(in), optional :: a
        self%p = 2
        holder_mutate = 0
      end function

      subroutine mutate(q)
        integer, pointer, intent(inout) :: q
        q = 2
      end subroutine

      subroutine step(mode, p, obj, objs, v)
        integer, intent(inout), target :: mode
        integer, pointer, intent(inout) :: p
        type(holder), intent(inout) :: obj
        type(holder), intent(inout) :: objs(2)
        integer, intent(out) :: v
        integer :: k
        k = 1
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_TYPE_BOUND = dedent("""\
    program check
      use config
      implicit none
      integer, target :: mode
      integer, pointer :: p
      type(holder) :: obj, objs(2)
      integer :: v
      mode = 1
      p => mode
      obj%p => mode
      objs(1)%p => mode
      call step(mode, p, obj, objs, v)
      print *, v
    end program
    """)

POINTER_COMPONENT = dedent("""\
    module config
      implicit none
      type holder
        integer, pointer :: p => null()
      end type
    contains
      subroutine step(cfg, t, v)
        type(holder), intent(inout) :: cfg
        allocatable :: cfg
        integer, target, intent(inout) :: t
        integer, intent(out) :: v
        t = 2
        if (cfg%p == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_POINTER_COMPONENT = dedent("""\
    program check
      use config
      implicit none
      type(holder), allocatable :: cfg
      integer, target :: t
      integer :: v
      allocate (cfg)
      t = 1
      cfg%p => t
      call step(cfg, t, v)
      print *, v
    end program
    """)

STATE = dedent("""\
    module state
      implicit none
      integer, target :: mode
    end module
    """)

STEP_CHANGING_STATE = dedent("""\
    module config
      use state
      implicit none
    contains
      subroutine step(p, v)
        integer, pointer, intent(inout) :: p
        integer, intent(out) :: v
        p = 2
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_STATE = dedent("""\
    program check
      use state
      use config
      implicit none
      integer, pointer :: p
      integer :: v
      mode = 1
      p => mode
      call step(p, v)
      print *, v
    end program
    """)

SUBSTRING_POINTER = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(in) :: mode
        integer, intent(out) :: v
        character(len=4), target :: strs(2)
        character(len=2), pointer :: p
        strs = 'abcd'
        p => strs(mode)(1:2)
        if (mode == 1) then
          v = len(p)
        else
          v = 0
        end if
      end subroutine
    end module
    """)

# The tested `mode`, `p` and `t` are one variable.
STEP_WITH_POINTER_DUMMY = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, p, t, v)
        integer, pointer, intent(inout) :: mode
        integer, pointer, intent(inout) :: p
        integer, target, intent(inout) :: t
        integer, intent(out) :: v
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_POINTER_DUMMY = dedent("""\
    program check
      use config
      implicit none
      integer, target :: t
      integer, pointer :: mode, p
      integer :: v
      t = 1
      mode => t
      p => t
      call step(mode, p, t, v)
      print *, v
    end program
    """)

STEP_WITH_EQUIVALENCE = dedent("""\
    module config
      implicit none
      integer :: mode, alias
      equivalence (mode, alias)
    contains
      subroutine step(v)
        integer, intent(out) :: v
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

STEP_WITH_SELECT_TYPE = dedent("""\
    module config
      implicit none
      type t
        integer :: mode
      end type
    contains
      integer function bump(x)
        type(t), intent(inout) :: x
        x%mode = 2
        bump = 0
      end function

      subroutine step(cfg, v)
        class(t), intent(inout){attribute} :: cfg
        integer, intent(out) :: v
        integer, pointer :: p
        integer :: k
        select type (m => cfg)
        type is (t)
          {body}
        end select
        if (cfg%mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_SELECT_TYPE = dedent("""\
    program check
      use config
      implicit none
      type(t){attribute} :: cfg
      integer :: v
      cfg%mode = 1
      call step(cfg, v)
      print *, v
    end program
    """)


def list_select_type_program(name, body, attribute=""):
    """
    List `STEP_WITH_SELECT_TYPE` with `body` under TYPE IS, and `attribute` on
    `cfg`.
    """
    return list_program(
        name,
        STEP_WITH_SELECT_TYPE.format(attribute=attribute, body=body),
        prints="2",
        main=CALL_STEP_WITH_SELECT_TYPE.format(attribute=attribute),
        conditions=("cfg%mode == 1",),
    )


# Inside the loop `mode` is its index, which the condition does not decide.
INDEX_HIDING = dedent("""\
    module config
      implicit none
    contains
      subroutine step(mode, v)
        integer, intent(in) :: mode
        integer, intent(out) :: v(2)
        v = 0
        do concurrent (mode = 1:2)
          if (mode == 1) then
            v(mode) = 10
          else
            v(mode) = 20
          end if
        end do
      end subroutine
    end module
    """)

CALL_STEP_WITH_INDEX = dedent("""\
    program check
      use config
      implicit none
      integer :: v(2)
      call step(1, v)
      print *, v
    end program
    """)

# A TARGET dummy may share its storage with another TARGET: with
# `call step(mode, mode, v)`, `x = 2` changes `mode`.
STEP_WITH_TARGETS = dedent("""\
    module config
      implicit none
      integer, target :: shared = 1
    contains
      subroutine step(mode, x, v)
        integer, intent(inout), target :: mode, x
        integer, intent(out) :: v
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_TARGETS = dedent("""\
    program check
      use config
      implicit none
      integer, target :: mode, x
      integer :: v
      mode = 1
      {call}
      print *, v
    end program
    """)

# `q` may point elsewhere.
STEP_WITH_TARGETS_AND_POINTER = STEP_WITH_TARGETS.replace(
    "    integer, intent(out) :: v\n",
    """\
    integer, intent(out) :: v
    integer, pointer :: q
    integer, target :: other
""",
)


# `apply` of `SOURCE` runs its first branch, where `list_apply_program` puts its
# statement.
# `reset` makes `bc(west)` periodic.
CALL_APPLY = dedent("""\
    program check
      use kinds
      use faces
      implicit none
      real :: u(0:4)
      bc = (/ INLET, WALL /)
      mode = 1
      u = 5
      call apply(u, 3)
      print *, nint(u)
    end program

    subroutine reset(b)
      use kinds
      implicit none
      integer, intent(inout) :: b(2)
      b(west) = PERIODIC
    end subroutine
    """)


def list_apply_program(name, statement, *, condition, prints):
    """List `faces::apply` of `SOURCE` with `statement` in its first branch."""
    return list_program(
        name,
        CONSTANTS,
        SOURCE.replace(
            "      u(0) = 1\n", f"      u(0) = 1\n      {statement}\n"
        ),
        prints=prints,
        main=CALL_APPLY,
        routine="faces::apply",
        conditions=(condition,),
    )


# A module that no source holds, whose namelist group holds `other`.
OUTSIDE_GROUP = dedent("""\
    module outside
      implicit none
      integer :: other = 0
      namelist /settings/ other
    end module
    """)

# A module that no source holds, with a pointer `ext`.
OUTSIDE_POINTER = dedent("""\
    module outside
      implicit none
      integer, pointer :: ext => null()
    end module
    """)

# A module that no source holds, with a TARGET `ext`.
OUTSIDE_TARGET = dedent("""\
    module outside
      implicit none
      integer, target :: ext = 1
    end module
    """)

# A module that no source holds, with a TARGET `mode`.
OUTSIDE_MODE = dedent("""\
    module outside
      implicit none
      integer, target :: mode = 1
    end module
    """)

# An external routine that no source holds, which changes its argument.
POKE_MODE = dedent("""\
    subroutine poke_mode(m)
      implicit none
      integer, intent(inout) :: m
      m = 2
    end subroutine
    """)


# `ext` of `outside` may point at `mode` or be its target.
STEP_CHANGING_OUTSIDE = dedent("""\
    module config
      use outside
      implicit none
    contains
      subroutine step(mode, v)
        {declaration}
        integer, intent(out) :: v
        ext = 2
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_EXT_TO_MODE = dedent("""\
    program check
      use outside
      use config
      implicit none
      integer, target :: mode
      integer :: v
      mode = 1
      ext => mode
      call step(mode, v)
      print *, v
    end program
    """)

CALL_STEP_WITH_MODE_TO_EXT = dedent("""\
    program check
      use outside
      use config
      implicit none
      integer, pointer :: mode
      integer :: v
      mode => ext
      call step(mode, v)
      print *, v
    end program
    """)

# The tested `mode` is a variable of `outside`.
STEP_WITH_OUTSIDE_MODE = dedent("""\
    module config
      use outside
      implicit none
    contains
      subroutine step(p, v)
        integer, pointer, intent(inout) :: p
        integer, intent(out) :: v
        {statement}
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_WITH_POINTER_TO_MODE = dedent("""\
    program check
      use outside
      use config
      implicit none
      integer, pointer :: p
      integer :: v
      p => mode
      call step(p, v)
      print *, v
    end program
    """)


# A module variable that `config::step` tests, and routines that change or only
# read it.
SETTINGS = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      integer function get_mode()
        get_mode = mode
      end function

      subroutine set()
        mode = 2
      end subroutine
    end module
    """)


# Comparing `state` with a number runs a function that also reads `mode`.
SETTINGS_WITH_OPERATOR = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
      type flag
        integer :: n = 1
      end type
      type(flag) :: state
      interface operator(==)
        module procedure match
      end interface
    contains
      logical function match(a, n)
        type(flag), intent(in) :: a
        integer, intent(in) :: n
        match = a%n == n .and. mode == 1
      end function
    end module
    """)


def write_settings_step(statement, condition, use, internal, routines):
    """
    Write `config::step`, which sets `v` by `condition` after `statement`.

    `use` is the USE statement of `config`, `internal` holds the internal
    routines of `step`, and `routines` the routines of `config` after it.
    Both start at the first column; `step` indents them.
    """
    return dedent("""\
        module config
          {use}
          implicit none
        contains
          subroutine step(v)
            integer, intent(out) :: v
            integer :: k
            {statement}
            if ({condition}) then
              v = 1
            else
              v = 2
            end if
        {internal}  end subroutine
        {routines}end module
        """).format(
        statement=statement,
        condition=condition,
        use=use,
        internal=indent(internal, "  "),
        routines=indent(routines, "  "),
    )


CALL_STEP_OF_SETTINGS = dedent("""\
    program check
      use config
      implicit none
      integer :: v
      call step(v)
      print *, v
    end program
    """)


def list_settings_program(
    name,
    statement,
    *,
    prints,
    condition="mode == 1",
    use="use settings",
    internal="",
    routines="",
    settings=SETTINGS,
    outside=(),
    outside_code=(),
    marks=(),
    must_specialize=False,
):
    """
    List the program of `settings`, a variant of `SETTINGS`, and
    `config::step` of `write_settings_step`, beside the modules `outside`
    that no source holds.
    """
    return list_program(
        name,
        settings,
        write_settings_step(statement, condition, use, internal, routines),
        prints=prints,
        main=CALL_STEP_OF_SETTINGS,
        conditions=(condition,),
        outside=outside,
        outside_code=outside_code,
        must_specialize=must_specialize,
        marks=marks,
    )


# Statements of `faces::apply` that change what a condition tests, or hide
# it under its name.
# Each condition holds in the first branch, so the statement runs.
STATEMENTS_OF_APPLY = [
    list_apply_program(
        "bc changes",
        "bc(west) = WALL",
        condition="bc(west) == INLET",
        prints="1 2 0 5 5",
    ),
    list_apply_program(
        "bc as actual",
        "call reset(bc)",
        condition="bc(west) == INLET",
        prints="1 3 5 5 5",
    ),
    list_apply_program(
        "mode changes", "mode = 2", condition="mode == 1", prints="1 0 0 5 5"
    ),
    list_apply_program(
        "DO over mode",
        dedent("""\
            do mode = 1, 2
                    u(mode) = 0
                  end do"""),
        condition="mode == 1",
        prints="1 2 0 5 5",
    ),
    list_apply_program(
        "FORALL over mode",
        "forall (mode = 1:2) u(mode) = 0",
        condition="mode == 1",
        prints="1 2 0 5 5",
    ),
    list_apply_program(
        "associate name mode",
        dedent("""\
            associate (mode => n)
                    u(mode) = 0
                  end associate"""),
        condition="mode == 1",
        prints="1 2 0 0 5",
    ),
    list_apply_program(
        "associate name mode of mode",
        dedent("""\
            associate (mode => mode + 1)
                    u(mode) = 0
                  end associate"""),
        condition="mode == 1",
        prints="1 2 0 5 5",
    ),
]


@dataclass(frozen=True)
class StepStatement:
    """A statement of step, its test inputs and expected output."""

    name: str
    statement: str
    prints: str
    buffer: str = ""
    must_specialize: bool = False
    call: str = ""


# Statements that change `mode` without assigning its name.
STATEMENTS_CHANGING_MODE = [
    list_program(
        case.name,
        STEP_AFTER_STATEMENT.format(
            statement=case.statement, buffer=case.buffer
        ),
        prints=case.prints,
    )
    for case in [
        StepStatement(
            "READ into mode", "read (buf, *) mode", prints="2", buffer="2"
        ),
        StepStatement(
            "IOSTAT= mode",
            "read (buf, *, iostat=mode) k",
            prints="2",
            buffer="x",
        ),
        StepStatement("STAT= mode", "allocate (a(2), stat=mode)", prints="2"),
        StepStatement(
            "implied DO over mode",
            "write (buf, *) (w(mode), mode = 1, 2)",
            prints="2",
        ),
        StepStatement(
            "associate name changes mode",
            dedent("""\
                associate (m => mode)
                      m = 2
                    end associate"""),
            prints="2",
        ),
    ]
]


# Statements that only read `mode`.
STATEMENTS_READING_MODE = [
    *[
        list_program(
            case.name,
            STEP_AFTER_STATEMENT.format(statement=case.statement, buffer="2"),
            prints=case.prints,
            must_specialize=True,
        )
        for case in [
            StepStatement("WRITE of mode", "write (buf, *) mode", prints="1"),
            StepStatement("subscript mode", "k = w(mode)", prints="1"),
            StepStatement("abs of mode", "k = abs(mode)", prints="1"),
            StepStatement("max of mode", "k = max(mode, 1)", prints="1"),
            StepStatement(
                "READ subscripted by mode",
                "read (buf, *, iostat=k) w(mode)",
                prints="1",
            ),
            StepStatement(
                "READ implied DO to mode",
                "read (buf, *) (w(k), k = 1, mode)",
                prints="1",
            ),
            StepStatement(
                "ALLOCATE bound mode", "allocate (a(mode), stat=k)", prints="1"
            ),
            StepStatement(
                "WRITE implied DO to mode",
                "write (buf, *) (w(k), k = 1, mode)",
                prints="1",
            ),
            StepStatement(
                "FORALL to mode", "forall (k = 1:mode) w(k) = mode", prints="1"
            ),
            StepStatement(
                "DO CONCURRENT to mode",
                dedent("""\
                    do concurrent (k = 1:mode)
                          w(k) = mode
                        end do"""),
                prints="1",
            ),
            StepStatement(
                "two associate names read mode",
                dedent("""\
                    associate (m => mode)
                          w(m) = m
                        end associate
                        associate (m => mode)
                          w(m) = m
                        end associate"""),
                prints="1",
            ),
        ]
    ],
    list_program(
        "array of another source",
        TABLES,
        STEP_READING_TABLE,
        prints="10",
        must_specialize=True,
    ),
]


# A NAMELIST read changes the objects of its group, which it does not name.
NAMELIST_READS = [
    list_program(
        "NAMELIST read with NML=",
        write_namelist_step("read (buf, nml=settings)", "&settings mode=2 /"),
        prints="2",
    ),
    list_program(
        "NAMELIST read",
        write_namelist_step("read (buf, settings)", "&settings mode=2 /"),
        prints="2",
    ),
    list_program(
        "NAMELIST read of another group",
        write_namelist_step("read (buf, nml=others)", "&others k=2 /"),
        prints="1",
        must_specialize=True,
    ),
    list_program(
        "NAMELIST read of a module's group",
        NAMELIST_OF_MODULE,
        prints="2",
        main=CALL_STEP_OF_SETTINGS,
        conditions=("chosen == 1",),
    ),
    list_program(
        "NAMELIST read of an object renamed in another module",
        NAMELIST_OF_MODULE.replace(
            "module config\n  use settings, only: inputs, chosen => mode\n",
            dedent("""\
                module mid
                  use settings, only: chosen => mode
                end module
                module config
                  use settings, only: inputs
                  use mid
                """),
        ),
        prints="2",
        main=CALL_STEP_OF_SETTINGS,
        conditions=("chosen == 1",),
    ),
]


# Function references that change `mode`.
FUNCTION_REFERENCES = [
    *[
        list_program(
            case.name,
            STEP_WITH_FUNCTION.format(statement=case.statement),
            prints=case.prints,
        )
        for case in [
            StepStatement(
                "function changes mode", "k = bump(mode)", prints="2"
            ),
            StepStatement(
                "function in a condition",
                "if (bump(mode) > 0) k = 1",
                prints="2",
            ),
            StepStatement(
                "function in a DO bound",
                dedent("""\
                    do k = 1, bump(mode)
                          w(k) = k
                        end do"""),
                prints="2",
            ),
            StepStatement(
                "function in a subscript", "w(bump(mode)) = 1", prints="2"
            ),
            StepStatement(
                "function with a keyword", "k = bump(m = mode)", prints="2"
            ),
            StepStatement(
                "function of an associate name",
                dedent("""\
                    associate (m => mode)
                          k = bump(m)
                        end associate"""),
                prints="2",
            ),
        ]
    ],
    list_program(
        "defined operation",
        DEFINED_OPERATION,
        prints="2",
        main=SET_MODE_AND_CALL_STEP,
    ),
    list_program("shadowed intrinsic", SHADOWED_INTRINSIC, prints="2"),
]


# Pointers and TARGETs that may share storage with what a condition tests.
POINTERS_TO_MODE = [
    *[
        list_program(
            case.name,
            STEP_WITH_POINTER.format(statement=case.statement),
            prints=case.prints,
        )
        for case in [
            StepStatement(
                "pointer to mode changes it",
                dedent("""\
                    p => mode
                        p = 2"""),
                prints="2",
            ),
            StepStatement(
                "pointer to mode reads it",
                dedent("""\
                    p => mode
                        k = p"""),
                prints="1",
            ),
            StepStatement(
                "pointer to associate name",
                dedent("""\
                    associate (m => mode)
                          p => m
                          p = 2
                        end associate"""),
                prints="2",
            ),
        ]
    ],
    *[
        list_program(
            case.name,
            STEP_WITH_HOLDER.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_HOLDER,
        )
        for case in [
            StepStatement("pointer dummy", "p = 2", prints="2"),
            StepStatement("pointer component", "obj%p = 2", prints="2"),
            StepStatement(
                "associate name of pointer",
                dedent("""\
                    associate (m => p)
                          m = 2
                        end associate"""),
                prints="2",
            ),
        ]
    ],
    list_program(
        "pointer dummy with TARGET statement",
        STEP_WITH_HOLDER.replace(
            "    integer, intent(inout), target :: mode\n",
            """\
    integer, intent(inout) :: mode
    target :: mode
""",
        ).format(statement="p = 2"),
        prints="2",
        main=CALL_STEP_WITH_HOLDER,
    ),
    *[
        list_program(
            case.name,
            STEP_WITH_POINTER_RESULT.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_POINTER_RESULT,
        )
        for case in [
            StepStatement(
                "pointer result assigned", "get_ptr(1) = 2", prints="2"
            ),
            StepStatement(
                "pointer result as actual",
                "call mutate_val(get_ptr())",
                prints="2",
            ),
            StepStatement(
                "pointer result with a keyword",
                "call mutate_val(get_ptr(k = 1))",
                prints="2",
            ),
            StepStatement(
                "pointer result to function",
                "k = bump_val(get_ptr())",
                prints="2",
            ),
            StepStatement(
                "parenthesized holder", "call mutate_holder((obj))", prints="2"
            ),
            StepStatement(
                "merged holder",
                "call mutate_holder(merge(obj, obj, .true.))",
                prints="2",
            ),
        ]
    ],
    *[
        list_program(
            case.name,
            STEP_WITH_TYPE_BOUND.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_TYPE_BOUND,
        )
        for case in [
            StepStatement("pointer actual", "call mutate(p)", prints="2"),
            StepStatement(
                "type-bound function", "k = obj%mutate()", prints="2"
            ),
            StepStatement(
                "type-bound function with a keyword",
                "k = obj%mutate(a = 1)",
                prints="2",
            ),
            StepStatement(
                "type-bound function of an element",
                "k = objs(1)%mutate(k)",
                prints="2",
            ),
        ]
    ],
    list_program(
        "pointer component with ALLOCATABLE statement",
        POINTER_COMPONENT,
        prints="2",
        main=CALL_STEP_WITH_POINTER_COMPONENT,
        conditions=("cfg%p == 1",),
    ),
    list_program(
        "pointer to TARGET of another source",
        STATE,
        STEP_CHANGING_STATE,
        prints="2",
        main=CALL_STEP_WITH_STATE,
    ),
    *[
        list_program(
            case.name,
            STEP_WITH_POINTER_DUMMY.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_POINTER_DUMMY,
            must_specialize=case.must_specialize,
        )
        for case in [
            StepStatement(
                "pointer beside tested pointer",
                "p = 2",
                prints="2",
            ),
            StepStatement(
                "TARGET beside tested pointer",
                "t = 2",
                prints="2",
            ),
            StepStatement(
                "tested pointer left alone",
                "v = 0",
                prints="1",
                must_specialize=True,
            ),
        ]
    ],
    list_select_type_program(
        "pointer to SELECT TYPE name",
        dedent("""\
            p => m%mode
                  p = 2"""),
        attribute=", target",
    ),
    *[
        list_program(
            case.name,
            STEP_WITH_TARGETS.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_TARGETS.format(call=case.call),
        )
        for case in [
            StepStatement(
                "TARGET dummy shares mode",
                "x = 2",
                prints="2",
                call="call step(mode, mode, v)",
            ),
            StepStatement(
                "TARGET module variable",
                "shared = 2",
                prints="2",
                call="call step(shared, mode, v)",
            ),
        ]
    ],
]


# Pointers and TARGETs beside `mode` that leave it alone.
POINTERS_BESIDE_MODE = [
    list_program(
        "allocatable and component beside a TARGET",
        STEP_WITH_HOLDER.replace(
            "    integer, intent(out) :: v\n",
            """\
    integer, intent(out) :: v
    integer, allocatable :: work(:)
""",
        ).format(
            statement=dedent("""\
                allocate (work(2))
                    work(1) = 3
                    obj%x = work(1)""")
        ),
        prints="1",
        main=CALL_STEP_WITH_HOLDER,
        must_specialize=True,
    ),
    list_program(
        "pointer to substring subscripted by mode",
        SUBSTRING_POINTER,
        prints="2",
        must_specialize=True,
    ),
    *[
        list_program(
            case.name,
            STEP_WITH_TARGETS_AND_POINTER.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_TARGETS.format(call="call step(mode, x, v)"),
            must_specialize=True,
        )
        for case in [
            StepStatement(
                "pointer pointed elsewhere", "q => other", prints="1"
            ),
            StepStatement("pointer nullified", "nullify (q)", prints="1"),
            StepStatement(
                "pointer allocated",
                dedent("""\
                    allocate (q)
                        deallocate (q)"""),
                prints="1",
            ),
        ]
    ],
]


# Other names of `mode`, and another variable under its name.
OTHER_NAMES_OF_MODE = [
    *[
        list_program(
            case.name,
            STEP_WITH_EQUIVALENCE.format(statement=case.statement),
            prints=case.prints,
            main=SET_MODE_AND_CALL_STEP,
        )
        for case in [
            StepStatement("EQUIVALENCE changes mode", "alias = 2", prints="2"),
            StepStatement("EQUIVALENCE left alone", "v = 0", prints="1"),
        ]
    ],
    list_select_type_program("SELECT TYPE name changes mode", "m%mode = 2"),
    list_select_type_program("SELECT TYPE name to function", "k = bump(m)"),
    list_program(
        "index hides mode",
        INDEX_HIDING,
        prints="10 20",
        main=CALL_STEP_WITH_INDEX,
    ),
    list_settings_program(
        "USE rename as actual argument",
        "call twice(m2)",
        prints="2",
        use="use settings, only: mode, m2 => mode",
        routines=dedent("""\
            subroutine twice(x)
              integer, intent(inout) :: x
              x = 2 * x
            end subroutine
            """),
    ),
    list_settings_program(
        "USE rename as pointer target",
        dedent("""\
            block
                  integer, pointer :: p
                  p => m2
                  p = 2
                end block"""),
        prints="2",
        use="use settings, only: mode, m2 => mode",
        settings=SETTINGS.replace("integer :: mode", "integer, target :: mode"),
    ),
    list_settings_program(
        "USE rename in BLOCK changes mode",
        dedent("""\
            block
                  use settings, only: m3 => mode
                  m3 = 2
                end block"""),
        prints="2",
    ),
]


# `step`, whose call of `inspect` calls `poke_global` beside `use outside`.
STEP_BESIDE_POKE_GLOBAL = write_settings_step(
    "call inspect()",
    "mode == 1",
    "use settings",
    "",
    dedent("""\
        subroutine inspect()
          use outside
          call poke_global()
        end subroutine
        """),
)

# `step` of `settings` after an external routine that no source holds, which
# changes `mode` by its own USE statement: `main` holds it, since it uses
# `settings`.
CALL_STEP_AFTER_POKE_GLOBAL = (
    dedent("""\
        subroutine poke_global()
          use settings
          implicit none
          mode = 2
        end subroutine
        """)
    + CALL_STEP_OF_SETTINGS
)


# Code that no source holds.
OUTSIDE_CODE = [
    list_program(
        "NAMELIST read of a group of outside code",
        STEP_AFTER_STATEMENT.format(
            buffer="&settings other=2 /", statement="read (buf, nml=settings)"
        ).replace("  implicit none\n", "  use outside\n  implicit none\n", 1),
        prints="1",
        outside=(OUTSIDE_GROUP,),
    ),
    list_program(
        "outside pointer to TARGET mode",
        STEP_CHANGING_OUTSIDE.format(
            declaration="integer, intent(inout), target :: mode"
        ),
        prints="2",
        main=CALL_STEP_WITH_EXT_TO_MODE,
        outside=(OUTSIDE_POINTER,),
    ),
    list_program(
        "outside target of pointer mode",
        STEP_CHANGING_OUTSIDE.format(
            declaration="integer, pointer, intent(inout) :: mode"
        ),
        prints="2",
        main=CALL_STEP_WITH_MODE_TO_EXT,
        outside=(OUTSIDE_TARGET,),
    ),
    *[
        list_program(
            case.name,
            STEP_WITH_OUTSIDE_MODE.format(statement=case.statement),
            prints=case.prints,
            main=CALL_STEP_WITH_POINTER_TO_MODE,
            outside=(OUTSIDE_MODE,),
        )
        for case in [
            StepStatement(
                "pointer to mode of outside code", "p => mode", prints="1"
            ),
            # Outside code may give the tested `mode` the TARGET attribute.
            StepStatement(
                "store through pointer to mode of outside code",
                "p = 2",
                prints="2",
            ),
        ]
    ],
    # Intrinsic assignment and intrinsic operators on intrinsic types run no
    # routine of `outside`, which `inspect` uses wholesale.
    list_settings_program(
        "intrinsic operations beside a module of outside code",
        "call inspect(k)",
        prints="1",
        routines=dedent("""\
            subroutine inspect(k)
              use outside
              integer, intent(out) :: k
              k = 0
              if (mode <= 0) k = 1
            end subroutine
            """),
        outside=(OUTSIDE_TARGET,),
        must_specialize=True,
    ),
    # `outside` brings only `ext`, as the patterns say: neither `put` nor
    # `mode` of the host is hidden in `inspect`.
    list_settings_program(
        "names that the patterns of outside code leave to the host",
        "call inspect(k)",
        prints="1",
        routines=dedent("""\
            subroutine inspect(k)
              use outside
              integer, intent(out) :: k
              call put(k, mode)
            end subroutine
            """),
        settings=dedent("""\
            module settings
              implicit none
              integer :: mode = 1
              interface put
                module procedure put_int
              end interface
            contains
              subroutine put_int(to, from)
                integer, intent(out) :: to
                integer, intent(in) :: from
                to = from
              end subroutine
            end module
            """),
        outside=(OUTSIDE_TARGET,),
        outside_code=("ext",),
        must_specialize=True,
    ),
    # `outside` brings only `ext`, as the patterns say, so `poke_mode` is an
    # external routine that no source holds, which may change its argument.
    list_settings_program(
        "external routine beside a module of outside code",
        "call inspect()",
        prints="2",
        routines=dedent("""\
            subroutine inspect()
              use outside
              call poke_mode(mode)
            end subroutine
            """),
        outside=(OUTSIDE_TARGET, POKE_MODE),
        outside_code=("ext",),
    ),
    # Without patterns, `outside` brings no name.
    # No source defines `poke_global`, so it may change `mode`.
    list_program(
        "external routine beside a module of outside code without patterns",
        SETTINGS,
        STEP_BESIDE_POKE_GLOBAL,
        prints="2",
        refusal="calls poke_global, which no source defines",
        main=CALL_STEP_AFTER_POKE_GLOBAL,
        outside=(OUTSIDE_TARGET,),
    ),
    # `put_int` takes the arguments of `put`: no routine of `outside` that
    # extends `put` may take them too.
    # `settings` and `outside` are used in one scope: neither hides the
    # other's names.
    list_settings_program(
        "generic call that a routine of the sources takes beside outside code",
        "call inspect(k)",
        prints="1",
        routines=dedent("""\
            subroutine inspect(k)
              use settings
              use outside
              integer, intent(out) :: k
              call put(k, mode)
            end subroutine
            """),
        settings=dedent("""\
            module settings
              implicit none
              integer :: mode = 1
              interface put
                module procedure put_int
              end interface
            contains
              subroutine put_int(to, from)
                integer, intent(out) :: to
                integer, intent(in) :: from
                to = from
              end subroutine
            end module
            """),
        outside=(OUTSIDE_TARGET,),
        must_specialize=True,
    ),
]


# The ways of changing a tested variable that #153 lists, but for VOLATILE,
# which no program can show.
HOLES_OF_153 = [
    list_settings_program(
        "internal function changes mode",
        "k = inner()",
        prints="2",
        internal=dedent("""\
            contains
              integer function inner()
                mode = 2
                inner = 0
              end function
            """),
    ),
    list_settings_program(
        "internal subroutine changes mode",
        "call inner()",
        prints="2",
        internal=dedent("""\
            contains
              subroutine inner()
                mode = 2
              end subroutine
            """),
    ),
    list_settings_program(
        "USE rename changes mode",
        "m2 = 2",
        prints="2",
        use="use settings, only: mode, m2 => mode",
    ),
    list_settings_program(
        "routine of another module changes mode",
        "call set()",
        prints="2",
    ),
    list_settings_program(
        "routine of the same module changes mode",
        "call set_here()",
        prints="2",
        routines=dedent("""\
            subroutine set_here()
              mode = 2
            end subroutine
            """),
    ),
    list_settings_program(
        "condition calls a function",
        "mode = 2",
        prints="2",
        condition="get_mode() == 1",
    ),
    list_settings_program(
        "condition runs a redefined operator",
        "mode = 2",
        prints="2",
        condition="state == 1",
        settings=SETTINGS_WITH_OPERATOR,
    ),
]


# Routines that only read `mode` or change a variable of their own, a store
# through a pointer where `mode` is no TARGET, and a condition that calls an
# intrinsic function.
ROUTINES_READING_MODE = [
    list_settings_program(
        "internal function reads mode",
        "k = inner()",
        prints="1",
        internal=dedent("""\
            contains
              integer function inner()
                inner = mode
              end function
            """),
        must_specialize=True,
    ),
    list_settings_program(
        "internal function changes its own mode",
        "k = inner()",
        prints="1",
        internal=dedent("""\
            contains
              integer function inner()
                integer :: mode
                mode = 2
                inner = mode
              end function
            """),
        must_specialize=True,
    ),
    list_settings_program(
        "routine of another module reads mode",
        "k = get_mode()",
        prints="1",
        must_specialize=True,
    ),
    list_settings_program(
        "store through pointer to another variable",
        dedent("""\
            block
                  integer, target :: other
                  integer, pointer :: p
                  p => other
                  p = 2
                end block"""),
        prints="1",
        must_specialize=True,
    ),
    list_settings_program(
        "BLOCK changes its own mode",
        dedent("""\
            block
                  integer :: mode
                  mode = 2
                end block"""),
        prints="1",
        must_specialize=True,
    ),
    list_settings_program(
        "condition calls an intrinsic function",
        "k = 0",
        prints="1",
        condition="abs(mode) == 1",
        must_specialize=True,
    ),
]


# `settings` for the programs that hand `outside` the tested TARGET `bc`.
SETTINGS_WITH_TARGET = dedent("""\
    module settings
      implicit none
      integer, target :: bc(2) = 1
    end module
    """)


def write_keeping_outside(declarations, routines):
    """
    Write the module `outside`, which no source holds: its routines keep
    pointers to what they are given, and `poke` stores 2 through them.

    `declarations` and `routines` start at the second column.
    """
    return dedent("""\
        module outside
          implicit none
          integer, pointer :: kept(:) => null()
        {declarations}contains
          subroutine poke()
            if (associated(kept)) kept = 2
          end subroutine
        {routines}end module
        """).format(declarations=declarations, routines=routines)


def write_inspecting_config(
    declarations, statements, module_declarations="", module_routines=""
):
    """
    Write `config::step`, which tests `bc(1) == 1` after `inspect` runs
    `statements` beside a wholesale USE of `outside`.
    """
    return dedent("""\
        module config
          use settings
          implicit none
        {module_declarations}contains
          subroutine step(v)
            integer, intent(out) :: v
            integer :: k
            k = 0
            call inspect(k)
            if (bc(1) == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine

          subroutine inspect(k)
            use outside
            integer, intent(inout) :: k
        {declarations}{statements}    call poke()
          end subroutine
        {module_routines}end module
        """).format(
        module_declarations=module_declarations,
        declarations=declarations,
        statements=statements,
        module_routines=module_routines,
    )


def list_keeping_program(
    name, outside, config, settings=SETTINGS_WITH_TARGET, outside_code=()
):
    """List a program where `outside` keeps `bc`, which then prints 2."""
    return list_program(
        name,
        settings,
        config,
        prints="2",
        main=CALL_STEP_OF_SETTINGS,
        conditions=("bc(1) == 1",),
        outside=(outside,),
        outside_code=outside_code,
    )


# Operations and calls beside a module of outside code that may run its
# routines: by their ranks, by POINTER against ALLOCATABLE, or by a name of
# `outside` that hides the host's.
OUTSIDE_ROUTINES_OF_OPERATIONS = [
    list_keeping_program(
        "assignment of an array to a scalar",
        write_keeping_outside(
            "  interface assignment(=)\n    module procedure from_array\n"
            "  end interface\n",
            dedent("""\
                  subroutine from_array(a, b)
                    integer, intent(out) :: a
                    integer, intent(in), target :: b(:)
                    a = 0
                    kept => b
                  end subroutine
                """),
        ),
        write_inspecting_config("", "    k = bc\n"),
    ),
    list_keeping_program(
        "sum of arrays of two ranks",
        write_keeping_outside(
            "  interface operator(+)\n    module procedure add21\n"
            "  end interface\n",
            dedent("""\
                  integer function add21(a, b)
                    integer, intent(in) :: a(:, :)
                    integer, intent(in), target :: b(:)
                    add21 = 0
                    kept => b
                  end function
                """),
        ),
        write_inspecting_config(
            "    integer :: w(2, 2)\n", "    w = 0\n    k = w + bc\n"
        ),
    ),
    list_keeping_program(
        "generic call of a POINTER where the sources take an ALLOCATABLE",
        write_keeping_outside(
            "  interface put\n    module procedure put_pointer\n"
            "  end interface\n",
            dedent("""\
                  subroutine put_pointer(to, from)
                    integer, pointer :: to(:)
                    integer, intent(in), target :: from(:)
                    kept => from
                  end subroutine
                """),
        ),
        write_inspecting_config(
            "    integer, pointer :: p(:)\n",
            "    p => null()\n    call put(p, bc)\n",
        ),
        settings=dedent("""\
            module settings
              implicit none
              integer, target :: bc(2) = 1
              interface put
                module procedure put_allocatable
              end interface
            contains
              subroutine put_allocatable(to, from)
                integer, allocatable, intent(inout) :: to(:)
                integer, intent(in) :: from(:)
              end subroutine
            end module
            """),
    ),
    list_keeping_program(
        "variable of outside code hides the host's",
        write_keeping_outside(
            dedent("""\
                  type t
                    integer :: v = 0
                  end type
                  type(t) :: x
                  interface operator(+)
                    module procedure add
                  end interface
                """),
            dedent("""\
                  function add(a, b)
                    type(t), intent(in) :: a
                    integer, intent(in), target :: b(:)
                    integer :: add(2)
                    add = 0
                    kept => b
                  end function
                """),
        ),
        write_inspecting_config(
            "    integer :: w(2)\n",
            "    w = x + bc\n",
            module_declarations="  integer :: x(2) = 0\n",
        ),
    ),
    list_keeping_program(
        "kind of outside code hides the host's",
        write_keeping_outside(
            "  integer, parameter :: rk = 8\n"
            "  interface put\n    module procedure put_8\n  end interface\n",
            dedent("""\
                  subroutine put_8(to, from)
                    integer(8), intent(in) :: to
                    integer, intent(in), target :: from(:)
                    kept => from
                  end subroutine
                """),
        ),
        write_inspecting_config(
            "    integer(rk) :: r\n", "    r = 0\n    call put(r, bc)\n"
        ),
        settings=dedent("""\
            module settings
              implicit none
              integer, parameter :: rk = 4
              integer, target :: bc(2) = 1
              interface put
                module procedure put_4
              end interface
            contains
              subroutine put_4(to, from)
                integer(rk), intent(in) :: to
                integer, intent(in) :: from(:)
              end subroutine
            end module
            """),
    ),
    list_keeping_program(
        "routine of outside code hides the host's",
        write_keeping_outside(
            "",
            dedent("""\
                  subroutine foo(a)
                    integer, intent(in), target :: a(:)
                    kept => a
                  end subroutine
                """),
        ),
        write_inspecting_config(
            "",
            "    call foo(bc)\n",
            module_routines=dedent("""\
                  subroutine foo(a)
                    integer, intent(in) :: a(:)
                  end subroutine
                """),
        ),
    ),
    # The patterns name each name of `outside`: its `foo` hides the host's.
    list_keeping_program(
        "routine of outside code that the patterns name hides the host's",
        write_keeping_outside(
            "",
            dedent("""\
                  subroutine foo(a)
                    integer, intent(in), target :: a(:)
                    kept => a
                  end subroutine
                """),
        ),
        write_inspecting_config(
            "",
            "    call foo(bc)\n",
            module_routines=dedent("""\
                  subroutine foo(a)
                    integer, intent(in) :: a(:)
                  end subroutine
                """),
        ),
        outside_code=("foo", "poke", "kept"),
    ),
]


def write_openmp_step(body, declarations="integer :: mode = 1", routines=""):
    """
    Write `config::step`, which runs `body` after `v = 0` and `s = 0`.

    `declarations` are those of `config`, which uses `omp_lib`, and
    `routines` the routines of `config` after `step`.
    All three start at the first column; `write_openmp_step` indents them.
    """
    return dedent("""\
        module config
          use omp_lib
          implicit none
        {declarations}
        contains
          subroutine step(v)
            integer, intent(out) :: v
            integer :: i, s
            v = 0
            s = 0
        {body}  end subroutine
        {routines}end module
        """).format(
        declarations=indent(declarations, "  "),
        body=indent(body, "    "),
        routines=indent(routines, "  "),
    )


def list_openmp_program(
    name,
    body,
    *,
    prints,
    declarations="integer :: mode = 1",
    routines="",
    main=CALL_STEP_OF_SETTINGS,
    **options,
):
    """
    List the program of `config::step` of `write_openmp_step`, which
    `Program.openmp` builds.
    """
    return list_program(
        name,
        write_openmp_step(body, declarations, routines),
        prints=prints,
        main=main,
        openmp=True,
        **options,
    )


# `depobj` objects of `config`.
DEPENDENCE_OBJECTS = dedent("""\
    integer(omp_depend_kind) :: o = 0
    integer :: x = 0
    """)

# `mode` is THREADPRIVATE, and `scatter` gives each thread's copy its own
# value: 1 on the first thread, 2 on the second.
THREADPRIVATE_MODE = dedent("""\
    integer :: mode = 1
    !$omp threadprivate(mode)
    """)
SCATTER = dedent("""\
    subroutine scatter()
      !$omp parallel
      mode = 1 + omp_get_thread_num()
      !$omp end parallel
    end subroutine
    """)
CALL_SCATTER_AND_STEP = dedent("""\
    program check
      use config
      implicit none
      integer :: v
      call scatter()
      call step(v)
      print *, v
    end program
    """)

# Clauses and directives that change their list items with no statement
# doing it (#209).
# Where the IF is inside the construct, its name names the private copy.
OPENMP_CLAUSES = [
    list_openmp_program(
        "linear changes mode after loop",
        dedent("""\
            !$omp parallel do linear(mode) reduction(+:s)
            do i = 1, 4
              s = s + mode
            end do
            !$omp end parallel do
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
            """),
        prints="2",
    ),
    list_openmp_program(
        "linear changes mode in loop",
        dedent("""\
            !$omp parallel do linear(mode) reduction(+:s)
            do i = 1, 4
              if (mode == 1) then
                s = s + 1
              else
                s = s + 10
              end if
            end do
            !$omp end parallel do
            v = s
            """),
        prints="22",
    ),
    list_openmp_program(
        "linear in called routine changes mode",
        dedent("""\
            call advance()
            if (mode == 1) then
              v = 1
            else
              v = 2
            end if
            """),
        prints="2",
        routines=dedent("""\
            subroutine advance()
              integer :: i, s
              s = 0
              !$omp parallel do linear(mode) reduction(+:s)
              do i = 1, 4
                s = s + mode
              end do
              !$omp end parallel do
            end subroutine
            """),
    ),
    list_openmp_program(
        "reduction of parallel starts mode at identity",
        dedent("""\
            !$omp parallel reduction(+:mode) reduction(+:s) num_threads(1)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end parallel
            v = s
            """),
        prints="10",
    ),
    list_openmp_program(
        "max reduction of parallel do starts mode at identity",
        dedent("""\
            !$omp parallel do reduction(max:mode) reduction(+:s)
            do i = 1, 2
              if (mode == 1) then
                s = s + 1
              else
                s = s + 10
              end if
            end do
            !$omp end parallel do
            v = s
            """),
        prints="20",
    ),
    list_openmp_program(
        "reduction of simd starts mode at identity",
        dedent("""\
            !$omp simd reduction(+:mode)
            do i = 1, 2
              if (mode == 1) then
                s = s + 1
              else
                s = s + 10
              end if
            end do
            v = s
            """),
        prints="20",
    ),
    list_openmp_program(
        "reduction of scope starts mode at identity",
        dedent("""\
            !$omp parallel num_threads(1)
            !$omp scope reduction(+:mode)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end scope
            !$omp end parallel
            v = s
            """),
        prints="10",
    ),
    list_openmp_program(
        "in_reduction of task starts mode at identity",
        dedent("""\
            !$omp parallel num_threads(1)
            !$omp single
            !$omp taskgroup task_reduction(+:mode)
            !$omp task in_reduction(+:mode) shared(s)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end task
            !$omp end taskgroup
            !$omp end single
            !$omp end parallel
            v = s
            """),
        prints="10",
    ),
    list_openmp_program(
        "depobj changes its object",
        dedent("""\
            !$omp depobj(o) depend(inout: x)
            if (o == 0) then
              v = 1
            else
              v = 2
            end if
            """),
        prints="2",
        conditions=("o == 0",),
        declarations=DEPENDENCE_OBJECTS,
    ),
    list_openmp_program(
        "depobj in called routine changes its object",
        dedent("""\
            call init()
            if (o == 0) then
              v = 1
            else
              v = 2
            end if
            """),
        prints="2",
        conditions=("o == 0",),
        declarations=DEPENDENCE_OBJECTS,
        routines=dedent("""\
            subroutine init()
              !$omp depobj(o) depend(inout: x)
            end subroutine
            """),
    ),
    list_openmp_program(
        "THREADPRIVATE mode differs between threads",
        dedent("""\
            !$omp parallel reduction(+:s)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end parallel
            v = s
            """),
        prints="11",
        declarations=THREADPRIVATE_MODE,
        routines=SCATTER,
        main=CALL_SCATTER_AND_STEP,
    ),
    list_openmp_program(
        "firstprivate copies mode",
        dedent("""\
            !$omp parallel firstprivate(mode) reduction(+:s)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end parallel
            v = s
            """),
        prints="2",
        must_specialize=True,
    ),
    list_program(
        "detach changes its event handle",
        dedent("""\
            module config
              use omp_lib
              implicit none
            contains
              subroutine step(e, done, v)
                integer(omp_event_handle_kind), value :: e
                integer(omp_event_handle_kind), intent(out) :: done
                integer, intent(out) :: v
                integer :: w
                v = 0
                !$omp task detach(e)
                w = 1
                !$omp end task
                if (e == 0) then
                  v = 1
                else
                  v = 2
                end if
                done = e
              end subroutine
            end module
            """),
        prints="2",
        main=dedent("""\
            program check
              use omp_lib
              use config
              implicit none
              integer :: v
              integer(omp_event_handle_kind) :: done
              !$omp parallel num_threads(2)
              !$omp single
              call step(0_omp_event_handle_kind, done, v)
              call omp_fulfill_event(done)
              !$omp end single
              !$omp end parallel
              print *, v
            end program
            """),
        conditions=("e == 0",),
        openmp=True,
    ),
]


# `step` sets `v` by `mode`.
STEP_BY_MODE = dedent("""\
    if (mode == 1) then
      v = 1
    else
      v = 2
    end if
    """)

# Clauses and directives that change nothing, or only what their construct
# names (#220).
OPENMP_DEFAULTS_AND_DECLARATIONS = [
    list_openmp_program(
        "default firstprivate copies mode",
        dedent("""\
            !$omp parallel default(firstprivate) reduction(+:s)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end parallel
            v = s
            """),
        prints="2",
        must_specialize=True,
    ),
    list_openmp_program(
        "default private keeps shared mode",
        dedent("""\
            !$omp parallel default(private) shared(mode) reduction(+:s)
            if (mode == 1) then
              s = s + 1
            else
              s = s + 10
            end if
            !$omp end parallel
            v = s
            """),
        prints="2",
        must_specialize=True,
    ),
    list_openmp_program(
        "default private of do covers only its loop",
        dedent("""\
            !$omp parallel do default(private) reduction(+:s)
            do i = 1, 2
              s = s + i
            end do
            if (mode == 1) then
              v = s
            else
              v = s + 100
            end if
            """),
        prints="3",
        must_specialize=True,
    ),
    list_openmp_program(
        "declare target of module changes nothing",
        STEP_BY_MODE,
        prints="1",
        declarations=dedent("""\
            integer :: mode = 1
            integer :: table(2) = 0
            !$omp declare target(table)
            """),
        must_specialize=True,
    ),
    list_openmp_program(
        "requires of module changes nothing",
        STEP_BY_MODE,
        prints="1",
        declarations=dedent("""\
            integer :: mode = 1
            !$omp requires atomic_default_mem_order(seq_cst)
            """),
        must_specialize=True,
    ),
    list_openmp_program(
        "declare simd of function changes nothing",
        dedent("""\
            !$omp simd reduction(+:s)
            do i = 1, 2
              s = s + twice(i)
            end do
            if (mode == 1) then
              v = s
            else
              v = s + 100
            end if
            """),
        prints="6",
        routines=dedent("""\
            integer function twice(k)
              !$omp declare simd(twice) notinbranch
              integer, value :: k
              twice = 2 * k
            end function
            """),
        must_specialize=True,
    ),
]


# A module that no source holds, whose `run_it` runs the routine it is handed.
OUTSIDE_RUNNING = dedent("""\
    module outside
      implicit none
      integer, target :: ext = 1
    contains
      subroutine run_it(f)
        external :: f
        call f()
      end subroutine
    end module
    """)


def write_openmp_line_step(specification, body, routines="", use=""):
    """
    Write `config::step`, whose specification part starts with `use`, ends
    with `specification`, and whose body runs `body` before it sets `v` by
    `mode`.

    `routines` are those of `config` after `step`.
    All four start at the first column; this indents them.
    """
    return dedent("""\
        module config
          implicit none
          integer :: mode = 1
        contains
          subroutine step(v)
        {use}    integer, intent(out) :: v
        {specification}{body}    if (mode == 1) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        {routines}end module
        """).format(
        specification=indent(specification, "    "),
        body=indent(body, "    "),
        routines=indent(routines, "  "),
        use=indent(use, "    "),
    )


CALL_STEP_IN_MODE_2 = dedent("""\
    program check
      use config
      implicit none
      integer :: v
      mode = 2
      call step(v)
      print *, v
    end program
    """)

# `count` calls a function of `omp_lib`, with OpenMP.
COUNT_THREAD = dedent("""\
    subroutine count()
      !$ use omp_lib
      integer :: tid
      tid = 0
      !$ tid = omp_get_thread_num()
    end subroutine
    """)


def write_step_running(body, routines=""):
    """
    Write `config::step`, which runs `body` to set `v`.

    `routines` are those of `config` after `step`.
    Both start at the first column; this indents them.
    """
    return dedent("""\
        module config
          implicit none
          integer :: mode = 1
        contains
          subroutine step(v)
            integer, intent(out) :: v
        {body}  end subroutine
        {routines}end module
        """).format(body=indent(body, "    "), routines=indent(routines, "  "))


# `kinds` and `other` give `fast` values of their own.
FAST_CONSTANTS = dedent("""\
    module kinds
      integer, parameter :: fast = 1
    end module
    module other
      integer, parameter :: fast = 2
    end module
    """)

# `step` tests `mode == fast`, where `fast` comes from `kinds`, and with
# OpenMP from `other`.
STEP_OF_OTHER_FAST = dedent("""\
    module config
      use kinds
      implicit none
      integer :: mode = 1
    contains
      subroutine step(v)
        !$ use other, only: fast
        integer, intent(out) :: v
        if (mode == fast) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

# `step`, whose call of `inspect` hands `set` of `settings` to `run_it` beside
# `use outside`: the name `set` is that of `settings` where `outside` cannot
# bring it, and may be either where it can.
HANDED_BESIDE_OUTSIDE = [
    list_settings_program(
        f"routine handed to outside code beside its module, {patterns}",
        "call inspect()",
        prints="2",
        routines=dedent("""\
            subroutine inspect()
              use outside
              call run_it(set)
            end subroutine
            """),
        outside=(OUTSIDE_RUNNING,),
        outside_code=outside_code,
    )
    for patterns, outside_code in [
        ("no patterns", ()),
        ("patterns of its names", ("run_it", "ext")),
        ("a pattern names the routine", ("run_it", "ext", "set")),
    ]
]


# Lines that only OpenMP compiles are their statements, built with OpenMP
# (#219).
OPENMP_ONLY_LINES = [
    list_program(
        "declaration and assignment",
        write_openmp_line_step("!$ integer :: tid\n", "!$ tid = 0\n"),
        prints="1",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
        must_specialize=True,
    ),
    list_program(
        "declaration and assignment in mode 2",
        write_openmp_line_step("!$ integer :: tid\n", "!$ tid = 0\n"),
        prints="2",
        main=CALL_STEP_IN_MODE_2,
        openmp=True,
        serial=True,
        must_specialize=True,
    ),
    list_program(
        "assignment in called routine",
        write_openmp_line_step(
            "",
            "call count()\n",
            dedent("""\
                subroutine count()
                  integer :: tid
                  tid = 1
                  !$ tid = 0
                end subroutine
                """),
        ),
        prints="1",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        must_specialize=True,
    ),
    list_program(
        "function of omp_lib that outside code names",
        write_openmp_line_step("", "call count()\n", COUNT_THREAD),
        prints="1",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        outside_code=("omp_*",),
        must_specialize=True,
    ),
    list_program(
        "assignment of mode",
        write_openmp_line_step("", "!$ mode = 2\n"),
        prints="2",
        refusal=re.escape("mode = 2") + ".*with OpenMP",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
    ),
    list_program(
        "assignment of mode in called routine",
        write_openmp_line_step(
            "",
            "call reset()\n",
            dedent("""\
                subroutine reset()
                  !$ mode = 2
                end subroutine
                """),
        ),
        prints="2",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
    ),
    # With OpenMP, the IF tests the local `mode`.
    list_program(
        "declaration hides mode",
        write_openmp_line_step("!$ integer :: mode\n", "!$ mode = 2\n"),
        prints="2",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
    ),
    # With OpenMP, `fast` is 2 and `mode == fast` is false.
    list_program(
        "USE gives constant another value",
        FAST_CONSTANTS,
        STEP_OF_OTHER_FAST,
        prints="2",
        refusal="config::step.* with OpenMP",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
    ),
    # Without OpenMP, the IF has no other branch, and it is folded away.
    list_program(
        "ELSE that only OpenMP compiles",
        write_step_running(
            dedent("""\
                v = 0
                if (mode == 2) then
                  v = 1
                !$ else
                !$  v = 2
                end if
                """)
        ),
        prints="2",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    list_program(
        "ELSE IF that only OpenMP compiles",
        write_step_running(
            dedent("""\
                v = 0
                if (mode == 2) then
                  v = 1
                !$ else if (v == 0) then
                !$  v = 3
                end if
                """)
        ),
        prints="3",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    list_program(
        "ELSE that only OpenMP compiles after chosen branch",
        write_step_running(
            dedent("""\
                if (mode == 1) then
                  v = 1
                !$ else
                !$  v = 2
                end if
                """)
        ),
        prints="1",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    list_program(
        "line that only OpenMP compiles continues statement",
        write_step_running(
            dedent("""\
                v = 0 + &
                !$ & 5 + &
                  0
                if (mode == 1) then
                  v = v + 1
                end if
                """)
        ),
        prints="6",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    list_program(
        "line that only OpenMP compiles continues condition",
        write_step_running(
            dedent("""\
                v = 0
                if (mode == 1 &
                !$ & .and. v == 0 &
                ) then
                  v = 1
                end if
                """)
        ),
        prints="1",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    # A continuation line that only OpenMP compiles may start with `!$&`.
    list_program(
        "continuation line that only OpenMP compiles continues condition",
        write_step_running(
            dedent("""\
                if (mode == 2 &
                !$& .or. mode == 1 &
                ) then
                  v = 1
                else
                  v = 2
                end if
                """)
        ),
        prints="1",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    list_program(
        "continuation line that only OpenMP compiles changes mode",
        write_step_running(
            dedent("""\
                v = 0 + &
                !$& bump() + &
                  0
                if (mode == 1) then
                  v = v + 1
                end if
                """),
            dedent("""\
                integer function bump()
                  mode = 2
                  bump = 0
                end function
                """),
        ),
        prints="0",
        main=CALL_STEP_OF_SETTINGS,
        openmp=True,
        serial=True,
    ),
    # A tested dummy argument keeps its meaning under `omp_lib` (#210).
    list_program(
        "USE of omp_lib before directive that opens body",
        dedent("""\
            module config
              implicit none
            contains
              subroutine step(mode, v)
                !$ use omp_lib
                integer, intent(in) :: mode
                integer, intent(out) :: v
                integer :: i
                !$omp parallel do
                do i = 1, 4
                end do
                !$omp end parallel do
                v = 0
                !$ v = omp_get_max_threads() * 0
                if (mode == 1) then
                  v = v + 1
                else
                  v = v + 2
                end if
              end subroutine
            end module
            """),
        prints="1",
        openmp=True,
        outside_code=("omp_*",),
        must_specialize=True,
    ),
]


# A task that `step` opens may run after `step` returns, when `check` has
# changed what the conditions test (#219).
DEFERRED_TASKS = [
    list_program(
        "task runs after call",
        dedent("""\
            module config
              use omp_lib
              implicit none
              integer :: mode = 1
              integer :: result = 0
              integer :: flag = 0
            contains
              subroutine step()
                integer :: f
                !$omp task
                do
                  !$omp atomic read
                  f = flag
                  if (f == 1) exit
                end do
                !$omp flush
                if (mode == 1) then
                  result = 1
                else
                  result = 2
                end if
                !$omp end task
              end subroutine
            end module
            """),
        prints="2",
        main=dedent("""\
            program check
              use config
              implicit none
              !$omp parallel num_threads(2)
              !$omp single
              call step()
              mode = 2
              !$omp flush
              !$omp atomic write
              flag = 1
              !$omp end single
              !$omp end parallel
              print *, result
            end program
            """),
        openmp=True,
    ),
]


PROGRAMS = [
    *STATEMENTS_OF_APPLY,
    *STATEMENTS_CHANGING_MODE,
    *STATEMENTS_READING_MODE,
    *NAMELIST_READS,
    *FUNCTION_REFERENCES,
    *POINTERS_TO_MODE,
    *POINTERS_BESIDE_MODE,
    *OTHER_NAMES_OF_MODE,
    *OUTSIDE_CODE,
    *OUTSIDE_ROUTINES_OF_OPERATIONS,
    *HOLES_OF_153,
    *ROUTINES_READING_MODE,
    *OPENMP_CLAUSES,
    *OPENMP_DEFAULTS_AND_DECLARATIONS,
    *HANDED_BESIDE_OUTSIDE,
    *DEFERRED_TASKS,
    *OPENMP_ONLY_LINES,
]


@pytest.mark.parametrize("program", PROGRAMS)
def test_specialization_refuses_routine_or_keeps_what_it_prints(
    tmp_path, program
):
    # As `prepare` does, give `specialize` the summaries of all sources.
    def specialize_program():
        return specialize_step(
            *program.sources,
            routine=program.routine,
            conditions=program.conditions,
            outside_code=program.outside_code,
        )

    if program.refusal is not None:
        with pytest.raises(ValueError, match=program.refusal):
            specialize_program()
        return

    try:
        text = specialize_program()
    except ValueError as refusal:
        if program.must_specialize:
            pytest.fail(f"specialize refuses the routine: {refusal}")
        return

    builds = [
        program.openmp,
        *([False] if program.openmp and program.serial else []),
    ]
    originals = [
        run_program(
            tmp_path / f"original-{openmp}",
            *program.outside,
            *program.sources,
            program.main,
            openmp=openmp,
        )
        for openmp in builds
    ]
    if originals[0] != program.prints.split():
        pytest.fail(f"The original prints {originals[0]}, not {program.prints}")

    for openmp, original in zip(builds, originals, strict=True):
        specialized = run_program(
            tmp_path / f"specialized-{openmp}",
            *program.outside,
            *program.sources[:-1],
            text,
            program.main,
            openmp=openmp,
        )
        assert specialized == original


@pytest.mark.parametrize(
    ("declarations", "use"),
    [
        pytest.param(
            "integer :: mode = 1",
            "asynchronous :: mode",
            id="ASYNCHRONOUS statement in config",
        ),
        pytest.param(
            "integer, asynchronous :: mode = 1", "", id="ASYNCHRONOUS"
        ),
        pytest.param(
            "integer :: mode = 1\n  asynchronous :: mode",
            "",
            id="ASYNCHRONOUS statement",
        ),
        pytest.param(
            "integer :: mode = 1, other\n  equivalence (mode, other)",
            "",
            id="EQUIVALENCE",
        ),
        pytest.param("integer, bind(c) :: mode = 1", "", id="BIND(C)"),
        pytest.param(
            "integer :: mode = 1\n  bind(c) :: mode", "", id="BIND statement"
        ),
        pytest.param(
            "integer :: mode = 1\n  !$omp threadprivate(mode)",
            "",
            id="THREADPRIVATE",
        ),
        pytest.param(
            "integer :: mode = 1, other = 1\n"
            "  !$omp threadprivate(other, &\n"
            "  !$omp& mode)",
            "",
            id="THREADPRIVATE continued",
        ),
    ],
)
def test_tested_variable_reached_unnamed_is_refused(declarations, use):
    settings = SETTINGS.replace("integer :: mode = 1", declarations)
    config = write_settings_step(
        statement="k = 0",
        condition="mode == 1",
        use=f"use settings\n  {use}",
        internal="",
        routines="",
    )
    with pytest.raises(ValueError, match="tests mode"):
        specialize_step(settings, config)


@pytest.mark.parametrize(
    ("bound", "extent"),
    [("len('..')", 2), ("merge(4,3,.true..and..false.)", 3)],
)
@pytest.mark.parametrize("assignment", ["shared = 1", "box%field = values"])
def test_assignment_with_uncertain_operand_rank_prevents_specialization(
    bound, extent, assignment
):
    # If lib supplies the assignment, it may call on_event and change j.
    source = dedent(f"""\
        module app
          use lib
          implicit none
          type container
            integer :: field({bound})
          end type
          type(container), target :: box
          integer, target :: shared({bound})
          integer :: j, values({extent})
        contains
          subroutine on_event() bind(c)
            j = 1
          end subroutine
          subroutine s()
            {assignment}
            if (j == 0) then
              values = 2
            end if
          end subroutine
        end module
        """)
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize(
            source,
            ["app::s"],
            ("j == 0",),
            collect_integer_constants([source]),
            summarize_changes([source]),
        )


# Statements after which nothing that a program prints changes, but code that
# no source shows could change `mode`.
@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            """\
            block
                  asynchronous :: m2
                end block""",
            id="ASYNCHRONOUS statement in BLOCK",
        ),
    ],
)
def test_statement_reaching_tested_variable_is_refused(statement):
    settings = SETTINGS.replace("integer :: mode", "integer, target :: mode")
    config = write_settings_step(
        statement=dedent(statement),
        condition="mode == 1",
        use="use settings, only: mode, m2 => mode",
        internal="",
        routines="",
    )
    with pytest.raises(ValueError, match="may change what"):
        specialize_step(settings, config)


def specialize_active_step(directive, tested="on"):
    """Specialize `config::step` for the negation of `tested`."""
    source = dedent(f"""\
        module config
          implicit none
          type settings
            logical :: on
          end type
          type(settings) :: s
          logical :: on = .false.
        contains
          subroutine step(v)
            integer, intent(out) :: v
            v = 0
            {directive}
            if ({tested}) then
              v = 1
            else
              v = 2
            end if
          end subroutine
        end module
        """)
    return specialize(
        source,
        ["config::step"],
        (f".not. {tested}",),
        collect_integer_constants([source]),
        summarize_changes([source]),
    )


@pytest.mark.parametrize(
    ("directive", "tested"),
    [
        ("!$fort active(on)", "on"),
        ("!$FORT ACTIVE(ON)", "on"),
        ("!$fort active(s%on)", "s%on"),
    ],
)
def test_active_directive_setting_tested_variable_is_refused(directive, tested):
    with pytest.raises(ValueError, match=re.escape(directive)):
        specialize_active_step(directive, tested)


@pytest.mark.parametrize(
    "directive",
    [
        "!$fort active",
        "!$fort active(a, b)",
        "!$fort active(f(x))",
        "!$fort active(on) if(on)",
    ],
)
def test_malformed_active_directive_is_refused(directive):
    with pytest.raises(
        ValueError, match="does not recognize: " + re.escape(directive)
    ):
        specialize_active_step(directive)


@pytest.mark.parametrize(
    "directive",
    [
        "!$fort active(s%on)",
        "!$fort private(v)",
        "v=0 !$fort active(on)",
        "v=0 !$fort active(a,b)",
    ],
)
def test_directive_leaving_tested_variable_unchanged_allows_specialization(
    directive,
):
    assert "if ((.not. on)) then" in specialize_active_step(directive)


@pytest.mark.parametrize(
    ("declaration", "routines", "detail"),
    [
        pytest.param(
            "integer :: mode",
            dedent("""\
                subroutine share()
                  use transport, only: send
                  call send(mode)
                end subroutine
                """),
            "which outside code may keep: settings::share: CALL send(mode)",
            id="direct",
        ),
        pytest.param(
            "integer :: mode",
            dedent("""\
                subroutine share()
                  call pass(mode)
                end subroutine
                subroutine pass(x)
                  use transport, only: send
                  integer :: x
                  call send(x)
                end subroutine
                """),
            "which outside code may keep: settings::share: CALL pass(mode)"
            " -> settings::pass: CALL send(x)",
            id="through dummy argument",
        ),
        pytest.param(
            "integer :: mode",
            dedent("""\
                subroutine second()
                  use transport, only: send
                  call send(mode)
                end subroutine
                subroutine first()
                  use transport, only: send
                  call send(mode)
                end subroutine
                """),
            "which outside code may keep: settings::first: CALL send(mode)",
            id="two routines",
        ),
        pytest.param(
            "integer :: mode",
            dedent("""\
                subroutine share()
                  call pass(mode)
                end subroutine
                subroutine pass(x)
                  integer :: x
                  call forward()
                contains
                  subroutine forward()
                    use transport, only: send
                    call send(x)
                  end subroutine
                end subroutine
                """),
            "which outside code may keep: settings::share: CALL pass(mode)"
            " -> settings::pass: CALL forward"
            " -> settings::pass::forward: CALL send(x)",
            id="through internal routine",
        ),
        pytest.param(
            "integer :: mode",
            dedent("""\
                subroutine share()
                  call pass(mode)
                end subroutine
                subroutine pass(x)
                  use transport, only: ping, invoke
                  integer :: x
                  call ping()
                  call invoke(forward)
                contains
                  subroutine forward()
                    use transport, only: send
                    call send(x)
                  end subroutine
                end subroutine
                """),
            "which outside code may keep: settings::share: CALL pass(mode)"
            " -> settings::pass: CALL invoke(forward)"
            " -> settings::pass::forward: CALL send(x)",
            id="through callback",
        ),
        pytest.param(
            "integer, target :: mode",
            dedent("""\
                subroutine share(p)
                  use transport, only: send
                  integer, pointer :: p
                  call send(p)
                end subroutine
                """),
            "which a pointer may reach. Outside code may keep a pointer: "
            "settings::share: CALL send(p)",
            id="through pointer",
        ),
    ],
)
def test_tested_variable_that_outside_code_may_keep_is_refused(
    declaration, routines, detail
):
    # `send` of a module that no source holds may keep `mode` and change it
    # during any later call of outside code.
    settings = SETTINGS.replace("end module", routines + "end module")
    settings = settings.replace("integer :: mode", declaration)
    config = write_settings_step(
        statement="k = 0",
        condition="mode == 1",
        use="use settings",
        internal="",
        routines="",
    )
    message = f"An assumed condition of config::step tests mode, {detail}"
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        specialize_step(settings, config)


@pytest.mark.parametrize(
    ("statement", "routines", "steps"),
    [
        pytest.param(
            "call reset()",
            dedent("""\
                subroutine reset()
                  call set()
                end subroutine
                """),
            "CALL reset -> config::reset: CALL set -> settings::set: mode = 2$",
            id="refusal_names_each_call_to_change",
        ),
        pytest.param(
            "call forward(mode)",
            dedent("""\
                subroutine forward(x)
                  integer, intent(inout) :: x
                  call change(x)
                end subroutine

                subroutine change(y)
                  integer, intent(inout) :: y
                  y = 2
                end subroutine
                """),
            r"CALL forward\(mode\) -> config::forward: "
            r"CALL change\(x\) -> config::change: y = 2$",
            id="refusal_follows_changed_argument_into_callee",
        ),
        pytest.param(
            "call show(mode)",
            dedent("""\
                subroutine show(x)
                  integer, intent(inout) :: x
                  print *, x
                  call set()
                end subroutine
                """),
            r"CALL show\(mode\) -> config::show: CALL set -> settings::set: "
            r"mode = 2$",
            id="argument that the callee only reads",
        ),
        pytest.param(
            "call count(mode, 2)",
            dedent("""\
                recursive subroutine count(x, n)
                  integer, intent(inout) :: x
                  integer, intent(in) :: n
                  if (n > 0) call count(x, n - 1)
                  x = x + 1
                end subroutine
                """),
            r"CALL count\(mode, 2\) -> config::count: x = x \+ 1$",
            id="recursive routine",
        ),
    ],
)
def test_refusal_traces_calls_to_change(statement, routines, steps):
    config = write_settings_step(
        statement=statement,
        condition="mode == 1",
        use="use settings",
        internal="",
        routines=routines,
    )
    with pytest.raises(ValueError, match="tests: " + steps):
        specialize_step(SETTINGS, config)


@pytest.mark.parametrize(
    ("body", "directive"),
    [
        pytest.param(
            dedent("""\
                !$omp task
                if (mode == 1) v = 1
                !$omp end task
                """),
            "!$omp task",
            id="task",
        ),
        pytest.param(
            dedent("""\
                !$omp taskloop
                do i = 1, 4
                  if (mode == 1) s = s + 1
                end do
                !$omp end taskloop
                !$omp taskwait
                """),
            "!$omp taskloop",
            id="taskloop then taskwait",
        ),
        pytest.param(
            dedent("""\
                !$omp taskloop simd
                do i = 1, 4
                  s = s + i
                end do
                !$omp end taskloop simd
                if (mode == 1) v = 1
                """),
            "!$omp taskloop simd",
            id="taskloop simd before IF",
        ),
        pytest.param(
            dedent("""\
                !$omp parallel master taskloop
                do i = 1, 4
                  s = s + i
                end do
                !$omp end parallel master taskloop
                if (mode == 1) v = 1
                """),
            "!$omp parallel master taskloop",
            id="combined",
        ),
    ],
)
def test_routine_that_opens_task_is_refused(body, directive):
    # A task's body may run after the routine returns, when what the
    # conditions test has changed.
    source = write_openmp_step(
        dedent("""\
            if (mode == 1) then
              v = 1
            end if
            """)
        + body
    )
    with pytest.raises(ValueError, match=re.escape(directive)):
        specialize_step(source)


@pytest.mark.parametrize(
    ("body", "routines", "line"),
    [
        # Built with -fopenacc, the directive would apply to the IF (#221).
        pytest.param(
            dedent("""\
                !$acc parallel loop
                do i = 1, 4
                end do
                !$acc end parallel loop
                """),
            "",
            "!$acc parallel loop",
            id="construct that opens body",
        ),
        # It changes `mode` to the device's copy, with no statement doing it.
        pytest.param(
            "!$acc update self(mode)\n",
            "",
            "!$acc update self(mode)",
            id="update",
        ),
        pytest.param(
            "call copy()\n",
            dedent("""\
                subroutine copy()
                  !$acc update self(mode)
                end subroutine
                """),
            "!$acc update self(mode)",
            id="in called routine",
        ),
    ],
)
def test_routine_that_runs_directive_of_other_sentinel_is_refused(
    body, routines, line
):
    source = write_openmp_step(
        body + "if (mode == 1) v = 1\n", routines=routines
    )
    with pytest.raises(ValueError, match=re.escape(line)):
        specialize_step(source)


@pytest.mark.parametrize(
    ("body", "routines", "outside_code", "statement"),
    [
        pytest.param(
            "call count()\n",
            COUNT_THREAD.replace("omp_lib", "threads").replace("omp_", ""),
            ("MPI_*",),
            "get_thread_num",
            id="function that outside code does not name",
        ),
    ],
)
def test_line_that_only_openmp_compiles_is_refused_with_openmp(
    body, routines, outside_code, statement
):
    source = write_openmp_line_step("", body, routines)
    with pytest.raises(
        ValueError, match=re.escape(statement) + ".*with OpenMP"
    ):
        specialize_step(source, outside_code=outside_code)


# `step` loops in parallel over `i` before it tests `mode`; its specification
# part ends with `{specification}`, and `{opening}` opens the loop.
STEP_OPENING_WITH_DIRECTIVE = dedent("""\
    module config
      implicit none
      integer :: mode = 1, i, v
    contains
      subroutine step()
    {specification}
    {opening}
        do i = 1, 4
        end do
        !$omp end parallel do
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

CALL_STEP_OPENING_WITH_DIRECTIVE = dedent("""\
    program check
      use config
      implicit none
      call step()
      print *, v
    end program
    """)


def write_opening_step(specification, opening):
    """
    Write `STEP_OPENING_WITH_DIRECTIVE` with the lines of `specification` and
    of `opening`, each indented as a line of `step`.
    """
    return STEP_OPENING_WITH_DIRECTIVE.format(
        specification=indent("\n".join(specification), "    "),
        opening=indent("\n".join(opening), "    "),
    )


def specialize_opening(tmp_path, specification, opening):
    """
    Specialize `step` of `write_opening_step(specification, opening)` for
    `mode == 1`, and return what comes before the IF that tests it and what
    follows.

    Built with OpenMP, the original and the specialized text must print `1`.
    """
    source = write_opening_step(specification, opening)
    text = specialize_step(source)
    for name, version in (("original", source), ("specialized", text)):
        printed = run_program(
            tmp_path / name,
            version,
            CALL_STEP_OPENING_WITH_DIRECTIVE,
            openmp=True,
        )
        assert printed == ["1"], name

    head, rest = text.split("    if ((mode == 1)) then\n")
    return head, rest


@pytest.mark.parametrize(
    ("specification", "opening"),
    [
        pytest.param(["integer :: k"], ["!$omp parallel do"], id="parallel do"),
        pytest.param([], ["!$omp parallel do"], id="no specification"),
        pytest.param(
            ["integer :: k"],
            ["!$omp parallel do &", "!$omp& private(k)"],
            id="continued",
        ),
    ],
)
def test_condition_test_comes_before_directive_that_opens_body(
    tmp_path, specification, opening
):
    head, rest = specialize_opening(tmp_path, specification, opening)
    assert "!$omp" not in head

    # Both bodies hold the directive, its continuation and its end.
    folded, original = rest.split("    else\n", 1)
    for body in (folded, original):
        assert body.startswith(indent("\n".join(opening), "    "))
        assert "    !$omp end parallel do\n" in body


def test_declarative_directive_stays_before_condition_test(tmp_path):
    declaration = ["integer, save :: t", "!$omp threadprivate(t)"]
    head, rest = specialize_opening(
        tmp_path, declaration, ["!$omp parallel do"]
    )

    assert head.endswith(indent("\n".join(declaration), "    ") + "\n")
    assert "!$omp parallel do" not in head
    assert rest.startswith("    !$omp parallel do\n")


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("!$omp allocate(k)", id="allocate"),
        pytest.param(
            "!$omp metadirective default(nothing)",
            id="metadirective",
        ),
    ],
)
def test_openmp_line_that_may_open_body_or_not_is_refused(line):
    source = write_opening_step(["integer :: k", line], ["!$omp parallel do"])
    with pytest.raises(ValueError, match="config::step.*" + re.escape(line)):
        specialize_step(source)


def read_opening_line(specification, opening):
    """
    Read the line that the body of `step` of
    `write_opening_step(specification, opening)` starts with, as `specialize`
    writes it twice.
    """
    source = write_opening_step(specification, opening)
    routine = next(
        scope
        for scope in list_routines(parse_fortran(source))
        if scope.qualified == "config::step"
    )
    return source.splitlines()[read_body_span(routine).first - 1].strip()


# `specialize` reaches these only where the routine names no tested variable
# that `omp_lib` may hide; the program case "declaration and assignment" builds
# the first with OpenMP.
@pytest.mark.parametrize(
    ("specification", "opening", "line"),
    [
        pytest.param(
            ["!$ integer :: tid"],
            ["!$ tid = 0", "!$omp parallel do"],
            "!$ tid = 0",
            id="assignment after declaration",
        ),
        pytest.param(
            ["!$ use omp_lib"],
            ["!$omp parallel do"],
            "!$omp parallel do",
            id="USE",
        ),
    ],
)
def test_body_starts_at_first_executable_line_that_only_openmp_compiles(
    specification, opening, line
):
    assert read_opening_line(specification, opening) == line


# The change summaries may not recognize a directive that only declares
# either (#209), so these are read where `specialize` reads the body.
@pytest.mark.parametrize(
    "declaration",
    [
        "!$omp declare simd",
        "!$omp declare target",
        "!$omp requires reverse_offload",
    ],
)
def test_body_starts_after_directive_that_only_declares(declaration):
    opening = read_opening_line([declaration], ["!$omp parallel do"])
    assert opening == "!$omp parallel do"


@pytest.mark.parametrize(
    "lines",
    [
        pytest.param(["!$ k = 1 + &", "!$ & 2"], id="continued"),
        pytest.param(["!$ k = 1; k = 2"], id="two statements"),
    ],
)
def test_openmp_only_line_of_no_one_statement_is_refused(lines):
    with pytest.raises(ValueError, match=re.escape(lines[0])):
        read_opening_line(["integer :: k", *lines], [])


# `step` tests `mode`, which `settings` brings beside `use outside`.
STEP_BESIDE_OUTSIDE = dedent("""\
    module stepping
      implicit none
    contains
      subroutine step(v)
        use outside
        use settings, only: mode
        integer, intent(out) :: v
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)


def test_variable_that_held_module_brings_beside_outside_module_is_tested(
    mpi_patterns,
):
    sources = [SETTINGS, STEP_BESIDE_OUTSIDE]
    text = specialize_step(
        *sources, routine="stepping::step", outside_code=mpi_patterns
    )
    assert "if ((mode == 1)) then\n      v = 1\n" in text
