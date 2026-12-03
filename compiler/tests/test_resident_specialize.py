"""A procedure gets a second body with the branches that assumed conditions decide folded away."""

from pathlib import Path

import pytest

from compiler.resident.project import (
    Assumption,
    ResidentProject,
    Selection,
    prepare,
)
from compiler.resident.specialize import integer_parameters, specialize
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

PARAMETERS = """module kinds
  integer, parameter :: WALL = 1, PERIODIC = 3, &  ! boundary kinds
                        INLET = 4
  integer, parameter :: west = 1, east = 2
  integer, parameter :: shifted = WALL + 1
  real, parameter :: half = 0.5
end module
module other
  integer, parameter :: INLET = 4, east = 7
end module
"""

SOURCE = """module faces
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
"""


def test_named_integer_constants_are_collected_unless_their_value_is_ambiguous():
    constants = integer_parameters([PARAMETERS])
    assert constants == {"wall": 1, "periodic": 3, "inlet": 4, "west": 1}
    # east has two values, shifted is not a literal, half is not an integer.


def test_a_named_constant_is_read_from_its_declaration_whatever_lines_it_spans():
    # A comment line inside a continued declaration, as ELMM's config_types.f90 has one.
    modes = "module modes\n  integer, parameter :: A = 1, &\n  ! the masked solver\n    B = -4\nend module\n"
    assert integer_parameters([modes]) == {"a": 1, "b": -4}


def test_decided_branches_are_folded_in_a_copy_of_the_body():
    constants = integer_parameters([PARAMETERS])
    result = specialize(
        SOURCE,
        ["faces::apply"],
        ("bc(west) == PERIODIC", "bc(east) == PERIODIC"),
        constants,
    )
    head, rest = result.split(
        "    if ((bc(west) == PERIODIC) .and. &\n        (bc(east) == PERIODIC)) then\n"
    )
    folded, original = rest.split(
        "    else\n    if (bc(west)==INLET .and. mode/=2) then\n", 1
    )
    # Declarations and the comment before the first statement come first, unchanged; the original body follows.
    first = "    if (bc(west)==INLET .and. mode/=2) then\n"
    assert head == SOURCE.split(first)[0]
    assert (
        original
        == SOURCE.split(first)[1].split("  end subroutine")[0]
        + "    end if\n  end subroutine\nend module\n"
    )
    # The two decided chains leave their periodic nests next to each other.
    assert folded.startswith(
        "      do i = 0, 0\n        u(i) = u(n)\n      end do\n"
        "      do i = n+1, n+1\n        u(i) = u(1)\n      end do\n"
    )
    # An undecided branch stays, a decided false one goes, and a decided true one becomes the ELSE.
    assert (
        "    if (mode==2) then\n      u(1) = 0\n    else\n      u(1) = 3\n    end if\n"
        in folded
    )
    assert "u(1) = 2" not in folded
    # A one-line IF is left as it is.
    assert folded.rstrip().endswith("if (.not. bc(west)==PERIODIC) u(2) = 0")


def test_an_else_if_that_becomes_the_first_branch_is_an_if():
    constants = integer_parameters([PARAMETERS])
    result = specialize(
        SOURCE, ["faces::apply"], ("bc(west) == WALL",), constants
    )
    folded = result.split("    if ((bc(west) == WALL)) then\n")[1].split(
        "    else\n    if (bc(west)==INLET .and. mode/=2) then\n"
    )[0]
    # The inlet branch needs another kind and goes; the wall branch after it is decided and replaces the chain.
    assert folded.startswith(
        "      u(0) = -u(1)\n    if (bc(east)==PERIODIC) then\n"
    )
    # In the third chain the first branch is undecided, so the decided one after it becomes its ELSE.
    assert (
        "    if (mode==2) then\n      u(1) = 0\n    else\n      u(1) = 2\n    end if\n"
        in folded
    )
    # With the first branch dropped and the second undecided, an ELSE IF would have to open the construct.
    result = specialize(
        SOURCE.replace("mode/=2) then", "mode==9) then"),
        ["faces::apply"],
        ("mode == 2",),
        integer_parameters([PARAMETERS]),
    )
    folded = result.split("    if ((mode == 2)) then\n")[1].split(
        "    else\n    if (bc(west)==INLET"
    )[0]
    assert folded.startswith(
        "    if (bc(west)==WALL .or. (bc(west)==INLET .and. mode==2)) then\n"
    )


def test_an_order_comparison_of_known_values_is_decided_too():
    # ELMM tells its ordinary boundary kinds from the parallel ones by a range.
    source = SOURCE.replace(
        "    else if (bc(west)==PERIODIC) then\n",
        "    else if (bc(west) < INLET .or. bc(west) >= 9) then\n",
    )
    constants = integer_parameters([PARAMETERS])
    folded = specialize(
        source, ["faces::apply"], ("bc(west) == PERIODIC",), constants
    ).split("    else\n    if (bc(west)==INLET")[0]
    assert (
        "      do i = 0, 0\n        u(i) = u(n)\n      end do\n    if (bc(east)==PERIODIC) then\n"
        in folded
    )
    folded = specialize(
        source.replace("< INLET", "> INLET"),
        ["faces::apply"],
        ("bc(west) == PERIODIC",),
        constants,
    ).split("    else\n    if (bc(west)==INLET")[0]
    assert "      u(0) = u(1)\n    if (bc(east)==PERIODIC) then\n" in folded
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
        (("bc(west) == east",), "no known integer value"),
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
            integer_parameters([PARAMETERS]),
        )


def test_a_body_that_cannot_be_written_twice_is_refused():
    named = SOURCE.replace(
        "      do i = 0, 0\n", "      halo: do i = 0, 0\n"
    ).replace(
        "        u(i) = u(n)\n      end do\n",
        "        u(i) = u(n)\n      end do halo\n",
    )
    with pytest.raises(ValueError, match="cannot be written twice"):
        specialize(
            named,
            ["faces::apply"],
            ("bc(west) == PERIODIC",),
            integer_parameters([PARAMETERS]),
        )
    with pytest.raises(
        ValueError, match="Expected the procedure faces::missing"
    ):
        specialize(
            SOURCE,
            ["faces::missing"],
            ("bc(west) == PERIODIC",),
            integer_parameters([PARAMETERS]),
        )


@pytest.mark.parametrize(
    "statement",
    [
        "bc(west) = WALL",
        "call reset(bc)",
        "mode = 2",
        "do mode = 1, 2\n        u(mode) = 0\n      end do",
    ],
)
def test_a_body_that_may_change_what_a_condition_tests_is_refused(statement):
    changing = SOURCE.replace(
        "      u(0) = 1\n", "      u(0) = 1\n      " + statement + "\n"
    )
    conditions = (
        ("mode == 1",) if "mode" in statement else ("bc(west) == PERIODIC",)
    )
    with pytest.raises(
        ValueError, match="may change what an assumed condition tests"
    ):
        specialize(
            changing,
            ["faces::apply"],
            conditions,
            integer_parameters([PARAMETERS]),
        )


def test_a_bound_decides_the_comparisons_it_settles_also_inside_loops():
    source = """module walls
  implicit none
  real :: viscosity
contains
  subroutine visc(u, n)
    real, intent(inout) :: u(:)
    integer, intent(in) :: n
    integer :: i
    do i = 1, n   ! every point

      if (viscosity <= 0) then
        call stop_run()
      else if (u(i) > 0) then
        u(i) = viscosity * u(i)
      end if
      if (viscosity < 1) u(i) = 2 * u(i)
    end do
  end subroutine
end module
"""
    text = specialize(source, ["walls::visc"], ("viscosity > 0",), {})
    folded = text[
        text.index("if ((viscosity > 0)) then") : text.index(
            "    else\n    do i"
        )
    ]
    # The bound settles the first comparison, not the second; what lies between the statements stays.
    assert "stop_run" not in folded
    assert (
        "      if (u(i) > 0) then\n        u(i) = viscosity * u(i)\n      end if\n"
        in folded
    )
    assert "if (viscosity < 1) u(i) = 2 * u(i)" in folded
    assert (
        "    do i = 1, n   ! every point\n\n      if (u(i) > 0) then" in folded
    )


def test_a_logical_variable_or_its_negation_decides_the_branches_on_it():
    source = """module flags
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
"""
    text = specialize(source, ["flags::step"], (".not. buoyant",), {})
    folded = text[
        text.index("if ((.not. buoyant)) then") : text.index(
            "    else\n    do i"
        )
    ]
    assert "2 * u(i)" not in folded
    assert "      if (moist) then\n        u(i) = 0\n      end if\n" in folded


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_selection_with_assumed_conditions_names_its_procedure_whichever_module_it_is_in(
    tmp_path,
):
    kinds, faces = tmp_path / "kinds.f90", tmp_path / "faces.f90"
    kinds.write_text(PARAMETERS)
    faces.write_text(SOURCE)
    conditions = ("bc(west) == PERIODIC", "bc(east) == PERIODIC")
    prepared = prepare(
        ResidentProject(
            (kinds, faces),
            Selection(
                ("*::apply",),
                assumptions=(Assumption(("*::apply",), conditions),),
            ),
        ),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    text = Path(
        next(
            row["resident"]
            for row in prepared["sources"]
            if row["original"] == str(faces)
        )
    ).read_text()
    assert (
        "if ((bc(west) == PERIODIC) .and. &\n        (bc(east) == PERIODIC)) then"
        in text
    )
    # The conditions are assumed of one procedure: a pattern that names two says too little.
    twice = tmp_path / "twice.f90"
    twice.write_text(SOURCE.replace("module faces", "module others"))
    with pytest.raises(
        ValueError, match=r"need the name of one procedure: \*::apply names 2"
    ):
        prepare(
            ResidentProject(
                (kinds, faces, twice),
                Selection(
                    ("*::apply",),
                    assumptions=(Assumption(("*::apply",), conditions),),
                ),
            ),
            tmp_path / "ambiguous",
            fortran=required_fortran(),
        )
