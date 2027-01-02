"""
A SELECT CASE on a numeric or CHARACTER variable becomes an IF construct.

Any other stays as it is. Either way, the comments and directives around it
keep their places.
"""

from collections.abc import Mapping
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.resident.directives import expand_directives
from compiler.resident.helpers import prepare_helpers
from compiler.source_analysis.residency_directives import _ARGUMENTS, _CLAUSES
from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
    run_before_and_after,
)

# What stands above a SELECT CASE and says nothing to the compiler.
ABOVE = {
    "nothing": "",
    "comment": "! note\n",
    "blank line": "\n",
    "several": "\n! note\n\n! more\n",
}

COMMENTS = ABOVE["several"]

CONSTANTS = """\
  integer, parameter :: one = 1
  logical, parameter :: yes = .true.
"""


def write_work(routines: Mapping[str, str], *, imported: bool = False) -> str:
    """
    Write a module with a routine for each name and its statements.

    With ``imported``, the named constants come from the module ``values``.
    """
    written = "".join(
        dedent("""\
            subroutine {name}(a, b, k, points, flag, n)
              integer, intent(in) :: n, k(n)
              type(point), intent(in) :: points(n)
              logical, intent(in) :: flag
              real(8), intent(inout) :: a(n), b(n)
              integer :: i, j, m
            {statements}
            end subroutine
            """).format(name=name, statements=indent(statements, "  "))
        for name, statements in routines.items()
    )
    return dedent("""\
        module work
        {imports}  implicit none
        {constants}
          type point
            integer :: kind
            logical :: wet
          end type
        contains
        integer function next(k)
          integer, intent(in) :: k
          next = k + 1
        end function
        {routines}
        end module
        """).format(
        imports="  use values\n" if imported else "",
        constants="" if imported else CONSTANTS,
        routines=written,
    )


VALUES = dedent("""\
    module values
      implicit none
    {constants}
    end module
    """).format(constants=CONSTANTS)


def write_loop(statements: str) -> str:
    """Write a loop that reads the selector `j` ahead of the statements."""
    return dedent("""\
        do i = 1, n
          j = k(i)
        {statements}
        end do""").format(statements=indent(statements, "  "))


def write_routines(above: str) -> str:
    """
    Write routines whose Nest holds a SELECT CASE with ``above`` above it: in
    the loop, in a CASE of another construct and in a **Helper**.
    """
    nest = dedent("""\
        {above}select case (j)
        case (1)
          a(i) = a(i) + 1
        case (2:3, 7)
          b(i) = b(i) + 2
        case default
          a(i) = a(i) + b(i)
        end select""")
    in_case = dedent("""\
        select case (j)
        case (:3)
          {above}select case (j)
          case (1)
            a(i) = a(i) + 1
          case default
            b(i) = b(i) + 2
          end select
        case default
          a(i) = a(i) + b(i)
        end select""")
    helper = dedent("""\
        subroutine add(x, j)
          real(8), intent(inout) :: x
          integer, intent(in) :: j
          x = x + 1
          {above}select case (j)
          case (1)
            x = x + 1
          case default
            x = x + 2
          end select
        end subroutine
        """).format(above=above)
    work = write_work(
        {
            "in_nest": write_loop(nest.format(above=above)),
            "in_case": write_loop(in_case.format(above=above)),
            "in_helper": write_loop("call add(a(i), j)"),
        }
    )
    return work.replace("end module\n", helper + "end module\n")


ROUTINES = ("work::in_nest", "work::in_case", "work::in_helper")


@pytest.mark.parametrize("above", ABOVE.values(), ids=ABOVE)
def test_comment_above_construct_leaves_nest_its_entry(tmp_path, above):
    prepared, _ = prepare_sources(
        tmp_path, {"work.f90": write_routines(above)}, ROUTINES
    )
    selection = prepared["selection"]
    assert (selection["entries"], selection["rejected"]) == (3, [])


# The selector takes the values 1 to 9, which reach every branch.
MAIN = dedent("""\
    program main
      use work
      implicit none
      integer, parameter :: n = 9
      type(point) :: points(n)
      real(8) :: a(n), b(n)
      integer :: i, k(n)
      points = point(1, .true.)
      k = [(i, i = 1, n)]
      a = k
      b = 10*k
      !$fort enter
      call in_nest(a, b, k, points, .true., n)
      call in_case(a, b, k, points, .true., n)
      call in_helper(a, b, k, points, .true., n)
      !$fort leave
      print *, a, b
      !$fort close
    end program
    """)


def test_construct_below_comments_gives_native_values(tmp_path):
    source = write_routines(COMMENTS)
    text, _ = prepare_helpers(source, ROUTINES)
    assert "select case" not in text
    before, after = run_before_and_after(tmp_path, source, MAIN, text)
    assert after == before


@pytest.mark.cuda
def test_device_gives_native_values_below_comments(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": write_routines(COMMENTS)},
        {"main": MAIN},
        ROUTINES,
    )
    check_queue_modes(binaries, "main", tmp_path, launches=3)


@pytest.mark.parametrize("above", ABOVE.values(), ids=ABOVE)
def test_comments_and_directives_keep_their_places(above):
    source = dedent("""\
        subroutine step(a, k, n)
          integer, intent(in) :: k, n
          real(8), intent(inout) :: a(n)
          integer :: i
          !$fort enter
        {above}{construct}
        end subroutine
        """)
    construct = dedent("""\
        select case (k)
        ! ahead of the first case
        !$fort observe(a)
        case (1) ! first
          ! above the loop
          !$fort publish
          do i = 1, n
            a(i) = a(i) + 1
          end do
        case default
          ! above the inner construct
          select case (n)
          case (2)
            a(1) = 0
          end select
        end select""")
    text, _ = prepare_helpers(
        source.format(above=above, construct=construct), ["$external::step"]
    )
    assert text == source.format(
        above=above,
        construct=dedent("""\
            ! ahead of the first case
            !$fort observe(a)
            if (k == (1)) then
              ! above the loop
              !$fort publish
              do i = 1, n
                a(i) = a(i) + 1
              end do
            else
              ! above the inner construct
              if (n == (2)) then
                a(1) = 0
              end if
            end if"""),
    )


class Choice(NamedTuple):
    """A selector with the value of its first CASE."""

    selector: str
    value: str
    above: str = COMMENTS

    # Whether the named constants come from another module.
    imported: bool = False

    def write_construct(self) -> str:
        return dedent(f"""\
            select case ({self.selector})
            case ({self.value})
              a(i) = a(i) + 1
            case default
              b(i) = b(i) + 1
            end select""")

    def prepare(self, directory):
        """Prepare a Nest with the construct in its loop."""
        loop = write_loop(self.above + self.write_construct())
        work = write_work({"step": loop}, imported=self.imported)
        sources = {"values.f90": VALUES} if self.imported else {}
        return prepare_sources(
            directory, {**sources, "work.f90": work}, ("work::step",)
        )


# No value is spelled as a literal constant, so only its type tells.
LOGICAL_CHOICES = {
    "nothing above": Choice("flag", "yes", above=""),
    "comments above": Choice("flag", "yes"),
    "imported constant": Choice("flag", "yes", imported=True),
    "component": Choice("points(i)%wet", "yes"),
    "operation": Choice("flag", ".not. yes"),
    "comparison": Choice("flag", "one == 1"),
}


@pytest.mark.parametrize(
    "choice", LOGICAL_CHOICES.values(), ids=LOGICAL_CHOICES
)
def test_logical_selector_stays_as_written(tmp_path, choice):
    prepared, texts = choice.prepare(tmp_path)
    written = indent(choice.write_construct(), " " * 4)
    assert written in texts["work.f90"]
    check_prepared_fortran(tmp_path, prepared)

    selection = prepared["selection"]
    assert selection["entries"] == 0
    assert [record["reason"] for record in selection["rejected"]] == [
        "unsupported inline numerical statement: Case_Construct"
    ]


INTEGER_CHOICES = {
    "variable": Choice("j", "one"),
    "imported constant": Choice("j", "one", imported=True),
    "component": Choice("points(i)%kind", "one + 1:"),
}


@pytest.mark.parametrize(
    "choice", INTEGER_CHOICES.values(), ids=INTEGER_CHOICES
)
def test_integer_constant_as_case_value_leaves_nest_its_entry(tmp_path, choice):
    prepared, _ = choice.prepare(tmp_path)
    selection = prepared["selection"]
    assert (selection["entries"], selection["rejected"]) == (1, [])


class Scoped(NamedTuple):
    """A choice whose selector an inner scope or a missing module names."""

    # The statements around the construct.
    around: str

    choice: Choice
    becomes_if: bool


LOGICAL_ASSOCIATE = """\
associate (j => points(i)%wet)
  {construct}
end associate"""

INTEGER_ASSOCIATE = """\
associate (flag => points(i)%kind)
  {construct}
end associate"""

LOGICAL_BLOCK = """\
block
  logical :: j
  j = flag
  {construct}
end block"""

INTEGER_BLOCK = """\
block
  integer :: flag
  flag = j
  {construct}
end block"""

CHARACTER_BLOCK = """\
block
  character(1) :: c
  c = 'x'
  {construct}
end block"""

MISSING_MODULE = """\
block
  use elsewhere
  {construct}
end block"""

SCOPED = {
    "logical associate name": Scoped(
        LOGICAL_ASSOCIATE, Choice("j", "yes"), False
    ),
    "integer associate name": Scoped(
        INTEGER_ASSOCIATE, Choice("flag", "one"), True
    ),
    "logical in block": Scoped(LOGICAL_BLOCK, Choice("j", "yes"), False),
    "integer in block": Scoped(INTEGER_BLOCK, Choice("flag", "one"), True),
    "characters": Scoped(CHARACTER_BLOCK, Choice("c", "'x'"), True),
    "unknown type": Scoped(MISSING_MODULE, Choice("mode", "chosen"), False),
    "known value": Scoped(MISSING_MODULE, Choice("mode", "2"), True),
}


@pytest.mark.parametrize("scoped", SCOPED.values(), ids=SCOPED)
def test_innermost_scope_gives_type_of_selector(scoped):
    construct = scoped.choice.write_construct()
    loop = write_loop(scoped.around.format(construct=construct))
    text, _ = prepare_helpers(write_work({"step": loop}), ["work::step"])
    assert ("select case" in text) is not scoped.becomes_if


class Construct(NamedTuple):
    """The statements of a SELECT CASE around the body of its only CASE."""

    opening: str
    case: str
    end: str

    def write(self, body: str, ahead: str = "") -> str:
        """Write the construct, with ``ahead`` between the first two."""
        return dedent("""\
            {opening}
            {ahead}{case}
            {body}
            {end}""").format(
            opening=self.opening,
            ahead=ahead,
            case=self.case,
            body=indent(body, "  "),
            end=self.end,
        )


BECOMES_IF = Construct("select case (j)", "case (1)", "end select")

# Constructs that stay as they are, by what makes them stay.
STAYING = {
    "computed selector": Construct(
        "select case (j + 1)", "case (1)", "end select"
    ),
    "function in selector": Construct(
        "select case (points(next(j))%kind)", "case (1)", "end select"
    ),
    "name": Construct("pick: select case (j)", "case (1)", "end select pick"),
    "logical selector": Construct(
        "select case (flag)", "case (yes)", "end select"
    ),
}

INCREMENT = dedent("""\
    do i = 1, n
      a(i) = a(i) + 1
    end do""")


def write_directive_work(construct: Construct, ahead: str, above="") -> str:
    """Write a routine with a Nest in a SELECT CASE outside every loop."""
    statements = dedent("""\
        j = k(1)
        {above}{construct}""")
    return write_work(
        {
            "step": statements.format(
                above=above, construct=construct.write(INCREMENT, ahead)
            )
        }
    )


def find_line(source: str, directive: str) -> int:
    """Find the number of the line that holds only the directive."""
    lines = [line.strip() for line in source.splitlines()]
    return lines.index(directive) + 1


@pytest.mark.parametrize("above", ["", COMMENTS], ids=["nothing", "comments"])
@pytest.mark.parametrize("construct", STAYING.values(), ids=STAYING)
def test_directive_ahead_of_first_case_of_staying_construct_is_refused(
    tmp_path, construct, above
):
    source = write_directive_work(
        construct, "! note\n!$fort enter\n", above=above
    )
    line = find_line(source, "!$fort enter")
    with pytest.raises(
        ValueError, match=rf"enter .* line {line} of .*work\.f90"
    ):
        prepare_sources(tmp_path, {"work.f90": source}, ("work::step",))


@pytest.mark.parametrize("name", _CLAUSES)
def test_every_directive_with_code_is_refused_ahead_of_first_case(name):
    directive = f"!$fort {name}" + ("(a)" if name in _ARGUMENTS else "")
    source = write_directive_work(
        STAYING["computed selector"], directive + "\n"
    )
    line = find_line(source, directive)
    with pytest.raises(
        ValueError, match=f"The {name} directive on line {line} "
    ):
        expand_directives(source)


def test_continued_select_case_refuses_directive_too():
    construct = STAYING["computed selector"]._replace(
        opening="select &\n  case (j + 1)"
    )
    with pytest.raises(ValueError, match="The enter directive on line"):
        expand_directives(write_directive_work(construct, "!$fort enter\n"))


@pytest.mark.parametrize("directive", ["host", "reduction(+: a)"])
def test_directive_without_code_is_accepted_ahead_of_first_case(directive):
    construct = STAYING["computed selector"]
    text, records = expand_directives(
        write_directive_work(construct, f"!$fort {directive}\n")
    )
    assert text == write_directive_work(construct, "")
    assert len(records) == 1


def test_directives_around_construct_that_becomes_if_take_effect(tmp_path):
    source = write_directive_work(
        BECOMES_IF, "!$fort publish\n", above="!$fort enter\n" + COMMENTS
    ).replace("do i", "!$fort observe(a)\ndo i")
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )
    text = texts["work.f90"]
    places = [
        text.index(part)
        for part in ("%begin_epoch(", "%publish()", "if (j == (1))")
    ]
    assert places == sorted(places)
    assert "%observe(" in text[places[-1] :]
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize(
    "construct",
    [BECOMES_IF, *STAYING.values()],
    ids=["becomes if", *STAYING],
)
def test_host_directive_above_construct_speaks_of_loop_around_it(
    tmp_path, construct
):
    # The Nests on both sides keep `a` on the device.
    source = write_work(
        {
            "step": dedent("""\
                j = n
                {increment}
                do m = 1, 2
                  !$fort host
                {above}{construct}
                end do
                {increment}""").format(
                increment=INCREMENT,
                above=COMMENTS,
                construct=construct.write("print *, a(1)"),
            )
        }
    )
    prepared, texts = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",)
    )

    # The loop takes care of its own accesses, so FTC writes and reports none.
    assert prepared["selection"]["entries"] == 2
    assert prepared["audit"] == []
    assert "%observe(" not in texts["work.f90"]
