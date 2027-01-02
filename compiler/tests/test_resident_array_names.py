"""
What nests do with an array is asked of the names that are the array, and not
of a component or an argument keyword of the same name.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_parts import find_fixed_sections
from compiler.scopes.resident_values import find_arrays_under_conditions
from compiler.source_analysis.source_effects import Routine, SourceEffects
from compiler.source_analysis.syntax_queries import DO_CONSTRUCT

# Statements that name something else like the array `t`.
OTHERS = [
    pytest.param("u(i) = u(i) + b%t(i)", id="component"),
    pytest.param("u(i) = u(i) + twice(t=u(i))", id="keyword"),
]


SOURCE = dedent("""\
    module work
    type box
      real(8) :: t(4)
    end type
    real(8), allocatable :: t(:,:)
    contains
    pure real(8) function twice(t)
    real(8), intent(in) :: t
    twice = 2 * t
    end function
    subroutine step(u, b, s, warm)
    real(8), intent(inout) :: u(:)
    type(box), intent(in) :: b
    integer, intent(in) :: s
    logical, intent(in) :: warm
    integer :: i
    do i = 1, 4
      {first}
      {second}
    end do
    end subroutine
    end module
    """)


class Question(NamedTuple):
    """What the lookups are asked about: nests of a routine of an analysis."""

    analysis: SourceEffects
    routine: Routine
    nests: list[Base]


def ask_about(tmp_path, first, second) -> Question:
    """Read a routine whose one nest holds two statements."""
    source = tmp_path / "work.f90"
    source.write_text(SOURCE.format(first=first, second=second))
    analysis = SourceEffects([source])
    routine = analysis.routines["work::step"]
    nests = [
        node
        for node in walk(routine.execution)
        if kind_of(node) == DO_CONSTRUCT
    ]
    return Question(analysis, routine, nests)


@pytest.mark.parametrize("other", OTHERS)
def test_array_stays_under_condition_beside_other_use_of_its_name(
    tmp_path, other
):
    guarded = "if (warm) u(i) = t(i, s)"
    question = ask_about(tmp_path, guarded, other)
    assert find_arrays_under_conditions(*question) == {"work::t"}

    # The array itself outside the condition is another matter.
    question = ask_about(tmp_path, guarded, "u(i) = u(i) + t(i, s)")
    assert find_arrays_under_conditions(*question) == set()


@pytest.mark.parametrize("other", OTHERS)
def test_part_of_array_stays_fixed_beside_other_use_of_its_name(
    tmp_path, other
):
    element = "u(i) = t(i, s)"
    analysis, routine, nests = ask_about(tmp_path, element, other)
    sections = find_fixed_sections(
        ExportFacts(analysis), routine, nests, {"work::t"}
    )
    assert {
        array: [str(reference) for reference in references]
        for array, references in sections.items()
    } == {"work::t": ["t(i, s)"]}

    # An element of another part of the array leaves no one part.
    analysis, routine, nests = ask_about(
        tmp_path, element, "u(i) = u(i) + t(i, 1)"
    )
    assert (
        find_fixed_sections(ExportFacts(analysis), routine, nests, {"work::t"})
        == {}
    )
