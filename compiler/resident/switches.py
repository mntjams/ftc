"""
The switch between the nests that a rewrite writes and the original nest.

A rewrite whose nests may not compile into entries keeps the original nest, and
a logical constant of the routine, named after the rewrite's tag, says which of
them runs:

    logical, parameter :: fort_gath1_compiled = .true.

The rewritten nests run under an IF that tests it.
Where they do not compile, the preparation turns it off, and the original nest
runs instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from textwrap import dedent
from typing import NamedTuple

from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of, parse_fortran, require_part
from compiler.source_analysis.routines import normalize, read_line_span


class SwitchBranches(NamedTuple):
    """
    The first and last lines of the two branches of a switch's IF construct
    (see ``write_switch_construct``).
    """

    rewritten: tuple[int, int]
    original: tuple[int, int]


def write_switch(tag: str, compiled: bool = True) -> str:
    """
    Write the declaration of the switch of the rewrite tagged ``tag``.

    For the tag ``fort_red1_``:

        logical, parameter :: fort_red1_compiled = .true.
    """
    return f"logical, parameter :: {tag}compiled = {'.true.' if compiled else '.false.'}"


def write_switch_test(tag: str) -> str:
    """
    Write the IF statement that tests the switch of the rewrite tagged ``tag``:
    ``if (fort_red1_compiled) then``.
    """
    return f"if ({tag}compiled) then"


def write_switch_construct(
    tag: str, margin: str, rewritten: Sequence[str], original: Sequence[str]
) -> list[str]:
    """
    Write the IF construct that runs the lines ``rewritten`` where the switch of
    the rewrite tagged ``tag`` holds, and the lines ``original`` where not.

    The lines stand as they are, and the construct's statements at ``margin``:

        if (fort_gath1_compiled) then
          call fort_gath1()
        do i = 1, size(points)
          ...
        end do
        else
        do i = 1, size(points)
          ...
        end do
        end if
    """
    return (
        dedent("""\
            {margin}{test}
            {rewritten}
            {margin}else
            {original}
            {margin}end if
            """)
        .format(
            margin=margin,
            test=write_switch_test(tag),
            rewritten="".join(rewritten).removesuffix("\n"),
            original="".join(original).removesuffix("\n"),
        )
        .splitlines(keepends=True)
    )


def find_switch_branches(text: str, tag: str) -> SwitchBranches:
    """
    Find the branches of the IF construct that tests the switch of the rewrite
    tagged ``tag`` in ``text`` (see ``write_switch_construct``).

    Raises ``ValueError`` where the text has no such construct.
    """
    test = normalize(write_switch_test(tag))
    for construct in walk(parse_fortran(text)):
        if kind_of(construct) != "If_Construct":
            continue

        # A comment line before the IF statement may stand in the construct.
        opening = require_part(construct, "If_Then_Stmt")
        if normalize(opening) == test:
            first, middle, last = (
                read_line_span(require_part(construct, kind))[0]
                for kind in ("If_Then_Stmt", "Else_Stmt", "End_If_Stmt")
            )
            return SwitchBranches(
                (first + 1, middle - 1), (middle + 1, last - 1)
            )
    raise ValueError(f"Lost the switch {tag}compiled")
