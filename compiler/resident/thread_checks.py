"""
The checks that stop a program where several threads call a selected routine.

The passes write a selected routine for one thread: its calls share the arrays
and sums that it keeps, and the domain. Where threads make an **Opaque call**,
nothing tells before the program runs which routines they reach.
"""

from __future__ import annotations

from collections.abc import Collection

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_part,
    is_declared_pure,
    kind_of,
    parse_fortran,
)
from compiler.source_analysis.editing import Edit, apply_edits
from compiler.source_analysis.routines import (
    insert_at_start,
    list_routines,
    read_header,
)


def _read_statements(routine: Base) -> list[str]:
    """
    Read the statements of a routine's execution part.

    Its declarations are left out: many get TARGET, which changes nothing for
    threads, and what else a pass declares, a statement uses.
    """
    return [
        str(node)
        for node in walk(find_part(routine, "Execution_Part"))
        if kind_of(node).endswith("_Stmt")
    ]


def write_thread_checks(
    text: str, own: str, routines: Collection[str], lost: Collection[str]
) -> str:
    """
    Let ``routines`` of a source stop the program where several threads call
    them.

    These statements come to stand before the first of ``columns::column``:

        block
          use fort_resident_application, only: resident_require_one_thread
          call resident_require_one_thread('columns::column')
        end block

    Threads can run a routine as before, without a check, if its statements are
    those of ``own``, the user's text of the source, and it is not among those
    that ``lost`` OpenMP directives. A **Version** is not in ``own``.

    A main program needs no check: one thread runs it. Nor does a PURE routine:
    it keeps no array, and OpenMP allows it no directive that threads share.
    """
    kept = {
        scope.qualified: _read_statements(scope.node)
        for scope in list_routines(parse_fortran(own))
        if scope.qualified not in lost
    }
    lines = text.splitlines(keepends=True)
    edits: list[Edit] = []
    for scope in list_routines(parse_fortran(text)):
        execution = find_part(scope.node, "Execution_Part")
        if (
            scope.qualified in routines
            and execution is not None
            and kept.get(scope.qualified) != _read_statements(scope.node)
            and kind_of(read_header(scope.node)) != "Program_Stmt"
            and not is_declared_pure(scope.node)
        ):
            check = [
                "block\n",
                "  use fort_resident_application, only: resident_require_one_thread\n",
                f"  call resident_require_one_thread('{scope.qualified}')\n",
                "end block\n",
            ]
            edits.append(insert_at_start(execution, lines, check))
    return "".join(apply_edits(lines, edits))
