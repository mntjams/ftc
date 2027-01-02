"""Read OpenMP directives from parsed Fortran statements."""

from __future__ import annotations

import re

from fparser.two.utils import Base, walk

from compiler.frontend.openmp import (
    NAME,
    is_ordinary_comment,
    join_directive,
    read_openmp_line,
)
from compiler.frontend.syntax import (
    find_index_of,
    get_parent,
    kind_of,
    list_children,
)

# The start of a THREADPRIVATE directive, its lines joined (see
# ``read_directive``).
_THREADPRIVATE = re.compile(r"(?i)\s*threadprivate\b")


def read_directive(comment: Base) -> str | None:
    """
    Read the directive opened by a comment, without sentinels or comments.

    Empty for ordinary comments and continuations, None for an unfinished
    directive.
    """
    opening = read_openmp_line(str(comment))
    if opening is None:
        return ""

    siblings = list_children(get_parent(comment))
    place = find_index_of(siblings, comment)
    for previous in reversed(siblings[:place]):
        if kind_of(previous) != "Comment":
            break
        if is_ordinary_comment(str(previous)):
            continue
        previous_line = read_openmp_line(str(previous))
        if previous_line is not None and previous_line.endswith("&"):
            return ""
        break

    following = (
        (i, str(node) if kind_of(node) == "Comment" else None)
        for i, node in enumerate(siblings[place + 1 :], place + 1)
    )
    directive = join_directive(place, opening, following)
    return directive.text if directive else None


def list_threadprivate_names(node: Base | None) -> set[str]:
    """
    List the lower-case names that the THREADPRIVATE directives among the
    comments of ``node`` name: ``{"mode"}`` for ``!$omp threadprivate(mode)``.

    The names of COMMON blocks, ``work`` of ``/work/``, are among them.
    """
    found: set[str] = set()
    for comment in walk(node):
        if kind_of(comment) != "Comment":
            continue

        directive = read_directive(comment)
        if directive and _THREADPRIVATE.match(directive):
            found.update(
                name.lower()
                for name in NAME.findall(_THREADPRIVATE.sub("", directive, 1))
            )
    return found
