"""
Bounded structured owners, with queries evaluated at reached source points.

This is source scheduling, not numerical lowering. Inline source operations stay
native and retain their original OpenMP team. Numerical calls reuse the existing
mode-bearing workers and public planning interface.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from fparser.two.utils import Base, walk

from compiler.frontend.openmp import (
    list_directives,
    read_openmp_line,
    read_parts,
    skip_comments,
)
from compiler.frontend.syntax import kind_of, list_children
from compiler.ir import CompilationError

# A node of a sequence of statements, or a group of them that runs as one (see
# ``group_nodes``).
Group = Base | tuple[Base, ...]

# The longest line that is written whole.
_LINE_LENGTH = 112

# The place in a line after which it may be broken.
_UNBROKEN = 5

# The constructs whose statements the check that a selection takes OpenMP groups
# whole goes into.
# Own statement list: the constructs that hold such groups.
GROUP_CONSTRUCTS = frozenset({"If_Construct", "Associate_Construct"})

# The constructs that ``regions._are_consecutive`` looks into.
# Own statement list: the constructs that hold adjacent nests.
SEQUENCE_CONSTRUCTS = frozenset(
    {
        "If_Construct",
        "Associate_Construct",
        "Block_Construct",
        "Block_Nonlabel_Do_Construct",
    }
)

# The statements that open the branches of an IF construct.
IF_BRANCHES = frozenset({"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"})

# Those, and the statement that ends the construct.
IF_PARTS = IF_BRANCHES | {"End_If_Stmt"}

# The statements of a DO construct that open and close it.
_LOOP_FRAME = frozenset({"Nonlabel_Do_Stmt", "End_Do_Stmt"})


def wrap_fortran_lines(lines: Iterable[str]) -> list[str]:
    """
    Wrap the lines of generated free-form source that are too long.

    Comments stay as they are. Any other line longer than ``_LINE_LENGTH`` is
    broken at the last space or comma within that length that is not inside
    a string: the first part ends with `` &`` and the rest follows on a line
    that starts with ``  & ``. Raises where a line has no such place.
    """
    result: list[str] = []
    for original in lines:
        line = original
        if line.lstrip().startswith("!"):
            result.append(line)
            continue

        while len(line) > _LINE_LENGTH:
            quote: str | None = None
            boundary: int | None = None
            for index, character in enumerate(line[:_LINE_LENGTH]):
                if character in {"'", '"'}:
                    quote = (
                        None
                        if quote == character
                        else character
                        if quote is None
                        else quote
                    )
                elif (
                    quote is None
                    and character in {" ", ","}
                    and index > _UNBROKEN
                ):
                    boundary = index + (character == ",")
            if boundary is None:
                raise CompilationError(
                    "structured source has an overlong indivisible token"
                )

            result.append(line[:boundary].rstrip() + " &")
            line = "  & " + line[boundary:].lstrip()
        result.append(line)
    return result


def read_directive(node: Group) -> str | None:
    """
    Read the text of an OpenMP directive line after ``!$omp``.

    The text is in lower case: ``parallel do private(i)`` for the line
    ``!$OMP PARALLEL DO PRIVATE(i)``. Returns None for other nodes.
    """
    if kind_of(node) != "Comment":
        return None

    text = read_openmp_line(str(node))
    return None if text is None else text.strip().lower()


# A ``!$fort`` line of the compiler's: a residency directive, or what the
# preparation keeps of an OpenMP directive.
FORT_LINE = re.compile(
    r"^(?P<indent>[ \t]*)!\$fort\b[ \t]*(?P<body>.*?)[ \t]*$", re.IGNORECASE
)

# A ``!$fort reduction`` line, with its clauses as ``body``.
REDUCTION_LINE = re.compile(
    r"^[ \t]*!\$fort[ \t]+reduction\b(?P<body>.*?)[ \t]*$", re.IGNORECASE
)

# The ``!$fort private`` comment of a DO statement (see
# ``write_private_marker``), with its names.
PRIVATE_MARKER = re.compile(r"!\$fort\s+private\s*\(([^)]*)\)", re.IGNORECASE)


def parse_license(text: str) -> tuple[dict[str, str], set[str]]:
    """
    Read the reduction operators and the private names that a directive
    states.

    ``text`` is a ``!$fort reduction`` line or an OpenMP directive. Returns
    the operator by reduction variable, and the private names, all in lower
    case. For ``parallel do private(i, J) reduction(max:Top) reduction(+:a,b)``
    they are ``{"top": "max", "a": "+", "b": "+"}`` and ``{"i", "j"}``. The
    names of FIRSTPRIVATE and LASTPRIVATE clauses are not private.
    """
    operators: dict[str, str] = {}
    private: set[str] = set()
    marker = FORT_LINE.match(text)
    for part in read_parts(marker["body"] if marker else text) or ():
        if not part.arguments or part.word not in {"reduction", "private"}:
            continue

        body = "".join(part.arguments).lower()
        if "(" in body:
            continue
        if part.word == "private":
            private.update(name for name in body.split(",") if name)
        else:
            operator, _, names = body.partition(":")
            for name in names.split(","):
                if name:
                    operators[name] = operator
    return operators, private


def write_license_line(text: str) -> str | None:
    """
    Write the ``!$fort reduction`` line for an OpenMP directive.

    Returns None when the directive has no reduction clause. For
    ``parallel do private(i,j) reduction(max:top) reduction(+:a,b)``:

        !$fort reduction(max: top) reduction(+: a, b) private(i, j)
    """
    operators, private = parse_license(text)
    return format_license(operators, private)


def format_license(operators: dict[str, str], private: set[str]) -> str | None:
    """Group reductions by operator and keep private names with them."""
    if not operators:
        return None

    grouped: dict[str, list[str]] = {}
    for name, operator in operators.items():
        grouped.setdefault(operator, []).append(name)
    line = "!$fort " + " ".join(
        f"reduction({operator}: {', '.join(names)})"
        for operator, names in grouped.items()
    )
    return line + (f" private({', '.join(sorted(private))})" if private else "")


# A COLLAPSE clause, with the number of its loops.
_COLLAPSE = re.compile(r"\bcollapse\s*\(\s*(\d+)\s*\)", re.IGNORECASE)


def read_collapse(text: str) -> int:
    """
    Read how many loops the ``collapse`` clause of a directive names.

    ``text`` is the text of the directive. Returns 1 without the clause.
    """
    for part in read_parts(text) or ():
        if part.word == "collapse" and part.arguments:
            value = "".join(part.arguments)
            if value.isdigit():
                return int(value)
    return 1


def write_private_marker(names: Iterable[str], collapse: int = 1) -> str:
    """
    Write the comment at the end of a DO statement for what its OpenMP
    directive said of the loop.

    The names have no value when an iteration starts. With ``collapse``, the
    iterations of that many loops, this one and the ones directly inside it,
    are one set that the directive let run in any order.

    For the names ``k`` and ``az`` and a ``collapse`` of 2:

        !$fort private(az, k) collapse(2)
    """
    return (
        "!$fort private("
        + ", ".join(sorted(names))
        + ")"
        + (f" collapse({collapse})" if collapse > 1 else "")
    )


def count_collapsed_loops(text: str) -> int:
    """
    Count the loops that the ``!$fort private`` comment in ``text`` speaks of.

    Returns 1 without ``collapse``, 0 without the comment.
    """
    match = PRIVATE_MARKER.search(text)
    if match is None:
        return 0

    stated = _COLLAPSE.match(text[match.end() :].lstrip())
    return int(stated.group(1)) if stated else 1


def read_private_names(text: str) -> set[str]:
    """
    Read the names of the ``!$fort private`` comment in ``text``.

    They are in lower case. Returns an empty set if ``text`` has no such
    comment.
    """
    match = PRIVATE_MARKER.search(text)
    return (
        {
            name.strip().lower()
            for name in match.group(1).split(",")
            if name.strip()
        }
        if match
        else set()
    )


# The comment that ends a DO statement for an OpenMP PARALLEL DO that promised
# that the iterations of that many loops, this one and the ones directly inside
# it, are independent of each other.
INDEPENDENT_MARKER = re.compile(
    r"!\$fort\s+independent\s*\(\s*(\d+)\s*\)", re.IGNORECASE
)


# The comment that ends a DO statement of a nest that the preparation split off
# another (see ``compiler.resident.reductions``): the nest is an entry of its
# own, so that its checks are its own.
ALONE = "!$fort alone"
ALONE_MARKER = re.compile(r"!\$fort\s+alone\b", re.IGNORECASE)


def _is_loop_marker(line: str) -> bool:
    """Match a loop marker for independence, private names or separation."""
    return bool(
        re.match(r"(?i)\s*!\$fort\s+(?:private|independent|alone)\b", line)
    )


def is_residency_directive(node: Base) -> bool:
    """
    Tell whether a node is a ``!$fort`` line that says something of residency.

    The lines that a loop's OpenMP directive left, ``private`` and
    ``independent``, say nothing of it, and neither does ``alone``.
    """
    text = str(node).lstrip().lower()
    return text.startswith("!$fort") and not _is_loop_marker(text)


def group_nodes(nodes: Sequence[Base]) -> list[Group]:
    """
    Group the nodes of a sequence: an OpenMP PARALLEL group becomes one item.

    Keeps whole joined groups as one native scheduling operation. Such a
    group is a tuple of the nodes from a ``parallel`` directive to its
    ``end parallel``, from ``parallel sections`` to ``end parallel sections``,
    or from a ``parallel do`` directive to its loop and
    the ``end parallel do`` after it, where there is one. Any other node
    stays an item of its own. Raises where a ``parallel do`` is not followed
    by its loop or is ended by another directive, and where a ``parallel``
    is not ended, or is combined with another construct, such as WORKSHARE.

    The comments and directives ahead of a construct stand beside it: the
    analysis takes them out of the construct that fparser puts them in
    (``source_effects._attach_execution_directives``).
    """
    comments = [
        str(node) if kind_of(node) == "Comment" else None for node in nodes
    ]
    try:
        directives = {
            directive.lines[0]: directive
            for directive in list_directives(comments)
        }
    except ValueError as error:
        raise CompilationError(str(error)) from error

    result: list[Group] = []
    index = 0
    while index < len(nodes):
        opening = directives.get(index)
        if opening and opening.words.startswith("parallel"):
            combined = opening.words.startswith("parallel do")
            ending = next(
                (
                    "end " + name
                    for name in ("parallel do", "parallel sections")
                    if opening.words.startswith(name)
                ),
                "end parallel",
            )
            if combined:
                loop = skip_comments(
                    comments, opening.lines[-1] + 1, len(nodes)
                )
                if (
                    loop >= len(nodes)
                    or kind_of(nodes[loop]) != "Block_Nonlabel_Do_Construct"
                ):
                    raise CompilationError(
                        "combined PARALLEL DO requires its original associated loop"
                    )

                end = skip_comments(comments, loop + 1, len(nodes))
                closing = directives.get(end)
                if closing and closing.words == ending:
                    index_after = closing.lines[-1] + 1
                    result.append(tuple(nodes[index:index_after]))
                    index = index_after
                else:
                    if closing and closing.words.startswith("end parallel"):
                        raise CompilationError(
                            "combined PARALLEL DO has a mismatched original join"
                        )

                    # Fortran's END PARALLEL DO is optional.
                    # The complete DO itself supplies the join; never absorb
                    # following work.
                    result.append(tuple(nodes[index : loop + 1]))
                    index = loop + 1
                continue

            closing = next(
                (
                    item
                    for place, item in directives.items()
                    if place > index and item.words == ending
                ),
                None,
            )
            if closing is None:
                raise CompilationError(
                    "native PARALLEL group has no proven join"
                )

            end = closing.lines[-1]
            result.append(tuple(nodes[index : end + 1]))
            index = end + 1
        else:
            result.append(nodes[index])
            index += 1
    return result


def list_loop_body(loop: Base, *, comments: bool = False) -> list[Base]:
    """
    List the statements and constructs of the body of a DO construct.

    With ``comments``, its comments are listed too.
    """
    return [
        child
        for child in list_children(loop)
        if kind_of(child) not in _LOOP_FRAME
        and (comments or kind_of(child) != "Comment")
    ]


def read_loop_iterator(node: Base) -> tuple[str, tuple[Base, ...]]:
    """
    Read the variable of a counted DO construct and its bounds.

    The bounds are nodes, with the step where the loop has one: for
    ``do I = 1, n, 2`` the result is ``i`` and the nodes of ``1``, ``n`` and
    ``2``. Raises for any other loop, such as a DO WHILE.
    """
    header = next(
        (
            item
            for item in list_children(node)
            if kind_of(item) == "Nonlabel_Do_Stmt"
        ),
        None,
    )
    control = header.items[1] if header is not None else None
    counted = (
        control.items[1]
        if control is not None and kind_of(control) == "Loop_Control"
        else None
    )
    if not counted or len(counted) != 2 or kind_of(counted[0]) != "Name":
        raise CompilationError("entry nests require counted DO loops")
    return str(counted[0]).lower(), tuple(counted[1])


def read_statement_span(node: Base) -> tuple[int, int]:
    """
    Read the first and the last source line of a node and all that it holds.

    Raises where nothing in it has source lines.
    """
    items = [
        line for item in walk(node) if (line := getattr(item, "item", None))
    ]
    if not items:
        raise CompilationError(
            "structured source operation lacks an exact edit span"
        )

    spans = [line.span for line in items]
    return min(span[0] for span in spans), max(span[1] for span in spans)


class Spans:
    """
    The spans of the nodes of trees that do not change meanwhile
    (``read_statement_span``), each computed once.
    """

    def __init__(self) -> None:
        # Each node is kept with its span, so that its id is not taken by
        # another node.
        self._known: dict[int, tuple[Base, tuple[int, int]]] = {}

    def __call__(self, node: Base) -> tuple[int, int]:
        known = self._known.get(id(node))
        if known is None or known[0] is not node:
            known = self._known[id(node)] = (node, read_statement_span(node))
        return known[1]

    def find(self, node: Base) -> tuple[int, int] | None:
        """Find the span of a node; None for one that has no source lines."""
        try:
            return self(node)
        except CompilationError:
            return None
