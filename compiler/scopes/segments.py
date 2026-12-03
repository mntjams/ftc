"""Bounded structured owners, with queries evaluated at reached source points.

This is source scheduling, not numerical lowering. Inline source operations stay
native and retain their original OpenMP team. Numerical calls reuse the existing
mode-bearing workers and public planning interface.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import children_of, kind_of
from compiler.ir import CompilationError

# A node of a sequence of statements, or a group of them that runs as one (see ``grouped_nodes``).
Group = Base | tuple[Base, ...]

# The longest line that is written whole, and the place in a line after which it may be broken.
_LINE_LENGTH = 112
_UNBROKEN = 5
# How an OpenMP directive line starts.
_OPENMP = "!$omp"

# The constructs whose statements are gone into, by what goes into them: the check that a selection takes OpenMP
# groups whole, and the search for what stands beside, before and after a selection.
GROUP_CONSTRUCTS = frozenset({"If_Construct", "Associate_Construct"})
SEQUENCE_CONSTRUCTS = frozenset(
    {
        "If_Construct",
        "Associate_Construct",
        "Block_Construct",
        "Block_Nonlabel_Do_Construct",
    }
)
# The statements that open the branches of an IF construct, and those with the one that ends it.
IF_BRANCHES = frozenset({"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"})
IF_PARTS = IF_BRANCHES | {"End_If_Stmt"}
# The statements of a DO construct that open and close it.
_LOOP_FRAME = frozenset({"Nonlabel_Do_Stmt", "End_Do_Stmt"})


def fortran_lines(lines: Iterable[str]) -> list[str]:
    """Wrap the lines of generated free-form source that are too long; comments stay as they are."""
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


def directive(node: Group) -> str | None:
    """The text of an OpenMP directive line after ``!$omp``, or None for other nodes."""
    if kind_of(node) != "Comment":
        return None
    text = str(node).lstrip().lower()
    return text[len(_OPENMP) :].strip() if text.startswith(_OPENMP) else None


# A ``!$fort`` line of the compiler's: a residency directive, or what the preparation keeps of an OpenMP directive.
FORT_LINE = re.compile(
    r"^(?P<indent>[ \t]*)!\$fort\b[ \t]*(?P<body>.*?)[ \t]*$", re.IGNORECASE
)
REDUCTION_LINE = re.compile(
    r"^[ \t]*!\$fort[ \t]+reduction\b(?P<body>.*?)[ \t]*$", re.IGNORECASE
)
_CLAUSE = re.compile(r"\b(reduction|private)\s*\(([^()]*)\)", re.IGNORECASE)
PRIVATE_MARKER = re.compile(r"!\$fort\s+private\s*\(([^)]*)\)", re.IGNORECASE)


def parse_license(text: str) -> tuple[dict[str, str], set[str]]:
    """The reduction operators and private names a ``!$fort reduction`` line or an OpenMP directive states."""
    operators: dict[str, str] = {}
    private: set[str] = set()
    for clause, body in _CLAUSE.findall(text):
        if clause.lower() == "private":
            private.update(
                name.strip().lower() for name in body.split(",") if name.strip()
            )
            continue
        operator, _, names = body.partition(":")
        for name in names.split(","):
            if name.strip():
                operators[name.strip().lower()] = operator.strip().lower()
    return operators, private


def license_line(text: str) -> str | None:
    """The ``!$fort reduction`` line for an OpenMP directive, or None when it has no reduction clause."""
    operators, private = parse_license(text)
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


_COLLAPSE = re.compile(r"\bcollapse\s*\(\s*(\d+)\s*\)", re.IGNORECASE)


def collapse_of(text: str) -> int:
    """How many loops the ``collapse`` clause in the text of a directive names; 1 without the clause."""
    stated = _COLLAPSE.search(text)
    return int(stated.group(1)) if stated else 1


def private_marker(names: Iterable[str], collapse: int = 1) -> str:
    """The comment at the end of a DO statement for what its OpenMP directive said of the loop.

    The names have no value when an iteration starts. With ``collapse``, the
    iterations of that many loops, this one and the ones directly inside it,
    are one set that the directive let run in any order.
    """
    return (
        "!$fort private("
        + ", ".join(sorted(names))
        + ")"
        + (f" collapse({collapse})" if collapse > 1 else "")
    )


def collapsed_loops(text: str) -> int:
    """How many loops the ``!$fort private`` comment in ``text`` speaks of: 1 without ``collapse``, 0 without the comment."""
    match = PRIVATE_MARKER.search(text)
    if match is None:
        return 0
    stated = _COLLAPSE.match(text[match.end() :].lstrip())
    return int(stated.group(1)) if stated else 1


def private_names(text: str) -> set[str]:
    """The names of the ``!$fort private`` comment in ``text``; empty if it has none."""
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


# The comment that ends a DO statement for an OpenMP PARALLEL DO that promised that the iterations of that many
# loops, this one and the ones directly inside it, are independent of each other.
INDEPENDENT_MARKER = re.compile(
    r"!\$fort\s+independent\s*\(\s*(\d+)\s*\)", re.IGNORECASE
)


def is_residency_directive(node: Base) -> bool:
    """A ``!$fort`` line other than those a loop's OpenMP directive left, ``private`` and ``independent``, which
    say nothing of residency."""
    text = str(node).lstrip().lower()
    return text.startswith("!$fort") and not re.match(
        r"!\$fort\s+(?:private|independent)\b", text
    )


def grouped_nodes(nodes: Sequence[Base]) -> list[Group]:
    """Keep whole joined groups as one native scheduling operation.

    The comments and directives ahead of a construct stand beside it: the
    analysis takes them out of the construct that fparser puts them in
    (``source_effects._attach_execution_directives``).
    """
    result: list[Group] = []
    index = 0
    while index < len(nodes):
        start = directive(nodes[index])
        if start is not None and re.match(r"parallel(?:\s|$)", start):
            combined = bool(re.match(r"parallel\s+do(?:\s|$)", start))
            ending = "end parallel do" if combined else "end parallel"
            if combined:
                loop = index + 1
                while (
                    loop < len(nodes)
                    and kind_of(nodes[loop]) == "Comment"
                    and directive(nodes[loop]) is None
                ):
                    loop += 1
                if (
                    loop >= len(nodes)
                    or kind_of(nodes[loop]) != "Block_Nonlabel_Do_Construct"
                ):
                    raise CompilationError(
                        "combined PARALLEL DO requires its original associated loop"
                    )
                end = loop + 1
                while (
                    end < len(nodes)
                    and kind_of(nodes[end]) == "Comment"
                    and directive(nodes[end]) is None
                ):
                    end += 1
                if end < len(nodes) and directive(nodes[end]) == ending:
                    result.append(tuple(nodes[index : end + 1]))
                    index = end + 1
                else:
                    if end < len(nodes) and (
                        directive(nodes[end]) or ""
                    ).startswith("end parallel"):
                        raise CompilationError(
                            "combined PARALLEL DO has a mismatched original join"
                        )
                    # Fortran's END PARALLEL DO is optional. The complete DO
                    # itself supplies the join; never absorb following work.
                    result.append(tuple(nodes[index : loop + 1]))
                    index = loop + 1
                continue
            end = index + 1
            while end < len(nodes) and directive(nodes[end]) != ending:
                end += 1
            if end == len(nodes):
                raise CompilationError(
                    "native PARALLEL group has no proven join"
                )
            result.append(tuple(nodes[index : end + 1]))
            index = end + 1
        else:
            result.append(nodes[index])
            index += 1
    return result


def loop_body(loop: Base, *, comments: bool = False) -> list[Base]:
    """The statements and constructs of the body of a DO construct, and with ``comments`` its comments."""
    return [
        child
        for child in children_of(loop)
        if kind_of(child) not in _LOOP_FRAME
        and (comments or kind_of(child) != "Comment")
    ]


def loop_iterator(node: Base) -> tuple[str, tuple[Base, ...]]:
    """The variable of a counted DO construct, and its bounds with the step where it has one."""
    header = next(
        (
            item
            for item in children_of(node)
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
        raise CompilationError(
            "inline numerical regions require counted DO loops"
        )
    return str(counted[0]).lower(), tuple(counted[1])


def statement_span(node: Base) -> tuple[int, int]:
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
    """``statement_span`` of the nodes of trees that do not change meanwhile, each computed once."""

    def __init__(self) -> None:
        # Each node is kept with its span, so that its id is not taken by another node.
        self._known: dict[int, tuple[Base, tuple[int, int]]] = {}

    def __call__(self, node: Base) -> tuple[int, int]:
        known = self._known.get(id(node))
        if known is None or known[0] is not node:
            known = self._known[id(node)] = (node, statement_span(node))
        return known[1]

    def optional(self, node: Base) -> tuple[int, int] | None:
        """The span of a node, or None for one that has no source lines."""
        try:
            return self(node)
        except CompilationError:
            return None
