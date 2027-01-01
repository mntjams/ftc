"""What stands ahead of entry nests in their routine."""

from __future__ import annotations

from collections.abc import Sequence

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of, list_children
from compiler.ir import CompilationError
from compiler.source_analysis.segments import Spans
from compiler.source_analysis.source_effects import Routine


def collect_preceding(
    routine: Routine, sources: Sequence[Base], spans: Spans
) -> tuple[Base, ...]:
    """
    Collect the statements and constructs of the routine that end before the
    selected statements start.

    Those of the constructs around the selection stand for themselves, in the
    branch of the selection and in the others alike. ``spans`` gives the source
    lines of the routine's nodes, each worked out once while its tree does not
    change. Raises where nothing is selected, and where a selected node has no
    source lines.

    This function grants no definition or capture facts.
    """
    selected = [
        span for node in sources if (span := spans.find(node)) is not None
    ]
    if len(selected) < len(sources):
        raise CompilationError("source context has no prepared ordering span")

    if not selected:
        raise CompilationError(
            "statements ahead of entry nests require a nonempty selection"
        )

    first = min(span[0] for span in selected)
    preceding: list[Base] = []

    def visit(node: Base) -> None:
        span = spans.find(node)
        if span is None:
            return

        low, high = span
        if high < first:
            preceding.append(node)
        elif (
            low < first
            and kind_of(node).endswith("_Construct")
            and hasattr(node, "content")
        ):
            for child in node.content:
                visit(child)

    for node in list_children(routine.execution):
        visit(node)
    return tuple(preceding)
