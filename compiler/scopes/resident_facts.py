"""What one export works out once about the sources and then asks for again and again."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple, TypedDict, TypeVar, cast

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import SourceEffects
from compiler.frontend.syntax import children_of, kind_of

_T = TypeVar("_T")


class BoundProcedures(TypedDict):
    """The specific and generic bindings of the derived types by type and name, and each type's parents."""

    specific: dict[tuple[str, str], set[tuple[str, bool]] | None]
    generic: dict[tuple[str, str], set[str]]
    parents: dict[str, set[str]]


class CallSite(NamedTuple):
    """A CALL statement or a reference that may be one of a function, and the procedures it may reach."""

    node: Base
    names: list[str]


class NodeAnswers:
    """Answers to questions about nodes of a parse tree, each worked out once.

    The nodes are kept beside the answer about them: an identity is only the
    node's own while the node lives.
    """

    def __init__(self) -> None:
        self._known: dict[
            tuple[str, tuple[int, ...]], tuple[tuple[Base, ...], object]
        ] = {}

    def __call__(
        self, question: str, nodes: Sequence[Base], answer: Callable[[], _T]
    ) -> _T:
        key = question, tuple(id(node) for node in nodes)
        if key not in self._known:
            self._known[key] = (tuple(nodes), answer())
        return cast(_T, self._known[key][1])


@dataclass
class ExportFacts:
    """The analysis of the sources of one export, with the answers that are kept once they are worked out.

    Each answer is filled in by the function that works it out.
    """

    analysis: SourceEffects
    # By procedure and dummy procedure: the procedures that calls give it (``calls.given_procedures``).
    given_procedures: dict[tuple[str, str], tuple[str, ...]] = field(
        default_factory=dict
    )
    # By outermost procedure: the arrays of which it hands parts on (``parts.handed_parts``).
    handed_parts: dict[str, set[str]] = field(default_factory=dict)
    # By procedure: its calls and references in the order of its statements (``calls.call_sites``).
    call_sites: dict[str, list[CallSite]] = field(default_factory=dict)
    # What a call may reach (``calls.callees``), and what a loop is (``loops``).
    answers: NodeAnswers = field(default_factory=NodeAnswers)

    @cached_property
    def bound_procedures(self) -> BoundProcedures:
        """What the derived types of the sources bind (``_bound_procedures``)."""
        return _bound_procedures(self.analysis)

    @cached_property
    def procedure_names(self) -> set[str]:
        """The last names of all procedures of the sources."""
        return {
            key.rsplit("::", 1)[-1]
            for key in (
                *self.analysis.routines,
                *self.analysis.numerical_helpers,
            )
        }


def _bound_procedures(analysis: SourceEffects) -> BoundProcedures:
    """The procedures the derived types of the sources bind, by type and binding name, and each type's parent.

    A type and a binding name map to the procedures bound under the name in
    types of that name, each with whether the object is passed as its first
    argument, or to None when one of them is not known here (bound to a
    procedure of another module, or with a PASS attribute that names another
    argument). A generic binding stands for its specific ones, which
    ``bound_targets`` resolves.
    """
    found: dict[tuple[str, str], set[tuple[str, bool]] | None] = {}
    generics: dict[tuple[str, str], set[str]] = {}
    parents: dict[str, set[str]] = {}
    for module, scope in analysis.modules.items():
        for definition in walk(scope.node):
            if kind_of(definition) != "Derived_Type_Def":
                continue
            header = definition.content[0]
            owner = str(header.items[1]).lower()
            extended = re.search(
                r"\bextends\s*\(\s*(\w+)\s*\)",
                str(header.items[0] or "").lower(),
            )
            if extended:
                parents.setdefault(owner, set()).add(extended[1])
            for binding in walk(definition):
                if kind_of(binding) == "Generic_Binding":
                    names = binding.items[2]
                    generics.setdefault(
                        (owner, str(binding.items[1]).lower()), set()
                    ).update(
                        str(item).lower()
                        for item in (
                            children_of(names)
                            if kind_of(names) != "Name"
                            else (names,)
                        )
                    )
                    continue
                if kind_of(binding) != "Specific_Binding":
                    continue
                key = owner, str(binding.items[3]).lower()
                attributes = {
                    item.split("(")[0].strip()
                    for item in str(binding.items[1] or "").lower().split(",")
                }
                if "deferred" in attributes:
                    # Its implementations are the bindings of the same name in the extending types.
                    found.setdefault(key, set())
                    continue
                procedure = (
                    module
                    + "::"
                    + str(binding.items[4] or binding.items[3]).lower()
                )
                known = (
                    procedure in analysis.routines
                    or procedure in analysis.numerical_helpers
                )
                if (
                    not known
                    or "pass" in attributes
                    or found.get(key, set()) is None
                ):
                    found[key] = None
                else:
                    found.setdefault(key, set()).add(
                        (procedure, "nopass" not in attributes)
                    )
    return {"specific": found, "generic": generics, "parents": parents}
