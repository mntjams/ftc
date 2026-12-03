"""What an entry takes out of its nests before they are exported: values that are fixed, and branches.

An element that is one value while the nests run is read at the call and
passed as a scalar. A branch that only the host can run, and that scalars
decide which the nests leave alone, is left to the original statements.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

from fparser.two.Fortran2003 import Call_Stmt, Name, Part_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import index_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.numerical import NUMERIC_TYPES, Parameter, resource_binding
from compiler.scopes.regions import host_only
from compiler.scopes.resident_calls import callees
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_syntax import (
    ABSENT,
    CONDITIONAL,
    GENERATED,
    PLAIN,
    assigned_scalars,
    other_names,
    spelling_of,
    subscripts_of,
    text_of,
)
from compiler.scopes.resident_tree_edits import TreeEdits
from compiler.scopes.resident_uses import ArrayUses

# The name of a scalar that stands for an element while nests are exported, before its number.
FIXED_NAME = GENERATED + "fixed_"


def fixed_elements(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    uses: ArrayUses,
) -> dict[str, list[Base]]:
    """Elements of arrays that nests only read, at subscripts that stay the same while the nests run.

    Such an element is one value for the whole entry: the call can read it on
    the host and pass it, and the array needs no place on the device. That
    holds for an array every reference to which, in ``nodes``, is an element
    whose subscripts are made of integer constants and of scalars the nests
    do not assign, and that the nests neither assign nor pass on. The read
    moves ahead of the nests, so the element must be reached in every
    iteration (it stands under no condition, or the same element also does)
    and the array must always be there (not allocatable, a pointer or
    optional). ``uses`` is what the nests do with arrays (``array_uses``).
    Returns the references, grouped by array resource.
    """
    arrays, written, released = uses.arrays, uses.written, uses.released
    assigned = assigned_scalars(nodes)
    found: dict[str, list[Base]] = {}
    refused: set[str] = set()
    # References under a condition, and the elements that stand under none, by their text.
    guarded: dict[str, list[Base]] = {}
    reached: dict[str, set[str]] = {}
    # The nodes themselves, by identity: a piece of source equal to one of them is another.
    tops = {id(node) for node in nodes}
    for node in nodes:
        for reference in walk(node, Part_Ref):
            binding = (
                analysis._binding(routine.scope, reference.items[0])
                if kind_of(reference.items[0]) == "Name"
                else None
            )
            if binding is None or not binding.rank:
                continue
            root = binding.root
            parts = subscripts_of(reference)
            fixed = len(parts) == binding.rank and all(
                kind_of(item) in PLAIN
                and (
                    kind_of(item) != "Name"
                    or (
                        str(item).lower() not in assigned
                        and (scalar := analysis._binding(routine.scope, item))
                        is not None
                        and not scalar.rank
                        and scalar.dtype == "integer"
                    )
                )
                for part in parts
                for item in walk(part)
            )
            above, conditional = reference.parent, False
            while above is not None and id(above) not in tops:
                conditional = conditional or kind_of(above) in CONDITIONAL
                above = getattr(above, "parent", None)
            if fixed and above is not None and conditional:
                guarded.setdefault(root, []).append(reference)
            elif fixed and above is not None:
                found.setdefault(root, []).append(reference)
                reached.setdefault(root, set()).add(spelling_of(reference))
            else:
                refused.add(root)
    for root, references in guarded.items():
        if all(
            spelling_of(reference) in reached.get(root, ())
            for reference in references
        ):
            found[root] += references
        else:
            refused.add(root)
    counted: Counter[str] = Counter()

    def mentions(root: str) -> int:
        """How often the nests name an array; all arrays are counted when the first is asked for."""
        if not counted:
            counted.update(
                seen.root
                for node in nodes
                for name in walk(node, Name)
                if (seen := analysis._binding(routine.scope, name)) is not None
            )
        return counted[root]

    return {
        root: references
        for root, references in found.items()
        if root not in refused
        and root not in written
        and root not in released
        and root in arrays
        and (arrays[root].dtype, arrays[root].kind) in NUMERIC_TYPES
        and not hasattr(arrays[root], "component_object")
        and not arrays[root].attributes & ABSENT
        # Every mention of the array is one of these elements.
        and mentions(root) == len(references)
    }


def as_values(
    edits: TreeEdits,
    analysis: SourceEffects,
    routine: Routine,
    elements: Mapping[str, Sequence[Base]],
) -> dict[str, str]:
    """Put a scalar in place of each of the ``elements`` in the parse tree, through ``edits``; returns the scalars.

    The scalars are local to the procedure for as long as they stand in the
    tree: an entry exported meanwhile takes them as inputs. Each maps, by
    resource, to the element it stands for as the source writes it.
    """
    values: dict[str, str] = {}
    texts: dict[str, str] = {}
    for _root, references in sorted(elements.items()):
        for reference in references:
            name = texts.setdefault(
                spelling_of(reference), f"{FIXED_NAME}{len(texts) + 1}"
            )
            binding = analysis._binding(routine.scope, reference.items[0])
            edits.bind(
                Binding(
                    name,
                    routine.qualified + "::" + name,
                    binding.dtype,
                    binding.kind,
                    0,
                )
            )
            values[routine.qualified + "::" + name] = text_of(reference)
            new = Name(name)
            new.parent = reference.parent
            edits.put(reference.parent, reference, new)
    return values


# What a condition that fixed scalars decide does not hold.
_VARYING = frozenset(
    {
        "Part_Ref",
        "Data_Ref",
        "Function_Reference",
        "Intrinsic_Function_Reference",
        "Structure_Constructor",
        "Array_Constructor",
        "Procedure_Designator",
    }
)
# The statements that may be ones only the host can run.
_HOST_ONLY = frozenset(
    {"Call_Stmt", "Stop_Stmt", "Error_Stop_Stmt", "Write_Stmt", "Print_Stmt"}
)
# How many branches of nests are tried one by one for being what keeps the nests from the device.
BRANCH_TRIALS = 8


class _Branch(NamedTuple):
    """What the statement that opens a branch decides: where its statements stand and when they run."""

    # The node that holds the statements.
    owner: Base
    statements: list[Base]
    condition: str


class DecidedBranches:
    """The branches of nests that scalars decide which the nests leave alone, and how to take them out."""

    _HEADERS = frozenset(
        {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt", "End_If_Stmt"}
    )

    def __init__(
        self,
        facts: ExportFacts,
        routine: Routine,
        nodes: Sequence[Base],
        launching: Collection[str],
    ) -> None:
        self.facts, self.analysis, self.routine, self.nodes = (
            facts,
            facts.analysis,
            routine,
            nodes,
        )
        self.launching = launching
        self.assigned = assigned_scalars(nodes, passed=True)

    def fixed(self, condition: Base) -> bool:
        """Whether a condition reads only scalars of the procedure that the nests leave alone.

        The stand-in of an element that the entry is given as a value is no
        such scalar: the caller has no variable of that name to ask.
        """
        if any(kind_of(item) in _VARYING for item in walk(condition)):
            return False
        return all(
            str(name).lower() not in self.assigned
            and not str(name).lower().startswith(FIXED_NAME)
            and (binding := self.analysis._binding(self.routine.scope, name))
            is not None
            and not binding.rank
            for name in walk(condition, Name)
        )

    def branch(self, header: Base) -> _Branch | None:
        """What a one-line IF, or the statement that opens a part of an IF construct, decides.

        The condition is that under which the statements run: a later part of a construct by its
        own condition alone, the last, without one, by none of the others
        holding. None where the grid has a say in the condition.
        """
        if kind_of(header) == "If_Stmt":
            return (
                _Branch(header.parent, [header], text_of(header.items[0]))
                if self.fixed(header.items[0])
                else None
            )
        owner = header.parent
        places = [
            index
            for index, item in enumerate(owner.content)
            if kind_of(item) in self._HEADERS
        ]
        start = next(
            index for index in places if owner.content[index] is header
        )
        end = min(index for index in places if index > start)
        statements = owner.content[start + 1 : end]
        if kind_of(header) != "Else_Stmt":
            return (
                _Branch(owner, statements, text_of(header.items[0]))
                if self.fixed(header.items[0])
                else None
            )
        earlier = [
            owner.content[index].items[0] for index in places if index < start
        ]
        if not all(self.fixed(condition) for condition in earlier):
            return None
        return _Branch(
            owner,
            statements,
            ".not. ("
            + " .or. ".join(
                "(" + text_of(condition) + ")" for condition in earlier
            )
            + ")",
        )

    def around(self, statement: Base, top: Base) -> Base | None:
        """The statement that opens the innermost branch around a statement which fixed scalars decide."""
        below, above = statement, getattr(statement, "parent", None)
        while above is not None and below is not top:
            header = None
            if kind_of(above) == "If_Stmt" and below is above.items[1]:
                header = above
            elif (
                kind_of(above) == "If_Construct"
                and kind_of(below) not in self._HEADERS
            ):
                header = next(
                    item
                    for item in reversed(
                        above.content[: index_of(above.content, below)]
                    )
                    if kind_of(item) in self._HEADERS
                )
            if header is not None and self.branch(header) is not None:
                return header
            below, above = above, getattr(above, "parent", None)
        return None

    def comes_to_entries(self, statements: Iterable[Base]) -> bool:
        return any(
            name in self.launching
            for statement in statements
            for call in walk(statement, (Call_Stmt, Part_Ref))
            for name in callees(self.facts, self.routine, call)
        )

    def host_only(self) -> list[Base] | None:
        """The branches around the statements that only the host can run; None where one of them has none."""
        headers: list[Base] = []
        for node in self.nodes:
            for statement in walk(node):
                if kind_of(statement) in _HOST_ONLY and host_only(
                    self.analysis, self.routine, statement
                ):
                    header = self.around(statement, node)
                    if header is None:
                        return None
                    if not any(header is one for one in headers):
                        headers.append(header)
        return headers

    def all(self) -> list[Base]:
        """Every branch that fixed scalars decide and that holds a statement, in the order of the source."""
        found: list[Base] = []
        for node in self.nodes:
            for item in walk(node):
                if kind_of(item) == "If_Stmt" or kind_of(
                    item
                ) in self._HEADERS - {"End_If_Stmt"}:
                    taken = self.branch(item)
                    if taken is not None and taken.statements:
                        found.append(item)
        return found

    def take_out(self, edits: TreeEdits, headers: Iterable[Base]) -> list[str]:
        """Take the branches out of the tree, through ``edits``; returns their conditions.

        A branch that calls what may come to an entry stays: the host runs
        the loop around such a call, and the entries in there.
        """
        conditions: list[str] = []
        for header in headers:
            taken = self.branch(header)
            if taken is None:
                continue
            owner, statements, condition = taken
            content = getattr(owner, "content", None)
            if (
                not isinstance(content, list)
                or self.comes_to_entries(statements)
                or not all(
                    any(item is one for item in content) for one in statements
                )
            ):
                continue
            edits.set_content(
                owner,
                [
                    item
                    for item in content
                    if not any(item is one for one in statements)
                ],
            )
            if condition not in conditions:
                conditions.append(condition)
        return conditions


def under_conditions(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> set[str]:
    """The arrays that nests name only where a condition decides whether the statement runs.

    ``if (buoyant) w(i) = w(i) + t(i)`` names ``t`` in a statement that an IF
    guards, and so does any statement in a part of an IF construct; the
    conditions themselves are evaluated either way. Such an array may be one
    that the configuration at hand does not carry, with no element: the
    nests can run without it (see ``entry_call_block``). Returns the
    resources.
    """
    guarded: dict[str, bool] = {}
    for node in nodes:
        others = other_names(node)
        for name in walk(node, Name):
            binding = (
                analysis._binding(routine.scope, name)
                if id(name) not in others
                else None
            )
            if binding is None or not binding.rank:
                continue
            under, below, above = False, name, name.parent
            while above is not None and below is not node:
                kind = kind_of(above)
                if kind == "If_Stmt":
                    under = under or below is not above.items[0]
                elif kind == "If_Construct":
                    under = under or kind_of(below) not in {
                        "If_Then_Stmt",
                        "Else_If_Stmt",
                    }
                below, above = above, getattr(above, "parent", None)
            guarded[binding.root] = guarded.get(binding.root, True) and under
    return {root for root, under in guarded.items() if under}


def readable_scalar(
    analysis: SourceEffects, routine: Routine, parameter: Parameter
) -> bool:
    """Whether a scalar input can be read wherever its nest is reached, whatever the nest then does with it.

    A scalar that only a branch of a nest uses may be undefined where no
    iteration takes the branch. Reading an undefined variable early is still
    only a load of a value nothing uses, as long as the variable is there. An
    allocatable scalar may not be; pointers and optional arguments are no
    inputs of a nest at all. A component is not looked into.
    """
    if (
        parameter.rank
        or parameter.lower_bound_dimension is not None
        or "%" in parameter.resource
    ):
        return False
    if parameter.resource.endswith(")"):
        # An element of a short local array whose values the entry takes one by one: it is always there.
        return True
    name = parameter.resource.rsplit("::", 1)[-1]
    binding = analysis._binding(routine.scope, name)
    if binding is None or binding.root != parameter.resource:
        try:
            binding = resource_binding(analysis, routine, parameter.resource)
        except CompilationError:
            return False
    return not binding.attributes & ABSENT
