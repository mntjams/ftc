"""
What an entry takes out of its nests before they are exported: values that are
fixed, and branches.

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
from compiler.frontend.syntax import (
    find_index_of,
    get_parent,
    kind_of,
    walk_ancestors,
    walk_parent_pairs,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import (
    NUMERIC_TYPES,
    DummyArgument,
    resolve_resource_binding,
)
from compiler.scopes.regions import is_host_only
from compiler.scopes.resident_calls import list_callees
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_syntax import (
    ABSENT,
    CONDITIONAL,
    GENERATED,
    PLAIN,
    collect_assigned_scalars,
    collect_other_names,
    list_subscripts_of,
    normalize_text_of,
    write_text_of,
)
from compiler.scopes.resident_tree_edits import TreeEdits
from compiler.scopes.resident_uses import ArrayUses

# The name of a scalar that stands for an element while nests are exported,
# before its number.
FIXED_NAME = GENERATED + "fixed_"


def find_fixed_elements(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    uses: ArrayUses,
) -> dict[str, list[Base]]:
    """
    Find the elements of arrays that are one value while the nests run.

    The nests only read them, at subscripts that stay the same. Such an element
    is one value for the whole entry: the call can read it on the host and pass
    it, and the array needs no place on the device. That holds for an array
    every reference to which, in ``nodes``, is an element whose subscripts are
    made of integer constants and of scalars the nests do not assign, and that
    the nests neither assign nor pass on. The read moves ahead of the nests, so
    the element must be reached in every iteration (it stands under no
    condition, or the same element also does) and the array must always be there
    (not allocatable, a pointer or optional). ``uses`` is what the nests do with
    arrays (``collect_array_uses``). Returns the references, grouped by array
    resource.

    For nests that read ``v(2)`` of a dummy argument ``v``, and nothing else of
    it: the reference ``v(2)`` under ``argument::v``.
    """
    arrays, written, released = uses.arrays, uses.written, uses.released
    assigned = collect_assigned_scalars(nodes)
    found: dict[str, list[Base]] = {}
    refused: set[str] = set()

    # References under a condition, and the elements that stand under none, by
    # their text.
    guarded: dict[str, list[Base]] = {}
    reached: dict[str, set[str]] = {}

    # The nodes themselves, by identity: a piece of source equal to one of them
    # is another.
    tops = {id(node) for node in nodes}
    for node in nodes:
        for reference in walk(node, Part_Ref):
            binding = (
                analysis._find_binding(routine.scope, reference.items[0])
                if kind_of(reference.items[0]) == "Name"
                else None
            )
            if binding is None or not binding.rank:
                continue

            root = binding.root

            # Whether the subscripts are made of integer constants and of
            # integer scalars that the nests do not assign.
            parts = list_subscripts_of(reference)
            fixed = len(parts) == binding.rank and all(
                kind_of(item) in PLAIN
                and (
                    kind_of(item) != "Name"
                    or (
                        str(item).lower() not in assigned
                        and (
                            scalar := analysis._find_binding(
                                routine.scope, item
                            )
                        )
                        is not None
                        and not scalar.rank
                        and scalar.dtype == "integer"
                    )
                )
                for part in parts
                for item in walk(part)
            )

            # Whether the reference stands under a condition inside its nest.
            conditional = False
            reaches_nest = False
            for above in walk_ancestors(reference):
                if id(above) in tops:
                    reaches_nest = True
                    break

                conditional = conditional or kind_of(above) in CONDITIONAL

            if not fixed or not reaches_nest:
                refused.add(root)
            elif conditional:
                guarded.setdefault(root, []).append(reference)
            else:
                found.setdefault(root, []).append(reference)
                reached.setdefault(root, set()).add(
                    normalize_text_of(reference)
                )

    for root, references in guarded.items():
        if all(
            normalize_text_of(reference) in reached.get(root, ())
            for reference in references
        ):
            found[root] += references
        else:
            refused.add(root)

    counted: Counter[str] = Counter()

    def count_mentions(root: str) -> int:
        """
        Count how often the nests name an array.

        All arrays are counted when the first is asked for.
        """
        if not counted:
            counted.update(
                seen.root
                for node in nodes
                for name in walk(node, Name)
                if (seen := analysis._find_binding(routine.scope, name))
                is not None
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
        and count_mentions(root) == len(references)
    }


def replace_with_scalars(
    edits: TreeEdits,
    analysis: SourceEffects,
    routine: Routine,
    elements: Mapping[str, Sequence[Base]],
) -> dict[str, str]:
    """
    Put a scalar in place of each of the ``elements`` in the parse tree.

    The tree changes through ``edits``. The scalars are local to the routine for
    as long as they stand in the tree: an entry exported meanwhile takes them as
    inputs. Returns the scalars: each maps, by resource, to the element it
    stands for as the source writes it.

    For the element ``v(2)`` in the routine ``m::step``:
    ``{"m::step::fort_fixed_1": "v(2)"}``.
    """
    values: dict[str, str] = {}
    texts: dict[str, str] = {}
    for _root, references in sorted(elements.items()):
        for reference in references:
            name = texts.setdefault(
                normalize_text_of(reference), f"{FIXED_NAME}{len(texts) + 1}"
            )
            binding = analysis._find_binding(routine.scope, reference.items[0])
            parent = get_parent(reference)

            # ``find_fixed_elements`` finds elements of known arrays, inside
            # the nests.
            assert binding is not None
            edits.bind(
                Binding(
                    name,
                    routine.qualified + "::" + name,
                    binding.dtype,
                    binding.kind,
                    0,
                )
            )

            values[routine.qualified + "::" + name] = write_text_of(reference)
            new = Name(name)
            new.parent = parent
            edits.put(parent, reference, new)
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

# How many branches of nests are tried one by one for being what keeps the nests
# from the device.
BRANCH_TRIALS = 8


class _Branch(NamedTuple):
    """
    What the statement that opens a branch decides: where its statements stand
    and when they run.
    """

    # The node that holds the statements.
    owner: Base

    statements: list[Base]

    # The condition under which the statements run, as Fortran source.
    condition: str


class DecidedBranches:
    """
    The branches of nests that scalars decide which the nests leave alone, and
    how to take them out.
    """

    # The statements that open and close the parts of an IF construct.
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
        self.assigned = collect_assigned_scalars(nodes, passed=True)

    def is_fixed(self, condition: Base) -> bool:
        """
        Tell whether a condition reads only scalars that the nests leave alone.

        They are scalars of the routine. The stand-in of an element that the
        entry is given as a value is no such scalar: the caller has no variable
        of that name to ask.
        """
        if any(kind_of(item) in _VARYING for item in walk(condition)):
            return False
        return all(
            str(name).lower() not in self.assigned
            and not str(name).lower().startswith(FIXED_NAME)
            and (
                binding := self.analysis._find_binding(self.routine.scope, name)
            )
            is not None
            and not binding.rank
            for name in walk(condition, Name)
        )

    def read_branch(self, header: Base) -> _Branch | None:
        """
        Read what the statement that opens a branch decides.

        ``header`` is a one-line IF, or the statement that opens a part of an IF
        construct. The condition is that under which the statements run: a later
        part of a construct by its own condition alone, the last, without one,
        by none of the others holding. None where the grid has a say in the
        condition.

        For the ELSE of ``if (flag) then``, ``else if (n > 3) then``, ``else``,
        the condition is ``.not. ((flag) .or. (n > 3))``.
        """
        owner = get_parent(header)
        if kind_of(header) == "If_Stmt":
            return (
                _Branch(owner, [header], write_text_of(header.items[0]))
                if self.is_fixed(header.items[0])
                else None
            )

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
                _Branch(owner, statements, write_text_of(header.items[0]))
                if self.is_fixed(header.items[0])
                else None
            )

        earlier = [
            owner.content[index].items[0] for index in places if index < start
        ]
        if not all(self.is_fixed(condition) for condition in earlier):
            return None
        return _Branch(
            owner,
            statements,
            ".not. ("
            + " .or. ".join(
                "(" + write_text_of(condition) + ")" for condition in earlier
            )
            + ")",
        )

    def find_header_around(self, statement: Base, top: Base) -> Base | None:
        """
        Find the header of the innermost decided branch around a statement.

        The header is the statement that opens the branch, and a decided branch
        one which fixed scalars decide. The branches inside ``top`` are looked
        at. None where the statement stands in no such branch.
        """
        for below, above in walk_parent_pairs(statement, top):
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
                        above.content[: find_index_of(above.content, below)]
                    )
                    if kind_of(item) in self._HEADERS
                )

            if header is not None and self.read_branch(header) is not None:
                return header
        return None

    def comes_to_entries(self, statements: Iterable[Base]) -> bool:
        """Tell whether the statements call what may come to an entry."""
        return any(
            name in self.launching
            for statement in statements
            for call in walk(statement, (Call_Stmt, Part_Ref))
            for name in list_callees(self.facts, self.routine, call)
        )

    def find_host_only_branches(self) -> list[Base] | None:
        """
        Find the branches around the statements that only the host can run.

        Returns the statements that open them; None where one of the host-only
        statements has no such branch.
        """
        headers: list[Base] = []
        for node in self.nodes:
            for statement in walk(node):
                if kind_of(statement) in _HOST_ONLY and is_host_only(
                    self.analysis, self.routine, statement
                ):
                    header = self.find_header_around(statement, node)
                    if header is None:
                        return None

                    if not any(header is one for one in headers):
                        headers.append(header)
        return headers

    def list_all(self) -> list[Base]:
        """
        List every branch that fixed scalars decide and that holds a statement.

        Each comes as the statement that opens it, in the order of the source.
        """
        found: list[Base] = []
        for node in self.nodes:
            for item in walk(node):
                if kind_of(item) == "If_Stmt" or kind_of(
                    item
                ) in self._HEADERS - {"End_If_Stmt"}:
                    taken = self.read_branch(item)
                    if taken is not None and taken.statements:
                        found.append(item)
        return found

    def take_out(self, edits: TreeEdits, headers: Iterable[Base]) -> list[str]:
        """
        Take the branches out of the parse tree, through ``edits``.

        ``headers`` are the statements that open them. Returns their conditions.
        A branch that calls what may come to an entry stays: the host runs the
        loop around such a call, and the entries in there.
        """
        conditions: list[str] = []
        for header in headers:
            taken = self.read_branch(header)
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


def find_arrays_under_conditions(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> set[str]:
    """
    Find the arrays that nests name only under a condition.

    The condition decides whether the statement that names the array runs.
    ``if (buoyant) w(i) = w(i) + t(i)`` names ``t`` in a statement that an IF
    guards, and so does any statement in a part of an IF construct; the
    conditions themselves are evaluated either way. Such an array may be one
    that the configuration at hand does not carry, with no element: the nests
    can run without it (see ``write_entry_call_block``). Returns the resources.
    """
    guarded: dict[str, bool] = {}
    for node in nodes:
        others = collect_other_names(node)
        for name in walk(node, Name):
            binding = (
                analysis._find_binding(routine.scope, name)
                if id(name) not in others
                else None
            )
            if binding is None or not binding.rank:
                continue

            under = False
            for below, above in walk_parent_pairs(name, node):
                kind = kind_of(above)
                if kind == "If_Stmt":
                    under = under or below is not above.items[0]
                elif kind == "If_Construct":
                    under = under or kind_of(below) not in {
                        "If_Then_Stmt",
                        "Else_If_Stmt",
                    }

            guarded[binding.root] = guarded.get(binding.root, True) and under
    return {root for root, under in guarded.items() if under}


def is_readable_scalar(
    analysis: SourceEffects, routine: Routine, argument: DummyArgument
) -> bool:
    """
    Tell whether a scalar input can be read wherever its nest is reached.

    That holds whatever the nest then does with it. A scalar that only a branch
    of a nest uses may be undefined where no iteration takes the branch. Reading
    an undefined variable early is still only a load of a value nothing uses, as
    long as the variable is there. An allocatable scalar may not be; pointers
    and optional arguments are no inputs of a nest at all. A component is not
    looked into. A variable of a module that the routine does not name, which a
    routine it calls reads, is asked of that module.
    """
    if (
        argument.rank
        or argument.lower_bound_dimension is not None
        or "%" in argument.resource
    ):
        return False
    if argument.resource.endswith(")"):
        # An element of a short local array whose values the entry takes one by
        # one: it is always there.
        return True

    name = argument.resource.rsplit("::", 1)[-1]
    binding = analysis._find_binding(routine.scope, name)
    if binding is None or binding.root != argument.resource:
        try:
            binding = resolve_resource_binding(
                analysis, routine, argument.resource
            )
        except CompilationError:
            module, _, own = argument.resource.rpartition("::")
            binding = (
                analysis.modules[module].bindings.get(own)
                if module in analysis.modules
                else None
            )
            if binding is None or binding.root != argument.resource:
                return False

    return not binding.attributes & ABSENT
