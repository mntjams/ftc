"""Arrays that nests write through index values, and what a caller must check before the nests run."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from itertools import chain
from typing import TypedDict

from fparser.two.Fortran2003 import Assignment_Stmt, Name, Part_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Routine, SourceEffects
from compiler.frontend.syntax import ancestors, children_of, index_of, kind_of
from compiler.scopes.resident_records import IndexRequirement
from compiler.scopes.resident_syntax import (
    DO_CONSTRUCT,
    do_statement,
    other_names,
    text_of,
)
from compiler.scopes.resident_uses import structure_fields
from compiler.scopes.segments import loop_body


class _Accesses(TypedDict):
    """How a nest addresses one array: its name, its references by subscript tuple, and the tuples it assigns."""

    name: str
    tuples: dict[str, Base]
    written: set[str]


def indirect_writes(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> list[IndexRequirement]:
    """Arrays written through index values, and what a caller must check before running the nests.

    A nest such as ``a(idx(i)) = a(idx(i)) + v(i)`` is independent across
    iterations when its subscript tuple addresses a different element each
    time. That depends on the index values, so it is left to a check the
    caller makes: each requirement names the array, the DO statements around
    one subscript tuple and its subscripts, all in original source text. The
    caller checks all requirements of an array together: no two tuples, in
    any iterations of any of the nests, may address the same element. Then the
    nests are also independent of each other. An array gets requirements only
    when every nest that writes it is checkable: it is written through each of
    its subscript tuples, all of which go through index values, with no scalar
    the nest itself computes.
    """
    found: dict[str, list[IndexRequirement]] = {}
    refused: set[str] = set()
    for loop in loops:
        computed = {
            str(statement.items[0]).lower()
            for statement in walk(loop, Assignment_Stmt)
            if kind_of(statement.items[0]) == "Name"
        }
        forwarded = _forwarded(analysis, routine, loop, computed)
        accesses: dict[str, _Accesses] = {}
        for reference in walk(loop, Part_Ref):
            if (
                kind_of(reference.parent) == "Data_Ref"
                and reference.parent.items[0] is reference
            ):
                continue  # objects(i)%field: the element, not an access to a numeric array
            binding = analysis._binding(routine.scope, reference.items[0])
            if (
                binding is None
                or not binding.rank
                or str(binding.dtype).lower().startswith("type")
            ):
                continue
            item = accesses.setdefault(
                binding.root,
                {"name": binding.name, "tuples": {}, "written": set()},
            )
            item["tuples"].setdefault(
                text_of(reference.items[1]).lower(), reference
            )
        for statement in walk(loop, Assignment_Stmt):
            target = statement.items[0]
            binding = (
                analysis._binding(routine.scope, target.items[0])
                if kind_of(target) == "Part_Ref"
                else None
            )
            if binding is not None and binding.root in accesses:
                accesses[binding.root]["written"].add(
                    text_of(target.items[1]).lower()
                )
        for root, item in accesses.items():
            if not item["written"]:
                continue
            uses_computed = False
            by_tuple: list[tuple[Base, dict[str, str]]] = []
            for reference in item["tuples"].values():
                subscripts = children_of(reference.items[1])
                indexed: dict[str, str] = {}
                named = {
                    str(name).lower()
                    for part in subscripts
                    for name in walk(part, Name)
                } & computed
                # A scalar set from index values at the top of the iteration stands for those values.
                uses_computed |= any(
                    name not in forwarded
                    or not _after(forwarded[name], reference)
                    for name in named
                )
                for part in (
                    *subscripts,
                    *(
                        forwarded[name].items[2]
                        for name in named
                        if name in forwarded
                    ),
                ):
                    indexed.update(
                        (root_, access.binding.name)
                        for root_, access in structure_fields(
                            analysis, routine.scope, part
                        ).items()
                    )
                    for inner in walk(part, Part_Ref):
                        index = analysis._binding(routine.scope, inner.items[0])
                        if (
                            index is not None
                            and index.rank
                            and not str(index.dtype).lower().startswith("type")
                            and not (
                                kind_of(inner.parent) == "Data_Ref"
                                and inner.parent.items[0] is inner
                            )
                        ):
                            indexed[index.root] = index.name
                by_tuple.append((reference, indexed))
            if (
                not any(indexed for _, indexed in by_tuple)
                and not uses_computed
            ):
                continue  # Subscripts of loop variables only: the ordinary dependence proof decides.
            if (
                uses_computed
                or not all(indexed for _, indexed in by_tuple)
                or set(item["tuples"]) != item["written"]
            ):
                # A tuple that is only read names elements the check says nothing about.
                refused.add(root)
                continue
            for reference, indexed in by_tuple:
                enclosing = [
                    do_statement(node)
                    for node in chain((reference,), ancestors(reference))
                    if kind_of(node) == DO_CONSTRUCT and _inside_or(node, loop)
                ][::-1]
                subscripts = children_of(reference.items[1])
                read = (
                    *enclosing,
                    *subscripts,
                    *(
                        forwarded[name].items[2]
                        for name in forwarded
                        if any(
                            str(item).lower() == name
                            for part in subscripts
                            for item in walk(part, Name)
                        )
                    ),
                )
                requirement: IndexRequirement = {
                    "resource": root,
                    "array": item["name"],
                    "loops": [text_of(statement) for statement in enclosing],
                    "indices": [
                        _substituted(text_of(part), forwarded)
                        for part in subscripts
                    ],
                    "index_resources": sorted(indexed),
                    "values": [
                        name
                        for name in _integer_scalars(
                            analysis, routine, read, enclosing
                        )
                        if name.lower() not in forwarded
                    ],
                }
                if requirement not in found.setdefault(root, []):
                    found[root].append(requirement)
    return [
        requirement
        for root, requirements in sorted(found.items())
        if root not in refused
        for requirement in requirements
    ]


def _inside_or(node: Base, loop: Base) -> bool:
    """Whether ``node`` is ``loop`` or stands inside it."""
    return node is loop or any(above is loop for above in ancestors(node))


def _integer_scalars(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    loops: Sequence[Base],
) -> list[str]:
    """The integer scalars of the procedure that ``nodes`` read, other than the variables of ``loops``."""
    variables = {
        str(statement.items[1].items[1][0]).lower() for statement in loops
    }
    found: set[str] = set()
    for node in nodes:
        for name in walk(node, Name):
            binding = analysis._binding(routine.scope, name)
            if (
                binding is not None
                and not binding.rank
                and binding.dtype == "integer"
                and str(name).lower() not in variables
                and not (
                    kind_of(name.parent) == "Data_Ref"
                    and name.parent.items[0] is not name
                )
            ):
                found.add(binding.name)
    return sorted(found)


def _forwarded(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    computed: Collection[str],
) -> dict[str, Base]:
    """Scalars that ``loop`` sets once, at the top level of its body or of the body of a loop in it, from values
    the loop does not change.

    Each maps to its assignment. The values are those of loop variables,
    constants, scalars the loop does not set and arrays it does not write,
    so the scalar is the same function of the iteration wherever the body
    that sets it reads it after the assignment.
    """
    body = [
        statement
        for inner in (
            loop,
            *(
                node
                for node in walk(loop)
                if kind_of(node) == DO_CONSTRUCT and node is not loop
            ),
        )
        for statement in loop_body(inner)
    ]
    written: set[str] = set()
    for statement in walk(loop, Assignment_Stmt):
        target = statement.items[0]
        while kind_of(target) in {"Part_Ref", "Data_Ref"}:
            target = target.items[0]
        binding = (
            analysis._binding(routine.scope, target)
            if kind_of(target) == "Name"
            else None
        )
        if binding is not None and binding.rank:
            written.add(binding.root)
    counts: dict[str, int] = {}
    for statement in walk(loop, Assignment_Stmt):
        if kind_of(statement.items[0]) == "Name":
            counts[str(statement.items[0]).lower()] = (
                counts.get(str(statement.items[0]).lower(), 0) + 1
            )
    found: dict[str, Base] = {}
    for statement in body:
        if (
            kind_of(statement) != "Assignment_Stmt"
            or kind_of(statement.items[0]) != "Name"
        ):
            continue
        name = str(statement.items[0]).lower()
        if counts.get(name) != 1 or any(
            kind_of(item) in {"Call_Stmt", "Function_Reference"}
            for item in walk(statement)
        ):
            continue
        others = other_names(statement.items[2])
        names = [
            item
            for item in walk(statement.items[2], Name)
            if id(item) not in others
        ]
        values = [analysis._binding(routine.scope, item) for item in names]
        if any(str(item).lower() in computed for item in names) or any(
            binding is not None and binding.rank and binding.root in written
            for binding in values
        ):
            continue
        found[name] = statement
    return found


def _after(assignment: Base, reference: Base) -> bool:
    """Whether ``reference`` stands in a statement after ``assignment`` in the body of the loop that holds it."""
    loop = assignment.parent
    node = next(
        (
            item
            for item in chain((reference,), ancestors(reference))
            if getattr(item, "parent", None) is loop
        ),
        None,
    )
    return node is not None and any(
        item is assignment
        for item in loop.content[: index_of(loop.content, node)]
    )


def _substituted(text: str, forwarded: Mapping[str, Base]) -> str:
    """A subscript with each forwarded scalar written as the value it was set to."""
    for name, statement in forwarded.items():
        text = re.sub(
            rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)",
            f"({text_of(statement.items[2])})",
            text,
        )
    return text
