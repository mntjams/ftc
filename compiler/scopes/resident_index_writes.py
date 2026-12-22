"""
Arrays that nests write through index values, and what a caller must check
before the nests run.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, count
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Assignment_Stmt,
    Call_Stmt,
    Data_Ref,
    Intrinsic_Function_Reference,
    Intrinsic_Name,
    Name,
    Part_Ref,
    Return_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.call_bindings import resolve_original_call
from compiler.frontend.component_bindings import find_source_scope
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    find_do_counter,
    find_index_of,
    find_parent_begun_by,
    find_parent_of_kind,
    find_parent_past,
    get_actual_value,
    get_assignment_target,
    get_assignment_value,
    get_designator,
    get_keyword_argument,
    get_operator,
    get_parent,
    get_reference_name,
    kind_of,
    list_actual_arguments,
    list_children,
    list_operands,
    list_reference_parts,
    require_part,
    walk_ancestors,
)
from compiler.ir import CompilationError
from compiler.scopes.helper_closure import (
    HELPER_CALLS,
    find_component_selectors,
    find_helper_of,
    is_named_call,
    is_pure,
    read_helper_lower,
    resolve_helper_actuals,
)
from compiler.scopes.numerical import ARRAY_INQUIRIES, find_known_access
from compiler.scopes.regions import read_promise
from compiler.scopes.resident_calls import list_writable_actuals
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_records import (
    CheckedTuple,
    EntryNestsRecord,
    ResourceRecord,
)
from compiler.scopes.resident_syntax import (
    ABSENT,
    DO_CONSTRUCT,
    EXISTS,
    FUNCTION_NAMES,
    GENERATED,
    collect_assigned_names,
    collect_inquired_arguments,
    collect_other_names,
    find_do_variable,
    list_assigned_names,
    list_subscripts_of,
    read_do_statement,
    write_text_of,
)
from compiler.scopes.resident_uses import collect_structure_fields
from compiler.scopes.segments import list_loop_body


class _Accesses(TypedDict):
    """
    How a nest addresses one array: its name, its references by subscript tuple,
    the tuples it assigns and those it passes to a routine.
    """

    name: str

    # The references with each subscript tuple, by its text (see
    # ``_write_tuple_text``).
    tuples: dict[str, list[Base]]

    # The texts of the subscript tuples that the nest assigns.
    written: set[str]

    # The texts of the subscript tuples of the elements that a CALL statement
    # passes as they are: the **Helper** may change them by **Copy-back**.
    passed: set[str]

    # Every reference to the array.
    references: list[Base]


class _IndexedTuple(NamedTuple):
    """A subscript tuple of an array, and the index values it reads."""

    # The text of the tuple in lower case, as ``_Accesses.tuples`` keys it.
    text: str

    # The references with the tuple, in source order: the first gives its
    # subscripts and loops.
    references: list[Base]

    # The resources of the arrays and fields that the subscripts read index
    # values from.
    indexed: set[str]

    # Subscripts and the values of any forwarded scalars they read.
    read: tuple[Base, ...]


class _TupleConditions(NamedTuple):
    """
    The conditions under which a nest reaches the references with one subscript
    tuple, as the check of the tuple tests them.
    """

    # By the loop of the check that they stand in (see
    # ``CheckedTuple.guards``).
    guards: list[list[str]]

    # Those of each way to the references past ``guards``, where there are
    # several (see ``CheckedTuple.ways``).
    ways: list[list[str]]

    # The conditions that the text is written from: what the check evaluates.
    conditions: list[Base]


class _Guard(NamedTuple):
    """A condition that a nest tests on its way to a reference."""

    # The loop of the check that it stands in, counted from 0 for the nest's
    # own.
    level: int

    # As the check tests it.
    text: str

    condition: Base


@dataclass
class _EntryChecks:
    """What the checks of all the nests in one entry read and refuse."""

    bound: set[str]
    spelled: Mapping[str, str]
    next_iterator: Iterator[int] = field(default_factory=lambda: count(1))

    found: dict[str, list[CheckedTuple]] = field(default_factory=dict)
    refused: set[str] = field(default_factory=set)

    # The arrays that a nest reads through one of their checked tuples.
    with_reads: set[str] = field(default_factory=set)

    # The arrays with checked tuples, by the nest.
    by_nest: list[set[str]] = field(default_factory=list)

    # The arrays that a nest reads through index values without writing them.
    unchecked: set[str] = field(default_factory=set)

    # The arrays whose check reads a scalar that a nest sets.
    stale: set[str] = field(default_factory=set)

    # The arrays whose check reads what it does not key.
    unkeyed: set[str] = field(default_factory=set)

    # The arrays whose bounds the checks ask for, by the array checked.
    inquired: dict[str, set[str]] = field(default_factory=dict)

    # The arrays and fields that the check of the tuples of an array reads, by
    # the array.
    read_by_checks: dict[str, set[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Nest:
    """Facts shared by direct references and helper calls of one nest."""

    facts: ExportFacts
    routine: Routine
    checks: _EntryChecks
    loop: Base
    promised: bool
    computed: set[str]
    forwarded: Mapping[str, Base]
    unchanged: Mapping[str, Base]
    set_otherwise: set[str]
    arrays_set: set[str]
    accesses: Mapping[str, _Accesses]
    roots: set[str] = field(default_factory=set)

    @property
    def analysis(self) -> SourceEffects:
        """The sources, whose names and routines most questions are about."""
        return self.facts.analysis


@dataclass
class _CheckPath:
    """What the check evaluates on the way to one tuple."""

    loops: list[str] = field(default_factory=list)
    guards: list[list[str]] = field(default_factory=list)
    index_resources: set[str] = field(default_factory=set)
    values: set[str] = field(default_factory=set)
    there: dict[str, None] = field(default_factory=dict)
    inquired: set[str] = field(default_factory=set)
    iterators: dict[str, int | None] = field(default_factory=dict)
    stale: bool = False
    unkeyed: bool = False

    # The outermost call in the nest, for translating actual arguments.
    call: Base | None = None

    # Set at the reference, after following calls into helpers.
    target_root: str | None = None
    has_index: bool = False

    def branch(self, target_root: str | None) -> _CheckPath:
        """Keep enclosing facts local to each branch of the call tree."""
        return replace(
            self,
            loops=self.loops.copy(),
            guards=[group.copy() for group in self.guards],
            index_resources=self.index_resources.copy(),
            values=self.values.copy(),
            there=self.there.copy(),
            inquired=self.inquired.copy(),
            iterators=self.iterators.copy(),
            target_root=target_root,
            # An index in the caller's guard alone cannot qualify a read.
            has_index=False,
        )


def list_indirect_writes(
    facts: ExportFacts,
    routine: Routine,
    loops: Sequence[Base],
    entry: EntryNestsRecord,
    *,
    called_in_loop: bool = False,
    spelled: Mapping[str, str] | None = None,
) -> list[CheckedTuple]:
    """
    List what a caller must check before it runs nests that write arrays through
    index values.

    ``entry`` is the record of the entry of the nests: what it binds and what
    the nests write.

    A nest such as ``a(idx(i)) = a(idx(i)) + v(i)`` is independent across
    iterations when its subscript tuple addresses a different element each
    time. That depends on the index values, so it is left to a check the
    caller makes: each checked tuple names the array, the DO statements around
    one subscript tuple and its subscripts, all in original source text.

    The caller checks all checked tuples of an array together: no two tuples
    that write it, in any iterations of any of the nests, may address the same
    element. Then the nests are also independent of each other. An array gets
    checked tuples only when every nest that writes it is checkable: each of its
    subscript tuples goes through index values, with no scalar the nest itself
    computes, and the nest assigns each tuple that it passes to a CALL
    statement, whose **Helper** may change the element by **Copy-back**.

    A tuple that a nest only reads the array through is a checked tuple too,
    marked ``read_only``: it may address no element that another iteration
    writes, as in ``v(points(i)%xi) = v(points(i)%left)``.

    The checked tuples key all that their check reads, also what its DO
    statements and its conditions read, and the elements that the entry is
    passed as values (see ``_list_passed_elements``). They write a forwarded
    scalar as its assignment converts it. An array gets no checked tuples where
    its check:

    - reads what it does not key (see ``_reads_only_keyed_values``,
      ``_list_passed_elements`` and ``_is_keyed_by_bounds``);
    - reads a name that a BLOCK or ASSOCIATE construct declares;
    - reads a scalar that the nests set, other than a forwarded scalar in a
      subscript or in a condition after its assignment (see
      ``_find_forwarded_scalars``);
    - reads a scalar variable while the nests stand in a loop of their own
      routine: the loop may set it, and the check would run again at each of
      its iterations.
    - reads a scalar variable, or shares a nest with an array whose check does,
      while a selected or followed routine calls their routine inside a loop
      (see ``called_in_loop``) and the array has checked reads: write-only
      checks in a caller's loop are kept.

    A nest that reads an array through one of its checked tuples runs only by
    the check, so the array gets none either where the check of another array
    of the nest does one of these.

    Nor does it get any where:

    - the nests, or what they call, may write what the check of a tuple that
      they write or read it through reads: an index array, or an array or a
      field that the condition or a DO statement of the check reads. The check
      runs before the nests, so it would certify the index values from before
      them (see ``_may_change``). Writes elsewhere move the **Write version**
      of what the check reads, and the check is made again;
    - a nest reads it through index values without writing it;
    - the nest's OpenMP directive promised its iterations independent: the
      promise decides, whether or not the proof takes it;
    - its check cannot test a tuple under the conditions under which the nest
      reaches it (see ``_find_tuple_conditions``);
    - the nests read it through index values, and the check reads an array
      or a field that the entry binds and that a pointer may be associated
      with.

    Only the iterations that reach a tuple have to address different elements,
    and only in those may the check read its subscripts: in the others, its
    index values may name no element. So each checked tuple has the conditions
    of the IF statements and constructs around the references with its tuple
    (``guards`` and ``ways``), as in a loop over points of which each changes
    the array of its own ``component``.
    """
    analysis = facts.analysis
    checks = _EntryChecks(
        bound={record["resource"] for record in entry["resources"]},
        spelled=spelled or {},
    )

    # Whether the nests stand in a loop of their own routine, which the host
    # runs around them.
    in_loop = any(
        kind_of(node) == DO_CONSTRUCT
        for loop in loops
        for node in walk_ancestors(loop)
    )

    for loop in loops:
        nest = _read_nest(facts, routine, checks, loop)
        _collect_direct_references(nest)
        _collect_helper_reads(nest)
        checks.by_nest.append(nest.roots)

    found = checks.found
    refused = checks.refused
    with_reads = checks.with_reads

    def list_sharing_a_nest(arrays: Collection[str]) -> set[str]:
        """List the arrays of the nests that have one of ``arrays``."""
        return {
            root
            for roots in checks.by_nest
            if not roots.isdisjoint(arrays)
            for root in roots
        }

    refused |= _find_changed_checks(checks.read_by_checks, entry)

    # Where the check of an array fails the rules, the array loses its checked
    # tuples, and so do the arrays that its nest also reads.
    # That takes their keys from the others: those are looked at again.
    refused |= with_reads & checks.unchecked
    while True:
        checked = set(found) - refused
        key = [item for root in checked for item in found[root]]
        failed = {
            root
            for root in checked
            if root in checks.stale
            or root in checks.unkeyed
            or not _is_keyed_by_bounds(
                checked, key, checks.inquired.get(root, ())
            )
            or (
                in_loop
                and _has_non_constant_value(analysis, routine, found[root])
            )
        }
        caller_loop_scalars = (
            {
                root
                for root in checked
                if _has_non_constant_value(analysis, routine, found[root])
            }
            if called_in_loop
            else set()
        )
        dropped = failed | (
            with_reads & list_sharing_a_nest(failed | caller_loop_scalars)
        )
        if not dropped:
            break

        refused |= dropped

    # Host code outside the selected routines that changes an index array
    # through a pointer makes no host access.
    # So no write version moves, and the entry keeps the answer of its one
    # check.
    # A read that the kept answer lets the device make may then race a write
    # of another iteration, and give other values than the native program.
    # So the arrays with reads keep checked tuples only where no array or field
    # that any check of the entry reads, and that the entry binds, may be what
    # a pointer is associated with (see ``_Storage.pointed``).
    # The checks of written tuples are not refused for it: a host write through
    # a pointer to what they read leaves their answer kept too.
    kept = [
        item
        for root in sorted(found)
        if root not in refused
        for item in found[root]
    ]
    if any(
        resource in checks.bound
        and _read_storage(resource, entry["resources"]).pointed
        for item in kept
        for resource in item["index_resources"]
    ):
        return [item for item in kept if item["resource"] not in with_reads]
    return kept


def _read_written_name(target: Base) -> str | None:
    """Count a write to cfg%limit against cfg, as condition keys do."""
    if kind_of(target) == "Data_Ref":
        parts = list_reference_parts(target)
        if any(kind_of(part) != "Name" for part in parts):
            return None
        target = parts[0]
    return str(target).lower() if kind_of(target) == "Name" else None


def _read_nest(
    facts: ExportFacts, routine: Routine, checks: _EntryChecks, loop: Base
) -> _Nest:
    """Collect scalar assignments and direct array accesses of a nest."""
    analysis = facts.analysis
    promised = read_promise(loop) is not None
    computed = collect_assigned_names([loop], target=_read_written_name)
    forwarded = _find_forwarded_scalars(analysis, routine, loop, computed)
    set_otherwise = _list_names_set_otherwise(facts, routine, loop)
    arrays_set = _list_arrays_set(loop)

    # The forwarded scalars that a condition may stand for: those that no
    # CALL statement may change after their assignment.
    unchanged = {
        name: assignment
        for name, assignment in forwarded.items()
        if name not in set_otherwise
    }

    accesses: dict[str, _Accesses] = {}
    for reference in walk(loop, Part_Ref):
        binding = _find_numeric_array(analysis, routine, reference)
        if binding is None:
            continue

        item = accesses.setdefault(
            binding.root,
            {
                "name": binding.name,
                "tuples": {},
                "written": set(),
                "passed": set(),
                "references": [],
            },
        )
        text = _write_tuple_text(reference)
        item["tuples"].setdefault(text, []).append(reference)
        item["references"].append(reference)
        if _is_passed_to_call(reference):
            item["passed"].add(text)

    for statement in walk(loop, Assignment_Stmt):
        target = get_assignment_target(statement)
        binding = (
            analysis._find_binding(routine.scope, get_designator(target))
            if kind_of(target) == "Part_Ref"
            else None
        )
        if binding is not None and binding.root in accesses:
            accesses[binding.root]["written"].add(_write_tuple_text(target))

    return _Nest(
        facts=facts,
        routine=routine,
        checks=checks,
        loop=loop,
        promised=promised,
        computed=computed,
        forwarded=forwarded,
        unchanged=unchanged,
        set_otherwise=set_otherwise,
        arrays_set=arrays_set,
        accesses=accesses,
    )


def _expand_forwarded(
    nest: _Nest, nodes: Sequence[Base], reference: Base
) -> tuple[Base, ...] | None:
    """Include values assigned before a reference to scalars it reads."""
    named = {
        str(name).lower() for node in nodes for name in walk(node, Name)
    } & nest.computed
    if any(
        name not in nest.forwarded
        or not _is_after(nest.forwarded[name], reference)
        for name in named
    ):
        return None

    return (
        *nodes,
        *(
            get_assignment_value(assignment)
            for name, assignment in nest.forwarded.items()
            if name in named
        ),
    )


def _collect_direct_references(nest: _Nest) -> None:
    """Collect checked tuples of numeric arrays addressed in the nest."""
    analysis, routine = nest.analysis, nest.routine
    for root, item in nest.accesses.items():
        uses_computed = False
        by_tuple: list[_IndexedTuple] = []
        for text, references in item["tuples"].items():
            reference = references[0]
            subscripts = list_subscripts_of(reference)
            read = _expand_forwarded(nest, subscripts, reference)
            if read is None:
                uses_computed = True
                break
            indexed = _collect_index_resources(analysis, routine, read)
            by_tuple.append(_IndexedTuple(text, references, indexed, read))

        if (
            not any(indexed_tuple.indexed for indexed_tuple in by_tuple)
            and not uses_computed
        ):
            # Subscripts of loop variables only: the ordinary dependence
            # proof decides.
            continue

        if item["passed"] - item["written"]:
            nest.checks.refused.add(root)
            continue

        if not item["written"]:
            nest.checks.unchecked.add(root)
            continue

        if (
            uses_computed
            or not all(indexed_tuple.indexed for indexed_tuple in by_tuple)
            or (nest.promised and set(item["tuples"]) != item["written"])
        ):
            nest.checks.refused.add(root)
            continue

        for text, references, indexed, read in by_tuple:
            read_only = text not in item["written"]
            tuple_conditions = _find_tuple_conditions(
                analysis, routine, references, nest.loop, nest.unchanged
            )
            if tuple_conditions is None:
                nest.checks.refused.add(root)
                continue

            reference = references[0]
            around = _list_enclosing_loops(reference, nest.loop)
            enclosing = [read_do_statement(node) for node in around]
            subscripts = list_subscripts_of(reference)

            # Each checked tuple must name just one element.
            if any(
                kind_of(part) in {"Subscript_Triplet", "Array_Constructor"}
                for part in subscripts
            ):
                nest.checks.refused.add(root)
                continue

            path = _CheckPath(
                loops=[write_text_of(statement) for statement in enclosing],
                guards=tuple_conditions.guards,
                target_root=root,
            )
            _vet(
                nest,
                path,
                read,
                tuple_conditions.conditions,
                around,
                indexed,
                enclosing=enclosing,
                references=references,
            )
            _record_tuple(
                nest,
                path,
                [
                    _substitute_forwarded(part, nest.forwarded)
                    for part in subscripts
                ],
                read_only=read_only,
                ways=tuple_conditions.ways,
            )


def _vet(
    nest: _Nest,
    path: _CheckPath,
    nodes: Sequence[Base],
    conditions: Sequence[Base],
    around: Sequence[Base],
    indexed: set[str],
    *,
    enclosing: Sequence[Base] = (),
    references: Sequence[Base] = (),
) -> None:
    """Key what one tuple or translated caller expression evaluates."""
    analysis, routine = nest.analysis, nest.routine
    read = (*enclosing, *nodes)
    scalars = _list_integer_scalars(analysis, routine, read, around)
    evaluated_conditions: list[Base] = []
    condition_scalars: set[str] = set()
    for condition in conditions:
        before = _list_forwarded_before(
            analysis, routine, nest.unchanged, condition
        )
        evaluated = (
            condition,
            *(
                get_assignment_value(assignment)
                for assignment in before.values()
            ),
        )
        evaluated_conditions.extend(evaluated)
        condition_scalars.update(
            name
            for name in _list_integer_scalars(
                analysis, routine, evaluated, around
            )
            if name.lower() not in before
        )

    # Direct references key all their conditions together with the DOs.
    # A translated condition is itself the expression in nodes and keys
    # only its own index resources and, where known, the target array.
    bounded = indexed.copy()
    if references:
        bounded.update(
            _collect_index_resources(
                analysis, routine, (*enclosing, *evaluated_conditions)
            )
        )
        read = (*read, *evaluated_conditions)
    path.index_resources.update(bounded)
    if indexed:
        path.has_index = True
    if path.target_root is not None:
        bounded.add(path.target_root)
    keys = _write_condition_keys(
        analysis, routine, evaluated_conditions, bounded
    )

    # DO statements use scalars as written, even forwarded ones.
    as_written = _list_integer_scalars(analysis, routine, enclosing, around)
    guarded = {name.lower() for name in (*condition_scalars, *keys.variables)}
    if (
        guarded & (nest.set_otherwise | nest.computed)
        or any(name.lower() in nest.set_otherwise for name in scalars)
        or any(name.lower() in nest.computed for name in as_written)
    ):
        path.stale = True

    passed = _list_passed_elements(
        analysis, routine, read, around, nest.checks.bound, nest.arrays_set
    )
    if (
        passed is None
        or not _reads_only_keyed_values(analysis, routine, read, keys.names)
        or any(
            _is_declared_by_construct(analysis, routine, name)
            for node in (*references, *read)
            for name in walk(node, (Name, Intrinsic_Name))
        )
    ):
        path.unkeyed = True

    path.values.update(
        name for name in scalars if name.lower() not in nest.forwarded
    )
    path.values.update(condition_scalars, keys.values, passed or ())
    path.there.update(keys.there)
    path.inquired.update(
        _collect_inquired_arrays(analysis, routine, read, keys.names)
    )


def _record_tuple(
    nest: _Nest,
    path: _CheckPath,
    indices: list[str],
    *,
    read_only: bool,
    ways: list[list[str]] | None = None,
) -> None:
    """Record a checked tuple once, retaining all nests that use it."""
    checks = nest.checks
    root = path.target_root
    assert root is not None
    if path.stale:
        checks.stale.add(root)
    if path.unkeyed:
        checks.unkeyed.add(root)
    checks.inquired.setdefault(root, set()).update(path.inquired)
    checks.read_by_checks.setdefault(root, set()).update(path.index_resources)
    nest.roots.add(root)

    item: CheckedTuple = {
        "resource": root,
        "array": nest.accesses[root]["name"],
        "loops": path.loops,
        "indices": indices,
        "index_resources": sorted(path.index_resources),
        "values": sorted(path.values),
    }

    # Keep the order of fields in exported records.
    # Helper reads put read_only before guards, direct reads after ways.
    if path.call is not None:
        item["read_only"] = True
    if any(path.guards):
        item["guards"] = path.guards
    if ways:
        item["ways"] = ways
    if read_only:
        checks.with_reads.add(root)
        item.setdefault("read_only", True)
    if path.there:
        item["there"] = list(path.there)
    if path.iterators:
        item["iterators"] = [
            {"name": name, "kind": kind} if kind is not None else {"name": name}
            for name, kind in sorted(path.iterators.items())
        ]

    found = checks.found.setdefault(root, [])
    if item not in found:
        found.append(item)


class _Storage(NamedTuple):
    """
    What tells an array that an entry binds from others: the resources it is
    known by, and its type and kind where its name does not tell its storage.
    """

    # Its own resource, and those of the arrays that it may be or is a part of.
    resources: frozenset[str]

    # Whether it is a dummy argument's or a pointer's array.
    associated: bool

    # Whether a pointer may be associated with it: it has the TARGET or POINTER
    # attribute, or it is a dummy argument's array, whose actual argument may
    # have either.
    pointed: bool

    # Whether it is a dummy argument's array without the POINTER and TARGET
    # attributes (see ``_may_change``).
    unaliased: bool

    # Its type, such as "integer" or "type(point)", and its kind.
    # None where they are not known.
    dtype: str | None
    kind: int | None

    # For a field of the elements of an array of derived type, ``type%field``.
    # None for an array that is no field.
    field: str | None


def _read_storage(resource: str, records: Iterable[ResourceRecord]) -> _Storage:
    """
    Read what tells the array ``resource`` from others, from the records of
    what its entry binds.

    An array without a record may be any.
    """
    record = next(
        (item for item in records if item["resource"] == resource), None
    )
    if record is None:
        return _Storage(
            resources=frozenset({resource}),
            associated=True,
            pointed=True,
            unaliased=False,
            dtype=None,
            kind=None,
            field=None,
        )

    parts = [record["part"]["resource"]] if "part" in record else []
    dummy = resource.startswith("argument::")
    associated = dummy or "pointer" in record["attributes"]
    return _Storage(
        resources=frozenset({resource, *record.get("may_be", ()), *parts}),
        associated=associated,
        pointed=associated or "target" in record["attributes"],
        unaliased=dummy
        and not {"pointer", "target"} & set(record["attributes"]),
        dtype=record["type"],
        kind=record["kind"],
        field=record.get("of"),
    )


def _may_share_storage(first: _Storage, second: _Storage) -> bool:
    """
    Tell whether two arrays that entries bind may be one storage.

    Arrays of modules and routines are told apart by their resources, an
    array and its fields alike. A dummy argument or a pointer is known by its
    name only (see ``may_be_kept``): it may be any array of its type and kind,
    or where it is a field, the same field of any array. One that is no field
    may also be a field of its type and kind.
    """
    if _share_resource(first, second):
        return True

    if not (first.associated or second.associated) or _differ_in_type(
        first, second
    ):
        return False

    if first.field is not None and second.field is not None:
        return first.field == second.field

    # A field is the storage of an array that is no field only where that array
    # is a dummy argument's or a pointer's.
    return any(
        item.field is None and item.associated for item in (first, second)
    )


def _share_resource(first: _Storage, second: _Storage) -> bool:
    """
    Tell whether two arrays are known by one resource, or one is a field of the
    other.
    """
    return any(
        one == other
        or one.startswith(other + "%")
        or other.startswith(one + "%")
        for one in first.resources
        for other in second.resources
    )


def _may_change(written: _Storage, read: _Storage) -> bool:
    """
    Tell whether a write of the nests of an entry may change an array that their
    routine reads.

    It may where the two may be one storage (see ``_may_share_storage``),
    except that a dummy argument's array without the POINTER and TARGET
    attributes is no other name's storage: while the routine runs, Fortran lets
    only the dummy argument change it, and read it once it has changed
    (Fortran 2018, 15.5.2.13).
    """
    if (written.unaliased or read.unaliased) and not _share_resource(
        written, read
    ):
        return False
    return _may_share_storage(written, read)


def _find_changed_checks(
    inputs: Mapping[str, Collection[str]], entry: EntryNestsRecord
) -> set[str]:
    """
    Find the arrays whose check reads what the nests of an entry may write.

    ``inputs`` has the arrays and fields that the check of each array reads, by
    the array, and ``entry`` is the record of the entry.

    An array that the entry does not bind, such as ``counts`` where the entry
    is passed ``counts(1)`` as a value, the nests do not name: they may write
    it only through a part of it that the entry binds, or through a name that
    a pointer may be associated with.
    """
    records = entry["resources"]
    bound = {record["resource"] for record in records}
    written = [
        _read_storage(resource, records)
        for resource in entry["written_resources"]
    ]

    def may_be_written(resource: str) -> bool:
        """Tell whether the nests may write the array or field ``resource``."""
        storage = _read_storage(resource, records)
        if resource in bound:
            return any(_may_change(item, storage) for item in written)

        return any(
            _share_resource(item, storage)
            or (item.pointed and not item.unaliased)
            for item in written
        )

    return {
        root
        for root, resources in inputs.items()
        if any(map(may_be_written, resources))
    }


def _differ_in_type(first: _Storage, second: _Storage) -> bool:
    """
    Tell whether two arrays have elements of different intrinsic types or kinds.

    They do not where the type of either is derived or not known.
    """
    if any(
        item.dtype is None or item.dtype.lower().startswith(("type", "class"))
        for item in (first, second)
    ):
        return False
    return first.dtype != second.dtype or (
        first.kind is not None
        and second.kind is not None
        and first.kind != second.kind
    )


def _list_reach_conditions(
    reference: Base, loop: Base
) -> list[tuple[Base, bool]]:
    """
    List the conditions that decide whether a nest reaches a reference, in the
    order in which the nest tests them.

    They are those of the IF statements and constructs of the nest around the
    reference, each with whether it has to hold or not to. For ``a(i)`` in

        if (mask(i)) then
            b(i) = 0
        else
            a(i) = 0
        end if

    it is ``mask(i)`` with False.
    """
    # The conditions of each IF around the reference, from the innermost out.
    found: list[list[tuple[Base, bool]]] = []
    below = reference
    for above in walk_ancestors(reference):
        kind = kind_of(above)
        if kind == "If_Stmt" and below is not above.items[0]:
            found.append([(above.items[0], True)])
        elif kind == "If_Construct":
            headers = [
                item
                for item in above.content[
                    : find_index_of(above.content, below) + 1
                ]
                if kind_of(item)
                in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}
            ]

            # A reference in a condition is reached where the conditions before
            # it did not hold.
            own = None if below is headers[-1] else headers[-1]
            found.append(
                [
                    *((header.items[0], False) for header in headers[:-1]),
                    *(
                        [(own.items[0], True)]
                        if own is not None and kind_of(own) != "Else_Stmt"
                        else []
                    ),
                ]
            )

        if above is loop:
            break

        below = above
    return [item for conditions in reversed(found) for item in conditions]


def _find_tuple_conditions(
    analysis: SourceEffects,
    routine: Routine,
    references: Sequence[Base],
    loop: Base,
    forwarded: Mapping[str, Base],
) -> _TupleConditions | None:
    """
    Find the conditions under which a nest reaches a subscript tuple.

    They are those of any of the references with the tuple, for the check of
    the tuple in the loops around the first of them. For ``a(idx(j))`` in

        do i = 1, n
            if (i <= m) then
                do j = 1, k
                    if (b(j) > 0) a(idx(j)) = a(idx(j)) + 1

    they are ``i <= m`` in the loop over ``i`` and ``b(j) > 0`` in the one over
    ``j``. ``forwarded`` are the scalars that the nest sets once from values it
    does not change (see ``_find_forwarded_scalars``), and changes no other
    way: the check writes out their values (see ``_write_condition``).

    Each reference is a way to the tuple. A way whose conditions include all of
    another's reaches it in no other iteration, and one without conditions
    in all of them. The conditions that every way starts with are the guards,
    each in its own loop; the rest of each way the check tests in the innermost
    loop.

    Returns None where the check cannot test the conditions as the nest does:
    where a reference stands in other loops than the first, or where the ways
    part before a loop whose DO statement reads index values, which the check
    would then read in iterations that the nest does not.
    """
    loops = _list_enclosing_loops(references[0], loop)
    statements = [write_text_of(read_do_statement(node)) for node in loops]

    # The ways, each as the conditions with their loops that tell it apart.
    ways: list[list[_Guard]] = []
    for reference in references:
        # The loops of the check run the iterations of the first reference
        # only.
        if [
            write_text_of(read_do_statement(node))
            for node in _list_enclosing_loops(reference, loop)
        ] != statements:
            return None

        way: list[_Guard] = []
        for condition, holds in _list_reach_conditions(reference, loop):
            level = len(_list_enclosing_loops(condition, loop)) - 1
            text = _write_condition(analysis, routine, forwarded, condition)
            way.append(
                _Guard(level, text if holds else f".not. ({text})", condition)
            )
        ways.append(way)

    def list_tested(way: Sequence[_Guard]) -> list[tuple[int, str]]:
        """List what a way tests, in its loops."""
        return [(guard.level, guard.text) for guard in way]

    kept = [
        way
        for number, way in enumerate(ways)
        if not any(
            set(list_tested(other)) < set(list_tested(way))
            or (
                set(list_tested(other)) == set(list_tested(way))
                and other_number < number
            )
            for other_number, other in enumerate(ways)
        )
    ]

    # The conditions that every way starts with.
    shared_guards = kept[0][
        : min(
            _count_shared_start(list_tested(kept[0]), list_tested(way))
            for way in kept
        )
    ]
    guards: list[list[str]] = [[] for _ in loops]
    for guard in shared_guards:
        guards[guard.level].append(guard.text)

    rest = [way[len(shared_guards) :] for way in kept if len(kept) > 1]
    if rest:
        # The check runs the loops inside the first part of the ways under the
        # guards alone.
        first = min(guard.level for way in rest for guard in way)
        if _collect_index_resources(
            analysis,
            routine,
            [read_do_statement(node) for node in loops[first + 1 :]],
        ):
            return None

    return _TupleConditions(
        guards,
        [[guard.text for guard in way] for way in rest],
        [
            *(guard.condition for guard in shared_guards),
            *(guard.condition for way in rest for guard in way),
        ],
    )


def _count_shared_start(
    first: Sequence[object], second: Sequence[object]
) -> int:
    """
    Count the items that two sequences start with alike.

    It is 2 for ``[a, b, c]`` and ``[a, b, d]``.
    """
    return next(
        (
            number
            for number, (one, other) in enumerate(
                zip(first, second, strict=False)
            )
            if one != other
        ),
        min(len(first), len(second)),
    )


def _list_enclosing_loops(node: Base, loop: Base) -> list[Base]:
    """
    List the DO constructs of the nest ``loop`` around a node, from the nest's
    own in.
    """
    return [
        item
        for item in chain((node,), walk_ancestors(node))
        if kind_of(item) == DO_CONSTRUCT and _is_inside(item, loop)
    ][::-1]


def _write_condition(
    analysis: SourceEffects,
    routine: Routine,
    forwarded: Mapping[str, Base],
    condition: Base,
) -> str:
    """
    Write a condition of a nest as the check tests it.

    The text has the value of each forwarded integer scalar that the nest set
    before the condition (see ``_list_forwarded_before``).
    """
    return _substitute_forwarded(
        condition,
        _list_forwarded_before(analysis, routine, forwarded, condition),
    )


def _list_forwarded_before(
    analysis: SourceEffects,
    routine: Routine,
    forwarded: Mapping[str, Base],
    condition: Base,
) -> dict[str, Base]:
    """
    List the forwarded integer scalars that a condition reads after the nest
    sets them.

    Each comes with its assignment, as the check writes out its value.
    For ``if (diag(k) > 0)`` after ``k = cells(l)`` it is ``k``, and the check
    tests ``diag(int(cells(l), kind(k))) > 0``.
    """
    others = collect_other_names(condition)
    names = {
        str(name).lower()
        for name in walk(condition, Name)
        if id(name) not in others
    }
    found: dict[str, Base] = {}
    for name, assignment in forwarded.items():
        binding = analysis._find_binding(routine.scope, name)
        if (
            name in names
            and binding is not None
            and binding.dtype == "integer"
            and _is_after(assignment, condition)
        ):
            found[name] = assignment
    return found


def _collect_index_resources(
    analysis: SourceEffects, routine: Routine, parts: Iterable[Base]
) -> set[str]:
    """
    Collect the resources of the arrays and fields that expressions read index
    values from.

    For ``points(i) % left + idx(j)`` they are the field ``left`` of ``points``
    and the array ``idx``.
    """
    found: set[str] = set()
    for part in parts:
        found.update(collect_structure_fields(analysis, routine.scope, part))
        for reference in walk(part, Part_Ref):
            binding = _find_numeric_array(analysis, routine, reference)
            if binding is not None:
                found.add(binding.root)
    return found


def _find_numeric_array(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> Binding | None:
    """
    Find the numeric array whose element or section a ``Part_Ref`` names.

    Returns None for an array of derived type, for the element before a ``%``,
    as ``points(i)`` in ``points(i)%left``, and for a name of no array.
    """
    binding = analysis._find_binding(
        routine.scope, require_part(reference, "Name")
    )
    if (
        binding is None
        or not binding.rank
        or str(binding.dtype).lower().startswith("type")
        or find_parent_begun_by(reference, "Data_Ref") is not None
    ):
        return None
    return binding


def _reads_only_keyed_values(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    keyed: Collection[int],
) -> bool:
    """
    Tell whether a check reads nothing but what its answer is keyed on.

    ``nodes`` are what the check evaluates: its DO statements, the subscripts,
    the values of forwarded scalars and the conditions. They may read integer
    scalars, the variables of the names whose ids ``keyed`` holds (see
    ``_write_condition_keys``), constants, index values (elements of numeric
    arrays and fields of elements) and, through ``SIZE``, ``LBOUND`` and
    ``UBOUND``, the bounds of arrays. Nothing else is keyed: no other REAL or
    LOGICAL scalar, no other component of a scalar structure, no array named
    whole, no function that is no intrinsic one.

    ``points(i)%left + k`` passes with ``k`` an integer scalar, and
    ``points(i)%left + nint(moved)`` does not, with ``moved`` a REAL scalar
    that ``keyed`` does not hold.
    """
    for node in nodes:
        others = collect_other_names(node)
        inquired_names = collect_inquired_arguments(node, ARRAY_INQUIRIES)

        # The ids of the names of the arrays whose elements, or fields of
        # elements, the node reads.
        indexed_names = {
            id(require_part(reference, "Name"))
            for reference in walk(node, Part_Ref)
            if _find_numeric_array(analysis, routine, reference) is not None
            or _is_field_element(analysis, routine, reference)
        }

        for name in walk(node, Name):
            if id(name) in others or id(name) in indexed_names:
                continue

            binding = analysis._find_binding(routine.scope, name)
            if binding is None:
                return False

            if id(name) in keyed:
                continue

            if id(name) in inquired_names and binding.rank:
                continue

            if "parameter" not in binding.attributes and (
                binding.rank or binding.dtype != "integer"
            ):
                return False
    return True


# The integer kinds of the same size as each REAL kind that the key holds by
# its bits.
_BITS_OF_REAL = {4: "c_int32_t", 8: "c_int64_t"}


class _ConditionKeys(NamedTuple):
    """
    What the key of a check holds of the values that its conditions read
    besides integer scalars and index values.
    """

    # As the caller evaluates them, such as ``size(jdx)``.
    values: set[str]

    # The variables whose values those read, in lower case.
    variables: set[str]

    # The ids of the names in the conditions whose values the key holds.
    names: set[int]

    # The inquiries whether the arrays that ``values`` ask the bounds of are
    # there, such as ``allocated(jdx)``, in the order in which they are asked.
    there: dict[str, None]


def _write_scalar_key(binding: Binding, name: str) -> str | None:
    """Write the key of a LOGICAL or REAL condition value in caller terms."""
    if binding.dtype == "logical":
        return f"merge(1_c_int64_t, 0_c_int64_t, {name})"
    if binding.dtype == "real" and binding.kind in _BITS_OF_REAL:
        return f"transfer({name}, 0_{_BITS_OF_REAL[binding.kind]})"
    return None


def _write_condition_keys(
    analysis: SourceEffects,
    routine: Routine,
    conditions: Iterable[Base],
    bounded: Collection[str],
) -> _ConditionKeys:
    """
    Write what the key of a check holds for the values of its conditions.

    Integer scalars and index values the check keys otherwise.
    The key holds:

    - a LOGICAL scalar ``on`` as ``merge(1_c_int64_t, 0_c_int64_t, on)``;
    - a REAL scalar ``level`` of kind 8 as ``transfer(level, 0_c_int64_t)``,
      as equal bits give equal answers, and none of a kind of another size;
    - an INTEGER component of a scalar structure, such as ``cfg%limit``, as it
      is;
    - an inquiry of the bounds of an array, such as ``size(jdx)``, as it is,
      where the key holds the bounds of no resource of ``bounded``, those of
      the arrays and fields whose bounds the key holds otherwise.

    A named constant needs no key.
    An array that may not be there is asked whether it is before its bounds
    (see ``_find_inquired_array``).
    """
    found = _ConditionKeys(set(), set(), set(), {})

    def add(value: str, binding: Binding, name: Base) -> None:
        """Add a value that reads the variable of ``binding`` by ``name``."""
        found.values.add(value)
        found.variables.add(binding.name.lower())
        found.names.add(id(name))

    for condition in conditions:
        others = collect_other_names(condition)
        for name in walk(condition, Name):
            binding = analysis._find_binding(routine.scope, name)
            if (
                id(name) in others
                or binding is None
                or binding.rank
                or "parameter" in binding.attributes
            ):
                continue

            key = _write_scalar_key(binding, binding.name)
            if key is not None:
                add(key, binding, name)

        for reference in walk(condition, Data_Ref):
            component = _find_integer_component(analysis, routine, reference)
            if component is not None:
                add(
                    write_text_of(reference),
                    component,
                    list_reference_parts(reference)[0],
                )

        for reference in walk(condition, Intrinsic_Function_Reference):
            array = _find_inquired_array(analysis, routine, reference)
            if array is not None and not any(
                item == array.root or item.startswith(array.root + "%")
                for item in bounded
            ):
                name = list_actual_arguments(reference)[0]
                add(write_text_of(reference), array, name)
                found.there.update(
                    (f"{EXISTS[flag]}({name})", None)
                    for flag in ("optional", "pointer", "allocatable")
                    if flag in array.attributes
                )
    return found


def _find_integer_component(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> Binding | None:
    """
    Find the scalar structure of an INTEGER scalar component that a
    ``Data_Ref`` names, such as ``cfg`` of ``cfg%limit``.

    Returns None for a component of an array or of what may not be there.
    """
    parts = list_reference_parts(reference)
    if any(kind_of(part) != "Name" for part in parts):
        return None

    structure = analysis._find_binding(routine.scope, parts[0])
    access = find_known_access(analysis, routine.scope, reference)
    if (
        structure is None
        or structure.rank
        or structure.attributes & (ABSENT | {"parameter"})
        or access is None
        or access.binding.rank
        or access.binding.dtype != "integer"
        or access.binding.attributes & ABSENT
    ):
        return None
    return structure


def _find_inquired_array(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> Binding | None:
    """
    Find the array whose bounds an inquiry asks for by its name, such as
    ``jdx`` of ``ubound(jdx, 1)``.

    Its other arguments may read only constants: the key is evaluated before
    the nest sets any variable.
    An array that may not be there, such as an allocatable, is found too: its
    inquiry is evaluated only where it is there, and where it is not, the entry
    leaves the nest to the host.
    Returns None for any other function.
    """
    arguments = list_actual_arguments(reference)
    if (
        get_reference_name(reference) not in ARRAY_INQUIRIES
        or not arguments
        or kind_of(arguments[0]) != "Name"
    ):
        return None

    others = collect_other_names(reference)
    if any(
        id(name) not in others
        and not _is_constant(analysis, routine, str(name))
        for argument in arguments[1:]
        for name in walk(argument, Name)
    ):
        return None

    array = analysis._find_binding(routine.scope, arguments[0])
    if array is None or not array.rank:
        return None
    return array


def _list_passed_elements(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    loops: Sequence[Base],
    bound: Collection[str],
    arrays_set: Collection[str],
) -> list[str] | None:
    """
    List the elements that a check reads of arrays that its entry does not bind.

    The entry is passed each as a value, so no handle of the entry keys it, and
    the key holds its value, in source text. For ``do j = 1, counts(1)``,
    where the entry binds no part of ``counts``, it is ``counts(1)``. A named
    constant needs no key. ``bound`` holds the resources of what the entry
    binds, and ``loops`` are the DO constructs of the check. Returns None
    where no value keys such an element: it is no integer, its subscripts read
    a variable of ``loops``, it is a field, such as ``origin(1) % many``, or
    its array is one of ``arrays_set``, the names of the arrays that the nest
    may set, such as a private array whose element the iteration sets before
    it reads it.
    """
    variables = _list_loop_variables(loops)
    found: list[str] = []
    for node in nodes:
        if any(
            field not in bound
            for field in collect_structure_fields(analysis, routine.scope, node)
        ):
            return None

        for reference in walk(node, Part_Ref):
            binding = _find_numeric_array(analysis, routine, reference)
            if (
                binding is None
                or binding.root in bound
                or "parameter" in binding.attributes
            ):
                continue

            if (
                binding.dtype != "integer"
                or get_reference_name(reference) in arrays_set
                or any(
                    str(name).lower() in variables
                    for name in walk(list_subscripts_of(reference), Name)
                )
            ):
                return None

            found.append(write_text_of(reference))
    return found


def _collect_inquired_arrays(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    keyed: Collection[int],
) -> set[str]:
    """
    Collect the resources of the arrays whose bounds ``nodes`` ask for, through
    ``SIZE``, ``LBOUND`` and ``UBOUND``.

    For ``DO i = 1, SIZE(points)`` it is ``points``.
    The names whose ids ``keyed`` holds are left out: the key holds the value
    of their inquiries.
    """
    found: set[str] = set()
    for node in nodes:
        inquired_names = collect_inquired_arguments(node, ARRAY_INQUIRIES)
        for name in walk(node, Name):
            binding = (
                analysis._find_binding(routine.scope, name)
                if id(name) in inquired_names and id(name) not in keyed
                else None
            )
            if binding is not None and binding.rank:
                found.add(binding.root)
    return found


def _is_declared_by_construct(
    analysis: SourceEffects, routine: Routine, name: Base
) -> bool:
    """
    Tell whether a BLOCK or ASSOCIATE construct around a name declares it, so
    that it means something else there than in the scope of its routine.

    A name whose scope is not known counts as one that a construct declares.
    """
    scope = find_source_scope(analysis, name)
    return scope is None or analysis._find_binding(
        scope, name
    ) is not analysis._find_binding(routine.scope, name)


def _is_constant(analysis: SourceEffects, routine: Routine, name: str) -> bool:
    """Tell whether a name of the routine's scope is a named constant."""
    binding = analysis._find_binding(routine.scope, name)
    return binding is not None and "parameter" in binding.attributes


def _has_non_constant_value(
    analysis: SourceEffects,
    routine: Routine,
    checked_tuples: Iterable[CheckedTuple],
) -> bool:
    """Tell whether any checked tuple reads a scalar that is no constant."""
    return any(
        not _is_constant(analysis, routine, name)
        for item in checked_tuples
        for name in item["values"]
    )


def _is_field_element(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> bool:
    """
    Tell whether a ``Part_Ref`` is the element of an array of derived type whose
    field a ``%`` reads, as ``points(i)`` in ``points(i)%left``.
    """
    field = find_parent_begun_by(reference, "Data_Ref")
    return field is not None and bool(
        collect_structure_fields(analysis, routine.scope, field)
    )


def _is_keyed_by_bounds(
    checked: Iterable[str],
    checked_tuples: Iterable[CheckedTuple],
    arrays: Iterable[str],
) -> bool:
    """
    Tell whether the answer of an entry's check is keyed on the bounds of
    ``arrays``.

    It is keyed on those of the arrays ``checked``, and on those of the arrays
    whose elements, or fields of elements, the ``checked_tuples`` read index
    values from.
    """
    keyed = {
        *checked,
        *(
            resource
            for checked_tuple in checked_tuples
            for resource in checked_tuple["index_resources"]
        ),
    }
    return all(
        any(item == array or item.startswith(array + "%") for item in keyed)
        for array in arrays
    )


def _write_tuple_text(reference: Base) -> str:
    """
    Write the subscript tuple of a reference in lower case, such as ``idx(i)``
    for ``a(idx(i))``.
    """
    return write_text_of(reference.items[1]).lower()


def _is_passed_to_call(reference: Base) -> bool:
    """
    Tell whether a CALL statement passes the element that a reference names as
    it is, as ``call put(v(k))`` and ``call put(x=v(k))`` do.

    ``call put(v(k) + 1)`` passes a value instead.
    """
    argument = find_parent_past(reference, {"Actual_Arg_Spec"})
    return (
        argument is not None
        and kind_of(argument) == "Actual_Arg_Spec_List"
        and find_parent_of_kind(argument, "Call_Stmt") is not None
    )


def _list_names_set_otherwise(
    facts: ExportFacts, routine: Routine, loop: Base
) -> set[str]:
    """
    List the names, in lower case, that a nest may set other than by an
    assignment: the variables of its DO loops, and the variables that its CALL
    statements pass to a dummy argument that may change them.

    For ``call shift(k, idx(i) + 1)`` in ``do i = 1, n``, they are ``i`` and
    ``k``. A dummy argument with INTENT(IN) that is no pointer, or with VALUE,
    changes no variable of the caller (see ``may_change_actual``):
    ``call weigh(k, x)`` with such a dummy for ``k`` sets ``x`` alone. Where the
    routine of a call is not known, nor is which dummy argument a variable is
    for, the variable counts as set.
    """

    def list_changed(call: Base) -> Iterator[str]:
        callee = _find_callee(facts.analysis, routine, call)
        for value in list_writable_actuals(
            facts, callee, list_actual_arguments(call)
        ):
            if (name := _read_written_name(value)) is not None:
                yield name

    return collect_assigned_names(
        [loop], target=None, loops=DO_CONSTRUCT, passed=list_changed
    )


def _find_callee(
    analysis: SourceEffects, routine: Routine, call: Base
) -> Routine | None:
    """
    Find the routine that a CALL statement of ``routine`` calls by its name.

    None where the statement calls through a component, or where its arguments
    do not decide one routine.
    """
    if kind_of(get_designator(call)) != "Name":
        return None

    try:
        return resolve_original_call(
            analysis, find_source_scope(analysis, call, routine.scope), call
        )
    except CompilationError:
        return None


def _list_arrays_set(loop: Base) -> set[str]:
    """
    List the names, in lower case, of the arrays whose elements a nest may set.

    They are those that it assigns an element of, and those that its CALL
    statements pass an element or a section of. For ``idx(1) = k`` and
    ``call shift(jdx(i))``, they are ``idx`` and ``jdx``.
    """
    targets = map(get_assignment_target, walk(loop, Assignment_Stmt))
    found = {
        get_reference_name(target)
        for target in targets
        if kind_of(target) == "Part_Ref"
    }
    for call in walk(loop, Call_Stmt):
        for argument in list_actual_arguments(call):
            value = get_actual_value(argument)
            if kind_of(value) == "Part_Ref":
                found.add(get_reference_name(value))
    return found


def _is_inside(node: Base, loop: Base) -> bool:
    """Tell whether ``node`` is ``loop`` or stands inside it."""
    return node is loop or any(above is loop for above in walk_ancestors(node))


def _list_integer_scalars(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    loops: Sequence[Base],
) -> list[str]:
    """
    List the integer scalars of the routine that ``nodes`` read.

    The variables of ``loops``, which are DO constructs, are left out.
    Returns the names, sorted.
    """
    variables = _list_loop_variables(loops)
    found: set[str] = set()
    for node in nodes:
        for name in walk(node, Name):
            binding = analysis._find_binding(routine.scope, name)
            if (
                binding is not None
                and not binding.rank
                and binding.dtype == "integer"
                and str(name).lower() not in variables
                and not _is_field_name(name)
            ):
                found.add(binding.name)
    return sorted(found)


def _is_field_name(name: Base) -> bool:
    """
    Tell whether a name is the field after a ``%``, as ``left`` in
    ``points(i)%left``.
    """
    reference = find_parent_of_kind(name, "Data_Ref")
    return reference is not None and reference.items[0] is not name


def _list_loop_variables(loops: Iterable[Base]) -> set[str]:
    """
    List the variables, in lower case, of DO constructs: ``i`` for
    ``DO i = 1, n``.
    """
    variables = (find_do_variable(loop) for loop in loops)
    return {variable for variable in variables if variable is not None}


def _find_forwarded_scalars(
    analysis: SourceEffects,
    routine: Routine,
    loop: Base,
    computed: Collection[str],
) -> dict[str, Base]:
    """
    Find the scalars that ``loop`` sets once from values it does not change.

    Such a scalar is ``k`` in:

        do i = 1, n
            k = idx(i)
            a(k) = a(k) + v(i)
        end do

    The assignment stands at the top level of the loop's body or of the body
    of a loop in it, and each scalar maps to its assignment. The values are
    those of loop variables, constants, scalars the loop does not set and
    arrays it does not write, so the scalar is the same function of the
    iteration wherever the body that sets it reads it after the assignment.
    ``computed`` are the scalars that the loop assigns.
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
        for statement in list_loop_body(inner)
    ]

    # The arrays that the loop writes, as resources.
    written: set[str] = set()
    for statement in walk(loop, Assignment_Stmt):
        target = statement.items[0]
        while kind_of(target) in {"Part_Ref", "Data_Ref"}:
            target = target.items[0]

        binding = (
            analysis._find_binding(routine.scope, target)
            if kind_of(target) == "Name"
            else None
        )
        if binding is not None and binding.rank:
            written.add(binding.root)

    # How many assignments of the loop set each scalar.
    counts = Counter(list_assigned_names([loop]))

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

        others = collect_other_names(statement.items[2])
        names = [
            item
            for item in walk(statement.items[2], Name)
            if id(item) not in others
        ]
        values = [analysis._find_binding(routine.scope, item) for item in names]
        if any(str(item).lower() in computed for item in names) or any(
            binding is not None and binding.rank and binding.root in written
            for binding in values
        ):
            continue

        found[name] = statement
    return found


def _is_after(assignment: Base, reference: Base) -> bool:
    """
    Tell whether ``reference`` stands in a statement after ``assignment`` in the
    body of the loop that holds it.
    """
    loop = get_parent(assignment)
    node = next(
        (
            item
            for item in chain((reference,), walk_ancestors(reference))
            if getattr(item, "parent", None) is loop
        ),
        None,
    )
    return node is not None and any(
        item is assignment
        for item in loop.content[: find_index_of(loop.content, node)]
    )


def _substitute_forwarded(part: Base, forwarded: Mapping[str, Base]) -> str:
    """
    Write a subscript with each forwarded scalar as the value it was set to,
    converted as the assignment to an integer scalar converts it.

    Where ``k = idx(i)`` is forwarded, ``k + points(i) % k`` becomes
    ``int(idx(i), kind(k)) + points(i) % k``: a component or a keyword of the
    scalar's name is not the scalar.
    """
    # Whether each name with the spelling of a forwarded scalar is the scalar,
    # in the order of the text.
    others = collect_other_names(part)
    spelled: dict[str, list[bool]] = {name: [] for name in forwarded}
    for name in walk(part, Name):
        if str(name).lower() in spelled:
            spelled[str(name).lower()].append(id(name) not in others)

    def write_value(match: re.Match[str]) -> str:
        """Write the value of the scalar that the match names, if it is one."""
        name = match.group().lower()
        if name not in spelled or not spelled[name].pop(0):
            return match.group()

        value = write_text_of(forwarded[name].items[2])
        return f"int({value}, kind({match.group()}))"

    # A character literal is matched whole, so that no name is found in it.
    names = "|".join(map(re.escape, forwarded))
    return re.sub(
        rf"""(?i)'[^']*'|"[^"]*"|(?<!\w)(?:{names})(?!\w)""",
        write_value,
        write_text_of(part),
    )


# Literal constant expression nodes.
_LITERAL_NODES = frozenset(
    {
        "Int_Literal_Constant",
        "Real_Literal_Constant",
        "Logical_Literal_Constant",
        "Char_Literal_Constant",
    }
)

# Expression nodes whose text needs no extra parentheses when substituted.
_ATOMIC_NODES = _LITERAL_NODES | frozenset(
    {"Name", "Part_Ref", "Data_Ref", "Parenthesis"}
)

# Control constructs inside a helper that prevent translating a read's path.
_UNSUPPORTED_CONSTRUCTS = frozenset(
    {
        "Case_Construct",
        "Where_Construct",
        "Where_Stmt",
        "Forall_Construct",
        "Forall_Stmt",
        "Select_Type_Construct",
    }
)

# Loop-leaving statements inside a helper loop.
_LOOP_EXITS = frozenset({"Exit_Stmt", "Cycle_Stmt"})

# Default integer kind: emitted simply as ``integer``.
_DEFAULT_INTEGER_KIND = 4


class _BoundActual(NamedTuple):
    """An actual argument paired with the frame in which it is evaluated."""

    # None for an omitted OPTIONAL dummy argument.
    node: Base | None

    frame: _HelperFrame


class _LoopIterator(NamedTuple):
    """A generated loop variable for a helper's counted DO loop."""

    # Generated Fortran variable name, such as ``fort_iter_1``.
    name: str

    # Non-default integer kind, or None to emit plain ``integer``.
    kind: int | None


@dataclass(frozen=True)
class _HelperFrame:
    """One helper call entered from a nest, with its bound actuals."""

    routine: Routine

    # By dummy argument name in lower case.
    actuals: Mapping[str, _BoundActual]

    # By helper-local loop variable name in lower case.
    iterators: Mapping[str, _LoopIterator]

    # Helper-local forwarded integer scalar assignments by lower-case name.
    forwarded: Mapping[str, Base]

    # Lower-case names of scalar dummy arguments that the helper may modify.
    modified_scalars: frozenset[str]

    parent: _HelperFrame | None


class _BoundArray(NamedTuple):
    """A helper array resolved to the caller's numeric array."""

    # Resource root of the caller's array.
    root: str

    # Fortran name of the caller's array in the caller's scope.
    name: str

    # Binding of the caller's array.
    binding: Binding

    # Helper dummy binding when accessed through a dummy; None otherwise.
    dummy: Binding | None


def _parenthesize(node: Base, text: str) -> str:
    """Wrap ``text`` in parentheses unless ``node`` is already atomic."""
    if kind_of(node) in _ATOMIC_NODES:
        return text
    return f"({text})"


def _find_caller_name(nest: _Nest, binding: Binding) -> str | None:
    """Find Fortran name of ``binding`` in caller's scope."""
    for name, candidate in nest.routine.scope.bindings.items():
        if candidate.root == binding.root:
            return name
    return nest.checks.spelled.get(binding.root)


def _is_owned_by(binding: Binding, routine: Routine) -> bool:
    """Tell whether ``binding`` is declared locally in ``routine``."""
    return binding.root.startswith(routine.qualified + "::")


def _is_derived_type(binding: Binding) -> bool:
    """Tell whether ``binding`` has a derived or polymorphic type."""
    return str(binding.dtype).lower().startswith(("type", "class"))


def _resolve_array_target(
    reference: Base,
    frame: _HelperFrame,
    nest: _Nest,
) -> _BoundArray | None:
    """
    Resolve ``Part_Ref`` or ``Name`` in ``frame`` to a caller numeric array.
    """
    name_node = (
        require_part(reference, "Name")
        if kind_of(reference) == "Part_Ref"
        else reference
    )
    if kind_of(name_node) != "Name":
        return None

    if (
        kind_of(reference) == "Part_Ref"
        and find_parent_begun_by(reference, "Data_Ref") is not None
    ):
        return None

    binding = nest.analysis._find_binding(frame.routine.scope, name_node)
    if binding is None or not binding.rank or _is_derived_type(binding):
        return None

    if frame.parent is None:
        return _BoundArray(binding.root, binding.name, binding, None)

    name = str(name_node).lower()
    if name in frame.actuals:
        actual = frame.actuals[name]
        if actual.node is None or kind_of(actual.node) != "Name":
            return None

        resolved = _resolve_array_target(actual.node, actual.frame, nest)
        if resolved is None or resolved.binding.rank != binding.rank:
            return None
        return _BoundArray(
            resolved.root, resolved.name, resolved.binding, binding
        )

    if _is_owned_by(binding, frame.routine):
        return None

    caller_name = _find_caller_name(nest, binding)
    if caller_name is None:
        return None
    return _BoundArray(binding.root, caller_name, binding, None)


def _collect_actual_array_roots(
    node: Base,
    frame: _HelperFrame,
    nest: _Nest,
) -> None:
    """Refuse caller numeric arrays referenced inside ``node``."""
    for item in walk(node, (Name, Part_Ref)):
        if (
            kind_of(item) == "Part_Ref"
            and find_parent_begun_by(item, "Data_Ref") is not None
        ):
            continue

        if (
            kind_of(item) == "Name"
            and find_parent_begun_by(item, "Part_Ref") is not None
        ):
            continue

        resolved = _resolve_array_target(item, frame, nest)
        if resolved is not None:
            nest.checks.refused.add(resolved.root)


def _find_helper_forwarded(
    analysis: SourceEffects, helper: Routine, computed: set[str]
) -> dict[str, Base]:
    """
    Find helper-local integer scalars assigned once from unchanged values.

    For ``k = idx; bad = f(k)`` inside a helper, returns ``{"k": k = idx}``.
    """
    assert helper.execution is not None
    forwarded = _find_forwarded_scalars(
        analysis, helper, helper.execution, computed
    )
    return {
        name: assignment
        for name, assignment in forwarded.items()
        if (binding := analysis._find_binding(helper.scope, name)) is not None
        and binding.dtype == "integer"
    }


def _collect_helper_loop_vars(
    helper: Routine,
    next_iterator: Iterator[int],
) -> dict[str, _LoopIterator]:
    """Assign generated **Index check** names to counted helper loops."""
    if helper.execution is None:
        return {}

    iterators: dict[str, _LoopIterator] = {}
    for loop in walk(helper.execution):
        if kind_of(loop) != DO_CONSTRUCT:
            continue

        variable = find_do_variable(loop)
        if variable is None or variable in iterators:
            continue

        binding = helper.scope.bindings.get(variable)
        kind = (
            binding.kind
            if binding is not None
            and binding.kind is not None
            and binding.kind != _DEFAULT_INTEGER_KIND
            else None
        )
        iterators[variable] = _LoopIterator(
            f"{GENERATED}iter_{next(next_iterator)}", kind
        )
    return iterators


def _has_unsupported_enclosure(node: Base, top: Base) -> bool:
    """Tell whether ``node`` sits inside an unsupported helper construct."""
    for above in walk_ancestors(node):
        if above is top:
            break

        kind = kind_of(above)
        if kind in _UNSUPPORTED_CONSTRUCTS:
            return True

        if kind == DO_CONSTRUCT:
            variable = find_do_variable(above)
            if variable is None:
                return True
            if any(
                kind_of(item) in _LOOP_EXITS
                for item in walk(above)
                if _is_inside(item, above)
            ):
                return True
    return False


def _format_lower_bound(
    dummy: Binding,
    dimension: int,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
) -> str | None:
    """
    Compute lower bound expression of ``dummy`` on 1-based ``dimension``.

    Returns None when the bound cannot be translated into caller terms.
    """
    if dimension - 1 >= len(dummy.lower_bound_nodes):
        return "1"

    node = dummy.lower_bound_nodes[dimension - 1]
    try:
        lower = read_helper_lower(frame.routine, node, for_index_check=True)
    except CompilationError:
        return None

    if isinstance(lower, int):
        return str(lower)
    assert node is not None
    return _translate_expr(node, frame, nest, facts, in_condition=False)


def _shift_helper_subscript(
    text: str,
    dummy: Binding | None,
    dimension: int,
    caller_array: _BoundArray,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
) -> str | None:
    """
    Shift a helper subscript onto the caller array's bounds.

    For ``u(k)`` with ``u(-1:)`` passed allocatable ``v``:
    ``(k) - (-1) + lbound(v, 1)``.
    """
    if dummy is None:
        return text

    dummy_lb = _format_lower_bound(dummy, dimension, frame, nest, facts)
    if dummy_lb is None:
        return None

    # Skip shifting only when the caller's lower bound is fixed statically
    # (never for allocatable or pointer arrays) and matches the dummy bound.
    caller_lbs = caller_array.binding.lower_bounds
    caller_shapes = caller_array.binding.shape_nodes
    if (
        not (caller_array.binding.attributes & {"allocatable", "pointer"})
        and dimension - 1 < len(caller_shapes)
        and kind_of(caller_shapes[dimension - 1]) == "Explicit_Shape_Spec"
        and dimension - 1 < len(caller_lbs)
        and caller_lbs[dimension - 1].strip() == dummy_lb.strip()
    ):
        return text

    lb_term = f"({dummy_lb})" if dummy_lb.startswith("-") else dummy_lb
    return f"({text}) - {lb_term} + lbound({caller_array.name}, {dimension})"


def _translate_subscripts(
    reference: Base,
    target: _BoundArray,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
    *,
    in_condition: bool,
) -> list[str] | None:
    """
    Translate and lower-bound-shift all subscripts of ``reference``.
    """
    subscripts: list[str] = []
    for dimension, part in enumerate(list_subscripts_of(reference), 1):
        text = _translate_expr(
            part, frame, nest, facts, in_condition=in_condition
        )
        if text is None:
            return None

        shifted = _shift_helper_subscript(
            text, target.dummy, dimension, target, frame, nest, facts
        )
        if shifted is None:
            return None
        subscripts.append(shifted)
    return subscripts


def _translate_array_ref(
    node: Base,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
    *,
    in_condition: bool,
) -> str | None:
    """
    Translate a numeric array ``Part_Ref`` in ``frame`` into caller terms.

    For ``f(k)`` inside ``near(v, points(i)%left)``:
    ``v((points(i) % left) - 1 + lbound(v, 1))``.
    """
    target = _resolve_array_target(node, frame, nest)
    if target is None:
        return None

    subscripts = _translate_subscripts(
        node, target, frame, nest, facts, in_condition=in_condition
    )
    if subscripts is None:
        return None

    facts.index_resources.add(target.root)
    facts.has_index = True
    return f"{target.name}({', '.join(subscripts)})"


def _translate_inquiry(
    node: Base,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
    *,
    in_condition: bool,
) -> str | None:
    """Translate an intrinsic array inquiry or pure intrinsic call."""
    name = get_reference_name(node)
    arguments = list_actual_arguments(node)
    if name in ARRAY_INQUIRIES:
        if not arguments or kind_of(arguments[0]) != "Name":
            return None

        array_target = _resolve_array_target(arguments[0], frame, nest)
        if array_target is None:
            return None

        # Only SIZE is invariant under assumed-shape lower-bound remapping.
        if array_target.dummy is not None and name != "size":
            return None

        rest: list[str] = []
        for argument in arguments[1:]:
            text = _translate_expr(
                argument, frame, nest, facts, in_condition=False
            )
            if text is None:
                return None
            rest.append(text)

        facts.inquired.add(array_target.root)
        joined = ", ".join((array_target.name, *rest))
        return f"{name}({joined})"

    translated_args: list[str] = []
    for argument in arguments:
        keyword = get_keyword_argument(argument)
        value = get_actual_value(argument)
        text = _translate_expr(
            value, frame, nest, facts, in_condition=in_condition
        )
        if text is None:
            return None
        translated_args.append(
            f"{keyword.name}={text}" if keyword is not None else text
        )
    return f"{name}({', '.join(translated_args)})"


def _translate_expr(
    node: Base,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
    *,
    in_condition: bool,
) -> str | None:
    """
    Translate a helper expression into caller Fortran text.

    For ``k + 1`` with ``k`` bound to ``a + 1``: ``(a + 1) + 1``.
    Records referenced resources, scalars, and iterators in ``facts``.
    Returns None when any subexpression cannot be translated safely.
    """
    if frame.parent is None:
        assert facts.call is not None
        read = _expand_forwarded(nest, (node,), facts.call)
        if read is None:
            return None

        analysis, routine = nest.analysis, nest.routine
        _vet(
            nest,
            facts,
            read,
            (node,) if in_condition else (),
            _list_enclosing_loops(facts.call, nest.loop),
            _collect_index_resources(analysis, routine, read),
        )
        if in_condition:
            return _write_condition(analysis, routine, nest.unchanged, node)
        return _substitute_forwarded(node, nest.forwarded)

    kind = kind_of(node)
    if kind in _LITERAL_NODES:
        return write_text_of(node)

    if kind == "Name":
        name = str(node).lower()
        if name in frame.iterators:
            iterator = frame.iterators[name]
            facts.iterators[iterator.name] = iterator.kind
            return iterator.name

        if name in frame.forwarded and _is_after(frame.forwarded[name], node):
            assignment = frame.forwarded[name]
            binding = nest.analysis._find_binding(frame.routine.scope, name)
            if binding is None or binding.dtype != "integer":
                return None

            rhs = _translate_expr(
                get_assignment_value(assignment),
                frame,
                nest,
                facts,
                in_condition=False,
            )
            if rhs is None:
                return None

            if binding.kind is not None:
                return f"int({rhs}, {binding.kind})"
            return f"int({rhs})"

        if name in frame.actuals:
            if name in frame.modified_scalars:
                return None

            actual = frame.actuals[name]
            if actual.node is None:
                return None

            text = _translate_expr(
                actual.node,
                actual.frame,
                nest,
                facts,
                in_condition=in_condition,
            )
            if text is None:
                return None
            return _parenthesize(actual.node, text)

        binding = nest.analysis._find_binding(frame.routine.scope, node)
        if binding is None:
            return None

        if "parameter" in binding.attributes:
            caller_name = _find_caller_name(nest, binding)
            if caller_name is not None:
                return caller_name
            try:
                return str(frame.routine.scope.evaluate_constant(node))
            except CompilationError:
                return None

        if _is_owned_by(binding, frame.routine) or binding.rank:
            return None

        caller_name = _find_caller_name(nest, binding)
        if caller_name is None:
            return None

        lowered = caller_name.lower()
        if lowered in nest.computed or lowered in nest.set_otherwise:
            facts.stale = True

        if binding.dtype == "integer":
            facts.values.add(caller_name)
            return caller_name

        if in_condition:
            key = _write_scalar_key(binding, caller_name)
            if key is not None:
                facts.values.add(key)
                return caller_name

        facts.unkeyed = True
        return caller_name

    if kind == "Parenthesis":
        inner = list_children(node)
        if len(inner) != 1:
            return None
        text = _translate_expr(
            inner[0], frame, nest, facts, in_condition=in_condition
        )
        return None if text is None else f"({text})"

    if kind == "Part_Ref":
        return _translate_array_ref(
            node, frame, nest, facts, in_condition=in_condition
        )

    if kind == "Intrinsic_Function_Reference":
        return _translate_inquiry(
            node, frame, nest, facts, in_condition=in_condition
        )

    if kind not in {
        "Level_2_Unary_Expr",
        "Level_2_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Level_4_Expr",
        "And_Operand",
        "Or_Operand",
        "Equiv_Operand",
        "Level_5_Expr",
    }:
        return None

    operands: list[str] = []
    for operand in list_operands(node):
        text = _translate_expr(
            operand, frame, nest, facts, in_condition=in_condition
        )
        if text is None:
            return None
        operands.append(text)
    operator = get_operator(node)
    if len(operands) == 1:
        return f"{operator} {operands[0]}"
    return f"{operands[0]} {operator} {operands[1]}"


def _translate_do_statement(
    loop_node: Base,
    frame: _HelperFrame,
    nest: _Nest,
    facts: _CheckPath,
) -> str | None:
    """
    Translate a counted helper DO statement into caller terms.

    For ``do j = 1, n`` with ``j`` mapped to ``fort_iter_1``:
    ``DO fort_iter_1 = 1, n``.
    """
    if frame.parent is None:
        return write_text_of(read_do_statement(loop_node))

    counter = find_do_counter(loop_node)
    if counter is None or counter.name not in frame.iterators:
        return None

    iterator = frame.iterators[counter.name]
    facts.iterators[iterator.name] = iterator.kind
    translated_bounds: list[str] = []
    for bound in counter.limits:
        text = _translate_expr(bound, frame, nest, facts, in_condition=False)
        if text is None:
            return None
        translated_bounds.append(text)
    return f"DO {iterator.name} = {', '.join(translated_bounds)}"


def _translate_path(
    target_node: Base,
    frame: _HelperFrame,
    body: Base,
    prefix: _CheckPath,
    nest: _Nest,
    target_root: str | None = None,
) -> _CheckPath | None:
    """Extend the caller path through enclosing loops and guards."""
    path = prefix.branch(target_root)
    if frame.parent is None:
        path.call = target_node

    for loop in _list_enclosing_loops(target_node, body):
        text = _translate_do_statement(loop, frame, nest, path)
        if text is None:
            return None
        path.loops.append(text)
        path.guards.append([])

    for condition, holds in _list_reach_conditions(target_node, body):
        level = (
            len(prefix.loops) + len(_list_enclosing_loops(condition, body)) - 1
        )
        text = _translate_expr(condition, frame, nest, path, in_condition=True)
        if text is None:
            return None
        path.guards[level].append(text if holds else f".not. ({text})")
    return path


def _build_helper_frame(
    call: Base,
    caller_frame: _HelperFrame,
    nest: _Nest,
    visiting: Collection[str],
) -> _HelperFrame | None:
    """
    Resolve ``call`` in ``caller_frame`` and build a child ``_HelperFrame``.

    Refuses caller numeric arrays passed as non-``Name`` or rank-mismatched
    actual arguments to array dummies.
    Returns None when ``call`` is not a followable pure helper call.
    """
    helper, actuals = resolve_helper_actuals(
        nest.analysis,
        caller_frame.routine,
        call,
        allow_omitted_optional=True,
    )
    if (
        helper is None
        or helper.execution is None
        or not is_pure(nest.analysis, helper)
        or helper.qualified in visiting
        or len(visiting) >= nest.analysis.depth_limit
    ):
        return None

    bound_actuals: dict[str, _BoundActual] = {}
    for dummy_name, actual in zip(helper.arguments, actuals, strict=True):
        bound_actuals[dummy_name] = _BoundActual(actual, caller_frame)
        dummy = helper.scope.bindings.get(dummy_name)
        if dummy is None or not dummy.rank or actual is None:
            continue

        if kind_of(actual) != "Name":
            _collect_actual_array_roots(actual, caller_frame, nest)
        else:
            resolved = _resolve_array_target(actual, caller_frame, nest)
            if resolved is not None and resolved.binding.rank != dummy.rank:
                nest.checks.refused.add(resolved.root)

    computed = collect_assigned_names([helper.execution])
    modified = computed | _list_names_set_otherwise(
        nest.facts, helper, helper.execution
    )
    return _HelperFrame(
        routine=helper,
        actuals=bound_actuals,
        iterators=_collect_helper_loop_vars(helper, nest.checks.next_iterator),
        forwarded=_find_helper_forwarded(nest.analysis, helper, computed),
        modified_scalars=frozenset(modified.intersection(helper.arguments)),
        parent=caller_frame,
    )


def _refuse_module_arrays(
    routine: Routine,
    nest: _Nest,
    seen: set[str],
) -> None:
    """Refuse caller numeric module arrays read anywhere in ``routine``."""
    if routine.execution is None or routine.qualified in seen:
        return
    seen.add(routine.qualified)

    for name in walk(routine.execution, Name):
        binding = nest.analysis._find_binding(routine.scope, name)
        if (
            binding is not None
            and binding.rank
            and not _is_derived_type(binding)
            and not _is_owned_by(binding, routine)
            and binding.root in nest.accesses
        ):
            nest.checks.refused.add(binding.root)

    for node in walk(routine.execution):
        if not is_named_call(node):
            continue

        callee = find_helper_of(nest.analysis, routine, get_designator(node))
        if callee is not None:
            _refuse_module_arrays(callee, nest, seen)


def _refuse_call_arrays(
    call: Base,
    frame: _HelperFrame,
    nest: _Nest,
) -> None:
    """Refuse caller numeric arrays reachable through ``call``."""
    for argument in list_actual_arguments(call):
        _collect_actual_array_roots(get_actual_value(argument), frame, nest)

    designator = get_designator(call)
    if kind_of(designator) in FUNCTION_NAMES:
        helper = find_helper_of(nest.analysis, frame.routine, designator)
        if helper is not None:
            _refuse_module_arrays(helper, nest, set())


def _record_helper_writes(
    frame: _HelperFrame,
    nest: _Nest,
) -> None:
    """Refuse any caller numeric array that ``frame.routine`` writes to."""
    execution = frame.routine.execution
    if execution is None:
        return

    for statement in walk(execution, Assignment_Stmt):
        target = get_assignment_target(statement)
        if kind_of(target) in {"Part_Ref", "Name"}:
            resolved = _resolve_array_target(target, frame, nest)
            if resolved is not None:
                nest.checks.refused.add(resolved.root)

    for call in walk(execution, Call_Stmt):
        callee = _find_callee(nest.analysis, frame.routine, call)
        for value in list_writable_actuals(
            nest.facts, callee, list_actual_arguments(call)
        ):
            if kind_of(value) not in {"Name", "Part_Ref"}:
                continue

            resolved = _resolve_array_target(value, frame, nest)
            if resolved is not None:
                nest.checks.refused.add(resolved.root)


def _record_helper_reference(
    reference: Base,
    frame: _HelperFrame,
    body: Base,
    prefix: _CheckPath,
    has_return: bool,
    nest: _Nest,
) -> None:
    """Translate one helper array read and record its checked tuple."""
    target = _resolve_array_target(reference, frame, nest)
    if target is None:
        return

    # Skip array accesses inside assignment targets (handled as writes).
    parent = find_parent_of_kind(reference, "Assignment_Stmt")
    if parent is not None and get_assignment_target(parent) is reference:
        return

    if has_return or _has_unsupported_enclosure(reference, body):
        nest.checks.refused.add(target.root)
        return

    facts = _translate_path(reference, frame, body, prefix, nest, target.root)
    if facts is None:
        nest.checks.refused.add(target.root)
        return

    subscripts = _translate_subscripts(
        reference, target, frame, nest, facts, in_condition=False
    )
    if subscripts is None:
        nest.checks.refused.add(target.root)
        return

    if (
        target.root not in nest.accesses
        or not nest.accesses[target.root]["written"]
    ):
        if facts.has_index:
            nest.checks.unchecked.add(target.root)
        return

    if nest.promised or not facts.has_index:
        nest.checks.refused.add(target.root)
        return

    _record_tuple(nest, facts, subscripts, read_only=True)


def _collect_helper_reads(nest: _Nest) -> None:
    """
    Follow pure helper calls inside ``nest.loop`` and record checked tuples
    for numeric array reads found inside them.
    """
    root_frame = _HelperFrame(
        nest.routine, {}, {}, nest.forwarded, frozenset(), None
    )

    def scan_body(
        frame: _HelperFrame,
        body: Base,
        visiting: tuple[str, ...],
        prefix: _CheckPath,
    ) -> None:
        selectors = find_component_selectors(body, include_first=False)
        has_return = frame.parent is not None and bool(
            list(walk(body, Return_Stmt))
        )

        if frame.parent is not None:
            _record_helper_writes(frame, nest)

            for reference in walk(body, Part_Ref):
                if id(reference) in selectors or _is_inside_call_designator(
                    reference
                ):
                    continue
                _record_helper_reference(
                    reference,
                    frame,
                    body,
                    prefix,
                    has_return,
                    nest,
                )

        for node in walk(body):
            if id(node) in selectors or not is_named_call(node):
                continue

            designator = get_designator(node)
            if find_helper_of(nest.analysis, frame.routine, designator) is None:
                continue

            if has_return or _has_unsupported_enclosure(node, body):
                _refuse_call_arrays(node, frame, nest)
                continue

            try:
                child_frame = _build_helper_frame(node, frame, nest, visiting)
            except CompilationError:
                child_frame = None

            if child_frame is None:
                _refuse_call_arrays(node, frame, nest)
                continue

            assert child_frame.routine.execution is not None
            next_prefix = _translate_path(node, frame, body, prefix, nest)
            if next_prefix is None:
                _refuse_call_arrays(node, frame, nest)
                continue

            scan_body(
                child_frame,
                child_frame.routine.execution,
                (*visiting, child_frame.routine.qualified),
                next_prefix,
            )

    scan_body(root_frame, nest.loop, (), _CheckPath())


def _is_inside_call_designator(reference: Base) -> bool:
    """Tell whether ``reference`` is the callee designator itself."""
    parent = get_parent(reference)
    return (
        kind_of(parent) in HELPER_CALLS and get_designator(parent) is reference
    )
