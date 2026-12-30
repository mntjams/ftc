"""
Put calls to compiled resident entries back into the source they came from.

The application has one residency domain, the object ``resident`` of the
runtime's module ``fort_resident_application``, which says whether it is
active. Each compiled entry replaces its source span with a block that binds
the arrays to the domain and calls the entry while the domain is active, and
runs the original statements otherwise, with the **Host access** they would
have as host code. A span the compiler rejected stays native, with that host
access, unless the caller supplies its own text; where nothing is known of
what it touches, the domain publishes its device values first. The local names
of a generated block start with ``fort``. This module infers no effects and
grants no activation: both stay with the caller.
"""

from __future__ import annotations

import json
import re
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from textwrap import dedent, indent
from typing import Any, NamedTuple

from compiler.frontend.kinds import ISO_C_BINDING_NAMES
from compiler.resident.editing import read_code, separate_statements
from compiler.scopes.resident_records import list_field_names
from compiler.scopes.resident_syntax import (
    CONSTRUCT_HEADERS,
    DO_STATEMENT,
    GENERATED,
    HOST_C_IMPORTS,
    HOST_RUNTIME_IMPORT,
)

# What stands in a generated block for the statements it replaces.
ORIGINAL = "@ORIGINAL@"

# What stands in a generated block for the action of a one-line IF.
ACTION = "@ACTION@"

# The names of a block that calls an entry.
# This one names the entry.
_RUN = GENERATED + "device_run"

# Whether the device runs the statements.
_RESIDENT = GENERATED + "resident"

# The entry's answer.
_STATUS = GENERATED + "status"

# Whether index values name each element once, as the last check that was made
# found.
_DISTINCT = GENERATED + "distinct"

# The state in which the answer of ``_DISTINCT`` was found.
_CHECKED = GENERATED + "checked"

# The answer of the check that a call makes, kept in ``_DISTINCT`` once the
# check is made.
_ANSWER = GENERATED + "answer"

# Whether a mask could not be had, and the status of its allocation.
_UNCHECKED = GENERATED + "unchecked"
_MASK_STATUS = GENERATED + "mask_status"

# The bytes of a mask, counted before it is allocated, and the axis they are
# counted to.
_MASK_BYTES = GENERATED + "mask_bytes"
_AXIS = GENERATED + "axis"

# The most bytes that a mask may take: as many as an integer(c_size_t) counts.
# Below that, the status of its ALLOCATE says whether the host has them.
_MASK_LIMIT = "huge(0_c_size_t)"

# The names of what a block declares for one dummy argument of the entry or
# for one checked array, before the argument's name or the array's number.
# This one is the handle of an array.
_HANDLE = GENERATED + "handle_"

# The element that stands for an array that is not there.
_NONE = GENERATED + "none_"

# The lower bounds that go with that element.
_LOW = GENERATED + "low_"

# Whether the array has an element.
_SOME = GENERATED + "some_"

# The mask of the elements that index values name.
_SEEN = GENERATED + "seen_"

# The number of the iteration that the check of an array also read through
# index values is at.
_COUNT = GENERATED + "count"

# Where the numbers of each group of loops of that check start, before the
# array's number.
_STARTS = GENERATED + "starts_"

# Whether the iteration of a check reaches a tuple on one of its ways.
_REACHED = GENERATED + "reached"

# The names of a block around host statements.
# This one says whether the domain is asked.
_HOST = GENERATED + "host"

# The subscripts of a table, before the number of the axis.
_TABLE_AXIS = GENERATED + "t"

# What the block that calls an entry imports from the runtime, beside all of
# ISO_C_BINDING.
_RUNTIME_IMPORTS = (HOST_RUNTIME_IMPORT, "resident_require")

# The intrinsic functions that the block calls.
BLOCK_INTRINSICS = (
    "allocated",
    "any",
    "associated",
    "huge",
    "int",
    "is_contiguous",
    "lbound",
    "logical",
    "max",
    "shape",
    "size",
    "storage_size",
    "ubound",
)

# The names that the block declares or imports as they are.
_BLOCK_NAMES = frozenset(
    {
        *_RUNTIME_IMPORTS,
        *ISO_C_BINDING_NAMES,
        _RUN,
        _RESIDENT,
        _STATUS,
        _DISTINCT,
        _CHECKED,
        _ANSWER,
        _UNCHECKED,
        _MASK_STATUS,
        _MASK_BYTES,
        _AXIS,
        _COUNT,
        _REACHED,
    }
)

# How its other names begin: those with a number or the name of an array, and
# the constants of the runtime.
# The variables of loops in an **Index check** are ``fort_iter_1`` and so on.
_BLOCK_PREFIXES = (
    GENERATED + "iter_",
    _HANDLE,
    _NONE,
    _LOW,
    _SOME,
    _SEEN,
    _STARTS,
    _HOST,
    GENERATED + "scope_",
)

# The bits of a byte, for the size of an element of derived type.
_BYTE = 8

# The ways host statements use an array, each of which includes those before it.
_ACCESSES = ("read", "write", "release")

# The kinds of host statements that open a construct: their access goes before
# it.
_OPENING = frozenset({"group", DO_STATEMENT, *CONSTRUCT_HEADERS})

# The file that says which sources were written in place of which.
EDITS_FILE = "source-edits.json"


class _Kind(NamedTuple):
    """How arrays of one type and kind reach the domain."""

    # The method of the domain that binds such an array.
    bind: str

    # One element of such an array, as the block that calls the entry declares
    # it.
    element: str

    # What the domain is told of a field of such a type in the elements of an
    # array of derived type.
    field: str


# How arrays reach the domain, by their type and kind.
# A default LOGICAL array is kept as the words it is stored in, and a field of
# it as INTEGER words.
_KINDS = {
    ("real", 8): _Kind("bind_real64", "real(c_double)", "FORT_SCOPE_REAL64"),
    ("real", 4): _Kind("bind_real32", "real(c_float)", "FORT_SCOPE_REAL32"),
    ("integer", 4): _Kind(
        "bind_integer32", "integer(c_int)", "FORT_SCOPE_INTEGER32"
    ),
    ("logical", 4): _Kind(
        "bind_logical32", "logical(c_int)", "FORT_SCOPE_INTEGER32"
    ),
}


# Domain functions that accept an array as their first argument.
ARRAY_BINDINGS = frozenset({"bind", *(kind.bind for kind in _KINDS.values())})


def _read_identity(path: Path) -> dict[str, str]:
    """
    Read what identifies a file: its resolved path and the hash of its bytes.
    """
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def _require_kind(binding: Mapping[str, Any], what: str) -> _Kind:
    """
    Find how the domain takes a bound array, by its type and kind.

    Raises a ``ValueError`` for a type and kind that the domain does not take;
    ``what`` says in its message what was to be bound, an array or a field.
    """
    kind = _KINDS.get((binding["type"], binding["kind"]))
    if kind is None:
        raise ValueError(f"Unsupported resident {what} ABI: " + str(binding))
    return kind


def write_has_elements(array: str) -> str:
    """
    Write the test that an array has an element, such as
    ``size(a,kind=c_size_t) > 0``.

    The elements are counted in a wide kind: a default INTEGER counts 2**31 of
    them as fewer than none, and 2**32 as none.
    """
    return f"size({array},kind=c_size_t) > 0"


def write_observe_field(
    domain: str, objects: str, member: str, rank: int = 1
) -> str:
    """
    Write the statement that has ``domain`` bring the field ``member`` of the
    elements of ``objects`` up to date on the host, where ``objects`` has an
    element (see ``write_has_elements``).

    It passes the address of the field of the first element and the count of
    elements: ``c_loc(p(lbound(p, 1))%x)`` and ``size(p,kind=c_size_t)`` for
    the field ``x`` of ``p``.
    """
    indices = ", ".join(
        f"lbound({objects}, {axis})" for axis in range(1, rank + 1)
    )
    first = f"c_loc({objects}({indices})%{member})"
    count = f"size({objects},kind=c_size_t)"
    return (
        f"if ({write_has_elements(objects)}) "
        f"call {domain}%observe_field({first}, {count})"
    )


def _write_mask_allocation(
    seen: str, checked_tuple: Mapping[str, Any]
) -> list[str]:
    """
    Write the allocation of a check's mask, with the bounds of the checked
    tuple's array, where its bytes stay within ``_MASK_LIMIT``.

    The bytes are counted in integer(c_size_t), axis by axis, and the count
    stops before it would pass the limit, so it cannot overflow.
    A mask past the limit leaves a status that is not 0, as a failed ALLOCATE
    does. For ``q(cell(i))``, with ``s``, ``b`` and ``k`` short for
    ``fort_mask_status``, ``fort_mask_bytes`` and ``fort_axis``:

        s = 0
        b = storage_size(fort_seen_1, c_size_t) / 8
        do k = 1, 1
          if (b > huge(0_c_size_t) / max(1_c_size_t, size(q, k, c_size_t))) then
            s = 1
            exit
          endif
          b = b * size(q, k, c_size_t)
        end do
        if (s == 0) allocate(fort_seen_1(lbound(q,1):ubound(q,1)), stat=s)
    """
    array, rank = checked_tuple["array"], len(checked_tuple["indices"])
    bounds = ",".join(
        f"lbound({array},{axis}):ubound({array},{axis})"
        for axis in range(1, rank + 1)
    )
    extent = f"size({array}, {_AXIS}, c_size_t)"
    allocation = dedent(f"""\
        {_MASK_STATUS} = 0
        {_MASK_BYTES} = storage_size({seen}, c_size_t) / 8
        do {_AXIS} = 1, {rank}
          if ({_MASK_BYTES} > {_MASK_LIMIT} / max(1_c_size_t, {extent})) then
            {_MASK_STATUS} = 1
            exit
          endif
          {_MASK_BYTES} = {_MASK_BYTES} * {extent}
        end do
        if ({_MASK_STATUS} == 0) allocate({seen}({bounds}), stat={_MASK_STATUS})""")
    return allocation.split("\n")


def _write_with_mask(
    seen: str, checked_tuple: Mapping[str, Any], lines: Sequence[str]
) -> list[str]:
    """
    Write a check's ``lines`` for where its mask can be had.

    Where it cannot, the ``unchecked`` flag says so instead, and the call runs
    the original statements on the host:

        <the mask's allocation>
        if (fort_mask_status /= 0) then
          fort_unchecked = .true.
        else
          <lines>
        endif
    """
    return [
        *_write_mask_allocation(seen, checked_tuple),
        f"if ({_MASK_STATUS} /= 0) then",
        f"  {_UNCHECKED} = .true.",
        "else",
        *("  " + line for line in lines),
        "endif",
    ]


def _write_mask_element(seen: str, checked_tuple: Mapping[str, Any]) -> str:
    """
    Write the element of a check's mask that a checked tuple names, such as
    ``fort_seen_1(cell(i))``.
    """
    return f"{seen}({', '.join(checked_tuple['indices'])})"


def _write_tuple_check(
    checked_tuple: Mapping[str, Any],
    counting: Sequence[str],
    branches: Sequence[str],
    *,
    count_level: int | None = None,
) -> list[str]:
    """
    Write the loops around one subscript tuple of a check, with the test that
    the tuple names an element of the array and the ``branches`` after it.

    ``counting`` stands first in loop ``count_level`` (the innermost loop by
    default). Only the iterations that reach the tuple are checked: each
    condition of its ``guards`` is tested in its own loop, inside the one
    before, and where the nest reaches the tuple on several ``ways``,
    ``reached`` says whether those of one held. For ``q(cell(j))`` in
    ``DO i = 1, n`` and ``DO j = 1, m`` under ``i <= k``:

        DO i = 1, n
        if (i <= k) then
        DO j = 1, m
        if (any([cell(j)] < lbound(q)) .or. any([cell(j)] > ubound(q))) then
          fort_answer = .false.
        <branches>
        endif
        END DO
        endif
        END DO
    """
    array, loops = checked_tuple["array"], checked_tuple["loops"]
    guards = _read_guards(checked_tuple)
    ways = checked_tuple.get("ways", [])
    tuple_text = "[" + ", ".join(checked_tuple["indices"]) + "]"
    test = dedent(f"""\
        if (any({tuple_text} < lbound({array})) .or. any({tuple_text} > ubound({array}))) then
          {_ANSWER} = .false.""").split("\n")

    target = len(loops) - 1 if count_level is None else count_level
    lines: list[str] = []
    for level, loop in enumerate(loops):
        lines.append(loop)
        if level == target:
            lines += counting
        lines += [f"if ({condition}) then" for condition in guards[level]]

    if ways:
        lines.append(f"{_REACHED} = .false.")
        for way in ways:
            lines += [f"if ({condition}) then" for condition in way]
            lines.append(f"{_REACHED} = .true.")
            lines += ["endif"] * len(way)
        lines.append(f"if ({_REACHED}) then")

    lines += [*test, *branches, "endif"]
    if ways:
        lines.append("endif")

    for level in reversed(range(len(loops))):
        lines += ["endif"] * len(guards[level])
        lines.append("END DO")
    return lines


def _read_guards(checked_tuple: Mapping[str, Any]) -> list[list[str]]:
    """
    Read the ``guards`` of a tuple's check, with no conditions on its loops
    where it has none.
    """
    return checked_tuple.get("guards", [[] for _ in checked_tuple["loops"]])


def _list_loops_and_guards(
    checked_tuple: Mapping[str, Any], depth: int | None = None
) -> tuple[str, ...]:
    """
    List what decides which iterations of a check's loop at ``depth`` run.

    They are the first ``depth`` loops (all of them by default), with the
    conditions of its ``guards`` between them.
    """
    loops = checked_tuple["loops"][:depth]
    guards = _read_guards(checked_tuple)
    return tuple(
        line
        for level, loop in enumerate(loops)
        for line in (loop, *(guards[level] if level < len(loops) - 1 else ()))
    )


def _write_write_only_index_check(
    checked_tuples: Sequence[Mapping[str, Any]], number: int
) -> list[str]:
    """
    Write the **Index check** that the subscript tuples of one array name each
    element once.

    The Fortran clears the ``answer`` flag where two tuples name one element,
    or where a tuple is outside the array. ``checked_tuples`` are all those of
    the array: its tuples are marked in one mask, so an element that two of
    them name, in any nests, is found too. ``number`` tells the mask of this
    array from the masks of the others.

    For the array ``q`` that a nest writes as ``q(cell(i))`` in the loop
    ``DO i = 1, n``, where the mask can be had:

        fort_seen_1 = .false.
        DO i = 1, n
        if (any([cell(i)] < lbound(q)) .or. any([cell(i)] > ubound(q))) then
          fort_answer = .false.
        else if (fort_seen_1(cell(i))) then
          fort_answer = .false.
        else
          fort_seen_1(cell(i)) = .true.
        endif
        END DO
        deallocate(fort_seen_1)
    """
    seen = f"{_SEEN}{number}"
    lines = [f"{seen} = .false."]
    for checked_tuple in checked_tuples:
        element = _write_mask_element(seen, checked_tuple)
        lines += _write_tuple_check(
            checked_tuple,
            (),
            dedent(f"""\
                else if ({element}) then
                  {_ANSWER} = .false.
                else
                  {element} = .true.""").split("\n"),
        )
    lines.append(f"deallocate({seen})")
    return _write_with_mask(seen, checked_tuples[0], lines)


class _SplitCheckedTuples(NamedTuple):
    """The checked tuples of one array, split into those of writes and reads."""

    # Those of the tuples that write the array, by the loops around them and
    # the conditions between those (see ``_list_loops_and_guards``), in the
    # order of the checked tuples.
    writes: dict[tuple[str, ...], list[Mapping[str, Any]]]

    # Those of the tuples that only read it.
    reads: list[Mapping[str, Any]]


def _split_checked_tuples(
    checked_tuples: Sequence[Mapping[str, Any]],
) -> _SplitCheckedTuples:
    """
    Split the checked tuples of one array into those of its writes and its
    reads.
    """
    split = _SplitCheckedTuples(writes={}, reads=[])
    for checked_tuple in checked_tuples:
        if checked_tuple.get("read_only"):
            split.reads.append(checked_tuple)
        else:
            split.writes.setdefault(
                _list_loops_and_guards(checked_tuple), []
            ).append(checked_tuple)
    return split


def _write_numbered_index_check(
    split: _SplitCheckedTuples, number: int
) -> list[str]:
    """
    Write the **Index check** that the tuples an array is written through name
    each element once, and that those it is only read through name no element
    that another iteration writes.

    The mask holds the number of the iteration that writes each element.
    The iterations of the loops around a tuple are counted from a start of those
    loops' own, so that the read and the write of one iteration have one number.
    A read of the element that its own iteration writes keeps to the order of
    the iteration's statements; a read of one that another iteration writes
    clears ``answer``.
    Loops with other conditions between them (see ``_list_loops_and_guards``)
    run other iterations, which are counted apart.
    A read in loops inside a write's loops is numbered by the deepest enclosing
    write loops around it, so that a read of the element its own outer iteration
    writes stays allowed.
    A read in loops that no write stands in may meet no write at all.
    ``split`` has at least one read.

    For ``q(cell(i)) = q(left(i))`` in ``DO i = 1, n``, where the mask can be
    had:

        fort_seen_1 = 0
        fort_count = 0
        fort_starts_1(1) = fort_count
        fort_count = fort_starts_1(1)
        DO i = 1, n
        fort_count = fort_count + 1
        if (any([cell(i)] < lbound(q)) .or. any([cell(i)] > ubound(q))) then
          fort_answer = .false.
        else if (fort_seen_1(cell(i)) /= 0) then
          fort_answer = .false.
        else
          fort_seen_1(cell(i)) = fort_count
        endif
        END DO
        fort_count = fort_starts_1(1)
        DO i = 1, n
        fort_count = fort_count + 1
        if (any([left(i)] < lbound(q)) .or. any([left(i)] > ubound(q))) then
          fort_answer = .false.
        else if (fort_seen_1(left(i)) /= 0 .and. &
                 fort_seen_1(left(i)) /= fort_count) then
          fort_answer = .false.
        endif
        END DO
        deallocate(fort_seen_1)
    """
    seen, starts = f"{_SEEN}{number}", f"{_STARTS}{number}"
    counting = [f"{_COUNT} = {_COUNT} + 1"]
    lines = [f"{seen} = 0", f"{_COUNT} = 0"]

    places: dict[tuple[str, ...], int] = {}
    for place, (loops_and_guards, writes) in enumerate(split.writes.items(), 1):
        places[loops_and_guards] = place
        lines.append(f"{starts}({place}) = {_COUNT}")
        for checked_tuple in writes:
            element = _write_mask_element(seen, checked_tuple)
            lines.append(f"{_COUNT} = {starts}({place})")
            lines += _write_tuple_check(
                checked_tuple,
                counting,
                dedent(f"""\
                    else if ({element} /= 0) then
                      {_ANSWER} = .false.
                    else
                      {element} = {_COUNT}""").split("\n"),
            )

    for checked_tuple in split.reads:
        element = _write_mask_element(seen, checked_tuple)
        enclosing_write = next(
            (
                (places[prefix], depth - 1)
                for depth in range(len(checked_tuple["loops"]), 0, -1)
                if (prefix := _list_loops_and_guards(checked_tuple, depth))
                in places
            ),
            None,
        )
        by_another_iteration = ""
        if enclosing_write is not None:
            place, count_level = enclosing_write
            lines.append(f"{_COUNT} = {starts}({place})")
            by_another_iteration = f" .and. {element} /= {_COUNT}"
            tuple_counting: Sequence[str] = counting
        else:
            count_level = None
            tuple_counting = ()
        lines += _write_tuple_check(
            checked_tuple,
            tuple_counting,
            dedent(f"""\
                else if ({element} /= 0{by_another_iteration}) then
                  {_ANSWER} = .false.""").split("\n"),
            count_level=count_level,
        )
    lines.append(f"deallocate({seen})")
    return _write_with_mask(seen, split.reads[0], lines)


class _StandIns(NamedTuple):
    """
    The arrays of an entry for which one element of the block's own stands where
    they are not there.
    """

    # The resources of the arrays that may not be allocated.
    unallocated: set[str]

    # The resources of the arrays that may have no element.
    empty: set[str]

    # By resource of either: the name of the entry's dummy argument for the
    # array.
    names: dict[str, str]


def _find_stand_ins(
    entry_nests: Mapping[str, Any],
    entry: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
    written: Collection[str],
) -> _StandIns:
    """
    Find the arrays that the nests only read and that need not be there when
    the nests run.

    An allocatable array that the nests only read may not be allocated when
    they run: a program that is right reads no element of it then. One
    element stands for the array, so that the entry can be called. The same
    holds of an array without an element that the nests read only under
    conditions, such as a field that the configuration at hand does not
    carry, as long as the entry makes no value of its extents (its
    ``sized``): the stand-in has one element where the array has none.
    """
    readable = [
        dummy
        for dummy in entry_nests["parameters"]
        if dummy["rank"]
        and dummy["lower_bound_dimension"] is None
        and dummy["resource"] not in written
        and "part" not in bindings[dummy["resource"]]
        and "element_field"
        not in bindings[dummy["resource"]].get("attributes", ())
        and (
            bindings[dummy["resource"]]["type"],
            bindings[dummy["resource"]]["kind"],
        )
        in _KINDS
    ]
    sized = set(entry.get("sized", ()))
    unallocated = {
        dummy["resource"]
        for dummy in readable
        if "allocatable" in bindings[dummy["resource"]].get("attributes", ())
    }
    empty = {
        dummy["resource"]
        for dummy in readable
        if bindings[dummy["resource"]].get("conditional")
        and dummy["name"].lower() not in sized
        and not {"pointer", "optional"}
        & set(bindings[dummy["resource"]].get("attributes", ()))
    }
    return _StandIns(
        unallocated,
        empty,
        {
            dummy["resource"]: dummy["name"]
            for dummy in readable
            if dummy["resource"] in unallocated | empty
        },
    )


def hides_in_entry_block(name: str) -> bool:
    """
    Tell whether the block that calls an entry means something else by a name
    of the routine, such as ``resident``, ``c_short`` or ``fort_handle_a``.
    """
    name = name.lower()
    return (
        name in _BLOCK_NAMES
        or name.startswith(_BLOCK_PREFIXES)
        or re.fullmatch(_TABLE_AXIS + r"\d+", name) is not None
    )


def _write_in_range(subscript: str, array: str, axis: int) -> str:
    """Write the condition that a dimension of an array has a subscript."""
    return (
        f"({subscript}) >= lbound({array},{axis}) .and. "
        f"({subscript}) <= ubound({array},{axis})"
    )


class _Named(NamedTuple):
    """How a block names what a dummy argument of the entry stands for."""

    # The variable or the array, as the nests name it; of a field, the array of
    # derived type.
    owner: str

    # The whole name, with the components after the owner.
    name: str

    # Whether it is a field of the elements of an array of derived type.
    element: bool

    # Whether it is such a field and a vector.
    vector: bool

    # The field in the first element of the array, such as
    # ``cells(lbound(cells,1))%flux``: where the values of a field start.
    # Empty for what is no such field.
    first: str

    # Rank of the array of derived type that holds the field.
    # Zero for what is no such field.
    owner_rank: int = 0


@dataclass
class _Bound:
    """
    What the block that calls an entry passes for each dummy argument, and how
    it binds the arrays.
    """

    entry_nests: Mapping[str, Any]

    # The records of the entry nests' resources, by resource.
    bindings: Mapping[str, Mapping[str, Any]]

    # The resources that the entry nests write.
    written: Collection[str]

    stand_ins: _StandIns

    # By dummy argument of the entry: the actual argument.
    actual: dict[str, str] = field(default_factory=dict)

    # The statements that bind the arrays.
    registration: list[str] = field(default_factory=list)

    # The handles that those statements set.
    handles: list[str] = field(default_factory=list)

    # The handles of the arrays that must still be kept once all are bound.
    plain: list[str] = field(default_factory=list)

    # The handles by resource.
    by_resource: dict[str, str] = field(default_factory=dict)

    # The kinds of fields that the block names.
    kinds: set[str] = field(default_factory=set)

    # The declarations of what stands for arrays that are not there.
    declared_stand_ins: list[str] = field(default_factory=list)

    # What must hold before the arrays are bound, each asked only when the one
    # before it holds: the array of which a part is bound has that part, and
    # the element that holds an **Owned array** is there, with the array if
    # the nests write it.
    must_hold: list[str] = field(default_factory=list)

    # The statements that forget what is kept for an array that is gone, where
    # one of these arrays may stand now.
    forgetting: list[str] = field(default_factory=list)

    def add(self, dummy: Mapping[str, Any]) -> None:
        """
        Take one dummy argument of the entry: say what is passed for it, and
        bind it if it is an array.
        """
        binding = self.bindings[dummy["resource"]]
        dimension = dummy["lower_bound_dimension"]
        if "part" in binding:
            self.bind_part(dummy, binding)
            return

        named = self._resolve_name(dummy, binding)
        if dimension is not None:
            self.actual[dummy["name"]] = self._write_lower_bound(
                dummy, named, dimension
            )
        elif dummy["rank"] and named.element:
            self.bind_field(dummy, binding, named)
        elif dummy["rank"]:
            self.bind_array(dummy, binding, named)
        elif binding["type"] == "logical" and binding["kind"] != 1:
            # The entry takes LOGICAL values of the C kind.
            self.actual[dummy["name"]] = f"logical({named.name}, c_bool)"
        else:
            self.actual[dummy["name"]] = named.name

    def _resolve_name(
        self, dummy: Mapping[str, Any], binding: Mapping[str, Any]
    ) -> _Named:
        """
        Find how the nests name what a dummy argument stands for.

        A USE may have renamed the array, and its own name may be another's
        here. A field's array of derived type is all that stands before the
        field: an array, or the list of one element of a table.
        """
        spelled = self.entry_nests.get("spelled", {})
        declared = binding["name"]
        element = "element_field" in binding.get("attributes", ())
        cut = (
            (lambda text: text.rsplit("%", 1)[0])
            if element
            else (lambda text: text.split("%", 1)[0])
        )
        root, head = cut(dummy["resource"]), cut(declared)
        owner = spelled.get(root, head)
        if (
            root not in spelled
            and "(" in root
            and root.split("(", 1)[0] in spelled
            and "(" in head
        ):
            # An element that comes as a value, or a list, of an array that has
            # another name here.
            owner = spelled[root.split("(", 1)[0]] + head[head.index("(") :]

        name = owner + declared[len(head) :]
        vector = element and "vector_field" in binding.get("attributes", ())
        owner_rank = (binding["rank"] - (1 if vector else 0)) if element else 0
        indices = ",".join(
            f"lbound({owner},{axis})" for axis in range(1, owner_rank + 1)
        )
        first = (
            f"{owner}({indices})%{name.rsplit('%', 1)[1]}" if element else ""
        )

        # A vector field of the elements has its own axis ahead of the
        # elements'.
        return _Named(owner, name, element, vector, first, owner_rank)

    def _write_lower_bound(
        self, dummy: Mapping[str, Any], named: _Named, dimension: int
    ) -> str:
        """
        Write the lower bound of a dimension of an array, as the block finds it.
        """
        if named.vector:
            return (
                f"lbound({named.first},1)"
                if dimension == 1
                else f"lbound({named.owner},{dimension - 1})"
            )

        if dummy["resource"] in self.stand_ins.names:
            return (
                f"{_LOW}{self.stand_ins.names[dummy['resource']]}({dimension})"
            )

        # A field of the elements has the bounds of their array; an array that
        # is a component, its own.
        return f"lbound({named.owner if named.element else named.name},{dimension})"

    def _add_handle(self, dummy: Mapping[str, Any]) -> str:
        """
        Add the handle of a dummy argument's array, which is passed for the
        dummy argument.
        """
        handle = f"{_HANDLE}{dummy['name']}"
        self.actual[dummy["name"]] = handle
        self.by_resource[dummy["resource"]] = handle
        self.handles.append(handle)
        return handle

    def _forget_vanished(
        self, array: str, *, may_be_unallocated: bool = False
    ) -> None:
        guard = f"if (allocated({array})) " if may_be_unallocated else ""
        self.forgetting.append(
            f"        {guard}call resident%forget_vanished( &\n"
            f"          resident%held({array}))"
        )

    def bind_part(
        self, dummy: Mapping[str, Any], binding: Mapping[str, Any]
    ) -> None:
        """
        Bind a part of an array: ``array(:, :, subscript)`` with the array's own
        lower bounds.
        """
        array, subscript, rank = (
            binding["part"]["array"],
            binding["part"]["subscript"],
            binding["rank"],
        )
        if dummy["lower_bound_dimension"] is not None:
            self.actual[dummy["name"]] = (
                f"lbound({array},{dummy['lower_bound_dimension']})"
            )
            return

        method = _require_kind(binding, "array").bind
        handle = self._add_handle(dummy)
        self.plain.append(handle)
        section = f"{array}({':,' * rank}{subscript})"
        self._forget_vanished(section)
        bounds = ", ".join(
            f"lbound({array},{axis})" for axis in range(1, rank + 1)
        )
        origin = (
            f"{self.entry_nests['routine']}::{section.lower().replace(' ', '')}"
        )
        self.registration.append(f"""\
        {handle}=resident%{method}({section}, &
          [{bounds}],.true., &
          origin='{origin}',tolerant=.true.)""")
        self.must_hold += (
            [f"allocated({array})"] if binding["part"]["allocatable"] else []
        ) + [_write_in_range(subscript, array, rank + 1)]

    def bind_field(
        self,
        dummy: Mapping[str, Any],
        binding: Mapping[str, Any],
        named: _Named,
    ) -> None:
        """
        Bind a field of the elements of an array of derived type, through the
        domain's copy of it.
        """
        handle = self._add_handle(dummy)
        self.forgetting.append("        call resident%forget_vanished()")
        origin = self.entry_nests["routine"] + "::" + binding["name"]
        kind = _require_kind(binding, "field").field
        self.kinds.add(kind)
        owner = named.owner
        written = ".true." if dummy["resource"] in self.written else ".false."

        # A vector field also tells its own extent.
        extent = (
            f", &\n          extent=size({named.first},kind=c_size_t)"
            if named.vector
            else ""
        )
        extents = (
            f", &\n          extents=shape({owner},kind=c_size_t)"
            if named.owner_rank > 1
            else ""
        )
        self.registration.append(f"""\
        {handle}=resident%bind_field(c_loc({named.first}), &
          int(storage_size({owner})/{_BYTE},c_size_t),size({owner},kind=c_size_t),{kind}, &
          {written},origin='{origin}'{extent}{extents})""")
        if any("may_be" in item for item in self.bindings.values()):
            # A list may be a part of an array whose field another dummy
            # argument binds, or the other way round: binding the one makes the
            # domain forget the other.
            self.plain.append(handle)

    def bind_array(
        self,
        dummy: Mapping[str, Any],
        binding: Mapping[str, Any],
        named: _Named,
    ) -> None:
        """
        Bind an array of a name of its own, or one that an object holds, where
        it stands.
        """
        handle = self._add_handle(dummy)
        origin = self.entry_nests["routine"] + "::" + binding["name"]
        kind = _require_kind(binding, "array")
        name, resource = named.name, dummy["resource"]
        if "owner" in binding:
            table = named.owner.split("(", 1)[0]
            if binding["owner"]["allocatable"]:
                self.must_hold.append(f"allocated({table})")
            self.must_hold += [
                _write_in_range(subscript, table, axis)
                for axis, subscript in enumerate(
                    binding["owner"]["subscripts"], 1
                )
            ]

            # An array that is only read may have a stand-in instead.
            if resource not in self.stand_ins.names:
                self.must_hold.append(f"allocated({name})")

        bind = (
            f"{handle}=resident%{kind.bind}({name},lbound({name}),.true., &\n"
            f"          origin='{origin}',tolerant=.true.)"
        )
        self._forget_vanished(
            name, may_be_unallocated=resource in self.stand_ins.unallocated
        )
        if resource in self.stand_ins.names:
            rank = binding["rank"]
            none, low = (
                f"{_NONE}{dummy['name']}",
                f"{_LOW}{dummy['name']}",
            )
            value = ".false." if binding["type"] == "logical" else "0"
            self.declared_stand_ins += [
                f"      {kind.element}, save, target :: {none}({','.join('1' * rank)}) = {value}",
                f"      integer :: {low}({rank})",
            ]
            unallocated = resource in self.stand_ins.unallocated
            if unallocated and resource in self.stand_ins.empty:
                some = f"{_SOME}{dummy['name']}"
                self.declared_stand_ins.append(f"      logical :: {some}")
                there = f"""\
        {some} = allocated({name})
        if ({some}) {some} = {write_has_elements(name)}
        if ({some}) then"""
            else:
                there = (
                    f"        if (allocated({name})) then"
                    if unallocated
                    else f"        if ({write_has_elements(name)}) then"
                )
            self.registration += [
                there,
                f"""\
          {low} = lbound({name})
          {bind}
        else
          {low} = 1
          {handle}=resident%{kind.bind}({none},{low},.true., &
            origin='{origin}',tolerant=.true.)
        endif""",
            ]
        else:
            self.registration.append("        " + bind)

        self.plain.append(handle)


def _write_call(
    entry_nests: Mapping[str, Any],
    entry: Mapping[str, Any],
    actual: Mapping[str, str],
) -> list[str]:
    """
    Write the call of the entry, with what follows it where the device ran the
    statements.

    An entry that was compiled for some values of its scalars only (its
    ``conditions``) says whether it was called with others: it declines.
    """
    arguments = ["resident%context", "FORT_SCOPE_GPU"] + [
        actual[name] for name in entry["argument_order"][2:]
    ]
    passed = ", &\n          ".join(arguments)

    # The statements run on the device; DO variables that are read afterwards
    # get their final values here.
    after = [
        "        " + line for line in entry_nests.get("final_iterators", ())
    ]
    if entry.get("conditions"):
        return [
            f"""\
        {_STATUS} = {_RUN}( &
          {passed})
        {_RESIDENT} = {_STATUS} /= FORT_SCOPE_DECLINED
        if ({_RESIDENT}) then
          call resident_require({_STATUS})""",
            *("  " + line for line in after),
            "        endif",
        ]

    return [
        f"        call resident_require({_RUN}( &",
        f"          {passed}))",
        *after,
    ]


def _write_residency_conditions(
    entry_nests: Mapping[str, Any], active: str, must_hold: Iterable[str]
) -> list[str]:
    """
    Write what must hold for the device to run the statements, besides the
    bindings.

    Each condition is asked while all before it hold.
    """
    structures = entry_nests.get("structures", ())

    # An empty array of derived type has no element whose fields could be bound.
    code = [
        f"      {_RESIDENT} = {active}"
        + "".join(
            f" .and. {write_has_elements(item['name'])}"
            for item in structures
            if not item.get("exists")
        )
    ]
    for item in structures:
        # Nor has one that is not there, and one whose elements stand apart is
        # not what a binding takes it for.
        # Each is asked only when the one before it holds.
        if item.get("exists"):
            code += [
                f"      if ({_RESIDENT}) {_RESIDENT} = {item['exists']}({item['name']})",
                f"      if ({_RESIDENT}) {_RESIDENT} = {write_has_elements(item['name'])}",
            ]
        if item.get("apart"):
            code.append(
                f"      if ({_RESIDENT}) {_RESIDENT} = is_contiguous({item['name']})"
            )

    code += [
        f"      if ({_RESIDENT}) {_RESIDENT} = {condition}"
        for condition in must_hold
    ]

    # The entry holds no branch that only the host can run: where the condition
    # of one holds, the original statements run.
    code += [
        f"      if ({_RESIDENT}) {_RESIDENT} = .not. ({condition})"
        for condition in entry_nests.get("unless", ())
    ]
    return code


def _list_checked_values(checks: Sequence[Mapping[str, Any]]) -> list[str]:
    """
    List what the answer of the check depends on besides the index arrays, as
    expressions the caller can evaluate.

    The loops of a check visit as many tuples as their bounds say, the
    subscripts may read scalars, and a tuple is in range by the bounds of
    the array written: a later call with other values has to check again.
    """
    values: dict[str, None] = {}
    for check in checks:
        values.update((name, None) for name in check.get("values", ()))
        for axis in range(1, len(check["indices"]) + 1):
            values[f"lbound({check['array']}, {axis})"] = None
            values[f"ubound({check['array']}, {axis})"] = None
    return list(values)


class _IndexCheckBlock(NamedTuple):
    """
    The **Index check** of index values: what the block declares for it, and
    its statements.
    """

    declarations: list[str]
    code: list[str]


def _write_index_check_block(
    checks: Sequence[Mapping[str, Any]], by_resource: Mapping[str, str]
) -> _IndexCheckBlock:
    """
    Write the **Index check** of the arrays that the entry writes or reads
    through index values, made again only where what it read may have changed.

    The answer holds while the **Write version** of the bound index arrays
    stays. With none bound, any host access may have been a write to them.
    ``by_resource`` holds the handles of the bound arrays.
    """
    if not checks:
        return _IndexCheckBlock([], [])

    # One mask per array written through index values, shared by all its
    # subscript tuples.
    checked_arrays: dict[str, list[Mapping[str, Any]]] = {}
    for check in checks:
        checked_arrays.setdefault(check["resource"], []).append(check)

    indices = sorted(
        {
            by_resource[root]
            for check in checks
            for root in check["index_resources"]
            if root in by_resource
        }
    )
    values = _list_checked_values(checks)

    # An array that is also read through index values has a mask of numbers.
    numbered = {
        number: split
        for number, group in enumerate(checked_arrays.values(), 1)
        if (split := _split_checked_tuples(group)).reads
    }

    # Loop variables declared for loops inside helpers.
    iterators: dict[str, int | None] = {}
    for check in checks:
        for iterator in check.get("iterators", ()):
            iterators.setdefault(iterator["name"], iterator.get("kind"))

    declarations = [
        f"      logical, save :: {_DISTINCT} = .false.",
        f"      integer(c_int64_t), save :: {_CHECKED}({2 + len(indices) + len(values)}) = -1_c_int64_t",
        *(
            f"      {'integer' if number in numbered else 'logical'}, allocatable :: {_SEEN}{number}({','.join(':' * len(group[0]['indices']))})"
            for number, group in enumerate(checked_arrays.values(), 1)
        ),
        *([f"      integer :: {_COUNT}"] if numbered else []),
        *(
            f"      integer({kind}) :: {name}"
            if kind is not None
            else f"      integer :: {name}"
            for name, kind in iterators.items()
        ),
        *(
            [f"      logical :: {_REACHED}"]
            if any(check.get("ways") for check in checks)
            else []
        ),
        *(
            f"      integer :: {_STARTS}{number}({len(split.writes)})"
            for number, split in numbered.items()
        ),
        f"      logical :: {_ANSWER}, {_UNCHECKED}",
        f"      integer :: {_MASK_STATUS}, {_AXIS}",
        f"      integer(c_size_t) :: {_MASK_BYTES}",
    ]
    since = (
        "resident%written([" + ", ".join(indices) + "])"
        if indices
        else "resident%stamp"
    )
    check_key = ", ".join(
        [
            "resident%generation",
            since,
            *indices,
            *(f"int({value}, c_int64_t)" for value in values),
        ]
    )

    # An array whose bounds the key holds may not be there: then the original
    # statements run.
    there = dict.fromkeys(
        inquiry for check in checks for inquiry in check.get("there", ())
    )
    code = [
        *(
            f"      if ({_RESIDENT}) {_RESIDENT} = {inquiry}"
            for inquiry in there
        ),
        f"      if ({_RESIDENT}) then",
        f"        if (any({_CHECKED} /= [{check_key}])) then",
    ]
    if indices:
        code.append(
            "          call resident%observe([" + ", ".join(indices) + "])"
        )
    code += [
        f"          {_ANSWER} = .true.",
        f"          {_UNCHECKED} = .false.",
    ]
    for number, group in enumerate(checked_arrays.values(), 1):
        lines = (
            _write_numbered_index_check(numbered[number], number)
            if number in numbered
            else _write_write_only_index_check(group, number)
        )
        code += ["          " + line for line in lines]

    # A check that was not made leaves the answer kept and the state it was
    # found in as they were.
    # A later call in this state makes the check again.
    code.append(f"""\
          if ({_UNCHECKED}) then
            {_RESIDENT} = .false.
          else
            {_DISTINCT} = {_ANSWER}
            {_CHECKED} = [{check_key}]
          endif
        endif
        if ({_RESIDENT}) {_RESIDENT} = {_DISTINCT}
      endif""")
    return _IndexCheckBlock(declarations, code)


def write_entry_call_block(
    entry_nests: Mapping[str, Any],
    entry: Mapping[str, Any],
    kept: Collection[str] = (),
    *,
    tracks_vanishing: bool = False,
) -> str:
    """
    Write the block that replaces one compiled span.

    ``@ORIGINAL@`` marks the native statements. For a nest of the routine
    ``reach::twice`` that writes the dummy argument ``a``, with the entry in the
    module ``fort_twice``:

            block
              use, intrinsic :: iso_c_binding
              use fort_scoped_memory, only: FORT_SCOPE_GPU
              use fort_resident_application, only: resident, resident_require
              use fort_twice, only: fort_device_run => run
              integer(c_int64_t) :: fort_handle_a
              logical :: fort_resident
              fort_resident = resident%active
              if (fort_resident) then
                fort_handle_a=resident%bind_real64(a,lbound(a),.true., &
                  origin='reach::twice::a',tolerant=.true.)
                fort_resident = resident%kept([fort_handle_a])
              endif
              if (fort_resident) then
                call resident_require(fort_device_run( &
                  resident%context, &
                  FORT_SCOPE_GPU, &
                  fort_handle_a, &
                  lbound(a,1)))
              else
        @ORIGINAL@
              endif
            end block

    A field of an array of derived type is bound through the domain's copy of
    it. A resource that stands for a part of an array (its ``part``) is bound
    as ``array(:, :, subscript)`` with the array's own lower bounds, where the
    array is allocated and has that part. An **Owned array** such as
    ``phi(l)%arr`` is bound where ``phi`` is allocated and has the element,
    and where the array itself is allocated if the nests write it.

    One element of the block's own stands for an array that the nests only
    read and that is not there: one that is not allocated, or one without an
    element that the nests name only under conditions (``conditional``) and
    whose extents the entry makes no value of (the entry's ``sized``).

    The original statements run in place of the entry:

    - where the entry writes through index values and the subscript tuples of
      such an array do not name every element at most once, across all its
      nests, which the block checks first, once per publication;
    - where that check cannot have its mask, which has an element for each
      element of the array;
    - where an entry that was compiled for some values of its scalars only
      (its ``conditions``) says that it was called with others;
    - where an array cannot be kept as it is bound here: an array is bound by
      the address of its first element and its extents, so an empty array, a
      strided section and a part of an array that is kept as a whole get no
      handle;
    - where a condition of the entry nests' ``unless`` holds: the nests have a
      branch for it that the entry was made without;
    - where one of its ``runtime_guards`` does not hold: the nests are not of
      the shape the entry was compiled for (a tile step that is not positive,
      sections whose extents differ);
    - where an array of which a part is bound is not allocated or does not
      have that part;
    - where the element that holds an **Owned array** is not there, or where
      the nests write the array and it is not allocated.

    They run with the **Host access** they need as host code that stays on
    the host (the entry nests' ``fallback``, as the audit judges it; ``kept``
    holds the resources entries bind): the arrays they read come up to date and
    those they change are taken by the host, and nothing else moves.

    With ``tracks_vanishing``, an entry marks the arrays that Fortran may free
    where no Host access stands (their ``vanishes``), and one over an **Owned
    array** first forgets what is kept of such arrays at the addresses that it
    is about to bind.
    """
    bindings = {
        binding["resource"]: binding for binding in entry_nests["resources"]
    }
    written = set(entry_nests.get("written_resources", ()))
    bound = _Bound(
        entry_nests,
        bindings,
        written,
        _find_stand_ins(entry_nests, entry, bindings, written),
    )
    for dummy in entry_nests["parameters"]:
        bound.add(dummy)

    registration = bound.registration
    if tracks_vanishing:
        vanishing = [
            handle
            for resource, handle in bound.by_resource.items()
            if bindings[resource].get("vanishes")
        ]
        if any("owner" in binding for binding in bindings.values()):
            registration = list(dict.fromkeys(bound.forgetting)) + registration
        elif vanishing:
            registration.append(
                "        call resident%mark_vanishing([ &\n          "
                + ", &\n          ".join(vanishing)
                + "])"
            )
    if entry_nests.get("observed"):
        # The call reads elements of these arrays on the host.
        # Should entries keep one on the device, its values come back first.
        registration.insert(
            0,
            "        call resident%observe(["
            + ", ".join(
                f"resident%held({name})" for name in entry_nests["observed"]
            )
            + "])",
        )

    conditional = bool(entry.get("conditions"))
    call = _write_call(entry_nests, entry, bound.actual)
    index_check = _write_index_check_block(
        entry_nests.get("checked_tuples", ()), bound.by_resource
    )

    # Where no nest of the entry has an iteration, the original statements have
    # nothing to do either.
    active = "resident%active" + (
        f" .and. ({entry_nests['runs']})" if entry_nests.get("runs") else ""
    )

    constants = ", ".join(
        [
            "FORT_SCOPE_GPU",
            *(["FORT_SCOPE_DECLINED"] if conditional else []),
            *sorted(bound.kinds),
        ]
    )
    code = [
        f"""\
    block
      use, intrinsic :: iso_c_binding
      use fort_scoped_memory, only: {constants}
      use fort_resident_application, only: {", ".join(_RUNTIME_IMPORTS)}
      use {entry["fortran_module"]}, only: {_RUN} => run""",
        # Variables of the modules of routines that the nests call, which have
        # no name here.
        *(
            f"      use {module}, only: {alias} => {name}"
            for module, name, alias in entry_nests.get("imports", ())
        ),
        *(
            ["      integer(c_int64_t) :: " + ",".join(bound.handles)]
            if bound.handles
            else []
        ),
        *bound.declared_stand_ins,
        f"      logical :: {_RESIDENT}",
        *([f"      integer(c_int) :: {_STATUS}"] if conditional else []),
        *index_check.declarations,
        *_write_residency_conditions(entry_nests, active, bound.must_hold),
        # Where the shape of the nests is not what the entry was compiled for,
        # the original statements run.
        *(
            f"      if ({_RESIDENT}) {_RESIDENT} = {guard}"
            for guard in entry_nests["runtime_guards"]
        ),
        f"      if ({_RESIDENT}) then",
        *registration,
    ]

    if bound.plain:
        # An array that cannot be kept as it is bound here (it is empty, or a
        # strided section) has no handle, and one that shares its memory with
        # another of these arrays is no longer kept once the other is bound: the
        # statements stay with the host.
        code.append(
            f"        {_RESIDENT} = resident%kept(["
            + ", ".join(bound.plain)
            + "])"
        )

    code += [
        "      endif",
        *index_check.code,
        f"      if ({_RESIDENT}) then",
        *call,
        # An entry that declines leaves everything as it was, for the original
        # statements.
        *(
            ["      endif", f"      if (.not. {_RESIDENT}) then"]
            if conditional
            else ["      else"]
        ),
        *_write_fallback(entry_nests.get("fallback"), kept, active),
        ORIGINAL,
        "      endif",
        "    end block",
    ]
    return "\n".join(code) + "\n"


def _write_fallback(
    code: Mapping[str, Any] | None, bound: Collection[str], active: str
) -> list[str]:
    """
    Write what the original statements of an entry need where the device does
    not run them.

    That is what they would need as host code that stays on the host
    (``code``, as the audit judges it; see ``write_host_access_block``).

    The arrays come before the statements: those they read up to date,
    those they change taken by the host. Where entries run in their calls,
    the stay on the device ends; where what they reach is not all known, or
    is not known at all, every value comes back.
    """
    margin = "        "
    if code is None or "arrays" not in code or code.get("publish"):
        return [f"{margin}if ({active}) call resident%publish()"]

    if code.get("leave"):
        return [f"{margin}if ({active}) call resident%end_epoch()"]

    arrays = [item for item in code["arrays"] if may_hold_kept(item, bound)]
    through = code.get("through", ())
    if not arrays and not through:
        return []

    if not _is_precise(code, arrays, bound):
        return [f"{margin}if ({active}) call resident%publish()"]

    return _write_precise_block(
        arrays, _group_touched(arrays), through, margin, active, True, bound
    )


def _write_callback_guard(
    margin: str, callback: str, targets: Sequence[str]
) -> list[str]:
    """Leave before an unknown callback can re-enter and read stale data."""
    matches = " .or. &\n                ".join(
        f"associated(fort_callback, {target})" for target in targets
    )
    block = dedent(f"""\
        block
          use fort_resident_application, only: resident
          intrinsic :: associated
          procedure({callback}), pointer :: fort_callback
          if (resident%active) then
            fort_callback => {callback}
            if (.not. ( &
                {matches})) &
              call resident%end_epoch()
          end if
        end block
        """)
    return indent(block, margin).splitlines()


def _write_domain_block(
    margin: str, active: str, action: str, statements: bool
) -> list[str]:
    """
    Run a domain action before the original statements, if any.

    Keep the runtime import out of the original statements so it cannot
    hide a rank associate or other variable named resident.

    With a margin of four blanks, the action ``publish`` and the statements:

            block
              use fort_resident_application, only: resident
              if (resident%active) call resident%publish()
            end block
        @ORIGINAL@
    """
    block = dedent(f"""\
        block
          use fort_resident_application, only: resident
          if ({active}) call resident%{action}()
        end block
        """)
    lines = indent(block, margin).splitlines()
    if statements:
        lines.append(ORIGINAL)
    return lines


def write_published_native_block() -> str:
    """
    Write the block of a rejected span: publish the domain's device values,
    then run the original statements.
    """
    return (
        "\n".join(
            _write_domain_block("    ", "resident%active", "publish", True)
        )
        + "\n"
    )


def collect_bound_resources(packages: Iterable[Mapping[str, Any]]) -> set[str]:
    """
    Collect the resources of the arrays that entries bind, and of those that
    such an array may be.

    The field of a list (``table(i, j)%points%flux``) is bound as the array
    that the list is when the entry is called, which host code may know by a
    name of its own: the export lists them (``may_be``). A part of an array
    that an entry binds is known to host code as the array.
    """
    found: set[str] = set()
    for package in packages:
        for item in package["entries"]:
            for resource in item["entry_nests"]["resources"]:
                if resource.get("rank", 1):
                    found.add(resource["resource"])
                    found.update(resource.get("may_be", ()))
                    if "part" in resource:
                        found.add(resource["part"]["resource"])
    return found


def binds_owned_arrays(packages: Iterable[Mapping[str, Any]]) -> bool:
    """Tell whether an entry binds an **Owned array**."""
    return any("owner" in resource for resource in _list_resources(packages))


def _list_resources(
    packages: Iterable[Mapping[str, Any]],
) -> Iterator[Mapping[str, Any]]:
    """List what the entries of the packages bind."""
    for package in packages:
        for item in package["entries"]:
            yield from item["entry_nests"]["resources"]


def collect_bound_fields(packages: Iterable[Mapping[str, Any]]) -> set[str]:
    """
    Collect the fields of elements of arrays of derived type that entries bind,
    including the defining type after a USE rename.
    """
    return {
        field_name
        for package in packages
        for item in package["entries"]
        for resource in item["entry_nests"]["resources"]
        for field_name in list_field_names(resource)
    }


def may_be_kept(resource: str, bound: Collection[str]) -> bool:
    """
    Tell whether an array that host code names may be one that entries keep on
    the device.

    ``bound`` holds the resources entries bind. A dummy argument is known by
    its name only, and the array it is associated with may be bound under any
    other: whether the domain holds it is asked when the statement runs. An
    array of derived type counts when entries bind one of its fields, and a
    field or a component counts when its array or object is bound whole, as
    one handed to a dummy argument whose fields an entry binds.
    """
    return (
        resource in bound
        or resource.startswith("argument::")
        or _holds_fields(resource, bound)
        or resource.split("%", 1)[0] in bound
    )


def may_hold_kept(item: Mapping[str, Any], bound: Collection[str]) -> bool:
    """
    Tell whether an array that host code touches may hold values that entries
    keep on the device.

    It may where its resource may be kept (``may_be_kept``). A pointer that
    can be asked where it points (``ArrayItem.pointer``) is known by its name
    only as well: it may point at an array, or at a field, that entries bind
    under its own name, and whether the domain holds what it points at is
    asked when the statement runs. A variable index or a change of owner
    can name the same allocation through different resources. Ask for the
    allocation of that component whenever Entries can keep arrays.
    """
    return (
        may_be_kept(item["resource"], bound)
        or item.get("pointer", False)
        # A CLASS(*) pointer can alias a kept numeric array even where
        # we cannot ask for its address.
        or (item.get("type") == "class(*)" and bool(bound))
        or ("owner_checks" in item and bool(bound))
    )


def _holds_fields(resource: str, bound: Iterable[str]) -> bool:
    """
    Tell whether entries bind a field of the array of derived type
    ``resource``.
    """
    return any(item.startswith(resource + "%") for item in bound)


class _Touched(NamedTuple):
    """
    The arrays that host statements touch and entries may keep, by what the
    statements do with them.
    """

    # The fields of the elements of arrays of derived type, whatever is done
    # with them.
    fields: list[Mapping[str, Any]]

    # The other arrays that are only read.
    read: list[Mapping[str, Any]]

    # The other arrays that may change.
    write: list[Mapping[str, Any]]

    # The other arrays that are deallocated.
    release: list[Mapping[str, Any]]


def _holds_lists(resource: str, bound: Iterable[str]) -> bool:
    """
    Tell whether entries may keep arrays that the elements of the array of
    derived type ``resource`` hold.

    A list of an element (``table(i)%points``) stands apart from the elements,
    where no span of them covers it.
    """
    return any(
        item.startswith(resource + "%") and "%" in item[len(resource) + 1 :]
        for item in bound
    )


def _is_precise(
    code: Mapping[str, Any],
    arrays: Sequence[Mapping[str, Any]],
    bound: Collection[str],
) -> bool:
    """
    Tell whether each array can be given its **Host access** by itself.

    So can every array but where what the statements reach is not all known
    (``publish``), and an array of derived type whose elements hold arrays
    that entries may keep: those stand apart from the elements.
    """
    return not code.get("publish") and not any(
        _holds_lists(item["resource"], bound)
        for item in arrays
        if not item["field"]
    )


def _is_derived(item: Mapping[str, Any]) -> bool:
    """Tell whether an array is of derived type."""
    return re.match(r"(?i)\s*(type|class)\s*\(", str(item["type"])) is not None


def _write_objects_taken(
    margin: str, condition: str, objects: str, writing: bool, spanned: bool
) -> list[str]:
    """
    Write the statements that bring back what the domain keeps of the fields
    of the elements of an array of derived type.

    They do so where ``condition`` holds, and with ``writing`` the domain
    forgets what it kept. With ``spanned`` they bring back the copies of the
    fields that stand in the elements of ``objects``, where the elements stand
    one after the other; otherwise every copy. Only an array the elements of
    which entries bind fields of is a target that the span can be asked of.
    """
    flag = ".true." if writing else ".false."
    if not spanned:
        return [f"{margin}if ({condition}) call resident%host_objects({flag})"]

    return indent(
        dedent(f"""\
            if ({condition}) then
              if (is_contiguous({objects})) then
                if ({write_has_elements(objects)}) call resident%host_objects({flag}, c_loc({objects}), &
                  int(size({objects},kind=c_size_t)*(storage_size({objects})/{_BYTE}),c_size_t))
              else
                call resident%host_objects({flag})
              end if
            end if"""),
        margin,
    ).split("\n")


def _is_polymorphic(item: Mapping[str, Any]) -> bool:
    """Tell whether an array or a scalar is polymorphic: ``class(...)``."""
    return re.match(r"(?i)\s*class\s*\(", str(item["type"])) is not None


def _write_scalar_taken(
    margin: str, condition: str, scalar: Mapping[str, Any]
) -> list[str]:
    """
    Write the statement that brings back what the domain keeps of the fields
    that stand in the bytes of a scalar, where ``condition`` holds.

    With a change the domain forgets it. The bytes of a polymorphic scalar
    cannot be asked for: every copy comes back. For ``integer, pointer :: ip``
    that a statement assigns:

        if (fort_host1) call resident%host_objects(.true., c_loc(ip), &
          int(storage_size(ip)/8,c_size_t))
    """
    writing = scalar["access"] != "read"
    name = scalar["name"]
    if _is_polymorphic(scalar):
        return _write_objects_taken(margin, condition, name, writing, False)

    return indent(
        dedent(f"""\
            if ({condition}) call resident%host_objects({".true." if writing else ".false."}, c_loc({name}), &
              int(storage_size({name})/{_BYTE},c_size_t))"""),
        margin,
    ).split("\n")


def _write_precise_block(
    arrays: Sequence[Mapping[str, Any]],
    touched: _Touched,
    through: Sequence[Mapping[str, Any]],
    margin: str,
    active: str,
    opening: bool,
    bound: Collection[str] = (),
    gathering: bool = False,
) -> list[str]:
    """
    Write a block that announces each array's **Host access** before the
    statements: brought up to date, taken by the host, or released.

    The block asks the domain which of the arrays it holds when the
    statements run. An array that is not allocated, associated or present
    has nothing on the device and cannot be bound. Whether it exists is
    asked once, before the statements, which may allocate it.

    Arrays that may change are taken: their values come up to date on the host,
    and their device copies are outdated from then on. Nothing is held while the
    statements run, so nothing needs to be handed back after them: not where
    control leaves them early, not after the opening statement of a construct,
    and not where routines they call ask for the arrays in turn. Of an array of
    derived type, and of a field of its elements that is changed or is a vector,
    the domain's copies of the fields that stand in its elements come back, and
    with a change they are forgotten.

    ``bound`` holds the resources entries bind. ``touched`` holds ``arrays``
    by what the statements do with them, and ``through`` the fields that they
    read through the lists of a table. With ``opening`` the block ends before
    the statements; otherwise ``@ORIGINAL@`` marks them in it.
    """
    maybe = [
        item
        for item in arrays
        if item.get("exists") or item.get("owner_checks")
    ]
    flags = {
        id(item): f"{_HOST}{number}" for number, item in enumerate(maybe, 1)
    }

    def find_flag(item: Mapping[str, Any]) -> str:
        """
        Find the variable that says whether the domain is asked about an array.
        """
        return flags.get(id(item), _HOST)

    def write_handles(items: Iterable[Mapping[str, Any]]) -> str:
        """Write the handles of arrays, one to a line."""
        # Asked of the domain, not registered: an array no entry has used yet
        # has nothing on the device.
        return ", &\n".join(
            f"{margin}      resident%held({item['name']})" for item in items
        )

    def write_calls(
        action: str, items: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        """
        Write one call for the arrays that always exist, and one each for those
        that may not.
        """
        groups = [
            [item for item in items if id(item) not in flags],
            *([item] for item in items if id(item) in flags),
        ]
        extra = (
            ", gathering=.true." if gathering and action == "host_takes" else ""
        )
        return [
            f"{margin}  if ({find_flag(group[0])}) call resident%{action}([ &\n{write_handles(group)}]{extra})"
            for group in groups
            if group
        ]

    def write_inquiries(item: Mapping[str, Any]) -> list[str]:
        """
        Write the inquiries whether an array that may not be there is.

        Each is asked only where the one before holds, whether it is present
        first.
        """
        owner = item.get("object", item["name"])
        first, *rest = [
            *item.get("owner_checks", ()),
            *(
                f"{inquiry}({owner})"
                for inquiry in sorted(
                    item["exists"], key=lambda inquiry: inquiry != "present"
                )
            ),
        ]
        return [
            f"{margin}  {find_flag(item)} = {first}",
            *(
                f"{margin}  if ({find_flag(item)}) {find_flag(item)} = {inquiry}"
                for inquiry in rest
            ),
        ]

    fields = touched.fields

    # A field read of a rank-one array comes back by itself; any other field,
    # and an array of derived type as a whole, by the elements it stands in.
    observed = [
        item
        for item in fields
        if item["access"] == "read" and item["rank"] == 1
    ]

    # The arrays and scalars that are not fields.
    plain = (*touched.read, *touched.write, *touched.release)
    objects = [item for item in fields if item not in observed] + [
        item for item in plain if _is_derived(item) and item["rank"]
    ]

    # A pointer may point at a field of the elements of an array of derived
    # type: an array pointer at the field or a part of it, a scalar one at one
    # value of it, or at an element.
    pointing = [
        item
        for item in plain
        if item.get("pointer") and item["rank"] and not _is_derived(item)
    ]

    # A scalar comes back by its bytes.
    scalars = [item for item in plain if not item["rank"]]

    read, write, release = (
        [item for item in items if not _is_derived(item)]
        for items in (touched.read, touched.write, touched.release)
    )
    body = [
        f"{margin}block",
        *(
            [
                f"{margin}  use, intrinsic :: iso_c_binding, only: {', '.join(HOST_C_IMPORTS)}"
            ]
            if through or fields or objects or pointing or scalars
            else []
        ),
        f"{margin}  use fort_resident_application, only: {HOST_RUNTIME_IMPORT}",
        # Module arrays that host routines called from here use, under names of
        # their own.
        *(
            f"{margin}  use {item['use'][0]}, only: {item['name'].split('%', 1)[0]} => {item['use'][1]}"
            for item in arrays
            if item.get("use")
        ),
        f"{margin}  logical :: {', '.join([_HOST, *flags.values()])}",
        *(
            [
                f"{margin}  integer :: "
                + ", ".join(
                    f"{_TABLE_AXIS}{axis}"
                    for axis in range(
                        1, max(item["rank"] for item in through) + 1
                    )
                )
            ]
            if through
            else []
        ),
        f"{margin}  {_HOST} = {active}",
        *(line for item in maybe for line in write_inquiries(item)),
        *(
            f"{margin}  {find_flag(item)} = {find_flag(item)} .and. {_HOST}"
            for item in maybe
        ),
    ]

    # RELEASE takes the arrays themselves; the other two take their handles.
    body += [
        f"{margin}  if ({find_flag(item)}) call resident%release({item['name']})"
        for item in release
    ]
    body += write_calls("observe", read) + write_calls("host_takes", write)

    for item in observed:
        body += _write_field_observed(
            margin + "  ",
            find_flag(item),
            item["object"],
            item["name"][len(item["object"]) + 1 :],
            item.get("object_rank", 1),
        )

    for item in objects:
        body += _write_objects_taken(
            margin + "  ",
            find_flag(item),
            item.get("object", item["name"]),
            item["access"] != "read",
            item["field"] or _holds_fields(item["resource"], bound),
        )

    # A changed array of derived type that is not there yet may be given
    # elements whose lists stand where a dead table's did.
    body += [
        f"{margin}  if ({_HOST} .and. .not. {find_flag(item)}) call resident%host_gives_elements()"
        for item in objects
        if item.get("exists") and not item["field"] and item["access"] != "read"
    ]

    for item in pointing:
        body += _write_objects_taken(
            margin + "  ",
            find_flag(item),
            item["name"],
            item["access"] != "read",
            True,
        )

    for item in scalars:
        body += _write_scalar_taken(margin + "  ", find_flag(item), item)

    body += _write_lists_observed(through, margin + "  ")
    body += [] if opening else [ORIGINAL]
    body += [f"{margin}end block"]
    return body


def _group_touched(arrays: Iterable[Mapping[str, Any]]) -> _Touched:
    """Group the arrays by what statements do with them (see ``_Touched``)."""
    arrays = list(arrays)
    return _Touched(
        [item for item in arrays if item["field"]],
        *(
            [
                item
                for item in arrays
                if item["access"] == mode and not item["field"]
            ]
            for mode in _ACCESSES
        ),
    )


def _wrap_in_condition(condition: str, body: Iterable[str]) -> list[str]:
    """
    Wrap a block in the condition of a one-line IF, around the action of the
    IF in place of the statement.

    In the block, ``@ACTION@`` takes the place of ``@ORIGINAL@``. For the
    condition ``dt < 0`` and a block that releases ``flux``:

            if (dt < 0) then
              block
                use fort_resident_application, only: resident
                logical :: fort_host, fort_host1
                fort_host = resident%active
                fort_host1 = allocated(flux)
                fort_host1 = fort_host1 .and. fort_host
                if (fort_host1) call resident%release(flux)
        @ACTION@
              end block
            end if
    """
    return [
        f"    if ({condition}) then",
        *[line.replace(ORIGINAL, ACTION) for line in body],
        "    end if",
    ]


def write_host_access_block(
    code: Mapping[str, Any], bound: Collection[str]
) -> str | None:
    """
    Write the block around host statements that announces **Host access** for
    arrays entries keep on the device.

    ``code`` describes the statements as the export does: their ``arrays``
    with how each is used, their ``kind``, whether control ``leaves`` from
    inside, a ``runs`` condition of a loop, and for a one-line IF its
    ``condition`` and ``action``. ``bound`` holds the resources entries bind;
    other arrays need nothing.

    Arrays that are only read are brought up to date and stay on the device;
    arrays that may change are taken by the host before the statements; a
    guaranteed replacement can release the old allocation first. The
    block asks the domain which of the arrays it holds when the statements
    run, so an array that is empty, or that no entry has used yet, costs
    nothing. ``@ORIGINAL@`` marks the statements.

    Returns None when no array is bound, and a block that publishes
    everything where what the statements reach is not all known, or where an
    array of derived type holds lists that entries may keep (see
    ``_is_precise``).

    For the statement ``b(1) = a(n)``, where ``a`` and ``b`` may be kept:

            block
              use fort_resident_application, only: resident
              logical :: fort_host
              fort_host = resident%active
              if (fort_host) call resident%observe([ &
                  resident%held(a)])
              if (fort_host) call resident%host_takes([ &
                  resident%held(b)])
        @ORIGINAL@
            end block
    """
    arrays = [
        item
        for item in code.get("arrays", ())
        if may_hold_kept(item, bound)
        or (item["access"] != "read" and item.get("gathered"))
    ]
    if "arrays" not in code:
        return write_published_native_block()

    through = code.get("through", ())
    if (
        not arrays
        and not through
        and not code.get("leave")
        and not code.get("publish")
    ):
        return None

    condition = code.get("condition")

    if "inside_branch" in code and (condition or not code.get("leave")):
        if condition is None:
            # Shared lines cannot be rewritten as a block IF.
            return write_published_native_block()

        # The condition can change an index, or the index can be invalid
        # on the path that skips the action.
        before = write_host_access_block(
            {**code["before_condition"], "kind": "If_Then_Stmt"}, bound
        )
        action = write_host_access_block(code["inside_branch"], bound)
        if not action:
            return before
        body = indent(action, "  ").splitlines()
        if not _has_statements(action):
            body.append(ORIGINAL)
        return (
            (before or "")
            + "\n".join(_wrap_in_condition(condition, body))
            + "\n"
        )

    # Inquiries such as ALLOCATED(a) need no array values.
    # Keep their replacement checks even when the audit found no other need.
    inner = None
    if (
        condition is not None
        and code.get("action_only")
        and not code.get("reentrant")
    ):
        replacements = {
            item["name"].split("%", 1)[0].lower()
            for item in arrays
            if item["access"] == "release"
        }
        if replacements.isdisjoint(code["condition_names"]):
            inner = condition

    # A release before a loop or a condition can discard values the host
    # still needs.
    # ALLOCATED(a) guarantees replacement for a alone in DEALLOCATE(a,b).
    if inner is None and code.get("kind") not in {
        "Deallocate_Stmt",
        "Call_Stmt",
        "Assignment_Stmt",
    }:
        tested = (
            code.get("allocation_test")
            if code.get("kind") == "If_Stmt"
            else None
        )
        arrays = [
            {**item, "access": "write"}
            if item["access"] == "release" and item["resource"] != tested
            else item
            for item in arrays
        ]
    margin = "      " if inner is not None else "    "

    # A loop that has no iteration needs nothing.
    active = "resident%active" + (
        f" .and. ({code['runs']})" if code.get("runs") else ""
    )

    if code.get("leave"):
        # Entries run somewhere inside these statements, beside host code that
        # uses the same arrays: no hand-over of arrays covers that.
        # The values come back and stay until the application enters again.
        body = (
            _write_callback_guard(
                margin, code["callback"]["name"], code["targets"]
            )
            if code.get("targets")
            else _write_domain_block(margin, active, "end_epoch", False)
        )
        return (
            "\n".join(
                _wrap_in_condition(inner, [*body, ORIGINAL])
                if inner is not None
                else body
            )
            + "\n"
        )

    # The opening statements of a construct announce their **Host access**
    # before the construct.
    opening = code.get("kind") in _OPENING
    if _is_precise(code, arrays, bound):
        body = _write_precise_block(
            arrays,
            _group_touched(arrays),
            through,
            margin,
            active,
            opening,
            bound,
            gathering=code.get("gathering", False),
        )
    else:
        body = _write_domain_block(margin, active, "publish", not opening)
    return (
        "\n".join(
            _wrap_in_condition(inner, body) if inner is not None else body
        )
        + "\n"
    )


def _write_field_observed(
    margin: str, condition: str, objects: str, member: str, rank: int = 1
) -> list[str]:
    """
    Write the statements that bring a field of the elements of an array of
    derived type up to date where ``condition`` holds.
    """
    return indent(
        dedent(f"""\
            if ({condition}) then
              {write_observe_field("resident", objects, member, rank)}
            end if"""),
        margin,
    ).split("\n")


def _write_lists_observed(
    through: Iterable[Mapping[str, Any]], margin: str
) -> list[str]:
    """
    Write the statements that bring up to date the fields that statements read
    through the lists of a table (``find_table_uses``).

    Every list of the table is asked: which of them the statements read is
    theirs to decide. The domain knows a field by where its values stand,
    under whatever name an entry bound it.

    For a field of the lists ``faces(:)%points``, with ``...`` for what
    ``_write_field_observed`` writes for one list:

        if (fort_host) then
        do fort_t1 = lbound(faces, 1), ubound(faces, 1)
          ...
        end do
        end if
    """
    lines: list[str] = []
    for item in through:
        axes = [f"{_TABLE_AXIS}{axis}" for axis in range(1, item["rank"] + 1)]
        one = f"{item['table']}({', '.join(axes)})%{item['component']}"
        lines += [
            f"{margin}if ({_HOST}) then",
            *(
                f"{margin}do {name} = lbound({item['table']}, {axis}), ubound({item['table']}, {axis})"
                for axis, name in reversed(list(enumerate(axes, 1)))
            ),
            *_write_field_observed(
                margin + "  ", f"{item['exists']}({one})", one, item["field"]
            ),
            *(f"{margin}end do" for _name in axes),
            f"{margin}end if",
        ]
    return lines


def _merge_on_shared_lines(
    statements: Iterable[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """
    Merge the host statements that stand on the same source lines into one:
    their block goes around those lines once.

    The statements that open the parts of a construct (``opens``) stand on
    the lines of the first of them only: the block goes before the construct.
    """
    merged: list[Mapping[str, Any]] = []
    for statement in sorted(
        statements,
        key=lambda item: (
            item["source"],
            item["first_line"],
            item["last_line"],
        ),
    ):
        last = merged[-1] if merged else None
        if (
            last is None
            or last["source"] != statement["source"]
            or statement["first_line"] > last.get("opens", last["last_line"])
        ):
            merged.append(statement)
            continue

        both: dict[str, Any] = {
            **last,
            "last_line": max(last["last_line"], statement["last_line"]),
            # A statement that opens a construct still cannot have anything
            # handed back after it.
            "kind": next(
                (
                    item["kind"]
                    for item in (last, statement)
                    if item.get("kind") in _OPENING
                ),
                "statements",
            ),
            "leaves": bool(last.get("leaves") or statement.get("leaves")),
            "leave": bool(last.get("leave") or statement.get("leave")),
            "publish": bool(last.get("publish") or statement.get("publish")),
        }
        for key in (
            "condition",
            "action",
            "condition_names",
            "allocation_test",
            "targets",
            "runs",
            "arrays",
            "opens",
        ):
            both.pop(key, None)

        if both["kind"] in _OPENING:
            both["opens"] = min(
                item.get("opens", item["last_line"])
                for item in (last, statement)
            )

        if "arrays" in last and "arrays" in statement:
            arrays: dict[str, Mapping[str, Any]] = {}
            for item in (*last["arrays"], *statement["arrays"]):
                known = arrays.get(item["resource"])
                if known is None or _ACCESSES.index(
                    item["access"]
                ) > _ACCESSES.index(known["access"]):
                    arrays[item["resource"]] = item
            both["arrays"] = [arrays[resource] for resource in sorted(arrays)]

        # The fields that each of them reaches through the lists of a table.
        through = {
            (item["table"], item["component"], item["field"]): item
            for item in (
                *last.get("through", ()),
                *statement.get("through", ()),
            )
        }
        if through:
            both["through"] = list(through.values())

        merged[-1] = both
    return merged


class _Edit(NamedTuple):
    """Lines of a source and what goes in their place."""

    first_line: int
    last_line: int

    # The text, in which ``ORIGINAL`` stands for the lines themselves and
    # ``ACTION`` for the action of an IF.
    code: str

    # The rejected nests for which the caller may supply the whole text.
    # None for any other edit.
    rejected: dict[str, Any] | None

    # The action of a one-line IF, which goes where ``ACTION`` stands.
    # None for other statements.
    action: str | None

    # A branch to this statement must run its Host access or Entry decision.
    access_label: int | None = None


def _has_statements(block: str) -> bool:
    """
    Tell whether a block holds the statements it is generated for; one that
    does not goes in front of them.
    """
    return ORIGINAL in block or ACTION in block


def _collect_edits(
    packages: Sequence[Mapping[str, Any]],
    host: Iterable[Mapping[str, Any]],
    natives: bool,
    kept: Collection[str],
) -> dict[str, list[_Edit]]:
    """
    Collect the edits of each source: around host statements, in place of
    compiled spans, and around rejected ones.

    With ``natives``, a rejected span is listed even where it needs nothing:
    the caller may have a text of its own for it.
    """
    edits: dict[str, list[_Edit]] = {}
    bound = collect_bound_resources(packages) | set(kept)
    tracks_vanishing = binds_owned_arrays(packages) and any(
        resource.get("vanishes") for resource in _list_resources(packages)
    )
    texts: dict[str, list[str]] = {}
    for statement in _merge_on_shared_lines(host):
        if "action" in statement:
            lines = texts.setdefault(
                statement["source"],
                Path(statement["source"]).read_text().splitlines(),
            )
            if not _is_alone(
                lines[statement["first_line"] - 1 : statement["last_line"]],
                statement.get("access_label"),
            ):
                # The access cannot go inside the condition: the lines that
                # would be written anew hold more.
                statement = {
                    key: value
                    for key, value in statement.items()
                    if key not in {"condition", "action", "condition_names"}
                }

        block = write_host_access_block(statement, bound)
        if block is not None:
            last = (
                statement["last_line"]
                if _has_statements(block)
                else statement["first_line"] - 1
            )
            edits.setdefault(statement["source"], []).append(
                _Edit(
                    statement["first_line"],
                    last,
                    block,
                    None,
                    statement.get("action"),
                    statement.get("access_label"),
                )
            )

    for package in packages:
        for item in package["entries"]:
            entry_nests = item["entry_nests"]
            edits.setdefault(entry_nests["source"], []).append(
                _Edit(
                    entry_nests["first_line"],
                    entry_nests["last_line"],
                    write_entry_call_block(
                        entry_nests,
                        item["entry"],
                        bound,
                        tracks_vanishing=tracks_vanishing,
                    ),
                    None,
                    None,
                    entry_nests.get("host_code", {}).get("access_label"),
                )
            )

        for rejected in package["rejected"]:
            block = write_host_access_block(rejected, bound)
            if block is not None and not _has_statements(block):
                block += ORIGINAL + "\n"

            if block is not None or natives:
                edits.setdefault(rejected["source"], []).append(
                    _Edit(
                        rejected["first_line"],
                        rejected["last_line"],
                        block or ORIGINAL + "\n",
                        rejected,
                        rejected.get("action"),
                        rejected.get("access_label") if block else None,
                    )
                )

    return edits


# A character literal.
_LITERAL = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")

# A label at the start of a statement.
_LABEL = re.compile(r"\s*\d+")


def _is_alone(lines: Sequence[str], label: int | None) -> bool:
    """
    Check that rewriting the IF loses no other statement or label.

    A recorded label moves to a CONTINUE before the IF.
    """
    # The code of each line before its comment, with its literals emptied.
    code = " ".join(_LITERAL.sub("''", line).split("!", 1)[0] for line in lines)
    return ";" not in code and (label is not None or not _LABEL.match(code))


def _move_access_label(lines: list[str], first: int, label: int) -> str:
    """
    Move the target before Host access or the Entry decision.

    Preparation already separates statements, but a manual splice can
    encounter a line like k=47; 20 v(1)=v(1)+1. Keep k=47 before the
    target so a jump skips it and still reaches the publication.
    """
    parts = separate_statements(lines[first - 1]).splitlines(keepends=True)
    for index, part in enumerate(parts):
        match = _LABEL.match(part)
        if match and int(match.group()) == label:
            parts[index] = part[match.end() :]
            lines[first - 1] = "".join(parts[index:])
            # In "10&" followed by "& do", the continuation belongs
            # to the label.
            # Keep any intervening comments in place.
            if read_code(parts[index]).strip() == "&":
                lines[first - 1] = lines[first - 1].replace("&", "", 1)
                for row in range(first, len(lines)):
                    if read_code(lines[row]).strip():
                        lines[row] = re.sub(r"^(\s*)&", r"\1 ", lines[row])
                        break
            return "".join(parts[:index]) + f"{label} continue\n"

    raise ValueError(f"No statement with label {label} on line {first}")


def splice_resident_entries(
    packages: Sequence[Mapping[str, Any]],
    directory: Path,
    *,
    native: Callable[[dict[str, Any], str], str | None] | None = None,
    host: Iterable[Mapping[str, Any]] = (),
    kept: Collection[str] = (),
) -> dict[str, Any]:
    """
    Write each source with its compiled spans replaced by entry calls.

    ``packages`` are records from ``compile_resident_entries``. A rejected span
    gets the host access its arrays need (see ``write_host_access_block``), also
    in a routine where no span compiled: its arrays may be ones that entries of
    other routines keep on the device. ``native(rejected, original)`` may return
    the complete replacement for a rejected span, or None for the default.
    ``host`` lists host statements, as the export records them, that get the
    same **Host access** around them; those that share source lines get it
    together.
    ``kept`` names arrays that entries may keep under other names than the ones
    they bind, besides dummy arguments (see ``may_be_kept``).

    The sources are written to ``directory``, which must not exist yet. They
    are checked against the hashes the export recorded: a source that changed
    since raises a ``ValueError``, and so do replacements that overlap and two
    sources of one file name. Writes and returns ``source-edits.json``.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    edits = _collect_edits(packages, host, native is not None, kept)
    expected: dict[str, str] = {}
    for package in packages:
        expected.update(package["source_inputs"])

    records: list[dict[str, Any]] = []
    for source, replacements in edits.items():
        path = Path(source)
        if _read_identity(path)["sha256"] != expected[source]:
            raise ValueError("Resident numerical source changed: " + source)

        lines = path.read_text().splitlines(keepends=True)
        replacements.sort(
            key=lambda edit: (edit.first_line, edit.last_line, edit.code)
        )
        if any(
            a.last_line >= b.first_line
            for a, b in zip(replacements, replacements[1:], strict=False)
        ):
            raise ValueError("Overlapping resident source replacements")

        for edit in reversed(replacements):
            first, last = edit.first_line, edit.last_line
            rejected, action, code = edit.rejected, edit.action, edit.code
            original = "".join(lines[first - 1 : last])
            custom = (
                native(rejected, original)
                if rejected is not None and native is not None
                else None
            )

            if custom is None and edit.access_label is not None:
                code = (
                    _move_access_label(lines, first, edit.access_label) + code
                )
                original = "".join(lines[first - 1 : last])

            if action is not None:
                code = code.replace(ACTION, "      " + action)
            lines[first - 1 : last] = [
                custom
                if custom is not None
                else code.replace(ORIGINAL, original.rstrip())
            ]

        target = directory / path.name
        if target.exists():
            # Each source is written under its own name: a second of the name
            # would take the first one's place.
            raise ValueError(
                "Two spliced sources share the name "
                + path.name
                + ": "
                + source
            )

        target.write_text("".join(lines))
        records.append(
            {
                "original": _read_identity(path),
                "replacement": _read_identity(target),
                "region_count": len(replacements),
            }
        )

    result = {"version": 1, "kind": "resident_source_edits", "sources": records}
    (directory / EDITS_FILE).write_text(json.dumps(result, indent=2) + "\n")
    return result
