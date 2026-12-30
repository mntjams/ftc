"""
The records that the export of resident entries, their compilation and the
splice hand to each other.

Each is a plain dict when the program runs, written to JSON as it is; the
types say which keys a record has and who adds them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NotRequired, TypedDict, TypeGuard

from compiler.frontend.source_effects import BindingRecord

# The spans of loops, each as its first and last line: JSON knows no tuples.
LineSpans = list[list[int]]

# A variable of a module for the USE of a generated block: the module, the name
# there and the name in the block.
ModuleImport = list[str]


class DummyArgumentRecord(TypedDict):
    """
    A dummy argument of an entry: an array, the lower bound of one of its
    dimensions, or a scalar.
    """

    name: str
    resource: str
    rank: int

    # The dimension of the array ``resource``, counted from 1, whose lower bound
    # the dummy argument is.
    # None for an array and for a scalar.
    lower_bound_dimension: int | None


class OwnerRecord(TypedDict):
    """The element that holds an **Owned array**, such as ``phi(l)``."""

    subscripts: list[str]

    # Whether the array of elements is allocatable, and so may not be there.
    allocatable: bool


class ResourceRecord(BindingRecord):
    """What an entry binds, as its entry nests report it and export marks it."""

    # The nests name the array only where a condition decides whether the
    # statement runs.
    conditional: NotRequired[bool]

    # The field under the type's defining name, even after a USE rename.
    field_origin: NotRequired[str]

    # The element that holds an **Owned array**.
    owner: NotRequired[OwnerRecord]

    # Fortran may free the array where no Host access stands (see
    # ``resident_lifetimes.may_vanish``).
    vanishes: NotRequired[bool]


def list_field_names(resource: Mapping[str, Any]) -> tuple[str, ...]:
    """Name an Entry's field by its local and defining types."""
    if "field_origin" in resource:
        return resource["of"], resource["field_origin"]
    return (resource["of"],) if "of" in resource else ()


class Structure(TypedDict):
    """
    An array of derived type whose fields an entry binds.

    ``exists`` is the inquiry whether the array is there, where it may not
    be; ``apart`` marks one whose elements may not stand one after the other.
    """

    name: str
    resource: str
    exists: NotRequired[str]
    apart: NotRequired[bool]


class CheckedIterator(TypedDict):
    """A loop variable declared by the **Index check** for a helper's loop."""

    name: str
    kind: NotRequired[int]


class CheckedTuple(TypedDict):
    """
    A **Subscript tuple** through which a **Nest** writes or reads an array
    via **Index arrays**, for the caller's **Index check**.
    """

    resource: str
    array: str
    loops: list[str]
    indices: list[str]

    # The arrays and fields that the check reads index values from: those of
    # the subscripts, of the loops and of the conditions.
    index_resources: list[str]

    # The integer scalars that the loops' bounds, the subscripts and the
    # conditions read, what else the conditions read, such as
    # ``merge(1_c_int64_t, 0_c_int64_t, on)`` for a LOGICAL scalar,
    # ``cfg % limit`` or ``SIZE(jdx)``, and the elements that the entry is
    # passed as values, such as ``counts(1)``: the answer holds while they do.
    values: list[str]

    # The conditions of the IF statements and constructs that the nest tests
    # on its way to the tuple, by the loop that they stand in.
    # Those of ``loops[k]`` stand in front of ``loops[k + 1]``, each inside the
    # one before, as ``.not. (c)`` where ``c`` has to fail.
    # The nest reaches the tuple where all hold, and only there is it checked.
    guards: NotRequired[list[list[str]]]

    # Where the nest reaches the tuple on several ways: the conditions of each
    # way past ``guards``, tested in the innermost loop, each inside the one
    # before.
    # The tuple is reached where those of one way hold.
    ways: NotRequired[list[list[str]]]

    # Whether the nest only reads the array through the tuple: it may name no
    # element that another iteration writes.
    read_only: NotRequired[bool]

    # The inquiries whether the arrays are there whose bounds ``values`` ask
    # for, such as ``allocated(jdx)``, in the order in which they are asked.
    # Where one is not, the nest runs on the host.
    there: NotRequired[list[str]]

    # Loop variables declared in the **Index check** for loops inside helpers.
    iterators: NotRequired[list[CheckedIterator]]


class StatementForm(TypedDict):
    """
    The shape of host statements, as far as generated **Host access** around
    them depends on it.
    """

    kind: str
    leaves: bool
    condition: NotRequired[str]
    action: NotRequired[str]
    condition_names: NotRequired[list[str]]

    # The resource in a condition that only tests ALLOCATED.
    allocation_test: NotRequired[str]


class ArrayItem(TypedDict):
    """
    An array that host code touches, with what must hold for it to exist and how
    it is used.
    """

    name: str
    resource: str
    type: str
    kind: int | None
    rank: int
    field: bool
    handed: bool

    # The callee reads this array in its declarations.
    on_entry: NotRequired[bool]

    # Handed as a section that a dummy of assumed shape takes where it stands.
    section: NotRequired[bool]

    # An array of objects that only selects an element for the array that it
    # holds, as ``phi`` does in ``phi(l)%arr``.
    selected_from: NotRequired[bool]

    # The inquiries that say whether the array is there, such as ``allocated``.
    exists: list[str]

    # Tests before asking about an array of an element or dynamic object.
    owner_checks: NotRequired[list[str]]

    # A pointer whose association can be asked where the statements start (see
    # ``resident_uses.is_askable_pointer``).
    pointer: NotRequired[bool]

    # The array that ``exists`` asks about where it is not the array named:
    # of a field, the array of derived type whose elements have it, and of an
    # array named by an associate name, the array the name stands for.
    object: NotRequired[str]

    # Rank of the array holding an element field, when greater than one.
    object_rank: NotRequired[int]

    # ``read``, ``write`` or ``release``; an array that a called routine reaches
    # gets it from the audit.
    access: NotRequired[str]

    # The module and the name there of an array that the block names through a
    # USE of its own.
    use: NotRequired[list[str]]

    # A private array, or one that a local name hides: the block cannot name it.
    unnameable: NotRequired[bool]


class TableField(TypedDict):
    """
    A field that statements reach through the lists of a table; ``exists`` is
    the inquiry that a list is there.
    """

    table: str
    rank: int
    component: str
    field: str
    exists: str


# Storage that a call hands on: its name (see ``resident_storage``), the Routine
# and the Dummy argument that gets it.
type Pass = tuple[str, str, str]


class LaterUses(TypedDict):
    """
    What the parts of host code do that may run after an Entry which the code
    launches.
    """

    # The storage that they use themselves, and the Routines that they call.
    uses: list[str]
    calls: list[str]


class LoopCalls(TypedDict):
    """The calls in a loop, and what they hand on."""

    calls: list[str]
    passes: list[Pass]


class RoutineStorage(TypedDict):
    """What a Routine does with storage, for whoever calls it."""

    arguments: list[str]
    calls: list[str]
    passes: list[Pass]

    # For a Routine without Host access: what its statements use themselves.
    uses: NotRequired[list[str]]
    after_launch: NotRequired[LaterUses]


class HostUses(TypedDict):
    """
    The arrays host code touches, its calls, and what the routines it calls may
    reach.
    """

    arrays: list[ArrayItem]
    calls: list[str]
    reached: NotRequired[list[ArrayItem]]
    through: NotRequired[list[TableField]]
    inside: NotRequired[list[str]]
    indirect_allocation: NotRequired[bool]

    # For code with calls: the storage that it uses itself and what it hands
    # on.
    uses: NotRequired[list[str]]
    passes: NotRequired[list[Pass]]
    after_launch: NotRequired[LaterUses]

    # For a DO WHILE, which reads its condition again after each iteration.
    loop: NotRequired[LoopCalls]
    opaque: NotRequired[bool]
    reentrant: NotRequired[bool]


class HostCode(HostUses, StatementForm):
    """
    How statements that stay on the host touch arrays, for the **Host access**
    they then need.
    """

    runs: NotRequired[str]

    # Branch target that must precede Host access for these statements.
    access_label: NotRequired[int]


def is_described(host_code: HostCode | dict[str, Any]) -> TypeGuard[HostCode]:
    """
    Tell whether host code is described, rather than ``{}`` where how it
    touches arrays is unknown.
    """
    return bool(host_code)


class CallbackTest(TypedDict):
    """A callback whose known targets a dispatch can test by name."""

    # The callback's own name: ``callback`` of ``call callback(x)``.
    name: str

    # The name that denotes each known target where the call stands, by its
    # qualified name: ``inc`` for ``boundaries::left`` after
    # ``use boundaries, only: inc => left``.
    targets: dict[str, str]


class HostStatement(HostCode):
    """
    Statements of an exported routine that stay host code and touch arrays.
    """

    routine: str
    source: str
    first_line: int
    last_line: int
    text: str
    id: str
    acknowledged: bool
    condition_uses: NotRequired[HostCode]
    action_uses: NotRequired[HostCode]
    callback: NotRequired[CallbackTest]
    opens: NotRequired[int]
    alternative_of: NotRequired[LineSpans]


class ListChoiceReason(str):
    """
    The reason for rejecting a List choice by the statements or a Helper.

    The type distinguishes these reasons in memory. JSON keeps just the text.
    """


class IncomingReadReason(str):
    """
    The reason of a ``regions.IncomingScalarReads`` rejection.

    The type distinguishes these reasons in memory. JSON keeps just the text.
    """


class Rejection(TypedDict, total=False):
    """
    Nests that stay on the host, with the reason; the keys of ``HostCode`` are
    there where they are known.
    """

    routine: str
    source: str
    first_line: int
    last_line: int
    reason: str
    alternative_of: LineSpans
    regions: list[dict[str, Any]]
    inside: list[str]
    arrays: list[ArrayItem]
    calls: list[str]
    reached: list[ArrayItem]
    through: list[TableField]
    opaque: bool
    reentrant: bool
    kind: str
    leaves: bool
    condition: str
    action: str
    condition_names: list[str]
    allocation_test: str
    runs: str
    access_label: int


def mark_as_alternative(
    record: HostStatement | Rejection | EntryNests,
    outer: Sequence[Sequence[int]],
) -> None:
    """
    Mark a record as used only where given loops are no entries.

    ``outer`` holds the spans of the loops: what carries the mark is used
    only where they did not compile as entries. For the spans (12, 40) and
    (14, 20) the mark is ``"alternative_of": [[12, 40], [14, 20]]``, and no
    span leaves the record as it is.
    """
    if outer:
        record["alternative_of"] = [list(span) for span in outer]


def make_rejection(
    fields: Rejection,
    outer: Sequence[Sequence[int]],
    host_code: HostCode | dict[str, Any],
) -> Rejection:
    """
    Make a Rejection of its fields, marked as an alternative of the loops of
    ``outer`` (see ``mark_as_alternative``), with the keys of its host code
    after them where that is described.
    """
    rejection: Rejection = {**fields}
    mark_as_alternative(rejection, outer)
    return {**rejection, **host_code} if is_described(host_code) else rejection


class IndependentRecord(TypedDict):
    """
    A loop of an entry whose OpenMP directive promised that the iterations of
    ``loops`` loops are independent: the lines of its DO and END DO statements
    in the entry's source, and the names the directive made private.
    """

    first_line: int
    last_line: int
    loops: int
    private: list[str]


class EntryNestsRecord(TypedDict):
    """
    Entry nests as their extraction reports them
    (``EntryNestsExtraction.make_record``).
    """

    source_identity: str
    entry: str
    first_line: int
    last_line: int
    resources: list[ResourceRecord]
    parameters: list[DummyArgumentRecord]
    written_resources: list[str]
    runtime_guards: list[str]
    final_iterators: list[str]
    evaluated: NotRequired[dict[str, str]]
    valued: NotRequired[list[str]]
    independent: NotRequired[list[IndependentRecord]]


class EntryNests(EntryNestsRecord):
    """
    Entry nests exported as one entry: what ``EntryNestsExtraction.make_record``
    reports and what the export adds.
    """

    routine: str
    source: str
    input_path: str
    source_loop_spans: LineSpans
    structures: list[Structure]
    checked_tuples: list[CheckedTuple]

    # For the case that the entry does not compile and the nests stay host code;
    # empty where it is not known.
    host_code: HostCode | dict[str, Any]

    # A condition in Fortran under which any of the nests has an iteration.
    # Where it does not hold, there is nothing to bind and nothing to launch.
    runs: NotRequired[str]

    # The conditions of the branches that were left to the host: the entry is
    # not for them.
    unless: NotRequired[list[str]]

    # By resource: what the routine writes for it where that is not the
    # resource's own name, such as the name a USE gives it.
    spelled: NotRequired[dict[str, str]]

    imports: NotRequired[list[ModuleImport]]

    # Arrays whose elements the call reads on the host: their values must be
    # there.
    observed: NotRequired[list[str]]

    alternative_of: NotRequired[LineSpans]

    # The body of the loop is exported as well, for the case that the loop does
    # not run its iterations independently.
    descends: NotRequired[bool]


class Temporary(TypedDict):
    """
    A temporary array of a routine, with the lines of its ALLOCATE and
    DEALLOCATE statements.
    """

    routine: str
    source: str
    name: str
    resource: str
    kind: int | None
    allocate: LineSpans
    deallocate: LineSpans


class RetriedExport(TypedDict):
    """
    What the ``retry`` of an export returns: the nests of one span, each on its
    own.
    """

    source_inputs: dict[str, str]
    entries: list[EntryNests]
    rejected: list[Rejection]
    host_statements: list[HostStatement]


class CompiledEntry(TypedDict):
    """
    An entry that compiled: its entry nests, the directory of its sources and
    its interface.
    """

    entry_nests: EntryNests
    directory: str
    entry: dict[str, Any]
