"""
The records that the export of resident entries, their compilation and the
splice hand to each other.

Each is a plain dict when the program runs, written to JSON as it is; the
types say which keys a record has and who adds them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NotRequired, TypedDict, cast

from compiler.source_analysis.source_effects import BindingRecord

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


class ResourceRecord(BindingRecord):
    """What an entry binds, as its entry nests report it and export marks it."""

    # The nests name the array only where a condition decides whether the
    # statement runs.
    conditional: NotRequired[bool]

    # A component under its type's defining name, even after a USE rename (see
    # ``resident_references.find_origin``).
    field_origin: NotRequired[str]

    # Whether it may point at any array, or pointers may point at it.
    pointer: NotRequired[bool]
    target: NotRequired[bool]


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
    condition: NotRequired[str]
    action: NotRequired[str]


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

    # A call gets the array or a part of it, so that an Entry may keep it.
    given: NotRequired[bool]

    # Only a routine that gets the whole array may change it.
    read_here: NotRequired[bool]

    # The bounds of a called routine read it, when the routine begins.
    on_entry: NotRequired[bool]

    # The inquiries that say whether the array is there, such as ``allocated``.
    exists: list[str]

    # The array that ``exists`` asks about where it is not the array named:
    # of an element field, the array of derived type whose elements have it.
    object: NotRequired[str]

    # Rank of the array holding an element field, when greater than one.
    object_rank: NotRequired[int]

    # Of a component, its name by the type of its object (see
    # ``resident_references``).
    origin: NotRequired[str]

    # Of an array of objects, the names of the components of an element.
    fields: NotRequired[list[str]]

    # Whether it may point at any array, or pointers may point at it.
    pointer: NotRequired[bool]
    target: NotRequired[bool]

    # ``read``, ``write`` or ``release``; an array that a called routine reaches
    # gets it from the audit.
    access: NotRequired[str]

    # The module and the name there of an array that the block names through a
    # USE of its own.
    use: NotRequired[list[str]]

    # Ahead of the statements, no name means the array: it is private, or
    # something hides it, or only an associate name stands for it.
    hidden: NotRequired[bool]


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


class HostUses(TypedDict):
    """
    The arrays host code touches, its calls, and what the routines it calls may
    reach.
    """

    arrays: list[ArrayItem]
    calls: list[str]
    reached: NotRequired[list[ArrayItem]]
    through: NotRequired[list[TableField]]

    # As in ``resident_uses.ArrayUses``.
    fields: NotRequired[dict[str, list[str]]]
    handed_fields: NotRequired[dict[str, list[str]]]
    given_fields: NotRequired[list[str]]
    moves: NotRequired[list[list[str]]]
    points: NotRequired[bool]
    given_points: NotRequired[bool]
    reads_unnamed: NotRequired[bool]
    changes_unnamed: NotRequired[bool]
    uses_shared_storage: NotRequired[bool]
    transfers: NotRequired[bool]
    unseen: NotRequired[bool]

    # What the statements do is not all known, or may run an Entry unseen.
    opaque: NotRequired[bool]
    reentrant: NotRequired[bool]

    # The statement is evaluated again in each trip of a loop.
    repeats: NotRequired[bool]


class HostCode(HostUses, StatementForm):
    """
    How statements that stay on the host touch arrays, for the **Host access**
    they then need.
    """

    runs: NotRequired[str]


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

    # Each call of the routine runs it.
    certain: NotRequired[bool]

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
    there too where they are known.
    """

    routine: str
    source: str
    first_line: int
    last_line: int
    reason: str
    alternative_of: LineSpans
    regions: list[dict[str, Any]]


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
    return cast(Rejection, {**rejection, **host_code})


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

    # The routine's own arrays of this kind, by resource.
    # The host has their values unless another Entry may keep them.
    observed_if_kept: NotRequired[dict[str, str]]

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
