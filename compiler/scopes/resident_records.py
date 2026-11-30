"""The records that the export of resident entries, their compilation and the splice hand to each other.

Each is a plain dict when the program runs, written to JSON as it is; the
types say which keys a record has and who adds them.
"""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from compiler.frontend.source_effects import BindingRecord

# The spans of loops, each as its first and last line: JSON knows no tuples.
LineSpans = list[list[int]]
# A variable of a module for the USE of a generated block: the module, the name there and the name in the block.
ModuleImport = list[str]


class ParameterRecord(TypedDict):
    """A parameter of an entry: an array, the lower bound of one of its dimensions, or a scalar."""

    name: str
    resource: str
    rank: int
    lower_bound_dimension: int | None


class ResourceRecord(BindingRecord):
    """What an entry binds, as its region reports it and the export marks it."""

    # The nests name the array only where a condition decides whether the statement runs.
    conditional: NotRequired[bool]


class Structure(TypedDict):
    """An array of derived type whose fields an entry binds.

    ``exists`` is the inquiry whether the array is there, where it may not
    be; ``apart`` marks one whose elements may not stand one after the other.
    """

    name: str
    resource: str
    exists: NotRequired[str]
    apart: NotRequired[bool]


class IndexRequirement(TypedDict):
    """One subscript tuple of an array written through index values, for the check the caller makes."""

    resource: str
    array: str
    loops: list[str]
    indices: list[str]
    index_resources: list[str]
    # The integer scalars that the loops' bounds and the subscripts read: the answer holds while they do.
    values: list[str]


class StatementForm(TypedDict):
    """The shape of host statements, as far as generated access around them depends on it."""

    kind: str
    leaves: bool
    condition: NotRequired[str]
    action: NotRequired[str]
    condition_names: NotRequired[list[str]]


class ArrayItem(TypedDict):
    """An array that host code touches, with what must hold for it to exist and how it is used."""

    name: str
    resource: str
    type: str
    kind: int | None
    rank: int
    field: bool
    handed: bool
    # Handed as a section that a dummy of assumed shape takes where it stands.
    section: NotRequired[bool]
    exists: list[str]
    # The array of derived type whose elements have the field.
    object: NotRequired[str]
    # ``read``, ``write`` or ``release``; an array that a called procedure reaches gets it from the audit.
    access: NotRequired[str]
    # The module and the name there of an array that the block names through a USE of its own.
    use: NotRequired[list[str]]
    unnameable: NotRequired[bool]


class TableField(TypedDict):
    """A field that statements reach through the lists of a table; ``exists`` is the inquiry that a list is there."""

    table: str
    rank: int
    component: str
    field: str
    exists: str


class HostUses(TypedDict):
    """The arrays host code touches, its calls, and what the procedures it calls may reach."""

    arrays: list[ArrayItem]
    calls: list[str]
    reached: NotRequired[list[ArrayItem]]
    through: NotRequired[list[TableField]]
    inside: NotRequired[list[str]]
    opaque: NotRequired[bool]


class HostCode(HostUses, StatementForm):
    """How statements that stay on the host touch arrays, for the access they then need."""

    runs: NotRequired[str]


class HostStatement(HostCode):
    """Statements of an exported procedure that stay host code and touch arrays."""

    procedure: str
    source: str
    first_line: int
    last_line: int
    text: str
    id: str
    acknowledged: bool
    opens: NotRequired[int]
    alternative_of: NotRequired[LineSpans]


class Rejection(TypedDict, total=False):
    """Nests that stay on the host, with the reason; the keys of ``HostCode`` are there where they are known."""

    procedure: str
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
    kind: str
    leaves: bool
    condition: str
    action: str
    condition_names: list[str]
    runs: str


class IndependentRecord(TypedDict):
    """A loop of an entry whose OpenMP directive promised that the iterations of ``loops`` loops are independent:
    the lines of its DO and END DO statements in the entry's source, and the names the directive made private."""

    first_line: int
    last_line: int
    loops: int
    private: list[str]


class RegionRecord(TypedDict):
    """A region as its extraction reports it (``RegionExtraction.public``)."""

    source_identity: str
    entry: str
    first_line: int
    last_line: int
    resources: list[ResourceRecord]
    parameters: list[ParameterRecord]
    written_resources: list[str]
    runtime_guards: list[str]
    final_iterators: list[str]
    evaluated: NotRequired[dict[str, str]]
    valued: NotRequired[list[str]]
    independent: NotRequired[list[IndependentRecord]]


class EntryRegion(RegionRecord):
    """Nests exported as one entry: what ``RegionExtraction.public`` reports and what the export adds."""

    procedure: str
    source: str
    input_path: str
    source_loop_spans: LineSpans
    structures: list[Structure]
    injective: list[IndexRequirement]
    # For the case that the entry does not compile and the nests stay host code; empty where it is not known.
    host_code: HostCode | dict[str, Any]
    runs: NotRequired[str]
    unless: NotRequired[list[str]]
    spelled: NotRequired[dict[str, str]]
    imports: NotRequired[list[ModuleImport]]
    observed: NotRequired[list[str]]
    alternative_of: NotRequired[LineSpans]
    descends: NotRequired[bool]


class Temporary(TypedDict):
    """A temporary array of a procedure, with the lines of its ALLOCATE and DEALLOCATE statements."""

    procedure: str
    source: str
    name: str
    resource: str
    kind: int | None
    allocate: LineSpans
    deallocate: LineSpans


class RetriedExport(TypedDict):
    """What the ``retry`` of an export returns: the nests of one span, each on its own."""

    source_inputs: dict[str, str]
    entries: list[EntryRegion]
    rejected: list[Rejection]
    host_statements: list[HostStatement]


class CompiledEntry(TypedDict):
    """An entry that compiled: its region, the directory of its sources and its interface."""

    region: EntryRegion
    directory: str
    entry: dict[str, Any]
