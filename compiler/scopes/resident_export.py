"""
The export of one routine: its nests as entries, and the statements that
stay host code.

A selected routine gives its nests as entries. A followed one keeps its nests on
the host, and only its statements are looked at. A split export gives the nests
of one span again, each on its own.
"""

from __future__ import annotations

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
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from fparser.two.Fortran2003 import Data_Ref, Name
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    get_condition,
    get_conditional_statement,
    get_parent,
    kind_of,
    list_children,
    list_source_lines,
    walk_ancestors,
    walk_nodes,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import find_known_access
from compiler.scopes.region_context import collect_preceding
from compiler.scopes.regions import (
    IncomingScalarReads,
    ListChosenByHelper,
    extract_entry_nests,
    list_do_line_comments,
)
from compiler.scopes.resident_calls import (
    find_testable_callback,
    follow_nests,
    list_call_sites,
    list_callees,
)
from compiler.scopes.resident_facts import ExportFacts, NodeAnswers
from compiler.scopes.resident_followed import HostRecord
from compiler.scopes.resident_index_writes import list_indirect_writes
from compiler.scopes.resident_lifetimes import list_host_nodes
from compiler.scopes.resident_loops import (
    holds_entries,
    is_around_nests,
    is_host_stated,
    is_over_parts_of_nests,
    states_host,
    write_runs_condition,
)
from compiler.scopes.resident_parts import (
    find_fixed_sections,
    find_handed_parts,
    rewrite_as_sections,
)
from compiler.scopes.resident_records import (
    ArrayItem,
    CheckedTuple,
    EntryNests,
    EntryNestsRecord,
    HostCode,
    HostStatement,
    IncomingReadReason,
    ListChoiceReason,
    ModuleImport,
    Rejection,
    ResourceRecord,
    Structure,
    make_rejection,
    mark_as_alternative,
)
from compiler.scopes.resident_threads import (
    find_used_arrays,
    get_thread_arrays,
)
from compiler.scopes.resident_tree_edits import TreeEdits
from compiler.scopes.resident_uses import (
    ArrayUses,
    ListChosenInside,
    build_statement_form,
    can_name_resource,
    check_lists_as_bound,
    classify_characters,
    collect_array_uses,
    collect_structure_fields,
    find_arrays_to_preserve,
    find_table_uses,
    is_askable_pointer,
    list_addressed_fields,
    list_entry_expressions,
    list_fields_inside,
    list_fields_reached,
    list_same_fields,
    list_touched_arrays,
    rename_binding_as_written,
    write_field_origin,
)
from compiler.scopes.resident_values import (
    BRANCH_TRIALS,
    DecidedBranches,
    find_arrays_under_conditions,
    find_fixed_elements,
    is_readable_scalar,
    replace_with_scalars,
)
from compiler.source_analysis.array_assignments import list_array_assignments
from compiler.source_analysis.component_bindings import (
    ComponentAccess,
    find_source_scope,
)
from compiler.source_analysis.editing import shares_lines
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.segments import (
    ALONE_MARKER,
    Group,
    Spans,
    group_nodes,
    is_residency_directive,
    list_loop_body,
    read_directive,
    read_statement_span,
)
from compiler.source_analysis.source_effects import Binding, PartRecord, Routine
from compiler.source_analysis.syntax_queries import (
    CONSTRUCT_HEADERS,
    DERIVED_TYPE,
    DO_CONSTRUCT,
    EXISTS,
    GENERATED,
    OPAQUE,
    REENTRANT,
    is_do_construct,
    make_module_alias,
    make_short_id,
    read_do_statement,
    write_text_of,
)

if TYPE_CHECKING:
    from compiler.scopes.regions import EntryNestsExtraction

# The most characters of host statements that their record quotes.
_QUOTED_LENGTH = 240

# What stands for the rest of a longer text.
_CUT = "..."

# The constructs whose own statements are host code and whose parts are looked
# at one by one.
# Own statement list: the constructs that the export goes into.
_OPENED_CONSTRUCTS = frozenset(
    {
        "If_Construct",
        "Associate_Construct",
        "Block_Construct",
        "Case_Construct",
        "Select_Type_Construct",
    }
)

# The spans of the loops that exported code stands in for, outermost first (see
# ``mark_as_alternative``).
Outer = tuple[tuple[int, int], ...]


# What a directive names in parentheses, or at the start of a condition: both
# names for ``!$fort observe(fort_red1_p1) if(fort_red1_base > 0)``.
_DIRECTIVE_NAME = re.compile(r"\(\s*([a-z_]\w*)", re.IGNORECASE)


def _is_about_added(directive: Base) -> bool:
    """
    Tell whether a residency directive names only what the compiler added, as
    ``!$fort release(fort_red1_p1)`` does.
    """
    names = _DIRECTIVE_NAME.findall(str(directive))
    return bool(names) and all(
        name.lower().startswith(GENERATED) for name in names
    )


def _manages_access(node: Base) -> bool:
    """
    Tell whether host code says by a directive that it takes care of its own
    **Host access**.

    Two directives in a loop say nothing of the loop's other arrays: one about
    what the compiler added, and ``!$fort host`` in an inner loop, which speaks
    of that loop alone.
    """
    return is_host_stated(node) or any(
        is_residency_directive(item)
        and not states_host(item)
        and not _is_about_added(item)
        for item in walk(node)
        if kind_of(item) == "Comment"
    )


def group_entry_nests(
    sequence: Sequence[Base], acknowledged: set[int]
) -> Iterator[Group]:
    """
    Group adjacent serial nests of one statement sequence to share an entry.

    Calls, assignments, branch boundaries, OpenMP constructs and residency
    directives end the group; a nest with a directive inside it stays native.
    This only changes the numerical extraction boundary: ordinary dependence
    analysis still schedules every source pass and proves any later fusion.
    ``acknowledged`` collects the identities of the groups that directly follow
    a residency directive.
    """
    pending: list[Base] = []
    follows_directive = False

    def mark(group: Group) -> Group:
        """Note the group in ``acknowledged`` if it follows a directive."""
        nonlocal follows_directive
        if follows_directive:
            acknowledged.add(
                id(group[0] if isinstance(group, tuple) else group)
            )

        follows_directive = False
        return group

    for group in group_nodes(sequence):
        if (
            not isinstance(group, tuple)
            and kind_of(group) == "Comment"
            and read_directive(group) is None
        ):
            if is_residency_directive(group):
                if pending:
                    yield mark(tuple(pending))
                    pending = []

                follows_directive = True
            continue

        if (
            not isinstance(group, tuple)
            and kind_of(group) == DO_CONSTRUCT
            and not any(
                read_directive(node) is not None or is_residency_directive(node)
                for node in walk(group)
                if kind_of(node) == "Comment"
            )
        ):
            pending.append(group)
            continue

        if pending:
            yield mark(tuple(pending))
            pending = []

        yield mark(group)

    if pending:
        yield mark(tuple(pending))


def make_host_statement_id(routine: str, text: str) -> str:
    """
    Make the id of statements of a routine that stay host code.

    The id stays the same while the routine keeps its name and the statements
    keep their text.
    """
    return make_short_id(routine + "\n" + text)


def _split_into_runs(
    nodes: Sequence[Base], ends: Callable[[int, int], bool]
) -> list[Sequence[Base]]:
    """
    Split the nodes into runs.

    The run that starts at ``start`` ends before the first ``index`` for which
    ``ends(start, index)`` holds.
    """
    runs: list[Sequence[Base]] = []
    start = 0
    for index in range(1, len(nodes) + 1):
        if index == len(nodes) or ends(start, index):
            runs.append(nodes[start:index])
            start = index
    return runs


class _Mark(NamedTuple):
    """How many records an export held at one point."""

    entries: int
    rejected: int
    host_statements: int


@dataclass
class Exported:
    """
    What one routine holds: its entries, rejected nests and host statements.
    """

    entries: list[EntryNests] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    host_statements: list[HostStatement] = field(default_factory=list)

    def mark(self) -> _Mark:
        """Note how many records the export holds now (see ``rollback``)."""
        return _Mark(
            len(self.entries), len(self.rejected), len(self.host_statements)
        )

    def rollback(self, mark: _Mark) -> None:
        """Forget the rejections and host statements recorded since ``mark``."""
        del self.rejected[mark.rejected :]
        del self.host_statements[mark.host_statements :]


class _GroupKey(NamedTuple):
    """What identifies a group of nests: its routine and its source lines."""

    routine: str
    first_line: int
    last_line: int


@dataclass(frozen=True)
class ExportSetting:
    """What the exports of all routines of one export share."""

    facts: ExportFacts

    # Where the sources of the entries go.
    directory: Path

    # What a routine outside the selection does with arrays (see
    # ``build_host_routine_records``).
    host_routine: Callable[[str], HostRecord | None]

    # The routines in whose calls an entry may run (see
    # ``find_launching_routines``).
    launching: Collection[str]

    # Selected and followed Routines that handle their own Host access.
    # A PURE Routine leaves this to its caller.
    asking: Collection[str]

    # The routines that a selected or followed routine calls inside a DO loop,
    # directly or through other calls.
    called_in_loops: Collection[str] = ()

    # The groups of nests that were tried as one entry, by routine and span, so
    # that their nests can be tried one by one where the entry does not compile
    # (see ``export_split``).
    groups: dict[_GroupKey, _Group] = field(default_factory=lambda: {})

    # The entries written so far, by the resolved path of their source, for
    # where a line of a source was written from (see ``EntryNestsExtraction``).
    extractions: dict[str, EntryNestsExtraction] = field(
        default_factory=lambda: {}
    )


@dataclass
class _Group:
    """
    Nests that are tried as one entry, with what every attempt at them shares.
    """

    nodes: Sequence[Base]

    # The statements among which the nests stand.
    sequence: Sequence[Base]

    outer: Outer

    # The first and the last source line of ``nodes``.
    first: int
    last: int

    # The source nodes of the span.
    # Grouping can peel directive prefixes: these are the actual nodes, no
    # manufactured syntax.
    selected: tuple[Base, ...]

    # The nests among ``nodes``.
    loops: list[Base]

    # Filled in by the first attempt (see ``_find_fixed_elements`` and
    # ``_find_sectioned_arrays``).
    fixed: dict[str, list[Base]] | None = None
    sectioned: dict[str, list[Base]] | None = None

    @property
    def all_loops(self) -> bool:
        """
        Tell whether the group is nests and nothing else, such as the
        directives of an OpenMP construct.
        """
        return len(self.loops) == len(self.nodes)


@dataclass
class _Extract:
    """Nests extracted as entry nests, with what the export says of them."""

    extracted: EntryNestsExtraction

    # Where the source of the entry was written.
    path: Path

    # The record of the entry nests, as the export gives it.
    public: EntryNestsRecord

    # The module variables that the block which calls the entry has to import
    # (see ``list_unnamed_imports``).
    imports: list[ModuleImport]

    # The constants evaluated at the call, by resource.
    evaluated: dict[str, str]


class _RoutineScan:
    """
    The walk through the statements of one routine, and the record of those that
    stay host code.
    """

    def __init__(self, setting: ExportSetting, qualified: str) -> None:
        self.setting, self.facts, self.analysis = (
            setting,
            setting.facts,
            setting.facts.analysis,
        )
        self.routine = self.analysis.routines[qualified]
        self.launching, self.asking = setting.launching, setting.asking
        self.caller_handles_access = qualified not in setting.asking
        self.found = Exported()
        self.spans = Spans()

        # Answers about nodes of the tree as the source has it.
        self._answers = NodeAnswers()

    def run(self) -> Exported:
        self.scan(list_host_nodes(self.facts, self.routine))
        return self.found

    def _collect_array_uses(self, nodes: Sequence[Base]) -> ArrayUses:
        return self._answers(
            "array uses",
            nodes,
            lambda: collect_array_uses(
                self.facts, self.routine, nodes, asking=self.asking
            ),
        )

    def _write_runs_condition(self, nodes: Sequence[Base]) -> str | None:
        return self._answers(
            "runs",
            nodes,
            lambda: write_runs_condition(
                self.analysis,
                self.routine,
                nodes,
                self.facts.get_routine_scopes(self.routine),
            ),
        )

    def _collect_structure_fields(
        self, node: Base
    ) -> dict[str, ComponentAccess]:
        return self._answers(
            "structure fields",
            (node,),
            lambda: collect_structure_fields(
                self.analysis, self.routine.scope, node
            ),
        )

    def scan_within(self, loop: Base, outer: Outer) -> None:
        """
        Scan what stands in a loop that the host runs.

        Usually the DO statement is host code and the body is scanned in
        its own right. DO CONCURRENT forbids the impure calls for Host
        access and launching Entries, so keep the whole loop together.
        """
        statement = read_do_statement(loop)
        if any(
            kind_of(item) == "Forall_Header" for item in walk_nodes(statement)
        ):
            self.record_host_statements((loop,), False, outer)
            return

        self.record_host_statements((statement,), False, outer)
        self.scan(tuple(list_loop_body(loop, comments=True)), outer)

    def _collect_reached_arrays(
        self, records: Iterable[HostRecord]
    ) -> dict[str, Binding]:
        """
        Collect the arrays that the called host routines reach.

        That is every array that such a routine, or one it calls, touches
        without being handed it, by its resource.
        """
        # A variable of another routine is that routine's business.
        return {
            root: item["binding"]
            for record in records
            for root, item in record["outside"].items()
            if item["host"] is None
            or (self.routine.qualified + "::").startswith(item["host"] + "::")
        }

    def _list_host_calls(self, name: str) -> list[str]:
        """List what a host routine calls; nothing for any other."""
        record = self.setting.host_routine(name)
        return record["calls"] if record is not None else []

    def _build_reached_item(
        self, root: str, binding: Binding, arrays: Mapping[str, Binding]
    ) -> ArrayItem:
        """
        Build the record of an array that called host routines reach.

        The record gives the name the array has in this routine.
        A component of an object of a module, or an element field of an array
        of one, goes by the name the object or the array has here.

        An element field is recorded as a field of its array, as
        ``list_touched_arrays`` records one, so that the block asks for it by
        where its first value stands. Written as a section of the array, it
        would be handed to the domain as a copy, which the domain does not
        know.
        """
        entity = root.rsplit("::", 1)[-1]
        module = root.split("::", 1)[0]
        variable, separator, component = entity.partition("%")
        here = self.analysis._find_binding(self.routine.scope, variable)

        # An element field is there where its array is.
        element = "element_field" in binding.attributes
        owner = binding.component_object if element else binding

        item: ArrayItem = {
            "name": entity,
            "resource": root,
            "type": binding.dtype,
            "kind": binding.kind,
            "rank": binding.rank,
            "field": element,
            "handed": False,
            "exists": sorted(
                EXISTS[name] for name in owner.attributes if name in EXISTS
            ),
        }
        if element and binding.component_object.rank > 1:
            item["object_rank"] = binding.component_object.rank
        if is_askable_pointer(owner, self.facts.assigned_pointers):
            item["pointer"] = True
        characters = classify_characters(binding)
        if characters is not None:
            item["characters"] = characters

        if root in arrays:
            item["name"] = arrays[root].name
        elif here is not None and here.root == (
            root.split("%", 1)[0] if component else root
        ):
            pass
        elif (
            module in self.analysis.modules
            and root.count("::") == 1
            and not self.routine.qualified.startswith(module + "::")
            and self.analysis.resolver.is_exported(module, variable)
        ):
            alias = make_module_alias(module, variable, root.split("%", 1)[0])
            item.update(
                name=alias + separator + component, use=[module, variable]
            )
        else:
            # A private array, or one a local name hides: it cannot be named
            # here.
            item["unnameable"] = True

        if element:
            # The array is all that stands before the field.
            item["object"] = item["name"].rsplit("%", 1)[0]
        return item

    def _means_array(self, item: ArrayItem, at: Base) -> bool:
        """Tell whether the name of an array means it at a statement."""
        name, resource = item["name"], item["resource"]
        scopes = self.facts.get_routine_scopes(self.routine)
        return not scopes.is_associate_name(
            name.split("%", 1)[0], at
        ) and can_name_resource(
            self.analysis,
            find_source_scope(self.analysis, at, self.routine.scope),
            name,
            resource,
        )

    def collect_uses(self, nodes: Sequence[Base]) -> HostCode:
        """
        Collect what host code uses.

        That is the arrays it touches, its calls, and the arrays the host
        routines it calls may reach.

        ``reached`` lists every array that such a routine, or one it calls,
        touches without being handed it: a module array, or a variable of this
        routine seen by its internal routines. Each comes with the name it has
        here, with the USE that gives it a name here, or as ``unnameable``.
        Which of them count is decided where the selected and the kept arrays
        are known.
        """
        if self.caller_handles_access:
            # The caller handles all Host access for a PURE Routine.
            return {
                "arrays": [],
                "calls": [],
                **build_statement_form(
                    self.facts, self.routine, nodes, conditional_access=False
                ),
            }

        block = bool(nodes) and kind_of(nodes[0]) == "Block_Stmt"
        if block:
            # A declaration names the object it introduces.
            # Only bounds and lengths can read arrays on BLOCK entry.
            nodes = (nodes[0], *list_entry_expressions(get_parent(nodes[0])))

        uses = self._collect_array_uses(nodes)
        records = [
            record
            for name in compute_closure(
                sorted(uses.calls), self._list_host_calls
            )
            if (record := self.setting.host_routine(name)) is not None
        ]

        reached = [
            self._build_reached_item(root, binding, uses.arrays)
            for root, binding in sorted(
                self._collect_reached_arrays(records).items()
            )
        ]
        through = find_table_uses(
            self.analysis, self.routine, nodes, uses.changed
        )
        inside = list_fields_inside(
            self.analysis,
            self.routine,
            nodes,
            through.references,
            named=uses.arrays,
            copied=uses.copied_fields,
        )

        # Storage association can expose a kept field as numeric data.
        # Publish at the call even when the callee checks its dummy by name.
        needs_publication = uses.uses_shared_storage or any(
            record.get("uses_shared_storage") for record in records
        )
        found: HostCode = {
            "arrays": list_touched_arrays(
                uses, find_arrays_to_preserve(self.facts, self.routine, uses)
            ),
            "calls": sorted(uses.calls - {OPAQUE, REENTRANT}),
            **build_statement_form(
                self.facts,
                self.routine,
                nodes,
                conditional_access=True,
            ),
        }

        for item in found["arrays"]:
            root = item["resource"]
            if root in uses.declaration_arguments or root in uses.declarations:
                item["on_entry"] = True
        for root, binding in sorted(uses.declarations.items()):
            if root in uses.arrays:
                continue
            item = self._build_reached_item(root, binding, uses.arrays)
            if item.get("unnameable"):
                found["opaque"] = True
            else:
                item["access"] = "read"
                found["arrays"].append(item)

        # Control can leave where the name of an array that ends means something
        # else, as in ``associate (v => w)``.
        ending = {
            binding.root
            for node in nodes
            for item in walk(node)
            for binding in self.facts.ending_arrays.get(id(item), ())
        }
        for item in found["arrays"]:
            if item["resource"] in ending and not self._means_array(
                item, nodes[0]
            ):
                item["unnameable"] = True

        # A local declaration or USE can hide a different array
        # outside a BLOCK, also when a loop gets one Host access.
        if block or any(
            kind_of(item) == "Block_Construct"
            for node in nodes
            if kind_of(node).endswith("_Construct")
            for item in walk_nodes(node)
        ):
            scope = find_source_scope(
                self.analysis, nodes[0], self.routine.scope
            )
            for item in (*found["arrays"], *reached):
                if item.get("use"):
                    continue
                if not can_name_resource(
                    self.analysis, scope, item["name"], item["resource"]
                ):
                    item["unnameable"] = True

        if not needs_publication and (
            runs := self._write_runs_condition(nodes)
        ):
            found["runs"] = runs

        if reached:
            found["reached"] = reached
        if through.fields:
            found["through"] = through.fields
        if inside:
            found["inside"] = inside
        if uses.addressed:
            found["addressed"] = list_addressed_fields(
                self.analysis, self.routine.scope, uses
            )
        if uses.indirect_allocation or any(
            record.get("indirect_allocation") for record in records
        ):
            found["indirect_allocation"] = True

        # A standalone CALL can launch an Entry and publish at the next
        # host statement.
        # An unsplit loop may read the result in the same span, before
        # another publication is possible.
        may_read_after_launch = (
            needs_publication
            and not (len(nodes) == 1 and kind_of(nodes[0]) == "Call_Stmt")
            and any(name in self.launching for name in uses.calls)
        )
        # A Routine evaluates its bounds before its own Entries, but
        # another call in this statement may already have launched one.
        if uses.declaration_sites and any(
            uses.declaration_sites - {id(site.node)}
            and any(
                name in self.launching for name in site.list_source_targets()
            )
            for node in nodes
            for site in list_call_sites(self.facts, self.routine, node)
        ):
            may_read_after_launch = True

        if (
            may_read_after_launch
            or REENTRANT in uses.calls
            or any(record["reentrant"] for record in records)
        ):
            found["reentrant"] = True

        if (
            needs_publication
            or OPAQUE in uses.calls
            or through.changed
            or any(record["opaque"] for record in records)
        ):
            found["opaque"] = True
        return found

    def describe_host_code(
        self, nodes: Sequence[Base]
    ) -> HostCode | dict[str, Any]:
        """
        Describe how a nest that stays on the host touches arrays.

        The description is for the access the nest then needs. Returns {} if
        that is unknown.
        """
        try:
            return self.collect_uses(nodes)
        except CompilationError:
            return {}

    def record_host_statements(
        self, nodes: Sequence[Base], acknowledged: bool, outer: Outer = ()
    ) -> None:
        """
        Record host code that touches arrays: it runs beside entries that may
        hold newer values.
        """
        used = self.collect_uses(nodes)
        if (
            used["arrays"]
            or used.get("reached")
            or used.get("opaque")
            or used.get("reentrant")
            or used.get("through")
            or used.get("inside")
            or used.get("indirect_allocation")
        ):
            first = min(self.spans(node)[0] for node in nodes)
            last = max(self.spans(node)[1] for node in nodes)
            text = " ".join(write_text_of(node) for node in nodes)

            statement: HostStatement = {
                "routine": self.routine.qualified,
                "source": str(self.routine.scope.path),
                "first_line": first,
                "last_line": last,
                "text": text
                if len(text) <= _QUOTED_LENGTH
                else text[: _QUOTED_LENGTH - len(_CUT)] + _CUT,
                "id": make_host_statement_id(self.routine.qualified, text),
                **used,
                "acknowledged": acknowledged,
            }

            dispatch = nodes[0]
            if "condition" in used:
                statement["condition_uses"] = self.collect_uses(
                    (get_condition(nodes[0]),)
                )
                # Only the taken branch may evaluate an indexed owner,
                # publish for a call or end the stay before re-entry.
                action = get_conditional_statement(nodes[0])
                if (
                    used.get("reentrant")
                    or (kind_of(action) == "Call_Stmt" and used["calls"])
                    or any("owner_checks" in item for item in used["arrays"])
                ) and not shares_lines(list_source_lines(nodes[0])):
                    statement["action_uses"] = self.collect_uses((action,))
                    dispatch = action

            # The test goes around the statement's lines: no other statement
            # may share them.
            if (
                used.get("reentrant")
                and len(nodes) == 1
                and (
                    callback := find_testable_callback(
                        self.facts, self.routine, dispatch
                    )
                )
                and not shares_lines(list_source_lines(nodes[0]))
            ):
                statement["callback"] = callback

            # The statements that open the parts of a construct take their
            # access before the first of them: what stands between them is not
            # theirs.
            if len(nodes) > 1 and all(
                kind_of(node) in CONSTRUCT_HEADERS for node in nodes
            ):
                statement["opens"] = self.spans(nodes[0])[1]

            mark_as_alternative(statement, outer)
            self.found.host_statements.append(statement)

    def scan(self, sequence: Sequence[Base], outer: Outer = ()) -> None:
        """
        Look at the statements of a sequence: nests where they stand together,
        and host code.
        """
        follows: set[int] = set()
        for group in group_entry_nests(sequence, follows):
            nodes = tuple(group) if isinstance(group, tuple) else (group,)
            carries = any(
                is_residency_directive(item)
                for node in nodes
                for item in walk(node)
                if kind_of(item) == "Comment"
            )
            if len(nodes) == 1 and kind_of(nodes[0]) in _OPENED_CONSTRUCTS:
                # The construct's own statements (its conditions, selectors) are
                # host code as well.
                # A directive inside the construct is about what stands there,
                # not about them.
                self.record_host_statements(
                    tuple(
                        item
                        for item in nodes[0].content
                        if kind_of(item) in CONSTRUCT_HEADERS
                    ),
                    id(nodes[0]) in follows,
                    outer,
                )
                self.scan(tuple(list_children(nodes[0])), outer)
            elif (
                any(kind_of(node) == DO_CONSTRUCT for node in nodes)
                and not carries
            ):
                self.record_nests(nodes, sequence, outer)
            elif (
                len(nodes) == 1
                and kind_of(nodes[0]) == DO_CONSTRUCT
                and is_around_nests(self.facts, nodes[0], conditional=True)
                and not is_host_stated(nodes[0])
            ):
                # A loop around nests, with directives between them or around
                # them: the host runs it.
                self.scan_within(nodes[0], outer)
            elif len(nodes) == 1 and kind_of(nodes[0]) == "Type_Guard_Stmt":
                # The guards need only the selector's descriptor.
                # No Host access can precede a branch.
                continue
            elif len(nodes) == 1 and kind_of(nodes[0]) in CONSTRUCT_HEADERS:
                # A statement that opens a part of the construct being looked
                # into: recorded with the others.
                continue
            else:
                self.record_host_statements(
                    nodes,
                    id(nodes[0]) in follows or any(map(_manages_access, nodes)),
                    outer,
                )

    def record_nests(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer = ()
    ) -> None:
        """
        Record the nests as host code, or look into a loop in which entries run.

        Nests next to each other count one by one; an OpenMP construct, with
        its directives, as a whole.
        """
        whole = any(kind_of(node) != DO_CONSTRUCT for node in nodes)
        for group in (
            (tuple(nodes),) if whole else tuple((node,) for node in nodes)
        ):
            if len(group) == 1 and holds_entries(
                self.facts, self.routine, group[0], self.launching, False
            ):
                self.scan_within(group[0], outer)
            else:
                self.record_host_statements(group, False, outer)


class _SelectedRoutine(_RoutineScan):
    """
    A selected routine: its nests become entries, or are recorded with why they
    stay with the host.
    """

    def __init__(self, setting: ExportSetting, qualified: str) -> None:
        super().__init__(setting, qualified)
        self.handed = find_handed_parts(self.facts, self.routine)

    def record_nests(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer = ()
    ) -> None:
        """
        Export nests as an entry, or record why they stay with the host.

        Nests over different arrays of derived type bind, and are skipped
        when empty, separately. A loop from part to part of an array is the
        host's, and what stands in it binds the part of each iteration: the
        nests beside it are entries without it.
        """
        # Open SELECT TYPE for Host access, but keep its Nests on the host.
        # Entry extraction lacks the type guard's local bindings.
        if any(
            kind_of(node) == "Select_Type_Construct"
            for node in walk_ancestors(nodes[0])
        ):
            super().record_nests(nodes, sequence, outer)
            return

        subgroups = (
            self._split_into_subgroups(nodes) if len(nodes) > 1 else None
        )
        if subgroups is not None:
            for subgroup in subgroups:
                self.record_nests(subgroup, sequence, outer)
            return

        group = self._make_candidate(nodes, sequence, outer)
        if self.caller_handles_access:
            self._record_rejection(
                group, "PURE Routine cannot call the resident runtime"
            )
            return

        if len(group.loops) > 1:
            self.setting.groups.setdefault(
                _GroupKey(self.routine.qualified, group.first, group.last),
                group,
            )

        if (
            len(nodes) == 1
            and len(group.loops) == 1
            and is_over_parts_of_nests(self.facts, self.routine, nodes[0])
            and self.descend(nodes[0], outer)
        ):
            return

        self._attempt(group)

    def _split_into_subgroups(
        self, nodes: Sequence[Base]
    ) -> list[Sequence[Base]] | None:
        """
        Split the nests into the groups that are exported apart.

        Returns None where the nests are tried as one entry.
        """
        objects = [
            frozenset(
                access.root_binding.root
                for access in self._collect_structure_fields(node).values()
            )
            for node in nodes
        ]
        if len(set(objects)) > 1:
            return _split_into_runs(
                nodes, lambda start, index: objects[index] != objects[start]
            )

        # A loop from part to part of an array runs on the host, and a nest that
        # the preparation split off another is an entry of its own (see
        # ``ALONE_MARKER``).
        apart = [
            kind_of(node) == DO_CONSTRUCT
            and (
                is_over_parts_of_nests(self.facts, self.routine, node)
                or any(
                    ALONE_MARKER.search(text)
                    for text in list_do_line_comments(node)
                )
            )
            for node in nodes
        ]
        if any(apart):
            return _split_into_runs(
                nodes, lambda start, index: apart[index] or apart[start]
            )
        return None

    def _make_candidate(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer
    ) -> _Group:
        """Make the group of the nests, with their span and its source nodes."""
        first = min(self.spans(node)[0] for node in nodes)
        last = max(self.spans(node)[1] for node in nodes)
        selected = tuple(
            node
            for node in sequence
            if first <= self.spans(node)[0] and self.spans(node)[1] <= last
        )
        return _Group(
            nodes,
            sequence,
            outer,
            first,
            last,
            selected,
            [node for node in nodes if kind_of(node) == DO_CONSTRUCT],
        )

    def _find_fixed_elements(self, group: _Group) -> dict[str, list[Base]]:
        """
        Find the elements of the group that are one value for the whole entry
        (see ``find_fixed_elements``).
        """
        if group.fixed is None:
            group.fixed = {}
            if group.all_loops:
                try:
                    uses = self._collect_array_uses(group.selected)
                except CompilationError:
                    return group.fixed
                group.fixed = find_fixed_elements(
                    self.facts, self.routine, group.selected, uses
                )
        return group.fixed

    def _find_sectioned_arrays(self, group: _Group) -> dict[str, list[Base]]:
        """
        Find the arrays of which the group uses one part that the program hands
        on (see ``find_fixed_sections``).
        """
        if group.sectioned is None:
            group.sectioned = (
                find_fixed_sections(
                    self.facts,
                    self.routine,
                    group.selected,
                    self.handed,
                    self._find_fixed_elements(group),
                )
                if group.all_loops
                else {}
            )
        return group.sectioned

    def _attempt(
        self, group: _Group, parts: bool = True, without: Sequence[Base] = ()
    ) -> None:
        """
        Try to export the group as one entry, and record what becomes of it.

        Elements that are one value for the whole entry are read at the call
        and passed as scalars. With ``parts``, a part of an array that the
        program hands on as an array is bound as that array.

        A branch of the nests that only the host can run, and that scalars
        decide which the nests leave alone, is no part of the entry:
        ``if (viscosity <= 0) call error_stop(...)`` keeps a nest from the
        device for a case that a right run never meets. The entry is made of
        the nests without the branch and called only where its condition
        does not hold (the entry's ``unless``); where it holds, the original
        statements run. ``without`` names further such branches, by the
        statements that open them: where the nests cannot be exported, each
        is tried, since what stands in the way may be in one of them.
        """
        nodes = group.nodes
        fixed = self._find_fixed_elements(group)
        sectioned = self._find_sectioned_arrays(group) if parts else {}
        edits = TreeEdits(self.routine)
        values = replace_with_scalars(edits, self.analysis, self.routine, fixed)
        sections = rewrite_as_sections(
            edits, self.analysis, self.routine, sectioned
        )
        decided = DecidedBranches(
            self.facts, self.routine, group.selected, self.launching
        )
        unless = (
            decided.take_out(
                edits, [*(decided.find_host_only_branches() or ()), *without]
            )
            if group.all_loops
            else []
        )

        try:
            extract = self._extract(group, sectioned, sections)
            if extract is None:
                # A routine that the nests call names the whole array: the entry
                # binds it once, as that.
                edits.undo()
                self._attempt(group, False, without)
                return
        except CompilationError as error:
            edits.undo()
            self._retry_or_reject(
                group, error, parts, without, bool(sectioned), decided
            )
            return

        edits.undo()
        entry = self._build_entry_record(
            group, extract, values, sections, unless
        )
        self.found.entries.append(entry)
        if len(nodes) == 1 and is_around_nests(self.facts, nodes[0]):
            # Whether the loop runs its iterations independently is decided when
            # the entry is compiled.
            # In case it does not, its body is exported as well, to be used
            # then.
            entry["descends"] = True
            if not self.descend(
                nodes[0], (*group.outer, (group.first, group.last))
            ):
                del entry["descends"]

    def _extract(
        self,
        group: _Group,
        sectioned: Collection[str],
        sections: Mapping[str, PartRecord],
    ) -> _Extract | None:
        """
        Extract the nests of the group, as the tree has them, and write their
        source.

        None where a routine that the nests call names the whole of an array of
        which the entry was to bind a part (``sectioned``).
        """
        selected = group.selected
        extracted = extract_entry_nests(
            self.analysis,
            self.routine,
            selected,
            scopes=self.facts.get_routine_scopes(self.routine),
            preceding=collect_preceding(self.routine, selected, self.spans),
            spans=self.spans,
            readable=lambda parameter: is_readable_scalar(
                self.analysis, self.routine, parameter
            ),
        )
        if any(binding.root in sectioned for binding in extracted.bindings):
            return None

        path = extracted.write(self.setting.directory)
        self.setting.extractions[str(path.resolve())] = extracted
        public = extracted.make_record()
        fields = collect_structure_fields(
            self.analysis, self.routine.scope, selected
        )
        check_lists_as_bound(
            fields,
            follow_nests(self.facts, self.routine, selected),
            public["written_resources"],
        )
        self._annotate_resources(public["resources"], group, sections, fields)
        self._check_threads(public["resources"], selected, sections)
        imports = self.list_unnamed_imports(public["resources"])
        return _Extract(
            extracted, path, public, imports, dict(extracted.evaluated)
        )

    def _check_threads(
        self,
        resources: Iterable[ResourceRecord],
        nodes: Sequence[Base],
        sections: Mapping[str, PartRecord],
    ) -> None:
        """Check that Nests use each array that a thread may use beside them."""
        arrays = get_thread_arrays(self.facts)
        shared: set[str] = set()
        for item in resources:
            if not arrays.may_hold(self.analysis, self.routine, item):
                continue
            # One copy of the field stands for all elements of an array.
            # The thread's object may be one that no iteration uses.
            if "element_field" in item["attributes"]:
                raise CompilationError(
                    f"a thread may still use an element of {item['resource']}"
                )
            shared.add(item["resource"])
        if not shared:
            return

        used = find_used_arrays(
            self.analysis,
            self.routine,
            nodes,
            self.facts.get_routine_scopes(self.routine),
        )
        for resource in sorted(shared - used):
            section = sections.get(resource)
            if section is None or section["resource"] not in used:
                raise CompilationError(
                    f"a thread may still use {resource}, which an iteration may leave alone"
                )

    def _annotate_resources(
        self,
        resources: Iterable[ResourceRecord],
        group: _Group,
        sections: Mapping[str, PartRecord],
        fields: Mapping[str, ComponentAccess],
    ) -> None:
        """
        Say of the resources of an entry what the splice and the audit have to
        know beyond their bindings.

        A resource may stand for a ``part`` of an array, be named only under
        conditions (``conditional``), be a component ``of`` a type, and a
        field of a list ``may_be`` a field of the arrays that the list may be.
        """
        selected = group.selected
        records = {item["resource"]: item for item in resources}
        for resource, section in sections.items():
            if resource in records:
                records[resource]["part"] = section

        for resource in (
            find_arrays_under_conditions(self.analysis, self.routine, selected)
            if group.all_loops
            else ()
        ):
            if resource in records and "part" not in records[resource]:
                records[resource]["conditional"] = True

        # An array that one object holds as a component: host code may reach it
        # through any object of the type, by whatever way.
        for reference in (
            item for node in selected for item in walk(node, Data_Ref)
        ):
            access = find_known_access(
                self.analysis, self.routine.scope, reference
            )
            if (
                access is not None
                and access.binding.root in records
                and access.binding.rank
                and "element_field" not in access.binding.attributes
            ):
                for name, whole in list_fields_reached(
                    self.analysis, self.routine, reference
                ):
                    if whole:
                        records[access.binding.root]["of"] = name

        for resource, access in fields.items():
            typename = DERIVED_TYPE.fullmatch(
                str(access.root_binding.dtype).lower()
            )
            if resource not in records or typename is None:
                continue

            # What the field is a field of, for host code that reaches it in
            # ways of its own.
            records[resource]["of"] = typename[1] + "%" + "%".join(access.path)
            schema = self.analysis.derived_types.resolve(
                access.root_binding.declaring_scope or self.routine.scope,
                typename[1],
            )
            if schema is not None:
                records[resource]["field_origin"] = write_field_origin(
                    schema, "%".join(access.path)
                )

            if "list" in access.root_binding.attributes:
                records[resource]["may_be"] = list_same_fields(
                    self.analysis, access
                )

    def _retry_or_reject(
        self,
        group: _Group,
        error: CompilationError,
        parts: bool,
        without: Sequence[Base],
        sectioned: bool,
        decided: DecidedBranches,
    ) -> None:
        """
        Go on after nests could not be exported as they were tried: try them
        another way, or reject them.

        In this order: with the arrays whole, where parts of arrays were
        bound (``sectioned``); without one of the branches that fixed
        scalars decide; each nest on its own; as a loop that the host runs,
        with what stands in its body looked at in its own right.
        """
        if sectioned:
            # The nests may be an entry with the arrays whole.
            self._attempt(group, False, without)
            return

        if without:
            return

        if group.all_loops:
            # What stands in the way may be in a branch that fixed scalars
            # decide: the nests without it.
            entries = len(self.found.entries)
            for header in decided.list_all()[:BRANCH_TRIALS]:
                self._attempt(group, parts, (header,))
                if len(self.found.entries) > entries:
                    return

        self._split_or_reject(group, error)

    def _split_or_reject(self, group: _Group, error: CompilationError) -> None:
        """Try independent Nests separately before recording the rejection."""
        nodes, outer = group.nodes, group.outer

        # A larger interface can expose an unsupported association
        # even when its individual source nests remain exportable.
        if len(nodes) > 1 and group.all_loops:
            for node in nodes:
                self.record_nests((node,), group.sequence, outer)
            return

        if (
            len(nodes) == 1
            and (
                is_around_nests(self.facts, nodes[0])
                or isinstance(error, ListChosenInside)
                or holds_entries(
                    self.facts, self.routine, nodes[0], self.launching, True
                )
            )
            and self.descend(nodes[0], outer)
        ):
            # Not a nest but a loop around nests, or around calls that come to
            # entries, such as an iteration, a time loop, a loop over the
            # directions or one from list to list: the host runs it, and what
            # stands in its body is looked at in its own right.
            return

        reason = str(error)
        if isinstance(error, (ListChosenInside, ListChosenByHelper)):
            reason = ListChoiceReason(reason)
        elif isinstance(error, IncomingScalarReads):
            reason = IncomingReadReason(reason)

        self._record_rejection(group, reason)

    def _record_rejection(self, group: _Group, reason: str) -> None:
        """Record why a span stays on the host and any access it needs."""
        self.found.rejected.append(
            make_rejection(
                {
                    "routine": self.routine.qualified,
                    "source": str(self.routine.scope.path),
                    "first_line": group.first,
                    "last_line": group.last,
                    "reason": reason,
                },
                group.outer,
                self.describe_host_code(group.nodes),
            )
        )

    def _list_structures(
        self, nodes: Sequence[Base], spelled: Mapping[str, str]
    ) -> list[Structure]:
        """
        List the arrays of derived type whose fields the nests use, each under
        the name the nests give it.
        """
        fields: dict[str, ComponentAccess] = {}
        for node in nodes:
            fields.update(self._collect_structure_fields(node))
        objects = {
            access.root_binding.root: access.root_binding
            for access in fields.values()
        }
        structures: list[Structure] = []
        for root, binding in sorted(objects.items()):
            table = root.split("(", 1)[0]

            # A list is named through its table, as the nests write it.
            name = (
                spelled[table] + binding.name[binding.name.index("(") :]
                if "list" in binding.attributes and table in spelled
                else spelled.get(
                    root,
                    binding.name
                    if "list" in binding.attributes
                    else root.rsplit("::", 1)[-1],
                )
            )

            # An array that may not be there is asked whether it is before
            # anything is asked of its size, and one whose elements may stand
            # apart whether they do not: a field is bound as every so many
            # bytes.
            there = [
                EXISTS[flag]
                for flag in ("pointer", "allocatable", "optional")
                if flag in binding.attributes
            ]
            structure: Structure = {"name": name, "resource": root}
            if there:
                structure["exists"] = there[0]
            if not binding.contiguous:
                structure["apart"] = True
            structures.append(structure)
        return structures

    def _build_entry_record(
        self,
        group: _Group,
        extract: _Extract,
        values: Mapping[str, str],
        sections: Mapping[str, PartRecord],
        unless: list[str],
    ) -> EntryNests:
        """Build the record of nests that were exported as an entry."""
        nodes, loops, fixed = (
            group.nodes,
            group.loops,
            self._find_fixed_elements(group),
        )
        extracted, imports = extract.extracted, extract.imports
        arrays_named = {
            root: str(references[0].items[0])
            for root, references in fixed.items()
        }

        # Variables that a USE renamed: the call names them as the nests do.
        # An element passed as a value is named as the nests write it.
        spelled = {
            **values,
            **extract.evaluated,
            **{
                module + "::" + entity: alias
                for module, entity, alias in imports
            },
        }
        for node in nodes:
            for name in walk(node, Name):
                binding = self.analysis._find_binding(self.routine.scope, name)
                if (
                    binding is not None
                    and rename_binding_as_written(binding, name) is not binding
                ):
                    spelled[binding.root] = str(name)

        structures = self._list_structures(nodes, spelled)
        runs = self._write_runs_condition(nodes)

        # A check of index values names the array and all its subscripts, and
        # stands for the part the entry binds.
        standing = {
            section["resource"]: resource
            for resource, section in sections.items()
        }
        checked_tuples: list[CheckedTuple] = []
        for checked_tuple in list_indirect_writes(
            self.facts,
            self.routine,
            loops,
            extract.public,
            called_in_loop=self.routine.qualified
            in self.setting.called_in_loops,
            spelled=spelled,
        ):
            updated = checked_tuple.copy()
            updated["resource"] = standing.get(
                updated["resource"], updated["resource"]
            )
            checked_tuples.append(updated)
        record: EntryNests = {
            "routine": self.routine.qualified,
            "source": str(self.routine.scope.path),
            "input_path": str(extract.path.resolve()),
            **extract.public,
            "source_loop_spans": [list(self.spans(node)) for node in loops],
            "structures": structures,
            "checked_tuples": checked_tuples,
            # For the case that the entry does not compile and the nests stay
            # host code.
            "host_code": self.describe_host_code(nodes),
        }

        # Where no nest has an iteration, there is nothing to bind and nothing
        # to launch.
        if runs:
            record["runs"] = runs

        # The conditions of the branches that were left to the host: the entry
        # is not for them.
        if unless:
            record["unless"] = unless
        if spelled:
            record["spelled"] = spelled
        if imports:
            record["imports"] = imports

        # Arrays whose elements the call reads on the host: their values must be
        # there.
        if fixed or extracted.valued:
            record["observed"] = sorted(
                {*(arrays_named[root] for root in fixed), *extracted.valued}
            )
        if extracted.own_valued:
            record["observed_if_kept"] = dict(extracted.own_valued)

        mark_as_alternative(record, group.outer)
        return record

    def descend(self, loop: Base, outer: Outer) -> bool:
        """
        Look at what stands in a loop in its own right, where that is worth the
        host's running the loop.

        It is where a nest in the loop becomes an entry, or where the loop calls
        a routine whose statements ask the domain where they stand (a selected
        or a followed one). A loop with neither would only ask the domain for
        its arrays in every iteration, down to every point: it is one piece of
        host code. Returns False for it, with nothing recorded.
        """
        mark = self.found.mark()
        self.scan_within(loop, outer)
        if len(self.found.entries) > mark.entries or any(
            name in self.asking
            for name in list_callees(self.facts, self.routine, loop)
        ):
            return True

        self.found.rollback(mark)
        return False

    def list_unnamed_imports(
        self, resources: Iterable[Mapping[str, Any]]
    ) -> list[ModuleImport]:
        """
        List the module variables among an entry's resources that have no name
        in the routine of its nests.

        A routine that the nests call names the variables of its own module,
        which the calling routine need not see. Each comes as (module, name, a
        name for it here) for the USE of the block that calls the entry. One
        that its module keeps private, or that another name hides here, cannot
        be handed to an entry from here: that raises a ``CompilationError``.
        """
        found: dict[str, ModuleImport] = {}
        for resource in resources:
            # An element that comes as a value, or a field of a list, is named
            # through its array.
            root = re.split(r"[%(]", resource["resource"], maxsplit=1)[0]
            module, _, entity = root.partition("::")
            if (
                "::" in entity
                or module not in self.analysis.modules
                or root in found
            ):
                continue

            here = self.analysis._find_binding(self.routine.scope, entity)
            if (
                here is not None
                and here.root == root
                or any(
                    binding.root == root
                    for binding in self.routine.scope.bindings.values()
                )
            ):
                continue

            if self.routine.qualified.startswith(
                module + "::"
            ) or not self.analysis.resolver.is_exported(module, entity):
                raise CompilationError(
                    "a variable of a routine the nest calls has no name here: "
                    + root
                )

            found[root] = [
                module,
                entity,
                make_module_alias(module, entity, root),
            ]
        return [found[root] for root in sorted(found)]


class _SplitRoutine(_SelectedRoutine):
    """
    A selected routine of which only the nests of some spans are exported again,
    each on its own.
    """

    def __init__(
        self,
        setting: ExportSetting,
        qualified: str,
        splitting: Collection[tuple[int, int]],
    ) -> None:
        super().__init__(setting, qualified)
        self.splitting = splitting

    def run(self) -> Exported:
        # Each nest of a group that was tried as one entry, where the group
        # stands: at the top of the routine, in a loop that the host runs or in
        # the body of one that is an entry in its own right.
        for first, last in sorted(self.splitting):
            group = self.setting.groups.get(
                _GroupKey(self.routine.qualified, first, last)
            )
            if group is None:
                continue

            for node in group.loops:
                self.record_nests(
                    (node,), group.sequence, (*group.outer, (first, last))
                )
        return self.found


def export_selected(setting: ExportSetting, qualified: str) -> Exported:
    """
    Export a selected routine: its entries, rejected nests and host statements.
    """
    return _SelectedRoutine(setting, qualified).run()


def export_unchanged(
    facts: ExportFacts, routine: Routine, reason: str
) -> Exported:
    """
    Export a **Threaded routine** as written: its nests and the assignments
    that can become nests, each rejected for the ``reason``.

    One with neither is rejected as a whole. Its callers handle all Host
    access.
    """
    execution = routine.execution
    if execution is None:
        return Exported()

    names = facts.get_call_model().scopes[routine.qualified].names
    nests = [
        *(
            node
            for node in walk(execution)
            if is_do_construct(node)
            and not any(map(is_do_construct, walk_ancestors(node)))
        ),
        *list_array_assignments(execution, names),
    ]
    spans = sorted(map(read_statement_span, nests or [execution]))
    return Exported(
        rejected=[
            make_rejection(
                {
                    "routine": routine.qualified,
                    "source": str(routine.scope.path),
                    "first_line": first,
                    "last_line": last,
                    "reason": reason,
                },
                (),
                {
                    "arrays": [],
                    "calls": [],
                    "kind": "statements",
                    "leaves": False,
                },
            )
            for first, last in spans
        ]
    )


def export_followed(setting: ExportSetting, qualified: str) -> Exported:
    """
    Export a routine that selected code calls: its host statements, its nests
    among them.
    """
    return _RoutineScan(setting, qualified).run()


def export_split(
    setting: ExportSetting, qualified: str, spans: Collection[tuple[int, int]]
) -> Exported:
    """
    Export the nests of the given spans of a selected routine, each as an entry
    of its own.
    """
    return _SplitRoutine(setting, qualified, spans).run()
