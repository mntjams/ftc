"""The export of one procedure: its loop nests as entries, and the statements that stay host code.

A selected procedure gives its nests as entries. A followed one keeps its
nests on the host, and only its statements are looked at. A split export
gives the nests of one span again, each on its own.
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

from fparser.two.Fortran2003 import Call_Stmt, Data_Ref, Name, Part_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import ComponentAccess
from compiler.frontend.source_effects import Binding, PartRecord
from compiler.frontend.syntax import children_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.numerical import known_access
from compiler.scopes.reach import closure
from compiler.scopes.region_context import original_region_context
from compiler.scopes.regions import extract_region
from compiler.scopes.resident_calls import callees
from compiler.scopes.resident_facts import ExportFacts, NodeAnswers
from compiler.scopes.resident_followed import HostRecord
from compiler.scopes.resident_index_writes import indirect_writes
from compiler.scopes.resident_loops import (
    around_nests,
    holds_entries,
    host_stated,
    parts_of_nests,
    runs_condition,
)
from compiler.scopes.resident_parts import (
    as_sections,
    fixed_sections,
    handed_parts,
)
from compiler.scopes.resident_records import (
    ArrayItem,
    EntryRegion,
    HostCode,
    HostStatement,
    HostUses,
    LineSpans,
    ModuleImport,
    RegionRecord,
    Rejection,
    ResourceRecord,
    Structure,
)
from compiler.scopes.resident_syntax import (
    CONSTRUCT_HEADERS,
    DERIVED_TYPE,
    DO_CONSTRUCT,
    EXISTS,
    OPAQUE,
    do_statement,
    module_alias,
    short_id,
    text_of,
)
from compiler.scopes.resident_tree_edits import TreeEdits
from compiler.scopes.resident_uses import (
    ArrayUses,
    ListChosenInside,
    array_uses,
    fields_inside,
    fields_reached,
    lists_as_bound,
    same_fields,
    spelled_binding,
    statement_form,
    structure_fields,
    through_tables,
    touched_arrays,
)
from compiler.scopes.resident_values import (
    BRANCH_TRIALS,
    DecidedBranches,
    as_values,
    fixed_elements,
    readable_scalar,
    under_conditions,
)
from compiler.scopes.segments import (
    Group,
    Spans,
    directive,
    grouped_nodes,
    is_residency_directive,
    loop_body,
)

if TYPE_CHECKING:
    from compiler.scopes.regions import RegionExtraction

# The most characters of host statements that their record quotes, and what stands for the rest.
_QUOTED_LENGTH = 240
_CUT = "..."
# The constructs whose own statements are host code and whose parts are looked at one by one.
_OPENED_CONSTRUCTS = frozenset(
    {"If_Construct", "Associate_Construct", "Block_Construct", "Case_Construct"}
)
# The spans of the loops that exported code stands in for, outermost first (see ``as_alternative``).
Outer = tuple[tuple[int, int], ...]


def entry_groups(
    sequence: Sequence[Base], acknowledged: set[int]
) -> Iterator[Group]:
    """Share an entry across adjacent serial nests in one control region.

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
        nonlocal follows_directive
        if follows_directive:
            acknowledged.add(
                id(group[0] if isinstance(group, tuple) else group)
            )
        follows_directive = False
        return group

    for group in grouped_nodes(sequence):
        if (
            not isinstance(group, tuple)
            and kind_of(group) == "Comment"
            and directive(group) is None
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
                directive(node) is not None or is_residency_directive(node)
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


def host_statement_id(procedure: str, text: str) -> str:
    """The id of statements of a procedure that stay host code: stable while both keep their text."""
    return short_id(procedure + "\n" + text)


def as_alternative(outer: Sequence[tuple[int, int]]) -> dict[str, LineSpans]:
    """Marks what is used only where the loops of the given spans did not compile as entries."""
    return {"alternative_of": [list(span) for span in outer]} if outer else {}


def _runs_between(
    nodes: Sequence[Base], ends: Callable[[int, int], bool]
) -> list[Sequence[Base]]:
    """The nodes in runs: the run that starts at ``start`` ends before the first ``index`` of which ``ends`` holds."""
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
    """What one procedure holds: its entries, rejected nests and host statements."""

    entries: list[EntryRegion] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    host_statements: list[HostStatement] = field(default_factory=list)

    def mark(self) -> _Mark:
        return _Mark(
            len(self.entries), len(self.rejected), len(self.host_statements)
        )

    def rollback(self, mark: _Mark) -> None:
        """Forget the rejections and host statements recorded since ``mark``."""
        del self.rejected[mark.rejected :]
        del self.host_statements[mark.host_statements :]


@dataclass(frozen=True)
class ExportSetting:
    """What the exports of all procedures of one export share."""

    facts: ExportFacts
    # Where the sources of the entries go.
    directory: Path
    # What a procedure outside the selection does with arrays (see ``host_procedure_records``).
    host_procedure: Callable[[str], HostRecord | None]
    # The procedures in whose calls an entry may run (see ``launching_procedures``).
    launching: Collection[str]
    # The procedures whose statements ask the domain where they stand: the selected and the followed ones.
    asking: Collection[str]
    # The groups of nests that were tried as one entry, by procedure and span, so that their nests can be
    # tried one by one where the entry does not compile (see ``export_split``).
    groups: dict[tuple[str, int, int], _Group] = field(
        default_factory=lambda: {}
    )


@dataclass
class _Group:
    """Nests that are tried as one entry, with what every attempt at them shares."""

    nodes: Sequence[Base]
    # The statements among which the nests stand.
    sequence: Sequence[Base]
    outer: Outer
    first: int
    last: int
    # The source nodes of the span. Grouping can peel directive prefixes: these are the actual nodes, no
    # manufactured syntax.
    selected: tuple[Base, ...]
    loops: list[Base]
    # Filled in by the first attempt (see ``_fixed`` and ``_sectioned``).
    fixed: dict[str, list[Base]] | None = None
    sectioned: dict[str, list[Base]] | None = None

    @property
    def all_loops(self) -> bool:
        """Whether the group is nests and nothing else, such as the directives of an OpenMP construct."""
        return len(self.loops) == len(self.nodes)


@dataclass
class _Extract:
    """Nests extracted as a region, with what the export says of it."""

    extracted: RegionExtraction
    path: Path
    public: RegionRecord
    imports: list[ModuleImport]
    # The constants evaluated at the call, by resource.
    evaluated: dict[str, str]


class _ProcedureScan:
    """The walk through the statements of one procedure, and the record of those that stay host code."""

    def __init__(self, setting: ExportSetting, procedure: str) -> None:
        self.setting, self.facts, self.analysis = (
            setting,
            setting.facts,
            setting.facts.analysis,
        )
        self.procedure, self.routine = (
            procedure,
            self.analysis.routines[procedure],
        )
        self.launching, self.asking = setting.launching, setting.asking
        self.found = Exported()
        self.spans = Spans()
        # Answers about nodes of the tree as the source has it.
        self._answers = NodeAnswers()

    def run(self) -> Exported:
        self.scan(tuple(children_of(self.routine.execution)))
        return self.found

    def nests(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer = ()
    ) -> None:
        """Record what becomes of loop nests that stand next to each other among the statements ``sequence``."""
        raise NotImplementedError

    def _array_uses(self, nodes: Sequence[Base]) -> ArrayUses:
        return self._answers(
            "array uses",
            nodes,
            lambda: array_uses(self.facts, self.routine, nodes),
        )

    def _runs(self, nodes: Sequence[Base]) -> str | None:
        return self._answers(
            "runs",
            nodes,
            lambda: runs_condition(self.analysis, self.routine, nodes),
        )

    def _structure_fields(self, node: Base) -> dict[str, ComponentAccess]:
        return self._answers(
            "structure fields",
            (node,),
            lambda: structure_fields(self.analysis, self.routine.scope, node),
        )

    def within(self, loop: Base, outer: Outer) -> None:
        """Look at what stands in a loop that the host runs: its DO statement, and its body in its own right."""
        self.host((do_statement(loop),), False, outer)
        self.scan(tuple(loop_body(loop, comments=True)), outer)

    def _reached_by(self, calls: Iterable[str]) -> dict[str, Binding]:
        """Every array that a host procedure behind ``calls``, or one it calls, touches without being handed it."""
        records = [
            record
            for name in closure(sorted(calls), self._host_calls)
            if (record := self.setting.host_procedure(name)) is not None
        ]
        # A variable of another procedure is that procedure's business.
        return {
            root: item["binding"]
            for record in records
            for root, item in record["outside"].items()
            if item["host"] is None
            or (self.procedure + "::").startswith(item["host"] + "::")
        }

    def _host_calls(self, name: str) -> list[str]:
        """What a host procedure calls; nothing for any other."""
        record = self.setting.host_procedure(name)
        return record["calls"] if record is not None else []

    def _reached_item(
        self, root: str, binding: Binding, arrays: Mapping[str, Binding]
    ) -> ArrayItem:
        """The record of an array that called host procedures reach, with the name it has in this procedure.

        A component of an object of a module goes by the name the object has here.
        """
        entity = root.rsplit("::", 1)[-1]
        module = root.split("::", 1)[0]
        variable, separator, component = (
            entity.partition("%")
            if "element_field" not in binding.attributes
            else (entity, "", "")
        )
        here = self.analysis._binding(self.routine.scope, variable)
        item: ArrayItem = {
            "name": entity,
            "resource": root,
            "type": binding.dtype,
            "kind": binding.kind,
            "rank": binding.rank,
            "field": False,
            "handed": False,
            "exists": sorted(
                EXISTS[name] for name in binding.attributes if name in EXISTS
            ),
        }
        if root in arrays:
            item["name"] = arrays[root].name
        elif here is not None and here.root == (
            root.split("%", 1)[0] if component else root
        ):
            pass
        elif (
            module in self.analysis.modules
            and root.count("::") == 1
            and not self.procedure.startswith(module + "::")
            and self.analysis._exported(self.analysis.modules[module], variable)
        ):
            alias = module_alias(module, variable, root.split("%", 1)[0])
            item.update(
                name=alias + separator + component, use=[module, variable]
            )
        else:
            # A private array, or one a local name hides: it cannot be named here.
            item["unnameable"] = True
        return item

    def uses(self, nodes: Sequence[Base]) -> HostUses:
        """The arrays host code touches, its calls, and the arrays the host procedures it calls may reach.

        ``reached`` lists every array that such a procedure, or one it
        calls, touches without being handed it: a module array, or a
        variable of this procedure seen by its internal procedures. Each
        comes with the name it has here, with the USE that gives it a
        name here, or as ``unnameable``. Which of them count is decided
        where the selected and the kept arrays are known.
        """
        arrays, calls, elsewhere, written, released, sections = (
            self._array_uses(nodes)
        )
        reached = [
            self._reached_item(root, binding, arrays)
            for root, binding in sorted(self._reached_by(calls).items())
        ]
        through = through_tables(self.analysis, self.routine, nodes)
        inside = fields_inside(
            self.analysis, self.routine, nodes, through.references
        )
        return {
            "arrays": touched_arrays(
                arrays, written, released, elsewhere, sections
            ),
            "calls": sorted(calls - {OPAQUE}),
            **({"reached": reached} if reached else {}),
            **({"through": through.fields} if through.fields else {}),
            **({"inside": inside} if inside else {}),
            **({"opaque": True} if OPAQUE in calls or through.assigned else {}),
        }

    def host_code(self, nodes: Sequence[Base]) -> HostCode | dict[str, Any]:
        """How a nest that stays on the host touches arrays, for the access it then needs; {} if unknown."""
        try:
            return {
                **self.uses(nodes),
                **statement_form(nodes),
                **({"runs": runs} if (runs := self._runs(nodes)) else {}),
            }
        except CompilationError:
            return {}

    def host(
        self, nodes: Sequence[Base], acknowledged: bool, outer: Outer = ()
    ) -> None:
        """Record host code that touches arrays: it runs beside entries that may hold newer values."""
        used = self.uses(nodes)
        if (
            used["arrays"]
            or used.get("reached")
            or used.get("opaque")
            or used.get("through")
            or used.get("inside")
        ):
            first = min(self.spans(node)[0] for node in nodes)
            last = max(self.spans(node)[1] for node in nodes)
            text = " ".join(text_of(node) for node in nodes)
            self.found.host_statements.append(
                {
                    "procedure": self.procedure,
                    "source": str(self.routine.scope.path),
                    "first_line": first,
                    "last_line": last,
                    "text": text
                    if len(text) <= _QUOTED_LENGTH
                    else text[: _QUOTED_LENGTH - len(_CUT)] + _CUT,
                    "id": host_statement_id(self.procedure, text),
                    **used,
                    **statement_form(nodes),
                    "acknowledged": acknowledged,
                    # The statements that open the parts of a construct take their access before the first of
                    # them: what stands between them is not theirs.
                    **(
                        {"opens": self.spans(nodes[0])[1]}
                        if len(nodes) > 1
                        and all(
                            kind_of(node) in CONSTRUCT_HEADERS for node in nodes
                        )
                        else {}
                    ),
                    # Loops that do not run need nothing.
                    **({"runs": runs} if (runs := self._runs(nodes)) else {}),
                    **as_alternative(outer),
                }
            )

    def scan(self, sequence: Sequence[Base], outer: Outer = ()) -> None:
        """Look at the statements of a sequence: nests where they stand together, and host code."""
        follows: set[int] = set()
        for group in entry_groups(sequence, follows):
            nodes = tuple(group) if isinstance(group, tuple) else (group,)
            carries = any(
                is_residency_directive(item)
                for node in nodes
                for item in walk(node)
                if kind_of(item) == "Comment"
            )
            if len(nodes) == 1 and kind_of(nodes[0]) in _OPENED_CONSTRUCTS:
                # The construct's own statements (its conditions, selectors) are host code as well. A
                # directive inside the construct is about what stands there, not about them.
                self.host(
                    tuple(
                        item
                        for item in nodes[0].content
                        if kind_of(item) in CONSTRUCT_HEADERS
                    ),
                    id(nodes[0]) in follows,
                    outer,
                )
                self.scan(tuple(children_of(nodes[0])), outer)
            elif (
                any(kind_of(node) == DO_CONSTRUCT for node in nodes)
                and not carries
            ):
                self.nests(nodes, sequence, outer)
            elif (
                len(nodes) == 1
                and kind_of(nodes[0]) == DO_CONSTRUCT
                and around_nests(self.facts, nodes[0], conditional=True)
                and not host_stated(nodes[0])
            ):
                # A loop around nests, with directives between them or around them: the host runs it.
                self.within(nodes[0], outer)
            elif len(nodes) == 1 and kind_of(nodes[0]) in CONSTRUCT_HEADERS:
                # A statement that opens a part of the construct being looked into: recorded with the others.
                continue
            else:
                # A nest that carries a residency directive is host code that manages its own access.
                self.host(nodes, id(nodes[0]) in follows or carries, outer)


class _FollowedProcedure(_ProcedureScan):
    """A procedure that is followed, not selected: its nests are host code, no entries."""

    def nests(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer = ()
    ) -> None:
        """Record the nests as host code, or look into a loop in which entries run.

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
                self.within(group[0], outer)
            else:
                self.host(group, False, outer)


class _SelectedProcedure(_ProcedureScan):
    """A selected procedure: its nests become entries, or are recorded with why they stay with the host."""

    def __init__(self, setting: ExportSetting, procedure: str) -> None:
        super().__init__(setting, procedure)
        self.handed = handed_parts(self.facts, self.routine)

    def nests(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer = ()
    ) -> None:
        """Export nests as an entry, or record why they stay with the host.

        Nests over different arrays of derived type bind, and are skipped
        when empty, separately. A loop from part to part of an array is the
        host's, and what stands in it binds the part of each iteration: the
        nests beside it are entries without it.
        """
        subgroups = self._subgroups(nodes) if len(nodes) > 1 else None
        if subgroups is not None:
            for subgroup in subgroups:
                self.nests(subgroup, sequence, outer)
            return
        group = self._candidate(nodes, sequence, outer)
        if len(group.loops) > 1:
            self.setting.groups.setdefault(
                (self.procedure, group.first, group.last), group
            )
        if (
            len(nodes) == 1
            and len(group.loops) == 1
            and parts_of_nests(self.facts, self.routine, nodes[0])
            and self.descend(nodes[0], outer)
        ):
            return
        self._attempt(group)

    def _subgroups(self, nodes: Sequence[Base]) -> list[Sequence[Base]] | None:
        """The nests in the groups that are exported apart, or None where they are tried as one entry."""
        objects = [
            frozenset(
                access.root_binding.root
                for access in self._structure_fields(node).values()
            )
            for node in nodes
        ]
        if len(set(objects)) > 1:
            return _runs_between(
                nodes, lambda start, index: objects[index] != objects[start]
            )
        apart = [
            kind_of(node) == DO_CONSTRUCT
            and parts_of_nests(self.facts, self.routine, node)
            for node in nodes
        ]
        if any(apart):
            return _runs_between(
                nodes, lambda start, index: apart[index] or apart[start]
            )
        return None

    def _candidate(
        self, nodes: Sequence[Base], sequence: Sequence[Base], outer: Outer
    ) -> _Group:
        """Nests with their span and the source nodes of it."""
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

    def _fixed(self, group: _Group) -> dict[str, list[Base]]:
        """The elements of the group that are one value for the whole entry (see ``fixed_elements``)."""
        if group.fixed is None:
            group.fixed = {}
            if group.all_loops:
                try:
                    uses = self._array_uses(group.selected)
                except CompilationError:
                    return group.fixed
                group.fixed = fixed_elements(
                    self.analysis, self.routine, group.selected, uses
                )
        return group.fixed

    def _sectioned(self, group: _Group) -> dict[str, list[Base]]:
        """The arrays of which the group uses one part that the program hands on (see ``fixed_sections``)."""
        if group.sectioned is None:
            group.sectioned = (
                fixed_sections(
                    self.analysis,
                    self.routine,
                    group.selected,
                    self.handed,
                    self._fixed(group),
                )
                if group.all_loops
                else {}
            )
        return group.sectioned

    def _attempt(
        self, group: _Group, parts: bool = True, without: Sequence[Base] = ()
    ) -> None:
        """Try to export the group as one entry, and record what becomes of it.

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
        fixed = self._fixed(group)
        sectioned = self._sectioned(group) if parts else {}
        edits = TreeEdits(self.routine)
        values = as_values(edits, self.analysis, self.routine, fixed)
        sections = as_sections(edits, self.analysis, self.routine, sectioned)
        decided = DecidedBranches(
            self.facts, self.routine, group.selected, self.launching
        )
        unless = (
            decided.take_out(edits, [*(decided.host_only() or ()), *without])
            if group.all_loops
            else []
        )
        try:
            extract = self._extract(group, sectioned, sections)
            if extract is None:
                # A procedure that the nests call names the whole array: the entry binds it once, as that.
                edits.undo()
                self._attempt(group, False, without)
                return
        except CompilationError as error:
            edits.undo()
            self._fallback(
                group, error, parts, without, bool(sectioned), decided
            )
            return
        edits.undo()
        entry = self._entry_record(group, extract, values, sections, unless)
        self.found.entries.append(entry)
        if len(nodes) == 1 and around_nests(self.facts, nodes[0]):
            # Whether the loop runs its iterations independently is decided when the entry is
            # compiled. In case it does not, its body is exported as well, to be used then.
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
        """Extract the nests of the group, as the tree has them, and write their source.

        None where a procedure that the nests call names the whole of an
        array of which the entry was to bind a part (``sectioned``).
        """
        selected = group.selected
        surroundings = original_region_context(
            self.routine, selected, self.spans
        )
        extracted = extract_region(
            self.analysis,
            self.routine,
            selected,
            preceding=surroundings.preceding,
            following=surroundings.following,
            cyclic_following=surroundings.cyclic_following,
            spans=self.spans,
            readable=lambda parameter: readable_scalar(
                self.analysis, self.routine, parameter
            ),
        )
        if any(binding.root in sectioned for binding in extracted.bindings):
            return None
        path = extracted.write(self.setting.directory)
        public = extracted.public()
        fields = structure_fields(self.analysis, self.routine.scope, selected)
        lists_as_bound(fields, selected, public["written_resources"])
        self._annotate_resources(public["resources"], group, sections, fields)
        imports = self.unnamed(public["resources"])
        return _Extract(
            extracted, path, public, imports, dict(extracted.evaluated)
        )

    def _annotate_resources(
        self,
        resources: Iterable[ResourceRecord],
        group: _Group,
        sections: Mapping[str, PartRecord],
        fields: Mapping[str, ComponentAccess],
    ) -> None:
        """Say of the resources of an entry what the splice and the audit have to know beyond their bindings.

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
            under_conditions(self.analysis, self.routine, selected)
            if group.all_loops
            else ()
        ):
            if resource in records and "part" not in records[resource]:
                records[resource]["conditional"] = True
        # An array that one object holds as a component: host code may reach it through any object of
        # the type, by whatever way.
        for reference in (
            item for node in selected for item in walk(node, Data_Ref)
        ):
            access = known_access(self.analysis, self.routine.scope, reference)
            if (
                access is not None
                and access.binding.root in records
                and access.binding.rank
                and "element_field" not in access.binding.attributes
            ):
                for name, whole in fields_reached(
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
            # What the field is a field of, for host code that reaches it in ways of its own.
            records[resource]["of"] = typename[1] + "%" + "%".join(access.path)
            if "list" in access.root_binding.attributes:
                records[resource]["may_be"] = same_fields(self.analysis, access)

    def _fallback(
        self,
        group: _Group,
        error: CompilationError,
        parts: bool,
        without: Sequence[Base],
        sectioned: bool,
        decided: DecidedBranches,
    ) -> None:
        """Go on after nests could not be exported as they were tried: try them another way, or reject them.

        In this order: with the arrays whole, where parts of arrays were
        bound (``sectioned``); without one of the branches that fixed
        scalars decide; each nest on its own; as a loop that the host runs,
        with what stands in its body looked at in its own right.
        """
        nodes, outer = group.nodes, group.outer
        if sectioned:
            # The nests may be an entry with the arrays whole.
            self._attempt(group, False, without)
            return
        if without:
            return
        if group.all_loops:
            # What stands in the way may be in a branch that fixed scalars decide: the nests without it.
            entries = len(self.found.entries)
            for header in decided.all()[:BRANCH_TRIALS]:
                self._attempt(group, parts, (header,))
                if len(self.found.entries) > entries:
                    return
        # A larger interface can expose an unsupported association
        # even when its individual source nests remain exportable.
        if len(nodes) > 1 and group.all_loops:
            for node in nodes:
                self.nests((node,), group.sequence, outer)
            return
        if (
            len(nodes) == 1
            and (
                around_nests(self.facts, nodes[0])
                or isinstance(error, ListChosenInside)
                or holds_entries(
                    self.facts, self.routine, nodes[0], self.launching, True
                )
            )
            and self.descend(nodes[0], outer)
        ):
            # Not a nest but a loop around nests, or around calls that come to entries, such as an
            # iteration, a time loop, a loop over the directions or one from list to list: the host runs
            # it, and what stands in its body is looked at in its own right.
            return
        self.found.rejected.append(
            {
                "procedure": self.procedure,
                "source": str(self.routine.scope.path),
                "first_line": group.first,
                "last_line": group.last,
                "reason": str(error),
                **as_alternative(outer),
                **self.host_code(nodes),
            }
        )

    def _structures(
        self, nodes: Sequence[Base], spelled: Mapping[str, str]
    ) -> list[Structure]:
        """The arrays of derived type whose fields the nests use, each under the name the nests give it."""
        fields: dict[str, ComponentAccess] = {}
        for node in nodes:
            fields.update(self._structure_fields(node))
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
            # An array that may not be there is asked whether it is before anything is asked of its size, and one
            # whose elements may stand apart whether they do not: a field is bound as every so many bytes.
            there = [
                EXISTS[flag]
                for flag in ("pointer", "allocatable", "optional")
                if flag in binding.attributes
            ]
            structures.append(
                {
                    "name": name,
                    "resource": root,
                    **({"exists": there[0]} if there else {}),
                    **({} if binding.contiguous else {"apart": True}),
                }
            )
        return structures

    def _entry_record(
        self,
        group: _Group,
        extract: _Extract,
        values: Mapping[str, str],
        sections: Mapping[str, PartRecord],
        unless: list[str],
    ) -> EntryRegion:
        """The record of nests that were exported as an entry."""
        nodes, loops, fixed = group.nodes, group.loops, self._fixed(group)
        extracted, imports = extract.extracted, extract.imports
        arrays_named = {
            root: str(references[0].items[0])
            for root, references in fixed.items()
        }
        # Variables that a USE renamed: the call names them as the nests do. An element passed as a
        # value is named as the nests write it.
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
                binding = self.analysis._binding(self.routine.scope, name)
                if (
                    binding is not None
                    and spelled_binding(binding, name) is not binding
                ):
                    spelled[binding.root] = str(name)
        structures = self._structures(nodes, spelled)
        runs = self._runs(nodes)
        # A check of index values names the array and all its subscripts, and stands for the part the entry binds.
        standing = {
            section["resource"]: resource
            for resource, section in sections.items()
        }
        injective = [
            {
                **requirement,
                "resource": standing.get(
                    requirement["resource"], requirement["resource"]
                ),
            }
            for requirement in indirect_writes(
                self.analysis, self.routine, loops
            )
        ]
        return {
            "procedure": self.procedure,
            "source": str(self.routine.scope.path),
            "input_path": str(extract.path.resolve()),
            **extract.public,
            "source_loop_spans": [list(self.spans(node)) for node in loops],
            "structures": structures,
            "injective": injective,
            # For the case that the entry does not compile and the nests stay host code.
            "host_code": self.host_code(nodes),
            # Where no nest has an iteration, there is nothing to bind and nothing to launch.
            **({"runs": runs} if runs else {}),
            # The conditions of the branches that were left to the host: the entry is not for them.
            **({"unless": unless} if unless else {}),
            **({"spelled": spelled} if spelled else {}),
            **({"imports": imports} if imports else {}),
            # Arrays whose elements the call reads on the host: their values must be there.
            **(
                {
                    "observed": sorted(
                        {
                            *(arrays_named[root] for root in fixed),
                            *extracted.valued,
                        }
                    )
                }
                if fixed or extracted.valued
                else {}
            ),
            **as_alternative(group.outer),
        }

    def descend(self, loop: Base, outer: Outer) -> bool:
        """Look at what stands in a loop in its own right, where that is worth the host's running the loop.

        It is where a nest in the loop becomes an entry, or where the loop
        calls a procedure whose statements ask the domain where they stand
        (a selected or a followed one). A loop with neither would only ask
        the domain for its arrays in every iteration, down to every point:
        it is one piece of host code. Returns False for it, with nothing
        recorded.
        """
        mark = self.found.mark()
        self.within(loop, outer)
        if len(self.found.entries) > mark.entries or any(
            name in self.asking
            for call in walk(loop, (Call_Stmt, Part_Ref))
            for name in callees(self.facts, self.routine, call)
        ):
            return True
        self.found.rollback(mark)
        return False

    def unnamed(
        self, resources: Iterable[Mapping[str, Any]]
    ) -> list[ModuleImport]:
        """The module variables among an entry's resources that have no name in the procedure of its nests.

        A procedure that the nests call names the variables of its own
        module, which the calling procedure need not see. Each comes as
        (module, name, a name for it here) for the USE of the block that
        calls the entry; one that its module keeps private, or that another
        name hides here, cannot be handed to an entry from here.
        """
        found: dict[str, ModuleImport] = {}
        for resource in resources:
            # An element that comes as a value, or a field of a list, is named through its array.
            root = re.split(r"[%(]", resource["resource"], maxsplit=1)[0]
            module, _, entity = root.partition("::")
            if (
                "::" in entity
                or module not in self.analysis.modules
                or root in found
            ):
                continue
            here = self.analysis._binding(self.routine.scope, entity)
            if (
                here is not None
                and here.root == root
                or any(
                    binding.root == root
                    for binding in self.routine.scope.bindings.values()
                )
            ):
                continue
            if self.procedure.startswith(
                module + "::"
            ) or not self.analysis._exported(
                self.analysis.modules[module], entity
            ):
                raise CompilationError(
                    "a variable of a procedure the nest calls has no name here: "
                    + root
                )
            found[root] = [module, entity, module_alias(module, entity, root)]
        return [found[root] for root in sorted(found)]


class _SplitProcedure(_SelectedProcedure):
    """A selected procedure of which only the nests of some spans are exported again, each on its own."""

    def __init__(
        self,
        setting: ExportSetting,
        procedure: str,
        splitting: Collection[tuple[int, int]],
    ) -> None:
        super().__init__(setting, procedure)
        self.splitting = splitting

    def run(self) -> Exported:
        # Each nest of a group that was tried as one entry, where the group stands: at the top of the procedure,
        # in a loop that the host runs or in the body of one that is an entry in its own right.
        for first, last in sorted(self.splitting):
            group = self.setting.groups.get((self.procedure, first, last))
            for node in group.loops if group is not None else ():
                self.nests(
                    (node,), group.sequence, (*group.outer, (first, last))
                )
        return self.found


def export_selected(setting: ExportSetting, procedure: str) -> Exported:
    """The entries, rejected nests and host statements of a selected procedure."""
    return _SelectedProcedure(setting, procedure).run()


def export_followed(setting: ExportSetting, procedure: str) -> Exported:
    """The host statements of a procedure that selected code calls, its loop nests among them."""
    return _FollowedProcedure(setting, procedure).run()


def export_split(
    setting: ExportSetting, procedure: str, spans: Collection[tuple[int, int]]
) -> Exported:
    """The nests of the given spans of a selected procedure, each as an entry of its own."""
    return _SplitProcedure(setting, procedure, spans).run()
