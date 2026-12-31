"""
Gather the lists that the elements of a table hold, for a nest that goes from
element to element.

An element of a table, an array of derived type, may hold a list: an
allocatable component that is an array of derived type, allocated for that
element alone.
A nest of a selected routine that reads a list where its own loop chooses the
element,

    do i = 1, size(points)
      s = 0
      do j = 1, points(i)%n
        s = s + points(i)%ip(j)%coef * u(points(i)%ip(j)%xi)
      end do
      w(i) = s
    end do

reads another allocation in every iteration, which no binding of an entry
covers.
It reads gathered copies instead.
Right before the nest, a routine written inside the selected one counts the
elements of the lists.
The selected routine then allocates the copies where their shapes no longer
fit, so that an entry finds them where it bound them before.
Another routine copies each field that the nest reads into an array of its
own, the lists of all the elements one after the other, and where each
element's list starts, less its lower bound, into one more array.
The original nest stays beside the one that reads the copies:

    if (fort_gath1_compiled) then
      call fort_gath1_count(fort_gath1_n1)
      if (allocated(points)) then
        ...  ! fort_gath1_start1, fort_gath1_1_coef and fort_gath1_1_xi
      end if
      call fort_gath1()
    do i = 1, size(points)
      s = 0
      do j = 1, points(i)%n
        s = s + fort_gath1_1_coef(fort_gath1_start1(i) + (j)) * &
            u(fort_gath1_1_xi(fort_gath1_start1(i) + (j)))
      end do
      w(i) = s
    end do
    else
    do i = 1, size(points)
      ...  ! as it was
    end do
    end if

Where the nest that reads the copies does not compile into an entry, the
preparation turns the switch off (see ``compiler.resident.switches``), and the
original nest runs as it was, without gathering.

The copies are refreshed only when the resident domain's generation or
``list_stamp``, or a dummy table's address or bounds, may have changed since
the last gather: ``list_stamp`` moves with every host access that may change a
table, but not with the gather's own writes of the copies.
They are SAVE allocatable variables of the selected routine, which an entry
binds like any array of its own.
Every call of the routine shares them, as a selected routine runs on one
thread at a time.

The copies are exact where the nest only reads the lists while it runs:

- it assigns nothing of the table, and nothing that the sources do not declare
  or that may be an element of a list under another name;
- it allocates, frees and points nothing, and does no input or output;
- it calls no subroutine, and no function but one that says it is PURE, whose
  result is not of derived type, and whose list reads can be gathered into a
  version of the function taking the copies as extra dummy arguments;
  the function is of the routine, of its hosts or of its module, or a module
  routine of any source that a USE statement brings;
- it uses an object of derived type only to read its fields or to ask its
  bounds, since an operator or an assignment may call a routine for one;
- it names a list only to read a field of one of its elements, possibly split
  across continuation lines, ``points(i)%ip(j)%coef``.

A version of a function of another module stands beside the function, in
the function's source, which declares it PUBLIC; the routine that calls it
uses it, ``use walls, only: interp_fort_gath1``.

The table may have any rank, and is not of assumed size.
It is neither a pointer nor a TARGET, whose lists a pointer or a dummy argument
could write under another name.
The list is a rank-one allocatable component of derived type
(``is_derived_array_of_rank_one``); gathering a polymorphic one is not tried
yet.
The field is a scalar of a type that an entry binds: REAL of kind 4 or 8, or
INTEGER of the default kind.
A kind that a module the routine uses names is taken for one of those.
Its copy is declared with its type spec, so the selected routine must read
each name of its kind as the module that defines the field's type does,
``wp`` of ``kind(0.0_wp)`` too.
That routine is not PURE, since a PURE routine could hold no SAVE variable.
It is not written inside another routine, since Fortran would allow no
routines inside it.
The nest has no label and no construct name, which the original nest beside
it would repeat.
A list whose element the nest does not choose itself is bound as it is
(``component_bindings._bind_list``), and is left alone here.
"""

from __future__ import annotations

import re
from collections.abc import (
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from itertools import chain, count, dropwhile
from textwrap import dedent, indent
from typing import Any, NamedTuple, NotRequired, TypedDict

from fparser.two.Fortran2003 import Intrinsic_Type_Spec
from fparser.two.utils import Base, walk

from compiler.frontend.kinds import NUMERIC_TYPES, KindScope
from compiler.frontend.resolver import Declared, Resolver
from compiler.frontend.syntax import (
    find_kind_selector,
    find_parent_of_kind,
    find_parent_past,
    find_part,
    find_result_type_spec,
    get_assignment_target,
    get_construct_name,
    get_header_binding,
    get_intrinsic_type_spec,
    get_label,
    get_module_name,
    get_parent,
    get_reference_name,
    get_result_name,
    get_routine_name,
    is_declared_pure,
    is_inside,
    kind_of,
    list_children,
    list_prefix_specs,
    parse_fortran,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.ir.intrinsics import ARRAY_INQUIRIES
from compiler.resident.storage import write_allocation_lines
from compiler.resident.switches import (
    write_switch,
    write_switch_construct,
    write_switch_test,
)
from compiler.resident.versions import (
    add_use,
    check_module_usable,
    declare_public,
    find_reason_against_version,
    write_version,
)
from compiler.source_analysis.calls import ModuleRoutines, find_called
from compiler.source_analysis.editing import (
    Code,
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    compile_name_pattern,
    find_closing_parenthesis,
    find_free_name,
    find_top_level_parts,
    read_indent,
)
from compiler.source_analysis.line_maps import GivenLines
from compiler.source_analysis.names import (
    CALL_REFERENCES,
    DEFINED_OPERATIONS,
    Modules,
    Names,
    Unchanged,
    list_kind_names,
    list_subscripts,
    read_path,
)
from compiler.source_analysis.reach import walk_closure
from compiler.source_analysis.routines import (
    INPUT_OUTPUT_STATEMENTS,
    LOOP,
    Declaration,
    Rewrite,
    Routine,
    RoutinePatterns,
    collapse_blanks,
    find_declarations_end,
    is_derived_array_of_rank_one,
    list_dummy_names,
    list_names_in,
    list_routines,
    normalize,
    read_declarations,
    read_header,
    read_header_margin,
    read_line_span,
)
from compiler.source_analysis.syntax_queries import (
    DO_STATEMENT,
    collect_assigned_names,
)


class GatheredTable(TypedDict):
    """A table whose lists a gathering copies."""

    name: str
    rank: int
    allocatable: bool
    dummy: bool
    local: bool
    resource: str


class GatherRecord(TypedDict):
    """
    A nest that reads lists of the elements of a table where it chooses the
    element: the ``lists`` that the nest written beside it reads gathered
    copies of, or the ``reason`` it reads them as it did.
    """

    routine: str
    line: int
    lists: NotRequired[list[str]]
    reason: NotRequired[str]

    # The gathering's tag, ``fort_gath1_`` (see ``_Gathering.tag``).
    tag: NotRequired[str]

    # Gathered fields as ``module::type%field``, the module that declares the
    # list's type, empty for a type outside a module (see ``field_origin`` of
    # the export's resources).
    fields: NotRequired[list[str]]

    tables: NotRequired[list[GatheredTable]]

    # The **Versions** of Helpers of other modules that the gathering calls,
    # as ``module::name``.
    versions: NotRequired[list[str]]


class _Lists(NamedTuple):
    """The lists of the elements of a table: ``points%ip``."""

    # The table and the component, in lower case.
    table: str
    component: str

    # Rank of the table: 1 for ``points(:)``, 2 for ``points(:, :)``.
    rank: int

    # Whether the table is allocatable, and whether it is a TARGET.
    allocatable: bool
    target: bool

    def __str__(self) -> str:
        return f"{self.table}%{self.component}"

    def is_selected_by(self, path: Sequence[str]) -> bool:
        """
        Tell whether a path of names selects these lists or what they hold:
        ``["points", "ip", "coef"]`` does for ``points%ip``.
        """
        return [*path[:2]] == [self.table, self.component]


class _Read(NamedTuple):
    """
    A field that a nest reads of the elements of lists, with its declaration in
    the lists' type.
    """

    lists: _Lists
    field: str
    declaration: Declaration

    # The module that defines the type which declares the field.
    # None for a type of the selected routine or of the module around it.
    module: str | None

    def with_table(self, table: str) -> _Read:
        """Name the table as the caller or helper knows it."""
        return self._replace(lists=self.lists._replace(table=table))


class _FieldCopy(NamedTuple):
    """The copy of one field of lists, and the field's type spec."""

    # The array that holds the field of the elements of all the lists, one list
    # after the other: ``fort_gath1_1_coef``.
    copy: str

    type_spec: str


class _Copies(NamedTuple):
    """
    The copies of the lists of a table, and the variables that say where each
    element's list stands in them (see ``_name_copies``).
    """

    # The variable that holds how many elements the lists have together:
    # ``fort_gath1_n1``.
    total: str

    # The array that holds where the list of each element of the table starts
    # in the copies, less the list's lower bound: ``fort_gath1_start1``.
    start: str

    # The copy of each field, by the field's name.
    fields: dict[str, _FieldCopy]

    def write_read(
        self, field: str, reference: _Reference, *, shifted: bool = False
    ) -> str:
        """
        Write the read of a field's copy that stands for a read of the field:
        ``fort_gath1_1_coef(fort_gath1_start1(i) + (j))`` for
        ``points(i)%ip(j)%coef``.

        With ``shifted``, subtract each axis lower-bound dummy so an
        assumed-shape ``start`` dummy in a **Version** of a helper is indexed
        from 1.
        """
        if shifted:
            parts = find_top_level_parts(reference.element_subscript, ",")
            subscripts = ", ".join(
                f"({reference.element_subscript[begin:end].strip()}) "
                f"- {self.start}_lb{axis} + 1"
                for axis, (begin, end) in enumerate(parts, 1)
            )
        else:
            subscripts = reference.element_subscript
        start = f"{self.start}({subscripts})"
        return (
            f"{self.fields[field].copy}({start} + ({reference.list_subscript}))"
        )


class _Gathering(NamedTuple):
    """A routine that gathers lists, and the copies it gathers them into."""

    # The name of the routine, ``fort_gath1``, which the names of the copies and
    # of the variables of the routines that count and gather begin with.
    routine: str

    copies: dict[_Lists, _Copies]

    @property
    def tag(self) -> str:
        """
        The prefix of the names of the copies and of the switch between the
        nest that reads them and the original nest: ``fort_gath1_``.
        """
        return f"{self.routine}_"

    @property
    def max_rank(self) -> int:
        """Largest rank among the gathered tables."""
        return max(lists.rank for lists in self.copies)

    @property
    def totals(self) -> str:
        """
        The totals of the elements of all the lists, in the order in which the
        routine that counts them takes them: ``fort_gath1_n1, fort_gath1_n2``.
        """
        return ", ".join(
            list_copies.total for list_copies in self.copies.values()
        )

    def list_elements(self, rank: int) -> tuple[str, ...]:
        """
        Return the loop variables that index an element of a table of ``rank``.

        A gathering of rank-one tables alone uses ``fort_gath1_e``.
        """
        if self.max_rank == 1:
            return (f"{self.routine}_e",)
        return tuple(f"{self.routine}_e{axis}" for axis in range(1, rank + 1))

    def write_list(self, lists: _Lists) -> str:
        """
        Write the list of the element that the loops of the routines that count
        and gather are at: ``points(fort_gath1_e)%ip``.
        """
        indices = ", ".join(self.list_elements(lists.rank))
        return f"{lists.table}({indices})%{lists.component}"

    def write_start_element(self, lists: _Lists, list_copies: _Copies) -> str:
        """
        Write the start entry of the element that the gathering loop is at:
        ``fort_gath1_start1(fort_gath1_e)``.
        """
        indices = ", ".join(self.list_elements(lists.rank))
        return f"{list_copies.start}({indices})"


class _Reference(NamedTuple):
    """
    A read of a field of an element of a list as the code writes it: where it
    ends, and the subscripts of the element and of the list.
    """

    end: int

    # The text of the subscripts: ``i`` and ``j`` of ``points(i)%ip(j)%coef``.
    element_subscript: str
    list_subscript: str


class _HelperCall(NamedTuple):
    """A resolved call to a routine inside a statement or helper."""

    name: str
    callee: Routine


class _ExtraArgs(NamedTuple):
    """Extra gathered-copy dummy names and actual expressions for a helper."""

    dummies: list[str]
    actuals: list[str]


class _HelperPlan(NamedTuple):
    """
    A pure **Helper** that needs a **Version** taking gathered copies of the
    lists its body or callees read.
    """

    callee: Routine

    # Direct list reads in caller table spelling, keyed by reference text.
    reads: dict[str, _Read]

    # Caller table name -> helper's local table name where USE renamed it.
    local_tables: dict[str, str]

    # Callee name -> callee qualified key for calls to versioned helpers.
    called_versions: dict[str, str]

    # Direct and transitive (lists, field) copies passed to this helper.
    needed: dict[_Lists, list[str]]

    def find_local_reads(self) -> dict[str, _Read]:
        """Name the tables of the reads as the helper does."""
        return {
            key: read.with_table(self.local_tables[read.lists.table])
            if read.lists.table in self.local_tables
            else read
            for key, read in self.reads.items()
        }


# A keyword argument in a call: ``name = expr`` (not ``==`` or ``=>``).
_KEYWORD_ARG = re.compile(r"\s*[a-z_]\w*\s*=(?![=>])", re.IGNORECASE)

# The statements that may change what a table or its lists hold, besides an
# assignment: a nest with one of them reads the lists as they are.
_CHANGING_STATEMENTS = frozenset(
    {
        "Call_Stmt",
        "Allocate_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Pointer_Assignment_Stmt",
    }
)

# The type specs of the fields that are gathered, of whichever kind (see
# ``_is_entry_kind``).
_GATHERED_TYPE_SPEC = re.compile(r"(?i)(real|integer|double\s*precision)\b")

# The type spec of a derived type, as a declaration writes it.
_DERIVED_TYPE_SPEC = re.compile(r"(?i)\b(?:type|class)\s*\(")

# The references that a name is a part of without naming an object of its own,
# such as ``points`` in ``points(i)%n`` and ``f`` in ``f(x)``.
_REFERENCES = frozenset({"Data_Ref", "Part_Ref"})

# A line of directives that stands before a loop and goes with it.
_DIRECTIVE = re.compile(r"(?i)^\s*!\$(fort|omp)\b")

# The USE statement that gives the counts of the elements of lists their kind:
# a default INTEGER counts 2**31 elements as fewer than none.
_SIZE_KIND = "use, intrinsic :: iso_c_binding, only: c_size_t"


def gather_lists[Source: Hashable](
    texts: Mapping[Source, str], routines: RoutinePatterns
) -> tuple[dict[Source, str], list[tuple[Source, GatherRecord]]]:
    """
    Make the nests that choose an element read gathered copies of its lists,
    in the sources of a project (see the module's description).

    ``texts`` are the sources, by whatever names them, configured (see
    ``configure.configure_sources``): statements that shared a line stand on
    lines of their own, and the selected routines' OpenMP directives are
    blanked.
    ``routines`` are the selected ``module::name`` patterns.
    Returns the new texts and one record per nest that reads such lists, each
    with the source of the nest and its line in the text as given.
    A source is gathered in as it stands after the sources before it.
    """
    texts = dict(texts)
    module_routines = ModuleRoutines(texts)
    records: list[tuple[Source, GatherRecord]] = []
    given = {source: GivenLines(text) for source, text in texts.items()}
    for source in list(texts):
        given[source].follow(texts[source])
        gathered = _gather_source(_Reachable(module_routines, source), routines)
        records += [
            (source, given[source].write_given_line(record))
            for record in gathered.records
        ]
        texts[source] = gathered.text
        for other, edits in gathered.elsewhere.items():
            texts[other] = "".join(
                apply_edits(texts[other].splitlines(keepends=True), edits)
            )
    return texts, records


def _read_module(qualified: str) -> str:
    """
    Read the module, or other unit, that a **Routine key** begins with:
    ``walls`` of ``walls::interp``.
    """
    return qualified.split("::", 1)[0]


class _Reachable[Source: Hashable]:
    """
    The routines that the nests of one source of a project may call: those of
    the source, and the module routines of any source.
    """

    def __init__(self, routines: ModuleRoutines[Source], own: Source) -> None:
        self.routines = routines

        # The source whose nests the pass gathers.
        self.own = own

    def read_text(self, source: Source) -> str:
        """Read the text of a source as it stands."""
        return self.routines.texts[source]

    def list_other_texts(self) -> list[str]:
        """List the texts of the other sources."""
        return [
            text
            for source, text in self.routines.texts.items()
            if source != self.own
        ]

    def find_source(self, qualified: str) -> Source:
        """
        Find the source that holds a routine of the source or of a module:
        ``walls::interp`` stands in the source of ``module walls``.
        """
        return self.routines.module_sources.get(
            _read_module(qualified), self.own
        )

    def read_lines(self, source: Source) -> list[str]:
        """Read the lines of a source, each with its end."""
        return self.read_text(source).splitlines(keepends=True)

    def find_called(
        self, caller: Routine, call: Base, name: str, resolver: Resolver
    ) -> Routine | None:
        """
        Find the routine that a call names, or None if it names none that the
        sources show.

        The name may mean a routine of the caller, of its hosts or of its
        module, or a module routine of any source that a USE statement brings,
        under any name.
        """
        own_routines = self.routines.list_routines(
            self.find_source(caller.qualified)
        )
        called = find_called(caller, call, name, own_routines, resolver)
        if called is not None:
            return called

        resolved = self.routines.resolve_call(caller, call, name, resolver)
        if resolved is None or resolved.reason is not None:
            return None
        return resolved.definition.routine


class _SourceGathers[Source: Hashable](NamedTuple):
    """What gathering lists in one source writes."""

    # The new text of the source.
    text: str

    # The edits of the other sources that hold **Versions** of its **Helpers**.
    elsewhere: dict[Source, list[Edit]]

    records: list[GatherRecord]


class _NestGather[Source: Hashable](NamedTuple):
    """How one nest gathers its lists, as planned (see ``_plan_nest``)."""

    gathering: _Gathering

    # The nest that reads the copies.
    rewritten: list[str]

    # The **Versions** of the Helpers, by Helper, and the edits that write
    # them, each with the source it edits.
    version_names: dict[str, str]
    edits: list[tuple[Source, Edit]]

    # The USE statements that the selected routine needs then.
    uses: list[str]

    record: GatherRecord


def _gather_source[Source: Hashable](
    reachable: _Reachable[Source], routines: RoutinePatterns
) -> _SourceGathers[Source]:
    """
    Make the nests of one source that choose an element read gathered copies
    of its lists, and write the **Versions** of their **Helpers** where the
    Helpers stand.
    """
    own = reachable.own
    text = reachable.read_text(own)
    rewrite = Rewrite.begin(text, routines)
    if rewrite is None:
        return _SourceGathers(text, {}, [])

    modules = Modules.read(text, reachable.list_other_texts())
    numbers = Numbered(Prefix.GATHER)
    elsewhere: dict[Source, list[Edit]] = {}
    taken: dict[Source, set[str]] = {}
    records: list[GatherRecord] = []
    for scope, execution in rewrite.list_routines():
        names = Names(scope, modules)
        gatherings: list[_Gathering] = []
        uses: list[str] = []
        for nest in _list_outer_loops(execution):
            first, last = read_line_span(nest)
            record: GatherRecord = {"routine": scope.qualified, "line": first}
            try:
                planned = _plan_nest(
                    nest,
                    scope,
                    _NestContext(
                        reachable, rewrite.lines, names, modules, uses, taken
                    ),
                    f"{Prefix.GATHER}{numbers.next}",
                    record,
                )
            except Unchanged as error:
                records.append({**record, "reason": str(error)})
                continue

            if planned is None:
                continue

            # The nest gathers: its numbers, names and edits are taken.
            numbers.take()
            uses[:] = planned.uses
            gatherings.append(planned.gathering)
            records.append(planned.record)
            for qualified, version in planned.version_names.items():
                home = reachable.find_source(qualified)
                taken.setdefault(home, set()).add(version)

            rewrite.edits.append(
                _write_switch(
                    planned.gathering,
                    rewrite.lines,
                    first,
                    last,
                    planned.rewritten,
                )
            )
            for home, edit in planned.edits:
                if home == own:
                    rewrite.edits.append(edit)
                else:
                    elsewhere.setdefault(home, []).append(edit)

        if gatherings:
            _declare_copies(rewrite, scope, gatherings, uses)
            rewrite.edits.append(_write_gatherers(scope, gatherings))
    return _SourceGathers(rewrite.write_result(), elsewhere, records)


class _NestContext[Source: Hashable](NamedTuple):
    """What planning a nest of a selected routine reads."""

    reachable: _Reachable[Source]

    # The lines of the nest's source.
    lines: list[str]

    # The names of the selected routine, and the modules of the project.
    names: Names
    modules: Modules

    # The USE statements that the routine's earlier nests need.
    uses: list[str]

    # The names of the **Versions** that the source's earlier nests write, by
    # the source that holds them.
    taken: Mapping[Source, set[str]]


def _plan_nest[Source: Hashable](
    nest: Base,
    scope: Routine,
    context: _NestContext[Source],
    gatherer: str,
    record: GatherRecord,
) -> _NestGather[Source] | None:
    """
    Plan how a nest of the selected routine ``scope`` reads gathered copies of
    the lists it reads, itself or through its **Helpers**, with the routine
    ``gatherer`` that gathers them: ``fort_gath1``.

    Returns None for a nest that reads no list where it chooses the element.
    Raises ``Unchanged`` for one whose copies would not be exact (see the
    module's description).
    """
    reachable, names = context.reachable, context.names
    direct_reads = _find_list_reads(
        nest, names, collect_assigned_names([nest], loops=DO_STATEMENT)
    )
    helpers = _plan_helpers(nest, scope, reachable, names)
    all_reads = _merge_reads(direct_reads, helpers.values())
    if not all_reads:
        return None

    _check_place(scope, nest)
    versioned = frozenset(helpers)
    _check_only_reads(
        nest, direct_reads, scope, reachable, names, versioned_helpers=versioned
    )
    _check_field_kinds(all_reads.values(), scope, names)
    for helper in helpers.values():
        helper_exec = find_part(helper.callee.node, "Execution_Part")
        assert helper_exec is not None
        helper_names = Names(helper.callee, context.modules)
        _check_only_reads(
            helper_exec,
            helper.find_local_reads(),
            helper.callee,
            reachable,
            helper_names,
            versioned_helpers=versioned,
        )

        # A wrapper declares its callees' copies too.
        _check_field_kinds(
            (
                read
                for read in all_reads.values()
                if read.field in helper.needed.get(read.lists, ())
            ),
            helper.callee,
            helper_names,
        )

    gathering = _name_copies(gatherer, all_reads.values())
    version_names: dict[str, str] = {}
    for index, (qualified, helper) in enumerate(helpers.items(), 1):
        home = reachable.find_source(qualified)
        version_names[qualified] = _name_version(
            get_routine_name(read_header(helper.callee.node)),
            gathering,
            index,
            {reachable.read_text(reachable.own), reachable.read_text(home)},
            context.taken.get(home, set()) | set(version_names.values()),
        )

    first, last = read_line_span(nest)
    rewritten = (
        _write_reads(
            context.lines[first - 1 : last],
            nest,
            direct_reads,
            gathering.copies,
        )
        if direct_reads
        else list(context.lines[first - 1 : last])
    )
    uses = list(context.uses)
    crossing = _CrossModuleCalls(version_names)
    if helpers:
        caller_map = _find_called_version_map(
            nest, scope, reachable, names, helpers
        )

        for qualified in sorted(set(caller_map.values())):
            crossing.add_call(scope, qualified, uses)

        rewritten = _write_helper_calls(
            rewritten,
            caller_map,
            helpers,
            version_names,
            gathering.copies,
            caller_is_helper=False,
        )

    edits: list[tuple[Source, Edit]] = []
    for qualified, helper in helpers.items():
        home = reachable.find_source(qualified)
        helper_uses: list[str] = []
        for called in helper.called_versions.values():
            crossing.add_call(helper.callee, called, helper_uses)
        version_edit = _write_gathered_version(
            helper,
            version_names[qualified],
            helpers,
            version_names,
            gathering.copies,
            reachable.read_lines(home),
            helper_uses,
        )
        edits.append((home, version_edit))

    # The module of a Helper that another module calls publishes its Version.
    for qualified in sorted(crossing.published):
        home = reachable.find_source(qualified)
        public = declare_public(
            reachable.read_lines(home),
            helpers[qualified].callee,
            version_names[qualified],
        )
        edits.append((home, public))

    gathered: GatherRecord = {
        **record,
        "lists": sorted(map(str, gathering.copies)),
        "tag": gathering.tag,
        "fields": _collect_gathered_fields(all_reads, names),
        "tables": _collect_gathered_tables(gathering.copies, scope, names),
    }
    if crossing.published:
        gathered["versions"] = crossing.list_published()
    return _NestGather(
        gathering, rewritten, version_names, edits, uses, gathered
    )


def _name_version(
    name: str,
    gathering: _Gathering,
    index: int,
    texts: Collection[str],
    taken: Collection[str],
) -> str:
    """
    Name the **Version** of the Helper ``name`` that a gathering calls, the
    ``index``-th of its Helpers: ``interp_fort_gath1``.

    The name is one that ``texts`` do not write and that is not ``taken``, at
    most 63 characters long: ``fort_gath1_helper1`` where the Helper's name is
    too long or a version of its name is there already.
    """
    fallback = f"{gathering.tag}helper{index}"
    candidates = chain(
        [f"{name}_{gathering.routine}", fallback],
        (f"{fallback}_{number}" for number in count(2)),
    )
    return find_free_name(
        (name for name in candidates if len(name) <= 63), texts, taken
    )


class _CrossModuleCalls:
    """
    The calls of **Versions** of **Helpers** of other modules that a
    gathering writes, which make the modules publish the Versions.
    """

    def __init__(self, version_names: Mapping[str, str]) -> None:
        self.version_names = version_names

        # The Helpers whose modules publish their Versions.
        self.published: set[str] = set()

    def list_published(self) -> list[str]:
        """List the published Versions as ``module::name``, sorted."""
        return sorted(
            f"{_read_module(qualified)}::{self.version_names[qualified]}"
            for qualified in self.published
        )

    def add_call(self, caller: Routine, called: str, used: list[str]) -> None:
        """
        Add that ``caller`` calls the Version of the Helper ``called``, a
        **Routine key**, and add to ``used`` the USE statement that brings it
        where the Helper is of another module.

        Raises ``Unchanged`` where ``caller`` names that module otherwise.
        """
        module = _read_module(called)
        if module == _read_module(caller.qualified):
            return

        check_module_usable(caller, module)
        self.published.add(called)
        add_use(used, caller, module, self.version_names[called])


def _list_outer_loops(execution: Base) -> Iterator[Base]:
    """List the loops of a routine's statements that no loop stands in."""
    for item in walk(execution):
        if kind_of(item) == LOOP and not is_inside(item, {LOOP}, execution):
            yield item


def _find_list_reads(
    nest: Base, names: Names, varying: Collection[str]
) -> dict[str, _Read]:
    """
    Find the fields of elements of lists that a nest reads where it chooses the
    element, by the text that names them: ``points(i)%ip(j)%coef``.

    The element is chosen where its subscript names a variable of the nest's
    loops or one that the nest assigns, or a name in ``varying``.
    """
    varying_set = set(varying)

    reads: dict[str, _Read] = {}
    for item in walk(nest):
        if kind_of(item) != "Data_Ref" or len(list_children(item)) != 3:
            continue

        element_reference, list_reference, field = list_children(item)
        if (
            kind_of(element_reference) != "Part_Ref"
            or kind_of(list_reference) != "Part_Ref"
            or kind_of(field) != "Name"
        ):
            continue

        # The element is one of a table of any rank that the nest chooses.
        element_subscripts = list_subscripts(element_reference)
        if (
            not element_subscripts
            or any(
                kind_of(item) == "Subscript_Triplet"
                for item in element_subscripts
            )
            or not any(
                set(list_names_in(item)) & varying_set
                for item in element_subscripts
            )
        ):
            continue

        # A section of a list is no element of it.
        list_subscript, *more = list_subscripts(list_reference)
        if more or kind_of(list_subscript) == "Subscript_Triplet":
            continue

        # The table, the list and the field are as the module's description
        # asks.
        table = get_reference_name(element_reference)
        component = get_reference_name(list_reference)
        table_declaration = names.find(table)
        list_declaration = names.find_component([table, component])
        field_located = names.locate_component(
            [table, component, str(field).lower()]
        )
        if (
            table_declaration is None
            or table_declaration.rank != len(element_subscripts)
            or "pointer" in table_declaration.attributes
            or "*" in (table_declaration.bounds or "")
            or list_declaration is None
            or field_located is None
            or "allocatable" not in list_declaration.attributes
            or not is_derived_array_of_rank_one(list_declaration)
        ):
            continue

        reads[normalize(item)] = _Read(
            _Lists(
                table,
                component,
                len(element_subscripts),
                "allocatable" in table_declaration.attributes,
                "target" in table_declaration.attributes,
            ),
            str(field).lower(),
            field_located.declaration,
            field_located.module,
        )
    return reads


def _check_place(scope: Routine, nest: Base) -> None:
    """
    Check that the gathering, and the switch between the nests, can be written
    for a nest (see the module's description).

    Raises ``Unchanged`` with the reason where they cannot.
    """
    if is_declared_pure(scope.node):
        raise Unchanged(f"{scope.qualified} is PURE: it can keep no copies")

    if scope.is_internal():
        raise Unchanged(
            f"{scope.qualified} is written inside another routine: it can "
            "hold no routines that gather"
        )

    for item in walk(nest):
        name = get_label(item) or get_construct_name(item)
        if name:
            raise Unchanged(f"the nest has a label or a construct name: {name}")


def _check_only_reads(
    nest: Base,
    reads: Mapping[str, _Read],
    scope: Routine,
    reachable: _Reachable[Any],
    names: Names,
    *,
    versioned_helpers: Collection[str],
) -> None:
    """
    Check that a nest only reads the lists while it runs, and reads them only
    as fields of their elements of a type that is gathered.

    Raises ``Unchanged`` with the reason where it may do more.
    """
    for read in reads.values():
        if read.lists.target:
            raise Unchanged(
                f"the table {read.lists.table} is a TARGET: another name may "
                "write its lists"
            )

    for item in walk(nest):
        kind = kind_of(item)
        if kind in _CHANGING_STATEMENTS:
            raise Unchanged(
                "the nest may change what the lists hold: "
                + _read_first_line(item)
            )

        if kind in INPUT_OUTPUT_STATEMENTS:
            raise Unchanged(
                "the nest does input or output: " + _read_first_line(item)
            )

        if kind == "Assignment_Stmt":
            _check_assigned(get_assignment_target(item), reads, names, scope)

        if kind in DEFINED_OPERATIONS:
            raise Unchanged(
                f"the nest calls a function through an operator: {item}"
            )

        if _is_whole_reference(item):
            _check_object(item, reads, names)

        if _is_call(item, scope, names):
            _check_called(item, scope, reachable, names, versioned_helpers)


def _check_field_kinds(
    reads: Iterable[_Read], scope: Routine, names: Names
) -> None:
    """Check that the copies' type specs have their fields' kinds here."""
    for read in reads:
        type_spec = read.declaration.dtype
        scalar = read.declaration.bounds is None
        if not scalar or not _GATHERED_TYPE_SPEC.match(type_spec):
            raise Unchanged(
                f"the field {read.field} of {read.lists} is no REAL or INTEGER "
                "scalar"
            )

        spec = Intrinsic_Type_Spec(type_spec)
        module = read.module or _find_module_name(scope)
        changed = names.find_changed_kind(spec, module)
        if changed is not None:
            raise Unchanged(
                f"the kind {changed} of the field {read.field} is another "
                f"constant in {scope.qualified} than in {module}"
            )

        kinds = _read_kinds(spec, scope, names)
        if not _is_entry_kind(spec, scope, kinds):
            raise Unchanged(
                f"the field {read.field} of {read.lists} is {type_spec}, "
                "of a kind that an entry does not bind"
            )


def _is_call(item: Base, scope: Routine, names: Names) -> bool:
    """
    Tell whether a node of the routine ``scope`` calls a function.

    ``f(x)`` does where ``f`` is no array (see ``Names.is_call``), as does what
    the parser takes for a function reference or a structure constructor.
    What it takes for a reference to an intrinsic function does where a scope
    of the routine may give that name another meaning.
    """
    kind = kind_of(item)
    if kind == "Intrinsic_Function_Reference":
        return (
            names.resolver.find_meaning(
                scope.list_scopes_at(item), get_reference_name(item)
            )
            is not None
        )
    return kind in CALL_REFERENCES or names.is_call(item)


def _check_called(
    item: Base,
    scope: Routine,
    reachable: _Reachable[Any],
    names: Names,
    versioned_helpers: Collection[str],
) -> None:
    """
    Raise ``Unchanged`` if a function may change data or read a list.
    """
    name = get_reference_name(item)
    called = reachable.find_called(scope, item, name, names.resolver)
    if called is None or not is_declared_pure(called.node):
        raise Unchanged(
            "the nest calls a function that may change what the lists hold: "
            + name
        )

    if _returns_derived(called.node):
        raise Unchanged(
            f"the nest calls a function whose result is of derived type: {name}"
        )

    if called.qualified in versioned_helpers:
        return

    if _may_read_lists(called, reachable, names.modules):
        raise Unchanged(
            f"the nest calls a function that may read a list: {name}"
        )


def _may_read_lists(
    function: Routine, reachable: _Reachable[Any], modules: Modules
) -> bool:
    """
    Tell whether a function may read a list, itself or through the routines it
    calls.

    It may where it names a list or what the sources do not declare, and where
    it calls a routine that the source does not hold, or one through an
    operator.
    """
    routines = {function.qualified: function}

    # None ends the search at a possible read, before any more calls.
    def list_called(qualified: str | None) -> Iterator[str | None]:
        assert qualified is not None
        routine = routines[qualified]
        names = Names(routine, modules)
        for item in walk(routine.node):
            kind = kind_of(item)
            if kind in DEFINED_OPERATIONS or (
                kind == "Data_Ref" and _may_name_list(item, names)
            ):
                yield None
                return

            if kind == "Call_Stmt" or _is_call(item, routine, names):
                called = reachable.find_called(
                    routine, item, get_reference_name(item), modules.resolver
                )
                if called is None:
                    yield None
                    return
                routines[called.qualified] = called
                yield called.qualified

    return None in walk_closure([function.qualified], list_called)


def _may_name_list(reference: Base, names: Names) -> bool:
    """
    Tell whether a reference to a component may name a list: where it selects
    one on its way, as ``points(k)%ip(1)%coef`` does, or where the sources do
    not declare what it selects.
    """
    path = read_path(reference)
    if path is None or names.find_component(path) is None:
        return True

    return any(
        _is_list(names.find_component(path[:end]))
        for end in range(2, len(path) + 1)
    )


def _is_list(declaration: Declaration | None) -> bool:
    """
    Tell whether a declaration declares a list: an allocatable or pointer array
    of derived type.
    """
    return (
        declaration is not None
        and declaration.bounds is not None
        and _is_derived(declaration)
        and any(
            attribute in declaration.attributes
            for attribute in ("allocatable", "pointer")
        )
    )


def _read_first_line(statement: Base) -> str:
    """
    Read the first line of a statement as fparser writes it, for a reason:
    ``CALL touch(i)``.
    """
    return str(statement).split("\n", 1)[0].strip()


def _find_module_name(scope: Routine) -> str | None:
    """Find the name of the module that holds a routine, if one does."""
    return next(
        (
            get_module_name(host)
            for host in scope.hosts
            if kind_of(host) == "Module"
        ),
        None,
    )


def _read_kinds(spec: Base, scope: Routine, names: Names) -> KindScope:
    """
    Read named constants in a field's kind selector where the copy will stand.

    Evaluate each named constant where the resolver finds it, under its own
    name. Follow imports of intrinsic kinds to their original names.
    """
    kinds = KindScope()
    selector = find_kind_selector(spec)
    if selector is None:
        return kinds

    for name in list_kind_names(selector):
        found = names.find_kind_source(name, scope.chain)
        if isinstance(found, Declared):
            node = names.resolver.find_declaring_node(found)
            declaring = KindScope(find_part(node, "Specification_Part"))
            kinds.values[name] = _evaluate_kind(found.name, scope, declaring)
        elif found is not None:
            kinds.values[name] = found
    return kinds


def _evaluate_kind(name: str, scope: Routine, kinds: KindScope) -> int | None:
    """
    Evaluate the name of a kind as ``kinds`` give it; None where they do not.
    """
    # The error is dropped, so the routine's name can stand for its file.
    location = SourceLocation(FileLine(scope.qualified), ())
    try:
        return kinds.evaluate_constant(name, location)
    except CompilationError:
        return None


def _is_entry_kind(spec: Base, scope: Routine, kinds: KindScope) -> bool:
    """
    Tell whether an entry binds an array of a REAL or INTEGER type spec, as the
    constants ``kinds`` of the selected routine give its kind (see the module's
    description).
    """
    # The error is dropped, so the routine's name can stand for its file.
    location = SourceLocation(FileLine(scope.qualified), ())
    try:
        type_and_kind = get_intrinsic_type_spec(spec, kinds, location)
    except CompilationError:
        return True
    return type_and_kind in NUMERIC_TYPES


def _check_assigned(
    target: Base,
    reads: Mapping[str, _Read],
    names: Names,
    scope: Routine,
) -> None:
    """
    Check that an assignment to ``target`` writes nothing of the lists that a
    nest reads, ``reads``.

    It may write them where it assigns the table of the lists, what the
    sources do not declare, or an element of a list under another name, such
    as ``last(1)%coef`` after ``last => points(4)%ip``.
    A function's own scalar result variable is allowed.
    Raises ``Unchanged`` there.
    """
    if (
        kind_of(scope.node) == "Function_Subprogram"
        and kind_of(target) == "Name"
        and str(target).lower() == get_result_name(read_header(scope.node))
    ):
        return

    path = read_path(target)
    if path is None or names.find_component(path) is None:
        raise Unchanged(
            f"the nest assigns what the sources do not declare: {target}"
        )

    if path[0] in {read.lists.table for read in reads.values()}:
        raise Unchanged(f"the nest assigns the table of the lists: {path[0]}")

    # An object on the way to the target, from the variable on, may stand for an
    # element of a list where it is of the list's type, which declares the
    # same field, or for an element of the table where it is of the table's
    # type, which declares the same list.
    for end in range(1, len(path) + 1):
        for read in reads.values():
            if read.declaration in (
                names.find_component([*path[:end], read.field]),
                names.find_component(
                    [*path[:end], read.lists.component, read.field]
                ),
            ):
                raise Unchanged(
                    f"the nest may write the lists through another name: {target}"
                )


def _is_whole_reference(item: Base) -> bool:
    """
    Tell whether a node is a whole reference: one that no other reference
    holds.

    ``points(i)%n``, ``i``, ``v`` and the call ``f(t)`` are; ``points(i)`` and
    ``n`` in ``points(i)%n`` are not.
    """
    kind = kind_of(item)
    return (
        kind == "Data_Ref"
        or (
            kind == "Part_Ref" and find_parent_of_kind(item, "Data_Ref") is None
        )
        or (kind == "Name" and kind_of(get_parent(item)) not in _REFERENCES)
    )


def _check_object(
    reference: Base, reads: Mapping[str, _Read], names: Names
) -> None:
    """
    Check that a nest reads what a reference to a variable or a component
    selects, and names a list only to read a field of one of its elements.

    Raises ``Unchanged`` where the nest may do more with it.
    """
    path = read_path(reference)
    located = None if path is None else names.locate_component(path)

    # A component that the sources do not declare is a function that a type
    # binds.
    if kind_of(reference) == "Data_Ref" and located is None:
        raise Unchanged(
            f"the nest names what the sources do not declare: {reference}"
        )

    # An operator or an assignment may call a routine for an object of derived
    # type, and the end of such a value its final routine.
    if (
        located is not None
        and _is_derived(located.declaration)
        and not _is_inquired(reference)
    ):
        raise Unchanged(f"the nest uses an object of derived type: {reference}")

    if (
        path is not None
        and any(read.lists.is_selected_by(path) for read in reads.values())
        and normalize(reference) not in reads
    ):
        raise Unchanged(f"the nest names a list in another way: {reference}")


def _is_inquired(item: Base) -> bool:
    """
    Tell whether an object is an argument of an inquiry about bounds:
    ``points`` in ``size(points)`` or in ``ubound(points, 1)``.
    """
    holder = find_parent_past(item, {"Actual_Arg_Spec", "Actual_Arg_Spec_List"})
    return (
        holder is not None
        and kind_of(holder) == "Intrinsic_Function_Reference"
        and get_reference_name(holder) in ARRAY_INQUIRIES
    )


def _returns_derived(function: Base) -> bool:
    """
    Tell whether a function's result is of derived type, as its header or the
    declaration of its result says.
    """
    header = read_header(function)
    if kind_of(find_result_type_spec(header)) == "Declaration_Type_Spec":
        return True

    declaration = read_declarations(function).get(get_result_name(header))
    return declaration is not None and _is_derived(declaration)


def _is_derived(declaration: Declaration) -> bool:
    """Tell whether a declaration declares an object of derived type."""
    return _DERIVED_TYPE_SPEC.match(normalize(declaration.dtype)) is not None


def _name_copies(routine: str, reads: Collection[_Read]) -> _Gathering:
    """
    Name the copies that the gathering routine ``routine`` makes.

    For the first lists of ``fort_gath1``: ``fort_gath1_n1`` for the count of
    their elements, ``fort_gath1_start1`` and, for the field ``coef``,
    ``fort_gath1_1_coef``, so that no field's copy has the name of a count or
    a start.
    """
    places = {
        lists: place
        for place, lists in enumerate(
            dict.fromkeys(read.lists for read in reads), 1
        )
    }
    copies = {
        lists: _Copies(f"{routine}_n{place}", f"{routine}_start{place}", {})
        for lists, place in places.items()
    }
    for read in reads:
        copies[read.lists].fields.setdefault(
            read.field,
            _FieldCopy(
                f"{routine}_{places[read.lists]}_{read.field}",
                read.declaration.dtype,
            ),
        )
    return _Gathering(routine, copies)


def _write_reads(
    lines: Sequence[str],
    nest: Base,
    reads: Mapping[str, _Read],
    copies: Mapping[_Lists, _Copies],
    *,
    shifted: bool = False,
    local_reads: Mapping[str, _Read] | None = None,
) -> list[str]:
    """
    Write the lines of a nest with each read of a field of an element of a
    list reading its copy.

    ``points(i)%ip(j)%coef`` becomes
    ``fort_gath1_1_coef(fort_gath1_start1(i) + (j))``.
    A read continued over several lines keeps the same number of lines so
    inline comments stay on their original lines.
    ``local_reads`` names a helper's tables as it knows them after USE.
    Raises ``Unchanged`` where such a read cannot be rewritten in place or
    stands in a subscript of another.
    """
    code = Code(lines)
    plain = code.read_plain()
    by_local = local_reads if local_reads is not None else reads
    pattern = compile_name_pattern(
        sorted({read.lists.table for read in by_local.values()}), r"\s*\("
    )
    count = cursor = 0
    for match, opening, closing in code.list_references(pattern, text=plain):
        reference = _find_reference(code, plain, opening, closing)
        if reference is None:
            continue

        written = plain[match.start() : reference.end]
        key = normalize(written)
        read = by_local.get(key)
        if read is None:
            continue

        # A read in a subscript of one that is written already stays as it is.
        if match.start() < cursor:
            raise Unchanged(
                f"a read of a list stands in a subscript of another: {written}"
            )

        if (
            code.text[match.start() : reference.end]
            != code.masked[match.start() : reference.end]
        ):
            raise Unchanged(
                "a read of a list cannot be rewritten in place: "
                + collapse_blanks(written)
            )

        replacement = copies[reads[key].lists].write_read(
            read.field, reference, shifted=shifted
        )
        newlines = written.count("\n")
        if newlines:
            head, tail = replacement.split("(", 1)

            # Keep intermediate lines blank for their original comments.
            # An ampersand on its own is not a continuation line.
            replacement = f"{head}( &" + "\n" * newlines + f"  {tail}"

        code.change(match.start(), reference.end, replacement)
        cursor = reference.end
        count += 1

    if count != sum(
        1
        for item in walk(nest)
        if kind_of(item) == "Data_Ref" and normalize(item) in by_local
    ):
        raise Unchanged("a read of a list cannot be rewritten in place")

    return code.write_lines()


def _find_reference(
    code: Code, plain: str, opening: int, closing: int | None
) -> _Reference | None:
    """
    Find the read of a field of an element of a list whose first subscript
    opens at ``opening``: ``(i)%ip(j)%coef`` of ``points(i)%ip(j)%coef``.

    Reads from ``plain`` (see ``Code.read_plain``) so references continued
    across lines match.
    None where no component with a subscript and a field follow, or where a
    parenthesis is not closed in these lines.
    """
    if closing is None:
        return None

    component = re.match(r"\s*%\s*\w+\s*\(", plain[closing + 1 :])
    if component is None:
        return None

    list_opening = closing + component.end()
    list_closing = find_closing_parenthesis(plain, list_opening)
    if list_closing is None:
        return None

    field = re.match(r"\s*%\s*\w+\b(?!\s*[(%])", plain[list_closing + 1 :])
    if field is None:
        return None

    end = list_closing + 1 + field.end()
    if (
        code.text[opening:end] != code.masked[opening:end]
        and code.text[opening:closing] == code.masked[opening:closing]
    ):
        return None

    return _Reference(
        end,
        collapse_blanks(plain[opening + 1 : closing]),
        collapse_blanks(plain[list_opening + 1 : list_closing]),
    )


def _find_directives_start(lines: Sequence[str], first: int) -> int:
    """
    Find the line where the directives that go with the loop at line
    ``first`` begin: the loop itself where none stands before it.
    """
    start = first
    while start > 1 and _DIRECTIVE.match(lines[start - 2]):
        start -= 1
    return start


def _write_switch(
    gathering: _Gathering,
    lines: Sequence[str],
    first: int,
    last: int,
    rewritten: Sequence[str],
) -> Edit:
    """
    Write the switch between the nest that reads the copies and the original
    one, in place of the nest at lines ``first`` to ``last``.

    The nest that reads the copies runs after what gathers them.
    For the lists ``points%ip``:

        if (fort_gath1_compiled) then
          call fort_gath1_count(fort_gath1_n1)
          ...
          call fort_gath1()
        do i = 1, size(points)  ! reads fort_gath1_1_coef
          ...
        end do
        else
        do i = 1, size(points)  ! reads points(i)%ip(j)%coef
          ...
        end do
        end if

    The directives that stand before the nest stand before each of the two.
    """
    start = _find_directives_start(lines, first)
    margin = read_indent(lines[first - 1])
    directives = lines[start - 1 : first - 1]
    preparation = indent(_write_preparation(gathering), margin + "  ")
    return Edit(
        start,
        last,
        write_switch_construct(
            gathering.tag,
            margin,
            [f"{preparation}\n", *directives, *rewritten],
            [*directives, *lines[first - 1 : last]],
        ),
    )


def _write_preparation(gathering: _Gathering) -> str:
    """
    Write what stands before a nest: the count of the elements of the lists,
    the allocation of the copies where their shapes no longer fit, and the
    gathering.

    For the lists ``points%ip``:

        call fort_gath1_count(fort_gath1_n1)
        if (allocated(points)) then
          ...
        end if
        call fort_gath1()
    """
    allocations = "\n".join(
        _guard(lists, _write_allocations(lists, list_copies))
        for lists, list_copies in gathering.copies.items()
    )
    return dedent("""\
        call {routine}_count({totals})
        {allocations}
        call {routine}()""").format(
        routine=gathering.routine,
        totals=gathering.totals,
        allocations=allocations,
    )


def _write_allocations(lists: _Lists, list_copies: _Copies) -> str:
    """
    Write the allocation of the copies of the lists where their shapes no
    longer fit (see ``storage.write_allocation_lines``).
    """
    start, table, total = list_copies.start, lists.table, list_copies.total
    if lists.rank == 1:
        stale = (
            f"lbound({start}, 1) /= lbound({table}, 1) .or. "
            f"ubound({start}, 1) /= ubound({table}, 1)"
        )
        shape = f"lbound({table}, 1):ubound({table}, 1)"
    else:
        stale = (
            f"any(lbound({start}) /= lbound({table})) .or. "
            f"any(ubound({start}) /= ubound({table}))"
        )
        shape = ", ".join(
            f"lbound({table}, {axis}):ubound({table}, {axis})"
            for axis in range(1, lists.rank + 1)
        )
    lines = write_allocation_lines(start, stale=stale, shape=shape)

    # A copy of a field has one element at least: the domain keeps no empty
    # array, so the nest would run on the host where all the lists are empty.
    for field_copy in list_copies.fields.values():
        lines += write_allocation_lines(
            field_copy.copy,
            stale=f"size({field_copy.copy}, kind=c_size_t) /= "
            f"max({total}, 1_c_size_t)",
            shape=f"max({total}, 1_c_size_t)",
        )
    return "\n".join(lines)


def _guard(lists: _Lists, block: str) -> str:
    """
    Guard a block that goes through the elements of the lists' table, so that
    it runs only where an allocatable table is allocated.
    """
    if not lists.allocatable:
        return block

    return dedent("""\
        if (allocated({table})) then
        {block}
        end if""").format(table=lists.table, block=indent(block, "  "))


def _declare_copies(
    rewrite: Rewrite,
    scope: Routine,
    gatherings: Iterable[_Gathering],
    version_uses: Sequence[str],
) -> None:
    """
    Declare a selected routine's switches, copies and totals, after the USE
    statement that gives the totals their kind and the USE statements
    ``version_uses`` that bring the **Versions** of Helpers of other modules.
    """
    last_header_line = read_line_span(read_header(scope.node))[1]
    uses = [_SIZE_KIND, *version_uses]
    declarations = _write_copy_declarations(gatherings)

    # A routine without specifications has its declarations after the header
    # too, where they follow the USE statement.
    if find_declarations_end(scope.node) == last_header_line:
        uses, declarations = uses + declarations, []

    margin = read_header_margin(scope.node, rewrite.lines)
    rewrite.edits.append(
        Edit.insert_after(
            last_header_line, [margin + line + "\n" for line in uses]
        )
    )
    rewrite.declare(scope.node, declarations)


def _write_copy_declarations(gatherings: Iterable[_Gathering]) -> list[str]:
    """
    Write the declarations of a selected routine's switches, copies and totals.

    The copies are SAVE allocatable variables of the routine.
    For the lists ``points%ip`` and their field ``coef``:

        logical, parameter :: fort_gath1_compiled = .true.
        integer(c_size_t) :: fort_gath1_n1
        integer, allocatable, save :: fort_gath1_start1(:)
        REAL(KIND = 8), allocatable, save :: fort_gath1_1_coef(:)
    """
    declarations: list[str] = []
    for gathering in gatherings:
        declarations.append(write_switch(gathering.tag))
        for lists, list_copies in gathering.copies.items():
            colons = ", ".join(":" * lists.rank)
            declarations += [
                f"integer(c_size_t) :: {list_copies.total}",
                f"integer, allocatable, save :: {list_copies.start}({colons})",
                *(
                    f"{type_spec}, allocatable, save :: {copy}(:)"
                    for copy, type_spec in list_copies.fields.values()
                ),
            ]
    return declarations


def _write_gatherers(scope: Routine, gatherings: Sequence[_Gathering]) -> Edit:
    """
    Write the routines that count and gather, as routines written inside the
    selected routine, before its END statement.
    """
    _first, last = read_line_span(scope.node)
    routines = [
        routine
        for gathering in gatherings
        for routine in (_write_counter(gathering), _write_gatherer(gathering))
    ]

    # They are the first routines that the selected routine holds.
    if find_part(scope.node, "Internal_Subprogram_Part") is None:
        routines.insert(0, "contains")
    return Edit.insert_before(
        last,
        [line + "\n" for routine in routines for line in routine.splitlines()],
    )


def _write_counter(gathering: _Gathering) -> str:
    """
    Write the routine that counts the elements of the lists of the elements of
    each table.

    For the lists ``p%ip``, with ``e`` and ``t`` short for ``fort_gath1_e`` and
    ``fort_gath1_n1``:

        subroutine fort_gath1_count(t)
          integer(c_size_t), intent(out) :: t
          integer :: e
          t = 0
          if (allocated(p)) then
            do e = lbound(p, 1), ubound(p, 1)
              if (allocated(p(e)%ip)) t = t + size(p(e)%ip, kind=c_size_t)
            end do
          end if
        end subroutine fort_gath1_count
    """
    counts: list[str] = []
    for lists, list_copies in gathering.copies.items():
        element_list = gathering.write_list(lists)
        total = list_copies.total
        counting = (
            f"if (allocated({element_list})) "
            f"{total} = {total} + size({element_list}, kind=c_size_t)"
        )
        counts.append(
            dedent("""\
                {total} = 0
                {loop}""").format(
                total=total,
                loop=_guard(
                    lists, _write_element_loop(gathering, lists, counting)
                ),
            )
        )
    elements = ", ".join(gathering.list_elements(gathering.max_rank))
    return dedent("""\
        subroutine {routine}_count({totals})
          integer(c_size_t), intent(out) :: {totals}
          integer :: {elements}
        {counts}
        end subroutine {routine}_count""").format(
        routine=gathering.routine,
        totals=gathering.totals,
        elements=elements,
        counts=indent("\n".join(counts), "  "),
    )


def _write_gatherer(gathering: _Gathering) -> str:
    """
    Write the routine that gathers the fields of the lists of the elements of
    tables into their copies, which the selected routine has allocated.

    For the lists ``points%ip`` and their field ``coef``, with ``e``, ``k`` and
    ``n`` short for ``fort_gath1_e``, ``fort_gath1_k`` and ``fort_gath1_n``:

        subroutine fort_gath1()
          integer :: e, k, n
          if (allocated(points)) then
            n = 0
            do e = lbound(points, 1), ubound(points, 1)
              if (allocated(points(e)%ip)) then
                fort_gath1_start1(e) = n + 1 - lbound(points(e)%ip, 1)
                do k = lbound(points(e)%ip, 1), ubound(points(e)%ip, 1)
                  n = n + 1
                  fort_gath1_1_coef(n) = points(e)%ip(k)%coef
                end do
              else
                fort_gath1_start1(e) = 0
              end if
            end do
          end if
        end subroutine fort_gath1
    """
    elements = ", ".join(gathering.list_elements(gathering.max_rank))
    index = f"{gathering.routine}_k"
    copied = f"{gathering.routine}_n"
    gathered: list[str] = []
    for lists, list_copies in gathering.copies.items():
        element_list = gathering.write_list(lists)
        start_element = gathering.write_start_element(lists, list_copies)
        fields = "\n".join(
            f"{field_copy.copy}({copied}) = {element_list}({index})%{field}"
            for field, field_copy in list_copies.fields.items()
        )
        copying = dedent("""\
            if (allocated({element_list})) then
              {start_element} = {copied} + 1 - lbound({element_list}, 1)
              do {index} = lbound({element_list}, 1), ubound({element_list}, 1)
                {copied} = {copied} + 1
            {fields}
              end do
            else
              {start_element} = 0
            end if""").format(
            element_list=element_list,
            start_element=start_element,
            index=index,
            copied=copied,
            fields=indent(fields, "    "),
        )
        gathered.append(
            _guard(
                lists,
                dedent("""\
                    {copied} = 0
                    {loop}""").format(
                    copied=copied,
                    loop=_write_element_loop(gathering, lists, copying),
                ),
            )
        )
    return dedent("""\
        subroutine {routine}()
          integer :: {elements}, {index}, {copied}
        {gathered}
        end subroutine {routine}""").format(
        routine=gathering.routine,
        elements=elements,
        index=index,
        copied=copied,
        gathered=indent("\n".join(gathered), "  "),
    )


def _write_element_loop(gathering: _Gathering, lists: _Lists, body: str) -> str:
    """
    Write nested loops of the routines that count and gather, going through the
    elements of the lists' table in column-major order around ``body``.

    For the lists ``points%ip``, with ``e`` short for ``fort_gath1_e``:

        do e = lbound(points, 1), ubound(points, 1)
          ...
        end do
    """
    nested = body
    for axis, element in enumerate(gathering.list_elements(lists.rank), 1):
        nested = dedent("""\
            do {element} = lbound({table}, {axis}), ubound({table}, {axis})
            {nested}
            end do""").format(
            element=element,
            table=lists.table,
            axis=axis,
            nested=indent(nested, "  "),
        )
    return nested


def _merge_reads(
    direct_reads: Mapping[str, _Read], helpers: Iterable[_HelperPlan]
) -> dict[str, _Read]:
    """Merge direct nest reads and mapped helper reads into one dict."""
    merged = dict(direct_reads)
    for helper in helpers:
        for key, read in helper.reads.items():
            merged.setdefault(f"{helper.callee.qualified}::{key}", read)
    return merged


def _plan_helpers(
    nest: Base,
    scope: Routine,
    reachable: _Reachable[Any],
    caller_names: Names,
) -> dict[str, _HelperPlan]:
    """
    Find pure **Helpers** called from ``nest`` whose list reads can be
    gathered into copies and passed as extra dummy arguments.
    """
    plans: dict[str, _HelperPlan] = {}
    calls = _collect_helper_calls(nest, scope, reachable, caller_names)
    for call in calls:
        qualified = call.callee.qualified
        if qualified in plans:
            continue

        plan = _collect_helper_plan(
            call.callee,
            scope,
            reachable,
            caller_names,
            plans,
            ancestors=frozenset({scope.qualified}),
        )
        if plan is not None:
            plans[qualified] = plan
    return plans


def _collect_helper_calls(
    node: Base,
    scope: Routine,
    reachable: _Reachable[Any],
    names: Names,
) -> list[_HelperCall]:
    """List resolved calls inside ``node``."""
    found: list[_HelperCall] = []
    for item in walk(node):
        if not _is_call(item, scope, names):
            continue

        name = get_reference_name(item)
        called = reachable.find_called(scope, item, name, names.resolver)
        if called is not None:
            found.append(_HelperCall(name, called))
    return found


def _collect_helper_plan(
    callee: Routine,
    root_scope: Routine,
    reachable: _Reachable[Any],
    root_names: Names,
    plans: dict[str, _HelperPlan],
    ancestors: frozenset[str],
) -> _HelperPlan | None:
    """
    Collect list reads inside ``callee`` and its pure callees.

    Returns None when ``callee`` has no gatherable list read (for example a
    pointer list or unknown call). Raises ``Unchanged`` when a table is
    shadowed or invisible in ``root_scope``, or when ``callee`` is recursive
    or cannot be versioned.
    """
    if (
        not is_declared_pure(callee.node)
        or _returns_derived(callee.node)
        or not _may_read_lists(callee, reachable, root_names.modules)
    ):
        return None

    if callee.qualified in ancestors:
        raise Unchanged(f"recursive helper reads a list: {callee.qualified}")

    if kind_of(callee.node) != "Function_Subprogram":
        return None

    execution = find_part(callee.node, "Execution_Part")
    if execution is None:
        return None

    callee_names = Names(callee, root_names.modules)
    # The version indexes the starts with the dummy.
    # Its actual argument can differ between calls as well as between
    # iterations of the nest.
    callee_varying = set(
        list_dummy_names(callee.node)
    ) | collect_assigned_names([execution], loops=DO_STATEMENT)
    raw_reads = _find_list_reads(execution, callee_names, callee_varying)
    reads: dict[str, _Read] = {}
    local_tables: dict[str, str] = {}
    for key, read in raw_reads.items():
        table = read.lists.table
        mod_var = callee_names.find_module_variable(table)
        if mod_var is not None:
            caller_table = (
                table
                if root_names.find_module_variable(table) == mod_var
                else root_names.find_name_of(mod_var)
            )
            if caller_table is None:
                raise Unchanged(
                    f"the table {table} read in {callee.qualified} is not "
                    f"visible in {root_scope.qualified}"
                )
        elif (
            callee.is_internal()
            and callee.hosts[-1] is root_scope.node
            and table not in read_declarations(callee.node)
            and root_names.find(table) is not None
        ):
            caller_table = table
        else:
            raise Unchanged(
                f"the table {table} read in {callee.qualified} is not visible "
                f"in {root_scope.qualified}"
            )
        if caller_table != table:
            local_tables[caller_table] = table

        # A type of the Helper's module is not one of the caller's.
        reads[key] = read.with_table(caller_table)._replace(
            module=read.module or _find_module_name(callee)
        )

    called_versions: dict[str, str] = {}
    subcalls = _collect_helper_calls(execution, callee, reachable, callee_names)
    for call in subcalls:
        subcallee = call.callee
        if subcallee.qualified not in plans:
            subplan = _collect_helper_plan(
                subcallee,
                root_scope,
                reachable,
                root_names,
                plans,
                ancestors=ancestors | {callee.qualified},
            )
            if subplan is None:
                continue
            plans[subcallee.qualified] = subplan
        called_versions[call.name.lower()] = subcallee.qualified

    if not reads and not called_versions:
        return None

    _check_helper_versionable(callee)
    needed: dict[_Lists, list[str]] = {}
    for read in reads.values():
        fields = needed.setdefault(read.lists, [])
        if read.field not in fields:
            fields.append(read.field)
    for sub_qualified in called_versions.values():
        for lists, fields in plans[sub_qualified].needed.items():
            target = needed.setdefault(lists, [])
            for field in fields:
                if field not in target:
                    target.append(field)

    return _HelperPlan(
        callee=callee,
        reads=reads,
        local_tables=local_tables,
        called_versions=called_versions,
        needed=needed,
    )


def _check_helper_versionable(callee: Routine) -> None:
    """
    Raise ``Unchanged`` if a helper cannot receive a version with extra
    dummy arguments.
    """
    reason = find_reason_against_version(callee)
    if reason is not None:
        raise Unchanged(reason)

    if find_part(callee.node, "Internal_Subprogram_Part") is not None:
        raise Unchanged(
            f"{callee.qualified} holds internal routines and cannot be "
            "versioned"
        )

    header = read_header(callee.node)
    if "elemental" in list_prefix_specs(header):
        raise Unchanged(
            f"{callee.qualified} is ELEMENTAL and cannot take array arguments"
        )

    binding = get_header_binding(header)
    if binding is not None and binding.name is not None:
        raise Unchanged(
            f"{callee.qualified} has a BIND(C, NAME=...) clause and cannot be "
            "versioned"
        )


def _list_extra_args(
    needed: Mapping[_Lists, Sequence[str]],
    copies: Mapping[_Lists, _Copies],
    *,
    caller_is_helper: bool,
) -> _ExtraArgs:
    """
    Return extra dummy names and actual expressions for a **Version** of a
    helper.
    """
    dummies: list[str] = []
    actuals: list[str] = []
    for lists, fields in needed.items():
        list_copies = copies[lists]
        dummies.append(list_copies.start)
        actuals.append(list_copies.start)
        for axis in range(1, lists.rank + 1):
            lb_name = f"{list_copies.start}_lb{axis}"
            dummies.append(lb_name)
            actuals.append(
                lb_name
                if caller_is_helper
                else f"lbound({list_copies.start}, {axis})"
            )
        for field in fields:
            copy_name = list_copies.fields[field].copy
            dummies.append(copy_name)
            actuals.append(copy_name)
    return _ExtraArgs(dummies, actuals)


def _find_called_version_map(
    node: Base,
    scope: Routine,
    reachable: _Reachable[Any],
    names: Names,
    helpers: Mapping[str, _HelperPlan],
) -> dict[str, str]:
    """Map lower-case callee names in ``node`` to qualified helper keys."""
    return {
        call.name.lower(): call.callee.qualified
        for call in _collect_helper_calls(node, scope, reachable, names)
        if call.callee.qualified in helpers
    }


def _write_helper_calls(
    lines: Sequence[str],
    called_versions: Mapping[str, str],
    helpers: Mapping[str, _HelperPlan],
    version_names: Mapping[str, str],
    copies: Mapping[_Lists, _Copies],
    *,
    caller_is_helper: bool,
) -> list[str]:
    """
    Rewrite calls to versioned helpers in ``lines`` so they call the version
    and pass the extra gathered-copy arguments.
    """
    if not called_versions:
        return list(lines)

    code = Code(lines)
    plain = code.read_plain()
    pattern = compile_name_pattern(sorted(called_versions), r"\s*\(")
    for match, opening, closing in code.list_references(
        pattern, text=plain, skip_components=True
    ):
        spelling = match.group(0).split("(", 1)[0].strip().lower()
        qualified = called_versions.get(spelling)
        if qualified is None:
            continue

        if closing is None:
            raise Unchanged(f"a call of {spelling} is not closed in its nest")

        helper = helpers[qualified]
        dummies, actuals = _list_extra_args(
            helper.needed, copies, caller_is_helper=caller_is_helper
        )
        inside = plain[opening + 1 : closing]
        parts = find_top_level_parts(inside, ",")

        # Positional arguments would fill any optional dummies left out.
        supplied = len(parts) if inside.strip() else 0
        use_keywords = supplied < len(
            list_dummy_names(helper.callee.node)
        ) or any(_KEYWORD_ARG.match(inside, begin, end) for begin, end in parts)
        extra = ", ".join(
            f"{dummy}={actual}" if use_keywords else actual
            for dummy, actual in zip(dummies, actuals, strict=True)
        )
        separator = ", " if inside.strip() else ""
        code.change(
            match.start(),
            match.start() + len(spelling),
            version_names[qualified],
        )
        code.change(closing, closing, f"{separator}{extra}", order=1)

    return code.write_lines()


def _write_gathered_version(
    helper: _HelperPlan,
    version_name: str,
    helpers: Mapping[str, _HelperPlan],
    version_names: Mapping[str, str],
    copies: Mapping[_Lists, _Copies],
    lines: Sequence[str],
    uses: Sequence[str],
) -> Edit:
    """
    Build a copy of ``helper.callee`` named ``version_name`` that takes
    gathered copies as extra ``intent(in)`` dummy arguments.

    ``lines`` are the lines of the Helper's source, and ``uses`` the USE
    statements that bring the Versions it calls of Helpers of other modules.
    """
    callee = helper.callee
    extra_dummies = _list_extra_args(
        helper.needed, copies, caller_is_helper=True
    ).dummies

    def add_dummies(dummies: str) -> str:
        existing = dummies.strip()
        return ", ".join(
            [existing, *extra_dummies] if existing else extra_dummies
        )

    def write_body(execution: Base, body: list[str]) -> list[str]:
        if helper.reads:
            body = _write_reads(
                body,
                execution,
                helper.reads,
                copies,
                shifted=True,
                local_reads=helper.find_local_reads(),
            )
        if helper.called_versions:
            body = _write_helper_calls(
                body,
                helper.called_versions,
                helpers,
                version_names,
                copies,
                caller_is_helper=True,
            )

        return body

    margin = read_header_margin(callee.node, lines)
    extra_declarations = _write_helper_declarations(
        helper.needed, copies, margin
    )

    version = write_version(
        callee,
        lines,
        version_name,
        kind="gathered",
        dummies=add_dummies,
        uses=[f"{margin}  {use}\n" for use in uses],
        extra=[line + "\n" for line in extra_declarations],
        body=write_body,
    )
    _first, last = read_line_span(callee.node)
    return Edit.insert_after(last, version)


def _write_helper_declarations(
    needed: Mapping[_Lists, Sequence[str]],
    copies: Mapping[_Lists, _Copies],
    margin: str,
) -> list[str]:
    """Write ``intent(in)`` declarations for a helper's extra dummies."""
    inner = margin + "  "
    declarations: list[str] = []
    for lists, fields in needed.items():
        list_copies = copies[lists]
        colons = ", ".join(":" * lists.rank)
        declarations.append(
            f"{inner}integer, intent(in) :: {list_copies.start}({colons})"
        )
        for axis in range(1, lists.rank + 1):
            declarations.append(
                f"{inner}integer, intent(in) :: {list_copies.start}_lb{axis}"
            )
        for field in fields:
            field_copy = list_copies.fields[field]
            declarations.append(
                f"{inner}{field_copy.type_spec}, intent(in) :: "
                f"{field_copy.copy}(:)"
            )
    return declarations


_TYPE_NAME = re.compile(r"(?i)\btype\s*\(\s*(\w+)\s*\)")


def _collect_gathered_fields(
    reads: Mapping[str, _Read], names: Names
) -> list[str]:
    """Identify a field by its list type in the module defining that type."""
    fields: set[str] = set()
    for read in reads.values():
        located = names.locate_component(
            [read.lists.table, read.lists.component]
        )
        assert located is not None
        matched = _TYPE_NAME.search(located.declaration.dtype)
        assert matched is not None
        name = matched.group(1).lower()
        declared = (
            names.resolver.find_within(located.module, name, type_name=True)
            if located.module
            else names.resolver.find_declared(names.chain, name, type_name=True)
        )
        if isinstance(declared, Declared):
            name = declared.name
            module = (
                declared.module or names.modules.read_declaring(declared).module
            )
        else:
            module = located.module

        fields.add(f"{module or ''}::{name}%{read.field}")
    return sorted(fields)


def _collect_gathered_tables(
    copies: Mapping[_Lists, _Copies], scope: Routine, names: Names
) -> list[GatheredTable]:
    """Describe each table whose lists a gathering copies."""
    dummies = set(list_dummy_names(scope.node))
    own = read_declarations(scope.node)
    tables: dict[str, GatheredTable] = {}
    for lists in copies:
        if lists.table in tables:
            continue

        mod_var = names.find_module_variable(lists.table)
        is_dummy = lists.table in dummies
        own_decl = own.get(lists.table)
        is_local = (
            mod_var is None
            and not is_dummy
            and own_decl is not None
            and "save" not in own_decl.attributes
            and not own_decl.initialized
        )
        if mod_var is not None:
            resource = f"{mod_var.module}::{mod_var.name}"
        elif is_dummy:
            resource = f"argument::{lists.table}"
        else:
            resource = f"{scope.qualified}::{lists.table}"

        tables[lists.table] = {
            "name": lists.table,
            "rank": lists.rank,
            "allocatable": lists.allocatable,
            "dummy": is_dummy,
            "local": is_local,
            "resource": resource,
        }
    return list(tables.values())


def guard_list_gathers(text: str, gathered: Iterable[Mapping[str, Any]]) -> str:
    """
    Guard each compiled gathering's preparation with a SAVE key so lists are
    counted and gathered only when the resident domain generation, stamp, or a
    dummy table's identity/bounds may have changed.

    Skips gatherings that read a non-SAVE local table.
    """
    wanted = [
        record
        for record in gathered
        if record.get("compiled", True)
        and "tag" in record
        and not any(table["local"] for table in record.get("tables", ()))
    ]
    if not wanted:
        return text

    tree = parse_fortran(text)
    lines = text.splitlines(keepends=True)
    by_proc = {scope.qualified: scope for scope in list_routines(tree)}
    edits: list[Edit] = []
    for record in wanted:
        tag = record["tag"]
        routine = tag.removesuffix("_")
        proc = by_proc.get(record["routine"])
        if proc is None:
            raise ValueError(
                f"Routine {record['routine']} missing for gather {tag}"
            )

        span = _find_preparation_span(proc.node, tag, routine)
        if span is None:
            raise ValueError(
                f"Preparation block for {tag} not found in {record['routine']}"
            )

        first, last = span
        margin = read_indent(lines[first - 1])
        prep_lines = lines[first - 1 : last]
        tables = list(record.get("tables", ()))
        wrapped = _write_refresh_block(routine, tables, prep_lines, margin)
        edits.append(Edit(first, last, wrapped))

    return "".join(apply_edits(lines, edits))


def _find_preparation_span(
    node: Base, tag: str, routine: str
) -> tuple[int, int] | None:
    """
    Find the first and last line of a gathering's preparation inside the
    ``then`` branch of ``if ({tag}compiled) then``.
    """
    expected_test = normalize(write_switch_test(tag))
    call_pattern = re.compile(rf"(?i)\bcall\s+{re.escape(routine)}(?!\w)")
    for item in walk(node):
        if kind_of(item) != "If_Construct":
            continue

        # The parser may put the comment lines before the construct in it.
        children = list(
            dropwhile(
                lambda child: kind_of(child) == "Comment", list_children(item)
            )
        )
        if not children or normalize(children[0]) != expected_test:
            continue

        branch: list[Base] = []
        for child in children[1:]:
            if kind_of(child) in {"Else_Stmt", "Else_If_Stmt", "End_If_Stmt"}:
                break
            branch.append(child)

        if not branch:
            return None

        first_line = read_line_span(branch[0])[0]
        last_line: int | None = None
        for child in branch:
            if call_pattern.search(str(child)):
                last_line = read_line_span(child)[1]
                break

        if last_line is None:
            return None
        return first_line, last_line
    return None


def _write_dummy_key(routine: str, table: Mapping[str, Any], slot: int) -> str:
    """Identify a contiguous dummy by its address and bounds on every axis."""
    name = table["name"]
    last = slot + 2 * table["rank"]
    probe = dedent(f"""\
        if (size({name}) > 0) then
          if (is_contiguous({name})) then
            {routine}_now({slot}) = transfer(c_loc({name}), 0_c_int64_t)
            {routine}_now({slot + 1}:{last}) = [lbound({name}, kind=c_int64_t), ubound({name}, kind=c_int64_t)]
          else
            {routine}_cacheable = .false.
          end if
        else
          {routine}_cacheable = .false.
        end if""")
    if not table["allocatable"]:
        return probe

    return dedent("""\
        if (allocated({name})) then
        {probe}
        else
          {routine}_cacheable = .false.
        end if""").format(name=name, probe=indent(probe, "  "), routine=routine)


def _write_refresh_block(
    routine: str,
    tables: Sequence[Mapping[str, Any]],
    prep_lines: Sequence[str],
    margin: str,
) -> list[str]:
    """Reuse the copies while the same tables have had no possible write."""
    length = 2
    probes: list[str] = []
    for table in tables:
        if table["dummy"]:
            probes.append(_write_dummy_key(routine, table, length + 1))
            length += 1 + 2 * table["rank"]
        elif table["allocatable"]:
            probes.append(
                f"if (.not. allocated({table['name']})) {routine}_cacheable = .false."
            )

    # The gather can run outside a stay or publish the domain.
    # Store its final key only for copies that a later call may reuse.
    block = dedent("""\
        block
          use, intrinsic :: iso_c_binding, only: {imports}
          use fort_resident_application, only: resident
          integer(c_int64_t), save :: {routine}_key({length}) = -1_c_int64_t
          integer(c_int64_t) :: {routine}_now({length})
          logical :: {routine}_cacheable
          {routine}_cacheable = resident%active
          {routine}_now = 0_c_int64_t
          {routine}_now(1:2) = [resident%generation, resident%list_stamp]
        {probes}
          if (.not. {routine}_cacheable .or. any({routine}_key /= {routine}_now)) then
        {preparation}
            if (resident%active .and. {routine}_cacheable) then
              {routine}_key = {routine}_now
              {routine}_key(1:2) = [resident%generation, resident%list_stamp]
            else
              {routine}_key = -1_c_int64_t
            end if
          end if
        end block
        """).format(
        routine=routine,
        imports="c_int64_t, c_loc" if length > 2 else "c_int64_t",
        length=length,
        probes=indent("\n".join(probes), "  "),
        preparation=indent(dedent("".join(prep_lines)).rstrip(), "    "),
    )
    return indent(block, margin).splitlines(keepends=True)
