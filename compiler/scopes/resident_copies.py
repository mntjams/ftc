"""
Calls that would hand a routine a copy of an array where the routine sees to the
array itself.

A dummy array that is CONTIGUOUS, of explicit shape or of assumed size takes an
actual argument that is not known to be contiguous through a copy: the caller
packs the array into a temporary before the call and unpacks it after.
gfortran 11 does so for a CONTIGUOUS dummy even where the array is contiguous
when the program runs. A routine that sees to its own arrays (a selected or a
followed one, or a host routine that only hands its arrays on to them) is then
handed the temporary, of which the domain knows nothing: its statements take
their values from the host, where they may be stale, its entries bind the
temporary, and what they leave of it on the device is lost when the temporary is
unpacked from the host's values, while the domain keeps a registration at
storage that is freed. The audit counts an array handed whole to such a routine
as the routine's business, which holds only where no copy is made.

``find_copied_calls`` finds such calls, which ``compiler.resident.copies``
writes anew in the resident sources (see there): where the arrays turn out
contiguous when the call runs, a CONTIGUOUS pointer hands each over as it
stands, and otherwise the stay on the device ends before the call.

A section that such a dummy takes is a copy too. The audit sees the array
used at the call: the statement brings the array back and, where the callee
may change it and entries run in the call, the stay on the device ends before
it. A section that such a callee only reads leaves the device with a
registration of the freed copy, which a later copy at the same address would
be taken for: the stay ends before its call as well.

Any dummy array takes a value that no variable holds through a copy, such as
``[first, w(1:n)]`` or ``(w)``, and an **Element field** such as ``points%x``.
Where entries may run in the call, it manages a temporary of its own for such a
value, which the domain knows of and which it releases. Where no temporary can
stand in (in a function reference, for a field the callee may change, ...), the
stay ends before the statement instead.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import replace
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    find_statement_of,
    get_item_span,
    get_result_name,
    is_declared_pure,
    kind_of,
    require_header,
    unwrap_parentheses,
)
from compiler.scopes.resident_arguments import (
    UNKNOWN_DUMMY,
    HandedCopy,
    describe_copy,
    find_handed_copy,
    may_hand_copy,
    reads_element_field,
    takes_descriptor,
)
from compiler.scopes.resident_calls import (
    calls_pure_scalar_function,
    find_expression_call,
    find_routine,
    list_call_sites,
    resolve_assignment,
)
from compiler.scopes.resident_export import make_host_statement_id
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_followed import HostRecord
from compiler.scopes.resident_references import (
    read_component_reference,
    read_type_fields,
)
from compiler.source_analysis.associate_names import (
    find_leading_name,
)
from compiler.source_analysis.callees import (
    OPERATIONS,
    pair_call_arguments,
)
from compiler.source_analysis.component_bindings import (
    find_source_scope,
)
from compiler.source_analysis.names import CALL_REFERENCES
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    SourceEffects,
)
from compiler.source_analysis.statement_effects import read_called_name
from compiler.source_analysis.syntax_queries import (
    DERIVED_TYPE,
    find_exit_statement,
    normalize_text_of,
    write_text_of,
)
from compiler.source_analysis.value_types import ValueTypes

# The types of the arrays a call points at, and of the values it copies into a
# temporary of its own, declared as ``type(kind(array))``.
_COPIED_TYPES = frozenset({"real", "integer", "logical", "complex"})


class CopiedArgument(TypedDict):
    """
    An actual argument that a call would hand over through a copy (see
    ``CopiedCall``).
    """

    # Its place among the actual arguments, from zero; its text; the name of the
    # array it is or is a part of.
    position: int
    actual: str
    array: str

    type: str
    rank: int

    # Whether the actual is a pointer, which may be pointed at.
    pointer: bool

    # Whether it is an array handed whole, not a section or a value.
    # The audit leaves such an array to the callee.
    whole: bool

    # Whether something can stand in for it: a CONTIGUOUS pointer for an array
    # handed whole, where it is contiguous, or a temporary for a value.
    replaceable: bool


class CopiedCall(TypedDict):
    """
    A statement whose call hands routines that see to their arrays copies, and
    what stands in for them.
    """

    routine: str
    source: str
    first_line: int
    last_line: int

    callees: list[str]

    # Whether the call may run a routine that the sources do not show, or hand a
    # known one its arguments in an unknown order.
    unseen: NotRequired[bool]

    # The statement, its id as the audit gives it (see
    # ``make_host_statement_id``), and the call: its syntax class and its text
    # in lower case without blanks.
    text: str
    id: str
    kind: str
    call: str

    arguments: list[CopiedArgument]

    # Where the stay ends for each occurrence of this call.
    lines: NotRequired[list[int]]

    # Why the stay on the device ends before the statement.
    # It lasts only where all arguments are ``replaceable`` and the arrays
    # handed whole turn out contiguous.
    leave: NotRequired[str]


class _Handed(NamedTuple):
    """
    An actual argument that a routine the call may reach takes through a copy.
    """

    actual: HandedCopy

    # The argument as the source writes it.
    # GNU Fortran 11 and 12 copy ``points%x`` only in parentheses.
    text: str

    # Whether the dummy may be absent.
    optional: bool


def _find_value(
    facts: ExportFacts, routine: Routine, value: Base, dummy: Binding
) -> HandedCopy | None:
    """
    Find a value that a call copies for any dummy array.

    It is one that no variable holds, such as ``2 * w`` or ``f(w)``, or an
    **Element field** such as ``points%x``. None for any other argument.
    """
    if (
        # No entry keeps characters.
        dummy.dtype == "character"
        # An argument that is absent.
        or (read_called_name(value) or "").lower() == "null"
    ):
        return None

    text = write_text_of(value)

    # A copy is declared by KIND of the value, which may call no function.
    # So the rank of what a function gives counts as unknown.
    values = ValueTypes(facts.get_routine_scopes(routine))
    reads_field = reads_element_field(facts.analysis, routine, value, values)
    leave = ""
    if _runs_function(facts, routine, value):
        leave = f"a function returns {text}"
    elif reads_field and dummy.passing.may_change():
        leave = f"the callee may change {text}"
    elif not reads_field and kind_of(value) in {
        *CALL_REFERENCES,
        "Name",
        "Part_Ref",
        "Data_Ref",
    }:
        return None

    rank = values.infer_rank(value)
    if rank.is_scalar():
        # Another routine of a generic interface takes it.
        return None

    known = rank.read_exact()
    if known is None and all(
        kind_of(axis) == "Assumed_Shape_Spec" for axis in dummy.shape_nodes
    ):
        known = dummy.rank
    if known is None:
        leave = leave or f"the rank of {text} is not known"

    return HandedCopy(
        True,
        replace(dummy, attributes=frozenset()),
        text,
        known or 0,
        leave,
    )


def _find_object_value(
    facts: ExportFacts, routine: Routine, value: Base, dummy: Binding
) -> HandedCopy | None:
    """
    Find an object that ends with the call, such as ``box(2 * w)``.

    An Entry may keep an array that it holds.
    """
    if (
        DERIVED_TYPE.fullmatch(dummy.dtype) is None
        or dummy.declaring_scope is None
        or _names_variable(facts, routine, unwrap_parentheses(value))
    ):
        return None
    fields = read_type_fields(facts, dummy.declaring_scope, dummy.dtype)
    if not (fields.arrays or fields.inner or fields.unknown):
        return None
    text = write_text_of(value)
    return describe_copy(dummy, text, f"{text} ends with the call")


def _names_variable(facts: ExportFacts, routine: Routine, value: Base) -> bool:
    """Tell whether an argument is a variable, and no constructor ``box(a)``."""
    if kind_of(value) not in {"Data_Ref", "Name", "Part_Ref"}:
        return False
    lead = find_leading_name(value)
    scope = find_source_scope(facts.analysis, value, routine.scope)
    return isinstance(
        facts.analysis.find_variable(scope, lead), Binding
    ) or facts.get_routine_scopes(routine).is_associate_name(
        str(lead).lower(), lead
    )


def _runs_function(facts: ExportFacts, routine: Routine, value: Base) -> bool:
    """
    Tell whether a value is the result of a function, which ends with the call.

    The target of a pointer lasts. A component that only a type guard shows,
    such as ``d%arr(2)``, looks like a function that no source holds.
    """
    site = find_expression_call(facts, routine, value)
    if site is None:
        return False

    if kind_of(value) == "Data_Ref" and not site.call.callees.routines:
        return False

    results = [
        function.scope.bindings.get(
            get_result_name(require_header(function.scope.node))
        )
        for target in site.list_source_targets()
        if (function := find_routine(facts.analysis, target)) is not None
        and kind_of(function.scope.node) == "Function_Subprogram"
    ]
    return not results or any(
        result is None or "pointer" not in result.attributes
        for result in results
    )


class _ReachedRoutine(NamedTuple):
    """A routine that a call may run, and what the call hands it."""

    routine: Routine

    # The written arguments, without the object that PASS passes.
    # None where they do not fit the **Dummy arguments**: it may get any of
    # them in any place.
    arguments: dict[str, Base] | None


def _list_reached_routines(
    analysis: SourceEffects, site: CallSite
) -> list[_ReachedRoutine]:
    """
    List the routines that a call may run and that have an analysis.

    A call that may run another one has a reason in its callees.
    """
    return [
        _ReachedRoutine(
            callee,
            pair_call_arguments(
                callee.arguments, site.list_written_arguments(), target
            ).find_matched(),
        )
        for target in site.call.callees.routines
        if (callee := find_routine(analysis, target.routine)) is not None
    ]


def _list_handing_sites(
    facts: ExportFacts, routine: Routine
) -> Iterator[CallSite]:
    """List calls that may hand arrays to the resident runtime."""
    # A PURE Routine can only call other PURE Routines.
    if is_declared_pure(routine.scope.node):
        return

    for site in list_call_sites(facts, routine):
        if not site.call.callees.reason or not calls_pure_scalar_function(
            facts.analysis, routine, site
        ):
            yield site


def _find_handing_calls(
    facts: ExportFacts,
    callers: Iterable[str],
    wanted: Collection[str],
    launching: Collection[str],
) -> Iterator[CopiedCall]:
    """
    Find the calls that hand copies to routines that see to their own arrays.

    An Entry would keep the copy, which ends with the call, and the array itself
    would miss what the Entry changes. Where no Entry runs in the call
    (``launching``), only an array handed whole matters: the audit sees a
    section or a value used at the call. Yields the record of each such call and
    reference.
    """
    analysis = facts.analysis
    for name in callers:
        routine = find_routine(analysis, name)
        if routine is None or routine.execution is None:
            continue

        for site in _list_handing_sites(facts, routine):
            reached: dict[str, None] = {}
            handed: dict[int, _Handed] = {}
            unseen = site.call.callees.reason is not None

            # The operands of an intrinsic assignment look the same as those
            # of a defined one.
            certain = True
            if kind_of(site.node) == "Assignment_Stmt":
                assignment = resolve_assignment(facts, routine, site)
                if assignment is None:
                    continue
                site, certain = assignment, bool(assignment.call.actuals)

            found = site.call.callees
            targets_reached = _list_reached_routines(analysis, site)
            unsure = found.reason is not None or any(
                target.arguments is None for target in targets_reached
            )

            plans: list[dict[int, _Handed]] = []
            for target, associated in targets_reached:
                if associated is None:
                    unseen = unseen or target.qualified in launching
                    continue

                plan: dict[int, _Handed] = {}
                plans.append(plan)
                callee = target.qualified
                if callee not in wanted:
                    continue
                launches = callee in launching
                for position, (key, written) in enumerate(associated.items()):
                    dummy = target.scope.bindings.get(key)
                    value = read_component_reference(written)

                    if dummy is None or takes_descriptor(dummy):
                        continue

                    made = (
                        None
                        if not (launches and certain)
                        else _find_value(facts, routine, value, dummy)
                        if dummy.rank
                        else _find_object_value(facts, routine, value, dummy)
                    )
                    if made is not None:
                        plan[position] = _Handed(
                            made, f"({made.name})", optional=False
                        )
                        continue
                    if not dummy.rank:
                        continue
                    if (
                        kind_of(value) not in {"Data_Ref", "Name", "Part_Ref"}
                        # The target of a pointer that a function returns lasts.
                        or find_expression_call(facts, routine, value)
                    ):
                        continue

                    actual = find_handed_copy(facts, routine, value, dummy)
                    if actual is not None and (launches or not actual.section):
                        plan[position] = _Handed(
                            actual,
                            write_text_of(value),
                            "optional" in dummy.attributes,
                        )
                if plan:
                    reached[callee] = None
                handed.update(plan)

            if unseen and certain:
                for position, value in enumerate(site.list_argument_values()):
                    if may_hand_copy(facts, routine, value):
                        text = write_text_of(value)
                        handed[position] = _Handed(
                            describe_copy(
                                UNKNOWN_DUMMY,
                                text,
                                f"a routine that is not known may get {text}"
                                " through a copy",
                            ),
                            text,
                            optional=False,
                        )

            if handed:
                # What stands in replaces the argument for every target.
                # A different binding can write through the original descriptor.
                safe = (
                    not site.call.implicit_binding
                    and kind_of(site.node) != "Data_Ref"
                    and not unsure
                    and not found.outside
                    and len(plans) == len(found.routines)
                    and all(plan == handed for plan in plans)
                )
                record = _build_call_record(
                    routine, site.node, list(reached), handed, safe=safe
                )
                if unseen:
                    record["unseen"] = True
                yield record


def find_copied_calls(
    facts: ExportFacts,
    seeing: Collection[str],
    launching: Collection[str],
    forwarders: Mapping[str, HostRecord],
) -> list[CopiedCall]:
    """
    Find calls that hand copies to routines that see to their arrays.

    Returns one record per call's text. ``seeing`` are the routines that see to
    their own arrays: the selected and the followed ones. A host routine behind
    their calls (``forwarders``) that hands arrays on to them, in turn, is
    handed copies the same way. Looked at are the calls in all these routines,
    which may run while values are kept on the device.

    For ``call smooth(a, n)``, where the caller declares
    ``real(8), intent(inout) :: a(:)`` and ``smooth`` takes it as
    ``real(8), intent(inout) :: arr(n)``, the record's ``arguments`` are:

        [
            {
                "position": 0,
                "actual": "a",
                "array": "a",
                "type": "real",
                "rank": 1,
                "pointer": False,
                "whole": True,
                "replaceable": True,
            }
        ]
    """
    chosen = set(seeing)

    # What each host routine behind the calls reaches through the host routines
    # it calls, itself among them.
    reach = {
        name: set(
            compute_closure(
                [name],
                lambda current: (
                    forwarders[current]["calls"]
                    if current in forwarders
                    else ()
                ),
            )
        )
        for name in forwarders
    }

    carriers = {name for name, reached in reach.items() if reached & chosen}
    launched = set(launching) | {
        name for name, reached in reach.items() if reached & set(launching)
    }

    # Identically written calls in one routine get the same rewrite.
    calls: dict[tuple[str, str], CopiedCall] = {}
    for record in _find_handing_calls(
        facts, sorted(chosen | set(forwarders)), chosen | carriers, launched
    ):
        calls.setdefault((record["routine"], record["call"]), record)

    # A leave is inserted at every matching call.
    # Any can fall between allocation and deallocation of Lent storage.
    for (caller, call), record in calls.items():
        # Replay finds calls by text after splicing.
        # Identical calls can bind different targets in different BLOCKs.
        routine = facts.analysis.routines[caller]
        sites = [
            site.node
            for site in facts.resolved_sites[caller]
            if normalize_text_of(site.node) == call
        ]
        scopes = {
            id(find_source_scope(facts.analysis, node, routine.scope))
            for node in sites
        }
        if len(scopes) > 1:
            record["leave"] = "identical calls occur in different scopes"
            for argument in record["arguments"]:
                argument["replaceable"] = False
        if "leave" in record:
            record["lines"] = [
                get_item_span(find_exit_statement(node))[0] for node in sites
            ]
    return list(calls.values())


def _build_call_record(
    routine: Routine,
    node: Base,
    callees: list[str],
    handed: Mapping[int, _Handed],
    *,
    safe: bool,
) -> CopiedCall:
    """
    Build the record of a call that hands copies.

    ``handed`` are the actual arguments it hands so, by their place. The record
    has what can stand in for them, and why the stay ends otherwise.
    """
    statement = find_statement_of(node)
    first, last = get_item_span(statement)
    arguments: list[CopiedArgument] = []
    leave: list[str] = []

    if handed and not safe:
        leave.append(
            "a defined operation or assignment hands them"
            if kind_of(node) in OPERATIONS
            else "the possible callees may require different copies"
        )

    for position, item in sorted(handed.items()):
        binding, whole = item.actual.binding, not item.actual.section
        absent = (
            "optional" in binding.attributes
            or "pointer" in binding.attributes
            and item.optional
        )
        reason = item.actual.leave
        if not reason and binding.dtype not in _COPIED_TYPES:
            reason = f"{item.actual.name} is of type {binding.dtype}"
        if not reason and absent:
            reason = f"{item.actual.name} may be absent"
        if not reason and not whole and kind_of(node) != "Call_Stmt":
            reason = f"a function reference hands {item.actual.name}"
        if reason:
            leave.append(reason)
        arguments.append(
            {
                "position": position,
                "actual": item.text,
                "array": item.actual.name,
                "type": binding.dtype,
                "rank": item.actual.rank,
                "pointer": whole and "pointer" in binding.attributes,
                "whole": whole,
                "replaceable": safe and not reason,
            }
        )

    if not leave:
        leave = [
            f"{argument['array']} may not be contiguous"
            for argument in arguments
            if argument["whole"]
        ]

    text = write_text_of(statement)
    record: CopiedCall = {
        "routine": routine.qualified,
        "source": str(routine.scope.path),
        "first_line": first,
        "last_line": last,
        "callees": callees,
        "text": text,
        "id": make_host_statement_id(routine.qualified, text),
        "kind": kind_of(node),
        "call": normalize_text_of(node),
        "arguments": arguments,
    }
    if leave:
        record["leave"] = "; ".join(leave)
    return record
