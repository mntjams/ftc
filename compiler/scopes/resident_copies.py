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
from itertools import pairwise
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.Fortran2003 import (
    Data_Ref,
    Pointer_Assignment_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.call_bindings import has_separate_shape
from compiler.frontend.component_bindings import find_member, find_source_scope
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    find_statement_of,
    get_assignment_target,
    get_item_span,
    get_parent,
    get_pointer_target,
    get_reference_name,
    get_result_name,
    is_declared_pure,
    kind_of,
    list_children,
    list_reference_parts,
    parse_alone,
    require_header,
    unwrap_parentheses,
    walk_ancestors,
)
from compiler.scopes.resident_calls import (
    calls_pure_scalar_function,
    find_expression_call,
    find_routine,
    list_call_sites,
)
from compiler.scopes.resident_export import make_host_statement_id
from compiler.scopes.resident_facts import CallSite, ExportFacts
from compiler.scopes.resident_followed import HostRecord
from compiler.scopes.resident_parts import is_one_index
from compiler.scopes.resident_uses import _takes_sections, find_host_component
from compiler.source_analysis.associate_names import (
    find_associated_array,
    find_leading_name,
    follow_selectors,
)
from compiler.source_analysis.callees import (
    OPERATIONS,
    OperandRanks,
    pair_call_arguments,
)
from compiler.source_analysis.names import CALL_REFERENCES
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.syntax_queries import (
    OPAQUE,
    is_whole_axis,
    list_subscripts_of,
    normalize_text_of,
    write_text_of,
)

# The types of the arrays a call points at, and of the values it copies into a
# temporary of its own, declared as ``type(kind(array))``.
_COPIED_TYPES = frozenset({"real", "integer", "logical", "complex"})


# The statements that stand inside a construct after its first: what goes before
# them goes before the construct.
_INSIDE = frozenset(
    {
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Case_Stmt",
        "End_Select_Stmt",
        "End_Do_Stmt",
        "Masked_Elsewhere_Stmt",
        "Elsewhere_Stmt",
        "End_Where_Stmt",
        "Type_Guard_Stmt",
    }
)


def find_exit_statement(node: Base) -> Base:
    """Find the statement before which the call ends the stay."""
    statement = find_statement_of(node)
    if kind_of(statement) in _INSIDE:
        statement = get_parent(statement)

    for above in walk_ancestors(statement):
        if kind_of(above) in {"Where_Construct", "Forall_Construct"}:
            statement = above

    if getattr(statement, "item", None) is None:
        return list_children(statement)[0]
    return statement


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

    # Empty for an Opaque call.
    callees: list[str]

    # The statement, its id as the audit gives it (see
    # ``make_host_statement_id``), and the call: its syntax class and its text
    # in lower case without blanks.
    text: str
    id: str
    kind: str
    call: str

    arguments: list[CopiedArgument]

    # Components Host access cannot track under an array Dummy argument.
    # If an Entry runs in the call, the stay must end before it.
    untracked: NotRequired[list[str]]

    # Routines reachable from the call, including OPAQUE if a forwarder
    # could pass the component to any Entry.
    untracked_reaches: NotRequired[list[str]]

    # Where the stay ends for each occurrence of this call.
    lines: NotRequired[list[int]]

    # Why the stay on the device ends before the statement.
    # It lasts only where all arguments are ``replaceable`` and the arrays
    # handed whole turn out contiguous.
    leave: NotRequired[str]


class _Actual(NamedTuple):
    """
    The array an actual argument hands over, whole or as a ``section`` of it
    that is copied, with the rank of what it hands over.

    A value that no variable holds counts as a section. Its binding is that of
    the dummy argument, which has the same type and kind.
    """

    section: bool
    binding: Binding

    # The name of the array as the source writes it (for a component, the whole
    # reference), or the text of a value.
    name: str

    rank: int

    # Why nothing can stand in for the copy.
    # Empty where something can, as far as the argument itself decides.
    leave: str = ""


class _Handed(NamedTuple):
    """
    An actual argument that a routine the call may reach takes through a copy.
    """

    actual: _Actual

    # The argument as the source writes it.
    # GNU Fortran 11 and 12 copy ``points%x`` only in parentheses.
    text: str

    # Whether the dummy may be absent.
    optional: bool


def _takes_copies(dummy: Binding) -> bool:
    """
    Tell whether a dummy argument takes arrays through a copy.

    A dummy that is CONTIGUOUS, of explicit shape or of assumed size takes an
    array that is not known to be contiguous so. A pointer or an allocatable
    array does not, nor does a dummy that takes a section where it stands: all
    of these take the actual's descriptor.
    """
    return (
        bool(dummy.rank)
        and not dummy.attributes & {"pointer", "allocatable"}
        and not _takes_sections(dummy)
    )


def _is_contiguous(binding: Binding) -> bool:
    """
    Tell whether an array is contiguous by its declaration.

    One of assumed size is, besides what ``Binding.contiguous`` says.
    """
    return binding.contiguous or any(
        kind_of(axis) == "Assumed_Size_Spec" for axis in binding.shape_nodes
    )


def _find_array(
    analysis: SourceEffects, routine: Routine, scope: Scope, name: Base
) -> Binding | None:
    """
    Find the array that a name of a routine stands for.

    An associate name stands for the array it is associated with. None for a
    name that stands for no array.
    """
    # A type associate can hide a contiguous array of the same name.
    binding = find_associated_array(analysis, routine, name)
    if binding is None:
        binding = analysis._find_binding(scope, name)
    return binding if binding is not None and binding.rank else None


def _read_reference(value: Base) -> Base:
    """
    Read a component that fparser takes for a function pointer.

    It can do so with a keyword in ``f(d%x, n=1)`` or ``f(a=d%x)``. The
    reference keeps its place, where enclosing ASSOCIATE constructs are visible.
    """
    if kind_of(value) != "Proc_Component_Ref":
        return value
    reference = parse_alone(Data_Ref, str(value))
    reference.parent = get_parent(value)
    return reference


def _find_actual(
    analysis: SourceEffects, routine: Routine, scope: Scope, value: Base
) -> _Actual | None:
    """
    Find the array an actual argument hands over where a copy may be made.

    None for anything but an array, for an element (the dummy begins there), an
    expression (whose value stands in storage of its own), and a section of a
    contiguous array that is handed over as it stands (see
    ``_find_handed_part``). An array component of one object counts as an array.
    """
    kind = kind_of(value)
    if kind == "Name":
        binding = _find_array(analysis, routine, scope, value)
        return (
            _Actual(False, binding, str(value), binding.rank)
            if binding is not None
            else None
        )
    if kind == "Part_Ref" and kind_of(value.items[0]) == "Name":
        binding = _find_array(analysis, routine, scope, value.items[0])
        return (
            _find_handed_part(
                analysis, scope, binding, value, str(value.items[0])
            )
            if binding is not None
            else None
        )
    if kind == "Data_Ref" and kind_of(value.items[-1]) in {"Name", "Part_Ref"}:
        last = value.items[-1]
        whole = (
            value
            if kind_of(last) == "Name"
            else Data_Ref(
                " % ".join(
                    [
                        *(str(part) for part in value.items[:-1]),
                        str(last.items[0]),
                    ]
                )
            )
        )

        access = find_host_component(analysis, scope, whole).access
        if (
            access is None
            or not access.binding.rank
            or getattr(access.root_binding, "rank", 0)
        ):
            return None
        if kind_of(last) == "Name":
            return _Actual(
                False, access.binding, write_text_of(value), access.binding.rank
            )
        return _find_handed_part(
            analysis, scope, access.binding, last, write_text_of(whole)
        )
    return None


def _find_value(
    facts: ExportFacts, routine: Routine, value: Base, dummy: Binding
) -> _Actual | None:
    """
    Find a value that a call copies for any dummy array.

    It is one that no variable holds, such as ``2 * w`` or ``f(w)``, or an
    **Element field** such as ``points%x``. None for any other argument.
    """
    if (
        dummy.attributes & {"pointer", "allocatable"}
        # No entry keeps characters.
        or dummy.dtype == "character"
        # An argument that is absent.
        or kind_of(value) in CALL_REFERENCES
        and get_reference_name(value) == "null"
    ):
        return None

    value = _read_reference(value)
    text = write_text_of(value)
    ranks = OperandRanks(facts.get_routine_scopes(routine))
    reads_field = _reads_element_field(facts.analysis, routine, value, ranks)
    leave = ""
    if _runs_function(facts, routine, value):
        leave = f"a function returns {text}"
    elif reads_field and dummy.intent != "in":
        leave = f"the callee may change {text}"
    elif not reads_field and kind_of(value) in {
        *CALL_REFERENCES,
        "Name",
        "Part_Ref",
        "Data_Ref",
    }:
        # A call copies some of these too: ``z%re``, ``w(k)`` with an index
        # array and an associate name of ``2 * w``.
        # They get no temporary, nor does the epoch end for them: the domain
        # keeps the copy.
        return None

    rank = ranks.infer_rank(value)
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

    return _Actual(
        True,
        replace(dummy, attributes=frozenset()),
        text,
        known or 0,
        leave,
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


def _reads_element_field(
    analysis: SourceEffects, routine: Routine, value: Base, ranks: OperandRanks
) -> bool:
    """
    Tell whether a value is a component of several elements of an array.

    False through an associate name, whose selector may be one element.
    """
    if (
        kind_of(value) != "Data_Ref"
        or follow_selectors(analysis, routine, value) is not None
    ):
        return False

    scope = find_source_scope(analysis, value, routine.scope)
    parts = list_reference_parts(value)
    owner = analysis._find_binding(scope, find_leading_name(parts[0]))
    if owner is None:
        return False

    rank, dtype = owner.rank, owner.dtype
    scope = owner.declaring_scope or scope
    for part, following in pairwise(parts):
        # None for ``z%re``, which GNU Fortran 11 cannot copy.
        name = str(find_leading_name(following)).lower()
        member = find_member(analysis, scope, dtype, name)
        if member is None:
            return False

        if rank and (
            kind_of(part) != "Part_Ref"
            or any(
                kind_of(item) == "Subscript_Triplet"
                or ranks.infer_rank(item).minimum
                for item in list_subscripts_of(part)
            )
        ):
            return True

        rank, dtype, scope = member.rank, member.dtype, member.scope
    return False


def _find_handed_part(
    analysis: SourceEffects,
    scope: Scope,
    binding: Binding,
    reference: Base,
    name: str,
) -> _Actual | None:
    """
    Find what a reference with subscripts hands over of an array.

    That is all of it, as ``a(:, :)`` does, or a section, as ``a(1:n:2, k)``
    does. None for what is not copied: an element, or a section of a contiguous
    array that is simply contiguous. ``name`` is the name of the array as the
    source writes it.
    """
    subscripts = list_subscripts_of(reference)
    if len(subscripts) != binding.rank:
        return None

    rank = sum(not is_one_index(analysis, scope, item) for item in subscripts)
    section = not all(is_whole_axis(item) for item in subscripts)
    if (
        not rank
        or section
        and _is_contiguous(binding)
        and _is_simply_contiguous(analysis, scope, subscripts)
    ):
        return None
    leave = f"it hands a section of {name}" if section else ""
    return _Actual(section, binding, name, rank, leave)


def _is_simply_contiguous(
    analysis: SourceEffects, scope: Scope, subscripts: tuple[Base, ...]
) -> bool:
    """
    Tell whether the subscripts of a section make it simply contiguous.

    The section is one of a contiguous array (Fortran 2008, 6.5.4). Colons, then
    a triplet without a stride, then single indices, as in ``a(:, 2:n, k)``:
    such a section is handed over as it stands, with gfortran 11 as with later
    ones.
    """
    triplets = [
        place
        for place, item in enumerate(subscripts)
        if kind_of(item) == "Subscript_Triplet"
    ]
    if not triplets:
        return False

    last = triplets[-1]
    return (
        all(is_whole_axis(item) for item in subscripts[:last])
        and subscripts[last].items[2] is None
        and all(
            is_one_index(analysis, scope, item)
            for item in subscripts[last + 1 :]
        )
    )


def _find_reached_routines(
    analysis: SourceEffects, site: CallSite
) -> Iterator[tuple[Routine, dict[str, Base]]]:
    """Match the written arguments after removing the passed object by name."""
    for target in site.call.callees.routines:
        callee = find_routine(analysis, target.routine)
        if callee is None:
            continue
        actuals = site.list_written_arguments()
        associated: dict[str, Base] = {}
        for value, dummy in pair_call_arguments(
            callee.arguments, actuals, target
        ):
            if dummy is None:
                break
            associated[dummy] = value
        else:
            yield callee, associated


def _find_pointer_root(
    analysis: SourceEffects, scope: Scope, value: Base
) -> str:
    """Identify a pointer by its declaration, ignoring array subscripts."""
    parts = (
        list_reference_parts(value)
        if kind_of(value) in {"Data_Ref", "Data_Pointer_Object"}
        else [value]
    )
    first, *members = [find_leading_name(part) for part in parts]
    binding = analysis._find_binding(scope, first)
    root = binding.root if binding is not None else str(first).lower()
    return "%".join([root, *(str(item).lower() for item in members)])


def _collect_pointer_targets(
    analysis: SourceEffects, routine: Routine
) -> dict[str, list[Base]]:
    """Keep every association in the Routine, across branches and loops."""
    targets: dict[str, list[Base]] = {}
    for statement in walk(routine.execution, Pointer_Assignment_Stmt):
        scope = find_source_scope(analysis, statement, routine.scope)
        key = _find_pointer_root(
            analysis, scope, get_assignment_target(statement)
        )
        targets.setdefault(key, []).append(get_pointer_target(statement))
    return targets


def _cannot_track_component(
    analysis: SourceEffects,
    routine: Routine,
    targets: Mapping[str, list[Base]],
    actual: Base,
    *,
    integer_dummy: bool,
) -> bool:
    """Tell whether Host access can miss an INTEGER component or alias."""
    # A parenthesized array can reach an Entry through a temporary whose
    # address is reused on the next call.
    temporary = kind_of(actual) == "Parenthesis"
    pending = [unwrap_parentheses(actual)]
    seen: set[str] = set()
    while pending:
        value = _read_reference(pending.pop())
        scope = find_source_scope(analysis, value, routine.scope)
        if kind_of(value) not in {"Name", "Part_Ref", "Data_Ref"}:
            continue

        alias = follow_selectors(analysis, routine, value, include_values=True)
        if alias is not None:
            scope, value = alias.scope, alias.reference
            temporary = temporary or alias.temporary

        if kind_of(value) == "Data_Ref" and _is_untracked_component(
            analysis,
            scope,
            value,
            integer_dummy=integer_dummy,
            temporary=temporary,
        ):
            return True

        if targets:
            key = _find_pointer_root(analysis, scope, value)
            if key not in seen:
                seen.add(key)
                pending.extend(targets.get(key, ()))
    return False


def _is_untracked_component(
    analysis: SourceEffects,
    scope: Scope,
    value: Base,
    *,
    integer_dummy: bool,
    temporary: bool,
) -> bool:
    """Tell whether Host access cannot name an INTEGER array component."""
    if (
        not temporary
        and find_host_component(analysis, scope, value).access is not None
    ):
        return False

    # An array Dummy argument can receive an Element field such as points%i.
    # Only an array component itself, such as point%indices, is at issue.
    # A missing declaration (e.g. an implicit parent component) cannot
    # exclude an INTEGER array, even at an Opaque call.
    first, *parts = list_reference_parts(value)
    owner = analysis._find_binding(scope, find_leading_name(first))
    if owner is None:
        return True

    dtype, scope = owner.dtype, owner.declaring_scope or scope
    member = None
    for part in parts:
        name = str(find_leading_name(part)).lower()
        member = find_member(analysis, scope, dtype, name)
        if member is None:
            return True

        dtype, scope = member.dtype, member.scope

    return (
        member is not None
        and bool(member.rank)
        and (integer_dummy or dtype.startswith("integer"))
    )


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


def _list_untracked_reach(facts: ExportFacts, callees: list[str]) -> list[str]:
    """Follow untracked components through known routines to Opaque calls."""

    def visit(name: str) -> Iterable[str]:
        if name in facts.analysis.refused:
            return (OPAQUE,)

        routine = find_routine(facts.analysis, name)
        if routine is None or routine.execution is None:
            return ()

        targets: set[str] = set()
        for site in _list_handing_sites(facts, routine):
            if site.call.callees.reason:
                return (OPAQUE,)
            targets.update(site.list_source_targets())
        return targets

    return sorted(compute_closure(callees or [OPAQUE], visit))


def _may_take_integer_array(
    routine: Routine, name: str, dummy: Binding | None
) -> bool:
    """Tell whether a Dummy argument can receive an INTEGER array."""
    if dummy is not None:
        if dummy.dtype not in {"integer", "class(*)"}:
            return False
        if dummy.rank:
            return True

    # DIMENSION can give the shape separately, even for an implicitly
    # typed Dummy argument with no binding.
    return has_separate_shape(routine.scope, name)


def _is_polymorphic_field(
    analysis: SourceEffects, routine: Routine, scope: Scope, value: Base
) -> bool:
    """An Element field can be strided even for an allocatable owner."""
    if kind_of(value) not in {"Name", "Part_Ref", "Data_Ref"}:
        return False

    alias = follow_selectors(analysis, routine, value)
    if alias is not None:
        scope, value = alias.scope, alias.reference

    if kind_of(value) != "Data_Ref":
        return False

    first = list_reference_parts(value)[0]
    owner = analysis._find_binding(scope, find_leading_name(first))
    return (
        owner is not None
        and bool(owner.rank)
        and owner.dtype.startswith("class(")
        and (
            kind_of(first) == "Name"
            or any(
                not is_one_index(analysis, scope, index)
                for index in list_subscripts_of(first)
            )
        )
    )


def _find_handing_calls(
    facts: ExportFacts,
    callers: Iterable[str],
    wanted: Collection[str],
    launching: Collection[str],
) -> Iterator[CopiedCall]:
    """
    Find untracked components and copies handed to wanted routines.

    Check untracked components even outside the known call graph because
    an Opaque call can pass them to any Entry.

    Yields the record of each call and reference that hands a routine of
    ``wanted`` a copy that matters. That is any array a dummy takes through a
    copy, where it is not contiguous by its declaration, and a section of one
    that a routine in whose call entries may run (``launching``) only reads: one
    it may change makes the stay on the device end before the call (see
    ``HostAudit``). So is a value that such a routine takes (see
    ``_find_value``).
    """
    analysis = facts.analysis
    for name in callers:
        routine = find_routine(analysis, name)
        if routine is None or routine.execution is None:
            continue

        targets = _collect_pointer_targets(analysis, routine)
        for site in _list_handing_sites(facts, routine):
            scope = find_source_scope(analysis, site.node, routine.scope)
            reached: dict[str, None] = {}
            handed: dict[int, _Handed] = {}
            untracked: list[str] = []

            found = site.call.callees
            operation = site.call.implicit_binding
            if operation or found.reason:
                values = site.list_argument_values()
                if (
                    kind_of(site.node) == "Assignment_Stmt"
                    and not facts.may_assign_integer
                ):
                    values = [get_assignment_target(site.node)]
                for value in values:
                    if _cannot_track_component(
                        analysis, routine, targets, value, integer_dummy=False
                    ):
                        untracked.append(write_text_of(value))

            plans: list[dict[int, _Handed]] = []
            for target, associated in _find_reached_routines(analysis, site):
                plan: dict[int, _Handed] = {}
                plans.append(plan)
                callee = target.qualified
                for position, (key, value) in enumerate(associated.items()):
                    dummy = target.scope.bindings.get(key)

                    # Even a contiguous component can be bound under a Dummy
                    # argument when Host access cannot track the same storage.
                    if (
                        not operation
                        and _may_take_integer_array(target, key, dummy)
                        and _cannot_track_component(
                            analysis,
                            routine,
                            targets,
                            value,
                            integer_dummy=dummy is not None
                            and dummy.dtype == "integer",
                        )
                    ):
                        untracked.append(write_text_of(value))
                        reached[callee] = None
                        continue

                    # An array in a value such as ``box(2 * w)`` ends with the
                    # call, and the domain keeps it.
                    if dummy is None or not dummy.rank or callee not in wanted:
                        continue

                    # The operands of an intrinsic operation look the same.
                    # So the domain keeps the copy that a defined one takes.
                    made = (
                        _find_value(facts, routine, value, dummy)
                        if callee in launching and not operation
                        else None
                    )
                    if made is not None:
                        plan[position] = _Handed(
                            made, f"({made.name})", optional=False
                        )
                        reached[callee] = None
                        continue

                    if not _takes_copies(dummy):
                        continue

                    # A copy of poly%x can expire before an Entry gives
                    # its values back, even when poly itself is contiguous.
                    if _is_polymorphic_field(analysis, routine, scope, value):
                        untracked.append(write_text_of(value))
                        reached[callee] = None
                        continue

                    actual = _find_actual(analysis, routine, scope, value)
                    if (
                        actual is None
                        or not actual.section
                        and _is_contiguous(actual.binding)
                        or actual.section
                        and (dummy.intent != "in" or callee not in launching)
                    ):
                        continue

                    plan[position] = _Handed(
                        actual,
                        write_text_of(value),
                        "optional" in dummy.attributes,
                    )
                    reached[callee] = None
                handed.update(plan)

            if untracked or handed:
                # What stands in replaces the argument for every target.
                # A different binding can write through the original descriptor.
                safe = (
                    not operation
                    and kind_of(site.node) != "Data_Ref"
                    and not found.reason
                    and not found.outside
                    and len(plans) == len(found.routines)
                    and all(plan == handed for plan in plans)
                )
                record = _build_call_record(
                    routine, site.node, list(reached), handed, safe=safe
                )
                if untracked:
                    record["untracked"] = sorted(set(untracked))
                    record["untracked_reaches"] = _list_untracked_reach(
                        facts,
                        [] if found.reason else site.list_source_targets(),
                    )
                yield record


def find_copied_calls(
    facts: ExportFacts,
    seeing: Collection[str],
    launching: Collection[str],
    forwarders: Mapping[str, HostRecord],
) -> list[CopiedCall]:
    """
    Find calls handing copies or untracked components to routines.

    An Entry can bind a contiguous INTEGER array under a Dummy argument
    even when its caller cannot resolve the kind of the component. Host
    access in the caller then misses reads and writes to the same storage.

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
    # An untracked component at any occurrence can require a leave.
    calls: dict[tuple[str, str], CopiedCall] = {}
    for record in _find_handing_calls(
        facts, sorted(chosen | set(forwarders)), chosen | carriers, launched
    ):
        key = record["routine"], record["call"]
        previous = calls.get(key)
        if previous is None:
            calls[key] = record
            continue

        # Preserve a copy if no Entry can run through the untracked
        # component.
        # Identical calls can name different routines in a BLOCK.
        if record["arguments"] and not previous["arguments"]:
            calls[key] = record
        if "untracked" in previous or "untracked" in record:
            calls[key]["untracked"] = sorted(
                set(previous.get("untracked", ())).union(
                    record.get("untracked", ())
                )
            )
            calls[key]["untracked_reaches"] = sorted(
                set(previous.get("untracked_reaches", ())).union(
                    record.get("untracked_reaches", ())
                )
            )

    # A leave is inserted at every matching call.
    # Any can fall between allocation and deallocation of Lent storage.
    for (caller, call), record in calls.items():
        if record["arguments"]:
            # Replay finds calls by text after splicing.
            # Identical calls can bind different targets in different BLOCKs.
            routine = facts.analysis.routines[caller]
            scopes = {
                id(find_source_scope(facts.analysis, site.node, routine.scope))
                for site in facts.resolved_sites[caller]
                if normalize_text_of(site.node) == call
            }
            if len(scopes) > 1:
                record["leave"] = "identical calls occur in different scopes"
                for argument in record["arguments"]:
                    argument["replaceable"] = False
        if "leave" in record or "untracked" in record:
            if record["kind"] in OPERATIONS:
                routine = find_routine(facts.analysis, caller)
                assert routine is not None
                nodes = (
                    node
                    for node in walk(routine.execution)
                    if kind_of(node) == record["kind"]
                )
            else:
                nodes = (site.node for site in facts.resolved_sites[caller])
            statements = [
                find_exit_statement(node)
                for node in nodes
                if normalize_text_of(node) == call
            ]
            record["lines"] = [get_item_span(node)[0] for node in statements]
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
