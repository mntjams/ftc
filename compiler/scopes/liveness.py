"""
What the statements of a routine may read of the variables entry nests set.

Entry nests keep the scalars and the private arrays they set to themselves.
That holds only where nothing reads them afterwards, and where each iteration
sets them before it reads them. The answers here are on the safe side: a
statement that cannot be followed counts as reading everything it names.

A variable is named by its root (``Binding.root``), such as ``chain::work::i``
for the variable ``i`` of the routine ``work`` in the module ``chain``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from operator import is_not
from typing import NamedTuple

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.frontend.control_flow import (
    ControlFlow,
    Effects,
    UnknownPart,
)
from compiler.frontend.resolver import read_scope_names
from compiler.frontend.syntax import (
    DoCounter,
    find_do_counter,
    find_part,
    get_assignment_target,
    kind_of,
    list_children,
    list_entity_names,
    require_part,
    walk_nodes,
)
from compiler.ir import CompilationError
from compiler.scopes.helper_closure import (
    find_helper_of,
    resolve_helper_actuals,
)
from compiler.source_analysis.associate_names import find_selected_variable
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.component_bindings import (
    find_references,
    find_source_scope,
)
from compiler.source_analysis.segments import (
    IF_PARTS,
    list_loop_body,
    read_loop_iterator,
)
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    SourceEffects,
)
from compiler.source_analysis.statement_effects import (
    describe,
    read_call_kind,
)


def _collect_named(
    analysis: SourceEffects, routine: Routine, node: Base
) -> set[str]:
    """
    Collect the roots of the variables that ``node`` names.

    Where the statement uses something its references cannot be resolved for
    (an object whose association is uncertain, say), every name in it counts:
    more than it reads, which is the safe side for liveness.
    """
    try:
        return {
            binding.root
            for binding, _ in find_references(analysis, routine.scope, node)
        }
    except CompilationError:
        return {
            binding.root
            for name in walk_nodes(node, F.Name)
            for binding in analysis.list_possible_variables(
                find_source_scope(analysis, name, routine.scope), name
            )
        }


def _collect_reads(
    analysis: SourceEffects, routine: Routine, node: Base, scopes: Scopes
) -> set[str]:
    """
    Collect the roots of the variables that ``node`` may read.

    It may read them itself, by an associate name, or through a routine of the
    host that it names. ``scopes`` are those of ``routine``.
    """
    reads = describe(node, scopes).reads
    result = (
        _collect_named(analysis, routine, node)
        if isinstance(reads, UnknownPart)
        else set[str]().union(
            *(_collect_named(analysis, routine, read.at) for read in reads)
        )
    )
    for name in walk_nodes(node, F.Name):
        # Where a selector is no plain scalar, the scope of the ASSOCIATE binds
        # none of its names.
        selected = find_selected_variable(analysis, routine, name)
        if isinstance(selected, Binding):
            result.add(selected.root)

        # Passing an internal routine to a native call may expose its captures
        # even though no variable occurs in the actual argument text.
        helper = find_helper_of(analysis, routine, name)
        if helper is not None:
            result.update(
                _collect_host_associated_reads(analysis, routine, helper)
            )
    return result


def _collect_host_associated_reads(
    analysis: SourceEffects,
    routine: Routine,
    helper: Routine,
    active: frozenset[str] = frozenset(),
) -> set[str]:
    """
    Collect the roots of the variables of ``routine`` that ``helper`` may use.

    ``helper`` is a routine written inside ``routine``, which sees the variables
    of ``routine`` without being passed them; the result is empty for any other
    routine. Counted is what its declarations name (the bounds of its arrays,
    which are read when it is entered), what its statements name, and what the
    routines inside ``routine`` that it names use in turn: it may call them or
    pass them on as callbacks. ``active`` holds the routines that are being
    looked at.

    This is liveness only. It neither executes a callee nor grants an effect or
    numerical proof. Potential hidden writes are conservatively live too.

    Raises where the routines name each other in a cycle, or deeper than the
    depth limit of the analysis.
    """
    owner = helper.scope.parent
    while owner is not None and owner is not routine.scope:
        owner = owner.parent
    if owner is None:
        return set()

    if helper.qualified in active or len(active) >= analysis.depth_limit:
        raise CompilationError(
            "inline scalar liveness needs a bounded nonrecursive lexical closure"
        )

    active = active | {helper.qualified}
    roots = {binding.root for binding in routine.scope.bindings.values()}
    found: set[str] = set()
    children: dict[str, Routine] = {}
    for part in (
        find_part(helper.scope.node, "Specification_Part"),
        helper.execution,
    ):
        if part is None:
            continue

        try:
            found.update(
                [
                    binding.root
                    for binding, _ in find_references(
                        analysis, helper.scope, part
                    )
                    if binding.root in roots
                ]
            )
        except CompilationError:
            # Something in it cannot be resolved: every name of the host that it
            # mentions counts as read.
            found.update(
                binding.root
                for name in walk(part, F.Name)
                for binding in analysis.list_possible_variables(
                    helper.scope, name
                )
                if binding.root in roots
            )

        for name in walk(part, F.Name):
            child = find_helper_of(analysis, helper, name)
            if child is not None:
                children[child.qualified] = child

    for child in children.values():
        found.update(
            _collect_host_associated_reads(analysis, routine, child, active)
        )
    return found


def write_loop_control(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    live: AbstractSet[str],
    iterators: AbstractSet[str],
    changed: AbstractSet[str],
) -> tuple[str, ...]:
    """
    Write the loops of entry nests without their statements.

    They are for the DO variables that are read after the entry nests
    (``live``).
    A counted loop leaves its variable with a value that only its bounds
    decide, so the loops alone, run on the host after the entry, leave the
    variables as the entry nests would. That holds for a variable that only DO
    statements set (``iterators``), whose loops are not under a condition, and
    whose bounds read nothing the entry nests change (``changed``). Loops that
    hold no such variable are left out. Returns the lines, or raises when a
    variable in ``live`` is not of that kind.

    For a loop over ``j`` that holds a loop over ``i``, where ``i`` is read
    after the entry nests:

        do j = 1, m
          do i = 1, n
          end do
        end do
    """
    refusal = CompilationError(
        "inline loop-written scalar is live after the entry nests"
    )
    if live - iterators:
        raise refusal

    def find_root(loop: Base) -> str:
        binding = analysis.find_variable(
            find_source_scope(analysis, loop, routine.scope),
            read_loop_iterator(loop)[0],
        )

        # The effects of the region refuse an undeclared DO variable.
        assert isinstance(binding, Binding)
        return binding.root

    def write_control(
        loop: Base, enclosing: frozenset[str], depth: int
    ) -> list[str]:
        name, bounds = read_loop_iterator(loop)
        root = find_root(loop)
        inner: list[str] = []
        for child in list_children(loop):
            if kind_of(child) == "Block_Nonlabel_Do_Construct":
                inner += write_control(child, enclosing | {root}, depth + 1)
            elif any(
                find_root(item) in live
                for item in walk(child, F.Block_Nonlabel_Do_Construct)
            ):
                # Whether that loop runs is decided by the statements left out.
                raise refusal

        if not inner and root not in live:
            return []

        read = {
            binding.root
            for bound in bounds
            for binding, _ in find_references(analysis, routine.scope, bound)
        }
        if read & (changed | (iterators - enclosing)):
            raise refusal

        margin = "  " * depth
        return [
            f"{margin}do {name} = {', '.join(str(bound) for bound in bounds)}",
            *inner,
            f"{margin}end do",
        ]

    return tuple(
        line for loop in loops for line in write_control(loop, frozenset(), 0)
    )


def _find_defined_binding(
    analysis: SourceEffects, routine: Routine, name: Base | str, at: Base
) -> Binding | None:
    """
    Find the variable that a name stands for that the statement ``at`` sets,
    None where the sources do not show one.

    The name is looked up in the scope the statement stands in: a BLOCK
    construct has variables of its own, which its reads name as well.
    """
    found = analysis.find_variable(
        find_source_scope(analysis, at, routine.scope), name
    )
    return found if isinstance(found, Binding) else None


def _describe_counter(
    analysis: SourceEffects,
    routine: Routine,
    counter: DoCounter,
    scopes: Scopes,
) -> Effects:
    """
    Describe what a counted DO does before its first iteration: it reads its
    bounds and sets its variable.
    """
    reads = set[str]().union(
        *(
            _collect_reads(analysis, routine, limit, scopes)
            for limit in counter.limits
        )
    )
    index = _find_defined_binding(
        analysis, routine, counter.variable, counter.variable
    )
    return Effects(reads, {index.root} if index else set())


def _collect_replaced(
    analysis: SourceEffects, routine: Routine, call: Base
) -> set[str]:
    """
    Collect the variables of which a CALL surely gives every value anew.

    It does for a variable that is whole the INTENT(OUT) dummy argument, both
    scalars or ``q(:)`` of its rank. ``q(n)`` may take a part of an array.
    ``collect_later_reads`` needs this. Within a nest,
    ``_collect_reads_and_sets`` counts any whole INTENT(OUT) or INTENT(INOUT)
    argument as set, since the numerical frontend proves each element there.
    """
    helper, actuals = resolve_helper_actuals(
        analysis, routine, call, allow_omitted_optional=True
    )
    if helper is None:
        return set()

    replaced: set[str] = set()
    for dummy, actual in zip(helper.arguments, actuals, strict=True):
        binding = helper.scope.bindings.get(dummy)
        if (
            binding is not None
            and not binding.passing.may_read()
            and kind_of(actual) == "Name"
            and (
                target := _find_defined_binding(analysis, routine, actual, call)
            )
            and target.rank == binding.rank
            and all(
                kind_of(axis) == "Assumed_Shape_Spec"
                for axis in binding.shape_nodes
            )
        ):
            replaced.add(target.root)
    return replaced


def _collect_kept(analysis: SourceEffects, routine: Routine) -> set[str]:
    """
    Collect the variables that a statement in the execution part of a routine
    may keep until the next call.

    It is one in a BLOCK that gives a variable more than its type or shape, such
    as ``save p`` or ``data p /0/``. A SAVE without names keeps every
    variable of the BLOCK. Where the routine's own specification part holds such
    a statement, no **Nest** of the routine becomes an **Entry**.
    """
    kept: set[str] = set()
    for node in walk(routine.execution):
        if (
            kind_of(node) == "Block_Construct"
            and (declarations := find_part(node, "Specification_Part"))
            is not None
        ):
            named = read_scope_names(node).attributed
            saves_all = any(
                kind_of(statement) == "Save_Stmt"
                and not list_entity_names(statement)
                for statement in list_children(declarations)
            )
            scope = find_source_scope(analysis, declarations, routine.scope)
            kept.update(
                binding.root
                for name, binding in scope.bindings.items()
                if saves_all or name in named
            )
    return kept


class DescribedPart(NamedTuple):
    """A part of a statement, and what it does."""

    part: Base
    effects: Effects


class PartEffects(NamedTuple):
    """
    What the parts of a routine's statements do, kept from one nest to the
    next: each asks about all statements that may follow it.
    """

    # The variables of the routine's scope when the parts were described.
    # The export gives some of them other attributes for a while.
    variables: tuple[Binding, ...]

    # By the identity of the part, which lives as long as it stands here.
    described: dict[int, DescribedPart]


def _get_part_effects(
    analysis: SourceEffects, routine: Routine
) -> dict[int, DescribedPart]:
    """
    Get what is known of a routine's parts.

    Nothing is kept while the export has changed its statements.
    """
    if routine.edited:
        return {}

    variables = tuple(routine.scope.bindings.values())
    kept: PartEffects | None = analysis.part_effects.get(routine.qualified)
    if (
        kept is None
        or len(kept.variables) != len(variables)
        or any(map(is_not, kept.variables, variables))
    ):
        kept = PartEffects(variables, {})
        analysis.part_effects[routine.qualified] = kept
    return kept.described


def collect_later_reads(
    analysis: SourceEffects,
    routine: Routine,
    scopes: Scopes,
    nests: Sequence[Base],
    roots: AbstractSet[str],
) -> set[str]:
    """
    Collect those of the variables ``roots`` that the routine may read after
    the entry nests before it sets them.

    ``nests`` run one after another. A variable counts as read where the flow
    of control is unknown, where the next call may read it, and where an
    internal routine names it: a generic name, an operator, an assignment or a
    procedure pointer can run that one unseen. ``scopes`` are those of the
    routine.

    Raises if the arguments of a CALL that may follow the entry nests do not
    fit the routine that FTC finds for it.
    """
    always = _collect_kept(analysis, routine) | {
        binding.root
        for name, binding in routine.scope.bindings.items()
        if name in scopes.names.named_inside
    }

    def describe_part(part: Base) -> Effects:
        """Describe a part of the routine (see ``control_flow.Describe``)."""
        kind = kind_of(part)
        if kind == "Assignment_Stmt" and read_call_kind(part, scopes) is None:
            reads, sets = _collect_reads_and_sets(
                analysis, routine, (part,), scopes
            )
            return Effects(reads.keys(), sets)
        if kind == "Call_Stmt":
            reads, _ = _collect_reads_and_sets(
                analysis, routine, (part,), scopes
            )
            return Effects(
                reads.keys(), _collect_replaced(analysis, routine, part)
            )
        if kind == "Loop_Control" and (counter := find_do_counter(part)):
            return _describe_counter(analysis, routine, counter, scopes)

        # The writes of any other statement may be conditional: they do not
        # establish a subsequent definition.
        return Effects(_collect_reads(analysis, routine, part, scopes))

    known = _get_part_effects(analysis, routine)

    def describe_once(part: Base) -> Effects:
        if id(part) not in known:
            known[id(part)] = DescribedPart(part, describe_part(part))
        return known[id(part)].effects

    flow = ControlFlow(list_children(routine.execution))
    later = flow.find_later_reads(nests, roots - always, describe_once)
    return later.possible | roots & always


def collect_upward_reads(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    scopes: Scopes,
) -> set[str]:
    """
    Collect the variables that statements may read before they set them.

    They are scalars and arrays, by their roots. A DO variable that a loop
    leaves is set.
    """
    return set(find_upward_reads(analysis, routine, nodes, scopes))


def find_upward_reads(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    scopes: Scopes,
) -> dict[str, Base]:
    """
    Find the variables that statements may read before they set them, each
    with the first statement that may read it so (see
    ``collect_upward_reads``).

    The statement is a simple one, such as an assignment or a CALL, the DO
    statement for what the bounds of a loop read, or the IF or ELSE IF
    statement for what its condition reads. For what any other construct may
    read, such as a DO WHILE or a SELECT CASE, it is the construct.
    """
    return _collect_reads_and_sets(analysis, routine, nodes, scopes)[0]


def _collect_reads_and_sets(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Iterable[Base],
    scopes: Scopes,
) -> tuple[dict[str, Base], set[str]]:
    """
    Find the variables statements may read before they set them (see
    ``find_upward_reads``), and collect those they set whichever way they run.

    An array counts as set where it is assigned whole or a helper's INTENT(OUT)
    or INTENT(INOUT) dummy is associated with it whole; setting its elements
    does not set it. The numerical frontend separately proves every element
    entry nests use.
    """
    defined: set[str] = set()
    reads: dict[str, Base] = {}

    def expose(roots: Iterable[str], statement: Base) -> None:
        """Add what ``statement`` may read before it is set."""
        for root in roots:
            if root not in defined:
                reads.setdefault(root, statement)

    def expose_each(found: Mapping[str, Base]) -> None:
        """Add what inner statements may read, each with its statement."""
        for root, statement in found.items():
            expose((root,), statement)

    for node in nodes:
        kind = kind_of(node)
        if kind == "Comment":
            continue

        if kind == "Assignment_Stmt":
            expose(_collect_reads(analysis, routine, node, scopes), node)
            target = get_assignment_target(node)
            binding = (
                _find_defined_binding(analysis, routine, target, node)
                if kind_of(target) == "Name"
                else None
            )
            if binding:
                defined.add(binding.root)
        elif kind == "Block_Nonlabel_Do_Construct" and (
            counter := find_do_counter(node)
        ):
            counted = _describe_counter(analysis, routine, counter, scopes)
            expose(counted.reads, require_part(node, "Nonlabel_Do_Stmt"))
            defined.update(counted.sets)
            expose_each(
                find_upward_reads(
                    analysis, routine, list_loop_body(node), scopes
                )
            )
        elif kind == "Call_Stmt":
            helper, actuals = resolve_helper_actuals(
                analysis, routine, node, allow_omitted_optional=True
            )
            if helper is None:
                expose(_collect_reads(analysis, routine, node, scopes), node)
                continue

            expose(
                _collect_host_associated_reads(analysis, routine, helper), node
            )
            outputs: set[str] = set()
            for dummy, actual in zip(helper.arguments, actuals, strict=True):
                if actual is None:
                    # An absent optional has no caller storage to observe or
                    # define.
                    continue

                binding = helper.scope.bindings.get(dummy)
                if binding is None:
                    # Native continuations can take routine arguments.
                    # This is liveness, not a numerical-callee proof: retain
                    # every possible actual/callback capture and infer no
                    # definition.
                    expose(
                        _collect_reads(analysis, routine, actual, scopes), node
                    )
                    if (
                        kind_of(actual) != "Name"
                        or find_helper_of(analysis, routine, actual) is None
                    ):
                        # A dynamic callback may capture any original local;
                        # a later coherent native fallback cannot reconstruct
                        # a loop iterator discarded by an earlier GPU worker.
                        expose(
                            {
                                value.root
                                for value in routine.scope.bindings.values()
                            },
                            node,
                        )
                    continue

                target = (
                    _find_defined_binding(analysis, routine, actual, node)
                    if kind_of(actual) == "Name"
                    else None
                )
                intent = binding.passing
                if intent.may_read() or kind_of(actual) != "Name":
                    # An element or a section that the call defines still reads
                    # its subscripts.
                    expose(
                        _collect_reads(analysis, routine, actual, scopes), node
                    )

                if intent.is_stated() and intent.may_change() and target:
                    outputs.add(target.root)
            defined |= outputs
        elif kind == "If_Construct":
            body: list[Base] = []
            branches: list[set[str]] = []
            for child in list_children(node):
                if kind_of(child) in IF_PARTS:
                    if kind_of(child) != "If_Then_Stmt":
                        exposed, known = _collect_reads_and_sets(
                            analysis, routine, body, scopes
                        )
                        expose_each(exposed)
                        branches.append(known)
                    body = []
                    expose(
                        _collect_reads(analysis, routine, child, scopes), child
                    )
                else:
                    body.append(child)

            # What one branch sets is set after the IF only where one of the
            # branches always runs and each of them sets it.
            if any(
                kind_of(child) == "Else_Stmt" for child in list_children(node)
            ):
                defined |= set.intersection(*branches)
        else:
            # Unknown calls can read any referenced variable.
            # A conditional write may leave the value from before, so that what
            # the statement changes counts as read too.
            expose(
                _collect_reads(analysis, routine, node, scopes)
                | _collect_named(analysis, routine, node),
                node,
            )
    return reads, defined
