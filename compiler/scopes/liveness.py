"""What the statements of a procedure may read of the variables a region sets.

A region keeps the scalars and the fixed arrays it sets to itself. That holds
only where nothing reads them afterwards, and where each iteration sets them
before it reads them. The answers here are on the safe side: a statement that
cannot be followed counts as reading everything it names.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import references, source_scope_for
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import children_of, kind_of, part_of
from compiler.ir import CompilationError
from compiler.scopes.helper_closure import helper_actuals, helper_of
from compiler.scopes.segments import IF_PARTS, loop_body, loop_iterator


def _named(analysis: SourceEffects, routine: Routine, node: Base) -> set[str]:
    """Roots of the variables that ``node`` names.

    Where the statement uses something its references cannot be resolved for
    (an object whose association is uncertain, say), every name in it counts:
    more than it reads, which is the safe side for liveness.
    """
    try:
        return {
            binding.root
            for binding, _ in references(analysis, routine.scope, node)
        }
    except CompilationError:
        found = (
            analysis._binding(routine.scope, name)
            for name in walk(node, F.Name)
        )
        return {binding.root for binding in found if binding is not None}


def _reads(analysis: SourceEffects, routine: Routine, node: Base) -> set[str]:
    """Roots of the variables that ``node`` may read, itself or through a procedure of the host that it names."""
    result = _named(analysis, routine, node)
    # Passing a lexical procedure to a native call may expose its captures even
    # though no variable occurs in the actual argument text.
    for name in walk(node, F.Name):
        helper = helper_of(analysis, routine, name)
        if helper is not None:
            result.update(_host_associated_reads(analysis, routine, helper))
    return result


def _host_associated_reads(
    analysis: SourceEffects,
    routine: Routine,
    helper: Routine,
    active: frozenset[str] = frozenset(),
) -> set[str]:
    """Conservative lexical captures, including callbacks and entry bounds.

    This is liveness only. It neither executes a callee nor grants an effect or
    numerical proof. Potential hidden writes are conservatively live too.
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
        part_of(helper.scope.node, "Specification_Part"),
        helper.execution,
    ):
        if part is None:
            continue
        try:
            found.update(
                [
                    binding.root
                    for binding, _ in references(analysis, helper.scope, part)
                    if binding.root in roots
                ]
            )
        except CompilationError:
            # Something in it cannot be resolved: every name of the host that it mentions counts as read.
            named = (
                analysis._binding(helper.scope, name)
                for name in walk(part, F.Name)
            )
            found.update(
                binding.root
                for binding in named
                if binding is not None and binding.root in roots
            )
        for name in walk(part, F.Name):
            child = helper_of(analysis, helper, name)
            if child is not None:
                children[child.qualified] = child
    for child in children.values():
        found.update(_host_associated_reads(analysis, routine, child, active))
    return found


def loop_control(
    analysis: SourceEffects,
    routine: Routine,
    loops: Sequence[Base],
    live: AbstractSet[str],
    iterators: AbstractSet[str],
    changed: AbstractSet[str],
) -> tuple[str, ...]:
    """The loops of a region without their statements, for the DO variables that are read after it.

    A counted loop leaves its variable with a value that only its bounds
    decide, so the loops alone, run on the host after the entry, leave the
    variables as the region would. That holds for a variable that only DO
    statements set (``iterators``), whose loops are not under a condition, and
    whose bounds read nothing the region changes (``changed``). Loops that
    hold no such variable are left out. Returns the lines, or raises when a
    variable in ``live`` is not of that kind.
    """
    refusal = CompilationError(
        "inline loop-written scalar is live after the region"
    )
    if live - iterators:
        raise refusal

    def variable(loop: Base) -> str:
        return analysis._binding(
            source_scope_for(analysis, loop, routine.scope),
            loop_iterator(loop)[0],
        ).root

    def control(loop: Base, enclosing: frozenset[str], depth: int) -> list[str]:
        name, bounds = loop_iterator(loop)
        root = variable(loop)
        inner: list[str] = []
        for child in children_of(loop):
            if kind_of(child) == "Block_Nonlabel_Do_Construct":
                inner += control(child, enclosing | {root}, depth + 1)
            elif any(
                variable(item) in live
                for item in walk(child, F.Block_Nonlabel_Do_Construct)
            ):
                raise refusal  # Whether that loop runs is decided by the statements left out.
        if not inner and root not in live:
            return []
        read = {
            binding.root
            for bound in bounds
            for binding, _ in references(analysis, routine.scope, bound)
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
        line for loop in loops for line in control(loop, frozenset(), 0)
    )


def _counted(loop: Base) -> bool:
    """Whether a DO construct counts with a variable between bounds."""
    try:
        loop_iterator(loop)
    except CompilationError:
        return False
    return True


def _defined(
    analysis: SourceEffects, routine: Routine, name: Base | str, at: Base
) -> Binding | None:
    """What a name that the statement ``at`` sets stands for, in the scope the statement stands in: a BLOCK
    construct has variables of its own, which its reads name as well."""
    return analysis._binding(
        source_scope_for(analysis, at, routine.scope), name
    )


def upward_reads(
    analysis: SourceEffects, routine: Routine, nodes: Iterable[Base]
) -> set[str]:
    """The variables, scalars and arrays, that statements may read before they set them; a DO variable that a
    loop leaves is set."""
    return _exposed(analysis, routine, nodes)[0]


def _exposed(
    analysis: SourceEffects, routine: Routine, nodes: Iterable[Base]
) -> tuple[set[str], set[str]]:
    """The variables statements may read before they set them, and those they set whichever way they run.

    An array counts as set where it is assigned whole or a helper's INTENT(OUT) or INTENT(INOUT) dummy is
    associated with it whole; setting its elements does not set it. The numerical frontend separately proves
    every element a region uses.
    """
    defined: set[str] = set()
    reads: set[str] = set()
    for node in nodes:
        kind = kind_of(node)
        if kind == "Comment":
            continue
        if kind == "Assignment_Stmt":
            target, _, value = node.items
            own = _reads(analysis, routine, value)
            if kind_of(target) == "Part_Ref":
                # An element or a section reads its subscripts, and no value of the array it is a part of.
                own |= _reads(analysis, routine, target.items[1])
            elif kind_of(target) != "Name":
                own |= _reads(analysis, routine, target)
            reads |= own - defined
            binding = (
                _defined(analysis, routine, target, node)
                if kind_of(target) == "Name"
                else None
            )
            if binding:
                defined.add(binding.root)
        elif kind == "Block_Nonlabel_Do_Construct" and not _counted(node):
            # A loop that does not count may run any number of times: what it names counts as read, and it
            # sets nothing for sure.
            reads |= _reads(analysis, routine, node) - defined
        elif kind == "Block_Nonlabel_Do_Construct":
            name, bounds = loop_iterator(node)
            reads |= (
                set[str]().union(
                    *(_reads(analysis, routine, bound) for bound in bounds)
                )
                - defined
            )
            index = _defined(analysis, routine, name, node)
            if index:
                defined.add(index.root)
            reads |= upward_reads(analysis, routine, loop_body(node)) - defined
        elif kind == "Call_Stmt":
            helper, actuals = helper_actuals(
                analysis, routine, node, allow_omitted_optional=True
            )
            if helper is None:
                reads |= _reads(analysis, routine, node) - defined
                continue
            reads |= _host_associated_reads(analysis, routine, helper) - defined
            outputs: set[str] = set()
            for formal, actual in zip(helper.arguments, actuals, strict=True):
                if actual is None:
                    continue  # An absent optional has no caller storage to observe or define.
                binding = helper.scope.bindings.get(formal)
                if binding is None:
                    # Native continuations can take procedure arguments. This
                    # is liveness, not a numerical-callee proof: retain every
                    # possible actual/callback capture and infer no definition.
                    reads |= _reads(analysis, routine, actual) - defined
                    if (
                        kind_of(actual) != "Name"
                        or helper_of(analysis, routine, actual) is None
                    ):
                        # A dynamic callback may capture any original local;
                        # a later coherent native fallback cannot reconstruct
                        # a loop iterator discarded by an earlier GPU worker.
                        reads |= {
                            value.root
                            for value in routine.scope.bindings.values()
                        } - defined
                    continue
                target = (
                    _defined(analysis, routine, actual, node)
                    if kind_of(actual) == "Name"
                    else None
                )
                if binding.intent != "out" or kind_of(actual) != "Name":
                    # An element or a section that the call defines still reads its subscripts.
                    reads |= _reads(analysis, routine, actual) - defined
                if binding.intent in {"out", "inout"} and target:
                    outputs.add(target.root)
            defined |= outputs
        elif kind == "If_Construct":
            body: list[Base] = []
            branches: list[set[str]] = []
            for child in children_of(node):
                if kind_of(child) in IF_PARTS:
                    if kind_of(child) != "If_Then_Stmt":
                        exposed, known = _exposed(analysis, routine, body)
                        reads |= exposed - defined
                        branches.append(known)
                    body = []
                    reads |= _reads(analysis, routine, child) - defined
                else:
                    body.append(child)
            # What one branch sets is set after the IF only where one of the branches always runs and each
            # of them sets it.
            if any(
                kind_of(child) == "Else_Stmt" for child in children_of(node)
            ):
                defined |= set.intersection(*branches)
        else:
            # Unknown calls can read any referenced variable; their conditional
            # writes do not establish a subsequent definition.
            reads |= _reads(analysis, routine, node) - defined
    return reads, defined
