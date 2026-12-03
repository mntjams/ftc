"""The procedures that the loops of a region call, and what such a call hands them.

A helper is a procedure of the sources that a region can hold a copy of: one
that changes nothing but its own variables and the arguments it says it
changes. The questions here are asked of the original procedures; nothing is
rewritten.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    children_of,
    kind_of,
    part_of,
    required_part,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import LASTING

# The nodes that may call a procedure of the sources, and those with the node that may construct an object
# or, by its looks, call a function.
_CALLS = frozenset({"Call_Stmt", "Part_Ref", "Function_Reference"})
_REFERENCES = _CALLS | {"Structure_Constructor"}


def helper_of(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Routine | None:
    """The helper that a name of a procedure calls, where it can call only one; None for any other name."""
    candidates = analysis._candidates(routine.scope, name)
    if len(candidates) != 1:
        return None
    return analysis.numerical_helpers.get(candidates[0])


def intrinsic_shadowed(
    analysis: SourceEffects, routine: Routine, name: str
) -> bool:
    """Whether the name of an intrinsic procedure may mean something else in a procedure."""
    scope: Scope | None = routine.scope
    while scope is not None:
        if name in scope.externals or name in scope.procedure_arguments:
            return True
        scope = scope.parent
    return bool(
        analysis._binding(routine.scope, name)
        or analysis._candidates(routine.scope, name)
    )


def _named_call(node: object) -> bool:
    """Whether a node is a call or a reference of something that a plain name stands for."""
    return kind_of(node) in _CALLS and kind_of(node.items[0]) == "Name"


# Statements a PURE procedure may not hold, or that act on storage beyond the procedure's own.
_IMPURE = frozenset(
    {
        "Write_Stmt",
        "Print_Stmt",
        "Read_Stmt",
        "Open_Stmt",
        "Close_Stmt",
        "Inquire_Stmt",
        "Backspace_Stmt",
        "Rewind_Stmt",
        "Endfile_Stmt",
        "Flush_Stmt",
        "Wait_Stmt",
        "Stop_Stmt",
        "Error_Stop_Stmt",
        "Pointer_Assignment_Stmt",
        "Allocate_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Entry_Stmt",
        "Data_Stmt",
        "Goto_Stmt",
        "Computed_Goto_Stmt",
    }
)


def host_only(
    analysis: SourceEffects, routine: Routine, statement: Base
) -> bool:
    """Whether a statement of a nest is one that only the host can run.

    It stops the program, writes, or calls a procedure that a nest cannot
    take in: one the sources do not give as a numerical procedure, one that
    is not pure, or one that calls itself.
    """
    kind = kind_of(statement)
    if kind in {"Stop_Stmt", "Error_Stop_Stmt", "Write_Stmt", "Print_Stmt"}:
        return True
    if kind != "Call_Stmt" or kind_of(statement.items[0]) not in {
        "Name",
        "Procedure_Designator",
    }:
        return False
    try:
        helper, _actuals = helper_actuals(analysis, routine, statement)
    except CompilationError:
        return False
    if helper is None or not is_pure(analysis, helper):
        return True
    return any(
        _named_call(node)
        and helper_of(analysis, helper, node.items[0]) is helper
        for node in walk(helper.execution)
    )


def declared_pure(helper: Routine) -> bool:
    """Whether a procedure says that it is PURE, in that word or as an ELEMENTAL that is not IMPURE."""
    statement = part_of(helper.scope.node, "Subroutine_Stmt") or required_part(
        helper.scope.node, "Function_Stmt"
    )
    prefixes = [
        str(prefix).lower() for prefix in children_of(statement.items[0])
    ]
    if "impure" in prefixes:
        return False
    return any(prefix in {"pure", "elemental"} for prefix in prefixes)


def is_pure(
    analysis: SourceEffects, helper: Routine, visiting: tuple[str, ...] = ()
) -> bool:
    """Whether a helper does what a PURE procedure may, whether or not it says so.

    It changes nothing but its own locals and its dummies that have INTENT(OUT)
    or INTENT(INOUT), keeps nothing from one call to the next, does no input
    or output, does not stop the program, and calls only procedures that are
    pure in the same sense or intrinsic. Every dummy has an INTENT, as in a
    PURE procedure. Such a helper can be inlined like one declared PURE.
    """
    if declared_pure(helper):
        return True
    if helper.qualified in visiting or len(visiting) >= analysis.depth_limit:
        return False
    visiting = (*visiting, helper.qualified)
    own = helper.qualified + "::"
    for name, binding in helper.scope.bindings.items():
        if name in helper.arguments:
            if binding.intent is None and not binding.attributes & {"value"}:
                return False
        elif binding.root.startswith(own) and binding.attributes & LASTING:
            return False
    specification = part_of(helper.scope.node, "Specification_Part")
    for declaration in (
        walk(specification, F.Entity_Decl) if specification is not None else ()
    ):
        name = str(declaration.items[0]).lower()
        binding = helper.scope.bindings.get(name)
        # An initialized local keeps its value from one call to the next.
        if (
            declaration.items[3] is not None
            and binding is not None
            and "parameter" not in binding.attributes
        ):
            return False
    if any(kind_of(node) in _IMPURE for node in walk(helper.execution)):
        return False
    if not all(
        _its_own(analysis, helper, statement.items[0])
        for statement in walk(helper.execution, F.Assignment_Stmt)
    ):
        return False
    for node in walk(helper.execution):
        if not _named_call(node):
            continue
        child = helper_of(analysis, helper, node.items[0])
        if child is not None:
            if not is_pure(analysis, child, visiting):
                return False
            # What the callee may change of what it is handed, the helper changes.
            try:
                _child, actuals = helper_actuals(
                    analysis, helper, node, allow_omitted_optional=True
                )
            except CompilationError:
                return False
            if any(
                actual is not None
                and _changes(child.scope.bindings[formal])
                and not _its_own(analysis, helper, actual)
                for formal, actual in zip(child.arguments, actuals, strict=True)
                if kind_of(actual) in {"Name", "Part_Ref", "Data_Ref"}
            ):
                return False
        elif kind_of(node) == "Call_Stmt":
            return False
    return True


def _changes(dummy: Binding) -> bool:
    """Whether a procedure may change what its call hands a dummy: one passed by VALUE is its own copy."""
    return dummy.intent != "in" and "value" not in dummy.attributes


def _its_own(analysis: SourceEffects, helper: Routine, target: Base) -> bool:
    """Whether a variable that a helper changes is its own: a local, or a dummy with INTENT(OUT) or INTENT(INOUT)."""
    while kind_of(target) in {"Part_Ref", "Data_Ref"}:
        target = target.items[0]
    binding = (
        analysis._binding(helper.scope, target)
        if kind_of(target) == "Name"
        else None
    )
    if binding is None:
        return False
    if binding.root.startswith("argument::"):
        return binding.intent in {"out", "inout"}
    return binding.root.startswith(helper.qualified + "::")


def helper_actuals(
    analysis: SourceEffects,
    routine: Routine,
    node: Base,
    *,
    allow_omitted_optional: bool = False,
) -> tuple[Routine | None, tuple[Any, ...]]:
    """Resolve ordinary numerical calls without evaluating their actuals."""
    if kind_of(node) == "Call_Stmt":
        name, arguments = node.items
    elif kind_of(node) in _REFERENCES:
        name, arguments = node.items[:2]
    else:
        return None, ()
    if kind_of(name) != "Name":
        return None, ()
    helper = helper_of(analysis, routine, name)
    if helper is None:
        return None, ()
    actuals: dict[str, Any] = {}
    seen: set[str] = set()
    positional = 0
    for value in children_of(arguments):
        keyword = kind_of(value) == "Actual_Arg_Spec"
        if keyword:
            formal, value = str(value.items[0]).lower(), value.items[1]
        else:
            if seen or positional >= len(helper.arguments):
                raise CompilationError(
                    "inline numerical helper argument association is unsupported"
                )
            formal = helper.arguments[positional]
            positional += 1
        if formal not in helper.arguments or formal in actuals:
            raise CompilationError(
                "inline numerical helper argument association is ambiguous"
            )
        actuals[formal] = value
        if keyword:
            seen.add(formal)
    missing = set(helper.arguments) - set(actuals)
    if missing:
        if not allow_omitted_optional or any(
            name not in helper.scope.bindings
            or "optional" not in helper.scope.bindings[name].attributes
            for name in missing
        ):
            raise CompilationError(
                "inline numerical helper requires all original arguments"
            )
        actuals.update((name, None) for name in missing)
    return helper, tuple(actuals[name] for name in helper.arguments)


def same_named(
    analysis: SourceEffects,
    routine: Routine,
    helper: Routine,
    dummy: str,
    bodies: Sequence[tuple[Routine, Base | None]],
    visiting: tuple[str, ...] = (),
) -> bool:
    """Whether every call of a helper in the region hands its dummy the region's array of the same name.

    The array comes whole and under that name at every call, in the nests
    and in the helpers that hand it on in turn.
    """
    position = (
        helper.arguments.index(dummy) if dummy in helper.arguments else None
    )
    if position is None or helper.qualified in visiting:
        return False
    for owner, body in bodies:
        for node in walk(body):
            if (
                not _named_call(node)
                or helper_of(analysis, owner, node.items[0]) is not helper
            ):
                continue
            try:
                _called, actuals = helper_actuals(analysis, owner, node)
            except CompilationError:
                return False
            actual = actuals[position] if position < len(actuals) else None
            if kind_of(actual) != "Name" or str(actual).lower() != dummy:
                return False
            if owner is not routine and not same_named(
                analysis,
                routine,
                owner,
                dummy,
                bodies,
                (*visiting, helper.qualified),
            ):
                return False
    return True


def handed_on(
    analysis: SourceEffects,
    helper: Routine,
    name: Base,
    helpers: Mapping[str, Routine],
) -> bool:
    """Whether a helper names an array only to hand it whole to another helper of the region.

    The copy of each helper declares its array dummies from one and shifts
    its own element references by the bounds it declared, so the array goes
    on as it came, and the helper that is handed it addresses the same
    elements as in the source.
    """
    above = name.parent
    if kind_of(above) in {"Actual_Arg_Spec_List", "Section_Subscript_List"}:
        above = above.parent
    if not _named_call(above) or above.items[0] is name:
        return False
    called = helper_of(analysis, helper, above.items[0])
    return called is not None and any(
        called is item for item in helpers.values()
    )


def helper_closure(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> dict[str, Routine]:
    """Borrow only reached, explicitly pure source helpers and their captures."""
    result: dict[str, Routine] = {}
    active: list[str] = []

    def visit(owner: Routine, body: Base | None) -> None:
        # A field subscript is syntactically a Part_Ref too. Its component
        # name must not resolve as a same-spelling lexical procedure.
        component_selectors = {
            id(part)
            for reference in walk(body, F.Data_Ref)
            for part in reference.items
        }
        for item in walk(body):
            if id(item) in component_selectors:
                continue
            if kind_of(item) not in _REFERENCES:
                continue
            helper, _ = helper_actuals(analysis, owner, item)
            if helper is None:
                if kind_of(item) == "Call_Stmt":
                    raise CompilationError(
                        "unsupported inline numerical statement: unresolved source helper"
                    )
                continue
            if helper.qualified in active:
                raise CompilationError(
                    "recursive inline numerical helper closure is unsupported"
                )
            if helper.qualified in result:
                continue
            if not is_pure(analysis, helper):
                raise CompilationError(
                    "inline numerical helper changes or keeps more than its own arguments and locals"
                )
            if (
                len(active) + 1 >= analysis.depth_limit
                or len(result) >= analysis.procedure_limit
            ):
                raise CompilationError(
                    "inline numerical helper closure budget exceeded"
                )
            result[helper.qualified] = helper
            active.append(helper.qualified)
            visit(helper, helper.execution)
            active.pop()

    for loop in loops:
        visit(routine, loop)
    return result
