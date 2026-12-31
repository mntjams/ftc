"""
The routines that the loops of entry nests call, and what such a call hands
them.

A helper is a routine of the sources that entry nests can hold a copy of: one
that
changes nothing but its own variables and the arguments it says it changes. The
questions here are asked of the original routines; nothing is rewritten.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import (
    Misplaced,
    MisplacedArgument,
    match_actuals_to_dummies,
)
from compiler.frontend.component_bindings import find_source_scope
from compiler.frontend.control_flow import JumpKind, read_jump_kind
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    KEYWORD_ARGUMENTS,
    find_parent_past,
    find_part,
    get_designator,
    is_declared_pure,
    kind_of,
    list_actual_arguments,
    list_reference_parts,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import DEFAULT_INTEGER, LASTING
from compiler.source_analysis.syntax_queries import FUNCTION_NAMES

# The nodes that may call a Routine of the sources.
# A structure constructor may be a reference with keyword arguments (see
# `KEYWORD_ARGUMENTS`).
HELPER_CALLS = frozenset(
    {"Call_Stmt", "Part_Ref", "Function_Reference", "Structure_Constructor"}
)


def find_helper_of(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Routine | None:
    """
    Find the helper that a name of a routine calls, where only one is a
    candidate.

    Returns None for any other name. A BLOCK around the name may give it another
    meaning than the routine does. A generic name may call a routine that is
    missing among the candidates (see ``SourceEffects._list_candidates``).
    """
    scope = find_source_scope(analysis, name, routine.scope)
    candidates = analysis._list_candidates(scope, name)
    if len(candidates) != 1:
        return None
    return analysis.numerical_helpers.get(candidates[0])


def is_intrinsic_shadowed(
    analysis: SourceEffects, routine: Routine, name: str
) -> bool:
    """
    Tell whether the name of an intrinsic routine may mean something else in a
    routine.
    """
    scope: Scope | None = routine.scope
    while scope is not None:
        if name in scope.externals or name in scope.routine_arguments:
            return True

        scope = scope.parent
    return bool(
        analysis._find_binding(routine.scope, name)
        or analysis._list_candidates(routine.scope, name)
    )


def is_named_call(node: object) -> TypeGuard[Base]:
    """
    Tell whether a node is a call or a reference of something that a plain name
    stands for.
    """
    return (
        isinstance(node, Base)
        and kind_of(node) in HELPER_CALLS
        and kind_of(get_designator(node)) in FUNCTION_NAMES
    )


# Statements a PURE routine may not hold, or that act on storage beyond the
# routine's own, besides those that end the program.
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
        "Pointer_Assignment_Stmt",
        "Allocate_Stmt",
        "Deallocate_Stmt",
        "Nullify_Stmt",
        "Data_Stmt",
    }
)


def is_host_only(
    analysis: SourceEffects, routine: Routine, statement: Base
) -> bool:
    """
    Tell whether a statement of a nest is one that only the host can run.

    It stops the program, writes, or calls a routine that a nest cannot take in:
    one the sources do not give as a numerical routine, one that is not pure, or
    one that calls itself.
    """
    kind = kind_of(statement)
    if (
        kind in {"Write_Stmt", "Print_Stmt"}
        or read_jump_kind(statement) is JumpKind.STOP
    ):
        return True

    if kind != "Call_Stmt" or kind_of(statement.items[0]) not in {
        "Name",
        "Procedure_Designator",
    }:
        return False

    try:
        helper, _actuals = resolve_helper_actuals(analysis, routine, statement)
    except CompilationError:
        return False

    if helper is None or not is_pure(analysis, helper):
        return True
    return any(
        is_named_call(node)
        and find_helper_of(analysis, helper, node.items[0]) is helper
        for node in walk(helper.execution)
    )


def is_pure(
    analysis: SourceEffects, helper: Routine, visiting: tuple[str, ...] = ()
) -> bool:
    """
    Tell whether a helper does what a PURE routine may, whether or not it says
    so.

    It changes nothing but its own locals and its dummy arguments that have
    INTENT(OUT) or INTENT(INOUT), keeps nothing from one call to the next, does
    no input or output, does not stop the program, and calls only routines that
    are pure in the same sense or intrinsic. Every dummy argument has an INTENT,
    as in a PURE routine. Such a helper can be inlined like one declared PURE.

    ``visiting`` are the helpers whose calls led here: one that comes to
    itself again, or that is reached too deep, is not taken for pure. Neither
    is one with a form that is not accepted (see ``SourceEffects.refused``).
    """
    if helper.qualified in analysis.refused:
        return False

    if is_declared_pure(helper.scope.node):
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

    specification = find_part(helper.scope.node, "Specification_Part")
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

    if any(
        kind_of(node) in _IMPURE or read_jump_kind(node) is JumpKind.STOP
        for node in walk(helper.execution)
    ):
        return False

    if not all(
        _is_its_own(analysis, helper, statement.items[0])
        for statement in walk(helper.execution, F.Assignment_Stmt)
    ):
        return False

    for node in walk(helper.execution):
        if not is_named_call(node):
            continue

        child = find_helper_of(analysis, helper, node.items[0])
        if child is not None:
            if not is_pure(analysis, child, visiting):
                return False

            # What the callee may change of what it is handed, the helper
            # changes.
            try:
                _child, actuals = resolve_helper_actuals(
                    analysis, helper, node, allow_omitted_optional=True
                )
            except CompilationError:
                return False
            if any(
                actual is not None
                and _changes(child.scope.bindings[dummy])
                and not _is_its_own(analysis, helper, actual)
                for dummy, actual in zip(child.arguments, actuals, strict=True)
                if kind_of(actual) in {"Name", "Part_Ref", "Data_Ref"}
            ):
                return False
        elif kind_of(node) == "Call_Stmt":
            return False
    return True


def _changes(dummy: Binding) -> bool:
    """
    Tell whether a routine may change what its call hands a dummy argument.

    An argument passed by VALUE is the routine's own copy.
    """
    return dummy.intent != "in" and "value" not in dummy.attributes


def _is_its_own(analysis: SourceEffects, helper: Routine, target: Base) -> bool:
    """
    Tell whether a variable that a helper changes is its own.

    Its own are its locals, and its dummy arguments with INTENT(OUT) or
    INTENT(INOUT).
    """
    while kind_of(target) in {"Part_Ref", "Data_Ref"}:
        target = target.items[0]

    binding = (
        analysis._find_binding(helper.scope, target)
        if kind_of(target) == "Name"
        else None
    )
    if binding is None:
        return False

    if binding.root.startswith("argument::"):
        return binding.intent in {"out", "inout"}
    return binding.root.startswith(helper.qualified + "::")


def resolve_helper_actuals(
    analysis: SourceEffects,
    routine: Routine,
    node: Base,
    *,
    allow_omitted_optional: bool = False,
) -> tuple[Routine | None, tuple[Any, ...]]:
    """
    Resolve the helper that a call names and what the call hands it.

    Returns the helper and the actual arguments in the order of its dummy
    arguments, as nodes: nothing is evaluated. For
    ``call scale(val=half, arr=a)`` of ``subroutine scale(arr, val)`` they
    are ``a`` and ``half``. Returns None and no arguments for a node that
    calls no helper by a plain name.

    With ``allow_omitted_optional``, an OPTIONAL dummy argument that the
    call leaves out gets None. Raises ``CompilationError`` for any other
    missing argument, and for arguments that cannot be matched to the dummy
    arguments.
    """
    if not is_named_call(node):
        return None, ()

    helper = find_helper_of(analysis, routine, get_designator(node))
    if helper is None:
        return None, ()

    try:
        actuals = match_actuals_to_dummies(
            helper.arguments, list_actual_arguments(node)
        )
    except MisplacedArgument as error:
        if error.reason in {
            Misplaced.TOO_MANY,
            Misplaced.POSITIONAL_AFTER_KEYWORD,
        }:
            raise CompilationError(
                "inline numerical helper argument association is unsupported"
            ) from error
        raise CompilationError(
            "inline numerical helper argument association is ambiguous"
        ) from error

    for name in helper.arguments:
        if name in actuals:
            continue
        binding = helper.scope.bindings.get(name)
        if (
            not allow_omitted_optional
            or binding is None
            or "optional" not in binding.attributes
        ):
            raise CompilationError(
                "inline numerical helper requires all original arguments"
            )

    return helper, tuple(actuals.get(name) for name in helper.arguments)


def is_same_named(
    analysis: SourceEffects,
    routine: Routine,
    helper: Routine,
    dummy: str,
    bodies: Sequence[tuple[Routine, Base | None]],
    visiting: tuple[str, ...] = (),
) -> bool:
    """
    Tell whether every call of a helper in the entry nests hands its dummy
    argument the entry nests' array of the same name.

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
                not is_named_call(node)
                or find_helper_of(analysis, owner, node.items[0]) is not helper
            ):
                continue

            try:
                _called, actuals = resolve_helper_actuals(analysis, owner, node)
            except CompilationError:
                return False

            actual = actuals[position] if position < len(actuals) else None
            if kind_of(actual) != "Name" or str(actual).lower() != dummy:
                return False

            if owner is not routine and not is_same_named(
                analysis,
                routine,
                owner,
                dummy,
                bodies,
                (*visiting, helper.qualified),
            ):
                return False
    return True


def is_handed_on(
    analysis: SourceEffects,
    helper: Routine,
    name: Base,
    helpers: Mapping[str, Routine],
) -> bool:
    """
    Tell whether a helper names an array only to hand it whole to another helper
    of the entry nests.

    The copy of each helper declares its array dummy arguments from one and
    shifts its own element references by the bounds it declared, so the array
    goes on as it came, and the helper that is handed it addresses the same
    elements as in the source.
    """
    # The call holds the argument in its list, after a keyword or without one.
    above = find_parent_past(
        name,
        {
            *KEYWORD_ARGUMENTS,
            "Actual_Arg_Spec_List",
            "Component_Spec_List",
            "Section_Subscript_List",
        },
    )

    if not is_named_call(above) or get_designator(above) is name:
        return False

    called = find_helper_of(analysis, helper, get_designator(above))
    return called is not None and any(
        called is item for item in helpers.values()
    )


def read_helper_lower(
    helper: Routine, node: Base | None, *, for_index_check: bool = False
) -> int | str:
    """
    Read a constant lower bound or the name of a read-only scalar dummy.

    For ``u(lb:)``, keep ``lb`` in the shifted subscript so inlining gives it
    the actual argument at each call. A bound is fixed on entry, so reading
    a variable that can change later in the helper would be wrong.
    """
    if node is None:
        return 1

    name = str(node).lower()
    if kind_of(node) == "Name" and (
        for_index_check or name in helper.arguments
    ):
        bound = helper.scope.bindings.get(name)
        if (
            bound is not None
            and bound.intent == "in"
            and bound.rank == 0
            and bound.dtype == "integer"
            and (
                for_index_check or (bound.dtype, bound.kind) == DEFAULT_INTEGER
            )
            and "pointer" not in bound.attributes
        ):
            return name

        # Inlining can fold a named constant.
        # An index check translates names as actual arguments and
        # requires a read-only dummy.
        if for_index_check:
            raise CompilationError("cannot translate helper lower bound")

    try:
        return helper.scope.evaluate_constant(node)
    except CompilationError as error:
        raise CompilationError(
            "inline helper array lower bounds must be constant or "
            "read-only scalar INTEGER dummy arguments"
        ) from error


def find_component_selectors(
    body: Base | None, *, include_first: bool
) -> set[int]:
    """Find parts of component references that cannot name helper calls."""
    return {
        id(part)
        for reference in walk(body, F.Data_Ref)
        for part in list_reference_parts(reference)[0 if include_first else 1 :]
    }


def collect_helper_closure(
    analysis: SourceEffects, routine: Routine, loops: Sequence[Base]
) -> dict[str, Routine]:
    """
    Collect the helpers that the loops call, directly or through other helpers.

    Returns them by qualified name.

    Raises ``CompilationError`` for a CALL statement that names no helper,
    for a helper with a form that is not accepted, for one that comes to call
    itself, for one that is not pure (see ``is_pure``), and where the helpers
    are too many or call too deep.
    """
    result: dict[str, Routine] = {}

    # The helpers whose calls are being followed, outermost first.
    active: list[str] = []

    def visit(owner: Routine, body: Base | None) -> None:
        # A field subscript is syntactically a Part_Ref too.
        # Its component name must not resolve as a routine of the same name.
        component_selectors = find_component_selectors(body, include_first=True)
        for item in walk(body):
            if id(item) in component_selectors:
                continue

            if kind_of(item) not in HELPER_CALLS:
                continue

            helper, _ = resolve_helper_actuals(analysis, owner, item)
            if helper is None:
                if kind_of(item) == "Call_Stmt":
                    raise CompilationError(
                        "unsupported inline numerical statement: unresolved source helper"
                    )
                continue

            refusal = analysis.refused.get(helper.qualified)
            if refusal is not None:
                raise CompilationError(
                    f"{helper.qualified} has {refusal.form}, which FTC does"
                    " not accept"
                )

            if helper.qualified in active:
                raise CompilationError(
                    "recursive inline numerical helper closure is unsupported"
                )

            if helper.qualified in result:
                continue

            if (
                len(active) + 1 >= analysis.depth_limit
                or len(result) >= analysis.routine_limit
            ):
                raise CompilationError(
                    "inline numerical helper closure budget exceeded"
                )

            result[helper.qualified] = helper
            active.append(helper.qualified)
            visit(helper, helper.execution)
            active.pop()

            # Report what a nested helper does before rejecting its caller.
            if not is_pure(analysis, helper):
                raise CompilationError(
                    "inline numerical helper changes or keeps more than its own arguments and locals"
                )

    for loop in loops:
        visit(routine, loop)
    return result
