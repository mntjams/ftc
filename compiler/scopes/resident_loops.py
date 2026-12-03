"""What a loop is to the export: a nest that may become an entry, or a loop the host runs.

The host runs a loop around nests, around calls that come to entries, and
from part to part of an array; a loop over the elements of arrays is a nest,
or one piece of host code.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

from fparser.two.Fortran2003 import (
    Assignment_Stmt,
    Call_Stmt,
    Data_Ref,
    Name,
    Part_Ref,
)
from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import component_access
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import children_of, kind_of
from compiler.ir import CompilationError
from compiler.scopes.resident_calls import callees
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_parts import (
    fixed_sections,
    handed_parts,
    is_handed,
    whole_part,
)
from compiler.scopes.resident_syntax import (
    DO_CONSTRUCT,
    SUBSCRIPTS,
    counted_loop,
    inquired_arguments,
    subscripts_of,
    text_of,
)
from compiler.scopes.segments import directive, loop_body

# The directive by which the body of a loop says of itself that it is host code.
_HOST_DIRECTIVE = ["!$fort", "host"]


def _carries(loop: Base) -> bool:
    """Whether the iterations of a loop may depend on each other through an array its body assigns.

    A cheap reading of the subscripts, to decide which loops are worth trying
    as loops the host runs around a nest; the dependence analysis has the say
    on whether a nest compiles. The iterations of a loop are apart when every
    assigned array is addressed through the loop's variable (directly or
    through scalars and inner loop bounds computed from it), and wherever the
    body names that array it has the same subscripts in those places. They may
    depend on each other when an assigned array is not addressed through the
    variable at all, as under the steps of an iteration or of time, or when it
    is named with other subscripts there, as in a sweep through planes that
    each use the one before. A body that calls procedures is not looked into.
    """
    variable, _bounds = counted_loop(loop)
    if variable is None or walk(loop, Call_Stmt):
        return False
    depends, grown = {variable}, True
    assignments = list(walk(loop, Assignment_Stmt))
    inner = [
        counted_loop(item)
        for item in walk(loop)
        if kind_of(item) == DO_CONSTRUCT and item is not loop
    ]

    def named(node: Base) -> set[str]:
        return {str(name).lower() for name in walk(node, Name)}

    while grown:
        grown = False
        for statement in assignments:
            target = statement.items[0]
            if (
                kind_of(target) == "Name"
                and str(target).lower() not in depends
                and named(statement.items[2]) & depends
            ):
                depends.add(str(target).lower())
                grown = True
        for name, bounds in inner:
            if (
                name is not None
                and name not in depends
                and any(named(bound) & depends for bound in bounds)
            ):
                depends.add(name)
                grown = True

    uses: dict[str, list[tuple[Base, ...]]] = {}
    for reference in walk(loop, Part_Ref):
        uses.setdefault(str(reference.items[0]).lower(), []).append(
            subscripts_of(reference)
        )
    for statement in assignments:
        target = statement.items[0]
        if kind_of(target) != "Part_Ref":
            continue
        written = subscripts_of(target)
        places = [
            index for index, item in enumerate(written) if named(item) & depends
        ]
        if not places:
            return True
        for other in uses[str(target.items[0]).lower()]:
            if len(other) != len(written) or any(
                text_of(other[index]) != text_of(written[index])
                for index in places
            ):
                return True
    return False


def around_nests(
    facts: ExportFacts, loop: Base, conditional: bool = False
) -> bool:
    """Whether a loop may be one that the host runs around nests, and not the outer loop of a nest.

    Either its body is more than one nest (a loop nest beside other statements
    or nests), or its body is one nest and its iterations may depend on each
    other (see ``_carries``). With ``conditional``, a nest also counts where
    it stands under the conditions of the body.
    """
    question = (
        "around nests under conditions" if conditional else "around nests"
    )
    return facts.answers(
        question, (loop,), lambda: _around_nests(loop, conditional)
    )


def _around_nests(loop: Base, conditional: bool) -> bool:
    body = loop_body(loop)

    def nests(items: Iterable[Base]) -> bool:
        return any(
            kind_of(item) == DO_CONSTRUCT
            or conditional
            and kind_of(item) in {"If_Construct", "Block_Construct"}
            and nests(children_of(item))
            for item in items
        )

    if not nests(body):
        return False
    return len(body) > 1 or _carries(loop)


def host_stated(loop: Base) -> bool:
    """Whether the body of a loop says of itself that it is host code: ``!$fort host`` among its own statements."""
    return any(
        kind_of(item) == "Comment" and str(item).split() == _HOST_DIRECTIVE
        for item in children_of(loop)
    )


def runs_condition(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> str | None:
    """A condition under which any of the given counted loops runs at all, or None.

    Each loop has no stated step. The condition is asked before the first of
    them: a later loop's bounds can only have changed where an earlier loop
    ran. Bounds that read an array's values are not asked that early, since
    the values on the host may not be the newest. The directives of an
    OpenMP construct that holds nothing but such loops run no statement.
    """
    conditions: list[str] = []
    for loop in nodes:
        if kind_of(loop) == "Comment" and directive(loop) is not None:
            continue
        if kind_of(loop) != DO_CONSTRUCT:
            return None
        variable, bounds = counted_loop(loop)
        if variable is None or len(bounds) != 2:
            return None
        for bound in bounds:
            inquired = inquired_arguments(bound)
            # The list of a table's element that is asked for its size: no value of an array is read for that.
            inquired |= {
                id(reference.items[0].items[0])
                for reference in walk(bound, Data_Ref)
                if id(reference) in inquired
                and kind_of(reference.items[0]) == "Part_Ref"
                and all(
                    kind_of(item) in {"Name", "Int_Literal_Constant"}
                    for item in children_of(reference.items[0].items[1])
                )
            }
            for name in walk(bound, Name):
                binding = analysis._binding(routine.scope, name)
                if (
                    binding is not None
                    and binding.rank
                    and id(name) not in inquired
                ):
                    return None
            # Nor are bounds that read an array component of an object, nor ones that call a procedure of the
            # sources, which asking would call once more.
            if any(
                kind_of(item) == "Function_Reference"
                or kind_of(item) == "Part_Ref"
                and analysis._binding(routine.scope, item.items[0]) is None
                for item in walk(bound)
            ):
                return None
            for reference in walk(bound, Data_Ref):
                if id(reference) in inquired:
                    continue
                try:
                    access = component_access(
                        analysis, routine.scope, reference
                    )
                except CompilationError:
                    # What it is is not known: an element of a component is one of an array.
                    if kind_of(reference.items[-1]) == "Part_Ref":
                        return None
                    continue
                if access is not None and access.binding.rank:
                    return None
        lower, upper = text_of(bounds[0]), text_of(bounds[1])
        if lower.isdigit() and upper.isdigit() and int(upper) >= int(lower):
            # A loop that always runs: there is nothing to ask.
            return None
        conditions.append(f"({upper}) >= ({lower})")
    return " .or. ".join(dict.fromkeys(conditions)) or None


def _table(binding: Binding, dimension: int) -> bool:
    """Whether a dimension of an array has an extent that is a constant of the program.

    Such an array is a table, of coefficients or of the directions, and a
    loop through it runs as often as the program says, not as the problem is
    large.
    """
    if dimension >= len(binding.shape_nodes) or binding.declaring_scope is None:
        return False
    axis = binding.shape_nodes[dimension]
    if kind_of(axis) != "Explicit_Shape_Spec":
        return False
    try:
        for bound in axis.items:
            if bound is not None:
                binding.declaring_scope.constant(bound)
    except CompilationError:
        return False
    return True


def over_points(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    """Whether a loop works on the elements of arrays: its variable is a subscript of one somewhere in it.

    A loop that is none, such as one over the three directions that calls a
    procedure for each, is a loop the host runs around what it calls. So is
    one whose variable only picks from tables (see ``_table``): the stages of
    a time step, each with its coefficients. And so is one whose variable
    picks the section of an array that a procedure is handed, such as one of
    several fields: the points are the called procedure's. So is one whose
    variable picks the objects whose bound procedures it calls, such as the
    frames that a step saves (see ``_bound_object``): it runs as often as the
    program made them. A loop that goes from part to part of an array (see
    ``over_parts``) is the host's whatever else its variable picks: a value
    kept for each part is no point.
    """
    return facts.answers(
        "over points", (loop,), lambda: _over_points(facts, routine, loop)
    )


def _over_points(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    analysis = facts.analysis
    variable = counted_loop(loop)[0]
    if over_parts(facts, routine, loop):
        return False
    for reference in walk(loop, Part_Ref):
        binding = (
            analysis._binding(routine.scope, reference.items[0])
            if kind_of(reference.items[0]) == "Name"
            else None
        )
        if binding is None or not binding.rank or _bound_object(reference):
            continue
        subscripts = subscripts_of(reference)
        if any(
            kind_of(item) == "Subscript_Triplet" for item in subscripts
        ) and is_handed(analysis, routine, reference):
            continue
        if any(
            str(name).lower() == variable and not _table(binding, dimension)
            for dimension, subscript in enumerate(subscripts)
            for name in walk(subscript, Name)
        ):
            return True
    return False


def _bound_object(reference: Base) -> bool:
    """Whether a reference names the object whose bound procedure a call calls, and nothing else of it.

    ``frames(i)`` does in ``call frames(i) % save(u)`` and in
    ``call frames(i) % output % save(u)``.
    """
    node = reference
    while kind_of(node.parent) == "Data_Ref" and node.parent.items[0] is node:
        node = node.parent
    return (
        kind_of(node.parent) == "Procedure_Designator"
        and node.parent.items[0] is node
    )


def over_parts(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    """Whether a loop goes from part to part of an array that the program hands on part by part.

    ``do s = 1, count`` around ``call advance(tracer(:, :, s))`` does, and so
    does one around nests that name ``tracer(i, j, s)`` and no other element
    of ``tracer``, in a procedure that hands parts of ``tracer`` on (see
    ``fixed_sections``). The procedures that are handed a part keep it on
    the device as the array they are given. So the host runs such a loop, and
    what stands in it binds the part of each iteration: a nest that took the
    loop in would bind the whole array, and the domain would forget the
    parts.
    """
    variable = counted_loop(loop)[0]
    if variable is None:
        return False
    return facts.answers(
        "over parts",
        (loop,),
        lambda: _over_parts(facts, routine, loop, variable),
    )


def _over_parts(
    facts: ExportFacts, routine: Routine, loop: Base, variable: str
) -> bool:
    analysis = facts.analysis

    def named(node: Base) -> bool:
        return any(str(name).lower() == variable for name in walk(node, Name))

    found = False
    for reference in walk(loop, Part_Ref):
        binding = (
            analysis._binding(routine.scope, reference.items[0])
            if kind_of(reference.items[0]) == "Name"
            else None
        )
        if (
            binding is None
            or binding.rank < 2
            or kind_of(reference.items[1]) != SUBSCRIPTS
        ):
            continue
        subscripts = children_of(reference.items[1])
        if (
            kind_of(subscripts[0]) == "Subscript_Triplet"
            and kind_of(subscripts[-1]) != "Subscript_Triplet"
            and named(subscripts[-1])
            and whole_part(analysis, routine.scope, binding, reference)
            and is_handed(analysis, routine, reference)
        ):
            found = True
            break
    if not found:
        body = tuple(loop_body(loop, comments=True))
        if any(
            kind_of(item) == DO_CONSTRUCT
            for node in body
            for item in walk(node)
        ):
            sections = fixed_sections(
                analysis, routine, body, handed_parts(facts, routine)
            )
            found = any(
                named(children_of(references[0].items[1])[-1])
                for references in sections.values()
            )
    return found


def holds_entries(
    facts: ExportFacts,
    routine: Routine,
    loop: Base,
    launching: Collection[str],
    nests: bool,
) -> bool:
    """Whether a loop is one that the host runs while entries run in it, so that its statements are looked at.

    Such a loop works on no points, and a call in it comes to an entry (see
    ``launching_procedures``). With ``nests``, in a selected procedure, the nests of the
    loop are entries themselves (see ``around_nests``). Any other loop is one
    piece of host code: it gets its arrays once, around all its iterations,
    and no statement in it, or in what it calls, asks again.
    """
    if over_points(facts, routine, loop):
        return False
    return (
        nests
        and (around_nests(facts, loop) or parts_of_nests(facts, routine, loop))
        or any(
            name in launching
            for call in walk(loop, (Call_Stmt, Part_Ref))
            for name in callees(facts, routine, call)
        )
    )


def parts_of_nests(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    """Whether a loop goes from part to part of an array (see ``over_parts``) around loops."""
    return over_parts(facts, routine, loop) and any(
        kind_of(item) == DO_CONSTRUCT for item in walk(loop) if item is not loop
    )
