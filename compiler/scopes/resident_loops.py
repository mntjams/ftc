"""
What a loop is to the export: a nest that may become an entry, or a loop the
host runs.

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

from compiler.frontend.component_bindings import (
    find_component_access,
    find_source_scope,
    is_owned_array,
)
from compiler.frontend.source_effects import Binding, Routine, SourceEffects
from compiler.frontend.syntax import (
    find_do_counter,
    find_parent_begun_by,
    get_reference_name,
    kind_of,
    list_children,
)
from compiler.ir import CompilationError
from compiler.scopes.numerical import find_known_access
from compiler.scopes.resident_calls import list_callees
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_parts import (
    find_fixed_sections,
    find_handed_parts,
    is_handed,
    is_whole_part,
)
from compiler.scopes.resident_syntax import (
    DO_CONSTRUCT,
    SUBSCRIPTS,
    collect_inquired_arguments,
    find_do_variable,
    list_subscripts_of,
    write_text_of,
)
from compiler.scopes.segments import list_loop_body, read_directive

# The directive by which the body of a loop says of itself that it is host code.
_HOST_DIRECTIVE = ["!$fort", "host"]


def _carries(loop: Base) -> bool:
    """
    Tell whether the iterations of a loop may depend on each other through an
    array its body assigns.

    A cheap reading of the subscripts, to decide which loops are worth trying
    as loops the host runs around a nest; the dependence analysis has the say
    on whether a nest compiles.

    The iterations of a loop are apart when every assigned array is addressed
    through the loop's variable (directly or through scalars and inner loop
    bounds computed from it), and wherever the body names that array it has the
    same subscripts in those places. They may depend on each other when an
    assigned array is not addressed through the variable at all, as under the
    steps of an iteration or of time, or when it is named with other subscripts
    there, as in a sweep through planes that each use the one before. A body
    that calls routines is not looked into.
    """
    variable = find_do_variable(loop)
    if variable is None or walk(loop, Call_Stmt):
        return False

    # The loop's variable, and the scalars and the variables of inner loops that
    # are computed from it.
    depends, grown = {variable}, True

    assignments = list(walk(loop, Assignment_Stmt))
    inner = [
        find_do_counter(item)
        for item in walk(loop)
        if kind_of(item) == DO_CONSTRUCT and item is not loop
    ]

    def collect_names(node: Base) -> set[str]:
        return {str(name).lower() for name in walk(node, Name)}

    while grown:
        grown = False
        for statement in assignments:
            target = statement.items[0]
            if (
                kind_of(target) == "Name"
                and str(target).lower() not in depends
                and collect_names(statement.items[2]) & depends
            ):
                depends.add(str(target).lower())
                grown = True

        for counter in inner:
            if (
                counter is not None
                and counter.name not in depends
                and any(
                    collect_names(bound) & depends for bound in counter.limits
                )
            ):
                depends.add(counter.name)
                grown = True

    # The subscripts of every reference to an array, by the array's name.
    uses: dict[str, list[tuple[Base, ...]]] = {}
    for reference in walk(loop, Part_Ref):
        uses.setdefault(str(reference.items[0]).lower(), []).append(
            list_subscripts_of(reference)
        )

    for statement in assignments:
        target = statement.items[0]
        if kind_of(target) != "Part_Ref":
            continue

        written = list_subscripts_of(target)
        places = [
            index
            for index, item in enumerate(written)
            if collect_names(item) & depends
        ]
        if not places:
            return True

        for other in uses[str(target.items[0]).lower()]:
            if len(other) != len(written) or any(
                write_text_of(other[index]) != write_text_of(written[index])
                for index in places
            ):
                return True
    return False


def is_around_nests(
    facts: ExportFacts, loop: Base, conditional: bool = False
) -> bool:
    """
    Tell whether a loop may be one that the host runs around nests, and not the
    outer loop of a nest.

    Either its body is more than one nest (a nest beside other statements
    or nests), or its body is one nest and its iterations may depend on each
    other (see ``_carries``). With ``conditional``, a nest also counts where
    it stands under the conditions of the body. Several nests under one
    guard still count separately, even when a call prevents the dependence
    check in ``_carries``.
    """
    question = (
        "around nests under conditions" if conditional else "around nests"
    )
    return facts.answers(
        question, (loop,), lambda: _is_around_nests(loop, conditional)
    )


def _is_around_nests(loop: Base, conditional: bool) -> bool:
    body = list_loop_body(loop)

    def count_nests(items: Iterable[Base]) -> int:
        count = 0
        for item in items:
            if kind_of(item) == DO_CONSTRUCT:
                count += 1
            elif conditional and kind_of(item) in {
                "If_Construct",
                "Block_Construct",
            }:
                count += count_nests(list_children(item))
        return count

    nests = count_nests(body)
    return nests > 0 and (len(body) > 1 or nests > 1 or _carries(loop))


def is_host_stated(loop: Base) -> bool:
    """
    Tell whether the body of a loop says of itself that it is host code.

    It does with ``!$fort host`` among its own statements.
    """
    return any(
        kind_of(item) == "Comment" and str(item).split() == _HOST_DIRECTIVE
        for item in list_children(loop)
    )


def _may_call_function(
    analysis: SourceEffects, routine: Routine, node: Base
) -> bool:
    """Tell whether a loop bound could call a function at this node."""
    scope = routine.scope
    match kind_of(node):
        case "Function_Reference":
            return True
        case "Part_Ref":
            # A typed external function also has a scalar binding.
            binding = analysis._find_binding(scope, get_reference_name(node))
            return binding is None or not binding.rank
        case "Structure_Constructor":
            # pick() parses like box().
            # Even a known type may share its name with a generic function.
            name = get_reference_name(node)
            return analysis.derived_types.resolve(scope, name) is None or bool(
                analysis._list_candidates(scope, name)
            )
        case _:
            return False


def write_runs_condition(
    analysis: SourceEffects, routine: Routine, nodes: Sequence[Base]
) -> str | None:
    """
    Write a condition under which any of the given counted loops runs at all.

    For ``do i = 1, n`` it is ``(n) >= (1)``, and the conditions of several
    loops are joined with ``.or.``. Returns None where there is no such
    condition to ask, and for a loop that always runs.

    Each loop has no stated step. The condition is asked before the first of
    them: a later loop's bounds can only have changed where an earlier loop
    ran. Bounds that read an array's values are not asked that early, since
    the values on the host may not be the newest. The directives of an
    OpenMP construct that holds nothing but such loops run no statement.
    """
    conditions: list[str] = []
    for loop in nodes:
        if kind_of(loop) == "Comment" and read_directive(loop) is not None:
            continue

        if kind_of(loop) != DO_CONSTRUCT:
            return None

        counter = find_do_counter(loop)
        if counter is None or counter.step is not None:
            return None

        for bound in counter.limits:
            inquired = collect_inquired_arguments(bound)

            # The list of a table's element that is asked for its size: no value
            # of an array is read for that.
            inquired |= {
                id(reference.items[0].items[0])
                for reference in walk(bound, Data_Ref)
                if id(reference) in inquired
                and kind_of(reference.items[0]) == "Part_Ref"
                and all(
                    kind_of(item) in {"Name", "Int_Literal_Constant"}
                    for item in list_children(reference.items[0].items[1])
                )
            }

            for name in walk(bound, Name):
                binding = analysis._find_binding(routine.scope, name)
                if (
                    binding is not None
                    and binding.rank
                    and id(name) not in inquired
                ):
                    return None

            # The loop itself must be the only call to a bound's function.
            if any(
                _may_call_function(analysis, routine, item)
                for item in walk(bound)
            ):
                return None

            # Nor are bounds that read an array component of an object.
            for reference in walk(bound, Data_Ref):
                if id(reference) in inquired:
                    continue

                try:
                    access = find_component_access(
                        analysis, routine.scope, reference
                    )
                except CompilationError:
                    # What it is is not known: an element of a component is one
                    # of an array.
                    if kind_of(reference.items[-1]) == "Part_Ref":
                        return None
                    continue

                if access is not None and access.binding.rank:
                    return None

        lower, upper = (
            write_text_of(counter.lower),
            write_text_of(counter.upper),
        )
        if lower.isdigit() and upper.isdigit() and int(upper) >= int(lower):
            # A loop that always runs: there is nothing to ask.
            return None

        conditions.append(f"({upper}) >= ({lower})")
    return " .or. ".join(dict.fromkeys(conditions)) or None


def _is_table(binding: Binding, dimension: int) -> bool:
    """
    Tell whether a dimension of an array has an extent that is a constant of the
    program.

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
                binding.declaring_scope.evaluate_constant(bound)
    except CompilationError:
        return False
    return True


def is_over_points(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    """
    Tell whether a loop works on the elements of arrays.

    It does when its variable is a subscript of an array somewhere in it. A loop
    that is none, such as one over the three directions that calls a routine for
    each, is a loop the host runs around what it calls. So is one whose
    variable:

    - only picks from tables (see ``_is_table``): the stages of a time step,
      each with its coefficients;
    - picks the section of an array that a routine is handed, such as one
      of several fields: the points are the called routine's;
    - picks the objects whose bound routines it calls, such as the frames
      that a step saves (see ``_is_bound_object``): it runs as often as the
      program made them;
    - picks the elements whose **Owned arrays** it uses, such as the levels
      ``phi(l)`` of ``phi(l)%arr(i, j)``: the points are those of the arrays.

    A loop that goes from part to part of an array (see ``is_over_parts``) is
    the host's whatever else its variable picks: a value kept for each part
    is no point.
    """
    return facts.answers(
        "over points", (loop,), lambda: _is_over_points(facts, routine, loop)
    )


def _is_over_points(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    analysis = facts.analysis
    variable = find_do_variable(loop)
    if is_over_parts(facts, routine, loop):
        return False

    for reference in walk(loop, Part_Ref):
        binding = (
            analysis._find_binding(routine.scope, reference.items[0])
            if kind_of(reference.items[0]) == "Name"
            else None
        )
        if (
            binding is None
            or not binding.rank
            or _is_bound_object(reference)
            or _is_owner(analysis, routine, reference)
        ):
            continue

        subscripts = list_subscripts_of(reference)
        if any(
            kind_of(item) == "Subscript_Triplet" for item in subscripts
        ) and is_handed(analysis, routine, reference):
            continue

        if any(
            str(name).lower() == variable and not _is_table(binding, dimension)
            for dimension, subscript in enumerate(subscripts)
            for name in walk(subscript, Name)
        ):
            return True
    return False


def _is_bound_object(reference: Base) -> bool:
    """
    Tell whether a reference names the object whose bound routine a call
    calls, and nothing else of it.

    ``frames(i)`` does in ``call frames(i) % save(u)`` and in
    ``call frames(i) % output % save(u)``.
    """
    node = reference
    while (above := find_parent_begun_by(node, "Data_Ref")) is not None:
        node = above
    return find_parent_begun_by(node, "Procedure_Designator") is not None


def _is_owner(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> bool:
    """
    Tell whether a reference selects the element that holds an **Owned array**,
    as ``phi(l)`` does in ``phi(l)%arr(i, j)``.
    """
    component = find_parent_begun_by(reference, "Data_Ref")
    if component is None:
        return False

    scope = find_source_scope(analysis, component, routine.scope)
    access = find_known_access(analysis, scope, component)
    return access is not None and is_owned_array(access.binding)


def is_over_parts(facts: ExportFacts, routine: Routine, loop: Base) -> bool:
    """
    Tell whether a loop goes from part to part of an array that the program
    hands on part by part.

    ``do s = 1, count`` around ``call advance(tracer(:, :, s))`` does, and so
    does one around nests that name ``tracer(i, j, s)`` and no other element of
    ``tracer``, in a routine that hands parts of ``tracer`` on (see
    ``find_fixed_sections``). The routines that are handed a part keep it on the
    device as the array they are given. So the host runs such a loop, and what
    stands in it binds the part of each iteration: a nest that took the loop in
    would bind the whole array, and the domain would forget the parts.
    """
    variable = find_do_variable(loop)
    if variable is None:
        return False
    return facts.answers(
        "over parts",
        (loop,),
        lambda: _is_over_parts(facts, routine, loop, variable),
    )


def _is_over_parts(
    facts: ExportFacts, routine: Routine, loop: Base, variable: str
) -> bool:
    analysis = facts.analysis

    def names_variable(node: Base) -> bool:
        return any(str(name).lower() == variable for name in walk(node, Name))

    found = False
    for reference in walk(loop, Part_Ref):
        binding = (
            analysis._find_binding(routine.scope, reference.items[0])
            if kind_of(reference.items[0]) == "Name"
            else None
        )
        if (
            binding is None
            or binding.rank < 2
            or kind_of(reference.items[1]) != SUBSCRIPTS
        ):
            continue

        subscripts = list_children(reference.items[1])
        if (
            kind_of(subscripts[0]) == "Subscript_Triplet"
            and kind_of(subscripts[-1]) != "Subscript_Triplet"
            and names_variable(subscripts[-1])
            and is_whole_part(analysis, routine.scope, binding, reference)
            and is_handed(analysis, routine, reference)
        ):
            found = True
            break

    if not found:
        body = tuple(list_loop_body(loop, comments=True))
        if any(
            kind_of(item) == DO_CONSTRUCT
            for node in body
            for item in walk(node)
        ):
            sections = find_fixed_sections(
                analysis, routine, body, find_handed_parts(facts, routine)
            )
            found = any(
                names_variable(list_children(references[0].items[1])[-1])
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
    """
    Tell whether a loop is one that the host runs while entries run in it, so
    that its statements are looked at.

    Such a loop works on no points, and a call in it comes to an entry (see
    ``find_launching_routines``). With ``nests``, in a selected routine, the
    nests of the loop are entries themselves (see ``is_around_nests``). Any
    other loop is one piece of host code: it gets its arrays once, around all
    its iterations, and no statement in it, or in what it calls, asks again.
    """
    if is_over_points(facts, routine, loop):
        return False
    return (
        nests
        and (
            is_around_nests(facts, loop)
            or is_over_parts_of_nests(facts, routine, loop)
        )
        or any(name in launching for name in list_callees(facts, routine, loop))
    )


def is_over_parts_of_nests(
    facts: ExportFacts, routine: Routine, loop: Base
) -> bool:
    """
    Tell whether a loop goes from part to part of an array (see
    ``is_over_parts``) around loops.
    """
    return is_over_parts(facts, routine, loop) and any(
        kind_of(item) == DO_CONSTRUCT for item in walk(loop) if item is not loop
    )
