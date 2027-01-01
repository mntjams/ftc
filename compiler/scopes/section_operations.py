"""
Pointwise full-section assignments inside original independent loops.

Only full (:) axes are expanded here. Nontrivial slices and overlapping RHS
snapshots keep their own native boundary. The result is numerical syntax, not
source-effect authority; effects still come from the original assignment.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy

from fparser.common.readfortran import FortranStringReader
from fparser.two import Fortran2003 as F
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, list_children, parse_alone
from compiler.ir import CompilationError
from compiler.scopes.helper_closure import collect_helper_closure
from compiler.scopes.numerical import ARRAY_INQUIRIES, GUARD_KIND
from compiler.source_analysis.associations import (
    Scopes,
)
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    SourceEffects,
)
from compiler.source_analysis.statement_effects import (
    read_call_kind,
)
from compiler.source_analysis.syntax_queries import (
    Reachable,
    collect_inquired_arguments,
    is_dummy_resource,
    is_whole_axis,
    list_subscripts_of,
    may_share_storage,
    read_storage_family,
)

# The most index variables the whole-array sections of one entry may need.
_SECTION_VARIABLES = 32

# How they are named: the prefix, and then a number from 1.
_INDEX_PREFIX = "fort_section_index_"

# The intrinsic functions that give each element of a section the value they
# give the element.
_ELEMENTAL = frozenset(
    {
        "abs",
        "min",
        "max",
        "sqrt",
        "exp",
        "log",
        "sin",
        "cos",
        "acos",
        "real",
        "int",
    }
)


def _reads_in_subscript(
    analysis: SourceEffects,
    routine: Routine,
    assignment: Base,
    output: Binding,
    scopes: Scopes,
) -> bool:
    """
    Tell whether a subscript of an assignment reads the array ``output``.

    It may read it itself, as ``k(1, 1)`` does in ``k(:, k(1, 1)) = 2``, or
    through a helper.
    """
    subscripts = [
        subscript
        for reference in walk(assignment, F.Part_Ref)
        for subscript in list_subscripts_of(reference)
    ]
    helpers = collect_helper_closure(analysis, routine, subscripts, scopes)
    return any(
        id(name) not in inquired
        # A dummy argument of a helper may have the name of the array.
        and (owner is routine or str(name).lower() not in owner.arguments)
        and (binding := analysis._find_binding(owner.scope, name)) is not None
        and binding.root == output.root
        for owner, body in (
            (routine, subscripts),
            *((helper, [helper.execution]) for helper in helpers.values()),
        )
        for inquired in (collect_inquired_arguments(body),)
        for name in walk(body, F.Name)
    )


def _find_shared_read(
    analysis: SourceEffects, routine: Routine, assignment: Base, output: Binding
) -> str | None:
    """
    Find a variable of an assignment that may share storage with ``output``.

    ``t`` may be an element of ``u`` in ``u(:, j) = u(:, j) * t`` where both
    are TARGET. The assignment reads it before it changes ``u``, and its loops
    read it again afterwards. ``repeated_reads`` finds the same for the loops
    that preparation writes.
    """
    inquired = collect_inquired_arguments([assignment])
    family = read_storage_family(output.dtype)
    for name in walk(assignment, F.Name):
        binding = analysis._find_binding(routine.scope, name)
        if binding is None or id(name) in inquired:
            continue

        # An element that is one value for the Entry is a scalar by now.
        read = binding.element_of or binding
        if (
            read.root != output.root
            and read_storage_family(read.dtype) in {family, None}
            and may_share_storage(
                _read_reachable(routine, read),
                _read_reachable(routine, output),
            )
        ):
            return str(name) if read is binding else read.name
    return None


def _read_reachable(routine: Routine, binding: Binding) -> Reachable:
    """Read how another name can stand for a variable in a routine."""
    return Reachable(
        is_target="target" in binding.attributes,
        is_dummy=is_dummy_resource(binding.root),
        outlives_call="save" in binding.attributes
        or not binding.root.startswith(routine.qualified + "::"),
    )


def expand_full_sections(
    analysis: SourceEffects,
    routine: Routine,
    node: Base,
    variables: list[str],
    guards: list[str],
    scopes: Scopes,
) -> Base | None:
    """
    Rewrite an assignment to whole sections of an array as loops over its
    elements.

    ``node`` is the assignment. Returns the DO construct, or None where the
    target is no array or has no section. The names of the new loop variables
    are added to ``variables``, and to ``guards`` the conditions in Fortran
    under which the sections conform. ``scopes`` are those of ``routine``.

    Raises where a section is not a whole axis (``:``), where the right side
    reads the target through other subscripts than the left side writes,
    where it holds anything but scalars, sections with as many whole axes as
    the target's and elemental intrinsics, and where the entry would need
    more than ``_SECTION_VARIABLES`` loop variables.
    Raises too where a subscript reads the target, and where the assignment
    names a variable that may share its storage: the assignment reads both
    before it assigns an element, and the loops would read them again.

    For ``a(:, j) = 2 * a(:, j)``:

        DO fort_section_index_1 = LBOUND(a, 1), UBOUND(a, 1)
          a(fort_section_index_1, j) = 2 * a(fort_section_index_1, j)
        END DO

    A section ``b(:, j)`` of another array is read at
    ``b(LBOUND(b, 1) + (fort_section_index_1 - LBOUND(a, 1)), j)``, with the
    guard ``size(b,1,kind=c_int64_t) == size(a,1,kind=c_int64_t)``.
    """
    target, _, value = node.items
    if kind_of(target) not in {"Name", "Part_Ref"}:
        return None

    base = target.items[0] if kind_of(target) == "Part_Ref" else target
    output = analysis._find_binding(routine.scope, base)
    if output is None or not output.rank:
        return None

    indices = (
        tuple(list_children(target.items[1]))
        if kind_of(target) == "Part_Ref"
        else (None,) * output.rank
    )
    axes = tuple(
        axis
        for axis, index in enumerate(indices, 1)
        if index is None or kind_of(index) == "Subscript_Triplet"
    )
    if not axes:
        return None

    if len(indices) != output.rank or any(
        index is not None
        and kind_of(index) == "Subscript_Triplet"
        and not is_whole_axis(index)
        for index in indices
    ):
        raise CompilationError(
            "nested array operation requires full section axes"
        )

    if _reads_in_subscript(analysis, routine, node, output, scopes):
        raise CompilationError(
            f"nested array operation reads {base} in a subscript while assigning to it"
        )

    shared = _find_shared_read(analysis, routine, node, output)
    if shared is not None:
        raise CompilationError(
            f"nested array operation reads {shared}, which may share storage with {base}"
        )

    iterators: list[str] = []
    for _axis in axes:
        name = _INDEX_PREFIX + str(len(variables) + 1)
        if analysis._find_binding(
            routine.scope, name
        ) or analysis._list_candidates(routine.scope, name):
            raise CompilationError(
                "nested array operation iterator conflicts with original source"
            )

        variables.append(name)
        iterators.append(name)
        if len(variables) > _SECTION_VARIABLES:
            raise CompilationError("nested section iterator budget exhausted")

    def make_signature(items: Iterable[Base | None]) -> tuple[str, ...]:
        """Write each subscript in lower case, and a whole axis as ``:``."""
        return tuple(
            ":" if item is None or is_whole_axis(item) else str(item).lower()
            for item in items
        )

    def build_element(
        reference: Base, binding: Binding, *, writing: bool = False
    ) -> Base:
        """
        Build the reference to one element of an array for a reference to it.

        A subscript that is a whole axis becomes the loop variable of that
        axis, moved to the bounds of the array where it is not the target's
        axis; any other subscript stays. With ``writing`` the reference is
        the target of the assignment.
        """
        own = (
            tuple(list_children(reference.items[1]))
            if kind_of(reference) == "Part_Ref"
            else (None,) * binding.rank
        )
        if len(own) != binding.rank:
            raise CompilationError(
                "nested array operation subscript rank is inconsistent"
            )

        section_axes = tuple(
            axis
            for axis, index in enumerate(own, 1)
            if index is None or kind_of(index) == "Subscript_Triplet"
        )
        if any(
            index is not None
            and kind_of(index) == "Subscript_Triplet"
            and not is_whole_axis(index)
            for index in own
        ):
            raise CompilationError(
                "nested array operation requires full section axes"
            )

        if (
            not writing
            and binding.root == output.root
            and make_signature(own) != make_signature(indices)
        ):
            raise CompilationError(
                "nested array operation requires a snapshot for a different output section"
            )

        if section_axes and len(section_axes) != len(axes):
            raise CompilationError(
                "nested array expression ranks do not conform"
            )

        names = iter(iterators)
        dimensions = iter(axes)
        coordinates: list[str] = []
        name = (
            str(reference.items[0])
            if kind_of(reference) == "Part_Ref"
            else str(reference)
        )
        for axis, index in enumerate(own, 1):
            if axis not in section_axes:
                coordinates.append(str(index))
                continue

            iterator, output_axis = next(names), next(dimensions)
            if binding.root == output.root and axis == output_axis:
                coordinate = iterator
            else:
                coordinate = f"lbound({name},{axis})+({iterator}-lbound({base},{output_axis}))"
                guards.append(
                    f"size({name},{axis},kind={GUARD_KIND}) == size({base},{output_axis},kind={GUARD_KIND})"
                )
            coordinates.append(coordinate)
        return parse_alone(F.Part_Ref, name + "(" + ",".join(coordinates) + ")")

    def rewrite_expression(item: object) -> object:
        """Copy an expression with each array in it replaced by its element."""
        if not isinstance(item, Base):
            return item

        kind = kind_of(item)
        if kind in {"Structure_Constructor", "Data_Ref"} or (
            read_call_kind(item, scopes) is not None
        ):
            raise CompilationError(
                "nested array expression requires simple numeric operands"
            )

        if kind in {"Name", "Part_Ref"}:
            name = item.items[0] if kind == "Part_Ref" else item
            binding = analysis._find_binding(routine.scope, name)
            if binding is None:
                raise CompilationError(
                    "nested array expression requires resolved scalar operands"
                )
            return build_element(item, binding) if binding.rank else item

        if kind == "Actual_Arg_Spec":
            result = copy(item)
            result.items = (item.items[0], rewrite_expression(item.items[1]))
            return result

        if kind == "Intrinsic_Function_Reference":
            name = str(item.items[0]).lower()
            if analysis._find_binding(
                routine.scope, name
            ) or analysis._list_candidates(routine.scope, name):
                raise CompilationError(
                    "nested array expression intrinsic is shadowed"
                )

            if name in ARRAY_INQUIRIES:
                # Descriptor inquiries are scalar original inputs.
                return item

            if name not in _ELEMENTAL:
                raise CompilationError(
                    "nested array expression requires a proved elemental intrinsic"
                )

            result = copy(item)
            result.items = (item.items[0], rewrite_expression(item.items[1]))
            return result

        result = copy(item)
        if hasattr(item, "items"):
            result.items = tuple(
                rewrite_expression(child) for child in item.items
            )
        return result

    assignment = (
        str(build_element(target, output, writing=True))
        + " = "
        + str(rewrite_expression(value))
    )
    body = [
        f"do {iterator}=lbound({base},{axis}),ubound({base},{axis})"
        for axis, iterator in reversed(tuple(zip(axes, iterators, strict=True)))
    ]
    body += [assignment, *("enddo" for _ in axes)]
    return parse_alone(
        F.Block_Nonlabel_Do_Construct,
        FortranStringReader("\n".join(body) + "\n"),
    )
