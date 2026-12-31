"""
Parts of arrays that the program hands on as arrays, and nests that use one part
only.

``call advance(scalar(:, :, :, sc))`` hands one field of several on as an array
of its own. The routines that are handed a part keep it on the device as the
array they are given, so an entry whose nests use one part binds that part,
under a name that stands for it while the nests are exported.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import copy

from fparser.two.Fortran2003 import Name, Part_Ref
from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import (
    Binding,
    PartRecord,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    find_parent_begun_by,
    find_parent_of_kind,
    find_parent_past,
    get_parent,
    kind_of,
    list_children,
    walk_ancestors,
)
from compiler.scopes.numerical import NUMERIC_TYPES
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_tree_edits import TreeEdits, replace_part
from compiler.source_analysis.syntax_queries import (
    GENERATED,
    PLAIN,
    SUBSCRIPTS,
    collect_assigned_scalars,
    is_whole_axis,
    list_named_arrays,
    list_subscripts_of,
    normalize_text_of,
    write_text_of,
)

# The name that stands for a part of an array while nests are exported, before
# its number.
PART_NAME = GENERATED + "part_"


def is_whole_part(
    analysis: SourceEffects,
    scope: Scope,
    binding: Binding | None,
    reference: Base,
) -> bool:
    """
    Tell whether a section is a part of an array that stands in memory as an
    array of its own.

    All of the leading dimensions and one index in each of the others, of an
    array that is contiguous itself: one field of several, or one plane, such as
    ``a(:, :, k)``. A routine is handed such a part as it is handed an array,
    with no copy made where the call stands. All of every dimension
    (``a(:,:,:)``) is the array, contiguous or not. An index is one value:
    ``a(:, :, cells)`` with an array ``cells`` of the scope is a copy of the
    planes it names.
    """
    if binding is None or not binding.rank:
        return False

    subscripts = list_subscripts_of(reference)

    # For each dimension, whether the section takes all of it.
    whole = [is_whole_axis(item) for item in subscripts]
    if all(whole):
        return True

    if not binding.contiguous:
        return False

    leading = whole.index(False) if False in whole else len(whole)
    return (
        leading > 0
        and not any(whole[leading:])
        and all(
            is_one_index(analysis, scope, item) for item in subscripts[leading:]
        )
    )


def is_one_index(
    analysis: SourceEffects, scope: Scope, subscript: Base
) -> bool:
    """
    Tell whether a subscript is one index.

    No section, array constructor or array named whole stands in it: ``k``
    and ``cells(k)`` are one index, ``1:n``, ``[1, 2]`` and an array
    ``cells`` are not.
    """
    for node in walk(subscript):
        kind = kind_of(node)
        if kind in {"Subscript_Triplet", "Array_Constructor"}:
            return False

        if (
            kind == "Name"
            and find_parent_begun_by(node, "Part_Ref") is None
            and (binding := analysis._find_binding(scope, node)) is not None
            and binding.rank
        ):
            return False
    return True


def is_handed(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> bool:
    """
    Tell whether a reference stands as an actual argument of a CALL statement or
    of a function.
    """
    above = find_parent_past(reference, {"Actual_Arg_Spec"})

    if kind_of(above) in {"Actual_Arg_Spec_List", "Call_Stmt"}:
        return True

    if above is not None and kind_of(above) == "Section_Subscript_List":
        above = find_parent_of_kind(above, "Part_Ref")

    # A function of the sources is written like an element of an array.
    return (
        above is not None
        and kind_of(above) == "Part_Ref"
        and above.items[0] is not reference
        and kind_of(above.items[0]) == "Name"
        and analysis._find_binding(routine.scope, above.items[0]) is None
    )


def find_handed_parts(facts: ExportFacts, routine: Routine) -> set[str]:
    """
    Find the arrays of which a routine hands parts on as arrays.

    ``call advance(scalar(:, :, :, sc))`` hands one field of several on as an
    array of its own: all of every dimension but the last, and one index there.
    So does a function that is given such a part. Each array comes as its
    resource. Looked at are all the routines that can name the same arrays as
    ``routine`` does: the module routine it belongs to and what that contains.
    """
    analysis, known = facts.analysis, facts.handed_parts
    top = routine.qualified
    while (
        top.rsplit("::", 1)[0] in analysis.routines
        or top.rsplit("::", 1)[0] in analysis.numerical_helpers
    ):
        top = top.rsplit("::", 1)[0]

    if top in known:
        return known[top]

    found: set[str] = set()
    for name, owner in {
        **analysis.numerical_helpers,
        **analysis.routines,
    }.items():
        if (
            name != top and not name.startswith(top + "::")
        ) or owner.execution is None:
            continue

        for value in walk(owner.execution, Part_Ref):
            if (
                kind_of(value.items[0]) != "Name"
                or kind_of(value.items[1]) != SUBSCRIPTS
            ):
                continue

            parts = list_children(value.items[1])
            if kind_of(parts[-1]) == "Subscript_Triplet" or not all(
                kind_of(part) == "Subscript_Triplet" for part in parts[:-1]
            ):
                continue

            binding = analysis._find_binding(owner.scope, value.items[0])
            if (
                binding is not None
                and len(parts) == binding.rank
                and is_whole_part(analysis, owner.scope, binding, value)
                and is_handed(analysis, owner, value)
            ):
                found.add(binding.root)

    known[top] = found
    return found


def _stays(
    analysis: SourceEffects,
    routine: Routine,
    node: object,
    assigned: Collection[str | None],
) -> bool:
    """
    Tell whether an integer expression has one value for as long as nests run.

    It is made of integer constants, of integer scalars that are none of
    ``assigned``, and of the bounds and sizes of arrays in one dimension.
    """
    kind = kind_of(node)
    if isinstance(node, Base) and kind == "Name":
        scalar = analysis._find_binding(routine.scope, node)
        return (
            str(node).lower() not in assigned
            and scalar is not None
            and not scalar.rank
            and scalar.dtype == "integer"
        )

    if isinstance(node, Base) and kind == "Intrinsic_Function_Reference":
        return _read_inquiry(analysis, routine, node) is not None

    if kind not in PLAIN:
        return False
    return all(
        _stays(analysis, routine, item, assigned)
        for item in getattr(node, "items", ())
    )


def _read_inquiry(
    analysis: SourceEffects, routine: Routine, node: Base
) -> tuple[Base, int] | None:
    """
    Read the array and the dimension that a call of an intrinsic function asks
    about.

    For ``lbound(a, n)``, ``ubound(a, n)`` or ``size(a, n)`` with a literal
    ``n``, returns the name ``a`` as it stands there and the number ``n``.
    Returns None for anything else.
    """
    arguments = (
        list_children(node.items[1])
        if kind_of(node.items[1]) == "Actual_Arg_Spec_List"
        else ()
    )
    if (
        str(node.items[0]).lower() not in {"lbound", "ubound", "size"}
        or len(arguments) != 2
        or kind_of(arguments[0]) != "Name"
        or kind_of(arguments[1]) != "Int_Literal_Constant"
    ):
        return None

    binding = analysis._find_binding(routine.scope, arguments[0])
    dimension = int(str(arguments[1].items[0]))
    if binding is None or not 1 <= dimension <= binding.rank:
        return None
    return arguments[0], dimension


def find_fixed_sections(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    handed: Collection[str],
    taken: Collection[str] = (),
) -> dict[str, list[Base]]:
    """
    Find the references to the arrays of which nests use one part only.

    They are found where the program hands the parts of such an array on as
    arrays. ``scalar_adv(i, j, k, sc)``, in nests that do not change ``sc``,
    names elements of ``scalar_adv(:, :, :, sc)``. Where the routine, or one
    that contains it or that it contains, passes parts of that form to routines
    (``handed``), they keep each on the device as the array they are given, and
    an entry that bound all of ``scalar_adv`` would have the domain forget what
    they keep.

    So the entry binds the part, where every mention of the array in
    ``nodes`` is an element of it: all end in the same last subscript, which
    has one value while the nests run (see ``_stays``, without the scalars
    that the nests assign or pass to a subroutine). The nests may also ask
    for the array's bounds and sizes: those of the part's dimensions are the
    part's, and those of the last dimension only say which part it is. The
    array is one whose parts stand in memory as arrays (allocatable,
    contiguous or of explicit shape), numeric, always there when it is named,
    and none of ``taken``.

    Returns by array resource the references, the elements first and then
    the names under which the bounds of the part are asked for.
    """
    if not handed:
        return {}

    assigned = collect_assigned_scalars(nodes, passed=True)

    # The elements of each array that the nests name, by array resource.
    found: dict[str, list[Base]] = {}

    # The names in questions about a dimension of the part.
    asked: dict[str, list[Base]] = {}

    # The names in questions about the last dimension.
    which: dict[str, list[Base]] = {}

    # The arrays of which an entry binds no part, those of ``taken`` among them.
    refused: set[str] = set(taken)

    own = routine.qualified + "::"
    for node in nodes:
        for name, binding in list_named_arrays(analysis, routine, node):
            root, reference = binding.root, get_parent(name)
            if (
                root not in handed
                or binding.rank < 2
                or len(binding.shape_nodes) != binding.rank
                or (binding.dtype, binding.kind) not in NUMERIC_TYPES
                or hasattr(binding, "component_object")
                or binding.attributes
                & {
                    "pointer",
                    "optional",
                    "parameter",
                    "asynchronous",
                    "value",
                }
                or not binding.contiguous
                # Working storage of the routine itself is each call's own.
                or (
                    root.startswith(own)
                    and not binding.attributes
                    & {"save", "allocatable", "target"}
                )
            ):
                refused.add(root)
                continue

            question = find_parent_of_kind(
                reference, "Intrinsic_Function_Reference"
            )
            inquired = (
                _read_inquiry(analysis, routine, question)
                if question is not None
                else None
            )
            if inquired is not None and inquired[0] is name:
                (which if inquired[1] == binding.rank else asked).setdefault(
                    root, []
                ).append(name)
                continue

            subscripts = (
                reference.items[1]
                if kind_of(reference) == "Part_Ref"
                and reference.items[0] is name
                else None
            )
            parts = (
                list_children(subscripts)
                if kind_of(subscripts) == SUBSCRIPTS
                else []
            )
            if len(parts) != binding.rank or not _stays(
                analysis, routine, parts[-1], assigned
            ):
                refused.add(root)
                continue

            found.setdefault(root, []).append(reference)

    sections: dict[str, list[Base]] = {}
    for root, references in found.items():
        tails = [
            list_children(reference.items[1])[-1] for reference in references
        ]

        # One part of each array: all its references end in the same subscript,
        # and what the nests ask about the last dimension, they ask there.
        if (
            root in refused
            or len({normalize_text_of(tail) for tail in tails}) != 1
            or not all(
                any(
                    above is tail
                    for tail in tails
                    for above in walk_ancestors(name)
                )
                for name in which.get(root, ())
            )
        ):
            continue

        sections[root] = references + asked.get(root, [])
    return sections


def rewrite_as_sections(
    edits: TreeEdits,
    analysis: SourceEffects,
    routine: Routine,
    parts: Mapping[str, Sequence[Base]],
) -> dict[str, PartRecord]:
    """
    Name an array of one dimension less in place of each of the ``parts`` in the
    parse tree, through ``edits``.

    ``scalar_adv(i, j, k, sc)`` becomes ``fort_part_1(i, j, k)``.

    ``parts`` holds, by array, the elements and then the names under which the
    nests ask for the bounds of the part (see ``find_fixed_sections``). Returns
    by the resource of each such array what it stands for: the ``array`` as the
    nests name it and its ``resource``, the ``subscript`` of the part, and
    whether the array is ``allocatable``. The arrays are the routine's for as
    long as they stand in the tree: an entry exported meanwhile binds them like
    any array that outlives a call.
    """
    sections: dict[str, PartRecord] = {}

    # A subscript may ask for the bounds of another of the arrays: each is read
    # as the source writes it.
    subscripts_written = {
        root: write_text_of(list_children(references[0].items[1])[-1])
        for root, references in parts.items()
    }

    for number, (root, references) in enumerate(sorted(parts.items()), 1):
        name = f"{PART_NAME}{number}"
        binding = analysis._find_binding(routine.scope, references[0].items[0])

        # ``find_fixed_sections`` found each array by its binding.
        assert binding is not None
        edits.bind(
            Binding(
                name,
                routine.qualified + "::" + name,
                binding.dtype,
                binding.kind,
                binding.rank - 1,
                binding.intent,
                frozenset({"save"}),
                binding.lower_bounds[:-1],
                binding.lower_bound_nodes[:-1],
                binding.shape_nodes[:-1],
                binding.declaring_scope,
            )
        )
        sections[routine.qualified + "::" + name] = {
            "array": str(references[0].items[0]),
            "resource": root,
            "allocatable": "allocatable" in binding.attributes,
            "subscript": subscripts_written[root],
        }
        for reference in references:
            if kind_of(reference) == "Name":
                # The array in a question about a dimension of the part.
                asking, new = get_parent(reference), Name(name)
                new.parent = asking
                edits.set_items(
                    asking, replace_part(asking.items, reference, new)
                )
                continue

            subscripts = reference.items[1]
            if binding.rank == 2:
                rest = list_children(subscripts)[0]
            else:
                rest = copy(subscripts)
                rest.items = tuple(list_children(subscripts)[:-1])

            new = Name(name)
            new.parent = reference
            edits.set_items(reference, (new, rest))
    return sections
