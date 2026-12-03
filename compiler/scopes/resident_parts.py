"""Parts of arrays that the program hands on as arrays, and nests that use one part only.

``call advance(scalar(:, :, :, sc))`` hands one field of several on as an
array of its own. The procedures that are handed a part keep it on the device
as the array they are given, so an entry whose nests use one part binds that
part, under a name that stands for it while the nests are exported.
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
from compiler.frontend.syntax import ancestors, children_of, kind_of
from compiler.scopes.numerical import NUMERIC_TYPES
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_syntax import (
    GENERATED,
    PLAIN,
    SUBSCRIPTS,
    assigned_scalars,
    other_names,
    spelling_of,
    subscripts_of,
    text_of,
)
from compiler.scopes.resident_tree_edits import TreeEdits, with_replaced

# The name that stands for a part of an array while nests are exported, before its number.
PART_NAME = GENERATED + "part_"


def whole_part(
    analysis: SourceEffects,
    scope: Scope,
    binding: Binding | None,
    reference: Base,
) -> bool:
    """Whether a section is a part of an array that stands in memory as an array of its own.

    All of the leading dimensions and one index in each of the others, of an
    array that is contiguous itself: one field of several, or one plane. A
    procedure is handed such a part as it is handed an array, with no copy
    made where the call stands. All of every dimension (``a(:,:,:)``) is the
    array, contiguous or not. An index is one value: ``a(:, :, cells)`` with
    an array ``cells`` of the scope is a copy of the planes it names.
    """
    if binding is None or not binding.rank:
        return False
    subscripts = subscripts_of(reference)
    whole = [
        kind_of(item) == "Subscript_Triplet"
        and all(part is None for part in item.items)
        for item in subscripts
    ]
    if all(whole):
        return True
    if not binding.contiguous:
        return False
    leading = whole.index(False) if False in whole else len(whole)
    return (
        leading > 0
        and not any(whole[leading:])
        and all(
            one_index(analysis, scope, item) for item in subscripts[leading:]
        )
    )


def one_index(analysis: SourceEffects, scope: Scope, subscript: Base) -> bool:
    """Whether a subscript is one index: no section, array constructor or array named whole stands in it."""
    for node in walk(subscript):
        kind = kind_of(node)
        if kind in {"Subscript_Triplet", "Array_Constructor"}:
            return False
        if (
            kind == "Name"
            and not (
                kind_of(node.parent) == "Part_Ref"
                and node.parent.items[0] is node
            )
            and (binding := analysis._binding(scope, node)) is not None
            and binding.rank
        ):
            return False
    return True


def is_handed(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> bool:
    """Whether a reference stands as an actual argument of a CALL statement or of a function."""
    above = reference.parent
    if kind_of(above) == "Actual_Arg_Spec":
        above = above.parent
    if kind_of(above) in {"Actual_Arg_Spec_List", "Call_Stmt"}:
        return True
    if kind_of(above) == "Section_Subscript_List":
        above = above.parent
    # A function of the sources is written like an element of an array.
    return (
        kind_of(above) == "Part_Ref"
        and above.items[0] is not reference
        and kind_of(above.items[0]) == "Name"
        and analysis._binding(routine.scope, above.items[0]) is None
    )


def handed_parts(facts: ExportFacts, routine: Routine) -> set[str]:
    """The arrays of which a procedure, or one that contains it or that it contains, hands parts on as arrays.

    ``call advance(scalar(:, :, :, sc))`` hands one field of several on as an
    array of its own: all of every dimension but the last, and one index
    there. So does a function that is given such a part. Each array comes as
    its resource. Looked at are all the procedures that can name the same
    arrays as ``routine`` does: the module procedure it belongs to and what
    that contains.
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
            parts = children_of(value.items[1])
            if kind_of(parts[-1]) == "Subscript_Triplet" or not all(
                kind_of(part) == "Subscript_Triplet" for part in parts[:-1]
            ):
                continue
            binding = analysis._binding(owner.scope, value.items[0])
            if (
                binding is not None
                and len(parts) == binding.rank
                and whole_part(analysis, owner.scope, binding, value)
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
    """Whether an integer expression has one value for as long as nests run.

    It is made of integer constants, of integer scalars that are none of
    ``assigned``, and of the bounds and sizes of arrays in one dimension.
    """
    kind = kind_of(node)
    if kind == "Name":
        scalar = analysis._binding(routine.scope, node)
        return (
            str(node).lower() not in assigned
            and scalar is not None
            and not scalar.rank
            and scalar.dtype == "integer"
        )
    if kind == "Intrinsic_Function_Reference":
        return _inquired(analysis, routine, node) is not None
    if kind not in PLAIN:
        return False
    return all(
        _stays(analysis, routine, item, assigned)
        for item in getattr(node, "items", ())
    )


def _inquired(
    analysis: SourceEffects, routine: Routine, node: Base
) -> tuple[Base, int] | None:
    """The array and the dimension of ``lbound(a, n)``, ``ubound(a, n)`` or ``size(a, n)``; None for anything else."""
    arguments = (
        children_of(node.items[1])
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
    binding = analysis._binding(routine.scope, arguments[0])
    dimension = int(str(arguments[1].items[0]))
    if binding is None or not 1 <= dimension <= binding.rank:
        return None
    return arguments[0], dimension


def fixed_sections(
    analysis: SourceEffects,
    routine: Routine,
    nodes: Sequence[Base],
    handed: Collection[str],
    taken: Collection[str] = (),
) -> dict[str, list[Base]]:
    """References to the arrays of which nests use one part only, where the program hands their parts on as arrays.

    ``scalar_adv(i, j, k, sc)``, in nests that do not change ``sc``, names
    elements of ``scalar_adv(:, :, :, sc)``. Where the procedure, or one that
    contains it or that it contains, passes parts of that form to procedures
    (``handed``), they keep each on the device as the array they are given,
    and an entry that bound all of ``scalar_adv`` would have the domain
    forget what they keep. So the entry binds the part, where every mention
    of the array in ``nodes`` is an element of it: all end in the same last
    subscript, which has one value while the nests run (see ``_stays``,
    without the scalars that the nests assign or pass to a subroutine). The
    nests may also ask for the array's bounds and sizes: those of the part's
    dimensions are the part's, and those of the last dimension only say
    which part it is. The array is one whose parts stand in memory as arrays
    (allocatable, contiguous or of explicit shape), numeric, always there
    when it is named, and none of ``taken``. Returns by array resource the
    references, the elements first and then the names under which the
    bounds of the part are asked for.
    """
    if not handed:
        return {}
    assigned = assigned_scalars(nodes, passed=True)
    found: dict[str, list[Base]] = {}
    # The names in questions about a dimension of the part, and about the last dimension.
    asked: dict[str, list[Base]] = {}
    which: dict[str, list[Base]] = {}
    refused: set[str] = set(taken)
    own = routine.qualified + "::"
    for node in nodes:
        others = other_names(node)
        for name in walk(node, Name):
            binding = (
                analysis._binding(routine.scope, name)
                if id(name) not in others
                else None
            )
            if binding is None or not binding.rank:
                continue
            root, reference = binding.root, name.parent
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
                    "volatile",
                    "asynchronous",
                    "value",
                }
                or not binding.contiguous
                # Working storage of the procedure itself is each call's own.
                or (
                    root.startswith(own)
                    and not binding.attributes
                    & {"save", "allocatable", "target"}
                )
            ):
                refused.add(root)
                continue
            question = getattr(reference, "parent", None)
            inquired = (
                _inquired(analysis, routine, question)
                if kind_of(question) == "Intrinsic_Function_Reference"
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
                children_of(subscripts)
                if kind_of(subscripts) == SUBSCRIPTS
                else ()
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
            children_of(reference.items[1])[-1] for reference in references
        ]
        # One part of each array: all its references end in the same subscript, and what the nests ask
        # about the last dimension, they ask there.
        if (
            root in refused
            or len({spelling_of(tail) for tail in tails}) != 1
            or not all(
                any(
                    above is tail for tail in tails for above in ancestors(name)
                )
                for name in which.get(root, ())
            )
        ):
            continue
        sections[root] = references + asked.get(root, [])
    return sections


def as_sections(
    edits: TreeEdits,
    analysis: SourceEffects,
    routine: Routine,
    parts: Mapping[str, Sequence[Base]],
) -> dict[str, PartRecord]:
    """Name an array of one dimension less in place of each of the ``parts`` in the parse tree, through ``edits``.

    ``parts`` holds, by array, the elements and then the names under which
    the nests ask for the bounds of the part (see ``fixed_sections``).
    Returns by the resource of each such array what it stands for: the
    ``array`` as the nests name it and its ``resource``, the ``subscript`` of
    the part, and whether the array is ``allocatable``. The arrays are the
    procedure's for as long as they stand in the tree: an entry exported
    meanwhile binds them like any array that outlives a call.
    """
    sections: dict[str, PartRecord] = {}
    # A subscript may ask for the bounds of another of the arrays: each is read as the source writes it.
    subscripts_written = {
        root: text_of(children_of(references[0].items[1])[-1])
        for root, references in parts.items()
    }
    for number, (root, references) in enumerate(sorted(parts.items()), 1):
        name = f"{PART_NAME}{number}"
        binding = analysis._binding(routine.scope, references[0].items[0])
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
                asking, new = reference.parent, Name(name)
                new.parent = asking
                edits.set_items(
                    asking, with_replaced(asking.items, reference, new)
                )
                continue
            subscripts = reference.items[1]
            if binding.rank == 2:
                rest = children_of(subscripts)[0]
            else:
                rest = copy(subscripts)
                rest.items = tuple(children_of(subscripts)[:-1])
            new = Name(name)
            new.parent = reference
            edits.set_items(reference, (new, rest))
    return sections
