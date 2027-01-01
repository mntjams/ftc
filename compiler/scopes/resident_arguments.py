"""
What an **Actual argument** hands an array **Dummy argument**: the array itself
where it stands in memory, or a copy.

A dummy array that is CONTIGUOUS, of explicit shape or of assumed size takes an
array that is not known to be contiguous through a copy, and any dummy array a
vector subscript or an **Element field** such as ``points%x``. Entries keep what
they are handed: an array that stands in place is the routine's business, and a
copy ends with the call.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of, list_reference_parts
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_parts import is_one_index
from compiler.scopes.resident_references import (
    find_named_array,
    read_component_reference,
)
from compiler.source_analysis.associate_names import (
    StandIn,
    find_leading_name,
    follow_name,
    follow_selectors,
)
from compiler.source_analysis.component_bindings import (
    Member,
    find_member,
    find_source_scope,
)
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    SourceEffects,
)
from compiler.source_analysis.statement_effects import read_called_name
from compiler.source_analysis.syntax_queries import (
    is_whole_axis,
    list_subscripts_of,
    write_text_of,
)
from compiler.source_analysis.value_types import OperandRank, ValueTypes

# What names a variable, or a part of one.
_VARIABLES = frozenset({"Data_Ref", "Name", "Part_Ref"})

# Stands for one that is not known.
# It takes what is not contiguous through a copy, as one of explicit shape does.
UNKNOWN_DUMMY = Binding(
    "", "", "", None, 1, attributes=frozenset({"contiguous"})
)


class HandedCopy(NamedTuple):
    """
    An array that an **Actual argument** hands over through a copy, whole or as
    a ``section`` of it, with the rank of what it hands over.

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


def _takes_sections(dummy: Binding) -> bool:
    """
    Tell whether a dummy argument takes an array section where it stands.

    It does when it is of assumed shape, such as ``real :: a(:, :)``, and need
    not be contiguous: it is not declared CONTIGUOUS, POINTER or ALLOCATABLE.
    """
    return (
        bool(dummy.rank)
        and not dummy.attributes & {"contiguous", "pointer", "allocatable"}
        and all(
            kind_of(axis) == "Assumed_Shape_Spec" for axis in dummy.shape_nodes
        )
    )


def takes_descriptor(dummy: Binding) -> bool:
    """Tell whether a dummy argument is the caller's pointer or allocation."""
    return bool(dummy.attributes & {"pointer", "allocatable"})


def _is_contiguous(binding: Binding) -> bool:
    """
    Tell whether an array is contiguous by its declaration.

    One of assumed size is, besides what ``Binding.contiguous`` says.
    """
    return binding.contiguous or any(
        kind_of(axis) == "Assumed_Size_Spec" for axis in binding.shape_nodes
    )


def find_handed_copy(
    facts: ExportFacts, routine: Routine, value: Base, dummy: Binding
) -> HandedCopy | None:
    """
    Find what an actual argument hands an array dummy argument through a copy.

    None for what stands in memory as the dummy takes it: an array or a section
    that is contiguous, an element (the dummy begins there), and for a dummy of
    assumed shape any section without a vector subscript.
    """
    text = write_text_of(value)
    value = follow_name(facts.analysis, value)
    if kind_of(value) not in _VARIABLES:
        return describe_copy(
            dummy, text, f"{text} is an associate name of a value"
        )
    followed = follow_selectors(facts.analysis, routine, value)
    if isinstance(followed, StandIn) and not followed.whole:
        return describe_copy(dummy, text, f"{text} is a part of an array")

    scope = (
        followed.scope
        if isinstance(followed, StandIn)
        else find_source_scope(facts.analysis, value, routine.scope)
    )
    reference = followed.reference if isinstance(followed, StandIn) else value
    last = (
        list_reference_parts(reference)[-1]
        if kind_of(reference) == "Data_Ref"
        else reference
    )
    binding = find_named_array(facts, scope, reference)
    if not isinstance(binding, Binding):
        # Such as ``z%re``, and what only a type guard shows.
        return describe_copy(dummy, text, f"{text} may stand in a copy")
    if not binding.rank:
        return None
    if kind_of(last) == "Part_Ref":
        return _find_handed_part(
            facts, routine, binding, last, text[: -len(_write_end(last))], dummy
        )
    if _is_contiguous(binding) or (
        _takes_sections(dummy) and "pointer" not in binding.attributes
    ):
        return None
    return HandedCopy(False, binding, text, binding.rank)


def stands_in_place(
    facts: ExportFacts, routine: Routine, value: Base, dummy: Binding | None
) -> bool:
    """
    Tell whether a routine gets a variable, or a part of one, where it stands.

    A whole array counts that may be copied where it is not contiguous:
    ``resident_copies`` asks that when the call runs. ``dummy`` is None for a
    routine that the sources do not show.
    """
    value = follow_name(facts.analysis, read_component_reference(value))
    if kind_of(value) not in _VARIABLES:
        return False
    if dummy is None or not dummy.rank or takes_descriptor(dummy):
        return kind_of(value) != "Part_Ref"

    values = facts.make_value_types(routine)
    if reads_element_field(facts.analysis, routine, value, values):
        return False
    copy = find_handed_copy(facts, routine, value, dummy)
    return copy is None or not copy.section


def may_hand_copy(facts: ExportFacts, routine: Routine, value: Base) -> bool:
    """
    Tell whether a routine whose **Dummy arguments** are not known may get an
    array of numbers through a copy.

    An array that is not known to be contiguous is copied for a dummy of
    explicit shape.
    """
    value = follow_name(facts.analysis, read_component_reference(value))
    values = facts.make_value_types(routine)
    if (read_called_name(value) or "").lower() == "null" or (
        values.infer_rank(value).is_scalar()
        and values.excludes_scalar_object(value)
    ):
        return False

    known = values.read_type(value).intrinsic
    if known is not None and known.base == "character":
        return False
    if kind_of(value) not in _VARIABLES:
        return True

    scope = find_source_scope(facts.analysis, value, routine.scope)
    return (
        kind_of(value) != "Name"
        or facts.analysis.find_variable(scope, value) is not None
    ) and (
        reads_element_field(facts.analysis, routine, value, values)
        or find_handed_copy(facts, routine, value, UNKNOWN_DUMMY) is not None
    )


def _write_end(reference: Base) -> str:
    """Write the subscripts of a reference, as ``(1:n, k)``."""
    return write_text_of(reference)[len(str(find_leading_name(reference))) :]


def describe_copy(dummy: Binding, name: str, reason: str) -> HandedCopy:
    """Describe a copy that nothing can stand in for."""
    return HandedCopy(
        True, replace(dummy, attributes=frozenset()), name, 0, reason
    )


def _find_handed_part(
    facts: ExportFacts,
    routine: Routine,
    binding: Binding,
    reference: Base,
    name: str,
    dummy: Binding,
) -> HandedCopy | None:
    """
    Find what a reference with subscripts hands over of an array.

    That is all of it, as ``a(:, :)`` does, or a section, as ``a(1:n:2, k)``
    does. None for what is not copied: an element, or a section of a contiguous
    array that is simply contiguous. ``name`` is the name of the array as the
    source writes it.
    """
    subscripts = list_subscripts_of(reference)
    if len(subscripts) != binding.rank:
        return describe_copy(dummy, name, f"the shape of {name} is not known")

    values = facts.make_value_types(routine)
    ranks = [
        OperandRank(1)
        if kind_of(item) == "Subscript_Triplet"
        else values.infer_rank(item)
        for item in subscripts
    ]
    rank = sum(item.minimum for item in ranks)
    known = all(item.exact for item in ranks)
    section = not all(is_whole_axis(item) for item in subscripts)
    if known and (
        not rank
        or _is_contiguous(binding)
        and (not section or _is_simply_contiguous(facts, routine, subscripts))
        or _takes_sections(dummy)
        and not any(
            kind_of(item) != "Subscript_Triplet" and each.minimum
            for item, each in zip(subscripts, ranks, strict=True)
        )
    ):
        return None

    leave = ""
    if not known:
        leave = f"the rank of {write_text_of(reference)} is not known"
    elif section:
        leave = f"it hands a section of {name}"
    return HandedCopy(section, binding, name, rank, leave)


def _is_simply_contiguous(
    facts: ExportFacts, routine: Routine, subscripts: tuple[Base, ...]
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
            is_one_index(facts, routine, item)
            for item in subscripts[last + 1 :]
        )
    )


def reads_element_field(
    analysis: SourceEffects, routine: Routine, value: Base, values: ValueTypes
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
    owner = analysis.find_variable(scope, find_leading_name(parts[0]))
    if not isinstance(owner, Binding):
        return False

    rank, dtype = owner.rank, owner.dtype
    scope = owner.declaring_scope or scope
    for part, following in pairwise(parts):
        # None for ``z%re``, which GNU Fortran 11 cannot copy.
        name = str(find_leading_name(following)).lower()
        member = find_member(analysis, scope, dtype, name)
        if not isinstance(member, Member):
            return False

        if rank and (
            kind_of(part) != "Part_Ref"
            or any(
                kind_of(item) == "Subscript_Triplet"
                or values.infer_rank(item).minimum
                for item in list_subscripts_of(part)
            )
        ):
            return True

        rank, dtype, scope = member.rank, member.dtype, member.scope
    return False
