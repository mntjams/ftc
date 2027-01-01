"""
What the associate names of ASSOCIATE and SELECT TYPE stand for where host code
names them.

An associate name stands for what its selector names. Host code that changes
data through the name changes that data, and its **Host access** names the
data as the selector does.
"""

from __future__ import annotations

from typing import NamedTuple

from fparser.two.Fortran2003 import Data_Ref
from fparser.two.utils import Base

from compiler.frontend.resolver import UNKNOWN, Unknown
from compiler.frontend.syntax import (
    get_designator,
    kind_of,
    list_reference_parts,
    parse_alone,
)
from compiler.source_analysis.associations import (
    AssociateName,
    find_naming_construct,
)
from compiler.source_analysis.component_bindings import find_source_scope
from compiler.source_analysis.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.source_analysis.syntax_queries import list_subscripts_of


class StandIn(NamedTuple):
    """
    What a reference through an associate name stands for (see
    ``follow_selectors``).
    """

    # The reference that names it by variables of the routine.
    reference: Base

    # Where the selector names the original variable, even across BLOCKs.
    scope: Scope

    # Whether the associate name stands for all that ``reference`` names, not
    # for an element or a section of it.
    whole: bool


def find_selector(
    analysis: SourceEffects, wanted: str, place: Base
) -> Base | None:
    """
    Find the selector that the name ``wanted`` is associated with at ``place``.

    None where it means no associate name there (see
    ``associations.find_naming_construct``).
    """
    found = find_naming_construct(analysis.resolver, wanted, place)
    return found.selector if isinstance(found, AssociateName) else None


def follow_name(analysis: SourceEffects, value: Base) -> Base:
    """Follow an associate name to the selector that it stands for."""
    while kind_of(value) == "Name":
        selector = find_selector(analysis, str(value).lower(), value)
        if selector is None:
            break
        value = selector
    return value


def find_leading_name(reference: Base) -> Base:
    """Find the name that a reference begins with: ``p`` in ``p(i)%left``."""
    first = (
        list_reference_parts(reference)[0]
        if kind_of(reference) == "Data_Ref"
        else reference
    )
    return get_designator(first) if kind_of(first) == "Part_Ref" else first


def _write_subscripts(part: Base) -> str:
    """Write the subscripts of a part, as ``(i, 2)`` for ``a(i, 2)``."""
    return "(" + ", ".join(str(item) for item in list_subscripts_of(part)) + ")"


def _replace_leading_name(reference: Base, stand_in: Base) -> Base:
    """
    Write a reference with ``stand_in`` in place of the name it begins with.

    ``q(3)%left`` with ``points`` in place of ``q`` is ``points(3)%left``.
    """
    if kind_of(reference) != "Data_Ref":
        return stand_in

    first, *rest = list_reference_parts(reference)
    subscripts = (
        _write_subscripts(first) if kind_of(first) == "Part_Ref" else ""
    )
    return parse_alone(
        Data_Ref,
        " % ".join([f"{stand_in}{subscripts}", *(str(item) for item in rest)]),
    )


def _write_holder(selector: Base) -> Base:
    """
    Write the reference to what holds the part that a selector names.

    ``xis(2:6)`` is part of the array ``xis``, and ``obj%arr(2:3)`` of the array
    component ``obj%arr``. ``points(3:7)%left`` is part of the field
    ``points%left``, written ``points(1)%left``: one element stands for every
    element of its array.
    """
    if kind_of(selector) == "Part_Ref":
        return get_designator(selector)

    *leading, last = list_reference_parts(selector)
    return parse_alone(
        Data_Ref,
        " % ".join(
            [
                *(
                    f"{get_designator(part)}"
                    f"({', '.join('1' for _ in list_subscripts_of(part))})"
                    if kind_of(part) == "Part_Ref"
                    else str(part)
                    for part in leading
                ),
                str(get_designator(last))
                if kind_of(last) == "Part_Ref"
                else str(last),
            ]
        ),
    )


def follow_selectors(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> StandIn | Unknown | None:
    """
    Follow the associate name that a reference begins with to variables of the
    routine.

    Another name can hide such a variable where the reference stands. What the
    sources do not show may be a variable.
    Returns None for a name that is no associate name, and UNKNOWN for one that
    stands for no variable, such as the value of ``a + 1`` or of a function.
    """
    name = find_leading_name(reference)
    selector = (
        find_selector(analysis, str(name).lower(), name)
        if kind_of(name) == "Name"
        else None
    )
    if selector is None:
        return None

    if kind_of(selector) not in {"Name", "Part_Ref", "Data_Ref"}:
        return UNKNOWN

    # An element or a section stands for its array, and one of a field or of
    # an array component for that field or component.
    whole = not any(
        kind_of(part) == "Part_Ref"
        for part in (
            list_reference_parts(selector)
            if kind_of(selector) == "Data_Ref"
            else (selector,)
        )
    )
    stand_in = selector if whole else _write_holder(selector)

    # The selector may begin with an associate name of a construct around this
    # one.
    lead = find_leading_name(selector)
    scope = find_source_scope(analysis, selector, routine.scope)
    followed = follow_selectors(analysis, routine, lead)
    if isinstance(followed, Unknown):
        return UNKNOWN
    if followed is not None:
        stand_in = _replace_leading_name(stand_in, followed.reference)
        scope = followed.scope
        whole = whole and followed.whole
    elif analysis.find_variable(scope, lead) is None:
        # A function, say.
        return UNKNOWN

    return StandIn(_replace_leading_name(reference, stand_in), scope, whole)


def find_selected_variable(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Binding | Unknown | None:
    """
    Find the variable that an associate name stands for, whole or in part.

    It is ``xis`` for ``q`` in ``associate (q => xis(2:6))``. None for a name
    that is no associate name where it stands, and UNKNOWN for one that stands
    for a value or for what the sources do not show.
    """
    followed = follow_selectors(analysis, routine, name)
    if not isinstance(followed, StandIn):
        return followed
    return analysis.find_variable(
        followed.scope, find_leading_name(followed.reference)
    )
