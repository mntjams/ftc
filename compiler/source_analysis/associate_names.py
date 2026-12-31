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

from compiler.frontend.component_bindings import find_source_scope
from compiler.frontend.source_effects import (
    Binding,
    Routine,
    Scope,
    SourceEffects,
)
from compiler.frontend.syntax import (
    get_association_header,
    get_designator,
    kind_of,
    list_associations,
    list_reference_parts,
    parse_alone,
    unwrap_parentheses,
    walk_ancestors,
)
from compiler.source_analysis.syntax_queries import list_subscripts_of


class StandIn(NamedTuple):
    """
    What a reference through an associate name stands for (see
    ``find_stand_in``).
    """

    # The reference that names it by variables of the routine.
    reference: Base

    # Where the selector names the original variable, even across BLOCKs.
    scope: Scope

    # Whether the associate name stands for all that ``reference`` names, not
    # for an element or a section of it.
    whole: bool

    # Whether a local declaration or associate name hides the variable of
    # ``reference`` where the Stand-in would be written.
    hidden: bool = False

    # A parenthesized selector supplies a value that may have its own storage.
    temporary: bool = False

    @property
    def names_whole_variable(self) -> bool:
        """Tell whether the associate name is a variable, under another name."""
        return (
            self.whole
            and not self.temporary
            and kind_of(self.reference) == "Name"
        )


def _find_selector(
    analysis: SourceEffects, wanted: str, place: Base
) -> Base | None:
    """
    Find the selector that the name ``wanted`` is associated with at ``place``.

    None where no construct around ``place`` associates the name. The
    innermost construct that associates it is the one it means there; the
    construct's own opening statement is outside it.
    """
    inner = place
    for construct in walk_ancestors(place):
        # A declaration or USE in a BLOCK can hide an outer associate name.
        if (
            kind_of(construct) == "Block_Construct"
            and analysis.resolver.find_in_scope(construct, wanted) is not None
        ):
            return None

        if kind_of(construct) in {
            "Associate_Construct",
            "Select_Type_Construct",
        }:
            header = get_association_header(construct)
            if inner is not header:
                for name, selector in list_associations(header):
                    if str(name).lower() == wanted:
                        return selector
        inner = construct
    return None


def means_same_ahead(
    analysis: SourceEffects, name: Base, statement: Base
) -> bool:
    """
    Tell whether an associate name in ``statement`` means the same ahead of it:
    no construct that the statement is or holds gives the name.
    """
    wanted = str(name).lower()
    return _find_selector(analysis, wanted, name) is _find_selector(
        analysis, wanted, statement
    )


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
    analysis: SourceEffects,
    routine: Routine,
    reference: Base,
    *,
    include_values: bool = False,
) -> StandIn | None:
    """
    Follow the associate name that a reference begins with to variables of the
    routine.

    For an array handover, ``include_values`` also follows parenthesized
    selectors to the variable supplying the value. Only ``find_stand_in``
    checks whether that variable is hidden.
    """
    name = find_leading_name(reference)
    selector = (
        _find_selector(analysis, str(name).lower(), name)
        if kind_of(name) == "Name"
        else None
    )
    if selector is None:
        return None

    temporary = include_values and kind_of(selector) == "Parenthesis"
    if temporary:
        selector = unwrap_parentheses(selector)

    if kind_of(selector) not in {"Name", "Part_Ref", "Data_Ref"}:
        # An expression, such as a + 1, has no variable Stand-in.
        return None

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
    followed = follow_selectors(
        analysis, routine, lead, include_values=include_values
    )
    if followed is not None:
        stand_in = _replace_leading_name(stand_in, followed.reference)
        scope = followed.scope
        whole = whole and followed.whole
        temporary = temporary or followed.temporary
    elif analysis._find_binding(scope, lead) is None:
        # A function, say.
        return None

    return StandIn(
        _replace_leading_name(reference, stand_in),
        scope,
        whole,
        temporary=temporary,
    )


def find_stand_in(
    analysis: SourceEffects, routine: Routine, reference: Base
) -> StandIn | None:
    """
    Find what a reference through an associate name stands for.

    ``reference`` is an associate name, or a component reference that begins
    with one. The stand-in names the same data by variables of the routine:
    the selector of the name takes the name's place. An element or a section
    stands for all of its array, and one of a field for the field. In

        associate (p => points(5), q => xis(2:6), r => xis)
            p%left = q(4) + r(1)
        end associate

    ``p%left`` stands for ``points%left`` and ``q`` for ``xis``, neither of them
    whole, and ``r`` for all of ``xis``. An associate name means what the
    construct gives it, also where a variable of the routine has its name.
    None where the reference begins with no associate name, and where the
    selector is no variable, such as ``a + 1``.
    """
    followed = follow_selectors(analysis, routine, reference)
    if followed is None:
        return None

    variable = str(find_leading_name(followed.reference)).lower()
    scope = find_source_scope(analysis, reference, routine.scope)
    return followed._replace(
        hidden=analysis._find_binding(scope, variable)
        is not analysis._find_binding(followed.scope, variable)
    )


def find_selected_variable(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Binding | None:
    """
    Find the variable that an associate name stands for, whole or in part.

    It is ``xis`` for ``q`` in ``associate (q => xis(2:6))``. None for a name
    that is no associate name where it stands, or that stands for a value.
    """
    followed = follow_selectors(analysis, routine, name)
    if followed is None:
        return None
    return analysis._find_binding(
        followed.scope, find_leading_name(followed.reference)
    )


def find_associated_array(
    analysis: SourceEffects, routine: Routine, name: Base
) -> Binding | None:
    """
    Find the array that an associate name stands for where it stands.

    None for a name that is no associate name there, and for one whose selector
    is not an array named whole.

    An associate name whose selector is an array, named whole, stands for that
    array in the construct: what the statements there do through the name, they
    do to the array. Its selector may be an associate name itself.

    For example, ``v`` stands for the array ``velocity`` in:

        associate (v => velocity)
            v(i) = 0
        end associate
    """
    stand_in = find_stand_in(analysis, routine, name)
    if stand_in is None or not stand_in.names_whole_variable:
        return None

    binding = analysis._find_binding(stand_in.scope, stand_in.reference)
    return binding if binding is not None and binding.rank else None
