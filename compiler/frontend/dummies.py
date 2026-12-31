"""
How a call passes its **Actual arguments**, by what the routine declares of its
**Dummy arguments**.

An attribute counts wherever it stands: in the type declaration or in a
statement of its own, such as ``intent(in) :: x``.
"""

from __future__ import annotations

from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.resolver import list_specification_statements
from compiler.frontend.syntax import (
    find_header,
    kind_of,
    list_attribute_specs,
    list_declared_names,
    list_dummy_argument_names,
    read_attribute_statements,
    read_intent,
)


class Passing(NamedTuple):
    """
    How a call passes an **Actual argument** to one **Dummy argument**.

    It decides whether the call may read or change the actual argument. One
    default serves every pass: a routine may do anything with a dummy argument
    that says nothing.
    """

    # "in", "out" or "inout".
    # None for a dummy argument without INTENT.
    intent: str | None = None

    is_value: bool = False
    is_pointer: bool = False
    is_allocatable: bool = False
    is_optional: bool = False

    def may_change(self) -> bool:
        """
        Tell whether a call may change the actual argument.

        INTENT(IN) keeps the association of a pointer, not its target. With
        VALUE the routine has a copy of its own.
        """
        return not self.is_value and (self.intent != "in" or self.is_pointer)

    def may_read(self) -> bool:
        """Tell whether a call may use the value the actual argument has."""
        return self.intent != "out"

    def is_fixed(self) -> bool:
        """
        Tell whether the dummy argument has one value while the routine runs,
        as INTENT(IN) says of what is no pointer.
        """
        return self.intent == "in" and not self.is_pointer

    def is_stated(self) -> bool:
        """
        Tell whether the routine says what it does, as a PURE one has to.
        """
        return self.intent is not None or self.is_value


def read_passing(node: Base) -> dict[str, Passing]:
    """
    Read how a call passes the arguments of a routine or an interface body, by
    the lower-case names of its dummy arguments.

    A main program has none.
    """
    header = find_header(node)
    if header is None:
        return {}

    statements = list(list_specification_statements(node))
    separate = read_attribute_statements(statements)
    given: dict[str, list[Base]] = {}
    for statement in statements:
        if kind_of(statement) in {
            "Type_Declaration_Stmt",
            "Procedure_Declaration_Stmt",
        }:
            for name in list_declared_names(statement):
                given[name] = list_attribute_specs(statement)

    def read_one(name: str) -> Passing:
        specs = given.get(name, [])
        written = (
            read_intent(spec)
            for spec in specs
            if kind_of(spec) == "Intent_Attr_Spec"
        )
        flags = separate.get_flags(name).union(
            str(spec).lower() for spec in specs
        )
        return Passing(
            separate.intents.get(name) or next(written, None),
            "value" in flags,
            "pointer" in flags,
            "allocatable" in flags,
            "optional" in flags,
        )

    return {name: read_one(name) for name in list_dummy_argument_names(header)}
