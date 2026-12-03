"""What the export of resident entries asks of a parse tree, whatever the question is about.

The kinds of nodes and the sets of them that several modules name, and the
readings of a loop, a reference or a list of statements that they share.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from hashlib import sha256

from fparser.two.Fortran2003 import (
    Allocate_Stmt,
    Assignment_Stmt,
    Call_Stmt,
    Intrinsic_Function_Reference,
    Name,
)
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, part_of, required_part

DO_CONSTRUCT = "Block_Nonlabel_Do_Construct"
DO_STATEMENT = "Nonlabel_Do_Stmt"
SUBSCRIPTS = "Section_Subscript_List"
# The intrinsic functions that ask about an array without reading a value of it.
INQUIRIES = frozenset(
    {
        "lbound",
        "ubound",
        "size",
        "shape",
        "allocated",
        "associated",
        "present",
        "kind",
        "rank",
        "storage_size",
        "is_contiguous",
    }
)
# The statements that open the parts of a construct whose own statements are host code.
CONSTRUCT_HEADERS = frozenset(
    {"If_Then_Stmt", "Else_If_Stmt", "Associate_Stmt", "Select_Case_Stmt"}
)
# The inquiry that says whether an array with the attribute exists.
EXISTS = {
    "allocatable": "allocated",
    "pointer": "associated",
    "optional": "present",
}
# The attributes of an array that may not be there when it is named.
ABSENT = frozenset(EXISTS)
# The statements through which control leaves the statements around them.
LEAVING = frozenset(
    {
        "Return_Stmt",
        "Goto_Stmt",
        "Computed_Goto_Stmt",
        "Stop_Stmt",
        "Error_Stop_Stmt",
        "Exit_Stmt",
        "Cycle_Stmt",
    }
)
# A declared derived type, with its name.
# What names the procedure of a function reference: fparser reads one without arguments as a constructor of a type.
FUNCTION_NAMES = frozenset({"Name", "Type_Name"})
DERIVED_TYPE = re.compile(r"(?:type|class)\s*\(\s*(\w+)\s*\)")
# The constructs and statements under which a statement runs only where a condition holds.
CONDITIONAL = frozenset(
    {
        "If_Construct",
        "If_Stmt",
        "Case_Construct",
        "Where_Construct",
        "Where_Stmt",
        "Forall_Construct",
        "Forall_Stmt",
        "Select_Type_Construct",
    }
)
# What an expression of integer constants and scalars is made of.
PLAIN = frozenset(
    {
        "Name",
        "Int_Literal_Constant",
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Parenthesis",
        SUBSCRIPTS,
        "str",
        "NoneType",
    }
)
# A call that may reach a procedure of the sources that is not known, and one that names no known procedure.
OPAQUE = "$opaque"
UNRESOLVED = "$unresolved"
# The first part of the names that generated code gives to what it declares.
GENERATED = "fort_"
# The most characters a Fortran name may have, and those of a hash that stands for a longer one or names a record.
NAME_LENGTH = 63
ID_LENGTH = 16


def text_of(node: Base) -> str:
    """A node as Fortran text on one line, with single spaces."""
    return " ".join(str(node).split())


def spelling_of(node: Base) -> str:
    """A node as text in which neither case nor spaces tell two spellings of one expression apart."""
    return text_of(node).lower().replace(" ", "")


def short_id(text: str) -> str:
    """The first characters of the hash of a text: an id that is stable while the text is."""
    return sha256(text.encode()).hexdigest()[:ID_LENGTH]


def module_alias(module: str, entity: str, resource: str) -> str:
    """A name under which a block can use a variable of a module that has no name where the block stands."""
    alias = f"{GENERATED}{module}_{entity}"
    return (
        alias if len(alias) <= NAME_LENGTH else GENERATED + short_id(resource)
    )


def do_statement(loop: Base) -> Base:
    """The DO statement of a DO construct."""
    return required_part(loop, DO_STATEMENT)


def counted_loop(loop: Base) -> tuple[str | None, tuple[Base, ...]]:
    """The variable and the bounds of a counted DO construct; (None, ()) for any other loop."""
    statement = part_of(loop, DO_STATEMENT)
    control = statement.items[1] if statement is not None else None
    counted = (
        control.items[1]
        if control is not None and len(control.items) > 1
        else None
    )
    if not counted:
        return None, ()
    return str(counted[0]).lower(), tuple(counted[1])


def subscripts_of(reference: Base) -> tuple[Base, ...]:
    """The subscripts of a ``Part_Ref``."""
    listed = reference.items[1]
    return tuple(listed.items) if kind_of(listed) == SUBSCRIPTS else (listed,)


def other_names(node: Base) -> set[int]:
    """The ids of the names in ``node`` that are components or argument keywords, not variables of the scope."""
    found: set[int] = set()
    for item in walk(node):
        kind = kind_of(item)
        if kind == "Data_Ref":
            found.update(
                id(part.items[0] if kind_of(part) == "Part_Ref" else part)
                for part in item.items[1:]
            )
        elif kind == "Procedure_Designator":
            found.add(id(item.items[2]))
        elif kind in {"Actual_Arg_Spec", "Component_Spec"}:
            found.add(id(item.items[0]))
    return found


def assigned_scalars(
    nodes: Iterable[Base], *, passed: bool = False
) -> set[str | None]:
    """The names that statements may give a new value: assignment targets and DO variables.

    With ``passed``, also every name in the arguments of a CALL statement. A
    loop that counts nothing adds None.
    """
    assigned: set[str | None] = set()
    for node in nodes:
        for statement in walk(node, Assignment_Stmt):
            if kind_of(statement.items[0]) == "Name":
                assigned.add(str(statement.items[0]).lower())
        for loop in walk(node):
            if kind_of(loop) == DO_CONSTRUCT:
                assigned.add(counted_loop(loop)[0])
        if passed:
            for call in walk(node, Call_Stmt):
                assigned.update(
                    str(name).lower() for name in walk(call.items[1], Name)
                )
    return assigned


def allocation_shapes(node: Base) -> set[int]:
    """The ids of what the ALLOCATE statements in ``node`` allocate, and of the arrays whose type and shape they
    copy (``MOLD=``): no value of either is read."""
    found: set[int] = set()
    for statement in walk(node, Allocate_Stmt):
        _, allocations, options = statement.items
        found.update(
            id(item.items[0] if kind_of(item) == "Allocation" else item)
            for item in allocations.items
        )
        for option in options.items if options is not None else ():
            if str(option.items[0]).upper() == "MOLD":
                value = option.items[1]
                found.update(
                    {
                        id(value),
                        *(
                            [id(value.items[0])]
                            if kind_of(value) == "Part_Ref"
                            else []
                        ),
                    }
                )
    return found


def inquired_arguments(node: Base) -> set[int]:
    """The ids of the first arguments of the inquiry functions in ``node``: what is asked about, not read."""
    return {
        id(reference.items[1].items[0])
        for reference in walk(node, Intrinsic_Function_Reference)
        if str(reference.items[0]).lower() in INQUIRIES
        and reference.items[1] is not None
        and reference.items[1].items
    }
