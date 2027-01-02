"""
Which variables a Fortran statement changes, as it names them.

The change summaries, the rewrite of ASSOCIATE constructs and the export of a
resident build all ask this of ``list_changed_references``. Each of them
decides what the names mean and what a change of them entails.

The references leave out what a statement changes in two other ways:

- by a call, as a CALL statement or a function reference, which changes what
  its routine does
  (see ``compiler.source_analysis.callees.list_changed_dummies``);
- by a READ of a namelist group, which changes the group's objects
  (see ``compiler.source_analysis.names.Names.list_namelist_objects``).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import NamedTuple

from fparser.two.Fortran2003 import (
    Alloc_Opt,
    Allocate_Stmt,
    Assignment_Stmt,
    Close_Spec,
    Connect_Spec,
    Dealloc_Opt,
    Deallocate_Stmt,
    Flush_Spec,
    Inquire_Spec,
    Inquire_Stmt,
    Io_Control_Spec,
    Io_Implied_Do_Control,
    Label_Do_Stmt,
    Nonlabel_Do_Stmt,
    Nullify_Stmt,
    Pointer_Assignment_Stmt,
    Position_Spec,
    Read_Stmt,
    Wait_Spec,
    Write_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    find_do_counter,
    find_part,
    get_allocation_object,
    get_assignment_target,
    get_counted_variable,
    get_length_variable,
    get_specifier,
    kind_of,
    list_children,
    read_base_name,
    require_part,
)


class ChangeKind(Enum):
    """What a statement does to a variable that it changes."""

    # It gives the variable a value: ``a(i)`` of ``a(i) = 1``.
    STORE = "store"

    # It gives the variable storage: ``c`` of ``allocate (c(n))``.
    ALLOCATE = "allocate"

    # It frees the variable's storage: ``c`` of ``deallocate (c)``.
    DEALLOCATE = "deallocate"

    # It gives a pointer another target or none: ``p`` of ``p => a`` and of
    # ``nullify (p)``.
    ASSOCIATE = "associate"

    # It hands the variable to a **Routine** that may change it: ``k`` of
    # ``call set(k)``, and ``b`` of ``b = k`` where an interface defines the
    # assignment.
    # ``list_changed_references`` lists none, as syntax alone does not tell.
    HAND = "hand"


class ChangedReference(NamedTuple):
    """A reference to a variable that a statement changes."""

    # ``points(j)%x`` of ``points(j)%x = 1``.
    node: Base

    kind: ChangeKind


# The specifiers of statements, such as ``stat=k`` or ``iostat=k``, some of
# which assign a variable.
_SPECIFIERS = (
    Alloc_Opt,
    Dealloc_Opt,
    Connect_Spec,
    Close_Spec,
    Io_Control_Spec,
    Position_Spec,
    Flush_Spec,
    Wait_Spec,
    Inquire_Spec,
)

# The statements, and the parts of them, that change what they name (see
# ``_list_changed_by``).
_CHANGING = (
    Assignment_Stmt,
    Nonlabel_Do_Stmt,
    Label_Do_Stmt,
    Read_Stmt,
    Io_Implied_Do_Control,
    Inquire_Stmt,
    Write_Stmt,
    Pointer_Assignment_Stmt,
    Allocate_Stmt,
    Deallocate_Stmt,
    Nullify_Stmt,
    *_SPECIFIERS,
)

# The statements that do other than store a value.
_KINDS = {
    "Allocate_Stmt": ChangeKind.ALLOCATE,
    "Deallocate_Stmt": ChangeKind.DEALLOCATE,
    "Nullify_Stmt": ChangeKind.ASSOCIATE,
    "Pointer_Assignment_Stmt": ChangeKind.ASSOCIATE,
}

# The specifiers that assign a variable: the status and message of an
# allocation or of an input or output statement, the unit that an OPEN
# statement gives, and how many characters a READ statement reads.
_ASSIGNING = frozenset({"STAT", "ERRMSG", "IOSTAT", "IOMSG", "NEWUNIT", "SIZE"})

# The specifiers of an INQUIRE statement that say what it asks about, and the
# label it goes to on an error; each other one assigns a variable.
_ASKING = frozenset({"UNIT", "FILE", "ID", "ERR"})

# The parts of an ALLOCATE, DEALLOCATE or NULLIFY statement that list the
# variables it gives other storage.
_OBJECTS = {
    "Allocate_Stmt": "Allocation_List",
    "Deallocate_Stmt": "Allocate_Object_List",
    "Nullify_Stmt": "Pointer_Object_List",
}


def list_changed_references(
    statements: Base | Sequence[Base],
) -> list[ChangedReference]:
    """
    List the references to variables that a statement or a construct changes,
    or several of them.

    ``deallocate (table(k)%p, stat=codes(2))`` deallocates ``table(k)%p`` and
    stores into ``codes(2)``; it only reads ``k``.
    ``write (u, *) n`` stores into ``u``, which may be an internal file: the
    statement does not tell it from a unit number.
    A CALL statement or a function reference lists nothing, and a namelist
    READ only what its specifiers assign: the module says where to find the
    rest.
    """
    return [
        ChangedReference(reference, _KINDS.get(kind_of(part), ChangeKind.STORE))
        for part in walk(statements, _CHANGING)
        for reference in _list_changed_by(part)
    ]


def list_reassociated_objects(
    statements: Base | Sequence[Base],
) -> list[Base]:
    """
    List the objects that statements give other storage or another target:
    ``holder%p`` of ``holder%p => x``, and ``a`` of ``allocate (a(n))``.
    """
    return [
        change.node
        for change in list_changed_references(statements)
        if change.kind is not ChangeKind.STORE
    ]


def collect_changed_names(
    statements: Base | Sequence[Base], *, whole: bool = False
) -> set[str]:
    """
    Collect the names of the variables that statements change by themselves (see
    ``list_changed_references``): ``a`` and ``k`` for ``a(i) = 1`` and ``k =
    2``, and ``i`` for ``do i = 1, n``.

    With ``whole``, only those that a statement changes by their names alone:
    ``k`` and ``i``.
    """
    return {
        read_base_name(change.node)
        for change in list_changed_references(statements)
        if not whole or kind_of(change.node) == "Name"
    }


def _list_changed_by(part: Base) -> Sequence[Base]:
    """
    List the references that a statement, or a part of one, changes by
    itself.

    An assignment or pointer assignment changes its left side, and a loop that
    counts its variable, as does the control of an implied DO in an input or
    output list.
    An ALLOCATE, DEALLOCATE or NULLIFY statement changes the objects it lists,
    a WRITE statement the internal file it writes into, and an INQUIRE
    statement the variable that ``iolength=`` names.
    An input statement changes the variables it reads into: ``w(k)`` for
    ``read (buf, *) w(k)``, and none for ``read (k)``, which skips a record.
    """
    kind = kind_of(part)
    if kind in {"Assignment_Stmt", "Pointer_Assignment_Stmt"}:
        return [get_assignment_target(part)]
    if kind in {"Nonlabel_Do_Stmt", "Label_Do_Stmt"}:
        # A DO WHILE and a loop without control count no variable.
        control = find_part(part, "Loop_Control")
        counter = find_do_counter(control) if control is not None else None
        return [counter.variable] if counter is not None else []
    if kind == "Io_Implied_Do_Control":
        return [get_counted_variable(part)]
    if kind in _OBJECTS:
        return [
            get_allocation_object(item)
            if kind_of(item) == "Allocation"
            else item
            for item in list_children(require_part(part, _OBJECTS[kind]))
        ]
    if kind == "Read_Stmt":
        return list_transferred_items(part)
    if kind in {"Write_Stmt", "Inquire_Stmt"}:
        assigned = _find_assigned_unit(part)
        return [assigned] if assigned is not None else []
    return _list_assigned_by_specifier(part)


def _list_assigned_by_specifier(specifier: Base) -> list[Base]:
    """
    List the variable that a specifier assigns: ``k`` of ``stat=k`` or
    ``iostat=k``, or of any specifier of an INQUIRE statement but ``err=`` and
    those that say what it asks about.

    ``id=k`` assigns the transfer that a READ or WRITE statement starts, and
    names the one that a WAIT statement waits for.
    """
    kind = kind_of(specifier)
    keyword, value = get_specifier(specifier)
    assigns = (
        keyword in _ASSIGNING
        or (kind == "Inquire_Spec" and keyword not in {None, *_ASKING})
        or (kind == "Io_Control_Spec" and keyword == "ID")
    )
    return [value] if assigns else []


def list_transferred_items(statement: Base) -> list[Base]:
    """
    List the items that a READ, WRITE or PRINT statement transfers.

    Those in an implied DO count too: ``w(k)`` and ``n`` for ``(w(k), k = 1,
    m), n``.
    """
    # The parser reads the items of ``read *, k`` as an output list.
    items = find_part(statement, "Input_Item_List") or find_part(
        statement, "Output_Item_List"
    )
    if items is None:
        return []

    item_lists = [items] + [
        node
        for node in walk(items)
        if kind_of(node) == "Io_Implied_Do_Object_List"
    ]
    return [
        item
        for item_list in item_lists
        for item in list_children(item_list)
        if kind_of(item) != "Io_Implied_Do"
    ]


def _find_assigned_unit(statement: Base) -> Base | None:
    """
    Find what a WRITE or INQUIRE statement assigns besides its specifiers:
    ``text`` for ``write(text, '(i1)') j``, ``n`` for
    ``inquire(iolength=n) a``.

    Returns None for a WRITE statement whose unit is a number or ``*``.
    """
    if kind_of(statement) == "Inquire_Stmt":
        return get_length_variable(statement)

    unit = get_unit(statement)
    return unit if kind_of(unit) in {"Name", "Part_Ref", "Data_Ref"} else None


def get_unit(statement: Base) -> Base:
    """Read the unit of a READ or WRITE: ``u`` of ``read (u, *) k``."""
    return next(
        value
        for keyword, value in map(
            get_specifier,
            list_children(require_part(statement, "Io_Control_Spec_List")),
        )
        if keyword in {None, "UNIT"}
    )
