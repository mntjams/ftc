"""Read an array that is only ever given one constant as that constant.

A procedure may keep a mask in an array of its own that, the way it is called,
holds one value everywhere: a version without an optional argument, for
instance, is left with the default of what the argument would have refined:

    integer, allocatable :: use(:, :)
    allocate(use(0:m, 1:n))
    do j = 1, n
      do i = 0, m
        use(i, j) = 1
      end do
    end do
    do j = 1, n
      do i = 1, m
        if (use(i - 1, j) /= 0) u(i, j) = u(i, j) + t(i - 1, j)
      end do
    end do
    deallocate(use)

On a device such an array is a field that one nest writes and another reads
back. Every statement that gives the array a value gives it the same constant,
so an element that has a value has that one, and a read of an element that has
none is no valid read. Each read becomes the constant, and the statements that
assign, allocate and deallocate the array go with its declaration, together
with the loops and the IF constructs that they leave empty:

    do j = 1, n
      do i = 1, m
        if (1 /= 0) u(i, j) = u(i, j) + t(i - 1, j)
      end do
    end do

The array is an allocatable INTEGER or LOGICAL array of default kind that the
procedure declares for itself and that is no dummy argument. It stays where
anything but assignments of one constant to it or to its elements could give
it a value, or where it is used other than element by element: as an argument,
in input or output, in an inquiry, or by an internal procedure. It also stays
where a loop that would go leaves its variable to a later statement, or where
a condition or a bound that would go calls a function. The record of such an
array holds the reason.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from typing import NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import ancestors, kind_of, part_of, statement_of
from compiler.resident.editing import (
    Code,
    Edit,
    indent_of,
    name_pattern,
    shares_lines,
    wrapped,
)
from compiler.resident.procedures import (
    LOOP,
    Loop,
    Procedure,
    Rewrite,
    Selected,
    declarations_of,
    dummy_names,
    line_span,
    names_in,
    normalized,
    type_declarations,
)

from .names import ELEMENTAL, Modules, Names, Unchanged, subscripts_of

# A constant an element can be read as: an integer without a kind, or a truth value.
_INTEGER = re.compile(r"[+-]?\d+")
_LOGICAL = re.compile(r"\.(?:true|false)\.")
# A choice between two constants that a constant decides, as the pass for private LOGICAL arrays writes one.
_CHOICE = re.compile(r"merge\(([^,()]+),([^,()]+),\.(true|false)\.\)")
# The statements that may read an element: none of them gives its arguments a value.
_READING = frozenset(
    {
        "Assignment_Stmt",
        "If_Stmt",
        "If_Then_Stmt",
        "Else_If_Stmt",
        "Nonlabel_Do_Stmt",
        "Select_Case_Stmt",
        "Case_Stmt",
    }
)


class _Varied(Unchanged):
    """An array is given more than one constant: it is none that this pass looks at."""


class ConstantArrayRecord(TypedDict):
    """An array that only one constant is assigned to: read as that ``constant``, or the ``reason`` it stays."""

    procedure: str
    array: str
    constant: NotRequired[str]
    reason: NotRequired[str]


def _constant(value: Base, logical: bool) -> str:
    """The constant that an assigned expression is, as an element of the array is read; ``Unchanged`` for another."""
    text = normalized(value)
    while text.startswith("(") and text.endswith(")") and "(" not in text[1:-1]:
        text = text[1:-1]
    chosen = _CHOICE.fullmatch(text)
    if chosen is not None:
        text = chosen.group(1) if chosen.group(3) == "true" else chosen.group(2)
    if not (_LOGICAL if logical else _INTEGER).fullmatch(text):
        raise _Varied("it is assigned more than a constant")
    return text.lstrip("+") if not logical else text


def _calls(node: Base, names: Names) -> bool:
    """Whether an expression may call a function that is none of the elemental intrinsic ones."""
    for item in walk(node):
        if kind_of(item) in {"Function_Reference", "Structure_Constructor"}:
            return True
        if kind_of(item) in {"Part_Ref", "Intrinsic_Function_Reference"}:
            name = str(item.items[0]).lower()
            if not names.array(name) and (
                name not in ELEMENTAL | {"lbound", "ubound", "size"}
                or names.find(name) is not None
            ):
                return True
    return False


def _content(node: Base) -> list[Base]:
    """The statements and constructs a construct holds, without its own statements and without comments."""
    own = {
        "Nonlabel_Do_Stmt",
        "End_Do_Stmt",
        "If_Then_Stmt",
        "End_If_Stmt",
        "Comment",
    }
    return [item for item in node.content if kind_of(item) not in own]


def _goes(node: Base, gone: Mapping[int, Base]) -> bool:
    return any(id(part) in gone for part in (node, *ancestors(node)))


def _whole(node: Base, gone: dict[int, Base], lines: Sequence[str]) -> None:
    """Note a statement or a construct that goes; it has to stand on lines of its own."""
    first, last = line_span(node)
    item = getattr(node, "item", None)
    if (
        (
            kind_of(node) not in {LOOP, "If_Construct"}
            and shares_lines(lines[first - 1 : last])
        )
        or getattr(item, "label", None) is not None
        or getattr(item, "name", None)
    ):
        raise Unchanged(
            "a statement that names it shares its lines, or has a label"
        )
    gone[id(node)] = node


def _emptied(gone: dict[int, Base], lines: Sequence[str], names: Names) -> None:
    """The loops and the IF constructs of one branch that hold nothing but what goes, go too."""
    for node in list(gone.values()):
        while True:
            parent = node.parent
            if kind_of(parent) == LOOP:
                statement = Loop(parent).statement
            elif kind_of(parent) == "If_Construct" and not any(
                kind_of(item) in {"Else_If_Stmt", "Else_Stmt"}
                for item in parent.content
            ):
                statement = parent.content[0]
            else:
                break
            if any(id(item) not in gone for item in _content(parent)) or _calls(
                statement, names
            ):
                break
            _whole(parent, gone, lines)
            node = parent


def _left(gone: Mapping[int, Base], execution: Base) -> None:
    """Refuse where a loop that goes leaves its variable to a statement that stays."""
    counted = {
        variable
        for node in gone.values()
        if kind_of(node) == LOOP
        for loop in walk(node)
        if kind_of(loop) == LOOP
        and (variable := Loop(loop).variable) is not None
    }
    for item in walk(execution):
        if (
            kind_of(item) != "Name"
            or str(item).lower() not in counted
            or _goes(item, gone)
        ):
            continue
        name = str(item).lower()
        statement = statement_of(item)
        # A statement that stays may count with the variable, stand in a loop that does, or assign it.
        counts = (
            kind_of(statement) == "Nonlabel_Do_Stmt"
            and Loop(statement.parent).variable == name
            and not any(
                part is item
                for bound in Loop(statement.parent).limits
                for part in walk(bound)
            )
        )
        inside = any(
            kind_of(part) == LOOP and Loop(part).variable == name
            for part in ancestors(
                statement.parent
                if kind_of(statement) == "Nonlabel_Do_Stmt"
                else statement
            )
        )
        if not (
            counts
            or inside
            or (
                kind_of(statement) == "Assignment_Stmt"
                and statement.items[0] is item
            )
        ):
            raise Unchanged(
                f"a loop that would go leaves {name} to a later statement"
            )


class _Array:
    """One array of a procedure that may hold one constant: what goes, and what its reads become."""

    def __init__(
        self,
        name: str,
        logical: bool,
        execution: Base,
        lines: Sequence[str],
        names: Names,
    ) -> None:
        self.name, self.lines, self.names = name, lines, names
        self.constant: str | None = None
        # The statements and constructs that go, by id.
        self.gone: dict[int, Base] = {}
        reads: list[Base] = []
        others: list[Base] = []
        for item in walk(execution):
            if kind_of(item) != "Name" or str(item).lower() != name:
                continue
            statement = statement_of(item)
            kind = kind_of(statement)
            if kind in {"Allocate_Stmt", "Deallocate_Stmt"}:
                self._allocation(statement)
            elif (
                kind == "Assignment_Stmt"
                and names_in(statement.items[0])[:1] == [name]
                and (
                    item is statement.items[0]
                    or item.parent is statement.items[0]
                )
            ):
                self._assignment(statement, logical)
            elif (
                kind_of(item.parent) == "Part_Ref"
                and item.parent.items[0] is item
            ):
                reads.append(item.parent)
            else:
                others.append(item)
        if self.constant is None:
            raise Unchanged("nothing assigns it a constant")
        _emptied(self.gone, lines, names)
        for read in reads:
            if not _goes(read, self.gone):
                self._read(read)
        if any(not _goes(item, self.gone) for item in others):
            raise Unchanged("it is used by more than its elements")
        _left(self.gone, execution)

    def _allocation(self, statement: Base) -> None:
        typed, listed, options = (
            statement.items
            if kind_of(statement) == "Allocate_Stmt"
            else (None, *statement.items)
        )
        if (
            typed is not None
            or options is not None
            or len(getattr(listed, "items", ())) != 1
        ):
            raise Unchanged(
                "a statement allocates it with other arrays, or with options"
            )
        if _calls(statement, self.names):
            raise Unchanged("its bounds call a function")
        _whole(statement, self.gone, self.lines)

    def _assignment(self, statement: Base, logical: bool) -> None:
        target = statement.items[0]
        if kind_of(target) == "Part_Ref" and any(
            kind_of(item) == "Subscript_Triplet"
            for item in subscripts_of(target)
        ):
            raise _Varied("it is assigned by sections")
        constant = _constant(statement.items[2], logical)
        if self.constant not in {None, constant}:
            raise _Varied("it is assigned more than one constant")
        self.constant = constant
        whole = (
            statement.parent
            if kind_of(statement.parent) == "If_Stmt"
            else statement
        )
        if _calls(whole, self.names):
            raise Unchanged("a statement that assigns it calls a function")
        _whole(whole, self.gone, self.lines)

    def _read(self, reference: Base) -> None:
        """Refuse a read that is no plain read of one element."""
        if any(
            kind_of(item) == "Subscript_Triplet"
            for item in subscripts_of(reference)
        ):
            raise Unchanged("it is read by sections")
        statement = statement_of(reference)
        if kind_of(statement) not in _READING:
            raise Unchanged(f"a {kind_of(statement)} names it")
        for part in ancestors(reference):
            if part is statement:
                break
            if kind_of(part) in {"Function_Reference", "Structure_Constructor"}:
                raise Unchanged("it is an argument of a function")
            if kind_of(part) in {"Part_Ref", "Intrinsic_Function_Reference"}:
                name = str(part.items[0]).lower()
                if not self.names.array(name) and (
                    name not in ELEMENTAL or self.names.find(name) is not None
                ):
                    raise Unchanged("it is an argument of a function")


def _fold(
    scope: Procedure, execution: Base, lines: Sequence[str], names: Names
) -> tuple[list[Edit], list[ConstantArrayRecord]]:
    """The edits that read the constant arrays of a procedure as their constants, and a record for each candidate."""
    own, dummies = declarations_of(scope.node), set(dummy_names(scope.node))
    internal = part_of(scope.node, "Internal_Subprogram_Part")
    # What the internal procedures name of this one's: not what they declare themselves.
    inner: set[str] = set()
    for item in internal.content if internal is not None else ():
        if kind_of(item) in {"Subroutine_Subprogram", "Function_Subprogram"}:
            inner |= {
                str(part).lower()
                for part in walk(item)
                if kind_of(part) == "Name"
            } - set(declarations_of(item))
    assigned = {
        names_in(item.items[0])[0]
        for item in walk(execution)
        if kind_of(item) == "Assignment_Stmt" and names_in(item.items[0])
    }
    records: list[ConstantArrayRecord] = []
    arrays: list[_Array] = []
    for name, declared in sorted(own.items()):
        dtype = declared.dtype.lower().replace(" ", "")
        if (
            name not in assigned
            or name in dummies
            or declared.bounds is None
            or declared.initialized
            or declared.attributes.replace(" ", "") != "allocatable"
            or dtype not in {"integer", "logical"}
        ):
            continue
        try:
            if name in inner:
                raise Unchanged("an internal procedure names it")
            array = _Array(name, dtype == "logical", execution, lines, names)
        except _Varied:
            continue
        except Unchanged as kept:
            records.append(
                {
                    "procedure": scope.qualified,
                    "array": name,
                    "reason": str(kept),
                }
            )
            continue
        arrays.append(array)
    if not arrays:
        return [], records
    first, last = line_span(execution)
    code = Code(lines[first - 1 : last])
    # Where each line begins in the code.
    starts = [0]
    for line in code.masked.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    # What goes of all of them, and the constructs that only together they leave empty.
    gone: dict[int, Base] = {
        key: node for array in arrays for key, node in array.gone.items()
    }
    together = dict(gone)
    try:
        _emptied(together, lines, names)
        _left(together, execution)
        gone = together
    except Unchanged:
        pass  # Such a construct stays, empty.
    removed = {
        number
        for node in gone.values()
        for number in range(line_span(node)[0], line_span(node)[1] + 1)
    }
    for array in arrays:
        assert array.constant is not None
        written = (
            array.constant
            if not array.constant.startswith("-")
            else "(" + array.constant + ")"
        )
        for match in name_pattern(array.name).finditer(code.masked):
            if first + bisect_right(starts, match.start()) - 1 in removed:
                continue
            opening = code.after(match.end())
            if code.masked[opening : opening + 1] != "(":
                raise ValueError(
                    f"{scope.qualified}: {array.name} is used by more than its elements"
                )
            code.change(match.start(), code.closing(opening) + 1, written)
        records.append(
            {
                "procedure": scope.qualified,
                "array": array.name,
                "constant": array.constant,
            }
        )
    edits = [
        Edit(
            first,
            last,
            [
                line
                for number, line in enumerate(code.lines(), first)
                if number not in removed
            ],
        )
    ]
    folded = {array.name for array in arrays}
    for declaration in type_declarations(scope.node):
        others, mine = declaration.split(folded)
        if mine:
            start, end = line_span(declaration.statement)
            edits.append(
                Edit(
                    start,
                    end,
                    wrapped(
                        declaration.text(others), indent_of(lines[start - 1])
                    )
                    if others
                    else [],
                )
            )
    return edits, records


def fold_constant_arrays(
    text: str, procedures: Selected | Iterable[str], sources: Sequence[str] = ()
) -> tuple[str, list[ConstantArrayRecord]]:
    """Read the arrays of the selected procedures of one source that hold one constant as that constant.

    ``procedures`` are ``module::name`` values or globs, as in a selection;
    ``sources`` are the texts of the project's other sources, where names
    that reach a procedure through USE statements are declared. Returns the
    new text and a record for each array that was looked at (see the module).
    """
    rewrite = Rewrite.of(text, procedures)
    if rewrite is None or not re.search(r"(?i)\ballocatable\b", text):
        return text, []
    modules = Modules(text, sources)
    records: list[ConstantArrayRecord] = []
    for scope, execution in rewrite.procedures():
        edits, noted = _fold(
            scope, execution, rewrite.lines, Names(scope, modules)
        )
        rewrite.edits += edits
        records += noted
    return (rewrite.result() if rewrite.edits else text), records
