"""Write array assignments that stand outside every loop as loop nests.

A statement such as

    total = total + field(1:nx,1:ny,1:nz) * weight

is a loop nest that the source does not spell out. Entries are made from loop
nests, so in a selected procedure such a statement is replaced by its nest:

    do fort_arr1_3 = lbound(total,3), ubound(total,3)
      do fort_arr1_2 = lbound(total,2), ubound(total,2)
        do fort_arr1_1 = lbound(total,1), ubound(total,1)
          total(fort_arr1_1, fort_arr1_2, fort_arr1_3) = total(fort_arr1_1, fort_arr1_2, fort_arr1_3) + &
            field(fort_arr1_1 - (lbound(total,1)) + (1), ...) * weight
        end do
      end do
    end do

A WHERE statement (``where (mask) a = b``) is such a nest too, which asks the
mask of each element before it assigns the element. An array assignment
inside a loop needs none of this: the front end already treats its sections
as further loop dimensions.

The nest assigns element by element, in order, where the statement evaluates
its whole right-hand side first. The two agree unless the statement reads
elements it also assigns, so a statement is rewritten only when

* every name in it is declared in the project's sources, in the procedure, its
  hosts or a module that reaches it through USE statements, as a scalar or as
  an array of known rank, and no array is a pointer;
* the assigned array appears on the right only as exactly the same elements;
* the right-hand side combines scalars, whole arrays, array sections and array
  elements by operators and by intrinsic functions that apply element by
  element;
* an allocatable array that is assigned as a whole keeps its shape: it also
  appears on the right as a whole, or the right-hand side is a scalar, or the
  source declares it with its bounds and the preparation made it allocatable
  (see ``storage.keep_automatic_arrays``). Otherwise the assignment gives the
  array the shape of the right-hand side, allocating it anew where it has
  another or none: the nest runs where the array is allocated with that
  shape already, and the statement as it stands where it is not.

Anything else stays as it is, with the reason in the record.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from itertools import takewhile
from typing import NamedTuple, NotRequired

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import ancestors, children_of, kind_of
from compiler.resident.editing import (
    INDENT,
    Edit,
    Numbered,
    Prefix,
    indent_of,
    shares_lines,
    top_level_parts,
    wrapped,
)
from compiler.resident.procedures import (
    LOOP,
    Kept,
    Loop,
    Place,
    Rewrite,
    line_span,
    normalized,
    spaced,
)

from .forms import Form, strict_form
from .names import ELEMENTAL, Modules, Names, Unchanged, subscripts_of
from .specialize import Decider

_OPERATIONS = frozenset(
    {
        "Level_2_Expr",
        "Level_2_Unary_Expr",
        "Add_Operand",
        "Mult_Operand",
        "Parenthesis",
        "Level_4_Expr",
        "And_Operand",
        "Or_Operand",
        "Equiv_Operand",
    }
)


class _Section(NamedTuple):
    """The texts of the first and the last element and of the step of a dimension a reference runs over, and of
    the dimension's size where the reference runs over the whole of it."""

    first: str
    last: str
    step: str | None
    whole: str | None = None

    @property
    def extent(self) -> str:
        """The text of the number of elements the reference runs over in the dimension, from the array's bounds."""
        if self.whole is not None:
            return self.whole
        if self.step is None:
            return f"max(0, ({self.last}) - ({self.first}) + 1)"
        return f"max(0, (({self.last}) - ({self.first}) + ({self.step})) / ({self.step}))"


class LoopNest(NamedTuple):
    """The loop nest of an array assignment: its lines, its loop variables and the arrays it names."""

    lines: list[str]
    variables: list[str]
    arrays: list[str]


class LoweredArrayStatement(Place):
    """An array assignment written as a loop nest: the prefix of its loop variables, its arrays and its text."""

    lowered: bool
    tag: str
    arrays: list[str]
    text: str


ArrayStatementRecord = Kept | LoweredArrayStatement


def _operands(
    node: Base | str,
    names: Names,
    found: list[Base],
    scalar_arrays: set[str] | None = None,
    spread: bool = False,
) -> None:
    """Collect the array-valued references of an expression into ``found``; raise when it has other parts.

    With ``spread``, a SPREAD of a reference is an operand of its own.
    """
    kind = kind_of(node)
    if (
        isinstance(node, str)
        or kind.endswith("_Literal_Constant")
        or kind.startswith("Signed_")
    ):
        return
    if kind == "Name":
        if names.rank(str(node)):
            found.append(node)
    elif kind == "Part_Ref":
        base = str(node.items[0])
        if not names.rank(base):
            raise Unchanged(
                f"{base} is not an array; a function result has no known shape"
            )
        if any(
            kind_of(item) == "Subscript_Triplet" for item in subscripts_of(node)
        ):
            found.append(node)
        elif scalar_arrays is not None:
            scalar_arrays.add(base.lower())
        for item in subscripts_of(node):
            if kind_of(item) != "Subscript_Triplet":
                _scalar(item, names)
    elif kind == "Intrinsic_Function_Reference":
        function = str(node.items[0]).lower()
        if spread and function == "spread":
            found.append(node)
            return
        if function not in ELEMENTAL:
            raise Unchanged(
                f"the intrinsic {function} is not applied element by element"
            )
        for item in (
            getattr(node.items[1], "items", ())
            if node.items[1] is not None
            else ()
        ):
            if kind_of(item) == "Actual_Arg_Spec":
                raise Unchanged(
                    f"the intrinsic {function} is called with a keyword"
                )
            _operands(item, names, found, scalar_arrays, spread)
    elif kind in _OPERATIONS:
        for item in node.items:
            if item is not None:
                _operands(item, names, found, scalar_arrays, spread)
    else:
        raise Unchanged(
            "a part of the statement is neither a scalar nor an array of this file: "
            + spaced(node)
        )


def _scalar(node: Base, names: Names) -> None:
    found: list[Base] = []
    _operands(node, names, found)
    if found:
        raise Unchanged("an array is used as a subscript: " + spaced(node))


def _sections(reference: Base, names: Names) -> list[_Section]:
    """Each dimension that an array-valued reference runs over."""
    if kind_of(reference) == "Name":
        name = str(reference)
        return [
            _Section(
                f"lbound({name},{axis})",
                f"ubound({name},{axis})",
                None,
                f"size({name},{axis})",
            )
            for axis in range(1, names.rank(name) + 1)
        ]
    name = str(reference.items[0])
    result: list[_Section] = []
    subscripts = subscripts_of(reference)
    if len(subscripts) != names.rank(name):
        raise Unchanged(f"{name} is not given a subscript for each dimension")
    for axis, item in enumerate(subscripts, 1):
        if kind_of(item) == "Subscript_Triplet":
            first, last, step = item.items
            result.append(
                _Section(
                    f"lbound({name},{axis})" if first is None else str(first),
                    f"ubound({name},{axis})" if last is None else str(last),
                    None if step is None else str(step),
                    f"size({name},{axis})"
                    if all(part is None for part in item.items)
                    else None,
                )
            )
    return result


def _element(reference: Base, positions: Iterable[str]) -> str:
    """The element of an array-valued reference that belongs to the given position in each dimension."""
    if kind_of(reference) == "Name":
        return f"{reference}({', '.join(positions)})"
    positions = iter(positions)
    return (
        f"{reference.items[0]}("
        + ", ".join(
            next(positions)
            if kind_of(item) == "Subscript_Triplet"
            else str(item)
            for item in subscripts_of(reference)
        )
        + ")"
    )


def _position(variable: str, target: _Section, source: _Section) -> str:
    """Where a section stands when the assigned section stands at ``variable``."""
    if normalized(target.step or "1") == normalized(source.step or "1"):
        if normalized(target.first) == normalized(source.first):
            return variable
        return f"{variable} - ({target.first}) + ({source.first})"
    steps = f"(({variable} - ({target.first})) / ({target.step or 1}))"
    return f"({source.first}) + {steps} * ({source.step or 1})"


def loop_nest(
    statement: Base,
    names: Names,
    number: int,
    indent: str,
    prefix: str = Prefix.ARRAY_NEST,
    shaped: Collection[str] = (),
    otherwise: Sequence[str] | None = None,
) -> LoopNest | None:
    """The loop nest for one array assignment, or None when the statement assigns no array of this file.

    Its loop variables are ``<prefix><number>_<dimension>``. ``shaped`` are the
    allocatable arrays whose shape no assignment changes. A WHERE statement
    assigns where its mask holds: the nest asks the mask of each element.
    The mask is evaluated before any element is assigned, so it may read of
    the assigned array only the element that is assigned. An allocatable
    array assigned as a whole may get the shape of the right-hand side
    anew: given the lines of the statement as it stands (``otherwise``),
    the nest runs where the array has that shape and the statement where
    it does not (see ``_where_shaped``); without them it stays.
    """
    mask = None
    if kind_of(statement) == "Where_Stmt":
        mask, statement = statement.items
    target, _, value = statement.items
    kind = kind_of(target)
    if kind == "Name":
        if not names.array(str(target)):
            return None
    elif kind == "Part_Ref":
        if not names.array(str(target.items[0])) or not any(
            kind_of(item) == "Subscript_Triplet"
            for item in subscripts_of(target)
        ):
            return None
    else:
        return None
    name = str(target if kind == "Name" else target.items[0]).lower()
    if names.private(name):
        return None
    _operands(target, names, [])
    operands: list[Base] = []
    scalar_arrays: set[str] = set()
    _operands(value, names, operands, scalar_arrays)
    masking: list[Base] = []
    if mask is not None:
        _operands(mask, names, masking, scalar_arrays)
    whole = kind == "Name"
    # An element of the target, read anywhere in the value or the mask, a subscript included, would be read after
    # the nest has changed it.
    if name in scalar_arrays or any(
        str(reference.items[0]).lower() == name
        and not any(
            kind_of(item) == "Subscript_Triplet"
            for item in subscripts_of(reference)
        )
        for part in (value, mask)
        if part is not None
        for reference in walk(part, Fortran2003.Part_Ref)
    ):
        raise Unchanged(
            f"it reads scalar elements of {name} while assigning to it"
        )
    for operand in (*operands, *masking):
        own = str(
            operand if kind_of(operand) == "Name" else operand.items[0]
        ).lower()
        if own == name and normalized(operand) != normalized(target):
            raise Unchanged(
                f"it reads other elements of {name} than it assigns"
            )
    # An assignment under a mask keeps the shape of what it assigns.
    reshaping = (
        mask is None
        and whole
        and names.allocatable(name)
        and name not in shaped
        and bool(operands)
        and not any(normalized(item) == name for item in operands)
    )
    if reshaping and otherwise is None:
        raise Unchanged(f"it may give {name} a new shape")
    ranges = _sections(target, names)
    variables = [
        f"{prefix}{number}_{axis}" for axis in range(1, len(ranges) + 1)
    ]
    text = _elements_of(spaced(value), operands, names, variables, ranges)
    assigned = f"{_element(target, variables)} = {text}"
    if mask is not None:
        assigned = f"if ({_elements_of(spaced(mask), masking, names, variables, ranges)}) {assigned}"
    inner = indent + INDENT if reshaping else indent
    lines: list[str] = []
    for depth, (variable, (first, last, step, _)) in enumerate(
        reversed(list(zip(variables, ranges, strict=True)))
    ):
        lines += wrapped(
            f"do {variable} = {first}, {last}" + (f", {step}" if step else ""),
            inner + INDENT * depth,
        )
    lines += wrapped(assigned, inner + INDENT * len(ranges))
    lines += [
        inner + INDENT * depth + "end do\n"
        for depth in reversed(range(len(ranges)))
    ]
    if reshaping and otherwise is not None:
        flag = f"{prefix}{number}_fit"
        extents = [section.extent for section in _sections(operands[0], names)]
        lines = _where_shaped(
            str(target), extents, flag, indent, lines, otherwise
        )
        variables.append(flag)
    arrays = sorted(
        {
            name,
            *(
                str(item if kind_of(item) == "Name" else item.items[0]).lower()
                for item in (*operands, *masking)
            ),
        }
    )
    return LoopNest(lines, variables, arrays)


class _Allocated(Decider):
    """Decides conditions for the case that an array is allocated."""

    def __init__(self, name: str) -> None:
        self.name = name

    def atom(self, node: Base) -> bool | None:
        asked = (
            kind_of(node) == "Intrinsic_Function_Reference"
            and str(node.items[0]).lower() == "allocated"
            and [str(item).lower() for item in children_of(node.items[1])]
            == [self.name]
        )
        return True if asked else None


def _allocates(node: Base, name: str, top: Base) -> bool:
    """Whether a statement runs only where the array ``name`` is not allocated: a condition of the IF statement it
    is, or of the branch of an IF construct below ``top`` that it stands in, does not hold where it is.

    There an assignment to the whole array allocates it every time, and a
    nest that runs only where it is allocated would never run.
    """
    decider = _Allocated(name)
    if kind_of(node) == "If_Stmt" and decider.decide(node.items[0]) is False:
        return True
    for child, construct in zip(
        (node, *ancestors(node)), ancestors(node), strict=False
    ):
        if construct is top:
            break
        if kind_of(construct) != "If_Construct":
            continue
        place = next(
            index
            for index, item in enumerate(construct.content)
            if item is child
        )
        header = next(
            (
                item
                for item in reversed(construct.content[:place])
                if kind_of(item)
                in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}
            ),
            None,
        )
        if (
            header is not None
            and kind_of(header) != "Else_Stmt"
            and decider.decide(header.items[0]) is False
        ):
            return True
    return False


def _deeper(lines: Sequence[str]) -> list[str]:
    """Lines of a statement one level deeper; as they are where a character constant may go on in the next."""
    return (
        list(lines)
        if any("'" in line or '"' in line for line in lines)
        else [INDENT + line for line in lines]
    )


def _where_shaped(
    name: str,
    extents: Sequence[str],
    flag: str,
    indent: str,
    nest: Sequence[str],
    otherwise: Sequence[str],
) -> list[str]:
    """The nest of an assignment to the whole of an allocatable array, where the array has the shape that the
    right-hand side gives it already, and the statement ``otherwise``: it allocates the array anew.

    The extents are asked of the array only where it is allocated, and of
    the right-hand side through the bounds of its arrays, so that the
    question reads no value of either.
    """
    fits = " .and. ".join(
        f"size({name},{axis}) == {extent}"
        for axis, extent in enumerate(extents, 1)
    )
    return [
        f"{indent}{flag} = 0\n",
        *wrapped(f"if (allocated({name})) then", indent),
        *wrapped(f"if ({fits}) {flag} = 1", indent + INDENT),
        f"{indent}end if\n",
        *wrapped(f"if ({flag} == 1) then", indent),
        *nest,
        f"{indent}else\n",
        *otherwise,
        f"{indent}end if\n",
    ]


def _elements_of(
    text: str,
    operands: Sequence[Base],
    names: Names,
    variables: Sequence[str],
    ranges: Sequence[_Section],
) -> str:
    """An array expression's text with each of its array-valued ``operands`` replaced by the element that belongs
    to the nest's position, the assigned section running over ``ranges`` with ``variables``.

    An operand may be a SPREAD of a reference along a constant dimension:
    its element is the reference's at the position without that dimension.
    """
    replaced: dict[str, str] = {}
    for operand in operands:
        source, dimension = (
            _spread(operand, names)
            if kind_of(operand) == "Intrinsic_Function_Reference"
            else (operand, 0)
        )
        mine = [
            (variable, section)
            for axis, (variable, section) in enumerate(
                zip(variables, ranges, strict=True), 1
            )
            if axis != dimension
        ]
        own = _sections(source, names)
        if len(own) != len(mine) or len(mine) != len(ranges) - bool(dimension):
            raise Unchanged(
                "its arrays do not have the same number of dimensions: "
                + spaced(operand)
            )
        key = spaced(operand)
        replaced[key] = _element(
            source,
            [
                _position(variable, section, other)
                for (variable, section), other in zip(mine, own, strict=True)
            ],
        )
        if key not in text:
            raise Unchanged("the statement could not be taken apart")
    return _substituted(text, replaced)


def _substituted(text: str, replaced: dict[str, str]) -> str:
    """``text`` with each key of ``replaced`` written as its value, the longest first."""
    if not replaced:
        return text
    # Longer references first: a section holds its array's name.
    pattern = "|".join(
        r"(?<![\w%])"
        + re.escape(key)
        + (r"(?!\w)(?!\s*\()" if re.fullmatch(r"\w+", key) else "")
        for key in sorted(replaced, key=len, reverse=True)
    )
    return re.sub(pattern, lambda match: replaced[match.group(0)], text)


def _spread(call: Base, names: Names) -> tuple[Base, int]:
    """The reference that a SPREAD repeats and the dimension it repeats it along, a constant."""
    arguments = _arguments(call, ("source", "dim", "ncopies"))
    source, dimension = arguments.get("source"), arguments.get("dim")
    if (
        source is None
        or dimension is None
        or kind_of(dimension) != "Int_Literal_Constant"
        or kind_of(source) not in {"Name", "Part_Ref"}
        or not names.rank(
            str(source if kind_of(source) == "Name" else source.items[0])
        )
    ):
        raise Unchanged(
            "a SPREAD repeats no array along a constant dimension: "
            + spaced(call)
        )
    return source, int(str(dimension))


def _arguments(call: Base, keywords: Sequence[str]) -> dict[str, Base]:
    """The arguments of an intrinsic reference by their keywords, the positional ones in the order of ``keywords``."""
    given = (
        getattr(call.items[1], "items", ()) if call.items[1] is not None else ()
    )
    found: dict[str, Base] = {}
    for index, item in enumerate(given):
        if kind_of(item) == "Actual_Arg_Spec":
            keyword, value = str(item.items[0]).lower(), item.items[1]
        elif index < len(keywords) and not found.keys() - set(keywords[:index]):
            keyword, value = keywords[index], item
        else:
            raise Unchanged(
                "an intrinsic has arguments it does not take: " + spaced(call)
            )
        if keyword not in keywords or keyword in found:
            raise Unchanged(
                "an intrinsic has arguments it does not take: " + spaced(call)
            )
        found[keyword] = value
    return found


def _assignments(
    nodes: Iterable[Base],
) -> Iterator[tuple[Base, Base | None, Base]]:
    """``(statement node, condition, assignment)`` for the assignments that stand in no loop nest.

    Those are the ones outside every loop, in IF branches too, and those in the
    body of a loop that holds a loop nest beside other statements: such a loop
    runs around nests, and an array assignment in its body is one more of them.
    """
    for node in nodes:
        kind = kind_of(node)
        if kind == "If_Construct":
            yield from _assignments(node.content)
        elif (loop := Loop.of(node)) is not None:
            if loop.runs_around_nests():
                yield from _assignments(node.content)
        elif kind == "If_Stmt" and kind_of(node.items[1]) == "Assignment_Stmt":
            yield node, node.items[0], node.items[1]
        elif kind in {"Assignment_Stmt", "Where_Stmt"}:
            yield node, None, node


def lower_array_statements(
    text: str,
    procedures: Iterable[str],
    sources: Sequence[str] = (),
    shaped: Collection[tuple[str, str]] = (),
) -> tuple[str, list[ArrayStatementRecord]]:
    """Rewrite the array assignments outside loops in the selected procedures of one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources: a name that
    reaches the procedure through USE statements is looked up in the module
    that declares it. ``shaped`` are the ``(procedure, array)`` pairs of the
    allocatable arrays that the source declares with their bounds: a
    statement that assigns one as a whole assigns values of its shape.
    Returns the new text and one record per array assignment found: its
    ``procedure`` and ``line``, and the ``reason`` it stays, or ``lowered``
    with ``tag``, the prefix of the nest's loop variables, the ``arrays`` it
    names and its ``text`` as the audit of host statements writes it. An
    array that is working storage of the procedure itself (a local array
    without ALLOCATABLE, SAVE or TARGET) is not looked at.
    """
    rewrite = Rewrite.of(text, procedures)
    if rewrite is None:
        return text, []
    lines, edits = rewrite.lines, rewrite.edits
    records: list[ArrayStatementRecord] = []
    numbers = Numbered(Prefix.ARRAY_NEST)
    modules = Modules(text, sources)
    for scope, execution in rewrite.procedures():
        names = Names(scope, modules)
        own = {
            array for procedure, array in shaped if procedure == scope.qualified
        }
        added: list[str] = []
        for node, condition, statement in _assignments(execution.content):
            first, last = line_span(node)
            record: Place = {"procedure": scope.qualified, "line": first}
            indent = indent_of(lines[first - 1])
            # Where the statement may give the array a new shape, it runs as it stands, a level deeper; where it can
            # only allocate the array, it stays as it is.
            inner = indent + (INDENT if condition is not None else "")
            otherwise = (
                wrapped(spaced(statement), inner + INDENT)
                if condition is not None
                else _deeper(lines[first - 1 : last])
            )
            target = (
                statement.items[1].items[0]
                if kind_of(statement) == "Where_Stmt"
                else statement.items[0]
            )
            if kind_of(target) == "Name" and _allocates(
                node, str(target).lower(), execution
            ):
                otherwise = None
            try:
                if getattr(
                    node.item, "label", None
                ) is not None or shares_lines(lines[first - 1 : last]):
                    if (
                        loop_nest(statement, names, 0, indent, shaped=own)
                        is None
                    ):
                        continue
                    raise Unchanged(
                        "it is labelled or shares its line with another statement"
                    )
                made = loop_nest(
                    statement,
                    names,
                    numbers.next,
                    inner,
                    shaped=own,
                    otherwise=otherwise,
                )
            except Unchanged as reason:
                records.append({**record, "reason": str(reason)})
                continue
            if made is None:
                continue
            nest = made.lines
            if condition is not None:
                nest = [
                    *wrapped(f"if ({condition}) then", indent),
                    *nest,
                    indent + "end if\n",
                ]
            edits.append(Edit(first, last, nest))
            added.extend(made.variables)
            records.append(
                {
                    **record,
                    "lowered": True,
                    "tag": f"{numbers.fresh()}_",
                    "arrays": made.arrays,
                    "text": spaced(node),
                }
            )
        rewrite.declare(
            scope.node,
            [f"integer :: {', '.join(added)}"] if added else [],
            wrap=True,
        )
    return rewrite.result(), records


# The reductions of arrays that a nest may hold, with the keywords of their arguments.
_REDUCTIONS: dict[str, tuple[str, ...]] = {
    "sum": ("array", "dim", "mask"),
    "dot_product": ("vector_a", "vector_b"),
    "count": ("mask", "dim", "kind"),
    "any": ("mask", "dim"),
    "all": ("mask", "dim"),
    "maxval": ("array", "dim", "mask"),
    "minval": ("array", "dim", "mask"),
}
# The reductions whose result no order of the elements changes, with the operator of a ``!$fort reduction`` line
# that says so; a sum is one where it adds integers.
_ORDER_FREE = {
    "count": "+",
    "any": ".or.",
    "all": ".and.",
    "maxval": "max",
    "minval": "min",
}
# The words of a type's text that name no constant.
_TYPE_WORDS = frozenset({"real", "integer", "double", "precision", "kind"})
# The intrinsic functions whose result has the type of their arguments, element by element.
_TYPE_KEEPING = frozenset(
    {
        "abs",
        "min",
        "max",
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "sign",
        "mod",
        "modulo",
        "spread",
    }
)


class SectionOperationRecord(Place):
    """A statement in a nest that operates on sections of run-time extent: what became loops, or why it stays."""

    loops: NotRequired[list[str]]
    reason: NotRequired[str]


class _Written(NamedTuple):
    """The lines that compute one statement's array operations, their loop variables and their declarations."""

    lines: list[str]
    variables: list[str]
    declarations: list[str]
    loops: list[str]


def _affine(text: str, names: Names) -> Form | None:
    """The strict form of a bound (see ``forms.form_of``); None where it has none.

    A named integer constant counts as a constant whose value is not known here.
    """
    form = strict_form(text)
    if form is None:
        return None
    constants = {
        name
        for name in form.names()
        if (found := names.find(name)) is not None
        and found.bounds is None
        and "parameter" in found.attributes
    }
    return form.given({name: Form() for name in constants})


def _constant_extent(section: _Section, names: Names) -> bool:
    """Whether a dimension that a reference runs over has an extent the compiler knows: the front end takes it."""
    first, last = _affine(section.first, names), _affine(section.last, names)
    if (
        first is None
        or last is None
        or (section.step is not None and _affine(section.step, names) is None)
    ):
        return False
    return not last.plus(first, -1).terms


def _declared_shape(reference: Base, names: Names) -> list[_Section]:
    """Each dimension that a reference runs over, with the bounds its declaration gives where it names none."""
    name = str(
        reference if kind_of(reference) == "Name" else reference.items[0]
    )
    found = names.find(name)
    bounds = (
        [
            found.bounds[start:end]
            for start, end in top_level_parts(found.bounds, ",")
        ]
        if found is not None and found.bounds
        else []
    )
    declared = [
        (part.split(":", 1) if ":" in part else ["1", part]) for part in bounds
    ]
    sections = _sections(reference, names)
    axes = (
        [
            axis
            for axis, item in enumerate(subscripts_of(reference))
            if kind_of(item) == "Subscript_Triplet"
        ]
        if kind_of(reference) == "Part_Ref"
        else list(range(len(sections)))
    )
    shaped: list[_Section] = []
    for axis, section in zip(axes, sections, strict=True):
        low, high = declared[axis] if axis < len(declared) else ("", "")
        shaped.append(
            _Section(
                low if section.first.startswith("lbound(") else section.first,
                high if section.last.startswith("ubound(") else section.last,
                section.step,
            )
        )
    return shaped


def _runs_long(operands: Sequence[Base], names: Names) -> bool:
    """Whether some dimension that the operands run over has an extent that is no constant the compiler knows."""
    for operand in operands:
        source = (
            _spread(operand, names)[0]
            if kind_of(operand) == "Intrinsic_Function_Reference"
            else operand
        )
        if not all(
            _constant_extent(section, names)
            for section in _declared_shape(source, names)
        ):
            return True
    return False


def _element_type(arguments: Iterable[Base], names: Names) -> str:
    """The type of a scalar that holds what the elements of array expressions combine to, as a declaration
    writes it."""
    reals: list[tuple[str, str]] = []
    integers: list[tuple[str, str]] = []
    written: dict[str, str] = {}
    literal = False

    def visit(node: Base) -> None:
        nonlocal literal
        kind = kind_of(node)
        if kind == "Real_Literal_Constant":
            literal = True
        elif kind in {"Name", "Part_Ref"}:
            name = str(node if kind == "Name" else node.items[0]).lower()
            found = names.find(name)
            if found is None:
                raise Unchanged(
                    f"{name} is not declared in the project's sources with all its attributes"
                )
            dtype = normalized(found.dtype)
            written[dtype] = found.dtype
            if dtype.startswith(("real", "doubleprecision")):
                reals.append((name, dtype))
            elif dtype.startswith("integer"):
                integers.append((name, dtype))
            else:
                raise Unchanged(
                    f"{name} is of a type a sum of its elements is not written for: {found.dtype}"
                )
        elif kind == "Intrinsic_Function_Reference":
            function = str(node.items[0]).lower()
            if function not in _TYPE_KEEPING:
                raise Unchanged(
                    f"the type of what the intrinsic {function} gives is not followed"
                )
            arguments = (
                getattr(node.items[1], "items", ())
                if node.items[1] is not None
                else ()
            )
            for item in arguments[:1] if function == "spread" else arguments:
                visit(
                    item.items[1]
                    if kind_of(item) == "Actual_Arg_Spec"
                    else item
                )
        elif kind in _OPERATIONS or kind == "Actual_Arg_Spec":
            for item in node.items:
                if isinstance(item, Base):
                    visit(item)

    for argument in arguments:
        visit(argument)
    for found in (reals, integers):
        if found:
            if len({dtype for _name, dtype in found}) != 1:
                raise Unchanged(
                    "the elements combine numbers of different kinds"
                )
            # The type as the declaration writes it, which names its kind where the procedure sees that name.
            dtype = written[found[0][1]]
            unseen = [
                name
                for name in re.findall(r"[a-z_]\w*", dtype.lower())
                if name not in _TYPE_WORDS and names.find(name) is None
            ]
            if unseen:
                raise Unchanged(
                    f"the kind of the elements, {dtype}, has no name in the procedure"
                )
            return dtype
    raise Unchanged(
        "the elements have no type of a declared variable"
        if literal
        else "the elements are no numbers"
    )


def _reduction(
    call: Base, names: Names, number: int, indent: str, alone: bool = False
) -> _Written | None:
    """The loops that compute an array reduction into a scalar, the ``number``-th of the source; None where the
    front end takes it as it is, a SUM or DOT_PRODUCT of a short section of known extent.

    With ``alone`` the loops stand outside every nest and only accumulate: a
    ``!$fort reduction`` line before them says so where no order of the
    elements changes the result. A MAXVAL or MINVAL of reals passes over a
    NaN element, as GNU Fortran's does; where its loops end on the value they
    start from, the elements may have been NaNs and infinities alone, of which
    the intrinsic gives a NaN or the infinity, and it is asked again. In a
    nest, where that cannot be, it stays as it is.
    """
    function = str(call.items[0]).lower()
    keywords = _REDUCTIONS[function]
    given = children_of(call.items[1])
    if (
        keywords[1] == "dim"
        and len(given) > 1
        and kind_of(given[1]) != "Actual_Arg_Spec"
        and _logical(given[1], names)
    ):
        # The form without DIM: a LOGICAL second argument is the mask.
        keywords = tuple(keyword for keyword in keywords if keyword != "dim")
    arguments = _arguments(call, keywords)
    if "dim" in arguments or "kind" in arguments:
        raise Unchanged(
            f"{function} with DIM or KIND gives no scalar of its own type"
        )
    if function == "dot_product":
        parts = [arguments.get("vector_a"), arguments.get("vector_b")]
    elif function in {"sum", "maxval", "minval"}:
        parts = [arguments.get("array"), arguments.get("mask")]
    else:
        parts = [arguments.get("mask")]
    if parts[0] is None or (function == "dot_product" and parts[1] is None):
        raise Unchanged(f"{function} is not given all its arrays")
    operands = [[] if part is None else _found(part, names) for part in parts]
    if any(
        part is not None and not found
        for part, found in zip(parts, operands, strict=True)
    ):
        raise Unchanged(f"{function} is not given arrays")
    short = function == "dot_product" or (
        function == "sum" and parts[1] is None
    )
    if short and not _runs_long(
        [item for found in operands for item in found], names
    ):
        return None
    reference = next(
        (
            item
            for item in operands[0]
            if kind_of(item) != "Intrinsic_Function_Reference"
        ),
        None,
    )
    if reference is None:
        raise Unchanged(f"{function} is given only repeated arrays")
    ranges = _sections(reference, names)
    value = f"{Prefix.SECTION_LOOP}{number}"
    variables = [f"{value}_{axis}" for axis in range(1, len(ranges) + 1)]
    elements = [
        None
        if part is None
        else _elements_of(spaced(part), found, names, variables, ranges)
        for part, found in zip(parts, operands, strict=True)
    ]
    again: list[str] = []
    if function in {"sum", "maxval", "minval"}:
        dtype = _element_type(parts[:1], names)
        integer = normalized(dtype).startswith("integer")
        first, adds = _accumulation(function, value, elements[0], integer)
        taken = elements[1]
        if function != "sum" and not integer:
            if not alone:
                raise Unchanged(
                    f"{function} of reals in a nest: its loops cannot give the NaN or the infinity it gives "
                    "where it takes no other element"
                )
            compared = f"({elements[0]}) == ({elements[0]})"
            taken = compared if taken is None else f"({taken}) .and. {compared}"
            again = wrapped(
                f"if ({value} == {first}) {value} = {spaced(call)}", indent
            )
        if taken is not None:
            adds = f"if ({taken}) {adds}"
        declaration = f"{dtype} :: {value}"
    elif function == "dot_product":
        first, adds = (
            "0",
            f"{value} = {value} + ({elements[0]}) * ({elements[1]})",
        )
        declaration = f"{_element_type(parts, names)} :: {value}"
    elif function == "count":
        first, adds, declaration = (
            "0",
            f"if ({elements[0]}) {value} = {value} + 1",
            f"integer :: {value}",
        )
    elif function == "any":
        first, adds, declaration = (
            ".false.",
            f"if ({elements[0]}) {value} = .true.",
            f"logical :: {value}",
        )
    else:
        first, adds, declaration = (
            ".true.",
            f"if (.not. ({elements[0]})) {value} = .false.",
            f"logical :: {value}",
        )
    lines = wrapped(f"{value} = {first}", indent)
    operator = _ORDER_FREE.get(function) or (
        "+" if declaration.lower().startswith("integer") else None
    )
    if alone and operator is not None:
        lines.append(f"{indent}!$fort reduction({operator}: {value})\n")
    for depth, (variable, (low, high, step, _)) in enumerate(
        reversed(list(zip(variables, ranges, strict=True)))
    ):
        lines += wrapped(
            f"do {variable} = {low}, {high}" + (f", {step}" if step else ""),
            indent + INDENT * depth,
        )
    lines += wrapped(adds, indent + INDENT * len(ranges))
    lines += [
        indent + INDENT * depth + "end do\n"
        for depth in reversed(range(len(ranges)))
    ]
    return _Written([*lines, *again], variables, [declaration], [function])


def _logical(node: Base, names: Names) -> bool:
    """Whether an expression is LOGICAL: a comparison, a logical operation or constant, or a LOGICAL variable."""
    kind = kind_of(node)
    if kind == "Parenthesis":
        return _logical(node.items[1], names)
    if kind in {
        "Level_4_Expr",
        "And_Operand",
        "Or_Operand",
        "Equiv_Operand",
        "Logical_Literal_Constant",
    }:
        return True
    if kind in {"Name", "Part_Ref"}:
        found = names.find(str(node if kind == "Name" else node.items[0]))
        return found is not None and normalized(found.dtype).startswith(
            "logical"
        )
    return False


def _accumulation(
    function: str, value: str, element: str, integer: bool
) -> tuple[str, str]:
    """The first value of a SUM, MAXVAL or MINVAL and the statement that takes an element into it.

    The first value is what GNU Fortran gives for no element: zero for SUM,
    the negative number of the greatest magnitude of the type for MAXVAL
    (one less than ``-huge`` for an INTEGER), ``huge`` for MINVAL.
    """
    if function == "sum":
        return "0", f"{value} = {value} + ({element})"
    if function == "maxval":
        return f"-huge({value})" + (
            " - 1" if integer else ""
        ), f"{value} = max({value}, ({element}))"
    return f"huge({value})", f"{value} = min({value}, ({element}))"


def _found(part: Base, names: Names) -> list[Base]:
    """The array-valued operands of an argument, SPREAD calls among them."""
    found: list[Base] = []
    _operands(part, names, found, spread=True)
    return found


def _outermost_reductions(value: Base) -> list[Base]:
    """The array reductions in an expression that stand in no other one, in the order of the source."""
    calls = [
        node
        for node in walk(value)
        if kind_of(node) == "Intrinsic_Function_Reference"
        and str(node.items[0]).lower() in _REDUCTIONS
    ]
    return [
        call
        for call in calls
        if not any(other is not call and call in walk(other) for other in calls)
    ]


def _section_statement(
    statement: Base,
    names: Names,
    numbers: Numbered,
    indent: str,
    nested: bool = True,
) -> _Written | None:
    """What computes one assignment whose array operations the front end cannot take: the loops of its
    reductions, then the statement, or, in a nest, the loops it stands for; None where it holds no such operation.

    Outside every nest the loops of a reduction are nests of their own, and
    an array assignment is ``lower_array_statements``'s.
    """
    written = _Written([], [], [], [])
    text = spaced(statement)
    for call in _outermost_reductions(statement.items[2]):
        reduced = _reduction(
            call, names, numbers.next, indent, alone=not nested
        )
        if reduced is None:
            continue
        numbers.take()
        key = spaced(call)
        if key not in text:
            raise Unchanged("the statement could not be taken apart")
        text = text.replace(key, f"{Prefix.SECTION_LOOP}{numbers.taken}", 1)
        written = _Written(
            [*written.lines, *reduced.lines],
            [*written.variables, *reduced.variables],
            [*written.declarations, *reduced.declarations],
            [*written.loops, *reduced.loops],
        )
    if not nested:
        return (
            _Written([*written.lines, *wrapped(text, indent)], *written[1:])
            if written.lines
            else None
        )
    assignment = (
        Fortran2003.Assignment_Stmt(text) if written.lines else statement
    )
    target = assignment.items[0]
    sections: list[Base] = []
    if kind_of(target) == "Part_Ref" and any(
        kind_of(item) == "Subscript_Triplet" for item in subscripts_of(target)
    ):
        sections.append(target)
        sections += [
            item
            for item in walk(assignment.items[2])
            if kind_of(item) == "Part_Ref"
            and any(
                kind_of(sub) == "Subscript_Triplet"
                for sub in subscripts_of(item)
            )
        ]
    partial = [
        item
        for item in sections
        if any(
            kind_of(sub) == "Subscript_Triplet" and any(sub.items)
            for sub in subscripts_of(item)
        )
    ]
    if partial and _runs_long(partial, names):
        made = loop_nest(
            assignment,
            names,
            numbers.take(),
            indent,
            prefix=Prefix.SECTION_LOOP,
        )
        if made is None:
            raise Unchanged("it assigns no array of this file")
        return _Written(
            [*written.lines, *made.lines],
            [*written.variables, *made.variables],
            written.declarations,
            [*written.loops, "assignment"],
        )
    if not written.lines:
        return None
    return _Written([*written.lines, *wrapped(text, indent)], *written[1:])


def _in_nest(node: Base, top: Base) -> bool:
    """Whether a statement stands in a loop below ``top`` that may be a nest: no loop around it calls anything."""
    loops = [
        above
        for above in takewhile(lambda above: above is not top, ancestors(node))
        if kind_of(above) == LOOP
    ]
    return bool(loops) and not any(
        kind_of(item) == "Call_Stmt" for item in walk(loops[-1])
    )


def lower_section_operations(
    text: str, procedures: Iterable[str], sources: Sequence[str] = ()
) -> tuple[str, list[SectionOperationRecord]]:
    """Write the array operations of run-time extent in the nests of the selected procedures as the loops they are.

    The front end takes a section in a nest only where its extent is a
    constant it knows: ``sum(w(i-1:i+1))`` is the sum of three elements. One
    that runs over what the run decides cannot be, nor COUNT, ANY and ALL of
    any extent. In the body of a loop, an assignment such as::

        rate = rate + sum(a(:,k)) * dz(k)

    gets the loops that compute its reduction into a scalar before it, which
    add the elements in the order of the array, as GNU Fortran does::

        fort_aop1 = 0
        do fort_aop1_1 = lbound(a,1), ubound(a,1)
          fort_aop1 = fort_aop1 + (a(fort_aop1_1, k))
        end do
        rate = rate + fort_aop1 * dz(k)

    SUM, MAXVAL and MINVAL (each also with MASK), DOT_PRODUCT, COUNT, ANY
    and ALL of expressions that combine sections element by element are
    written so, a SPREAD of a section along a constant dimension among them.
    MAXVAL and MINVAL start from what GNU Fortran gives for no element; one
    of reals is written so outside nests only, where the intrinsic answers
    the few cases its loops cannot (see ``_reduction``). An array assignment
    of run-time extent becomes the loops it stands for (see ``loop_nest``).

    Outside every nest (outside loops, and in loops that run around nests)
    the loops of a reduction are a nest of their own, which accumulates a
    scalar and nothing else (see ``compiler.resident.reductions``). Where no
    order of the elements changes the result (MAXVAL, MINVAL, COUNT, ANY,
    ALL, and a SUM or DOT_PRODUCT of integers), a ``!$fort reduction`` line
    before the nest says so; the order of a sum of reals is the source's to
    leave free. An array assignment there is ``lower_array_statements``'s,
    and a loop that calls a procedure is host code. ``procedures`` are
    ``module::name`` values or globs, as in a selection; ``sources`` are the
    texts of the project's other sources. Returns the new text and a record
    per statement that holds such an operation: the ``loops`` it became, or
    the ``reason`` it stays as it is.
    """
    rewrite = Rewrite.of(text, procedures)
    if rewrite is None:
        return text, []
    lines, edits = rewrite.lines, rewrite.edits
    records: list[SectionOperationRecord] = []
    numbers = Numbered(Prefix.SECTION_LOOP)
    modules = Modules(text, sources)
    for scope, execution in rewrite.procedures():
        names = Names(scope, modules)
        outside = {
            id(item)
            for found in _assignments(execution.content)
            for item in (found[0], found[2])
        }
        integers: list[str] = []
        declarations: list[str] = []
        for node in walk(execution):
            kind = kind_of(node)
            condition, statement = (
                (node.items[0], node.items[1])
                if kind == "If_Stmt"
                else (None, node)
            )
            # A statement of its own: not the action of a one-line IF (taken with it), WHERE or FORALL.
            nested = id(node) not in outside
            if (
                kind_of(statement) != "Assignment_Stmt"
                or getattr(node, "item", None) is None
                or nested
                and not _in_nest(node, execution)
            ):
                continue
            first, last = line_span(node)
            indent = indent_of(lines[first - 1])
            taken = numbers.taken
            try:
                written = _section_statement(
                    statement,
                    names,
                    numbers,
                    indent + (INDENT if condition is not None else ""),
                    nested,
                )
                if written is not None and (
                    getattr(node.item, "label", None) is not None
                    or shares_lines(lines[first - 1 : last])
                ):
                    raise Unchanged(
                        "it is labelled or shares its line with another statement"
                    )
            except Unchanged as reason:
                numbers.taken = taken
                if (
                    _outermost_reductions(statement.items[2])
                    or nested
                    and any(
                        kind_of(item) == "Subscript_Triplet" and any(item.items)
                        for item in walk(statement)
                    )
                ):
                    records.append(
                        {
                            "procedure": scope.qualified,
                            "line": first,
                            "reason": str(reason),
                        }
                    )
                continue
            if written is None:
                continue
            body = written.lines
            if condition is not None:
                body = [
                    *wrapped(f"if ({condition}) then", indent),
                    *body,
                    indent + "end if\n",
                ]
            edits.append(Edit(first, last, body))
            integers += written.variables
            declarations += written.declarations
            records.append(
                {
                    "procedure": scope.qualified,
                    "line": first,
                    "loops": written.loops,
                }
            )
        counters = [f"integer :: {', '.join(integers)}"] if integers else []
        rewrite.declare(scope.node, [*counters, *declarations], wrap=True)
    return rewrite.result(), records
