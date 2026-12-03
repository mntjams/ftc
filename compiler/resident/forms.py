"""Integer expressions of the source as sums of whole multiples of their parts, to compare bounds and subscripts.

A part is a name, the least or the greatest of several forms (``min``,
``max``), or any other expression that is no sum, difference or multiple: it
counts as equal to another with the same text. A strict form has names and
integer constants for its parts and nothing else, as the front end takes the
bounds of a section.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache

from fparser.two import Fortran2003
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.syntax import kind_of, parse_fortran_once, parser
from compiler.resident.names import Unchanged
from compiler.resident.procedures import names_in, normalized

# How deep the least and the greatest of forms are opened to compare two forms.
_CHOICES_OPENED = 6
# The texts of bounds whose strict forms are kept: a source's bounds repeat.
_KEPT_FORMS = 1024


class Form:
    """An integer expression as a sum of whole multiples of its parts, and a constant."""

    def __init__(
        self,
        terms: Mapping[str, int] | None = None,
        constant: int = 0,
        inside: Mapping[str, frozenset[str]] | None = None,
        choices: Mapping[str, tuple[str, tuple[Form, ...]]] | None = None,
    ) -> None:
        self.terms = {
            part: factor for part, factor in (terms or {}).items() if factor
        }
        self.constant = constant
        # The names in each part, and what a part is the least or the greatest of.
        self.inside = {part: (inside or {})[part] for part in self.terms}
        self.choices = {
            part: choice
            for part, choice in (choices or {}).items()
            if part in self.terms
        }

    def plus(self, other: Form, factor: int = 1) -> Form:
        terms = dict(self.terms)
        for part, count in other.terms.items():
            terms[part] = terms.get(part, 0) + factor * count
        return Form(
            terms,
            self.constant + factor * other.constant,
            {**self.inside, **other.inside},
            {**self.choices, **other.choices},
        )

    def times(self, factor: int) -> Form:
        return Form(
            {part: factor * count for part, count in self.terms.items()},
            factor * self.constant,
            self.inside,
            self.choices,
        )

    def names(self) -> set[str]:
        return {name for names in self.inside.values() for name in names}

    def only(self, part: str) -> Form:
        return Form({part: 1}, 0, self.inside, self.choices)

    def given(self, values: Mapping[str, Form]) -> Form:
        """The form with each name that has a value replaced by it."""
        result = Form(constant=self.constant)
        for part, factor in self.terms.items():
            if part in values:
                result = result.plus(values[part], factor)
            elif not self.inside[part] & set(values):
                result = result.plus(self.only(part), factor)
            elif part in self.choices:
                kind, forms = self.choices[part]
                result = result.plus(
                    choice(kind, [form.given(values) for form in forms]), factor
                )
            else:
                raise Unchanged(f"{part} is no sum of the loops' variables")
        return result

    def text(self) -> str:
        pieces = [
            ("-" if factor < 0 else "+")
            + ("" if abs(factor) == 1 else f"{abs(factor)}*")
            + (f"({part})" if abs(factor) != 1 and _divides(part) else part)
            for part, factor in sorted(self.terms.items())
        ]
        if self.constant or not pieces:
            pieces.append(
                ("-" if self.constant < 0 else "+") + str(abs(self.constant))
            )
        return "".join(pieces).lstrip("+")


def _divides(part: str) -> bool:
    """Whether a part's text divides outside parentheses: a factor before it would be a dividend."""
    depth = 0
    for character in part:
        depth += (character == "(") - (character == ")")
        if character == "/" and depth == 0:
            return True
    return False


def choice(kind: str, forms: Sequence[Form]) -> Form:
    """The least (``min``) or the greatest (``max``) of ``forms``, as a part of its own."""
    part = kind + "(" + ",".join(sorted(form.text() for form in forms)) + ")"
    return Form(
        {part: 1},
        0,
        {part: frozenset(name for form in forms for name in form.names())},
        {part: (kind, tuple(forms))},
    )


def form_of(node: Base, strict: bool = False) -> Form:
    """The form of an integer expression; with ``strict``, raises ``Unchanged`` where a part is no name.

    A strict form takes an integer constant of any kind for its value.
    """
    kind = kind_of(node)
    if kind == "Name":
        name = str(node).lower()
        return Form({name: 1}, 0, {name: frozenset({name})})
    if kind == "Int_Literal_Constant" and (strict or str(node).isdigit()):
        return Form(constant=int(node.items[0]))
    if kind == "Parenthesis":
        return form_of(node.items[1], strict)
    if kind == "Level_2_Expr" and node.items[1] in {"+", "-"}:
        return form_of(node.items[0], strict).plus(
            form_of(node.items[2], strict), 1 if node.items[1] == "+" else -1
        )
    if kind == "Level_2_Unary_Expr" and node.items[0] in {"+", "-"}:
        return form_of(node.items[1], strict).times(
            1 if node.items[0] == "+" else -1
        )
    if kind == "Add_Operand" and node.items[1] == "*":
        left, right = (
            form_of(node.items[0], strict),
            form_of(node.items[2], strict),
        )
        if not left.terms:
            return right.times(left.constant)
        if not right.terms:
            return left.times(right.constant)
    if strict:
        raise Unchanged(
            f"{node} is no sum of whole multiples of names and integer constants"
        )
    if (
        kind == "Intrinsic_Function_Reference"
        and str(node.items[0]).lower() in {"min", "max"}
        and kind_of(node.items[1]) == "Actual_Arg_Spec_List"
    ):
        return choice(
            str(node.items[0]).lower(),
            [form_of(item) for item in node.items[1].items],
        )
    part = normalized(node)
    return Form({part: 1}, 0, {part: frozenset(names_in(node))})


@lru_cache(maxsize=_KEPT_FORMS)
def strict_form(text: str) -> Form | None:
    """The strict form of an integer expression's text (see ``form_of``); None where it has none."""
    parser()  # the expression classes exist once a parser has been created
    try:
        return form_of(Fortran2003.Expr(text), strict=True)
    except (NoMatchError, Unchanged):
        return None


def never_above(low: Form, high: Form, depth: int = 0) -> bool:
    """Whether ``low <= high`` whatever their parts are.

    The least of several forms is below what one of them is below, and above
    what all of them are above; the greatest the other way round.
    """
    difference = high.plus(low, -1)
    if not difference.terms:
        return difference.constant >= 0
    if depth > _CHOICES_OPENED:
        return False
    for form, upper in ((high, True), (low, False)):
        for part, (kind, forms) in form.choices.items():
            if form.terms[part] != 1:
                continue
            rest = form.plus(form.only(part), -1)
            each = [
                never_above(low, rest.plus(item), depth + 1)
                if upper
                else never_above(rest.plus(item), high, depth + 1)
                for item in forms
            ]
            return all(each) if (kind == "min") == upper else any(each)
    return False


def equal(one: Form, other: Form) -> bool:
    return never_above(one, other) and never_above(other, one)


def parse_expression(text: str) -> Base:
    """The tree of an expression."""
    tree = parse_fortran_once(
        f"subroutine fort_s()\nfort_x = {text}\nend subroutine\n"
    )
    return next(
        item for item in walk(tree) if kind_of(item) == "Assignment_Stmt"
    ).items[2]
