"""
Integer expressions of the source as sums of whole multiples of their parts, to
compare bounds and subscripts.

A part is a name, the least or the greatest of several forms (``min``,
``max``), or any other expression that is no sum, difference or multiple: it
counts as equal to another with the same text. A strict form has names and
integer constants for its parts and nothing else, as the front end takes the
bounds of a section.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from textwrap import dedent

from fparser.two.Fortran2003 import Expr
from fparser.two.utils import Base, NoMatchError, walk

from compiler.frontend.kinds import KindScope
from compiler.frontend.syntax import (
    find_index_of,
    find_part,
    get_argument_list,
    get_reference_name,
    kind_of,
    parse_alone,
    parse_fortran_once,
    unwrap_parentheses,
)
from compiler.ir import CompilationError, FileLine, SourceLocation
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.names import Unchanged
from compiler.source_analysis.routines import Loop, list_names_in, normalize

# How deep the least and the greatest of forms are opened to compare two forms.
_CHOICES_OPENED = 6

# The texts of bounds whose strict forms are kept: a source's bounds repeat.
_KEPT_FORMS = 1024


class Form:
    """
    An integer expression as a sum of whole multiples of its parts, and a
    constant.

    ``2*n + m - 1`` has the terms ``{"n": 2, "m": 1}`` and the constant ``-1``.
    """

    def __init__(
        self,
        terms: Mapping[str, int] | None = None,
        constant: int = 0,
        inside: Mapping[str, frozenset[str]] | None = None,
        choices: Mapping[str, tuple[str, tuple[Form, ...]]] | None = None,
    ) -> None:
        # What each part is multiplied by, by the text of the part.
        # A part that is multiplied by zero is left out.
        self.terms = {
            part: factor for part, factor in (terms or {}).items() if factor
        }
        self.constant = constant

        # The names in each part.
        self.inside = {part: (inside or {})[part] for part in self.terms}

        # What a part is the least or the greatest of: ``min`` or ``max``, and
        # the forms it chooses from.
        self.choices = {
            part: choice
            for part, choice in (choices or {}).items()
            if part in self.terms
        }

    def add(self, other: Form, factor: int = 1) -> Form:
        """Add ``factor`` times another form to this one."""
        terms = dict(self.terms)
        for part, count in other.terms.items():
            terms[part] = terms.get(part, 0) + factor * count

        return Form(
            terms,
            self.constant + factor * other.constant,
            {**self.inside, **other.inside},
            {**self.choices, **other.choices},
        )

    def multiply(self, factor: int) -> Form:
        """Multiply the form by a whole number."""
        return Form(
            {part: factor * count for part, count in self.terms.items()},
            factor * self.constant,
            self.inside,
            self.choices,
        )

    def list_names(self) -> set[str]:
        """List the names in the parts of the form."""
        return {name for names in self.inside.values() for name in names}

    def keep_only(self, part: str) -> Form:
        """
        Make the form of one of the parts alone, taken once whatever it is
        multiplied by here.
        """
        return Form({part: 1}, 0, self.inside, self.choices)

    def substitute(self, values: Mapping[str, Form]) -> Form:
        """
        Replace each name that has a value by that value.

        With ``k + 2`` for ``n``, ``min(n, m) + 1`` becomes
        ``min(k + 2, m) + 1``. Raises ``Unchanged`` for a part that holds such
        a name and is neither the name itself nor the least or the greatest
        of forms.
        """
        result = Form(constant=self.constant)
        for part, factor in self.terms.items():
            if part in values:
                result = result.add(values[part], factor)
            elif not self.inside[part] & set(values):
                result = result.add(self.keep_only(part), factor)
            elif part in self.choices:
                kind, forms = self.choices[part]
                result = result.add(
                    make_choice(
                        kind, [form.substitute(values) for form in forms]
                    ),
                    factor,
                )
            else:
                raise Unchanged(f"{part} is no sum of the loops' variables")

        return result

    def write_expression(self) -> str:
        """
        Write the form as a Fortran expression without blanks, its parts in the
        order of their texts, such as ``m+2*n-1``.
        """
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
    """
    Tell whether a part's text divides outside parentheses.

    A factor written before such a part would multiply its dividend alone:
    ``3*n/2`` is not ``3*(n/2)``.
    """
    depth = 0
    for character in part:
        depth += (character == "(") - (character == ")")
        if character == "/" and depth == 0:
            return True

    return False


def make_choice(kind: str, forms: Sequence[Form]) -> Form:
    """
    Make the form of the least (``min``) or the greatest (``max``) of ``forms``,
    as a part of its own.

    The part of ``max`` over ``n`` and ``1`` has the text ``max(1,n)``.
    """
    part = (
        kind
        + "("
        + ",".join(sorted(form.write_expression() for form in forms))
        + ")"
    )
    return Form(
        {part: 1},
        0,
        {part: frozenset(name for form in forms for name in form.list_names())},
        {part: (kind, tuple(forms))},
    )


def read_form(node: Base, strict: bool = False) -> Form:
    """
    Read the form of an integer expression.

    With ``strict``, raises ``Unchanged`` where a part is no name.
    A strict form takes an integer constant of any kind for its value,
    another form one without a kind: ``2_8 * n`` is twice ``n`` only when
    strict.
    """
    kind = kind_of(node)
    if kind == "Name":
        name = str(node).lower()
        return Form({name: 1}, 0, {name: frozenset({name})})
    if kind == "Int_Literal_Constant" and (strict or str(node).isdigit()):
        return Form(constant=int(node.items[0]))
    if kind == "Parenthesis":
        return read_form(node.items[1], strict)
    if kind == "Level_2_Expr" and node.items[1] in {"+", "-"}:
        return read_form(node.items[0], strict).add(
            read_form(node.items[2], strict), 1 if node.items[1] == "+" else -1
        )
    if kind == "Level_2_Unary_Expr" and node.items[0] in {"+", "-"}:
        return read_form(node.items[1], strict).multiply(
            1 if node.items[0] == "+" else -1
        )

    # A product is a whole multiple where one of its sides is a constant.
    if kind == "Add_Operand" and node.items[1] == "*":
        left, right = (
            read_form(node.items[0], strict),
            read_form(node.items[2], strict),
        )
        if not left.terms:
            return right.multiply(left.constant)
        if not right.terms:
            return left.multiply(right.constant)

    if strict:
        raise Unchanged(
            f"{node} is no sum of whole multiples of names and integer constants"
        )

    if kind == "Intrinsic_Function_Reference" and get_reference_name(node) in {
        "min",
        "max",
    }:
        arguments = get_argument_list(node)
        if (
            arguments is not None
            and kind_of(arguments) == "Actual_Arg_Spec_List"
        ):
            return make_choice(
                get_reference_name(node),
                [read_form(item) for item in arguments.items],
            )

    # Any other expression is a part by its text.
    part = normalize(node)
    return Form({part: 1}, 0, {part: frozenset(list_names_in(node))})


def counts_by_one(loop: Loop, scopes: Scopes) -> bool:
    """Tell whether a counted loop has an omitted or constant step of one."""
    return evaluate_step(loop, scopes) == 1


def evaluate_step(loop: Loop, scopes: Scopes) -> int | None:
    """Return a known loop step, including the default step of one."""
    if loop.counter is None:
        return None

    return (
        1
        if loop.step is None
        else evaluate_integer_constant(loop.step, loop, scopes)
    )


def evaluate_integer_constant(
    expression: Base, loop: Loop, scopes: Scopes
) -> int | None:
    """Evaluate an integer constant in a loop bound or step, if known."""
    # Resolve each initializer where it was declared.
    # Cancelling terms in a form could hide a run-time name or a call.
    location = SourceLocation(FileLine(scopes.routine.qualified), ())
    resolver = scopes.names.resolver

    def evaluate(
        expression: Base,
        chain: Sequence[Base],
        active: frozenset[tuple[int, str]],
    ) -> int | None:
        expression = unwrap_parentheses(expression)
        if kind_of(expression) == "Int_Literal_Constant":
            return read_form(expression, strict=True).constant

        # Even KIND can be the name of an array or a user function.
        if any(
            kind_of(item) == "Intrinsic_Function_Reference"
            for item in walk(expression)
        ):
            return None

        kinds = KindScope(integer_literal=True)
        for name in set(list_names_in(expression)):
            origin = (
                resolver.find_visible_declaration(chain, name)
                if active
                else scopes.find_declaration(name, loop.statement)
            )
            if origin is None:
                return None

            node = resolver.find_declaring_node(origin)
            key = id(node), origin.name
            if key in active:
                return None

            declaring = KindScope(
                find_part(node, "Specification_Part"), integer_literal=True
            )
            value = declaring.find_integer_initializer(origin.name)
            if isinstance(value, Base):
                outer = (
                    (node,)
                    if origin.module
                    else chain[find_index_of(chain, node) :]
                )
                value = evaluate(value, outer, active | {key})
            if not isinstance(value, int):
                return None

            kinds.values[name] = value

        return kinds.evaluate_constant(expression, location)

    try:
        return evaluate(
            expression,
            scopes.routine.list_scopes_at(loop.statement),
            frozenset(),
        )
    except CompilationError:
        return None


@lru_cache(maxsize=_KEPT_FORMS)
def parse_strict_form(text: str) -> Form | None:
    """
    Parse the text of an integer expression into its strict form (see
    ``read_form``).

    Returns None where it has none, as ``size(a)`` has none.
    """
    try:
        return read_form(parse_alone(Expr, text), strict=True)
    except (NoMatchError, Unchanged):
        return None


def is_never_above(low: Form, high: Form, depth: int = 0) -> bool:
    """
    Tell whether ``low <= high`` whatever their parts are.

    The least of several forms is below what one of them is below, and above
    what all of them are above; the greatest the other way round.
    So ``min(n, m)`` is never above ``n``. ``depth`` counts how many of them
    were opened to get to the two forms.
    """
    difference = high.add(low, -1)
    if not difference.terms:
        return difference.constant >= 0

    if depth > _CHOICES_OPENED:
        return False

    for form, upper in ((high, True), (low, False)):
        for part, (kind, forms) in form.choices.items():
            if form.terms[part] != 1:
                continue

            rest = form.add(form.keep_only(part), -1)
            each = [
                is_never_above(low, rest.add(item), depth + 1)
                if upper
                else is_never_above(rest.add(item), high, depth + 1)
                for item in forms
            ]
            return all(each) if (kind == "min") == upper else any(each)

    return False


def are_equal(one: Form, other: Form) -> bool:
    """Tell whether two forms are equal whatever their parts are."""
    return is_never_above(one, other) and is_never_above(other, one)


def parse_expression(text: str) -> Base:
    """Parse the text of an expression into its tree."""
    tree = parse_fortran_once(
        dedent(f"""\
            subroutine fort_s()
            fort_x = {text}
            end subroutine
            """)
    )
    return next(
        item for item in walk(tree) if kind_of(item) == "Assignment_Stmt"
    ).items[2]
