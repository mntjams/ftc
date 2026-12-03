"""The actual arguments of a reference, each with the dummy it is for."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum, auto

from fparser.two.utils import Base

from compiler.frontend.syntax import kind_of


class Misplaced(Enum):
    """How an actual argument fails to be for one dummy."""

    UNKNOWN_KEYWORD = auto()
    POSITIONAL_AFTER_KEYWORD = auto()
    TOO_MANY = auto()
    DUPLICATE = auto()


class MisplacedArgument(Exception):
    """The first actual argument of a reference that is for no dummy, or for one that has an argument.

    ``name`` is the keyword as it is written for an unknown keyword, and the
    dummy for a duplicate.
    """

    def __init__(self, reason: Misplaced, name: str = ""):
        super().__init__(reason.name)
        self.reason, self.name = reason, name


def keyword_of(actual: Base) -> str | None:
    """The keyword of an actual argument as it is written, or None for a positional one."""
    return (
        str(actual.items[0]) if kind_of(actual) == "Actual_Arg_Spec" else None
    )


def sole_actual(argument_list: Base | None, keyword: str) -> Base | None:
    """The argument of a reference with one argument, given by position or by ``keyword``; None otherwise."""
    actuals = getattr(argument_list, "items", ())
    if len(actuals) != 1:
        return None
    written = keyword_of(actuals[0])
    if written is None:
        return actuals[0]
    return actuals[0].items[1] if written.lower() == keyword else None


def by_dummy(
    dummies: Sequence[str], actuals: Sequence[Base]
) -> dict[str, Base]:
    """The actual arguments by the dummy each is for, in the order they are written.

    Positional arguments are for the dummies in their order and precede those
    with keywords. A dummy without an argument has no entry. The first
    argument that is not in its place raises ``MisplacedArgument``.
    """
    values: dict[str, Base] = {}
    keyword_seen = False
    for position, actual in enumerate(actuals):
        keyword = keyword_of(actual)
        if keyword is not None:
            keyword_seen = True
            dummy, value = keyword.lower(), actual.items[1]
            if dummy not in dummies:
                raise MisplacedArgument(Misplaced.UNKNOWN_KEYWORD, keyword)
        else:
            if keyword_seen:
                raise MisplacedArgument(Misplaced.POSITIONAL_AFTER_KEYWORD)
            if position >= len(dummies):
                raise MisplacedArgument(Misplaced.TOO_MANY)
            dummy, value = dummies[position], actual
        if dummy in values:
            raise MisplacedArgument(Misplaced.DUPLICATE, dummy)
        values[dummy] = value
    return values
