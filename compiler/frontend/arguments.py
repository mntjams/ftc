"""
The actual arguments of a reference, each with the dummy argument it is for.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import Enum, auto
from typing import NamedTuple

from fparser.two.utils import Base

from compiler.frontend.syntax import (
    get_actual_value,
    get_keyword,
    list_children,
)


class AssignmentReceiver(NamedTuple):
    """The type declaring an assignment generic and its receiver dummy."""

    # Identity of the Derived_Type_Def, which may extend the type that
    # declares the specific Routine.
    owner: int

    dummy: str


class Misplaced(Enum):
    """How an actual argument fails to be for one dummy argument."""

    UNKNOWN_KEYWORD = auto()
    POSITIONAL_AFTER_KEYWORD = auto()
    TOO_MANY = auto()
    DUPLICATE = auto()


_MISPLACED = {
    Misplaced.UNKNOWN_KEYWORD: "unknown keyword {name}",
    Misplaced.POSITIONAL_AFTER_KEYWORD: "positional argument after keyword",
    Misplaced.TOO_MANY: "too many arguments",
    Misplaced.DUPLICATE: "duplicate argument {name}",
}


class MisplacedArgument(Exception):
    """
    The first actual argument of a reference that is for no dummy argument, or
    for one that has an argument.

    ``name`` is the keyword as it is written for an unknown keyword, and the
    dummy argument for a duplicate.
    """

    def __init__(self, reason: Misplaced, name: str = ""):
        super().__init__(reason.name)
        self.reason, self.name = reason, name

    def describe(self, callee: str, *, intrinsic: bool = False) -> str:
        """Name the call and its first misplaced argument."""
        problem = _MISPLACED[self.reason].format(name=self.name)
        target = f"intrinsic {callee.upper()}" if intrinsic else callee
        return f"{problem} in call to {target}"


class Actual(NamedTuple):
    """Value without its keyword and the dummy argument it is for."""

    value: Base

    # In lower case, None for a misplaced argument.
    dummy: str | None


class Pairing(NamedTuple):
    """
    The actual arguments of one reference, each with its dummy argument.

    A caller decides what a misplaced or a missing argument means to it: that
    the reference is another routine's, that the sources do not show what it
    does, or that it is refused with the reason.
    """

    # In written order.
    actuals: tuple[Actual, ...]

    # The first argument that is not in its place, None where all are.
    misplaced: MisplacedArgument | None

    # The dummy arguments that no actual argument is for, in order.
    # Their declarations tell which of them are OPTIONAL.
    missing: tuple[str, ...]

    def find_matched(self) -> dict[str, Base] | None:
        """
        Find the actual argument of each dummy argument that has one, in
        written order.

        For the dummy arguments ``arr``, ``val`` and ``n``, the arguments of
        ``scale(a, n=3)`` give ``{"arr": a, "n": 3}``. Returns None where an
        argument is misplaced.
        """
        if self.misplaced is not None:
            return None
        return {
            actual.dummy: actual.value
            for actual in self.actuals
            if actual.dummy is not None
        }

    def rename(self, names: Mapping[str, str]) -> Pairing:
        """
        Give the dummy arguments the names of another interface of the routine.

        An argument whose dummy argument has none there is one too many.
        """
        misplaced = self.misplaced
        if any(
            actual.dummy is not None and actual.dummy not in names
            for actual in self.actuals
        ):
            misplaced = misplaced or MisplacedArgument(Misplaced.TOO_MANY)
        return Pairing(
            tuple(
                Actual(
                    actual.value,
                    None if actual.dummy is None else names.get(actual.dummy),
                )
                for actual in self.actuals
            ),
            misplaced,
            tuple(names[name] for name in self.missing if name in names),
        )

    def require_matched(self) -> dict[str, Base]:
        """Find what ``find_matched`` does, or raise ``MisplacedArgument``."""
        matched = self.find_matched()
        if matched is None:
            assert self.misplaced is not None
            raise self.misplaced
        return matched


def pair_arguments(dummies: Sequence[str], actuals: Iterable[Base]) -> Pairing:
    """
    Pair the actual arguments of a reference with the dummy arguments.

    Positional arguments are for the dummy arguments in their order and
    precede those with keywords.
    """
    pairs: list[Actual] = []
    misplaced: MisplacedArgument | None = None
    given: set[str] = set()
    keyword_seen = False
    for position, actual in enumerate(actuals):
        keyword = get_keyword(actual)
        dummy = problem = None
        if keyword is not None:
            keyword_seen = True
            dummy = keyword.lower()
            if dummy not in dummies:
                problem = Misplaced.UNKNOWN_KEYWORD
        elif keyword_seen:
            problem = Misplaced.POSITIONAL_AFTER_KEYWORD
        elif position >= len(dummies):
            problem = Misplaced.TOO_MANY
        else:
            dummy = dummies[position]

        # Alternate returns occupy positions but have no unique name.
        if dummy in given and dummy != "*":
            problem = Misplaced.DUPLICATE
        if problem is not None:
            name = keyword if problem is Misplaced.UNKNOWN_KEYWORD else dummy
            misplaced = misplaced or MisplacedArgument(problem, name or "")
            dummy = None
        elif dummy is not None:
            given.add(dummy)
        pairs.append(Actual(get_actual_value(actual), dummy))
    return Pairing(
        tuple(pairs),
        misplaced,
        tuple(name for name in dummies if name not in given),
    )


def find_sole_actual(argument_list: Base | None, keyword: str) -> Base | None:
    """
    Find the actual argument of a reference that has exactly one.

    It may be given by position or by ``keyword``, which is in lower case: for
    the keyword ``x`` it is ``1.0d0`` in both ``kind(1.0d0)`` and
    ``kind(X=1.0d0)``. Returns None where the reference has no argument, more
    than one, or one with another keyword.
    """
    matched = pair_arguments(
        (keyword,), list_children(argument_list)
    ).find_matched()
    return matched.get(keyword) if matched else None
