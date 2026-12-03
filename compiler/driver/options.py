"""Validated options shared by the public pipeline and command-line driver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from compiler.ir import CompilationError


class IndependentLoop(NamedTuple):
    """A loop whose iterations the program promises independent of each other: an OpenMP PARALLEL DO stood on it.

    ``first`` and ``last`` are the lines of its DO and END DO statements in the
    source that is compiled. The promise covers ``loops`` loops, this one and
    those directly inside it, as the directive's COLLAPSE says. ``private``
    are the names the directive made private.
    """

    first: int
    last: int
    loops: int
    private: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompilerOptions:
    opt_level: int = 1
    schedule: str | None = None
    indexing: str | None = None
    # Arrays whose subscript tuple the caller checks, before the entry runs, to
    # address a different element in every iteration of each nest that uses it.
    injective_arrays: tuple[str, ...] = ()
    # Loops whose iterations the source promises independent: the dependence proof takes the promise for the
    # conflicts its model cannot decide (see ``analysis.dependence.prove_region``).
    independent_loops: tuple[IndependentLoop, ...] = ()

    def __post_init__(self) -> None:
        if self.opt_level not in (0, 1):
            raise CompilationError("optimization level must be 0 or 1")
        if self.schedule not in (None, "source", "auto"):
            raise CompilationError("schedule must be source or auto")
        if self.indexing not in (None, "source", "auto"):
            raise CompilationError("indexing must be source or auto")
        if any(
            not isinstance(name, str) or not name
            for name in self.injective_arrays
        ):
            raise CompilationError(
                "injective arrays are named by their entry arguments"
            )
        if any(
            loop.loops < 1 or loop.first > loop.last
            for loop in self.independent_loops
        ):
            raise CompilationError(
                "an independent loop covers at least itself and ends after it begins"
            )

    @property
    def resolved_schedule(self) -> str:
        return self.schedule or ("auto" if self.opt_level else "source")

    @property
    def resolved_indexing(self) -> str:
        return self.indexing or ("auto" if self.opt_level else "source")


# What an entry point compiles with when its caller gives no options.
DEFAULT_OPTIONS = CompilerOptions()
