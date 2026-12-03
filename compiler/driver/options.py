"""Validated options shared by the public pipeline and command-line driver."""

from __future__ import annotations

from dataclasses import dataclass

from compiler.ir import CompilationError


@dataclass(frozen=True)
class CompilerOptions:
    opt_level: int = 1
    schedule: str | None = None
    indexing: str | None = None
    # Arrays whose subscript tuple the caller checks, before the entry runs, to
    # address a different element in every iteration of each nest that uses it.
    injective_arrays: tuple[str, ...] = ()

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

    @property
    def resolved_schedule(self) -> str:
        return self.schedule or ("auto" if self.opt_level else "source")

    @property
    def resolved_indexing(self) -> str:
        return self.indexing or ("auto" if self.opt_level else "source")


# What an entry point compiles with when its caller gives no options.
DEFAULT_OPTIONS = CompilerOptions()
