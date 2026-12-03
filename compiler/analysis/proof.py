"""Parallel-proof failures, apart from semantic errors."""

from __future__ import annotations

from compiler.ir import CompilationError, SourceLocation


class ParallelizationError(CompilationError):
    """The iterations of a region are not proved independent: ``witness`` names two that conflict, and
    ``conservative`` says whether the dependence model was wider than the source."""

    def __init__(
        self,
        reason: str,
        location: SourceLocation,
        *,
        witness: str | None = None,
        conservative: bool = False,
    ):
        super().__init__(reason, location)
        self.witness = witness
        self.conservative = conservative
