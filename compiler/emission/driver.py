"""Coordinate source generation through a single shared ABI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from compiler.emission.numerical_contract import (
    NumericalContract,
    numerical_build_contract,
)
from compiler.ir import CompilationError, FunctionIR

if TYPE_CHECKING:
    from compiler.emission.cuda.scoped import ScopedSourcesReport
    from compiler.ir import ExecutionPlan
    from compiler.offload.config import OffloadConfig


@dataclass(frozen=True)
class GeneratedSources:
    """The files of an entry by name, and the report of its shared ABI."""

    artifacts: dict[str, str]
    scoped: ScopedSourcesReport
    numerical_contract: NumericalContract = field(
        default_factory=numerical_build_contract
    )


def generate_sources(
    function: FunctionIR,
    plan: ExecutionPlan,
    *,
    common_header: str = "common_functions.cuh",
    offload_config: OffloadConfig,
) -> GeneratedSources:
    """Emit the shared graph backend; callers own storage and publication."""
    import json

    from compiler.emission.common.resources import read_scoped_runtime
    from compiler.emission.cuda.scoped import (
        CUDA_SOURCE,
        FORTRAN_SOURCE,
        generate_scoped,
    )

    if any(character in common_header for character in ('"', "\n", "\r")):
        raise CompilationError(
            "Common header filename cannot contain quotes or newlines"
        )
    artifacts, runtime = read_scoped_runtime()
    shared = generate_scoped(function, plan, offload_config, common_header)
    artifacts.update(
        {
            CUDA_SOURCE: shared.cuda,
            FORTRAN_SOURCE: shared.fortran,
            "scoped-runtime.json": json.dumps(runtime, indent=2) + "\n",
        }
    )
    return GeneratedSources(
        artifacts=artifacts, scoped={**shared.report, "runtime": runtime}
    )
