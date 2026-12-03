"""Compile one kernel entry to its shared sources and public report."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from pathlib import Path

from compiler.analysis import format_plan
from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission import (
    GeneratedSources,
    generate_sources,
    read_common_header,
)
from compiler.emission.cuda.scoped import CUDA_SOURCE, FORTRAN_SOURCE
from compiler.frontend import lower_file
from compiler.ir import CompilationError, ExecutionPlan, FunctionIR
from compiler.offload.config import OffloadConfig


def compile_kernel_entry(
    source_file: Path,
    kernel: str,
    *,
    options: CompilerOptions,
    offload_config: OffloadConfig,
    common_header: str = "common_functions.cuh",
) -> tuple[FunctionIR, ExecutionPlan, GeneratedSources]:
    """Lower, schedule and emit one entry. Nothing is written."""
    function = lower_file(source_file, kernel)
    function, plan = prepare_function(function, options=options)
    sources = generate_sources(
        function,
        plan,
        common_header=common_header,
        offload_config=offload_config,
    )
    if common_header in sources.artifacts:
        raise CompilationError(
            "common header filename conflicts with a shared runtime/entry artifact"
        )
    return function, plan, sources


# The header that every entry includes, read once.
_common_header = cache(read_common_header)


def kernel_entry_outputs(
    sources: GeneratedSources,
    *,
    common_header: str = "common_functions.cuh",
    runtime: bool = True,
) -> dict[str, str]:
    """The files of a compiled entry, by name: its sources and the common header they include, and with
    ``runtime`` the scoped runtime they include as well, for a consumer that does not have it."""
    outputs = {common_header: _common_header()}
    outputs.update(
        sources.artifacts
        if runtime
        else {
            name: sources.artifacts[name]
            for name in (CUDA_SOURCE, FORTRAN_SOURCE)
        }
    )
    return outputs


def kernel_entry_report(
    kernel: str,
    plan: ExecutionPlan,
    sources: GeneratedSources,
    outputs: Mapping[str, str],
) -> dict[str, object]:
    """What a consumer needs to build and call the entry."""
    return {
        "kernel": kernel,
        "artifact_schema_version": 2,
        "supported": True,
        "reason": None,
        "parallel_regions": len(plan.regions),
        "execution_plan": format_plan(plan),
        "outputs": list(outputs),
        "numerical_contract": sources.numerical_contract,
        "build_sources": [
            *[
                {**item, "role": "common_runtime"}
                for item in sources.scoped["runtime"]["sources"]
            ],
            {
                "path": "shared_entry.cu",
                "language": "cuda",
                "role": "shared_entry",
                "numerical_contract": sources.numerical_contract,
            },
            {
                "path": "shared_interface.f90",
                "language": "fortran",
                "role": "shared_entry",
            },
        ],
        "scoped": sources.scoped,
    }


def emit_kernel_entry(
    source_file: Path,
    kernel: str,
    directory: Path,
    *,
    options: CompilerOptions,
    offload_config: OffloadConfig,
    common_header: str,
    runtime: bool = True,
) -> dict[str, object]:
    """Compile one entry, write its files into ``directory`` (see ``kernel_entry_outputs``) and return its report."""
    _function, plan, sources = compile_kernel_entry(
        source_file,
        kernel,
        options=options,
        offload_config=offload_config,
        common_header=common_header,
    )
    outputs = kernel_entry_outputs(
        sources, common_header=common_header, runtime=runtime
    )
    write_kernel_entry(outputs, directory)
    return kernel_entry_report(kernel, plan, sources, outputs)


def write_kernel_entry(
    outputs: Mapping[str, str], directory: str | Path
) -> Path:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for filename, code in outputs.items():
        (directory / filename).write_text(code, encoding="utf-8")
    return directory
