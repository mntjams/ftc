"""Build the small C++ and CUDA programs used by compiler tests."""

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from compiler.resident.build import make_cuda_launcher


def require_cxx() -> str:
    compiler = shutil.which("g++-14") or shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    return compiler


def compile_cpp(
    directory: Path,
    source: str | Path,
    *options: str,
    shared: bool = False,
    timeout: int = 60,
) -> Path:
    """Compile source text or an existing file and return the output path."""
    compiler = require_cxx()
    if isinstance(source, str):
        path = directory / "test.cpp"
        path.write_text(source)
    else:
        path = source
    target = directory / (
        "test.so" if shared else "test.o" if "-c" in options else "run"
    )
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            *options,
            *(("-shared", "-fPIC") if shared else ()),
            path,
            "-o",
            target,
        ],
        cwd=directory,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return target


def compile_cuda(
    nvcc: Sequence[str | Path],
    source: Path,
    target: Path,
    *options: str | Path,
    base: Path,
) -> None:
    """
    Compile a CUDA source, or take the object that an earlier run compiled.

    ``nvcc`` is a command as ``get_nvcc_command`` gives it.
    ``base`` holds the source and the headers that the test brings. Where it
    lies does not count: a test's own directory differs from run to run, and
    the repository from worktree to worktree. Link in a step of its own, as
    only objects are kept.
    """
    # The command must name its host compiler, which nvcc would else choose.
    host = nvcc[nvcc.index("-ccbin") + 1]
    compilers = (Path(nvcc[0]), Path(host))
    _compile_object(compilers, nvcc, source, target, *options, base=base)


def compile_cxx_object(
    cxx: Path, source: Path, target: Path, *options: str | Path, base: Path
) -> None:
    """
    Compile a source as C++, or take the object that an earlier run compiled.

    Write paths relative to ``base``, whose place then does not count.
    """
    command = [cxx, "-std=c++17", "-x", "c++"]
    _compile_object((cxx,), command, source, target, *options, base=base)


def _compile_object(
    compilers: Sequence[Path],
    command: Sequence[str | Path],
    source: Path,
    target: Path,
    *options: str | Path,
    base: Path,
) -> None:
    """Compile in ``base`` through ccache, which keeps the object."""
    result = subprocess.run(
        [
            *make_cuda_launcher(base, compilers),
            *command,
            *options,
            *("-c", source, "-o", target),
        ],
        cwd=base,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def get_nvcc_command(arch: str | None) -> list[str]:
    """Use nvcc's default target for host-only builds without a GPU."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("CUDA toolkit required")

    command = [nvcc, "-ccbin", require_cxx()]
    if arch is not None:
        command.append("-arch=" + arch)
    return command


def require_nvcc() -> list[str]:
    """Return the compiler command for a test that runs on a GPU."""
    arch = find_cuda_architecture()
    if arch is None:
        pytest.skip("CUDA device unavailable")

    return get_nvcc_command(arch)


def find_cuda_architecture() -> str | None:
    """Use the requested architecture or detect it from the first GPU."""
    if arch := os.environ.get("FORT_TEST_CUDA_ARCH"):
        return arch

    capability = detect_compute_capability()
    return "sm_" + capability if capability else None


def detect_compute_capability() -> str | None:
    """Return the first device's compute capability as digits, e.g. 86."""
    if not shutil.which("nvidia-smi"):
        return None

    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if probe.returncode or not probe.stdout.strip():
        return None

    return probe.stdout.splitlines()[0].strip().replace(".", "")
