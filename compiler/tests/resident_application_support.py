"""The small applications the resident build is tested on, and the tools a test that builds one needs."""

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection

BOX = Path(__file__).resolve().parent / "apps/box"
UNITS = (
    "params",
    "fields",
    "boundaries",
    "sources",
    "stepper",
    "diagnostics",
    "main",
)


def box_project(sources=BOX, *, defines=("DOUBLE",)):
    """The whole description the box needs: its sources, its selection and a precision."""
    return ResidentProject(
        sources=tuple(Path(sources) / (name + ".f90") for name in UNITS),
        # The copies of a periodic direction do not meet from two cells on: the compiler finds that condition
        # and the entry checks it. Each accumulating loop of the sources becomes three nests: partial results of
        # a short loop, and partial results and their fold for a long one.
        selection=Selection(
            (
                "stepper::diffuse",
                "stepper::store",
                "boundaries::*",
                "sources::inject",
                "sources::sense",
                "sources::range",
                "diagnostics::summary",
                "diagnostics::peak",
            ),
            minimum_nests=16,
        ),
        defines=defines,
    )


def fortran_compiler():
    return shutil.which("gfortran-15") or shutil.which("gfortran")


def required_fortran():
    """The Fortran compiler, for a test that its module or marker skips without one."""
    fortran = fortran_compiler()
    if fortran is None:
        pytest.skip("GNU Fortran is required for preprocessing")
    return fortran


def cuda_toolchain():
    """The CUDA, C++ and Fortran compilers and the device's architecture; skips the test that lacks one."""
    nvcc, host, fortran = (
        shutil.which("nvcc"),
        shutil.which("g++-14") or shutil.which("g++"),
        fortran_compiler(),
    )
    if (
        nvcc is None
        or host is None
        or fortran is None
        or not all(
            (
                shutil.which("cmake"),
                shutil.which("ninja"),
                shutil.which("nvidia-smi"),
            )
        )
    ):
        pytest.skip("CUDA, Fortran, CMake and Ninja are required")
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode or not probe.stdout.strip():
        pytest.skip("CUDA device unavailable")
    return (
        nvcc,
        host,
        fortran,
        probe.stdout.splitlines()[0].strip().replace(".", ""),
    )


RELAX = Path(__file__).resolve().parent / "apps/relax/relax.f90"


def relax_project():
    """A solver written as one main program and one external procedure, both selected."""
    return ResidentProject(
        sources=(RELAX,),
        selection=Selection(
            ("$program::relax", "$external::damp"), minimum_nests=12
        ),
    )
