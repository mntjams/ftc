"""Arrays that an object holds as allocatable components, at run time: the values are the native program's."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.resident_components_support import (
    MAIN,
    PROCEDURES,
    PROFILING,
)

pytestmark = pytest.mark.cuda


def test_profiles_kept_in_the_arrays_of_an_object_are_the_native_ones(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "profiling.f90", tmp_path / "profiled.f90"
    module.write_text(PROFILING)
    source.write_text(MAIN)
    prepared = prepare(
        ResidentProject((module, source), Selection(PROCEDURES)),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="profiled",
        programs={"profiled": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr.splitlines()

    values, trace = run("profiled", FORT_RUNTIME_TRACE="1")
    assert len(values.splitlines()) == 4
    assert values == run("profiled-native")[0]
    # Four steps of the field and of its two sums over the planes run on the device.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace
        )
        >= 8
    )
