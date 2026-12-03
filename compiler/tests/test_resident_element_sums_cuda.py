"""Sums into array elements at run time: the device's values are the native program's."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.resident_element_sums_support import MAIN, SUMS

pytestmark = pytest.mark.cuda


def test_a_profile_summed_through_partial_sums_is_the_native_one(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "sums.f90", tmp_path / "summing.f90"
    module.write_text(SUMS)
    source.write_text(MAIN)
    prepared = prepare(
        ResidentProject((module, source), Selection(("sums::exchange",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="summing",
        programs={"summing": source},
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
        return result.stdout, result.stderr

    values, trace = run("summing", FORT_RUNTIME_TRACE="1")
    # Every sum of the terms is exact: its order does not show.
    profiles = [
        [float(value) for value in line.split()[2:]]
        for line in values.splitlines()[:4]
    ]
    assert len(values.splitlines()) == 5
    assert all(
        sum(later) > sum(earlier) > 0
        for earlier, later in zip(profiles, profiles[1:], strict=False)
    )
    assert values == run("summing-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )
