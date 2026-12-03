"""Helpers that are handed arrays with lower bounds of their own, at run time: the values are the native ones."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.resident_helper_arrays_support import GRADS, MAIN

pytestmark = pytest.mark.cuda


def test_a_helper_reads_the_elements_of_the_array_it_is_handed(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "grads.f90", tmp_path / "graded.f90"
    module.write_text(GRADS)
    source.write_text(MAIN)
    prepared = prepare(
        ResidentProject((module, source), Selection(("grads::sums",))),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="graded",
        programs={"graded": source},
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

    values, trace = run("graded", FORT_RUNTIME_TRACE="1")
    assert values == run("graded-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace
        )
        == 1
    )
