"""Nests that name arrays a configuration does not carry run on the device with the native values."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_absent_support import HEAT, MAIN, PROCEDURES
from compiler.tests.resident_application_support import cuda_toolchain

pytestmark = pytest.mark.cuda


def test_nests_run_on_the_device_without_the_arrays_their_conditions_leave_out(
    tmp_path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "heat.f90", tmp_path / "heating.f90"
    module.write_text(HEAT)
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
        name="heating",
        programs={"heating": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, mode, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name]), mode],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr.splitlines()

    for mode in ("cold", "warm"):
        values, trace = run("heating", mode, FORT_RUNTIME_TRACE="1")
        assert values == run("heating-native", mode)[0]
        # The step runs on the device with and without the arrays: five times two nests, and nothing comes
        # back before the program asks for the field.
        assert (
            sum(
                line.startswith(
                    ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
                )
                for line in trace
            )
            == 10
        )
        assert not any("is kept on the device anew" in line for line in trace)
