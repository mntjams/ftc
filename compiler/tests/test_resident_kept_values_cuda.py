"""A sum that only loop nests use, at run time: the values are the native ones and the sum does not come to the host."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.resident_kept_values_support import KEPT, MAIN

pytestmark = pytest.mark.cuda


def test_a_kept_sum_comes_to_the_host_only_where_host_code_names_it(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "kept.f90", tmp_path / "keeping.f90"
    module.write_text(KEPT)
    source.write_text(MAIN)
    prepared = prepare(
        ResidentProject(
            (module, source), Selection(("kept::fix", "kept::grow"))
        ),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="keeping",
        programs={"keeping": source},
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

    values, trace = run("keeping", FORT_RUNTIME_TRACE="1")
    assert values == run("keeping-native")[0]
    # Five calls take the mean; one stores it on the host, which is the one time it comes back while the
    # values stay on the device. Leaving brings back the field, and with it what the procedure keeps there:
    # the mean and the final values of its sum.
    sizes = [
        int(part.split("=")[1])
        for line in trace
        if line.startswith("FORT_SCOPED download ")
        for part in line.split()
        if part.startswith("bytes=")
    ]
    field = 8 * 8 * 6 * 4
    assert sizes[0] == 8
    assert sorted(sizes[1:]) == [8, field, field]
