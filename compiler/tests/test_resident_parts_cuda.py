"""Parts of an array bound as the arrays they are handed on as, at run time: the values are the native program's."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.resident_parts_support import MAIN, PROCEDURES, TRACERS

pytestmark = pytest.mark.cuda


def test_tracers_kept_by_their_parts_are_the_native_ones(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "tracers.f90", tmp_path / "tracing.f90"
    module.write_text(TRACERS)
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
        name="tracing",
        programs={"tracing": source},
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

    values, trace = run("tracing", FORT_RUNTIME_TRACE="1")
    assert len(values.splitlines()) == 5
    assert values == run("tracing-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )
    # The internal procedure binds the parts the step's procedures keep, and so does what the step records,
    # which goes from tracer to tracer on the host: only the mean, taken of the whole array once a step, has
    # the domain keep the tracers anew, and the next step their parts.
    anew = [
        line.split(" as it is bound at ")[1].split(";")[0]
        for line in trace.splitlines()
        if "is kept on the device anew" in line
    ]
    assert sorted(anew) == ["tracers::average::tracer", "tracers::tendency::t"]
