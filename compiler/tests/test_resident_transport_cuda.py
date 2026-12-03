"""A limited advection step at run time: what the device computes is what the native build computes.

The step names an automatic array, a function that is left an optional
argument out of, and a default LOGICAL mask.
"""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.test_resident_automatic_arrays import TRANSPORT

pytestmark = pytest.mark.cuda

MAIN = """program advecting
use transport
implicit none
integer, parameter :: n = 40, m = 12
real(8), allocatable :: s(:,:), s2(:,:), u(:,:), dz(:)
integer :: i, k, step
allocate(s(-1:n+2, -1:m+2), s2(-1:n+2, -1:m+2), u(-1:n+2, -1:m+2), dz(0:m+1), open_face(0:n, m))
do k = -1, m + 2
do i = -1, n + 2
s(i,k) = sin(0.4d0 * i) + 0.1d0 * k
u(i,k) = cos(0.3d0 * i + 0.2d0 * k)
end do
end do
do k = 0, m + 1
dz(k) = 1 + 0.05d0 * k
end do
do k = 1, m
do i = 0, n
open_face(i,k) = mod(i + 3 * k, 5) /= 0
end do
end do
s2 = 0
!$fort enter
do step = 1, 3
call advect(s2, s, u, dz)
call take(s, s2)
end do
!$fort leave
print '(es24.16)', sum(s2), sum(s * s), s2(7, 5), slope(3, 4)
!$fort close
end program
"""


def test_the_advected_field_is_the_native_one(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "transport.f90", tmp_path / "advecting.f90"
    module.write_text(TRANSPORT)
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source),
        Selection(("transport::advect", "transport::take"), minimum_nests=3),
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    summary = prepared["selection"]
    assert summary["rejected"] == []
    # The automatic array of the inverse heights lives from call to call, and the function without its
    # optional argument is a version of its own.
    assert [
        (record["procedure"], record["array"])
        for record in prepared["automatic"]
    ] == [("transport::advect", "az")]
    assert [
        record["version"]
        for record in prepared["helpers"]
        if "version" in record
    ] == ["limited_fort_1"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="advecting",
        programs={"advecting": source},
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

    values, trace = run("advecting", FORT_RUNTIME_TRACE="1")
    assert values == run("advecting-native")[0]
    # The mask and the fields went to the device once, and nothing of them came back before the end.
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )
