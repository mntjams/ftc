"""A filter with a private line buffer at run time: the device's fields are those of the native build."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.test_resident_private_arrays import EXCHANGE, FILTER

pytestmark = pytest.mark.cuda

MAIN = """
program filtering
  use filters
  implicit none
  real(knd), allocatable :: u(:,:,:)
  integer, allocatable :: flag(:,:,:)
  integer :: sweep, i, j, k
  allocate(u(-2:20, -2:14, -2:11), flag(-2:20, -2:14, -2:11))
  do k = -2, 11
    do j = -2, 14
      do i = -2, 20
        u(i,j,k) = sin(0.3d0*i) + 0.01d0*j*k
        flag(i,j,k) = merge(1, 0, mod(i + 2*j + 3*k, 7) == 0)
      end do
    end do
  end do
  !$fort enter
  do sweep = 1, 3
    call smooth(u, flag, 1)
    call smooth(u, flag, 2)
  end do
  !$fort leave
  print '(es24.16)', sum(u), sum(u*u), u(5, 4, 3)
  !$fort close
end program
"""


@pytest.mark.parametrize(
    ("module_text", "name", "selection", "buffers", "launches"),
    [
        (
            FILTER,
            "filters",
            Selection("all", ("filters::smooth",), minimum_nests=4),
            ["tmp"],
            2,
        ),
        (
            EXCHANGE,
            "exchange",
            Selection(
                "all",
                ("exchange::smooth",),
                minimum_nests=10,
                inline=("*::smooth::line",),
            ),
            ["act", "tmp"],
            3,
        ),
    ],
)
def test_the_filtered_field_is_the_native_one(
    tmp_path, module_text, name, selection, buffers, launches
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / f"{name}.f90", tmp_path / "filtering.f90"
    module.write_text(module_text)
    source.write_text(MAIN.replace("use filters", f"use {name}"))
    project = ResidentProject((module, source), (selection,))
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    assert prepared["temporaries"] == [
        {"procedure": f"{name}::smooth", "name": buffer} for buffer in buffers
    ]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="filtering",
        programs={"filtering": source},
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

    values, trace = run("filtering", FORT_RUNTIME_TRACE="1")
    assert values == run("filtering-native")[0]
    # The buffers are made once for the lines of each direction, and nothing waits to give them back.
    made = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    assert made == 3 * 2 * launches
    assert (
        sum(
            line.startswith("FORT_SCOPED retire ")
            for line in trace.splitlines()
        )
        == 0
    )
