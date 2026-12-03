"""The lists of a table's elements at run time: values as the native program has them, under every name."""

import os
import subprocess

import pytest

from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import cuda_toolchain
from compiler.tests.resident_lists_support import LISTS, MAIN

pytestmark = pytest.mark.cuda


def test_fields_of_lists_are_kept_as_the_arrays_they_are(tmp_path):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "lists.f90", tmp_path / "listing.f90"
    module.write_text(LISTS)
    source.write_text(MAIN)
    selected = (
        "lists::step",
        "lists::relax",
        "lists::shift",
        "lists::mean",
        "lists::gather",
    )
    prepared = prepare(
        ResidentProject((module, source), Selection(selected, minimum_nests=0)),
        tmp_path / "prepared",
        fortran=fortran,
    )
    assert not prepared["selection"]["rejected"]
    binaries = build(
        prepared,
        tmp_path / "built",
        name="listing",
        programs={"listing": source},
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

    values, trace = run("listing", FORT_RUNTIME_TRACE="1")
    # Every value is a sum of few small multiples of a half: the order of a sum does not show.
    assert values == run("listing-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )
    # upper is kept under its name and a part of it as a list: each binding that follows the other says so once.
    for place in (
        "lists::shift::table(i, 2)%points%ustar",
        "lists::mean::table(i, j)%points%ustar",
        "lists::mean::table(i, j)%points%zk",
    ):
        assert (
            trace.count(
                "Resident field is kept on the device anew as it is bound at "
                + place
                + ";"
            )
            == 1
        )
    assert "cannot be kept" not in trace
