"""
Values of the environment variables that the runtime reads, over its reference
backend, which needs no GPU.
"""

# ruff: noqa: F811 - imported pytest fixture.
from __future__ import annotations

import ctypes as c
from typing import NamedTuple

import pytest

from compiler.tests.test_resident_domain_reference import (  # noqa: F401
    compile_program,
    reference_domain,
    run_executable,
)
from compiler.tests.test_scoped_runtime import (  # noqa: F401
    TOKEN,
    Scope,
    Status,
    runtime,
)

pytestmark = pytest.mark.native


class Variable(NamedTuple):
    """An environment variable, with values it takes and does not take."""

    name: str

    # What the message says after the name.
    rule: str

    taken: list[str]

    # Values it does not take besides `NEVER_TAKEN`, such as numbers out of its
    # range.
    refused: list[str]


# No variable takes these: an empty value, blanks or text around the number,
# and a sign.
NEVER_TAKEN = ["", " ", " 1", "1 ", "1 1", "1x", "x1", "eight", "+1", "-1"]

VARIABLES = [
    *(
        Variable(
            name,
            "must be a positive integer up to 2147483647",
            taken=["1", "2147483647"],
            # The last one is longer than the 16 characters that the domain
            # reads.
            refused=["0", "2147483648", "00000000000000001"],
        )
        for name in ("FORT_RESIDENT_HOST_THREADS", "FORT_RESIDENT_WORK_SHAPES")
    ),
    Variable(
        "FORT_RESIDENT_DEVICE_BUDGET",
        "must be a positive count of bytes, optionally with K, M or G",
        taken=["1", "18446744073709551615", "64K", "5m", "1G"],
        # 17179869184G is 2^64 bytes.
        refused=["0", "18446744073709551616", "17179869184G", "5 G", "G"],
    ),
    Variable(
        "FORT_SCOPE_GRAPH_QUEUE_WORK",
        "must be an integer from 0 to 18446744073709551615",
        taken=["0", "1", "18446744073709551615"],
        refused=["18446744073709551616"],
    ),
    Variable(
        "FORT_SCOPE_GRAPH_CACHE",
        "must be an integer from 1 to 18446744073709551615",
        taken=["1", "18446744073709551615"],
        refused=["0", "18446744073709551616"],
    ),
    *(
        Variable(
            name,
            "must be 0 or 1",
            taken=["0", "1"],
            refused=["2", "00", "01", "off", "true"],
        )
        for name in (
            "FORT_SCOPE_GRAPH_QUEUE",
            "FORT_SCOPE_CUDA_GRAPHS",
            "FORT_RUNTIME_TRACE",
        )
    ),
]


# Without a budget of its own, the epoch reads all the variables.
PROGRAM = """\
program epoch
  use iso_c_binding
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  call owner%begin_epoch(0_c_int)
  print '(i0)', owner%unclaimed()
  call owner%close()
end program
"""


@pytest.fixture(scope="module")
def epoch_program(reference_domain, tmp_path_factory):
    directory = tmp_path_factory.mktemp("epoch_program")
    return compile_program(reference_domain, directory, PROGRAM)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(variable, value, id=f"{variable.name}={value}")
        for variable in VARIABLES
        for value in NEVER_TAKEN + variable.refused
    ],
)
def test_value_not_taken_stops_run_with_message(epoch_program, variable, value):
    result = run_executable(epoch_program, **{variable.name: value})
    assert result.returncode != 0
    assert f"{variable.name} {variable.rule}" in result.stderr


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(variable, value, id=f"{variable.name}={value}")
        for variable in VARIABLES
        for value in variable.taken
    ],
)
def test_value_taken_runs(epoch_program, variable, value):
    result = run_executable(epoch_program, **{variable.name: value})
    assert result.returncode == 0, result.stderr


# The resident domain reads the FORT_RESIDENT_ variables, a context the others.
@pytest.mark.parametrize(
    "name",
    [
        variable.name
        for variable in VARIABLES
        if not variable.name.startswith("FORT_RESIDENT_")
    ],
)
def test_value_not_taken_fails_context_creation(runtime, monkeypatch, name):
    monkeypatch.setenv(name, "off")
    status = runtime.fort_scope_create(0, c.byref(TOKEN()))
    assert status == Status.ARGUMENT
    assert runtime.fort_scope_error().decode().startswith(f"{name} must be ")

    # The failure leaves nothing behind that a later context would meet.
    monkeypatch.delenv(name)
    Scope(runtime).close()


def test_budget_variable_sets_budget_of_epoch(epoch_program):
    result = run_executable(epoch_program, FORT_RESIDENT_DEVICE_BUDGET="64K")
    assert result.stdout.split() == ["65536"]


@pytest.mark.parametrize(("value", "traced"), [("0", False), ("1", True)])
def test_trace_switch_decides_trace(epoch_program, value, traced):
    result = run_executable(epoch_program, FORT_RUNTIME_TRACE=value)
    assert result.returncode == 0, result.stderr
    assert ("FORT_SCOPED create" in result.stderr) == traced
