"""Public build semantics shared by generated numerical code and calibration.

This is a build requirement, not a numerical equivalence or IEEE-observer
proof. NVCC does not expose all of these options through preprocessor macros;
consumers must validate and record the actual compile command.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import TypedDict

CONTRACT_ID = "separate-arithmetic-v1"
CUDA_OPTIONS = (
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
)
HOST_OPTIONS = ("-ffp-contract=off",)


class _ContractPayload(TypedDict):
    schema_version: int
    id: str
    required_cuda_options: list[str]
    required_host_options: list[str]


class NumericalContract(_ContractPayload):
    """The contract's payload and the digest that identifies it."""

    identity: str


def numerical_build_contract() -> NumericalContract:
    """Return fresh, canonical, versioned metadata for independent consumers."""
    payload: _ContractPayload = {
        "schema_version": 1,
        "id": CONTRACT_ID,
        "required_cuda_options": list(CUDA_OPTIONS),
        "required_host_options": list(HOST_OPTIONS),
    }
    identity = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {**payload, "identity": identity}


def cuda_compile_options() -> tuple[str, ...]:
    """Apply both device and generated host-worker requirements to NVCC."""
    return (*CUDA_OPTIONS, *("-Xcompiler=" + option for option in HOST_OPTIONS))


def numerical_source_prologue() -> str:
    """Bind requirements into source/artifact identity without a false guard."""
    contract = numerical_build_contract()
    return (
        "// Compiler numerical build contract: "
        + contract["id"]
        + " "
        + contract["identity"]
        + "\n"
        "// Required NVCC options: " + " ".join(cuda_compile_options()) + "\n"
        "// Consumers must enforce the public contract in the actual compile command.\n"
    )
