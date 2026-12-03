"""Small compiler-owned identities for optional actual submission diagnostics."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any


class Provenance:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def add(self, kind: str, **facts: Any) -> str:
        record = {"kind": kind, **facts}
        identity = sha256(
            json.dumps(
                {"schema_version": 1, **record},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        self.records[identity] = {"id": identity, **record}
        return identity

    def public(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "available": True,
            "activation": "FORT_RUNTIME_TRACE=1",
            "runtime_api": [
                "fort_scope_trace_set_v1",
                "fort_scope_trace_restore_v1",
            ],
            "records": [self.records[key] for key in sorted(self.records)],
            "unknown": "unknown",
            "semantics": "actual API submission and completed coherence commits; no physical execution timestamps",
            "batch_worker_attribution": "unavailable unless the individual implementation is explicitly tagged",
            "execution_error_attribution": "unavailable; existing numerical error reporting is unchanged",
        }
