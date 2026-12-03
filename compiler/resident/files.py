"""Files a preparation or a build reads and writes: their identities, their names, and the records about them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypedDict


class Identity(TypedDict):
    """A file, by its resolved path, and the SHA-256 digest of its bytes."""

    path: str
    sha256: str


def identity(path: str | Path) -> Identity:
    """The identity of a file that exists."""
    path = Path(path).resolve(strict=True)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def distinct_name(path: Path) -> str:
    """A file name for a copy of ``path`` that copies of other files of the same name do not take."""
    return (
        hashlib.sha256(str(path).encode()).hexdigest()[:_NAME_DIGITS]
        + "_"
        + path.name
    )


def write_record(path: Path, value: object) -> None:
    """Write a record as JSON that a person can read."""
    path.write_text(json.dumps(value, indent=2) + "\n")


# Hexadecimal digits of a path's digest that tell copies of files of one name apart.
_NAME_DIGITS = 12
