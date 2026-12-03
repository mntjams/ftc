"""The maintained ELMM comparison cases and the outputs each run is compared on."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, TypeVar


HERE = Path(__file__).resolve().parent
CASE_NAMES = ("channel-simple", "channel")

_Output = TypeVar("_Output")
_Compared = TypeVar("_Compared", contravariant=True)


class Comparison(Protocol[_Compared]):
    """Compares the native and the observed value of one output file within the given tolerances."""

    def __call__(
        self, expected: _Compared, observed: _Compared, /, *, atol: float, rtol: float
    ) -> Mapping[str, Any]: ...


def select_configuration(originals: Mapping[str, Path], case: str, config: Path | None = None) -> Path:
    """The configuration directory of a maintained case, or of an explicit custom input."""
    if case not in CASE_NAMES:
        raise ValueError("unsupported ELMM case: " + case)
    if config is None:
        if case == "channel-simple":
            config = HERE / "cases/channel-simple"
        else:
            config = originals["elmm"] / "examples/channel"
    source = config.resolve(strict=True)
    if source.is_file():
        source = source.parent
    if not (source / "main.conf").is_file():
        raise ValueError("Configuration needs main.conf: " + str(source))
    return source


def read_outputs(directory: Path, reader: Callable[[Path], _Output]) -> dict[str, _Output]:
    """Retain final fields and averaged fields when the application emits them."""
    paths = [directory / "out.vtk"]
    if (directory / "avg.vtk").is_file():
        paths.append(directory / "avg.vtk")
    return {path.name: reader(path) for path in paths}


def compare_outputs(
    reference: Mapping[str, _Output], observed: Mapping[str, _Output], compare: Comparison[_Output]
) -> dict[str, Any]:
    if reference.keys() != observed.keys():
        raise ValueError("Final/averaged VTK output files differ from the native reference")
    files = {name: compare(expected, observed[name], atol=1e-6, rtol=1e-5) for name, expected in reference.items()}
    return {
        "schema_version": 2,
        "passed": all(row["passed"] for row in files.values()),
        "atol": 1e-6,
        "rtol": 1e-5,
        "files": files,
        "note": "Final and available averaged VTK fields; float32 output, no float64 halo claim.",
    }
