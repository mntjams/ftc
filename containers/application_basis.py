"""Prepare and check the ELMM and PoisFFT sources a comparison builds from, without changing upstream checkouts.

ELMM's description names the revision of each that it was written for. A
checkout of that revision or of a descendant is taken as it is: the basis is
a clean clone of the commit it stands at, and the receipt records that commit
and the digest of every file, so that a result can be traced to its sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# The description of ELMM's master branch: a description is the one place that says which revisions it is
# written for. That of the head of ELMM's development branch stands beside it, as dev.toml.
DESCRIPTION = HERE.parent / "benchmarks/elmm/master.toml"


def digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def application_paths(app_root: Path) -> dict[str, Path]:
    root = app_root.resolve(strict=True)
    candidates = [root / name for name in ("elmm", "ELMM") if (root / name / "src/SConstruct").is_file()]
    if len(candidates) != 1 or not (root / "PoisFFT/src/SConstruct").is_file():
        raise ValueError("app_root must contain one ELMM (elmm/ or ELMM/) and sibling PoisFFT/")
    return {"elmm": candidates[0], "PoisFFT": root / "PoisFFT"}


def tracked_path(paths: Mapping[str, Path], name: str) -> Path:
    """The file a ``repository/relative`` name stands for, inside that repository's checkout."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 2 or relative.parts[0] not in paths:
        raise ValueError("invalid application source name: " + name)
    path = (paths[relative.parts[0]] / Path(*relative.parts[1:])).resolve(strict=True)
    if not path.is_relative_to(paths[relative.parts[0]].resolve()):
        raise ValueError("application source escapes its tree: " + name)
    return path


def revisions(description: Path = DESCRIPTION) -> dict[str, dict[str, str]]:
    """The repository and revision of each application source tree, as ELMM's description names them."""
    inputs = tomllib.loads(description.read_text())["inputs"]
    return {name: {"url": inputs[name]["url"], "revision": inputs[name]["revision"]} for name in ("elmm", "PoisFFT")}


def repository_provenance(
    paths: Mapping[str, Path], described: Mapping[str, Mapping[str, str]], command: Callable[..., tuple[str, float]]
) -> dict[str, Any]:
    """Require clean checkouts based on the described revisions; record what they hold."""
    repositories: dict[str, dict[str, Any]] = {}
    for name, root in paths.items():

        def git(*arguments: str) -> str:
            text, _elapsed = command(["git", "-C", root, *arguments], timeout=30)
            return text.rstrip("\n")

        if Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve():
            raise ValueError("application source must be its own Git checkout: " + name)
        revision = git("rev-parse", "--verify", "HEAD")
        base = described[name]["revision"]
        try:
            based = git("merge-base", base, "HEAD") == base
        except RuntimeError:
            based = False
        if not based:
            raise ValueError(f"application repository is not based on {base}: " + name)
        if git("status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none"):
            raise ValueError("application repository has changed tracked inputs: " + name)
        # Include ignored files in this query. An ignored Fortran/include/build
        # input must not silently enter the copied application either.
        omitted: list[str] = []
        for relative in filter(None, git("ls-files", "--others", "-z").split("\0")):
            path = Path(relative)
            if (
                path.suffix not in {".o", ".mod", ".pyc"}
                and "__pycache__" not in path.parts
                and not path.name.startswith(".sconsign")
            ):
                raise ValueError("application repository has untracked input: " + name + "/" + relative)
            omitted.append(relative)
        hashes: dict[str, str] = {}
        for relative in filter(None, git("ls-files", "-z").split("\0")):
            path = tracked_path(paths, name + "/" + relative)
            if not path.is_file():
                raise ValueError("unsupported tracked application input: " + name + "/" + relative)
            hashes[relative] = digest(path)
        repositories[name] = {
            **described[name],
            "head": revision,
            "at_revision": revision == base,
            "tracked_clean": True,
            "tracked_sha256": hashes,
            "omitted_untracked_artifacts": sorted(omitted),
        }
    return {"schema_version": 2, "repositories": repositories}


def preparation_receipt(root: Path) -> Path:
    return root.parent / (root.name + "-preparation.json")


def prepare_application_basis(upstream_root: Path, destination: Path, *, description: Path = DESCRIPTION) -> Path:
    """Create clean checkouts of the commits the upstream checkouts stand at, or validate existing ones.

    Each must be the revision the description names or a descendant of it.
    The sources are the upstream ones, unchanged: both executables of a
    comparison are built from them. Changes that are not committed would not
    be in a clone, so an upstream checkout that has some is refused.
    """
    described = revisions(description)
    destination = destination.resolve()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
    commands: list[dict[str, Any]] = []

    def command(argv: Sequence[str | Path], *, timeout: float = 120) -> tuple[str, float]:
        argv = [str(value) for value in argv]
        started = time.monotonic()
        result = subprocess.run(argv, text=True, capture_output=True, env=environment, timeout=timeout, check=False)
        elapsed = time.monotonic() - started
        commands.append(
            {"argv": argv, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        )
        if result.returncode:
            raise RuntimeError("application source preparation failed: " + result.stderr)
        return result.stdout, elapsed

    def git(root: Path, *arguments: str) -> str:
        text, _elapsed = command(["git", "-c", "core.hooksPath=/dev/null", "-C", root, *arguments])
        return text.rstrip("\n")

    def validate() -> dict[str, Any]:
        return repository_provenance(application_paths(destination), described, command)

    if destination.exists():
        validate()
        return destination
    upstream = application_paths(upstream_root)
    if any(destination == root or destination.is_relative_to(root) for root in upstream.values()):
        raise ValueError("prepared application basis must stay outside upstream repositories")
    receipt_path = preparation_receipt(destination)
    if receipt_path.exists():
        raise ValueError("prior application preparation evidence exists; choose a new destination")
    destination.mkdir(parents=True)
    receipt: dict[str, Any]
    receipt = {
        "schema_version": 2,
        "status": "in_progress",
        "no_builds_or_applications": True,
        "recipe_sha256": digest(__file__),
        "description_sha256": digest(description),
        "commands": commands,
    }
    try:
        for name, origin in upstream.items():
            if git(origin, "status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none"):
                raise ValueError("application repository has changes that are not committed: " + name)
            target = destination / name
            command(
                [
                    "git",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "clone",
                    "--no-checkout",
                    "--no-hardlinks",
                    "--",
                    origin,
                    target,
                ]
            )
            git(target, "checkout", "--detach", git(origin, "rev-parse", "--verify", "HEAD"))
            if git(target, "status", "--porcelain=v1", "--untracked-files=all"):
                raise ValueError("upstream checkout is not clean")
        receipt.update(status="prepared_clean_common_basis", repositories=validate())
    except BaseException as error:
        receipt.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-root",
        type=Path,
        required=True,
        help="Prepared upstream elmm/PoisFFT siblings; neither repository is changed",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New clean comparison checkouts, or an existing basis to validate"
    )
    parser.add_argument(
        "--description",
        type=Path,
        default=DESCRIPTION,
        help="The description whose revisions the checkouts are based on (default: that of ELMM's master branch)",
    )
    args = parser.parse_args()
    print(prepare_application_basis(args.upstream_root, args.output, description=args.description))


if __name__ == "__main__":
    main()
