"""Pinned source repositories, kept in a cache that outlives a run.

Worker nodes reach the internet slowly and unreliably. A run therefore does not
clone its inputs from upstream: each repository is kept in the cache as a bare
copy, and the run clones from that copy, which needs no network. A pin that is
a commit id is fetched only when the copy lacks it; a branch or a tag can move
upstream, so it is fetched on every run. Every commit a run took stays in the
copy, whatever upstream does to its history later. Fetches that fail or stall
are retried. ``run_on_node.sh`` fills the cache on the submitting host before
the job starts, where it can; this module's command line does that.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import tomllib

ATTEMPTS = 5
# Seconds to wait before each further attempt of a fetch.
BACKOFF = (10, 30, 60, 120)
# A transfer that stays below LOW_SPEED_BYTES a second for LOW_SPEED_SECONDS is abandoned and tried again.
LOW_SPEED_BYTES = 1000
LOW_SPEED_SECONDS = 60
# Branches and tags: the commits a pin can name. GitHub's pull-request refs and the like stay upstream.
REFS = ("+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*")
# A full commit id (SHA-1 or SHA-256) names one commit for good; any other revision can move.
COMMIT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# Where the copy keeps each commit a run took, so that a rewritten or deleted branch upstream cannot take it away.
PINS = "refs/pins/"


def _git(*argv: str | Path, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess[bytes]:
    env = dict(
        os.environ,
        GIT_TERMINAL_PROMPT="0",
        GIT_HTTP_LOW_SPEED_LIMIT=str(LOW_SPEED_BYTES),
        GIT_HTTP_LOW_SPEED_TIME=str(LOW_SPEED_SECONDS),
    )
    output = subprocess.DEVNULL if quiet else None
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *map(str, argv)], check=check, env=env, stdout=output, stderr=output
    )


def _retried(action: str, argv: Sequence[str | Path], undo: Path | None = None) -> None:
    """Run the network command ``argv``, again after a pause each time it fails; ``undo`` is what a failure leaves."""
    for attempt in range(ATTEMPTS):
        if _git(*argv, check=False).returncode == 0:
            return
        if undo is not None:
            shutil.rmtree(undo, ignore_errors=True)
        if attempt + 1 < ATTEMPTS:
            pause = BACKOFF[min(attempt, len(BACKOFF) - 1)]
            print(f"{action} failed; trying again in {pause} s ({attempt + 2} of {ATTEMPTS})", flush=True)
            time.sleep(pause)
    raise RuntimeError(f"{action} failed {ATTEMPTS} times")


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold ``path`` against jobs of other nodes that share the cache."""
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _commit(path: Path, revision: str) -> str | None:
    """The commit ``revision`` names in the repository at ``path``, if it names one there."""
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def repository(cache: Path, url: str, revision: str) -> tuple[Path, str]:
    """The cache's copy of ``url`` and the commit ``revision`` names there.

    A commit id is fetched from ``url`` only when the copy lacks it. A branch or a tag is fetched every time,
    since it can move; when ``url`` cannot be reached, the copy's last state of it is taken, with a warning.
    """
    path = cache / "git" / re.sub(r"[^A-Za-z0-9._-]+", "-", url.split("://", 1)[-1]).strip("-.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fixed = COMMIT_ID.fullmatch(revision) is not None
    with _locked(path.with_name(path.name + ".lock")):
        commit = _commit(path, revision) if fixed else None
        if commit is None:
            _git("init", "--quiet", "--bare", path)
            print(f"Fetching {url} into the source cache {path}", flush=True)
            try:
                _retried(f"Fetching {url}", ["-C", path, "fetch", "--quiet", "--prune", "--no-tags", "--", url, *REFS])
            except RuntimeError:
                commit = None if fixed else _commit(path, revision)
                if commit is None:
                    raise
                print(
                    f"WARNING: {url} could not be reached; taking {revision} as the cache last fetched it, {commit}",
                    flush=True,
                )
            if fixed and _commit(path, revision) is None:
                # A commit on no branch or tag: hosts such as GitHub hand it out by its id.
                _retried(f"Fetching {revision} from {url}", ["-C", path, "fetch", "--quiet", "--", url, revision])
            commit = _commit(path, revision)
            if commit is None:
                raise ValueError(f"{url} has no revision {revision}")
        _git("-C", path, "update-ref", PINS + commit, commit)
    return path, commit


def checkout(url: str, revision: str, destination: Path, cache: Path | None) -> str:
    """Check ``revision`` of ``url`` out at ``destination``, through ``cache`` if one is given; the commit it took.

    The checkout's ``origin`` is ``url`` either way, so what it records names upstream, not the cache.
    """
    if cache is None:
        _retried(f"Cloning {url}", ["clone", "--quiet", "--no-checkout", "--", url, destination], undo=destination)
        commit = _commit(destination, revision) or _commit(destination, "origin/" + revision)
        if commit is None:
            raise ValueError(f"{url} has no revision {revision}")
    else:
        path, commit = repository(cache, url, revision)
        _git("clone", "--quiet", "--no-checkout", "--", path, destination)
        if _commit(destination, commit) is None:
            # A commit on no branch or tag of the copy: only its pin reaches it.
            _git("-C", destination, "fetch", "--quiet", "--", path, PINS + commit)
        _git("-C", destination, "remote", "set-url", "origin", url)
    _git("-C", destination, "checkout", "--quiet", "--detach", commit)
    return commit


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fill the source cache with the pinned inputs of a description.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("description", type=Path, help="A description whose [inputs] name url and revision")
    parser.add_argument("names", nargs="+", help="The inputs to cache")
    args = parser.parse_args(argv)
    pins = tomllib.loads(args.description.read_text(encoding="utf-8"))["inputs"]
    for name in args.names:
        path, commit = repository(args.cache, pins[name]["url"], pins[name]["revision"])
        print("Source cache:", name, commit, path, flush=True)


if __name__ == "__main__":
    main()
