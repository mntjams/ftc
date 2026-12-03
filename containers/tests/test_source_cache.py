"""The source cache fetches a repository once and lets later runs check it out without upstream."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("source_cache", HERE / "source_cache.py")
source_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_cache)


def git(*argv, cwd=None):
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *map(str, argv)], cwd=cwd, text=True
    ).strip()


def commit(repository, text):
    (repository / "content").write_text(text)
    git("-C", repository, "add", "content")
    git("-C", repository, "commit", "-qm", text)
    return git("-C", repository, "rev-parse", "HEAD")


@pytest.fixture
def upstream(tmp_path):
    repository = tmp_path / "upstream"
    git("init", "-q", repository)
    return repository


def test_a_cached_revision_needs_no_upstream(tmp_path, upstream):
    revision = commit(upstream, "first\n")
    cache = tmp_path / "cache"
    source_cache.checkout(str(upstream), revision, tmp_path / "one", cache)
    assert (tmp_path / "one/content").read_text() == "first\n"
    # The checkout names upstream, not the cache it came through.
    assert git("-C", tmp_path / "one", "remote", "get-url", "origin") == str(upstream)
    shutil.move(upstream, tmp_path / "gone")
    source_cache.checkout(str(upstream), revision, tmp_path / "two", cache)
    assert git("-C", tmp_path / "two", "rev-parse", "HEAD") == revision
    assert git("-C", tmp_path / "two", "status", "--porcelain") == ""


def test_a_revision_the_cache_lacks_is_fetched(tmp_path, upstream):
    cache = tmp_path / "cache"
    source_cache.checkout(str(upstream), commit(upstream, "first\n"), tmp_path / "one", cache)
    later = commit(upstream, "second\n")
    source_cache.checkout(str(upstream), later, tmp_path / "two", cache)
    assert (tmp_path / "two/content").read_text() == "second\n"


def test_a_commit_on_no_branch_is_fetched_by_name(tmp_path, upstream):
    commit(upstream, "first\n")
    git("-C", upstream, "checkout", "-q", "--detach")
    loose = commit(upstream, "loose\n")
    git("-C", upstream, "checkout", "-q", "-")
    git("-C", upstream, "config", "uploadpack.allowAnySHA1InWant", "true")
    source_cache.checkout(f"file://{upstream}", loose, tmp_path / "one", tmp_path / "cache")
    assert (tmp_path / "one/content").read_text() == "loose\n"


def test_an_unreachable_upstream_is_tried_again_then_refused(tmp_path, monkeypatch, capsys):
    pauses = []
    monkeypatch.setattr(source_cache.time, "sleep", pauses.append)
    with pytest.raises(RuntimeError, match=f"failed {source_cache.ATTEMPTS} times"):
        source_cache.checkout(str(tmp_path / "missing"), "0" * 40, tmp_path / "one", tmp_path / "cache")
    assert len(pauses) == source_cache.ATTEMPTS - 1
    assert "trying again" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        source_cache.checkout(str(tmp_path / "missing"), "0" * 40, tmp_path / "two", None)
    assert not (tmp_path / "two").exists()


def test_the_command_line_fills_the_cache_from_a_description(tmp_path, upstream):
    revision = commit(upstream, "first\n")
    description = tmp_path / "application.toml"
    description.write_text(f'[inputs.app]\nurl = "{upstream}"\nrevision = "{revision}"\n')
    subprocess.run(
        [sys.executable, HERE / "source_cache.py", "--cache", tmp_path / "cache", description, "app"], check=True
    )
    shutil.move(upstream, tmp_path / "gone")
    source_cache.checkout(str(upstream), revision, tmp_path / "one", tmp_path / "cache")
    assert (tmp_path / "one/content").read_text() == "first\n"


def test_a_branch_follows_upstream(tmp_path, upstream):
    cache = tmp_path / "cache"
    first = commit(upstream, "first\n")
    branch = git("-C", upstream, "branch", "--show-current")
    assert source_cache.checkout(str(upstream), branch, tmp_path / "one", cache) == first
    later = commit(upstream, "second\n")
    assert source_cache.checkout(str(upstream), branch, tmp_path / "two", cache) == later
    assert (tmp_path / "two/content").read_text() == "second\n"


def test_a_branch_upstream_no_longer_serves_is_taken_as_last_fetched(tmp_path, upstream, monkeypatch, capsys):
    monkeypatch.setattr(source_cache.time, "sleep", lambda _seconds: None)
    cache = tmp_path / "cache"
    first = commit(upstream, "first\n")
    branch = git("-C", upstream, "branch", "--show-current")
    source_cache.checkout(str(upstream), branch, tmp_path / "one", cache)
    shutil.move(upstream, tmp_path / "gone")
    assert source_cache.checkout(str(upstream), branch, tmp_path / "two", cache) == first
    assert "could not be reached" in capsys.readouterr().out


def test_a_commit_once_taken_outlives_a_rewritten_upstream(tmp_path, upstream, monkeypatch):
    monkeypatch.setattr(source_cache.time, "sleep", lambda _seconds: None)
    cache = tmp_path / "cache"
    commit(upstream, "first\n")
    taken = commit(upstream, "second\n")
    source_cache.checkout(str(upstream), taken, tmp_path / "one", cache)
    # Upstream drops the commit from its history, and a later pin makes the cache fetch again.
    git("-C", upstream, "reset", "-q", "--hard", "HEAD~1")
    git("-C", upstream, "reflog", "expire", "--expire=now", "--all")
    git("-C", upstream, "gc", "-q", "--prune=now")
    source_cache.checkout(str(upstream), commit(upstream, "third\n"), tmp_path / "two", cache)
    # Only the copy's pin keeps the commit through a collection, such as git's automatic one.
    (copy,) = (path for path in (cache / "git").iterdir() if path.is_dir())
    git("-C", copy, "gc", "-q", "--prune=now")
    assert source_cache.checkout(str(upstream), taken, tmp_path / "three", cache) == taken
    assert (tmp_path / "three/content").read_text() == "second\n"
