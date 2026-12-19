"""Create worktrees from a temporary repository with the project's hooks."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


@pytest.fixture(name="checkout")
def make_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.chdir(source)
    run_git("init", "-q", "-b", "main")
    run_git("config", "user.name", "Tester")
    run_git("config", "user.email", "test@example.com")
    shutil.copy(ROOT / ".gitignore", ".gitignore")
    Path("scripts").mkdir()
    for hook in ("pre-commit", "pre-push"):
        shutil.copy(ROOT / "scripts" / hook, "scripts")
    run_git("add", ".gitignore", "scripts")
    run_git("commit", "-qm", "Install hooks")
    run_git("commit", "--allow-empty", "-qm", "Move main")
    run_git("config", "core.hooksPath", "scripts")
    Path(".venv").symlink_to(sys.prefix)
    return tmp_path / "new checkout"


def add_worktree(target: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/add_worktree.py",
            target,
            "topic",
            *args,
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def test_shares_environment_and_uses_hooks_from_new_branch(checkout):
    base = run_git("rev-parse", "HEAD^")
    result = add_worktree(checkout, "--base", base)
    assert result.returncode == 0, result.stderr
    assert run_git("branch", "--show-current") == "main"
    assert run_git("-C", str(checkout), "branch", "--show-current") == "topic"
    assert run_git("rev-parse", "topic") == base
    assert run_git("-C", str(checkout), "status", "--porcelain") == ""
    assert (checkout / ".venv").resolve() == Path(sys.prefix).resolve()
    for hook in ("pre-commit", "pre-push"):
        path = run_git(
            "-C", str(checkout), "rev-parse", "--git-path", f"hooks/{hook}"
        )
        assert (checkout / path).samefile(checkout / "scripts" / hook)


@pytest.mark.parametrize(
    "problem", [".venv", "core.hooksPath", "pre-commit", "pre-push"]
)
def test_missing_prerequisite_leaves_no_branch_or_worktree(checkout, problem):
    if problem == ".venv":
        Path(".venv").unlink()
    elif problem == "core.hooksPath":
        run_git("config", "core.hooksPath", "custom")
    else:
        (Path("scripts") / problem).chmod(0o644)

    result = add_worktree(checkout)
    assert result.returncode != 0
    assert problem in result.stderr
    assert not checkout.exists()
    assert not run_git("branch", "--list", "topic")
    if problem == "core.hooksPath":
        assert run_git("config", "core.hooksPath") == "custom"


def test_rejects_hooks_pointing_into_original_checkout(checkout):
    run_git("config", "core.hooksPath", str(Path.cwd() / "scripts"))
    result = add_worktree(checkout)
    assert result.returncode != 0
    assert "core.hooksPath" in result.stderr
    assert not checkout.exists()
    assert not run_git("branch", "--list", "topic")


def test_preserves_existing_directory(checkout):
    checkout.mkdir()
    existing = checkout / ".venv"
    existing.write_text("keep")
    result = add_worktree(checkout)
    assert result.returncode != 0
    assert existing.read_text() == "keep"
