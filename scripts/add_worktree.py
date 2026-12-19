"""Create a branch and worktree sharing this checkout's Python environment."""

import argparse
import os
import subprocess
from pathlib import Path


def check_hooks(root: Path) -> None:
    """Check that Git uses both executable hooks from this worktree."""
    for name in ("pre-commit", "pre-push"):
        path = subprocess.check_output(
            ["git", "rev-parse", "--git-path", f"hooks/{name}"],
            cwd=root,
            text=True,
        ).strip()
        hook = root / "scripts" / name
        if not hook.is_file() or not os.access(hook, os.X_OK):
            raise SystemExit(f"Missing or non-executable hook: {hook}")
        if Path(path) != Path("scripts") / name:
            raise SystemExit(
                f"Git in {root} uses {path}. Set core.hooksPath to the "
                "relative path scripts as shown in README.md."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new worktree path")
    parser.add_argument("branch", help="new branch name")
    parser.add_argument(
        "--base",
        default="HEAD",
        help="start from this revision (default: HEAD)",
    )
    args = parser.parse_args()

    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    environment = (root / ".venv").resolve()
    python = environment / "bin/python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise SystemExit(
            f"Cannot run {python}. See Development setup in README.md."
        )
    check_hooks(root)

    target = args.directory.absolute()
    subprocess.run(
        [
            "git",
            "worktree",
            "add",
            "--no-track",
            "-b",
            args.branch,
            "--",
            target,
            args.base,
        ],
        check=True,
    )
    check_hooks(target)
    (target / ".venv").symlink_to(environment, target_is_directory=True)
    print(f"{target} shares {environment}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
    except OSError as error:
        raise SystemExit(str(error)) from None
