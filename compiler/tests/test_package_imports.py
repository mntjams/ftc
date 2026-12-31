"""The compiler's packages import each other in one direction."""

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Each package imports only from those before it.
# What both `scopes` and `resident` ask of the sources is in `source_analysis`.
ORDER = ("ir", "frontend", "source_analysis", "scopes", "resident")


def list_imports(source: str, package: str) -> Iterator[tuple[int, str]]:
    """
    List the line and the absolute name of each import of a module in `package`.

    `from ..ir import nodes` in `compiler.scopes` imports `compiler.ir.nodes`.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            start = "." * node.level + (
                f"{node.module}." if node.module else ""
            )
            for alias in node.names:
                yield node.lineno, resolve_name(start + alias.name, package)


def find_wrong_imports(source: str, package: str) -> list[int]:
    """List the lines of a module in `package` that import from a later one."""
    _, own, *_ = package.split(".")
    later = {f"compiler.{name}" for name in ORDER[ORDER.index(own) + 1 :]}
    return sorted(
        {
            line
            for line, name in list_imports(source, package)
            if ".".join(name.split(".")[:2]) in later
        }
    )


def test_packages_import_only_earlier_ones():
    wrong = [
        f"{module}:{line}"
        for package in ORDER
        for path in sorted((ROOT / "compiler" / package).rglob("*.py"))
        for module in [path.relative_to(ROOT)]
        for line in find_wrong_imports(
            path.read_text(), ".".join(module.parent.parts)
        )
    ]

    # The message names every place, where pytest would shorten a long list.
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize(
    "statement",
    [
        "from compiler.resident.project import prepare",
        "from compiler.resident import project",
        "from compiler import ir, resident",
        "import compiler.resident.project as project",
        "from ..resident.project import prepare",
        "from .. import resident",
        "def find():\n    from compiler.resident.project import prepare",
        "if TYPE_CHECKING:\n    from compiler.resident.project import prepare",
    ],
)
def test_import_of_later_package_is_found(statement: str):
    assert find_wrong_imports(statement, "compiler.scopes") == [
        statement.count("\n") + 1
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "from compiler.frontend.syntax import kind_of",
        "from compiler.scopes.regions import extract",
        "from .regions import extract",
        "from ..ir import nodes",
        "import compiler.residents",
        "name = 'compiler.resident.project'",
    ],
)
def test_other_imports_are_allowed(statement: str):
    assert find_wrong_imports(statement, "compiler.scopes") == []
