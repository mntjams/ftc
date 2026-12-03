"""The compiler names the kinds of syntax nodes by the names of the parser's classes, as strings."""

import ast
import re
from pathlib import Path

import fparser.two.Fortran2003 as fortran2003
import fparser.two.Fortran2008 as fortran2008
import fparser.two.utils as parser_utils

COMPILER = Path(__file__).resolve().parents[1]
# A class name of the parser: capitalized words joined by underscores, such as ``Block_Nonlabel_Do_Construct``.
_KIND = re.compile(r"[A-Z][a-z]+(?:_[A-Z][A-Za-z0-9]+)+")


def test_every_node_kind_the_compiler_names_is_one_the_parser_has():
    # A kind that no node has is a comparison that never holds, and nothing else says so.
    known = {
        name
        for module in (fortran2003, fortran2008, parser_utils)
        for name in dir(module)
    }
    unknown: dict[str, list[str]] = {}
    for path in sorted(COMPILER.rglob("*.py")):
        relative = path.relative_to(COMPILER)
        if relative.parts[0] in {"tests", "_local", "_legacy", "memory"}:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and _KIND.fullmatch(node.value)
                and node.value not in known
            ):
                unknown.setdefault(node.value, []).append(
                    f"{relative}:{node.lineno}"
                )
    assert unknown == {}
