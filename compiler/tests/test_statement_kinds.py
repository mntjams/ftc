"""Only the shared answer lists statements by what they do."""

import ast
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from textwrap import dedent

import pytest
from fparser.two import Fortran2008

from compiler.frontend.syntax import load_parser

COMPILER = Path(__file__).resolve().parents[1]

# The modules that know the kinds of statements and what each kind does.
OWNERS = frozenset(
    {
        "frontend/accepted_forms.py",
        "frontend/changed_references.py",
        "frontend/control_flow.py",
        "frontend/syntax.py",
        "source_analysis/statement_effects.py",
    }
)

# What a comment above a list says to keep it, such as
# ``# Own statement list: what a split can copy.``
REASON = re.compile(r"#\s*Own statement list: \S")


def list_executable_kinds() -> set[str]:
    """List fparser's names of executable statements and constructs."""
    load_parser()
    return {
        kind
        for syntax in (
            Fortran2008.Action_Stmt,
            Fortran2008.Executable_Construct,
        )
        for kind in syntax.subclass_names
    } - {"Action_Stmt", "Comment", "End_Function_Stmt", "End_Subroutine_Stmt"}


def read_kinds(items: Iterable[ast.expr | None], kinds: set[str]) -> set[str]:
    """Read the kinds among the items of a list, by their names or classes."""
    found: set[str] = set()
    for item in items:
        if isinstance(item, ast.Starred):
            item = item.value
        if isinstance(item, ast.Set | ast.Tuple | ast.List):
            found |= read_kinds(item.elts, kinds)
            continue

        kind = None
        if isinstance(item, ast.Constant):
            kind = item.value
        elif isinstance(item, ast.Name):
            kind = item.id
        elif isinstance(item, ast.Attribute):
            kind = item.attr
        if isinstance(kind, str) and (
            kind in kinds or kind.endswith("_Do_Construct")
        ):
            found.add(kind)
    return found


def find_lists(source: str, kinds: set[str]) -> Iterator[int]:
    """Find the lines of lists of two or more kinds without a reason."""
    lines = source.splitlines()

    def has_reason(line: int) -> bool:
        """Look for one in the comments directly above a line."""
        while line > 1 and lines[line - 2].lstrip().startswith("#"):
            line -= 1
            if REASON.search(lines[line - 1]):
                return True
        return False

    def visit(node: ast.AST, statement: int) -> Iterator[int]:
        if isinstance(node, ast.stmt):
            statement = node.lineno
        if isinstance(node, ast.Set | ast.Tuple | ast.List | ast.Dict):
            items = node.keys if isinstance(node, ast.Dict) else node.elts
            if len(read_kinds(items, kinds)) > 1:
                if not has_reason(statement) and not has_reason(node.lineno):
                    yield node.lineno
                return
        for child in ast.iter_child_nodes(node):
            yield from visit(child, statement)

    return visit(ast.parse(source), 0)


def test_passes_ask_what_statements_do():
    kinds = list_executable_kinds()
    found = [
        f"{path.relative_to(COMPILER)}:{line}"
        for path in sorted(COMPILER.rglob("*.py"))
        for name in [path.relative_to(COMPILER).as_posix()]
        if name not in OWNERS and not name.startswith("tests/")
        for line in find_lists(path.read_text(), kinds)
    ]

    # The message names every place, where pytest would shorten a long list.
    assert not found, "\n".join(
        [
            "Ask `statement_effects` or `evaluations`, or say above the list",
            "what else it is for: `# Own statement list: ...`",
            *found,
        ]
    )


@pytest.mark.parametrize(
    "statement",
    [
        '_CHANGING = frozenset({"Call_Stmt", "Allocate_Stmt"})',
        '_JUMPS = ("Exit_Stmt", "Cycle_Stmt")',
        '_READING = {"Call_Stmt": read_call, "Read_Stmt": read_items}',
        '_MIXED = OTHERS | {*("If_Construct", "Else_Stmt"), "Where_Construct"}',
        "found = walk(nest, (Fortran2003.Call_Stmt, Read_Stmt))",
        dedent("""\
            def may_change(node):
                # Statements that change something.
                return kind_of(node) in {"Call_Stmt", "Read_Stmt"}"""),
    ],
)
def test_private_list_of_statements_is_found(statement):
    assert list(find_lists(statement, list_executable_kinds())) == [
        statement.count("\n") + 1
    ]


@pytest.mark.parametrize(
    "statement",
    [
        'kind_of(node) == "Call_Stmt"',
        '_PARTS = frozenset({"Else_If_Stmt", "Else_Stmt", "End_If_Stmt"})',
        '_DECLARING = {"Save_Stmt", "Type_Declaration_Stmt"}',
        '_ONE = {"Call_Stmt", "Function_Reference"}',
        dedent("""\
            # The statements that a split copies.
            # Own statement list: how each is written.
            _COPIED = frozenset({"Assignment_Stmt", "If_Stmt"})"""),
    ],
)
def test_other_lists_and_those_with_reason_are_allowed(statement):
    assert not list(find_lists(statement, list_executable_kinds()))
