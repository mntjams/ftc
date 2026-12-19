"""
`scripts/check_standards.py` and its flags, run on temporary repositories.

Each repository has this repository's `pyproject.toml`, so the check uses the
tracked line limit.
"""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_standards

ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = ROOT / "scripts" / "check_standards.py"

# Each source has one violation of one rule.
LONG_COMMENT = "# " + "x" * 79 + "\n"
POSITIONAL_READ = """\
from fparser.two.utils import Base


def inspect(call: Base):
    return call.items[0]
"""
FORTRAN = """\
SOURCE = "\\n".join(["subroutine f(a)", "end subroutine f"])
"""
PARENT_READ = """\
from fparser.two.utils import Base


def inspect(node: Base):
    return node.parent
"""
PARENT_CORRECTION = (
    "use a syntax parent reader (get_parent, find_parent_of_kind, "
    "find_parent_past, find_parent_begun_by, walk_ancestors)"
)
SUMMARY_HEADER = "rule                          violations  files\n"


class Repository:
    """An empty repository with this repository's settings."""

    def __init__(self, folder: Path):
        self.folder = folder

    def run_git(self, *arguments: str) -> str:
        """Run git in the repository and return what it printed."""
        return subprocess.run(
            ["git", "-C", str(self.folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def write(self, path: str, text: str | bytes) -> None:
        """Write `text` to the file at `path` in the repository."""
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            file.write_bytes(text)
        else:
            file.write_text(text)

    def stage(self, path: str, text: str | bytes) -> None:
        """Write `text` to `path` and stage it."""
        self.write(path, text)
        self.run_git("add", path)

    def commit(self) -> str:
        """Commit staged changes and return the commit's id."""
        self.run_git(
            "-c",
            "user.name=Tester",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "Change modules",
        )
        return self.run_git("rev-parse", "HEAD").strip()

    def run_check(
        self, *arguments: str, folder: str = "."
    ) -> subprocess.CompletedProcess[str]:
        """Run the check with `arguments` from `folder` of the repository."""
        return subprocess.run(
            [sys.executable, str(CHECK_SCRIPT), *arguments],
            cwd=self.folder / folder,
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repository:
    """Set up a repository outside any repository this suite runs in."""
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("STANDARDS_BASE", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    return Repository(tmp_path)


@pytest.mark.parametrize(
    "arguments",
    [["--bogus"], ["--all", "--bogus"], ["compiler"], ["--su"], ["--al"]],
)
def test_invalid_arguments_exit_2(repository: Repository, arguments: list[str]):
    repository.write("compiler/code.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


def test_all_reads_working_folder(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/edited.py", "answer = 42\n")
    repository.stage("compiler/deleted.py", "answer = 42\n")
    repository.stage("compiler/tests/old.py", LONG_COMMENT)
    repository.stage(".gitignore", "ignored.py\n")
    base = repository.commit()
    repository.stage("compiler/fixed.py", LONG_COMMENT)
    repository.write("compiler/fixed.py", "answer = 42\n")
    repository.write("compiler/edited.py", "answer = 42\n" + LONG_COMMENT)
    (repository.folder / "compiler/deleted.py").unlink()
    repository.write("compiler/new/untracked.py", LONG_COMMENT)
    repository.write("compiler/ignored.py", LONG_COMMENT)
    repository.write("other/outside.py", LONG_COMMENT)
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")

    # The incremental check reads what is staged, not the working folder.
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/fixed.py:1: wrap at 80 columns\n"

    # `--all` ignores the base of the incremental check.
    monkeypatch.setenv("STANDARDS_BASE", base)
    result = repository.run_check("--all")

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        "compiler/edited.py:2: wrap at 80 columns",
        "compiler/new/untracked.py:1: wrap at 80 columns",
        "compiler/tests/old.py:1: wrap at 80 columns",
    ]


@pytest.mark.parametrize("arguments", [["--summary"], ["--all", "--summary"]])
def test_summary_counts_violations_and_files(
    repository: Repository, arguments: list[str]
):
    repository.stage(
        "compiler/two_rules.py", POSITIONAL_READ + LONG_COMMENT + LONG_COMMENT
    )
    repository.stage("compiler/parent.py", PARENT_READ)
    repository.stage("compiler/fortran.py", FORTRAN)
    repository.stage("compiler/tests/long.py", LONG_COMMENT)
    repository.stage("compiler/clean.py", "answer = 42\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           3      2\n"
        "positional fparser reads               1      1\n"
        "fparser parent reads                   1      1\n"
        "Fortran built without dedent           1      1\n"
        "glossary terms                         0      0\n"
        "articles in test names                 0      0\n"
        "replace on a test constant             0      0\n"
        "total                                  6      4\n"
        "files scanned: 5\n"
    )


FLAGS = [[], ["--summary"], ["--all"], ["--all", "--summary"]]


@pytest.mark.parametrize("arguments", FLAGS)
@pytest.mark.parametrize("modules", [0, 2])
def test_clean_scan_passes(
    repository: Repository, arguments: list[str], modules: int
):
    for number in range(modules):
        repository.stage(f"compiler/clean{number}.py", "answer = 42\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 0, result.stderr
    if "--summary" in arguments:
        assert result.stdout == (
            SUMMARY_HEADER + "comment and docstring length           0      0\n"
            "positional fparser reads               0      0\n"
            "fparser parent reads                   0      0\n"
            "Fortran built without dedent           0      0\n"
            "glossary terms                         0      0\n"
            "articles in test names                 0      0\n"
            "replace on a test constant             0      0\n"
            "total                                  0      0\n"
            f"files scanned: {modules}\n"
        )
    else:
        assert result.stdout == ""


@pytest.mark.parametrize("arguments", FLAGS)
def test_unparsable_module_exits_2(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/broken.py", "def f(:\n")
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/broken.py:1:" in result.stderr
    assert "Traceback" not in result.stderr
    if "--summary" in arguments:
        assert "comment and docstring length           1      1" in (
            result.stdout
        )
    else:
        assert result.stdout == "compiler/long.py:1: wrap at 80 columns\n"


def test_unparsable_previous_text_exits_2(repository: Repository):
    repository.stage("compiler/fixed.py", "def f(:\n")
    repository.commit()
    # The previous text is read only to match findings of the new one.
    repository.stage("compiler/fixed.py", LONG_COMMENT)

    result = repository.run_check()

    assert result.returncode == 2, result.stderr
    assert "compiler/fixed.py" in result.stderr
    assert "Traceback" not in result.stderr


def test_unknown_base_exits_2(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/long.py", LONG_COMMENT)
    monkeypatch.setenv("STANDARDS_BASE", "no-such-revision")

    result = repository.run_check()

    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr


def test_missing_settings_exit_2(repository: Repository):
    repository.write("compiler/long.py", LONG_COMMENT)
    (repository.folder / "pyproject.toml").unlink()

    result = repository.run_check("--all")

    assert result.returncode == 2, result.stderr
    assert "pyproject.toml" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_check_from_subfolder_reads_whole_repository(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/tests/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments, folder="compiler/tests")

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/tests/long.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_module_not_utf8_exits_2(repository: Repository, arguments: list[str]):
    repository.stage("compiler/latin.py", "# \xe9\n".encode("latin-1"))
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert "compiler/latin.py" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == "compiler/long.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_links_are_not_modules(repository: Repository, arguments: list[str]):
    repository.write("other/outside.py", LONG_COMMENT)
    (repository.folder / "compiler").mkdir()
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")
    repository.run_git("add", "compiler/link.py")
    repository.stage("compiler/long.py", LONG_COMMENT)

    result = repository.run_check(*arguments, "--summary")

    assert result.returncode == 1, result.stderr
    assert result.stdout.endswith("files scanned: 1\n")


def find_parent_findings(
    source: str,
    filename: str = "compiler/example.py",
    *,
    path: str | None = None,
) -> list[check_standards.Finding]:
    """Return parent-read findings from `check_source`."""
    return [
        finding
        for finding in check_standards.check_source(source, filename, path=path)
        if finding.rule == "fparser parent reads"
    ]


def test_flags_parent_read_on_base_parameter():
    findings = find_parent_findings(PARENT_READ)

    assert len(findings) == 1
    finding = findings[0]
    assert finding.line == 5
    assert finding.rule == "fparser parent reads"
    assert finding.correction == PARENT_CORRECTION
    assert finding.evidence == ast.dump(
        ast.parse("node.parent", mode="eval").body
    )


def test_tracks_fparser_imports_and_type_annotations():
    source = """\
from pathlib import Path
from typing import Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from fparser.two.utils import Base as FBase
    from fparser.two.Fortran2003 import Call_Stmt as Call
    from fparser.two import Fortran2008 as f08
    import fparser.two.Fortran2003 as f03
    import fparser.two.utils as fp_utils
    from fparser.two.Fortran2003 import Part_Ref


def inspect(
    a: FBase,
    b: Call | None,
    c: None | f08.Do_Construct,
    d: Optional[f03.Name],
    e: Union[fp_utils.Base, None],
    f: "Part_Ref | None",
    g: list[FBase],
    h: FBase | Path,
):
    local: FBase | None = None
    return (
        a.parent,
        b.parent,
        c.parent,
        d.parent,
        e.parent,
        f.parent,
        local.parent,
        g.parent,
        h.parent,
    )
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [
        25,
        26,
        27,
        28,
        29,
        30,
        31,
    ]


def test_tracks_qualified_fparser_module_and_ignores_local_base():
    source = """\
import fparser.two.Fortran2003
from fparser.two import utils as u
from fparser.two.Fortran2008 import Block_Construct


def inspect(a: fparser.two.Fortran2003.Expr, b: u.Base, c: Block_Construct):
    return a.parent, b.parent, c.parent


def local_only():
    class Base:
        parent = None

    x: Base = Base()
    return x.parent
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [7, 7, 7]


def test_tracks_local_annotation_and_clears_on_non_fparser_annotation():
    source = """\
from pathlib import Path
from fparser.two.utils import Base


def inspect(node: Base):
    other: Base = node
    node: Path = Path("a")
    return other.parent, node.parent
"""
    findings = find_parent_findings(source)

    assert [finding.evidence for finding in findings] == [
        ast.dump(ast.parse("other.parent", mode="eval").body)
    ]


def test_flags_getattr_and_direct_reader_and_chained_parent_reads():
    source = """\
from fparser.two.utils import Base


def inspect(node: Base, other: object):
    a = getattr(node, "parent")
    b = getattr(node, "parent", None)
    c = find_statement_of(other).parent
    d = syntax.find_statement_of(other).parent
    e = getattr(get_designator(other), "parent", None)
    f = node.parent.parent
    g = getattr(getattr(node, "parent", None), "parent", None)
    h = getattr(node.parent, "parent", None)
    i = getattr(node, "parent", None).parent
    j = getattr(node, "name", None)
    k = getattr(node, "parent", default=None)
    l = getattr(other, "parent", None)
    return a, b, c, d, e, f, g, h, i, j, k, l
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [
        5,
        6,
        7,
        8,
        9,
        10,
        10,
        11,
        11,
        12,
        12,
        13,
        13,
    ]
    chained = ast.parse("node.parent.parent", mode="eval").body
    assert ast.dump(chained) in [finding.evidence for finding in findings]
    assert ast.dump(ast.parse("node.parent", mode="eval").body) in [
        finding.evidence for finding in findings
    ]


def test_tracks_loops_and_comprehensions_over_fparser_iterators():
    source = """\
def inspect(tree, node, paths):
    for a in walk(tree):
        _ = a.parent
    for b in walk(tree, Call_Stmt):
        _ = b.parent
    for c in syntax.list_children(node):
        _ = c.parent
    for d in walk_ancestors(node):
        _ = d.parent
    _ = [e.parent for e in walk(tree)]
    _ = {f.parent for f in list_children(node)}
    _ = {g: g.parent for g in walk_ancestors(node)}
    _ = list(h.parent for h in walk(tree, Name))
    _ = e.parent
    for x in paths:
        _ = x.parent
    return [p.parent for p in paths]
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [
        3,
        5,
        7,
        9,
        10,
        11,
        12,
        13,
    ]


def test_loop_rebind_clears_tracked_name_and_nested_comprehension_is_scoped():
    source = """\
from fparser.two.utils import Base


def inspect(node: Base, paths):
    _ = [node.parent for node in paths]
    first = node.parent
    for node in paths:
        _ = node.parent
    second = node.parent
    return first, second
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [6]


def test_tracks_assignments_unpacking_walrus_and_clears_on_rebind():
    source = """\
from pathlib import Path
from fparser.two.utils import Base


def inspect(node: Base, other: object):
    alias = node
    a = alias.parent
    stmt = find_statement_of(other)
    b = stmt.parent
    picked = stmt if stmt is not None else node
    c = picked.parent
    fallback = find_parent_of_kind(other, "If_Stmt") or node
    d = fallback.parent
    node = node.parent
    e = node.parent
    below, above = node, getattr(node, "parent", None)
    f = above.parent
    while (parent := getattr(above, "parent", None)) is not None:
        above = parent
        g = parent.parent
    node = Path("file.f90")
    h = node.parent
    return a, b, c, d, e, f, g, h
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [
        7,
        9,
        11,
        13,
        14,
        15,
        16,
        17,
        18,
        20,
    ]


def test_tracks_branches_and_scopes_cleanly():
    source = """\
from pathlib import Path
from fparser.two.utils import Base


def with_branches(node: Base, flag: bool):
    if flag:
        stmt = find_statement_of(node)
        return stmt.parent
    if flag:
        node = Path("a")
        return node.parent
    after_early = node.parent
    if flag:
        target = Path("a")
    else:
        target = find_statement_of(node)
    in_one = target.parent
    if flag:
        node = Path("a")
    else:
        node = Path("b")
    cleared = node.parent
    return after_early, in_one, cleared


def separate_scope(node):
    return node.parent
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [8, 12, 17]


def test_ignores_parent_writes_and_non_fparser_parent_reads():
    source = """\
from pathlib import Path
from fparser.two.utils import Base


def write_and_delete(node: Base, parent: Base):
    node.parent = parent
    node.parent: Base | None = parent
    del node.parent


def non_fparser(
    path: Path,
    scope: Scope,
    frame: Frame,
    routine: Routine,
    kinds: KindScope,
    schema: DerivedTypeSchema,
    table: SymbolTable,
):
    return (
        path.parent,
        scope.parent,
        frame.parent,
        routine.parent,
        kinds.parent,
        schema.parent,
        table.parent,
        __spec__.parent,
    )
"""
    assert find_parent_findings(source) == []


def test_syntax_module_is_exempt_for_current_and_previous_text():
    assert (
        find_parent_findings(PARENT_READ, "compiler/frontend/syntax.py") == []
    )
    assert (
        find_parent_findings(
            PARENT_READ,
            "compiler/frontend/syntax.py (before the change)",
            path="compiler/frontend/syntax.py",
        )
        == []
    )
    module = check_standards.Module(
        "compiler/frontend/syntax.py",
        (PARENT_READ + LONG_COMMENT).encode(),
        PARENT_READ.encode(),
    )
    assert [finding.rule for finding in check_standards.find_new(module)] == [
        "comment and docstring length"
    ]


def test_syntax_module_exempt_in_cli_while_tests_are_checked(
    repository: Repository,
):
    repository.stage("compiler/frontend/syntax.py", PARENT_READ)
    repository.stage("compiler/tests/example.py", PARENT_READ)
    repository.commit()
    repository.stage(
        "compiler/frontend/syntax.py", PARENT_READ + "\n" + LONG_COMMENT
    )
    repository.stage("compiler/tests/example.py", PARENT_READ)

    incremental = repository.run_check()
    assert incremental.returncode == 1, incremental.stderr
    assert incremental.stdout == (
        "compiler/frontend/syntax.py:7: wrap at 80 columns\n"
    )

    whole = repository.run_check("--all")
    assert whole.returncode == 1, whole.stderr
    assert whole.stdout.splitlines() == [
        "compiler/frontend/syntax.py:7: wrap at 80 columns",
        f"compiler/tests/example.py:5: {PARENT_CORRECTION}",
    ]


def test_incremental_mode_allows_moved_parent_read_and_flags_new_one(
    repository: Repository,
):
    repository.stage("compiler/example.py", PARENT_READ)
    repository.commit()

    moved = "\n\n" + PARENT_READ
    repository.stage("compiler/example.py", moved)
    result = repository.run_check()
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    added = moved + "\n\ndef extra(other: Base):\n    return other.parent\n"
    repository.stage("compiler/example.py", added)
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout == (f"compiler/example.py:11: {PARENT_CORRECTION}\n")


def test_attribute_and_subscript_writes_keep_node_tracked():
    source = """\
from fparser.two.utils import Base


def inspect(node: Base, parent: Base, mapping: dict):
    node.parent = parent
    mapping[node] = 1
    return node.parent
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [7]


def test_lambda_shadows_tracked_name_and_augassign_clears_it():
    source = """\
from fparser.two.utils import Base


def inspect(node: Base, other: object):
    fn = lambda node: node.parent
    checked = (lambda x=node.parent: x)()
    node += 1
    return fn, checked, node.parent
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [6]


def test_mixed_ifexp_and_or_are_not_tracked_as_fparser_nodes():
    source = """\
from pathlib import Path
from fparser.two.utils import Base


def inspect(node: Base, flag: bool):
    mixed_if = node if flag else Path("a")
    mixed_or = node or Path("a")
    nullable = node if flag else None
    return mixed_if.parent, mixed_or.parent, nullable.parent
"""
    findings = find_parent_findings(source)

    assert [finding.evidence for finding in findings] == [
        ast.dump(ast.parse("nullable.parent", mode="eval").body)
    ]


def test_flags_parent_reads_in_call_keywords_and_headers():
    source = """\
from fparser.two.utils import Base


def inspect(node: Base, helper, ctx, xs, targets):
    helper(parent=node.parent)
    helper(**node.parent)
    helper(p=(q := node.parent))
    after_kw = q.parent
    for targets[node.parent] in xs:
        pass
    with ctx as targets[node.parent]:
        pass

    @helper(node.parent)
    class Inner(node.parent, meta=node.parent):
        pass

    return after_kw, Inner
"""
    findings = find_parent_findings(source)

    assert [finding.line for finding in findings] == [
        5,
        6,
        7,
        8,
        9,
        11,
        14,
        15,
        15,
    ]


def test_commit_checks_revision_without_reading_index_or_working_folder(
    repository: Repository,
):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)
    topic = repository.commit()

    # Stage a clean fix and write another violation to the working folder.
    repository.stage("compiler/code.py", "answer = 2\n")
    repository.write("compiler/code.py", POSITIONAL_READ)
    cached_before = repository.run_git("diff", "--cached")
    working_before = (repository.folder / "compiler/code.py").read_text()

    result = repository.run_check("--base", base, "--commit", topic)

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/code.py:1: wrap at 80 columns\n"
    assert repository.run_git("diff", "--cached") == cached_before
    assert (repository.folder / "compiler/code.py").read_text() == (
        working_before
    )


def test_clean_commit_ignores_staged_and_working_folder_violations(
    repository: Repository,
):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", "answer = 2\n")
    topic = repository.commit()

    repository.stage("compiler/code.py", LONG_COMMENT)
    repository.write("compiler/code.py", POSITIONAL_READ)

    result = repository.run_check("--base", base, "--commit", topic)

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_commit_ignores_moved_and_renamed_existing_findings(
    repository: Repository,
):
    repository.stage("compiler/old.py", LONG_COMMENT + "answer = 1\n")
    base = repository.commit()
    repository.run_git("rm", "-q", "compiler/old.py")
    repository.stage("compiler/new.py", "answer = 1\n" + LONG_COMMENT)
    moved = repository.commit()

    clean = repository.run_check("--base", base, "--commit", moved)
    assert clean.returncode == 0, clean.stderr
    assert clean.stdout == ""

    repository.stage("compiler/new.py", "answer = 1\n" + LONG_COMMENT * 2)
    added = repository.commit()
    failing = repository.run_check("--base", base, "--commit", added)
    assert failing.returncode == 1, failing.stderr
    assert failing.stdout == "compiler/new.py:3: wrap at 80 columns\n"


def test_commit_summarizes_and_skips_links(repository: Repository):
    repository.stage("compiler/base.py", "answer = 1\n")
    base = repository.commit()
    repository.write("other/outside.py", LONG_COMMENT)
    repository.run_git("add", "other/outside.py")
    (repository.folder / "compiler/link.py").symlink_to("../other/outside.py")
    repository.run_git("add", "compiler/link.py")
    repository.stage("compiler/long.py", LONG_COMMENT)
    topic = repository.commit()

    result = repository.run_check(
        "--base", base, "--commit", topic, "--summary"
    )

    assert result.returncode == 1, result.stderr
    assert result.stdout == (
        SUMMARY_HEADER + "comment and docstring length           1      1\n"
        "positional fparser reads               0      0\n"
        "fparser parent reads                   0      0\n"
        "Fortran built without dedent           0      0\n"
        "glossary terms                         0      0\n"
        "articles in test names                 0      0\n"
        "replace on a test constant             0      0\n"
        "total                                  1      1\n"
        "files scanned: 1\n"
    )


@pytest.mark.parametrize(
    ("base_text", "commit_text"),
    [
        ("answer = 1\n", "def f(:\n"),
        ("def f(:\n", LONG_COMMENT),
        ("answer = 1\n", "# \xe9\n".encode("latin-1")),
    ],
)
def test_commit_errors_exit_2(
    repository: Repository,
    base_text: str | bytes,
    commit_text: str | bytes,
):
    repository.stage("compiler/code.py", base_text)
    base = repository.commit()
    repository.stage("compiler/code.py", commit_text)
    topic = repository.commit()

    result = repository.run_check("--base", base, "--commit", topic)

    assert result.returncode == 2, result.stderr
    assert "compiler/code.py" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("base_arg", "commit_arg"),
    [("no-such-base", "HEAD"), ("HEAD", "no-such-commit")],
)
def test_commit_unknown_revision_exits_2(
    repository: Repository, base_arg: str, commit_arg: str
):
    repository.stage("compiler/code.py", "answer = 1\n")
    repository.commit()

    result = repository.run_check("--base", base_arg, "--commit", commit_arg)

    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr


def test_base_flag_checks_staged_and_overrides_env(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/code.py", LONG_COMMENT)
    with_violation = repository.commit()
    repository.stage("compiler/code.py", "answer = 1\n")
    clean_base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)

    # STANDARDS_BASE already contains the violation, --base does not.
    monkeypatch.setenv("STANDARDS_BASE", with_violation)
    result = repository.run_check("--base", clean_base)

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/code.py:1: wrap at 80 columns\n"


def test_commit_uses_standards_base_env(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
):
    repository.stage("compiler/code.py", "answer = 1\n")
    base = repository.commit()
    repository.stage("compiler/code.py", LONG_COMMENT)
    topic = repository.commit()
    monkeypatch.setenv("STANDARDS_BASE", base)

    result = repository.run_check("--commit", topic)

    assert result.returncode == 1, result.stderr
    assert result.stdout == "compiler/code.py:1: wrap at 80 columns\n"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--commit", "HEAD"],
        ["--all", "--base", "HEAD"],
        ["--all", "--commit", "HEAD"],
        ["--base", ""],
        ["--commit", ""],
        ["--ba", "HEAD"],
        ["--co", "HEAD"],
    ],
)
def test_invalid_revision_arguments_exit_2(
    repository: Repository, arguments: list[str]
):
    repository.stage("compiler/code.py", "answer = 1\n")
    repository.commit()

    result = repository.run_check(*arguments)

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


def test_glossary_controls_avoided_names(repository: Repository):
    repository.stage("compiler/code.py", "read_heading = 1\n")
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")

    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert (
        result.stdout == 'compiler/code.py:1: use Header instead of "heading"\n'
    )

    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: title\n")
    result = repository.run_check()
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_compare_glossary_findings_in_index_and_commits(repository: Repository):
    path = "compiler/code.py"
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage(path, "read_heading()\n")
    base = repository.commit()

    moved = "start()\nread_heading()\n"
    repository.stage(path, moved)
    repository.write(path, moved + "read_heading()\n")
    clean = repository.run_check()
    assert clean.returncode == 0, clean.stderr
    tip = repository.commit()
    assert repository.run_check("--base", base, "--commit", tip).returncode == 0

    repository.stage(path, moved + "read_heading()\n")
    repository.write(path, moved)
    staged = repository.run_check()
    expected = 'compiler/code.py:3: use Header instead of "heading"\n'
    assert staged.returncode == 1, staged.stderr
    assert staged.stdout == expected

    tip = repository.commit()
    repository.write("GLOSSARY.md", "**Header**:\n_Avoid_: title\n")
    result = repository.run_check("--base", base, "--commit", tip)
    assert result.returncode == 1, result.stderr
    assert result.stdout == expected


def test_preferred_terms_protect_only_their_own_words(repository: Repository):
    repository.stage(
        "GLOSSARY.md",
        "**Outside code**:\n_Avoid_: library\n\n"
        "**Runtime library**:\n\n"
        "**Embedded helper**:\n\n"
        "**Pruned copy**:\n_Avoid_: helper version\n",
    )
    repository.stage(
        "compiler/code.py",
        '"""Runtime libraries and an embedded helper version."""\n'
        'runtime_library = "library"\n'
        "library = 1\n",
    )

    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:1: use Pruned copy instead of "helper version"',
        'compiler/code.py:3: use Outside code instead of "library"',
    ]


def test_multiline_docstring_keeps_existing_findings(repository: Repository):
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    path = "compiler/code.py"
    repository.stage(path, '"""Read\nthe heading.\n"""\n')
    repository.commit()
    repository.stage(path, '"""Read another line before\nthe heading.\n"""\n')
    result = repository.run_check()
    assert result.returncode == 0, result.stdout


def test_unicode_in_comments_keeps_word_boundaries(repository: Repository):
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage("compiler/code.py", "# HEADİNG préheading HEADING\n")

    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert (
        result.stdout == 'compiler/code.py:1: use Header instead of "HEADING"\n'
    )


def test_joined_docstrings_and_comments_keep_source_lines(
    repository: Repository,
):
    repository.stage(
        "GLOSSARY.md",
        "**Pruned copy**:\n_Avoid_: helper version\n\n"
        "**Header**:\n_Avoid_: heading\n",
    )
    repository.stage(
        "compiler/code.py",
        '("Read helper "  # heading\n'
        ' "versions.\\nHeading.")\n'
        "# helper\n"
        "# version\n"
        "data = 'helper version'\n"
        "# helper\n\n"
        "# version\n",
    )
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:1: use Header instead of "heading"',
        'compiler/code.py:1: use Pruned copy instead of "helper versions"',
        'compiler/code.py:2: use Header instead of "Heading"',
        'compiler/code.py:3: use Pruned copy instead of "helper version"',
    ]


def test_docstring_continuation_keeps_physical_line(repository: Repository):
    repository.stage("GLOSSARY.md", "**Header**:\n_Avoid_: heading\n")
    repository.stage(
        "compiler/code.py",
        '"""\\\nFirst heading.\nRead\\nthe heading.\n"""\n',
    )
    result = repository.run_check()
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        'compiler/code.py:2: use Header instead of "heading"',
        'compiler/code.py:3: use Header instead of "heading"',
    ]


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_reports_articles_in_test_names(
    repository: Repository, arguments: list[str]
):
    repository.stage(
        "compiler/tests/test_first.py", "def test_a_loop(): pass\n"
    )
    repository.stage(
        "scripts/tests/test_middle.py",
        LONG_COMMENT + "async def test_reads_an_array(): pass\n",
    )
    repository.stage(
        "containers/tests/test_last.py",
        LONG_COMMENT + "class TestNames:\n"
        "    def test_ends_in_the(self): pass\n"
        "    def test_another_then(self): pass\n"
        "    def read_the_file(self): pass\n",
    )
    repository.stage("compiler/code.py", "def test_the_helper(): pass\n")

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        "compiler/tests/test_first.py:1: drop articles from test name",
        "containers/tests/test_last.py:3: drop articles from test name",
        "scripts/tests/test_middle.py:1: wrap at 80 columns",
        "scripts/tests/test_middle.py:2: drop articles from test name",
    ]


def test_script_width_checks_only_new_prose(repository: Repository):
    path = "scripts/tools/run.py"
    repository.stage(path, LONG_COMMENT)
    base = repository.commit()

    docstring = '"""' + "x" * 75 + '"""\n'
    repository.stage(path, docstring + LONG_COMMENT + POSITIONAL_READ + FORTRAN)
    staged = repository.run_check()
    topic = repository.commit()
    repository.write(path, "answer = 42\n")
    committed = repository.run_check("--base", base, "--commit", topic)

    for result in (staged, committed):
        assert result.returncode == 1, result.stderr
        assert result.stdout == f"{path}:1: wrap at 80 columns\n"


def test_summary_counts_only_new_test_names_with_articles(
    repository: Repository,
):
    path = "scripts/tests/test_loops.py"
    previous = "def test_a_loop(): pass\n"
    repository.stage(path, previous)
    repository.commit()
    repository.stage(
        path, "def test_the_loop_in_a_routine(): pass\n" + previous
    )

    result = repository.run_check("--summary")

    assert result.returncode == 1, result.stderr
    assert "articles in test names                 1      1\n" in result.stdout


def test_moving_module_into_tests_exposes_articles(repository: Repository):
    repository.stage("compiler/loops.py", "def test_a_loop(): pass\n")
    repository.commit()
    repository.run_git("rm", "compiler/loops.py")
    repository.stage(
        "compiler/tests/test_loops.py", "def test_a_loop(): pass\n"
    )

    result = repository.run_check()

    assert result.returncode == 1, result.stderr
    assert "compiler/tests/test_loops.py:1: drop articles" in result.stdout


@pytest.mark.parametrize("arguments", [[], ["--all"]])
def test_reports_replace_on_constant_of_compiler_tests(
    repository: Repository, arguments: list[str]
):
    replaced = (
        'WALLS = "do i = 1, n"\n'
        'text = "end do"\n'
        'serial = WALLS.replace("do", "do concurrent").replace("n", "m")\n'
        'kept = text.replace("end", "end ")\n'
        'joined = ", ".join(WALLS.split()).replace(" ", "")\n'
    )
    repository.stage("compiler/tests/test_walls.py", replaced)
    repository.stage("compiler/walls.py", replaced)
    repository.stage("scripts/tests/test_walls.py", replaced)

    result = repository.run_check(*arguments)

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        "compiler/tests/test_walls.py:3: use replace_once or replace_all "
        "of compiler/tests/text_support.py",
    ]


def test_existing_replace_on_constant_moves_without_report(
    repository: Repository,
):
    path = "compiler/tests/test_walls.py"
    previous = 'WALLS = "do"\nserial = WALLS.replace("do", "do concurrent")\n'
    repository.stage(path, previous)
    repository.commit()
    repository.stage(path, "# Walls.\n" + previous)

    result = repository.run_check()

    assert result.returncode == 0, result.stdout + result.stderr
