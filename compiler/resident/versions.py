"""
What the kinds of **Version** share: a **Pruned copy** (see ``helpers``), a
version that takes an element's index (see ``element_versions``), and one that
reads gathered copies of lists (see ``list_gathers``).
A version of a module routine that another module calls is declared PUBLIC,
and the caller names it in a USE statement (see ``declare_public`` and
``add_use``).

A version is a copy of a **Routine**'s text under a name of its own, which a
call names in place of the routine's (see ``rename_in_copy``).
It computes what the routine computes only where:

- neither it nor its internal routines have variables that keep values between
  calls, which the original and the copy would keep apart;
- a function whose result goes by the function's name names itself as no
  keyword;
- the name of the call means the routine where the call stands (see
  ``calls.find_reason_in_caller``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from typing import Literal

from fparser.two import Fortran2003
from fparser.two.utils import Base, FortranSyntaxError, walk

from compiler.frontend.resolver import list_scope_statements, read_imports
from compiler.frontend.syntax import (
    find_part,
    get_construct_name,
    get_header_binding,
    get_label,
    get_result_name,
    get_routine_name,
    has_result_clause,
    kind_of,
    list_children,
    list_entity_names,
    list_written_in,
    parse_fortran_once,
)
from compiler.source_analysis.editing import (
    INDENT,
    Code,
    Edit,
    compile_name_pattern,
    read_indent,
    rename_in_lines,
    restore_openmp_lines,
    uncomment_openmp_line,
)
from compiler.source_analysis.names import Unchanged, keeps_values
from compiler.source_analysis.routines import (
    Routine,
    TypeDeclaration,
    find_line_span,
    read_header,
    read_line_span,
)


def find_reason_against_version(
    routine: Routine, kept: Collection[tuple[str, str]] = ()
) -> str | None:
    """
    Find why a copy of a routine would not compute what the routine computes:
    ``walls::weighted keeps values between calls``.

    ``kept`` are the ``(routine, array)`` pairs of the automatic arrays that
    ``storage.keep_automatic_arrays`` kept.
    No call reads what another wrote to them, so those of its internal routines
    do not prevent a copy.
    Its own do all the same, to limit which routines have copies: what knows a
    routine by its name, such as an edit, may not reach its copy.
    Returns None where the copy would.
    """
    # The copy has internal routines of its own.
    if keeps_values(routine.node) or any(
        keeps_values(
            item.node,
            {array for name, array in kept if name == item.qualified},
        )
        for item in map(routine.read_internal, list_written_in(routine.node))
    ):
        return f"{routine.qualified} keeps values between calls"
    return None


type _Kind = Literal["pruned", "element", "gathered"]


def _write_header(
    routine: Routine,
    lines: Sequence[str],
    name: str,
    kind: _Kind,
    dummies: Callable[[str], str],
) -> str:
    """Rewrite the name and dummy list outside comments and literals."""
    header = read_header(routine.node)
    code = Code(lines)
    if kind == "gathered" and ";" in code.masked:
        raise Unchanged(
            f"{routine.qualified} has a header sharing a line with another "
            "statement"
        )

    original = get_routine_name(header)

    # Element versions can keep a continuation before the opening parenthesis.
    opening = r"[\s&]*\(" if kind == "element" else r"\s*\("
    match = re.search(
        rf"(?i)\b(?:subroutine|function)\s+(?P<name>{re.escape(original)})"
        rf"{opening}(?P<args>[^)]*)\)",
        code.masked,
    )
    if match is None:
        if kind == "pruned":
            raise Unchanged("the statements name an absent dummy")
        if kind == "gathered":
            raise Unchanged(f"cannot rewrite header of {routine.qualified}")
        raise Unchanged(f"the header of {routine.qualified} is not found")

    # Only element versions keep an unnamed binding.
    # Lowering still rejects their BIND suffix.
    binding = get_header_binding(header)
    suffix = code.text[match.end() :]
    if binding is not None and kind != "element":
        suffix = (
            f" result({get_result_name(header)})"
            if kind_of(header) == "Function_Stmt" and has_result_clause(header)
            else ""
        )
    elif kind != "pruned":
        suffix += code.comments[-1]

    return (
        code.text[: match.start("name")]
        + name
        + code.text[match.end("name") : match.start("args")]
        + dummies(match.group("args"))
        + ")"
        + suffix
        + "\n"
    )


def _collect_labels(routine: Base) -> set[str]:
    """
    Collect the labels of a routine's own statements and the names they give
    constructs: ``10`` and ``outer`` of ``10 outer: do i = 1, n``.
    """
    return {
        str(label).lower()
        for statement in list_scope_statements(routine)
        for item in walk(statement)
        for label in (get_label(item), get_construct_name(item))
        if label is not None
    }


def _find_lost_label(
    original: Base, copy: Base, lines: Sequence[str]
) -> str | None:
    """
    Find a label or construct name that the copy of a routine lost with a folded
    branch, although the ``lines`` of its statements hold it.

    It is ``999`` where ``999 if (.true.) status = 1`` became ``status = 1``
    beside ``do 999 i = 1, n``.
    The lines are read as text: any number ``999`` in them counts as the label.
    """
    lost = _collect_labels(original) - _collect_labels(copy)
    if not lost:
        return None

    text = Code([uncomment_openmp_line(line) for line in lines]).masked
    found = compile_name_pattern(sorted(lost)).search(text)
    return None if found is None else found.group().lower()


def write_version(
    routine: Routine,
    lines: Sequence[str],
    name: str,
    *,
    kind: _Kind,
    dummies: Callable[[str], str],
    body: Callable[[Base, list[str]], list[str]],
    declaration: Callable[
        [TypeDeclaration | None, Sequence[str]], list[str] | None
    ]
    | None = None,
    uses: Sequence[str] = (),
    extra: Sequence[str] = (),
    absent: frozenset[str] = frozenset(),
    undecided: frozenset[str] = frozenset(),
) -> list[str]:
    """
    Write a Version with new dummy arguments, declarations and statements.

    A Pruned copy is without the ``absent`` dummies, and of the others only the
    ``undecided`` ones stay optional.

    Keep a specification statement when declaration returns None.
    Insert uses before the specification part and extra declarations after it.
    Raise Unchanged if the Version cannot be written or parsed, and if its
    statements name an absent dummy or the label of a folded branch.
    """
    node = routine.node
    first, last = read_line_span(node)
    start, covered = read_line_span(read_header(node))
    header = lines[start - 1 : covered]
    output = [_write_header(routine, header, name, kind, dummies), *uses]
    for statement in list_children(find_part(node, "Specification_Part")):
        if kind_of(statement) == "Comment":
            continue
        span = find_line_span(statement)
        if span is None:
            continue

        output.extend(lines[covered : span[0] - 1])
        covered = span[1]
        original = lines[span[0] - 1 : covered]
        if kind == "pruned" and kind_of(statement) == "Optional_Stmt":
            stay = [
                item
                for item in list_entity_names(statement)
                if item in undecided
            ]
            if stay:
                output.append(
                    f"{read_indent(original[0])}optional :: {', '.join(stay)}\n"
                )
            continue

        rewritten = None
        if declaration is not None:
            declared = (
                TypeDeclaration.read(statement)
                if kind_of(statement) == "Type_Declaration_Stmt"
                else None
            )
            rewritten = declaration(declared, original)
        output.extend(original if rewritten is None else rewritten)
    output.extend(extra)

    if (
        kind != "pruned"
        and ";" in Code([*lines[first - 1 : covered], lines[last - 1]]).masked
    ):
        if kind == "gathered":
            raise Unchanged(
                f"{routine.qualified} has a declaration or END statement "
                "sharing a line with another statement"
            )
        raise Unchanged(
            f"{routine.qualified} has a header, a declaration or an END "
            "statement that shares a line with another statement"
        )

    execution = find_part(node, "Execution_Part")
    if execution is not None:
        start, stop = read_line_span(execution)
        output.extend(lines[covered : start - 1])
        output.extend(body(execution, list(lines[start - 1 : stop])))
        covered = stop
    output.extend(lines[covered:last])
    version = rename_in_copy(output, routine, name)
    if absent:
        used = compile_name_pattern(sorted(absent))
        plain = [uncomment_openmp_line(line) for line in version[1:]]
        if used.search(Code(plain).masked):
            raise Unchanged("the statements name an absent dummy")

    try:
        parsed = parse_fortran_once("".join(version))
    except FortranSyntaxError:
        what = "copy" if kind == "pruned" else "version"
        raise Unchanged(
            f"a {what} of {routine.qualified} would not parse"
        ) from None

    written = next(
        item for item in walk(parsed) if kind_of(item) == kind_of(node)
    )
    statements = find_part(written, "Execution_Part")
    if statements is not None:
        start, stop = read_line_span(statements)
        lost = _find_lost_label(node, written, version[start - 1 : stop])
        if lost is not None:
            raise Unchanged(
                f"a statement names {lost}, which goes with a folded branch"
            )
    return version


def rename_in_copy(
    copy: Sequence[str], routine: Routine, name: str
) -> list[str]:
    """
    Write the lines of a copy of a routine with the copy's name ``name``
    where the routine names itself.

    ``copy`` holds the copy's header, which names the copy already, then its
    other lines.
    An END statement that names the routine names the copy, and the result of
    a function that goes by the function's name goes by the copy's, where a
    line names it outside its comment and its character constants, also where
    only OpenMP compiles the line:

        function f_fort_1(x)
          real(8), intent(in) :: x
          real(8) :: f
          f = 2 * x
        end function f

    becomes, for the function ``f``,

        function f_fort_1(x)
          real(8), intent(in) :: x
          real(8) :: f_fort_1
          f_fort_1 = 2 * x
        end function f_fort_1

    Raises ``Unchanged`` where the function names itself as a keyword, as in
    ``keep(f=f)``: the copy would name a keyword that ``keep`` does not take.
    """
    header = read_header(routine.node)
    original = get_routine_name(header)
    ending = re.sub(
        r"(?i)(\bend\s*(?:subroutine|function)\s+)"
        + re.escape(original)
        + r"\b",
        lambda found: found.group(1) + name,
        copy[-1],
    )
    renamed = [*copy[:-1], ending]
    if kind_of(header) != "Function_Stmt" or has_result_clause(header):
        return renamed

    plain = rename_in_lines(
        map(uncomment_openmp_line, renamed[1:]), {original: name}
    )

    # No source has the copy's name: before ``=`` in a list it is a keyword.
    # A list goes on over a line end only after an ``&``.
    code = re.sub(r"&\s*", " ", Code(plain).masked)
    if re.search(rf"(?i)[(,][ \t]*{re.escape(name)}[ \t]*=(?![=>])", code):
        raise Unchanged(f"{routine.qualified} names itself as a keyword")
    return [renamed[0], *restore_openmp_lines(renamed[1:], plain)]


def declare_public(lines: Sequence[str], callee: Routine, version: str) -> Edit:
    """
    Declare a **Version** of a module routine PUBLIC, right before the
    module's CONTAINS: ``public :: weighted_fort_1``.

    ``lines`` are the lines of the routine's source.
    """
    first = read_line_span(
        list_children(find_part(callee.hosts[-1], "Module_Subprogram_Part"))[0]
    )[0]
    return Edit.insert_before(
        first, [f"{read_indent(lines[first - 1])}{INDENT}public :: {version}\n"]
    )


def _names_outside_use_statements(scope: Routine, name: str) -> bool:
    """
    Tell whether a routine names ``name``, in lower case, anywhere but in its
    USE statements.

    A routine that has a variable ``walls`` cannot use a module ``walls``.
    """
    in_use_statements = {
        id(item)
        for statement in walk(scope.node, Fortran2003.Use_Stmt)
        for item in walk(statement, Fortran2003.Name)
    }
    return any(
        str(item).lower() == name and id(item) not in in_use_statements
        for item in walk(scope.node, Fortran2003.Name)
    )


def add_use(used: list[str], scope: Routine, module: str, version: str) -> None:
    """
    Add to ``used`` the USE statement that brings ``version`` from ``module``.

    ``used`` holds the USE statements that ``scope`` needs, such as
    ``use walls, only: weighted_fort_1``.
    A scope whose own USE statements bring the version needs none.
    """
    use = f"use {module}, only: {version}"
    if use not in used and not any(
        item.module == module and version in item.names
        for item in read_imports(scope.node)
    ):
        used.append(use)


def check_module_usable(scope: Routine, module: str) -> None:
    """
    Raise ``Unchanged`` where a routine could not use the module of a version
    it calls: where it names the module otherwise, as a variable ``walls``
    does ``walls``.
    """
    if _names_outside_use_statements(scope, module):
        raise Unchanged(
            f"{scope.qualified} names {module} otherwise, and could not use "
            "the module of a version"
        )
