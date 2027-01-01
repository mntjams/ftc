"""
What stands in the resident sources for the copies that calls would hand
routines that see to their arrays.

``compiler.scopes.resident_copies`` finds the calls whose callee takes an
array through a copy that the callee would then see to as if it were the
array. ``CopyWriter`` writes each such call anew, as the sources are written
out: where the arrays it hands whole are contiguous when it runs, it hands
them through CONTIGUOUS pointers, which no compiler copies; otherwise the stay
on the device ends before the call. The statement

    call correct(u, phi)

becomes

    if (is_contiguous(phi)) then
      block
        real(kind(phi)), pointer, contiguous :: fort_contig1(:, :, :)
        fort_contig1 => phi
        call correct(u, fort_contig1)
      end block
    else
      block
        use fort_resident_application, only: resident
        if (resident%active) call resident%end_epoch()
      end block
      call correct(u, phi)
    end if

A pointer needs an array that is a pointer or a target: where one the call
hands whole is neither in the source as it is written out, the stay ends
before the call whatever the array is. So it does before a call that hands a
section.

A value that no variable holds goes into a temporary of the call's own, since
the domain would keep the address of a copy that ends with the call. The stay
goes on, since ELMM hands such values in its time loop, as in
``call AddScalarAdvVector(..., scalar_probes%i, ...)``. The statement

    call divide(p, 2 * w)

becomes

    block
      use fort_resident_application, only: resident
      real(kind(2 * w)), allocatable :: fort_copy1(:)
      allocate(fort_copy1, source=(2 * w))
      call divide(p, fort_copy1)
      if (resident%active) call resident%release(fort_copy1)
      deallocate(fort_copy1)
    end block

The audit sees the arrays of such a value used at the call and generates the
access to them. The domain forgets the temporary before it is deallocated, so
that no storage it keeps stands at an address that is freed.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any, NamedTuple

from fparser.two.Fortran2003 import (
    Call_Stmt,
    Data_Ref,
    Function_Reference,
    Intrinsic_Function_Reference,
    Part_Ref,
    Structure_Constructor,
)
from fparser.two.utils import Base, walk

from compiler.frontend.control_flow import MANY_ASSIGNING
from compiler.frontend.syntax import (
    find_part,
    find_statement_of,
    get_condition,
    get_conditional_statement,
    get_construct_name,
    get_item_span,
    get_label,
    get_parent,
    kind_of,
    list_children,
    parse_fortran,
    walk_ancestors,
)
from compiler.scopes.resident_export import _CUT, _QUOTED_LENGTH
from compiler.source_analysis.callees import OPERATIONS
from compiler.source_analysis.editing import (
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    read_indent,
    shares_lines,
    wrap_statement,
)
from compiler.source_analysis.routines import (
    Routine,
    list_routines,
    list_type_declarations,
    read_entity_name,
    read_separate_attributes,
)
from compiler.source_analysis.syntax_queries import (
    find_exit_statement,
    normalize_text_of,
    write_text_of,
)

if TYPE_CHECKING:
    from compiler.resident.project import AuditFinding

# The statements whose reference of a function can be written anew in a branch
# of their own.
# Own statement list: each can stand in a branch as it is written.
_PLAIN = frozenset({"Assignment_Stmt", "Call_Stmt", "If_Stmt"})

# What a reference that is not a CALL statement can be.
_REFERENCES = (
    Part_Ref,
    Function_Reference,
    Structure_Constructor,
    Data_Ref,
    Intrinsic_Function_Reference,
)


class CopyWriter:
    """
    Writes into each source, as it is written out, what stands in for the copies
    of its calls.

    ``files`` are the files the sources were exported from, by original
    path, which the export's ``calls`` name (see
    ``resident_copies.find_copied_calls``). Called with a source's original path
    and its text as it is written out, the writer returns the text with each
    call written anew. ``records`` then hold a record per call: whether it
    manages ``temporaries``, or why the stay ends before it (``leave``), with
    the test it is ``tested`` by when it runs, if any. ``audit`` is the audit's
    ``findings`` with the calls before which the stay ends; where a call is
    tested, its finding holds only ``unless`` the test holds.
    """

    def __init__(
        self,
        files: Mapping[Path, Path],
        calls: Iterable[Mapping[str, Any]],
        findings: Sequence[AuditFinding],
    ) -> None:
        originals = {str(path): original for original, path in files.items()}
        originals.update(
            {str(path.resolve()): original for original, path in files.items()}
        )
        self.calls: dict[Path, list[Mapping[str, Any]]] = {}
        for item in calls:
            self.calls.setdefault(originals[item["source"]], []).append(item)

        self.findings = findings
        self.records: list[dict[str, Any]] = []

    def __call__(self, original: Path, text: str) -> str:
        calls = self.calls.get(original)
        if not calls:
            return text

        text, records = place_copies(text, calls)
        self.records += [
            {**record, "source": str(original)} for record in records
        ]
        return text

    @property
    def audit(self) -> list[AuditFinding]:
        """Merge the audit's findings with those of the calls."""
        findings = [item.copy() for item in self.findings]

        # The finding of each statement, by its id: two statements of one text
        # in one routine share it.
        by_id: dict[str, AuditFinding] = {}
        for finding in findings:
            by_id.setdefault(finding["id"], finding)

        tested = {
            (record["routine"], record["text"]): record.get("tested")
            for record in self.records
        }
        for item in (item for calls in self.calls.values() for item in calls):
            if "leave" not in item:
                continue

            arrays = [
                argument["actual"]
                for argument in item["arguments"]
                if argument["whole"]
            ]
            finding = by_id.get(item["id"])
            if finding is None:
                finding = by_id[item["id"]] = {
                    "id": item["id"],
                    "routine": item["routine"],
                    "source": item["source"],
                    "first_line": item["first_line"],
                    "last_line": item["last_line"],
                    "arrays": [],
                    "calls": item["callees"],
                    "text": item["text"]
                    if len(item["text"]) <= _QUOTED_LENGTH
                    else item["text"][: _QUOTED_LENGTH - len(_CUT)] + _CUT,
                    "access": "leave",
                }
                findings.append(finding)

            finding["arrays"] = sorted({*finding["arrays"], *arrays})
            finding["access"] = "leave"
            test = tested.get((item["routine"], item["text"]))
            if test:
                finding["unless"] = test

        return findings


def place_copies(
    text: str, calls: Sequence[Mapping[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """
    Rewrite the calls of one source that would hand copies (see ``CopyWriter``).

    A call is found in its routine by its text, wherever the preparation put it:
    each statement that makes it is written anew. Returns the new text and a
    record per call: what stands in for its copies, whether it is tested, or the
    ``reason`` nothing was written.
    """
    lines = text.splitlines(keepends=True)
    scopes = {
        scope.qualified: scope for scope in list_routines(parse_fortran(text))
    }
    names = _Names(text)
    edits: list[Edit] = []
    records: list[dict[str, Any]] = []
    found: list[list[Base]] = []
    for item in calls:
        scope = scopes.get(item["routine"])
        execution = (
            None if scope is None else find_part(scope.node, "Execution_Part")
        )
        if execution is None:
            found.append([])
            continue

        if item["kind"] in OPERATIONS:
            nodes = (
                node
                for node in walk(execution)
                if kind_of(node) == item["kind"]
            )
        else:
            kinds = (Call_Stmt,) if item["kind"] == "Call_Stmt" else _REFERENCES
            nodes = walk(execution, kinds)
        found.append(
            [node for node in nodes if normalize_text_of(node) == item["call"]]
        )

    # Separate loop termination from the statement before moving labels.
    expanded = _expand_terminal_loops(lines, found) or _expand_conditions(
        lines, found
    )
    if expanded:
        return place_copies("".join(apply_edits(lines, expanded)), calls)

    # A statement with two calls or references that hand copies is written in
    # one branch only: as it stands.
    shared = Counter(
        get_item_span(find_statement_of(node))[0]
        for nodes in found
        for node in nodes
    )

    # An inner function can force the stay to end before an outer CALL.
    # Leave the CALL intact so the Fortran compiler manages its copies.
    leaving = {
        get_item_span(find_statement_of(node))[0]
        for item, nodes in zip(calls, found, strict=True)
        if "leave" in item
        for node in nodes
    }

    # The statements written already, by their first line.
    written: set[int] = set()
    for item, nodes in zip(calls, found, strict=True):
        scope = scopes.get(item["routine"])
        record: dict[str, Any] = {
            "routine": item["routine"],
            "callees": item["callees"],
            "text": item["text"],
            "arrays": [argument["actual"] for argument in item["arguments"]],
        }
        if scope is None or not nodes:
            records.append(
                {**record, "reason": "the call is not in the resident source"}
            )
            continue

        if "leave" not in item:
            nodes = [
                node
                for node in nodes
                if get_item_span(find_statement_of(node))[0] not in leaving
            ]
            if not nodes:
                continue

        tested = leave = ""
        for node in nodes:
            edit, test, leave = _rewrite_statement(
                node,
                item,
                lines,
                scope,
                names,
                shared[get_item_span(find_statement_of(node))[0]] == 1,
            )
            tested = test or tested
            if edit.first not in written:
                written.add(edit.first)
                edits.append(edit)

        records.append(
            {
                **record,
                **({"leave": leave} if leave else {"temporaries": True}),
                **({"tested": tested} if tested else {}),
                "statements": len(nodes),
            }
        )

    return "".join(apply_edits(lines, edits, ties_by_text=True)), records


class _Names:
    """
    The names of a source's temporaries and pointers: a prefix and a number no
    name of the text has.
    """

    def __init__(self, text: str) -> None:
        self.temporaries = Numbered.start_after(Prefix.COPY, text)
        self.pointers = Numbered.start_after(Prefix.CONTIGUOUS, text)


class _Rewriting(NamedTuple):
    """How one statement of a call that would hand copies is written anew."""

    edit: Edit

    # The test of contiguity that the statement runs, such as
    # `is_contiguous(phi)`.
    # Empty where it runs none.
    test: str

    # Why the stay ends before the call, where the test fails if there is one.
    # Empty where it lasts.
    leave: str


def _rewrite_statement(
    node: Base,
    item: Mapping[str, Any],
    lines: Sequence[str],
    scope: Routine,
    names: _Names,
    alone: bool,
) -> _Rewriting:
    """
    Rewrite one statement of a call that would hand copies.

    The statement is tested where every array it hands whole is one that a
    pointer may point at, and where it can be written again in a branch of
    its own: a function is referenced in a plain statement, ``alone`` among
    the calls and references that hand copies. Where it is not tested, and
    hands more than values, the stay ends before it.
    """
    statement = find_statement_of(node)
    arguments = item["arguments"]
    whole = [argument for argument in arguments if argument["whole"]]
    replaceable = bool(arguments) and all(
        argument["replaceable"] for argument in arguments
    )

    # Why the call cannot be written with what stands in for its copies.
    why = "" if replaceable else item["leave"]
    if not why:
        why = next(
            (
                f"{argument['array']} is neither a pointer nor a target"
                for argument in whole
                if not argument["pointer"]
                and not _is_target(scope, argument["array"])
            ),
            "",
        )
    if (
        not why
        and whole
        and (
            kind_of(statement) not in _PLAIN
            or not alone
            or any(
                kind_of(above) in MANY_ASSIGNING
                for above in walk_ancestors(statement)
            )
        )
    ):
        why = "the statement cannot be written in a branch of its own"
    if why:
        return _Rewriting(_end_stay_before(node, lines), "", why)

    first, last = get_item_span(statement)
    if shares_lines(lines[first - 1 : last]):
        what = (
            "is tested for contiguity"
            if whole
            else "needs a temporary of its own"
        )
        raise ValueError(
            f"A call that {what} shares its lines: " + lines[first - 1].strip()
        )

    before, body = _move_label(statement, lines)
    indent = read_indent(body[0])
    if not whole:
        block = _write_call_block(node, arguments, indent, names)
        return _Rewriting(Edit(first, last, [*before, *block]), "", "")

    test = " .and. ".join(
        dict.fromkeys(
            f"is_contiguous({argument['array']})" for argument in whole
        )
    )
    inner = indent + "  "
    branches = [
        *wrap_statement(f"if ({test}) then", indent),
        *_write_call_block(node, arguments, inner, names),
        f"{indent}else\n",
        *_write_stay_end(inner),
        *(inner + text.lstrip() for text in body),
        f"{indent}end if\n",
    ]
    return _Rewriting(
        Edit(first, last, [*before, *branches]), test, item["leave"]
    )


def _is_target(scope: Routine, name: str) -> bool:
    """
    Tell whether the routine's own declarations give an array the TARGET or the
    POINTER attribute.
    """
    spelled = name.lower()
    if any(
        spelled in {read_entity_name(entity) for entity in declaration.entities}
        and any(
            re.match(r"(?i)\s*(target|pointer)\b", attribute)
            for attribute in declaration.attributes
        )
        for declaration in list_type_declarations(scope.node)
    ):
        return True

    specification = find_part(scope.node, "Specification_Part")
    return spelled in read_separate_attributes(
        list_children(specification), {"Target_Stmt", "Pointer_Stmt"}
    )


def _expand_terminal_loops(
    lines: Sequence[str], found: Sequence[Sequence[Base]]
) -> list[Edit]:
    """
    Give each DO ending at a rewritten statement its own END DO.

    The statement keeps its label for branches, which must also reach the
    generated Host access on every iteration.
    """
    edits = []
    seen: set[int] = set()
    for node in chain.from_iterable(found):
        statement = find_statement_of(node)
        parent = get_parent(statement)
        if (
            kind_of(parent) != "Action_Term_Do_Construct"
            or list_children(parent)[-1] is not statement
            or id(statement) in seen
        ):
            continue

        seen.add(id(statement))
        ends = []
        for header in list_children(parent):
            if kind_of(header) != "Label_Do_Stmt":
                continue

            first, last = get_item_span(header)
            if shares_lines(lines[first - 1 : last]):
                raise ValueError("A labelled DO shares its lines")

            indent = read_indent(lines[first - 1])
            label = get_label(header)
            name = get_construct_name(header)
            opening = f"{label} " if label else ""
            if name:
                opening += f"{name}: "
            control = find_part(header, "Loop_Control")
            opening += "do" if control is None else f"do {control}"
            edits.append(Edit(first, last, wrap_statement(opening, indent)))
            end = f"end do {name}" if name else "end do"
            ends.append(f"{indent}{end}\n")

        edits.append(Edit.insert_after(get_item_span(statement)[1], ends[::-1]))
    return edits


def _expand_conditions(
    lines: Sequence[str], found: Sequence[Sequence[Base]]
) -> list[Edit]:
    """Keep temporaries and exits for an IF action inside its branch."""
    edits = []
    seen: set[int] = set()
    for node in chain.from_iterable(found):
        statement = find_statement_of(node)
        if kind_of(statement) != "If_Stmt" or id(statement) in seen:
            continue
        action = get_conditional_statement(statement)
        if node is not action and not any(
            parent is action for parent in walk_ancestors(node)
        ):
            continue

        first, last = get_item_span(statement)
        if shares_lines(lines[first - 1 : last]):
            raise ValueError(
                "A conditional call that hands copies shares its lines"
            )
        seen.add(id(statement))
        before, body = _move_label(statement, lines)
        indent = read_indent(body[0])
        condition = write_text_of(get_condition(statement))
        edits.append(
            Edit(
                first,
                last,
                [
                    *before,
                    *wrap_statement(f"if ({condition}) then", indent),
                    *wrap_statement(write_text_of(action), indent + "  "),
                    f"{indent}end if\n",
                ],
            )
        )
    return edits


def _move_label(
    statement: Base, lines: Sequence[str]
) -> tuple[list[str], Sequence[str]]:
    """
    Move a statement label to a CONTINUE before its generated code, which may
    repeat the statement.
    """
    first, last = get_item_span(statement)
    body = lines[first - 1 : last]
    label = get_label(statement)
    if label is None:
        return [], body

    before = [f"{read_indent(body[0])}{label} continue\n"]
    # A label may end on a line of its own: `11&` then `& call scale(y)`.
    # Strip its digits and continuation markers up to the first token.
    for index, line in enumerate(body):
        rest = line.lstrip().removeprefix("&").lstrip()
        rest = rest.lstrip("0123456789").lstrip()
        if rest and not rest.startswith(("&", "!")):
            opening = " " * (len(line) - len(rest)) + rest
            return before, [opening, *body[index + 1 :]]

        if "!" in line:
            before.append(line[line.index("!") :])

    raise ValueError(f"No statement after label {label}")


def _write_stay_end(indent: str) -> list[str]:
    """
    Write the lines of a BLOCK construct that ends the stay on the device.

    Every line begins with ``indent``.
    """
    block = dedent("""\
        block
          use fort_resident_application, only: resident
          if (resident%active) call resident%end_epoch()
        end block
        """)
    return [indent + line for line in block.splitlines(keepends=True)]


def _end_stay_before(node: Base, lines: Sequence[str]) -> Edit:
    """
    End the stay on the device before the statement that holds a call or a
    reference.

    Returns the edit that does so. A statement that stands inside a construct
    after its first, an ELSE IF say, takes it before the construct, and so
    does one of a WHERE or a FORALL construct, which holds assignments alone.
    """
    head = find_exit_statement(node)
    first, last = get_item_span(head)
    block = _write_stay_end(read_indent(lines[first - 1]))
    before, body = _move_label(head, lines)
    if not before:
        return Edit.insert_before(first, block)
    return Edit(first, last, [*before, *block, *body])


def _write_call_block(
    node: Base,
    arguments: Sequence[Mapping[str, Any]],
    indent: str,
    names: _Names,
) -> list[str]:
    """
    Write the lines of a BLOCK construct in which a call hands what stands in
    for its copies.

    That is a CONTIGUOUS pointer for an array it hands whole, and a temporary
    for a value. ``node`` is a CALL statement or the reference of a function,
    whose statement is written again. The module shows both blocks.
    """
    declared: list[str] = []
    before: list[str] = []
    after: list[str] = []
    replaced: dict[int, str] = {}
    for argument in arguments:
        kind = f"{argument['type']}(kind({argument['array']}))"
        shape = ", ".join(":" * argument["rank"])
        if argument["whole"]:
            name = names.pointers.take_name()
            declared.append(f"{kind}, pointer, contiguous :: {name}({shape})")
            before.append(f"{name} => {argument['array']}")
        else:
            name = names.temporaries.take_name()
            declared.append(f"{kind}, allocatable :: {name}({shape})")
            before.append(f"allocate({name}, source={argument['actual']})")
            after += [
                f"if (resident%active) call resident%release({name})",
                f"deallocate({name})",
            ]
        replaced[argument["position"]] = name

    uses = ["use fort_resident_application, only: resident"] if after else []
    reference = (
        f"{node.items[0]}({', '.join(_list_actual_arguments(node, replaced))})"
    )
    statement = find_statement_of(node)
    call = (
        f"call {reference}"
        if node is statement
        else str(statement).replace(str(node), reference)
    )
    return [
        f"{indent}block\n",
        *(
            line
            for text in [*uses, *declared, *before, call, *after]
            for line in wrap_statement(text, indent + "  ")
        ),
        f"{indent}end block\n",
    ]


def _list_actual_arguments(
    node: Base, replaced: Mapping[int, str]
) -> list[str]:
    """
    List the actual arguments of a call or a reference, as text.

    Those at the positions of ``replaced`` are what replaces them; one that
    is passed by keyword keeps its keyword.
    """
    listed = node.items[1]
    given = (
        ()
        if listed is None
        else list_children(listed)
        if kind_of(listed).endswith("_List")
        else (listed,)
    )
    return [
        replaced.get(position, str(item))
        if kind_of(item) != "Actual_Arg_Spec" or position not in replaced
        else f"{item.items[0]}={replaced[position]}"
        for position, item in enumerate(given)
    ]
