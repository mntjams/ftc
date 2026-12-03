"""What stands in the resident sources for the copies that calls would hand procedures that see to their arrays.

``compiler.scopes.resident_copies`` finds the calls whose callee takes an
array through a copy that the callee would then see to as if it were the
array. ``CopyWriter`` writes each such call anew, as the sources are written
out: where the arrays it hands whole are contiguous when it runs, it hands
them through CONTIGUOUS pointers, which no compiler copies; otherwise it
manages temporaries of its own:

    call correct(u, phi)
        ->  if (is_contiguous(phi)) then
              block
                real(kind(phi)), pointer, contiguous :: fort_contig1(:, :, :)
                fort_contig1 => phi
                call correct(u, fort_contig1)
              end block
            else
              block
                use fort_resident_application, only: resident
                real(kind(phi)), allocatable :: fort_copy1(:, :, :)
                if (resident%active) call resident%observe(resident%held(phi))
                allocate(fort_copy1, source=phi)
                call correct(u, fort_copy1)
                if (resident%active) call resident%observe(resident%held(fort_copy1))
                if (resident%active) call resident%host_takes(resident%held(phi))
                phi = fort_copy1
                if (resident%active) call resident%release(fort_copy1)
                deallocate(fort_copy1)
              end block
            end if

A pointer needs an array that is a pointer or a target: where one the call
hands whole is neither in the source as it is written out, the call manages
its temporaries alone. The temporary is an array the domain knows by its
address while the callee runs: the call brings the array back from the
device first, and what the callee leaves of the temporary on the device comes
back before it is copied to the array, which the host hands back to the
domain as host code does. The domain forgets the temporary before it is
deallocated, so that no storage it keeps stands at an address that is freed.
A dummy that the callee only reads is not copied back, and one it only
defines is not copied in. Where the audit sees the array used at the call (a
section), the call leaves the access to the array to what the audit generates
around it. Where no temporary can stand in for a copy, the stay on the device
ends before the statement in its place.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from fparser.two.Fortran2003 import (
    Call_Stmt,
    Function_Reference,
    Part_Ref,
    Structure_Constructor,
)
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ancestors,
    children_of,
    item_span,
    kind_of,
    parse_fortran,
    part_of,
    statement_of,
)
from compiler.resident.editing import (
    Edit,
    apply_edits,
    indent_of,
    shares_lines,
    wrapped,
)
from compiler.resident.procedures import (
    Procedure,
    entity_name,
    line_span,
    procedures_of,
    type_declarations,
)
from compiler.scopes.resident_export import _CUT, _QUOTED_LENGTH
from compiler.scopes.resident_syntax import spelling_of, text_of

# What the names of the temporaries and of the pointers begin with, before their number.
_TEMPORARY, _POINTER = "fort_copy", "fort_contig"
# The statements that stand inside a construct after its first: what goes before them goes before the construct.
_INSIDE = frozenset(
    {
        "Else_If_Stmt",
        "Else_Stmt",
        "End_If_Stmt",
        "Case_Stmt",
        "End_Select_Stmt",
        "End_Do_Stmt",
        "Masked_Elsewhere_Stmt",
        "Elsewhere_Stmt",
        "End_Where_Stmt",
        "Type_Guard_Stmt",
    }
)
# The statements whose reference of a function can be written anew in a branch of their own.
_PLAIN = frozenset({"Assignment_Stmt", "Call_Stmt", "If_Stmt"})
# What a reference that is not a CALL statement can be.
_REFERENCES = (Part_Ref, Function_Reference, Structure_Constructor)


class CopyWriter:
    """Writes into each source, as it is written out, what stands in for the copies of its calls.

    ``files`` are the files the sources were exported from, by original
    path, which the export's ``calls`` name (see
    ``resident_copies.copied_calls``). Called with a source's original path
    and its text as it is written out, the writer returns the text with each
    call written anew. ``records`` then hold a record per call: whether it is
    ``tested`` when it runs, and by what, or why it is ``untested``. ``audit``
    is the audit's ``findings`` with the calls that manage temporaries, which
    bring an array back and hand it to the host, and those before which the
    stay ends; where a call is tested, its finding holds only ``unless`` the
    test holds.
    """

    def __init__(
        self,
        files: Mapping[Path, Path],
        calls: Iterable[Mapping[str, Any]],
        findings: Sequence[Mapping[str, Any]],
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
    def audit(self) -> list[dict[str, Any]]:
        """The audit's findings with those of the calls (see ``CopyWriter``)."""
        findings = [dict(item) for item in self.findings]
        # The finding of each statement, by its id: two statements of one text in one procedure share it.
        by_id: dict[str, dict[str, Any]] = {}
        for finding in findings:
            by_id.setdefault(finding["id"], finding)
        tested = {
            (record["procedure"], record["text"]): record.get("tested")
            for record in self.records
        }
        for item in (item for calls in self.calls.values() for item in calls):
            arrays = [
                argument["actual"]
                for argument in item["arguments"]
                if argument["whole"]
            ]
            if "leave" not in item and not arrays:
                continue
            finding = by_id.get(item["id"])
            if finding is None:
                finding = by_id[item["id"]] = {
                    "id": item["id"],
                    "procedure": item["procedure"],
                    "source": item["source"],
                    "first_line": item["first_line"],
                    "last_line": item["last_line"],
                    "arrays": [],
                    "calls": item["callees"],
                    "text": item["text"]
                    if len(item["text"]) <= _QUOTED_LENGTH
                    else item["text"][: _QUOTED_LENGTH - len(_CUT)] + _CUT,
                    "access": "arrays",
                }
                findings.append(finding)
            finding["arrays"] = sorted({*finding["arrays"], *arrays})
            if "leave" in item:
                finding["access"] = "leave"
            if tested.get((item["procedure"], item["text"])):
                finding["unless"] = tested[item["procedure"], item["text"]]
        return findings


def place_copies(
    text: str, calls: Sequence[Mapping[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """Write anew the calls of one source that would hand copies (see ``CopyWriter``).

    A call is found in its procedure by its text, wherever the preparation
    put it: each statement that makes it is written anew. Returns the new
    text and a record per call: what stands in for its copies, whether it is
    tested, or the ``reason`` nothing was written.
    """
    lines = text.splitlines(keepends=True)
    scopes = {
        scope.qualified: scope for scope in procedures_of(parse_fortran(text))
    }
    names = _Names(text)
    edits: list[Edit] = []
    records: list[dict[str, Any]] = []
    found: list[list[Base]] = []
    for item in calls:
        scope = scopes.get(item["procedure"])
        execution = (
            None if scope is None else part_of(scope.node, "Execution_Part")
        )
        kinds = (Call_Stmt,) if item["kind"] == "Call_Stmt" else _REFERENCES
        found.append(
            [
                node
                for node in walk(execution, kinds)
                if spelling_of(node) == item["call"]
            ]
            if execution is not None
            else []
        )
    # A statement with two calls or references that hand copies is written in one branch only: as it stands.
    shared = Counter(
        item_span(statement_of(node))[0] for nodes in found for node in nodes
    )
    # The statements written already, by their first line.
    written: set[int] = set()
    for item, nodes in zip(calls, found, strict=True):
        scope = scopes.get(item["procedure"])
        record: dict[str, Any] = {
            "procedure": item["procedure"],
            "callees": item["callees"],
            "text": item["text"],
            "arrays": [argument["actual"] for argument in item["arguments"]],
            **(
                {"leave": item["leave"]}
                if "leave" in item
                else {"temporaries": True}
            ),
        }
        if scope is None or not nodes:
            records.append(
                {**record, "reason": "the call is not in the resident source"}
            )
            continue
        tested = untested = ""
        for node in nodes:
            edit, test, untested = _written(
                node,
                item,
                lines,
                scope,
                names,
                shared[item_span(statement_of(node))[0]] == 1,
            )
            tested = test or tested
            if edit.first not in written:
                written.add(edit.first)
                edits.append(edit)
        records.append(
            {
                **record,
                **({"tested": tested} if tested else {"untested": untested}),
                "statements": len(nodes),
            }
        )
    return "".join(apply_edits(lines, edits, ties_by_text=True)), records


class _Names:
    """The names of a source's temporaries and pointers: a prefix and a number no name of the text has."""

    def __init__(self, text: str) -> None:
        self.taken = {
            prefix: max(
                (
                    int(number)
                    for number in re.findall(rf"(?i)\b{prefix}(\d+)\b", text)
                ),
                default=0,
            )
            for prefix in (_TEMPORARY, _POINTER)
        }

    def fresh(self, prefix: str) -> str:
        self.taken[prefix] += 1
        return f"{prefix}{self.taken[prefix]}"


def _written(
    node: Base,
    item: Mapping[str, Any],
    lines: Sequence[str],
    scope: Procedure,
    names: _Names,
    alone: bool,
) -> tuple[Edit, str, str]:
    """The edit that writes one statement of a call anew, with the test of contiguity it runs and why it runs
    none: one of the two is empty.

    The statement is tested where every array it hands whole is one that a
    pointer may point at, and where it can be written again in a branch of
    its own: a function is referenced in a plain statement, ``alone`` among
    the calls and references that hand copies. An untested statement stays as
    the export settled it: a temporary, or the end of the stay before it.
    """
    statement = statement_of(node)
    arguments = item["arguments"]
    whole = [argument for argument in arguments if argument["whole"]]
    # An array that is not tested may be absent, or is of a type no pointer is declared with here: the export
    # says which where it settles the end of the stay.
    why = (
        "it hands sections alone"
        if not whole
        else next(
            (item["leave"] for argument in whole if not argument["tested"]), ""
        )
        or next(
            (
                f"{argument['array']} is neither a pointer nor a target"
                for argument in whole
                if not argument["pointer"]
                and not _target(scope, argument["array"])
            ),
            "",
        )
    )
    if not why and (
        kind_of(statement) not in _PLAIN
        or not alone
        or any(
            kind_of(above) in {"Where_Construct", "Forall_Construct"}
            for above in ancestors(statement)
        )
    ):
        why = "the statement cannot be written in a branch of its own"
    if (
        not why
        and "leave" in item
        and (
            len(whole) < len(arguments)
            or any(kind_of(part) == "Alt_Return_Spec" for part in walk(node))
        )
    ):
        why = item["leave"]
    test = (
        ""
        if why
        else " .and. ".join(
            dict.fromkeys(
                f"is_contiguous({argument['array']})" for argument in whole
            )
        )
    )
    if "leave" not in item:
        return (
            _call_edit(node, arguments, lines, scope.node, names, test),
            test,
            why,
        )
    if why:
        return _ending_stay(node, lines, scope.node), test, why
    # A function's reference: the statement once with pointers, once after the end of the stay.
    first, last = item_span(statement)
    if shares_lines(lines[first - 1 : last]):
        raise ValueError(
            "A call that is tested for contiguity shares its lines: "
            + lines[first - 1].strip()
        )
    before, line = _unlabelled(statement, lines, scope.node)
    indent = indent_of(line)
    tested = _call_block(
        node, arguments, indent + "  ", names, pointed=True, statement=statement
    )
    untested = [
        *_stay_ended(indent + "  "),
        *(indent + "  " + text.lstrip() for text in [line, *lines[first:last]]),
    ]
    return (
        Edit(
            first, last, [*before, *_branches(test, tested, untested, indent)]
        ),
        test,
        why,
    )


def _branches(
    test: str, tested: Sequence[str], untested: Sequence[str], indent: str
) -> list[str]:
    """An IF construct that runs ``tested`` where the test holds, ``untested`` otherwise."""
    return [
        *wrapped(f"if ({test}) then", indent),
        *tested,
        f"{indent}else\n",
        *untested,
        f"{indent}end if\n",
    ]


def _target(scope: Procedure, name: str) -> bool:
    """Whether the procedure's own declarations give an array the TARGET or the POINTER attribute."""
    spelled = name.lower()
    if any(
        spelled in {entity_name(entity) for entity in declaration.entities}
        and any(
            re.match(r"(?i)\s*(target|pointer)\b", attribute)
            for attribute in declaration.attributes
        )
        for declaration in type_declarations(scope.node)
    ):
        return True
    specification = part_of(scope.node, "Specification_Part")
    return any(
        kind_of(statement) in {"Target_Stmt", "Pointer_Stmt"}
        and re.search(rf"(?i)\b{re.escape(spelled)}\b", str(statement))
        for statement in children_of(specification)
    )


def _label(statement: Base) -> int | None:
    """The label of a statement, if it has one."""
    return getattr(getattr(statement, "item", None), "label", None)


def _unlabelled(
    statement: Base, lines: Sequence[str], procedure: Base
) -> tuple[list[str], str]:
    """The lines that go before a statement that loses its label, and the first line of the statement without it.

    The label goes to a CONTINUE statement of its own, which branches to it
    then reach first. One that ends a DO loop cannot go: the statements put
    in would stand outside the loop's last one.
    """
    first, _last = item_span(statement)
    line = lines[first - 1]
    label = _label(statement)
    if label is None:
        return [], line
    if any(
        kind_of(node) == "Label_Do_Stmt" and str(node.items[1]) == str(label)
        for node in walk(procedure)
    ):
        raise ValueError(
            f"A call that hands copies ends the DO loop of label {label}: {line.strip()}"
        )
    statement_text = re.sub(rf"^\s*0*{label}\s+", "", line)
    return [f"{indent_of(line)}{label} continue\n"], " " * (
        len(line) - len(statement_text)
    ) + statement_text


def _stay_ended(indent: str) -> list[str]:
    """A BLOCK construct that ends the stay on the device."""
    return [
        f"{indent}block\n",
        f"{indent}  use fort_resident_application, only: resident\n",
        f"{indent}  if (resident%active) call resident%end_epoch()\n",
        f"{indent}end block\n",
    ]


def _ending_stay(node: Base, lines: Sequence[str], procedure: Base) -> Edit:
    """The edit that ends the stay on the device before the statement that holds a call or a reference.

    A statement that stands inside a construct after its first, an ELSE IF
    say, takes it before the construct, and so does one of a WHERE or a
    FORALL construct, which holds assignments alone.
    """
    statement = statement_of(node)
    while kind_of(statement) in _INSIDE and statement.parent is not None:
        statement = statement.parent
    for above in ancestors(statement):
        if kind_of(above) in {"Where_Construct", "Forall_Construct"}:
            statement = above
    first, _last = line_span(statement)
    block = _stay_ended(indent_of(lines[first - 1]))
    head = (
        statement
        if getattr(statement, "item", None) is not None
        else statement.content[0]
    )
    before, line = _unlabelled(head, lines, procedure)
    if not before:
        return Edit.before(first, block)
    return Edit(first, first, [*before, *block, line])


def _call_edit(
    node: Base,
    arguments: Sequence[Mapping[str, Any]],
    lines: Sequence[str],
    procedure: Base,
    names: _Names,
    test: str,
) -> Edit:
    """The edit that has a CALL statement hand its copies through temporaries of its own, and with a ``test`` of
    contiguity through pointers where the test holds.

    The call of a one-line IF becomes an IF construct.
    """
    statement = statement_of(node)
    first, last = item_span(statement)
    if shares_lines(lines[first - 1 : last]):
        what = (
            "is tested for contiguity"
            if test
            else "needs a temporary of its own"
        )
        raise ValueError(
            f"A call that {what} shares its lines: " + lines[first - 1].strip()
        )
    before, line = _unlabelled(statement, lines, procedure)
    indent = indent_of(line)
    inner = indent + "  " if kind_of(statement) == "If_Stmt" else indent
    if test:
        block = _branches(
            test,
            _call_block(node, arguments, inner + "  ", names, pointed=True),
            _call_block(node, arguments, inner + "  ", names, pointed=False),
            inner,
        )
    else:
        block = _call_block(node, arguments, inner, names, pointed=False)
    if kind_of(statement) == "If_Stmt":
        block = [
            f"{indent}if ({text_of(statement.items[0])}) then\n",
            *block,
            f"{indent}end if\n",
        ]
    return Edit(first, last, [*before, *block])


def _pointers(
    arguments: Sequence[Mapping[str, Any]], names: _Names
) -> tuple[list[str], list[str], dict[int, str]]:
    """The declarations and the assignments of the CONTIGUOUS pointers that stand for the arrays handed whole, and
    each pointer by the place of its actual argument."""
    declared: list[str] = []
    pointed: list[str] = []
    replaced: dict[int, str] = {}
    for argument in arguments:
        if argument["whole"]:
            name = replaced[argument["position"]] = names.fresh(_POINTER)
            declared.append(
                f"{argument['type']}(kind({argument['array']})), pointer, contiguous :: "
                f"{name}({', '.join(':' * argument['rank'])})"
            )
            pointed.append(f"{name} => {argument['array']}")
    return declared, pointed, replaced


def _call_block(
    node: Base,
    arguments: Sequence[Mapping[str, Any]],
    indent: str,
    names: _Names,
    *,
    pointed: bool,
    statement: Base | None = None,
) -> list[str]:
    """A BLOCK construct in which a call hands temporaries of its own, and with ``pointed`` pointers for the arrays
    it hands whole, in place of the actual arguments named. The call is a CALL statement, or the ``statement``
    that references a function."""
    declared, before, replaced = (
        _pointers(arguments, names) if pointed else ([], [], {})
    )
    after: list[str] = []
    gone: list[str] = []
    for argument in arguments:
        if argument["position"] in replaced:
            continue
        name = replaced[argument["position"]] = names.fresh(_TEMPORARY)
        actual, shape = argument["actual"], ", ".join(":" * argument["rank"])
        declared.append(
            f"{argument['type']}(kind({argument['array']})), allocatable :: {name}({shape})"
        )
        if argument["pointer"]:
            # The target the pointer has when the call begins: the callee may point the pointer elsewhere.
            declared.append(
                f"{argument['type']}(kind({argument['array']})), pointer :: {name}_target({shape})"
            )
            before.append(f"{name}_target => {actual}")
            actual = f"{name}_target"
        held = f"resident%held({actual})"
        if argument["whole"] and argument["copy_in"]:
            before.append(f"if (resident%active) call resident%observe({held})")
        before.append(
            f"allocate({name}, {'source' if argument['copy_in'] else 'mold'}={actual})"
        )
        if argument["copy_back"]:
            after.append(
                f"if (resident%active) call resident%observe(resident%held({name}))"
            )
            after += (
                [f"if (resident%active) call resident%host_takes({held})"]
                if argument["whole"]
                else []
            )
            after.append(f"{actual} = {name}")
        gone += [
            f"if (resident%active) call resident%release({name})",
            f"deallocate({name})",
        ]
    uses = ["use fort_resident_application, only: resident"] if gone else []
    reference = f"{node.items[0]}({', '.join(_actuals(node, replaced))})"
    call = (
        f"call {reference}"
        if statement is None
        else str(statement).replace(str(node), reference)
    )
    body = [*uses, *declared, *before, call, *after, *gone]
    return [
        f"{indent}block\n",
        *(line for text in body for line in wrapped(text, indent + "  ")),
        f"{indent}end block\n",
    ]


def _actuals(node: Base, replaced: Mapping[int, str]) -> list[str]:
    """The actual arguments of a call or a reference, those at the places of ``replaced`` by what replaces them."""
    listed = node.items[1]
    given = (
        ()
        if listed is None
        else children_of(listed)
        if kind_of(listed).endswith("_List")
        else (listed,)
    )
    return [
        replaced.get(position, str(item))
        if kind_of(item) != "Actual_Arg_Spec" or position not in replaced
        else f"{item.items[0]}={replaced[position]}"
        for position, item in enumerate(given)
    ]
