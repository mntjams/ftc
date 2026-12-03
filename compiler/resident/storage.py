"""What the resident build changes in the declarations of an application's sources.

``keep_automatic_arrays`` gives the automatic arrays that loops use a life from
call to call; ``lend_storage`` lets the domain lend the storage of temporary
arrays; ``addressable_arrays`` gives the arrays a domain can bind the TARGET
attribute.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from hashlib import sha256
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    ancestors,
    item_span,
    kind_of,
    parse_fortran,
)
from compiler.resident.editing import Edit, apply_edits, indent_of
from compiler.resident.procedures import (
    LOOP,
    Place,
    Rewrite,
    TypeDeclaration,
    dummy_names,
    entity_name,
    escaping_names,
    heading_of,
    line_span,
    optional_line_span,
    procedures_of,
    type_declarations,
)
from compiler.scopes.segments import private_names


class KeptArray(Place):
    """An automatic array of a selected procedure that now lives from call to call, at the line of its declaration."""

    array: str


def allocation_lines(name: str, stale: str, shape: str) -> list[str]:
    """The statements that allocate a kept array with ``shape`` unless it is allocated and not ``stale``.

    An array that is stale is released by the domain and deallocated first.
    """
    return [
        f"if (allocated({name})) then",
        f"  if ({stale}) then",
        f"    !$fort release({name})",
        f"    deallocate({name})",
        "  end if",
        "end if",
        f"if (.not. allocated({name})) allocate({name}({shape}))",
    ]


# The last dimension of an array of assumed size: ``*`` or ``lower:*``.
_ASSUMED_SIZE = re.compile(r"\s*(?:[^:]*:)?\s*\*\s*")
# The attributes of a declaration whose arrays are no automatic arrays of their own procedure.
_NOT_AUTOMATIC = re.compile(
    r"(?i)(allocatable|pointer|save|parameter|target|intent|optional|value|dimension)\b"
)


def keep_automatic_arrays(
    text: str, procedures: Iterable[str], constants: Collection[str] = ()
) -> tuple[str, list[KeptArray]]:
    """Keep the automatic arrays that the loops of the selected procedures use from one call to the next.

    An automatic array, a local array whose bounds are known only when the
    procedure is called, lives on the stack for one call. An entry binds an
    array by where it stands, and what it keeps of it on the device outlives
    the call: the next call, or another procedure, has something else at
    that place. Such an array becomes an allocatable array that the procedure
    saves and allocates with the bounds of the call, anew where they differ
    from those of the call before:

        real :: az(0:n+1)        real, allocatable, save :: az(:)
                           ->    if (allocated(az)) then ... deallocate(az) ... end if
                                 if (.not. allocated(az)) allocate(az(0:n+1))

    An automatic array has no values when a call begins, so keeping some
    changes nothing a program may rely on. Changed are the REAL arrays that a
    loop of the procedure names and that no OpenMP directive made private.
    ``constants`` are the names of the integer constants of the sources: an
    array whose bounds name nothing else is no automatic array. A RECURSIVE,
    PURE or ELEMENTAL procedure keeps its arrays as they are, since each of
    its calls needs its own. Returns the new text and a record per array.
    """
    rewrite = Rewrite.of(text, procedures)
    if rewrite is None:
        return text, []
    known = {name.lower() for name in constants}
    lines, changes = rewrite.lines, rewrite.edits
    records: list[KeptArray] = []
    for scope, execution in rewrite.procedures():
        heading = heading_of(scope.node)
        if kind_of(heading) == "Program_Stmt" or re.search(
            r"(?i)\b(recursive|pure|elemental)\b", str(heading.items[0] or "")
        ):
            continue
        # The dummies and the result of a function are the caller's: they stay as they are.
        dummies = escaping_names(scope.node)
        first, last = line_span(scope.node)
        private = set().union(
            *(private_names(line) for line in lines[first - 1 : last])
        )
        in_loops = {
            str(name).lower()
            for loop in walk(execution)
            if kind_of(loop) == LOOP
            for name in walk(loop)
            if kind_of(name) == "Name"
        }
        opening: list[str] = []
        for declaration in type_declarations(scope.node):
            if (
                optional_line_span(declaration.statement) is None
                or not re.match(r"(?i)real\b", declaration.dtype)
                or any(
                    _NOT_AUTOMATIC.match(item)
                    for item in declaration.attributes
                )
            ):
                continue
            kept: list[str] = []
            moved: list[tuple[str, list[str]]] = []
            for entity in declaration.entities:
                name = str(entity.items[0]).lower()
                bounds = (
                    [str(item) for item in entity.items[1].items]
                    if entity.items[1] is not None
                    else []
                )
                fixed = all(
                    name_ in known
                    for item in bounds
                    for name_ in re.findall(r"(?i)(?<![\w.])[a-z]\w*", item)
                )
                if (
                    not bounds
                    or fixed
                    or entity.items[3] is not None
                    or name in dummies
                    or name in private
                    or name not in in_loops
                    or any(_ASSUMED_SIZE.fullmatch(item) for item in bounds)
                ):
                    kept.append(str(entity))
                else:
                    moved.append(
                        (
                            str(entity.items[0]),
                            [
                                ":".join(
                                    part.strip()
                                    for part in (
                                        item if ":" in item else "1:" + item
                                    ).split(":", 1)
                                )
                                for item in bounds
                            ],
                        )
                    )
            if not moved:
                continue
            start, end = line_span(declaration.statement)
            indent = indent_of(lines[start - 1])
            declared = [declaration.written(indent, kept)] if kept else []
            for name, bounds in moved:
                declared.append(
                    declaration.written(
                        indent,
                        [f"{name}({', '.join(':' * len(bounds))})"],
                        [*declaration.attributes, "allocatable", "save"],
                    )
                )
                lower = ", ".join(item.split(":", 1)[0] for item in bounds)
                upper = ", ".join(item.split(":", 1)[1] for item in bounds)
                stale = f"any(lbound({name}) /= [{lower}]) .or. any(ubound({name}) /= [{upper}])"
                opening += [
                    f"{indent}{line}\n"
                    for line in allocation_lines(name, stale, ", ".join(bounds))
                ]
                records.append(
                    {
                        "procedure": scope.qualified,
                        "array": name.lower(),
                        "line": start,
                    }
                )
            changes.append(Edit(start, end, declared))
        if opening:
            begin = min(
                span[0]
                for item in execution.content
                if (span := optional_line_span(item)) is not None
            )
            changes.append(Edit.before(begin, opening))
    return rewrite.result(), records


def lend_storage(text: str, temporaries: Mapping[str, Iterable[str]]) -> str:
    """Let the domain lend the storage of a procedure's temporary arrays.

    ``temporaries`` maps a procedure (``module::name``, as the export names
    it) to the names of arrays it allocates and deallocates once per call (see
    ``resident_entries._temporaries``). Allocated anew in each call, such an
    array costs a device allocation and, when it is deallocated, a wait for
    everything queued that still uses it. Lent by the domain it keeps its host
    and device storage from one call to the next while values are kept on the
    device, and is an ordinary allocation otherwise. The array becomes a
    contiguous pointer, its ALLOCATE and DEALLOCATE become calls to the domain.
    Returns the new text.
    """
    wanted = {
        procedure.lower(): {name.lower() for name in names}
        for procedure, names in temporaries.items()
    }
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    done: set[str] = set()
    for scope in procedures_of(parse_fortran(text)):
        names = wanted.get(scope.qualified)
        if not names:
            continue
        # The arrays that the statements of each kind handle: each array is declared, allocated and deallocated.
        handled: dict[str, set[str]] = {kind: set() for kind in _LENDERS}
        local: list[Edit] = []
        # The procedure's own declarations and statements: an internal procedure's names are its own.
        own = [
            part
            for part in scope.node.content
            if kind_of(part) in {"Specification_Part", "Execution_Part"}
        ]
        for node in walk(own):
            kind = kind_of(node)
            if kind not in _LENDERS:
                continue
            lent = _LENDERS[kind](node, names, lines, scope.qualified)
            if lent is None:
                continue
            local.append(Edit(*item_span(node), [lent.text]))
            handled[kind].update(lent.names)
        if not all(found == names for found in handled.values()):
            raise ValueError(
                "The temporary arrays of "
                + scope.qualified
                + " are not where the export found them"
            )
        # Host code that takes such an array from the device first asks whether it is there. The procedure's
        # own statements do not ask (see ``resident_entries._temporaries``), so every question is a generated one.
        asked = re.compile(
            r"(?i)\ballocated(\s*\(\s*(?:"
            + "|".join(map(re.escape, sorted(names)))
            + r")\s*\))"
        )
        taken = {
            line
            for first, last, _text in local
            for line in range(first, last + 1)
        }
        for part in own:
            first, last = line_span(part)
            for line in range(first, last + 1):
                if line not in taken and asked.search(lines[line - 1]):
                    changes.append(
                        Edit(
                            line,
                            line,
                            [asked.sub(r"associated\1", lines[line - 1])],
                        )
                    )
        changes += local
        done.add(scope.qualified)
    if done != {procedure for procedure, names in wanted.items() if names}:
        raise ValueError(
            "A procedure with temporary arrays is not in its source"
        )
    return "".join(apply_edits(lines, changes, ties_by_text=True))


class _Lent(NamedTuple):
    """The text that takes the place of a statement which names lent arrays, and the lower-case names it handles."""

    text: str
    names: set[str]


def _domain_block(indent: str, calls: Iterable[str]) -> str:
    """A BLOCK construct that makes ``calls`` to the residency domain."""
    body = [
        f"{indent}block",
        f"{indent}  use, intrinsic :: iso_c_binding, only: c_int64_t",
        f"{indent}  use fort_resident_application, only: resident",
        *(f"{indent}  {call}" for call in calls),
        f"{indent}end block",
    ]
    return "".join(line + "\n" for line in body)


def _indent(node: Base, lines: Sequence[str]) -> str:
    """What the first line of a statement is indented by."""
    return indent_of(lines[item_span(node)[0] - 1])


def _lent_declaration(
    node: Base, names: Collection[str], lines: Sequence[str], _procedure: str
) -> _Lent | None:
    """The declaration with the lent arrays of it as contiguous pointers; None where it declares none."""
    declaration = TypeDeclaration.of(node)
    others, mine = declaration.split(names)
    if not mine:
        return None
    lent = [
        item
        for item in declaration.attributes
        if item.lower() not in {"allocatable", "target"}
    ]
    indent = _indent(node, lines)
    replacement = [declaration.written(indent, others)] if others else []
    replacement.append(
        declaration.written(indent, mine, [*lent, "POINTER", "CONTIGUOUS"])
    )
    return _Lent("".join(replacement), {entity_name(entity) for entity in mine})


def _lent_allocation(
    node: Base, names: Collection[str], lines: Sequence[str], procedure: str
) -> _Lent | None:
    """The calls that ask the domain for what an ALLOCATE statement allocates; None where it names no lent array."""
    objects = [item for item in walk(node) if kind_of(item) == "Allocation"]
    if not any(str(item.items[0]).lower() in names for item in objects):
        return None
    indent = _indent(node, lines)
    calls: list[str] = []
    for item in objects:
        name = str(item.items[0])
        bounds = [
            (
                str(axis.items[0]) if axis.items[0] is not None else "1",
                str(axis.items[1]),
            )
            for axis in item.items[1].items
        ]
        # One place in the source, one piece of storage per shape it is asked for.
        site = int.from_bytes(
            sha256(f"{procedure}::{name.lower()}".encode()).digest()[:8], "big"
        ) & ((1 << 63) - 1)
        calls.append(
            f"call resident%work({site}_c_int64_t, &\n"
            f"{indent}    [integer :: {', '.join(lower for lower, _upper in bounds)}], &\n"
            f"{indent}    [integer :: {', '.join(upper for _lower, upper in bounds)}], {name})"
        )
    return _Lent(
        _domain_block(indent, calls),
        {str(item.items[0]).lower() for item in objects},
    )


def _lent_deallocation(
    node: Base, names: Collection[str], lines: Sequence[str], _procedure: str
) -> _Lent | None:
    """The calls that hand back to the domain what a DEALLOCATE statement frees; None where it names no lent array."""
    listed = node.items[0]
    parts = [listed] if kind_of(listed) == "Name" else list(listed.items)
    if not any(str(item).lower() in names for item in parts):
        return None
    return _Lent(
        _domain_block(
            _indent(node, lines),
            [f"call resident%work_done({item})" for item in parts],
        ),
        {str(item).lower() for item in parts},
    )


# What writes each kind of statement that names a lent array.
_LENDERS: dict[
    str, Callable[[Base, Collection[str], Sequence[str], str], _Lent | None]
] = {
    "Type_Declaration_Stmt": _lent_declaration,
    "Allocate_Stmt": _lent_allocation,
    "Deallocate_Stmt": _lent_deallocation,
}


_PROCEDURES = {"Subroutine_Subprogram", "Function_Subprogram"}
# The description of a procedure in an interface block.
_BODIES = {"Subroutine_Body", "Function_Body"}
# What a declaration's entities belong to.
_OWNERS = {"Module", "Derived_Type_Def", "Main_Program", *_PROCEDURES, *_BODIES}


def _describes_external(body: Base) -> bool:
    """Whether an interface body describes an external procedure, which is defined without its attributes in sight.

    The body of an abstract interface describes dummy procedures, procedure
    pointers and deferred bindings; so does one named like a dummy argument
    of the procedure that the interface block stands in.
    """
    block = body.parent
    if str(block.content[0]).lower().startswith("abstract"):
        return False
    heading = next(
        item
        for item in body.content
        if kind_of(item) in {"Subroutine_Stmt", "Function_Stmt"}
    )
    host = next(
        (
            node
            for node in ancestors(block)
            if kind_of(node) in _PROCEDURES | _BODIES
        ),
        None,
    )
    return host is None or str(heading.items[1]).lower() not in dummy_names(
        host
    )


def addressable_arrays(text: str, *, own: bool = True) -> str:
    """Add TARGET to the arrays a residency domain can bind, so their C addresses are stable.

    Covers REAL, INTEGER and LOGICAL arrays and arrays of derived type: dummy
    arrays with INTENT or ALLOCATABLE and, where the source's ``own`` arrays
    are bound, those declared at module or main-program level and the
    allocatable arrays of procedures. A dummy's attribute follows from its
    declaration alone, whichever source it stands in: an interface and the
    procedures that conform to it must agree, and they share the INTENT.
    Components of derived types, parameters and pointers are left alone, and
    so are the dummies of an external procedure, which its callers know
    without an interface or from a body that describes it.
    """
    tree = parse_fortran(text)
    lines = text.splitlines(keepends=True)
    changes: list[Edit] = []
    for node in walk(tree, Fortran2003.Type_Declaration_Stmt):
        dtype, attributes, entities = node.items
        attrs = str(attributes).lower()
        if not re.match(
            r"(?i)^(real|integer|logical|type\s*\()", str(dtype)
        ) or re.search(r"\b(target|parameter|pointer)\b", attrs):
            continue
        is_array = "dimension" in attrs or any(
            entity.items[1] is not None for entity in entities.items
        )
        parent = next(
            (item for item in ancestors(node) if kind_of(item) in _OWNERS), None
        )
        if (
            not is_array
            or parent is None
            or kind_of(parent) == "Derived_Type_Def"
        ):
            continue
        if kind_of(parent) in {"Module", "Main_Program"}:
            if not own:
                continue
        elif set(dummy_names(parent)) & {
            str(entity.items[0]).lower() for entity in entities.items
        }:
            if "intent" not in attrs and "allocatable" not in attrs:
                continue
            if kind_of(parent) in _BODIES and _describes_external(parent):
                continue
            if (
                "allocatable" not in attrs
                and kind_of(getattr(parent, "parent", None)) == "Program"
            ):
                # A dummy of an external procedure: with TARGET, every call would need an explicit interface.
                continue
        elif "allocatable" not in attrs or not own:
            continue
        first, last = item_span(node)
        before, after = str(node).split("::", 1)
        changes.append(
            Edit(first, last, [before.rstrip() + ", TARGET ::" + after + "\n"])
        )
    return "".join(apply_edits(lines, changes, ties_by_text=True))
