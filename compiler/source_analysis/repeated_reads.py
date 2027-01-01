"""
Check that the loops of an array assignment read what the assignment reads.

An assignment reads all that it needs before it assigns an element.
Its loops read again after they have assigned some: with ``k(1, 1)`` equal to 1,
``k(:, k(1, 1)) = 2`` assigns column 1, and the loop

    do i = 1, 4
      k(i, k(1, 1)) = 2
    end do

one element of it and the rest of column 2.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Sequence
from typing import NamedTuple

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    collect_other_names,
    find_parent_begun_by,
    get_assignment_target,
    get_designator,
    get_reference_name,
    is_declared_pure,
    kind_of,
    list_parts,
    parse_fortran_once,
    walk_ancestors,
)
from compiler.source_analysis.associations import Change, Scopes
from compiler.source_analysis.names import (
    Named,
    Names,
    Reach,
    Unchanged,
    list_entry_specifications,
    list_path_parts,
    read_path,
)
from compiler.source_analysis.routines import (
    collapse_blanks,
    collect_escaping_names,
    is_module,
    list_dummy_names,
    list_names_in,
    list_written_in,
    read_declarations,
    read_routine_name,
)
from compiler.source_analysis.statement_effects import (
    CallKind,
    is_explicit_call,
    may_call,
    read_call_kind,
    read_called_name,
)
from compiler.source_analysis.syntax_queries import (
    Reachable,
    collect_inquired_arguments,
    may_share_storage,
    read_storage_family,
)


class _Read(NamedTuple):
    """A variable, or a component of one, that loops name."""

    # Such as ``d % u(i, 1)``.
    reference: Base

    # Its names in lower case: ``["d", "u"]``.
    path: list[str]

    # What they select, whatever its names are (see ``Names.identify``).
    identity: tuple[Hashable, ...]

    @property
    def text(self) -> str:
        """Write it without subscripts: ``d % u``."""
        return " % ".join(
            str(get_designator(part) if kind_of(part) == "Part_Ref" else part)
            for part in list_path_parts(self.reference)
        )


def check_repeated_reads(
    lines: Sequence[str],
    statement: Base,
    names: Names,
    computed: Collection[str],
) -> None:
    """
    Check that repeated ``lines`` read what the assignment ``statement`` does.

    The lines are what the outermost loop runs in each iteration.
    The bounds of that loop are read once, as those of the assignment are.
    ``computed`` names the variables of the loops, and those that hold what is
    computed before them.

    Raises ``Unchanged`` for the read of a value that the loops may change:

    - the assigned array in a subscript or a bound;
    - a variable that may share its storage, as ``s`` does in
      ``u(:, 1) = u(:, 1) * s`` after ``s => u(1, 1)``;
    - a function that may read it.

    Raises it too where a construct around the statement gives a variable
    another meaning than ``names`` finds.
    """
    scopes = Scopes(names.scope, names)
    _check_meanings(statement, scopes)

    # The types of the operands show in the statement, not in the loops, whose
    # variables are not declared.
    # What the assignment itself runs is for the caller to ask.
    for node in walk(statement):
        if node is not statement and (
            read_call_kind(node, scopes) is CallKind.REDEFINITION
        ):
            raise Unchanged("it may call a function: " + collapse_blanks(node))

    body = _parse_loops(lines, statement, scopes)
    (assignment,) = walk(body, Fortran2003.Assignment_Stmt)
    assigned = _read_reference(get_assignment_target(assignment), names)

    # An inquiry such as ``size(k, 1)`` reads no element of ``k``.
    inquired = collect_inquired_arguments(body)
    excluded = collect_other_names(body)
    for node in walk(body):
        if is_explicit_call(node, scopes, statement):
            if not _is_repeatable(node, assigned, statement, names):
                raise Unchanged(
                    "it may call a function: " + collapse_blanks(node)
                )
            excluded.add(id(get_designator(node)))

    for name in walk(body, Fortran2003.Name):
        if id(name) in excluded or str(name).lower() in computed:
            continue

        reference = name
        for kind in ("Part_Ref", "Data_Ref"):
            reference = find_parent_begun_by(reference, kind) or reference

        read = _read_reference(reference, names)
        shared = min(len(read.identity), len(assigned.identity))
        if read.identity[:shared] != assigned.identity[:shared]:
            _check_storage(read, assigned, statement, scopes)
        elif id(reference) in inquired:
            continue
        elif read.path != assigned.path:
            raise Unchanged(
                f"{read.text} may share storage with {assigned.text}"
            )
        elif any(
            kind_of(above) in {"Part_Ref", "Loop_Control"}
            for above in walk_ancestors(reference)
        ):
            raise Unchanged(
                f"it reads {read.text} in a subscript while assigning to it"
            )


def _check_meanings(statement: Base, scopes: Scopes) -> None:
    """
    Check that the names of a statement mean what its routine makes them.

    Raises ``Unchanged`` for a name to which an ASSOCIATE construct gives
    another meaning, or a BLOCK construct another declaration.
    A name that the BLOCK alone declares is none of the routine's.
    """
    names = scopes.names
    blocks = tuple(names.scope.list_blocks_at(statement))
    excluded = collect_other_names(statement)
    for node in walk(statement, Fortran2003.Name):
        if id(node) in excluded:
            continue

        name = str(node).lower()
        meant = scopes.find_reference(name, statement)
        declared = names.locate(name)
        if (
            not isinstance(meant, Change)
            or meant.name != name
            or declared is not None
            and any(
                found.located is None
                or found.located.declaration != declared.declaration
                for block in blocks
                if (found := names.find_named_in(block, name)) is not None
            )
        ):
            raise Unchanged(
                f"{name} has another meaning in a construct around it"
            )


def _parse_loops(lines: Sequence[str], statement: Base, scopes: Scopes) -> Base:
    """
    Parse the lines that stand for a statement.

    The arrays of the statement are declared: without that, the parser reads
    ``dim(1, 1)`` as a reference to the intrinsic function DIM.
    """
    arrays = {
        name
        for node in walk(statement)
        if kind_of(node) in {"Name", "Intrinsic_Name"}
        and scopes.is_array([name := str(node).lower()], statement)
    }
    unit = parse_fortran_once(
        "".join(
            [
                "subroutine fort_loops\n",
                *(f"integer :: {name}\n" for name in sorted(arrays)),
                *lines,
                "end subroutine\n",
            ]
        )
    )
    (body,) = walk(unit, Fortran2003.Execution_Part)
    return body


def _read_reference(reference: Base, names: Names) -> _Read:
    """Read which variable or component a reference selects."""
    path = read_path(reference)
    if path is None:
        raise Unchanged(
            "a part of the statement is no variable: "
            + collapse_blanks(reference)
        )
    return _Read(reference, path, names.identify(path))


def _is_repeatable(call: Base, assigned: _Read, at: Base, names: Names) -> bool:
    """
    Tell whether a function gives one value while loops assign an array.

    It does where it is PURE and cannot read the array on its own: only the
    routine can name that, or the function reads nothing but its arguments.
    The arguments are looked at with the other names of the loops.
    """
    if read_called_name(call) is None:
        return False

    found = names.resolver.find_visible_declaration(
        names.scope.list_scopes_at(at), get_reference_name(call)
    )
    if found is None:
        return False

    return any(
        read_routine_name(function) == found.name
        and is_declared_pure(function)
        and (
            names.find_reach(assigned.path[0]) is Reach.NOTHING
            or _reads_only_arguments(function, names)
        )
        for function in list_written_in(
            names.resolver.find_declaring_node(found)
        )
    )


def _reads_only_arguments(function: Base, names: Names) -> bool:
    """
    Tell whether a function of the sources of ``names`` names nothing from
    outside itself, and calls no other.

    An object of a derived type can bring operators and bound routines.
    """
    own = {
        read_routine_name(function),
        *collect_escaping_names(function),
        *read_declarations(function),
    }
    scopes = Scopes(names.scope, names).enter_routine(function)
    return (
        own.issuperset(list_names_in(function))
        and all(
            kind_of(node) != "Declaration_Type_Spec" for node in walk(function)
        )
        and not may_call(
            [
                *list_entry_specifications(function),
                *list_parts(function, "Execution_Part"),
            ],
            scopes,
        )
    )


def _check_storage(
    read: _Read, assigned: _Read, at: Base, scopes: Scopes
) -> None:
    """
    Check that a variable is no part of the array that loops assign.

    Raises ``Unchanged`` where it may be, and where the sources do not show it.
    """
    families = {_read_type_family(one, at, scopes) for one in (read, assigned)}
    if len(families) == 2 and None not in families:
        return

    if scopes.goes_through_pointer_component(read.reference, at):
        raise Unchanged(
            f"{read.text} is a pointer and may share storage with another array"
        )

    # Two components of one object are apart.
    if read.identity[0] == assigned.identity[0]:
        return

    if scopes.may_designate_pointer(read.reference, at):
        raise Unchanged(
            f"{read.path[0]} is a pointer and may share storage with another array"
        )
    if _may_be_one(read, assigned, at, scopes):
        raise Unchanged(f"{read.text} may share storage with {assigned.text}")


def _read_type_family(one: _Read, at: Base, scopes: Scopes) -> str | None:
    """
    Read which types share storage with that of a variable.

    A pointer or a dummy argument has the type of what it stands for: an
    INTEGER variable is no part of a REAL array.
    Returns None for a derived type, whose components have any type.
    """
    if len(one.path) > 1:
        component = scopes.find_component(one.path, at)
        type_spec = None if component is None else component.dtype
    else:
        # Past ``associate (n => n)``, which leaves the name its meaning.
        meant = scopes.find_reference(one.path[0], at)
        assert isinstance(meant, Change)
        variable = scopes.find(meant.name, meant.at)
        type_spec = variable.type_spec if isinstance(variable, Named) else None

    if type_spec is None:
        raise Unchanged(_explain_undeclared(one.text))

    return read_storage_family(type_spec)


def _explain_undeclared(name: str) -> str:
    """Write the reason that ``Names.read_rank`` gives for such a name."""
    return f"{name} is not declared in the project's sources with all its attributes"


def _may_be_one(read: _Read, assigned: _Read, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether a variable may share storage with the assigned array.

    The variable is no pointer. The array may belong to the target of one.
    """
    found = _read_reachable(read, at, scopes)
    if scopes.may_designate_pointer(assigned.reference, at):
        return found.is_target
    return may_share_storage(found, _read_reachable(assigned, at, scopes))


def _read_reachable(one: _Read, at: Base, scopes: Scopes) -> Reachable:
    """Read how another name can stand for a variable."""
    name = one.path[0]
    return Reachable(
        is_target=scopes.may_designate_target(one.reference, at),
        is_dummy=_is_dummy(name, scopes.names),
        outlives_call=_may_outlive_call(name, scopes.names),
    )


def _is_dummy(name: str, names: Names) -> bool:
    """Tell whether a name is a dummy argument of the routine or a host."""
    found = names.resolver.find_declared(names.chain, name)
    return (
        found is not None
        and found.node is not None
        and not is_module(found.node)
        and found.name in list_dummy_names(found.node)
    )


def _may_outlive_call(name: str, names: Names) -> bool:
    """
    Tell whether a variable may exist before a call of the routine.

    A dummy argument can stand for no other variable.
    """
    return (
        name not in names.own
        or name in names.dummies
        or names.keeps_value(names.own[name])
    )
