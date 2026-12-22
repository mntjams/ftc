"""
Write the associate names of an ASSOCIATE construct in a loop out as the
variables they stand for.

In a selected routine,

    do j = 1, size(points)
      associate(p => points(j))
        flux(p%i) = flux(p%i) + p%weight
      end associate
    end do

means what

    do j = 1, size(points)
        flux(points(j)%i) = flux(points(j)%i) + points(j)%weight
    end do

means, and a nest of that form can become an entry. A construct in the
body of a loop is written so when each of its selectors is a variable whose
subscripts are scalars (a name, an element, or a path of components through
elements) and nothing in the construct changes which variable a selector
designates: no name in its subscripts is changed, by its own name, by an
associate name that stands for it, by a READ statement of a namelist group
that holds it, or by a call or another name that may reach it (see
``Scopes.find_reach``), and its base is not allocated, deallocated or
pointed elsewhere. The associate name then stands for the same variable
wherever it is used. Where a selector goes through a pointer, the construct
stays also where a call, or a statement that may give any pointer another
target, could point that pointer elsewhere (see ``_may_repoint``). A
construct whose body includes a file stays: the statements of the file are
not read. A name with subscripts in a selector is an element only where the
innermost scope that names it, in this source or in the project's others,
makes it an array (see ``Scopes``) and each of its subscripts is a scalar
that the scopes show (see ``Scopes.is_scalar``): a whole **Index array**
``idx`` makes ``a(idx)`` a section. Any other name may be a function, which
each use of the associate name would call again, and so may the name of an
intrinsic function where a scope names it. A construct with another selector (a
section, an expression, a name that may be a function) stays as it is, and
evaluates its selector once, where it begins. The routines that the
selected ones call get the same rewrite of every construct, in a loop or not
(``write_out_association``, see ``compiler.resident.helpers``).

In the body of an inner ASSOCIATE construct, its associate names hide the
outer ones of the same name: such a name there stands for the inner
construct's variable and stays. A construct stays as it is where another
scope inside it hides one of its associate names: a SELECT TYPE or BLOCK
construct, or an index of a DO CONCURRENT, a FORALL or an implied DO in an
array constructor. It stays too where an inner scope hides a name that a
selector reads, and uses that selector's associate name.

A construct is written out by whole lines. It stays as it is where another
statement shares a line with its ASSOCIATE or END ASSOCIATE statement, or
with those of an ASSOCIATE construct inside it.

What a statement may change, by name and by reference, is read here for the
change summaries too (``list_changes``, ``list_changed_references``), and
which names a statement gives anew and which nodes may call a function for
**Specialization** (``list_given_names``, ``calls_function``).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Alloc_Opt,
    Allocate_Stmt,
    Assignment_Stmt,
    Associate_Construct,
    Call_Stmt,
    Close_Spec,
    Connect_Spec,
    Dealloc_Opt,
    Deallocate_Stmt,
    Flush_Spec,
    Forall_Triplet_Spec,
    Inquire_Spec,
    Inquire_Stmt,
    Io_Control_Spec,
    Io_Implied_Do_Control,
    Label_Do_Stmt,
    Name,
    Nonlabel_Do_Stmt,
    Nullify_Stmt,
    Pointer_Assignment_Stmt,
    Position_Spec,
    Read_Stmt,
    Wait_Spec,
    Write_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.resolver import Declared, Unknown
from compiler.frontend.syntax import (
    find_index_of,
    find_parent_of_kind,
    find_part,
    get_actual_value,
    get_allocation_object,
    get_assignment_target,
    get_call_receiver,
    get_counted_variable,
    get_designator,
    get_keyword_argument,
    get_namelist_group,
    get_reference_name,
    get_specifier,
    is_inside,
    kind_of,
    list_actual_arguments,
    list_children,
    list_reference_parts,
    parse_fortran,
    require_part,
    unwrap_parentheses,
    unwrap_substring,
    walk_ancestors,
)
from compiler.resident.editing import (
    Edit,
    apply_edits,
    change_outside_literals,
    shares_lines,
)
from compiler.resident.names import (
    ALWAYS_CALLING,
    ELEMENTAL,
    ELEMENTWISE_OPERATIONS,
    Modules,
    Named,
    Names,
    Reach,
    Variable,
    list_path_parts,
    list_subscripts,
    read_path,
)
from compiler.resident.routines import (
    LOOP,
    Declaration,
    Routine,
    RoutinePatterns,
    Selected,
    collapse_blanks,
    list_names_in,
    read_line_span,
)

# The statements by which the body of a construct may give a variable other
# storage.
_REASSOCIATING = (
    Pointer_Assignment_Stmt,
    Allocate_Stmt,
    Deallocate_Stmt,
    Nullify_Stmt,
)

# The specifiers of statements, such as ``stat=k`` or ``iostat=k``, some of
# which assign a variable.
_SPECIFIERS = (
    Alloc_Opt,
    Dealloc_Opt,
    Connect_Spec,
    Close_Spec,
    Io_Control_Spec,
    Position_Spec,
    Flush_Spec,
    Wait_Spec,
    Inquire_Spec,
)

# The statements and specifiers by which the body of a construct may change a
# name: what it assigns, a loop's variable, what a call may change through its
# arguments, what an input statement reads into, what gets other storage, and
# what an INQUIRE statement, a WRITE statement or a specifier assigns.
# The control of an implied DO in an input or output list changes the
# routine's variable that it counts with.
_CHANGING = (
    Assignment_Stmt,
    Nonlabel_Do_Stmt,
    Label_Do_Stmt,
    Call_Stmt,
    Read_Stmt,
    Io_Implied_Do_Control,
    Inquire_Stmt,
    Write_Stmt,
    *_REASSOCIATING,
    *_SPECIFIERS,
)

# The specifiers that assign a variable: the status and message of an
# allocation or of an input or output statement, the unit that an OPEN
# statement gives, and how many characters a READ statement reads.
_ASSIGNING = frozenset({"STAT", "ERRMSG", "IOSTAT", "IOMSG", "NEWUNIT", "SIZE"})

# The specifiers of an INQUIRE statement that say what it asks about, and the
# label it goes to on an error; each other one assigns a variable.
_ASKING = frozenset({"UNIT", "FILE", "ID", "ERR"})

# The parts of an ALLOCATE, DEALLOCATE or NULLIFY statement that list the
# variables it gives other storage.
_OBJECTS = {
    "Allocate_Stmt": "Allocation_List",
    "Deallocate_Stmt": "Allocate_Object_List",
    "Nullify_Stmt": "Pointer_Object_List",
}

# The statements that may call a routine: a CALL statement, and an input or
# output statement, which may call one that a derived type gives for its input
# or output.
_CALLING_STATEMENTS = frozenset(
    {"Call_Stmt", "Read_Stmt", "Write_Stmt", "Print_Stmt"}
)

# The elemental intrinsic functions, which give a scalar where each argument
# is one: ``max(i, 1)``.
_ELEMENTAL_INTRINSICS = ELEMENTAL | {
    "len_trim",
    "ichar",
    "iachar",
    "index",
    "scan",
    "verify",
}

# The intrinsic functions that give a scalar whatever their arguments are:
# ``size(a)``, ``len(text)`` and ``dot_product(u, v)``.
_INQUIRIES = frozenset(
    {"size", "len", "kind", "huge", "digits", "bit_size", "dot_product"}
)

# The intrinsic functions that reduce a whole array to a scalar where it is
# their only argument: ``sum(idx)``, but not ``sum(b, 1)``.
_REDUCTIONS = frozenset(
    {"sum", "product", "minval", "maxval", "count", "any", "all"}
)

# The intrinsic functions that give the scalar bound of one dimension where
# they are given it: ``lbound(a, 1)`` and ``lbound(a, dim=1)``, but not
# ``lbound(a)``.
_BOUNDS = frozenset({"lbound", "ubound"})

# The constructs that give associate names, each with the statement that gives
# them.
_OPENINGS = {
    "Associate_Construct": "Associate_Stmt",
    "Select_Type_Construct": "Select_Type_Stmt",
}


class AssociationRecord(TypedDict, total=False):
    """
    One ASSOCIATE construct in a loop of a selected routine: the ``names``
    written out, or the ``reason`` it stays.
    """

    routine: str
    line: int
    names: list[str]
    reason: str


def expand_associations(
    text: str, routines: RoutinePatterns, sources: Sequence[str] = ()
) -> tuple[str, list[AssociationRecord]]:
    """
    Write out the ASSOCIATE constructs in the loops of the selected routines of
    one source.

    ``routines`` are ``module::name`` values or globs, as in a selection.
    ``sources`` are the texts of the project's other sources, which a
    selector's names may come from through USE statements.
    Returns the new text and one record per construct looked at, with the
    line it stood at in the text as given. One construct is written out at a
    time, and the text parsed again: a construct inside another is looked at
    with the names of the outer one written out.
    """
    selected = Selected.make(routines)
    if "associate" not in text.lower() or not selected.may_hold(text):
        return text, []

    records: list[AssociationRecord] = []

    # The constructs that stay, each by its routine key and its line in the
    # text as given.
    kept: set[tuple[str, int]] = set()

    # Writing a construct out changes no declaration: the modules are read from
    # the text as given.
    modules = Modules.read(text, sources)

    # The line of the text as given that each line of the text stands for.
    given = list(range(1, len(text.splitlines()) + 1))
    while True:
        lines = text.splitlines(keepends=True)
        written = None
        for routine in selected.select_from(parse_fortran(text)):
            for construct, reason in _walk_constructs(
                routine.node, lines, routine, modules, in_loops_only=True
            ):
                line = given[read_line_span(construct)[0] - 1]
                if (routine.qualified, line) in kept:
                    continue

                if reason is not None:
                    kept.add((routine.qualified, line))
                    records.append(
                        {
                            "routine": routine.qualified,
                            "line": line,
                            "reason": reason,
                        }
                    )
                    continue

                written = construct
                records.append(
                    {
                        "routine": routine.qualified,
                        "line": line,
                        "names": list_associate_names(construct),
                    }
                )
                break

            if written is not None:
                break

        if written is None:
            return text, records

        first, last = read_line_span(written)
        text = "".join(
            apply_edits(lines, [Edit(first, last, _write_out(written, lines))])
        )

        # The lines that are left of the construct are those of its body.
        body_first, body_last = _read_body_span(written)
        given = [
            *given[: first - 1],
            *given[body_first - 1 : body_last],
            *given[last:],
        ]


def _walk_constructs(
    top: Base,
    lines: Sequence[str],
    routine: Routine,
    modules: Modules,
    in_loops_only: bool,
) -> Iterator[tuple[Base, str | None]]:
    """
    Walk the ASSOCIATE constructs in ``top``, the outer first.

    ``top`` is a part of ``routine``, whose source has ``lines``.
    Each construct comes with the reason it stays, which is None where it may
    be written out. Its selectors read the names of the routine that holds it
    (see ``_find_routine``), which may come from ``modules``. With
    ``in_loops_only``, only the constructs in the body of a loop below
    ``top`` are given.
    """
    # The scopes of each routine that holds a construct, by its node.
    scopes: dict[int, Scopes] = {}
    for construct in walk(top, Associate_Construct):
        if not in_loops_only or is_inside(construct, {LOOP}, top):
            holder = _find_routine(construct, routine)
            if id(holder.node) not in scopes:
                scopes[id(holder.node)] = Scopes(holder, Names(holder, modules))
            yield (
                construct,
                _find_reason_to_keep(construct, scopes[id(holder.node)], lines),
            )


def _find_routine(construct: Base, routine: Routine) -> Routine:
    """
    Find the routine that holds a construct of ``routine``.

    It is ``routine`` itself, or an internal routine of it that holds the
    construct: there the names of the internal routine hide those of
    ``routine``.
    """
    for above in walk_ancestors(construct):
        if above is routine.node:
            break

        if kind_of(above) in {"Subroutine_Subprogram", "Function_Subprogram"}:
            return routine.read_internal(above)
    return routine


def write_out_association(
    top: Base, lines: Sequence[str], routine: Routine, modules: Modules
) -> Edit | None:
    """
    Make the edit that writes out the first ASSOCIATE construct in ``top`` that
    may be written out.

    ``top`` is a part of ``routine``, whose names may come from ``modules``.
    Returns None where ``top`` holds no such construct.
    """
    construct = next(
        (
            construct
            for construct, reason in _walk_constructs(
                top, lines, routine, modules, in_loops_only=False
            )
            if reason is None
        ),
        None,
    )
    return (
        None
        if construct is None
        else Edit(*read_line_span(construct), _write_out(construct, lines))
    )


def _list_associations(construct: Base) -> list[tuple[Base, Base]]:
    """
    List the ``(associate name, selector)`` pairs of an ASSOCIATE or a SELECT
    TYPE construct.

    For ``associate(p => points(j), w => a(j))`` these are ``(p, points(j))``
    and ``(w, a(j))``. ``select type (shape)`` gives the name of its selector
    anew: its pair is ``(shape, shape)``.
    """
    return _pair_associations(_read_opening(construct))


def _pair_associations(opening: Base) -> list[tuple[Base, Base]]:
    """
    List the ``(associate name, selector)`` pairs of an ASSOCIATE or a SELECT
    TYPE statement, as ``_list_associations`` does for its construct.
    """
    if kind_of(opening) == "Select_Type_Stmt":
        name, selector = opening.items
        return [(selector if name is None else name, selector)]
    return [
        (item.items[0], item.items[2])
        for item in list_children(opening.items[1])
    ]


def list_associate_names(construct: Base) -> list[str]:
    """
    List the lower-case associate names of a construct: ``p`` and ``w`` for
    ``associate(p => points(j), w => a(j))``.
    """
    return [str(name).lower() for name, _ in _list_associations(construct)]


def _read_opening(construct: Base) -> Base:
    """
    Read the ASSOCIATE or SELECT TYPE statement of a construct.

    It need not be the first node: comments before it belong to the construct
    too.
    """
    return require_part(construct, _OPENINGS[kind_of(construct)])


def _find_reason_to_keep(
    construct: Base, scopes: Scopes, lines: Sequence[str]
) -> str | None:
    """
    Find the reason a construct stays as it is.

    ``scopes`` are those of the routine that holds the construct, and
    ``lines`` those of its source. Returns None where the construct's
    associate names may be written out.
    """
    subscripted: set[str] = set()
    bases: set[str] = set()
    for name, selector in _list_associations(construct):
        if _may_call_function(selector, construct, scopes):
            return f"the selector of {name} may call a function: {collapse_blanks(selector)}"

        if not scopes.is_variable(selector, construct):
            return f"the selector of {name} is no variable with scalar subscripts: {collapse_blanks(selector)}"

        subscripted.update(
            read
            for subscripts in walk(selector)
            if kind_of(subscripts) == "Section_Subscript_List"
            for read in list_names_in(subscripts)
        )
        bases.add(_read_base(selector))

    # The statements of an included file are not read here.
    if any(
        kind_of(node) == "Include_Stmt" for node in walk(_list_body(construct))
    ):
        return "the construct includes a file"

    # What a statement changes through an associate name, it changes in the
    # variable the selector starts from.
    # A function may change what a reference to it names, as a call does, but
    # for the variables of the loops around the construct.
    counting = _list_loop_variables(construct, scopes.routine.node)
    for statement in _list_body(construct):
        changes = _list_changes(statement, scopes)
        unknown = changes.describe_unknown_groups()
        if unknown is not None:
            return f"the construct {unknown}"

        changed = (
            changes.objects
            | {
                scopes.resolve(name, at, construct)
                for name, at in changes.named
            }
            | {
                scopes.resolve(name, node, construct)
                for node in walk(statement)
                if calls_function(node, node, scopes)
                for name in list_names_in(node)
                if name not in counting
            }
        )
        if changed & subscripted:
            return f"the construct changes {', '.join(sorted(changed & subscripted))}, which a selector's subscripts read"

        moved = {
            name
            for item in walk(statement, _REASSOCIATING)
            for name in _collect_changed_names(item)
        } & bases
        if moved:
            return (
                f"the construct gives {', '.join(sorted(moved))} other storage"
            )

    # Something besides the construct's statements may change a name that a
    # subscript reads (see ``Scopes.find_reach``).
    # A call may also give a pointer that a selector goes through another
    # target, where the associate name stands for the first one.
    reach = {name: scopes.find_reach(name, construct) for name in subscripted}
    through_pointers = sorted(
        str(name).lower()
        for name, selector in _list_associations(construct)
        if scopes.may_go_through_pointer(read_path(selector) or [], construct)
    )
    calls = (Reach.CALLS in reach.values() or bool(through_pointers)) and (
        scopes.may_call(construct)
    )
    reached = sorted(
        name
        for name, found in reach.items()
        if found is Reach.ANYTHING or (found is Reach.CALLS and calls)
    )
    if reached:
        return f"a call or another name may change {', '.join(reached)}, which a selector's subscripts read"

    if through_pointers and calls:
        return f"the selector of {', '.join(through_pointers)} goes through a pointer, which a call may point elsewhere"

    if through_pointers and _may_repoint(construct, scopes):
        return f"the selector of {', '.join(through_pointers)} goes through a pointer, which the construct may point elsewhere"

    # Written where an inner scope gives names anew, a selector would read the
    # names that the scope hides.
    # A use of an associate name that it hides is a use of the inner one.
    for inner in _list_inner_scopes(construct, scopes):
        used = set(list_names_in(inner.region))
        for name, selector in _list_associations(construct):
            hidden = inner.names & set(list_names_in(selector))
            if hidden and str(name).lower() in used - inner.names:
                return f"the selector of {name} reads {', '.join(sorted(hidden))}, which an inner scope hides"

        # Only the names of an inner ASSOCIATE construct stay where the outer
        # ones are written out (see ``_map_inner_names``).
        reused = inner.names & set(list_associate_names(construct))
        if reused and kind_of(inner.node) != "Associate_Construct":
            return f"an inner scope hides {', '.join(sorted(reused))}"

    if _shares_associate_lines(construct, lines):
        return "another statement shares a line with an ASSOCIATE or END ASSOCIATE statement"

    return None


def _may_repoint(construct: Base, scopes: Scopes) -> bool:
    """
    Tell whether a statement in the body of a construct may give a pointer
    another target.

    A statement of ``_REASSOCIATING`` may, whatever it names: ``hp%q => t``
    gives ``h%q`` another target where ``hp`` points to ``h``.
    So may an assignment to an object that may hold a pointer, which copies it
    (see ``Scopes.may_hold_pointer``).
    """
    return any(
        isinstance(node, _REASSOCIATING)
        or (
            isinstance(node, Assignment_Stmt)
            and scopes.may_hold_pointer(get_assignment_target(node), node)
        )
        for node in walk(_list_body(construct))
    )


def _shares_associate_lines(construct: Base, lines: Sequence[str]) -> bool:
    """
    Tell whether another statement shares a line with the ASSOCIATE or END
    ASSOCIATE statement of a construct, or of an ASSOCIATE construct inside
    it.

    The construct is written out by whole lines: ``_write_out`` leaves out
    the lines of its own two statements, and tells the body of an inner
    construct by the lines between the inner one's (see
    ``_map_inner_names``).
    """
    return any(
        shares_lines(lines[first - 1 : last])
        for checked in (
            construct,
            *walk(_list_body(construct), Associate_Construct),
        )
        for first, last in (
            read_line_span(_read_opening(checked)),
            read_line_span(checked.content[-1]),
        )
    )


class _InnerScope(NamedTuple):
    """
    A scope inside a construct's body that gives names anew, which hide the
    names of the routine and of the construct there.
    """

    # The construct or the index that gives the names (see
    # ``_list_inner_scopes``).
    node: Base

    # The names it gives, in lower case.
    names: set[str]

    # Where they hide the outer ones: the body of an ASSOCIATE or SELECT TYPE
    # construct, else all of ``node``.
    region: Sequence[Base]


def _list_inner_scopes(
    construct: Base, scopes: Scopes
) -> Iterator[_InnerScope]:
    """
    List the scopes inside a construct's body that give names anew.

    They are:
    - the ASSOCIATE and SELECT TYPE constructs, which give associate names;
    - the BLOCK constructs, which declare names of their own or bring them by
      USE statements;
    - each DO CONCURRENT, FORALL and implied DO of an array constructor, whose
      indices are variables of its own: ``k`` in ``[(a(k), k = 1, n)]``.

    Of the names that a BLOCK construct gives, only the construct's associate
    names and the names its selectors read are listed.
    """
    asked = {
        *list_associate_names(construct),
        *(
            name
            for _name, selector in _list_associations(construct)
            for name in list_names_in(selector)
        ),
    }
    for node in walk(_list_body(construct)):
        kind = kind_of(node)
        if kind in _OPENINGS:
            yield _InnerScope(
                node, set(list_associate_names(node)), _list_body(node)
            )
        elif kind == "Block_Construct":
            yield _InnerScope(
                node,
                {name for name in asked if scopes.gives_anew(node, name)},
                [node],
            )
        elif kind == "Forall_Header":
            # The indices are variables of the construct, or of the FORALL
            # statement, that the header begins.
            indexed = next(
                above
                for above in walk_ancestors(node)
                if kind_of(above) == "Forall_Stmt"
                or kind_of(above).endswith("_Construct")
            )
            yield _InnerScope(
                indexed,
                _list_indices(node),
                [indexed],
            )
        elif kind == "Ac_Implied_Do":
            control = require_part(node, "Ac_Implied_Do_Control")
            yield _InnerScope(node, {_read_counted_name(control)}, [node])


def _list_loop_variables(construct: Base, routine: Base) -> set[str]:
    """
    List the variables that the DO loops around a construct in ``routine``
    count with, which nothing may change while the loops run.
    """
    found: set[str] = set()
    for outer in walk_ancestors(construct):
        if outer is routine:
            break

        opening = find_part(outer, "Nonlabel_Do_Stmt") or find_part(
            outer, "Label_Do_Stmt"
        )
        if kind_of(outer).endswith("Do_Construct") and opening is not None:
            found |= _collect_changed_names(opening)
    return found


def _list_indices(node: Base) -> set[str]:
    """
    List the lower-case indices of the DO CONCURRENT and FORALL headers in
    ``node``: ``m`` and ``k`` for ``forall (m = 1:n, k = 1:n)``.
    """
    return {
        _read_counted_name(index) for index in walk(node, Forall_Triplet_Spec)
    }


def _read_counted_name(control: Base) -> str:
    """
    Read the lower-case name that an index or an implied DO counts with.

    It is ``m`` for the index ``m = 1:n`` of a DO CONCURRENT or a FORALL, and
    for the control ``m = 1, n`` of an implied DO.
    """
    return str(get_counted_variable(control)).lower()


def _may_call_function(selector: Base, construct: Base, scopes: Scopes) -> bool:
    """
    Tell whether a construct's selector may call a function: whether a node
    of it does (see ``calls_function``).
    """
    return any(
        calls_function(node, construct, scopes) for node in walk(selector)
    )


def calls_function(node: Base, at: Base, scopes: Scopes) -> bool:
    """
    Tell whether a node may call a function, its names looked up from the
    scopes around ``at``.

    It may where it is a node of ``ALWAYS_CALLING``, a reference with subscripts
    whose name is no array, or the name of an intrinsic function that a scope
    gives a routine. ``points(idx(j))%x(2)`` calls none where ``points`` and
    the component ``x`` of its type are arrays (see ``Scopes.is_array``), and
    ``idx(j)`` none where ``idx`` is.
    """
    kind = kind_of(node)
    if kind in ALWAYS_CALLING:
        return True

    # The parser takes a reference for one to an intrinsic function by its name
    # alone.
    # A scope that names it makes it a routine of its own, or an array.
    if kind == "Intrinsic_Function_Reference":
        found = scopes.find(get_reference_name(node), at)
        return isinstance(found, Named) and not found.is_array

    # The parts of a path of components are looked at with the path.
    if kind == "Data_Ref" or (
        kind == "Part_Ref" and find_parent_of_kind(node, "Data_Ref") is None
    ):
        path = read_path(node)
        return path is None or not all(
            scopes.is_array(path[: place + 1], at)
            for place, part in enumerate(list_path_parts(node))
            if kind_of(part) == "Part_Ref"
        )
    return False


@dataclass(frozen=True)
class Scopes:
    """
    The scopes that the names in a routine's statements come from.

    From the statement outward, they are the ASSOCIATE, SELECT TYPE and BLOCK
    constructs around it, then the routine that holds it, its hosts and the
    modules that these use. The innermost scope that names a name decides
    what it is (see ``Names.find_named``).
    """

    # The routine whose statements are being analyzed.
    routine: Routine

    # What the names of the routine stand for.
    names: Names

    def is_array(self, path: Sequence[str], at: Base) -> bool:
        """
        Tell whether what a path of names selects at ``at`` is an array.

        The path is ``["points"]`` for ``points(j)`` and ``["points", "x"]``
        for ``points(j)%x(2)``.
        ``at`` is the construct whose selector holds the path, or a node of a
        construct's body: its names are those of the scopes around it.
        An associate name is no function: with subscripts it is an element.
        """
        selected = self._find_selected(path, at)
        return isinstance(selected, _Associated) or (
            selected is not None and selected.is_array
        )

    def is_variable(self, selector: Base, construct: Base) -> bool:
        """
        Tell whether a selector of ``construct`` is a variable whose
        subscripts are scalars.

        It is a name, an element, or a path of components through elements:
        each part but the last selects a scalar (see ``selects_scalar``). So
        ``a``, ``points(j)`` and ``points(j)%x(2)`` are variables, and
        ``a(1:n)``, ``a(idx)`` for an **Index array** ``idx``, the **Element
        field** ``points%x``, and ``a + 1`` are none.
        """
        kind = kind_of(selector)
        if kind == "Name":
            return True

        path = read_path(selector)
        if kind not in {"Part_Ref", "Data_Ref"} or path is None:
            return False

        parts = list_path_parts(selector)
        last = parts[-1]
        return self.selects_scalar(selector, construct, len(parts) - 1) and (
            kind_of(last) != "Part_Ref"
            or self.is_element(path, list_subscripts(last), construct)
        )

    def is_element(
        self, path: Sequence[str], subscripts: Sequence[Base], at: Base
    ) -> bool:
        """
        Tell whether what a path of names at ``at`` selects, with
        ``subscripts``, is an element: an array at scalar subscripts.

        The path is that of ``is_array``.
        """
        return self.is_array(path, at) and all(
            self.is_scalar(subscript, at) for subscript in subscripts
        )

    def is_scalar(self, expression: Base, at: Base) -> bool:
        """
        Tell whether an expression is a scalar, its names looked up from the
        scopes around ``at``.

        It is a literal constant, a name or a path that selects a scalar (see
        ``selects_scalar``), or an operation or an intrinsic function of
        scalars (see ``_is_scalar_intrinsic``). For an array ``idx``,
        ``idx(1) + 1`` and ``max(j, 1)`` are scalars, and ``idx``, ``idx + 1``
        and ``idx(1:2)`` are none.
        """
        kind = kind_of(expression)
        if kind.endswith("Literal_Constant"):
            return True
        if kind in {"Name", "Part_Ref", "Data_Ref"}:
            return self.selects_scalar(expression, at)
        if kind == "Intrinsic_Function_Reference":
            return self._is_scalar_intrinsic(expression, at)
        if kind in ELEMENTWISE_OPERATIONS:
            return all(
                self.is_scalar(item, at)
                for item in expression.items
                if isinstance(item, Base)
            )
        return False

    def _is_scalar_intrinsic(self, reference: Base, at: Base) -> bool:
        """
        Tell whether a reference that the parser takes for one to an intrinsic
        function at ``at`` is a scalar.

        A scope that names the function makes it an array, whose element at
        scalar subscripts is a scalar, or a routine, which
        ``calls_function`` tells.
        Of the intrinsic functions, those of ``_INQUIRIES``, ``_REDUCTIONS``,
        ``_BOUNDS`` and ``_ELEMENTAL_INTRINSICS`` give a scalar as their
        comments say.
        """
        name = get_reference_name(reference)
        arguments = list_actual_arguments(reference)
        if self.find(name, at) is not None:
            return self.is_element([name], arguments, at)

        if name in _INQUIRIES:
            return True
        if name in _REDUCTIONS:
            return len(arguments) == 1
        if name in _BOUNDS:
            keywords = map(get_keyword_argument, arguments)
            return any(
                keyword.name == "dim" if keyword else place == 1
                for place, keyword in enumerate(keywords)
            )
        return name in _ELEMENTAL_INTRINSICS and all(
            self.is_scalar(get_actual_value(argument), at)
            for argument in arguments
        )

    def selects_scalar(
        self, reference: Base, at: Base, leading: int | None = None
    ) -> bool:
        """
        Tell whether a name, an element or a path of components at ``at``
        selects a scalar.

        Given ``leading``, only so many parts from the start count:
        ``points(j)`` of ``points(j)%x`` for 1.

        Each part with subscripts is an element of an array at scalar
        subscripts, and each other part is no array:
        ``j``, ``idx(1)`` and ``points(j)%i`` select scalars where ``j`` and
        the component ``i`` are scalars, and the **Element field**
        ``points%i`` selects none.
        A name whose type the sources do not show selects none, and an
        associate name selects a scalar where its selector is one.
        """
        path = read_path(reference)
        if path is None:
            return False

        for place, part in enumerate(list_path_parts(reference)[:leading]):
            selected = self._find_selected(path[: place + 1], at)
            if kind_of(part) == "Part_Ref":
                if not self.is_element(
                    path[: place + 1], list_subscripts(part), at
                ):
                    return False
            elif isinstance(selected, _Associated):
                if not self.is_scalar(selected.selector, selected.construct):
                    return False
            elif (
                selected is None
                or selected.is_array
                or selected.type_spec is None
            ):
                return False
        return True

    def find_selected_declaration(
        self, path: Sequence[str], at: Base
    ) -> Declaration | None:
        """Find the declaration of a component through its visible variable."""
        selected = self._find_selected(path, at)
        if isinstance(selected, Named) and selected.located is not None:
            return selected.located.declaration
        return None

    def has_fixed_binding(self, receiver: Base, name: str, at: Base) -> bool:
        """Tell whether the object at a type-bound call fixes its binding."""
        path = read_path(receiver)
        if path is None:
            return False
        selected = self._find_selected(path, at)
        return (
            isinstance(selected, Named)
            and selected.located is not None
            and self.names.has_fixed_binding(selected.located, name)
        )

    def _find_selected(
        self, path: Sequence[str], at: Base
    ) -> _Associated | Named | None:
        """
        Find what a path of names at ``at`` selects: an associate name alone,
        or what the scopes and the types make the last part (see
        ``Names.find_component_of``).

        The path is that of ``is_array``.
        Returns None where the sources do not show it.
        """
        found = self.find(path[0], at)
        if isinstance(found, _Associated) and len(path) == 1:
            return found

        start = self._follow(found, path[1:])
        if start is None or start.named is None:
            return None
        return self.names.find_component_of(start.named, start.components)

    def may_go_through_pointer(self, path: Sequence[str], at: Base) -> bool:
        """
        Tell whether a part of a path of names at ``at`` may be a pointer.

        The path is that of ``is_array``; a part may be one as
        ``_may_be_pointer`` tells.
        """
        return any(
            self._may_be_pointer(path[:end], at)
            for end in range(1, len(path) + 1)
        )

    def _may_be_pointer(self, path: Sequence[str], at: Base) -> bool:
        """
        Tell whether the last part of a path of names may be a pointer.

        It may as ``Names.may_be_pointer`` tells, and where no scope names what
        the path starts from.

        An associate name is none: it stands for what its selector selected
        where its construct began.
        """
        found = self.find(path[0], at)
        if isinstance(found, _Associated) and len(path) == 1:
            return False

        start = self._follow(found, path[1:])
        if start is None:
            return False

        return start.named is None or self.names.may_be_pointer(
            start.named, start.components
        )

    def may_hold_pointer(self, reference: Base, at: Base) -> bool:
        """
        Tell whether what a reference at ``at`` selects may hold a pointer.

        It may as ``Names.may_hold_pointer`` tells, and where no scope names
        what the reference starts from.
        """
        start = self._follow_reference(reference, at)
        return (
            start is None
            or start.named is None
            or self.names.may_hold_pointer(start.named, start.components)
        )

    def may_designate_pointer(self, reference: Base, at: Base) -> bool:
        """
        Tell whether what ``reference`` at ``at`` designates may be or go
        through a pointer, following associate names to their selectors.

        Returns True where no declaration tells what the base or a component
        along the path is.
        """
        start = self._follow_reference(reference, at)
        if start is None or start.named is None:
            return True

        return any(
            self.names.may_be_pointer(start.named, start.components[:end])
            for end in range(len(start.components) + 1)
        )

    def may_go_through_pointer_to(self, reference: Base, at: Base) -> bool:
        """
        Tell whether ``reference`` at ``at`` may reach what it designates
        through a pointer, following associate names to their selectors.

        A part before the last counts, the last does not: ``holder%p`` of
        ``holder%p => x`` goes through one where ``holder`` is a pointer, and
        ``p`` alone through none.
        Returns True where no declaration tells what the base or a component
        along the path is.
        """
        # The parser reads the object of ``holder%p => x`` as a pointer
        # component of the variable ``holder``: a pointer may designate all
        # of that variable.
        if kind_of(reference) == "Data_Pointer_Object":
            holder = list_reference_parts(reference)[0]
            return self.may_designate_pointer(holder, at)

        start = self._follow_reference(reference, at)
        if start is None or start.named is None:
            return True

        return any(
            self.names.may_be_pointer(start.named, start.components[:end])
            for end in range(len(start.components))
        )

    def may_designate_target(self, reference: Base, at: Base) -> bool:
        """
        Tell whether what ``reference`` at ``at`` designates may be a target,
        following associate names to their selectors.
        """
        start = self._follow_reference(reference, at)
        return (
            start is None
            or start.named is None
            or self.names.may_be_target(start.named, start.components)
        )

    def read_variable_path(self, reference: Base, at: Base) -> list[str] | None:
        """Read a designator path, including arrays parsed as intrinsics."""
        base = unwrap_substring(reference)
        if kind_of(base) == "Intrinsic_Function_Reference":
            path = [get_reference_name(base)]
            return path if self.is_array(path, at) else None

        return read_path(base)

    def _follow_reference(self, reference: Base, at: Base) -> _Start | None:
        """
        Follow a designator reference at ``at`` through any associate names.

        Unwraps a character substring to its base reference.
        """
        path = self.read_variable_path(reference, at)
        if path is None:
            return None

        return self._follow(self.find(path[0], at), path[1:])

    def _follow(
        self, found: _Associated | Named | None, components: Sequence[str]
    ) -> _Start | None:
        """
        Follow what ``find`` found for the first name of a path to the variable
        that the path starts from.

        The components of an associate name are those of what it stands for:
        under ``associate(p => points(j)%at)``, ``p%x`` starts from ``points``
        and selects ``["at", "x"]`` of it.
        Returns None where a selector on the way is no path of names (see
        ``read_path``).
        """
        while isinstance(found, _Associated):
            selected = self.read_variable_path(found.selector, found.construct)
            if selected is None:
                return None

            components = [*selected[1:], *components]
            found = self.find(selected[0], found.construct)
        return _Start(found, components)

    def find(self, name: str, at: Base) -> _Associated | Named | None:
        """
        Find what the innermost scope around ``at`` that names ``name`` makes
        it.

        That is an associate name, or what a BLOCK construct or the routine
        makes it (see ``is_array``).

        Returns None where no scope names the name.
        """
        found = self._find_around(name, at)
        return found if found is not None else self.names.find_named(name)

    def find_reference(
        self, name: str, at: Base, within: Base | None = None
    ) -> Change | Base:
        """
        Follow associate names to a variable or a selector expression.

        With ``within``, stop at names given outside that construct.
        """
        while isinstance(
            found := self._find_construct_naming(name, at), _Associated
        ):
            if within is not None and not _stands_in(found.construct, within):
                break

            path = self.read_variable_path(found.selector, found.construct)
            if path is None or calls_function(
                found.selector, found.construct, self
            ):
                return found.selector
            name = path[0]
            at = found.construct

        return Change(name, at)

    def find_declaration(self, name: str, at: Base) -> Declared | None:
        """
        Find the declaration of a whole variable at a statement.

        Follow an associate name in the scope of its selector. An element,
        expression or SELECT TYPE needs its own type or rank analysis.
        Never fall through to a hidden declaration in those cases.
        """
        while isinstance(
            found := self._find_construct_naming(name, at), _Associated
        ):
            if (
                kind_of(found.construct) != "Associate_Construct"
                or kind_of(found.selector) != "Name"
            ):
                return None

            name = str(found.selector).lower()
            at = found.construct

        return self.names.resolver.find_visible_declaration(
            self.routine.list_scopes_at(at), name
        )

    def find_reach(self, name: str, construct: Base) -> Reach:
        """
        Find what besides the statements of ``construct`` may change ``name``
        while it runs.

        Nothing may change the variable of a loop around the construct while
        the loop runs. An associate name or a name of a BLOCK construct around
        it is taken for one that anything may change. Any other name is the
        routine's (see ``Names.find_reach``).
        """
        if name in _list_loop_variables(construct, self.routine.node):
            return Reach.NOTHING

        if self._find_around(name, construct) is not None:
            return Reach.ANYTHING
        return self.names.find_reach(name)

    def resolve(self, name: str, at: Base, construct: Base) -> str:
        """
        Resolve a name at ``at``, a node of ``construct``, to the name of the
        variable that it stands for there.

        An associate name of ``construct``, or of a construct inside it around
        ``at``, stands for the variable that its selector starts from. In

            associate(p => a(m))
              associate(c => m)
                c = c + 1

        ``c`` at the assignment resolves to ``m``, and ``p`` would resolve to
        ``a``. Any other name resolves to itself.
        """
        return self.find_standing_for(name, at, construct).name

    def find_standing_for(
        self, name: str, at: Base, within: Base | None = None
    ) -> Change:
        """
        Find the variable that ``name`` at ``at`` stands for.

        The node that comes with it is the one whose scopes say what its name
        means.

        An associate name stands for the variable that its selector starts
        from, named around its construct: in

            associate(p => a(m))
              p = 1

        ``p`` at the assignment stands for ``a`` at the ASSOCIATE construct.
        Names without a variable path stand for themselves at ``at``.
        """
        reference = self.find_reference(name, at, within)
        return reference if isinstance(reference, Change) else Change(name, at)

    def list_namelist_objects(
        self, group: str, at: Base
    ) -> frozenset[str] | None:
        """
        List the names that a READ statement at ``at`` of the namelist group
        ``group`` changes: the group's objects, by the names that the routine
        sees them by (see ``Names.list_namelist_objects``).

        An associate name is a variable, which a READ statement reads as its
        format: it changes nothing.
        Returns None where the sources do not show what ``group`` means or
        what its objects are.
        """
        around = self._find_construct_naming(group, at)
        if isinstance(around, _Associated):
            return frozenset()
        return self.names.list_namelist_objects(group, around)

    def list_namelist_variables(
        self, group: str, at: Base
    ) -> frozenset[Variable | Unknown | None]:
        """
        List the variables that a READ statement at ``at`` of the namelist
        group ``group`` changes, as ``list_namelist_objects`` finds the group
        (see ``Names.list_namelist_variables``).
        """
        around = self._find_construct_naming(group, at)
        if isinstance(around, _Associated):
            return frozenset()
        return self.names.list_namelist_variables(group, around)

    def may_call(self, construct: Base) -> bool:
        """
        Tell whether the body of ``construct`` may call a routine.

        It may by a statement of ``_CALLING_STATEMENTS`` or a reference that
        may call a function (see ``calls_function``), and where an operator,
        an assignment or a finalization may call one (see
        ``Modules.may_redefine``).
        """
        return any(
            kind_of(node) in _CALLING_STATEMENTS
            or calls_function(node, node, self)
            for node in walk(_list_body(construct))
        ) or self.names.modules.may_redefine(self.routine)

    def _find_around(self, name: str, at: Base) -> _Associated | Named | None:
        """
        Find what the innermost ASSOCIATE, SELECT TYPE or BLOCK construct
        around ``at`` that names ``name`` makes it, as ``find`` finds it.

        Returns None where none of them names the name.
        """
        found = self._find_construct_naming(name, at)
        if found is None or isinstance(found, _Associated):
            return found

        # The types of what a BLOCK construct declares are not looked up.
        named = self.names.find_named_in(found, name)
        return None if named is None else named._replace(located=None)

    def _find_construct_naming(
        self, name: str, at: Base
    ) -> _Associated | Base | None:
        """
        Find the innermost ASSOCIATE, SELECT TYPE or BLOCK construct around
        ``at`` that names ``name``: the associate name it gives, or the BLOCK
        construct.

        Returns None where none of them names the name.
        """
        below = at
        for outer in walk_ancestors(at):
            if outer is self.routine.node:
                break

            # A selector reads the names around its own construct.
            kind = kind_of(outer)
            if kind in _OPENINGS and below is not _read_opening(outer):
                selectors = {
                    str(associate_name).lower(): selector
                    for associate_name, selector in _list_associations(outer)
                }
                if name in selectors:
                    return _Associated(outer, selectors[name])
            elif kind == "Block_Construct" and self.gives_anew(outer, name):
                return outer
            below = outer
        return None

    def gives_anew(self, block: Base, name: str) -> bool:
        """
        Tell whether a BLOCK construct gives ``name`` a meaning of its own: it
        names it itself or brings it by a USE statement (see
        ``Names.find_named_in``).
        """
        return self.names.find_named_in(block, name) is not None


class _Associated(NamedTuple):
    """An associate name: the construct that gives it, and its selector."""

    construct: Base
    selector: Base


class _Start(NamedTuple):
    """
    The variable that a path of names starts from, and the components that the
    path selects of it (see ``Scopes._follow``).
    """

    # What the innermost scope that names the variable makes it.
    # None where no scope names it.
    named: Named | None

    components: Sequence[str]


def _stands_in(node: Base, construct: Base) -> bool:
    """Tell whether ``node`` is ``construct`` or stands in it."""
    return node is construct or any(
        above is construct for above in walk_ancestors(node)
    )


def _read_base(designator: Base) -> str:
    """
    Read the name of the variable a designator starts from, in lower case.

    For ``points(j)%x(2)`` that is ``points``.
    """
    if kind_of(designator) == "Data_Pointer_Object":
        # In arr(i)%p => x the holder is itself a designator.
        return _read_base(list_reference_parts(designator)[0])

    first = list_path_parts(unwrap_substring(designator))[0]
    if kind_of(first) == "Name":
        return str(first).lower()
    return get_reference_name(first)


def _collect_changed_nodes(node: Base) -> list[Base] | None:
    """
    Collect the designator nodes that a statement, or a specifier of one, may
    change.

    An assignment or pointer assignment changes its left side, and a loop that
    counts its variable, as does the control of an implied DO in an input or
    output list.
    An ALLOCATE, DEALLOCATE or NULLIFY statement changes the objects it lists,
    a WRITE statement the internal file it writes into, and an INQUIRE
    statement the variable that ``iolength=`` names.
    A specifier changes the variable it assigns: ``k`` of ``stat=k`` or
    ``iostat=k``, or of any specifier of an INQUIRE statement but those that
    say what it asks about. ``id=k`` assigns the transfer that a READ or WRITE
    statement starts, and names the one that a WAIT statement waits for.
    An input statement changes the variables it reads into: ``w(k)`` for
    ``read (buf, *) w(k)``, and none for ``read (k)``, which skips a record.
    Returns None for a statement that does not name what it changes, such as a
    CALL statement or a namelist READ.
    """
    kind = kind_of(node)
    if kind in {"Assignment_Stmt", "Pointer_Assignment_Stmt"}:
        return [get_assignment_target(node)]
    if kind in {"Nonlabel_Do_Stmt", "Label_Do_Stmt"}:
        # The variable of a loop that counts, and its bounds: no name for a loop
        # without control or a DO WHILE.
        control = node.items[-1]
        counted = (
            control.items[1] if kind_of(control) == "Loop_Control" else None
        )
        return [counted[0]] if counted else []
    if kind == "Io_Implied_Do_Control":
        return [get_counted_variable(node)]
    if kind in _OBJECTS:
        return [
            get_allocation_object(item)
            if kind_of(item) == "Allocation"
            else item
            for item in list_children(require_part(node, _OBJECTS[kind]))
        ]
    if kind == "Read_Stmt":
        # The parser reads the items of ``read *, k`` as an output list.
        items = find_part(node, "Input_Item_List") or find_part(
            node, "Output_Item_List"
        )
        if items is not None:
            return _list_read_items(items)
        return None if get_namelist_group(node) is not None else []
    if kind in {"Write_Stmt", "Inquire_Stmt"}:
        assigned = _find_assigned_unit(node)
        return [assigned] if assigned is not None else []
    if isinstance(node, _SPECIFIERS):
        keyword, value = get_specifier(node)
        assigns = (
            keyword in _ASSIGNING
            or (kind == "Inquire_Spec" and keyword not in {None, *_ASKING})
            or (kind == "Io_Control_Spec" and keyword == "ID")
        )
        return [value] if assigns else []
    return None


def _collect_changed_names(node: Base) -> set[str]:
    """
    Collect the lower-case base names of what ``_collect_changed_nodes`` says
    a statement or specifier may change.

    Of every other statement, such as a call, each name counts.
    A namelist READ changes only the objects of its group, which it does not
    name (see ``_list_changes``): none of its own names counts.
    """
    changed = _collect_changed_nodes(node)
    if changed is not None:
        return {_read_base(item) for item in changed}
    if kind_of(node) == "Read_Stmt" and get_namelist_group(node) is not None:
        return set()
    return {str(item).lower() for item in walk(node, Name)}


def _list_read_items(items: Base) -> list[Base]:
    """
    List the item nodes that an input statement reads into.

    Those in an implied DO count too: ``w(k)`` and ``n`` for ``(w(k), k = 1,
    m), n``.
    """
    item_lists = [items] + [
        node
        for node in walk(items)
        if kind_of(node) == "Io_Implied_Do_Object_List"
    ]
    return [
        item
        for item_list in item_lists
        for item in list_children(item_list)
        if kind_of(item) != "Io_Implied_Do"
    ]


def _find_assigned_unit(statement: Base) -> Base | None:
    """
    Find what a WRITE or INQUIRE statement assigns besides its specifiers:
    ``text`` for ``write(text, '(i1)') j``, ``n`` for
    ``inquire(iolength=n) a``.

    Returns None for a WRITE statement whose unit is a number or ``*``.
    """
    if kind_of(statement) == "Inquire_Stmt":
        return statement.items[1]

    unit = next(
        value
        for keyword, value in map(
            get_specifier, list_children(statement.items[0])
        )
        if keyword in {None, "UNIT"}
    )
    return unit if kind_of(unit) in {"Name", "Part_Ref", "Data_Ref"} else None


class GivenName(NamedTuple):
    """
    A name that a statement gives anew to the construct it opens, or to
    itself.
    """

    # In lower case.
    name: str

    # The name of the variable that an associate name stands for, in lower
    # case: ``a`` for ``p => a(j)``.
    # None for an index of a DO CONCURRENT or a FORALL, and for an associate
    # name of an expression that is no variable, such as ``n + 1``.
    base: str | None

    # Whether the associate name stands for the whole of ``base``, which it
    # names: ``select type (shape)`` or ``associate (mode => mode)``.
    whole: bool


def list_given_names(statement: Base) -> list[GivenName]:
    """
    List the names that a statement gives anew.

    These are ``k`` for ``do concurrent (k = 1:n)`` or ``forall (k = 1:n)``,
    and ``p`` standing for ``a`` for ``associate (p => a(j))`` or ``select
    type (p => a(j))``.
    """
    given = [GivenName(name, None, False) for name in _list_indices(statement)]
    if kind_of(statement) in _OPENINGS.values():
        for name, selector in _pair_associations(statement):
            base = (
                _read_base(selector)
                if kind_of(selector) in {"Name", "Part_Ref", "Data_Ref"}
                else None
            )
            name = str(name).lower()
            given.append(GivenName(name, base, str(selector).lower() == name))
    return given


class ChangedReference(NamedTuple):
    """A variable reference that a statement may change."""

    node: Base

    # Whether a callee receives the object and may write through any pointer
    # component it holds.
    whole_object: bool


# AST kinds of actual arguments that may pass storage, a pointer, or an object
# holding a pointer to a callee.
_PASSED_KINDS = (
    frozenset(
        {
            "Name",
            "Part_Ref",
            "Data_Ref",
            "Substring",
            "Array_Section",
            "Array_Constructor",
        }
    )
    | ALWAYS_CALLING
)


def _collect_passed_references(value: Base) -> list[ChangedReference]:
    """
    Collect references from a passed argument that may carry storage or a
    pointer (see ``_PASSED_KINDS``).

    Descends into the actual arguments of an unshadowed intrinsic function
    such as ``merge(obj, obj2, .true.)`` so pointer-holding operands are
    checked without flagging ``abs(k)``.
    """
    unwrapped = unwrap_parentheses(value)
    kind = kind_of(unwrapped)
    if kind in _PASSED_KINDS:
        return [ChangedReference(unwrapped, True)]
    if kind == "Intrinsic_Function_Reference":
        found: list[ChangedReference] = []
        for argument in list_actual_arguments(unwrapped):
            item = get_actual_value(argument)
            if isinstance(item, Base):
                found.extend(_collect_passed_references(item))
        return found
    return []


def _list_passed_references(call: Base) -> list[ChangedReference]:
    """
    List the expressions passed to a single call-like node that may carry
    storage or a pointer: any passed-object receiver of its designator, and
    each qualifying actual argument.
    """
    found: list[ChangedReference] = []
    receiver = get_call_receiver(get_designator(call))
    if receiver is not None:
        found.extend(_collect_passed_references(receiver))

    for argument in list_actual_arguments(call):
        value = get_actual_value(argument)
        if isinstance(value, Base):
            found.extend(_collect_passed_references(value))
    return found


def list_changed_references(statement: Base) -> list[ChangedReference]:
    """
    List the variable references whose values ``statement`` may change.

    For a CALL statement, lists each variable argument (unwrapping keywords)
    and any passed-object receiver.
    For an unstructured statement such as a namelist READ, lists the statement
    itself so callers treat its target as unknown.
    A statement of ``_REASSOCIATING`` gives its objects other storage and
    changes no value they share: ``q`` of ``q => other`` is left out.
    """
    found: list[ChangedReference] = []
    for item in walk(statement, _CHANGING):
        if isinstance(item, _REASSOCIATING):
            continue

        changed = _collect_changed_nodes(item)
        if changed is not None:
            found.extend(ChangedReference(ref, False) for ref in changed)
        elif kind_of(item) == "Call_Stmt":
            found.extend(_list_passed_references(item))
        else:
            found.append(ChangedReference(item, True))
    return found


def list_reassociated_objects(statement: Base) -> list[Base]:
    """
    List the objects that a statement gives other storage or another target:
    ``holder%p`` of ``holder%p => x``, and ``a`` of ``allocate (a(n))``.
    """
    return [
        node
        for item in walk(statement, _REASSOCIATING)
        for node in _collect_changed_nodes(item) or ()
    ]


class Change(NamedTuple):
    """A name that a part of a statement may change."""

    # In lower case.
    name: str

    # The part, whose scopes say what the name means: an associate name there
    # stands for its selector's variable.
    at: Base


class Changes(NamedTuple):
    """What a statement may change."""

    named: list[Change]

    # The objects of the namelist groups that the statement reads, by the
    # names that the routine sees them by.
    # The scope that declares a group names them, so no associate name stands
    # for one.
    objects: frozenset[str]

    # The namelist groups that the statement reads, whose objects the sources
    # do not show, sorted.
    unknown_groups: list[str]

    # The variables of ``objects``, also of those that the routine sees by no
    # name (see ``Names.list_namelist_variables``).
    object_variables: frozenset[Variable | Unknown | None]

    def describe_unknown_groups(self) -> str | None:
        """
        Describe the namelist groups whose objects the sources do not show:
        ``reads the namelist group grp, whose objects the sources do not
        show``.

        Returns None where there are none.
        """
        if not self.unknown_groups:
            return None
        return f"reads the namelist group {', '.join(self.unknown_groups)}, whose objects the sources do not show"


def list_changes(statement: Base, routine: Routine, names: Names) -> Changes:
    """
    List what a statement of ``routine``, whose names are ``names``, may
    change (see ``_list_changes``).
    """
    return _list_changes(statement, Scopes(routine, names))


def _list_changes(statement: Base, scopes: Scopes) -> Changes:
    """
    List what a statement, or a construct, may change.

    Each of its parts counts by the rule of ``_collect_changed_names``:
    ``mode`` for ``allocate (w(2), stat=mode)``, ``i`` for ``write (buf, *)
    (w(i), i = 1, 2)``.
    A READ statement of a namelist group changes the group's objects, which
    it does not name: ``k`` for ``read (buf, nml=grp)`` after ``namelist /grp/
    k`` (see ``Scopes.list_namelist_objects``).
    """
    named = [
        Change(name, item)
        for item in walk(statement, _CHANGING)
        for name in _collect_changed_names(item)
    ]

    # The READ statements of namelist groups.
    objects: set[str] = set()
    unknown: set[str] = set()
    variables: set[Variable | Unknown | None] = set()
    for read in walk(statement, Read_Stmt):
        group = get_namelist_group(read)
        if group is None:
            continue

        found = scopes.list_namelist_objects(group, read)
        if found is None:
            unknown.add(group)
        else:
            objects |= found
            variables |= scopes.list_namelist_variables(group, read)
    return Changes(
        named, frozenset(objects), sorted(unknown), frozenset(variables)
    )


def _write_out(construct: Base, lines: Sequence[str]) -> list[str]:
    """
    Write the lines of a construct's body with each associate name replaced by
    its selector.

    The lines of the ASSOCIATE and the END ASSOCIATE statement are left out.
    The selectors of an inner construct are written out too:

        associate(p => points(j))
          associate(p => p%x(m))
            p = 0
          end associate
        end associate

    becomes

          associate(p => points(j)%x(m))
            p = 0
          end associate

    An OpenMP directive is code (see ``editing.split_comment``): a name it
    holds is written out too, as no associate name is left for it to name.
    """
    body_first, body_last = _read_body_span(construct)

    # A selector is a variable and holds no strings.
    # Its components are written without blanks around ``%``.
    replacements = {
        str(name).lower(): re.sub(r"\s*%\s*", "%", collapse_blanks(selector))
        for name, selector in _list_associations(construct)
    }

    inner_names = _map_inner_names(construct)

    # A name of its own: not a component (after ``%``, with blanks or without),
    # nor the associate name in an inner ASSOCIATE statement (``p =>``).
    pattern = re.compile(
        r"(%\s*)?(?<![%\w])("
        + "|".join(map(re.escape, replacements))
        + r")(?!\w)(?!\s*=>)",
        re.IGNORECASE,
    )

    def replace_name(match: re.Match[str], hiding: Collection[str]) -> str:
        name = match.group(2).lower()

        # The keyword of an argument (``f(x, p = 1)``) is no use of the name.
        before, after = (
            match.string[: match.start()].rstrip(),
            match.string[match.end() :].lstrip(),
        )
        keyword = (
            before.endswith(("(", ","))
            and after.startswith("=")
            and not after.startswith("==")
        )
        return (
            match.group(0)
            if match.group(1) or keyword or name in hiding
            else replacements[name]
        )

    def write_line(number: int) -> str:
        replace = partial(replace_name, hiding=inner_names.get(number, set()))
        return change_outside_literals(
            lines[number - 1], lambda code: pattern.sub(replace, code)
        )

    return [write_line(number) for number in range(body_first, body_last + 1)]


def _read_body_span(construct: Base) -> tuple[int, int]:
    """
    Read the first and last line of a construct's body: the lines between its
    ASSOCIATE and its END ASSOCIATE statement.
    """
    return (
        read_line_span(_read_opening(construct))[1] + 1,
        read_line_span(construct.content[-1])[0] - 1,
    )


def _list_body(construct: Base) -> list[Base]:
    """
    List the statements, constructs and comments of a construct's body: those
    between its ASSOCIATE or SELECT TYPE statement and its END statement.
    """
    return construct.content[
        find_index_of(construct.content, _read_opening(construct)) + 1 : -1
    ]


def _map_inner_names(construct: Base) -> dict[int, set[str]]:
    """
    Map each line in the body of a construct inside ``construct`` to the
    associate names of the inner constructs whose bodies hold it.

    In

        associate(p => points(j))
          associate(p => p%x(m), w => a(j))
            p = w
          end associate
        end associate

    the line of ``p = w`` maps to ``{"p", "w"}``, and the line of the inner
    ASSOCIATE statement to nothing: its selectors read the outer ``p``.
    """
    names: dict[int, set[str]] = {}
    for inner in walk(_list_body(construct), Associate_Construct):
        first, last = _read_body_span(inner)
        hiding = list_associate_names(inner)
        for line in range(first, last + 1):
            names.setdefault(line, set()).update(hiding)
    return names
