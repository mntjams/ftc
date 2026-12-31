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
target, could point that pointer elsewhere (see ``_may_repoint``). A name with
subscripts in a selector is an element only where the innermost scope that
names it, in this source or in the project's others, makes it an array (see
``Scopes``) and each of its subscripts is a scalar that the scopes show (see
``Scopes.is_scalar``): a whole **Index array** ``idx`` makes ``a(idx)`` a
section. Any other name may be a function, which each use of the associate name
would call again, and so may the name of an intrinsic function where a scope
names it. A construct with another selector (a section, an expression, a name
that may be a function) stays as it is, and evaluates its selector once, where
it begins. The routines that the selected ones call get the same rewrite of
every construct, in a loop or not (``write_out_association``, see
``compiler.resident.helpers``).

In the body of an inner ASSOCIATE construct, its associate names hide the
outer ones of the same name: such a name there stands for the inner
construct's variable and stays. A construct stays as it is where another
scope inside it hides one of its associate names: a SELECT TYPE or BLOCK
construct, or an index of a DO CONCURRENT, FORALL or implied DO in an
array constructor. It stays too where an inner scope hides a name that a
selector reads, and uses that selector's associate name. Continued names can
also prevent text substitution.

A construct is written out by whole lines. It stays as it is where another
statement shares a line with its ASSOCIATE or END ASSOCIATE statement, or
with those of an ASSOCIATE construct inside it.

The names that a statement may change are read here for the change summaries
too (``list_changed_names``), and which names a statement gives anew and which
nodes may call a function for **Specialization** (``list_given_names``,
``calls_function``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Assignment_Stmt,
    Associate_Construct,
    Call_Stmt,
    Exit_Stmt,
    Forall_Triplet_Spec,
    Name,
    Read_Stmt,
)
from fparser.two.utils import Base, walk

from compiler.frontend.changed_references import (
    list_changed_references,
    list_reassociated_objects,
)
from compiler.frontend.resolver import Declared, Unknown
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    Association,
    find_index_of,
    find_parent_of_kind,
    find_part,
    get_actual_value,
    get_assignment_target,
    get_association_header,
    get_construct_name,
    get_counted_variable,
    get_keyword_argument,
    get_left_construct_name,
    get_namelist_group,
    get_reference_name,
    is_inside,
    kind_of,
    list_actual_arguments,
    list_associations,
    list_children,
    list_reference_parts,
    parse_fortran,
    read_base_name,
    read_index_scope,
    unwrap_parentheses,
    unwrap_substring,
    walk_ancestors,
    walk_parent_pairs,
    walk_variable_names,
)
from compiler.source_analysis.editing import (
    Edit,
    apply_edits,
    change_outside_literals,
    mask_source,
    shares_lines,
)
from compiler.source_analysis.names import (
    ALWAYS_CALLING,
    ELEMENTAL,
    ELEMENTWISE_OPERATIONS,
    Modules,
    Named,
    Names,
    Reach,
    Variable,
    VisibleNames,
    list_path_parts,
    list_subscripts,
    read_path,
)
from compiler.source_analysis.routines import (
    LOOP,
    Declaration,
    Routine,
    RoutinePatterns,
    Selected,
    collapse_blanks,
    list_names_in,
    normalize,
    read_line_span,
)

# The statements that may call a routine: a CALL statement, and an input or
# output statement, which may call one that a derived type gives for its input
# or output.
_CALLING_STATEMENTS = frozenset(
    {"Call_Stmt", "Read_Stmt", "Write_Stmt", "Print_Stmt"}
)

# The elemental intrinsic functions, which give a scalar where each argument
# is one: ``max(i, 1)``.
ELEMENTAL_INTRINSICS = ELEMENTAL | {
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

# Reductions eligible for writing out an ASSOCIATE selector when their
# only argument is the array.
SELECTOR_REDUCTIONS = frozenset(
    {"sum", "product", "minval", "maxval", "count", "any", "all"}
)

# The intrinsic functions that give the scalar bound of one dimension where
# they are given it: ``lbound(a, 1)`` and ``lbound(a, dim=1)``, but not
# ``lbound(a)``.
BOUND_INTRINSICS = frozenset({"lbound", "ubound"})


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
        replacement = _write_out(written, lines)
        edit = Edit.replace_with_origins(first, last, replacement.items())
        text = "".join(apply_edits(lines, [edit]))

        # Keep the original line of each body statement and branch target.
        given[first - 1 : last] = [given[number - 1] for number in replacement]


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
        else Edit.replace_with_origins(
            *read_line_span(construct), _write_out(construct, lines).items()
        )
    )


def _list_construct_associations(construct: Base) -> list[Association]:
    """
    List the ``(associate name, selector)`` pairs of an ASSOCIATE or a SELECT
    TYPE construct.

    For ``associate(p => points(j), w => a(j))`` these are ``(p, points(j))``
    and ``(w, a(j))``. ``select type (shape)`` gives the name of its selector
    anew: its pair is ``(shape, shape)``.
    """
    return list_associations(get_association_header(construct))


def list_associate_names(construct: Base) -> list[str]:
    """
    List the lower-case associate names of a construct: ``p`` and ``w`` for
    ``associate(p => points(j), w => a(j))``.
    """
    return [
        str(name).lower() for name, _ in _list_construct_associations(construct)
    ]


def _find_reason_to_keep(
    construct: Base, scopes: Scopes, lines: Sequence[str]
) -> str | None:
    """
    Find the reason a construct stays as it is.

    ``scopes`` are those of the routine that holds the construct, and
    ``lines`` those of its source. Returns None where the construct's
    associate names may be written out.
    """
    given = get_construct_name(get_association_header(construct))
    if given is not None and any(
        get_left_construct_name(leave) == given.lower()
        for leave in walk(construct, Exit_Stmt)
    ):
        return "an EXIT leaves the construct"

    associations = _list_construct_associations(construct)
    subscripted: set[str] = set()
    bases: set[str] = set()
    for name, selector in associations:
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
        bases.add(read_base_name(selector))

    aliases = {str(item.name).lower() for item in associations}
    first, last = _read_body_span(construct)
    code = mask_source("".join(lines[first - 1 : last])).lower()
    if "&" in code and not _can_replace_aliases(construct, aliases, code):
        return "substitution could change a keyword or a continued name"

    # What a statement changes through an associate name, it changes in the
    # variable the selector starts from.
    # A function may change what a reference to it names, as a call does, but
    # for the variables of the loops around the construct.
    counting = _list_loop_variables(construct, scopes.routine.node)
    for statement in _list_body(construct):
        changes = list_changed_names(statement, scopes)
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
            read_base_name(node)
            for node in list_reassociated_objects(statement)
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
        for name, selector in associations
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
        for name, selector in associations:
            hidden = inner.names & set(list_names_in(selector))
            if hidden and str(name).lower() in used - inner.names:
                return f"the selector of {name} reads {', '.join(sorted(hidden))}, which an inner scope hides"

        # Only the names of an inner ASSOCIATE construct stay where the outer
        # ones are written out (see ``_map_inner_names``).
        reused = inner.names & aliases
        if reused and kind_of(inner.node) != "Associate_Construct":
            return f"an inner scope hides {', '.join(sorted(reused))}"

    if _shares_associate_lines(construct, lines):
        return "another statement shares a line with an ASSOCIATE or END ASSOCIATE statement"

    return None


def _compile_alias_pattern(aliases: Collection[str]) -> re.Pattern[str]:
    """Match possible uses of associate names on one source line."""
    # Capture a percent sign separated from the name by blanks
    # and skip the names introduced by an inner ASSOCIATE (``p =>``).
    return re.compile(
        r"(%\s*)?(?<![%\w])("
        + "|".join(map(re.escape, aliases))
        + r")(?!\w)(?!\s*=>)",
        re.IGNORECASE,
    )


def _is_alias_reference(match: re.Match[str]) -> bool:
    """Tell whether the matched name can refer to an associate."""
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
    return not match.group(1) and not keyword


def _can_replace_aliases(construct: Base, aliases: set[str], code: str) -> bool:
    """
    Compare substitution candidates with the variable names in the body.

    A keyword can look like an alias on the page, as in DO when the
    association is do => v. With a name split across lines, replacing
    only a fragment can silently bind a different array.
    """
    # The parser omits directives and comments from variable references.
    code = re.sub(r"![^\n]*", "", code)
    for word in re.findall(r"\w+(?:&\s*&\w+)+", code):
        parts = re.split(r"&\s*&", word)
        if not aliases.isdisjoint(parts) or "".join(parts) in aliases:
            return False

    pattern = _compile_alias_pattern(aliases)
    words = Counter(
        match.group(2)
        for line in code.splitlines()
        for match in pattern.finditer(line)
        if _is_alias_reference(match)
    )

    # A continuation can separate a component from its percent sign
    # or a keyword from the opening parenthesis of an argument list.
    names = Counter(
        str(item).lower()
        for item in walk_variable_names(_list_body(construct))
        if str(item).lower() in aliases
    )
    return words == names


def _may_repoint(construct: Base, scopes: Scopes) -> bool:
    """
    Tell whether a statement in the body of a construct may give a pointer
    another target.

    One that gives an object other storage or another target may, whatever it
    names: ``hp%q => t`` gives ``h%q`` another target where ``hp`` points to
    ``h``.
    So may an assignment to an object that may hold a pointer, which copies it
    (see ``Scopes.may_hold_pointer``).
    """
    body = _list_body(construct)
    return bool(list_reassociated_objects(body)) or any(
        scopes.may_hold_pointer(get_assignment_target(node), node)
        for node in walk(body, Assignment_Stmt)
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
            read_line_span(get_association_header(checked)),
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

    # Where they hide the outer ones: the body of a construct that gives
    # associate names, else all of ``node``.
    region: Sequence[Base]


def _list_inner_scopes(
    construct: Base, scopes: Scopes
) -> Iterator[_InnerScope]:
    """
    List the scopes inside a construct's body that give names anew.

    They are:
    - ASSOCIATE and SELECT TYPE, which give associate names;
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
            for _name, selector in _list_construct_associations(construct)
            for name in list_names_in(selector)
        ),
    }
    for node in walk(_list_body(construct)):
        kind = kind_of(node)
        if kind in ASSOCIATION_HEADERS:
            yield _InnerScope(
                node, set(list_associate_names(node)), _list_body(node)
            )
        elif kind == "Block_Construct":
            yield _InnerScope(
                node,
                {name for name in asked if scopes.gives_anew(node, name)},
                [node],
            )
        elif kind in {"Forall_Header", "Ac_Implied_Do"}:
            # Substitution must also guard the bounds, as replacing
            # n by j in forall(j=1:n) would give the invalid j=1:j.
            index_scope = read_index_scope(node)
            yield _InnerScope(
                index_scope.construct,
                {str(index).lower() for index in index_scope.indices},
                [index_scope.construct],
            )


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
            found.update(
                read_base_name(change.node)
                for change in list_changed_references(opening)
            )
    return found


def _list_indices(node: Base) -> set[str]:
    """
    List the lower-case indices of the DO CONCURRENT and FORALL headers in
    ``node``: ``m`` and ``k`` for ``forall (m = 1:n, k = 1:n)``.
    """
    return {
        _read_counted_name(index) for index in walk(node, Forall_Triplet_Spec)
    }


def is_implied_do_index(reference: Base) -> bool:
    """An implied DO gives its index to the values inside its loop."""
    name = str(reference).lower()
    for child, parent in walk_parent_pairs(reference):
        kind = kind_of(parent)
        if kind.endswith("_Stmt"):
            break
        if kind == "Ac_Implied_Do":
            scope = read_index_scope(parent)
            if child is scope.body[0] and name == str(scope.indices[0]).lower():
                return True
    return False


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


def find_dim_argument(
    arguments: Sequence[Base], position: int = 1
) -> Base | None:
    """Find DIM by keyword or position, where a MASK may also fit."""
    for place, argument in enumerate(arguments):
        keyword = get_keyword_argument(argument)
        if keyword is not None:
            if keyword.name == "dim":
                return argument
        elif place == position:
            return argument
    return None


@dataclass(frozen=True)
class Scopes:
    """
    The scopes that the names in a routine's statements come from.

    From the statement outward, they are the ASSOCIATE, SELECT TYPE, SELECT
    RANK and BLOCK constructs around it, then its routine, its hosts and the
    modules that these use. The innermost scope that names a name decides
    what it is (see ``Names.find_named``).
    """

    # The routine whose statements are being analyzed.
    routine: Routine

    # What the names of the routine stand for.
    names: Names

    def find_constant_value(self, expression: Base, at: Base) -> int | None:
        """
        Find the value of an INTEGER constant expression at ``at``, None where
        it has none or the sources do not show it.

        An associate name stands for a whole constant: ``k`` after
        ``associate(k => n)`` has the value of ``n``.
        """
        expression = unwrap_parentheses(expression)
        while kind_of(expression) == "Name" and isinstance(
            found := self._find_construct_naming(str(expression).lower(), at),
            _Associated,
        ):
            expression, at = unwrap_parentheses(found.selector), found.construct
        if any(
            self.is_associate_name(name, at)
            for name in list_names_in(expression)
        ):
            return None
        return self.names.modules.constants.find_value(
            expression, self.routine.list_scopes_at(at)
        )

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
        Inquiries, single-argument reductions, bounds with DIM and
        elemental functions of scalars can give scalar subscripts.
        """
        name = get_reference_name(reference)
        arguments = list_actual_arguments(reference)
        if self.find(name, at) is not None:
            return self.is_element([name], arguments, at)

        if name in _INQUIRIES:
            return True
        if name in SELECTOR_REDUCTIONS:
            # Writing out a selector repeats its evaluation.
            # Keep reductions with additional arguments in the construct,
            # even if assignment analysis can determine their rank.
            return len(arguments) == 1
        if name in BOUND_INTRINSICS:
            return find_dim_argument(arguments) is not None
        return name in ELEMENTAL_INTRINSICS and all(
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
        """
        Find the declaration of a component through its visible variable.

        The type is the one that the variable is declared with, also where a
        SELECT TYPE guard names another (see ``find_component``).
        """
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

        start = self._follow(path, at)
        if start is None or start.named is None:
            return None
        return self.names.find_component_of(start.named, start.components)

    def goes_through_pointer_component(self, reference: Base, at: Base) -> bool:
        """Tell whether a reference goes through a known pointer component."""
        path = self.read_variable_path(reference, at)
        return path is not None and any(
            component is not None and "pointer" in component.attributes
            for component in self._list_components(path, at)
        )

    def find_component(
        self, path: Sequence[str], at: Base
    ) -> Declaration | None:
        """
        Find the declaration of the component that a path of names selects at
        ``at``, also in the type that a SELECT TYPE guard names.

        Returns None where the sources do not show it.
        """
        components = list(self._list_components(path, at))
        return components[-1] if components else None

    def _list_components(
        self, path: Sequence[str], at: Base
    ) -> Iterator[Declaration | None]:
        """
        List the declarations of the components that a path of names goes
        through: those of ``b`` and ``c`` for ``a%b%c``.

        The last one is None where the sources do not show the next component.
        """
        start = self.locate_receiver(path, at)
        if not isinstance(start, TypedPath):
            yield None
            return

        type_spec, lookup, components = start
        for name in components:
            component = lookup.select_component(type_spec, name)
            if component is None:
                yield None
                return

            yield component.declaration
            type_spec = component.declaration.dtype
            lookup = component.owner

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
        if len(path) == 1 and self.is_associate_name(path[0], at):
            return False

        start = self._follow(path, at)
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

        return self._follow(path, at)

    def locate_receiver(
        self, path: Sequence[str], at: Base
    ) -> TypedPath | ReceiverExpression | None:
        """Find the type of the receiver where its name gets its meaning."""
        name, *components = path
        while isinstance(found := self.find(name, at), _Associated):
            guard = found.find_guard_type(at)
            if guard is not None:
                return TypedPath(
                    f"type({guard})",
                    self.names.look_at(found.construct),
                    components,
                )

            selector = unwrap_parentheses(found.selector)
            if kind_of(selector) in {
                "Part_Ref",
                "Function_Reference",
                "Structure_Constructor",
            } and calls_function(selector, found.construct, self):
                return ReceiverExpression(
                    selector,
                    self.names.look_at(found.construct),
                    components,
                )

            selected = self._follow_selector(
                selector, found.construct, components
            )
            if selected is None:
                return None
            name, *components = selected
            at = found.construct

        if found is None or found.type_spec is None:
            return None
        origin = self.find_declaration(name, at)
        lookup = self.names.look_at(at)
        if origin is not None:
            lookup = lookup.enter_declaration(origin)
        return TypedPath(found.type_spec, lookup, components)

    def locate_object(self, reference: Base, at: Base) -> TypedPath | None:
        """
        Find the type of the one object that a name or a path of components
        stands for: ``type(frame)`` of ``f`` where ``select type (f => d)``
        has ``type is (frame)``.

        Returns None for an array or an element, where an associate name on the
        way stands for one, and where the sources do not show it.
        """
        guarded: TypedPath | None = None
        components: list[str] = []
        while True:
            path = read_path(reference)
            if path is None or any(
                kind_of(part) != "Name" for part in list_path_parts(reference)
            ):
                return None
            name, *selected = path
            components = selected + components
            found = self.find(name, at)
            if not isinstance(found, _Associated):
                break

            guard = found.find_exact_guard_type(at)
            if guard is not None and guarded is None:
                guarded = TypedPath(
                    f"type({guard})",
                    self.names.look_at(found.construct),
                    components,
                )
                components = []
            reference, at = found.selector, found.construct

        origin = self.find_declaration(name, at)
        if origin is None:
            return None
        declaring = self.names.modules.read_declaring(origin)
        type_spec = declaring.type_specs.get(origin.name)
        if type_spec is None or origin.name in declaring.arrays:
            return None
        if guarded is not None:
            # The guard gives the type of the variable itself.
            return None if components else guarded
        return TypedPath(
            type_spec,
            self.names.look_at(at).enter_declaration(origin),
            components,
        )

    def _follow_selector(
        self, selector: Base, at: Base, components: Sequence[str]
    ) -> list[str] | None:
        """Replace an associate name by its selector path."""
        selected = self.read_variable_path(selector, at)
        return None if not selected else [*selected, *components]

    def find_start(self, path: Sequence[str], at: Base) -> DeclaredStart | None:
        """
        Find the variable that a path of names at ``at`` starts from and its
        declaration, following associate names to their selectors.

        Returns None where the sources do not show it.
        """
        start = self._follow(path, at)
        origin = (
            None
            if start is None
            else self.find_declaration(start.name, start.at)
        )
        if start is None or origin is None:
            return None

        return DeclaredStart(
            origin,
            self.names.look_at(start.at).enter_declaration(origin),
            start.components,
        )

    def _follow(self, path: Sequence[str], at: Base) -> _Start | None:
        """
        Follow a path of names at ``at`` to the variable that it starts from.

        The components of an associate name are those of what it stands for:
        under ``associate(p => points(j)%at)``, ``p%x`` starts from ``points``
        and selects ``["at", "x"]`` of it.
        Returns None where a selector on the way is no path of names (see
        ``read_path``).
        """
        while isinstance(found := self.find(path[0], at), _Associated):
            selected = self._follow_selector(
                found.selector, found.construct, path[1:]
            )
            if selected is None:
                return None

            path = selected
            at = found.construct
        return _Start(path[0], at, found, path[1:])

    def is_associate_name(self, name: str, at: Base) -> bool:
        """Does an enclosing construct give ``name`` its meaning here?"""
        return isinstance(self._find_construct_naming(name, at), _Associated)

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
        expression or SELECT TYPE needs its own type analysis.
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
        List the names of what a READ or WRITE statement at ``at`` of the
        namelist group ``group`` transfers: the group's objects, by the names
        that the routine sees them by (see ``Names.list_namelist_objects``).

        An associate name is a variable, which the statement reads as its
        format: it transfers none.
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
        List the variables that a READ or WRITE statement at ``at`` of the
        namelist group ``group`` transfers, as ``list_namelist_objects`` finds
        the group (see ``Names.list_namelist_variables``).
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
        Find the meaning of the name in the innermost enclosing construct
        that gives it a meaning.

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
        Find the innermost construct around ``at`` that names ``name``.
        Return the associate name it gives or the BLOCK construct.

        Returns None where none of them names the name.
        """
        below = at
        for outer in walk_ancestors(at):
            if outer is self.routine.node:
                break

            # A selector reads the names around its own construct.
            kind = kind_of(outer)
            if (
                kind in ASSOCIATION_HEADERS
                and below is not get_association_header(outer)
            ):
                selectors = {
                    str(associate_name).lower(): selector
                    for associate_name, selector in _list_construct_associations(
                        outer
                    )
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

    def find_guard_type(self, at: Base) -> str | None:
        """Find the type given to this associate name by SELECT TYPE."""
        if kind_of(self.construct) != "Select_Type_Construct":
            return None
        guard = self._find_guard(at)
        name = find_part(guard, "Type_Name") if guard is not None else None
        return None if name is None else str(name).lower()

    def find_exact_guard_type(self, at: Base) -> str | None:
        """Find the type given by TYPE IS, unlike CLASS IS an exact one."""
        guard = self._find_guard(at)
        if guard is None or not normalize(guard).startswith("typeis("):
            return None
        return self.find_guard_type(at)

    def _find_guard(self, at: Base) -> Base | None:
        """Find the type guard of the branch containing the reference."""
        guard = None
        for child in list_children(self.construct):
            if _stands_in(at, child):
                break
            if kind_of(child) == "Type_Guard_Stmt":
                guard = child
        return guard


class TypedPath(NamedTuple):
    """The type spec at the start of a path, its scope and remaining parts."""

    type_spec: str
    lookup: VisibleNames
    components: Sequence[str]


class ReceiverExpression(NamedTuple):
    """The constructor or function result selected by an associate name."""

    selector: Base
    lookup: VisibleNames
    components: Sequence[str]


class _Start(NamedTuple):
    """
    The variable that a path of names starts from, and the components that the
    path selects of it (see ``Scopes._follow``).
    """

    name: str

    # The node whose scopes say what the name means.
    at: Base

    # What the innermost scope that names the variable makes it.
    # None where no scope names it.
    named: Named | None

    components: Sequence[str]


class DeclaredStart(NamedTuple):
    """Where the variable that a path of names starts from is declared."""

    origin: Declared

    # The names that the scope declaring it sees.
    lookup: VisibleNames

    # What the path selects of it.
    components: Sequence[str]


def _stands_in(node: Base, construct: Base) -> bool:
    """Tell whether ``node`` is ``construct`` or stands in it."""
    return node is construct or any(
        above is construct for above in walk_ancestors(node)
    )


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
    if kind_of(statement) in ASSOCIATION_HEADERS.values():
        for name, selector in list_associations(statement):
            base = (
                read_base_name(selector)
                if kind_of(selector) in {"Name", "Part_Ref", "Data_Ref"}
                else None
            )
            name = str(name).lower()
            given.append(GivenName(name, base, str(selector).lower() == name))
    return given


class Change(NamedTuple):
    """A name that a statement may change, with its reference."""

    # In lower case.
    name: str

    # The reference, whose scopes say what the name means: an associate name
    # there stands for its selector's variable.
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


def list_changed_names(statement: Base, scopes: Scopes) -> Changes:
    """
    List the names that a statement, or a construct, may change.

    Those are the names that its changed references start from (see
    ``list_changed_references``): ``w`` and ``mode`` for ``allocate (w(2),
    stat=mode)``. A call may change every name that its CALL statement holds.
    A READ statement of a namelist group changes the group's objects, which
    it does not name: ``k`` for ``read (buf, nml=grp)`` after ``namelist /grp/
    k`` (see ``Scopes.list_namelist_objects``).
    """
    named = [
        Change(read_base_name(change.node), change.node)
        for change in list_changed_references(statement)
    ] + [
        Change(str(name).lower(), name)
        for call in walk(statement, Call_Stmt)
        for name in walk(call, Name)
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


def _write_out(construct: Base, lines: Sequence[str]) -> dict[int, str]:
    """
    Write the lines of a construct's body with each associate name replaced by
    its selector.

    Return each replacement line under its source line number, in order.
    ASSOCIATE and END ASSOCIATE disappear.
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
        for name, selector in _list_construct_associations(construct)
    }

    inner_names = _map_inner_names(construct)

    pattern = _compile_alias_pattern(replacements)

    def replace_name(match: re.Match[str], hiding: Collection[str]) -> str:
        name = match.group(2).lower()

        return (
            match.group(0)
            if name in hiding or not _is_alias_reference(match)
            else replacements[name]
        )

    written: dict[int, str] = {}

    # A character constant may go on over the lines of a statement, which all
    # see the same names.
    for hiding, group in groupby(
        range(body_first, body_last + 1),
        lambda number: inner_names.get(number, set()),
    ):
        numbers = list(group)
        replace = partial(replace_name, hiding=hiding)
        changed = change_outside_literals(
            lines[numbers[0] - 1 : numbers[-1]], partial(pattern.sub, replace)
        )
        written.update(zip(numbers, changed, strict=True))
    return written


def _read_body_span(construct: Base) -> tuple[int, int]:
    """
    Read the first and last line of a construct's body: the lines between its
    ASSOCIATE and its END ASSOCIATE statement.
    """
    return (
        read_line_span(get_association_header(construct))[1] + 1,
        read_line_span(construct.content[-1])[0] - 1,
    )


def _list_body(construct: Base) -> list[Base]:
    """
    List the statements, constructs and comments of a construct's body: those
    between its ASSOCIATE or SELECT TYPE and its END statement.
    """
    return construct.content[
        find_index_of(construct.content, get_association_header(construct))
        + 1 : -1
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
