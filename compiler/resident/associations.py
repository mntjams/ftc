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
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from functools import partial
from itertools import groupby
from typing import NamedTuple, TypedDict

from fparser.two.Fortran2003 import (
    Assignment_Stmt,
    Associate_Construct,
)
from fparser.two.utils import Base, walk

from compiler.frontend.changed_references import (
    list_reassociated_objects,
)
from compiler.frontend.control_flow import UnknownPart, list_jumps
from compiler.frontend.syntax import (
    ASSOCIATION_HEADERS,
    find_index_of,
    get_assignment_target,
    get_association_header,
    is_inside,
    kind_of,
    parse_fortran,
    read_base_name,
    read_index_scope,
    walk_ancestors,
    walk_variable_names,
)
from compiler.source_analysis.associations import (
    Scopes,
    calls_function,
    list_associate_names,
    list_changed_names,
    list_construct_associations,
    list_loop_variables,
)
from compiler.source_analysis.editing import (
    Edit,
    apply_edits,
    change_outside_literals,
    mask_source,
    shares_lines,
)
from compiler.source_analysis.names import (
    Modules,
    Names,
    Reach,
    read_path,
)
from compiler.source_analysis.routines import (
    LOOP,
    Routine,
    RoutinePatterns,
    Selected,
    collapse_blanks,
    list_names_in,
    read_line_span,
)

# The statements that may call a routine: a CALL statement, and an input or
# output statement, which may call one that a derived type gives for its input
# or output.
_CALLING_STATEMENTS = frozenset(
    {"Call_Stmt", "Read_Stmt", "Write_Stmt", "Print_Stmt"}
)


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


def _find_reason_to_keep(
    construct: Base, scopes: Scopes, lines: Sequence[str]
) -> str | None:
    """
    Find the reason a construct stays as it is.

    ``scopes`` are those of the routine that holds the construct, and
    ``lines`` those of its source. Returns None where the construct's
    associate names may be written out.
    """
    # The ASSOCIATE statement that an EXIT names disappears.
    header = get_association_header(construct)
    jumps = list_jumps(construct)
    if isinstance(jumps, UnknownPart):
        return f"control may leave the construct: {jumps}"
    if any(jump.target is header for jump in jumps):
        return "an EXIT leaves the construct"

    associations = list_construct_associations(construct)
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
    counting = list_loop_variables(construct, scopes.routine.node)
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
        _may_call(construct, scopes)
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


def _may_call(construct: Base, scopes: Scopes) -> bool:
    """
    Tell whether the body of ``construct`` may call a routine.

    It may by a statement of ``_CALLING_STATEMENTS`` or a reference that
    may call a function (see ``calls_function``), and where an operator,
    an assignment or a finalization may call one (see
    ``Modules.may_redefine``).
    """
    return any(
        kind_of(node) in _CALLING_STATEMENTS
        or calls_function(node, node, scopes)
        for node in walk(_list_body(construct))
    ) or scopes.names.modules.may_redefine(scopes.routine)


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
            for _name, selector in list_construct_associations(construct)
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


def _may_call_function(selector: Base, construct: Base, scopes: Scopes) -> bool:
    """
    Tell whether a construct's selector may call a function: whether a node
    of it does (see ``calls_function``).
    """
    return any(
        calls_function(node, construct, scopes) for node in walk(selector)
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
        for name, selector in list_construct_associations(construct)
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
