"""
The routines that selected routines call, written in a form a nest can take
in.

A nest that calls a routine can only be an entry when the routine's
statements can be inlined into it: the same statements, in a form the device
code is made from. These things in such a routine are rewritten, in the prepared
source and only there:

* A call that hands an element of an array of derived type, ``points(i)``,
  where the routine takes an object, calls a version of the routine that
  takes the element's index or its fields (see ``element_versions``).
* A call that leaves out optional arguments gets a copy of the routine of its
  own, without the absent dummies. ``present`` of each dummy is the constant it
  is at that call, and the branches those constants decide are folded away,
  except in internal routines and on lines that only OpenMP compiles::

      call WMFlatStress(ustar, dist, vel, wall, tan_vel, distance)

  calls ``wmflatstress_fort_1``, which has no ``tan_vect`` and in which
  ``if (present(tan_vect)) tan_vect = tan_vect_loc`` is gone. The copy stands
  right after the routine. It is made only where nothing names an absent dummy
  once the branches are folded, and where the copy computes what the routine
  computes (see ``versions``). It leaves the BIND clause to the original.
  A dummy that the call gives may be absent all the same: ``b`` is in
  ``call s(b=w)`` where the caller's ``w`` is. The copy keeps it optional, with
  its ``present`` (see ``_GivingCall.may_be_absent``).
* A RETURN that leaves before the end becomes the end of a branch whose ELSE
  holds the statements that follow. That is done where it is exact: each
  RETURN is the last statement of an IF branch, or a one-line IF, outside
  loops, and what follows is needed in one branch only.
* A local pointer that the first statements of a loop's body point at the
  element the loop variable selects, ``p => points(i)``, and that is used only
  for its fields, is replaced by that element: ``p%ustar`` becomes
  ``points(i)%ustar``. That is done in the selected routines as well.
* A SELECT CASE on a variable, or on a component of one, becomes an IF construct
  with one condition per CASE and the CASE DEFAULT as its ELSE, in these
  routines and in the selected ones. A LOGICAL selector, one of unknown type
  and a named construct stay.
* An ASSOCIATE construct that only names variables (an array, an element, a
  component, none of which its statements can change the place of) is written
  out: its statements name the variables themselves (see
  ``associations.write_out_association``). That is done in the selected routines
  as well.
* A counted loop that an EXIT or a CYCLE leaves becomes one that runs every
  iteration to its end: ``if (c) cycle`` becomes ``if (.not. (c)) then`` around
  the statements that follow; an EXIT clears a flag that guards the whole body,
  set before the loop; and one at the end of a branch of an IF construct clears
  a flag that guards what follows the construct. That is done in the selected
  routines as well, where each EXIT or CYCLE stands in the loop's body itself or
  ends such a branch, and for an EXIT where nothing reads the loop variable
  after the loop: it is then what the loop counts to.
* An assignment to a whole small array of rank two or more, such as
  ``g = real(grads, wide)`` for two 3 by 3 matrices, becomes the assignments of
  its elements. That is done where the routine itself declares every variable of
  the statement, the arrays with the same constant bounds, and the right side is
  made of operators and elemental intrinsic functions: each element then depends
  on the elements at its own place only. In a selected routine it is done inside
  loops; an array assignment outside them becomes a nest (see
  ``array_statements``).
* A loop without control that counts its iterations up to a cap, such as an
  iteration to convergence that gives up after fifty tries, becomes its body,
  for the first iteration, which always runs, followed by a counted loop over
  the others, whose body runs while a flag says the loop has not been left;
  each EXIT clears the flag and the statements after it are guarded by it.
  The two run the same statements in the same order.

The calls followed are those in the selected routines and in the routines they
call; the selected routines themselves keep their statements. What cannot be
rewritten stays as it is, with the reason in its record.

``prepare_helpers`` follows the calls inside one source: a name is the
routine of the caller, of its hosts or of its module.
``prepare_helpers_across`` follows them through the sources of a project as
well, where a name reaches the caller from the module that defines the
routine, through a USE statement of the caller, of its hosts or of its
module, with a rename or without.
A CALL statement that leaves out optional arguments of such a routine calls
its version too, and so does a call that hands it an element: the module
declares the version PUBLIC and the caller names it in a USE statement of its
own.
A reference to such a function is followed, and keeps the arguments it has.
A name that a module passes on from another, and a generic name, are not
followed.
A routine that is selected itself gets no version for a caller of another
source: its nests are entries under its own name, which is the one name
that the edits of a description know it by.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from itertools import count, groupby
from typing import Literal, NamedTuple, NotRequired, TypedDict

from fparser.two import Fortran2003
from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_arguments
from compiler.frontend.control_flow import (
    Jump,
    JumpKind,
    UnknownPart,
    list_jumps,
    list_leaving_jumps,
    read_jump_kind,
)
from compiler.frontend.dummies import read_passing
from compiler.frontend.resolver import (
    Declared,
    Resolver,
)
from compiler.frontend.syntax import (
    NodeOrSequence,
    find_parent_begun_by,
    find_parent_of_kind,
    find_part,
    find_statement_of,
    get_assignment_target,
    get_assignment_value,
    get_case_range,
    get_condition,
    get_conditional_statement,
    get_construct_name,
    get_item_span,
    get_parent,
    get_reference_name,
    get_selector,
    kind_of,
    list_actual_arguments,
    list_case_values,
    list_children,
    list_dummy_argument_names,
    list_parts_past_comments,
    list_written_in,
    parse_alone,
    parse_fortran,
    parse_fortran_once,
    walk_ancestors,
)
from compiler.resident.associations import write_out_association
from compiler.resident.elements import (
    ELEMENT_OPERATIONS,
    list_element_places,
    rewrite_element,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import compares_by_equality
from compiler.source_analysis.calls import (
    ModuleDefinition,
    ModuleRoutines,
    find_called,
    find_reason_in_caller,
)
from compiler.source_analysis.editing import (
    INDENT,
    Code,
    Edit,
    Numbered,
    Prefix,
    apply_edits,
    change_outside_literals,
    compile_name_pattern,
    find_free_name,
    read_code,
    read_indent,
    restore_openmp_lines,
    uncomment_openmp_line,
)
from compiler.source_analysis.evaluations import Between, Evaluation
from compiler.source_analysis.line_maps import GivenLines
from compiler.source_analysis.named_constants import collect_constant_names
from compiler.source_analysis.names import (
    ELEMENTAL,
    Modules,
    Names,
    Unchanged,
    VisibleNames,
    list_path_parts,
    list_subscripts,
    read_path,
)
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.routines import (
    LOOP,
    SMALL_ARRAY_ELEMENTS,
    Declaration,
    Loop,
    Routine,
    RoutinePatterns,
    Selected,
    TypeDeclaration,
    collect_escaping_names,
    declare,
    find_entity_bounds,
    find_local_candidate,
    list_accepted_routines,
    list_dummy_names,
    list_routines,
    list_type_declarations,
    read_constant_bounds,
    read_declarations,
    read_entity_name,
    read_header,
    read_line_span,
)
from compiler.source_analysis.statement_effects import (
    read_call_kind,
    read_called_name,
)
from compiler.source_analysis.syntax_queries import is_do_construct

from .element_versions import (
    ElementVersionRecord,
    HandedElement,
    version_element_calls,
    write_element_version,
)
from .specialize import Decider, Folder
from .versions import (
    add_use,
    check_module_usable,
    declare_public,
    find_reason_against_version,
    write_version,
)

# A reference to PRESENT, on one line or over several: ``present(a=weight)``.
_PRESENT = re.compile(
    r"(?i)(?<![\w%])present[\s&]*\([\s&]*(?:a[\s&]*=[\s&]*)?([a-z]\w*)[\s&]*\)"
)
_INTEGER = re.compile(r"-?\d+")

# Each rewrite takes one step per round; a routine has few of them.
_ROUNDS = 64

# How much of the name of a routine a version of it keeps: a name is no longer
# than 63 characters.
_BASE_LENGTH = 50


class VersionRecord(TypedDict):
    """
    A call that leaves out optional arguments: the ``version`` it calls now, or
    the ``reason`` it stays.

    ``undecided`` are those that this call, or another in its statement, gives
    and that may be absent all the same.
    """

    caller: str
    callee: str
    line: int
    absent: list[str]
    undecided: NotRequired[list[str]]
    reason: NotRequired[str]
    version: NotRequired[str]


class RewriteRecord(TypedDict):
    """
    A rewrite of a routine (``pointer``, ``cases``, ``associate``, ``left``,
    ``elements``, ``returns`` or ``loop``), or the ``reason`` it has none.
    """

    routine: str
    pointer: NotRequired[int]
    associate: NotRequired[int]
    cases: NotRequired[int]
    left: NotRequired[int]
    elements: NotRequired[int]
    returns: NotRequired[bool]
    loop: NotRequired[int]
    reason: NotRequired[str]


HelperRecord = VersionRecord | ElementVersionRecord | RewriteRecord


class _Literals(Decider):
    """
    Decides conditions made of the logical constants that ``present`` became.
    """

    def decide_atom(self, node: Base) -> bool | None:
        return (
            str(node.items[0]).upper() == ".TRUE."
            if kind_of(node) == "Logical_Literal_Constant"
            else None
        )


class _Without(Decider):
    """Decides conditions as they are where the dummy ``name`` is absent."""

    def __init__(self, name: str) -> None:
        self.name = name

    def decide_atom(self, node: Base) -> bool | None:
        if kind_of(node) != "Intrinsic_Function_Reference":
            return None

        asked = _PRESENT.fullmatch(str(node))
        return (
            False
            if asked is not None and asked.group(1).lower() == self.name
            else None
        )


def _list_conditions_at(place: Base) -> Iterator[tuple[Base, bool]]:
    """
    List the conditions of the IFs that decide whether ``place`` runs, each
    with the value it has where ``place`` runs.
    """
    inner = place
    for node in walk_ancestors(place):
        if kind_of(node) == "If_Stmt":
            if inner is get_conditional_statement(node):
                yield get_condition(node), True
        elif kind_of(node) == "If_Construct":
            branches, _end = _read_branches(node)
            for opening, body in branches:
                if opening is inner:
                    break

                runs = any(item is inner for item in body)
                if kind_of(opening) != "Else_Stmt":
                    yield get_condition(opening), runs
                if runs:
                    break
        inner = node


def _decide_present(
    scope: Routine,
    lines: Sequence[str],
    absent: Collection[str],
    decided: Collection[str],
) -> list[str]:
    """
    Write ``.true.`` or ``.false.`` for PRESENT of each of the ``decided``
    dummies of a routine, as they are where a call leaves out ``absent``.

    Its internal routines, and the lines that only OpenMP compiles, ask for the
    same dummies. An internal routine may have a dummy of the name itself.
    ``lines`` are those of the source, and as many are returned.
    """
    # The dummies of the internal routine that holds each line.
    inner_dummies: dict[int, tuple[str, ...]] = {}
    for inner in list_written_in(scope.node):
        first, last = read_line_span(inner)
        inner_dummies |= dict.fromkeys(
            range(first, last + 1), list_dummy_names(inner)
        )

    first, last = read_line_span(scope.node)
    given = lines[first - 1 : last]
    code = Code([uncomment_openmp_line(line) for line in given])
    for reference in code.list_references(_PRESENT, skip_components=True):
        found = reference.match
        name = found.group(1).lower()
        number = first + code.masked.count("\n", 0, found.start())
        if name not in decided or name in inner_dummies.get(number, ()):
            continue

        # What stood on several lines still does: the value stands on the last,
        # and an ``&`` that would stand alone on the first goes.
        value = ".false." if name in absent else ".true."
        place = found.start()
        breaks = "\n" * found.group(0).count("\n")
        if breaks:
            opening = code.masked.rfind("\n", 0, place) + 1
            if code.masked[opening:place].strip(" \t&"):
                breaks = f"&{breaks}"
            else:
                place = opening
        code.change(place, found.end(), breaks + value)

    changed = restore_openmp_lines(given, code.write_lines())
    return [*lines[: first - 1], *changed, *lines[last:]]


def _copy(
    scope: Routine,
    lines: list[str],
    name: str,
    absent: frozenset[str],
    undecided: frozenset[str],
) -> list[str]:
    """
    Write a Pruned copy, folding branches decided by PRESENT.

    It is that for calls that leave out ``absent`` and give ``undecided``, which
    may be absent all the same: those dummies stay optional.
    """
    decided = _list_optional_dummies(scope.node) - undecided

    def prune(dummies: str) -> str:
        return ", ".join(
            item.strip()
            for item in dummies.replace("&", " ").split(",")
            if item.strip() and item.strip().lower() not in absent
        )

    def declare_kept(
        declared: TypeDeclaration | None, original: Sequence[str]
    ) -> list[str] | None:
        if declared is None or not declared.split(decided).selected:
            return None

        # The bounds of one entity may name an earlier one: the order stays.
        without_optional = [
            item for item in declared.attributes if item.upper() != "OPTIONAL"
        ]
        return [
            declared.write_line(
                read_indent(original[0]),
                entities,
                without_optional if known else declared.attributes,
            )
            for known, entities in groupby(
                declared.split(absent).others,
                lambda entity: read_entity_name(entity) in decided,
            )
        ]

    def fold(_execution: Base, body: list[str]) -> list[str]:
        wrapped = parse_fortran_once(
            "subroutine fort_fold\n" + "".join(body) + "end subroutine\n"
        )
        folded_execution = find_part(
            next(
                node
                for node in walk(wrapped)
                if kind_of(node) == "Subroutine_Subprogram"
            ),
            "Execution_Part",
        )
        if folded_execution is None:
            return []

        return Folder(["\n", *body], _Literals(), one_line=True).fold(
            list(folded_execution.content)
        )

    return write_version(
        scope,
        _decide_present(scope, lines, absent, decided),
        name,
        kind="pruned",
        dummies=prune,
        declaration=declare_kept,
        body=fold,
        absent=absent,
        undecided=undecided,
    )


def _count_returns(node: NodeOrSequence) -> int:
    """
    Count the RETURN statements in ``node``, a part of what
    ``_find_followed`` gives.
    """
    jumps = list_jumps(node)
    if isinstance(jumps, UnknownPart):
        raise ValueError(f"Control may leave at an unknown place: {jumps}")
    return sum(jump.kind is JumpKind.RETURN for jump in jumps)


def _read_branches(
    construct: Base,
) -> tuple[list[tuple[Base, list[Base]]], Base]:
    """
    Read the parts of an IF construct.

    Returns its branches and its END IF statement. A branch is the statement
    that opens it (IF, ELSE IF or ELSE) and the statements of its body,
    without the comments.
    """
    branches: list[tuple[Base, list[Base]]] = []
    end: Base | None = None
    for item in construct.content:
        if kind_of(item) in {"If_Then_Stmt", "Else_If_Stmt", "Else_Stmt"}:
            branches.append((item, []))
        elif kind_of(item) == "End_If_Stmt":
            end = item
        elif branches and kind_of(item) != "Comment":
            branches[-1][1].append(item)
    if end is None:
        raise ValueError("An IF construct without END IF")
    return branches, end


def _take_out_return(
    statements: Sequence[Base], lines: list[str]
) -> Edit | str | None:
    """
    Build one edit that takes a RETURN out of a statement list that ends where
    the routine does.

    Returns None where the list has no RETURN, and a string with the reason
    where a RETURN stands where it cannot be taken out.

    A RETURN among the statements goes with all that follows it. Where an IF
    statement returns:

        if (done) return
        x = 1

    becomes

        if (.not. (done)) then
        x = 1
        end if

    A RETURN that ends a branch of an IF construct goes, and the statements
    that follow the construct move to the end of its one other branch, or
    into a new ELSE.
    """
    # A directive after the last statement goes with what precedes it: it may
    # close a region that opened among the statements.
    # Other comment lines there stay where they are.
    closing = [
        item
        for item in statements[
            max(
                (
                    position
                    for position, item in enumerate(statements)
                    if kind_of(item) != "Comment"
                ),
                default=-1,
            )
            + 1 :
        ]
        if str(item).lstrip().startswith("!$")
    ]

    statements = [item for item in statements if kind_of(item) != "Comment"]
    for position, statement in enumerate(statements):
        if not _count_returns(statement):
            continue

        last = position == len(statements) - 1
        first_line, last_line = read_line_span(statement)
        final = max(
            [
                read_line_span(statements[-1])[1],
                *(get_item_span(item)[1] for item in closing),
            ]
        )

        if read_jump_kind(statement) is JumpKind.RETURN:
            # Nothing after it runs: it and what follows go.
            return Edit(first_line, read_line_span(statements[-1])[1], [])

        if kind_of(statement) == "If_Construct":
            branches, end = _read_branches(statement)
            if last:
                # Each branch ends where the routine does.
                for _header, body in branches:
                    edit = _take_out_return(body, lines)
                    if edit is not None:
                        return edit
                return "a RETURN in a branch cannot be taken out"

            returning: list[tuple[Base, list[Base]]] = []
            staying: list[tuple[Base, list[Base]]] = []
            for header, body in branches:
                if (
                    not _count_returns(header)
                    and body
                    and read_jump_kind(body[-1]) is JumpKind.RETURN
                    and _count_returns(body) == 1
                ):
                    returning.append((header, body))
                elif _count_returns(body):
                    return "a RETURN inside a branch is not its last statement"
                else:
                    staying.append((header, body))

            explicit_else = any(
                kind_of(header) == "Else_Stmt" for header, _ in branches
            )
            if len(staying) + (not explicit_else) != 1:
                return "the statements after an early RETURN would be needed in two branches"

            rest = lines[last_line:final]
            replacement: list[str] = []
            cursor = first_line
            ending = read_line_span(end)[0]
            for header, body in branches:
                if (header, body) in returning:
                    stop = read_line_span(body[-1])
                    replacement += lines[cursor - 1 : stop[0] - 1]
                    cursor = stop[1] + 1
                elif (header, body) in staying:
                    following = next(
                        (
                            read_line_span(other)[0]
                            for other, _ in branches
                            if read_line_span(other)[0]
                            > read_line_span(header)[0]
                        ),
                        ending,
                    )
                    replacement += lines[cursor - 1 : following - 1] + rest
                    cursor = following

            if not explicit_else:
                indent = read_indent(lines[ending - 1])
                replacement += (
                    lines[cursor - 1 : ending - 1] + [indent + "else\n"] + rest
                )
                cursor = ending

            replacement += lines[cursor - 1 : last_line]
            return Edit(first_line, final, replacement)

        if (
            kind_of(statement) == "If_Stmt"
            and read_jump_kind(get_conditional_statement(statement))
            is JumpKind.RETURN
        ):
            indent = read_indent(lines[first_line - 1])
            rest = lines[last_line:final]
            return Edit(
                first_line,
                final,
                [
                    f"{indent}if (.not. ({statement.items[0]})) then\n",
                    *rest,
                    f"{indent}end if\n",
                ],
            )

        return "a RETURN inside a loop or another construct cannot be taken out"
    return None


def _flag_returns(
    statements: Sequence[Base], lines: list[str], flag: str
) -> list[str] | None:
    """
    Write the lines of ``statements`` with each RETURN setting ``flag``, and
    what may follow one guarded by it.

    For the flag ``fort_left_1``:

        if (done) return
        x = 1

    becomes

        if (done) fort_left_1 = .true.
        if (.not. fort_left_1) then
        x = 1
        end if

    Returns None where a RETURN stands in a loop or in another construct than
    IF.
    """
    output: list[str] = []
    statements = [item for item in statements if kind_of(item) != "Comment"]
    for position, statement in enumerate(statements):
        first, last = read_line_span(statement)
        indent = read_indent(lines[first - 1])
        if not _count_returns(statement):
            output += lines[first - 1 : last]
            continue

        if read_jump_kind(statement) is JumpKind.RETURN:
            # Nothing after it in this list runs.
            return output + [f"{indent}{flag} = .true.\n"]

        if (
            kind_of(statement) == "If_Stmt"
            and read_jump_kind(get_conditional_statement(statement))
            is JumpKind.RETURN
        ):
            output.append(
                f"{indent}if ({statement.items[0]}) {flag} = .true.\n"
            )
        elif kind_of(statement) == "If_Construct":
            branches, end = _read_branches(statement)
            for header, body in branches:
                inner = _flag_returns(body, lines, flag)
                if inner is None:
                    return None
                output += (
                    lines[
                        read_line_span(header)[0] - 1 : read_line_span(header)[
                            1
                        ]
                    ]
                    + inner
                )
            output += lines[read_line_span(end)[0] - 1 : read_line_span(end)[1]]
        else:
            return None

        if position < len(statements) - 1:
            rest = _flag_returns(statements[position + 1 :], lines, flag)
            if rest is None:
                return None

            return output + [
                f"{indent}if (.not. {flag}) then\n",
                *rest,
                f"{indent}end if\n",
            ]
    return output


# What a comparison of a counter with a number adds to the number: the counter
# at which ``i > 50`` is first true is 51.
_RELATION = {">=": 0, ".GE.": 0, ">": 1, ".GT.": 1, "==": 0, ".EQ.": 0}


def _list_loop_jumps(nodes: NodeOrSequence) -> list[Jump]:
    """
    List the EXIT and CYCLE statements in ``nodes`` through which control may
    leave them, for a loop around them or for what follows one.

    They are a part of what ``_find_followed`` gives.
    """
    jumps = list_leaving_jumps(nodes)
    if isinstance(jumps, UnknownPart):
        raise ValueError(f"Control may leave at an unknown place: {jumps}")
    return [jump for jump in jumps if jump.target is not None]


def _find_trip_bound(
    statements: Sequence[Base], loop: Base, body: Sequence[Base], scopes: Scopes
) -> int | None:
    """
    Find how many iterations a loop without control can make at most.

    ``loop`` is one of ``statements``, and ``body`` are its statements. For

        i = 0
        do
            i = i + 1
            call step(x)
            if (i >= 50) exit
        end do

    it is 50.

    Returns None if that is not known. It is known where the loop counts: its
    body adds one to an INTEGER variable at the top level and changes it in no
    other way, the last statement before the loop that may change that variable
    sets it to a constant, and a statement at the top level of the body, after
    the addition, leaves the loop once the variable reaches a constant.
    """
    before = [
        item
        for item in statements[: statements.index(loop)]
        if kind_of(item) != "Comment"
    ]
    for increment in body:
        if (
            kind_of(increment) != "Assignment_Stmt"
            or kind_of(increment.items[0]) != "Name"
        ):
            continue

        counter = str(increment.items[0]).lower()
        if str(increment.items[2]).replace(" ", "").lower() not in {
            f"{counter}+1",
            f"1+{counter}",
        }:
            continue

        counted = Evaluation(get_assignment_target(increment), scopes)
        others = [item for item in body if item is not increment]
        if counted.find_change(Between(others, scopes)) is not None:
            continue

        setting = next(
            (
                item
                for item in reversed(before)
                if counted.find_change(Between([item], scopes)) is not None
            ),
            None,
        )
        if (
            setting is None
            or kind_of(setting) != "Assignment_Stmt"
            or str(get_assignment_target(setting)).lower() != counter
        ):
            continue

        start = str(get_assignment_value(setting)).replace(" ", "")
        if not _INTEGER.fullmatch(start):
            continue

        for item in body[body.index(increment) + 1 :]:
            condition = None
            if (
                kind_of(item) == "If_Stmt"
                and read_jump_kind(get_conditional_statement(item))
                is JumpKind.EXIT
            ):
                condition = item.items[0]
            elif kind_of(item) == "If_Construct":
                branches, _end = _read_branches(item)
                if (
                    len(branches) == 1
                    and branches[0][1]
                    and read_jump_kind(branches[0][1][-1]) is JumpKind.EXIT
                ):
                    condition = branches[0][0].items[0]

            cap = (
                _find_cap(condition, counter) if condition is not None else None
            )
            if cap is not None:
                trips = cap - int(start)
                return trips if trips >= 1 else None
    return None


def _find_cap(condition: Base, counter: str) -> int | None:
    """
    Find the value of ``counter`` at which ``condition`` is surely true.

    For the counter ``i``, it is 50 for ``i >= 50`` and for
    ``i >= 50 .or. x > 1``, and 51 for ``i > 50``. Returns None where the
    condition compares the counter with no number.
    """
    while kind_of(condition) == "Parenthesis":
        condition = condition.items[1]

    if (
        kind_of(condition) in {"Or_Operand", "Equiv_Operand"}
        and str(condition.items[1]).upper() == ".OR."
    ):
        found = [
            _find_cap(side, counter)
            for side in (condition.items[0], condition.items[2])
        ]
        found = [value for value in found if value is not None]
        return min(found) if found else None

    if (
        kind_of(condition) == "Level_4_Expr"
        and str(condition.items[0]).lower() == counter
        and str(condition.items[1]).upper() in _RELATION
        and _INTEGER.fullmatch(str(condition.items[2]).replace(" ", ""))
    ):
        return (
            int(str(condition.items[2]))
            + _RELATION[str(condition.items[1]).upper()]
        )
    return None


class _Capped(NamedTuple):
    """
    The edit that writes a loop without control as a counted loop, and the flag
    and the counter it uses.
    """

    edit: Edit
    flag: str
    trip: str


def _write_counted_loop(
    statements: Sequence[Base],
    lines: Sequence[str],
    number: int,
    scopes: Scopes,
) -> _Capped | str | None:
    """
    Build one edit that writes a loop without control, which counts its
    iterations up to a cap, as a counted loop.

    The first such loop among ``statements`` and inside them is written.
    ``number`` is what the names of its flag and of its counter end with.
    With the number 1, a loop that makes at most 50 iterations (see
    ``_find_trip_bound``)

        do
            i = i + 1
            call step(x)
            if (i >= 50) exit
        end do

    becomes

        fort_go_1 = .true.
            i = i + 1
            call step(x)
            if (i >= 50) fort_go_1 = .false.
        do fort_trip_1 = 2, 50
          if (fort_go_1) then
            i = i + 1
            call step(x)
            if (i >= 50) fort_go_1 = .false.
          end if
        end do

    Returns None where there is no loop without control, and a string with
    the reason where one cannot be written so.
    """
    for statement in statements:
        if kind_of(statement) not in {"If_Construct", LOOP}:
            continue

        if kind_of(statement) == "If_Construct":
            for _header, body in _read_branches(statement)[0]:
                edit = _write_counted_loop(body, lines, number, scopes)
                if edit is not None:
                    return edit
            continue

        opening, inside = Loop(statement).statement, Loop(statement).list_body()
        if opening.items[1] is not None:
            edit = _write_counted_loop(inside, lines, number, scopes)
            if edit is not None:
                return edit
            continue

        body = inside
        trips = _find_trip_bound(statements, statement, body, scopes)
        if (
            trips is None
            or _count_returns(body)
            or any(
                jump.kind is not JumpKind.EXIT or jump.target is not opening
                for jump in _list_loop_jumps(body)
            )
        ):
            return "a loop without control whose iterations are not counted"

        flag, trip = (
            f"{Prefix.LOOP_GOES}{number}",
            f"{Prefix.LOOP_TRIP}{number}",
        )
        indent = read_indent(lines[read_line_span(opening)[0] - 1])

        # The body with each EXIT clearing the flag, and what follows one
        # guarded by the flag.
        inner: list[str] = []
        open_guards = 0
        for position, item in enumerate(body):
            first, last = read_line_span(item)
            text = lines[first - 1 : last]
            leaves = _list_loop_jumps(item)
            if leaves:
                if read_jump_kind(item) is JumpKind.EXIT:
                    text = [f"{indent}    {flag} = .false.\n"]
                elif kind_of(item) == "If_Stmt":
                    text = [
                        f"{indent}    if ({item.items[0]}) {flag} = .false.\n"
                    ]
                elif kind_of(item) == "If_Construct" and all(
                    not _list_loop_jumps(body_part)
                    or (
                        read_jump_kind(body_part[-1]) is JumpKind.EXIT
                        and len(_list_loop_jumps(body_part)) == 1
                    )
                    for _header, body_part in _read_branches(item)[0]
                ):
                    text = list(text)
                    for leave in leaves:
                        line = read_line_span(leave.statement)[0] - first
                        text[line] = re.sub(
                            r"(?i)\bexit\b(?:[ \t]+\w+)?",
                            f"{flag} = .false.",
                            text[line],
                            count=1,
                        )
                else:
                    return "an EXIT that is not the last statement of a branch"

            inner += text
            if leaves and position < len(body) - 1:
                inner.append(f"{indent}    if ({flag}) then\n")
                open_guards += 1
        inner += [f"{indent}    end if\n"] * open_guards

        # The first iteration always runs: written ahead of the loop, what it
        # sets is set after the loop too.
        replacement = [f"{indent}{flag} = .true.\n", *inner]
        if trips > 1:
            replacement += [
                f"{indent}do {trip} = 2, {trips}\n",
                f"{indent}  if ({flag}) then\n",
                *inner,
                f"{indent}  end if\n",
                f"{indent}end do\n",
            ]
        return _Capped(
            Edit(*read_line_span(statement), replacement), flag, trip
        )
    return None


_OPERATIONS = ELEMENT_OPERATIONS | {"Actual_Arg_Spec", "Intrinsic_Name"}


# Intrinsic functions whose second argument is the kind of the result.
_CONVERSIONS = frozenset(
    {"real", "int", "nint", "floor", "ceiling", "aint", "anint"}
)


def _write_element_assignments(
    scope: Routine, lines: Sequence[str], inside_loops: bool
) -> Edit | None:
    """
    Build one edit that writes the assignment of a small array of rank two or
    more as those of its elements.

    For ``real :: a(2,2), b(2,2)``, the statement ``a = 2 * b`` becomes

        a(1, 1) = 2 * b(1, 1)
        a(2, 1) = 2 * b(2, 1)
        a(1, 2) = 2 * b(1, 2)
        a(2, 2) = 2 * b(2, 2)

    With ``inside_loops`` only an assignment inside a loop is written so.
    Returns None where the routine has no such assignment (see the module's
    description for what it takes).
    """
    execution = find_part(scope.node, "Execution_Part")
    if execution is None:
        return None

    declared = read_declarations(scope.node)
    shapes = {
        name: bounds
        for name, item in declared.items()
        if item.bounds is not None
        and (bounds := read_constant_bounds(item)) is not None
    }
    scalars = {name for name, item in declared.items() if item.bounds is None}

    def read_term(term: Base) -> str | Base | None:
        if kind_of(term) == "Name":
            return str(term) if str(term).lower() in shapes else term
        if kind_of(term) == "Part_Ref":
            return term
        return None

    def is_elemental(
        value: object, bounds: tuple[tuple[int, int], ...]
    ) -> bool:
        """
        Check whether an expression gives each element from scalars and the
        elements at its own place.

        ``bounds`` are the constant bounds of the array assigned to, which
        every whole array in the expression must have.
        """
        if isinstance(value, (tuple, list)):
            return all(is_elemental(part, bounds) for part in value)

        if not isinstance(value, Base):
            return True

        kind = kind_of(value)
        if kind == "Name":
            return (
                str(value).lower() in scalars
                or shapes.get(str(value).lower()) == bounds
            )

        if kind == "Intrinsic_Function_Reference":
            function = str(value.items[0]).lower()
            arguments = (
                list(list_children(value.items[1]))
                if value.items[1] is not None
                else []
            )
            if (
                function in _CONVERSIONS
                and len(arguments) == 2
                and kind_of(arguments[1]) != "Actual_Arg_Spec"
            ):
                # The kind converted to is a constant wherever it is declared:
                # in a host or a module too.
                arguments = arguments[:1]
            return function in ELEMENTAL and is_elemental(arguments, bounds)

        if kind == "Part_Ref":
            # One element of an array the routine declares, at scalar
            # subscripts: a scalar.
            array = declared.get(str(value.items[0]).lower())
            return (
                array is not None
                and array.bounds is not None
                and all(
                    kind_of(subscript) != "Subscript_Triplet"
                    and is_elemental(subscript, ())
                    for subscript in (
                        list_children(value.items[1])
                        if kind_of(value.items[1]) == "Section_Subscript_List"
                        else (value.items[1],)
                    )
                )
            )

        return kind in _OPERATIONS and is_elemental(
            getattr(value, "items", ()), bounds
        )

    for statement in walk(execution, Fortran2003.Assignment_Stmt):
        target, _operator, value = statement.items
        bounds = (
            shapes.get(str(target).lower())
            if kind_of(target) == "Name"
            else None
        )

        # A statement of its own, on lines of its own.
        if (
            bounds is None
            or len(bounds) < 2
            or getattr(statement, "item", None) is None
        ):
            continue

        extents = [upper - lower + 1 for lower, upper in bounds]
        if not 1 <= math.prod(
            extents
        ) <= SMALL_ARRAY_ELEMENTS or not is_elemental(value, bounds):
            continue

        # One element of the array itself would be read after it was assigned.
        if any(
            str(reference.items[0]).lower() == str(target).lower()
            for reference in walk(value, Fortran2003.Part_Ref)
        ):
            continue

        if inside_loops and not any(
            is_do_construct(above) for above in walk_ancestors(statement)
        ):
            continue

        first, last = get_item_span(statement)
        code = [read_code(line) for line in lines[first - 1 : last]]
        if any(";" in line for line in code) or not code[
            0
        ].lstrip().lower().startswith(str(target).lower()):
            continue

        margin = read_indent(lines[first - 1])
        return Edit(
            first,
            last,
            [
                f"{margin}{rewrite_element(target, place, read_term)} = {rewrite_element(value, place, read_term)}\n"
                for place in list_element_places(bounds)
            ],
        )
    return None


def _is_read_outside(routine: Base, loop: Base, variable: str) -> bool:
    """
    Check whether anything outside ``loop`` may read ``variable`` as the loop
    leaves it.

    Nothing does where every other mention of it stands in a loop that counts
    with it, which sets it first.
    """
    for name in walk(routine, Fortran2003.Name):
        if str(name).lower() != variable:
            continue

        for node in (name, *walk_ancestors(name)):
            if node is loop or (
                kind_of(node) == LOOP and Loop(node).variable == variable
            ):
                break
        else:
            if kind_of(get_parent(name)) not in {
                "Entity_Decl",
                "Entity_Decl_List",
            }:
                return True
    return False


class _Left(NamedTuple):
    """
    The edit that writes a loop which EXIT or CYCLE leave as one that runs to
    its end, and the flags it uses.
    """

    edit: Edit
    flags: list[str]


def _write_left_loop(
    routine: Base,
    statements: Sequence[Base],
    lines: Sequence[str],
    number: int,
) -> _Left | None:
    """
    Build one edit that writes a counted loop which EXIT or CYCLE leave as one
    that runs to its end.

    ``statements`` are searched for such a loop, the innermost first, and
    ``number`` is what the names of its flags end with. The loop

        do k = 1, n
          c = c + 1
          if (k > 3) cycle
          a(k) = 0
        end do

    becomes

        do k = 1, n
          c = c + 1
          if (.not. (k > 3)) then
          a(k) = 0
          end if
        end do

    Returns the edit and the flags it uses, or None where there is no such
    loop. A loop that cannot be written so is left as it is.
    """
    for statement in statements:
        if kind_of(statement) == "If_Construct":
            for _header, part in _read_branches(statement)[0]:
                edit = _write_left_loop(routine, part, lines, number)
                if edit is not None:
                    return edit

        if kind_of(statement) != LOOP:
            continue

        opening, closing = Loop(statement).statement, statement.content[-1]
        inside = Loop(statement).list_body(comments=True)
        edit = _write_left_loop(
            routine,
            [item for item in inside if kind_of(item) != "Comment"],
            lines,
            number,
        )
        if edit is not None:
            return edit

        leaves = _list_loop_jumps(inside)
        variable = Loop(statement).variable

        # One that names a construct may stand in an inner loop, or leave
        # another loop than this one.
        if (
            not leaves
            or variable is None
            or kind_of(closing) != "End_Do_Stmt"
            or any(leave.names_construct() for leave in leaves)
        ):
            continue

        exits = any(leave.kind is JumpKind.EXIT for leave in leaves)
        if exits and _is_read_outside(routine, statement, variable):
            continue

        go, on = (
            f"{Prefix.LOOP_GOES}{number}",
            f"{Prefix.ITERATION_GOES}{number}",
        )
        first = read_line_span(opening)[0]
        margin = read_indent(lines[first - 1]) + INDENT
        used: list[str] = [go] if exits else []

        def write_rest(
            items: Sequence[Base],
            done: int,
            margin: str = margin,
            go: str = go,
            on: str = on,
            used: list[str] = used,
        ) -> list[str] | None:
            """
            Write the statements of the body from here on, with what follows a
            leave under its condition.

            ``done`` is the last line written already. The lines of a
            statement are written once: with a comment after it on its line,
            and with a statement that shares its line.

            Returns None, and the loop stays as it is, where a statement that
            leaves the loop shares its line with another, or stands where it
            cannot be taken out.
            """
            output: list[str] = []
            for position, item in enumerate(items):
                kind = kind_of(item)
                start, stop = (
                    get_item_span(item)
                    if kind == "Comment"
                    else read_line_span(item)
                )
                own = _list_loop_jumps(item)
                if start <= done:
                    if own:
                        return None
                    continue

                text = list(lines[start - 1 : stop])
                if not own:
                    output += text
                    done = stop
                    continue

                if any(
                    kind_of(other) != "Comment"
                    and read_line_span(other)[0] <= stop
                    for other in items[position + 1 :]
                ):
                    return None

                jump = read_jump_kind(item)
                if jump is not None:
                    # Nothing after it runs in this iteration.
                    return output + (
                        [f"{margin}{go} = .false.\n"]
                        if jump is JumpKind.EXIT
                        else []
                    )

                rest = write_rest(items[position + 1 :], stop)
                if rest is None:
                    return None

                follows = any(
                    kind_of(other) != "Comment"
                    for other in items[position + 1 :]
                )
                if kind == "If_Stmt":
                    if own[0].kind is JumpKind.EXIT:
                        return output + [
                            f"{margin}if ({item.items[0]}) then\n",
                            f"{margin}  {go} = .false.\n",
                            *([f"{margin}else\n", *rest] if follows else rest),
                            f"{margin}end if\n",
                        ]

                    return output + (
                        [
                            f"{margin}if (.not. ({item.items[0]})) then\n",
                            *rest,
                            f"{margin}end if\n",
                        ]
                        if follows
                        else rest
                    )

                if kind != "If_Construct" or any(
                    _list_loop_jumps(part)
                    and (
                        read_jump_kind(part[-1])
                        not in {JumpKind.EXIT, JumpKind.CYCLE}
                        or len(_list_loop_jumps(part)) != 1
                    )
                    for _header, part in _read_branches(item)[0]
                ):
                    return None

                for leave in own:
                    line = read_line_span(leave.statement)[0] - start
                    word, cleared = (
                        ("exit", f"{on} = .false.; {go} = .false.")
                        if leave.kind is JumpKind.EXIT
                        else ("cycle", f"{on} = .false.")
                    )
                    text[line] = re.sub(
                        rf"(?i)\b{word}\b", cleared, text[line], count=1
                    )

                if on not in used:
                    used.append(on)

                return output + [
                    f"{margin}{on} = .true.\n",
                    *text,
                    *(
                        [
                            f"{margin}if ({on}) then\n",
                            *rest,
                            f"{margin}end if\n",
                        ]
                        if follows
                        else rest
                    ),
                ]
            return output

        head, tail = read_line_span(opening), read_line_span(closing)
        body = write_rest(inside, head[1])
        if body is None:
            continue

        replacement = [
            *([f"{margin[:-2]}{go} = .true.\n"] if exits else []),
            *lines[head[0] - 1 : head[1]],
            *(
                [f"{margin}if ({go}) then\n", *body, f"{margin}end if\n"]
                if exits
                else body
            ),
            *lines[tail[0] - 1 : tail[1]],
        ]
        return _Left(Edit(head[0], tail[1], replacement), used)
    return None


def _find_reached(
    text: str,
    selected: Selected,
    resolver: Resolver,
    also: Collection[str] = (),
) -> tuple[dict[str, Routine], set[str]]:
    """
    Find the routines of a text that its selected routines reach by calls.

    ``also`` are routines of the text that other sources reach: what they call
    is reached too. Returns the routines of the text by qualified name, such as
    ``walls::flat_visc``, and the qualified names of those reached, the selected
    ones and those of ``also`` among them.
    """
    tree = parse_fortran(text)
    scopes = {scope.qualified: scope for scope in list_accepted_routines(tree)}

    def list_called(qualified: str) -> Iterable[str]:
        scope = scopes[qualified]
        execution = find_part(scope.node, "Execution_Part")
        for call in walk(execution) if execution is not None else ():
            # Calls, and references to functions of the source.
            name = read_called_name(call)
            if name is None:
                continue
            callee = find_called(scope, call, name.lower(), scopes, resolver)
            if callee is not None:
                yield callee.qualified

    seeds = (name for name in scopes if name in selected or name in also)
    return scopes, set(compute_closure(seeds, list_called))


# What ``versions`` keeps a version by: its routine, and either the dummy
# arguments it is without, with ``dummy?`` for each that may be absent, or
# ``dummy->array`` or ``dummy->%fields`` for each element.
VersionKey = tuple[str, frozenset[str]]


def _make_element_version_key(
    callee: Routine, handed: Sequence[HandedElement]
) -> VersionKey:
    """
    Key a version by the array it reads or the fields the caller supplies.

    A field version can serve calls with different arrays.
    """
    return (
        callee.qualified,
        frozenset(
            f"{item.dummy}->{item.array or '%fields'}" for item in handed
        ),
    )


class _Versioning:
    """
    The **Versions** of the routines of a source, and the edits that add them.

    A new version stands right after its routine, under the routine's name with
    a number: ``flat_stress_fort_1`` for ``flat_stress``.
    The number gives a name that neither the source nor ``others``, the texts
    of the project's other sources, have yet: a routine that uses a module
    without ONLY sees the module's versions beside those of its own.
    ``versions`` holds the name of each version made so far, by its
    ``VersionKey``.
    ``kept`` are the ``(routine, array)`` pairs of the automatic arrays that
    ``storage.keep_automatic_arrays`` kept, and gets those of the new versions:
    the internal routines of a version have arrays of their own.
    Only **Pruned copies** need them: a routine whose internal routine has such
    an array gets no version for elements.
    """

    def __init__(
        self,
        lines: list[str],
        versions: dict[VersionKey, str],
        others: Sequence[str],
        kept: set[tuple[str, str]] | None = None,
    ) -> None:
        self.lines, self.versions, self.others = lines, versions, others
        self.kept = set() if kept is None else kept
        self.edits: list[Edit] = []

    def ensure_version(
        self,
        callee: Routine,
        absent: frozenset[str],
        undecided: frozenset[str],
    ) -> str:
        """
        Find the name of the version of ``callee`` without ``absent``, and make
        the version if it is not there yet.

        ``undecided`` are the other dummy arguments that may be absent.

        Raises ``Unchanged`` where a copy of ``callee`` would not compute what
        it computes (see ``versions``), where the statements name an absent
        dummy or the label of a folded branch, or where it would not parse, and
        ValueError where what the absent dummies decide cannot be folded
        away (see ``specialize.Folder``).
        """
        key = (callee.qualified, absent | {f"{name}?" for name in undecided})
        if key not in self.versions:
            reason = find_reason_against_version(callee, self.kept)
            if reason is not None:
                raise Unchanged(reason)

            name = self._find_free_name(callee)
            copy = _copy(callee, self.lines, name, absent, undecided)
            self._add(key, callee, name, copy)
        return self.versions[key]

    def ensure_element_version(
        self, callee: Routine, handed: Sequence[HandedElement]
    ) -> str:
        """
        Find or make the version of ``callee`` for the elements ``handed``.

        Raises ``Unchanged`` where such a version would not read what
        ``callee`` reads (see ``element_versions``).
        """
        key = _make_element_version_key(callee, handed)
        if key not in self.versions:
            name = self._find_free_name(callee)
            self._add(
                key,
                callee,
                name,
                write_element_version(callee, self.lines, name, handed),
            )
        return self.versions[key]

    def write_published(self, callee: Routine, version: str) -> str:
        """
        Write the source with the versions made and ``version`` PUBLIC.

        The module of ``callee`` declares ``version`` PUBLIC whether it is new
        or was made before for a caller of the source (see
        ``_publish_version``).
        """
        return _publish_version(
            "".join(apply_edits(self.lines, self.edits)), callee, version
        )

    def _find_free_name(self, callee: Routine) -> str:
        """Find a name for a new version of ``callee``."""
        base = callee.qualified.rsplit("::", 1)[-1][:_BASE_LENGTH]
        texts = ["".join(self.lines), *self.others]

        candidates = (f"{base}{Prefix.VERSION}{number}" for number in count(1))
        return find_free_name(candidates, texts, self.versions.values())

    def _add(
        self,
        key: VersionKey,
        callee: Routine,
        name: str,
        copy: Sequence[str],
    ) -> None:
        """Add the version ``name`` of ``callee``."""
        self.versions[key] = name

        # The internal routines of the version have arrays of their own.
        original = callee.qualified
        version = f"{original.rpartition('::')[0]}::{name}"
        self.kept |= {
            (version + routine.removeprefix(original), array)
            for routine, array in self.kept
            if routine.startswith(f"{original}::")
        }

        _first, last = read_line_span(callee.node)
        self.edits.append(Edit.insert_after(last, ["\n", *copy]))


class _Reference(NamedTuple):
    """
    A call of a routine with optional dummies: the ``absent`` ones that it
    leaves out, and the ``undecided`` ones, which it or another call in its
    statement gives and which may be absent all the same.
    """

    call: Base
    callee: Routine
    absent: frozenset[str]
    undecided: frozenset[str]

    def try_version(
        self,
        scope: Routine,
        lines: Sequence[str],
        edits: list[Edit],
        versioning: _Versioning,
        reason: str | None,
    ) -> VersionRecord:
        """
        Record a Pruned copy or the reason this call stays.

        Edit a CALL here. Function references share one edit per statement.
        """
        first, _last = read_line_span(find_statement_of(self.call))
        record: VersionRecord = {
            "caller": scope.qualified,
            "callee": self.callee.qualified,
            "line": first,
            "absent": sorted(self.absent),
        }
        if self.undecided:
            record["undecided"] = sorted(self.undecided)

        match = None
        if kind_of(self.call) == "Call_Stmt":
            name = read_called_name(self.call)
            assert name is not None
            line = lines[first - 1]
            match = re.match(rf"(?i)(\s*call\s+){re.escape(name)}\b", line)
            if match is None:
                return {
                    **record,
                    "reason": "the call is not a statement of its own",
                }
        if reason is not None:
            return {**record, "reason": reason}

        try:
            version = versioning.ensure_version(
                self.callee, self.absent, self.undecided
            )
        except (Unchanged, ValueError) as error:
            return {**record, "reason": str(error)}

        if match is not None:
            changed = match.group(1) + version + lines[first - 1][match.end() :]
            edits.append(Edit(first, first, [changed]))
        return {**record, "version": version}


def _list_optional_dummies(node: Base) -> set[str]:
    """List the OPTIONAL **Dummy arguments** of a routine."""
    return {
        name for name, given in read_passing(node).items() if given.is_optional
    }


class _Given(NamedTuple):
    """What the sources show of a variable that a call gives."""

    # Whether it is an allocatable or a pointer.
    may_be_unset: bool = False

    # Whether it is an optional dummy argument, of the caller or its host.
    is_optional: bool = False


class _GivingCall(NamedTuple):
    """A call that gives arguments, with what its names mean."""

    call: Base
    scopes: Scopes

    # The kept automatic arrays (see ``_Versioning``).
    # They are allocatable, but always allocated.
    kept: Collection[tuple[str, str]]

    def may_be_absent(self, actual: Base, takes_unset: bool) -> bool:
        """
        Tell whether the dummy argument that gets ``actual`` may be absent.

        It may where ``actual`` is an optional dummy argument itself, of the
        caller or its host, unless the IFs around the call ask for that one.
        It may also where ``actual`` is not allocated or points at nothing,
        unless the dummy argument is an allocatable or a pointer too, as
        ``takes_unset`` tells.
        Where the sources do not show what ``actual`` is, it may.
        """
        # With the keyword of a function, as in f(a=d%x), fparser reads d%x so.
        if kind_of(actual) == "Proc_Component_Ref":
            actual = parse_alone(Fortran2003.Data_Ref, str(actual))

        if kind_of(actual) not in {"Name", "Part_Ref", "Data_Ref"}:
            # NULL() and the result of a function may point at nothing.
            return not takes_unset and (
                read_call_kind(actual, self.scopes) is not None
                or (
                    kind_of(actual) == "Intrinsic_Function_Reference"
                    and get_reference_name(actual) == "null"
                )
            )

        path = read_path(actual)
        given = None if path is None else self._read_given(path)

        # An element, a section or a substring is there.
        # The result of a function may point at nothing, but not where the
        # function has a type declaration here.
        if kind_of(list_path_parts(actual)[-1]) == "Part_Ref":
            return given is None and not takes_unset

        if path is None or given is None:
            return True

        if given.is_optional and not any(
            _Without(path[0]).decide(condition) is (not value)
            for condition, value in _list_conditions_at(self.call)
        ):
            return True
        return given.may_be_unset and not takes_unset

    def _read_given(self, path: Sequence[str]) -> _Given | None:
        """
        Read what a path of names selects at the call (see
        ``names.read_path``).

        Returns None where the sources do not show it, and for a routine
        without a type declaration here.
        """
        if len(path) > 1:
            declared = self.scopes.find_component(path, self.call)
            return (
                _Given(
                    may_be_unset=any(
                        attribute in declared.attributes
                        for attribute in ("allocatable", "pointer")
                    )
                )
                if isinstance(declared, Declaration)
                else None
            )

        # ASSOCIATE and SELECT TYPE give a name to what is there.
        (name,) = path
        if self.scopes.is_associate_name(name, self.call):
            return _Given()

        lookup = self.scopes.names.look_at(self.call)
        found = lookup.find_meaning(name)

        # An implicitly typed variable that no statement declares.
        if found is None:
            return _Given()

        if not isinstance(found, Declared):
            return None

        modules = self.scopes.names.modules
        scope = modules.read_declaring(found)
        untyped = scope.not_variables - scope.type_specs.keys()
        if found.name in untyped:
            # Named constants, of which enumerators have no type declaration,
            # are there all the same.
            declaring = modules.resolver.find_declaring_node(found)
            constants = collect_constant_names(declaring)
            return _Given() if found.name in constants else None

        return _Given(
            may_be_unset=found.name in scope.allocatables | scope.pointers
            and not self._is_kept(found, lookup),
            is_optional=found.node is not None
            and found.name in _list_optional_dummies(found.node),
        )

    def _is_kept(self, found: Declared, lookup: VisibleNames) -> bool:
        """Tell whether a name is one of the kept automatic arrays."""
        # ``read_scope_name`` names no BLOCK, whose own arrays are never kept.
        if kind_of(found.node) == "Block_Construct":
            return False
        return (lookup.read_scope_name(found), found.name) in self.kept


def _read_optional_reference(
    call: Base,
    callee: Routine,
    read_names: Callable[[], Names],
    kept: Collection[tuple[str, str]],
) -> _Reference | None:
    """
    Find which optional dummies a call leaves out, and which others may be
    absent.

    For ``call s(x, c=z)`` of ``subroutine s(a, b, c)`` with ``b`` and ``c``
    OPTIONAL, ``b`` is absent, and ``c`` may be where the caller's ``z`` is
    optional too (see ``_GivingCall.may_be_absent``).
    The others are read only where one is absent: another call needs no copy.
    ``read_names`` reads the names of the caller, and ``kept`` are the kept
    automatic arrays (see ``_Versioning``).
    Return None if the arguments do not fit or the routine has no optional
    dummy.
    """
    dummies = list_dummy_argument_names(read_header(callee.node))
    optional = _list_optional_dummies(callee.node)
    if not optional:
        return None

    given = pair_arguments(dummies, list_actual_arguments(call)).find_matched()
    if given is None:
        return None

    absent = frozenset(optional - given.keys())
    if not absent:
        return _Reference(call, callee, absent, frozenset())

    names = read_names()
    giving = _GivingCall(call, Scopes(names.scope, names), kept)
    declared = names.modules.read_scope(callee.node)
    taking_unset = declared.allocatables | declared.pointers
    return _Reference(
        call,
        callee,
        absent,
        frozenset(
            name
            for name in optional - absent
            if giving.may_be_absent(given[name], name in taking_unset)
        ),
    )


class _StatementReferences(NamedTuple):
    """References to functions with optional arguments in one statement."""

    statement: Base
    references: list[_Reference]


def _make_optional_versions(
    text: str,
    selected: Selected,
    versions: dict[VersionKey, str],
    also: Collection[str],
    others: Sequence[str],
    kept: set[tuple[str, str]],
) -> tuple[str, list[VersionRecord]]:
    """
    Make one round of versions for the calls that leave out optional
    arguments.

    The calls are those in the routines that ``selected`` and ``also`` reach
    (see ``_find_reached``). ``versions`` holds the versions the text has
    already, and gets the new ones.
    ``kept`` are the kept automatic arrays, and gets those of the new versions
    (see ``_Versioning``).
    ``others`` are the other sources of the project.
    Returns the new text and one record per call, but none for the functions in
    the arguments of a CALL that this round gives a version: the next round has
    theirs.
    """
    lines = text.splitlines(keepends=True)
    resolver = Resolver.read((text, *others))
    scopes, reached = _find_reached(text, selected, resolver, also)
    modules = Modules(resolver)
    read_names = _cache_names(lambda _scope: modules)
    versioning = _Versioning(lines, versions, others, kept)
    edits = versioning.edits
    records: list[VersionRecord] = []
    for qualified in sorted(reached):
        scope = scopes[qualified]
        execution = find_part(scope.node, "Execution_Part")

        references: dict[int, _StatementReferences] = {}

        # The statements whose CALL calls a version since this round.
        # The functions in their arguments wait for the next round, which reads
        # the changed line.
        changed_calls: set[int] = set()
        for call in walk(execution) if execution is not None else ():
            name = read_called_name(call)
            if name is None:
                continue

            callee = find_local_candidate(scope, name.lower(), scopes)
            if callee is None:
                continue

            is_function = kind_of(call) != "Call_Stmt"
            if is_function and (
                kind_of(read_header(callee.node)) != "Function_Stmt"
                # A component, as f(x) of o%f(x).
                or (
                    find_parent_of_kind(call, "Data_Ref") is not None
                    and find_parent_begun_by(call, "Data_Ref") is None
                )
            ):
                continue

            reference = _read_optional_reference(
                call, callee, lambda scope=scope: read_names(scope), kept
            )
            if reference is None:
                continue
            if is_function:
                statement = find_statement_of(call)
                group = references.setdefault(
                    id(statement), _StatementReferences(statement, [])
                )
                group.references.append(reference)
                continue
            if not reference.absent:
                continue

            statement = find_statement_of(call)
            reason = find_reason_in_caller(
                scope, statement, name.lower(), callee, resolver
            )
            record = reference.try_version(
                scope, lines, edits, versioning, reason
            )
            records.append(record)
            if "version" in record:
                changed_calls.add(id(statement))

        # A function of the source that a statement refers to without some of
        # its optional arguments: the reference names the version without them.
        # One statement is rewritten once, for all its references.
        for statement, found in references.values():
            if id(statement) in changed_calls:
                continue

            first, last = read_line_span(statement)
            changed = lines[first - 1 : last]
            substitutions: Counter[str] = Counter()
            start = len(records)
            outcomes: dict[tuple[str, frozenset[str]], VersionRecord] = {}
            for item in found:
                if not item.absent:
                    continue

                callee, absent = item.callee, item.absent
                key = callee.qualified, absent
                if key in outcomes:
                    records.append(outcomes[key].copy())
                    continue

                name = callee.qualified.rsplit("::", 1)[-1]
                reason = (
                    "one statement leaves out different arguments of it"
                    if any(
                        other.callee is callee and other.absent != absent
                        for other in found
                    )
                    else find_reason_in_caller(
                        scope, statement, name, callee, resolver
                    )
                )
                # The statement names one version for all these references.
                undecided = frozenset[str]().union(
                    *(
                        other.undecided
                        for other in found
                        if other.callee is callee
                    )
                )
                record = item._replace(undecided=undecided).try_version(
                    scope, lines, edits, versioning, reason
                )
                outcomes[key] = record
                records.append(record)
                if "version" not in record:
                    continue

                version = record["version"]
                code = Code(changed)
                pattern = compile_name_pattern(name, r"(?=\s*\()")
                for match, _opening, _closing in code.list_references(
                    pattern, skip_components=True
                ):
                    code.change(match.start(), match.end(), version)
                    substitutions[version] += 1
                changed = code.write_lines()

            # A continuation between the name and "(" leaves that reference
            # untouched, even if another call on the same statement changed.
            for record in records[start:]:
                if "version" not in record:
                    continue

                version = record["version"]
                if substitutions[version]:
                    substitutions[version] -= 1
                else:
                    del record["version"]
                    record["reason"] = "a continuation splits the reference"

            if changed != lines[first - 1 : last]:
                edits.append(Edit(first, last, changed))
    return "".join(apply_edits(lines, edits)), records


def _cache_names(
    read_modules: Callable[[Routine], Modules],
) -> Callable[[Routine], Names]:
    """Read Names once per routine node in one round of versions."""
    known: dict[int, Names] = {}

    def read_names(scope: Routine) -> Names:
        if id(scope.node) not in known:
            known[id(scope.node)] = Names(scope, read_modules(scope))
        return known[id(scope.node)]

    return read_names


def _make_element_versions(
    text: str,
    selected: Selected,
    versions: dict[VersionKey, str],
    also: Collection[str],
    others: Sequence[str],
) -> tuple[str, list[ElementVersionRecord]]:
    """
    Make one round of versions for the calls that hand elements of arrays of
    derived type to routines of the text (see ``element_versions``).

    The calls are those in the routines that ``selected`` and ``also`` reach.
    ``versions`` holds the versions the text has already, and gets the new
    ones.
    ``others`` are the other sources of the project, where the modules that
    the routines use are found.
    Returns the new text and one record per call.
    """
    lines = text.splitlines(keepends=True)
    modules = Modules.read(text, others)
    scopes, reached = _find_reached(text, selected, modules.resolver, also)
    versioning = _Versioning(lines, versions, others)
    read_names = _cache_names(lambda _scope: modules)
    records: list[ElementVersionRecord] = []
    edits: list[Edit] = []
    for qualified in sorted(reached):
        scope = scopes[qualified]
        edits += version_element_calls(
            scope,
            lines,
            lambda _call, name, scope=scope: find_local_candidate(
                scope, name, scopes
            ),
            read_names,
            versioning.ensure_element_version,
            records,
        ).values()
    return "".join(apply_edits(lines, [*versioning.edits, *edits])), records


class _Pointed(NamedTuple):
    """
    A loop whose body points a pointer at the element its variable selects: the
    loop, the statement, the variable.
    """

    loop: Base
    statement: Base
    variable: str


def _replace_element_pointer(
    scope: Routine, lines: Sequence[str]
) -> Edit | None:
    """
    Build an edit that writes ``p%field`` as ``points(i)%field`` where
    ``p => points(i)`` opens the body of i's loop.

    The loop

        do i = 1, n
          p => points(i)
          res(i) = p%v
        end do

    becomes

        do i = 1, n
          res(i) = points(i)%v
        end do

    The pointer is a local scalar pointer that is used for nothing but its
    fields, and only in loops whose body it opens by such a statement, at the
    top level, pointing at the element the loop variable selects. One loop is
    rewritten per call. Returns None where the routine has no such pointer.
    """
    execution = find_part(scope.node, "Execution_Part")

    # A pointer that leaves the routine, or that a routine inside it names,
    # points at what it is set to.
    dummies = collect_escaping_names(scope.node) | {
        str(name).lower()
        for name in walk(
            find_part(scope.node, "Internal_Subprogram_Part") or (),
            Fortran2003.Name,
        )
    }

    pointers: set[str] = set()
    for declaration in list_type_declarations(scope.node):
        attributes = {item.upper() for item in declaration.attributes}
        if "POINTER" in attributes and "SAVE" not in attributes:
            pointers |= {
                name
                for entity in declaration.entities
                if find_entity_bounds(entity) is None
                and (name := read_entity_name(entity)) not in dummies
            }

    if execution is None or not pointers:
        return None

    opened: dict[str, list[_Pointed]] = {}
    for loop in walk(execution, Fortran2003.Block_Nonlabel_Do_Construct):
        variable = Loop(loop).variable
        if variable is None:
            continue

        for statement in loop.content:
            if (
                kind_of(statement) == "Pointer_Assignment_Stmt"
                and str(statement.items[0]).lower() in pointers
            ):
                target = statement.items[2]
                if (
                    kind_of(target) == "Part_Ref"
                    and kind_of(target.items[0]) == "Name"
                    and [
                        str(item).lower()
                        for item in getattr(target.items[1], "items", ())
                    ]
                    == [variable]
                ):
                    opened.setdefault(
                        str(statement.items[0]).lower(), []
                    ).append(_Pointed(loop, statement, variable))

    for name, places in sorted(opened.items()):
        assignments = [
            item
            for item in walk(execution)
            if kind_of(item) == "Pointer_Assignment_Stmt"
            and str(item.items[0]).lower() == name
        ]
        uses = [
            item
            for item in walk(execution)
            if kind_of(item) == "Name"
            and str(item).lower() == name
            and not any(
                item is assignment.items[0] for assignment in assignments
            )
        ]
        fields = [
            item
            for item in walk(execution)
            if kind_of(item) == "Data_Ref"
            and kind_of(item.items[0]) == "Name"
            and str(item.items[0]).lower() == name
        ]
        spans = [
            (read_line_span(statement)[1], read_line_span(loop)[1])
            for loop, statement, _variable in places
        ]
        if (
            len(assignments) != len(places)
            or len(uses) != len(fields)
            or not all(
                any(
                    after < get_item_span(find_statement_of(item))[0] <= stop
                    for after, stop in spans
                )
                for item in fields
            )
        ):
            continue

        loop, statement, variable = places[0]
        first, last = read_line_span(statement)
        stop = read_line_span(loop)[1]
        if any(
            other is not statement and first <= read_line_span(other)[0] <= stop
            for other in assignments
        ):
            continue

        element = f"{statement.items[2].items[0]}({variable})"
        pattern = compile_name_pattern(name, r"(\s*%)")

        def replace_pointer(
            code: str,
            pattern: re.Pattern[str] = pattern,
            element: str = element,
        ) -> str:
            return pattern.sub(lambda found: element + found.group(1), code)

        return Edit.replace_with_origins(
            first,
            stop,
            list(
                enumerate(
                    change_outside_literals(lines[last:stop], replace_pointer),
                    last + 1,
                )
            ),
        )
    return None


def _is_variable(node: Base) -> bool:
    """
    Check whether an expression is a variable, or a component of one or of an
    element that names or integers select.

    ``x``, ``w%count`` and ``points(m)%component`` are; ``a(m)`` and
    ``points(m + 1)%component`` are not. Reading it again reads the same
    value: nothing in it is computed.
    """
    if kind_of(node) == "Name":
        return True

    # The component of a function's result cannot be written so: what stands
    # before a ``%`` with subscripts is an element of an array.
    return kind_of(node) == "Data_Ref" and all(
        kind_of(part) == "Name"
        or (
            kind_of(part) == "Part_Ref"
            and kind_of(part.items[0]) == "Name"
            and all(
                kind_of(item) in {"Name", "Int_Literal_Constant"}
                for item in list_subscripts(part)
            )
        )
        for part in node.items
    )


def _rewrite_select_case(
    scope: Routine, lines: Sequence[str], modules: Modules
) -> Edit | None:
    """
    Build an edit that writes one SELECT CASE construct of the routine as an IF
    construct.

    The construct

        select case (k)
        case (1)
          x = 1
        case (2:3, 7)
          x = 2
        case default
          x = 0
        end select

    becomes

        if (k == (1)) then
          x = 1
        else if ((k >= (2) .and. k <= (3)) .or. k == (7)) then
          x = 2
        else
          x = 0
        end if

    Each CASE becomes a condition on the selector, which is evaluated once per
    condition: that is done where the selector is a variable or a component of
    one (``points(m)%component``). A CASE DEFAULT becomes the ELSE, wherever it
    stands, since no two cases share a value. A LOGICAL selector and one of
    unknown type stay (see ``compares_by_equality``). ``modules`` is what the
    names of the routine may come from. Returns None where the routine has no
    construct that can be written so.
    """
    execution = find_part(scope.node, "Execution_Part")
    for construct in walk(execution) if execution is not None else ():
        if kind_of(construct) != "Case_Construct":
            continue

        # The comments above the construct stay where they are.
        opening, *statements = list_parts_past_comments(construct)
        choice = get_selector(opening)
        if not _is_variable(choice) or get_construct_name(opening) is not None:
            continue

        selector = str(choice)
        cases: list[tuple[Base, list[Base]]] = []
        default: tuple[Base, list[Base]] | None = None
        current: tuple[Base, list[Base]] | None = None
        for item in statements[:-1]:
            if kind_of(item) == "Case_Stmt":
                current = (item, [])
                if list_case_values(item) is None:
                    default = current
                else:
                    cases.append(current)
            elif current is not None and not (
                kind_of(item) == "Comment"
                and get_item_span(item)[0] == read_line_span(current[0])[0]
            ):
                current[1].append(item)

        # The selector and the values of the cases have the same type.
        values = [
            bound
            for case, _body in cases
            for value in list_case_values(case) or ()
            for bound in get_case_range(value)
            if bound is not None
        ]
        if cases and not compares_by_equality(
            [choice, *values], Scopes(scope, Names(scope, modules))
        ):
            continue

        # A statement on its CASE's line, after a semicolon, cannot be written
        # without the CASE.
        if any(
            kind_of(item) != "Comment"
            and read_line_span(item)[0] == read_line_span(case)[0]
            for case, body in (
                *cases,
                *((default,) if default is not None else ()),
            )
            for item in body
        ):
            continue

        # What stands ahead of the first CASE goes above the IF.
        # There, ``!$fort host`` would speak of the loop around the construct.
        start = read_line_span(opening)[1] + 1
        stop = min(
            read_line_span(item)[0]
            for item in statements
            if kind_of(item) != "Comment"
        )
        ahead = [(number, lines[number - 1]) for number in range(start, stop)]
        if any(line.split() == ["!$fort", "host"] for _, line in ahead):
            continue

        def write_condition(case: Base, selector: str = selector) -> str:
            terms: list[str] = []
            for value in list_case_values(case) or ():
                if kind_of(value) == "Case_Value_Range":
                    low, high = get_case_range(value)
                    parts = (
                        [f"{selector} >= ({low})"] if low is not None else []
                    ) + (
                        [f"{selector} <= ({high})"] if high is not None else []
                    )
                    terms.append("(" + " .and. ".join(parts) + ")")
                else:
                    terms.append(f"{selector} == ({value})")
            return " .or. ".join(terms)

        def emit_body(
            case: Base, items: Iterable[Base]
        ) -> list[tuple[int, str]]:
            # Lines are written whole and once: the second statement of a line,
            # or the comment after a statement, is written with it.
            emitted: list[tuple[int, str]] = []
            _, written = read_line_span(case)
            for item in items:
                start, stop = read_line_span(item)

                # The parser puts the comments above a construct into it, so
                # its lines start at the first of them.
                comments = [
                    get_item_span(child)[0]
                    for child in list_children(item)
                    if kind_of(child) == "Comment"
                ]
                start = min([start, *comments])
                for number in range(max(start, written + 1), stop + 1):
                    emitted.append((number, lines[number - 1]))
                    written = number
            return emitted

        first, last = read_line_span(construct)
        indent = read_indent(lines[first - 1])

        # Each line with the line it comes from: the default moves to the end.
        # The IF comes from the SELECT CASE statement, whose selector it reads.
        output: list[tuple[int, str]] = list(ahead)
        for position, (case, body) in enumerate(cases):
            origin, branch = (
                (first, "if")
                if position == 0
                else (read_line_span(case)[0], "else if")
            )
            output.append(
                (origin, f"{indent}{branch} ({write_condition(case)}) then\n")
            )
            output += emit_body(case, body)

        if default is not None:
            case, body = default
            if cases:
                output.append((read_line_span(case)[0], f"{indent}else\n"))
            output += emit_body(case, body)

        if cases:
            output.append((last, f"{indent}end if\n"))
        return Edit.replace_with_origins(first, last, output)
    return None


class _Move(NamedTuple):
    """
    An edit that was applied: the lines it replaced, and how many lines it added
    to the text.
    """

    first: int
    last: int
    added: int


def _move_line(line: int, moves: Iterable[_Move]) -> int:
    """
    Find where a line of the text is after the edits made since, in their
    order.

    Raises ValueError where one of the edits replaced the line.
    """
    for first, last, added in moves:
        if line > last:
            line += added
        elif line >= first:
            raise ValueError("A rewrite changed lines of another routine")
    return line


def _parse_alone(lines: Sequence[str], first: int, last: int) -> Base:
    """
    Parse the routine on lines ``first`` to ``last`` on its own, at the same
    line numbers, and return its node.
    """
    tree = parse_fortran_once(
        "\n" * (first - 1) + "".join(lines[first - 1 : last])
    )
    (node,) = (
        item
        for item in list_children(tree)
        if kind_of(item) in {"Subroutine_Subprogram", "Function_Subprogram"}
    )
    return node


@dataclass
class _Step:
    """
    A routine that is rewritten one step at a time: as it was parsed last, in
    the lines and text of its source.
    """

    scope: Routine
    lines: list[str]
    text: str

    # Whether the routine is a selected one: it keeps its RETURN statements and
    # its loops without control.
    selected: bool

    # What the modules that the routine's names may come from declare.
    modules: Modules

    @property
    def execution(self) -> Base | None:
        return find_part(self.scope.node, "Execution_Part")

    def find_loop_number(self) -> int:
        """Find the next number shared by loop flags and counters."""
        return Numbered.start_after(
            Prefix.LOOP_GOES, self.text, Prefix.ITERATION_GOES, Prefix.LOOP_TRIP
        ).next


class _Rewrite(NamedTuple):
    """
    A step of rewriting a routine: its edits and its record; no edits where the
    record says why it has none.
    """

    edits: list[Edit]
    record: RewriteRecord


class _Rule(NamedTuple):
    """One rewrite to try, and whether selected routines get it too."""

    apply: Callable[[_Step], _Rewrite | None]
    selected_too: bool = True


def _rewrite_one(
    key: Literal["pointer", "cases", "associate", "elements"],
    find: Callable[[_Step], Edit | None],
) -> _Rule:
    """Make a rule that records the first line of one edit."""

    def apply(step: _Step) -> _Rewrite | None:
        edit = find(step)
        if edit is None:
            return None
        record: RewriteRecord = {"routine": step.scope.qualified}
        record[key] = edit.first
        return _Rewrite([edit], record)

    return _Rule(apply)


def _write_association(step: _Step) -> Edit | None:
    if step.execution is None:
        return None
    return write_out_association(
        step.execution, step.lines, step.scope, step.modules
    )


def _find_followed(step: _Step) -> Base | None:
    """
    Find the execution part of a routine, None where the ways that control
    takes through it are not known, so that no jump in it can be written anew.
    """
    execution = step.execution
    if execution is None or isinstance(list_jumps(execution), UnknownPart):
        return None
    return execution


def _try_left_rule(step: _Step) -> _Rewrite | None:
    """
    Try to write a counted loop that EXIT or CYCLE leave as one that runs to
    its end, and declare its flags.
    """
    execution = _find_followed(step)
    left = (
        _write_left_loop(
            step.scope.node,
            list(execution.content),
            step.lines,
            step.find_loop_number(),
        )
        if execution is not None
        else None
    )
    if left is None:
        return None

    edits = (
        [
            left.edit,
            declare(
                step.scope.node,
                step.lines,
                [f"logical :: {flag}" for flag in left.flags],
            ),
        ]
        if left.flags
        else [left.edit]
    )
    return _Rewrite(
        edits, {"routine": step.scope.qualified, "left": left.edit.first}
    )


def _try_returns_rule(step: _Step) -> _Rewrite | None:
    """
    Try to take one RETURN out of the routine, or all of them with a flag that
    says one was reached.
    """
    execution = _find_followed(step)
    if execution is None or not _count_returns(execution):
        return None

    record: RewriteRecord = {"routine": step.scope.qualified, "returns": True}
    found = _take_out_return(list(execution.content), step.lines)
    if found is not None and not isinstance(found, str):
        return _Rewrite([found], record)

    # Where the statements after a RETURN cannot simply become a branch, a flag
    # says it was reached.
    flag = Numbered.start_after(Prefix.RETURNED, step.text).take_name()
    flagged = _flag_returns(list(execution.content), step.lines, flag)
    if flagged is None:
        return _Rewrite(
            [],
            {
                "routine": step.scope.qualified,
                "reason": found or "a RETURN stays",
            },
        )

    start, stop = read_line_span(execution)
    indent = read_indent(step.lines[start - 1])
    return _Rewrite(
        [
            Edit(start, stop, [f"{indent}{flag} = .false.\n", *flagged]),
            declare(step.scope.node, step.lines, [f"logical :: {flag}"]),
        ],
        record,
    )


def _try_capped_rule(step: _Step) -> _Rewrite | None:
    """
    Try to write a loop without control that counts to a cap as a counted
    loop, and declare its flag and its counter.
    """
    execution = _find_followed(step)
    found = (
        _write_counted_loop(
            list(execution.content),
            step.lines,
            step.find_loop_number(),
            Scopes(step.scope, Names(step.scope, step.modules)),
        )
        if execution is not None
        else None
    )
    if isinstance(found, str):
        return _Rewrite([], {"routine": step.scope.qualified, "reason": found})

    if found is None:
        return None

    declared = declare(
        step.scope.node,
        step.lines,
        [f"logical :: {found.flag}", f"integer :: {found.trip}"],
    )
    return _Rewrite(
        [found.edit, declared],
        {"routine": step.scope.qualified, "loop": found.edit.first},
    )


_RULES = (
    _rewrite_one(
        "pointer", lambda step: _replace_element_pointer(step.scope, step.lines)
    ),
    _rewrite_one(
        "cases",
        lambda step: _rewrite_select_case(step.scope, step.lines, step.modules),
    ),
    _rewrite_one("associate", _write_association),
    _Rule(_try_left_rule),
    _rewrite_one(
        "elements",
        lambda step: _write_element_assignments(
            step.scope, step.lines, inside_loops=step.selected
        ),
    ),
    _Rule(_try_returns_rule, selected_too=False),
    _Rule(_try_capped_rule, selected_too=False),
)


def _rewrite(step: _Step) -> _Rewrite | None:
    """
    Find the next step of rewriting a routine: that of the first rule of
    ``_RULES`` that has one.

    Returns None where there is none. A step without edits says in its record
    why a rewrite cannot be made; the routine gets no more of them then.
    """
    for rule in _RULES:
        if rule.selected_too or not step.selected:
            made = rule.apply(step)
            if made is not None:
                return made
    return None


def _apply_step(lines: list[str], edits: Sequence[Edit]) -> str:
    """
    Apply the edits of a step to ``lines``, in place, and return the new text.

    They are traced only where each says where its lines come from. Traced
    without that, the lines that a step adds inside a loop, such as an END IF,
    would all come from the loop's first line (see ``_Origins``): comparing
    the texts gives them lines nearby.
    """
    if all(edit.origins is not None for edit in edits):
        return "".join(apply_edits(lines, edits))

    for edit in sorted(edits, reverse=True):
        lines[edit.first - 1 : edit.last] = edit.lines
    return "".join(lines)


class _RecordKey(NamedTuple):
    """One rewrite, or one of several calls with the same outcome."""

    outcome: str
    occurrence: int


def _make_record_key(
    record: Mapping[str, object], counts: Counter[str], index: int
) -> _RecordKey:
    """
    A call that stays keeps its place among like calls even when its line
    moves. Count them afresh in each round. Calls rewritten to use versions
    are seen only once, even when nested calls take separate rounds.
    """
    if "version" in record:
        return _RecordKey("version", index)

    outcome = repr(
        {key: record[key] for key in sorted(record) if key != "line"}
    )
    if "caller" in record:
        counts[outcome] += 1
    return _RecordKey(outcome, counts[outcome])


def prepare_helpers(
    text: str,
    routines: RoutinePatterns,
    also: Collection[str] = (),
    versions: dict[VersionKey, str] | None = None,
    others: Sequence[str] = (),
    kept: set[tuple[str, str]] | None = None,
) -> tuple[str, list[HelperRecord]]:
    """
    Rewrite what the selected routines call so that their nests can take it
    in.

    ``routines`` are the selected ``module::name`` patterns.
    ``also`` are the qualified names of routines of the text that are called
    from other sources by what is selected there: they are rewritten like those
    the selected routines of the text call.
    ``versions`` holds the versions the text has already (see
    ``_Versioning``), and gets those made here.
    ``others`` are the other sources of the project: the modules that the
    routines use are found there, and no version takes a name they have.
    ``kept`` are the kept automatic arrays, and gets those of the versions made
    here (see ``_Versioning``).

    Returns the new text and one record per rewrite, each with a ``reason``
    instead where the rewrite cannot be made:

    - optional versions: ``caller``, ``callee``, ``line``, ``absent`` and the
      ``version`` called now;
    - versions for elements: ``handed`` in place of ``absent`` (see
      ``element_versions``);
    - RETURN statements taken out: ``routine`` and ``returns``;
    - counted loops: ``routine`` and ``loop``.
    """
    selected = Selected.make(routines)
    if not also and not selected.may_hold(text):
        return text, []

    by_call: dict[_RecordKey, VersionRecord] = {}
    by_element: dict[_RecordKey, ElementVersionRecord] = {}
    if versions is None:
        versions = {}
    if kept is None:
        kept = set()

    # Each record names a line of the text as given.
    given = GivenLines(text)
    for _round in range(_ROUNDS):
        text, handing = _make_element_versions(
            text, selected, versions, also, others
        )
        handing = given.write_given_lines_and_follow(handing, text)
        text, found = _make_optional_versions(
            text, selected, versions, also, others, kept
        )
        found = given.write_given_lines_and_follow(found, text)

        counts: Counter[str] = Counter()
        for element in handing:
            key = _make_record_key(element, counts, len(by_element))
            by_element[key] = element
        for call in found:
            key = _make_record_key(call, counts, len(by_call))
            by_call[key] = call

        if not any("version" in record for record in [*found, *handing]):
            break

    records: list[HelperRecord] = [*by_call.values(), *by_element.values()]

    # The rewrites of a routine change its own lines only, and do not change
    # what it calls: one routine is rewritten after the other, and parsed alone
    # again after each rewrite.
    # Its hosts and the modules keep the declarations they had.
    modules = Modules.read(text, others)
    scopes, reached = _find_reached(text, selected, modules.resolver, also)
    moves: list[_Move] = []
    for qualified in sorted(reached):
        first, last = (
            _move_line(line, moves)
            for line in read_line_span(scopes[qualified].node)
        )
        node = scopes[qualified].node if not moves else None
        for _round in range(_ROUNDS):
            lines = text.splitlines(keepends=True)
            if node is None:
                node = _parse_alone(lines, first, last)
            made = _rewrite(
                _Step(
                    Routine(qualified, node, scopes[qualified].hosts),
                    lines,
                    text,
                    qualified in selected,
                    modules,
                )
            )
            if made is None:
                break

            records.append(given.write_given_line(made.record))
            if not made.edits:
                break

            for edit in sorted(made.edits, reverse=True):
                added = len(edit.lines) - (edit.last - edit.first + 1)
                moves.append(_Move(edit.first, edit.last, added))
                last += added
            text, node = _apply_step(lines, made.edits), None
            given.follow(text)
        else:
            raise ValueError(
                f"The routines that {qualified} calls take more than {_ROUNDS} rewrites"
            )

    # Steps that are not traced may stand between those that are.
    given.note_whole_change()
    return text, records


class _Resolved(NamedTuple):
    """The resolver of texts, and the texts as they were when it was made."""

    texts: list[str]
    resolver: Resolver


class _Elsewhere[Source: Hashable]:
    """
    The module routines that the names of a project's routines mean where their
    own source has none.

    It answers for the texts as they are when it is asked: one is made for
    each look through them.
    """

    def __init__(self, texts: Mapping[Source, str]) -> None:
        self.routines = ModuleRoutines(texts)
        self._resolved: _Resolved | None = None

    def read_resolver(self) -> Resolver:
        """
        Read the resolver of the texts as they are: anew where a text changed.
        """
        texts = list(self.routines.texts.values())
        if self._resolved is None or any(
            text is not kept
            for text, kept in zip(texts, self._resolved.texts, strict=True)
        ):
            self._resolved = _Resolved(texts, Resolver.read(texts))
        return self._resolved.resolver


class _VersionElsewhere[Source: Hashable](NamedTuple):
    """
    A version that changed the text of another source: a new one, or one made
    before that the source declares PUBLIC only now.
    """

    source: Source

    # The version's qualified name: ``walls::weighted_fort_1``.
    qualified: str


@dataclass
class _ElementsElsewhere[Source: Hashable]:
    """
    What the calls of one routine that hand elements to routines of other
    modules change, gathered while they are versioned.
    """

    # The edits of the routine's lines.
    edits: list[Edit] = field(default_factory=list)

    # The USE statements that the routine needs.
    used: list[str] = field(default_factory=list)

    # The ``id`` of each statement that the edits cover.
    statements: set[int] = field(default_factory=set)

    # Their sources are rewritten again.
    changed: list[_VersionElsewhere[Source]] = field(default_factory=list)

    records: list[ElementVersionRecord] = field(default_factory=list)


def _make_element_versions_elsewhere[Source: Hashable](
    scope: Routine,
    source: Source,
    texts: dict[Source, str],
    elsewhere: _Elsewhere[Source],
    versions: dict[Source, dict[VersionKey, str]],
    selected: Selected,
) -> _ElementsElsewhere[Source]:
    """
    Make the calls of a routine that hand elements to routines of other
    modules pass indices or fields to versions (see ``element_versions``).

    ``scope`` is the routine, of ``source``.
    A version goes in the routine's source, which declares it PUBLIC, and
    ``texts`` gets the new text of that source.
    A selected routine gets no version: the edits of a description name it.
    In the same source only field versions are made across modules. Their
    edits wait with the caller's so both use the same line numbers.
    A call stays where ``scope`` names the module of the version otherwise
    (see ``versions.check_module_usable``).
    """
    lines = texts[source].splitlines(keepends=True)
    defined: dict[str, ModuleDefinition[Source]] = {}

    def find(call: Base, name: str) -> Routine | None:
        definition = elsewhere.routines.find_definition(
            scope, call, name, elsewhere.read_resolver()
        )
        if definition is None:
            return None

        defined[definition.routine.qualified] = definition
        return definition.routine

    def read_modules(routine: Routine) -> Modules:
        definition = defined.get(routine.qualified)
        home = definition.source if definition is not None else source
        return Modules.read(texts[home], _list_other_texts(texts, home))

    result: _ElementsElsewhere[Source] = _ElementsElsewhere()

    def ensure(callee: Routine, handed: Sequence[HandedElement]) -> str:
        definition = defined[callee.qualified]
        reason = _find_reason_for_no_version(
            definition, source, selected, fields=bool(handed[0].fields)
        )
        if reason is not None:
            raise Unchanged(reason)
        check_module_usable(scope, definition.module)

        other = definition.source
        if other != source:
            # Earlier versions may have moved the callee in its source.
            callee = {
                item.qualified: item
                for item in list_routines(parse_fortran(texts[other]))
            }[callee.qualified]

        versioning = _make_versioning_of(texts, versions, other)
        version = versioning.ensure_element_version(callee, handed)
        if other == source:
            # Apply both edits together against the original line numbers.
            changed = bool(versioning.edits)
            if changed:
                result.edits.extend(versioning.edits)
                result.edits.append(declare_public(lines, callee, version))
        else:
            published = versioning.write_published(callee, version)
            changed = published != texts[other]
            texts[other] = published

        if changed:
            result.changed.append(
                _VersionElsewhere(other, f"{definition.module}::{version}")
            )
        add_use(result.used, scope, definition.module, version)
        return version

    edits = version_element_calls(
        scope, lines, find, _cache_names(read_modules), ensure, result.records
    )
    result.edits.extend(edits.values())
    result.statements.update(edits)
    return result


def _publish_version(text: str, callee: Routine, version: str) -> str:
    """
    Write ``text`` with the version of a module routine declared PUBLIC, right
    before the module's CONTAINS.

    The line added is ``public :: flat_stress_fort_1`` for that version. A
    text that has such a line already is returned as it is.
    """
    if re.search(
        rf"(?im)^[ \t]*public[ \t]*::[ \t]*{re.escape(version)}[ \t]*$", text
    ):
        return text

    lines = text.splitlines(keepends=True)
    return "".join(apply_edits(lines, [declare_public(lines, callee, version)]))


def _list_other_texts[Source: Hashable](
    texts: Mapping[Source, str], source: Source
) -> list[str]:
    """List the texts of the sources other than ``source``."""
    return [text for key, text in texts.items() if key != source]


def _find_reason_for_no_version[Source: Hashable](
    definition: ModuleDefinition[Source],
    source: Source,
    selected: Selected,
    *,
    fields: bool = False,
) -> str | None:
    """
    Find why a routine of another module gets no version for a caller of
    ``source``.

    Returns None where it may get one.
    """
    if definition.source == source and not fields:
        return "the routine is of another module of the same source"
    if definition.routine.qualified in selected:
        return (
            "the routine is selected, in another source: the edits of a "
            "description name it there"
        )
    return None


def _make_versioning_of[Source: Hashable](
    texts: Mapping[Source, str],
    versions: Mapping[Source, dict[VersionKey, str]],
    source: Source,
) -> _Versioning:
    """Make the ``_Versioning`` of one source of a project, as it stands."""
    return _Versioning(
        texts[source].splitlines(keepends=True),
        versions[source],
        _list_other_texts(texts, source),
    )


def prepare_helpers_across[Source: Hashable](
    texts: Mapping[Source, str],
    routines: RoutinePatterns,
    kept: set[tuple[str, str]] | None = None,
) -> tuple[dict[Source, str], list[tuple[Source, HelperRecord]]]:
    """
    Run ``prepare_helpers`` on the sources of a project, and follow the calls
    that lead from one of them into another.

    ``texts`` are the sources, by whatever names them, and ``routines`` the
    selected ``module::name`` patterns.
    ``kept`` are the kept automatic arrays, and gets those of the versions (see
    ``_Versioning``).
    Returns the new texts and the records, each with its source.

    A routine that the selected routines of another source reach by calls is
    rewritten like one they reach in their own.
    A call of a routine of another module calls its version where one serves
    the call, which the module declares PUBLIC and the calling routine names in
    a USE statement of its own (see the module's description for the calls and
    names that are followed).
    """
    if kept is None:
        kept = set()

    selected = Selected.make(routines)
    texts = dict(texts)
    also: dict[Source, set[str]] = {source: set() for source in texts}
    versions: dict[Source, dict[VersionKey, str]] = {
        source: {} for source in texts
    }
    records: dict[Source, dict[_RecordKey, HelperRecord]] = {
        source: {} for source in texts
    }
    given = {source: GivenLines(text) for source, text in texts.items()}

    def keep(source: Source, found: Iterable[HelperRecord]) -> None:
        # A source is rewritten again when another reaches more of it: what
        # stays is found again, on a line that may have moved.
        for record in found:
            key = _make_record_key(record, counts[source], len(records[source]))
            records[source].setdefault(
                key, given[source].write_given_line(record)
            )

    pending = set(texts)
    for _round in range(_ROUNDS):
        counts = {source: Counter[str]() for source in texts}
        for source in [item for item in texts if item in pending]:
            given[source].follow(texts[source])
            texts[source], found = prepare_helpers(
                texts[source],
                selected,
                also[source],
                versions[source],
                _list_other_texts(texts, source),
                kept,
            )
            keep(source, found)

        pending = set()
        elsewhere = _Elsewhere(texts)
        for source in texts:
            text = texts[source]
            if not also[source] and not selected.may_hold(text):
                continue

            given[source].follow(text)

            lines = text.splitlines(keepends=True)
            scopes, reached = _find_reached(
                text, selected, elsewhere.read_resolver(), also[source]
            )
            edits: list[Edit] = []
            for qualified in sorted(reached):
                scope = scopes[qualified]
                execution = find_part(scope.node, "Execution_Part")

                # The calls that hand elements to routines of other modules.
                handing = _make_element_versions_elsewhere(
                    scope, source, texts, elsewhere, versions, selected
                )
                keep(source, handing.records)
                edits += handing.edits
                used: list[str] = list(handing.used)
                for changed in handing.changed:
                    also[changed.source].add(changed.qualified)
                    pending.add(changed.source)

                for call in walk(execution) if execution is not None else ():
                    written = read_called_name(call)
                    if written is None:
                        continue

                    # A statement that hands elements calls a version.
                    # Its optional arguments wait for the next round.
                    if id(find_statement_of(call)) in handing.statements:
                        continue

                    name = written.lower()
                    resolver = elsewhere.read_resolver()
                    if (
                        find_called(scope, call, name, scopes, resolver)
                        is not None
                    ):
                        continue

                    resolved = elsewhere.routines.resolve_call(
                        scope, call, name, resolver
                    )
                    if resolved is None:
                        continue

                    definition, reason = resolved
                    other, callee, module = definition
                    if (
                        reason is None
                        and callee.qualified not in also[other]
                        and callee.qualified not in selected
                    ):
                        also[other].add(callee.qualified)
                        pending.add(other)

                    if kind_of(call) != "Call_Stmt":
                        continue

                    reference = _read_optional_reference(
                        call,
                        callee,
                        lambda scope=scope, resolver=resolver: Names(
                            scope, Modules(resolver)
                        ),
                        kept,
                    )
                    if reference is None or not reference.absent:
                        continue

                    reason = reason or _find_reason_for_no_version(
                        definition, source, selected
                    )
                    versioning = _make_versioning_of(texts, versions, other)
                    record = reference.try_version(
                        scope, lines, edits, versioning, reason
                    )
                    keep(source, [record])
                    if "version" not in record:
                        continue

                    version = record["version"]
                    published = versioning.write_published(callee, version)
                    if published != texts[other]:
                        texts[other] = published
                        also[other].add(f"{module}::{version}")
                        pending.add(other)

                    add_use(used, scope, module, version)

                if used:
                    last = read_line_span(read_header(scope.node))[1]
                    margin = read_indent(lines[last - 1]) + INDENT
                    edits.append(
                        Edit.insert_after(
                            last, [f"{margin}{line}\n" for line in used]
                        )
                    )
            if edits:
                texts[source] = "".join(apply_edits(lines, edits))
                pending.add(source)

        if not pending:
            break
    else:
        raise ValueError(
            f"The calls between the sources take more than {_ROUNDS} rounds of rewrites"
        )
    return texts, [
        (source, record)
        for source in texts
        for record in records[source].values()
    ]
