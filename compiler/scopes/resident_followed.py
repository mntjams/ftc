"""
The routines that selected code calls: which are looked at like it, and what the
others do with arrays.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple, NotRequired, TypedDict

from fparser.two.Fortran2003 import Name
from fparser.two.utils import Base, walk

from compiler.frontend.syntax import (
    collect_other_names,
    find_statement_of,
    get_designator,
    get_item_span,
    kind_of,
    list_children,
    walk_ancestors,
)
from compiler.ir import CompilationError
from compiler.scopes.resident_addresses import (
    bind_objects,
    list_other_references,
)
from compiler.scopes.resident_calls import (
    find_routine,
    is_followable,
    list_call_sites,
    list_called,
    list_direct_sites,
    list_sites,
)
from compiler.scopes.resident_facts import (
    CallSite,
    ExportFacts,
)
from compiler.scopes.resident_handed_routines import (
    list_handed_routines,
    read_hidden_routines,
)
from compiler.scopes.resident_lifetimes import (
    find_fallthrough,
    list_host_nodes,
)
from compiler.scopes.resident_loops import holds_entries, is_over_points
from compiler.scopes.resident_references import FieldUse, has_attribute
from compiler.scopes.resident_uses import (
    ArrayUses,
    collect_array_uses,
    describe_array,
)
from compiler.source_analysis.callees import (
    list_defined_io_sites,
)
from compiler.source_analysis.reach import compute_closure, invert_edges
from compiler.source_analysis.segments import (
    group_nodes,
    read_directive,
    read_statement_span,
)
from compiler.source_analysis.source_effects import Binding, Routine
from compiler.source_analysis.syntax_queries import (
    DO_CONSTRUCT,
    OPAQUE,
    REENTRANT,
    collect_inquired_arguments,
    is_dummy_resource,
    read_resource_owner,
)


class HeldRoutine(NamedTuple):
    """A routine whose statements may run while a stay is open."""

    # The lines that may do so, each span with its first and its last one.
    # None for all of them.
    spans: list[tuple[int, int]] | None

    # Whether it opens a stay itself, so that what it calls is followed.
    opens: bool

    def runs_in_stay(self, line: int) -> bool:
        """Tell whether a line may run while a stay is open."""
        return self.spans is None or any(
            first <= line <= last for first, last in self.spans
        )


def find_launching_routines(
    facts: ExportFacts,
    selected: Collection[str],
    held: Collection[str] = (),
) -> set[str]:
    """
    Find the routines in whose calls an entry may run.

    Those are the selected routines that hold a loop, which is what becomes an
    entry, and whatever reaches one of them by calls. Looked at is what the
    selected and the ``held`` routines reach by calls of routines that could be
    followed (see ``is_followable``).
    """
    analysis = facts.analysis
    calls: dict[str, set[str]] = {}

    def note_followable_calls(name: str) -> set[str]:
        calls[name] = {
            callee
            for callee in list_called(facts, name)
            if is_followable(analysis, callee)
        }
        return calls[name]

    compute_closure([*selected, *held], note_followable_calls)

    holders = [
        name
        for name in selected
        if (routine := analysis.routines.get(name)) is not None
        and routine.execution is not None
        and any(
            kind_of(item) == DO_CONSTRUCT for item in walk(routine.execution)
        )
    ]
    callers = invert_edges(calls)
    return set(compute_closure(holders, lambda name: callers.get(name, ())))


def _find_threaded_statements(
    execution: Base | None,
) -> tuple[set[int], bool]:
    """
    Find the statements that stand in a routine's OpenMP parallel constructs.

    Returns them by identity, and whether the routine has an OpenMP directive
    outside of the constructs: such a routine is made to be called by the
    threads of a construct elsewhere. A routine without statements has
    ``execution`` None.
    """
    inside: set[int] = set()
    orphaned = False

    def scan(sequence: Sequence[Base]) -> None:
        nonlocal orphaned
        for group in group_nodes(sequence):
            if isinstance(group, tuple):
                inside.update(id(item) for node in group for item in walk(node))
            elif kind_of(group) == "Comment":
                orphaned = orphaned or read_directive(group) is not None
            elif isinstance(getattr(group, "content", None), list):
                scan(tuple(group.content))

    scan(tuple(list_children(execution)))
    return inside, orphaned


def _find_threaded_statements_of(routine: Routine) -> tuple[set[int], bool]:
    """
    Find the statements of ``routine`` in its OpenMP parallel constructs.

    The result is that of ``_find_threaded_statements``. A routine whose
    directives are not understood is taken as one made for threads elsewhere,
    with no statement in a construct.
    """
    try:
        return _find_threaded_statements(routine.execution)
    except CompilationError:
        return set(), True


# What asks for the number of its thread or the size of its team, in a statement
# or a conditional line (``!$``).
_TEAM = re.compile(r"\bomp_get_(?:thread_num|num_threads)\b", re.IGNORECASE)


@dataclass
class _Reach:
    """
    What the selected routines reach by calls, as far as the calls could be
    followed.
    """

    # The routines reached, the selected ones among them.
    seen: set[str]

    # By routine: what it calls where entries may run around the call.
    calls: dict[str, set[str]]

    # What an OpenMP parallel construct calls, and the routines with OpenMP
    # directives that belong to a construct elsewhere: threads run them.
    threaded: set[str]

    # What a loop that holds no entries calls: the host runs it once per
    # iteration.
    looped: set[str]


class Followed(NamedTuple):
    """What ``find_followed_routines`` finds."""

    # The followed routines, and those of them in whose calls an entry may run.
    followed: list[str]
    reaching: list[str]

    # All the routines in whose calls an entry may run (see
    # ``find_launching_routines``).
    launching: set[str]


def _is_beside_entries(
    facts: ExportFacts,
    routine: Routine,
    call: Base,
    launching: Collection[str],
    nests: bool,
    entered: dict[int, bool],
    anticipating: bool,
) -> bool:
    """
    Tell whether a call stands in a loop that holds no entries.

    ``holds_entries`` says that of a loop, from ``launching`` and ``nests``.
    Where that only anticipates a selection, a loop over points may become an
    entry itself, with what it calls: it holds none. ``entered`` keeps the
    answer for each loop of the routine, by identity.
    """
    for above in walk_ancestors(call):
        if above is routine.execution:
            break

        if kind_of(above) == DO_CONSTRUCT:
            if id(above) not in entered:
                entered[id(above)] = holds_entries(
                    facts, routine, above, launching, nests
                ) and not (
                    anticipating and is_over_points(facts, routine, above)
                )
            if not entered[id(above)]:
                return True
    return False


def _follow_calls(
    facts: ExportFacts,
    selected: Collection[str],
    launching: Collection[str],
    serialized: Collection[str] = (),
    held: Mapping[str, HeldRoutine] = MappingProxyType({}),
    *,
    anticipating: bool = False,
) -> _Reach:
    """
    Follow the calls of the selected routines and of what they call.

    A call is followed where entries may run around it: what an OpenMP parallel
    construct calls, and what a loop that holds no entries calls, is set apart
    (see ``_Reach``). The OpenMP directives of a ``serialized`` routine are
    taken as gone: one thread runs it, and whatever it calls. Of the calls of a
    ``held`` routine, only those count that come to an entry in a stay that it
    opens: any other is judged where it stands. With ``anticipating``, the
    ``launching`` routines are not settled (see ``_is_beside_entries``).
    """
    analysis = facts.analysis
    reach = _Reach({*selected, *held}, {}, set(), set())
    pending = [*selected, *held]
    while pending:
        current = pending.pop()
        routine = analysis.routines.get(current)
        if routine is None or routine.execution is None:
            continue

        threaded, orphaned = (
            (set(), False)
            if current in serialized
            else _find_threaded_statements_of(routine)
        )
        if orphaned:
            reach.threaded.add(current)

        entered: dict[int, bool] = {}
        for site in list_call_sites(facts, routine):
            call, names = site.node, site.list_source_targets()
            if current in held:
                line = read_statement_span(find_statement_of(call))[0]
                names = (
                    [name for name in names if name in launching]
                    if held[current].opens and held[current].runs_in_stay(line)
                    else []
                )
            if not names:
                continue

            barred = (
                reach.threaded
                if id(call) in threaded
                else reach.looped
                if _is_beside_entries(
                    facts,
                    routine,
                    call,
                    launching,
                    current in selected,
                    entered,
                    anticipating,
                )
                else None
            )
            for name in names:
                if barred is not None:
                    barred.add(name)
                    continue

                reach.calls.setdefault(current, set()).add(name)
                if name not in reach.seen and is_followable(analysis, name):
                    reach.seen.add(name)
                    pending.append(name)
    return reach


def _find_routines_naming_arrays(
    facts: ExportFacts, names: Collection[str]
) -> tuple[set[str], set[str]]:
    """
    Find the routines among ``names`` that name an array not local to them.

    Returns them, and those that are not understood. A routine that formats a
    number names none. The call of one that is not understood is judged where it
    stands, as one that may do anything.
    """
    naming: set[str] = set()
    unknown: set[str] = set()
    for name in sorted(names):
        routine = facts.analysis.routines[name]
        try:
            uses = collect_array_uses(
                facts, routine, tuple(list_children(routine.execution))
            )
        except CompilationError:
            unknown.add(name)
            continue

        if (
            uses.fields != FieldUse()
            or uses.points
            or any(not root.startswith(name + "::") for root in uses.arrays)
        ):
            naming.add(name)
    return naming, unknown


def find_reached_selection(
    facts: ExportFacts, selected: Collection[str]
) -> list[str]:
    """
    Find the routines that a selection reaches by calls where its entries run.

    They are to be selected with it. Those are what ``find_followed_routines``
    would follow, once they are selected: a loop that calls one launches entries
    then (see ``find_reachable_routines``), and one thread runs each of them,
    for its OpenMP directives go. So a routine called by the threads of a
    parallel construct of a reached one is reached too, and so is one with
    OpenMP directives that belong to a construct elsewhere, where every routine
    that calls it is selected: none of them is left with threads to run it. A
    routine whose statements name it, other than in a call that is understood,
    counts as one that calls it. What a team of threads computes otherwise than
    one thread (see ``_find_team_bound``) keeps its team, and is not reached,
    nor is what C alone may run (see ``_find_run_by_c_alone``). Every routine
    the selection may reach is taken to be selected at first; what that does
    not bear out goes, until nothing else does.
    """
    analysis = facts.analysis
    anticipated = find_reachable_routines(facts, selected)
    orphaned = {
        name
        for name in anticipated
        if (routine := analysis.routines.get(name)) is not None
        and routine.execution is not None
        and _find_threaded_statements_of(routine)[1]
    }

    called = _collect_callers(facts)
    callers = {
        name: called.get(name, set()) | naming
        for name, naming in _find_naming_routines(facts, orphaned).items()
    }

    team = _find_team_bound(facts, anticipated)
    run_by_c = _find_run_by_c_alone(facts, selected)
    serialized = set(anticipated) - team - run_by_c
    while True:
        followed = find_followed_routines(
            facts,
            selected,
            anticipated=anticipated,
            serialized=serialized,
            excluded=team,
            run_by_c=run_by_c,
        ).followed
        chosen = {*selected, *followed}
        settled = {
            name
            for name in serialized & chosen
            if name not in orphaned or callers.get(name, set()) <= chosen
        }
        if settled == serialized:
            return followed

        serialized = settled


def _find_team_bound(facts: ExportFacts, routines: Collection[str]) -> set[str]:
    """
    Find the given routines that need their team of threads.

    They compute otherwise when one thread runs what a team runs: one that asks
    for its thread number or the size of its team (a stream of random numbers
    for each thread, a share of the work for each), and one whose parallel
    constructs call such a routine in turn, or that is made for the threads of a
    construct elsewhere and calls one.
    """
    analysis = facts.analysis
    asking = {
        name
        for name, routine in analysis.routines.items()
        if routine.execution is not None
        and _TEAM.search(str(routine.execution))
    }
    found = asking & set(routines)
    for name in sorted(set(routines) - found) if asking else ():
        routine = analysis.routines.get(name)
        if routine is None or routine.execution is None:
            continue

        threaded, orphaned = _find_threaded_statements_of(routine)
        by_threads = {
            callee
            for site in list_call_sites(facts, routine)
            if orphaned or id(site.node) in threaded
            for callee in site.list_source_targets()
        }
        if _collect_with_their_calls(facts, by_threads) & asking:
            found.add(name)
    return found


def _find_run_by_c(facts: ExportFacts) -> set[str]:
    """
    Find what C may run because some call hands it over, once per export.

    C may do so on a thread of its own, at any time, while entries run. What
    the Routines handed over do, and what they call in turn, stays host code
    that asks the domain nothing.
    """
    return facts.answers(
        "run by C",
        (),
        lambda: set(
            compute_closure(
                sorted(_collect_handed_to_c(facts)),
                lambda name: (
                    target
                    for site in list_sites(facts, name)
                    for target in site.list_source_targets()
                ),
            )
        ),
    )


def _find_run_by_c_alone(
    facts: ExportFacts, selected: Collection[str]
) -> set[str]:
    """
    Find what C may run and the selected Routines do not call on their own.

    A Routine that a selected one calls holds Entries of its own once it is
    selected. FTC then ends the epoch where a call hands C a Routine that
    calls it too.
    """
    handed = _collect_handed_to_c(facts)
    called = compute_closure(
        sorted(selected),
        lambda name: set(list_called(facts, name)) - handed,
    )
    return _find_run_by_c(facts).difference(called)


def _collect_handed_to_c(facts: ExportFacts) -> set[str]:
    """
    Collect the Routines that the calls of all sources hand to C.

    A Dummy argument stands for the Routines that known calls give it, and a
    **Procedure pointer** for those that assignments do. Without any, each
    Routine counts that something besides a call names.
    """
    scopes_by_name = facts.get_call_model().scopes
    handed: set[str] = set()
    for caller, scopes in scopes_by_name.items():
        handed |= read_hidden_routines(facts, scopes)
        for site in list_direct_sites(facts, caller):
            for each in list_handed_routines(facts, scopes, site):
                known = each.routines - {REENTRANT}
                handed |= known or each.routines

    if REENTRANT in handed:
        handed |= list_other_references(
            facts, scopes_by_name, _collect_direct_names(facts)
        )
    return handed - {REENTRANT}


def _collect_direct_names(facts: ExportFacts) -> set[int]:
    """
    Collect the names that give no pointer or Dummy argument a Routine.

    They are those of calls, and those that a derived type binds: Fortran takes
    no address of ``obj%save``.
    """
    calls = {
        id(get_designator(site.node))
        for caller in facts.get_call_model().scopes
        for site in list_direct_sites(facts, caller)
        if not site.call.implicit_binding
    }
    bindings = {
        id(name)
        for tree in facts.analysis.trees
        for part in walk(tree)
        if kind_of(part) == "Type_Bound_Procedure_Part"
        for name in walk(part)
    }
    return calls | bindings


def _find_naming_routines(
    facts: ExportFacts, routines: Collection[str]
) -> dict[str, set[str]]:
    """
    Find the routines whose statements name each of the given ones.

    A given routine is looked for by its name in the source. The result has, for
    each, the routines that name it.
    """
    words = {
        name: re.compile(
            rf"\b{re.escape(name.rsplit('::', 1)[-1])}\b", re.IGNORECASE
        )
        for name in routines
    }
    found: dict[str, set[str]] = {name: set() for name in routines}
    if not words:
        return found

    for qualified, routine in facts.analysis.routines.items():
        text = str(routine.execution) if routine.execution is not None else ""
        for name, word in words.items():
            if qualified != name and word.search(text):
                found[name].add(qualified)
    return found


def find_reachable_routines(
    facts: ExportFacts, selected: Collection[str]
) -> set[str]:
    """
    Find the routines that the selected ones reach by calls, in turn.

    They are routines of the sources that could be followed. Selecting what the
    selected routines reach needs the routines that will launch entries once
    selected: a loop that calls one holds entries then, and the calls in it are
    followed.
    """
    return {
        name
        for name in _collect_with_their_calls(facts, selected)
        if is_followable(facts.analysis, name)
    }


def _collect_with_their_calls(
    facts: ExportFacts, routines: Collection[str]
) -> set[str]:
    """
    Collect the given routines and all that they call in turn, by any call.
    """
    return set(
        compute_closure(sorted(routines), lambda name: list_called(facts, name))
    )


def find_followed_routines(
    facts: ExportFacts,
    selected: Collection[str],
    *,
    anticipated: Collection[str] = (),
    serialized: Collection[str] = (),
    excluded: Collection[str] = (),
    run_by_c: Collection[str] | None = None,
    held: Mapping[str, HeldRoutine] = MappingProxyType({}),
) -> Followed:
    """
    Find the routines to follow among those the selected ones reach by calls.

    The statements of a followed routine are looked at like those of a selected
    one. A call from a selected routine into host code that is not followed is
    judged where it stands, by everything the called routine may do. A routine
    that is followed gets the access its own statements need, where they need
    it, and its calls are followed in turn; its nests stay on the host.

    The statements of a followed routine ask the domain. That is worth its cost
    where the host runs between entries, and nowhere else: not once per point,
    and not in every iteration of a loop that is host code as a whole. One
    thread must run them, too. Not followed, wherever else it is called, is
    therefore what is called in a loop that holds no entries (see
    ``holds_entries``: a loop over the elements of arrays, or one whose calls
    come to no entry), what an OpenMP parallel construct calls, a routine with
    OpenMP directives that belong to a construct elsewhere, and whatever one of
    these calls in turn. A ``serialized`` routine is about to be selected, and
    to lose its OpenMP directives (see ``_follow_calls``). That a loop that
    holds no entries calls it in turn does not keep it from being followed: once
    selected, it is called there as a selected routine may be called anywhere.
    An ``excluded`` routine is not followed either, nor is one that C may run
    (``run_by_c``, by default the result of ``_find_run_by_c``). The ``held``
    routines (see ``find_held_routines``) are looked at too, and so is what they
    call in a stay that comes to an entry.

    Followed are those of the reached routines that have to do with arrays: they
    name one that is not a local of their own, or reach a routine that does or
    that is selected.
    """
    chosen = {*selected, *held}

    # Routines that are about to be selected launch entries as well (see
    # ``find_reachable_routines``).
    launching = find_launching_routines(facts, {*selected, *anticipated}, held)

    reach = _follow_calls(
        facts,
        selected,
        launching,
        serialized,
        held,
        anticipating=bool(anticipated),
    )
    naming, unknown = _find_routines_naming_arrays(facts, reach.seen - chosen)
    barred = (
        _collect_with_their_calls(facts, reach.threaded)
        | _collect_with_their_calls(facts, reach.looped) - set(serialized)
        | set(excluded)
        | set(_find_run_by_c(facts) if run_by_c is None else run_by_c)
    ) - chosen

    seen = reach.seen - unknown - barred
    callers = invert_edges(reach.calls)
    kept = set(
        compute_closure(
            (chosen | naming) - barred,
            lambda name: callers.get(name, set()) & seen,
        )
    )

    followed = (kept - chosen) | held.keys()
    return Followed(sorted(followed), sorted(followed & launching), launching)


@dataclass(frozen=True)
class Stays:
    """
    The routines that open a stay on the device, by qualified name.

    One that holds ``enter`` leaves the stay open when it returns, so the
    stay goes on in its callers; one that holds ``stay`` closes it again with
    ``end stay`` (see ``compiler.resident.directives``).
    """

    entering: frozenset[str] = frozenset()
    staying: frozenset[str] = frozenset()


def _collect_callers(facts: ExportFacts) -> dict[str, set[str]]:
    """
    Collect the routines that call each routine, by whatever call.

    One whose calls are not understood calls none.
    """
    calls: dict[str, list[str]] = {}
    for name in facts.analysis.routines:
        try:
            calls[name] = list_called(facts, name)
        except CompilationError:
            continue
    return invert_edges(calls)


# The residency directives that open a stay, and those that may end one (see
# ``compiler.resident.directives``).
OPENING = re.compile(r"^\s*!\$fort\s+(?:enter|stay)\b", re.IGNORECASE)
_CLOSING = re.compile(
    r"^\s*!\$fort\s+(?:leave|close|end\s+stay)\b", re.IGNORECASE
)


def _list_own_nodes(routine: Routine) -> list[Base]:
    """
    List the nodes of a routine's own statements and comments.

    Those of its internal routines are left out.
    """
    found: list[Base] = []
    pending = [routine.scope.node]
    while pending:
        node = pending.pop()
        if kind_of(node) == "Internal_Subprogram_Part":
            continue

        found.append(node)
        pending += [
            child
            for child in reversed(getattr(node, "content", None) or ())
            if isinstance(child, Base)
        ]
    return found


def find_epoch_exits(
    facts: ExportFacts,
    selected: Collection[str],
    generated: Mapping[str, set[int]],
) -> dict[str, set[int]]:
    """
    Find the lines that can end the epoch, directly or through calls.

    Even a routine with no executable statements can hold a leave directive.
    Attribute its effects to the call in the caller's own source order.
    """
    exits = {name: set(lines) for name, lines in generated.items()}
    calls: dict[str, set[str]] = {}

    def list_targets(site: CallSite) -> set[str]:
        # A retained callback can reach a generated exit at registration
        # or on a later call, even if the caller never invokes it directly.
        targets = set(site.list_source_targets())
        targets.update(facts.callbacks.get(id(site.node), ()))
        targets.discard(REENTRANT)
        return targets

    def visit(name: str) -> set[str]:
        routine = find_routine(facts.analysis, name)
        if routine is None:
            return set()

        lines = {
            get_item_span(node)[0]
            for node in _list_own_nodes(routine)
            if kind_of(node) == "Comment"
            and node.item is not None
            and _CLOSING.match(str(node))
        }

        # An implicit call may reach an exit.
        lines.update(
            get_item_span(find_statement_of(item))[0]
            for item in list_defined_io_sites(
                facts.get_call_model().scopes[name],
                facts.get_call_model().routines,
            )
        )

        # An unresolved call through a pointer can reach a routine with
        # an exit even when there is no edge to it in the call graph.
        calls[name] = set()
        for site in list_call_sites(facts, routine):
            if site.call.callees.reason or (
                generated and site.call.implicit_binding
            ):
                lines.add(get_item_span(find_statement_of(site.node))[0])
            calls[name].update(list_targets(site))

        if lines:
            exits.setdefault(name, set()).update(lines)
        return calls[name]

    compute_closure(selected, visit)
    callers = invert_edges(calls)
    closing = set(compute_closure(exits, lambda name: callers.get(name, ())))
    for name in closing.intersection(selected):
        routine = facts.analysis.routines[name]
        exits.setdefault(name, set()).update(
            get_item_span(find_statement_of(site.node))[0]
            for site in list_call_sites(facts, routine)
            if not closing.isdisjoint(list_targets(site))
        )
    return exits


def _find_stay_spans(
    facts: ExportFacts, qualified: str, opening: Collection[str]
) -> list[tuple[int, int]]:
    """
    Find the lines of a main program that may run while a stay is open.

    A stay opens at an ``enter`` or ``stay`` directive, and comes back from a
    call of a routine of ``opening``, which leave one open. It may be open in a
    loop that holds such a place, and from the first place on, up to a directive
    that may end it after the last place, outside every construct.

    For a program with ``!$fort enter`` on line 11 and nothing else to do with
    stays, whose last statement stands on line 12: ``[(11, 12)]``.
    """
    routine = facts.analysis.routines[qualified]
    nodes = _list_own_nodes(routine)
    places = [
        get_item_span(node)[0]
        for node in nodes
        if kind_of(node) == "Comment"
        and node.item is not None
        and OPENING.match(str(node))
    ]
    places += [
        read_statement_span(find_statement_of(site.node))[0]
        for site in list_call_sites(facts, routine)
        if not set(site.list_source_targets()).isdisjoint(opening)
    ]
    if not places or routine.execution is None:
        return []

    end = read_statement_span(find_fallthrough(routine.scope.node))[1]
    closing = [
        get_item_span(node)[0]
        for node in routine.execution.content
        if kind_of(node) == "Comment"
        and node.item is not None
        and _CLOSING.match(str(node))
        and get_item_span(node)[0] > max(places)
    ]

    spans = [(min(places), min(closing, default=end))]
    for node in nodes:
        if kind_of(node) == DO_CONSTRUCT:
            first, last = read_statement_span(node)
            if any(first <= place <= last for place in places):
                spans.append((first, last))
    return spans


def find_held_routines(
    facts: ExportFacts, stays: Stays, excluded: Collection[str]
) -> dict[str, HeldRoutine]:
    """
    Find the routines whose statements may run while a stay is open, by the
    directives of the sources.

    Those are the routines that open a stay, and whatever calls one that opens
    it with ``enter``, in turn: the stay goes on after the call. Only of a main
    program, which nothing calls, can some lines be known to run in none. Those
    ``excluded``, which are looked at already or run by threads, are left out.
    """
    if not stays.entering and not stays.staying:
        return {}

    callers = _collect_callers(facts)
    opening = {
        name
        for name in stays.entering | stays.staying
        if name in facts.analysis.routines
    }
    entering = opening & stays.entering
    _check_entering(facts, entering)

    # One that only stays closes its stay again: what calls it is in none.
    held = opening | set(
        compute_closure(
            sorted(entering),
            lambda name: callers.get(name, set()) - (opening - entering),
        )
    )

    # Those that leave a stay open.
    leaving = held - (opening - entering)

    # Threads may run a refused routine, which is ``excluded`` then.
    for name in sorted(held & facts.analysis.refused.keys()):
        path = facts.analysis.routines[name].scope.path
        refusal = facts.analysis.refused[name]
        raise CompilationError(
            f"{path}:{refusal.line}: a stay may be open in {name}, which has"
            f" {refusal.form}: FTC does not accept that"
        )
    return {
        name: HeldRoutine(
            _find_stay_spans(facts, name, leaving)
            if is_main_program(name)
            else None,
            opens=name in opening,
        )
        for name in sorted(held - set(excluded))
    }


def is_main_program(name: str) -> bool:
    """Tell whether a qualified name is that of a main program."""
    return name.startswith("$program::") and name.count("::") == 1


def _check_entering(facts: ExportFacts, entering: Collection[str]) -> None:
    """
    Refuse a routine with ``enter`` that a call may reach under another name:
    the stay would go on where nothing shows it.
    """
    exposed = list_other_references(
        facts,
        {name for name in entering if not is_main_program(name)},
        _collect_direct_names(facts),
    )
    for name in sorted(exposed):
        path = facts.analysis.routines[name].scope.path
        raise CompilationError(
            f"{path}: {name} opens a stay that lasts, and may be called through"
            " a procedure pointer or an argument: FTC does not accept that"
        )


class OutsideArray(TypedDict):
    """
    An array that a host routine touches and that is not its own (see
    ``build_host_routine_records``).
    """

    binding: Binding
    pointer: bool
    target: bool
    host: str | None
    passed: bool
    given: bool
    written: bool
    released: bool


class HostRecord(TypedDict):
    """
    What a routine outside the selection does with arrays (see
    ``build_host_routine_records``).
    """

    used: list[str]
    calls: list[str]
    opaque: bool
    reentrant: bool
    outside: dict[str, OutsideArray]
    fields: dict[str, list[str]]
    handed_fields: dict[str, list[str]]
    given_fields: list[str]

    points: NotRequired[bool]
    given_points: NotRequired[bool]
    uses_shared_storage: NotRequired[bool]
    changes_unnamed: NotRequired[bool]
    hands_own: NotRequired[list[str]]


def _find_takers_of_own_arrays(
    facts: ExportFacts, routine: Routine, statements: Sequence[Base]
) -> list[str]:
    """Find the routines to which one hands arrays that end with it."""
    own = {
        read_resource_owner(array.root)
        for node in walk(statements)
        if (ending := facts.ending_arrays.get(id(node))) is not None
        for array in ending.arrays
    }
    if not own:
        return []

    other = collect_inquired_arguments(statements) | collect_other_names(
        statements
    )
    return sorted(
        {
            target
            for site in list_call_sites(facts, routine)
            for value in site.list_argument_values()
            for name in walk(value, Name)
            if str(name).lower() in own and id(name) not in other
            for target in site.list_source_targets()
        }
    )


def build_host_routine_records(
    facts: ExportFacts, selected: Collection[str]
) -> tuple[Callable[[str], HostRecord | None], dict[str, HostRecord]]:
    """
    Build the records of what routines outside the selection do with arrays.

    Returns a function from a name to a record, and all the records that the
    function has made, by name.

    The function answers None for a selected routine, which sees to its own
    arrays, and for one that is no routine of the sources: a library routine
    sees only what it is handed. A routine with a form that is not accepted
    may do anything. A record has the arrays the routine ``used``
    other than by passing them whole, by resource; the routines it ``calls``;
    ``opaque`` where a call of it may reach a routine of the sources that is not
    known; and under ``outside`` the arrays it touches that are not its own
    dummies or locals, each with whether it is only ``passed`` whole to
    routines, may be ``written`` or ``released``, and the ``host`` routine it
    belongs to if it is no module array (an internal routine sees the variables
    of its host). ``fields``, ``handed_fields`` and ``given_fields`` are as in
    ``ArrayUses``. ``hands_own`` names the routines to which it hands arrays
    that end with it.

    For a routine that only doubles its dummy argument ``arr``:

        {"used": ["argument::arr"], "calls": [], "opaque": False, ...}
    """
    analysis = facts.analysis
    records: dict[str, HostRecord] = {}

    def make_record(
        uses: ArrayUses | None, used: Collection[str] = ()
    ) -> HostRecord:
        """Make a record, for a routine that may do anything without uses."""
        calls = uses.calls if uses is not None else {OPAQUE, REENTRANT}
        return {
            "used": sorted(used),
            "calls": sorted(calls - {OPAQUE, REENTRANT}),
            "opaque": OPAQUE in calls or (uses is not None and uses.unseen),
            "reentrant": REENTRANT in calls,
            "outside": {},
            "fields": uses.fields.make_record() if uses else {},
            "handed_fields": uses.handed_fields.make_record() if uses else {},
            "given_fields": sorted(uses.given_fields) if uses else [],
        }

    def scan(name: str) -> HostRecord | None:
        if name in records:
            return records[name]

        if name in analysis.refused:
            # It may do anything, such as run an **Entry** or free storage.
            records[name] = make_record(None)
            return records[name]

        routine = find_routine(analysis, name)
        if name in selected or routine is None:
            return None

        statements = list_host_nodes(facts, routine)
        if not statements:
            return None

        # Whoever hands over an object by its address names its arrays.
        try:
            with bind_objects(facts, routine):
                uses = collect_array_uses(facts, routine, statements)
        except CompilationError:
            records[name] = {**make_record(None), "reentrant": False}
            return records[name]

        record = records[name] = make_record(uses, uses.elsewhere)
        for root, binding in {**uses.on_entry, **uses.arrays}.items():
            # A pointer of its own may point at anything: what the statements
            # read or change through it, the callers cannot name.
            if root in uses.elsewhere and has_attribute(
                facts, binding, "pointer"
            ):
                record["points"] = True

            # An array of an object the routine is handed is the object's:
            # whoever hands it on names it.
            entity = read_resource_owner(root)
            own = root.startswith(name + "::") or (
                is_dummy_resource(root) and entity in routine.arguments
            )
            if own:
                continue

            # A variable of a module is everyone's, and so is an array
            # component of one object of a module, or an element field of an
            # array of a module.
            # Any other is the host routine's.
            variable = root.split("%", 1)[0]
            host = (
                None
                if variable.count("::") == 1
                and variable.split("::", 1)[0] in analysis.modules
                else name.rsplit("::", 1)[0]
            )
            keys = describe_array(facts, binding)
            record["outside"][root] = {
                "binding": binding,
                "pointer": keys.get("pointer", False),
                "target": keys.get("target", False),
                "host": host,
                "passed": root not in uses.elsewhere
                and root not in uses.on_entry,
                "given": root in uses.given,
                "written": root in uses.written,
                "released": root in uses.released,
            }

        if uses.points:
            record["points"] = True
        if uses.reads_unnamed:
            record["opaque"] = True
        if uses.given_points:
            record["given_points"] = True
        if uses.changes_unnamed:
            record["changes_unnamed"] = True
        # EQUIVALENCE can give an array of the host routine another name.
        if uses.uses_shared_storage:
            record["uses_shared_storage"] = True
        if hands_own := _find_takers_of_own_arrays(facts, routine, statements):
            record["hands_own"] = hands_own
        return record

    return scan, records
