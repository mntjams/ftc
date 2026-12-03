"""The procedures that selected code calls: which are looked at like it, and what the others do with arrays."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.source_effects import Binding, Routine
from compiler.frontend.syntax import (
    ancestors,
    children_of,
    item_span,
    kind_of,
    statement_of,
)
from compiler.ir import CompilationError
from compiler.scopes.reach import closure, inverse
from compiler.scopes.resident_calls import (
    call_sites,
    called,
    followable,
    procedure_of,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_loops import holds_entries
from compiler.scopes.resident_syntax import DO_CONSTRUCT, OPAQUE
from compiler.scopes.resident_uses import ArrayUses, array_uses, fields_inside
from compiler.scopes.segments import directive, grouped_nodes, statement_span


def launching_procedures(
    facts: ExportFacts, selected: Collection[str]
) -> set[str]:
    """The procedures in whose calls an entry may run.

    Those are the selected procedures that hold a loop, which is what becomes
    an entry, and whatever reaches one of them by calls. Looked at is what
    the selected procedures reach by calls of procedures that could be
    followed (see ``followable``).
    """
    analysis = facts.analysis
    calls: dict[str, set[str]] = {}

    def followed(name: str) -> set[str]:
        calls[name] = {
            callee
            for callee in called(facts, name)
            if followable(analysis, callee)
        }
        return calls[name]

    closure(selected, followed)
    holders = [
        name
        for name in selected
        if (routine := analysis.routines.get(name)) is not None
        and routine.execution is not None
        and any(
            kind_of(item) == DO_CONSTRUCT for item in walk(routine.execution)
        )
    ]
    callers = inverse(calls)
    return set(closure(holders, lambda name: callers.get(name, ())))


def _threaded(execution: Base) -> tuple[set[int], bool]:
    """The statements of a procedure that stand in its OpenMP parallel constructs, by identity.

    And whether it has an OpenMP directive outside of them: such a procedure
    is made to be called by the threads of a construct elsewhere.
    """
    inside: set[int] = set()
    orphaned = False

    def scan(sequence: Sequence[Base]) -> None:
        nonlocal orphaned
        for group in grouped_nodes(sequence):
            if isinstance(group, tuple):
                inside.update(id(item) for node in group for item in walk(node))
            elif kind_of(group) == "Comment":
                orphaned = orphaned or directive(group) is not None
            elif isinstance(getattr(group, "content", None), list):
                scan(tuple(group.content))

    scan(tuple(children_of(execution)))
    return inside, orphaned


def _threads_of(routine: Routine) -> tuple[set[int], bool]:
    """``_threaded`` of a procedure; one whose directives are not understood is made for threads elsewhere."""
    try:
        return _threaded(routine.execution)
    except CompilationError:
        return set(), True


# What asks for the number of its thread or the size of its team, in a statement or a conditional line (``!$``).
_TEAM = re.compile(r"\bomp_get_(?:thread_num|num_threads)\b", re.IGNORECASE)
# What hands a procedure to C, which may call it on a thread of its own.
_TO_C = re.compile(r"\bc_funloc\s*\(\s*(\w+)\s*\)", re.IGNORECASE)


@dataclass
class _Reach:
    """What the selected procedures reach by calls, as far as the calls could be followed."""

    # The procedures reached, the selected ones among them.
    seen: set[str]
    # By procedure: what it calls where entries may run around the call.
    calls: dict[str, set[str]]
    # What an OpenMP parallel construct calls, and the procedures with OpenMP directives that belong to a construct
    # elsewhere: threads run them.
    threaded: set[str]
    # What a loop that holds no entries calls: the host runs it once per iteration.
    looped: set[str]


class Followed(NamedTuple):
    """What ``followed_procedures`` finds."""

    # The followed procedures, and those of them in whose calls an entry may run.
    followed: list[str]
    reaching: list[str]
    # All the procedures in whose calls an entry may run (see ``launching_procedures``).
    launching: set[str]


def _beside_entries(
    facts: ExportFacts,
    routine: Routine,
    call: Base,
    launching: Collection[str],
    nests: bool,
    entered: dict[int, bool],
) -> bool:
    """Whether a call stands in a loop that holds no entries (see ``holds_entries``).

    ``entered`` keeps the answer for each loop of the procedure, by identity.
    """
    for above in ancestors(call):
        if above is routine.execution:
            break
        if kind_of(above) == DO_CONSTRUCT:
            if id(above) not in entered:
                entered[id(above)] = holds_entries(
                    facts, routine, above, launching, nests
                )
            if not entered[id(above)]:
                return True
    return False


def _reach(
    facts: ExportFacts,
    selected: Collection[str],
    launching: Collection[str],
    serialized: Collection[str] = (),
) -> _Reach:
    """Follow the calls of the selected procedures, and of what they call where entries may run around the call.

    The OpenMP directives of a ``serialized`` procedure are taken as gone:
    one thread runs it, and whatever it calls.
    """
    analysis = facts.analysis
    reach = _Reach(set(selected), {}, set(), set())
    pending = list(selected)
    while pending:
        current = pending.pop()
        routine = analysis.routines.get(current)
        if routine is None or routine.execution is None:
            continue
        threaded, orphaned = (
            (set(), False) if current in serialized else _threads_of(routine)
        )
        if orphaned:
            reach.threaded.add(current)
        entered: dict[int, bool] = {}
        for call, names in call_sites(facts, routine):
            if not names:
                continue
            barred = (
                reach.threaded
                if id(call) in threaded
                else reach.looped
                if _beside_entries(
                    facts,
                    routine,
                    call,
                    launching,
                    current in selected,
                    entered,
                )
                else None
            )
            for name in names:
                if barred is not None:
                    barred.add(name)
                    continue
                reach.calls.setdefault(current, set()).add(name)
                if name not in reach.seen and followable(analysis, name):
                    reach.seen.add(name)
                    pending.append(name)
    return reach


def _naming_arrays(
    facts: ExportFacts, names: Collection[str]
) -> tuple[set[str], set[str]]:
    """Of the given procedures, those that name an array that is not a local of their own, and those not understood.

    A procedure that formats a number names none. The call of one that is
    not understood is judged where it stands, as one that may do anything.
    """
    naming: set[str] = set()
    unknown: set[str] = set()
    for name in sorted(names):
        routine = facts.analysis.routines[name]
        try:
            arrays = array_uses(
                facts, routine, tuple(children_of(routine.execution))
            ).arrays
        except CompilationError:
            unknown.add(name)
            continue
        if any(not root.startswith(name + "::") for root in arrays):
            naming.add(name)
    return naming, unknown


def reached_selection(
    facts: ExportFacts, selected: Collection[str]
) -> list[str]:
    """The procedures that a selection reaches by calls where its entries run, to be selected with it.

    Those are what ``followed_procedures`` would follow, once they are
    selected: a loop that calls one launches entries then (see
    ``reachable_procedures``), and one thread runs each of them, for its
    OpenMP directives go. So a procedure called by the threads of a
    parallel construct of a reached one is reached too, and so is one
    with OpenMP directives that belong to a construct elsewhere, where every
    procedure that calls it is selected: none of them is left with threads
    to run it. A procedure whose statements name it, other than in a call
    that is understood, counts as one that calls it. What a team of threads
    computes otherwise than one thread (see ``_team_bound``) keeps its team,
    and is not reached, nor is a procedure handed to C (see
    ``_handed_to_c``). Every procedure the selection may reach is taken to
    be selected at first; what that does not bear out goes, until nothing
    else does.
    """
    analysis = facts.analysis
    anticipated = reachable_procedures(facts, selected)
    orphaned = {
        name
        for name in anticipated
        if (routine := analysis.routines.get(name)) is not None
        and routine.execution is not None
        and _threads_of(routine)[1]
    }
    called = _callers(facts)
    callers = {
        name: called.get(name, set()) | naming
        for name, naming in _naming(facts, orphaned).items()
    }
    team = _team_bound(facts, anticipated)
    serialized = set(anticipated) - team - _handed_to_c(facts, anticipated)
    while True:
        followed = followed_procedures(
            facts,
            selected,
            anticipated=anticipated,
            serialized=serialized,
            excluded=team,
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


def _team_bound(facts: ExportFacts, procedures: Collection[str]) -> set[str]:
    """Of the given procedures, those that compute otherwise when one thread runs what a team runs.

    One that asks for its thread number or the size of its team (a stream of
    random numbers for each thread, a share of the work for each), and one
    whose parallel constructs call such a procedure in turn, or that is made
    for the threads of a construct elsewhere and calls one.
    """
    analysis = facts.analysis
    asking = {
        name
        for name, routine in analysis.routines.items()
        if routine.execution is not None
        and _TEAM.search(str(routine.execution))
    }
    found = asking & set(procedures)
    for name in sorted(set(procedures) - found) if asking else ():
        routine = analysis.routines.get(name)
        if routine is None or routine.execution is None:
            continue
        threaded, orphaned = _threads_of(routine)
        by_threads = {
            callee
            for call, names in call_sites(facts, routine)
            if orphaned or id(call) in threaded
            for callee in names
        }
        if _with_their_calls(facts, by_threads) & asking:
            found.add(name)
    return found


def _handed_to_c(facts: ExportFacts, procedures: Collection[str]) -> set[str]:
    """Of the given procedures, those whose address some procedure hands to C (``c_funloc``).

    C may call such a procedure on a thread of its own, at any time, while
    entries run: what it does stays host code that asks the domain nothing.
    A procedure is known here by its name alone.
    """
    handed = {
        match.group(1).lower()
        for routine in facts.analysis.routines.values()
        if routine.execution is not None
        for match in _TO_C.finditer(str(routine.execution))
    }
    return {
        name
        for name in procedures
        if name.rsplit("::", 1)[-1].lower() in handed
    }


def _naming(
    facts: ExportFacts, procedures: Collection[str]
) -> dict[str, set[str]]:
    """The procedures whose statements name each of the given ones, by its name in the source."""
    words = {
        name: re.compile(
            rf"\b{re.escape(name.rsplit('::', 1)[-1])}\b", re.IGNORECASE
        )
        for name in procedures
    }
    found: dict[str, set[str]] = {name: set() for name in procedures}
    if not words:
        return found
    for qualified, routine in facts.analysis.routines.items():
        text = str(routine.execution) if routine.execution is not None else ""
        for name, word in words.items():
            if qualified != name and word.search(text):
                found[name].add(qualified)
    return found


def reachable_procedures(
    facts: ExportFacts, selected: Collection[str]
) -> set[str]:
    """The procedures of the sources that the selected ones reach by calls that could be followed, in turn.

    Selecting what the selected procedures reach needs the procedures that
    will launch entries once selected: a loop that calls one holds entries
    then, and the calls in it are followed.
    """
    return {
        name
        for name in _with_their_calls(facts, selected)
        if followable(facts.analysis, name)
    }


def _with_their_calls(
    facts: ExportFacts, procedures: Collection[str]
) -> set[str]:
    """The given procedures with all that they call in turn, by whatever call."""
    return set(closure(sorted(procedures), lambda name: called(facts, name)))


def followed_procedures(
    facts: ExportFacts,
    selected: Collection[str],
    *,
    anticipated: Collection[str] = (),
    serialized: Collection[str] = (),
    excluded: Collection[str] = (),
) -> Followed:
    """The procedures that the selected ones reach by calls and whose statements are looked at like theirs.

    A call from a selected procedure into host code that is not followed is
    judged where it stands, by everything the called procedure may do. A
    procedure that is followed gets the access its own statements need, where
    they need it, and its calls are followed in turn; its loop nests stay on
    the host.

    The statements of a followed procedure ask the domain. That is worth
    its cost where the host runs between entries, and nowhere else: not once
    per point, and not in every iteration of a loop that is host code as a
    whole. One thread must run them, too. Not followed, wherever else it is
    called, is therefore what is called in a loop that holds no entries (see
    ``holds_entries``: a loop over the elements of arrays, or one whose calls
    come to no entry), what an OpenMP parallel construct calls, a procedure
    with OpenMP directives that belong to a construct elsewhere, and whatever
    one of these calls in turn. A ``serialized`` procedure is about to be
    selected, and to lose its OpenMP directives (see ``_reach``). That a loop
    that holds no entries calls it in turn does not keep it from being
    followed: once selected, it is called there as a selected procedure may
    be called anywhere. An ``excluded`` procedure is not followed either, nor
    is one handed to C (see ``_handed_to_c``).

    Followed are those of the reached procedures that have to do with arrays:
    they name one that is not a local of their own, or reach a procedure that
    does or that is selected.
    """
    chosen = set(selected)
    # Procedures that are about to be selected launch entries as well (see ``reachable_procedures``).
    launching = launching_procedures(facts, {*selected, *anticipated})
    reach = _reach(facts, selected, launching, serialized)
    naming, unknown = _naming_arrays(facts, reach.seen - chosen)
    barred = (
        _with_their_calls(facts, reach.threaded)
        | _with_their_calls(facts, reach.looped) - set(serialized)
        | set(excluded)
        | _handed_to_c(facts, reach.seen)
    ) - chosen
    seen = reach.seen - unknown - barred
    callers = inverse(reach.calls)
    kept = set(
        closure(
            (chosen | naming) - barred,
            lambda name: callers.get(name, set()) & seen,
        )
    )
    followed = kept - chosen
    return Followed(sorted(followed), sorted(followed & launching), launching)


@dataclass(frozen=True)
class Stays:
    """The procedures that open a stay on the device, by qualified name.

    One that holds ``enter`` leaves the stay open when it returns, so the
    stay goes on in its callers; one that holds ``stay`` closes it again with
    ``end stay`` (see ``compiler.resident.directives``).
    """

    entering: frozenset[str] = frozenset()
    staying: frozenset[str] = frozenset()


def _callers(facts: ExportFacts) -> dict[str, set[str]]:
    """The procedures that call each procedure, by whatever call; one whose calls are not understood calls none."""
    calls: dict[str, list[str]] = {}
    for name in facts.analysis.routines:
        try:
            calls[name] = called(facts, name)
        except CompilationError:
            continue
    return inverse(calls)


# The residency directives that open a stay, and those that may end one (see ``compiler.resident.directives``).
_OPENING = re.compile(r"^\s*!\$fort\s+(?:enter|stay)\b", re.IGNORECASE)
_CLOSING = re.compile(
    r"^\s*!\$fort\s+(?:leave|close|end\s+stay)\b", re.IGNORECASE
)


def _own_nodes(routine: Routine) -> list[Base]:
    """The nodes of a procedure's own statements and comments, without those of its internal procedures."""
    assert routine.execution is not None
    found: list[Base] = []
    pending = [routine.execution.parent or routine.execution]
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


def stay_spans(
    facts: ExportFacts, procedure: str, opening: Collection[str]
) -> list[tuple[int, int]] | None:
    """The lines of a procedure whose statements may run while a stay is open; None where none can be told apart.

    A stay opens at an ``enter`` or ``stay`` directive, and comes back from a
    call of a procedure of ``opening``, which leave one open. It may be open
    in a loop that holds such a place, and from the first place on, up to a
    directive that may end it after the last place, outside every construct.
    """
    routine = facts.analysis.routines[procedure]
    if routine.execution is None:
        return None
    nodes = _own_nodes(routine)
    places = [
        item_span(node)[0]
        for node in nodes
        if kind_of(node) == "Comment"
        and node.item is not None
        and _OPENING.match(str(node))
    ]
    places += [
        statement_span(statement_of(site.node))[0]
        for site in call_sites(facts, routine)
        if not set(site.names).isdisjoint(opening)
    ]
    if not places:
        return None
    end = statement_span(routine.execution)[1]
    closing = [
        item_span(node)[0]
        for node in routine.execution.content
        if kind_of(node) == "Comment"
        and node.item is not None
        and _CLOSING.match(str(node))
        and item_span(node)[0] > max(places)
    ]
    spans = [(min(places), min(closing, default=end))]
    for node in nodes:
        if kind_of(node) == DO_CONSTRUCT:
            first, last = statement_span(node)
            if any(first <= place <= last for place in places):
                spans.append((first, last))
    return spans


def held_procedures(
    facts: ExportFacts,
    stays: Stays,
    launching: Collection[str],
    looked_at: Collection[str],
) -> tuple[list[str], list[str]]:
    """The procedures whose statements may run while a stay is open, other than those ``looked_at`` already.

    Those are the procedures that open a stay, and whatever calls one that
    opens it with ``enter``, in turn: the stay goes on after the call. Their
    statements are looked at like those of a followed procedure; what they
    call is judged where it stands, by all it may do. Returns them, and those
    of them in whose calls an entry may run: they reach a procedure of
    ``launching`` or one of them that opens a stay.
    """
    if not stays.entering and not stays.staying:
        return [], []
    callers = _callers(facts)
    opening = {
        name
        for name in stays.entering | stays.staying
        if name in facts.analysis.routines
    }
    entering = opening & stays.entering
    # One that only stays closes its stay again: what calls it is in none.
    held = opening | set(
        closure(
            sorted(entering),
            lambda name: callers.get(name, set()) - (opening - entering),
        )
    )
    reaching = set(
        closure(
            sorted(set(launching) | entering),
            lambda name: callers.get(name, set()) & held,
        )
    )
    held -= set(looked_at)
    return sorted(held), sorted(held & reaching)


class OutsideArray(TypedDict):
    """An array that a host procedure touches and that is not its own (see ``host_procedure_records``)."""

    binding: Binding
    host: str | None
    passed: bool
    written: bool
    released: bool


class HostRecord(TypedDict):
    """What a procedure outside the selection does with arrays (see ``host_procedure_records``)."""

    used: list[str]
    calls: list[str]
    opaque: bool
    outside: dict[str, OutsideArray]
    inside: list[str]


def host_procedure_records(
    facts: ExportFacts, selected: Collection[str]
) -> tuple[Callable[[str], HostRecord | None], dict[str, HostRecord]]:
    """What procedures outside the selection do with arrays: a function from a name to a record, and all records.

    The function answers None for a selected procedure, which sees to its
    own arrays, and for one that is no procedure of the sources: a library
    procedure sees only what it is handed. A record has the arrays the
    procedure ``used`` other than by passing them whole, by resource; the
    procedures it ``calls``; ``opaque`` where a call of it may reach a
    procedure of the sources that is not known; and under ``outside`` the
    arrays it touches that are not its own dummies or locals, each with
    whether it is only ``passed`` whole to procedures, may be ``written`` or
    ``released``, and the ``host`` procedure it belongs to if it is no module
    array (an internal procedure sees the variables of its host). Under
    ``inside`` stand the fields it reaches in elements of arrays of derived
    type that none of these arrays stands for (``fields_inside``).
    """
    analysis = facts.analysis
    records: dict[str, HostRecord] = {}

    def scan(name: str) -> HostRecord | None:
        if name in records:
            return records[name]
        routine = procedure_of(analysis, name)
        if name in selected or routine is None or routine.execution is None:
            return None
        try:
            arrays, calls, elsewhere, written, released, _sections = array_uses(
                facts, routine, tuple(children_of(routine.execution))
            )
        except CompilationError:
            arrays, calls, elsewhere, written, released, _sections = ArrayUses(
                {}, {OPAQUE}, set(), set(), set(), set()
            )
        outside: dict[str, OutsideArray] = {}
        for root, binding in arrays.items():
            # An array of an object the procedure is handed is the object's: whoever hands it on names it.
            entity = root.rsplit("::", 1)[-1].split("%", 1)[0]
            own = root.startswith(name + "::") or (
                root.startswith("argument::") and entity in routine.arguments
            )
            if own:
                continue
            # A variable of a module, or an array component of one object of a module, is everyone's; any other is
            # the host procedure's.
            variable = (
                root.split("%", 1)[0]
                if "element_field" not in binding.attributes
                else root
            )
            host = (
                None
                if variable.count("::") == 1
                and variable.split("::", 1)[0] in analysis.modules
                and "%" not in variable
                else name.rsplit("::", 1)[0]
            )
            outside[root] = {
                "binding": binding,
                "host": host,
                "passed": root not in elsewhere,
                "written": root in written,
                "released": root in released,
            }
        try:
            inside = fields_inside(
                analysis, routine, tuple(children_of(routine.execution))
            )
        except CompilationError:
            inside, calls = [], calls | {OPAQUE}
        records[name] = {
            "used": sorted(elsewhere),
            "calls": sorted(calls - {OPAQUE}),
            "opaque": OPAQUE in calls,
            "outside": outside,
            "inside": inside,
        }
        return records[name]

    return scan, records
