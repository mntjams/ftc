"""
The **Threaded routines** of some sources.

The arrays that live from call to call, the **Entries** and the residency
domain serve one thread. A **Threaded routine** therefore stays on the host
(see ``find_threaded_routines``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import cache
from typing import NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.accepted_forms import find_refusals
from compiler.frontend.openmp import (
    LOOP_CONSTRUCTS,
    NAME,
    Directive,
    find_construct_end,
    list_directives,
)
from compiler.frontend.syntax import (
    find_parent_of_kind,
    find_part,
    find_statement_of,
    get_actual_value,
    get_designator,
    get_first_line,
    get_pointer_target,
    kind_of,
    list_actual_arguments,
    list_reference_parts,
    list_written_in,
)
from compiler.scopes.resident_calls import (
    list_direct_sites,
    list_given_routines,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_handed_routines import (
    list_handed_routines,
    read_routine_argument,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import (
    Callees,
    SourceRoutines,
    resolve_name_at,
)
from compiler.source_analysis.names import read_generic_specs
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.routines import list_routines, read_line_span
from compiler.source_analysis.syntax_queries import REENTRANT, is_do_construct

# The words of each directive known to start no threads, up to its first
# clause with arguments.
# Any other counts as a construct, such as a METADIRECTIVE that may choose one.
_SERIAL = re.compile(
    r"""(?x)
    (?:end|atomic|cancel|cancellation|declare|flush)(?:\ .+)?
    | (?:barrier|critical|depobj|distribute|do|loop|masked|master|ordered
        |requires|scan|scope|sections?|simd|single|taskgroup|taskwait|taskyield
        |threadprivate|workshare)
      (?:\ (?:nowait|ordered|simd|threads))*
    """
)

# An operator, which may run a routine of a source.
_OPERATOR = re.compile(r"\.[a-z]+\.|\*\*|//|[=/<>]=|[-+*/<>]")

# An operator that no intrinsic operation has, ``.above.``.
_DEFINED_OPERATOR = re.compile(
    r"\.(?!(?:true|false|not|and|or|n?eqv|eq|ne|lt|le|gt|ge)\.)[a-z]+\."
)

# A component or a binding: ``above`` of ``test%above(x)``.
_PART = re.compile(r"%\s*(\w+)")

# What a procedure pointer or an operator that no source defines may run.
_ANY_CALLEE = Callees(unresolved="may run any routine")

# A routine of the OpenMP library, which calls nothing back.
_OPENMP_ROUTINE = re.compile(r"(?i)omp_\w+")


class ThreadedRoutines(NamedTuple):
    """The **Threaded routines** of some sources."""

    # By **Threaded routine**: the routines whose constructs may reach it.
    holders: Mapping[str, Sequence[str]]

    # Whether threads make an **Opaque call**, which may run any routine.
    opaque: bool


class _Lines(NamedTuple):
    """Some lines of a source, counted from one."""

    # The OpenMP directives of the whole source.
    directives: Sequence[Directive]

    first: int
    last: int

    def holds(self, line: int) -> bool:
        return self.first <= line <= self.last


class _Calls(NamedTuple):
    """What some statements may call: these routines, or if opaque, any."""

    targets: set[str]
    opaque: bool


def _get_line(directive: Directive) -> int:
    """Get the first line of a directive, counted from one."""
    return directive.lines[0] + 1


def _starts_threads(directive: Directive) -> bool:
    """
    Tell whether a team may run what follows a directive, or whichever of its
    threads takes up a task.
    """
    # ``critical (update)`` has no word without arguments.
    words = directive.words or directive.text.partition("(")[0].strip().lower()
    return _SERIAL.fullmatch(words) is None


def _find_last_line(opening: Directive, routine: _Lines, node: Base) -> int:
    """
    Find the last line of the construct that a directive of a routine opens.

    That is the end of the DO loop after the directive of a loop, or the end
    directive of any other construct. Where that is not found, it is the end
    of the routine.
    """
    first = _get_line(opening)
    words = f" {opening.words} "
    if any(f" {name} " in words for name in LOOP_CONSTRUCTS):
        spans = [
            read_line_span(loop) for loop in walk(node) if is_do_construct(loop)
        ]

        # Where several loops start on that line, the outermost ends last.
        return min(
            (span for span in spans if span[0] > first),
            key=lambda span: (span[0], -span[1]),
            default=(first, routine.last),
        )[1]

    following = (
        (_get_line(directive), directive.words)
        for directive in routine.directives
        if first < _get_line(directive) <= routine.last
    )
    end = find_construct_end(opening.words, following)
    return routine.last if end is None else end


def _list_named(
    values: Iterable[Base], scopes: Scopes, routines: SourceRoutines
) -> Iterator[tuple[str, Callees]]:
    """List the routines that arguments name, each with what may run."""
    for value in map(get_actual_value, values):
        if kind_of(value) == "Name":
            name = str(value).lower()
            found = resolve_name_at(name, value, scopes, routines)
            if found is not None:
                yield name, found
        elif kind_of(value) in {"Data_Ref", "Proc_Component_Ref"}:
            part = str(list_reference_parts(value)[-1]).lower()
            if part in routines.pointer_components:
                yield part, _ANY_CALLEE


def _list_in_clauses(
    clauses: str, scopes: Scopes, routines: SourceRoutines
) -> Iterator[tuple[str, Callees]]:
    """
    List what the names and operators in clauses of a routine may run.

    Threads may evaluate ``test%above(x)`` and ``x .above. 3`` in a clause.
    """
    for name in NAME.findall(clauses):
        found = resolve_name_at(name, scopes.routine.node, scopes, routines)
        if found is not None:
            yield name, found

    for part in _PART.findall(clauses):
        if part in routines.pointer_components:
            yield part, _ANY_CALLEE
        if part in routines.bindings:
            yield part, routines.bindings[part]

    for symbol in _OPERATOR.findall(clauses):
        (spec,) = read_generic_specs(f"operator({symbol})")
        if spec in routines.operators:
            yield symbol, routines.operators[spec]
        elif _DEFINED_OPERATOR.fullmatch(symbol):
            yield symbol, _ANY_CALLEE


def _read_addressed(facts: ExportFacts) -> _Calls:
    """
    Read which routines code that the sources do not show may call later.

    Those are the ones whose address it can get: ``compare`` after
    ``call register(compare)``, ``c_funloc(compare)``, ``s%order => compare``
    or ``s = solver(compare)``.
    """
    model = facts.get_call_model()
    targets = set(model.routines.pointer_targets)
    for name, scopes in model.scopes.items():
        values: list[Base] = []
        called: set[int] = set()
        for site in list_direct_sites(facts, name):
            called.add(id(site.node))
            for handed in list_handed_routines(facts, scopes, site):
                targets |= handed.routines

            # That leaves out other libraries, which run a routine only while
            # they are called, as threads do here.
            if site.call.callees.outside or site.call.callees.reason:
                values += site.call.actuals

        for node in walk(find_part(scopes.routine.node, "Execution_Part")):
            if kind_of(node) == "Pointer_Assignment_Stmt":
                values.append(get_pointer_target(node))

            # A structure constructor may parse as an array element.
            elif (
                kind_of(node) in {"Part_Ref", "Structure_Constructor"}
                and id(node) not in called
                and find_parent_of_kind(node, "Data_Ref") is None
            ):
                values += list_actual_arguments(node)

        # A component such as ``s%order`` gets its targets from these, too.
        for value in map(get_actual_value, values):
            if kind_of(value) == "Name":
                targets |= read_routine_argument(facts, scopes, value)
    return _Calls(targets - {REENTRANT}, REENTRANT in targets)


def _read_calls(
    facts: ExportFacts, name: str, lines: _Lines, *, in_construct: bool
) -> _Calls:
    """
    Read what the statements of a routine in these lines may call.

    A call may run each routine of a generic name, an operator or assignment,
    and each routine that it is handed.
    """
    model = facts.get_call_model()
    scopes, routines = model.scopes[name], model.routines
    clauses = " ".join(
        directive.text.lower()
        for directive in lines.directives
        if lines.holds(_get_line(directive))
    )
    found = list(_list_in_clauses(clauses, scopes, routines))
    for site in list_direct_sites(facts, name):
        line = get_first_line(find_statement_of(site.node))
        if line is None or lines.holds(line):
            found.append((str(get_designator(site.node)), site.call.callees))
            found += _list_named(site.call.actuals, scopes, routines)

    targets: set[str] = set()
    opaque = False
    for written, callees in found:
        called = {target.routine for target in callees.routines}
        targets |= called

        # Of a **Dummy argument**, ``unresolved`` says only that it is one.
        # A function may give a pointer to any routine.
        opaque |= bool(
            callees.missing
            or (callees.unresolved and not callees.dummies)
            or called & routines.pointer_results
        )

        if callees.outside and not _OPENMP_ROUTINE.fullmatch(written):
            addressed = facts.answers(
                "addressed routines", (), lambda: _read_addressed(facts)
            )
            targets |= addressed.targets
            opaque |= addressed.opaque

            # The description names what runs only the routines it is handed.
            if not all(code.described for code in callees.outside):
                targets |= routines.bound_to_c | routines.outside_overrides

        # Threads that call a routine hand it its own dummy arguments,
        # which count at that call.
        # Any others may come from a caller that is not known.
        for dummy in callees.dummies:
            if in_construct or dummy.routine != name:
                targets.update(list_given_routines(facts, *dummy))
                opaque = True
    return _Calls(targets, opaque)


def find_threaded_routines(facts: ExportFacts) -> ThreadedRoutines:
    """
    Find the **Threaded routines** of the sources.

    Those are the routines that a construct calls, and all that they call in
    turn. A construct is one that makes a team or a task, in a routine or a
    main program. In

        !$omp parallel do
        do j = 1, m
          call column(q(:,j))
        end do

    of ``sweeps::sweep``, threads run ``columns::column`` and whatever it
    calls: ``{"columns::column": ["sweeps::sweep"]}``.
    What is not certain counts as run by threads.
    Threads that a C library starts are not looked for.
    """
    model = facts.get_call_model()
    places: dict[str, _Lines] = {}
    constructs: list[tuple[str, _Lines]] = []
    opaque = False
    for text, tree in zip(
        facts.analysis.texts, facts.analysis.trees, strict=True
    ):
        # Only an edit of the project can still write a form that is not
        # accepted.
        opaque |= bool(find_refusals(tree).source)

        directives = list(list_directives(text.splitlines()))
        nodes = {
            routine.qualified: routine.node for routine in list_routines(tree)
        }
        inside = {
            name: _Lines(directives, *read_line_span(node))
            for name, node in nodes.items()
        }
        places |= inside

        for directive in filter(_starts_threads, directives):
            # An internal routine stands inside the lines of its host.
            # Outside every routine stand declarations alone.
            number = _get_line(directive)
            holder = max(
                (name for name in inside if inside[name].holds(number)),
                key=lambda name: inside[name].first,
                default=None,
            )
            if holder is None:
                continue

            last = _find_last_line(directive, inside[holder], nodes[holder])
            constructs.append(
                (holder, inside[holder]._replace(first=number, last=last))
            )

    # These run routines that no statement names.
    routines = model.routines
    opaque |= bool(constructs) and (
        routines.defines_io or routines.declares_reductions
    )

    @cache
    def read_called(name: str) -> _Calls:
        calls = _read_calls(facts, name, places[name], in_construct=False)

        # The threads of a host may call its internal routines through a
        # pointer that nothing resolves.
        host = model.scopes[name].routine
        calls.targets.update(
            host.read_internal(node).qualified
            for node in list_written_in(host.node)
        )
        return calls

    holders: dict[str, set[str]] = {}
    for holder, lines in constructs:
        calls = _read_calls(facts, holder, lines, in_construct=True)
        entered = compute_closure(
            calls.targets & places.keys(),
            lambda name: read_called(name).targets & places.keys(),
        )
        opaque |= (
            calls.opaque
            # Nothing tells all that the body of a refused routine runs.
            or not routines.refused.keys().isdisjoint({holder, *entered})
            or any(read_called(name).opaque for name in entered)
        )
        for name in entered:
            holders.setdefault(name, set()).add(holder)
    return ThreadedRoutines(
        {name: sorted(found) for name, found in holders.items()}, opaque
    )
