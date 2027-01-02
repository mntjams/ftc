"""Callbacks that Outside code may run during registration or a later call."""

from collections.abc import Collection

from fparser.two.utils import Base, walk

from compiler.frontend.arguments import pair_arguments
from compiler.frontend.syntax import unwrap_parentheses
from compiler.scopes.resident_calls import (
    list_called,
    list_sites,
    list_sites_at,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.scopes.resident_followed import find_epoch_exits
from compiler.scopes.resident_handed_routines import (
    is_function_pointer,
    list_handed_routines,
    read_hidden_routines,
    read_routine_address,
    read_routine_argument,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import read_outside_call
from compiler.source_analysis.reach import compute_closure
from compiler.source_analysis.syntax_queries import REENTRANT


def _read_callbacks(
    facts: ExportFacts,
    scopes: Scopes,
    value: Base,
    takes_address: bool,
) -> set[str]:
    """
    Read which callbacks **Outside code** may get with an **Actual argument**.

    ``takes_address`` tells whether it goes to a C_FUNPTR.
    """
    value = unwrap_parentheses(value)
    targets = read_routine_argument(facts, scopes, value)
    if targets:
        return targets

    address = read_routine_address(facts, scopes, value)
    if address is not None:
        return address.routines or {REENTRANT}

    # An expression can choose among several addresses.
    targets = {
        target
        for node in walk(value)
        for site in list_sites_at(facts, scopes.routine.qualified, node)
        for handed in list_handed_routines(facts, scopes, site)
        for target in handed.routines
    }
    if targets or takes_address or is_function_pointer(facts, scopes, value):
        targets.add(REENTRANT)
    return targets


def _protect_callbacks(
    facts: ExportFacts, selected: Collection[str], callbacks: set[str]
) -> set[str]:
    """Keep an ordinary epoch only for known callbacks with no Entry or exit."""
    names = callbacks - {REENTRANT}
    reached = compute_closure(names, lambda name: list_called(facts, name))
    if (
        not names.issubset(facts.analysis.routines)
        or not set(selected).isdisjoint(reached)
        or find_epoch_exits(facts, names, {})
    ):
        return callbacks | {REENTRANT}
    return callbacks


def collect_callbacks(
    facts: ExportFacts,
    selected: Collection[str],
) -> dict[int, set[str]]:
    """Each call of Outside code may run any callback handed to it."""
    described: set[str] = set()
    other: set[str] = set()
    sites: dict[int, bool] = {}
    # The call model includes main programs and external functions even though
    # the export cannot select or follow their Nests.
    model = facts.get_call_model()
    for name, scopes in model.scopes.items():
        described |= read_hidden_routines(facts, scopes)
        for site in list_sites(facts, name):
            possible = site.call.callees.outside
            if not possible:
                continue
            sites[id(site.node)] = all(code.described for code in possible)
            for outside in possible:
                code = read_outside_call(outside, model.modules)
                pool = described if code.described else other
                for value, dummy in pair_arguments(
                    code.dummies, site.call.actuals
                ).actuals:
                    pool.update(
                        _read_callbacks(
                            facts, scopes, value, dummy in code.c_funptrs
                        )
                    )

    if not (described or other):
        return {}
    # Only callbacks supplied to described routines can run in their calls.
    limited = _protect_callbacks(facts, selected, described)
    all_targets = _protect_callbacks(facts, selected, described | other)
    return {
        site: limited if listed else all_targets
        for site, listed in sites.items()
    }
