"""
What **Entries** behind calls keep, change and miss, in the names of the caller.

Each Routine knows storage by names of its own (see
``compiler.scopes.resident_storage``). Where ``down`` calls
``smooth(phi(l))`` and an Entry of ``smooth`` changes ``argument::x%arr``, the
Entry changes ``levels::phi()%arr`` for ``down`` and for all that call it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any

from compiler.scopes.reach import compute_closure, invert_edges
from compiler.scopes.resident_records import Pass, RoutineStorage
from compiler.scopes.resident_storage import overlaps, write_storage_name

# A **Dummy argument** and what follows its name, as in ``argument::x%arr``.
_DUMMY = re.compile(r"argument::(\w+)(.*)")

# The most components that a name keeps.
# A recursive Routine that hands on a component of its Dummy argument would make
# ever longer ones.
_MOST_COMPONENTS = 4


# What a caller hands on, by the Routine and the Dummy argument that get it.
type _Given = Mapping[tuple[str, str], Collection[str]]


def _name_resource(resource: Mapping[str, Any]) -> list[str]:
    """Name the storage that a resource of an Entry may be."""
    part = resource.get("part")
    root = part["resource"] if part else resource["resource"]
    return [
        write_storage_name(item) for item in (root, *resource.get("may_be", ()))
    ]


def _index_passes(passes: Iterable[Pass]) -> _Given:
    given: dict[tuple[str, str], set[str]] = {}
    for name, routine, dummy in passes:
        given.setdefault((routine, dummy), set()).add(name)
    return given


class CallEffects:
    """The effects of the Entries of a project behind the calls of its code."""

    def __init__(
        self,
        routines: Mapping[str, RoutineStorage],
        packages: Iterable[Mapping[str, Any]],
    ) -> None:
        self.routines = routines
        self.given = {
            name: _index_passes(item["passes"])
            for name, item in routines.items()
        }

        arrays: dict[str, set[str]] = {}
        fields: dict[str, set[str]] = {}
        self.own_changes: dict[str, set[str]] = {}
        for package in packages:
            for entry in package["entries"]:
                nests = entry["entry_nests"]
                routine = nests["routine"]
                written = nests.get("written_resources", ())
                for resource in nests["resources"]:
                    if not resource.get("rank", 1):
                        continue
                    names = _name_resource(resource)
                    is_field = "element_field" in resource["attributes"]
                    (fields if is_field else arrays).setdefault(
                        routine, set()
                    ).update(names)
                    if resource["resource"] in written:
                        self.own_changes.setdefault(routine, set()).update(
                            names
                        )

        # What entries bind: arrays, and Element fields such as
        # ``levels::phi%n``.
        self.arrays = self._spread(arrays, routines)
        self.fields = self._spread(fields, routines)
        self.changed = self._spread(self.own_changes, routines)

        # What the Routines without Host access use themselves.
        # Other Routines ask for it where they use it.
        hosts = {
            name: item for name, item in routines.items() if "uses" in item
        }
        self.used = self._spread(
            {name: set(item["uses"]) for name, item in hosts.items()}, hosts
        )

        # Those that use again what an entry behind them changed.
        self.stale = {
            name
            for name, item in hosts.items()
            if (later := item.get("after_launch"))
            and self.may_overlap(
                {
                    *later["uses"],
                    *self.list_behind(
                        self.used, later["calls"], self.given[name]
                    ),
                },
                self.list_behind(self.changed, item["calls"], self.given[name]),
            )
        }

    @staticmethod
    def may_overlap(names: Iterable[str], storage: Collection[str]) -> bool:
        """Tell whether any of two groups of storage may be the same."""
        return any(overlaps(name, storage) for name in names)

    def _spread(
        self,
        own: Mapping[str, set[str]],
        routines: Mapping[str, RoutineStorage],
    ) -> dict[str, set[str]]:
        """Add to the names of each Routine those behind its calls."""
        found = {name: set(names) for name, names in own.items()}
        callers = invert_edges(
            {name: item["calls"] for name, item in routines.items()}
        )
        pending = [(name, frozenset(names)) for name, names in own.items()]
        while pending:
            callee, names = pending.pop()
            for caller in callers.get(callee, ()):
                known = found.setdefault(caller, set())
                translated = self._translate(callee, names, self.given[caller])
                new = frozenset(translated) - known
                if new:
                    known |= new
                    pending.append((caller, new))
        return found

    def _translate(
        self, callee: str, names: Iterable[str], given: _Given
    ) -> Iterator[str]:
        """
        Give the names that a caller has for storage that a callee names.

        An internal Routine shares the other names of its host.
        """
        item = self.routines.get(callee)
        own = item["arguments"] if item else ()
        for name in names:
            match = _DUMMY.fullmatch(name)
            if match is None or match[1] not in own:
                yield name
                continue
            for actual in given.get((callee, match[1]), ()):
                yield "%".join(
                    (actual + match[2]).split("%")[: _MOST_COMPONENTS + 1]
                )

    def list_behind(
        self,
        effects: Mapping[str, Collection[str]],
        calls: Iterable[str],
        given: _Given,
    ) -> set[str]:
        """
        List one of the ``effects`` of what runs in calls, such as ``changed``,
        in the names of the code that makes them.
        """
        return {
            name
            for callee in calls
            for name in self._translate(callee, effects.get(callee, ()), given)
        }

    def list_kept(self) -> Iterator[str]:
        """
        List the arrays that Entries may keep, under the names of any Routine.

        What an element of a table holds is left out: the statements name the
        element.
        """
        for names in self.arrays.values():
            yield from (name for name in names if "()" not in name)

    def uses_after_change(
        self, code: Mapping[str, Any], *, in_branch: bool
    ) -> bool:
        """
        Tell whether host code, or a Routine without Host access that it calls,
        uses storage again after an entry behind the calls changed it: no Host
        access stands between the two.

        A DO WHILE reads its condition again after the entries in its loop. The
        access for the action of a one-line IF may stand ``in_branch``, after
        the condition.
        """
        calls: Sequence[str] = code["calls"]
        reached = compute_closure(
            calls,
            lambda name: (
                self.routines[name]["calls"] if name in self.used else ()
            ),
        )
        if not self.stale.isdisjoint(reached):
            return True

        loop = code.get("loop")
        later = code if loop else code.get("after_launch")
        if later is None or in_branch:
            return False

        given = _index_passes(code["passes"])
        used = {
            *later["uses"],
            *self.list_behind(self.used, later["calls"], given),
        }
        changed = self.list_behind(self.changed, calls, given)
        if loop:
            changed |= self.own_changes.get(code["routine"], set())
            changed |= self.list_behind(
                self.changed, loop["calls"], _index_passes(loop["passes"])
            )
        return self.may_overlap(used, changed)

    def list_receivers(
        self, code: Mapping[str, Any], array: str
    ) -> list[tuple[str, str]]:
        """
        List the Routines and Dummy arguments that get an array, an object or a
        part of one, where host code does nothing else with it.
        """
        array = write_storage_name(array)
        if "passes" not in code or overlaps(array, code["uses"]):
            return []
        return [
            (routine, dummy)
            for name, routine, dummy in code["passes"]
            if overlaps(array, [name])
        ]

    def uses_dummy(self, routine: str, dummy: str) -> bool:
        """
        Tell whether a Routine without Host access uses a Dummy argument itself,
        or in another such Routine.
        """
        return routine not in self.used or overlaps(
            f"argument::{dummy}", self.used[routine]
        )

    def binds(self, array: str, code: Mapping[str, Any]) -> bool:
        """Tell whether an entry behind the calls of host code binds it."""
        given = _index_passes(code["passes"])
        return any(
            overlaps(
                write_storage_name(array),
                self.list_behind(bound, code["calls"], given),
            )
            for bound in (self.arrays, self.fields)
        )

    def binds_field_of(self, table: str, code: Mapping[str, Any]) -> bool:
        """
        Tell whether an entry behind the calls of host code binds a field of
        the elements of a table.
        """
        fields = self.list_behind(
            self.fields, code["calls"], _index_passes(code["passes"])
        )
        return any(
            field.replace("()", "").startswith(table + "%") for field in fields
        )
