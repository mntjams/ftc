"""
What host code needs before it runs beside Entries, which keep arrays on the
device (see ``docs/adr/0003-host-access-policy.md``).

``HostAudit.decide`` is the one place that chooses between the single arrays,
all values and the end of the epoch. The export describes what statements do
(``resident_records.HostCode``), and ``resident_splice`` writes the access that
is decided here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, NotRequired, TypedDict

from compiler.scopes.resident_splice import (
    collect_bound_resources,
    may_be_kept,
)
from compiler.source_analysis.reach import compute_closure, invert_edges
from compiler.source_analysis.syntax_queries import GENERATED, UNRESOLVED

# The kinds of access the audit gives host code: to the arrays it touches, to
# every value (all come back first), or none (the values stop being kept on the
# device).
# Where the storage or the old values of all arrays end, the domain forgets
# them and moves nothing.
ARRAYS, PUBLISH, LEAVE = "arrays", "publish", "leave"
RELEASE = "release"


class Need(NamedTuple):
    """What the audit says a piece of host code needs."""

    # The names of the arrays, as the code can name them.
    arrays: list[str]

    # ARRAYS, RELEASE, PUBLISH or LEAVE.
    access: str

    # The records of the arrays, for
    # ``resident_splice.write_host_access_block``.
    records: list[dict[str, Any]]


class AuditFinding(TypedDict):
    """A host statement that touches an array an entry binds."""

    id: str
    routine: str
    source: str
    first_line: int
    last_line: int
    arrays: list[str]
    calls: list[str]
    text: str
    access: str

    # When a copy or callback needs no handover.
    unless: NotRequired[str]


class _Reached(NamedTuple):
    """What the host routines behind some calls do on their own."""

    # By resource, whether they change or free an array.
    written: dict[str, bool]
    released: set[str]

    # Whether they reach a kept array in a way that has no name.
    unknown: bool
    reentrant: bool


def _collect_callers(
    calls: Mapping[str, Iterable[str]], routines: Iterable[str]
) -> set[str]:
    """Collect ``routines`` and those that call one of them in turn."""
    callers = invert_edges(calls)
    return set(compute_closure(routines, lambda name: callers.get(name, ())))


def list_host_code(
    extracted: Mapping[str, Any], packages: Iterable[Mapping[str, Any]]
) -> Iterator[Mapping[str, Any]]:
    """List all described host code: statements, Nests and fallbacks."""
    yield from extracted.get("host_statements", ())
    for package in packages:
        yield from package.get("host_statements", ())
        yield from package["rejected"]
        yield from (
            {**item["entry_nests"]["host_code"], "routine": routine}
            for item in package["entries"]
            for routine in [item["entry_nests"]["routine"]]
        )


class HostAudit:
    """
    The judgment on the host code of the routines that see to their own arrays.

    These include followed Routines and exclude PURE Routines, even where
    the selection names them.
    The code is a host statement, or a nest that stays on the host, as the
    export describes them.
    """

    def __init__(
        self,
        extracted: Mapping[str, Any],
        packages: Sequence[Mapping[str, Any]],
        gathered: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        self.asking = set(extracted["asking"])
        gathered = [record for record in gathered if record.get("compiled")]
        self.gatherers = {
            f"{record['routine']}::{record['tag'].removesuffix('_')}"
            for record in gathered
        }
        self.gathered_tables = {
            table["resource"]
            for record in gathered
            for table in record.get("tables", ())
        }

        # The components of which gathered copies are taken from the lists, by
        # type and name: a type outside a module has no module of its own.
        self.gathered_fields = {
            _leave_out_module(field)
            for record in gathered
            for field in record.get("fields", ())
        }
        self.forwarders: Mapping[str, Any] = extracted.get("forwarders", {})
        self.callees: Mapping[str, Any] = extracted.get("callees", {})
        self.families: Mapping[str, Any] = extracted.get("families", {})

        calls = {
            **self.callees,
            **{
                name: record["calls"]
                for name, record in self.forwarders.items()
            },
        }
        codes = list(list_host_code(extracted, packages))
        self._check_described(codes)

        # The routines in whose calls an entry runs: those with entries of their
        # own, and those that call one of them, themselves or through the host
        # routines they call.
        self.launching = _collect_callers(
            calls,
            {
                item["entry_nests"]["routine"]
                for package in packages
                for item in package["entries"]
            },
        )

        # Those that call something the sources do not show, which may run one.
        self.hiding = _collect_callers(
            calls,
            {code["routine"] for code in codes if code.get("may_launch")}
            | {
                name
                for name, record in self.forwarders.items()
                if record["may_launch"]
            },
        )
        self._collect_kept(packages, codes)

        # No Entry runs in these, and they publish whenever they are called:
        # all values come back before the call instead.
        self.publishing: set[str] = set()
        self._find_publishing(extracted.get("host_statements", ()))

    def _check_described(self, codes: Iterable[Mapping[str, Any]]) -> None:
        """
        Check that the export describes each Routine that host code calls.

        What it does not tell of would count as nothing to ask for.
        """
        called = {
            call
            for record in (*codes, *self.forwarders.values())
            for call in record["calls"]
        }
        missing = called - {UNRESOLVED} - self.asking - self.forwarders.keys()
        if missing:
            raise ValueError(
                "Expected a description of each called routine, found none of "
                + ", ".join(sorted(missing))
            )

    def _find_publishing(self, statements: Iterable[Mapping[str, Any]]) -> None:
        """Find the routines that publish, or call one that does, each time."""
        certain = [
            statement
            for statement in statements
            if statement.get("certain")
            and not self.may_launch(statement["routine"])
        ]
        found = True
        while found:
            found = {
                statement["routine"]
                for statement in certain
                if statement["routine"] not in self.publishing
                and (need := self.decide(statement)) is not None
                and need.access == PUBLISH
            }
            self.publishing |= found

    def _collect_kept(
        self,
        packages: Sequence[Mapping[str, Any]],
        codes: Sequence[Mapping[str, Any]],
    ) -> None:
        """Collect what Entries may keep on the device, by every name."""
        self.bound = collect_bound_resources(packages)

        # Components by the types of their objects, kept as an array of one
        # object or as one array for the elements of an array.
        self.array_fields: set[str] = set()
        self.element_fields: set[str] = set()

        # Whether a pointer may point at a kept array, and whether an Entry gets
        # one through a pointer, so that any TARGET may be it.
        self.has_targets = self.has_pointers = False

        for package in packages:
            for item in package["entries"]:
                for resource in item["entry_nests"]["resources"]:
                    if not resource.get("rank", 1):
                        continue
                    if "field_origin" in resource:
                        fields = (
                            self.element_fields
                            if "element_field" in resource["attributes"]
                            else self.array_fields
                        )
                        fields |= self._list_related(resource["field_origin"])
                    self._note_kept(resource)

        # An Entry keeps an array that it gets from a call under the name of its
        # Dummy argument: whether the domain holds it is asked where host code
        # names it.
        moves: dict[str, set[str]] = {}
        for code in codes:
            for source, target in code.get("moves", ()):
                moves.setdefault(source, set()).add(target)
            if self._may_run_entry(code):
                self._note_given(code, code["arrays"])
        for name, record in self.forwarders.items():
            if self.may_launch(name):
                self._note_given(
                    record,
                    (
                        {"resource": root, **item}
                        for root, item in record["outside"].items()
                    ),
                )

        # MOVE_ALLOC gives a kept array another name.
        self.bound |= set(
            compute_closure(
                self.bound & moves.keys(), lambda name: moves.get(name, ())
            )
        )

    def _list_related(self, field: str) -> set[str]:
        """List a component under each type that its object can go by."""
        typename, _, name = field.rpartition("%")
        return {
            f"{each}%{name}"
            for each in (typename, *self.families.get(typename, ()))
        }

    def _note_kept(self, item: Mapping[str, Any]) -> None:
        """Note how else a kept array may be reached."""
        name = item["resource"].rsplit("::", 1)[-1]
        pointer = bool(item.get("pointer"))
        self.has_pointers = self.has_pointers or pointer
        self.has_targets = self.has_targets or (
            (pointer or bool(item.get("target")))
            and not name.startswith(GENERATED)
        )

    def _note_given(
        self, code: Mapping[str, Any], items: Iterable[Mapping[str, Any]]
    ) -> None:
        """Note the arrays of which a call gets storage that may run Entries."""
        for field in code.get("given_fields", ()):
            self.array_fields |= self._list_related(field)
        self.has_pointers = self.has_pointers or bool(code.get("given_points"))
        for item in items:
            if item.get("given"):
                self.bound.add(item["resource"])
                self._note_kept(item)

    def may_launch(self, call: str) -> bool:
        """
        Tell whether an entry may run in a call (see ``launching`` and
        ``hiding``).

        A selected routine without entries, which calls none that has one, runs
        host code only: what a call into it hands over stays handed.
        """
        return bool(self.launching) and (
            call in self.launching or call in self.hiding
        )

    def _may_run_entry(self, code: Mapping[str, Any]) -> bool:
        """Tell whether an entry may run in a call of host code."""
        return any(map(self.may_launch, code["calls"])) or (
            bool(self.launching) and bool(code.get("may_launch"))
        )

    def may_hold_kept(self, item: Mapping[str, Any]) -> bool:
        """
        Tell whether an array that host code touches may hold values that
        entries keep on the device.

        A component does so only where an Entry may keep that component of its
        type. A pointer may point at any array that a pointer can have.
        """
        if item["type"].replace(" ", "") == "class(*)":
            return bool(self.bound)

        kept = may_be_kept(item["resource"], self.bound)
        if "origin" in item:
            fields = self.element_fields if item["field"] else self.array_fields
            kept = kept and item["origin"] in fields
        elif "fields" in item:
            kept = kept and not self.element_fields.isdisjoint(item["fields"])
        return (
            kept
            or (bool(item.get("pointer")) and self.has_targets)
            or (
                self.has_pointers
                and (
                    bool(item.get("target"))
                    # The caller's array may be a target.
                    or item["resource"].startswith("argument::")
                )
            )
        )

    def _keeps_fields(self, fields: Mapping[str, Sequence[str]]) -> bool:
        """
        Tell whether an Entry may keep a component that code reaches beside the
        arrays it names (see ``resident_references.FieldUse``).
        """
        if self.has_pointers and any(fields.values()):
            return True

        inside = fields.get("inside", ())
        return not self.array_fields.isdisjoint(
            (*inside, *fields.get("apart", ()))
        ) or not self.element_fields.isdisjoint(
            (*inside, *fields.get("spread", ()))
        )

    def _changes_lists(self, record: Mapping[str, Any]) -> bool:
        """Tell whether code may change what gathered copies are taken from."""
        return bool(record.get("changes_unnamed")) and not (
            self.gathered_fields.isdisjoint(
                _leave_out_module(field)
                for names in record.get("fields", {}).values()
                for field in names
            )
        )

    def is_covered(self, call: str, visiting: tuple[str, ...] = ()) -> bool:
        """
        Check whether the callee handles its own Host access or just
        forwards arrays to Routines that do.

        ``visiting`` are the wrappers on the way to this one.
        """
        if call in self.asking:
            return True

        wrapper = self.forwarders.get(call)
        return bool(
            wrapper
            and call not in visiting
            and not self._is_unknown(wrapper)
            and not any(
                may_be_kept(resource, self.bound)
                for resource in wrapper["used"]
            )
            and all(
                self.is_covered(item, (*visiting, call))
                for item in wrapper["calls"]
            )
        )

    def _hands_on(self, code: Mapping[str, Any]) -> bool:
        """
        Tell whether all that code calls sees to what it is handed (see
        ``is_covered``). All values come back before a call of a routine that is
        not known.
        """
        return all(
            self.is_covered(name)
            for name in code["calls"]
            if not (name == UNRESOLVED and code.get("unseen"))
        )

    def _is_unknown(self, record: Mapping[str, Any]) -> bool:
        """Tell whether code may reach a kept array that it does not name."""
        return (
            any(
                record.get(key)
                for key in ("opaque", "reads_unnamed", "uses_shared_storage")
            )
            or bool(record.get("points") and self.has_targets)
            or self._changes_lists(record)
            or self._keeps_fields(record.get("fields", {}))
        )

    def _collect_reached(self, calls: Iterable[str]) -> _Reached:
        """
        Collect what the host routines behind ``calls`` do with arrays that they
        are not handed.

        An array that a routine only passes whole to selected routines, or to
        wrappers around them, is theirs.
        """
        found = _Reached({}, set(), False, False)
        for name in compute_closure(
            calls,
            lambda name: self.forwarders.get(name, {}).get("calls", ()),
        ):
            if name not in self.forwarders:
                # It asks the domain itself, or the call says that it is not
                # known.
                continue

            record = self.forwarders[name]
            handed_on = all(map(self.is_covered, record["calls"]))
            found = found._replace(
                unknown=found.unknown
                or self._is_unknown(record)
                or not handed_on
                and self._keeps_fields(record["handed_fields"]),
                reentrant=found.reentrant or record["reentrant"],
            )
            for root, item in record["outside"].items():
                if item["passed"] and handed_on:
                    continue
                found.written[root] = (
                    found.written.get(root, False) or item["written"]
                )
                if item["released"]:
                    found.released.add(root)
        return found

    def _leaves_ended_arrays(self, calls: Iterable[str]) -> bool:
        """
        Tell whether a call may leave the domain an array that has ended.

        A host routine behind it can hand an entry an array of its own.
        """
        return any(
            self.may_launch(taker)
            for name in compute_closure(
                calls,
                lambda name: self.forwarders.get(name, {}).get("calls", ()),
            )
            for taker in self.forwarders.get(name, {}).get("hands_own", ())
        )

    def _list_used(
        self, code: Mapping[str, Any], reached: _Reached
    ) -> list[dict[str, Any]]:
        """
        List the arrays that may be kept and that the code, or host code behind
        its calls, uses itself.
        """
        covered = bool(code["calls"]) and self._hands_on(code)

        used: dict[str, dict[str, Any]] = {}
        for item in code["arrays"]:
            if covered and item["handed"]:
                continue
            if covered and item.get("read_here"):
                item = {**item, "access": "read"}
            if self.may_hold_kept(item) or (
                item["access"] != "read"
                and item["resource"] in self.gathered_tables
            ):
                before = used.get(item["resource"], item)
                used[item["resource"]] = {
                    **item,
                    **before,
                    "access": _join_accesses(before["access"], item["access"]),
                }

        for item in code.get("reached", ()):
            resource = item["resource"]
            written = reached.written.get(resource)
            if written is None or not (
                self.may_hold_kept(item)
                or (written and resource in self.gathered_tables)
            ):
                continue
            before = used.get(resource)
            used[resource] = {
                **(before or item),
                "access": _join_accesses(
                    before["access"] if before else "read",
                    "write" if written else "read",
                ),
            }
        return [used[resource] for resource in sorted(used)]

    def decide(self, code: Mapping[str, Any]) -> Need | None:
        """
        Decide what a piece of host code needs, None where it needs nothing.

        - **LEAVE**, the end of the epoch, where code may run an Entry and then
          use, change or free what the Entry keeps.
        - **PUBLISH**, all values, where an array that the code uses has no name
          that Host access can ask for, or where the code is no plain statement.
        - **ARRAYS** or **RELEASE** for a plain statement: each array by itself.
        """
        calls = code["calls"]
        reached = self._collect_reached(calls)
        if (
            code.get("reentrant")
            or reached.reentrant
            or self._leaves_ended_arrays(calls)
        ):
            return Need([], LEAVE, [])
        if code.get("acknowledged"):
            return None

        items = self._list_used(code, reached)
        names = _list_host_names(items)
        through = bool(code.get("through"))
        behind = (
            not self.publishing.isdisjoint(calls)
            or reached.unknown
            or not self._hands_on(code)
            and self._keeps_fields(code.get("handed_fields", {}))
        )
        unknown = behind or self._is_unknown(code)
        uses = bool(items) or through or unknown

        # Host code behind a call may free an array: nothing of it may stay
        # registered.
        # A loop reads what its condition names again in each trip.
        if any(item["resource"] in reached.released for item in items) or (
            uses and code.get("repeats")
        ):
            return Need(names, LEAVE, items)

        # A single statement reads what it names itself before or apart from an
        # Entry that one of its calls runs, but the bounds of another routine
        # that it calls may come later.
        if self._may_run_entry(code) and (
            through
            or behind
            or code.get("opaque")
            or (unknown and code.get("changes_unnamed"))
            or (uses and not _is_single(code["kind"]))
            or any(
                item["access"] != "read"
                or item["resource"] in reached.written
                or item.get("on_entry")
                and (code["kind"] != "Call_Stmt" or len(calls) > 1)
                for item in items
            )
        ):
            return Need(names, LEAVE, items)

        if unknown or code.get("unseen"):
            return Need(names, PUBLISH, items)
        if items and (
            code.get("transfers")
            or any(
                item.get("hidden")
                or item.get("pointer")
                or item["type"].replace(" ", "") == "class(*)"
                for item in items
            )
        ):
            return Need(names, PUBLISH, items)
        if not uses:
            return None

        releases = not through and all(
            item["access"] == "release" for item in items
        )
        return Need(names, RELEASE if releases else ARRAYS, items)

    def judge(self, code: Mapping[str, Any]) -> dict[str, Any]:
        """Record the **Host access** that the splice writes around the code."""
        return apply_need(code, self.decide(code))

    def list_findings(
        self, statements: Iterable[Mapping[str, Any]]
    ) -> list[tuple[AuditFinding, dict[str, Any]]]:
        """
        List the host statements that need something, each with its record for
        the access generated around it.
        """
        found: list[tuple[AuditFinding, dict[str, Any]]] = []
        for statement in statements:
            # The condition and the action of a one-line IF are two statements.
            # Only the audit summary combines both.
            condition = statement.get("condition_uses")
            action = statement.get("action_uses")
            branch: dict[str, Any] = {}
            if condition and action:
                directed = {"acknowledged": statement["acknowledged"]}
                before = self.decide({**condition, **directed})
                inside = self.decide({**action, **directed})
                need = _combine_needs(before, inside)
                branch["before_condition"] = apply_need(condition, before)
                branch["inside_branch"] = apply_need(action, inside)
            else:
                need = self.decide(statement)
            if need is None:
                continue

            finding: AuditFinding = {
                "id": statement["id"],
                "routine": statement["routine"],
                "source": statement["source"],
                "first_line": statement["first_line"],
                "last_line": statement["last_line"],
                "arrays": need.arrays,
                "calls": statement["calls"],
                "text": statement["text"],
                "access": need.access,
            }
            code = {
                **apply_need(statement, need),
                **branch,
                "gathering": statement["routine"] in self.gatherers,
            }

            # Keep the fallback for an unseen caller.
            # Only skip it if ordinary dispatch needs no Host access.
            if callback := statement.get("callback"):
                # A guard on the action cannot cover the condition.
                dispatch = action or statement
                calls = [
                    name for name in dispatch["calls"] if name != UNRESOLVED
                ]
                known = {
                    **dispatch,
                    "calls": calls,
                    "reentrant": False,
                    "unseen": False,
                    "may_launch": False,
                }
                # Every call must be to a target that the test names.
                local = callback["targets"]
                if (
                    need.access == LEAVE
                    and not branch.get("before_condition", {}).get("leave")
                    and all(
                        name in self.asking and name in local for name in calls
                    )
                    and self.decide(known) is None
                ):
                    targets = [local[name] for name in calls]
                    guarded = branch.get("inside_branch", code)
                    guarded["callback"] = callback
                    guarded["targets"] = targets
                    finding["unless"] = (
                        f"{callback['name']} is {' or '.join(targets)}"
                    )

            found.append((finding, code))
        return found

    def find_covered_routines(
        self,
        statements: Iterable[Mapping[str, Any]],
        packages: Iterable[Mapping[str, Any]],
    ) -> set[str]:
        """
        Find the routines before whose every call all values come back.

        No Entry runs in them, so nothing is on the device while they run, and
        their statements need no access of their own. PoisFFT creates its
        solvers in such routines. ``statements`` are those that run on the host.
        """
        codes: list[Mapping[str, Any]] = []
        for statement in statements:
            parts = [
                {**statement, **statement[part]}
                for part in ("condition_uses", "action_uses")
                if part in statement
            ]
            codes += parts or [statement]
        codes += list_host_code({}, packages)

        callers: dict[str, set[str]] = {}
        uncovered = set(filter(self.may_launch, self.asking))
        for code in codes:
            # The exit before a callback can be skipped for a known target.
            need = self.decide(code) if code["calls"] else None
            clears = (
                need is not None
                and "callback" not in code
                and need.access in {PUBLISH, LEAVE}
                and not self._may_run_entry(code)
            )
            for name in code["calls"]:
                callers.setdefault(name, set()).update(
                    () if clears else (code["routine"],)
                )
        for name, record in self.forwarders.items():
            for call in record["calls"]:
                callers.setdefault(call, set()).add(name)

        # What is not known of a Nest has no record of its calls.
        recorded = {
            (code["routine"], name) for code in codes for name in code["calls"]
        }
        for caller, names in self.callees.items():
            for name in names:
                if (caller, name) not in recorded:
                    callers.setdefault(name, set()).add(caller)

        # One that only covered routines call, without access, is covered too.
        uncovered |= (self.asking | self.forwarders.keys()) - callers.keys()
        called: dict[str, set[str]] = {}
        for name, holders in callers.items():
            for holder in holders:
                called.setdefault(holder, set()).add(name)
        return self.asking - set(
            compute_closure(uncovered, lambda name: called.get(name, ()))
        )


def _join_accesses(one: str, other: str) -> str:
    """Tell what two uses of an array do with it together."""
    return one if one == other else "write"


def _leave_out_module(field: str) -> str:
    """Write ``type%field`` for ``module::type%field``."""
    return field.rpartition("::")[2]


def _is_single(kind: str) -> bool:
    """
    Tell whether host code is one statement, which runs once: no construct, no
    one-line IF and not several statements.
    """
    return kind not in {"group", "statements", "If_Stmt"} and not kind.endswith(
        "_Construct"
    )


def _list_host_names(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """
    List the names of arrays as host code names them.

    A module array that it reaches through a call goes by the name its module
    gives it.
    """
    return [
        item["use"][1] + item["name"][len(item["name"].split("%", 1)[0]) :]
        if item.get("use")
        else item["name"]
        for item in items
    ]


def _combine_needs(before: Need | None, inside: Need | None) -> Need | None:
    """Summarize access to the condition and the guarded statement."""
    if before is None:
        return inside
    if inside is None:
        return before
    (access,) = sorted(
        {before.access, inside.access},
        key=[LEAVE, PUBLISH, ARRAYS, RELEASE].index,
    )[:1]
    return Need(
        sorted(set(before.arrays + inside.arrays)),
        access,
        before.records + inside.records,
    )


def apply_need(code: Mapping[str, Any], need: Need | None) -> dict[str, Any]:
    """Record the Host access that the splice will generate."""
    if need is None:
        code = {key: code[key] for key in code if key != "through"}
    return {
        **code,
        "arrays": need.records if need else [],
        "leave": bool(need and need.access == LEAVE),
        "publish": bool(need and need.access == PUBLISH),
    }
