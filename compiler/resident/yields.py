"""What a preparation yields, so that two preparations can be compared.

An application's sources change under its description, and so does the
compiler. A change may leave every edit in place and every selected procedure
selected, and still cost what the description was written for: a loop nest
that no longer compiles stays on the host, one that compiles may run fewer of
its loops at once, and a host statement that newly reaches entries ends the
stay on the device wherever it runs. None of these stops a build, and the
results stay right.

``yield_of`` says what a preparation made of the selected procedures, in
terms that do not depend on where the sources are, on their line numbers or
on the module a procedure stands in. Every preparation writes it down;
``compare`` tells what one has worse or better than another, such as the one
made before the sources or the compiler changed.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, TypedDict


class Yield(TypedDict):
    """What a preparation made of the selected procedures."""

    # Source loop nests that entries cover, by procedure.
    compiled: dict[str, int]
    # Loop nests that stay on the host, by procedure.
    host: dict[str, int]
    # Loops that entries run one iteration after another, inside the loops they run at once, by procedure.
    sequential: dict[str, int]
    # Host statements that take arrays from the device where they run, by procedure.
    accesses: dict[str, int]
    # Host code that ends the stay on the device where it runs, as ``procedure: statement``.
    leaves: list[str]
    # Host code that brings every value back first.
    publishes: list[str]


# What stands for a loop nest that stays on the host, which has no one statement to show.
_NEST = "(a loop nest)"


def _named(procedure: str) -> str:
    """A procedure as a yield names it: without its module, which it may leave for another."""
    return procedure.split("::", 1)[-1]


def yield_of(
    packages: Iterable[Mapping[str, Any]],
    selections: Iterable[Mapping[str, Any]],
    audit: Iterable[Mapping[str, Any]],
) -> Yield:
    """The yield of a preparation: of its packages of entries, its selection summaries and its audit."""
    compiled: Counter[str] = Counter()
    host: Counter[str] = Counter()
    sequential: Counter[str] = Counter()
    found: dict[str, list[str]] = {"leave": [], "publish": []}
    for package in packages:
        for item in package["entries"]:
            compiled[_named(item["region"]["procedure"])] += len(
                item["region"]["source_loop_spans"]
            )
            sequential[_named(item["region"]["procedure"])] += sum(
                region["sequential_loops"]
                for region in item["entry"]["region_execution"]
            )
    for summary in selections:
        for region in summary["rejected"]:
            host[_named(region["procedure"])] += 1
            for access in found:
                if region.get(access):
                    found[access].append(
                        f"{_named(region['procedure'])}: {_NEST}"
                    )
    accesses: Counter[str] = Counter()
    for finding in audit:
        if finding["access"] in found:
            found[finding["access"]].append(
                f"{_named(finding['procedure'])}: {' '.join(finding['text'].split())}"
            )
        else:
            accesses[_named(finding["procedure"])] += 1
    return {
        "compiled": dict(sorted(compiled.items())),
        "host": dict(sorted(host.items())),
        "sequential": {
            procedure: loops
            for procedure, loops in sorted(sequential.items())
            if loops
        },
        "accesses": dict(sorted(accesses.items())),
        "leaves": sorted(found["leave"]),
        "publishes": sorted(found["publish"]),
    }


def reasons_of(selections: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Why loop nests stay on the host, by procedure, without the files the reasons name."""
    reasons: dict[str, list[str]] = {}
    for summary in selections:
        for region in summary["rejected"]:
            # A reason of the entry's compilation begins with the file and line it was compiled from.
            reason = re.sub(
                r"^/\S+:\d+(?: \(inlined through [^)]*\))?: ",
                "",
                str(region["reason"]),
            )
            known = reasons.setdefault(_named(region["procedure"]), [])
            if reason not in known:
                known.append(reason)
    return reasons


def statements_of(audit: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """The host statements that take arrays from the device, by procedure, as the sources write them."""
    statements: dict[str, list[str]] = {}
    for finding in audit:
        if finding["access"] not in {"leave", "publish"}:
            statements.setdefault(_named(finding["procedure"]), []).append(
                " ".join(finding["text"].split())
            )
    return statements


def compare(
    before: Yield,
    found: Yield,
    reasons: Mapping[str, list[str]],
    statements: Mapping[str, list[str]] = MappingProxyType({}),
) -> tuple[list[str], list[str]]:
    """What a yield has worse than the one ``before`` it, and what it has better, each as sentences.

    Worse is a procedure with more loop nests on the host, more loops that
    entries run one iteration after another or more host statements that take
    arrays from the device, and host code that newly ends the stay on the
    device or brings every value back. How many nests entries cover is not
    compared: a nest that moves to another procedure is lost only if it ends
    up on the host or behind a host statement, which shows there. ``reasons``
    gives, by procedure, why nests of ``found`` stay on the host, and
    ``statements`` its host statements that take arrays, of which a procedure
    that has more than before shows its own.
    """
    worse: list[str] = []
    better: list[str] = []
    for procedure in sorted({*before["host"], *found["host"]}):
        now, earlier = (
            found["host"].get(procedure, 0),
            before["host"].get(procedure, 0),
        )
        if now != earlier:
            why = "; ".join(reasons.get(procedure, ())[:3])
            (worse if now > earlier else better).append(
                f"{procedure}: {now} loop nests stay on the host, {earlier} before"
                + (f" ({why})" if why and now > earlier else "")
            )
    for procedure in sorted({*before["sequential"], *found["sequential"]}):
        now, earlier = (
            found["sequential"].get(procedure, 0),
            before["sequential"].get(procedure, 0),
        )
        if now != earlier:
            # A loop that no longer runs its iterations at once costs time and nothing else: no nest is lost.
            (worse if now > earlier else better).append(
                f"{procedure}: entries run {now} loops one iteration after another, {earlier} before"
            )
    for procedure in sorted({*before["accesses"], *found["accesses"]}):
        now, earlier = (
            found["accesses"].get(procedure, 0),
            before["accesses"].get(procedure, 0),
        )
        if now != earlier:
            # A yield keeps their number, not their text: which are new is for the reader to tell.
            shown = "".join(
                f"\n      {statement}"
                for statement in statements.get(procedure, ())[:12]
            )
            (worse if now > earlier else better).append(
                f"{procedure}: {now} host statements take arrays from the device, {earlier} before"
                + (shown if now > earlier else "")
            )
    for key, effect in (
        ("leaves", "ends the stay on the device"),
        ("publishes", "brings every value back"),
    ):
        now, earlier = Counter(found[key]), Counter(before[key])
        for statement in sorted((now - earlier).elements()):
            procedure, text = statement.split(": ", 1)
            worse.append(f"{procedure} now {effect} at: {text}")
        for statement in sorted((earlier - now).elements()):
            procedure, text = statement.split(": ", 1)
            better.append(f"{procedure} no longer {effect} at: {text}")
    return worse, better
