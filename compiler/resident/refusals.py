"""
List the forms of Fortran sources that a resident preparation refuses.

    python -m compiler.resident.refusals FOLDER --fortran gfortran

It checks every free-form source below the folder without preparing it, and
prints one line per form:

    FOLDER/flow.f90:12: a branch to a label in flow::advance

A **Routine** that has several refused forms is listed with the first.
It exits with 0 when it found none, 1 when it found some, and 2 when it could
not read a source.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

from fparser.two.utils import FortranSyntaxError

from compiler.frontend.accepted_forms import Refusal, find_refusals
from compiler.frontend.openmp import scan_directives
from compiler.ir import CompilationError, FileLine
from compiler.resident.configure import parse_configured, preprocess
from compiler.source_analysis.editing import (
    normalize_line_ends,
    replace_openmp_sentinels,
)
from compiler.source_analysis.line_maps import LineMap
from compiler.source_analysis.routines import list_routines

# How only fixed form starts a line that OpenMP reads: ``C$OMP`` or ``C$ 10``.
_FIXED_SENTINEL = re.compile(r"(?i)[c*]\$(?:omp|[\s\d])")

SUFFIXES = frozenset({".f90", ".f95", ".f03", ".f08", ".f18"})


class RefusedForm(NamedTuple):
    """A form that is not accepted, where the user's sources have it."""

    # As a message names it: ``a branch to a label``.
    form: str

    place: FileLine

    # The **Routine** it keeps from being selected or followed.
    # None where it stops the preparation.
    routine: str | None


def list_refused_forms(text: str, line_map: LineMap) -> Iterator[RefusedForm]:
    """
    List the forms of a preprocessed source that are not accepted.

    The text comes from ``replace_openmp_sentinels``: a line that only OpenMP
    compiles, such as ``!$ goto 10``, is one like any other. A line of fixed
    form that starts with ``C$`` is not, so it stops the preparation. So does a
    directive whose lines cannot be joined, wherever it stands.
    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _FIXED_SENTINEL.match(line):
            form = "an OpenMP line that starts with C$ or *$ in place of !$"
            yield RefusedForm(form, line_map[index], None)
            break

    # What follows the first one may be the rest of it.
    for index, directive in scan_directives(lines):
        if directive is None:
            form = "an OpenMP directive whose continuation FTC cannot read"
            yield RefusedForm(form, line_map[index], None)
            break

    tree = parse_configured(text, line_map)
    source, routines = find_refusals(tree)
    found: list[tuple[Refusal, str | None]] = [
        (refusal, None) for refusal in source
    ]
    if routines:
        found.extend(
            (routines[id(routine.node)], routine.qualified)
            for routine in list_routines(tree)
            if id(routine.node) in routines
        )
    for refusal, routine in found:
        yield RefusedForm(refusal.form, line_map[refusal.line - 1], routine)


def _check_source(
    path: Path, fortran: str, defines: Sequence[str], include: Sequence[Path]
) -> list[RefusedForm] | str:
    """List the refused forms of a source, or say why it cannot be read."""
    try:
        output = preprocess(path, fortran, defines, include)
        return list(
            list_refused_forms(
                replace_openmp_sentinels(normalize_line_ends(output.text)),
                output.line_map,
            )
        )
    except CompilationError as error:
        # It names the line of the user's source.
        return str(error)
    except (
        FortranSyntaxError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.TimeoutExpired,
    ) as error:
        return f"{path}: {error}"


def _write_count(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m compiler.resident.refusals",
        description=(__doc__ or "").strip().split("\n\n")[0],
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fortran", required=True, help="The preprocessor")
    parser.add_argument("--define", action="append", default=[], metavar="NAME")
    parser.add_argument("--include", action="append", default=[], type=Path)
    parser.add_argument(
        "--jobs", type=int, default=2, help="Sources read at a time"
    )
    args = parser.parse_args(argv)

    paths = sorted(
        path
        for path in args.folder.rglob("*")
        if path.suffix.lower() in SUFFIXES
    )
    check = partial(
        _check_source,
        fortran=args.fortran,
        defines=args.define,
        include=args.include,
    )
    count = 0
    unread = False
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for found in pool.map(check, paths):
            if isinstance(found, str):
                unread = True
                print(found, file=sys.stderr)
                continue

            count += len(found)
            for form, place, routine in found:
                print(
                    f"{place.path}:{place.line}: {form}"
                    + (f" in {routine}" if routine is not None else "")
                )
    print(
        f"{_write_count(count, 'refused form')} in"
        f" {_write_count(len(paths), 'source')}"
    )
    return 2 if unread else int(count > 0)


if __name__ == "__main__":
    sys.exit(main())
