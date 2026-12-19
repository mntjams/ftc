"""
Compare what two revisions of the compiler prepare of an application.

Run it from the repository, with a base revision such as `main` and the
paths of the inputs that the description names:

python scripts/check_elmm.py --base main \\
    --input elmm=PATH --input PoisFFT=PATH \\
    --input VkFFT=PATH --input solver=PATH

It compares the base with the commit that --head names (HEAD by default).
To pin it before waiting for a lock, pass --head "$(git rev-parse HEAD)".
Each revision runs from a Git export. Local compiler edits have no effect.

The description is `benchmarks/elmm/master.toml` and the variant `dp` unless
`--description` and `--variant` name others.
The description's path is relative to the repository, and each revision
prepares its own file at that path.
The head's compiler checks the inputs before either preparation and compares
the results. The base checks the inputs it needs against its own description.
The gate prepares the base first, then the head. It builds nothing.
It reuses completed preparations in $XDG_CACHE_HOME/ftc/check-elmm
(default ~/.cache/ftc/check-elmm) when the commit, description, variant,
input revisions and files, and preprocessor match. It prepares afresh
when it cannot identify the inputs.

It prints the two commits, the report's folder, the totals of **Entries** and
of the **Nests** they cover on each revision, then:
- what the head yields better and worse than the base, as `--compare` of
  `python -m compiler.resident` says it;
- the **Entries** that the head has and the base has not, and the reverse, each
  by the **Routine key** of its routine and the lines of its **Nests**.

Each side of the report has an export, preparation and log. Links point
into the cache. Treat those files as shared across reports.

It exits with:
- 0 when the head has the same **Entries** and yields nothing worse;
- 1 when the head yields less, even if its **Entries** changed;
- 2 when **Entries** were added or removed, but nothing yields worse;
- 3 when the comparison could not run: a revision that cannot be resolved or
  exported, an input that is missing or not what the description pins, or a
  preparation that failed or is incomplete, saying which.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

# Import the head's compiler only after use_compiler_of selects its export.
if TYPE_CHECKING:
    from compiler.resident.yields import EntryKey, Yield

DESCRIPTION = Path("benchmarks/elmm/master.toml")
VARIANT = "dp"

# The exit statuses.
SAME = 0
WORSE = 1
OTHER_ENTRIES = 2
CANNOT_COMPARE = 3

# The lines of a failed preparation's log that the message repeats.
LOG_TAIL = 20


class SetupError(Exception):
    """The comparison cannot run, for the reason the message gives."""


class Side(NamedTuple):
    """One of the two revisions, with its folder in the report."""

    # Such as `base main` or `HEAD`.
    label: str

    commit: str
    folder: Path

    @property
    def export(self) -> Path:
        """The folder of the files of the side's commit."""
        return self.folder / "export"

    @property
    def preparation(self) -> Path:
        """The folder of the revision's preparation."""
        return self.folder / "preparation"

    @property
    def log(self) -> Path:
        """What the preparation printed."""
        return self.folder / "preparation.log"

    def describe(self) -> str:
        """Write the side as `base main (53413054...)`."""
        return f"{self.label} ({self.commit})"


class Preparation(NamedTuple):
    """What a revision prepared, as the comparison reads it."""

    yields: Yield

    # The **Entries** of its `packages.json`, by key.
    entries: Counter[EntryKey]

    # Sequential loop counts per **Entry** (see `collect_entry_sequential`).
    entry_sequential: dict[EntryKey, list[int]]

    # Why **Nests** stay on the host, by routine name (see `collect_reasons`).
    reasons: dict[str, list[str]]

    # The **Host accesses**, by routine name (see `collect_statements`).
    statements: dict[str, list[str]]

    # Gather host statements by owning routine (see
    # `collect_gather_statements`).
    gather_statements: dict[str, list[str]]


def run_git(root: Path, *arguments: str) -> str:
    """Run git in `root` and return what it printed."""
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise SetupError(
            f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        )
    return result.stdout


def find_root() -> Path:
    """Find the top folder of the repository that holds the working folder."""
    try:
        return Path(run_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    except SetupError:
        raise SetupError("run it from inside the repository") from None


def resolve_revision(root: Path, revision: str) -> str:
    """Return the id of the commit that `revision` names."""
    try:
        commit = run_git(
            root, "rev-parse", "--verify", f"{revision}^{{commit}}"
        )
    except SetupError:
        raise SetupError(
            f"this repository has no commit `{revision}`; "
            "fetch it from the remote that has it first"
        ) from None
    return commit.strip()


def export_revision(root: Path, side: Side) -> None:
    """Write the files of the side's commit to its `export` folder."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", side.commit],
        capture_output=True,
        check=False,
    )

    try:
        if archive.returncode != 0:
            raise ValueError(archive.stderr.decode().strip())

        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(side.export, filter="data")
    except (OSError, ValueError, tarfile.TarError) as error:
        raise SetupError(
            f"could not export {side.describe()} to {side.export}: {error}"
        ) from None


def make_report_folder(report: Path | None) -> Path:
    """Make the report's folder: `report`, or a new temporary one."""
    if report is None:
        return Path(tempfile.mkdtemp(prefix="check-elmm."))

    try:
        report.mkdir(parents=True)
    except FileExistsError:
        raise SetupError(f"the report's folder exists: {report}") from None
    except OSError as error:
        raise SetupError(
            f"could not make the report's folder: {error}"
        ) from None
    return report.resolve()


def read_inputs(items: Sequence[str]) -> dict[str, Path]:
    """Read the `NAME=PATH` of each `--input`."""
    given: dict[str, Path] = {}
    for item in items:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            raise SetupError(f"an input is NAME=PATH: {item}")

        given[name] = Path(path)
    return given


def use_compiler_of(side: Side) -> None:
    """
    Make the compiler of the side's export the one that this process imports.

    Only committed files count, as in the pre-push hook.
    """
    sys.path.insert(0, str(side.export))


def check_description(
    side: Side, description: Path, variant: str, given: Mapping[str, Path]
) -> dict[str, Path]:
    """
    Check the variant and the inputs against the side's description.

    Returns the resolved path of each input.
    """
    from compiler.resident.application import check_inputs, load

    try:
        application = load(side.export / description)
    except (OSError, ValueError) as error:
        raise SetupError(
            f"{side.describe()} has no description {description} "
            f"that reads: {error}"
        ) from None

    if variant not in application.variants:
        raise SetupError(
            f"{description} has no variant {variant}; it has "
            + ", ".join(application.variants)
        )

    try:
        return check_inputs(application, given, application.inputs)
    except ValueError as error:
        raise SetupError(str(error)) from None


class PreparationOptions(NamedTuple):
    """Settings shared by both revisions of the compiler."""

    description: Path
    variant: str
    inputs: Mapping[str, Path]
    fortran: str
    jobs: int


def prepare(side: Side, options: PreparationOptions) -> None:
    """Prepare the description with the side's compiler, into its folder."""
    command = [
        sys.executable,
        "-m",
        "compiler.resident",
        str(side.export.resolve() / options.description),
        "--output",
        str(side.preparation.resolve()),
        "--variant",
        options.variant,
        "--jobs",
        str(options.jobs),
        "--prepare-only",
        "--fortran",
        options.fortran,
    ]
    for name, path in options.inputs.items():
        command += ["--input", f"{name}={path}"]

    print(f"Preparing {side.describe()}; it logs to {side.log}", flush=True)
    with side.log.open("w") as log:
        # The export's folder comes first on the module path, so the side's
        # own compiler runs.
        status = subprocess.run(
            command,
            cwd=side.export,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode

    if status != 0:
        tail = side.log.read_text(errors="replace").splitlines()[-LOG_TAIL:]
        raise SetupError(
            f"the preparation of {side.describe()} failed with exit status "
            f"{status}; its report is in {side.folder}:\n"
            + "\n".join(f"  {line}" for line in tail)
        )


def read_json(path: Path) -> Any:
    """Read a record, or raise SetupError naming the record that is missing."""
    if not path.is_file():
        raise SetupError(f"{path} is missing")

    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SetupError(f"{path} does not read: {error}") from None


def read_preparation(side: Side) -> Preparation:
    """Read what the side prepared, from the records in its folder."""
    from compiler.resident.application import HOST_ACCESSES, RESIDENT
    from compiler.resident.project import PACKAGES, PREPARED
    from compiler.resident.yields import (
        collect_entry_sequential,
        collect_gather_statements,
        collect_reasons,
        collect_statements,
        count_entry_keys,
    )

    folder = side.preparation
    try:
        record = read_json(folder / PREPARED)
        if "yields" not in record:
            raise SetupError(
                f"{folder / PREPARED} does not say what the preparation "
                "yields, as the record of an older compiler does not"
            )

        packages = read_json(folder / PACKAGES)
        selection = read_json(folder / RESIDENT / PREPARED)["selection"]
        audit = read_json(folder / HOST_ACCESSES)
        return Preparation(
            record["yields"],
            count_entry_keys(packages),
            collect_entry_sequential(packages),
            collect_reasons(selection),
            collect_statements(audit),
            collect_gather_statements(audit),
        )
    except SetupError as error:
        problem = str(error)
    except KeyError as error:
        problem = f"a record lacks {error}"
    except (TypeError, ValueError) as error:
        problem = f"a record is malformed: {error}"

    raise SetupError(
        f"the preparation of {side.describe()} is incomplete: {problem}; "
        f"its report is in {side.folder}"
    )


def hash_file(path: Path) -> str:
    """Hash a regular file without reading it all into memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def hash_tree(root: Path) -> str:
    """Include local, untracked and ignored files. Skip Git's own metadata."""
    files = []
    for path in sorted(root.iterdir()):
        if path.name == ".git":
            continue

        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            digest = hash_tree(path)
        elif stat.S_ISREG(mode):
            digest = hash_file(path)
        else:
            raise OSError(f"Cannot identify {path}")

        files.append((path.name, stat.S_ISDIR(mode), digest))

    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def find_cache_folder(side: Side, options: PreparationOptions) -> Path | None:
    """Locate matching preparations if the inputs can be identified."""
    # Those search paths can supply headers or tools outside the inputs.
    if any(
        os.getenv(name)
        for name in ("CPATH", "GCC_EXEC_PREFIX", "COMPILER_PATH")
    ):
        return None

    try:
        executable = shutil.which(options.fortran)
        if not executable or not Path(executable).is_absolute():
            return None

        preprocessor = (
            options.fortran,
            executable,
            hash_file(Path(executable)),
        )
        sources = [
            (name, str(path), resolve_revision(path, "HEAD"), hash_tree(path))
            for name, path in sorted(options.inputs.items())
        ]
    except (OSError, SetupError):
        # A description can accept inputs without an identifiable checkout.
        return None

    home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    key = json.dumps(
        [
            side.commit,
            str(options.description),
            options.variant,
            preprocessor,
            sources,
        ]
    )
    return (
        home.resolve()
        / "ftc/check-elmm"
        / hashlib.sha256(key.encode()).hexdigest()
    )


def make_completion_record(side: Side) -> str:
    """Detect moved or damaged output, even outside the comparison records."""
    output = side.preparation.resolve()
    return json.dumps(
        [
            str(output),
            hash_tree(output),
            hash_file(side.log),
            hash_tree(side.export),
        ]
    )


def link_preparation(side: Side, folder: Path) -> None:
    """Keep the original output path, including in expansions of __FILE__."""
    for path in (side.preparation, side.log):
        path.symlink_to(folder / path.name)


def accepts_inputs(
    side: Side, options: PreparationOptions, cached: Side
) -> bool:
    """Recheck the inputs used by this preparation with its own compiler."""
    if not options.inputs:
        return True

    # A base may require a clean Git index even when the head permits edits.
    # Run in the fresh export.
    # If validation fails, prepare normally to log the compiler's diagnostic.
    validate = """
import json
import sys
from pathlib import Path
from compiler.resident.application import check_inputs, load

application = load(Path(sys.argv[1]))
paths = {name: Path(path) for name, path in json.load(sys.stdin).items()}
needed = json.loads(Path(sys.argv[2]).read_text())["inputs"]
check_inputs(application, paths, needed)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            validate,
            str(options.description),
            str(cached.preparation / "prepared.json"),
        ],
        input=json.dumps(options.inputs, default=str),
        cwd=side.export,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def prepare_side(side: Side, options: PreparationOptions) -> Preparation:
    """Reuse a completed preparation or prepare in a new, permanent folder."""
    cache = find_cache_folder(side, options)
    if cache is not None:
        for marker in cache.glob("*/complete"):
            cached = side._replace(folder=marker.parent)
            try:
                if marker.read_text() != make_completion_record(cached):
                    continue
                result = read_preparation(cached)
            except (OSError, SetupError, UnicodeError):
                continue

            if not accepts_inputs(side, options, cached):
                break

            link_preparation(side, cached.folder)
            print(
                f"Reusing {side.describe()} from {cached.preparation}",
                flush=True,
            )
            return result

        try:
            cache.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(dir=cache))
        except OSError as error:
            print(f"Cache unavailable: {error}", file=sys.stderr)
            cache = None
        else:
            # Source paths in prepared.json can point into the export.
            shutil.move(side.export, folder / "export")
            side.export.symlink_to(folder / "export")
            link_preparation(side, folder)

    prepare(side, options)
    result = read_preparation(side)

    # Do not publish under an old key if an input changed while preparing.
    if cache is not None and cache == find_cache_folder(side, options):
        # A partial marker cannot match the complete record.
        marker = side.preparation.resolve().parent / "complete"
        try:
            marker.write_text(make_completion_record(side))
        except OSError as error:
            print(
                f"Could not cache {side.describe()}: {error}", file=sys.stderr
            )

    return result


def print_totals(label: str, entries: Counter[EntryKey]) -> None:
    """Print the total **Entries** and **Nests** covered."""
    nests = sum(len(key.spans) * count for key, count in entries.items())
    print(f"{label}: {entries.total()} entries covering {nests} nests")


def print_lines(title: str, lines: Sequence[str]) -> None:
    """Print a title and its lines, indented, or nothing without lines."""
    if lines:
        print(f"{title}:")
        for line in lines:
            print(f"  {line}")


def compare_preparations(
    base: str, before: Preparation, head: str, found: Preparation
) -> int:
    """
    Print how the preparation `found` of `head` differs from `before`, that of
    `base`; return the exit status.
    """
    from compiler.resident.yields import (
        compare,
        compare_entries,
        list_added_entries,
    )

    print_totals(base, before.entries)
    print_totals(head, found.entries)

    comparison = compare(
        before.yields,
        found.yields,
        found.reasons,
        found.statements,
        gather_statements=found.gather_statements,
        before_entries=before.entry_sequential,
        found_entries=found.entry_sequential,
    )
    added_entries = list_added_entries(
        before.entry_sequential, found.entry_sequential
    )
    _added, removed = compare_entries(before.entries, found.entries)

    print_lines(f"Better than {base}", comparison.better)
    print_lines(f"Worse than {base}", comparison.worse)
    print_lines("Gather cost", comparison.gather_costs)
    print_lines(
        f"Entries added ({len(added_entries)})",
        [entry.format() for entry in added_entries],
    )
    print_lines(
        f"Entries removed ({len(removed)})", [key.format() for key in removed]
    )

    if comparison.worse:
        print(f"{head} yields less than {base}.")
        return WORSE

    if added_entries or removed:
        print(f"{head} yields no less than {base}, with other entries.")
        return OTHER_ENTRIES

    print(f"{head} yields what {base} does, with the same entries.")
    return SAME


def check(arguments: argparse.Namespace) -> int:
    """Compare the base with the chosen head; return the exit status."""
    root = find_root()
    given = read_inputs(arguments.input)
    description: Path = arguments.description
    if description.is_absolute():
        try:
            description = description.relative_to(root)
        except ValueError:
            raise SetupError(
                f"the description {description} lies outside the repository"
            ) from None

    base_commit = resolve_revision(root, arguments.base)
    head_commit = resolve_revision(root, arguments.head)
    label = "HEAD" if arguments.head == "HEAD" else f"Head {arguments.head}"
    print(f"Base {arguments.base}: {base_commit}")
    print(f"{label}: {head_commit}")

    report = make_report_folder(arguments.report)
    print(f"Report: {report}", flush=True)
    base = Side(f"base {arguments.base}", base_commit, report / "base")
    head = Side(label, head_commit, report / "head")
    export_revision(root, head)
    use_compiler_of(head)

    try:
        inputs = check_description(head, description, arguments.variant, given)
        export_revision(root, base)

        options = PreparationOptions(
            description,
            arguments.variant,
            inputs,
            arguments.fortran,
            arguments.jobs,
        )

        # One after the other: the machine may be shared.
        before = prepare_side(base, options)
        found = prepare_side(head, options)
        return compare_preparations(base.label, before, head.label, found)
    except ImportError as error:
        raise SetupError(
            f"cannot compare with the compiler of {head.describe()}: {error}"
        ) from None


def count_jobs(text: str) -> int:
    """Read `--jobs`: a count of one or more."""
    jobs = int(text)
    if jobs < 1:
        raise ValueError(text)
    return jobs


def main() -> int:
    """Run the comparison that the command line asks for."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base",
        required=True,
        metavar="REV",
        help="such as main or a commit id",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        metavar="REV",
        help="commit to compare with the base (default HEAD)",
    )
    parser.add_argument(
        "--description",
        type=Path,
        default=DESCRIPTION,
        help=f"relative to the repository; {DESCRIPTION} by default",
    )
    parser.add_argument(
        "--variant", default=VARIANT, help=f"{VARIANT} by default"
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="an input of the description; repeat for each",
    )
    parser.add_argument(
        "--jobs",
        type=count_jobs,
        default=2,
        help="entries compiled at a time in each preparation; 2 by default",
    )
    parser.add_argument(
        "--fortran",
        default="gfortran",
        help="the compiler that preprocesses the sources; gfortran by default",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="a new folder for the report; a new temporary one by default",
    )
    try:
        arguments = parser.parse_args()
    except SystemExit as stop:
        # A wrong command line, or --help.
        return CANNOT_COMPARE if stop.code else SAME

    try:
        return check(arguments)
    except (SetupError, OSError) as error:
        print(f"check_elmm: {error}", file=sys.stderr)
        return CANNOT_COMPARE


if __name__ == "__main__":
    sys.exit(main())
