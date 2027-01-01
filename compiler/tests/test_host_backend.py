"""
The **Host backend**: generated **Entries** that g++ compiles,
and that run against a separate device copy in host memory.
"""

import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.tests.host_backend_support import BACKEND, write_host_source
from compiler.tests.resident_application_support import (
    THREAD_ORDER,
    GroupedProgram,
    build_grouped,
    check_program,
    check_queue_modes,
    prepare_sources,
    run_program,
)
from compiler.tests.test_cuda_objects import Counts, read_counts

WORK = BACKEND / "work.f90"
MAIN = BACKEND / "main.f90"


@pytest.mark.parametrize(
    "builder",
    [
        "host_builder",
        pytest.param("resident_builder", marks=pytest.mark.cuda),
    ],
    ids=["host", "device"],
)
def test_host_and_device_run_same_launches(tmp_path, request, builder):
    # Each Nest gives one launch, except that lower's two share one and that
    # scatter runs on the host where points has an index twice.
    check_program(
        tmp_path,
        request.getfixturevalue(builder),
        (WORK,),
        MAIN,
        ("work::*",),
        launches=7,
    )


class Fault(NamedTuple):
    """A fault of the compiler, as an edit of the files that it generates."""

    # The only **Selected routine**, so that only its Entries are compiled.
    routine: str

    # What the edit changes: "host" for the routine's prepared source, and
    # "device" for the Entries.
    side: str

    # A regular expression, and what takes its place.
    old: str
    new: str

    # An edit of the routine's source that only the native program gets.
    native: tuple[str, str] | None = None


DEPENDENCE = Fault(
    "raise",
    "device",
    # The value read in the kernel, not that in the host worker.
    r"(kernel_region.*? = \(\w+\[F_IDX\(\(\()(\w+) - ",
    r"\1std::max(\2 - 1, 1) - ",
    native=("a(i) = a(i) + 1", "a(i) = a(max(i - 1, 1)) + 1"),
)

# More faults that change what the program prints.
FAULTS = {
    "ignored Index check": Fault(
        "scatter",
        "host",
        "fort_distinct = fort_answer",
        "fort_distinct = .true.",
    ),
    "array that the host reads not brought back": Fault(
        "wrap",
        "host",
        r"call resident%observe\(\[ &\n[^\n]*\n(.*\n *b\(1\) =)",
        r"continue\n\1",
    ),
    "array that the host changes not taken": Fault(
        "wrap",
        "host",
        r"call resident%host_takes\(\[ &\n[^\n]*\n( *b\(1\) =)",
        r"continue\n\1",
    ),
    "partial results not brought back": Fault(
        "total", "host", r"call resident%observe\(fort_observed\)", "continue"
    ),
    "last partial result left out": Fault(
        "total",
        "host",
        r"(fort_red1_slot = 1, fort_red1_last)(\n *s = s)",
        r"\1 - 1\2",
    ),
    # The host's values are zeros, which new memory often holds too.
    "read whose values the device lacks": Fault(
        "lower", "device", r"(_b\.read_count =) 1", r"\1 0"
    ),
    "address of the host's copy": Fault(
        "raise", "device", r"(values\.value_0 = \w+)_device;", r"\1;"
    ),
}


def build_faulty(directory: Path, builder, fault: Fault) -> dict[str, Path]:
    """Build the program with one **Selected routine** and its fault."""
    module = WORK.read_text()
    prepared, _ = prepare_sources(
        directory,
        {"work.f90": module, "main.f90": MAIN.read_text()},
        (f"work::{fault.routine}",),
        fortran=builder.get_fortran(),
    )
    files = {
        "host": [Path(row["resident"]) for row in prepared["sources"]],
        "device": [
            Path(entry) / "shared_entry.cu" for entry in prepared["entries"]
        ],
    }[fault.side]
    original = [path.read_text() for path in files]
    edited = [
        re.sub(fault.old, fault.new, text, flags=re.DOTALL) for text in original
    ]
    assert edited != original
    for path, text in zip(files, edited, strict=True):
        path.write_text(text)

    if fault.native:
        assert fault.native[0] in module
        (directory / "work.f90").write_text(module.replace(*fault.native, 1))
    return builder(
        prepared,
        directory / "built",
        name="main",
        programs={"main": directory / "main.f90"},
    )


def test_launch_outside_queue_gets_arguments(tmp_path, host_builder):
    # An Entry launches the kernel itself where the queue does not take it.
    declined = Fault(
        "raise",
        "device",
        r"return (fort_scope_graph_enqueue_v1\()",
        r"return FORT_SCOPE_RESOURCE; \1",
    )
    binaries = build_faulty(tmp_path, host_builder, declined)
    check_queue_modes(binaries, "main", tmp_path, launches=1)


def test_forward_order_would_hide_missed_dependence(tmp_path, host_builder):
    binaries = build_faulty(tmp_path, host_builder, DEPENDENCE)
    native = run_program(binaries["main-native"]).output

    def run(order: str) -> str:
        return run_program(binaries["main"], order=order).output

    assert run("forward") == native
    assert run("reverse") != native
    assert run("shuffle:567") != native

    # The failure of a test names the order.
    with pytest.raises(AssertionError, match=f"{THREAD_ORDER}=reverse"):
        check_queue_modes(binaries, "main", tmp_path, launches=1)


@pytest.mark.parametrize("fault", FAULTS.values(), ids=list(FAULTS))
def test_fault_changes_output(tmp_path, host_builder, fault):
    binaries = build_faulty(tmp_path, host_builder, fault)
    with pytest.raises(AssertionError, match="Other output than native"):
        check_queue_modes(binaries, "main", tmp_path, launches=0)


def test_thread_sanitizer_finds_shared_accumulator(tmp_path, host_builder):
    # Each thread stores its result before the next one starts, so the output
    # is right in any order.
    fault = Fault(
        "total", "device", r"double (\w+_fort_red1_a1);", r"static double \1;"
    )
    binaries = build_faulty(tmp_path / "plain", host_builder, fault)
    check_queue_modes(binaries, "main", tmp_path, launches=1)

    binaries = build_faulty(
        tmp_path / "sanitized", host_builder.sanitize("thread"), fault
    )
    with pytest.raises(AssertionError, match="ThreadSanitizer: data race"):
        check_queue_modes(binaries, "main", tmp_path, launches=1)


def test_address_sanitizer_finds_iteration_too_many(tmp_path, host_builder):
    # It writes behind the end of the device copy, which changes no output.
    fault = Fault(
        "raise",
        "device",
        r"while \(fort_internal_point < fort_internal_total\)",
        "while (fort_internal_point <= fort_internal_total)",
    )
    binaries = build_faulty(tmp_path, host_builder.sanitize("address"), fault)
    with pytest.raises(
        AssertionError, match="AddressSanitizer: heap-buffer-overflow"
    ):
        check_queue_modes(binaries, "main", tmp_path, launches=1)


@pytest.mark.parametrize("sanitizer", ["address", "thread"])
def test_sanitizer_accepts_right_program(tmp_path, host_builder, sanitizer):
    builder = host_builder.sanitize(sanitizer)
    check_program(tmp_path, builder, (WORK,), MAIN, ("work::*",), launches=7)


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "apart"])
def test_programs_can_share_build(tmp_path, host_builder, joint):
    builder = replace(host_builder, shared=tmp_path / "shared")
    modules = {"work.f90": WORK}
    programs = {
        name: GroupedProgram(
            modules,
            MAIN.read_text().replace("program main", f"program {name}"),
            ("work::raise",),
        )
        for name in ("first", "second")
    }
    for name in programs:
        _, binaries = build_grouped(
            builder, "group", programs, name, joint=joint
        )
        check_queue_modes(binaries, name, tmp_path, launches=1)


def test_later_run_compiles_only_changed_entry(
    tmp_path, host_builder, monkeypatch
):
    if not shutil.which("ccache"):
        pytest.skip("ccache is required")

    def build(run: str, module: str) -> None:
        """Build in a folder of its own, as each test run does."""
        check_program(
            tmp_path / run,
            host_builder,
            {"work.f90": module},
            MAIN,
            ("work::raise",),
            launches=1,
        )

    # Without the objects of the runtime, only the one of the Entry counts.
    module = WORK.read_text()
    build("runtime", module)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    objects = tmp_path / "cache/ftc/cuda-objects"

    build("first", module)
    assert read_counts(objects) == Counts(compiled=1, reused=0)
    build("second", module)
    assert read_counts(objects) == Counts(compiled=1, reused=1)
    build("third", module.replace("a(i) = a(i) + 1", "a(i) = a(i) + 2"))
    assert read_counts(objects) == Counts(compiled=2, reused=1)


@pytest.mark.parametrize(
    "statement",
    [
        "__syncthreads();",
        "__shared__ double sums[256];",
        "atomicAdd(&a[0], 1.0);",
        "__atomic_fetch_add(&n, 1, 0);",
        "cuda::atomic_ref<int> total(n);",
    ],
)
def test_kernel_whose_threads_need_each_other_is_refused(statement):
    kernel = f"static __global__ void sum(double *a, int n) {{ {statement} }}"
    with pytest.raises(ValueError, match="one after another") as refusal:
        write_host_source(kernel)
    assert statement in str(refusal.value)


def test_names_of_arrays_are_no_reason_to_refuse():
    source = "fort_v0_atomic_mass[0] = fort_v1_barrier;"
    assert write_host_source(source) == source
