"""
A host statement that reads or changes data that entries keep on the device,
between two calls of an entry: the values are the native program's.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    GroupedProgram,
    build_and_run,
    build_grouped,
    build_programs,
    count_launches,
    run_program,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_components import (
    ASSOCIATING,
    CALLBACKS,
    CUDA_CALLBACKS,
    READ_ASSOCIATED_COMPONENT,
    write_activating_solver,
    write_block_solver,
    write_bound_function_solver,
    write_component_function_solver,
    write_external_solver,
    write_forwarding_pointer_solver,
    write_forwarding_solver,
    write_hidden_solver,
    write_host_callback_solver,
    write_imported_solver,
    write_indirect_function_solver,
    write_indirect_solver,
    write_keyword_callback_solver,
    write_labelled_solver,
    write_nested_solver,
    write_parent_solver,
    write_pointed_solver,
    write_polymorphic_solver,
    write_pure_reader_solver,
    write_reading_solver,
    write_reentering_solver,
    write_repeated_solver,
    write_separate_pointer_solver,
    write_shadowed_solver,
    write_shaped_solver,
    write_solver,
    write_while_solver,
)
from compiler.tests.test_resident_host_writes import (
    BUOYANT,
    BUOYANT_ENTRIES,
    CALLBACK,
    CALLBACK_DECLARATIONS,
    CALLBACK_MODULE,
    CHANGES,
    GASES,
    HANDED,
    HANDED_ENTRIES,
    HANDING,
    HOST_GROUPS,
    HOST_MODULES,
    HOST_PROGRAMS,
    POINTED,
    PRINTED_READS,
    SET_XIS,
    SHIFTING,
    SHIFTING_ENTRIES,
    SPECIFIERS,
)

pytestmark = pytest.mark.cuda


# The host statements that change what ``read_f`` reads, and those that change
# the index array of ``add_a``.
FIELD_CHANGES, INDEX_CHANGES = (
    {name: host for name, host in CHANGES.items() if host.entry == entry}
    for entry in ("read_f", "add_a")
)


def run_host_change(tmp_path, resident_builder, host):
    """Run the program of ``host``, built once with others for its module."""
    group = HOST_GROUPS[host.module]
    name = HOST_PROGRAMS[host]
    _, binaries = group.build(
        resident_builder, "host_" + HOST_MODULES[host.module], name
    )
    return run_twins(binaries, name, tmp_path)


@pytest.mark.parametrize(
    "host", FIELD_CHANGES.values(), ids=list(FIELD_CHANGES)
)
def test_change_of_field_reaches_entry(tmp_path, host, resident_builder):
    device, native = run_host_change(tmp_path, resident_builder, host)
    assert "w(4), w(5):      9.0     8.0" in native.output
    assert device.output == native.output


@pytest.mark.parametrize("host", SPECIFIERS.values(), ids=list(SPECIFIERS))
def test_specifier_setting_field_reaches_entry(
    tmp_path, host, resident_builder
):
    device, native = run_host_change(tmp_path, resident_builder, host)

    # The specifier replaces the 11 that the field held.
    assert "w(4), w(5):      9.0" in native.output
    assert "w(4), w(5):      9.0    11.0" not in native.output
    assert device.output == native.output


@pytest.mark.parametrize(
    "host", PRINTED_READS.values(), ids=list(PRINTED_READS)
)
def test_statement_reading_array_keeps_its_values(
    tmp_path, host, resident_builder
):
    device, native = run_host_change(tmp_path, resident_builder, host)
    assert "va(8), va(10):      2.0     2.0" in native.output
    assert device.output == native.output
    assert count_launches(device.trace) == 2, "\n".join(device.trace[-40:])


@pytest.mark.parametrize(
    "host", INDEX_CHANGES.values(), ids=list(INDEX_CHANGES)
)
def test_change_of_index_array_reaches_check(tmp_path, host, resident_builder):
    device, native = run_host_change(tmp_path, resident_builder, host)
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output

    # The second check finds that points 4 and 5 add to one cell: that call
    # runs on the host.
    assert count_launches(device.trace) == 1, "\n".join(device.trace[-40:])


def test_call_setting_index_array_keeps_its_access(tmp_path, resident_builder):
    device, native = run_host_change(tmp_path, resident_builder, SET_XIS)
    assert "va(8), va(10):      3.0     1.0" in native.output
    assert device.output == native.output
    assert count_launches(device.trace) == 1, "\n".join(device.trace[-40:])


def test_write_through_pointer_reaches_entry(tmp_path, resident_builder):
    device, native = build_and_run(
        tmp_path, resident_builder, POINTED, SHIFTING, *SHIFTING_ENTRIES
    )
    assert native.output == "sum: 2000013000000\n"
    assert device.output == native.output


def test_field_written_through_dummy_reaches_host_loop(
    tmp_path, resident_builder
):
    device, native = build_and_run(
        tmp_path, resident_builder, HANDED, HANDING, *HANDED_ENTRIES
    )
    assert native.output == "sum: 2000041000136\n"
    assert device.output == native.output


def test_field_read_by_host_loop_comes_from_entry(tmp_path, resident_builder):
    device, native = build_and_run(
        tmp_path, resident_builder, GASES, BUOYANT, *BUOYANT_ENTRIES
    )
    assert native.output.split() == ["9.00"] * 4
    assert device.output == native.output


# Allocatable arrays, which an associate name of each stands for.
ALLOCATED_ASSOCIATING = RESIDENT / "host_writes/allocated_associating.f90"


def test_associate_names_of_allocatable_arrays_keep_native_values(
    tmp_path, resident_builder
):
    module = ASSOCIATING.replace(
        "real :: a(10), b(10)", "real, allocatable :: a(:), b(:)"
    )
    device, native = build_and_run(
        tmp_path, resident_builder, module, ALLOCATED_ASSOCIATING, "m::s"
    )
    assert device.output == native.output


# A function of another module than the nest that calls it reads the element
# field ``points%dist``, which the entry ``scale`` writes: an element version
# of it is called with the element's index in place of ``points(i)``.
# The STOP keeps the nest of ``sample`` on the host.
VERSIONED = RESIDENT / "host_writes/versioned"


def test_field_read_through_element_version_of_other_module_is_current(
    tmp_path,
    resident_builder,
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (
            VERSIONED / "data.f90",
            VERSIONED / "shapes.f90",
            VERSIONED / "user.f90",
        ),
        {"main": VERSIONED / "main.f90"},
        ("user::scale", "user::sample"),
    )

    # Before the nest of ``sample`` the host reads the field the entry wrote.
    device, native = run_twins(binaries, "main")
    assert float(native.output) == pytest.approx(8.84e4, rel=1e-3)
    assert device.output == native.output


@pytest.fixture(
    scope="module",
    params=CALLBACK_DECLARATIONS.values(),
    ids=list(CALLBACK_DECLARATIONS),
)
def build_callback_binaries(request, tmp_path_factory, resident_builder):
    module = CALLBACK_MODULE.format(declaration=request.param)
    return build_programs(
        tmp_path_factory.mktemp("callback"),
        resident_builder,
        {"work.f90": module},
        {"callback": CALLBACK},
        ("work::step",),
    ).binaries


@pytest.mark.parametrize("queue", ["1", "0"], ids=["queued", "run at once"])
def test_write_through_dummy_argument_reaches_index_check(
    build_callback_binaries, queue
):
    native = run_program(build_callback_binaries["callback-native"])
    device = run_program(
        build_callback_binaries["callback"],
        FORT_RUNTIME_TRACE="1",
        FORT_SCOPE_GRAPH_QUEUE=queue,
    )
    assert native.output == "va(8), va(10):      3.0     1.0\n"
    assert device.output == native.output, "\n".join(device.trace[-40:])

    # The first step launches.
    # After touch, the second check finds that points 4 and 5 both add to
    # cell 8 and the loop runs on the host.
    assert count_launches(device.trace) == 1, "\n".join(device.trace[-40:])


class Solver(NamedTuple):
    """A module ``fft_dp`` for a program that sums one of its components."""

    text: str
    launches: int

    # What the program prints: the sum and the first element.
    printed: tuple[str, str] = ("4", "2")

    # The selected routines of the module.
    routines: tuple[str, ...] = ("init", "write_values")

    # The other sources of the program.
    others: tuple[Path, ...] = ()


def write_unresolved_call_solver(type_spec: str) -> str:
    """Write a solver that also passes the component to an unknown routine."""
    interface = dedent("""\
        interface
          subroutine unknown(a) bind(c, name="increment")
            import c_int
            integer(kind(c_int)) :: a(6)
          end subroutine
        end interface
        """)
    changes = dedent("""\
        call write_values(d%bcs)
        call unknown(d%bcs)
        call write_values(d%bcs)""")
    return (
        write_solver(type_spec)
        .replace("type solver", interface + "type solver")
        .replace("call write_values(d%bcs)", changes)
    )


CALLBACK_SOLVERS = {
    "-".join(case): Solver(
        write_keyword_callback_solver(case),
        case.count_expected_launches(),
        routines=("*",),
    )
    for case in CALLBACKS.select(sample=CUDA_CALLBACKS)
}

WRITING_SOLVERS = {
    "default": Solver(write_solver("integer"), 1),
    "c_int": Solver(write_solver("integer(c_int)"), 1),
    "c_int32_t": Solver(
        write_solver("integer(c_int32_t)", "integer(c_int)"), 1
    ),
    "max": Solver(
        write_solver("integer(max(4, c_int))", "integer(kind(c_int))"), 0
    ),
    "kind": Solver(write_solver("integer(kind(c_int))"), 0),
    "enter-default": Solver(write_reentering_solver("integer"), 1),
    "enter": Solver(write_reentering_solver("integer(kind(c_int))"), 0),
    "enter-indirect": Solver(
        write_reentering_solver("integer(kind(c_int))", indirect=True), 0
    ),
    "if-default": Solver(
        write_activating_solver(
            "integer", "if (activate()) call write_values(d%bcs)"
        ),
        1,
    ),
    "if": Solver(
        write_activating_solver(
            "integer(kind(c_int))", "if (activate()) call write_values(d%bcs)"
        ),
        0,
    ),
    "subscript": Solver(
        write_activating_solver(
            "integer(kind(c_int))",
            "call write_values(d%bcs(merge(1,2,activate()):))",
        ),
        0,
    ),
    "forwarded-pointer": Solver(write_forwarding_pointer_solver(), 0),
    "block-pointer": Solver(write_indirect_function_solver(block=True), 0),
    "forwarded": Solver(write_forwarding_solver(), 0),
    "polymorphic": Solver(write_polymorphic_solver(), 0),
    "polymorphic-default": Solver(write_polymorphic_solver("integer"), 1),
    "implicit": Solver(write_shaped_solver("dimension a(6)", implicit=True), 0),
    "implicit-default": Solver(
        write_shaped_solver("dimension a(6)", "integer", implicit=True), 1
    ),
    "dimension": Solver(write_shaped_solver("dimension a(6)"), 0),
    "dimension-default": Solver(
        write_shaped_solver("dimension a(6)", "integer"), 1
    ),
    "pointer-default": Solver(write_indirect_solver("integer"), 1),
    "pointer": Solver(write_indirect_solver("integer(kind(c_int))"), 0),
    "function": Solver(write_indirect_function_solver(), 0),
    "separate": Solver(write_separate_pointer_solver(block=True), 0),
    "member": Solver(write_component_function_solver(), 0),
    "external": Solver(write_external_solver("integer, external :: q"), 0),
    "host-callback": Solver(
        write_host_callback_solver("update", "v = q(d%bcs)"), 0
    ),
    "pure-reader": Solver(write_pure_reader_solver(), 0),
    "pointed": Solver(write_pointed_solver("integer(kind(c_int))"), 0),
    "pointed-default": Solver(write_pointed_solver("integer"), 1),
    "binding": Solver(write_bound_function_solver(), 0),
    "parent": Solver(write_parent_solver(), 0),
    "imported": Solver(write_imported_solver(block=True), 0),
    "repeated": Solver(write_repeated_solver(pointer_first=True), 0),
    "nested-pointer": Solver(write_nested_solver("q"), 0),
    "nested": Solver(write_nested_solver("update"), 0),
    "hidden": Solver(write_hidden_solver(), 1),
    "shadowed": Solver(write_shadowed_solver(), 0),
    "block": Solver(write_block_solver(), 0),
    "block-use": Solver(write_block_solver(imported=True), 0),
}

UPDATING_SOLVERS = {
    "plain": Solver(write_labelled_solver(), 0, printed=("6", "3")),
    "while": Solver(write_while_solver(), 0, printed=("6", "3")),
}

UNRESOLVED_CALL_SOLVERS = {
    f"unresolved-{type_spec}": Solver(
        write_unresolved_call_solver(type_spec),
        launches,
        printed=("7", "4"),
        routines=("*",),
        others=(RESIDENT / "components/increment.f90",),
    )
    for type_spec, launches in (("integer", 2), ("integer(kind(c_int))", 0))
}

READING_SOLVERS = {
    f"{name}-{type_spec}": Solver(
        write_reading_solver(statement, type_spec, loop=True),
        0,
        printed=("5", "2"),
        routines=("*",),
    )
    for name, statement in {
        "argument": "t = consume((d%bcs))",
        "selector": READ_ASSOCIATED_COMPONENT,
    }.items()
    for type_spec in ("integer", "integer(kind(c_int))")
}

SOLVERS = {
    **CALLBACK_SOLVERS,
    **WRITING_SOLVERS,
    **UPDATING_SOLVERS,
    **UNRESOLVED_CALL_SOLVERS,
    **READING_SOLVERS,
}


SOLVER_PROGRAMS = {name: f"sum_{number}" for number, name in enumerate(SOLVERS)}

# Few enough programs that the test workers can build groups side by side.
SOLVERS_PER_GROUP = 14


def group_solvers(name: str) -> dict[str, GroupedProgram]:
    """Write the program of a solver and the others that it is built with."""
    names = list(SOLVERS)
    first = names.index(name) // SOLVERS_PER_GROUP * SOLVERS_PER_GROUP
    return {
        SOLVER_PROGRAMS[other]: GroupedProgram(
            {"solver.f90": SOLVERS[other].text}
            | {path.name: path for path in SOLVERS[other].others},
            RESIDENT / "components/sum.f90",
            tuple(f"fft_dp::{routine}" for routine in SOLVERS[other].routines),
        )
        for other in names[first : first + SOLVERS_PER_GROUP]
    }


def check_component_sum(resident_builder, name: str) -> None:
    """Compare native and resident results with each queue setting."""
    solver = SOLVERS[name]
    program = SOLVER_PROGRAMS[name]

    # One solver can keep the Nests of a whole application on the host.
    # Prepared together, each would hide whether the others do so too.
    group = group_solvers(name)
    _, binaries = build_grouped(
        resident_builder,
        f"solvers_{next(iter(group))}",
        group,
        program,
        joint=False,
    )

    native = run_program(binaries[f"{program}-native"])
    assert native.output.split() == list(solver.printed)

    for queue in ("1", "0"):
        device = run_program(
            binaries[program],
            FORT_RUNTIME_TRACE="1",
            FORT_SCOPE_GRAPH_QUEUE=queue,
        )
        assert count_launches(device.trace) == solver.launches, "\n".join(
            device.trace
        )
        assert device.output == native.output, f"FORT_SCOPE_GRAPH_QUEUE={queue}"


@pytest.mark.parametrize("name", CALLBACK_SOLVERS)
def test_callback_keywords_component_sum(resident_builder, name):
    check_component_sum(resident_builder, name)


@pytest.mark.parametrize("name", WRITING_SOLVERS)
def test_component_sum_reads_values_written_by_dummy_argument(
    resident_builder, name
):
    check_component_sum(resident_builder, name)


@pytest.mark.parametrize("name", UPDATING_SOLVERS)
def test_component_sum_includes_both_updates(resident_builder, name):
    check_component_sum(resident_builder, name)


@pytest.mark.parametrize("name", UNRESOLVED_CALL_SOLVERS)
def test_component_sum_includes_change_by_unresolved_call(
    resident_builder, name
):
    check_component_sum(resident_builder, name)


@pytest.mark.parametrize("name", READING_SOLVERS)
def test_parenthesized_component_reader_sees_each_host_write(
    resident_builder, name
):
    check_component_sum(resident_builder, name)
