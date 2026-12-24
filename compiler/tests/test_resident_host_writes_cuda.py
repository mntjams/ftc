"""
A host statement that reads or changes data that entries keep on the device,
between two calls of an entry: the values are the native program's.
"""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_and_run,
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
    write_continued_solver,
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
    write_shared_solver,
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
    _, binaries = group.build(
        resident_builder, "host_" + HOST_MODULES[host.module]
    )
    return run_twins(binaries, HOST_PROGRAMS[host], tmp_path)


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


def check_component_sum(binaries, expected, launches):
    """Compare native and resident results with each queue setting."""
    native = run_program(binaries["check_sum-native"])
    assert native.output.split() == expected

    for queue in ("1", "0"):
        device = run_program(
            binaries["check_sum"],
            FORT_RUNTIME_TRACE="1",
            FORT_SCOPE_GRAPH_QUEUE=queue,
        )
        assert count_launches(device.trace) == launches, "\n".join(device.trace)
        assert device.output == native.output, f"FORT_SCOPE_GRAPH_QUEUE={queue}"


@pytest.mark.parametrize(
    "case", CALLBACKS.select(sample=CUDA_CALLBACKS), ids="-".join
)
def test_callback_keywords_component_sum(tmp_path, resident_builder, case):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"solver.f90": write_keyword_callback_solver(case)},
        {"check_sum": RESIDENT / "components/sum.f90"},
        ("fft_dp::*",),
    )
    check_component_sum(binaries, ["4", "2"], case.count_expected_launches())


def build_solver(tmp_path, resident_builder, solver):
    """Build the component sum with the caller and writer selected."""
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"solver.f90": solver},
        {"check_sum": RESIDENT / "components/sum.f90"},
        ("fft_dp::init", "fft_dp::write_values"),
    )
    return binaries


@pytest.mark.parametrize(
    ("solver", "launches"),
    [
        pytest.param(write_solver("integer"), 1, id="default"),
        pytest.param(write_solver("integer(c_int)"), 0, id="c_int"),
        pytest.param(
            write_solver("integer(c_int32_t)", "integer(c_int)"),
            0,
            id="c_int32_t",
        ),
        pytest.param(
            write_solver("integer(kind(c_int))", "integer(c_int)"), 0, id="kind"
        ),
        pytest.param(write_reentering_solver("integer"), 1, id="enter-default"),
        pytest.param(write_reentering_solver("integer(c_int)"), 0, id="enter"),
        pytest.param(
            write_reentering_solver("integer(c_int)", indirect=True),
            0,
            id="enter-indirect",
        ),
        pytest.param(
            write_activating_solver(
                "integer", "if (activate()) call write_values(d%bcs)"
            ),
            1,
            id="if-default",
        ),
        pytest.param(
            write_activating_solver(
                "integer(c_int)", "if (activate()) call write_values(d%bcs)"
            ),
            0,
            id="if",
        ),
        pytest.param(
            write_activating_solver(
                "integer(c_int)",
                "call write_values(d%bcs(merge(1,2,activate()):))",
            ),
            0,
            id="subscript",
        ),
        pytest.param(
            write_forwarding_pointer_solver(), 0, id="forwarded-pointer"
        ),
        pytest.param(
            write_indirect_function_solver(block=True), 0, id="block-pointer"
        ),
        pytest.param(write_continued_solver(loop=False), 0, id="continued"),
        pytest.param(write_forwarding_solver(), 0, id="forwarded"),
        pytest.param(write_polymorphic_solver(), 0, id="polymorphic"),
        pytest.param(
            write_polymorphic_solver("integer"), 1, id="polymorphic-default"
        ),
        pytest.param(
            write_shaped_solver("dimension a(6)", implicit=True),
            0,
            id="implicit",
        ),
        pytest.param(
            write_shaped_solver("dimension a(6)", "integer", implicit=True),
            1,
            id="implicit-default",
        ),
        pytest.param(write_shaped_solver("dimension a(6)"), 0, id="dimension"),
        pytest.param(
            write_shaped_solver("dimension a(6)", "integer"),
            1,
            id="dimension-default",
        ),
        pytest.param(write_indirect_solver("integer"), 1, id="pointer-default"),
        pytest.param(write_indirect_solver("integer(c_int)"), 0, id="pointer"),
        pytest.param(write_indirect_function_solver(), 0, id="function"),
        pytest.param(
            write_separate_pointer_solver(block=True), 0, id="separate"
        ),
        pytest.param(write_component_function_solver(), 0, id="member"),
        pytest.param(
            write_external_solver("integer, external :: q"), 0, id="external"
        ),
        pytest.param(
            write_host_callback_solver("update", "v = q(d%bcs)"),
            0,
            id="host-callback",
        ),
        pytest.param(write_pure_reader_solver(), 0, id="pure-reader"),
        pytest.param(write_pointed_solver("integer(c_int)"), 0, id="pointed"),
        pytest.param(write_pointed_solver("integer"), 1, id="pointed-default"),
        pytest.param(write_bound_function_solver(), 0, id="binding"),
        pytest.param(write_parent_solver(), 0, id="parent"),
        pytest.param(write_imported_solver(block=True), 0, id="imported"),
        pytest.param(
            write_repeated_solver(pointer_first=True), 0, id="repeated"
        ),
        pytest.param(write_nested_solver("q"), 0, id="nested-pointer"),
        pytest.param(write_nested_solver("update"), 0, id="nested"),
        pytest.param(write_hidden_solver(), 1, id="hidden"),
        pytest.param(write_shadowed_solver(), 0, id="shadowed"),
        pytest.param(write_block_solver(), 0, id="block"),
        pytest.param(write_block_solver(imported=True), 0, id="block-use"),
    ],
)
def test_component_sum_reads_values_written_by_dummy_argument(
    tmp_path, resident_builder, solver, launches
):
    binaries = build_solver(tmp_path, resident_builder, solver)
    check_component_sum(binaries, ["4", "2"], launches)


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(write_labelled_solver(), id="plain"),
        pytest.param(write_shared_solver(), id="shared"),
        pytest.param(write_continued_solver(loop=True), id="continued"),
        pytest.param(write_while_solver(), id="while"),
    ],
)
def test_component_sum_includes_both_updates(
    tmp_path, resident_builder, solver
):
    binaries = build_solver(tmp_path, resident_builder, solver)
    check_component_sum(binaries, ["6", "3"], 0)


@pytest.mark.parametrize(
    ("type_spec", "launches"), [("integer", 2), ("integer(c_int)", 0)]
)
def test_component_sum_includes_change_by_unresolved_call(
    tmp_path, resident_builder, type_spec, launches
):
    interface = dedent("""\
        interface
          subroutine unknown(a) bind(c, name="increment")
            import c_int
            integer(c_int) :: a(6)
          end subroutine
        end interface
        """)
    changes = dedent("""\
        call write_values(d%bcs)
        call unknown(d%bcs)
        call write_values(d%bcs)""")
    solver = (
        write_solver(type_spec)
        .replace("type solver", interface + "type solver")
        .replace("call write_values(d%bcs)", changes)
    )

    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {
            "solver.f90": solver,
            "increment.f90": RESIDENT / "components/increment.f90",
        },
        {"check_sum": RESIDENT / "components/sum.f90"},
        ("fft_dp::*",),
    )

    check_component_sum(binaries, ["7", "4"], launches)


@pytest.mark.parametrize("type_spec", ["integer", "integer(c_int)"])
@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("t = consume((d%bcs))", id="argument"),
        pytest.param(READ_ASSOCIATED_COMPONENT, id="selector"),
    ],
)
def test_parenthesized_component_reader_sees_each_host_write(
    tmp_path, resident_builder, type_spec, statement
):
    solver = write_reading_solver(statement, type_spec, loop=True)
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"solver.f90": solver},
        {"check_sum": RESIDENT / "components/sum.f90"},
        ("fft_dp::*",),
    )
    check_component_sum(binaries, ["5", "2"], 0)
