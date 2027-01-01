"""
An allocatable array that one object of derived type holds is bound like any
array.
"""

from itertools import product
from textwrap import dedent, indent
from typing import NamedTuple

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of
from compiler.scopes.resident_entries import export_resident_entries
from compiler.source_analysis.component_bindings import find_component_access
from compiler.source_analysis.source_effects import SourceEffects
from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
    run_fortran_program,
)
from compiler.tests.resident_components_support import (
    PROFILING,
    PROFILING_SOURCE,
    ROUTINES,
)
from compiler.tests.source_paths import RESIDENT


def prepare_text(directory, text):
    return prepare_sources(
        directory, {"profiling.f90": text}, ROUTINES
    ).select_source("profiling.f90")


def test_nests_bind_arrays_of_object_and_host_code_asks_for_them_by_where_they_stand(
    tmp_path,
):
    prepared, text = prepare_text(tmp_path, PROFILING_SOURCE)
    assert prepared["selection"]["rejected"] == []
    planes = read_routine_text(text, "planes")

    # Each array is bound under the object's name, with its own bounds.
    for name in ("energy", "flux"):
        assert (
            f"=resident%bind_real64(current%{name},lbound(current%{name}),.true., &\n"
            in planes
        )
        assert f"          lbound(current%{name},1), &\n" in planes

    # The routine bound to the type of the mean is handed the object.
    # It asks for the array it reads by the name it has there, and for the one
    # it changes through its polymorphic dummy.
    assert prepared["followed"] == ["profiling::add"]
    add = read_routine_text(text, "add")
    order = [
        "fort_host1 = allocated(profs%energy)",
        "fort_host2 = allocated(self%energy)",
        "if (fort_host1) call resident%observe([ &\n          resident%held(profs%energy)])",
        "if (fort_host2) call resident%host_takes([ &\n          resident%held(self%energy)])",
        "self%energy = self%energy + weight * profs%energy",
    ]
    assert [add.index(item) for item in order] == sorted(
        add.index(item) for item in order
    )
    step = read_routine_text(text, "step")

    # A function that is not looked into is handed the object whole: every array
    # of it comes up to date.
    peak = step[
        step.index("call mean%add(current, dt)") : step.index(
            "largest = max(largest, peak(current))"
        )
    ]
    for name in ("energy", "flux"):
        assert f"resident%held(current%{name})" in peak
    assert "host_modify" not in peak
    assert "publish" not in peak

    # An array of the same type and name in an object of a list is not one that
    # entries bind here as such, but may be one in memory: no access to one
    # array covers it, so every value comes back.
    last = step[step.index("largest = max(largest, peak(current))") :]
    assert (
        """\
      if (resident%active) call resident%publish()
    end block
runs(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt
"""
        in last
    )


@pytest.mark.parametrize("source", ["other", "runs(1)%profs"])
def test_object_that_is_assigned_whole_gives_up_what_entries_keep_of_its_arrays(
    tmp_path, source
):
    text = PROFILING.replace(":: current", ":: current, other").replace(
        "runs(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt",
        f"if (dt < 0) current = {source}",
    )
    prepared, text = prepare_text(tmp_path, text)
    finding = next(
        item for item in prepared["audit"] if "current =" in item["text"]
    )
    if source == "runs(1)%profs":
        # The source can hold allocations separate from runs itself.
        assert finding["access"] == "publish"
        return
    assert (finding["access"], finding["arrays"]) == (
        "release",
        ["current%energy", "current%flux"],
    )
    step = read_routine_text(text, "step")

    # The assignment may allocate the arrays anew: the domain lets go of them
    # first.
    assert "call resident%release(current%energy)" in step
    assert "call resident%release(current%flux)" in step


def test_type_bound_call_receives_object_with_its_arrays(
    tmp_path,
):
    source = RESIDENT / "components/types.f90"
    exported = export_resident_entries(
        [source], ["sel::step"], tmp_path / "exported"
    )

    # The loop that calls add through state stays on the host: add changes what
    # state holds.
    (loop,) = exported["rejected"]
    assert ("types::state%total", "write") in {
        (item["resource"], item["access"]) for item in loop["arrays"]
    }

    # A function bound to the type is a call too: peak reads what state holds,
    # and its statements are followed.
    assert exported["followed"] == ["types::peak"]
    (statement,) = (
        item
        for item in exported["host_statements"]
        if item["routine"] == "sel::step"
    )
    assert statement["calls"] == ["types::peak"]
    assert [
        (item["resource"], item["access"]) for item in statement["arrays"]
    ] == [("types::state%total", "read")]


# An entry, and host statements that reach its array through associate names.
ASSOCIATING = dedent("""\
    module m
    implicit none
    real :: a(10), b(10)
    contains
    subroutine s(n)
    integer :: n, i
    do i = 1, n
      a(i) = a(i) + 1
    end do
    associate (p => a)
      p(1) = 0
      b(2) = p(2)
      associate (q => p, p => b)
        q(3) = p(3)
      end associate
    end associate
    end subroutine
    end module
    """)


def test_what_host_code_does_through_associate_name_it_does_to_array(
    tmp_path,
):
    source = tmp_path / "m.f90"
    source.write_text(ASSOCIATING)
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    uses = {
        statement["text"]: [
            (item["resource"], item["name"], item["access"])
            for item in statement["arrays"]
        ]
        for statement in exported["host_statements"]
    }

    # The statements ask for a by the name they see it under.
    assert uses["p(1) = 0"] == [("m::a", "p", "write")]
    assert uses["b(2) = p(2)"] == [
        ("m::a", "p", "read"),
        ("m::b", "b", "write"),
    ]

    # An inner construct may associate a name with an outer associate name, and
    # give an outer one another array.
    assert uses["q(3) = p(3)"] == [
        ("m::a", "q", "write"),
        ("m::b", "p", "read"),
    ]


def write_solver(type_spec, dummy="integer"):
    """Write an Entry that changes a component through a Dummy argument."""
    return dedent(f"""\
        module fft_dp
          use iso_c_binding, only: c_int, c_int32_t
          implicit none
          type solver
            {type_spec} :: bcs(6)
          end type
        contains
          subroutine write_values(a)
            {dummy}, contiguous, intent(inout) :: a(:)
            integer i
            do i = 1, size(a)
              a(i) = a(i) + 1
            end do
          end subroutine
          subroutine init(d, v)
            type(solver), intent(inout) :: d
            integer, intent(out) :: v
            call write_values(d%bcs)
            v = sum(d%bcs(1:2))
          end subroutine
        end module
        """)


def prepare_solver_init(tmp_path, source, entries=1):
    """Prepare the solver and read the caller of write_values."""
    prepared, text = prepare_sources(
        tmp_path, {"solver.f90": source}, ("fft_dp::*",)
    ).select_source("solver.f90")

    assert prepared["selection"]["entries"] == entries
    return read_routine_text(text, "init")


@pytest.mark.parametrize(
    "type_spec",
    ["integer", "integer(kind=4)", "integer(c_int)", "integer(c_int32_t)"],
)
def test_host_reads_component_written_through_dummy_argument(
    tmp_path, type_spec
):
    solver = write_solver(type_spec)

    routine = prepare_solver_init(tmp_path, solver)

    before_sum = routine[
        routine.index("call write_values(d%bcs)") : routine.index("v = sum")
    ]
    assert "call resident%observe" in before_sum
    assert "resident%held(d%bcs)" in before_sum


@pytest.mark.parametrize(
    "type_spec",
    ["integer(kind(c_int))", "integer(max(4, c_int))"],
)
def test_unknown_component_kind_ends_stay_before_entry(tmp_path, type_spec):
    solver = write_solver(type_spec)

    routine = prepare_solver_init(tmp_path, solver)

    before_call = routine[: routine.index("call write_values(d%bcs)")]
    assert "call resident%end_epoch()" in before_call


@pytest.mark.parametrize("change", ["d%bcs(1) = v", "call unknown(d%bcs)"])
def test_host_changes_component_before_entry_reads_dummy_argument(
    tmp_path, change
):
    solver = write_solver("integer").replace(
        "v = sum(d%bcs(1:2))",
        dedent(f"""\
            v = 5
            {change}
            call write_values(d%bcs)"""),
    )

    routine = prepare_solver_init(tmp_path, solver)

    before_change = routine[routine.index("v = 5") : routine.index(change)]
    if change.startswith("call unknown"):
        assert "call resident%publish()" in before_change
    else:
        assert "call resident%host_takes" in before_change
        assert "resident%held(d%bcs)" in before_change


@pytest.mark.parametrize(
    "type_spec", ["integer(c_int32_t)", "integer(max(4, c_int))"]
)
def test_unknown_dummy_kind_keeps_loop_on_host(tmp_path, type_spec):
    solver = write_solver(type_spec, dummy="integer(kind(c_int))")

    routine = prepare_solver_init(tmp_path, solver, entries=0)

    assert "resident%end_epoch()" not in routine
    assert "call write_values(d%bcs)" in routine


def write_reentering_solver(type_spec, *, indirect=False):
    """Open another stay before the loop writes the component."""
    enter = "call activate()" if indirect else "!$fort enter"
    solver = write_solver(type_spec).replace(
        "do i = 1, size(a)",
        dedent(f"""\
            {enter}
            do i = 1, size(a)"""),
    )
    if not indirect:
        return solver

    activate = dedent("""\
        subroutine activate()
          !$fort enter
        end subroutine
        """)
    return solver.replace("end module", activate + "end module")


@pytest.mark.parametrize("indirect", [False, True])
def test_untracked_component_stays_on_host_when_callee_opens_stay(
    tmp_path, indirect
):
    solver = write_reentering_solver("integer(kind(c_int))", indirect=indirect)

    prepare_solver_init(tmp_path, solver, entries=0)


def write_activating_solver(type_spec, call):
    """Open another stay when evaluating a condition or Actual argument."""
    activate = dedent("""\
        logical function activate()
          !$fort enter
          activate = .true.
        end function
        """)
    return (
        write_solver(type_spec)
        .replace("call write_values(d%bcs)", call)
        .replace("end module", activate + "end module")
    )


@pytest.mark.parametrize(
    "call",
    [
        "if (activate()) call write_values(d%bcs)",
        "call write_values(d%bcs(merge(1,2,activate()):))",
    ],
)
def test_entry_stays_on_host_when_function_can_reopen_stay_before_call(
    tmp_path, call
):
    solver = write_activating_solver("integer(kind(c_int))", call)

    prepare_solver_init(tmp_path, solver, entries=0)


def test_opening_stay_in_untracked_call_preserves_unrelated_entry(tmp_path):
    solver = write_reentering_solver("integer(kind(c_int))")
    other = write_solver("integer").replace("fft_dp", "tracked")

    prepared, text = prepare_sources(
        tmp_path,
        {"solver.f90": solver, "other.f90": other},
        ("fft_dp::*", "tracked::*"),
    ).select_source("other.f90")

    assert prepared["selection"]["entries"] == 1
    assert "resident%bind_integer32" in read_routine_text(text, "write_values")
    (rejected,) = prepared["selection"]["rejected"]
    assert rejected["routine"] == "fft_dp::write_values"
    assert "untracked component" in rejected["reason"]


def write_forwarding_solver(type_spec="integer(kind(c_int))"):
    """Pass the array through an assumed-shape Dummy argument."""
    forward = dedent("""\
        subroutine forward(a)
          integer, intent(inout) :: a(:)
          call write_values(a)
        end subroutine
        """)
    return (
        write_solver(type_spec)
        .replace("call write_values(d%bcs)", "call forward(d%bcs)")
        .replace("end module", forward + "end module")
    )


def write_shaped_solver(
    shape, type_spec="integer(kind(c_int))", *, implicit=False
):
    """Give the Dummy argument its shape in a separate statement."""
    typing = "implicit integer(a)" if implicit else "integer :: a"
    declaration = dedent(f"""\
        {typing}
        {shape}""")
    return write_forwarding_solver(type_spec).replace(
        "integer, intent(inout) :: a(:)", declaration
    )


def write_polymorphic_solver(type_spec="integer(kind(c_int))"):
    """Forward an unlimited polymorphic array after SELECT TYPE."""
    forward = dedent("""\
        select type(x => a)
        type is(integer)
          call write_values(x)
        end select""")
    return (
        write_forwarding_solver(type_spec)
        .replace("integer, intent(inout) :: a(:)", "class(*) :: a(:)")
        .replace(", contiguous", "")
        .replace("call write_values(a)", forward)
    )


def write_forwarding_pointer_solver():
    """Forward the contiguous Dummy argument through a pointer."""
    indirect = dedent("""\
        procedure(write_values), pointer :: q
        q => write_values
        call q(a)""")
    return (
        write_forwarding_solver()
        .replace(
            "integer, intent(inout) :: a(:)", "integer, contiguous :: a(:)"
        )
        .replace("call write_values(a)", indirect)
    )


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(write_forwarding_solver(), id="direct"),
        pytest.param(write_polymorphic_solver(), id="polymorphic"),
        pytest.param(write_forwarding_pointer_solver(), id="pointer"),
        pytest.param(write_shaped_solver("dimension a(6)"), id="dimension"),
        pytest.param(write_shaped_solver("dimension a(:)"), id="assumed"),
        pytest.param(write_shaped_solver("target :: a(6)"), id="target"),
        pytest.param(
            write_shaped_solver("dimension a(6)", implicit=True), id="implicit"
        ),
    ],
)
def test_stay_ends_before_forwarding_component_to_entry(tmp_path, solver):
    prepared, text = prepare_sources(
        tmp_path,
        {"solver.f90": solver},
        ("fft_dp::init", "fft_dp::write_values"),
    ).select_source("solver.f90")

    assert prepared["selection"]["entries"] == 1
    routine = read_routine_text(text, "init")
    before_call = routine[: routine.index("call forward(d%bcs)")]
    assert "call resident%end_epoch()" in before_call


@pytest.mark.parametrize(
    "declaration", ["implicit integer(a)", "class(*) :: a"]
)
def test_scalar_argument_keeps_stay_for_unrelated_array(tmp_path, declaration):
    update = dedent("""\
        integer :: other(6)
        other = 0
        call write_values(other)""")
    solver = (
        write_forwarding_solver()
        .replace("integer, intent(inout) :: a(:)", declaration)
        .replace("call write_values(a)", update)
        .replace("call forward(d%bcs)", "call forward(d%bcs(1))")
    )
    routine = prepare_solver_init(tmp_path, solver)

    assert "resident%end_epoch" not in routine


def write_pure_reader_solver():
    """Pass the component to a PURE function through a Dummy argument."""
    readers = dedent("""\
        pure integer function read_values(a)
          integer, intent(in) :: a(:)
          read_values = sum(a(1:2))
        end function
        pure integer function read_component(q, d)
          procedure(read_values) :: q
          type(solver), intent(in) :: d
          read_component = q(d%bcs)
        end function
        """)
    return (
        write_solver("integer(kind(c_int))")
        .replace("  subroutine init", readers + "  subroutine init")
        .replace("v = sum(d%bcs(1:2))", "v = read_component(read_values, d)")
    )


def test_stay_ends_before_writer_and_leaves_pure_reader_intact(tmp_path):
    prepared, text = prepare_sources(
        tmp_path,
        {"solver.f90": write_pure_reader_solver()},
        ("fft_dp::write_values", "fft_dp::init"),
    ).select_source("solver.f90")

    assert prepared["selection"]["entries"] == 1
    assert "resident%" not in read_routine_text(text, "read_component")
    caller = read_routine_text(text, "init")
    assert "resident%end_epoch()" in caller[: caller.index("call write_values")]


def write_callback_solver(*, hidden=False):
    """Call a scalar function while reading an untracked component."""
    use = "v = f(1) + a(1)"
    if hidden:
        use = dedent("""\
            block
              procedure(write_values), pointer :: f
              f => write_values
              call f(a)
            end block
            v = a(1)""")

    functions = dedent("""\
        pure integer function twice(x)
          integer, intent(in) :: x
          twice = 2 * x
        end function
        integer function read_values(f, a) result(v)
          procedure(twice) :: f
          integer, contiguous :: a(:)
          USE_CALLBACK
        end function
        """).replace("USE_CALLBACK", use)
    call = dedent("""\
        !$fort enter
        v = read_values(twice, d%bcs)""")
    return (
        write_solver("integer(kind(c_int))")
        .replace("  subroutine init", functions + "  subroutine init")
        .replace("call write_values(d%bcs)", call)
    )


def test_pure_scalar_callback_keeps_unrelated_entry(tmp_path):
    solver = write_callback_solver()

    routine = prepare_solver_init(tmp_path, solver)

    assert "resident%end_epoch()" not in routine


def test_pointer_hiding_pure_callback_can_reach_writer(tmp_path):
    solver = write_callback_solver(hidden=True)

    prepare_solver_init(tmp_path, solver, entries=0)


def test_reading_element_field_preserves_entry(tmp_path):
    solver = dedent("""\
        module fft_dp
          implicit none
          type point
            integer :: i
          end type
        contains
          subroutine read_values(a, out)
            integer, intent(in) :: a(:)
            integer, intent(out) :: out(:)
            integer i
            do i = 1, size(a)
              out(i) = a(i) + 1
            end do
          end subroutine
          subroutine init(points, out)
            type(point) :: points(:)
            integer :: out(:)
            !$fort enter
            call read_values(points%i, out)
          end subroutine
        end module
        """)

    prepare_solver_init(tmp_path, solver)


def write_section_solver():
    """Pass part of the component through an associate name."""
    alias = dedent("""\
        associate (part => d%bcs(1:4))
          call write_values(part)
        end associate""")
    return write_solver("integer(kind(c_int))").replace(
        "call write_values(d%bcs)", alias
    )


def write_solver_with_second_type():
    """Also declare an object whose component kind is known."""
    known = dedent("""\
        type known
          integer :: bcs(6)
        end type
        type(known) :: other
        """)
    return write_solver("integer(kind(c_int))").replace(
        "contains", known + "contains"
    )


def write_shadowed_solver():
    """Hide the selector's object behind a declaration of another type."""
    alias = dedent("""\
        associate (part => d%bcs(1:4))
          block
            type(known) :: d
            call write_values(part)
          end block
        end associate""")
    return write_solver_with_second_type().replace(
        "call write_values(d%bcs)", alias
    )


def write_block_solver(*, imported=False):
    """Hide the outer associate name with a declaration or USE in a BLOCK."""
    extra = ""
    declaration = "type(solver) :: e"
    if imported:
        extra = dedent("""\
            module extra
              use iso_c_binding, only: c_int
              type data
                integer(kind(c_int)) :: bcs(6)
              end type
              type(data) :: obj
            end module
            """)
        declaration = "use extra, only: e => obj"

    alias = dedent(f"""\
        associate (e => other)
          block
            {declaration}
            e%bcs = d%bcs
            associate (part => e%bcs)
              call write_values(part)
            end associate
            d%bcs = e%bcs
          end block
        end associate""")
    return extra + write_solver_with_second_type().replace(
        "call write_values(d%bcs)", alias
    )


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(write_section_solver(), id="section"),
        pytest.param(write_shadowed_solver(), id="shadowed"),
        pytest.param(write_block_solver(), id="block"),
        pytest.param(write_block_solver(imported=True), id="block-use"),
    ],
)
def test_stay_ends_before_handing_associated_component_to_entry(
    tmp_path, solver
):
    routine = prepare_solver_init(tmp_path, solver)

    before_call = routine[: routine.index("call write_values(part)")]
    assert "call resident%end_epoch()" in before_call


def write_indirect_solver(type_spec):
    """Call the Entry through a pointer."""
    indirect = dedent("""\
        procedure(write_values), pointer :: q
        q => write_values
        call q(d%bcs)""")
    return write_solver(type_spec).replace("call write_values(d%bcs)", indirect)


@pytest.mark.parametrize(
    ("type_spec", "ends_stay"),
    [("integer(kind(c_int))", True), ("integer", False)],
)
def test_indirect_entry_ends_stay_only_for_unknown_component_kind(
    tmp_path, type_spec, ends_stay
):
    routine = prepare_solver_init(tmp_path, write_indirect_solver(type_spec))

    before_call = routine[: routine.index("call q(d%bcs)")]
    assert ("call resident%end_epoch()" in before_call) == ends_stay


def write_parent_solver():
    """Pass the inherited array through the parent component."""
    types = dedent("""\
        end type
        type, extends(parent) :: solver
        end type""")
    return (
        write_indirect_solver("integer(kind(c_int))")
        .replace("type solver", "type parent")
        .replace("end type", types)
        .replace("call q(d%bcs)", "call q(d%parent%bcs)")
    )


def test_stay_ends_before_pointer_receives_parent_component(tmp_path):
    routine = prepare_solver_init(tmp_path, write_parent_solver())

    assert "call resident%end_epoch()" in routine[: routine.index("call q(")]


def write_labelled_solver():
    """End a labelled DO with the call of the Entry."""
    loop = dedent("""\
        integer i
        do 11 i = 1, 2
        11 call write_values(d%bcs)""")
    return write_solver("integer(kind(c_int))").replace(
        "call write_values(d%bcs)", loop
    )


def test_stay_ends_at_labelled_call_on_every_iteration(tmp_path):
    routine = prepare_solver_init(tmp_path, write_labelled_solver())

    in_loop = routine[
        routine.index("do i = 1, 2") : routine.index("call write_values")
    ]
    assert "call resident%end_epoch()" in in_loop


def write_update_solver(call):
    """Call the Entry from an INTEGER function."""
    update = dedent("""\
        integer function update(a)
          integer, contiguous :: a(:)
          call write_values(a)
          update = 0
        end function
        """)
    return (
        write_solver("integer(kind(c_int))")
        .replace("call write_values(d%bcs)", call)
        .replace("  subroutine init", update + "  subroutine init")
    )


@pytest.mark.parametrize("actual", ["d%bcs", "a=d%bcs", "a=d%bcs(:)"])
def test_stay_ends_before_function_receives_component(tmp_path, actual):
    statement = f"v = update({actual})"
    caller = prepare_solver_init(tmp_path, write_update_solver(statement))

    assert "resident%end_epoch()" in caller[: caller.index(statement)]


class CallbackCase(NamedTuple):
    type_spec: str
    syntax: str
    array: str
    reference: str

    def write_call(self):
        actual = (
            "part" if self.reference == "alias" else CALLBACK_ARRAYS[self.array]
        )
        return CALLBACK_CALLS[self.syntax].format(x=actual)

    def write_prepared_call(self):
        """Expand whole-array associate names as preparation does."""
        if self.reference == "alias" and self.array == "whole":
            return self._replace(reference="direct").write_call()
        return self.write_call()

    def count_expected_launches(self):
        """Require host execution for unresolved component handovers."""
        return COMPONENT_LAUNCHES[self.type_spec]


# The callback may have another target even when write_values is known.
# Publish tracked components before every call form, including section aliases.
# An untracked component still ends the Stay.
COMPONENT_LAUNCHES = {"integer": 1, "integer(kind(c_int))": 0}

CALLBACK_CALLS = {
    "positional": "call q({x}, 1)",
    "keyword": "call q(a=1, x={x})",
    "mixed": "call q({x}, a=1)",
}
CALLBACK_ARRAYS = {"whole": "d%bcs", "section": "d%bcs(:)"}

CUDA_CALLBACKS = [
    CallbackCase("integer", "positional", "section", "direct"),
    CallbackCase("integer", "positional", "whole", "alias"),
    CallbackCase("integer(kind(c_int))", "keyword", "section", "alias"),
    CallbackCase("integer", "mixed", "section", "alias"),
]
CALLBACKS = PairwiseCases(
    valid=(
        CallbackCase(*values)
        for values in product(
            COMPONENT_LAUNCHES,
            CALLBACK_CALLS,
            CALLBACK_ARRAYS,
            ("direct", "alias"),
        )
    ),
    defaults=[
        CallbackCase("integer", "positional", "whole", "direct"),
        CallbackCase("integer", "keyword", "whole", "direct"),
        CallbackCase("integer", "mixed", "whole", "direct"),
        CallbackCase("integer(kind(c_int))", "positional", "whole", "direct"),
        CallbackCase("integer(kind(c_int))", "keyword", "whole", "direct"),
        CallbackCase("integer(kind(c_int))", "mixed", "whole", "direct"),
        *CUDA_CALLBACKS,
    ],
    exhaustive_env="FORT_TEST_CALLBACK_EXHAUSTIVE",
)


def test_callback_keywords_cover_pairs():
    CALLBACKS.assert_coverage(
        required=(
            case
            for case in CALLBACKS.valid
            if case.array == "whole" and case.reference == "direct"
        )
    )
    assert {case.count_expected_launches() for case in CUDA_CALLBACKS} == {0, 1}


def write_keyword_callback_solver(case):
    """Call write_values(a, x) through a Dummy argument named q(x, a)."""
    statement = case.write_call()
    if case.reference == "alias":
        statement = dedent(f"""\
            associate(part => {CALLBACK_ARRAYS[case.array]})
              {statement}
            end associate""")

    callback = dedent("""\
        subroutine work(q, d)
          interface
            subroutine q(x, a)
              integer, contiguous, intent(inout) :: x(:)
              integer, intent(in) :: a
            end subroutine
          end interface
          type(solver) :: d
        {statement}
        end subroutine
        """).format(statement=indent(statement, "  "))
    header = dedent("""\
        subroutine write_values(a, x)
          integer, intent(in) :: x""")
    return (
        write_solver(case.type_spec)
        .replace("subroutine write_values(a)", header)
        .replace("call write_values(d%bcs)", "call work(write_values, d)")
        .replace("end module", callback + "end module")
    )


@pytest.mark.parametrize("case", CALLBACKS.select(), ids="-".join)
def test_callback_keywords_follow_interface(tmp_path, case):
    solver = write_keyword_callback_solver(case)
    prepared, text = prepare_sources(
        tmp_path, {"solver.f90": solver}, ("fft_dp::*",)
    ).select_source("solver.f90")
    assert prepared["selection"]["entries"] == 1
    work = read_routine_text(text, "work")
    before = work[: work.index(case.write_prepared_call())]

    launches = case.count_expected_launches()
    assert ("resident%end_epoch()" in before) == (launches == 0)
    if launches:
        assert "resident%publish()" in before
        init = read_routine_text(text, "init")
        before_sum = init[init.index("call work(") : init.index("v = sum")]
        assert "resident%observe(" in before_sum
        assert "resident%held(d%bcs)" in before_sum


@pytest.mark.parametrize("case", CALLBACKS.select(), ids="-".join)
def test_callback_keywords_native_sum(tmp_path, case):
    solver = write_keyword_callback_solver(case)
    output = run_fortran_program(
        tmp_path / "native", [solver], main=RESIDENT / "components/sum.f90"
    )
    assert output.split() == ["4", "2"]


def write_indirect_function_solver(*, block=False):
    """Forward the component to the Entry through a function pointer."""
    indirect = dedent("""\
        procedure(update), pointer :: q
        q => update
        v = q(d%bcs)""")
    if block:
        indirect = dedent("""\
            integer q(1)
            block
              procedure(update), pointer :: q
              q => update
              if (.true.) v = q(d%bcs)
            end block""")
    return write_update_solver(indirect)


def write_bound_function_solver():
    """Call the writer through a type binding."""
    binding = dedent("""\
        contains
          procedure, nopass :: q => update
        end type""")
    return write_update_solver("v = d%q(d%bcs)").replace("end type", binding)


def write_component_function_solver(*, forwarded=False):
    """Call the writer through a function pointer in an object."""
    holder = dedent("""\
        type holder
          procedure(update), pointer, nopass :: q
        end type
        """)
    if forwarded:
        forward = dedent("""\
            integer function forward(a)
              integer, contiguous :: a(:)
              type(holder) :: h
              h%q => update
              forward = h%q(a)
            end function
            """)
        solver = write_update_solver("v = forward(d%bcs)").replace(
            "end module", forward + "end module"
        )
    else:
        call = dedent("""\
            type(holder) :: h
            h%q => update
            v = h%q(d%bcs)""")
        solver = write_update_solver(call)
    return solver.replace("contains", holder + "contains")


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(write_bound_function_solver(), id="binding"),
        pytest.param(write_component_function_solver(), id="component"),
        pytest.param(
            write_component_function_solver(forwarded=True), id="forwarded"
        ),
    ],
)
def test_stay_ends_before_function_of_object_receives_component(
    tmp_path, solver
):
    routine = prepare_solver_init(tmp_path, solver)

    assert "call resident%end_epoch()" in routine[: routine.index("v = ")]


def test_component_subscript_is_not_call_to_same_named_entry(tmp_path):
    component = dedent("""\
          integer :: write_values(6) = 1
        end type""")
    solver = (
        write_solver("integer(kind(c_int))")
        .replace("end type", component)
        .replace("call write_values(d%bcs)", "v = sum(d%write_values(d%bcs))")
    )
    routine = prepare_solver_init(tmp_path, solver)

    assert "resident%end_epoch()" not in routine


def write_separate_pointer_solver(*, block):
    """Give just one of two functions POINTER in a separate statement."""
    separate = dedent("""\
        procedure(update) :: q, sibling
        integer :: data
        pointer :: data, q""")
    return write_indirect_function_solver(block=block).replace(
        "procedure(update), pointer :: q", separate
    )


def write_interface_pointer_solver(*, block):
    """Give the pointer its signature in an interface block."""
    interface = dedent("""\
        interface
          integer function q(a)
            integer, contiguous :: a(:)
          end function
        end interface
        pointer :: q""")
    return write_indirect_function_solver(block=block).replace(
        "procedure(update), pointer :: q", interface
    )


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize(
    "write_input",
    [
        write_indirect_function_solver,
        write_separate_pointer_solver,
        write_interface_pointer_solver,
    ],
)
def test_stay_ends_before_function_pointer_can_forward_component(
    tmp_path, block, write_input
):
    solver = write_input(block=block)
    routine = prepare_solver_init(tmp_path, solver).replace(" % ", "%")

    assert (
        "call resident%end_epoch()" in routine[: routine.index("v = q(d%bcs)")]
    )


def test_stay_ends_before_function_pointer_receives_keyword_argument(tmp_path):
    solver = write_indirect_function_solver(block=True).replace(
        "q(d%bcs)", "q(a=d%bcs)"
    )
    caller = prepare_solver_init(tmp_path, solver)

    assert (
        "resident%end_epoch()" in caller[: caller.index("v = q(a = d % bcs)")]
    )


def write_imported_solver(*, block):
    """Call a function pointer through a USE rename."""
    extra = dedent("""\
        module extra
          implicit none
          abstract interface
            integer function update_sig(a)
              integer, contiguous :: a(:)
            end function
          end interface
          procedure(update_sig), pointer :: holder
        end module
        """)
    solver = write_indirect_function_solver(block=block)
    pointer = "procedure(update), pointer :: q"
    use = "use extra, only: q => holder"
    if block:
        return extra + solver.replace(pointer, use)

    header = dedent(f"""\
        subroutine init(d, v)
          {use}""")
    return extra + solver.replace(pointer, "").replace(
        "subroutine init(d, v)", header
    )


@pytest.mark.parametrize("block", [False, True])
def test_use_rename_preserves_pointer_target(tmp_path, block):
    solver = write_imported_solver(block=block)
    routine = prepare_solver_init(tmp_path, solver)

    assert "call resident%end_epoch()" in routine[: routine.index("v = q(")]


def write_repeated_solver(*, pointer_first):
    """Call a pointer and a module function with identical text."""
    other = dedent("""\
        integer function q(a)
          integer :: a(:)
          q = 0
        end function
        """)
    solver = (
        write_indirect_function_solver(block=True)
        .replace("integer q(1)", "")
        .replace("end module", other + "end module")
    )
    if pointer_first:
        after = dedent("""\
            end block
            v = q(d%bcs)""")
        return solver.replace("end block", after)

    before = dedent("""\
        v = q(d%bcs)
        block""")
    return solver.replace("block", before, 1)


@pytest.mark.parametrize("pointer_first", [False, True])
def test_identical_calls_retain_opaque_target(tmp_path, pointer_first):
    solver = write_repeated_solver(pointer_first=pointer_first)
    routine = prepare_solver_init(tmp_path, solver)

    before, between, _ = routine.replace(" % ", "%").split("v = q(d%bcs)")
    assert "call resident%end_epoch()" in before
    assert "call resident%end_epoch()" in between

    assert (
        "resident%end_epoch()"
        in routine.split("if (.TRUE.) then")[1].split("v = q")[0]
    )

    enter = dedent("""\
        !$fort enter
        block""")
    opening = solver.replace("block", enter, 1)
    prepare_solver_init(tmp_path / "opening", opening, entries=0)


@pytest.mark.parametrize(
    "imported", ["use settings", "use settings, only: options"]
)
def test_block_import_of_scalar_function_preserves_entry(tmp_path, imported):
    # The sources hold the function but not the declaration of options.
    client = dedent("""\
        module client
        contains
          integer function read_value(x)
            integer, intent(in) :: x
            read_value = x
          end function
        end module
        """)
    block = dedent(f"""\
        !$fort enter
        call write_values(d%bcs)
        block
          use client
          {imported}
          v = read_value(options%setting)
        end block
        !$fort leave""")
    solver = write_solver("integer").replace("call write_values(d%bcs)", block)

    prepare_solver_init(tmp_path, client + solver)


def test_block_import_hides_same_named_module_routine(tmp_path):
    writer = write_solver("integer").replace("fft_dp", "writer")
    calls = dedent("""\
        block
          use writer, only: q => write_values
          call q(d%bcs)
        end block
        call q(d%bcs)""")
    other = dedent("""\
        subroutine q(a)
          integer, contiguous :: a(:)
        end subroutine
        """)
    solver = (
        write_solver("integer(kind(c_int))")
        .replace("call write_values(d%bcs)", calls)
        .replace("end module", other + "end module")
    )
    prepared, text = prepare_sources(
        tmp_path,
        {"writer.f90": writer, "solver.f90": solver},
        ("fft_dp::init", "writer::write_values"),
    ).select_source("solver.f90")

    assert prepared["selection"]["entries"] == 1
    routine = read_routine_text(text, "init")
    assert "call resident%end_epoch()" in routine[: routine.index("call q(")]


def write_while_solver():
    """Reopen the stay between two evaluations of the DO WHILE condition."""
    loop = dedent("""\
        do while (update(d%bcs) == 0)
          !$fort enter
        end do""")
    update = dedent("""\
        integer function update(a)
          integer, contiguous :: a(:)
          integer, save :: n = 0
          n = n + 1
          call write_values(a)
          update = n - 1
        end function
        """)
    return (
        write_solver("integer(kind(c_int))")
        .replace("call write_values(d%bcs)", loop)
        .replace("end module", update + "end module")
    )


def test_untracked_component_stays_on_host_when_do_while_reopens_stay(tmp_path):
    prepare_solver_init(tmp_path, write_while_solver(), entries=0)


def write_nested_solver(function):
    """Call the Entry with a pointer and a function of the component."""
    header = dedent("""\
        subroutine write_values(a, n)
          integer, optional :: n""")
    call = dedent(f"""\
        integer, pointer :: y(:)
        integer, target :: r(6)
        q => update
        r = 3
        y => r
        call write_values(y, {function}(d%bcs))""")
    return (
        write_indirect_function_solver()
        .replace("subroutine write_values(a)", header)
        .replace("q => update\nv = q(d%bcs)", call)
    )


@pytest.mark.parametrize("function", ["q", "update"])
def test_stay_ends_before_function_in_call_handing_copy(tmp_path, function):
    routine = prepare_solver_init(
        tmp_path, write_nested_solver(function), entries=2
    )

    before = routine[: routine.index("call write_values(")]
    assert "call resident%end_epoch()" in before


def write_hidden_solver():
    """Hide the selector's object with both an associate name and a local."""
    use = dedent("""\
        associate (part => d%bcs, d => other)
          block
            integer :: d
            call write_values(part)
            v = sum(part(1:2))
          end block
        end associate""")
    return (
        write_solver("integer")
        .replace("contains", "type(solver) :: other\ncontains")
        .replace("call write_values(d%bcs)\n    v = sum(d%bcs(1:2))", use)
    )


def test_block_hiding_stand_in_keeps_declaration_before_host_access(tmp_path):
    routine = prepare_solver_init(tmp_path, write_hidden_solver())

    body = routine[routine.index("associate (part") : routine.index("v = sum")]
    assert "block\n    integer :: d" in body
    assert "resident%end_epoch()" not in body.split("call write_values")[0]
    assert "resident%held(d%bcs)" not in body
    assert "resident%publish()" in body


def write_external_solver(declaration):
    """Pass the updating function as a Dummy argument."""
    work = dedent(f"""\
        subroutine work(q, d, v)
          {declaration}
          type(solver) :: d
          integer :: v
          v = q(d%bcs)
        end subroutine
        """)
    return (
        write_update_solver("call work(update, d, v)")
        .replace("integer, contiguous :: a(:)", "integer :: a(6)")
        .replace("end module", work + "end module")
    )


@pytest.mark.parametrize(
    "declaration",
    [
        "integer, external :: q",
        "integer :: q; external q",
        "procedure(integer) :: q",
    ],
)
def test_external_function_may_forward_component(tmp_path, declaration):
    source = write_external_solver(declaration)
    _, text = prepare_sources(
        tmp_path, {"solver.f90": source}, ("fft_dp::*",)
    ).select_source("solver.f90")
    work = read_routine_text(text, "work")

    assert "call resident%end_epoch()" in work[: work.index("v = q(d%bcs)")]


@pytest.mark.parametrize(
    "declaration",
    ["procedure(integer) :: q", "integer, external :: q"],
)
@pytest.mark.parametrize("block", [False, True])
def test_imported_function_outside_module_can_forward_component(
    tmp_path, declaration, block
):
    api = dedent(f"""\
        module api
          {declaration}
        end module
        """)
    external = dedent("""\
        integer function q(a)
          use fft_dp, only: write_values
          integer :: a(6)
          call write_values(a)
          q = 0
        end function
        """)
    solver = write_solver("integer(kind(c_int))")
    if block:
        other = dedent("""\
            integer function update(a)
              integer :: a(6)
              update = 0
            end function
            end module""")
        call = dedent("""\
            block
              use api, only: update => q
              v = update(d%bcs)
            end block""")
        solver = solver.replace("end module", other)
    else:
        module = dedent("""\
            module fft_dp
              use api, only: update => q""")
        solver = solver.replace("module fft_dp", module)
        call = "v = update(d%bcs)"

    solver = solver.replace("call write_values(d%bcs)", call)
    caller = prepare_solver_init(tmp_path, api + solver + external)
    assert "resident%end_epoch()" in caller[: caller.index("v = update")]


def write_imported_subroutine_solver():
    """Pass the component to an external subroutine under a USE rename."""
    api = dedent("""\
        module api
          procedure() :: q
        end module
        module fft_dp
          use api, only: update => q""")
    external = dedent("""\
        subroutine q(a)
          use fft_dp, only: write_values
          integer :: a(6)
          call write_values(a)
        end subroutine
        """)
    return (
        write_solver("integer(kind(c_int))")
        .replace("module fft_dp", api)
        .replace("call write_values(d%bcs)", "call update(d%bcs)")
        + external
    )


def test_imported_subroutine_can_forward_component(tmp_path):
    caller = prepare_solver_init(tmp_path, write_imported_subroutine_solver())
    assert "resident%end_epoch()" in caller[: caller.index("call update")]


def write_host_callback_solver(target, call):
    """Call a Dummy argument from a Routine inside its host."""
    work = dedent(f"""\
        subroutine work(q, d)
          procedure({target}) :: q
          type(solver) :: d
          call inner()
        contains
          subroutine inner()
            integer :: v
            {call}
          end subroutine
        end subroutine
        end module
        """)
    return write_update_solver(f"call work({target}, d)").replace(
        "end module", work
    )


@pytest.mark.parametrize(
    ("target", "call"),
    [("update", "v = q(d%bcs)"), ("write_values", "call q(d%bcs)")],
)
def test_internal_routine_hands_component_to_host_callback(
    tmp_path, target, call
):
    source = write_host_callback_solver(target, call)
    _, text = prepare_sources(
        tmp_path, {"solver.f90": source}, ("fft_dp::*",)
    ).select_source("solver.f90")
    inner = read_routine_text(text, "inner")
    assert "call resident%end_epoch()" in inner[: inner.index(call)]


def test_host_callback_passed_to_sibling_can_reach_entry(tmp_path):
    relay = dedent("""\
        call relay(q)
        end subroutine
        subroutine relay(r)
          procedure(write_values) :: r
          call r(d%bcs)""")
    source = write_host_callback_solver(
        "write_values", "call q(d%bcs)"
    ).replace("call q(d%bcs)", relay)
    _, text = prepare_sources(
        tmp_path,
        {"solver.f90": source},
        ("fft_dp::init", "fft_dp::write_values"),
    ).select_source("solver.f90")
    sibling = read_routine_text(text, "relay")
    assert (
        "call resident%end_epoch()" in sibling[: sibling.index("call r(d%bcs)")]
    )


def write_pointed_solver(type_spec, argument="p"):
    """Pass an array component through a contiguous pointer."""
    call = dedent(f"""\
        integer, contiguous, pointer :: p(:)
        p => d%bcs
        call write_values({argument})""")
    return (
        write_solver(type_spec)
        .replace(
            "type(solver), intent(inout)", "type(solver), target, intent(inout)"
        )
        .replace("call write_values(d%bcs)", call)
    )


@pytest.mark.parametrize("argument", ["p", "p(:)"])
@pytest.mark.parametrize("type_spec", ["integer(kind(c_int))", "integer"])
def test_pointer_keeps_host_access_to_its_target(tmp_path, type_spec, argument):
    routine = prepare_solver_init(
        tmp_path, write_pointed_solver(type_spec, argument)
    )
    before, after = routine.split(f"call write_values({argument})")
    if type_spec == "integer":
        assert "call resident%end_epoch()" not in before
        assert "resident%observe(" in after[: after.index("v = sum")]
    else:
        assert "call resident%end_epoch()" in before


def write_bound_solver(label='"foo"', *, declared=False):
    """Forward the component to an Entry under a different Fortran name."""
    call = dedent(f"""\
        interface
          subroutine r(a) bind(c, name={label})
            import c_int
            integer(kind(c_int)) :: a(6)
          end subroutine
        end interface
        call r(d%bcs)""")
    if declared:
        call = dedent(f"""\
            interface
              subroutine sig(a) bind(c)
                import c_int
                integer(kind(c_int)) :: a(6)
              end subroutine
            end interface
            procedure(sig), bind(c, name={label}) :: r
            call r(d%bcs)""")
    external = dedent("""\
        subroutine q(a) bind(c, name="foo")
          use fft_dp, only: write_values, c_int
          integer(kind(c_int)) :: a(6)
          call write_values(a)
        end subroutine
        """)
    return (
        write_solver("integer(kind(c_int))").replace(
            "call write_values(d%bcs)", call
        )
        + external
    )


@pytest.mark.parametrize(
    ("label", "exit_needed"),
    [('"foo"', True), ('"Foo"', False), ('"f" // "oo"', True)],
)
@pytest.mark.parametrize("declared", [False, True])
def test_binding_label_identifies_writer_in_sources(
    tmp_path, label, exit_needed, declared
):
    caller = prepare_solver_init(
        tmp_path, write_bound_solver(label, declared=declared)
    )
    before = caller[: caller.index("call r(d%bcs)")]
    assert ("resident%end_epoch()" in before) is exit_needed


def test_interface_can_supply_default_c_binding(tmp_path):
    source = (
        write_bound_solver(declared=True)
        .replace('procedure(sig), bind(c, name="foo")', "procedure(sig)")
        .replace('name="foo"', 'name="r"')
    )
    caller = prepare_solver_init(tmp_path, source)
    assert "resident%end_epoch()" in caller[: caller.index("call r(d%bcs)")]


def write_assigning_solver(statement):
    """Increment an array through a defined assignment or its named Routine."""
    definition = dedent("""\
        type increment
          integer value
        end type
        interface assignment(=)
          module procedure add
        end interface
        contains
          subroutine add(a,b)
            integer, contiguous, intent(inout) :: a(:)
            type(increment), intent(in) :: b
            call write_values(a)
          end subroutine
          subroutine relay(a)
            integer, contiguous, intent(inout) :: a(:)
            a = increment(1)
          end subroutine""")
    return (
        write_solver("integer(kind(c_int))")
        .replace("contains", definition)
        .replace("call write_values(d%bcs)", statement)
    )


@pytest.mark.parametrize(
    ("statement", "exit_needed"),
    [
        ("d%bcs = increment(1)", True),
        ("if (d%bcs(1) > 0) d%bcs(:) = increment(1)", True),
        ("call add(d%bcs,increment(1))", True),
        ("call relay(d%bcs)", True),
        ("d%bcs = 2", False),
    ],
)
def test_defined_assignment_can_hand_component_to_writer(
    tmp_path, statement, exit_needed
):
    prepared, text = prepare_sources(
        tmp_path,
        {
            "solver.f90": write_assigning_solver(statement),
            "main.f90": RESIDENT / "components/sum.f90",
        },
        ("fft_dp::init", "fft_dp::write_values"),
    ).select_source("solver.f90")
    assert prepared["selection"]["entries"] == 1
    caller = read_routine_text(text, "init")
    if statement.startswith("if "):
        # The condition reads an untracked component.
        # Only the assignment can hand that array to an Entry.
        run = "".join(caller.lower().split())
        assert (
            run.index("resident%publish()")
            < run.index("if(d%bcs(1)>0)then")
            < run.index("resident%end_epoch()")
            < run.index("d%bcs(:)=increment(1)")
            < run.index("endif")
        )
        return
    before = caller[: caller.index(statement)]
    assert ("resident%end_epoch()" in before) is exit_needed


READ_ASSOCIATED_COMPONENT = dedent("""\
    associate (u => (d%bcs))
      t = consume(u)
    end associate""")


def write_reading_solver(
    statement, type_spec="integer(kind(c_int))", *, loop=False
):
    """Read the same component before and after a host write."""
    if loop:
        reads = dedent(f"""\
            integer i
            do i = 1, 2
              d%bcs(1) = i
              {statement}
            end do""")
    else:
        reads = dedent(f"""\
            {statement}
            d%bcs(1) = 2
            {statement}""")

    return dedent(f"""\
        module fft_dp
          use iso_c_binding, only: c_int
          implicit none
          type solver
            {type_spec} :: bcs(6)
          end type
          type pair
            integer :: val
          end type
          integer :: cache(6)
          interface assignment(=)
            module procedure assign
          end interface
          interface operator(.consume.)
            module procedure consume
          end interface
          interface operator(+)
            module procedure add
          end interface
        contains
          function consume(a) result(t)
            integer, contiguous, intent(in) :: a(:)
            type(pair) :: t
            call assign(t, a)
          end function
          function add(offset, a) result(t)
            type(pair), intent(in) :: offset
            integer, contiguous, intent(in) :: a(:)
            type(pair) :: t
            call assign(t, a)
            t%val = t%val + offset%val
          end function
          subroutine assign(t, a)
            type(pair), intent(out) :: t
            integer, contiguous, intent(in) :: a(:)
            call read_values(a, cache)
            t%val = sum(cache(1:2))
          end subroutine
          subroutine read_values(a, b)
            integer, contiguous, intent(in) :: a(:)
            integer, contiguous, intent(out) :: b(:)
            integer i
            do i = 1, size(a)
              b(i) = a(i) + 1
            end do
          end subroutine
          subroutine init(d, v)
            type(solver), intent(inout) :: d
            integer, intent(out) :: v
            type(pair) :: t
{indent(reads, "            ")}
            v = t%val
          end subroutine
        end module
        """)


@pytest.mark.parametrize(
    "statement",
    [
        "t = d%bcs",
        "call assign(t, d%bcs)",
        "t = .consume. d%bcs",
        "t = consume(d%bcs)",
        "t = consume(a=d%bcs)",
        "t = consume(a=(d%bcs))",
        "t = consume((d%bcs(:)))",
        "t = add(a=d%bcs, offset=pair(0))",
        "t = pair(0) + d%bcs",
        "t = .consume. (d%bcs(:))",
    ],
)
def test_defined_operation_can_hand_component_to_reader(tmp_path, statement):
    caller = prepare_solver_init(tmp_path, write_reading_solver(statement))
    first, second, _ = caller.split(statement)
    assert "resident%end_epoch()" in first
    assert "resident%end_epoch()" in second[second.index("d%bcs(1) = 2") :]


@pytest.mark.parametrize("type_spec", ["integer", "integer(kind(c_int))"])
def test_parenthesized_selector_ends_stay_before_component_read(
    tmp_path, type_spec
):
    solver = write_reading_solver(
        READ_ASSOCIATED_COMPONENT, type_spec, loop=True
    )
    caller = prepare_solver_init(tmp_path, solver)
    before = caller[caller.index("d%bcs(1) = i") : caller.index("t = consume")]
    assert "resident%end_epoch()" in before


@pytest.mark.parametrize(
    ("outer", "inner", "ends_stay"),
    [
        ("((d%bcs(:)))", "u(:)", True),
        ("d%bcs", "(u)", True),
        ("d%bcs", "u", False),
    ],
)
def test_nested_selector_keeps_known_component_or_supplies_value(
    tmp_path, outer, inner, ends_stay
):
    statement = dedent(f"""\
        associate (u => {outer})
          associate (part => {inner})
            t = consume(part)
          end associate
        end associate""")
    solver = write_reading_solver(statement, "integer", loop=True)
    caller = prepare_solver_init(tmp_path, solver)
    before = caller[: caller.index("t = consume")]
    assert ("resident%end_epoch()" in before) is ends_stay


def test_defined_operator_can_receive_forwarded_component(tmp_path):
    relay = dedent("""\
        subroutine relay(t, a)
          type(pair), intent(out) :: t
          integer, contiguous, intent(in) :: a(:)
          t = .consume. a
        end subroutine
        """)
    source = (
        write_reading_solver("call relay(t, d%bcs)")
        # Only the operator can invoke a Routine implicitly in relay.
        .replace("interface assignment(=)", "interface named_assign")
        .replace("end module", relay + "end module")
    )
    caller = prepare_solver_init(tmp_path, source)
    assert caller.count("resident%end_epoch()") == 2


@pytest.mark.parametrize(
    "statement", ["t = d%bcs", "t = .consume. d%bcs", "t = consume(a=d%bcs)"]
)
def test_known_integer_operand_keeps_entry_active(tmp_path, statement):
    caller = prepare_solver_init(
        tmp_path, write_reading_solver(statement, "integer")
    )
    assert "resident%end_epoch()" not in caller
    assert "resident%host_takes" in caller[: caller.index("d%bcs(1) = 2")]


def test_assignment_from_bound_function_preserves_unrelated_entry(tmp_path):
    binding = dedent("""\
        contains
          procedure :: value
        end type""")
    reader = dedent("""\
        integer function value(d, i)
          class(solver) :: d
          integer :: i
          value = d%bcs(i)
        end function
        """)
    source = (
        write_assigning_solver("v = d%value(1)")
        .replace("end type", binding, 1)
        .replace("end module", reader + "end module")
    )
    caller = prepare_solver_init(tmp_path, source)
    assert "resident%end_epoch()" not in caller


def test_generic_keywords_follow_interface_instead_of_external_body(tmp_path):
    api = dedent("""\
        interface update
          subroutine put(x, values)
            integer :: x(6), values
          end subroutine
        end interface
        """)
    external = dedent("""\
        subroutine put(values, x)
          use fft_dp, only: write_values
          integer :: values(6), x
          call write_values(values)
        end subroutine
        """)
    solver = (
        write_solver("integer(kind(c_int))").replace(
            "call write_values(d%bcs)", api + "call update(values=v, x=d%bcs)"
        )
        + external
    )
    caller = prepare_solver_init(tmp_path, solver)
    assert "resident%end_epoch()" in caller[: caller.index("call update")]


def test_source_effects_binds_element_field(tmp_path):
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module m
              implicit none
              type point
                real :: dist
              end type
              type(point) :: points(10)
            contains
              subroutine s(i)
                integer, intent(in) :: i
                points(i)%dist = 1.
              end subroutine
            end module
            """)
    )
    analysis = SourceEffects([source])
    routine = analysis.routines["m::s"]
    (reference,) = (
        node for node in walk(routine.execution) if kind_of(node) == "Data_Ref"
    )

    access = find_component_access(analysis, routine.scope, reference)

    assert access is not None
    assert access.path == ("dist",)
    assert access.binding.rank == 1
    assert [str(index) for index in access.indices] == ["i"]
