"""
Which Routines a generic name, an operator or an assignment runs: those that
take its arguments and that its scope sees, the same for every pass.
"""

from textwrap import dedent, indent

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of, parse_fortran
from compiler.scopes.resident_entries import export_resident_entries
from compiler.source_analysis.call_model import read_call_model
from compiler.source_analysis.callees import (
    Callees,
    join_callees,
    list_calls,
    list_hidden_calls,
)
from compiler.source_analysis.change_summaries import summarize_changes
from compiler.source_analysis.statement_effects import is_explicit_call
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "generic_references"


def find_callees(source: str, routine: str) -> Callees:
    """Join what each statement of a Routine may run."""
    tree = parse_fortran(source)
    model = read_call_model([source], [tree], ())
    scopes = model.scopes[routine]
    found: list[Callees] = []
    for node in walk(scopes.routine.node):
        if is_explicit_call(node, scopes):
            calls = list_calls(node, scopes, model.routines)
            found += [call.callees for call in calls]
        if kind_of(node).endswith("_Stmt"):
            hidden = list_hidden_calls(
                node, [node], scopes, model.routines, operations_only=True
            )
            found += [call.callees for call in hidden]

            # Change summaries add what a missing module may define.
            every = list_hidden_calls(node, [node], scopes, model.routines)
            assert every[: len(hidden)] == hidden
            assert len(every) <= len(hidden) + 1
    return join_callees(found)


def list_targets(source: str, routine: str) -> set[str]:
    """List the Routines that a Routine's calls may run, by their names."""
    found = find_callees(source, routine)
    assert found.reason is None
    assert not found.outside
    return {callee.routine.rpartition("::")[2] for callee in found.routines}


# What the objects and numbers of `step` can be assigned to each other by.
ASSIGNMENTS = dedent("""\
    module kinds
      use, intrinsic :: iso_fortran_env, only: real64
      implicit none
      integer, parameter :: rp = kind(1d0)
    end module
    module objects
      use kinds
      implicit none
      type point
        real(8) :: at = 0
      end type
      type raw_point
        integer :: at = 0
      end type
      type, extends(point) :: corner
        integer :: side = 0
      end type
      interface assignment(=)
        module procedure from_raw, from_any_point, flatten, from_single
        module procedure each_from_flag
      end interface
    contains
      subroutine from_raw(l, r)
        type(point), intent(out) :: l
        type(raw_point), intent(in) :: r
        l%at = r%at
      end subroutine
      subroutine from_any_point(l, r)
        real(rp), intent(out) :: l
        class(point), intent(in) :: r
        l = r%at
      end subroutine
      subroutine flatten(l, r)
        real(8), intent(out) :: l(:)
        real(8), intent(in) :: r(:, :)
        l = r(:, 1)
      end subroutine
      subroutine from_single(l, r)
        type(point), intent(out) :: l
        real(4), intent(in) :: r
        l%at = r
      end subroutine
      elemental subroutine each_from_flag(l, r)
        type(raw_point), intent(out) :: l
        logical, intent(in) :: r
        l%at = merge(1, 0, r)
      end subroutine
      function scaled(w) result(s)
        real(8), intent(in) :: w
        real(8) :: s
        s = 2 * w
      end function
    end module
    module work
      use objects
      implicit none
    contains
      subroutine step(s, line, plane, p, q, raw, raws, c, flags)
        real(8) :: s, line(:), plane(:, :)
        type(point) :: p, q
        type(raw_point) :: raw, raws(:)
        type(corner) :: c
        logical :: flags(:)
        {statement}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "targets"),
    [
        ("p = raw", {"from_raw"}),
        ("s = p", {"from_any_point"}),
        ("s = c", {"from_any_point"}),
        ("line = plane", {"flatten"}),
        ("line = plane(:, 1:2)", {"flatten"}),
        ("p = 1.0", {"from_single"}),
        ("p = real(s)", {"from_single"}),
        ("raw = .true.", {"each_from_flag"}),
        ("raws = flags", {"each_from_flag"}),
        # Fortran gives these their meaning, and GNU Fortran the last one.
        ("flags(1) = 1", set()),
        ("p = q", set()),
        ("raws(1) = raw", set()),
        ("raws = raw", set()),
        ("line = plane(:, 1)", set()),
        ("line = s", set()),
        ("s = scaled(s)", {"scaled"}),
        ("s = line(1)", set()),
    ],
)
def test_assignment_runs_what_takes_both_sides(statement, targets):
    source = ASSIGNMENTS.format(statement=statement)
    assert list_targets(source, "work::step") == targets


# `seen` comes from a module that no source holds.
UNKNOWN_SIDES = dedent("""\
    module work
      use lib, only: seen
      implicit none
      type point
        real(8) :: at = 0
      end type
      interface assignment(=)
        module procedure from_number, flatten, from_points
      end interface
    contains
      subroutine from_number(l, r)
        type(point), intent(out) :: l
        real(8), intent(in) :: r
        l%at = r
      end subroutine
      subroutine flatten(l, r)
        real(8), intent(out) :: l(:)
        real(8), intent(in) :: r(:, :)
        l = r(:, 1)
      end subroutine
      subroutine from_points(l, r)
        integer, intent(out) :: l
        type(point), intent(in) :: r(:)
        l = size(r)
      end subroutine
      subroutine step(p, x, line, n)
        type(point) :: p
        real(8) :: x, line(:)
        integer :: n
        {statement}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "targets"),
    [
        # The left side alone rules out every routine.
        ("x = seen", set()),
        ("line(1) = seen", set()),
        # It leaves these, beside the intrinsic assignment.
        ("line = seen", {"flatten"}),
        ("p = seen", {"from_number"}),
        ("n = seen", {"from_points"}),
    ],
)
def test_unknown_value_keeps_what_target_allows(statement, targets):
    source = UNKNOWN_SIDES.format(statement=statement)
    assert list_targets(source, "work::step") == targets


def test_assignment_that_nothing_takes_is_unknown_call():
    source = UNKNOWN_SIDES.format(statement="p = .true.")

    # The module without a source may define it.
    assert list_targets(source, "work::step") == set()

    source = source.replace("use lib, only: seen", "")
    found = find_callees(source, "work::step")
    assert found.reason == (
        "runs the assignment p = .TRUE., which no source defines"
    )
    assert len(found.routines) == 3


# The types of the tests below, with their bindings for assignment.
BOUND = dedent("""\
    module shapes
      use, intrinsic :: iso_c_binding, only: c_ptr
      implicit none
      type base
        integer :: n = 0
      contains
        procedure :: set => set_base
        procedure, pass(r) :: give => give_base
        generic :: assignment(=) => set, give
      end type
      type, extends(base) :: wide
      contains
        procedure :: set => set_wide
      end type
      type other
        integer :: n = 0
      contains
        procedure :: set => set_other
        generic :: assignment(=) => set
      end type
      type hidden
        integer :: n = 0
      contains
        procedure, private :: set_hidden
        generic, private :: assignment(=) => set_hidden
      end type
      type plain
        integer :: n = 0
      end type
      interface assignment(=)
        module procedure set_plain
      end interface
      type inner_holder
        type(base) :: held
      end type
      type holder
        type(inner_holder) :: inner
        type(plain) :: named_only
      end type
      type array_holder
        type(base) :: held(2)
      end type
      type list_holder
        type(base), allocatable :: held
      end type
      type link
        type(base), pointer :: held => null()
      end type
      type any_holder
        class(plain), allocatable :: held
      end type
      type, extends(plain) :: deep
        type(other) :: held
      end type
      type handle_holder
        type(c_ptr) :: held
      end type
    contains
      subroutine set_base(l, r)
        class(base), intent(inout) :: l
        type(base), intent(in) :: r
        l%n = r%n + 100
      end subroutine
      subroutine set_wide(l, r)
        class(wide), intent(inout) :: l
        type(base), intent(in) :: r
        l%n = r%n + 200
      end subroutine
      subroutine give_base(l, r)
        integer, intent(out) :: l
        class(base), intent(in) :: r
        l = r%n
      end subroutine
      subroutine set_other(l, r)
        class(other), intent(inout) :: l
        type(other), intent(in) :: r
        l%n = r%n + 1
      end subroutine
      subroutine set_hidden(l, r)
        class(hidden), intent(inout) :: l
        type(hidden), intent(in) :: r
        l%n = r%n + 1
      end subroutine
      subroutine set_plain(l, r)
        type(plain), intent(inout) :: l
        type(plain), intent(in) :: r
        l%n = r%n + 1
      end subroutine
      subroutine step_inside(x, y)
        type(hidden) :: x, y
        x = y
      end subroutine
    end module
    module work
      use shapes
      implicit none
    contains
      subroutine step(i, {objects})
        integer :: i
        {declarations}
        {statement}
      end subroutine
    end module
    """)


def write_bound(declarations: str, statement: str) -> str:
    """Write `BOUND` with the objects that `declarations` name."""
    return BOUND.format(
        objects=", ".join(
            line.partition(":: ")[2] for line in declarations.splitlines()
        ),
        declarations=indent(declarations, " " * 4).lstrip(),
        statement=statement,
    )


@pytest.mark.parametrize(
    ("declarations", "statement", "targets"),
    [
        ("type(base) :: x, y", "x = y", {"set_base"}),
        # The object may be of an extension, which overrides the binding.
        (
            "class(base) :: x\ntype(base) :: y",
            "x = y",
            {"set_base", "set_wide"},
        ),
        ("type(wide) :: x\ntype(base) :: y", "x = y", {"set_wide"}),
        # An extension is no `type(base)`, but the parent in it is.
        ("type(wide) :: x, y", "x = y", {"set_base"}),
        # PASS(R) makes the value the Receiver.
        ("type(base) :: y", "i = y", {"give_base"}),
        ("class(wide) :: y", "i = y", {"give_base"}),
        ("type(other) :: x, y", "x = y", {"set_other"}),
        # An associate name has the type of its selector.
        (
            "type(base) :: x, y",
            "associate (a => x)\na = y\nend associate",
            {"set_base"},
        ),
        # A type guard says more than FTC reads.
        (
            "class(base) :: x\ntype(base) :: y",
            "select type (x)\ntype is (wide)\nx = y\nend select",
            {"set_base", "set_wide", "give_base"},
        ),
        ("type(hidden) :: x, y", "x = y", set()),
    ],
)
def test_bound_assignment_runs_overrides_of_declared_type(
    declarations, statement, targets
):
    source = write_bound(declarations, statement)
    assert list_targets(source, "work::step") == targets
    assert list_targets(source, "shapes::step_inside") == {"set_hidden"}


@pytest.mark.parametrize(
    ("type_name", "targets"),
    [
        # At any depth, and not by the interface for another component.
        ("holder", {"set_base"}),
        ("list_holder", {"set_base"}),
        ("deep", {"set_other"}),
        # `deep` extends the declared type of the component.
        ("any_holder", {"set_other"}),
        # No binding takes an array, and a pointer only gets a target.
        ("array_holder", set()),
        ("link", set()),
        # No source gives a type of the standard an assignment.
        ("handle_holder", set()),
        ("c_ptr", set()),
    ],
)
def test_intrinsic_assignment_runs_those_of_components(type_name, targets):
    source = write_bound(f"type({type_name}) :: x, y", "x = y")
    assert list_targets(source, "work::step") == targets


def test_components_use_interface_in_sight_if_their_type_binds_any():
    # GNU Fortran then runs `set_other_by_name` for `held`, but never
    # `set_plain` for a component of `plain`.
    source = write_bound("type(deep) :: x, y", "x = y")
    interface = dedent("""\
        interface assignment(=)
          module procedure set_other_by_name
        end interface
      contains
        subroutine set_other_by_name(l, r)
          type(other), intent(inout) :: l
          type(other), intent(in) :: r
          l%n = r%n + 2
        end subroutine
        """)
    head, work = source.split("module work\n")
    work = work.replace("contains\n", interface, 1)
    assert list_targets(f"{head}module work\n{work}", "work::step") == {
        "set_other",
        "set_other_by_name",
    }


def test_sequence_types_of_two_scopes_keep_defined_assignment():
    source = (SOURCES / "sequence.f90").read_text()
    assert list_targets(source, "two::gpu_step") == {"give"}


def test_unrelated_assignment_keeps_stay_open(tmp_path):
    source = SOURCES / "stay.f90"
    _, texts = prepare_sources(
        tmp_path, (source,), ("flow::step", "frames::flatten")
    )
    step = read_routine_text(texts["stay.f90"], "step")
    _, _, after = step.partition("visc(i) = 2 * u(i)")
    before_loop, _, _ = after.partition("do i = 1, size(walls)")
    access = "".join(before_loop.split()).replace("&", "")
    assert "callresident%host_takes([resident%held(visc)])" in access
    assert "resident%end_epoch" not in step

    # The assignment of a `raw_point` still runs its routine.
    text = source.read_text()
    assert list_targets(text, "flow::read_walls") == {"from_raw"}
    assert list_targets(text, "points::weigh") == {"scaled"}


def test_assignment_hands_on_array_that_entry_binds(tmp_path):
    # An Entry binds both arrays of `flatten`, so what it gets needs TARGET.
    source = (SOURCES / "stay.f90").read_text()
    caller = dedent("""\
        subroutine save_plane(line, plane)
          use frames, only: assignment(=)
          real(8), contiguous, intent(inout) :: line(:)
          real(8), contiguous, intent(in) :: plane(:, :)
          line = plane
        end subroutine
        """)
    source = source.replace(
        "  subroutine read_walls()", f"{caller}  subroutine read_walls()"
    )
    _, texts = prepare_sources(
        tmp_path, {"stay.f90": source}, ("frames::flatten",)
    )
    declared, _, _ = read_routine_text(
        texts["stay.f90"], "save_plane"
    ).partition("line = plane")
    assert declared.upper().count("TARGET") == 2


# One generic name with every kind of specific routine.
NAMED = dedent("""\
    module kinds
      use, intrinsic :: iso_fortran_env, only: real64
      use, intrinsic :: iso_c_binding, only: c_double
      implicit none
      integer, parameter :: rp = kind(1d0), sp = selected_real_kind(6)
    end module
    module generics
      use kinds
      implicit none
      type base
        integer :: n = 0
      end type
      type, extends(base) :: wide
      end type
      interface put
        module procedure put_integer, put_wide_integer, put_single
        module procedure put_double, put_list, put_plane, put_base, put_flag
      end interface
      interface each
        module procedure each_one, each_list
      end interface
      interface keep
        module procedure keep_allocatable, keep_pointer
      end interface
      interface run
        module procedure run_value, run_function
      end interface
      interface any_type
        module procedure any_scalar, any_list
      end interface
      interface
        integer function external_count(n)
          integer, intent(in) :: n
        end function
      end interface
      interface base
        module procedure make_base
      end interface
      interface abs
        module procedure abs_base
      end interface
      interface cpu_time
        module procedure time_base
      end interface
    contains
      subroutine put_integer(x)
        integer, intent(in) :: x
      end subroutine
      subroutine put_wide_integer(x)
        integer(8), intent(in) :: x
      end subroutine
      subroutine put_single(x)
        real(sp), intent(in) :: x
      end subroutine
      subroutine put_double(x)
        real(real64), intent(in) :: x
      end subroutine
      subroutine put_list(x)
        double precision, intent(in) :: x(:)
      end subroutine
      subroutine put_plane(x, y)
        real*8, intent(in) :: x(:, :)
        logical, intent(in), optional :: y
      end subroutine
      subroutine put_base(x)
        class(base), intent(in) :: x
      end subroutine
      subroutine put_flag(x, flag)
        integer, intent(in) :: x
        logical, intent(in) :: flag
      end subroutine
      elemental subroutine each_one(x)
        real(8), intent(inout) :: x
        x = 1
      end subroutine
      subroutine each_list(x)
        real(8), intent(inout) :: x(:)
        x = 2
      end subroutine
      subroutine keep_allocatable(x)
        real(8), allocatable, intent(inout) :: x(:)
      end subroutine
      subroutine keep_pointer(x)
        real(8), pointer, intent(inout) :: x(:)
      end subroutine
      subroutine run_value(x)
        integer, intent(in) :: x
      end subroutine
      subroutine run_function(f)
        interface
          integer function f(n)
            integer, intent(in) :: n
          end function
        end interface
      end subroutine
      subroutine any_scalar(x)
        class(*), intent(in) :: x
      end subroutine
      subroutine any_list(x)
        type(*), intent(in) :: x(:)
      end subroutine
      function make_base(x, y) result(made)
        integer, intent(in) :: x, y
        type(base) :: made
        made%n = x + y
      end function
      real function abs_base(x)
        type(base), intent(in) :: x
        abs_base = x%n
      end function
      subroutine time_base(x)
        type(base), intent(out) :: x
      end subroutine
      function count_all(n) result(total)
        integer, intent(in) :: n
        integer :: total
        total = n
      end function
      subroutine step()
        {uses}
        integer :: i
        integer(8) :: long
        real :: single
        real(c_double) :: x, line(4), plane(4, 4)
        real(8), allocatable :: owned(:)
        real(8), pointer :: view(:)
        type(base) :: b
        type(wide) :: w
        integer, external :: counted
        {statement}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "targets"),
    [
        ("call put(1)", {"put_integer"}),
        ("call put(long)", {"put_wide_integer"}),
        # Kinds count by value, however they are written.
        ("call put(single)", {"put_single"}),
        ("call put(x)", {"put_double"}),
        ("call put(1d0)", {"put_double"}),
        ("call put(x=real(i, rp))", {"put_double"}),
        ("call put(plane(1, 2))", {"put_double"}),
        ("call put(line)", {"put_list"}),
        ("call put(plane(:, 1))", {"put_list"}),
        ("call put(2 * plane, .true.)", {"put_plane"}),
        ("call put(y=.true., x=plane)", {"put_plane"}),
        ("call put(w)", {"put_base"}),
        ("call put(1, .true.)", {"put_flag"}),
        ("call put(count_all(1))", {"put_integer", "count_all"}),
        # An ELEMENTAL routine takes arrays too, but comes second.
        ("call each(x)", {"each_one"}),
        ("call each(line)", {"each_list"}),
        ("call each(plane)", {"each_one"}),
        ("call keep(owned)", {"keep_allocatable"}),
        ("call keep(view)", {"keep_pointer"}),
        # A name of a function is no value of its type.
        ("call run(1)", {"run_value"}),
        ("call run(counted)", {"run_value", "run_function"}),
        ("call run(external_count)", {"run_value", "run_function"}),
        ("call run(count_all)", {"run_value", "run_function"}),
        # Any type, but not any rank.
        ("call any_type(x)", {"any_scalar"}),
        ("call any_type(line)", {"any_list"}),
        # A name may also be that of a constructor or an intrinsic routine.
        ("b = base(1, 2)", {"make_base"}),
        ("b = base(1)", set()),
        ("x = abs(x)", set()),
        ("x = abs(b)", {"abs_base"}),
        ("call cpu_time(single)", {"cpu_time"}),
        ("call cpu_time(b)", {"time_base"}),
        # Under a type guard, only the rank is known.
        (
            "associate (a => line)\ncall put(a)\nend associate",
            {"put_list"},
        ),
    ],
)
def test_generic_name_runs_what_takes_arguments(statement, targets):
    source = NAMED.format(uses="", statement=statement)
    assert list_targets(source, "generics::step") == targets


@pytest.mark.parametrize(
    ("statement", "targets"),
    [
        (
            "call put(seen)",
            {
                "put_integer",
                "put_wide_integer",
                "put_single",
                "put_double",
                "put_list",
                "put_plane",
                "put_base",
            },
        ),
        ("call put([seen, seen])", {"put_list"}),
        ("call put(seen, .true.)", {"put_plane", "put_flag"}),
    ],
)
def test_unknown_argument_keeps_every_routine_it_may_fit(statement, targets):
    source = NAMED.format(uses="use lib, only: seen", statement=statement)
    assert list_targets(source, "generics::step") == targets


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        ("call put('a')", "calls put, of which no routine takes the arguments"),
        (
            "call put(x, z=1)",
            "unknown keyword z in call to generics::put_integer",
        ),
        ("call run(1, 2)", "too many arguments in call to generics::run_value"),
    ],
)
def test_arguments_that_nothing_takes_give_unknown_call(statement, reason):
    source = NAMED.format(uses="", statement=statement)
    found = find_callees(source, "generics::step")
    assert found.reason == reason
    assert found.routines


@pytest.mark.parametrize(
    "directive", ["!GCC$ ATTRIBUTES NO_ARG_CHECK :: x", "!dir$ ignore_tkr x"]
)
def test_directive_that_ignores_types_keeps_routine(directive):
    source = dedent(f"""\
        module work
          implicit none
          interface send
            module procedure send_any, send_flag
          end interface
        contains
          subroutine send_any(x)
            {directive}
            real, intent(in) :: x(*)
          end subroutine
          subroutine send_flag(x)
            logical, intent(in) :: x
          end subroutine
          subroutine step(n)
            integer :: n(2, 2)
            call send(n)
          end subroutine
        end module
        """)
    assert list_targets(source, "work::step") == {"send_any"}


# A module that no source holds adds a specific routine to `put`, which has one
# of the sources and one with an interface alone.
UNREADABLE = dedent("""\
    module work
      {uses}
      implicit none
      interface put
        module procedure put_hidden, put_real
        subroutine put_outside(x)
          logical, intent(in) :: x
        end subroutine
      end interface
    contains
      subroutine put_hidden(x)
        real(hidden), intent(in) :: x
      end subroutine
      subroutine put_real(x)
        real(8), intent(in) :: x
      end subroutine
      subroutine step(x)
        real(8) :: x
        call put({value})
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("uses", "value", "routines", "missing", "outside"),
    [
        # What surely takes the argument rules out what nobody can read.
        ("use lib, only: hidden", "x", ["work::put_real"], 0, False),
        ("use lib, only: hidden, put", "x", ["work::put_real"], 0, False),
        ("use lib, only: hidden", "1.0", ["work::put_hidden"], 0, False),
        (
            "use lib, only: hidden, put",
            "1.0",
            ["work::put_hidden"],
            0,
            True,
        ),
        ("use lib, only: hidden", ".true.", [], 1, False),
    ],
)
def test_routine_that_surely_runs_excludes_unreadable_one(
    uses, value, routines, missing, outside
):
    source = UNREADABLE.format(uses=uses, value=value)
    found = find_callees(source, "work::step")
    assert [each.routine for each in found.routines] == routines
    assert len(found.missing) == missing
    assert bool(found.outside) == outside


def test_nearer_module_without_source_may_take_call():
    source = UNREADABLE.format(uses="use lib, only: hidden", value="x").replace(
        "real(8) :: x\n    call",
        "use near, only: put\n    real(8) :: x\n    call",
    )
    assert "use near" in source
    found = find_callees(source, "work::step")
    assert [each.routine for each in found.routines] == ["work::put_real"]
    assert found.outside


# Bindings that pass their object as the first, a named or no argument.
BINDINGS = dedent("""\
    module shapes
      implicit none
      type base
        integer :: n = 0
      contains
        procedure :: put_integer
        procedure, pass(self) :: put_real
        procedure, nopass :: put_flag
        procedure, pass(r) :: add_left
        procedure :: add => add_base
        generic :: put => put_integer, put_real, put_flag
        generic :: operator(+) => add, add_left
        generic :: operator(.less.) => add
        procedure, pass(r) :: both => both_base
        generic :: operator(.both.) => both
      end type
      type, extends(base) :: wide
      contains
        procedure :: put_integer => put_wide
        procedure :: add => add_wide
        procedure, pass(r) :: both => both_wide
      end type
      type mat
        integer :: n = 0
      end type
      interface operator(+)
        module procedure add_mat
      end interface
      interface operator(.less.)
        module procedure subtract_mat, each_mat
      end interface
    contains
      subroutine put_integer(self, x)
        class(base), intent(inout) :: self
        integer, intent(in) :: x
      end subroutine
      subroutine put_wide(self, x)
        class(wide), intent(inout) :: self
        integer, intent(in) :: x
      end subroutine
      subroutine put_real(x, self)
        real, intent(in) :: x
        class(base), intent(inout) :: self
      end subroutine
      subroutine put_flag(x)
        logical, intent(in) :: x
      end subroutine
      integer function add_base(l, r)
        class(base), intent(in) :: l
        integer, intent(in) :: r
        add_base = l%n + r
      end function
      integer function add_wide(l, r)
        class(wide), intent(in) :: l
        integer, intent(in) :: r
        add_wide = l%n + r
      end function
      integer function both_base(l, r)
        class(base), intent(in) :: l, r
        both_base = l%n + r%n
      end function
      integer function both_wide(l, r)
        class(base), intent(in) :: l
        class(wide), intent(in) :: r
        both_wide = l%n - r%n
      end function
      integer function add_left(l, r)
        integer, intent(in) :: l
        class(base), intent(in) :: r
        add_left = l + r%n
      end function
      integer function add_mat(l, r)
        type(mat), intent(in) :: l, r
        add_mat = l%n + r%n
      end function
      integer function subtract_mat(l, r)
        type(mat), intent(in) :: l(:), r
        subtract_mat = l(1)%n - r%n
      end function
      elemental integer function each_mat(l, r)
        type(mat), intent(in) :: l, r
        each_mat = l%n - r%n
      end function
    end module
    module work
      use shapes
      implicit none
    contains
      subroutine step(any, one, leaf, a, mats)
        class(base) :: any
        type(base) :: one
        type(wide) :: leaf
        type(mat) :: a, mats(2)
        integer :: i, list(2)
        {statement}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "targets"),
    [
        ("call one%put(1)", {"put_integer"}),
        ("call one%put(1.0)", {"put_real"}),
        ("call one%put(x=1.0)", {"put_real"}),
        ("call one%put(.true.)", {"put_flag"}),
        # An override takes the object although its own type is narrower.
        ("call any%put(1)", {"put_integer", "put_wide"}),
        ("call leaf%put(1)", {"put_wide"}),
        ("i = one + 1", {"add_base"}),
        ("i = any + 1", {"add_base", "add_wide"}),
        ("i = leaf + 1", {"add_wide"}),
        ("i = 1 + one", {"add_left"}),
        # GNU Fortran runs the binding of the left operand, which passes the
        # right one, and the standard that of the right operand.
        ("i = one .both. leaf", {"both_base", "both_wide"}),
        ("i = leaf .both. one", {"both_base"}),
        ("i = any .less. 1", {"add_base", "add_wide"}),
        ("i = a + a", {"add_mat"}),
        ("i = (a + a) + one", {"add_mat", "add_left"}),
        ("i = i + 1", set()),
        ("i = a .less. a", {"each_mat"}),
        ("i = mats .less. a", {"subtract_mat"}),
        ("list = a .less. mats", {"each_mat"}),
    ],
)
def test_binding_and_operator_run_what_takes_operands(statement, targets):
    source = BINDINGS.format(statement=statement)
    assert list_targets(source, "work::step") == targets


def test_operator_that_nothing_takes_is_unknown_call():
    source = BINDINGS.format(statement="i = a + 1")
    found = find_callees(source, "work::step")
    assert found.reason == (
        "runs the operator +, which no source defines for its operands"
    )
    assert [each.routine for each in found.routines] == ["shapes::add_mat"]


# Two modules define operators and an assignment for `vec`.
OPERATORS = dedent("""\
    module vecs
      implicit none
      type vec
        real(8) :: x = 0
      end type
      interface operator(+)
        module procedure add_v
      end interface
      interface operator(.EQ.)
        module procedure same_v
      end interface
      interface operator(.add.)
        module procedure add_v
      end interface
      interface assignment(=)
        module procedure set_v
      end interface
    contains
      function add_v(l, r) result(s)
        type(vec), intent(in) :: l, r
        type(vec) :: s
        s%x = l%x + r%x
      end function
      logical function same_v(l, r)
        type(vec), intent(in) :: l, r
        same_v = l%x == r%x
      end function
      subroutine set_v(l, r)
        type(vec), intent(out) :: l
        real(8), intent(in) :: r
        l%x = r
      end subroutine
    end module
    module other
      use vecs, only: vec
      implicit none
      {access}
      interface operator(+)
        module procedure add_w, add_n
      end interface
      interface operator(==)
        module procedure same_w
      end interface
      interface operator(.add.)
        module procedure add_w
      end interface
      interface assignment(=)
        module procedure set_w
      end interface
    contains
      function add_w(l, r) result(s)
        type(vec), intent(in) :: l, r
        type(vec) :: s
        s%x = l%x - r%x
      end function
      function add_n(l, r) result(s)
        type(vec), intent(in) :: l
        integer, intent(in) :: r
        type(vec) :: s
        s%x = l%x + r
      end function
      logical function same_w(l, r)
        type(vec), intent(in) :: l
        integer, intent(in) :: r
        same_w = l%x == r
      end function
      subroutine set_w(l, r)
        type(vec), intent(out) :: l
        real(8), intent(in) :: r
        l%x = -r
      end subroutine
    end module
    module passes
      use other
    end module
    module passes_some
      use other, only: operator(+)
      private
      public :: operator(+)
    end module
    module work
      use vecs, only: vec
      implicit none
    contains
      subroutine step(u, v, w, same, x)
        {uses}
        type(vec) :: u, v, w
        logical :: same
        real(8) :: x
        {statement}
      end subroutine
    end module
    """)


def write_operators(uses: str, statement: str, access: str = "") -> str:
    """Write `OPERATORS` with the USE statements of `step`."""
    return OPERATORS.format(
        uses=indent(uses, " " * 4).lstrip(), statement=statement, access=access
    )


@pytest.mark.parametrize(
    ("uses", "statement", "targets"),
    [
        ("use vecs", "w = u + v", {"add_v"}),
        ("use other, only: operator(+)", "w = u + v", {"add_w"}),
        ("use passes", "w = u + v", {"add_w"}),
        ("use passes_some", "w = u + v", {"add_w"}),
        # Both modules, where only one takes an INTEGER.
        ("use vecs\nuse passes_some", "w = u + 1", {"add_n"}),
        (
            "use vecs\nuse other, only: operator(==)",
            "same = u == 1",
            {"same_w"},
        ),
        (
            "use vecs\nuse other, only: operator(.eq.)",
            "same = u == v",
            {"same_v"},
        ),
        # A defined operator by another name.
        (
            "use vecs, operator(.near.) => operator(.add.)\n"
            "use other, only: operator(.add.)",
            "w = (u .near. v) .add. v",
            {"add_v", "add_w"},
        ),
        (
            "use other, only: operator(.near.) => operator(.add.)",
            "w = u .near. v",
            {"add_w"},
        ),
        ("use vecs", "w = x", {"set_v"}),
        ("use other, only: assignment(=)", "w = x", {"set_w"}),
        # A module without a source may pass on those of `other`, but none that
        # takes what one in sight does.
        ("use vecs\nuse lib", "w = u + v", {"add_v"}),
        ("use vecs\nuse lib", "same = u == 1", {"same_w"}),
        (
            "use vecs\nuse lib, only: operator(.eq.)",
            "same = u == 1",
            {"same_w"},
        ),
        ("use lib", "w = u + v", {"add_v", "add_w", "set_v", "set_w"}),
        ("use lib", "same = u == 1", {"same_w"}),
        ("use lib", "w = u", set()),
        ("use vecs\nuse, intrinsic :: iso_c_binding", "w = u + v", {"add_v"}),
        ("use vecs\nuse omp_lib", "w = u + v", {"add_v"}),
    ],
)
def test_operator_runs_routines_of_interfaces_in_sight(
    uses, statement, targets
):
    source = write_operators(uses, statement)
    assert list_targets(source, "work::step") == targets


@pytest.mark.parametrize(
    "access", ["private :: operator(+)", "private\npublic :: operator(==)"]
)
def test_private_operator_is_out_of_sight(access):
    source = write_operators("use vecs\nuse other", "w = u + v", access)
    assert list_targets(source, "work::step") == {"add_v"}


def test_operator_in_block_is_in_sight_there():
    source = write_operators(
        "use vecs, only: operator(==)",
        "block\nuse other\nw = u + v\nend block\nsame = u == v",
    )
    assert list_targets(source, "work::step") == {"add_w", "same_v"}


def test_operator_out_of_sight_is_unknown_call():
    source = write_operators("use vecs, only: operator(==)", "w = u .add. v")
    found = find_callees(source, "work::step")
    assert found.reason == "runs the operator .add., which no source defines"


# `n` of `wide` decides between the routines of two generic bindings.
PRIVATE_BINDINGS = (SOURCES / "private.f90").read_text()


@pytest.mark.parametrize(
    ("routine", "targets"),
    [
        ("outer::gpu_inherited", {"set_hidden", "put_hidden", "add_hidden"}),
        ("outer::gpu_outside", {"add_here"}),
        ("bases::gpu_inside", {"set_hidden", "add_hidden"}),
    ],
)
def test_private_generic_runs_where_accessible(routine, targets):
    assert list_targets(PRIVATE_BINDINGS, routine) == targets


@pytest.mark.parametrize(
    ("name", "runs"),
    [
        ("call", "put_real"),
        ("function", "val_real"),
        # Neither `add_m` of the same interface nor `add_w` of another module.
        ("operator", "add_v"),
    ],
)
def test_every_pass_sees_same_targets(tmp_path, name, runs):
    source = (SOURCES / "rows.f90").read_text()
    step, show = f"work::gpu_{name}", f"work::show_{name}"
    target = f"rows::{runs}"

    # Change summaries, Entries and Host access.
    assert list_targets(source, show) == {runs}
    summary = summarize_changes([source])[show]
    assert summary.is_known()
    assert summary.variables == set()

    path = tmp_path / "rows.f90"
    path.write_text(source)
    export = export_resident_entries([path], [step], tmp_path / "export")
    assert export["callees"][show] == [target]

    prepared, texts = prepare_sources(tmp_path, (path,), (step,))
    assert prepared["followed"] == [target, show]
    assert {finding["routine"] for finding in prepared["audit"]} == {target}
    for written in ("put_int", "val_int", "add_m", "add_w"):
        text = read_routine_text(texts["rows.f90"], written)
        assert "resident%" not in text


def test_copy_is_made_for_routine_that_runs(tmp_path):
    # The caller may have to copy `b` for the contiguous Dummy argument.
    source = dedent("""\
        module work
          implicit none
          interface add
            module procedure add_integer, add_real
          end interface
        contains
          integer function add_integer(k, b)
            integer, intent(in) :: k
            real(8), contiguous, intent(inout) :: b(:)
            integer :: i
            do i = 1, size(b)
              b(i) = b(i) + k
            end do
            add_integer = k
          end function
          integer function add_real(x, b)
            real(8), intent(in) :: x
            real(8), contiguous, intent(inout) :: b(:)
            integer :: i
            do i = 1, size(b)
              b(i) = b(i) * x
            end do
            add_real = 0
          end function
          subroutine step(b, n)
            real(8), intent(inout) :: b(:)
            integer, intent(out) :: n
            n = add(2d0, b)
          end subroutine
        end module
        """)
    prepared, _ = prepare_sources(tmp_path, {"work.f90": source}, ("work::*",))
    assert prepared["selection"]["entries"] == 2
    assert [copy["callees"] for copy in prepared["copies"]] == [
        ["work::add_real"]
    ]


def test_all_that_reference_may_run_give_one_type():
    # `base(seen, 1)` runs `make_base` or constructs the same type, and an
    # override returns what the overridden routine does.
    source = NAMED.format(
        uses="use lib, only: seen", statement="call put(base(seen, 1))"
    )
    assert list_targets(source, "generics::step") == {"put_base", "make_base"}


def test_reference_may_mean_something_else_than_only_routine():
    # `abs_base` is the only routine of `abs`, but the intrinsic stays, too.
    source = NAMED.format(
        uses="use lib, only: seen", statement="call put(abs(seen))"
    )
    assert "put_integer" in list_targets(source, "generics::step")
    sure = NAMED.format(uses="", statement="call put(abs(b))")
    assert list_targets(sure, "generics::step") == {"abs_base", "put_single"}


@pytest.mark.parametrize(
    "interface",
    [
        pytest.param(
            dedent("""\
                subroutine assign_c(l, r) bind(c)
                  import :: box
                  type(box), intent(inout) :: l
                  integer, value :: r
                end subroutine"""),
            id="c",
        ),
        pytest.param(
            dedent("""\
                subroutine assign_f(l, r)
                  import :: box
                  type(box), intent(inout) :: l
                  integer, intent(in) :: r
                end subroutine"""),
            id="no body",
        ),
        pytest.param("procedure assign_lib", id="outside module"),
    ],
)
def test_assignment_keeps_routine_without_source(interface):
    source = dedent("""\
        module work
          use lib, only: assign_lib, seen
          implicit none
          type, bind(c) :: box
            integer :: n
          end type
          interface assignment(=)
            {interface}
          end interface
        contains
          subroutine step(b)
            type(box) :: b
            b = {value}
          end subroutine
        end module
        """)
    for value in ("1", "seen"):
        written = source.format(
            interface=indent(interface, " " * 4).lstrip(), value=value
        )
        found = find_callees(written, "work::step")
        assert found.outside or found.missing, value


def test_associate_name_of_logical_operation_has_kind_of_compiler():
    # GNU Fortran 11 to 16 give `q` the default kind, not that of `small`.
    source = dedent("""\
        module work
          implicit none
          interface put
            module procedure put_small, put_default, put_number
          end interface
        contains
          subroutine put_small(x)
            logical(1), intent(in) :: x
          end subroutine
          subroutine put_default(x)
            logical, intent(in) :: x
          end subroutine
          subroutine put_number(x)
            integer, intent(in) :: x
          end subroutine
          subroutine step(small)
            logical(1) :: small
            {statement}
          end subroutine
        end module
        """)
    direct = source.format(statement="call put(.not. small)")
    assert list_targets(direct, "work::step") == {"put_small"}
    named = source.format(
        statement="associate (q => .not. small)\ncall put(q)\nend associate"
    )
    assert list_targets(named, "work::step") == {"put_small", "put_default"}
