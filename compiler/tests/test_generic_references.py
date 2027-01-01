"""
Which Routines a generic name, an operator or an assignment runs: those that
take its arguments and that its scope sees, the same for every pass.
"""

from textwrap import dedent, indent

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of, parse_fortran
from compiler.source_analysis.call_model import read_call_model
from compiler.source_analysis.callees import (
    Callees,
    join_callees,
    list_calls,
    list_hidden_calls,
)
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
            assert [
                call.callees for call in every if not call.callees.outside
            ] == [call.callees for call in hidden]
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
        # Fortran gives these their meaning.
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
    found = find_callees(source, "work::step")
    assert found.reason == (
        "runs the assignment p = .TRUE., which no source defines"
    )
    assert len(found.routines) == 3


# The types of the tests below, with their bindings for assignment.
BOUND = dedent("""\
    module shapes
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
    ],
)
def test_intrinsic_assignment_runs_those_of_components(type_name, targets):
    source = write_bound(f"type({type_name}) :: x, y", "x = y")
    assert list_targets(source, "work::step") == targets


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
