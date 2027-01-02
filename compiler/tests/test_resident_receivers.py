"""
The declared type of a **Receiver** excludes bindings that its type-bound call
cannot run.
"""

import subprocess
from textwrap import dedent, indent
from typing import NamedTuple

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of, parse_fortran
from compiler.scopes.resident_entries import export_resident_entries
from compiler.source_analysis.callees import Callees, resolve_call
from compiler.source_analysis.change_summaries import (
    read_call_model,
    summarize_changes,
)
from compiler.source_analysis.names import Variable
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

FRAMES = RESIDENT / "application/frames.f90"
SHELVES = RESIDENT / "application/shelves.f90"

# Each caller of SHELVES that reaches a binding, with step, whose Nest puts
# the array on the device.
CALLERS = (
    "frames::step",
    "frames::save_all",
    "frames::frame_save",
    "frames::fill_plane",
    "frames::refill_frame",
)

PLANE_AND_SHELF = ["frames::plane_fill", "frames::shelf_fill"]

MAIN = dedent("""\
    program main
      use frames
      implicit none
      real(8) :: a(10) = 0
      call step(a, .true.)
      print '(*(f6.1))', a(1), planes%kept, top%kept
    end program
    """)


class Resolved(NamedTuple):
    """What the call of one routine may run."""

    routines: list[str]
    callees: Callees


def resolve_in(routine, *sources, outside_code=()) -> Resolved:
    """Resolve the only CALL statement of a routine."""
    trees = list(map(parse_fortran, sources))
    model = read_call_model(sources, trees, outside_code)
    scopes = model.scopes[routine]
    (call,) = (
        node
        for node in walk(scopes.routine.node)
        if kind_of(node) == "Call_Stmt"
    )
    found = resolve_call(call, scopes, model.routines)
    return Resolved(sorted(each.routine for each in found.routines), found)


# record binds fill too, and is never a frame.
BOXES = (RESIDENT / "receivers/boxes.f90").read_text()

EVERY_FILL = ["boxes::plane_fill", "boxes::record_fill"]


def write_user(body, use="use boxes"):
    """Write an external subroutine around declarations and one call."""
    return dedent(f"""\
        subroutine user()
        {indent(use, " " * 8).lstrip()}
        implicit none
        {indent(body, " " * 8).lstrip()}
        end subroutine
        """)


@pytest.mark.parametrize(
    ("declaration", "receiver", "use"),
    [
        ("type(plane) :: p", "p", "use boxes"),
        ("class(frame), allocatable :: p", "p", "use boxes"),
        ("type(plane) :: p(2)", "p(1)", "use boxes"),
        ("type(plane) :: p\ndimension :: p(2)", "p(1)", "use boxes"),
        ("type(holder) :: h", "h%one", "use boxes"),
        ("type(holder) :: h(2)", "h(2)%any", "use boxes"),
        (
            "class(shape), allocatable :: p",
            "p",
            "use boxes, only: shape => frame",
        ),
        ("type(plane) :: p", "p", "use lib\nuse boxes"),
    ],
)
def test_receiver_excludes_unrelated_binding(declaration, receiver, use):
    user = write_user(f"{declaration}\ncall {receiver}%fill()", use)
    routines, callees = resolve_in("$external::user", BOXES, user)
    assert routines == ["boxes::plane_fill"]
    assert not callees.outside
    assert callees.reason is None


@pytest.mark.parametrize(
    ("body", "use", "outside"),
    [
        pytest.param(
            """\
            type(plane) :: planes(1)
            type(record) :: p
            associate (p => planes(1))
              call p%fill()
            end associate""",
            "use boxes",
            False,
            id="associate",
        ),
        pytest.param(
            """\
            type(holder) :: h
            type(record) :: p
            associate (p => h)
              call p%one%fill()
            end associate""",
            "use boxes",
            False,
            id="component of associate name",
        ),
        pytest.param(
            """\
            class(frame), allocatable :: q
            type(record) :: p
            select type (p => q)
            type is (plane)
              call p%fill()
            end select""",
            "use boxes",
            False,
            id="select type",
        ),
        pytest.param(
            """\
            class(frame), allocatable :: p
            select type (p)
            type is (plane)
              call p%fill()
            end select""",
            "use boxes",
            False,
            id="select type of whole name",
        ),
        pytest.param(
            "class(*), allocatable :: p\ncall p%fill()",
            "use boxes",
            False,
            id="unlimited",
        ),
        pytest.param(
            "class(other), allocatable :: p\ncall p%fill()",
            "use boxes\nuse lib, only: other",
            True,
            id="outside type",
        ),
        pytest.param(
            """\
            type, extends(base) :: mine
            end type
            type(mine) :: p
            call p%fill()""",
            "use boxes\nuse lib, only: base",
            True,
            id="extends outside type",
        ),
        pytest.param(
            """\
            type, extends(base) :: middle
            end type
            type, extends(middle) :: mine
            end type
            type(mine) :: p
            call p%fill()""",
            "use boxes\nuse lib, only: base",
            True,
            id="extends outside type through another",
        ),
    ],
)
def test_receiver_without_known_type_keeps_every_binding(body, use, outside):
    user = write_user(dedent(body), use)
    routines, callees = resolve_in("$external::user", BOXES, user)
    assert routines == EVERY_FILL
    assert bool(callees.outside) is outside


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("!$ type, extends(plane) :: shelf", EVERY_FILL),
        ("!$ use lib, only: plane", EVERY_FILL),
        ("!$ use omp_lib", ["boxes::plane_fill"]),
    ],
)
def test_declarations_out_of_sight_keep_every_binding(line, expected):
    user = write_user("type(plane) :: p\ncall p%fill()")
    other = f"module more\n{line}\nend module\n"
    assert (
        resolve_in("$external::user", BOXES, user, other).routines == expected
    )


def test_pointer_component_of_name_keeps_every_binding():
    user = write_user("type(plane) :: p\ncall p%fill()")
    other = dedent("""\
        module more
          type :: hooks
            procedure(), pointer, nopass :: fill
          end type
        end module
        """)
    routines, callees = resolve_in("$external::user", BOXES, user, other)
    assert routines == EVERY_FILL
    assert callees.reason == "calls the procedure pointer component fill"


def test_receiver_reads_type_from_scope_that_declares_it():
    # The BLOCK gives both names anew.
    user = write_user(
        dedent("""\
            type(record) :: p
            block
              type, extends(plane) :: record
              end type
              type(record) :: p
              call p%fill()
            end block""")
    )
    assert resolve_in("$external::user", BOXES, user).routines == [
        "boxes::plane_fill"
    ]


@pytest.mark.parametrize(
    ("uses", "parent", "outside_code"),
    [
        pytest.param("use lib, only: frame", "frame", (), id="listed"),
        pytest.param(
            "use lib, only: other => frame", "other", (), id="renamed"
        ),
        pytest.param("use lib", "frame", ("frame",), id="described"),
        pytest.param(
            "use lib\nuse boxes", "frame", ("frame",), id="either module"
        ),
    ],
)
def test_extension_of_unknown_parent_may_override(uses, parent, outside_code):
    # lib, which no source holds, may bring the frame of boxes.
    extension = dedent(f"""\
        module more
          {indent(uses, " " * 2).lstrip()}
          implicit none
          type, extends({parent}) :: ext
          contains
            procedure :: fill => ext_fill
          end type
          type, extends(ext) :: leaf
          contains
            procedure :: fill => leaf_fill
          end type
        contains
          subroutine ext_fill(self)
            class(ext), intent(inout) :: self
          end subroutine
          subroutine leaf_fill(self)
            class(leaf), intent(inout) :: self
          end subroutine
        end module
        """)
    user = write_user("class(frame), allocatable :: p\ncall p%fill()")
    assert resolve_in(
        "$external::user", BOXES, extension, user, outside_code=outside_code
    ).routines == ["boxes::plane_fill", "more::ext_fill", "more::leaf_fill"]

    # An object of exactly this type is none of the extensions.
    user = write_user("type(plane) :: p\ncall p%fill()")
    assert resolve_in(
        "$external::user", BOXES, extension, user, outside_code=outside_code
    ).routines == ["boxes::plane_fill"]


@pytest.mark.parametrize(
    ("actual", "target"), [("1", "put_one"), ("1.0", "put_two")]
)
def test_generic_name_joins_bindings_of_parent_types(actual, target):
    source = dedent(f"""\
        module work
          implicit none
          type :: base
          contains
            procedure, nopass :: put_one
            generic :: put => put_one
          end type
          type, extends(base) :: child
          contains
            procedure, nopass :: put_two
            generic :: put => put_two
          end type
        contains
          subroutine put_one(n)
            integer :: n
          end subroutine
          subroutine put_two(x)
            real :: x
          end subroutine
          subroutine step(c)
            type(child) :: c
            call c%put({actual})
          end subroutine
        end module
        """)
    assert resolve_in("work::step", source).routines == [f"work::{target}"]


@pytest.mark.parametrize(
    ("binding", "dummies", "actual", "passed"),
    [
        ("procedure :: put => put_box", "self, n", "1", "self"),
        ("procedure, pass(self) :: put => put_box", "n, self", "1", "self"),
        (
            "procedure, pass(self) :: put => put_box",
            "n, self, m",
            "1, 2",
            "self",
        ),
        ("procedure, nopass :: put => put_box", "n", "1", None),
    ],
)
def test_narrowed_binding_keeps_its_passed_object(
    binding, dummies, actual, passed
):
    self_declaration = "class(box) :: self" if passed else ""
    source = dedent(f"""\
        module work
          implicit none
          type :: box
          contains
            {binding}
          end type
          type :: other
          contains
            procedure, nopass :: put => put_other
          end type
          type(box) :: b
        contains
          subroutine put_box({dummies})
            {self_declaration}
            integer :: n{", m" if ", m" in dummies else ""}
          end subroutine
          subroutine put_other(n)
            integer :: n
          end subroutine
          subroutine step()
            call b%put({actual})
          end subroutine
        end module
        """)
    (callee,) = resolve_in("work::step", source).callees.routines
    assert (callee.routine, callee.passed) == ("work::put_box", passed)


# ``ext`` cannot access the binding fill of ``base``.
# The standard then gives ``go`` the binding of ``base``, and GNU Fortran that
# of ``ext``.
PRIVATE = (RESIDENT / "receivers/private_binding.f90").read_text()


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [
        ("ext", ["bases::base_fill", "extensions::ext_fill"]),
        ("near", ["bases::near_fill"]),
    ],
)
@pytest.mark.parametrize("by_statement", [True, False])
def test_private_binding_survives_same_name_in_another_module(
    type_name, expected, by_statement
):
    source = PRIVATE
    if by_statement:
        source = source.replace(
            "contains\n    procedure, private ::",
            "contains\n    private\n    procedure ::",
        )
        assert source != PRIVATE
    user = write_user(f"type({type_name}) :: x\ncall x%go()", "use extensions")
    assert resolve_in("$external::user", source, user).routines == expected


def test_parent_component_runs_binding_of_parent_type():
    source = dedent("""\
        module work
          implicit none
          type :: base
          contains
            procedure, nopass :: put => put_base
          end type
          type, extends(base) :: child
          contains
            procedure, nopass :: put => put_child
          end type
        contains
          subroutine put_base()
          end subroutine
          subroutine put_child()
          end subroutine
          subroutine step(c)
            class(child) :: c
            call c%base%put()
          end subroutine
        end module
        """)
    assert resolve_in("work::step", source).routines == ["work::put_base"]


def test_receiver_types_give_targets_and_native_result(tmp_path):
    result = export_resident_entries(
        [SHELVES], list(CALLERS), tmp_path / "export"
    )
    assert {caller: result["callees"][caller] for caller in CALLERS[1:]} == {
        "frames::save_all": [
            "frames::fill_plane",
            "frames::frame_save",
            "frames::refill_frame",
        ],
        "frames::frame_save": PLANE_AND_SHELF,
        "frames::fill_plane": ["frames::plane_fill"],
        "frames::refill_frame": PLANE_AND_SHELF,
    }

    main = tmp_path / "main.f90"
    main.write_text(MAIN)
    program = tmp_path / "main"
    subprocess.run(
        [require_fortran(), "-J", tmp_path, SHELVES, main, "-o", program],
        check=True,
    )
    output = subprocess.run(
        [program], check=True, capture_output=True, text=True
    ).stdout
    # The two planes keep a(1), the first twice, and the shelf 10 * a(2) twice.
    assert output.split() == ["1.0", "2.0", "1.0", "20.0"]


@pytest.mark.parametrize("writes", [False, True])
def test_overriding_writer_controls_access_of_polymorphic_receiver(
    tmp_path, writes
):
    source = SHELVES.read_text()
    if writes:
        # Overrides need the same INTENT, and so do the callers that forward a.
        for routine in (
            "save_all",
            "frame_save",
            "fill_plane",
            "refill_frame",
            "fill_interface",
            "plane_fill",
            "shelf_fill",
        ):
            text = read_routine_text(source, routine)
            source = source.replace(
                text, text.replace("intent(in) :: a", "intent(inout) :: a")
            )
        source = source.replace(
            "self%kept = self%kept + 10 * a(2)", "a(2) = 10"
        )
    prepared, texts = prepare_sources(tmp_path, {"frames.f90": source}, CALLERS)

    targets = {
        item["routine"]: item["calls"]
        for item in prepared["audit"]
        if "fill(a)" in item["text"]
    }
    assert targets == {
        "frames::frame_save": PLANE_AND_SHELF,
        "frames::fill_plane": ["frames::plane_fill"],
        "frames::refill_frame": PLANE_AND_SHELF,
    }
    expected, other = (
        ("host_takes", "observe") if writes else ("observe", "host_takes")
    )
    for caller in targets:
        text = read_routine_text(
            texts["frames.f90"], caller.removeprefix("frames::")
        )
        assert f"resident%{expected}" in text
        assert f"resident%{other}" not in text


def test_consumers_agree_on_targets_of_receiver(tmp_path):
    # Both bindings of fill use a module array.
    # The one of plane has a Nest and needs a contiguous array, which the one
    # that frame_save hands on may not be.
    source = FRAMES.read_text()
    caller = read_routine_text(source, "frame_save")
    for old, new in (
        ("integer :: n\n", "integer :: n\nreal(8), allocatable :: seen(:)\n"),
        (caller, caller.replace("real(8), contiguous", "real(8)")),
        (
            "self%kept = a(1)\n",
            dedent("""\
                block
                integer :: i
                do i = 1, size(a)
                seen(i) = a(i)
                end do
                end block
                """),
        ),
        ("\na(1) = 0\n", "\nseen(1) = 0\na(1) = 0\n"),
    ):
        assert source.count(old) == 1
        source = source.replace(old, new)
    path = tmp_path / "frames.f90"
    path.write_text(source)

    prepared, texts = prepare_sources(
        tmp_path, (path,), (), reach=("frames::step",)
    )
    export = export_resident_entries(
        [path], ["frames::frame_save"], tmp_path / "export"
    )
    summary = summarize_changes([source])["frames::frame_save"]
    text = texts["frames.f90"]

    # Selection reaches the Nests of step and plane_fill, and leaves
    # record_fill without Host access.
    assert prepared["selection"]["entries"] == 2
    assert "resident%" not in read_routine_text(text, "record_fill")

    assert export["callees"]["frames::frame_save"] == ["frames::plane_fill"]
    assert [call["calls"] for call in prepared["audit"]] == [
        ["frames::plane_fill"]
    ]
    assert [copy["callees"] for copy in prepared["copies"]] == [
        ["frames::plane_fill"]
    ]
    assert summary.is_known()
    assert summary.changed_dummies == {"self"}
    assert summary.variables == {Variable("frames", "seen")}

    # Only the call of plane_fill asks for a contiguous array.
    caller = read_routine_text(text, "frame_save")
    assert caller.count("if (is_contiguous(a)) then") == 1
    assert "call self % fill(fort_contig1)" in caller
