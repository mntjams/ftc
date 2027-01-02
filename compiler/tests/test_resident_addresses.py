"""Nests that fill an object which a call hands over by its C address."""

from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    fit_lines,
    prepare_sources,
    read_routine_text,
)

DIRECT = "call save_p(c_loc(d))"
THREAD = "call pcreate(c_funloc(save_p), c_loc(d))"

FRAME = "type(frame), target, intent(inout) :: d"
SFRAME = "type(sframe), target, intent(inout) :: d"
ANY_FRAME = "class(frame), target, intent(inout) :: d"

POINTER = "type(frame), pointer :: d"
ASSOCIATE = "call c_f_pointer(p, d)"

# The access of a call for which every value comes back.
PUBLISHED = [("publish", ["d%u"])]

# The start of the reason that keeps a Nest on the host.
UNNAMED = "a callback that C may run on a thread reaches components"


class Edit(NamedTuple):
    """A text of the source, and what stands there instead."""

    old: str
    new: str


class Case(NamedTuple):
    """A program whose Nest fills `d%u`, and what differs from the others."""

    # What runs after the Nest.
    statements: str

    # The declaration of `d` in `step`.
    d: str = FRAME

    # What `save_p` does with the object, and what its source says instead.
    body: str = "print *, d%u"
    edits: tuple[Edit, ...] = ()

    # Further declarations of `step` and of the module, and Routines.
    locals: str = ""
    declarations: str = ""
    routines: str = ""

    # Further program units, in a file of their own.
    units: str = ""


def write_source(case: Case) -> str:
    """Write the module of a case and its further program units."""

    source = dedent(f"""\
        module m
          use iso_c_binding
          implicit none
          type grid
            real(8), allocatable :: v(:)
          end type
          type frame
            real(8), allocatable :: u(:)
          end type
          type, extends(frame) :: sframe
            integer :: extra = 0
          end type
          {fit_lines(case.declarations, 10)}
          interface
            subroutine pcreate(f, p) bind(c)
              import
              type(c_funptr), value :: f
              type(c_ptr), value :: p
            end subroutine
            subroutine other() bind(c)
            end subroutine
          end interface
        contains
          subroutine step(a, d, n)
            integer, intent(in) :: n
            real(8), contiguous, intent(inout) :: a(:)
            {case.d}
            {fit_lines(case.locals, 12)}
            integer :: i
            do i = 1, n
              d%u(i) = a(i)
            end do
            {fit_lines(case.statements, 12)}
          end subroutine
          subroutine save_p(p) bind(c)
            type(c_ptr), value :: p
            type(frame), pointer :: d
            call c_f_pointer(p, d)
            {fit_lines(case.body, 12)}
          end subroutine
          subroutine save_d(d)
            type(frame) :: d
            print *, d%u
          end subroutine
          {fit_lines(case.routines, 10)}
        end module
        """)
    for old, new in case.edits:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


def prepare_case(tmp_path, case, *routines):
    sources = {"m.f90": write_source(case)}
    if case.units:
        sources["units.f90"] = case.units
    return prepare_sources(tmp_path, sources, ("m::step", *routines))


def list_accesses(prepared, routine="m::step"):
    """List each Host access of a Routine by its kind and arrays."""
    return [
        (finding["access"], finding["arrays"])
        for finding in prepared["audit"]
        if finding["routine"] == routine
    ]


def write_associated(call):
    return dedent(f"""\
        associate (f => d%frame)
          {call}
        end associate""")


def write_guarded(call, guard="type is (frame)"):
    return dedent(f"""\
        select type (f => d)
        {guard}
          {call}
        end select""")


def bring_thread(case: Case) -> Case:
    """Run the callee on a thread as well, if no call of the case does."""
    if "c_funloc" in case.statements:
        return case
    return case._replace(statements=f"{THREAD}\n{case.statements}")


@pytest.mark.parametrize("call", [DIRECT, THREAD], ids=["direct", "thread"])
@pytest.mark.parametrize(
    ("write_statements", "d"),
    [
        (lambda call: call, FRAME),
        (lambda call: call.replace("(d)", "(d%frame)"), SFRAME),
        (lambda call: write_associated(call.replace("(d)", "(f)")), SFRAME),
        (lambda call: write_guarded(call.replace("(d)", "(f)")), ANY_FRAME),
        # `d` has no component `frame`, and `f` alone tells its type.
        (
            lambda call: write_guarded(
                call.replace("(d)", "(f%frame)"), "type is (sframe)"
            ),
            ANY_FRAME,
        ),
    ],
    ids=["object", "parent", "associated parent", "guarded", "guarded parent"],
)
def test_call_with_address_brings_every_value_back(
    tmp_path, call, write_statements, d
):
    prepared, texts = prepare_case(tmp_path, Case(write_statements(call), d=d))
    assert prepared["selection"]["entries"] == 1

    step = read_routine_text(texts["m.f90"], "step")
    *_, before = (
        step.split("call pcreate")[0].split("call save_p")[0].split("end do")
    )
    assert "resident%publish" in before

    # C may run the callee on a thread of its own.
    assert "resident" not in read_routine_text(texts["m.f90"], "save_p")


@pytest.mark.parametrize(
    ("statements", "body", "accesses"),
    [
        ("call save_d(d)", "print *, d%u", []),
        (DIRECT, "call save_d(d)", ["publish"]),
    ],
    ids=["dummy argument", "handed on"],
)
def test_callee_with_plain_dummy_asks_for_array(
    tmp_path, statements, body, accesses
):
    prepared, _ = prepare_case(tmp_path, Case(statements, body=body))
    assert prepared["selection"]["entries"] == 1
    assert [access for access, _ in list_accesses(prepared)] == accesses
    if not accesses:
        assert list_accesses(prepared, "m::save_d") == [("arrays", ["d%u"])]


SAVE_GRID = dedent("""\
    subroutine save_grid(p) bind(c)
      type(c_ptr), value :: p
      type(grid), pointer :: g
      call c_f_pointer(p, g)
      print *, g%v
    end subroutine
    """)

# Interfaces of further C routines.
SORT = dedent("""\
    interface
      subroutine sort(p, f) bind(c)
        import
        type(c_ptr), value :: p
        type(c_funptr), value :: f
      end subroutine
    end interface
    """)


def test_other_callbacks_leave_proof_alone(tmp_path):
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            dedent(f"""\
                {THREAD}
                call pcreate(c_funloc(save_grid), c_loc(g))
                call sort(c_loc(keys(1)), c_funloc(compare))
                call other()
                """),
            locals=dedent(f"""\
                type(grid), target :: g
                integer, target :: keys(4)
                {SORT}
                """),
            routines=dedent(f"""\
                {SAVE_GRID}
                integer(c_int) function compare(p, q) bind(c)
                  type(c_ptr), value :: p, q
                  integer, pointer :: left, right
                  call c_f_pointer(p, left)
                  call c_f_pointer(q, right)
                  compare = left - right
                end function
                """),
        ),
    )
    assert prepared["selection"]["entries"] == 1
    assert list_accesses(prepared) == [
        ("publish", ["d%u"]),
        # C may run any callback that it got.
        *[("publish", [])] * 3,
    ]


KEPT = "type(c_ptr) :: q"

START = dedent("""\
    interface
      subroutine start(f, g, p, q) bind(c)
        import
        type(c_funptr), value :: f, g
        type(c_ptr), value :: p, q
      end subroutine
    end interface
    """)

# A second object that only `save_p` knows.
LOCAL = Edit(POINTER, f"{POINTER}\ntype(frame), target :: t")

REFUSED = {
    # A call hands over something else.
    "kept address": Case("q = c_loc(d)\ncall save_p(q)", locals=KEPT),
    "kept address beside proven": Case(
        f"{DIRECT}\nq = c_loc(d)\ncall save_p(q)", locals=KEPT
    ),
    "kept address beside thread": Case(
        f"{THREAD}\ncall save_p(q)", locals=KEPT
    ),
    "kept address to thread": Case(
        "call pcreate(c_funloc(save_p), q)", locals=KEPT
    ),
    "chosen address": Case("call save_p(merge(c_loc(d), c_null_ptr, n > 2))"),
    "other type": Case(
        f"{DIRECT}\ncall save_p(c_loc(g))", locals="type(grid), target :: g"
    ),
    "field": Case("call save_p(c_loc(d%u(1)))"),
    "extension": Case(DIRECT, d=SFRAME),
    "extension to thread": Case(THREAD, d=SFRAME),
    "class": Case(DIRECT, d=ANY_FRAME),
    "class guard": Case(
        write_guarded("call save_p(c_loc(f))", "class is (frame)"),
        d=ANY_FRAME,
    ),
    "class default": Case(
        write_guarded("call save_p(c_loc(f))", "class default"), d=ANY_FRAME
    ),
    "element": Case(
        "call save_p(c_loc(o(2)))", locals="type(frame), target :: o(2)"
    ),
    "associated element": Case(
        "associate (f => o(2))\ncall save_p(c_loc(f))\nend associate",
        locals="type(frame), target :: o(2)",
    ),
    "array": Case(
        "call save_p(c_loc(o))", locals="type(frame), target :: o(2)"
    ),
    # The callee does more than make one pointer.
    "stored address": Case(
        DIRECT,
        body="kept = p\nprint *, d%u",
        declarations="type(c_ptr) :: kept",
    ),
    "tested address": Case(DIRECT, body="if (c_associated(p)) print *, d%u"),
    # A whole USE of a module that no source holds may bring other names.
    "hidden names": Case(
        THREAD,
        body="kept%u = 0",
        edits=(
            Edit(
                "subroutine save_p(p) bind(c)",
                "subroutine save_p(p) bind(c)\n    use outside",
            ),
        ),
        declarations="type(frame), target :: kept",
    ),
    "other address of same name": Case(
        DIRECT,
        edits=(
            Edit(
                ASSOCIATE,
                f"associate (p => kept)\n{ASSOCIATE}\nend associate",
            ),
        ),
        declarations="type(c_ptr) :: kept",
    ),
    "two pointers": Case(
        DIRECT, edits=(Edit(ASSOCIATE, f"{ASSOCIATE}\n{ASSOCIATE}"),)
    ),
    "array of objects": Case(
        DIRECT,
        body="print *, d(1)%u",
        edits=(
            Edit(POINTER, f"{POINTER}(:)"),
            Edit(ASSOCIATE, "call c_f_pointer(p, d, [2])"),
        ),
    ),
    "address by reference": Case(
        DIRECT,
        edits=(
            Edit(
                "save_p(p) bind(c)\n    type(c_ptr), value",
                "save_p(p) bind(c)\n    type(c_ptr), intent(in)",
            ),
        ),
    ),
    # The pointer may have another target.
    "second target": Case(DIRECT, body="d => t\nprint *, d%u", edits=(LOCAL,)),
    "second target with OpenMP": Case(
        DIRECT, body="!$ d => t\nprint *, d%u", edits=(LOCAL,)
    ),
    "pointer dummy": Case(
        DIRECT,
        body="call move(d)\nprint *, d%u",
        routines=dedent("""\
            subroutine move(d)
              type(frame), pointer :: d
            end subroutine
            """),
    ),
    "freed object": Case(DIRECT, body="print *, d%u\ndeallocate(d)"),
    "saved pointer": Case(
        DIRECT, edits=(Edit(POINTER, "type(frame), pointer, save :: d"),)
    ),
    "initialized pointer": Case(
        DIRECT, edits=(Edit(POINTER, f"{POINTER} => null()"),)
    ),
    "SAVE statement": Case(DIRECT, edits=(Edit(POINTER, f"{POINTER}\nsave"),)),
    "second pointer": Case(
        DIRECT,
        body="e => d\nprint *, e%u",
        edits=(Edit(POINTER, f"{POINTER}, e"),),
    ),
    # Something else may run the callee.
    "kept Routine": Case(
        f"{THREAD}\nf = c_funloc(save_p)", locals="type(c_funptr) :: f"
    ),
    "call with OpenMP": Case(
        DIRECT,
        routines=dedent("""\
            subroutine run(q)
              type(c_ptr) :: q
              !$ call save_p(q)
            end subroutine
            """),
    ),
    "actual argument": Case(
        f"{DIRECT}\ncall apply(save_p)",
        routines=dedent("""\
            subroutine apply(run)
              external :: run
            end subroutine
            """),
    ),
    "binding": Case(
        DIRECT,
        edits=(
            Edit(
                "allocatable :: v(:)",
                dedent("""\
                    allocatable :: v(:)
                    contains
                      procedure, nopass :: keep => save_p"""),
            ),
        ),
    ),
    "binding label": Case(
        f"{DIRECT}\ncall alias(c_loc(d))",
        locals=dedent("""\
            interface
              subroutine alias(p) bind(c, name="save_p")
                import
                type(c_ptr), value :: p
              end subroutine
            end interface
            """),
    ),
    "second argument for thread": Case(
        THREAD,
        edits=(
            Edit("save_p(p) bind", "save_p(p, k) bind"),
            Edit(POINTER, f"{POINTER}\ninteger, value :: k"),
        ),
    ),
    "two addresses for thread": Case(
        "call start(c_funloc(save_p), c_null_funptr, c_loc(d), c_loc(d))",
        locals=START,
    ),
    "two Routines for thread": Case(
        "call start(c_funloc(save_p), c_funloc(save_p), c_loc(d), c_null_ptr)",
        locals=START,
    ),
    "sort callback": Case(
        dedent(f"""\
            {DIRECT}
            call sort(c_loc(o(1)), c_funloc(compare))
            """),
        locals=dedent(f"""\
            type(frame), target :: o(2)
            {SORT}
            """),
        routines=dedent("""\
            integer(c_int) function compare(p, q) bind(c)
              type(c_ptr), value :: p, q
              type(frame), pointer :: left, right
              call c_f_pointer(p, left)
              call c_f_pointer(q, right)
              compare = int(left%u(1) - right%u(1))
            end function
            """),
    ),
}


@pytest.mark.parametrize("case", REFUSED.values(), ids=REFUSED.keys())
def test_unproven_address_for_thread_keeps_nest_on_host(tmp_path, case):
    prepared, _ = prepare_case(tmp_path, bring_thread(case))
    assert prepared["selection"]["entries"] == 0
    reason = prepared["selection"]["rejected"][0]["reason"]
    assert reason.startswith(UNNAMED)
    assert "frame%u" in reason


CALLED = {
    name: case
    for name, case in REFUSED.items()
    if "c_funloc" not in case.statements
}


@pytest.mark.parametrize("case", CALLED.values(), ids=CALLED.keys())
def test_callee_on_same_thread_brings_every_value_back(tmp_path, case):
    prepared, _ = prepare_case(tmp_path, case)
    assert prepared["selection"]["entries"] == 1
    accesses = [
        access
        for routine in ("m::step", "m::save_p")
        for access, _ in list_accesses(prepared, routine)
    ]
    assert "publish" in accesses


def add_component(component):
    return (Edit("  type frame\n", f"  type frame\n    {component}\n"),)


# What can outlive a call of `save_p`.
KEPT_PARTS = dedent("""\
    type view
      real(8), pointer :: p(:)
    end type
    real(8), pointer :: kept(:)
    type(c_ptr) :: address
    type(view) :: views
    interface assignment(=)
      module procedure keep_view
    end interface
    """)

# Routines that take an array or the object, some of which keep an address.
KEEPERS = dedent("""\
    subroutine keep_view(v, x)
      type(view), intent(out) :: v
      real(8), target, intent(in) :: x(:)
      v%p => x
    end subroutine
    subroutine keep(x)
      real(8), target :: x(:)
      kept => x
    end subroutine
    subroutine keep_pointer(x)
      real(8), pointer, intent(in) :: x(:)
      kept => x
    end subroutine
    subroutine keep_part(o)
      type(frame), target :: o
      call keep(o%u)
    end subroutine
    function get_part(x) result(r)
      real(8), target :: x(:)
      real(8), pointer :: r(:)
      r => x
    end function
    subroutine add(x)
      real(8), target :: x(:)
      real(8), pointer :: r(:)
      r => x
      r = r + 1
    end subroutine
    recursive subroutine add_twice(x, again)
      real(8), target :: x(:)
      logical, intent(in) :: again
      call add(x)
      if (again) call add_twice(x, .false.)
    end subroutine
    """)

PART = "real(8), pointer :: part(:)"


@pytest.mark.parametrize(
    ("body", "entries"),
    [
        # The address outlives the call.
        ("kept => d%u", 0),
        ("kept(0:9) => d%u(1:10)", 0),
        ("if (associated(d)) kept => d%u", 0),
        ("views%p => d%u", 0),
        ("d%w => d%u", 0),
        ("address = c_loc(d%u(1))", 0),
        ("views = view(d%u)", 0),
        (f"block\n{PART}\npart => d%u\nkept => part\nend block", 0),
        ("associate (x => d%u)\nkept => x\nend associate", 0),
        ("associate (x => d%u(2:9))\nviews%p => x\nend associate", 0),
        ("call keep(d%u)", 0),
        ("call keep(x=d%u)", 0),
        ("call keep_pointer(d%u)", 0),
        ("print *, d%u\ncall keep_part(d)", 0),
        ("kept => get_part(d%u)", 0),
        ("views = d%u", 0),
        # Outside code may keep it.
        ("call consume(d%u)", 0),
        ("call pcreate(c_null_funptr, c_loc(d%u))", 0),
        # It uses values, or an address during the call alone.
        ("d%u = d%u / 2 + size(d%u)", 1),
        ("print *, [d%u, 1.0_8], d%u(1), sum(d%u)", 1),
        ("d%w => null()\nif (associated(d%w)) nullify(d%w)", 1),
        ("deallocate(d%u)\nallocate(d%u(8), source=1.0_8)", 1),
        ("associate (x => d%u)\nprint *, x\nx = 0\nend associate", 1),
        ("call add(d%u)", 1),
        ("call add_twice(d%u, .true.)", 1),
    ],
)
def test_callee_may_not_keep_address_of_array(tmp_path, body, entries):
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            THREAD,
            body=body,
            declarations=dedent("""\
                {}
                interface
                  subroutine consume(x) bind(c)
                    import
                    real(c_double) :: x(*)
                  end subroutine
                end interface
                """).format(KEPT_PARTS),
            routines=KEEPERS,
            edits=add_component("real(8), pointer :: w(:)"),
        ),
    )
    assert prepared["selection"]["entries"] == entries


@pytest.mark.parametrize(
    ("declaration", "entries"),
    [
        (PART, 1),
        ("real(8), pointer, contiguous :: part(:)", 1),
        ("real(8), pointer, save :: part(:)", 0),
        ("real(8), pointer :: part(:) => null()", 0),
        (f"{PART}\nsave", 0),
    ],
)
def test_callee_may_point_at_array_during_call(tmp_path, declaration, entries):
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            THREAD,
            body="part => d%u\nprint *, part\npart = part / 2",
            edits=(Edit(POINTER, f"{POINTER}\n{declaration}"),),
        ),
    )
    assert prepared["selection"]["entries"] == entries


# Routines whose Nest uses an array under a condition.
USERS = dedent("""\
    subroutine use_object(a, d, n)
      integer, intent(in) :: n
      real(8), contiguous, intent(inout) :: a(:)
      type(frame), intent(in) :: d
      integer :: i
      do i = 1, n
        if (a(i) > 0) a(i) = d%u(i)
      end do
    end subroutine
    subroutine use_array(a, x, n)
      integer, intent(in) :: n
      real(8), contiguous, intent(inout) :: a(:)
      real(8), intent(in) :: x(:)
      integer :: i
      do i = 1, n
        if (a(i) > 0) a(i) = x(i)
      end do
    end subroutine
    subroutine pass_array(a, x, n)
      integer, intent(in) :: n
      real(8), contiguous, intent(inout) :: a(:)
      real(8), intent(in) :: x(:)
      call use_array(a, x, n)
    end subroutine
    real(8) function pick_of(cell, y)
      type(other), intent(in) :: cell
      real(8), intent(in) :: y
      pick_of = y
      if (y > 0) pick_of = cell%x
    end function
    real(8) function pick(x, y)
      real(8), intent(in) :: x, y
      pick = y
      if (y > 0) pick = x
    end function
    """)


LEFT_ALONE = "a thread may still use "


def prepare_nest_beside(tmp_path, call, statements, *routines):
    """Prepare Nests that run after a call without joining its thread."""
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            f"{call}\n{statements}",
            locals="real(8), pointer :: last(:)",
            declarations=dedent("""\
                type other
                  real(8), allocatable :: v(:)
                  real(8) :: x
                end type
                type(other) :: other_grid, cells(100)
                type(frame), target :: frames(100)
                type(sframe), target :: longer(100)
                real(8), allocatable :: plain(:)
                real(8), pointer :: any_array(:)
                """),
            routines=USERS if routines else "",
            edits=add_component("type(grid) :: g\n    real(8) :: s, w(3)"),
        ),
        *routines,
    )
    return prepared["selection"]


@pytest.mark.parametrize(
    ("body", "array"),
    [
        # An iteration may leave the array alone.
        ("if (a(i) > 0) a(i) = d%u(i)", "d%u"),
        ("if (a(i) > 0) d%u(i) = a(i)", "d%u"),
        ("if (a(i) > 0) a(i) = d%g%v(i)", "d%g%v"),
        (
            dedent("""\
                if (a(i) > 2) then
                  a(i) = d%u(i)
                else if (a(i) > 1) then
                  a(i) = 2 * d%u(i)
                end if"""),
            "d%u",
        ),
        (
            dedent("""\
                if (a(i) > 2) then
                  a(i) = d%u(i)
                else
                  a(i) = 0
                end if"""),
            "d%u",
        ),
        ("if (a(i) > 0) cycle\na(i) = d%u(i)", "d%u"),
        ("a(i) = merge(d%u(i), 0.0_8, a(i) > 0)", "d%u"),
        ("if (a(i) > 0 .and. d%u(i) > 0) a(i) = 1", "d%u"),
        ("a(i) = pick(d%u(i), a(i))", "d%u"),
        # The thread's object may be another element.
        ("frames(i)%s = a(i)", "frames%s"),
        ("a(i) = frames(i)%s", "frames%s"),
        ("a(i) = frames(i)%w(2)", "frames%w"),
        ("a(i) = longer(i)%s", "longer%s"),
        # Every iteration uses it.
        ("a(i) = d%u(i)", None),
        ("d%u(i) = a(i)", None),
        ("if (d%u(i) > 0) a(i) = 0", None),
        ("a(i) = a(i) + d%u(i)\nif (a(i) > 9) d%u(i) = 0", None),
        (
            dedent("""\
                if (a(i) > 2) then
                  a(i) = d%u(i)
                else if (d%u(i) > 1) then
                  a(i) = 1
                else
                  a(i) = 0
                end if"""),
            None,
        ),
        # The thread gets no such array.
        ("if (a(i) > 0) a(i) = other_grid%v(i)", None),
        ("if (a(i) > 0) a(i) = plain(i)", None),
        ("if (a(i) > 0) a(i) = cells(i)%x", None),
        ("a(i) = pick_of(cells(i), a(i))", None),
        ("a(i) = cells(i)%x", None),
        ("a(i) = longer(i)%extra", None),
    ],
)
def test_nest_beside_thread_uses_array_in_each_iteration(tmp_path, body, array):
    nest = f"do i = 1, n\n{body}\nend do"
    selection = prepare_nest_beside(
        tmp_path, THREAD, nest, *(["m::pass_array"] if "pick" in body else [])
    )
    reasons = [record["reason"] for record in selection["rejected"]]
    if array is None:
        assert (selection["entries"], reasons) == (2, [])
    else:
        assert selection["entries"] == 1
        (reason,) = reasons
        assert reason.startswith(LEFT_ALONE)
        assert array in reason


@pytest.mark.parametrize(
    "call",
    [
        "call use_object(a, d, n)",
        "call use_array(a, d%u, n)",
        "call use_array(a, d%u(2:), n)",
        "call use_array(x=d%u, a=a, n=n)",
        "call use_array(x=d%g%v, a=a, n=n)",
        "last => d%u\ncall use_array(a, last, n)",
        "associate (x => d%u)\ncall use_array(a, x, n)\nend associate",
        "any_array => d%u\ncall use_array(a, any_array, n)",
        "call pass_array(a, d%u, n)",
        dedent("""\
            call inner
            contains
            subroutine inner
              call use_array(a, d%u, n)
            end subroutine"""),
    ],
)
def test_called_nest_beside_thread_uses_array_in_each_iteration(tmp_path, call):
    routine = "m::use_object" if "object" in call else "m::use_array"
    selection = prepare_nest_beside(tmp_path, THREAD, call, routine)
    assert selection["entries"] == 1
    assert [
        (record["routine"], record["reason"].startswith(LEFT_ALONE))
        for record in selection["rejected"]
    ] == [(routine, True)]


@pytest.mark.parametrize(
    ("call", "statements"),
    [
        (DIRECT, "call use_object(a, d, n)\ncall use_array(a, d%u, n)"),
        (THREAD, "call use_array(a, plain, n)\ncall use_array(a, a, n)"),
        (THREAD, "any_array => a\ncall use_array(a, any_array, n)"),
    ],
    ids=["no thread", "other arrays", "other pointer"],
)
def test_called_nest_may_leave_other_array_alone(tmp_path, call, statements):
    routines = ["m::use_array"]
    if call == DIRECT:
        routines.append("m::use_object")
    selection = prepare_nest_beside(tmp_path, call, statements, *routines)
    assert selection["entries"] == 1 + len(routines)
    assert selection["rejected"] == []


def test_branch_of_scalar_condition_stays_on_host_beside_thread(tmp_path):
    # Without the branch, the Entry binds no array of the object.
    selection = prepare_nest_beside(
        tmp_path,
        THREAD,
        dedent("""\
            do i = 1, n
              if (n > 100) then
                a(i) = d%u(i)
              else
                a(i) = 0
              end if
            end do"""),
    )
    assert selection["entries"] == 2


# A module that knows `save_p` under another name.
ELSEWHERE = dedent("""\
    module elsewhere
      use m, only: sv => save_p, moved => frame, pcreate
      use iso_c_binding, address => c_funloc
      implicit none
      type frame
        real(8), allocatable :: u(:)
      end type
    contains
      subroutine run(q)
        {}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("body", "entries"),
    [
        ("type(moved), target :: q\ncall sv(c_loc(q))", 1),
        ("type(moved), target :: q\ncall pcreate(address(sv), c_loc(q))", 1),
        ("type(frame), target :: q\ncall sv(c_loc(q))", 0),
        ("type(c_ptr) :: q\ncall sv(q)", 0),
    ],
    ids=["same type", "thread", "type of same name", "kept address"],
)
def test_calls_under_other_names_count(tmp_path, body, entries):
    prepared, _ = prepare_case(
        tmp_path, Case(THREAD, units=ELSEWHERE.format(indent(body, " " * 8)))
    )
    assert prepared["selection"]["entries"] == entries


@pytest.mark.parametrize(
    ("argument", "entries"),
    [("type(frame), target :: q", 1), ("type(c_ptr) :: q", 0)],
    ids=["object", "kept address"],
)
@pytest.mark.parametrize(
    "unit",
    [
        dedent("""\
            program main
              use m
              {}
              {}
            end program
            """),
        dedent("""\
            subroutine run(q)
              use m
              {}
              {}
            end subroutine
            """),
    ],
    ids=["main program", "external subroutine"],
)
def test_calls_outside_modules_count(tmp_path, unit, argument, entries):
    call = "call save_p(c_loc(q))" if entries else "call save_p(q)"
    prepared, _ = prepare_case(
        tmp_path, Case(THREAD, units=unit.format(argument, call))
    )
    assert prepared["selection"]["entries"] == entries


def write_caller(statements, declarations=""):
    """Write a subroutine outside the module that keeps an address."""
    return dedent("""\
        subroutine run(q)
          use m
          type(c_ptr) :: q
        {}
        {}
        end subroutine
        """).format(declarations, statements)


@pytest.mark.parametrize(
    ("unit", "entries"),
    [
        # These lines hand it a kept address, or name it in a directive.
        (write_caller("!$ call save_p(q)"), 0),
        (write_caller("!$ call &\n!$ save_p(q)"), 0),
        (write_caller("!$ call sav&\n!$ &e_p(q)"), 0),
        (write_caller("!$ call sav& ! more\n\n! note\n!$&e_p(q)"), 0),
        (write_caller("call &\n!$ & save_p(q); call &\nother()"), 0),
        (write_caller("!$omp declare target(sav&\n!$omp& e_p)"), 0),
        (write_caller("!$acc routine(save_p)"), 0),
        # These lines name no Routine that takes an address.
        (write_caller("!$ call other()"), 1),
        (
            write_caller(
                "!$omp parallel do &\n!$omp& private(i)\ndo i = 1, 2\nend do",
                "integer :: i",
            ),
            1,
        ),
    ],
)
def test_lines_without_parsed_names_count(tmp_path, unit, entries):
    prepared, _ = prepare_case(tmp_path, Case(THREAD, units=unit))
    assert prepared["selection"]["entries"] == entries


SAVE_F = dedent("""\
    integer(c_int) function save_f(p) bind(c)
      type(c_ptr), value :: p
      type(frame), pointer :: d
      call c_f_pointer(p, d)
      save_f = int(d%u(1))
    end function
    """)

PASSED = {
    "keywords": Case(
        "call save_p(p=c_loc(x=d))",
        edits=(Edit(ASSOCIATE, "call c_f_pointer(fptr=d, cptr=p)"),),
    ),
    "generic": Case(
        "call save(c_loc(d))",
        declarations=dedent("""\
            interface save
              module procedure save_p, save_grid
            end interface
            """),
        routines=dedent("""\
            subroutine save_grid(g)
              type(grid) :: g
              print *, g%v
            end subroutine
            """),
    ),
    "function": Case("i = save_f(c_loc(d))", routines=SAVE_F),
    "condition": Case("if (save_f(c_loc(d)) > 0) i = 1", routines=SAVE_F),
    "condition of call": Case(f"if (n > 3) {DIRECT}"),
    "guard without alias": Case(
        dedent("""\
            select type (d)
            type is (frame)
              call pcreate(c_funloc(save_p), c_loc(d))
            end select
            """),
        d=ANY_FRAME,
    ),
    "tested pointer": Case(DIRECT, body="if (associated(d)) print *, d%u"),
    "defined assignment": Case(
        DIRECT,
        body="total = d%u\nprint *, total%value",
        declarations=dedent("""\
            type counter
              real(8) :: value
            end type
            type(counter) :: total
            interface assignment(=)
              module procedure add_up
            end interface
            """),
        routines=dedent("""\
            subroutine add_up(c, x)
              type(counter), intent(out) :: c
              real(8), intent(in) :: x(:)
              c%value = sum(x)
            end subroutine
            """),
    ),
    "unrelated name": Case(
        DIRECT,
        routines=dedent("""\
            subroutine count
              integer :: save_p
              save_p = 1
            end subroutine
            """),
    ),
}


@pytest.mark.parametrize("case", PASSED.values(), ids=PASSED.keys())
def test_equivalent_forms_pass_object(tmp_path, case):
    prepared, _ = prepare_case(tmp_path, bring_thread(case))
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize(
    ("declaration", "designator"),
    [
        ("type(frame), target :: s", "s"),
        ("type(frame), allocatable, target :: s", "s"),
        ("type(frame), pointer :: s", "s"),
        ("type(run), target :: s", "s%last"),
    ],
    ids=["variable", "allocatable", "pointer", "component"],
)
def test_module_object_may_be_kept_under_other_name(
    tmp_path, declaration, designator
):
    # A caller of `step` may pass the module's object as `d`.
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            f"call pcreate(c_funloc(save_p), c_loc({designator}))",
            declarations=dedent(f"""\
                type run
                  type(frame) :: last
                end type
                {declaration}
                """),
        ),
    )
    assert prepared["selection"]["entries"] == 1
    assert [access for access, _ in list_accesses(prepared)] == ["publish"]


@pytest.mark.parametrize("call", [DIRECT, THREAD], ids=["direct", "thread"])
@pytest.mark.parametrize(
    ("component", "reference"),
    [
        ("real(8) :: w(4)", "d%w"),
        ("type(grid) :: g", "d%g%v"),
        ("type(grid), allocatable :: g", "d%g%v"),
        ("real(8), pointer :: w(:)", "d%w"),
    ],
    ids=["constant size", "object", "allocatable object", "pointer"],
)
def test_each_array_of_object_comes_back(tmp_path, call, component, reference):
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            call,
            body=f"print *, d%u, {reference}",
            edits=add_component(component),
        ),
    )
    assert prepared["selection"]["entries"] == 1
    assert [access for access, _ in list_accesses(prepared)] == ["publish"]


def test_element_of_kept_array_is_published(tmp_path):
    # A caller may pass `objects(2)` as `d`.
    # Its field stands in a copy that holds the field of every element.
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            DIRECT,
            body="print *, d%w",
            declarations="type(frame), target :: objects(100)",
            edits=(
                *add_component("real(8) :: w(4)"),
                Edit("d%u(i) = a(i)", "objects(i)%w(2) = a(i)"),
            ),
        ),
    )
    assert prepared["selection"]["entries"] == 1
    assert [access for access, _ in list_accesses(prepared)] == ["publish"]


@pytest.mark.parametrize(
    "routine",
    [
        dedent("""\
            subroutine flush(d)
              type(frame), target :: d
              call save_p(c_loc(d))
            end subroutine
            """),
        dedent("""\
            subroutine flush(d)
              type(frame), target :: d
              type(frame), pointer :: last
              last => d
              call pcreate(c_funloc(save_p), c_loc(last))
            end subroutine
            """),
    ],
    ids=["direct", "thread through pointer"],
)
def test_wrapper_without_access_is_published_before(tmp_path, routine):
    # Host code runs all of this loop, so `flush` asks for nothing itself.
    _, texts = prepare_case(
        tmp_path,
        Case("do i = 1, 2\ncall flush(d)\nend do", routines=routine),
    )
    text = texts["m.f90"]
    assert "fort_device_run" in text
    assert "resident" not in read_routine_text(text, "flush")
    before, _ = read_routine_text(text, "step").split("call flush")
    assert "resident%publish" in before.rsplit("end do", 1)[-1]


def test_thread_never_asks_for_arrays(tmp_path):
    _, texts = prepare_case(
        tmp_path,
        Case(
            f"{THREAD}\nif (n > 3) call save_d(d)",
            body="call save_d(d)\nprint *, shared",
            declarations="real(8), allocatable :: shared(:)",
        ),
    )
    for name in ("save_p", "save_d"):
        assert "resident" not in read_routine_text(texts["m.f90"], name)

    # The call on the thread of the Entries asks for what `save_d` reads.
    step = read_routine_text(texts["m.f90"], "step")
    _, after = step.split("call pcreate")
    assert "resident%" in after.split("call save_d")[0]
