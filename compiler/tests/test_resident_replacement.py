"""Host access before an allocation is discarded or replaced."""

from collections.abc import Callable
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import prepare_sources

ALLOCATABLE = "real(8), allocatable :: c(:)"
CONSTANT_SIZE = "real(8) :: c(10)"


def write_declarations(component=ALLOCATABLE, bindings="", *, separate=False):
    """Declare arrays and nested objects in the module that owns them."""
    return dedent(f"""\
        real(8), allocatable :: a(:), b(:)
        type holder
          {component}
          {bindings}
        end type
        type outer_t
          type(holder) :: in
        end type
        type(outer_t) :: out
        type(holder){"" if separate else ", target"} :: obj, other
        {"target :: obj, other" if separate else ""}
        """)


def write_increment(array, update_b=False):
    """Write the loop selected as an Entry."""
    return dedent(f"""\
        do i = 1, n
          {array}(i) = {array}(i) + 1
          {"b(i) = b(i) + 1" if update_b else ""}
        end do""")


def prepare_step(
    tmp_path,
    statement,
    *,
    array="a",
    extra="",
    routines="",
    before_loop="",
    entry=None,
    update_b=False,
    bindings="",
    component=ALLOCATABLE,
    modules="",
    imports="",
):
    """Prepare an Entry that changes the array before the host statement."""
    if entry is None:
        entry = write_increment(array, update_b)
    declarations = "" if imports else write_declarations(component, bindings)
    source = dedent(f"""\
        {modules}
        module m
        {imports}
        implicit none
        {declarations}
        {extra}
        contains
        subroutine step(n)
          integer, intent(in) :: n
          integer :: i, ierr, j
          {before_loop}
          {entry}
          {statement}
        end subroutine
        {routines}
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    return texts["m.f90"].lower()


def extract_host_code(text):
    """Skip the Entry's native fallback and join continued calls."""
    entry, _, host = text.partition("end do")
    assert "fort_device_run(" in entry
    assert host
    return "".join(host.replace("&", "").split())


def take(array):
    return f"callresident%host_takes([resident%held({array})])"


def release(array):
    return f"callresident%release({array})"


def observe(array):
    return f"callresident%observe([resident%held({array})])"


def check_access_before(host, statement, array, access):
    """Check the access and rule out a conflicting release or download."""
    if access is None:
        assert "resident%" not in host
        return

    assert host.index(access(array)) < host.index(statement.replace(" ", ""))
    if access == release:
        assert take(array) not in host
    else:
        assert release(array) not in host


class Replacement(NamedTuple):
    """An Entry's array and the statement that can replace it."""

    array: str
    action: str


REPLACEMENTS = [
    Replacement("a", "deallocate(a)"),
    Replacement("a", "call move_alloc(b, a)"),
    Replacement("obj%c", "obj = other"),
]

NESTED = Replacement("out%in%c", "out%in = other")
INCLUDING_NESTED = [*REPLACEMENTS, NESTED]


@pytest.mark.parametrize(("array", "action"), REPLACEMENTS)
@pytest.mark.parametrize(
    "guard",
    [
        "if ({x}(1) > 3)",
        "if (size([(1d0,j=1,int({x}(1)))]) > 3)",
        "if (size({x}) > 3)",
        "if (allocated({x}) .and. n > 3)",
    ],
)
def test_conditional_replacement_takes_before_test(
    tmp_path, array, action, guard
):
    statement = f"{guard.format(x=array)} {action}"
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    check_access_before(host, statement, array, take)


@pytest.mark.parametrize(("array", "action"), REPLACEMENTS)
@pytest.mark.parametrize(
    "guard",
    ["", "allocated({x})", "(allocated({x}))", "allocated(array={x})"],
)
def test_replacement_when_allocated_releases(tmp_path, array, action, guard):
    statement = f"if ({guard.format(x=array)}) {action}" if guard else action
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    check_access_before(host, statement, array, release)


@pytest.mark.parametrize(("array", "action"), INCLUDING_NESTED)
@pytest.mark.parametrize("suffix", ["", "; print *, n"])
def test_replacement_releases_inside_if(tmp_path, array, action, suffix):
    statement = f"if (n > 3) {action}{suffix}"
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    assert "resident%" not in host.split("if(n>3)then")[0]
    assert (
        host.index("if(n>3)then")
        < host.index(release(array))
        < host.index(action.replace(" ", ""))
        < host.rindex("endif")
    )
    assert host.count(release(array)) == 1
    if suffix:
        assert host.rindex("endif") < host.index("print*,n")


@pytest.mark.parametrize(("array", "action"), REPLACEMENTS)
def test_block_if_observes_before_test_and_releases_inside(
    tmp_path, array, action
):
    statement = dedent(f"""\
        if ({array}(1) > 3) then
          {action}
        end if""")
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    assert (
        host.index(observe(array))
        < host.index(f"if({array}(1)>3)then")
        < host.index(release(array))
        < host.index(action.replace(" ", ""))
    )
    assert host.count(release(array)) == 1


@pytest.mark.parametrize(("array", "action"), INCLUDING_NESTED)
@pytest.mark.parametrize("conditional", [True, False])
def test_replacement_in_host_loop_takes_if_loop_runs(
    tmp_path, array, action, conditional
):
    statement = dedent(f"""\
        do i = 1, n
          print *, {array}(i)
          {"if (i == n) " if conditional else ""}{action}
          {"continue" if conditional else "exit"}
        end do""")
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    assert (
        host.index("resident%active.and.((n)>=(1))")
        < host.index(take(array))
        < host.index("doi=1,n")
    )
    assert release(array) not in host


def test_deallocate_with_status_releases(tmp_path):
    host = extract_host_code(prepare_step(tmp_path, "deallocate(a, stat=ierr)"))
    check_access_before(host, "deallocate(a,stat=ierr)", "a", release)


@pytest.mark.parametrize("objects", ["a, b", "b, a"])
def test_allocation_test_covers_only_one_object(tmp_path, objects):
    entry = dedent(f"""\
        if (allocated(a)) then
          {write_increment("a")}
        end if
        {write_increment("b")}""")
    statement = f"if (allocated(a)) deallocate({objects})"
    text = prepare_step(tmp_path, statement, entry=entry)
    assert text.count("fort_device_run(") == 2
    host = extract_host_code(text[text.index("end do") + len("end do") :])
    test = host.index("if(allocated(a))deallocate")
    assert host.index(release("a")) < test
    assert host.index(take("b")) < test
    assert release("b") not in host


@pytest.mark.parametrize("conditional", [True, False])
def test_deallocate_two_arrays(tmp_path, conditional):
    guard = "if (a(1) > 3) " if conditional else ""
    statement = guard + "deallocate(a, b)"
    host = extract_host_code(prepare_step(tmp_path, statement, update_b=True))
    for array in ("a", "b"):
        access = take if conditional else release
        check_access_before(host, statement, array, access)


@pytest.mark.parametrize("array", ["a", "obj%c"])
@pytest.mark.parametrize("arguments", ["b, {x}", "b, to={x}", "to={x}, from=b"])
@pytest.mark.parametrize("conditional", [True, False])
def test_move_preserves_source(tmp_path, array, arguments, conditional):
    guard = f"if ({array}(1) > 3) " if conditional else ""
    statement = f"{guard}call move_alloc({arguments.format(x=array)})"
    host = extract_host_code(
        prepare_step(tmp_path, statement, array=array, update_b=True)
    )
    access = take if conditional else release
    check_access_before(host, statement, array, access)
    assert "resident%held(b)" not in host
    assert release("b") not in host


@pytest.mark.parametrize(("array", "action"), REPLACEMENTS)
def test_called_replacement_takes_before_test(tmp_path, array, action):
    drop = write_drop(f"if ({array}(1) > 3) {action}")
    host = extract_host_code(
        prepare_step(tmp_path, "call drop()", array=array, routines=drop)
    )
    body = host.split("subroutinedrop()")[1]
    assert body.index(take(array)) < body.index(f"if({array}(1)>3)")
    assert release(array) not in host


def write_drop(action):
    return dedent(f"""\
        subroutine drop()
          {action}
        end subroutine""")


def write_scale(dtype):
    return dedent(f"""\
        function scaled(from) result(to)
          {dtype}, intent(in) :: from
          type(holder) :: to
          to%c = from%c * 2
        end function""")


SCALE = write_scale("type(holder)")

GET_SIZE = dedent("""\
    pure integer function getsize()
      getsize = int(obj%c(1))
    end function""")

LINK_POINTER = dedent("""\
    subroutine link()
      ptr => obj
    end subroutine""")

SCALE_POINTER = dedent(f"""\
    {LINK_POINTER}
    {SCALE}""")


def write_made(expression):
    return dedent(f"""\
        function made() result(to)
          type(holder) :: to
          to%c = {expression}
        end function""")


MAKE_FROM_MODULE_OBJECT = write_made("obj%c * 2")


class AssignmentInput(NamedTuple):
    """Right operand and setup for whole-object assignment."""

    rhs: str
    routines: str = ""
    setup: str = ""


@pytest.mark.parametrize(
    ("rhs", "routines", "setup"),
    [
        AssignmentInput("holder(obj%c * 2)"),
        AssignmentInput("holder([(1d0,j=1,int(obj%c(1)))])"),
        AssignmentInput(rhs="holder([(1d0,j=1,getsize())])", routines=GET_SIZE),
        AssignmentInput("holder([(1d0,j=1,n,int(obj%c(1)))])"),
        AssignmentInput("holder(c=obj%c * 2)"),
        AssignmentInput(rhs="scaled(obj)", routines=SCALE),
        AssignmentInput(rhs="scaled(from=obj)", routines=SCALE),
        AssignmentInput("obj"),
        AssignmentInput(rhs="made()", routines=MAKE_FROM_MODULE_OBJECT),
        AssignmentInput(rhs="ptr", routines=LINK_POINTER, setup="call link()"),
        AssignmentInput(
            rhs="scaled(ptr)", routines=SCALE_POINTER, setup="call link()"
        ),
    ],
)
@pytest.mark.parametrize("conditional", [False, True])
def test_assignment_reads_old_values(
    tmp_path, rhs, routines, setup, conditional
):
    guard = "if (n > 3) " if conditional else ""
    text = prepare_step(
        tmp_path,
        f"{guard}obj = {rhs}",
        array="obj%c",
        extra="type(holder), pointer :: ptr",
        before_loop=setup,
        routines=routines,
    )
    host = extract_host_code(text)
    check_access_before(host, "obj=", "obj%c", take)
    if conditional:
        assert host.index("if(n>3)then") < host.index(take("obj%c"))


@pytest.mark.parametrize(
    "case",
    [
        AssignmentInput("holder(b)"),
        AssignmentInput("holder(b * size(obj%c))"),
        AssignmentInput("holder([(1d0,j=1,size(obj%c))])"),
        AssignmentInput("holder(b * size(dim=1, array=obj%c))"),
        AssignmentInput("holder(b * sum(shape(source=obj%c)))"),
        AssignmentInput("made()", routines=write_made("[1.0d0]")),
        AssignmentInput(
            "made()",
            routines=dedent("""\
                function made() result(to)
                  type(holder) :: to
                  interface
                    subroutine unused(x)
                      import :: obj
                      real :: x(int(obj%c(1)))
                    end subroutine
                  end interface
                  to%c = [1.0d0]
                end function"""),
        ),
    ],
)
def test_assignment_without_value_read_releases(tmp_path, case):
    host = extract_host_code(
        prepare_step(
            tmp_path, f"obj = {case.rhs}", array="obj%c", routines=case.routines
        )
    )
    check_access_before(host, "obj=", "obj%c", release)


@pytest.mark.parametrize(
    ("statement", "access"),
    [
        ("if (obj%c(1) > 3) obj = other", take),
        ("obj = scaled(obj)", take),
        ("obj = other", release),
    ],
)
def test_constant_size_component(tmp_path, statement, access):
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array="obj%c",
            component=CONSTANT_SIZE,
            routines=SCALE,
        )
    )
    check_access_before(host, statement, "obj%c", access)


@pytest.mark.parametrize(
    ("statement", "access"),
    [
        ("out%in = other", release),
        ("if (out%in%c(1) > 3) out%in = other", take),
        ("out%in = scaled(out%in)", take),
        ("other = out%in", observe),
        ("out = outer_t(other)", release),
        ("out = outer_t(out%in)", take),
    ],
)
def test_nested_object_access(tmp_path, statement, access):
    host = extract_host_code(
        prepare_step(tmp_path, statement, array="out%in%c", routines=SCALE)
    )
    check_access_before(host, statement, "out%in%c", access)


def test_read_into_nested_object_takes_constant_size_array(tmp_path):
    host = extract_host_code(
        prepare_step(
            tmp_path,
            "read(10, *) out%in",
            array="out%in%c",
            component=CONSTANT_SIZE,
        )
    )
    check_access_before(host, "read(10, *) out%in", "out%in%c", take)


def test_nested_object_replaced_between_entries(tmp_path):
    statement = dedent("""\
        out%in = other
        do i = 1, n
          out%in%c(i) = out%in%c(i) + 2
        end do""")
    host = extract_host_code(
        prepare_step(tmp_path, statement, array="out%in%c")
    )
    assert (
        host.index(release("out%in%c"))
        < host.index("out%in=other")
        < host.index("fort_device_run(")
    )


@pytest.mark.parametrize(
    ("array", "action"),
    [
        *(
            Replacement(array, f"if ({array}(1) > 3) {action}")
            for array, action in REPLACEMENTS
        ),
        NESTED,
    ],
)
def test_called_replacement_ends_stay_before_loop(tmp_path, array, action):
    statement = dedent("""\
        do i = 1, n
          print *, i
          if (i == n) call drop()
        end do""")
    drop = write_drop(action)
    host = extract_host_code(
        prepare_step(tmp_path, statement, array=array, routines=drop)
    )
    assert host.index("resident%end_epoch") < host.index("doi=1,n")


EXTENSION = dedent("""\
    type, extends(holder) :: extended
    end type
    type(extended) :: ext""")


def write_assignment_interface(name):
    """Expose one module routine as defined assignment."""
    return dedent(f"""\
        interface assignment(=)
          module procedure {name}
        end interface""")


ASSIGN_NUMBER = dedent("""\
    subroutine assign_number(l, r)
      type(holder), intent(out) :: l
      integer, intent(in) :: r
      l%c = [real(r, 8)]
    end subroutine""")


def write_add_to(left, right, value="r%c", *, name="add_to"):
    """Read the old component through a defined assignment."""
    return dedent(f"""\
        subroutine {name}(l, r)
          {left}, intent(inout) :: l
          {right}, intent(in) :: r
          l%c = l%c + {value}
        end subroutine""")


def write_assignment_bindings(
    arrow=" => ", passed=None, *, default="", access=""
):
    """Expose add_to through a type-bound generic assignment."""
    attribute = f", pass({passed})" if passed else ""
    return dedent(f"""\
        contains
        {default}
        procedure{attribute} :: add_to
        generic{access} :: assignment(=){arrow}add_to""")


def write_assignment(target, rhs, explicit_call):
    """Write the assignment or its equivalent call."""
    if explicit_call:
        return f"call add_to({target}, {rhs})"
    return f"{target} = {rhs}"


def split_add_to(host):
    """Separate the caller's handovers from the body of add_to."""
    caller, callee = host.split("subroutineadd_to(l,r)")
    return caller, callee


def check_access_in_add_to(host, access, value):
    """Only add_to performs the handover before reading l%c."""
    caller, callee = split_add_to(host)
    assert "resident%" not in caller
    assert callee.index(access) < callee.index(f"l%c=l%c+{value}")


class Assignment(NamedTuple):
    """The right operand, its dummy, the term added and the callee access."""

    rhs: str
    dtype: str
    value: str
    access: str


class AssignmentTarget(NamedTuple):
    """The object and the arrow of its type-bound generic, if any."""

    target: str
    binding_arrow: str | None = None


@pytest.mark.parametrize(
    "case",
    [
        Assignment("other", "type(holder)", "r%c", take("l%c")),
        Assignment("other", "class(holder)", "r%c", take("l%c")),
        Assignment("other", "class(*)", "1", take("l%c")),
        Assignment(
            "merge(other, other, n > 0)", "type(holder)", "r%c", take("l%c")
        ),
        Assignment("ext", "class(holder)", "r%c", take("l%c")),
        Assignment(
            "[other]",
            "type(holder), dimension(:)",
            "r(1)%c",
            "resident%publish()",
        ),
        Assignment(
            "make([1, 2])",
            "type(holder), dimension(:)",
            "r(1)%c",
            "resident%publish()",
        ),
        Assignment("3", "integer", "r", take("l%c")),
        Assignment("int(b(1))", "integer", "r", take("l%c")),
        Assignment("size(b)", "integer", "r", take("l%c")),
        Assignment("shape(b)", "integer, dimension(:)", "r(1)", take("l%c")),
        Assignment("sum([1, 2])", "integer", "r", take("l%c")),
        Assignment("sum([1, 2]) + 1", "integer", "r", take("l%c")),
        Assignment("-int(b(1))", "integer", "r", take("l%c")),
        Assignment("merge(1, 2, n > 0)", "integer", "r", take("l%c")),
    ],
)
@pytest.mark.parametrize("explicit_call", [False, True])
@pytest.mark.parametrize(
    ("target", "binding_arrow"),
    [
        AssignmentTarget("obj"),
        AssignmentTarget("obj", binding_arrow=" => "),
        AssignmentTarget("out%in", binding_arrow="=>"),
    ],
)
@pytest.mark.usefixtures("parse_anew")
def test_defined_assignment_leaves_access_to_callee(
    tmp_path, case, explicit_call, target, binding_arrow
):
    statement = write_assignment(target, case.rhs, explicit_call)
    if binding_arrow is None:
        interface = write_assignment_interface("add_to")
        bindings = ""
        left = "type(holder)"
    else:
        interface = ""
        bindings = write_assignment_bindings(binding_arrow)
        left = "class(holder)"
    add_to = dedent(f"""\
        {write_add_to(left, case.dtype, case.value)}
        elemental function make(k) result(res)
          integer, intent(in) :: k
          type(holder) :: res
          res%c = [real(k, 8)]
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array=f"{target}%c",
            extra=dedent(f"""\
                {EXTENSION}
                {interface}"""),
            bindings=bindings,
            routines=add_to,
        )
    )
    check_access_in_add_to(host, case.access, case.value)


@pytest.mark.parametrize(
    ("rhs", "access"),
    [
        ("other", release),
        ("(other)", release),
        ("holder(b)", release),
        ("scaled(obj)", take),
    ],
)
def test_unrelated_defined_assignment_keeps_intrinsic_replacement(
    tmp_path, rhs, access
):
    interface = write_assignment_interface("assign_number")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            f"obj = {rhs}",
            array="obj%c",
            extra=interface,
            routines=dedent(f"""\
                {ASSIGN_NUMBER}
                {SCALE}"""),
        )
    )
    check_access_before(host, f"obj = {rhs}", "obj%c", access)


@pytest.mark.parametrize("rhs", ["link%ptr", "made()"])
@pytest.mark.parametrize(
    ("connect", "array"),
    [
        ("link%ptr => obj", "obj%c"),
        ("link = link_t(obj)", "obj%c"),
        ("link%ptr => other", "other%c"),
    ],
)
def test_read_through_pointer_component_preserves_old_values(
    tmp_path, rhs, connect, array
):
    extra = dedent("""\
        type link_t
          type(holder), pointer :: ptr
        end type
        type(link_t) :: link""")
    routines = dedent(f"""\
        subroutine connect()
          {connect}
        end subroutine
        function made() result(to)
          type(holder) :: to
          to = link%ptr
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            f"obj = {rhs}",
            array=array,
            extra=extra,
            before_loop="call connect()",
            routines=routines,
        )
    )
    # Taking obj%c alone would miss other%c when the target changes.
    assert host.index("callresident%publish()") < host.index("obj=")
    assert release(array) not in host


@pytest.mark.parametrize(
    "statement",
    [
        "deallocate(a, stat=errors(int(a(1))))",
        "if (allocated(a)) deallocate(a, stat=errors(int(a(1))))",
        "call move_alloc(b, a, stat=errors(int(a(1))))",
    ],
)
def test_status_subscript_reads_old_values(tmp_path, statement):
    host = extract_host_code(
        prepare_step(tmp_path, statement, extra="integer :: errors(20)")
    )
    action = statement.removeprefix("if (allocated(a)) ")
    if action != statement:
        assert host.index("if(allocated(a))then") < host.index(take("a"))
        assert host.index(action.replace(" ", "")) < host.rindex("endif")
    check_access_before(host, action, "a", take)


@pytest.mark.parametrize(
    "shape",
    [
        "r(:)",
        dedent("""\
            r
            dimension :: r(:)"""),
    ],
)
def test_assignment_from_array_overload_leaves_scalar_replacement(
    tmp_path, shape
):
    interface = write_assignment_interface("assign_list")
    assign = dedent(f"""\
        subroutine assign_list(l, r)
          type(holder), intent(inout) :: l
          type(holder), intent(in) :: {shape}
          l%c = r(1)%c
        end subroutine""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            "obj = other",
            array="obj%c",
            extra=interface,
            routines=assign,
        )
    )
    check_access_before(host, "obj=other", "obj%c", release)


class BoundRead(NamedTuple):
    """The bound that reads a component and how the function uses it."""

    declaration: str
    inquiry: str
    argument: str = ""


@pytest.mark.parametrize(
    ("declaration", "inquiry", "argument"),
    [
        BoundRead(
            declaration="real(8) :: work(int(obj%c(1)))", inquiry="size(work)"
        ),
        BoundRead(
            declaration="real(8) :: work(getsize())", inquiry="size(work)"
        ),
        BoundRead(
            declaration="character(len=int(obj%c(1)),kind=1) :: work",
            inquiry="len(work)",
        ),
        BoundRead(
            declaration="real(8) :: x(int(obj%c(1)):*)",
            inquiry="lbound(x,1)",
            argument="x",
        ),
    ],
)
def test_function_reads_module_component_in_bound(
    tmp_path, declaration, inquiry, argument
):
    made = dedent(f"""\
        {GET_SIZE}
        function made({argument}) result(to)
          type(holder) :: to
          {declaration}
          to%c = [real({inquiry}, 8)]
        end function""")
    statement = "obj = made(b)" if argument else "obj = made()"
    host = extract_host_code(
        prepare_step(tmp_path, statement, array="obj%c", routines=made)
    )
    check_access_before(host, "obj=made(", "obj%c", take)


@pytest.mark.parametrize("extent", ["other + 1", "getcount(other, 1)"])
def test_bound_calls_operator_reading_old_values(tmp_path, extent):
    interface = dedent("""\
        interface operator(+)
          module procedure getcount
        end interface""")
    routines = dedent(f"""\
        pure integer function getcount(x, i)
          type(holder), intent(in) :: x
          integer, intent(in) :: i
          getcount = int(obj%c(1)) + i
        end function
        function made() result(to)
          type(holder) :: to
          real(8) :: work({extent})
          to%c = [real(size(work), 8)]
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            "obj = made()",
            array="obj%c",
            extra=interface,
            routines=routines,
        )
    )
    check_access_before(host, "obj=made(", "obj%c", take)


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize(
    ("rhs", "defined"),
    [
        ("values", True),
        ("+values", True),
        ("values + 1", True),
        ("make()", True),
        ("other", False),
    ],
)
def test_array_operand_of_defined_assignment(tmp_path, rhs, defined, separate):
    declaration = "integer :: values(2)"
    if separate:
        declaration = dedent("""\
            integer :: values
            dimension :: values(2)""")
    routines = dedent(f"""\
        {write_add_to("type(holder)", "integer, dimension(:)", "r(1)")}
        function make() result(values)
          {declaration}
          values = [3, 4]
        end function""")
    assign = dedent(f"""\
        subroutine assign()
          {declaration}
          obj = {rhs}
        end subroutine""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            "call assign()",
            array="obj%c",
            extra=write_assignment_interface("add_to"),
            routines=dedent(f"""\
                {assign}
                {routines}"""),
        )
    )
    _, body = host.split("subroutineassign()")
    if defined:
        check_access_in_add_to(body, take("l%c"), "r(1)")
    else:
        caller, _ = split_add_to(body)
        check_access_before(caller, f"obj={rhs}", "obj%c", release)


def test_shadowed_allocation_test_does_not_guarantee_release(tmp_path):
    routine = dedent("""\
        logical function allocated(x)
          real(8), intent(in) :: x(:)
          allocated = .false.
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path, "if (allocated(a)) deallocate(a)", routines=routine
        )
    )
    check_access_before(host, "if(allocated(a))deallocate(a)", "a", take)


class ParentAccess(NamedTuple):
    """The parent component spelling and expected handover."""

    statement: str
    access: Callable[[str], str]
    name: str


@pytest.mark.parametrize(
    ("statement", "access", "name"),
    [
        ParentAccess(
            statement="ext = extended(ext%holder)", access=take, name="ext%c"
        ),
        ParentAccess(
            statement="ext = extended(ext%holder%c * 2)",
            access=take,
            name="ext%holder%c",
        ),
        ParentAccess(
            statement="ext = extended(ext%c * 2)", access=take, name="ext%c"
        ),
        ParentAccess(
            statement="ext = extended(other)", access=release, name="ext%c"
        ),
        ParentAccess(
            statement="ext%holder = other", access=release, name="ext%holder%c"
        ),
        ParentAccess(
            statement="other = ext%holder", access=observe, name="ext%holder%c"
        ),
    ],
)
def test_parent_component_access(tmp_path, statement, access, name):
    host = extract_host_code(
        prepare_step(tmp_path, statement, array="ext%c", extra=EXTENSION)
    )
    check_access_before(host, statement, name, access)
    if access != release:
        assert release("ext%c") not in host
        assert release("ext%holder%c") not in host


@pytest.mark.parametrize("objects", ["a, b", "b, a"])
def test_failed_deallocation_can_leave_another_array_allocated(
    tmp_path, objects
):
    statement = f"deallocate({objects}, stat=ierr)"
    host = extract_host_code(prepare_step(tmp_path, statement))
    check_access_before(host, statement, "a", take)


@pytest.mark.parametrize(
    ("held", "action"),
    [
        Replacement("x%c", "x = made()"),
        Replacement("x%c", "x = {obj}"),
        Replacement("{obj}%c", "{obj} = x"),
    ],
)
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("obj", ["obj", "alias"])
def test_dummy_target_can_alias_module_object(
    tmp_path, action, held, separate, obj
):
    modules = imports = ""
    if obj == "alias":
        modules = dedent(f"""\
            module data
              {write_declarations(separate=separate)}
            end module""")
        imports = "use data, only: holder, alias => obj"
    statement = action.format(obj=obj)
    array = held.format(obj=obj)
    routine = dedent(f"""\
        subroutine repl(x)
          type(holder), intent(inout){"" if separate else ", target"} :: x
          {"target :: x" if separate else ""}
          {statement}
        end subroutine""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            f"call repl({obj})",
            array=f"{obj}%c",
            modules=modules,
            imports=imports,
            routines=dedent(f"""\
                {write_made(f"{obj}%c * 2")}
                {routine}"""),
        )
    )
    _, body = host.split("subroutinerepl(x)")
    check_access_before(body, statement, array, take)


@pytest.mark.parametrize("rhs", ["ext_other", "extended(other)"])
@pytest.mark.parametrize("bound", [True, False])
def test_parent_component_assignment_reads_old_values(tmp_path, rhs, bound):
    statement = f"ext = {rhs}"
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array="ext%c",
            extra=dedent(f"""\
                {EXTENSION}
                type(extended) :: ext_other"""),
            bindings=write_assignment_bindings() if bound else "",
            routines=write_add_to("class(holder)", "type(holder)"),
        )
    )
    check_access_before(host, statement, "ext%c", take if bound else release)


@pytest.mark.parametrize("passed", ["l", "r"])
def test_outer_assignment_calls_component_assignment(tmp_path, passed):
    routine = write_add_to(
        "class(holder)" if passed == "l" else "type(holder)",
        "class(holder)" if passed == "r" else "type(holder)",
    )
    host = extract_host_code(
        prepare_step(
            tmp_path,
            "out = other_out",
            array="out%in%c",
            extra="type(outer_t) :: other_out",
            bindings=write_assignment_bindings(passed=passed),
            routines=routine,
        )
    )
    check_access_before(host, "out=other_out", "out%in%c", take)
    assert host.index(take("l%c")) < host.index("l%c=l%c+r%c")


@pytest.mark.parametrize("length", ["int(obj%c(1))", "getsize()"])
@pytest.mark.parametrize("prefix", [True, False])
def test_result_length_reads_old_values(tmp_path, length, prefix):
    dtype = f"character(len={length})"
    routines = dedent(f"""\
        {GET_SIZE}
        {dtype if prefix else ""} function chars()
          {"" if prefix else f"{dtype} :: chars"}
          chars = repeat('a', len(chars))
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            "obj = holder([real(len_trim(chars()), 8)])",
            array="obj%c",
            routines=routines,
        )
    )
    check_access_before(host, "obj=holder(", "obj%c", take)


@pytest.mark.parametrize("target", ["obj", "out%in"])
@pytest.mark.parametrize("component", [ALLOCATABLE, CONSTANT_SIZE])
def test_assignment_reads_through_receiver(tmp_path, target, component):
    statement = f"{target} = {target}%scaled()"
    bindings = dedent("""\
        contains
        procedure :: scaled""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array=f"{target}%c",
            component=component,
            bindings=bindings,
            routines=write_scale("class(holder)"),
        )
    )
    check_access_before(host, statement, f"{target}%c", take)


@pytest.mark.parametrize("rhs", ["other", "ext_other"])
@pytest.mark.parametrize("explicit_call", [False, True])
def test_assignment_of_extended_type(tmp_path, rhs, explicit_call):
    statement = write_assignment("ext", rhs, explicit_call)
    routine = write_add_to("class(holder)", "class(holder)")
    extra = dedent(f"""\
        {EXTENSION}
        type(extended) :: ext_other
        {write_assignment_interface("add_to")}""")
    host = extract_host_code(
        prepare_step(
            tmp_path, statement, array="ext%c", extra=extra, routines=routine
        )
    )
    check_access_in_add_to(host, take("l%c"), "r%c")


def test_shadowed_inquiry_reads_component(tmp_path):
    routine = dedent("""\
        integer function size(array)
          real(8), intent(in) :: array(:)
          size = int(array(1))
        end function""")
    statement = "obj = holder([real(size(array=obj%c), 8)])"
    host = extract_host_code(
        prepare_step(tmp_path, statement, array="obj%c", routines=routine)
    )
    check_access_before(host, "obj=holder(", "obj%c", take)


def prepare_imported_step(
    tmp_path,
    imports,
    array,
    statement,
    *,
    interface="",
    routines="",
    modules="",
    bindings="",
):
    """Update an imported array before the host statement."""
    sources = dedent(f"""\
        module data
          {write_declarations(bindings=bindings)}
          {interface}
          {routines}
        end module
        {modules}""")
    return extract_host_code(
        prepare_step(
            tmp_path, statement, array=array, modules=sources, imports=imports
        )
    )


@pytest.mark.parametrize(
    "action", ["deallocate(alias)", "call move_alloc(b, alias)"]
)
@pytest.mark.parametrize(
    ("guard", "access"), [("a(1) > 3", take), ("allocated(a)", release)]
)
def test_guard_uses_array_alias(tmp_path, action, guard, access):
    statement = f"if ({guard}) {action}"
    host = prepare_imported_step(
        tmp_path, "use data, only: a, alias => a, b", "a", statement
    )
    check_access_before(host, statement, "alias", access)


@pytest.mark.parametrize("imports", ["use data", "use data, only: out, other"])
@pytest.mark.parametrize(
    ("statement", "access"),
    [
        ("out%in = other", release),
        ("other = out%in", observe),
        ("out%in = out%in", take),
    ],
)
def test_nested_object_uses_declaring_scope(
    tmp_path, imports, statement, access
):
    host = prepare_imported_step(tmp_path, imports, "out%in%c", statement)
    check_access_before(host, statement, "out%in%c", access)


class AssignmentImport(NamedTuple):
    """How a module exposes an assignment and what its caller does."""

    use: str
    visibility: str
    caller_access: Callable[[str], str] | None


@pytest.mark.parametrize(
    ("use", "visibility", "caller_access"),
    [
        AssignmentImport(use="", visibility="", caller_access=release),
        AssignmentImport(
            use="use arithmetic, only: add_to",
            visibility="",
            caller_access=release,
        ),
        AssignmentImport(
            use="use arithmetic, only: assignment(=)",
            visibility="",
            caller_access=None,
        ),
        AssignmentImport(
            use="use arithmetic", visibility="", caller_access=None
        ),
        AssignmentImport(
            use="use arithmetic",
            visibility="private :: assignment(=)",
            caller_access=release,
        ),
        AssignmentImport(
            use="use arithmetic",
            visibility=dedent("""\
            private
            public :: assignment(=)"""),
            caller_access=None,
        ),
    ],
)
def test_assignment_uses_visible_interfaces(
    tmp_path, use, visibility, caller_access
):
    routines = dedent(f"""\
        contains
        {ASSIGN_NUMBER}""")
    modules = dedent(f"""\
        module arithmetic
          use data, only: holder
          {visibility}
          {write_assignment_interface("add_to")}
        contains
          {write_add_to("type(holder)", "type(holder)")}
        end module""")
    imports = dedent(f"""\
        use data
        {use}""")
    statement = "obj = other"
    host = prepare_imported_step(
        tmp_path,
        imports,
        "obj%c",
        statement,
        interface=write_assignment_interface("assign_number"),
        routines=routines,
        modules=modules,
    )
    check_access_before(host, statement, "obj%c", caller_access)


class BindingAccess(NamedTuple):
    """The default, explicit access and resulting visibility."""

    default: str
    binding_access: str
    public: bool


@pytest.mark.parametrize(
    ("default", "binding_access", "public"),
    [
        BindingAccess(default="", binding_access="", public=True),
        BindingAccess(default="", binding_access=", private", public=False),
        BindingAccess(default="private", binding_access="", public=False),
        BindingAccess(
            default="private", binding_access=", public", public=True
        ),
    ],
)
@pytest.mark.parametrize(
    "imports", ["use data", "use data, only: obj, other", ""]
)
def test_assignment_uses_accessible_bindings(
    tmp_path, default, binding_access, public, imports
):
    statement = "obj = other"
    bindings = write_assignment_bindings(default=default, access=binding_access)
    routine = write_add_to("class(holder)", "type(holder)")
    if imports:
        caller = prepare_imported_step(
            tmp_path,
            imports,
            "obj%c",
            statement,
            bindings=bindings,
            routines=dedent(f"""\
                contains
                {routine}"""),
        )
    else:
        host = extract_host_code(
            prepare_step(
                tmp_path,
                statement,
                array="obj%c",
                bindings=bindings,
                routines=routine,
            )
        )
        caller, _ = split_add_to(host)
    caller_access = None if public or not imports else release
    check_access_before(caller, statement, "obj%c", caller_access)


class RenamedObject(NamedTuple):
    """The imported object, its local spelling and expected access."""

    owner: str
    array: str
    statement: str
    access: Callable[[str], str]


@pytest.mark.parametrize(
    ("owner", "array", "statement", "access"),
    [
        RenamedObject(
            owner="obj", array="x%c", statement="x = other", access=release
        ),
        RenamedObject(owner="obj", array="x%c", statement="x = x", access=take),
        RenamedObject(
            owner="obj", array="x%c", statement="other = x", access=observe
        ),
        RenamedObject(
            owner="out",
            array="x%in%c",
            statement="x = outer_t(x%in)",
            access=take,
        ),
        RenamedObject(
            owner="out",
            array="x%in%c",
            statement="x%in = other",
            access=release,
        ),
    ],
)
def test_whole_object_uses_imported_name(
    tmp_path, owner, array, statement, access
):
    imports = f"use data, only: x => {owner}, other, outer_t"
    host = prepare_imported_step(tmp_path, imports, array, statement)
    check_access_before(host, statement, array, access)
    assert f"({owner}%" not in host


@pytest.mark.parametrize(
    ("owner", "array", "statement", "access"),
    [
        RenamedObject("out", "x%in%c", "x%in = out%in", take),
        RenamedObject("out", "out%in%c", "out%in = other", release),
        RenamedObject("out", "out%in%c", "other = out%in", observe),
        RenamedObject("obj", "obj%c", "x = holder(obj%c * 2)", take),
        RenamedObject("obj", "x%c", "x = obj", take),
        RenamedObject(
            "out",
            "out%in%c",
            "if (out%in%c(1) > 3) call move_alloc(b, out%in%c)",
            take,
        ),
    ],
)
def test_block_import_resolves_entry_object(
    tmp_path, owner, array, statement, access
):
    imported = f"use data, only: x => {owner}"
    block = dedent(f"""\
        block
          use data
          {statement}
        end block""")
    entry_array = "x" + array[array.index("%") :]
    host = prepare_imported_step(tmp_path, imported, entry_array, block)
    check_access_before(host, statement, array, access)
    if access != release:
        assert release(entry_array) not in host
        assert release(owner + entry_array[1:]) not in host


@pytest.mark.parametrize(
    ("target", "caller_access"), [("obj", release), ("ext", None)]
)
def test_assignment_generic_belongs_to_extension(
    tmp_path, target, caller_access
):
    modules = dedent("""\
        module extra
          use data
          type, extends(holder) :: extended
          contains
            generic :: assignment(=) => add_to
          end type
          type(extended) :: ext
        end module""")
    bindings = dedent("""\
        contains
        procedure :: add_to""")
    routines = dedent(f"""\
        contains
        {write_add_to("class(holder)", "type(holder)")}
        {ASSIGN_NUMBER}""")
    statement = f"{target} = other"
    array = f"{target}%c"
    host = prepare_imported_step(
        tmp_path,
        "use extra" if target == "ext" else "use data",
        array,
        statement,
        bindings=bindings,
        interface=write_assignment_interface("assign_number"),
        routines=routines,
        modules=modules,
    )
    check_access_before(host, statement, array, caller_access)


@pytest.mark.parametrize("explicit_call", [False, True])
def test_inherited_assignment_uses_overriding_binding(tmp_path, explicit_call):
    extra = dedent("""\
        type, extends(holder) :: extended
        contains
          procedure :: add_to => add_child
        end type
        type(extended) :: ext""")
    routines = dedent(f"""\
        {write_add_to("class(holder)", "type(holder)")}
        {write_add_to("class(extended)", "type(holder)", name="add_child")}""")
    statement = "call ext%add_to(other)" if explicit_call else "ext = other"
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array="ext%c",
            extra=extra,
            bindings=write_assignment_bindings(),
            routines=routines,
        )
    )
    caller, _, child = host.partition("subroutineadd_child(l,r)")
    assert "resident%" not in caller.split("endsubroutine")[0]
    check_access_before(child, "l%c = l%c + r%c", "l%c", take)


class ElementalCall(NamedTuple):
    """Binding attribute and expression calling the elemental function."""

    binding: str
    rhs: str


@pytest.mark.parametrize(
    ("binding", "rhs"),
    [
        ElementalCall("", "values%make()"),
        ElementalCall(", pass(self)", "values%make()"),
        ElementalCall(", nopass", "single%make(values)"),
        ElementalCall("", "make(values)"),
        ElementalCall("", "+values"),
        ElementalCall("", ".build. values"),
    ],
)
def test_elemental_binding_sets_assignment_rank(tmp_path, binding, rhs):
    extra = dedent(f"""\
        type factory
        contains
          procedure{binding} :: make
        end type
        type(factory) :: values(2), single
        interface operator(+)
          module procedure make
        end interface
        interface operator(.build.)
          module procedure make
        end interface
        {write_assignment_interface("add_to")}""")
    routines = dedent(f"""\
        {write_add_to("type(holder)", "integer, dimension(:)", "r(1)")}
        elemental function make(self) result(v)
          class(factory), intent(in) :: self
          integer :: v
          v = 1
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            f"obj = {rhs}",
            array="obj%c",
            extra=extra,
            routines=routines,
        )
    )
    check_access_in_add_to(host, take("l%c"), "r(1)")


def prepare_array_assignment(
    tmp_path, statement, *, declare_intrinsics=False, component=ALLOCATABLE
):
    """Prepare a scalar object with assignment from a vector of objects."""
    extra = dedent(f"""\
        type group
          type(holder) :: values(2)
        end type
        type(group) :: s
        type(holder) :: values(2)
        integer :: idx(2) = [1, 2], matrix(2, 1) = 1
        {write_assignment_interface("add_to")}""")
    routine = dedent(f"""\
        {write_add_to("type(holder)", "type(holder), dimension(:)", "r(1)%c")}
        elemental function combine(x, y) result(res)
          integer, intent(in) :: x, y
          type(holder) :: res
          res = other
        end function
        function indices() result(res)
          integer :: res(2)
          res = [1, 2]
        end function""")
    if declare_intrinsics:
        routine = dedent(f"""\
            subroutine assign()
              intrinsic :: lbound, ubound
              {statement}
            end subroutine
            {routine}""")
        statement = "call assign()"
    return extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array="obj%c",
            extra=extra,
            routines=routine,
            component=component,
        )
    )


@pytest.mark.parametrize(
    "rhs", ["transfer(other, other, size=1)", "transfer(other, values)"]
)
@pytest.mark.parametrize("explicit_call", [False, True])
def test_transfer_vector_selects_defined_assignment(
    tmp_path, rhs, explicit_call
):
    statement = write_assignment("obj", rhs, explicit_call)
    host = prepare_array_assignment(
        tmp_path, statement, component=CONSTANT_SIZE
    )
    check_access_in_add_to(host, take("l%c"), "r(1)%c")


@pytest.mark.parametrize(
    "rhs",
    [
        "values(:)",
        "values(idx)",
        "values([1, 2])",
        "values(3 - idx)",
        "values(abs(idx))",
        "values(pack(idx, idx > 0))",
        "s%values(pack(idx, idx > 0))",
        "values(shape(idx))",
        "values(pack(idx, idx > 0) + 0)",
        "values([integer :: 1, 2])",
        "values(maxloc(idx))",
        "values(maxloc(reshape(idx, [2, 1]), dim=1))",
        "values(maxloc(reshape(idx, [2, 1]), 1))",
        "values(minloc(array=matrix, dim=1))",
        "values(findloc(matrix, 1, 1))",
        "values(sum(reshape(idx, [1, 2]), dim=1))",
        "values(sum(reshape(idx, [1, size(idx)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1])]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], mask=.true.)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], dim=1)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], 1)]), dim=1))",
        "values(sum(reshape(idx, [1, sum([1, 1], .true.)]), dim=1))",
        "values(sum(reshape(idx, [1, maxval([2])]), dim=1))",
        "values(sum(reshape(idx, [1 + 0, n]), dim=1))",
        "values(sum(reshape(idx, ([1, 2])), dim=1))",
        "values(sum(reshape(idx, [(1), 2]), dim=1))",
        "values(sum(reshape(idx, [integer :: 1, 2]), dim=1))",
        "values(sum(matrix, 1))",
        "values(count(matrix > 0, int(1)))",
        "values(count(matrix > 0, dim=int(1)))",
        "values(sum(matrix, int(1)))",
        "values(sum(matrix, +int(1)))",
        "values(sum(matrix, dim=+int(1)))",
        "values(sum(matrix, sum([1])))",
        "values(sum(matrix, dim=sum([1])))",
        "values(sum(matrix, abs(1)))",
        "values(sum(matrix, popcnt(1)))",
        "values(sum(matrix, exponent(1.0)))",
        "values(sum(matrix, dim=exponent(1.0)))",
        "values(sum(matrix, ubound(idx, 1) - 1))",
        "values(sum(matrix, ubound(matrix, 2)))",
        "values(sum(matrix, dim=ubound(matrix, 2)))",
        "values(sum(matrix, dim=popcnt(1)))",
        "values(sum(matrix, trailz(2)))",
        "values(sum(matrix, dim=trailz(2)))",
        "values(maxloc(idx, btest(1, 0)))",
        "values(maxloc(idx, mask=btest(1, 0)))",
        "values(sum(matrix, len_trim('x')))",
        "values(sum(matrix, dim=len_trim('x')))",
        "values(sum(matrix, merge(1, 1, n > 0)))",
        "values(sum(matrix, dim=merge(1, 1, n > 0)))",
        "values(sum(matrix, merge(mask=n > 0, fsource=1, tsource=1)))",
        "values(sum(matrix, transfer(1, 1)))",
        "values(maxloc(idx, merge(.true., .false., n > 0)))",
        "values(maxloc(idx, mask=merge(.true., .false., n > 0)))",
        "values(maxloc(idx, .not. logical(.false.)))",
        "values(maxloc(idx, all([.true.])))",
        "values(sum(matrix, dim=int(1)))",
        "values(maxloc(idx, logical(.true.)))",
        "values(maxloc(idx, parity(idx > 0)))",
        "values(maxloc(idx, mask=parity(idx > 0)))",
        "values(maxloc(idx, mask=logical(.true.)))",
        "values(minloc(idx))",
        "values(findloc(idx, 1))",
        "values(maxloc(idx, idx > 0))",
        "values(maxloc(idx, mask=idx > 0))",
        "values(minloc(idx, .true.))",
        "values(minloc(idx, mask=.true.))",
        "values(findloc(idx, 1, idx > 0))",
        "values(findloc(idx, 1, mask=idx > 0))",
        "values(len_trim(['a ', 'ab']))",
        "values(lbound(idx))",
        "values(ubound(idx, kind=4))",
        "values(reshape(idx, [2]))",
        "values(cshift(idx, 1))",
        "values(eoshift(idx, 1, 1))",
        "values(eoshift(shift=1, boundary=1, array=idx))",
        "values(sum(transpose(matrix), dim=1))",
        "values(matmul(matrix, [1]))",
        "values(matmul(matrix_b=[1], matrix_a=matrix))",
        "values(matmul([1, 1], matrix))",
        "values(sum(matmul(matrix, transpose(matrix)), dim=1))",
        "values(sum(reshape(idx, shape(matrix)), dim=1))",
        "values(sum(reshape(shape=shape(source=matrix), source=idx), dim=1))",
        "values(sum(transpose(matrix=matrix), dim=1))",
        "values(sum(spread(idx, 1, 1), dim=1))",
        "values(sum(spread(dim=1, source=idx, ncopies=1), dim=1))",
        "values(sum(unpack(idx, matrix > 0, 1), dim=2))",
        "values(sum(unpack(field=1, mask=matrix > 0, vector=idx), dim=2))",
        "values(transfer(idx, idx))",
        "values(transfer(idx, 1, size=2))",
        "merge(other, other, idx == [1, 2])",
        "values(indices())",
        "combine(sum(idx), idx)",
        "combine(idx, sum(idx))",
        "combine(pack(idx, idx > 0), sum(idx))",
        "combine(idx(pack(idx, idx > 0)), sum(idx))",
        "combine(sum(idx), idx(pack(idx, idx > 0)))",
        "combine(matrix(pack(idx, idx > 0), 1), sum(idx))",
        "combine(sum(idx), pack(idx, idx > 0))",
        "merge(other, other, idx > 0)",
        "merge(values, values, n > 1)",
        "merge(mask=n > 1, fsource=values, tsource=values)",
    ],
)
@pytest.mark.parametrize("explicit_call", [False, True])
def test_array_expression_selects_defined_assignment(
    tmp_path, rhs, explicit_call
):
    statement = write_assignment("obj", rhs, explicit_call)
    host = prepare_array_assignment(tmp_path, statement)
    check_access_in_add_to(host, "callresident%publish()", "r(1)%c")


@pytest.mark.parametrize(
    "index",
    [
        "size(idx)",
        "lbound(idx, dim=1)",
        "ubound(idx,1)",
        "sum(pack(idx, idx > 0)) - 1",
        "maxval(eoshift(idx, 1, 1))",
        "maxval(transpose(matrix))",
        "maxval(matmul(matrix, [1]))",
        "idx(maxval(pack(idx, idx > 0)))",
        "sum(reshape(idx, shape(idx)), dim=1) - 1",
        "maxval(spread(idx, 1, 1))",
        "maxval(unpack(idx, matrix > 0, 1))",
        "maxloc(idx, dim=1)",
        "maxloc(idx, 1)",
        "maxloc(idx, int(1))",
        "count(idx > 0, int(1))",
        "sum(matrix, logical(.true.))",
        "sum(matrix, parity(idx > 0))",
        "sum(matrix, merge(.true., .false., n > 0))",
        "maxloc(idx, len_trim('x'))",
        "maxloc(idx, popcnt(1))",
        "maxloc(idx, exponent(1.0))",
        "maxloc(idx, ubound(matrix, 2))",
        "sum(matrix, btest(1, 0))",
        "sum(matrix, .not. logical(.false.))",
        "maxloc(idx, sum([1]))",
        "maxloc(reshape(idx, [2]), dim=1)",
        "sum(reshape(idx, [1,2]), reshape(idx, [1,2]) > 0) - 1",
        "minloc(idx, 1)",
        "findloc(idx, 1, 1)",
    ],
)
def test_scalar_subscript_keeps_intrinsic_assignment(tmp_path, index):
    statement = f"obj = values({index})"
    host = prepare_array_assignment(tmp_path, statement)
    caller, _ = split_add_to(host)
    check_access_before(caller, statement, "obj%c", release)


@pytest.mark.parametrize(
    "index",
    [
        "sum(reshape(idx, [2, idx(1:0)]), dim=1) - 1",
        "sum(reshape(idx, [2, sum(reshape(idx, [2, 0]), dim=1)]), dim=1) - 1",
    ],
)
def test_subscript_of_unknown_rank_may_select_defined_assignment(
    tmp_path, index
):
    statement = f"obj = values({index})"
    host = prepare_array_assignment(tmp_path, statement)
    caller, _ = split_add_to(host)
    check_access_before(caller, statement, "obj%c", take)


@pytest.mark.parametrize(("array", "action"), REPLACEMENTS)
def test_condition_reads_through_associate_name(tmp_path, array, action):
    statement = dedent(f"""\
        if (alias(1) > 3) {action}
        end associate""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array=array,
            before_loop=f"associate(alias => {array})",
        )
    )
    check_access_before(host, "(1)>3)", array, take)


@pytest.mark.parametrize("index", ["lbound(idx, dim=1)", "ubound(idx, 1)"])
def test_declared_intrinsic_bound_selects_scalar(tmp_path, index):
    statement = f"obj = values({index})"
    host = prepare_array_assignment(
        tmp_path, statement, declare_intrinsics=True
    )
    caller = host.split("subroutineassign()")[1].split("endsubroutine")[0]
    check_access_before(caller, statement, "obj%c", release)


class PointerRead(NamedTuple):
    """Declaration of the pointer and the expression that reads it."""

    declaration: str
    rhs: str


@pytest.mark.parametrize(
    ("declaration", "rhs"),
    [
        PointerRead("type(holder) :: ptr", "alias"),
        PointerRead("type(holder) :: ptr", "scaled(alias)"),
        PointerRead("type(holder) :: ptr", "holder(alias%c)"),
        PointerRead("real(8) :: ptr(:)", "holder(alias)"),
        PointerRead("real(8) :: ptr", "holder(alias)"),
    ],
)
@pytest.mark.parametrize("conditional", [False, True])
def test_separate_pointer_reads_old_values(
    tmp_path, declaration, rhs, conditional
):
    target = "obj" if declaration.startswith("type") else "obj%c"
    shape = "(:)" if declaration == "real(8) :: ptr" else ""
    modules = dedent(f"""\
        module data
          {write_declarations()}
          {declaration}
          pointer :: ptr{shape}
        contains
          subroutine link()
            ptr => {target}
          end subroutine
          {SCALE}
        end module""")
    guard = "if (n > 3) " if conditional else ""
    host = extract_host_code(
        prepare_step(
            tmp_path,
            f"{guard}obj = {rhs}",
            array="obj%c",
            modules=modules,
            imports="use data, alias => ptr",
            before_loop="call link()",
        )
    )
    check_access_before(host, f"obj = {rhs}", "obj%c", take)
    if rhs == "holder(alias%c)":
        assert "resident%publish" not in host
        assert host.index("associated(alias)") < host.index(
            "allocated(alias%c)"
        )
        check_access_before(host, f"obj = {rhs}", "alias%c", observe)
