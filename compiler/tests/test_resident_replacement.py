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
    """An Entry's array, the statement that can replace it and its access."""

    array: str
    action: str
    access: Callable[[str], str]


REPLACEMENTS = [
    Replacement("a", "deallocate(a)", release),
    Replacement("a", "call move_alloc(b, a)", release),
    Replacement("obj%c", "obj = other", take),
    Replacement("out%in%c", "out%in = other", take),
]


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
@pytest.mark.parametrize(
    ("guard", "reads"),
    [
        ("{x}(1) > 3", True),
        ("size([(1d0,j=1,int({x}(1)))]) > 3", True),
        ("size({x}) > 3", False),
        ("allocated({x}) .and. n > 3", False),
        ("allocated({x})", False),
        ("(allocated({x}))", False),
        ("allocated(array={x})", False),
        ("n > 3", False),
    ],
)
def test_condition_and_replacement_get_their_own_access(
    tmp_path, array, action, access, guard, reads
):
    statement = f"if ({guard.format(x=array)}) {action}"
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    before, inside = host.split(")then", 1)
    assert observe(array) in before if reads else "resident%" not in before
    assert inside.index(access(array)) < inside.index(action.replace(" ", ""))
    assert host.count(access(array)) == 1
    assert access == release or release(array) not in host


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
def test_replacement_without_condition(tmp_path, array, action, access):
    host = extract_host_code(prepare_step(tmp_path, action, array=array))
    check_access_before(host, action, array, access)


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
def test_statement_after_semicolon_follows_replacement(
    tmp_path, array, action, access
):
    statement = f"if (n > 3) {action}; print *, n"
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    assert (
        host.index("if(n>3)then")
        < host.index(access(array))
        < host.index(action.replace(" ", ""))
        < host.rindex("endif")
        < host.index("print*,n")
    )


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
def test_block_if_observes_before_test_and_replaces_inside(
    tmp_path, array, action, access
):
    statement = dedent(f"""\
        if ({array}(1) > 3) then
          {action}
        end if""")
    host = extract_host_code(prepare_step(tmp_path, statement, array=array))
    assert (
        host.index(observe(array))
        < host.index(f"if({array}(1)>3)then")
        < host.index(access(array))
        < host.index(action.replace(" ", ""))
    )
    assert host.count(access(array)) == 1


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
@pytest.mark.parametrize("conditional", [True, False])
def test_replacement_in_host_loop_takes_if_loop_runs(
    tmp_path, array, action, access, conditional
):
    statement = dedent(f"""\
        do i = 1, n
          b(i) = {array}(i)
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


@pytest.mark.parametrize("guard", ["", "if (allocated(a)) "])
@pytest.mark.parametrize(
    "action",
    [
        "deallocate(a, stat=ierr)",
        "deallocate(a, stat=errors(int(a(1))))",
        "call move_alloc(b, a, stat=ierr)",
        "call move_alloc(b, a, stat=errors(int(a(1))))",
    ],
)
def test_replacement_with_status_can_leave_array_in_use(
    tmp_path, guard, action
):
    host = extract_host_code(
        prepare_step(tmp_path, guard + action, extra="integer :: errors(20)")
    )
    check_access_before(host, action.partition("stat")[0], "a", take)


@pytest.mark.parametrize("guard", ["", "if (a(1) > 3) ", "if (allocated(a)) "])
@pytest.mark.parametrize("objects", ["a, b", "b, a"])
def test_deallocate_two_arrays(tmp_path, guard, objects):
    statement = f"deallocate({objects})"
    host = extract_host_code(
        prepare_step(tmp_path, guard + statement, update_b=True)
    )
    for array in ("a", "b"):
        check_access_before(host, statement, array, release)


@pytest.mark.parametrize("array", ["a", "obj%c"])
@pytest.mark.parametrize("arguments", ["b, {x}", "b, to={x}", "to={x}, from=b"])
@pytest.mark.parametrize("conditional", [True, False])
def test_move_preserves_source(tmp_path, array, arguments, conditional):
    guard = f"if ({array}(1) > 3) " if conditional else ""
    statement = f"call move_alloc({arguments.format(x=array)})"
    host = extract_host_code(
        prepare_step(tmp_path, guard + statement, array=array, update_b=True)
    )
    check_access_before(host, statement, array, release)
    assert "resident%held(b)" not in host
    assert release("b") not in host


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
def test_called_replacement_gets_access_in_callee(
    tmp_path, array, action, access
):
    drop = write_drop(f"if ({array}(1) > 3) {action}")
    host = extract_host_code(
        prepare_step(tmp_path, "call drop()", array=array, routines=drop)
    )
    body = host.split("subroutinedrop()")[1]
    assert (
        body.index(observe(array))
        < body.index(f"if({array}(1)>3)")
        < body.index(access(array))
    )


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
        AssignmentInput("other"),
        AssignmentInput("holder(b * size(obj%c))"),
        AssignmentInput("holder(obj%c * 2)"),
        AssignmentInput("holder([(1d0,j=1,int(obj%c(1)))])"),
        AssignmentInput(rhs="holder([(1d0,j=1,getsize())])", routines=GET_SIZE),
        AssignmentInput("holder([(1d0,j=1,n,int(obj%c(1)))])"),
        AssignmentInput("holder(c=obj%c * 2)"),
        AssignmentInput(rhs="scaled(obj)", routines=SCALE),
        AssignmentInput(rhs="scaled(from=obj)", routines=SCALE),
        AssignmentInput("obj"),
        AssignmentInput(rhs="made()", routines=MAKE_FROM_MODULE_OBJECT),
        AssignmentInput(
            rhs="scaled(ptr)", routines=SCALE_POINTER, setup="call link()"
        ),
    ],
)
@pytest.mark.parametrize("conditional", [False, True])
def test_object_assignment_takes_array(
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
    ("statement", "access"),
    [
        ("out%in = other", take),
        ("out%in = scaled(out%in)", take),
        ("other = out%in", observe),
        ("out = outer_t(other)", take),
        ("out = outer_t(out%in)", take),
    ],
)
def test_nested_object_access(tmp_path, statement, access):
    host = extract_host_code(
        prepare_step(tmp_path, statement, array="out%in%c", routines=SCALE)
    )
    check_access_before(host, statement, "out%in%c", access)


def test_read_into_nested_object_brings_every_value_back(tmp_path):
    statement = "read(10, *) out%in"
    host = extract_host_code(
        prepare_step(
            tmp_path, statement, array="out%in%c", component=CONSTANT_SIZE
        )
    )
    assert host.index("callresident%publish()") < host.index(
        statement.replace(" ", "")
    )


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
        host.index(take("out%in%c"))
        < host.index("out%in=other")
        < host.index("fort_device_run(")
    )


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
@pytest.mark.parametrize("conditional", [True, False])
def test_called_replacement_gets_access_before_loop(
    tmp_path, array, action, access, conditional
):
    statement = dedent("""\
        do i = 1, n
          b(i) = i
          if (i == n) call drop()
        end do""")
    guard = f"if ({array}(1) > 3) " if conditional else ""
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array=array,
            routines=write_drop(guard + action),
        )
    )
    before_loop = take(array) if access == take else "resident%end_epoch"
    assert host.index(before_loop) < host.index("doi=1,n")
    assert release(array) not in host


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
    """The right operand, its dummy and the term added."""

    rhs: str
    dtype: str
    value: str


class AssignmentTarget(NamedTuple):
    """The object and the arrow of its type-bound generic, if any."""

    target: str
    binding_arrow: str | None = None


@pytest.mark.parametrize(
    "case",
    [
        Assignment("other", "type(holder)", "r%c"),
        Assignment("other", "class(holder)", "r%c"),
        Assignment("other", "class(*)", "1"),
        Assignment("merge(other, other, n > 0)", "type(holder)", "r%c"),
        Assignment("ext", "class(holder)", "r%c"),
        Assignment("3", "integer", "r"),
        Assignment("int(b(1))", "integer", "r"),
        Assignment("size(b)", "integer", "r"),
        Assignment("shape(b)", "integer, dimension(:)", "r(1)"),
        Assignment("sum([1, 2])", "integer", "r"),
        Assignment("sum([1, 2]) + 1", "integer", "r"),
        Assignment("-int(b(1))", "integer", "r"),
        Assignment("merge(1, 2, n > 0)", "integer", "r"),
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
    check_access_in_add_to(host, take("l%c"), case.value)


@pytest.mark.parametrize("rhs", ["[other]", "make([1, 2])"])
@pytest.mark.parametrize("explicit_call", [False, True])
def test_values_come_back_before_callee_that_reads_elements(
    tmp_path, rhs, explicit_call
):
    statement = write_assignment("obj", rhs, explicit_call)
    routines = dedent(f"""\
        {write_add_to("type(holder)", "type(holder), dimension(:)", "r(1)%c")}
        elemental function make(k) result(res)
          integer, intent(in) :: k
          type(holder) :: res
          res%c = [real(k, 8)]
        end function""")
    host = extract_host_code(
        prepare_step(
            tmp_path,
            statement,
            array="obj%c",
            extra=write_assignment_interface("add_to"),
            routines=routines,
        )
    )
    caller, callee = split_add_to(host)
    assert caller.index("callresident%publish()") < caller.index(
        statement.replace(" ", "")
    )
    assert "resident%" not in callee.partition("endsubroutine")[0]


@pytest.mark.parametrize(
    "rhs", ["other", "(other)", "holder(b)", "scaled(obj)"]
)
def test_unrelated_defined_assignment_keeps_intrinsic_replacement(
    tmp_path, rhs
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
    check_access_before(host, f"obj = {rhs}", "obj%c", take)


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
    check_access_before(host, "obj=other", "obj%c", take)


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
        check_access_before(caller, f"obj={rhs}", "obj%c", take)


class ParentAccess(NamedTuple):
    """The parent component spelling and expected handover."""

    statement: str
    access: Callable[[str], str]
    name: str


@pytest.mark.parametrize(
    ("statement", "access", "name"),
    [
        ParentAccess(
            statement="ext = extended(ext%holder)",
            access=take,
            name="ext%holder%c",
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
            statement="ext = extended(other)", access=take, name="ext%c"
        ),
        ParentAccess(
            statement="ext%holder = other", access=take, name="ext%holder%c"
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
        ("x%c", "x = made()"),
        ("x%c", "x = {obj}"),
        ("{obj}%c", "{obj} = x"),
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
@pytest.mark.parametrize("guard", ["a(1) > 3", "allocated(a)"])
def test_guard_uses_array_alias(tmp_path, action, guard):
    host = prepare_imported_step(
        tmp_path,
        "use data, only: a, alias => a, b",
        "a",
        f"if ({guard}) {action}",
    )
    before, inside = host.split(")then", 1)
    assert (observe("a") in before) == (guard == "a(1) > 3")
    check_access_before(inside, action, "alias", release)


@pytest.mark.parametrize("imports", ["use data", "use data, only: out, other"])
@pytest.mark.parametrize(
    ("statement", "access"),
    [
        ("out%in = other", take),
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
        AssignmentImport(use="", visibility="", caller_access=take),
        AssignmentImport(
            use="use arithmetic, only: add_to",
            visibility="",
            caller_access=take,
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
            caller_access=take,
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
    caller_access = None if public or not imports else take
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
            owner="obj", array="x%c", statement="x = other", access=take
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
            access=take,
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
        RenamedObject("out", "out%in%c", "x%in = out%in", take),
        RenamedObject("out", "out%in%c", "out%in = other", take),
        RenamedObject("out", "out%in%c", "other = out%in", observe),
        RenamedObject("obj", "obj%c", "x = holder(obj%c * 2)", take),
        RenamedObject("obj", "obj%c", "x = obj", take),
        RenamedObject(
            "out", "out%in%c", "call move_alloc(b, out%in%c)", release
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
    ("target", "caller_access"), [("obj", take), ("ext", None)]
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


def prepare_array_assignment(tmp_path, statement, *, component=ALLOCATABLE):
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
    "rhs",
    [
        "values(:)",
        "values(idx)",
        "values(indices())",
        "combine(idx, sum(idx))",
        "merge(other, other, idx > 0)",
        "values(size(idx))",
        "values(maxloc(idx, dim=1))",
    ],
)
def test_assignment_from_element_brings_every_value_back(tmp_path, rhs):
    statement = f"obj = {rhs}"
    host = prepare_array_assignment(tmp_path, statement)
    caller, _ = split_add_to(host)
    assert caller.index("callresident%publish()") < caller.index(
        statement.replace(" ", "")
    )
    assert release("obj%c") not in host


@pytest.mark.parametrize(("array", "action", "access"), REPLACEMENTS)
def test_condition_reads_through_associate_name(
    tmp_path, array, action, access
):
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
    before, inside = host.split("(1)>3)then")
    assert observe(array) in before or "callresident%publish()" in before
    check_access_before(inside, action, array, access)


class PointerRead(NamedTuple):
    """Declaration of the pointer and the expression that reads it."""

    declaration: str
    rhs: str


@pytest.mark.parametrize(
    ("declaration", "rhs"),
    [
        PointerRead("type(holder) :: ptr", "alias"),
        PointerRead("type(holder) :: ptr", "holder(alias%c)"),
        PointerRead("real(8) :: ptr(:)", "holder(alias)"),
        PointerRead("real(8) :: ptr", "holder(alias)"),
    ],
)
@pytest.mark.parametrize("conditional", [False, True])
def test_read_through_separate_pointer_brings_every_value_back(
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
    assert host.index("callresident%publish()") < host.index(
        f"obj = {rhs}".replace(" ", "")
    )
    assert release("obj%c") not in host
