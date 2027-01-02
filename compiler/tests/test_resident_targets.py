"""TARGET on dummy arrays, across the sources of a resident project."""

import re
import shutil
import subprocess
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.pairwise_support import PairwiseCases
from compiler.tests.resident_application_support import (
    list_resident_modules,
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT


def check_syntax(
    directory, texts, entries=(), *, dependencies=(), compiler=None, flags=()
):
    """Compile the prepared sources with their runtime and Entry interfaces."""
    units = []
    if any("fort_resident_application" in text for text in texts.values()):
        units = list_resident_modules(entries)

    units.extend(dependencies)
    build = directory / "build"
    build.mkdir(parents=True)
    for name, text in texts.items():
        path = build / name
        path.write_text(text)
        units.append(path)
    result = subprocess.run(
        [
            compiler or require_fortran(),
            *flags,
            "-ffree-line-length-none",
            "-fsyntax-only",
            *units,
        ],
        cwd=build,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def prepare_work(
    directory, assignment, external="external :: z", *, prefix="", bind=True
):
    work = dedent("""\
        subroutine work(x)
        integer, intent(in) :: x(3)
        integer :: i
        do i=1,3
          out(i)=x(i)+1
        end do
        end subroutine
        """)
    text = dedent("""\
        module m
        implicit none
        {output}
        {prefix}interface
        subroutine work_i(a)
        integer, intent(in) :: a(3)
        end subroutine
        end interface
        contains
        subroutine choose()
        procedure(work_i), pointer :: p
        {external}
        {assignment}
        end subroutine
        {work}
        end module
        """).format(
        output="integer :: out(3)" if bind else "",
        prefix=prefix,
        external=external,
        assignment=assignment,
        work=work if bind else "",
    )
    return prepare_sources(
        directory, {"m.f90": text}, ("m::work" if bind else "m::choose",)
    )


@pytest.mark.parametrize("prefix", ["", "abstract "])
def test_unbound_interface_accepts_external_routine(tmp_path, prefix):
    _, texts = prepare_work(tmp_path, "p => z", prefix=prefix, bind=False)
    check_syntax(tmp_path, texts)
    assert "target" not in texts["m.f90"].lower()


@pytest.mark.parametrize("target", ["z", "work"])
def test_entry_requires_target_only_on_matching_interface(tmp_path, target):
    project, texts = prepare_work(tmp_path, f"p => {target}")
    text = texts["m.f90"]
    assert "TARGET :: x(3)" in text
    assert "TARGET :: out(3)" in text
    assert ("TARGET :: a(3)" in text) == (target == "work")
    assert "resident%bind_integer32(x," in text
    assert "resident%bind_integer32(out," in text
    check_syntax(tmp_path, texts, project["entries"])


@pytest.mark.parametrize(
    "external", ["external :: z", "procedure() :: z", "call z([1,2,3])"]
)
def test_shared_interface_reports_binding_and_implicit_external(
    tmp_path, external
):
    with pytest.raises(ValueError, match="TARGET") as error:
        prepare_work(tmp_path, "p => work; p => z", external)
    message = str(error.value).lower()
    for detail in (
        "work(x)",
        "work_i(a)",
        "target",
        "p => z",
        "explicit interface",
        "line 13 of",
        "line 15 of",
    ):
        assert detail in message


@pytest.mark.parametrize(
    "declaration",
    [
        "integer, intent(in) :: x(3), y(3)",
        dedent("""\
            integer :: x, y
            dimension :: x(3), y(3)
            intent(in) :: x, y"""),
    ],
)
def test_registration_follows_only_forwarded_dummy(tmp_path, declaration):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine work(x, y)
        {declaration}
        !$fort observe(x)
        end subroutine
        subroutine middle(u,v)
        integer, intent(in) :: u(3), v(3)
        call work(y=u, x=v)
        end subroutine
        end module
        """).format(declaration=declaration)
    caller = dedent("""\
        module client
        use m, only: run => middle
        contains
        subroutine outer(first, second)
        integer, intent(in) :: first(3), second(3)
        call run(first, second(:))
        end subroutine
        end module
        """)
    _, texts = prepare_sources(
        tmp_path, {"m.f90": source, "client.f90": caller}, ("m::work",)
    )
    work = texts["m.f90"]
    assert "resident%bind(x," in work
    assert "TARGET :: x" in work
    assert "TARGET :: v(3)" in work
    assert work.count("TARGET") == 2
    assert "TARGET :: second(3)" in texts["client.f90"]
    assert texts["client.f90"].count("TARGET") == 1
    check_syntax(tmp_path, texts)


WORK = dedent("""\
    subroutine work(x)
    integer, intent(in) :: x(3)
    !$fort observe(x)
    end subroutine""")


CALLBACKS = RESIDENT / "target_callbacks"
API = CALLBACKS / "api.f90"


@pytest.mark.parametrize("external", [False, True])
def test_unprepared_callback_interface_accepts_unbound_routine(
    tmp_path, external
):
    routine = dedent("""\
        subroutine z(x)
        integer, intent(in) :: x(3)
        end subroutine
        """)
    module = dedent("""\
        module m
        use api, only: run => apply
        implicit none
        {body}
        subroutine choose()
        call run(z)
        end subroutine
        end module
        """).format(
        body=dedent("""\
            interface
            {routine}
            end interface
            contains""").format(routine=routine)
        if external
        else dedent("""\
            contains
            {routine}""").format(routine=routine)
    )
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))
    assert "TARGET" not in texts["m.f90"]
    check_syntax(tmp_path, texts, dependencies=[API])


def prepare_client(tmp_path, module):
    """Prepare a client whose work routine must match the API interface."""
    _, texts = prepare_sources(
        tmp_path, {"api.f90": API, "client.f90": module}, ("client::work",)
    )
    assert "TARGET :: a(3)" in texts["api.f90"]
    return texts


def check_client(tmp_path, module):
    """Compile the client with its matching interface and return its source."""
    texts = prepare_client(tmp_path, module)
    check_syntax(tmp_path, texts)
    return texts["client.f90"]


@pytest.mark.parametrize("use", ["call run(cb=work)", "p => work"])
def test_callback_argument_requires_target_through_renamed_import(
    tmp_path, use
):
    module = dedent("""\
        module client
        use api, only: work_i,run => apply
        contains
        subroutine choose()
        procedure(work_i),pointer :: p
        {use}
        end subroutine
        {work}
        end module
        """).format(work=WORK, use=use)
    check_client(tmp_path, module)


def test_deferred_binding_agrees_with_overrides_only_in_its_type_family(
    tmp_path,
):
    folder = RESIDENT / "target_overrides"
    _, texts = prepare_sources(
        tmp_path, [folder / "api.f90", folder / "client.f90"], ("client::work",)
    )
    assert "TARGET :: a(3)" in texts["api.f90"]
    check_syntax(tmp_path, texts)
    assert texts["client.f90"].count("TARGET :: a(3)") == 2


@pytest.mark.parametrize("method", ["send", "go", "mixed"])
def test_deferred_callback_matches_without_visible_override(tmp_path, method):
    module = dedent("""\
        module client
        use api
        type, abstract :: parent
        contains
        procedure(apply_i), deferred, nopass :: send
        procedure, nopass :: quiet
        generic :: go => send
        generic :: mixed => send, quiet
        end type
        abstract interface
        subroutine apply_i(cb)
        import work_i
        procedure(work_i) :: cb
        end subroutine
        end interface
        contains
        {work}
        subroutine quiet(n)
        integer :: n
        end subroutine
        subroutine choose(obj)
        class(parent) :: obj
        call obj%{method}(work)
        end subroutine
        end module
        """).format(work=WORK, method=method)
    check_client(tmp_path, module)


@pytest.mark.parametrize("explicit", [False, True])
def test_unknown_call_keeps_possible_binding_but_c_interface_stays_unchanged(
    tmp_path,
    explicit,
):
    declaration = dedent("""\
        interface
        subroutine unknown(data)
        integer, intent(in) :: data(3)
        end subroutine
        end interface
        """)
    module = dedent("""\
        module m
        interface
        subroutine library(values) bind(c)
        integer, intent(in) :: values(3)
        end subroutine
        end interface
        contains
        subroutine run(x, y, z)
        integer, intent(in) :: x(3), y(3)
        integer, target, intent(in) :: z(3)
        {unknown}
        call unknown(x)
        call library(y)
        end subroutine
        end module
        """).format(unknown=declaration if explicit else "external :: unknown")
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::run",))
    text = texts["m.f90"]
    assert "TARGET :: x(3)" in text
    assert "integer, intent(in) :: values(3)" in text
    assert "INTENT(IN) :: y(3)" in text
    assert "integer, target, intent(in) :: z(3)" in text
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize(
    "imports",
    [
        "use api",
        "use api, only: unknown",
        "use api, only: run => unknown",
        "use api, only: relay",
    ],
)
def test_unprepared_callback_can_forward_dummy_storage(tmp_path, imports):
    name = "run" if "=>" in imports else "unknown"
    bound = "relay" in imports
    module = dedent(f"""\
        module m
        {imports}
        implicit none
        contains
        subroutine choose(x)
        integer,intent(in) :: x(3)
        {"type(relay) :: r" if bound else ""}
        call {"r%send" if bound else name}(work,x)
        end subroutine
        subroutine work(y)
        integer,intent(in),target :: y(3)
        !$fort observe(y)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))
    assert "TARGET :: x(3)" in texts["m.f90"]
    check_syntax(tmp_path, texts, dependencies=[CALLBACKS / "relay.f90"])


@pytest.mark.parametrize("use", ["p => work", "call apply(work)"])
def test_recursive_external_matches_own_interface(tmp_path, use):
    routine = dedent(f"""\
        recursive subroutine work(x)
        use api
        integer,intent(in)::x(3)
        procedure(work_i),pointer::p
        {use}
        if (x(1) > 0) call work(x)
        !$fort observe(x)
        end subroutine
        """)
    _, texts = prepare_sources(
        tmp_path, {"api.f90": API, "work.f90": routine}, ("work",)
    )
    assert "TARGET :: a(3)" in texts["api.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("position", ["before", "after"])
@pytest.mark.parametrize("component", [False, True])
def test_statement_function_keeps_pointer_association(
    tmp_path, position, component
):
    declaration = (
        dedent("""\
            type box
            procedure(work_i), pointer, nopass :: p
            end type
            type(box) :: obj""")
        if component
        else "procedure(work_i), pointer :: p"
    )
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose()
        real twice,z
        {before}
        twice(z)=2*z
        {after}
        {pointer} => work
        end subroutine
        end module
        """).format(
        work=WORK,
        pointer="obj%p" if component else "p",
        before=declaration if position == "before" else "",
        after=declaration if position == "after" else "",
    )
    check_client(tmp_path, module)


def test_pointer_initializer_transmits_binding_through_callback_and_call(
    tmp_path,
):
    module = dedent("""\
        module client
        use api, only: contract => work_i
        procedure(contract), pointer :: selected => work
        contains
        {work}
        subroutine run(y)
        integer, intent(in) :: y(3)
        call selected(a=y)
        end subroutine
        end module
        """).format(work=WORK)
    client = check_client(tmp_path, module)
    assert "TARGET :: y(3)" in client


@pytest.mark.parametrize("declaration", [False, True])
def test_external_definition_matches_explicit_interface_by_position(
    tmp_path, declaration
):
    name = "work_i" if declaration else "work"
    module = dedent(f"""\
        module api
        {"abstract " if declaration else ""}interface
        subroutine {name}(a)
        integer, intent(in) :: a(3)
        end subroutine
        end interface
        {"procedure(work_i) :: work" if declaration else ""}
        contains
        subroutine run(y)
        integer, intent(in) :: y(3)
        call work(a=y)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(
        tmp_path, {"api.f90": module, "work.f90": WORK}, ("api::run",)
    )
    assert "TARGET :: x(3)" in texts["work.f90"]
    assert "TARGET :: a(3)" in texts["api.f90"]
    assert "TARGET :: y(3)" in texts["api.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("argument", ["y", "a=y"])
def test_unprepared_interface_can_rename_external_argument(tmp_path, argument):
    dependency = tmp_path / "api.f90"
    dependency.write_text(
        dedent("""\
        module api
        abstract interface
        subroutine work_i(a)
        integer,intent(in),target :: a(3)
        end subroutine
        end interface
        end module
        """)
    )
    module = dedent(f"""\
        module m
        use api, only: work_i
        procedure(work_i) :: work
        contains
        subroutine run(y)
        integer,intent(in)::y(3)
        call work({argument})
        end subroutine
        end module
        """)
    work = dedent("""\
        subroutine work(x)
        integer,intent(in),target :: x(3)
        !$fort observe(x)
        end subroutine
        """)
    _, texts = prepare_sources(
        tmp_path, {"m.f90": module, "work.f90": work}, ("m::run",)
    )
    assert "TARGET :: y(3)" in texts["m.f90"]
    assert "resident%bind(x," in texts["work.f90"]
    check_syntax(tmp_path, texts, dependencies=[dependency])


def test_external_c_interface_cannot_take_required_target(tmp_path):
    with pytest.raises(
        ValueError, match=r"(?i)work\(x\).*TARGET.*outside\(a\).*BIND\(C\)"
    ):
        prepare_sources(
            tmp_path, [RESIDENT / "target_external_c.f90"], ("m::choose",)
        )


@pytest.mark.parametrize(
    "assignment",
    [
        "p%run => work",
        "q => p%run",
        "w%p%run => work",
        "q => w%p%run",
        "w%parent%p%run => work",
        "copied = child(run=work)",
        dedent("""\
            associate (v => p)
            v%run => work
            end associate"""),
        dedent("""\
            associate (v => w%p)
            v%run => work
            end associate"""),
        "p = callbacks(42,work)",
        "p = callbacks(run=work)",
    ],
)
def test_pointer_component_in_block_uses_declared_interface(
    tmp_path, assignment
):
    module = dedent("""\
        module client
        use api
        type :: callbacks
        integer :: field=1
        procedure(work_i), nopass, pointer :: run
        end type
        type :: parent
        type(callbacks) :: p
        end type
        type, extends(parent) :: wrapper
        end type
        type, extends(callbacks) :: child
        end type
        contains
        {work}
        subroutine choose()
        block
          type(callbacks) :: p
          type(wrapper) :: w
          type(child) :: copied
          procedure(work), pointer :: q
          {assignment}
        end block
        end subroutine
        end module
        """).format(work=WORK, assignment=assignment)
    check_client(tmp_path, module)


def test_implicit_call_cannot_follow_bound_external_definition(tmp_path):
    module = dedent("""\
        module m
        contains
        subroutine choose()
        call work([1, 2, 3])
        end subroutine
        end module
        {work}
        """).format(work=WORK)
    with pytest.raises(
        ValueError, match=r"(?i)work\(x\).*TARGET.*explicit interface"
    ):
        prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))


def test_block_pointer_matches_unseen_routine_with_explicit_interface(tmp_path):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose()
        block
          procedure(work_i), pointer :: p
          interface
            subroutine unseen(b)
            integer, intent(in) :: b(3)
            end subroutine
          end interface
          p => work
          p => unseen
        end block
        end subroutine
        end module
        """).format(work=WORK)
    client = check_client(tmp_path, module)
    assert "TARGET :: b(3)" in client


def test_user_binding_named_bind_forwards_only_registered_argument(tmp_path):
    _, texts = prepare_sources(
        tmp_path, [RESIDENT / "target_user_bind.f90"], ("m::work",)
    )
    text = texts["target_user_bind.f90"]
    assert "TARGET :: second(3)" in text
    assert "TARGET :: first" not in text
    assert "TARGET :: two(3)" in text
    assert "TARGET :: one" not in text
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("binding", [None, " => ", "=>"])
def test_generic_call_excludes_incompatible_overload(tmp_path, binding):
    generic = (
        dedent("""\
        interface run
        module procedure work, quiet
        end interface""")
        if binding is None
        else dedent(f"""\
        type :: callbacks
        contains
        procedure, nopass :: one => work
        procedure, nopass :: two => quiet
        generic :: run{binding}one,two
        end type""")
    )
    module = dedent("""\
        module m
        {generic}
        contains
        {work}
        subroutine quiet(y)
        real, intent(in) :: y(3)
        end subroutine
        subroutine choose(first, second)
        integer, intent(in) :: first(3)
        real, intent(in) :: second(3)
        {receiver}
        call {run}(first)
        call {run}(second(:))
        end subroutine
        end module
        """).format(
        work=WORK,
        generic=generic,
        receiver="type(callbacks) :: obj" if binding else "",
        run="obj%run" if binding else "run",
    )
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    text = texts["m.f90"]
    assert "TARGET :: first(3)" in text
    assert "TARGET :: second" not in text
    check_syntax(tmp_path, texts)


def test_implied_do_kind_uses_implicit_statement_scope(tmp_path):
    source = RESIDENT / "target_implicit_kind.f90"
    _, texts = prepare_sources(tmp_path, [source], ("m::work",))
    text = texts[source.name]
    assert "TARGET :: y(3)" in text
    assert "INTENT(IN) :: z(3)" in text
    check_syntax(tmp_path, texts)


def test_component_kind_uses_declaring_scope(tmp_path):
    source = RESIDENT / "target_component_kind.f90"
    _, texts = prepare_sources(tmp_path, [source], ("m::work",))
    text = texts[source.name]
    assert "TARGET :: y(3)" in text
    assert "INTENT(IN) :: z(3)" in text
    assert "TARGET :: a(3)" in text
    assert "INTENT(IN) :: b(3)" in text
    check_syntax(tmp_path, texts)


def test_type_bound_call_excludes_unrelated_binding_with_same_name(tmp_path):
    _, texts = prepare_sources(
        tmp_path, [RESIDENT / "target_unrelated_types.f90"], ("m::work",)
    )
    text = texts["target_unrelated_types.f90"]
    assert text.count("TARGET :: first(3)") == 2
    assert text.count("INTENT(IN) :: second(3)") == 2
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize(
    "declaration",
    [
        dedent("""\
        integer,intent(in)::input(:)
        !$ pointer :: input"""),
        dedent("""\
        !$ integer,pointer :: input
        dimension :: input(:)
        intent(in) :: input"""),
    ],
)
def test_dummy_argument_is_pointer_with_openmp(tmp_path, declaration):
    module = dedent("""\
        module m
        contains
        subroutine work(input)
        {declaration}
        !$fort observe(input)
        end subroutine
        end module
        """).format(declaration=declaration)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    assert "target" not in texts["m.f90"].lower()
    check_syntax(tmp_path, texts, flags=["-fopenmp"])


def test_openmp_target_keeps_module_array_addressable(tmp_path):
    module = dedent("""\
        module m
        implicit none
        type :: point
          real :: value
        end type
        type(point) :: x(3), y(3)
        !$ target :: x
        contains
        subroutine work()
        !$fort observe(x(:)%value)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    check_syntax(tmp_path, texts)
    check_syntax(tmp_path / "openmp", texts, flags=["-fopenmp"])


@pytest.mark.parametrize(
    "attribute",
    [
        "",
        "!$ target :: x",
        "!$ target :: x, y",
        "!$ target :: x; integer :: n",
        "!$ integer :: n; target :: x",
    ],
)
def test_field_registration_keeps_object_array_addressable(tmp_path, attribute):
    module = dedent(f"""\
        module m
        type :: point
          real :: value
        end type
        contains
        subroutine work(x)
        type(point), intent(in) :: x(:)
        type(point) :: y
        {attribute}
        !$fort observe(x(:)%value)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    assert "c_loc(x(" in texts["m.f90"]
    assert texts["m.f90"].lower().count("target :: x") == 1
    check_syntax(tmp_path, texts, flags=["-fopenmp"])


@pytest.mark.parametrize(
    "assignment", ["p => work", "if (.true.) p => work", ""]
)
def test_pointer_without_explicit_interface_reports_conflict(
    tmp_path, assignment
):
    module = dedent("""\
        module m
        contains
        {work}
        subroutine choose()
        procedure(), pointer :: p{initializer}
        {assignment}
        end subroutine
        end module
        """).format(
        work=WORK,
        initializer="" if assignment else " => work",
        assignment=assignment,
    )
    with pytest.raises(
        ValueError, match=r"(?i)work\(x\).*p => work.*explicit interface"
    ):
        prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))


@pytest.mark.parametrize("attribute", ["", ", external"])
def test_implicit_external_function_reports_conflict(tmp_path, attribute):
    source = dedent(f"""\
        module m
        contains
        subroutine choose(y)
        integer, intent(in) :: y(3)
        integer{attribute} :: work
        print *, work(y)
        end subroutine
        end module
        integer function work(x)
        integer, intent(in) :: x(3)
        !$fort observe(x)
        work = sum(x)
        end function
        """)
    with pytest.raises(ValueError, match=r"(?i)work\(x\).*explicit interface"):
        prepare_sources(tmp_path, {"m.f90": source}, ("m::choose",))


@pytest.mark.parametrize("attribute", ["", ", external"])
def test_implicit_call_conflicts_with_unseen_function_interface(
    tmp_path, attribute
):
    module = CALLBACKS / "unseen_function.f90"
    caller = dedent(f"""\
        subroutine caller(y)
        integer, intent(in) :: y(3)
        integer{attribute} :: ext
        print *, ext(y)
        end subroutine
        """)
    check_syntax(tmp_path, {"caller.f90": caller}, dependencies=[module])
    with pytest.raises(
        ValueError,
        match=r"(?i)work\(x\).*ext\(a\).*ext\(y\).*explicit interface",
    ):
        prepare_sources(
            tmp_path,
            {module.name: module, "caller.f90": caller},
            ("m::choose",),
        )


@pytest.mark.parametrize("attribute", ["", ", external"])
def test_function_pointer_requires_explicit_target_interface(
    tmp_path, attribute
):
    source = dedent(f"""\
        module m
        abstract interface
        integer function work_i(a)
        integer,intent(in)::a(3)
        end function
        end interface
        contains
        integer function work(x)
        integer,intent(in)::x(3)
        !$fort observe(x)
        work=sum(x)
        end function
        subroutine choose()
        procedure(work_i),pointer :: p
        integer{attribute} :: z
        integer :: q
        q=z([1,2,3])
        p=>work
        p=>z
        end subroutine
        end module
        """)
    with pytest.raises(
        ValueError,
        match=r"(?i)work\(x\).*work_i\(a\).*p => z.*explicit interface",
    ):
        prepare_sources(tmp_path, {"m.f90": source}, ("m::choose",))


def test_matching_routines_match_their_callback_interfaces(tmp_path):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose()
        procedure(apply), pointer :: p
        p => execute
        call execute(work)
        end subroutine
        subroutine execute(callback)
        interface
        subroutine callback(b)
        integer, intent(in) :: b(3)
        end subroutine
        end interface
        end subroutine
        end module
        """).format(work=WORK)
    client = check_client(tmp_path, module)
    assert "TARGET :: b(3)" in client


# `work` is an Entry over objects that `step` declares.
OWN_OBJECTS = dedent("""\
    module m
    implicit none
    type point
    real(8) :: x = 1
    end type
    type table
    type(point), allocatable :: points(:)
    end type
    contains
    subroutine work(points)
    type(point), intent(inout) :: points(:)
    integer :: i
    do i = 1, size(points)
      points(i)%x = 2 * points(i)%x
    end do
    end subroutine
    {step}
    end module
    """)


@pytest.mark.parametrize(
    "declaration",
    [
        "type(point) :: bound(4), idle(4)",
        "type(point) :: bound, idle\ndimension bound(4), idle(4)",
    ],
)
def test_own_objects_need_target_only_for_their_address(tmp_path, declaration):
    step = dedent(f"""\
        subroutine step()
        {declaration}
        real(8) :: total
        call work(bound)
        total = bound(1)%x + idle(1)%x
        end subroutine
        """)
    project, texts = prepare_sources(
        tmp_path, {"m.f90": OWN_OBJECTS.format(step=step)}, ("m::*",)
    )

    assert re.search(r"TARGET :: bound\b", texts["m.f90"])
    assert not re.search(r"TARGET ::.*idle", texts["m.f90"])
    check_syntax(tmp_path, texts, project["entries"])


# Ways to declare an array of objects that ends with its routine.
ENDING = {
    "result": dedent("""\
        function step() result(bound)
        type(point) :: bound(4)
        call work(bound)
        bound(1)%x = 3
        end function
        """),
    "separate save": dedent("""\
        subroutine step()
        type(point) :: bound(4)
        integer :: calls
        save calls
        call work(bound)
        bound(1)%x = 3
        end subroutine
        """),
}


@pytest.mark.parametrize("step", ENDING.values(), ids=ENDING)
def test_objects_that_end_with_routine_can_be_targets(tmp_path, step):
    text = OWN_OBJECTS.format(step=step)
    project, texts = prepare_sources(tmp_path, {"m.f90": text}, ("m::*",))

    # The domain forgets them before their storage ends.
    _, _, after = texts["m.f90"].partition("bound(1)%x = 3")
    assert "host_objects(.true." in after
    assert "c_loc(bound)" in after
    assert re.search(r"TARGET ::.*bound", texts["m.f90"])
    check_syntax(tmp_path, texts, project["entries"])


def test_list_of_objects_needs_no_target(tmp_path):
    step = dedent("""\
        subroutine step()
        type(table) :: bound(4)
        allocate(bound(1)%points(4))
        call work(bound(1)%points)
        bound(1)%points(1)%x = 3
        end subroutine
        """)
    _, texts = prepare_sources(
        tmp_path, {"m.f90": OWN_OBJECTS.format(step=step)}, ("m::*",)
    )
    _, _, after = texts["m.f90"].partition("call work(bound(1)%points)")
    before, _, ending = after.partition("bound(1)%points(1)%x = 3")
    assert "resident%publish()" in before
    assert "resident%publish()" in ending
    assert not re.search(r"TARGET ::.*bound", texts["m.f90"])


def test_address_of_pointer_component_does_not_bind_parent_array(tmp_path):
    project = RESIDENT / "target_address"
    _, texts = prepare_sources(tmp_path, [project / "m.f90"], ("m::idle",))
    assert "TARGET :: x" not in texts["m.f90"]
    check_syntax(tmp_path, texts, dependencies=[project / "api.f90"])


@pytest.mark.parametrize(
    "member", ["integer, pointer :: values(:)", "integer :: values(3)"]
)
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("selection", ["values", "parent%values"])
def test_forwarded_component_requires_parent_only_for_its_own_storage(
    tmp_path, member, alias, selection
):
    module = dedent("""\
        module m
        type :: parent
        {member}
        end type
        type, extends(parent) :: record
        end type
        contains
        {work}
        subroutine forward(records)
        type(record),intent(in) :: records(:)
        {call}
        end subroutine
        end module
        """).format(
        member=member,
        work=WORK,
        call=dedent(f"""\
            associate (items => records(1)%{selection})
            call work(items)
            end associate""")
        if alias
        else f"call work(records(1)%{selection})",
    )
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    text = texts["m.f90"]
    assert "TARGET :: x(3)" in text
    assert ("TARGET :: records(:)" in text) == ("pointer" not in member)
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("pointer", [True, False])
def test_forwarded_component_uses_host_type(tmp_path, pointer):
    field = "integer :: values(3)"
    link = "integer, pointer :: values(:)"
    module = dedent("""\
        module m
        contains
        {work}
        subroutine host(records)
        type :: record
        {member}
        end type
        type(record), intent(in) :: records(:)
        contains
        subroutine forward()
        type :: record
        {shadow}
        end type
        call work(records(1)%values)
        end subroutine
        end subroutine
        end module
        """).format(
        work=WORK,
        member=link if pointer else field,
        shadow=field if pointer else link,
    )
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    assert ("TARGET :: records(:)" in texts["m.f90"]) == (not pointer)
    check_syntax(tmp_path, texts)


class AssignmentCase(NamedTuple):
    store: str
    load: str


@pytest.mark.parametrize(
    ("store", "load"),
    [
        AssignmentCase("obj = x", "y = obj"),
        AssignmentCase("call obj%store(x)", "call obj%load(y)"),
    ],
)
def test_assignment_forwards_to_unseen_binding(tmp_path, store, load):
    module = dedent("""\
        module m
        type :: t
        contains
        procedure :: store
        procedure, pass(rhs) :: load
        generic :: assignment(=)=>store,load
        end type
        interface
        subroutine store(lhs,rhs)
        import :: t
        class(t), intent(out) :: lhs
        integer, target, intent(in) :: rhs(3)
        end subroutine
        subroutine load(lhs,rhs)
        import :: t
        integer, target, intent(out) :: lhs(3)
        class(t), intent(in) :: rhs
        end subroutine
        end interface
        contains
        subroutine idle()
        end subroutine
        subroutine choose(x,y,z,mask)
        integer, intent(in) :: x(3)
        integer, intent(out) :: y(3),z(3)
        logical, intent(in) :: mask(3,3)
        type(t) :: obj
        {store}
        {load}
        z = count(mask,dim=1)
        end subroutine
        end module
        """).format(store=store, load=load)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::idle",))
    text = texts["m.f90"]
    assert "TARGET :: x(3)" in text
    assert "TARGET :: y(3)" in text
    assert "INTENT(OUT) :: z(3)" in text
    check_syntax(tmp_path, texts)


def test_defined_operations_forward_arrays_by_position(tmp_path):
    _, texts = prepare_sources(
        tmp_path, [RESIDENT / "target_operations.f90"], ("m::choose",)
    )
    assert "TARGET :: y(3), z(3), w(3)" in texts["target_operations.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("attribute", ["", ", pointer"])
def test_pointer_interface_follows_procedure_declaration(tmp_path, attribute):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose()
        procedure(work_i){attribute} :: ext
        procedure(ext), pointer :: p
        p => work
        end subroutine
        end module
        """).format(work=WORK, attribute=attribute)
    check_client(tmp_path, module)


@pytest.mark.parametrize(
    "assignment", ["obj%p => work", "obj = callbacks(work)", "q => obj%p"]
)
def test_implicit_pointer_component_reports_conflict(tmp_path, assignment):
    module = dedent("""\
        module m
        type :: callbacks
        procedure(), nopass, pointer :: p
        end type
        contains
        {work}
        subroutine choose()
        type(callbacks) :: obj
        procedure(work), pointer :: q
        {assignment}
        end subroutine
        end module
        """).format(work=WORK, assignment=assignment)
    with pytest.raises(ValueError, match=r"(?i)work\(x\).*explicit interface"):
        prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))


class FactoryCase(NamedTuple):
    use: str
    generic: bool


@pytest.mark.parametrize(
    ("use", "generic"),
    [
        FactoryCase("p => factory()", generic=False),
        FactoryCase("call apply(factory())", generic=False),
        # GNU Fortran 15 crashes on call apply(factory()) for a generic.
        FactoryCase("p => factory()", generic=True),
    ],
)
def test_function_result_matches_callback_interface(tmp_path, use, generic):
    module = dedent("""\
        module client
        use api
        {interface}
        contains
        {work}
        function {specific}() result(ptr)
        procedure(work), pointer :: ptr
        ptr => work
        end function
        subroutine choose()
        procedure(work_i), pointer :: p
        {use}
        end subroutine
        end module
        """).format(
        work=WORK,
        use=use,
        specific="build" if generic else "factory",
        interface=dedent("""\
            interface factory
            module procedure build
            end interface""")
        if generic
        else "",
    )
    check_client(tmp_path, module)


def test_bound_external_requires_explicit_interface_at_assignment(tmp_path):
    module = dedent("""\
        module client
        use api
        contains
        subroutine choose()
        procedure(work_i), pointer :: p
        external :: work
        p => work
        end subroutine
        end module
        """)
    with pytest.raises(
        ValueError, match=r"(?i)work\(x\).*p => work.*explicit interface"
    ):
        prepare_sources(
            tmp_path,
            {"api.f90": API, "client.f90": module, "work.f90": WORK},
            ("client::choose",),
        )


@pytest.mark.parametrize(
    "arguments",
    [
        "1,2,work",
        "run=work",
        "parent(1,2),work",
        "base,work",
        "parent=base, run=work",
        "bases(1),work",
        "make_base(),work",
    ],
)
def test_constructor_accepts_parent_or_individual_components(
    tmp_path, arguments
):
    module = dedent("""\
        module roots
        type :: root
        integer :: i=1,j=2
        end type
        end module
        module client
        use api
        use roots, only: parent => root
        type, extends(parent) :: child
        procedure(work_i), nopass, pointer :: run
        end type
        contains
        {work}
        subroutine choose()
        type(parent) :: base, bases(2)
        type(child) :: obj
        obj = child({arguments})
        end subroutine
        function make_base()
        type(parent) :: make_base
        make_base = parent(1,2)
        end function
        end module
        """).format(work=WORK, arguments=arguments)
    check_client(tmp_path, module)


@pytest.mark.parametrize("initializer_first", [False, True])
def test_initial_target_resolves_declarations_in_either_order(
    tmp_path, initializer_first
):
    declarations = [
        "procedure(work_j) :: ext",
        "procedure(work_i), pointer :: p => ext",
    ]
    if initializer_first:
        declarations.reverse()
    module = dedent("""\
        module client
        use api
        abstract interface
        subroutine work_j(b)
        integer, intent(in) :: b(3)
        end subroutine
        end interface
        {first}
        {second}
        contains
        {work}
        subroutine choose()
        p => work
        end subroutine
        end module
        """).format(work=WORK, first=declarations[0], second=declarations[1])
    client = check_client(tmp_path, module)
    assert "TARGET :: b(3)" in client


def test_unknown_callback_can_bind_explicit_target(tmp_path):
    module = dedent("""\
        module m
        contains
        subroutine choose(cb,y,z)
        interface
        subroutine cb(v,w)
        integer, intent(in) :: v(3),w(3)
        target :: v
        end subroutine
        end interface
        integer, intent(in) :: y(3),z(3)
        call cb(y,z)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))
    assert "TARGET :: y(3)" in texts["m.f90"]
    assert "TARGET :: z" not in texts["m.f90"]
    check_syntax(tmp_path, texts)


def test_generic_call_matches_callback_of_unseen_specific(tmp_path):
    module = dedent("""\
        module client
        use api
        interface execute
        subroutine run_external(cb)
        import work_i
        procedure(work_i) :: cb
        end subroutine
        end interface
        contains
        {work}
        subroutine choose()
        call execute(work)
        end subroutine
        end module
        """).format(work=WORK)
    check_client(tmp_path, module)


def test_unseen_external_interfaces_agree_across_scopes(tmp_path):
    _, texts = prepare_sources(
        tmp_path,
        [CALLBACKS / "api.f90", CALLBACKS / "unseen.f90"],
        ("client::work",),
    )
    check_syntax(tmp_path, texts)
    client = texts["unseen.f90"]
    assert "TARGET :: y(3)" in client
    assert "TARGET :: z(3)" in client


class OverloadCase(NamedTuple):
    flag: str
    dummies: str
    declaration: str
    selected: str = "integer"


OVERLOADS = (
    OverloadCase("item", "flag", "type(beta) :: flag", "type(alpha)"),
    OverloadCase("1", "flag", "real, target :: flag"),
    OverloadCase("1", "flag", "real :: flag; target :: flag"),
    OverloadCase("inline_target", "flag", "real :: flag"),
    OverloadCase("separate_target", "flag", "real :: flag"),
    OverloadCase(
        "target_array", "flag", "integer :: flag", "integer, dimension(1)"
    ),
    OverloadCase("1", "flag", "integer :: flag; target :: flag(1)"),
    OverloadCase("item", "flag", "class(beta) :: flag", "type(alpha)"),
    OverloadCase("child", "flag", "class(beta) :: flag", "class(alpha)"),
    OverloadCase(
        "buffer", "flag", "real, pointer :: flag", "real, allocatable"
    ),
    OverloadCase("ptr", "flag", "real, allocatable :: flag", "real, pointer"),
    OverloadCase(
        "other_buffer",
        "flag",
        "real :: flag; pointer :: flag",
        "real, allocatable",
    ),
    OverloadCase(
        "other_ptr",
        "flag",
        "real :: flag; allocatable :: flag",
        "real, pointer",
    ),
    OverloadCase("(item)", "flag", "type(beta) :: flag", "type(alpha)"),
    OverloadCase("items(1)", "flag", "type(beta) :: flag", "type(alpha)"),
    OverloadCase("box%part", "flag", "type(beta) :: flag", "type(alpha)"),
    OverloadCase("1", "flag", "real :: flag"),
    OverloadCase("real(c)", "flag", "real(4) :: flag", "real(8)"),
    OverloadCase("real(kind=8,a=n)", "flag", "real(4) :: flag", "real(8)"),
    OverloadCase("real(c,4)", "flag", "real(8) :: flag", "real(4)"),
    OverloadCase("int(kind=8,a=1)", "flag", "integer(4) :: flag", "integer(8)"),
    OverloadCase("int(1,8)", "flag", "integer(4) :: flag", "integer(8)"),
    OverloadCase("int(kind=4,a=1)", "flag", "integer(8) :: flag"),
    OverloadCase(
        "logical(kind=8,l=.true.)", "flag", "logical(4) :: flag", "logical(8)"
    ),
    OverloadCase("(1d0,2d0)", "flag", "complex(4) :: flag", "complex(8)"),
    OverloadCase("(1.,2.)", "flag", "complex(8) :: flag", "complex(4)"),
    OverloadCase("(1,-2._8)", "flag", "complex(4) :: flag", "complex(8)"),
    OverloadCase("1+2_8", "flag", "real :: flag", "integer(8)"),
    OverloadCase("1+2.0", "flag", "integer :: flag", "real"),
    OverloadCase("size(v)", "flag", "real :: flag"),
    OverloadCase("1**2_8", "flag", "integer(4) :: flag", "integer(8)"),
    OverloadCase("len(ch,kind=4)", "flag", "integer(8) :: flag"),
    OverloadCase("kind(v)", "flag", "integer(8) :: flag"),
    OverloadCase(
        "storage_size(v,8)", "flag", "integer(4) :: flag", "integer(8)"
    ),
    OverloadCase("1==2", "flag", "logical(8) :: flag", "logical(4)"),
    OverloadCase(
        "is_contiguous(v)", "flag", "logical(8) :: flag", "logical(4)"
    ),
    OverloadCase("all(v==1)", "flag", "logical(8) :: flag", "logical(4)"),
    OverloadCase("any(mask)", "flag", "logical(4) :: flag", "logical(8)"),
    OverloadCase(
        "int(sum(matrix,1),kind=8)",
        "flag",
        "integer(4) :: flag(:)",
        "integer(8),dimension(:)",
    ),
    OverloadCase(
        "parity(logical(btest(v,0),kind=8))",
        "flag",
        "logical(4) :: flag",
        "logical(8)",
    ),
    OverloadCase(
        "parity([.true._8])", "flag", "logical(4) :: flag", "logical(8)"
    ),
    OverloadCase(
        "parity([logical(8):: .true.])",
        "flag",
        "logical(4) :: flag",
        "logical(8)",
    ),
    OverloadCase(
        "parity([(mask(i),i=1,1)])", "flag", "logical(4) :: flag", "logical(8)"
    ),
    OverloadCase(
        "parity([(.true._8,i=1,1)])", "flag", "logical(4) :: flag", "logical(8)"
    ),
    OverloadCase(
        "parity([(.not.(mask(i)),i=1,1)])",
        "flag",
        "logical(4) :: flag",
        "logical(8)",
    ),
    OverloadCase(
        "parity([(boxes(i+0)%flag,i=1,1)])",
        "flag",
        "logical(4) :: flag",
        "logical(8)",
    ),
    OverloadCase(
        "parity([(i>1,i=1,3)])", "flag", "logical(8) :: flag", "logical(4)"
    ),
    OverloadCase(
        "parity([(mask(i).and.i==1,i=1,1)])",
        "flag",
        "logical(4) :: flag",
        "logical(8)",
    ),
    OverloadCase(
        "[(i,i=1,3)]",
        "flag",
        "integer(8) :: flag(:)",
        "integer(4),dimension(:)",
    ),
    OverloadCase(
        "[(i8,i8=1,3)]",
        "flag",
        "integer(4) :: flag(:)",
        "integer(8),dimension(:)",
    ),
    *(
        OverloadCase(
            f"parity({expression})", "flag", "logical(4) :: flag", "logical(8)"
        )
        for expression in (
            "reshape(mask,[1,1])",
            "reshape(mask,[(1,i=1,2)])",
            ".not.reshape(mask,[(1,i=1,2)])",
            "all(reshape(mask,[(1,i=1,2)]),dim=1)",
            "[mask(j)]",
            "mask(reshape([1],[(1,i=1,1)]))",
            "reshape(mask,[(1,i=1,2)]).and.mask(1)",
            "reshape(mask,matrix(:,1))",
            "pack(mask,.true.)",
            "spread(source=mask,dim=1,ncopies=1)",
            "merge(mask,mask,.true.)",
        )
    ),
    OverloadCase(
        "parity(matmul(reshape(mask,[1,1]),mask))",
        "flag",
        "logical(8) :: flag",
        "logical(4)",
    ),
    OverloadCase(
        "dot_product(mask,mask)", "flag", "logical(4) :: flag", "logical(8)"
    ),
    OverloadCase(
        "parity(btest(v,0))", "flag", "logical(8) :: flag", "logical(4)"
    ),
    OverloadCase("[1,2]", "flag", "integer :: flag", "integer,dimension(:)"),
    OverloadCase(
        "int([1,2])", "flag", "integer :: flag", "integer,dimension(:)"
    ),
    OverloadCase("sum(matrix,parity(mask))+1", "flag", "integer :: flag(:)"),
    OverloadCase("v(count(v==1,dim=1))", "flag", "integer :: flag(3)"),
    OverloadCase(
        "v(count(matrix==1,dim=1))",
        "flag",
        "integer :: flag",
        "integer,dimension(:)",
    ),
    OverloadCase("sum(matrix,parity(mask))", "flag", "integer :: flag(:)"),
    OverloadCase(
        "count(abs(matrix)>0,dim=1,kind=8)",
        "flag",
        "integer(4) :: flag(:)",
        "integer(8),dimension(:)",
    ),
    OverloadCase("count([.true.],dim=1)", "flag", "integer :: flag(3)"),
    OverloadCase("parity(mask)", "flag", "logical(4) :: flag", "logical(8)"),
    OverloadCase("count(v==1,kind=4)", "flag", "integer(8) :: flag"),
    OverloadCase("count(v==1,dim=1,kind=4)", "flag", "integer(8) :: flag"),
    OverloadCase("count(v==1,1,4)", "flag", "integer(8) :: flag"),
    OverloadCase(
        "count(matrix==1,1)", "flag", "integer :: flag", "integer,dimension(:)"
    ),
    OverloadCase("any(mask,1)", "flag", "logical(4) :: flag", "logical(8)"),
    OverloadCase("1+2", "flag", "real :: flag"),
    OverloadCase("int(1.)", "flag", "real :: flag"),
    OverloadCase(
        "ch", "flag", "character(kind=4) :: flag", "character(kind=1)"
    ),
    OverloadCase(
        "'a'", "flag", "character(kind=4) :: flag", "character(kind=1)"
    ),
    OverloadCase("1", "flag", "integer*8 :: flag"),
    OverloadCase("1", "flag", "real*8 :: flag"),
    OverloadCase("1", "flag", "character(*) :: flag"),
    OverloadCase(
        "1",
        "flag,extra",
        dedent("""\
            integer :: flag
            procedure(quiet_i) :: extra"""),
    ),
    OverloadCase(
        "1",
        "flag,extra",
        dedent("""\
            integer :: flag
            external :: extra"""),
    ),
    OverloadCase("v(1)", "flag", "real :: flag"),
    OverloadCase("1_4", "flag", "integer(8) :: flag"),
    OverloadCase("1", "flag", "integer(kind(1_8)) :: flag"),
    OverloadCase("1", "flag", "integer(int64) :: flag"),
    OverloadCase("n", "flag", "integer(8) :: flag"),
    OverloadCase("-1", "flag", "integer :: flag(3)"),
    OverloadCase("v(1)", "flag", "integer :: flag(3)"),
    OverloadCase("1", "flag,extra", "integer :: flag,extra"),
)


class CallbackCall(NamedTuple):
    overload: OverloadCase
    external: bool
    keyword: bool


CALLBACK_CALLS = PairwiseCases(
    valid=(
        CallbackCall(case, external, keyword)
        for case in OVERLOADS
        for external in (False, True)
        for keyword in (False, True)
    ),
    defaults=(
        CallbackCall(case, external, keyword=external != bool(index % 2))
        for index, case in enumerate(OVERLOADS)
        for external in (False, True)
    ),
    exhaustive_env="FTC_TEST_ALL_TARGET_CALLBACKS",
)


def test_generic_callback_calls_cover_pairs():
    CALLBACK_CALLS.assert_coverage(
        required=[
            CallbackCall(
                OverloadCase(
                    "item", "flag", "type(beta) :: flag", "type(alpha)"
                ),
                external=False,
                keyword=False,
            )
        ]
    )


@pytest.mark.parametrize(
    ("overload", "external", "keyword"), CALLBACK_CALLS.select()
)
def test_generic_callback_excludes_known_argument_mismatch(
    tmp_path, overload, external, keyword
):
    flag, dummies, declaration, selected = overload
    other = dedent("""\
        subroutine apply_other(cb,{dummies})
        {imports}
        procedure(quiet_i) :: cb
        {declaration}
        end subroutine""").format(
        dummies=dummies,
        imports="import quiet_i,beta,int64" if external else "",
        declaration=declaration,
    )
    module = dedent("""\
        module client
        use api, only: work_i
        use iso_fortran_env, only: int64
        type :: alpha
        end type
        type :: beta
        end type
        type, extends(alpha) :: extension
        end type
        type :: wrapper
        type(alpha) :: part
        logical(8) :: flag
        end type
        abstract interface
        subroutine quiet_i(b)
        integer, intent(in) :: b(3)
        end subroutine
        end interface
        interface apply
        module procedure apply_int
        {specific}
        end interface
        contains
        {work}
        subroutine apply_int(cb,flag)
        procedure(work_i) :: cb
        {selected} :: flag
        end subroutine
        {implementation}
        subroutine choose(n)
        type(alpha) :: item,items(1)
        type(extension) :: child
        integer, target :: inline_target
        integer :: separate_target,target_array
        target :: separate_target, target_array(1)
        real, allocatable :: buffer
        real, pointer :: ptr
        real :: other_buffer, other_ptr
        allocatable :: other_buffer
        pointer :: other_ptr
        type(wrapper) :: box,boxes(1)
        integer(8) :: i8
        complex(8) :: c
        logical(8) :: mask(1)
        integer :: matrix(1,1)
        character(kind=1) :: ch
        integer :: n, v(1)
        procedure(quiet_i),pointer :: p
        external :: z
        p => z
        call apply(work,{flag})
        end subroutine
        end module
        """).format(
        work=WORK,
        flag=f"flag={flag}" if keyword else flag,
        selected=selected,
        specific=other if external else "module procedure apply_other",
        implementation="" if external else other,
    )
    client = check_client(tmp_path, module)
    assert "TARGET :: b(3)" not in client


def test_generic_c_overload_excludes_incompatible_source_routine(tmp_path):
    module = dedent("""\
        module m
        interface run
        module procedure work
        subroutine quiet(y) bind(c)
        real, intent(in) :: y(3)
        end subroutine
        end interface
        contains
        {work}
        subroutine choose(second)
        real, intent(in) :: second(3)
        call run(second)
        end subroutine
        end module
        """).format(work=WORK)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    assert "TARGET :: second" not in texts["m.f90"]
    check_syntax(tmp_path, texts)


class LabelCase(NamedTuple):
    label: str
    alias: str
    matches: bool


@pytest.mark.parametrize(
    ("label", "alias", "matches"),
    [
        LabelCase("'lib'", "'lib'", matches=True),
        LabelCase("1_'lib'", "'lib'", matches=True),
        LabelCase("c_char_'lib'", "'lib'", matches=True),
        LabelCase("local_name", "'lib'", matches=True),
        LabelCase("short_name", "'lib'", matches=True),
        LabelCase("explicit_kind", "'lib'", matches=True),
        LabelCase("truncated", "'lib'", matches=True),
        LabelCase("achar(108)//'ib'", "'lib'", matches=True),
        LabelCase("'lib'", "char(i=108)//'ib'", matches=True),
        LabelCase("repeat('lib',1)", "'lib'", matches=True),
        LabelCase("'lib'", "repeat('lib',1)", matches=True),
        LabelCase("separate_name", "'lib'", matches=True),
        LabelCase("named_length", "'lib'", matches=True),
        LabelCase("adjustl('lib')", "'lib'", matches=True),
        LabelCase("'lib'", "trim('other ')", matches=False),
        LabelCase("trim('lib ')", "'other'", matches=False),
        LabelCase("'l'//'ib'", "'lib'", matches=True),
        LabelCase("local_name", "'other'", matches=False),
        LabelCase("local_name", "'oth'//'er'", matches=False),
    ],
)
def test_c_implementation_must_match_pointer_interface(
    tmp_path, label, alias, matches
):
    module = dedent(f"""\
        module m
        use iso_c_binding, only: c_char
        character(*), parameter :: local_name='lib'
        character(3), parameter :: short_name='library'
        character(kind=1,len=3),parameter :: explicit_kind='library'
        character(4), parameter :: truncated=' library'
        integer, parameter :: n=3
        character(n),parameter :: named_length='lib'
        character(3) :: separate_name
        parameter(separate_name='lib')
        interface
        subroutine alias(a) bind(c, name={alias})
        integer, intent(in) :: a(3)
        end subroutine
        end interface
        contains
        subroutine work(x) bind(c, name={label})
        character(*), parameter :: local_name='shadow'
        integer, intent(in) :: x(3)
        !$fort observe(x)
        end subroutine
        subroutine choose()
        procedure(alias), pointer :: p
        p => work
        end subroutine
        end module
        """)
    if not matches:
        with pytest.raises(
            ValueError, match=r"(?i)work\(x\).*alias\(a\).*BIND\(C\)"
        ):
            prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))
        return
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))
    assert "TARGET :: a(3)" in texts["m.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_generic_call_accepts_separate_dimension_and_optional_callback(
    tmp_path, optional, split
):
    module = dedent(f"""\
        module client
        use api
        interface run
        module procedure work,other
        end interface
        contains
        subroutine work(x{",cb" if optional else ""})
        integer, intent(in) :: x
        {"real twice,z" if split else ""}
        {"twice(z)=2*z" if split else ""}
        dimension :: x(3)
        {"procedure(work_i), optional :: cb" if optional else ""}
        !$fort observe(x)
        end subroutine
        subroutine other(zz)
        real, intent(in) :: zz(3)
        end subroutine
        subroutine choose(y)
        integer, intent(in) :: y(3)
        call run(y)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(
        tmp_path,
        {"api.f90": API, "client.f90": module},
        ("client::choose" if split else "client::work",),
    )
    assert "TARGET :: y(3)" in texts["client.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize(
    "declaration",
    [
        "procedure(work_i), pointer :: p",
        dedent("""\
        procedure(work_i) :: p
        pointer :: p"""),
        dedent("""\
        interface
        subroutine p(a)
        integer,intent(in)::a(3)
        end subroutine
        end interface
        pointer :: p"""),
    ],
)
def test_local_pointer_does_not_describe_same_named_external(
    tmp_path, declaration
):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose()
        {declaration}
        p => work
        end subroutine
        subroutine other()
        interface
        subroutine p(q)
        integer,intent(in)::q(3)
        end subroutine
        end interface
        procedure(p),pointer :: unused
        external :: z
        unused => z
        end subroutine
        end module
        """).format(work=WORK, declaration=declaration)
    _, texts = prepare_sources(
        tmp_path, {"api.f90": API, "client.f90": module}, ("client::work",)
    )
    assert "TARGET :: q" not in texts["client.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize("attribute", ["", ", pointer"])
def test_callback_using_module_routine_can_retain_target(tmp_path, attribute):
    module = dedent(f"""\
        module m
        contains
        subroutine quiet(x)
        integer,intent(in),target :: x(3)
        end subroutine
        subroutine choose(cb,y,z)
        procedure(quiet){attribute} :: cb
        integer,intent(in) :: y(3),z(3)
        call cb(y)
        call quiet(z)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::choose",))
    text = texts["m.f90"]
    assert "TARGET :: y(3)" in text
    assert "TARGET :: z" not in text
    check_syntax(tmp_path, texts)


def test_known_idle_binding_does_not_require_targets(tmp_path):
    _, texts = prepare_sources(
        tmp_path, [RESIDENT / "target_idle.f90"], ("m::choose",)
    )
    assert texts["target_idle.f90"].lower().count("target") == 1
    check_syntax(tmp_path, texts)


def test_implicit_call_cannot_follow_bound_interface_in_another_scope(tmp_path):
    caller = dedent("""\
        subroutine caller(y)
        integer :: y(3)
        external :: ext
        call ext(y)
        end subroutine
        """)
    with pytest.raises(
        ValueError, match=r"(?i)work\(x\).*ext\([yz]\).*explicit interface"
    ):
        prepare_sources(
            tmp_path,
            {
                "api.f90": API,
                "unseen.f90": CALLBACKS / "unseen.f90",
                "caller.f90": caller,
            },
            ("client::work",),
        )


@pytest.mark.parametrize("local", [False, True])
def test_constructor_initializer_matches_callback_interface(tmp_path, local):
    initializer = "type(callbacks),save :: obj = callbacks(work)"
    module = dedent(f"""\
        module worker
        contains
        {WORK}
        end module
        module client
        use worker
        implicit none
        abstract interface
        subroutine work_i(a)
        integer,intent(in)::a(3)
        end subroutine
        end interface
        type :: callbacks
        procedure(work_i), pointer, nopass :: run
        end type
        {"" if local else initializer}
        contains
        subroutine choose()
        {initializer if local else ""}
        end subroutine
        end module
        """)
    _, texts = prepare_sources(
        tmp_path, {"client.f90": module}, ("worker::work",)
    )
    assert "TARGET :: a(3)" in texts["client.f90"]
    # GNU Fortran 15 rejects the original constructor initializer.
    if compiler := shutil.which("gfortran-16"):
        check_syntax(tmp_path, texts, compiler=compiler)


@pytest.mark.parametrize("declaration", ["", "!$ "])
@pytest.mark.parametrize("conditional", ["", "!$ "])
def test_openmp_lines_forward_bindings_and_match_interfaces(
    tmp_path, conditional, declaration
):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose(y)
        {declaration}integer,intent(in)::y(3)
        {conditional}procedure(work_i),pointer::p
        {conditional}p => work
        {conditional}call work(y)
        end subroutine
        end module
        """).format(conditional=conditional, declaration=declaration, work=WORK)
    _, texts = prepare_sources(
        tmp_path, {"api.f90": API, "m.f90": module}, ("client::work",)
    )
    assert "TARGET :: a(3)" in texts["api.f90"]
    assert "INTEGER, INTENT(IN), TARGET :: y(3)" in texts["m.f90"]
    check_syntax(tmp_path, texts, flags=["-fopenmp"])


@pytest.mark.parametrize("selector", ["obj", "obj => input"])
@pytest.mark.parametrize("guard", ["type is", "class is"])
def test_guarded_receiver_matches_pointer_component(tmp_path, selector, guard):
    module = dedent("""\
        module client
        use api
        type :: callbacks
        procedure(work_i), pointer, nopass :: run
        end type
        contains
        {work}
        subroutine choose({argument})
        class(*) :: {argument}
        select type({selector})
        type is(integer)
        continue
        {guard}(callbacks)
        obj%run => work
        end select
        end subroutine
        end module
        """).format(
        work=WORK,
        argument="obj" if selector == "obj" else "input",
        selector=selector,
        guard=guard,
    )
    check_client(tmp_path, module)


@pytest.mark.parametrize(
    "selector",
    ["box(work)", "factory()", "obj", "(obj)", "build()", "outside()"],
)
def test_associated_object_matches_pointer_component(tmp_path, selector):
    module = dedent("""\
        module client
        use api
        type :: box
        procedure(work),pointer,nopass :: cb
        end type
        contains
        {work}
        function factory() result(obj)
        type(box) :: obj
        obj%cb => work
        end function
        subroutine choose()
        type(box) :: obj
        procedure(work_i), pointer :: p
        procedure(factory), pointer :: build
        interface
        function outside()
        import box
        type(box) :: outside
        end function
        end interface
        build => factory
        obj%cb => work
        associate(holder => {selector})
        p => holder%cb
        end associate
        end subroutine
        end module
        """).format(work=WORK, selector=selector)
    check_client(tmp_path, module)


def test_receiver_keeps_its_declared_type_across_shadowing(tmp_path):
    module = dedent("""\
        module client
        use api
        type :: callbacks
        procedure(work_i), pointer, nopass :: run
        end type
        contains
        {work}
        subroutine choose(obj)
        type(callbacks) :: obj
        block
        type :: callbacks
        integer :: i
        end type
        obj%run => work
        end block
        end subroutine
        end module
        """).format(work=WORK)
    check_client(tmp_path, module)


@pytest.mark.parametrize("attribute", [", bind(c)", ""])
def test_equivalent_type_definitions_keep_matching_overload(
    tmp_path, attribute
):
    definition = dedent("""\
        type{attribute} :: tag
        {sequence}
        integer :: i
        end type""").format(
        attribute=attribute, sequence="" if attribute else "sequence"
    )
    module = dedent("""\
        module m
        interface apply
        module procedure work,other
        end interface
        contains
        subroutine work(x,key)
        {definition}
        integer,intent(in)::x(3)
        type(tag) :: key
        !$fort observe(x)
        end subroutine
        subroutine other(x,key)
        integer,intent(in)::x(3)
        integer :: key
        end subroutine
        subroutine choose(y)
        {definition}
        integer,intent(in)::y(3)
        type(tag) :: tag_value
        call apply(y,tag_value)
        end subroutine
        end module
        """).format(definition=definition)
    _, texts = prepare_sources(tmp_path, {"m.f90": module}, ("m::work",))
    assert "TARGET :: y(3)" in texts["m.f90"]
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize(
    "label", ["''", "'different'", "trim(' ')", "'work_c'"]
)
def test_c_label_selects_implementation_by_binding_name(tmp_path, label):
    matches = label == "'work_c'"
    binding = label if matches else "''"
    module = dedent(f"""\
        module m
        interface
        subroutine alias(a) bind(c, name={label})
        integer,intent(in)::a(3)
        end subroutine
        end interface
        contains
        subroutine work(x) bind(c,name={binding})
        integer,intent(in)::x(3)
        !$fort observe(x)
        end subroutine
        subroutine choose(y)
        integer,intent(in)::y(3)
        call alias(y)
        end subroutine
        end module
        """)
    sources = {"m.f90": module}
    if matches:
        sources["ext.f90"] = dedent("""\
            subroutine alias(x)
            integer,intent(in)::x(3)
            end subroutine
            """)
    _, texts = prepare_sources(tmp_path, sources, ("m::work",))
    text = texts["m.f90"]
    assert "TARGET :: x(3)" in text
    assert ("TARGET :: a(3)" in text) == matches
    assert ("TARGET :: y(3)" in text) == matches
    check_syntax(tmp_path, texts)


@pytest.mark.parametrize(
    "imports",
    ["use other", "use other, only: z", "use other, only: unknown_i"],
)
def test_unprepared_import_can_supply_explicit_interface(tmp_path, imports):
    module = dedent("""\
        module client
        use api
        {imports}
        implicit none
        contains
        {work}
        subroutine choose()
        procedure(work_i), pointer :: p
        {declaration}
        p => work
        p => z
        end subroutine
        end module
        """).format(
        work=WORK,
        imports=imports,
        declaration="procedure(unknown_i) :: z"
        if "unknown_i" in imports
        else "",
    )
    other = dedent("""\
        module other
        use api, only: unknown_i => work_i
        procedure(unknown_i) :: z
        end module
        """)
    check_syntax(
        tmp_path / "original",
        {"other.f90": other, "client.f90": module},
        dependencies=[API],
    )
    texts = prepare_client(tmp_path, module)
    check_syntax(
        tmp_path,
        {
            "api.f90": texts["api.f90"],
            "other.f90": other,
            "client.f90": texts["client.f90"],
        },
    )


@pytest.mark.parametrize(
    "shape",
    [
        "integer :: arr(size_expr(quiet))",
        "dimension arr(size_expr(quiet))",
        dedent("""\
            interface
            subroutine sub(arr)
            import size_expr,quiet
            integer :: arr(size_expr(quiet))
            end subroutine
            end interface"""),
    ],
)
def test_specification_expression_matches_callback(tmp_path, shape):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        pure subroutine quiet(b)
        integer,intent(in)::b(3)
        end subroutine
        pure integer function size_expr(cb)
        interface
        pure subroutine cb(a)
        integer,intent(in)::a(3)
        end subroutine
        end interface
        size_expr=1
        end function
        subroutine choose()
        {shape}
        procedure(work_i),pointer :: p
        p => work
        p => quiet
        end subroutine
        end module
        """).format(work=WORK, shape=shape)
    client = check_client(tmp_path, module)
    assert "TARGET :: a(3)" in client


@pytest.mark.parametrize("returns", ["*", "*,*"])
@pytest.mark.parametrize("external", [False, True])
def test_alternate_returns_preserve_following_callback_position(
    tmp_path, returns, external
):
    interface = dedent(f"""\
        interface
        subroutine run({returns},cb)
        import work_i
        procedure(work_i) :: cb
        end subroutine
        end interface""")
    body = dedent(f"""\
        subroutine run({returns},act)
        use api
        procedure(work_i) :: act
        end subroutine""")
    module = dedent("""\
        module client
        use api
        {interface}
        contains
        {work}
        {internal}
        subroutine choose()
        call run({labels},work)
        10 continue
        end subroutine
        end module
        {external}
        """).format(
        labels=returns.replace("*", "*10"),
        work=WORK,
        interface=interface if external else "",
        internal="" if external else body,
        external=body if external else "",
    )
    check_client(tmp_path, module)


@pytest.mark.parametrize(
    "conditional",
    ["", "!$ integer :: input", "!$ integer, target :: input, other"],
)
def test_openmp_type_keeps_shared_dummy_addressable(tmp_path, conditional):
    module = dedent(f"""\
        module client
        use api
        contains
        subroutine work(input)
        {conditional}
        dimension :: input(3)
        intent(in) :: input
        !$fort observe(input)
        end subroutine
        subroutine choose()
        procedure(work_i), pointer :: p
        p => work
        end subroutine
        end module
        """)
    texts = prepare_client(tmp_path, module)
    check_syntax(tmp_path, texts)
    check_syntax(tmp_path / "openmp", texts, flags=["-fopenmp"])


def test_openmp_block_hides_outer_pointer_interface(tmp_path):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        subroutine choose()
        procedure(work_i),pointer :: p
        !$ block
        !$ procedure(work),pointer :: p
        p => work
        !$ end block
        end subroutine
        end module
        """).format(work=WORK)
    _, texts = prepare_sources(
        tmp_path, {"api.f90": API, "client.f90": module}, ("client::work",)
    )
    assert "TARGET :: a(3)" not in texts["api.f90"]
    check_syntax(tmp_path, texts, flags=["-fopenmp"])


@pytest.mark.parametrize("target", ["null(q)", "null(mold=q)", "factory()"])
def test_pointer_target_keeps_mold_or_result_interface(tmp_path, target):
    module = dedent("""\
        module client
        use api
        contains
        {work}
        function factory() result(ptr)
        procedure(work), pointer :: ptr
        ptr => work
        end function
        subroutine choose()
        procedure(work_i),pointer :: p
        procedure(work),pointer :: q
        q => work
        p => {target}
        end subroutine
        end module
        """).format(work=WORK, target=target)
    check_client(tmp_path, module)
