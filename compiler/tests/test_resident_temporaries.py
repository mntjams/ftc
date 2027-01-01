"""
A routine's temporary arrays get storage the domain lends, instead of an
allocation in every call.
"""

from textwrap import dedent

import pytest
from fparser.two.Fortran2003 import Allocate_Stmt, Deallocate_Stmt
from fparser.two.utils import walk

from compiler.frontend.syntax import parse_fortran
from compiler.scopes.resident_temporaries import _are_paired
from compiler.tests.resident_application_support import (
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_components import write_solver

SOURCE = RESIDENT / "temporaries/smooth.f90"


def write_smooth(use, more=""):
    """Add a use of old or a second array to smooth in a private copy."""
    text = SOURCE.read_text()
    if more:
        text = (
            text.replace("old(:,:,:)", "old(:,:,:)" + more)
            .replace(
                "allocate(old(0:n+1, n, n))",
                "allocate(old(0:n+1, n, n), line(n))",
            )
            .replace("deallocate(old)", "deallocate(old, line)")
        )
    if use:
        before = text.index("deallocate(old)")
        text = text[:before].rstrip() + f"\n{use}\n" + text[before:]
    return text


def prepare_source(tmp_path, *, use=""):
    """
    Prepare smooth with an optional host statement before DEALLOCATE.

    Return what `prepare` returns, with `smooth::twice` selected, and the
    prepared text of the module.
    """
    source = write_smooth(use) if use else SOURCE
    return prepare_sources(
        tmp_path, {SOURCE.name: source}, ("smooth::twice",)
    ).select_source("smooth.f90")


def test_array_allocated_and_deallocated_in_each_call_is_lent_by_domain(
    tmp_path,
):
    result, text = prepare_source(tmp_path)
    assert result["temporaries"] == [
        {"routine": "smooth::twice", "name": "old"}
    ]

    # A pointer takes what the domain lends; the two statements ask the domain.
    assert "REAL(KIND = 8), POINTER, CONTIGUOUS :: old(:, :, :)" in text
    assert "allocate(old" not in text
    work = text[text.index("call resident%work(") :]
    assert "[integer :: 0, 1, 1], &\n" in work
    assert "[integer :: n + 1, n, n], old)" in work
    assert work.index("call resident_require(fort_device_run(") < work.index(
        "call resident%work_done(old)"
    )

    # Neither statement is host code that needs the array handed over or
    # released.
    assert result["audit"] == []
    assert "resident%release(" not in text


EXITS = ("leave", "close", "end stay", "relay")


def write_epoch_exit(exit_kind):
    """End the epoch before old is deallocated."""
    if exit_kind == "relay":
        relay = dedent("""\
            subroutine relay()
            !$fort leave
            end subroutine
            end module
            """)
        return write_smooth("call relay()").replace("end module", relay)

    text = write_smooth(f"!$fort {exit_kind}")
    if exit_kind == "end stay":
        start = dedent("""\
            !$fort stay
            allocate(old(
            """).rstrip()
        text = text.replace("allocate(old(", start)
    return text


@pytest.mark.parametrize("exit_kind", EXITS)
def test_epoch_end_before_deallocation_keeps_ordinary_allocation(
    tmp_path, exit_kind
):
    result, text = prepare_sources(
        tmp_path, {SOURCE.name: write_epoch_exit(exit_kind)}, ("smooth::twice",)
    ).select_source(SOURCE.name)
    assert result["temporaries"] == []
    assert "%work(" not in text
    exit_call = {
        "leave": "resident%end_epoch()",
        "close": "resident%close()",
        "end stay": "resident%end_stay()",
        "relay": "call relay()",
    }[exit_kind]
    assert (
        text.index("allocate(old(")
        < text.index(exit_call)
        < text.index("deallocate(old)")
    )
    if exit_kind == "relay":
        assert "resident%end_epoch()" in text


def test_opaque_call_may_reach_exit_in_another_routine(tmp_path):
    routines = dedent("""\
        subroutine relay()
        procedure(finish), pointer :: invoke
        invoke => finish
        call invoke()
        end subroutine
        subroutine finish()
        !$fort leave
        end subroutine
        end module
        """)
    source = write_smooth("call relay()").replace("end module", routines)
    result, _ = prepare_sources(
        tmp_path, {SOURCE.name: source}, ("smooth::twice",), minimum_nests=2
    )
    assert result["temporaries"] == []


def test_host_access_ending_epoch_keeps_ordinary_allocation(tmp_path):
    # Host code touching a and also reaching an Entry needs a leave.
    routines = dedent("""\
        subroutine both(a)
        real(8), contiguous, intent(inout) :: a(:,:,:)
        !$omp single
        call double(a)
        if (a(1,1,1) > 0) a(1,1,1) = 0
        !$omp end single
        end subroutine
        subroutine double(a)
        real(8), contiguous, intent(inout) :: a(:,:,:)
        integer :: i
        do i = 1, n
        a(i,1,1) = 2*a(i,1,1)
        enddo
        end subroutine
        end module
        """)
    source = write_smooth("call both(a)").replace("end module", routines)
    result, text = prepare_sources(
        tmp_path, {SOURCE.name: source}, ("smooth::twice", "smooth::double")
    ).select_source(SOURCE.name)
    assert text.index("resident%end_epoch()") < text.index("call both(a)")
    assert result["temporaries"] == []
    assert "deallocate(old)" in text


def test_exit_through_calls_only_prevents_lending_while_allocated(tmp_path):
    routines = dedent("""\
        subroutine relay()
        call finish()
        end subroutine
        subroutine finish()
        !$fort leave
        end subroutine
        end module
        """)
    source = write_smooth("call relay()").replace("end module", routines)
    inside = dedent("""\
        call relay()
        deallocate(old)
        """)
    after = dedent("""\
        deallocate(old)
        call relay()
        """)
    outside = source.replace(inside, after)
    for name, text, lent in (
        ("inside", source, False),
        ("after", outside, True),
    ):
        result, _ = prepare_sources(
            tmp_path / name, {SOURCE.name: text}, ("smooth::twice",)
        )
        assert bool(result["temporaries"]) is lent


@pytest.mark.parametrize(
    ("attribute", "lent"), [("", False), (", contiguous", True)]
)
def test_call_that_may_hand_copy_prevents_lending_while_allocated(
    tmp_path, attribute, lent
):
    # Where x is not contiguous, the epoch ends before the call of double.
    routines = dedent(f"""\
        subroutine relay(x)
        real(8), intent(inout){attribute} :: x(:,:,:)
        call double(x)
        end subroutine
        subroutine double(x)
        real(8), contiguous, intent(inout) :: x(:,:,:)
        integer :: i
        do i = 1, n
        x(i,1,1) = 2*x(i,1,1)
        enddo
        end subroutine
        end module
        """)
    source = write_smooth("call relay(a)").replace("end module", routines)
    result, text = prepare_sources(
        tmp_path,
        {SOURCE.name: source},
        ("smooth::twice", "smooth::relay", "smooth::double"),
    ).select_source(SOURCE.name)
    assert bool(result["temporaries"]) is lent
    assert ("resident%end_epoch()" in text) is not lent


@pytest.mark.parametrize(
    ("argument", "lent"), [("old", True), ("x=old", False)]
)
def test_only_positional_call_allows_lent_storage(tmp_path, argument, lent):
    source = write_smooth(f"call consume({argument})")
    helper = dedent("""\
        subroutine consume(x)
        real(8), intent(in) :: x(:,:,:)
        end subroutine
        end module
        """)
    result, _ = prepare_sources(
        tmp_path,
        {SOURCE.name: source.replace("end module", helper)},
        ("smooth::twice",),
    )
    assert [item["name"] for item in result["temporaries"]] == (
        ["old"] if lent else []
    )


def test_host_code_that_reads_lent_array_asks_whether_pointer_is_there(
    tmp_path,
):
    result, text = prepare_source(tmp_path, use="n = n + 0 * int(old(1,1,1))")
    assert result["temporaries"] == [
        {"routine": "smooth::twice", "name": "old"}
    ]
    assert [
        (finding["text"], finding["access"]) for finding in result["audit"]
    ] == [("n = n + 0 * INT(old(1, 1, 1))", "arrays")]

    # The statement takes the array from the device where it is there: of a
    # pointer, that is ASSOCIATED.
    access = text[
        text.index("fort_host = resident%active") : text.index(
            "n = n + 0 * int(old(1,1,1))"
        )
    ]
    assert "= associated(old)\n" in access
    assert "allocated(old)" not in text


def test_array_used_in_way_pointer_would_change_stays_allocation(
    tmp_path,
):
    for number, (use, more) in enumerate(
        (
            # Whether it is allocated is asked, the whole array is written out,
            # it is handed to unknown code.
            ("if (allocated(old)) n = n", ""),
            ("print *, old", ""),
            ("call other(old)", ""),
            # Another array shares its statement and is no temporary of this
            # kind.
            ("", ", line(:)"),
        )
    ):
        directory = tmp_path / str(number)
        result, prepared_texts = prepare_sources(
            directory,
            {SOURCE.name: write_smooth(use, more)},
            ("smooth::twice",),
        )
        assert result["temporaries"] == [], use or more
        assert "allocate(old" in prepared_texts["smooth.f90"]


def test_each_allocation_needs_its_deallocation_among_same_statements():
    def are_paired(body):
        tree = parse_fortran(f"""\
subroutine s(n)
integer :: n, i
real, allocatable :: a(:,:,:)
{body}end subroutine
""")
        return _are_paired(
            walk(tree, Allocate_Stmt), walk(tree, Deallocate_Stmt)
        )

    pair = dedent("""\
        allocate(a(n,n,n))
        a = 0
        deallocate(a)
        """)

    # One pair, a pair in each branch, and a pair in each run of a loop.
    assert are_paired(pair)
    assert are_paired(f"""\
if (n > 1) then
{pair}else
{pair}end if
""")
    assert are_paired(f"""\
do i = 1, n
{pair}end do
""")

    # A loop inside the pair may be left; the pair itself may not, nor may its
    # halves stand in two branches.
    assert are_paired(
        dedent("""\
            allocate(a(n,n,n))
            do i = 1, n
            if (i > 2) exit
            end do
            deallocate(a)
            """)
    )
    assert not are_paired(
        dedent("""\
            do i = 1, n
            allocate(a(n,n,n))
            if (i > 2) exit
            deallocate(a)
            end do
            """)
    )
    assert not are_paired(
        dedent("""\
            if (n > 1) then
            allocate(a(n,n,n))
            else
            deallocate(a)
            end if
            """)
    )
    assert not are_paired(
        dedent("""\
            allocate(a(n,n,n))
            if (n > 1) then
            deallocate(a)
            end if
            """)
    )
    assert not are_paired(
        dedent("""\
            allocate(a(n,n,n))
            allocate(a(n,n,n))
            deallocate(a)
            """)
    )
    assert not are_paired("allocate(a(n,n,n))\n")

    # The action of a one-line IF has no source lines of its own.
    assert not are_paired("allocate(a(n,n,n))\nif (n > 1) deallocate(a)\n")
    assert not are_paired(
        dedent("""\
            if (n > 1) allocate(a(n,n,n))
            if (n > 1) deallocate(a)
            """)
    )


def test_arrays_that_share_statements_through_others_are_lent_together_or_not_at_all(
    tmp_path,
):
    from compiler.scopes.resident_facts import ExportFacts
    from compiler.scopes.resident_temporaries import _list_temporaries
    from compiler.source_analysis.source_effects import SourceEffects

    # a shares its ALLOCATE with b, b its DEALLOCATE with c, and c is written
    # out whole: none is lent.
    source = tmp_path / "chain.f90"
    source.write_text(
        dedent("""\
            module chain
            integer :: n
            contains
            subroutine work()
            real(8), allocatable :: a(:,:,:), b(:,:,:), c(:,:,:)
            allocate(a(n, n, n), b(n, n, n))
            allocate(c(n, n, n))
            a(1, 1, 1) = 0
            b(1, 1, 1) = 0
            c = 0
            print *, c
            deallocate(a)
            deallocate(b, c)
            end subroutine
            end module
            """)
    )
    facts = ExportFacts(SourceEffects([source]))
    routine = facts.analysis.routines["chain::work"]
    assert _list_temporaries(facts, routine) == []


def test_repeated_component_call_can_end_epoch_while_old_is_allocated(tmp_path):
    declaration = dedent("""\
        module smooth
        use fft_dp
        type(solver) :: d
        """)
    after = dedent("""\
        deallocate(old)
        call write_values(d%bcs)
        """)
    source = (
        write_smooth("call write_values(d%bcs)")
        .replace("module smooth", declaration)
        .replace("deallocate(old)", after)
    )

    result, text = prepare_sources(
        tmp_path,
        {
            "solver.f90": write_solver("integer(kind(c_int))"),
            SOURCE.name: source,
        },
        ("smooth::twice", "fft_dp::write_values"),
    ).select_source(SOURCE.name)

    assert text.count("call resident%end_epoch()") == 2
    assert result["temporaries"] == []


def write_smooth_with_work(call):
    """Call work through another name before deallocating old."""
    module = dedent("""\
        module smooth
        use fft_dp
        type(solver) :: d
        """)
    local = dedent("""\
        d%bcs = 1
        allocate(old(""")
    function = dedent("""\
        integer function work(x)
        integer :: x
        call write_values(d%bcs)
        work = x
        end function
        end module
        """)
    return (
        write_smooth(call)
        .replace("module smooth", module)
        .replace("allocate(old(", local)
        .replace("end module", function)
    )


def write_smooth_with_function():
    """Call a function through a component before deallocating old."""
    holder = dedent("""\
        type holder
          procedure(work), pointer, nopass :: q
          integer :: work(1)
        end type
        contains""")
    local = dedent("""\
        type(holder) :: h
        h%q => work
        h%work = 1
        d%bcs = 1""")
    return (
        write_smooth_with_work("i = h%q(1)")
        .replace("contains", holder)
        .replace("d%bcs = 1", local)
    )


def write_smooth_with_relay():
    """Call work through the host's Dummy argument."""
    relay = dedent("""\
        subroutine relay(q)
          procedure(work) :: q
          call inner()
        contains
          subroutine inner()
            integer :: v
            v = q(1)
          end subroutine
        end subroutine
        end module
        """)
    return write_smooth_with_work("call relay(work)").replace(
        "end module", relay
    )


def write_smooth_with_external(declaration="integer, external :: q"):
    """Reach work through a function outside the module."""
    local = dedent(f"""\
        {declaration}
        d%bcs = 1""")
    external = dedent("""\
        integer function q(x)
          use smooth, only: work
          integer :: x
          q = work(x)
        end function
        """)
    return (
        write_smooth_with_work("i = q(1)").replace("d%bcs = 1", local)
        + external
    )


def write_smooth_with_generic(*, external=True, local=False):
    """Call a generic with an external function, a module function or both."""
    body = dedent("""\
        interface g
          integer function q(x)
            integer :: x
          end function
        end interface
        """)

    # Only the external function, if present, takes an INTEGER.
    dtype = "real" if external else "integer"
    other = dedent(f"""\
        interface g
          module procedure other
        end interface
        contains
          integer function other(x)
            {dtype} :: x
            other = 0
          end function
        """)
    api = dedent("""\
        module api
        end module
        module smooth
          use api, only: r => g""")
    specifics = (body if external else "") + (other if local else "")
    return (
        write_smooth_with_external("")
        .replace(
            "module smooth", api.replace("end module", specifics + "end module")
        )
        .replace("i = q(1)", "i = r(1)")
    )


def write_smooth_extending_generic(*, external):
    """Add a module function to an imported generic."""
    extra = dedent("""\
        module extra
          use api, only: g
          interface g
            module procedure more
          end interface
        contains
          integer function more(x)
            real :: x
            more = 0
          end function
        end module
        module smooth
          use extra, only: r => g""")
    return write_smooth_with_generic(
        external=external, local=not external
    ).replace("module smooth\n  use api, only: r => g", extra)


def write_smooth_with_binding():
    """Give the function and its interface different Fortran names."""
    interface = dedent("""\
        interface
          integer(kind(c_int)) function r(x) bind(c, name="foo")
            import c_int
            integer(kind(c_int)) :: x
          end function
        end interface""")
    return (
        write_smooth_with_external(interface)
        .replace("i = q(1)", "i = r(1)")
        .replace(
            "integer function q(x)", 'integer function q(x) bind(c, name="foo")'
        )
    )


def write_smooth_with_operator(*, after=False):
    """Call work as a defined operator on either side of DEALLOCATE."""
    interface = dedent("""\
        interface operator(.invoke.)
          module procedure work
        end interface
        contains""")
    call = "i = .invoke. 1"
    source = (
        write_smooth_with_work(call)
        .replace("contains", interface)
        .replace("integer :: x", "integer, intent(in) :: x")
    )
    if after:
        source = source.replace(
            f"{call}\ndeallocate(old)", f"deallocate(old)\n{call}"
        )
    return source


def write_smooth_with_assignment():
    """Call work through defined assignment."""
    interface = dedent("""\
        type item
          integer :: value
        end type
        interface assignment(=)
          module procedure set
        end interface
        contains
        subroutine set(t, x)
          type(item), intent(out) :: t
          integer, intent(in) :: x
          t%value = work(x)
        end subroutine""")
    return (
        write_smooth_with_work("t = 1")
        .replace("contains", interface)
        .replace("d%bcs = 1", "type(item) :: t\nd%bcs = 1")
    )


def write_smooth_hiding_work():
    """Hide the module function with an array in a BLOCK."""
    call = dedent("""\
        block
          integer :: work(1) = 0
          i = work(1)
        end block""")
    return write_smooth_with_work(call)


@pytest.mark.parametrize(
    ("source", "lent"),
    [
        pytest.param(
            write_smooth_with_function(), False, id="function_component"
        ),
        pytest.param(
            write_smooth_with_function().replace("h%q(1)", "h%work(1)"),
            True,
            id="array_component",
        ),
        pytest.param(write_smooth_with_relay(), False, id="host"),
        pytest.param(
            write_smooth_with_relay().replace(
                "integer :: v", "integer :: v, q(1) = 0"
            ),
            True,
            id="hidden_host",
        ),
        pytest.param(write_smooth_hiding_work(), True, id="hidden_module"),
        pytest.param(write_smooth_with_external(), False, id="external"),
        pytest.param(write_smooth_with_binding(), False, id="binding"),
        pytest.param(write_smooth_with_operator(), False, id="operator"),
        pytest.param(write_smooth_with_operator(after=True), True, id="after"),
        pytest.param(write_smooth_with_assignment(), False, id="assignment"),
        pytest.param(write_smooth_with_generic(), False, id="generic"),
        pytest.param(
            write_smooth_with_generic(local=True), False, id="mixed_generic"
        ),
        pytest.param(
            write_smooth_extending_generic(external=True),
            False,
            id="extended_external",
        ),
        pytest.param(
            write_smooth_extending_generic(external=False),
            True,
            id="extended_module",
        ),
        pytest.param(
            write_smooth_with_generic(external=False, local=True),
            True,
            id="known_generic",
        ),
        pytest.param(
            write_smooth_with_external("integer :: q"), False, id="typed"
        ),
        pytest.param(
            write_smooth_with_external("procedure(integer) :: q"),
            False,
            id="interface",
        ),
        pytest.param(
            write_smooth_with_external("integer :: q(1) = 0"),
            True,
            id="hidden_external",
        ),
    ],
)
def test_function_can_end_epoch_but_array_element_cannot(
    tmp_path, source, lent
):
    result, text = prepare_sources(
        tmp_path,
        {
            "solver.f90": write_solver("integer(kind(c_int))"),
            SOURCE.name: source,
        },
        ("smooth::*", "fft_dp::write_values"),
    ).select_source(SOURCE.name)

    assert "call resident%end_epoch()" in text
    assert bool(result["temporaries"]) is lent


def write_smooth_with_io(call, *, after=False):
    """Call work through type-bound output or a READ interface."""
    definition = dedent("""\
        type item
          integer :: value
        contains
          procedure :: emit
          generic :: write(formatted) => emit
        end type
        contains
        subroutine emit(dtv, unit, iotype, v_list, iostat, iomsg)
          class(item), intent(in) :: dtv
          integer, intent(in) :: unit, v_list(:)
          character(*), intent(in) :: iotype
          integer, intent(out) :: iostat
          character(*), intent(inout) :: iomsg
          iostat = work(dtv%value)
        end subroutine""")
    if call.startswith("read"):
        definition = dedent("""\
            type item
              integer :: value
            end type
            interface read(formatted)
              module procedure receive
            end interface
            contains
            subroutine receive(dtv, unit, iotype, v_list, iostat, iomsg)
              class(item), intent(inout) :: dtv
              integer, intent(in) :: unit, v_list(:)
              character(*), intent(in) :: iotype
              integer, intent(out) :: iostat
              character(*), intent(inout) :: iomsg
              iostat = work(dtv%value)
            end subroutine""")
    local = dedent("""\
        type(item) :: t
        character(100) :: buf
        t%value = 0
        buf = '1'
        d%bcs = 1""")
    source = (
        write_smooth_with_work(call)
        .replace("contains", definition)
        .replace("d%bcs = 1", local)
    )
    if after:
        source = source.replace(
            f"{call}\ndeallocate(old)", f"deallocate(old)\n{call}"
        )
    return source


@pytest.mark.parametrize(
    ("call", "after"),
    [
        ("write(buf,*) t", False),
        ("read(buf,*) t", False),
        ("print *, t", False),
        ("write(buf,*) t", True),
    ],
)
def test_defined_io_may_end_epoch_before_deallocation(tmp_path, call, after):
    result, text = prepare_sources(
        tmp_path,
        {
            "solver.f90": write_solver("integer(kind(c_int))"),
            SOURCE.name: write_smooth_with_io(call, after=after),
        },
        ("smooth::*", "fft_dp::write_values"),
    ).select_source(SOURCE.name)
    assert "call resident%end_epoch()" in text
    assert bool(result["temporaries"]) is after
