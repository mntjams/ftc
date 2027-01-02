"""
What a name means in a routine: what the innermost scope that declares it,
writes a routine of that name or brings it by a USE statement says.
"""

from collections.abc import Sequence
from textwrap import dedent

import pytest
from fparser.two.Fortran2003 import Assignment_Stmt
from fparser.two.utils import walk

from compiler.frontend.resolver import UNKNOWN, Declared
from compiler.frontend.syntax import parse_fortran
from compiler.source_analysis.names import (
    Entity,
    Located,
    Modules,
    Names,
    Reach,
    Unchanged,
    Variable,
    read_scope_name,
)
from compiler.source_analysis.routines import Declaration, list_routines
from compiler.tests.ir_support import narrow
from compiler.tests.source_paths import RESIDENT


def _read_names(text: str, qualified: str, sources: Sequence[str]) -> Names:
    """Read what the names of the routine ``qualified`` of ``text`` mean."""
    scope = next(
        routine
        for routine in list_routines(parse_fortran(text))
        if routine.qualified == qualified
    )
    return Names(scope, Modules.read(text, sources))


def test_declaration_keeps_bounds_of_each_axis():
    source = dedent("""\
        module work
        contains
        subroutine run(w, v, t, n, m)
        integer :: n, m
        real :: w(min(n,m):max(2*n,m),2*n), v(:,0:), t(n,0:*)
        real :: field(len(')..'),4)
        end subroutine
        end module
        """)
    names = _read_names(source, "work::run", [])
    w = narrow(names.find("w"), Declaration)
    assert w.rank == 2
    assert narrow(names.find("field"), Declaration).rank == 2
    assert w.axes == (("min(n,m)", "max(2*n,m)"), ("1", "2*n"))
    assert narrow(names.find("v"), Declaration).axes == (("", ""), ("0", ""))
    assert narrow(names.find("t"), Declaration).axes == (("1", "n"), ("0", "*"))
    scalar = narrow(names.find("n"), Declaration)
    assert scalar.rank == 0
    assert scalar.axes == ()


def test_assumed_rank_gives_no_axes():
    source = dedent("""\
        module m
        contains
        subroutine read_values(x, y, t, s, v, w)
        real, intent(in) :: x(..)
        real, dimension(..) :: y
        type(*) :: t(..)
        real :: s, v(:), w(*)
        end subroutine
        end module
        """)
    names = _read_names(source, "m::read_values", [])
    assert names.read_rank("s") == 0
    assert names.read_rank("v") == 1
    assert narrow(names.find("w"), Declaration).rank == 1
    for name in ("x", "y", "t"):
        with pytest.raises(Unchanged, match="assumed rank"):
            names.read_rank(name)
        declared = narrow(names.find(name), Declaration)
        assert declared.rank is None
        assert declared.axes is None
        assert names.own[name].rank is None


# A module of a function and of an array that another name may reach.
COUNTERS = dedent("""\
    module counters
    implicit none
    real(8), target :: weights(10)
    contains
    real(8) function tick(i)
    integer, intent(in) :: i
    tick = i
    end function
    end module
    """)

HOST = dedent("""\
    module host
    implicit none
    real(8) :: tick(10), weights(10), level, scale
    contains
    subroutine s()
    use counters, only: tick
    use counters
    real(8) :: x
    x = level() + scale
    contains
    real(8) function level()
    level = 1
    end function
    end subroutine
    end module
    """)


def test_name_means_what_innermost_scope_that_holds_it_says():
    names = _read_names(HOST, "host::s", [COUNTERS])

    # The routine's USE statements bring the function tick and the array
    # weights of counters, which hide the host's arrays of those names.
    assert names.locate("tick") is None
    weights = names.locate("weights")
    assert isinstance(weights, Located)
    assert weights.module == "counters"
    assert "target" in weights.declaration.attributes

    # A function written in the routine hides the host's variable.
    assert names.locate("level") is None

    # What no scope nearer holds is the host's, and the routine's own is its.
    scale = names.locate("scale")
    assert isinstance(scale, Located)
    assert scale.module is None
    assert isinstance(names.locate("x"), Located)


# Modules that offer a function, a generic one, an array they keep to
# themselves, one but a single name of all theirs, and one that passes a name
# of another module on but keeps the rest.
OFFERS = (RESIDENT / "names/offers.f90").read_text()

USES = (RESIDENT / "names/uses.f90").read_text()


def test_name_that_scope_holds_as_no_variable_hides_hosts():
    names = _read_names(USES, "host::s", [OFFERS])

    # A function, a generic interface, an interface body and a derived type
    # hide the host's arrays of their names.
    for name in ("tick", "step", "outside", "cell"):
        assert names.locate(name) is None

    # A private name of a module is no name of the scopes that use it, nor is
    # one it brings and keeps private: the host's arrays, targets all, are the
    # ones named.
    for name in ("level", "scale", "relayed"):
        located = names.locate(name)
        assert isinstance(located, Located)
        assert located.module is None
        assert "target" in located.declaration.attributes

    # What the modules make public is the module's that declares it.
    assert narrow(names.locate("shown"), Located).module == "hidden"
    assert narrow(names.locate("opened"), Located).module == "closed"
    assert narrow(names.locate("passed"), Located).module == "source"


# A module that declares a namelist group, an enumerator and a function with
# an ENTRY statement.
LISTS = dedent("""\
    module lists
    implicit none
    real(8) :: x
    namelist /settings/ x
    enum, bind(c)
    enumerator :: red = 1, green
    end enum
    contains
    real(8) function first(i)
    integer, intent(in) :: i
    real(8) :: second
    first = i
    return
    entry second(i)
    second = 2 * i
    end function
    end module
    """)

LISTED = dedent("""\
    module host
    implicit none
    real(8) :: settings(10), red(10), green(10), second(10)
    real(8) :: options(10), blue(10)
    contains
    subroutine uses()
    use lists
    real(8) :: y
    y = second(1) + red + green
    end subroutine

    subroutine declares()
    real(8) :: y
    namelist /options/ y
    enum, bind(c)
    enumerator :: blue
    end enum
    y = blue + settings(1)
    end subroutine
    end module
    """)


def test_group_enumerator_and_entry_hide_hosts_variables():
    # The names that a USE statement brings.
    names = _read_names(LISTED, "host::uses", [LISTS])
    for name in ("settings", "red", "green", "second"):
        assert names.locate(name) is None

    # The names that the routine declares itself.
    names = _read_names(LISTED, "host::declares", [LISTS])
    for name in ("options", "blue"):
        assert names.locate(name) is None
    assert narrow(names.locate("settings"), Located).declaration.bounds == "10"


# A module whose object is of a type that it keeps private, and one whose
# object is of a type that it brings and does not pass on.
TYPED = dedent("""\
    module objects
    implicit none
    type, private :: inner
    real(8) :: v(4)
    end type
    type(inner), public :: thing
    end module
    module shapes
    implicit none
    type box
    real(8) :: w(3)
    end type
    end module
    module stores
    use shapes, only: box
    implicit none
    private
    type(box), public :: crate
    end module
    """)

USER = dedent("""\
    module user
    implicit none
    contains
    subroutine s()
    use objects
    use stores
    real(8) :: x
    x = thing%v(1) + crate%w(1)
    end subroutine
    end module
    """)


def test_component_is_of_type_that_module_of_its_object_sees():
    names = _read_names(USER, "user::s", [TYPED])

    # Neither type is a name of the routine.
    assert names.locate("inner") is None
    assert names.locate("box") is None

    v = narrow(names.locate_component(["thing", "v"]), Located)
    assert (v.module, v.declaration.bounds) == ("objects", "4")
    w = narrow(names.locate_component(["crate", "w"]), Located)
    assert (w.module, w.declaration.bounds) == ("shapes", "3")


RENAMED = dedent("""\
    module sizes
    implicit none
    real(8) :: dx(10)
    end module
    module host
    implicit none
    real(8), target :: dx(10)
    contains
    subroutine s()
    use sizes, only: h => dx
    use sizes
    real(8) :: x
    x = h(1) + dx(1)
    end subroutine
    end module
    """)


def test_name_that_use_statement_renames_comes_by_new_name_alone():
    names = _read_names(RENAMED, "host::s", [])

    # The statement without a list brings no dx either: dx is the host's.
    assert narrow(names.locate("h"), Located).module == "sizes"
    dx = narrow(names.locate("dx"), Located)
    assert dx.module is None
    assert "target" in dx.declaration.attributes


SHAPED = dedent("""\
    module host
    implicit none
    contains
    subroutine s()
    real(8) :: w, u
    integer :: k
    dimension w(8)
    save :: k
    w = 0
    u = 0
    k = 1
    end subroutine
    end module
    """)


def test_dimension_statement_or_save_makes_variable_more_than_its_type():
    names = _read_names(SHAPED, "host::s", [])

    # The DIMENSION statement gives w the bounds that its type declaration
    # leaves out.
    assert narrow(names.locate("w"), Located).declaration.bounds == "8"
    assert names.is_array("w")
    assert narrow(names.locate("u"), Located).declaration.bounds is None

    # A saved k lives beyond one call.
    assert not names.is_private("k")
    assert not names.is_own_scalar("k")


ALLOCATED = dedent("""\
    module host
    implicit none
    contains
    subroutine s(n)
    integer, intent(in) :: n
    real(8), allocatable :: a(:)
    real(8) :: b(n)
    allocate(a(n))
    a = 0
    b = 0
    end subroutine
    end module
    """)


def test_array_is_allocatable_as_declaration_says():
    names = _read_names(ALLOCATED, "host::s", [])
    assert names.is_allocatable("a")
    assert not names.is_allocatable("b")

    # A name the sources do not declare is no array to rewrite.
    with pytest.raises(Unchanged):
        names.is_allocatable("c")


def test_only_shape_and_storage_statements_change_known_declarations():
    source = dedent("""\
        module host
        contains
        subroutine s(n)
        integer :: n, k
        parameter (k = 1)
        intent(in) :: n
        real :: w, p, q, e, c
        dimension w(k:n)
        pointer :: p(:)
        pointer (ip, q)
        dimension c(2)
        equivalence (c(k), e)
        end subroutine
        end module
        """)
    names = _read_names(source, "host::s", [])
    assert narrow(names.find("w"), Declaration).bounds == "k:n"
    for name in ("p", "c", "e"):
        assert names.locate(name) is UNKNOWN
    for name in ("n", "k", "q"):
        assert isinstance(names.locate(name), Located)


STORED = dedent("""\
    module host
    implicit none
    contains
    subroutine s(n)
    integer, intent(in) :: n
    real(8) :: t, b, c, e, u, w, v
    target :: t(n)
    dimension c(4)
    equivalence (c, b)
    allocatable :: e(:)
    dimension w(0:n), v(2)
    target :: v
    allocate(e(n))
    t = 0
    c = 0
    e = 0
    u = 0
    w = 0
    v = 0
    end subroutine
    end module
    """)


def test_variable_that_statement_stores_is_none_of_one_call():
    names = _read_names(STORED, "host::s", [])

    # A pointer may reach t, b names the storage of c, and e may outlive the
    # call: the type declaration shows none of it.
    for name in ("t", "c", "e"):
        assert not names.is_private(name)
        assert not names.is_own_scalar(name)

    assert names.is_own_scalar("u")

    # A DIMENSION statement alone only shapes w, which stays the routine's own.
    assert narrow(names.locate("w"), Located).declaration.bounds == "0:n"
    assert names.is_private("w")
    assert not names.is_own_scalar("w")
    assert names.find_reach("w") is Reach.NOTHING

    # With a TARGET statement besides, nothing is told of v.
    assert names.locate("v") is UNKNOWN
    assert names.find_reach("v") is Reach.ANYTHING


KEYED = dedent("""\
    module settings
    implicit none
    integer :: mode = 1
    contains
    subroutine set()
    mode = 2
    end subroutine
    end module
    module config
    use settings, only: m2 => mode
    implicit none
    contains
    subroutine step(k)
    integer :: k
    call inner()
    contains
    subroutine inner()
    use outside, only: other
    integer :: j
    j = k + m2 + other
    end subroutine
    end subroutine
    end module
    """)


def test_variable_is_keyed_by_declaring_scope_and_its_name_there():
    inner = _read_names(KEYED, "config::step::inner", [])
    module = _read_names(KEYED, "settings::set", [])

    # A rename and the module's own name give one key; a local of the
    # routine and one of its host differ.
    assert inner.find_variable("m2") == Variable("settings", "mode")
    assert module.find_variable("mode") == Variable("settings", "mode")
    assert inner.find_variable("j") == Variable("config::step::inner", "j")
    assert inner.find_variable("k") == Variable("config::step", "k")
    assert inner.find_variable("other") is UNKNOWN


def test_block_local_shadows_renamed_module_variable_only_inside_block():
    text = RENAMED.replace(
        "x = h(1) + dx(1)",
        dedent("""\
        block
          real(8) :: h
          h = dx(1)
        end block
        x = h(1)
        """),
    )
    names = _read_names(text, "host::s", [])
    inside, outside = walk(names.node, Assignment_Stmt)
    local = names.look_at(inside)
    assert local.find_visible_module_variable("h") is None
    assert names.look_at(outside).find_visible_module_variable("h") == Entity(
        "sizes", "dx"
    )
    declared = narrow(local.find_meaning("h"), Declared)
    with pytest.raises(ValueError, match="Expected h to be named in a routine"):
        local.read_scope_name(declared)
    assert (
        read_scope_name(
            declared,
            names.resolver,
            names.chain,
            names.qualified,
            name_construct_after_routine=True,
        )
        == "host::s"
    )
