"""
What a name means in a routine: the passes on the source text (``Names``), the
reader of **Named constants** and the frontend (``SourceEffects``) give one
answer, the resolver's.
"""

import copy
import gc
import weakref
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import Name
from fparser.two.utils import walk

from compiler.frontend.resolver import (
    UNKNOWN,
    Declared,
    Resolver,
    read_scope_names,
)
from compiler.frontend.syntax import parse_fortran, parse_fortran_once
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.callees import find_only_routine
from compiler.source_analysis.component_bindings import (
    find_component_declaration,
    find_source_scope,
)
from compiler.source_analysis.named_constants import collect_integer_constants
from compiler.source_analysis.names import Located, Modules, Names, Variable
from compiler.source_analysis.routines import Routine, list_routines
from compiler.source_analysis.source_effects import SourceEffects
from compiler.source_analysis.source_scopes import Binding
from compiler.source_analysis.source_types import OwnedComponent, SourceType
from compiler.tests.resident_application_support import (
    prepare_sources,
)
from compiler.tests.source_paths import LANGUAGE

# A module that gives `x` a value of its own.
USED_MODULE = dedent("""\
    module used
    implicit none
    integer, parameter :: x = 2, y = 3
    end module
    """)

# It, and modules that keep `x` private and that show it alone.
MODULES = USED_MODULE + dedent("""
        module kept
        implicit none
        integer, parameter :: x = 4
        private :: x
        end module

        module listed
        implicit none
        private
        integer, parameter :: x = 5
        public :: x
        end module
        """)

# The module whose routine `s` asks what `x` means.
HOST = dedent("""\
    module host
    implicit none
    integer, parameter :: x = 1
    contains
    subroutine s(v)
    {statements}
    integer, intent(out) :: v
    v = x
    end subroutine
    end module
    """)


class Answers(NamedTuple):
    """What `x` means in `s`, as each of the three users answers."""

    # The module of the named constant that `Names.locate` finds, "host" for
    # the host's; None where it finds no declaration.
    located: str | None

    # The value that the reader of named constants gives `x`.
    value: int | None

    # The resource of the binding that the frontend finds.
    resource: str | None


def _find_routine(text: str, qualified: str) -> Routine:
    """Find the routine ``qualified`` of ``text``."""
    return next(
        item
        for item in list_routines(parse_fortran(text))
        if item.qualified == qualified
    )


def _analyze(tmp_path: Path, *texts: str) -> SourceEffects:
    paths = []
    for index, text in enumerate(texts):
        path = tmp_path / f"source{index}.f90"
        path.write_text(text)
        paths.append(path)
    return SourceEffects(paths)


def _ask(tmp_path: Path, host: str, sources: str = MODULES) -> Answers:
    """Ask the three users what `x` means in `host::s` of ``host``."""
    routine = _find_routine(host, "host::s")
    located = Names(routine, Modules.read(host, [sources])).locate("x")
    value = collect_integer_constants([sources, host]).find_values(routine)

    analysis = _analyze(tmp_path, sources, host)
    binding = analysis.find_variable(analysis.routines["host::s"].scope, "x")
    return Answers(
        located.module or "host" if isinstance(located, Located) else None,
        value.get("x"),
        binding.root if isinstance(binding, Binding) else None,
    )


HOSTS = Answers("host", 1, "host::x")
USED = Answers("used", 2, "used::x")
NOTHING_KNOWN = Answers(None, None, None)


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        ("use used, only: x", USED),
        ("use used", USED),
        ("use used, only: y", HOSTS),
        ("use used, only: z => x", HOSTS),
        ("use used, z => x", HOSTS),
        # A rename beside a USE statement without ONLY, and two such
        # statements (Fortran 2018, 14.2.2).
        (
            dedent("""\
                use used, only: z => x
                use used"""),
            HOSTS,
        ),
        (
            dedent("""\
                use used, z => x
                use used"""),
            HOSTS,
        ),
        (
            dedent("""\
                use used
                use used, z => x"""),
            HOSTS,
        ),
        # Another name of the same named constant.
        (
            dedent("""\
                use used, only: x
                use used, only: z => x"""),
            USED,
        ),
        # PRIVATE and PUBLIC.
        ("use kept", HOSTS),
        ("use listed", Answers("listed", 5, "listed::x")),
        # An intrinsic module brings its own names alone.
        ("use iso_fortran_env", HOSTS),
        ("use, intrinsic :: iso_c_binding", HOSTS),
        # A module that no source holds may bring any name where the users
        # are not given the patterns of its names, but only those that its
        # ONLY list names.
        ("use outside", NOTHING_KNOWN),
        ("use outside, only: z", HOSTS),
        ("use outside, only: x", NOTHING_KNOWN),
        # An included file may declare any name.
        ("include 'names.inc'", NOTHING_KNOWN),
    ],
)
def test_users_agree_on_use_forms(tmp_path, statements, expected):
    host = HOST.format(statements=statements)
    assert _ask(tmp_path, host) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "save :: x",
        "data x /3/",
        "parameter (x = 3)",
    ],
)
def test_name_of_inner_statement_hides_host_constant(tmp_path, statement):
    # Without IMPLICIT NONE, the statement alone gives `x` a meaning in `s`.
    host = HOST.replace("implicit none\n", "").format(statements=statement)
    assert _ask(tmp_path, host) == NOTHING_KNOWN


def test_routine_written_inside_hides_host_constant(tmp_path):
    host = HOST.format(statements="").replace(
        dedent("""\
            v = x
            end subroutine"""),
        dedent("""\
            v = x()
            contains
            integer function x()
            x = 7
            end function
            end subroutine"""),
    )
    assert _ask(tmp_path, host) == NOTHING_KNOWN


def test_preparation_refuses_module_that_two_sources_hold(tmp_path):
    with pytest.raises(
        ValueError, match=r"module used is held by .*first\.f90.*second\.f90"
    ):
        prepare_sources(
            tmp_path,
            {"first.f90": MODULES, "second.f90": USED_MODULE},
            ("used::*",),
        )


# A named constant of a module for kinds, and the host's of the same name.
KINDS = dedent("""\
    module kinds
    implicit none
    integer, parameter :: wp = 4
    end module

    module including
    implicit none
    integer, parameter :: wp = 4
    include 'access.inc'
    contains
    real function f()
      f = 1
    end function
    end module
    """)

KIND_HOST = dedent("""\
    module host
    implicit none
    integer, parameter :: wp = 8
    contains
    subroutine s()
    {statements}
    {declaration}
    a = 1
    end subroutine
    end module
    """)


def _read_kind(tmp_path: Path, host: str) -> int | None:
    """Read the kind that the frontend gives `a` of `host::s` in ``host``."""
    analysis = _analyze(tmp_path, KINDS, host)
    binding = analysis.find_variable(analysis.routines["host::s"].scope, "a")
    assert isinstance(binding, Binding)
    return binding.kind


@pytest.mark.parametrize(
    ("statements", "declaration", "kind"),
    [
        *[
            pytest.param(
                statements, "real(wp) :: a", kind, id=f"{statements}-{kind}"
            )
            for statements, kind in [
                ("use kinds", 4),
                ("use kinds, only: wp", 4),
                ("use kinds, only: other => wp", 8),
                (
                    dedent("""\
                        use kinds, only: other => wp
                        real(other) :: b"""),
                    8,
                ),
                (
                    dedent("""\
                        use kinds, only: other => wp
                        use kinds"""),
                    8,
                ),
                (
                    dedent("""\
                        use kinds, other => wp
                        use kinds"""),
                    8,
                ),
                ("use outside", None),
                ("include 'kinds.inc'", None),
                # The included file may make `wp` private.
                ("use including", None),
            ]
        ],
        pytest.param(
            "use kinds, only: other => wp",
            "real(other) :: a",
            4,
            id="kind_constant_comes_by_its_new_name",
        ),
    ],
)
def test_kind_constant_means_what_resolver_says(
    tmp_path, statements, declaration, kind
):
    host = KIND_HOST.format(statements=statements, declaration=declaration)
    assert _read_kind(tmp_path, host) == kind


def test_constant_of_inner_parameter_statement_hides_host_kind(tmp_path):
    # Without IMPLICIT NONE, the statement makes `wp` a named constant of `s`.
    host = KIND_HOST.replace("implicit none\n", "").format(
        statements="parameter (wp = 4)", declaration="real(wp) :: a"
    )
    # The frontend may read the named constant, or know only that it is the
    # routine's own.
    assert _read_kind(tmp_path, host) in {4, None}


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        (
            dedent("""\
                use used
                namelist /settings/ x"""),
            USED,
        ),
        ("namelist /settings/ x", HOSTS),
    ],
)
def test_namelist_object_means_what_scopes_give_its_name(
    tmp_path, statements, expected
):
    # A namelist object is no declaration: it is what a USE statement brings,
    # else what the host means by its name.
    host = HOST.replace("implicit none\n", "").format(statements=statements)
    assert _ask(tmp_path, host) == expected


# Two NAMELIST statements of one group, a group that a USE statement brings
# under other names of its objects, and one of the host.
NAMELISTS = dedent("""\
    module settings
    implicit none
    integer :: k, x
    namelist /grp/ k
    namelist /grp/ x
    end module

    module host
    use settings, only: grp, kk => k, xx => x
    implicit none
    integer :: h
    namelist /own/ h
    contains
    subroutine s()
    character(8) :: fmt
    fmt = '(i1)'
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("group", "objects"),
    [
        ("grp", frozenset({"kk", "xx"})),
        ("own", frozenset({"h"})),
        ("fmt", frozenset()),
        ("missing", None),
    ],
)
def test_namelist_group_lists_objects_by_names_routine_sees(group, objects):
    names = Names(
        _find_routine(NAMELISTS, "host::s"), Modules.read(NAMELISTS, [])
    )
    assert names.list_namelist_objects(group) == objects


def test_constants_keep_no_tree_of_routine_asked_about():
    constants = collect_integer_constants([MODULES])
    tree = parse_fortran_once(HOST.format(statements="use used"))
    routine = next(
        item for item in list_routines(tree) if item.qualified == "host::s"
    )
    assert constants.find_values(routine)["x"] == 2

    kept = weakref.ref(tree)
    del tree, routine
    gc.collect()
    assert kept() is None


# Modules that may bring names that no source shows: through a module that
# uses one that no source holds, and through an INCLUDE line.
HIDDEN = dedent("""\
    module passing
    use outside
    end module

    module including
    include 'names.inc'
    end module
    """)


@pytest.mark.parametrize(
    ("statements", "unknown"),
    [
        ("use outside", True),
        ("use passing", True),
        ("use including", True),
        ("include 'names.inc'", True),
        ("use outside, only: z", False),
        ("use iso_fortran_env", False),
    ],
)
def test_names_that_sources_do_not_show_leave_intrinsics_uncertain(
    tmp_path, statements, unknown
):
    analysis = _analyze(tmp_path, HIDDEN, HOST.format(statements=statements))
    scope = analysis.routines["host::s"].scope
    assert analysis._has_unknown_exports(scope) == unknown


def test_renamed_ieee_routine_leaves_host_routine_to_its_name(tmp_path):
    analysis = _analyze(
        tmp_path,
        dedent("""\
            module host
            implicit none
            contains
            logical function ieee_is_nan(x)
              real(8), intent(in) :: x
              ieee_is_nan = .false.
            end function
            subroutine s(x, v)
              use, intrinsic :: ieee_arithmetic, only: isnan => ieee_is_nan
              use, intrinsic :: ieee_arithmetic
              real(8), intent(in) :: x
              logical, intent(out) :: v
              v = ieee_is_nan(x)
            end subroutine
            end module
            """),
    )
    scope = analysis.routines["host::s"].scope
    found = analysis.resolve_routine(scope, "ieee_is_nan")
    assert find_only_routine(found) == "host::ieee_is_nan"


def test_routine_of_module_that_includes_file_is_no_known_routine(tmp_path):
    host = KIND_HOST.format(
        statements="use including", declaration="real(wp) :: a"
    ).replace("a = 1", "a = f()")
    analysis = _analyze(tmp_path, KINDS, host)
    scope = analysis.routines["host::s"].scope
    assert find_only_routine(analysis.resolve_routine(scope, "f")) is None


# A module that gives a derived type of another module a generic constructor
# of the type's name (Fortran 2018, 15.4.3.4.1).
CONSTRUCTED = dedent("""\
    module shapes
    implicit none
    type box
      real(8), allocatable :: w(:)
    end type
    end module

    module boxes
    use shapes
    implicit none
    interface box
      module procedure make_box
    end interface
    contains
    function make_box(n) result(b)
      integer, intent(in) :: n
      type(box) :: b
      allocate(b%w(n))
    end function
    subroutine fill(b)
      type(box), intent(inout) :: b
      b%w = 1
    end subroutine
    end module
    """)


def test_generic_constructor_leaves_type_to_its_name(tmp_path):
    routine = _find_routine(CONSTRUCTED, "boxes::fill")
    names = Names(routine, Modules.read(CONSTRUCTED, []))
    w = names.locate_component(["b", "w"])
    assert isinstance(w, Located)
    assert w.module == "shapes"

    analysis = _analyze(tmp_path, CONSTRUCTED)
    scope = analysis.routines["boxes::fill"].scope
    box = analysis.find_type(scope, "box")
    assert isinstance(box, SourceType)
    assert box.module == "shapes"


@pytest.mark.parametrize(
    ("outside_patterns", "hidden"),
    [
        pytest.param((), False, id="no patterns"),
        pytest.param(("mpi_*",), False, id="names of the patterns"),
        pytest.param(("mpi_*", "mode"), True, id="pattern names it"),
    ],
)
def test_module_no_source_holds_brings_only_names_of_its_patterns(
    outside_patterns, hidden
):
    # `mpi` may hide the host's `mode` in `step` only where it may bring the
    # name.
    text = dedent("""\
        module config
          implicit none
          integer :: mode = 1
        contains
          subroutine step()
            use mpi
            mode = 2
          end subroutine
        end module
        """)
    step = _find_routine(text, "config::step")

    origins = Resolver.read([text], outside_patterns).find_origins(
        step.chain, "mode"
    )

    assert origins is not None
    assert origins.hidden == hidden


# A held module's variable and array, and a derived type with an array
# component, beside USE statements of modules that no source holds.
BESIDE_OUTSIDE = (LANGUAGE / "resolver/beside_outside.f90").read_text()


def _read_names(text: str, qualified: str, outside_patterns) -> Names:
    """Make the names of the routine ``qualified`` of ``text``."""
    routine = _find_routine(text, qualified)
    return Names(routine, Modules(Resolver.read([text], outside_patterns)))


def test_name_that_held_module_brings_beside_outside_module_is_its_own(
    mpi_patterns,
):
    names = _read_names(BESIDE_OUTSIDE, "stepping::step", mpi_patterns)
    assert names.find_variable("mode") == Variable("settings", "mode")


def test_arrays_that_held_module_brings_beside_outside_module_are_arrays(
    mpi_patterns,
):
    total = _find_routine(BESIDE_OUTSIDE, "user::total")
    names = Names(total, Modules(Resolver.read([BESIDE_OUTSIDE], mpi_patterns)))
    assert names.find_variable("w") == Variable("grid", "w")
    assert names.is_array("w")
    assert Scopes(total, names).is_array(["f", "a"], total.node)


# Namelist objects that the scope of their group does not declare: one that a
# USE statement of the module brings, one that a USE statement of the routine
# brings, and one that nothing brings.
NAMELIST_OBJECTS = (LANGUAGE / "resolver/namelist_objects.f90").read_text()


@pytest.mark.parametrize(
    ("qualified", "name", "variable"),
    [
        ("config::bump", "mode", Variable("settings", "mode")),
        ("reader::read_mode", "mode", Variable("settings", "mode")),
        # Where nothing brings it, it is an implicit variable of its scope.
        ("implicit::set_k", "k", Variable("implicit", "k")),
        ("implicit::read_j", "j", Variable("implicit::read_j", "j")),
    ],
)
def test_namelist_object_means_what_reference_means(
    qualified, name, variable, mpi_patterns
):
    names = _read_names(NAMELIST_OBJECTS, qualified, mpi_patterns)
    assert names.find_variable(name) == variable


# `inspect` hands `set`, of the module `settings` that its host uses, to a
# routine beside `use outside`.
HANDING_SET = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      subroutine set()
        mode = 2
      end subroutine
    end module
    module config
      use settings
      implicit none
    contains
      subroutine inspect()
        use outside
        call run_it(set)
      end subroutine
    end module
    """)


SET = Declared("settings", "set")


@pytest.mark.parametrize(
    ("text", "routine", "name", "patterns", "meaning", "declared", "outside"),
    [
        *[
            pytest.param(
                HANDING_SET,
                "config::inspect",
                "set",
                patterns,
                meaning,
                (SET,),
                outside,
                id=f"name_that_outside_module_cannot_bring_means_host_routine-{case}",
            )
            for case, patterns, meaning, outside in [
                ("none", (), SET, set()),
                ("others", ("run_it", "ext"), SET, set()),
                # Where `outside` may bring it, its meaning is undecided.
                ("names set", ("run_it", "set"), UNKNOWN, {"outside"}),
            ]
        ],
        pytest.param(
            dedent("""\
                module m
                  use mpi
                  implicit none
                  integer, target :: t = 1
                contains
                  subroutine s()
                    integer :: ierr
                    call mpi_barrier(mpi_comm_world, ierr)
                  end subroutine
                end module
                """),
            "m::s",
            "mpi_comm_world",
            ("MPI_*",),
            UNKNOWN,
            (),
            {"mpi"},
            id="name_that_only_outside_module_brings_is_its_own",
        ),
    ],
)
def test_meaning_and_origins_beside_outside_module(
    text, routine, name, patterns, meaning, declared, outside
):
    scope = _find_routine(text, routine)
    resolver = Resolver.read([text], patterns)
    origins = resolver.find_origins(scope.chain, name)
    actual = resolver.find_meaning(scope.chain, name)
    if meaning is UNKNOWN:
        assert actual is UNKNOWN
    else:
        assert actual == meaning
    assert origins is not None
    assert origins.declared == declared
    assert origins.outside == outside


# What a name means where it stands: in the statement that names it.
PLACES = dedent("""\
    module shown
      implicit none
      integer :: count = 0
    contains
      subroutine act()
      end subroutine
    end module
    module places
      use shown, only: total => count, act
      use hidden, only: secret
      use iso_fortran_env, only: real64
      implicit none
      integer :: level = 1
      type pair
        integer :: a = 0
      end type
    contains
      subroutine step(x, shape)
        real, intent(inout) :: x(:)
        class(pair), intent(in) :: shape
        real :: w
        save w
        namelist /group/ level
        {statements}
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        ("w = {name}", {"x": "argument::x", "w": "places::step::w"}),
        ("w = {name}", {"total": "shown::count", "level": "places::level"}),
        # No variable: undeclared names, routines, types and namelist groups.
        ("w = {name}", dict.fromkeys(["z", "act", "pair", "group"])),
        ("w = {name}", {"real64": None}),
        ("w = {name}", {"secret": UNKNOWN}),
        (
            "associate (p => level, q => x(2))\nw = {name}\nend associate",
            {
                "p": "places::level",
                "level": "places::level",
                "x": "argument::x",
            },
        ),
        # An associate name of what is no whole scalar variable.
        (
            "associate (level => x(2))\nw = {name}\nend associate",
            {"level": UNKNOWN},
        ),
        # The selector of a construct sees the names around it.
        (
            "associate (level => {name})\nw = 1\nend associate",
            {"level": "places::level"},
        ),
        (
            "select type (shape)\ntype is (pair)\nw = {name}\nend select",
            {"shape": "argument::shape"},
        ),
        (
            "select type (w => shape)\ntype is (pair)\nx(1) = {name}\nend select",
            {"w": "argument::shape"},
        ),
        (
            "block\nreal :: level\nw = {name}\nend block",
            {"level": "places::step$block:0::level"},
        ),
        (
            "block\nuse shown\nw = {name}\nend block",
            {"count": "shown::count", "level": "places::level"},
        ),
        (
            "block\nuse hidden\nw = {name}\nend block",
            {"level": UNKNOWN, "w": UNKNOWN},
        ),
    ],
)
def test_variable_lookup_tells_undeclared_from_unknown(
    tmp_path, statements, expected
):
    def find(name):
        text = PLACES.format(statements=statements.format(name=name))
        analysis = _analyze(tmp_path, text)
        step = analysis.routines["places::step"]
        *_, at = (
            node for node in walk(step.execution, Name) if str(node) == name
        )
        found = analysis.find_variable(
            find_source_scope(analysis, at, step.scope), name
        )
        return found.root if isinstance(found, Binding) else found

    assert {name: find(name) for name in expected} == expected


def test_edit_of_one_source_leaves_others_read():
    def read(own, others, name):
        modules = Modules.read(own, [others])
        node = modules.find_module(name)
        assert node is not None
        return modules.read_scope(node)

    host = HOST.format(statements="use used")
    edited_host = host.replace("v = x", "v = y")
    edited_used = USED_MODULE.replace("x = 2", "x = 7")
    used = read(host, USED_MODULE, "used")
    assert read(edited_host, USED_MODULE, "used") is used
    assert read(host, edited_used, "used") is not used
    assert read(edited_host, USED_MODULE, "host") is not read(
        host, USED_MODULE, "host"
    )


def test_changed_copy_of_node_is_read_anew():
    node = Modules.read(USED_MODULE, []).find_module("used")
    assert node is not None
    assert "x" in read_scope_names(node).named

    changed = copy.copy(node)
    changed.content = [
        item for item in node.content if "x = 2" not in str(item)
    ]
    assert "x" not in read_scope_names(changed).named
    assert "x" in read_scope_names(node).named


# Types whose components the sources show, in full or in part.
TYPES = dedent("""\
    module types
      use hidden, only: unseen
      implicit none
      type base
        real :: w(3)
      end type
      type, extends(base) :: grown
        integer :: n
        procedure(), pointer, nopass :: run
      end type
      type, extends(unseen) :: partial
        integer :: n
      end type
      type sized(k)
        integer, len :: k
        real :: w(k)
      end type
    end module
    """)


@pytest.mark.parametrize(
    ("type_name", "member", "expected"),
    [
        ("grown", "n", "integer"),
        ("grown", "w", "real"),
        ("grown", "base", "type(base)"),
        ("grown", "m", None),
        ("grown", "run", None),
        ("partial", "n", "integer"),
        ("partial", "w", UNKNOWN),
        ("partial", "unseen", UNKNOWN),
        ("sized", "w", UNKNOWN),
        ("unseen", "w", UNKNOWN),
        # The type spec of an intrinsic type names none.
        (None, "w", None),
    ],
)
def test_component_lookup_tells_missing_from_unknown(
    tmp_path, type_name, member, expected
):
    analysis = _analyze(tmp_path, TYPES)
    found = find_component_declaration(
        analysis, analysis.modules["types"], type_name, member
    )
    assert (
        found.read_dtype() if isinstance(found, OwnedComponent) else found
    ) == expected
