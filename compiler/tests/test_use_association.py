"""Names shared by the resolver, kind selectors and calls."""

from textwrap import dedent

import pytest

from compiler.frontend.resolver import UNKNOWN, Declared, Import, Resolver
from compiler.frontend.syntax import require_part
from compiler.scopes.resident_calls import find_called_routine
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.source_effects import SourceEffects
from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.source_paths import LANGUAGE


def test_outside_call_keeps_original_name_through_rename(tmp_path):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent("""\
            module host
            contains
              subroutine step()
                use external_mod, only: local => remote
                call local()
              end subroutine
            end module
            """)
    )
    analysis = SourceEffects([path])
    step = analysis.routines["host::step"]
    assert step.execution is not None
    call = require_part(step.execution, "Call_Stmt")
    assert find_called_routine(ExportFacts(analysis), step, call) is None

    origins = analysis.resolver.find_origins([step.scope.node], "local")
    assert origins is not None
    assert {
        (item.module, item.original_name) for item in origins.outside_names
    } == {("external_mod", "remote")}


@pytest.mark.parametrize(
    ("first", "second"), [("left", "right"), ("right", "left")]
)
def test_use_cycle_does_not_cache_partial_result(first, second):
    # Invalid source, but cutting the cycle must leave other imports visible
    # regardless of which module was asked about first.
    text = (LANGUAGE / "resolver/use_cycle.f90").read_text()
    resolver = Resolver.read([text])
    for name in (first, second, first):
        assert resolver.find_brought(
            [Import(name, False, {}, "")], "n"
        ) == Declared("sizes", "n")


@pytest.mark.parametrize(
    ("other", "kind"),
    [
        ("use iso_fortran_env, only: wp => real64", 8),
        ("use iso_c_binding, only: wp => c_double", None),
        ("use other", None),
    ],
)
def test_kind_depends_on_identity_of_reexported_name(tmp_path, other, kind):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent(f"""\
            module kinds
              use iso_fortran_env
            end module
            module other
              integer, parameter :: wp = 8
            end module
            module host
              integer, parameter :: wp = 4
            contains
              subroutine step()
                use kinds, only: wp => real64
                {other}
                real(wp) :: y
              end subroutine
            end module
            """)
    )
    analysis = SourceEffects([path])
    step = analysis.routines["host::step"]
    assert step.scope.bindings["y"].kind == kind


def test_explicit_imports_of_distinct_routines_stay_ambiguous():
    analysis = SourceEffects([LANGUAGE / "resolver/conflicting_calls.f90"])
    host = analysis.modules["host"].node
    origins = analysis.resolver.find_origins([host], "step")
    assert origins is not None
    assert origins.declared == (
        Declared("first", "step"),
        Declared("second", "step"),
    )
    assert analysis.resolver.find_in_scope(host, "step") is UNKNOWN


def test_reexports_share_declaration_and_keep_constructor_separate():
    text = (LANGUAGE / "resolver/constructor_reexport.f90").read_text()
    resolver = Resolver.read([text])
    boxes = Import("boxes", False, {}, "")
    more = Import("more", False, {}, "")
    for type_name in (False, True, False):
        assert resolver.find_brought(
            [boxes], "box", type_name=type_name
        ) == Declared("shapes" if type_name else "boxes", "box")

    imports = [boxes, more]
    assert resolver.find_brought(imports, "box", type_name=True) == Declared(
        "shapes", "box"
    )
    assert resolver.find_brought(imports, "box") is UNKNOWN


def test_private_name_is_indeterminate_only_when_listed():
    text = dedent("""\
        module first
          integer, private :: n
        end module
        """)
    resolver = Resolver.read([text])
    listed = [Import("first", True, {"n": "n"}, "")]
    assert resolver.find_brought_origins(listed, "n") is None
    assert resolver.find_brought(listed, "n") is UNKNOWN
    whole = [Import("first", False, {}, "")]
    origins = resolver.find_brought_origins(whole, "n")
    assert origins is not None
    assert origins.is_empty()
    assert resolver.find_brought(whole, "n") is None


@pytest.mark.parametrize(
    "other",
    [
        "",
        "use ieee_arithmetic, only: read_flags => ieee_get_status",
    ],
)
def test_reexported_ieee_observer_keeps_intrinsic_identity(tmp_path, other):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent(f"""\
            module flags
              {other}
              use ieee_exceptions, only: read_flags => ieee_get_status, ieee_status_type
            end module
            module host
              use flags, only: observe => read_flags, ieee_status_type
            contains
              subroutine step()
                type(ieee_status_type) :: flags
                call observe(flags)
              end subroutine
            end module
            """)
    )
    assert SourceEffects([path]).exception_observers == (
        "host::step calls $intrinsic::ieee_exceptions::ieee_get_status",
    )


def _write_helper(module: str, name: str) -> str:
    return dedent(f"""\
        module test
          implicit none
          integer, parameter :: {name} = 8
          real(8), allocatable :: a(:)
        contains
          subroutine run()
            integer :: i
            do i = 1, size(a)
              a(i) = twice(a(i))
            end do
          end subroutine
          pure real(8) function twice(x)
            use {module}
            real({name}), intent(in) :: x
            twice = x + x
          end function
        end module
        """)


@pytest.mark.parametrize(
    "sources",
    [
        ("observe.f90",),
        ("observe_sibling.f90",),
        ("observe_diamond.f90",),
    ],
)
def test_unresolved_import_preserves_reexported_ieee_observer(
    tmp_path, sources
):
    inputs = LANGUAGE / "resolver"
    project, _ = prepare_sources(
        tmp_path,
        {
            **{source: inputs / source for source in sources},
            "test.f90": _write_helper("iso_c_binding", "wp"),
        },
        ("test::run",),
    )
    selection = project["selection"]
    assert selection["entries"] == 0
    (refusal,) = selection["rejected"]
    assert "floating-point exception flags" in refusal["reason"]
    assert (
        "host::step calls $intrinsic::ieee_exceptions::ieee_get_status"
        in refusal["reason"]
    )


@pytest.mark.parametrize(
    ("module", "name"),
    [("iso_c_binding", "c_wp"), ("ieee_arithmetic", "ieee_wp")],
)
def test_intrinsic_wildcard_preserves_host_kind(tmp_path, module, name):
    project, _ = prepare_sources(
        tmp_path, {"test.f90": _write_helper(module, name)}, ("test::run",)
    )
    assert project["selection"]["entries"] == 1


@pytest.mark.parametrize(
    ("other", "include", "observed"),
    [
        ("use lib", True, False),
        ("use lib, only: read_flags", True, False),
        ("use vendor, only: read_flags", True, True),
        ("use wrapper, only: read_flags", True, True),
        ("use outer, only: read_flags => observe", True, True),
        ("use wrapper, only: read_flags", False, True),
        ("use diamond, only: read_flags", False, True),
    ],
)
def test_listed_reexport_keeps_sibling_call_candidates(
    tmp_path, other, include, observed
):
    path = tmp_path / "host.f90"
    path.write_text(
        dedent(f"""\
            module host
              use flags
              {other}
            contains
              subroutine step()
                type(ieee_status_type) :: flags_now
                call read_flags(flags_now)
              end subroutine
            end module
            """)
    )
    inputs = LANGUAGE / "resolver/wrappers"
    sources = [inputs / "modules.f90", path]
    if include:
        sources.append(inputs / "lib.f90")

    observer = "host::step calls $intrinsic::ieee_exceptions::ieee_get_status"
    assert SourceEffects(sources).exception_observers == (
        (observer,) if observed else ()
    )
