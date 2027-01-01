"""
Each **Routine** of the sources gets a summary of what it may change,
following its calls.
"""

import os
import tomllib
from pathlib import Path
from textwrap import dedent, indent
from typing import NamedTuple

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import kind_of, parse_fortran
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.change_summaries import (
    Reason,
    ReasonKind,
    list_own_statements,
    summarize_changes,
)
from compiler.source_analysis.names import Modules, Names, Variable
from compiler.source_analysis.routines import list_routines
from compiler.tests.source_paths import RESIDENT

ROOT = Path(__file__).resolve().parents[2]

# A directory of ELMM's configured sources at the pin of
# benchmarks/elmm/master.toml, as a preparation writes them under
# ``resident/configured``, or as the parallel build preprocesses them with
# ``PAR``.
# Reading them all takes minutes, so the test that does runs only where this
# names them.
ELMM_CONFIGURED = os.environ.get("ELMM_CONFIGURED")

SETTINGS = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      subroutine set()
        mode = 2
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "expected"),
    [("return", False), ("stop", True), ("print *, k", True)],
)
def test_external_state_search_follows_recursive_calls_once(
    statement, expected
):
    source = dedent(f"""\
        module m
        contains
          recursive subroutine outer(k)
            integer :: k
            if (k > 0) call inner(k - 1)
          end subroutine
          recursive subroutine inner(k)
            integer :: k
            call outer(k)
            {statement}
          end subroutine
        end module
        """)
    summaries = summarize_changes([source])
    assert summaries.may_access_external_state("m::outer") is expected


@pytest.mark.parametrize(
    "statement",
    [
        "!$omp barrier",
        "!$omp taskwait",
        "!$omp flush",
        "call co_broadcast(width, 1)",
        "call co_max(width)",
        "call co_min(width)",
        "call co_reduce(width, add)",
        "call co_sum(width)",
    ],
)
def test_synchronization_accesses_external_state_without_changing_variables(
    statement,
):
    source = dedent(f"""\
        module m
        implicit none
        contains
          pure integer function add(i, j)
            integer, intent(in) :: i, j
            add = i + j
          end function
          integer function width()
            width = 1
            {statement}
          end function
          integer function wrapped()
            wrapped = width()
          end function
        end module
        """)
    summaries = summarize_changes([source])
    for name in ("m::width", "m::wrapped"):
        assert summaries[name].changes_nothing()
        assert summaries.may_access_external_state(name)


@pytest.mark.parametrize(
    ("selector", "exposed"), [("1", False), ("size(1)", True)]
)
def test_bound_reads_asynchronous_import_in_associate_selector(
    selector, exposed
):
    source = dedent(f"""\
        module expose
          integer, asynchronous :: size(1) = [1]
        end module
        module m
        contains
          integer function width()
            use expose
            associate (n => {selector})
              width = n
            end associate
          end function
        end module
        """)
    summaries = summarize_changes([source])
    assert summaries.may_access_external_state("m::width") is exposed


@pytest.mark.parametrize("array", ["size", "sensor"])
def test_asynchronous_statement_exposes_import_until_shadowed(array):
    source = dedent(f"""\
        module expose
          integer :: {array}(1) = [1]
        end module
        module m
          use expose
          !$ asynchronous :: {array}
        contains
          integer function width()
            width = sum({array})
          end function
          integer function local()
            integer :: {array}(1)
            {array} = 1
            local = sum({array})
          end function
        end module
        """)
    summaries = summarize_changes([source])
    assert not summaries.may_access_external_state("m::width")
    assert summaries.with_openmp.may_access_external_state("m::width")
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::width"].changes_nothing()
        assert not reading.may_access_external_state("m::local")


@pytest.mark.parametrize("array", ["size", "sensor"])
@pytest.mark.parametrize("export", ["readings", "other"])
def test_reexport_keeps_asynchronous_attribute_through_renames(array, export):
    source = dedent(f"""\
        module expose
          integer :: samples(1) = [1]
        end module
        module relay
          use expose, only: readings => samples, other => samples
          !$ asynchronous :: readings
        end module
        module forwarded
          use relay
        end module
        module m
          use forwarded, only: {array} => {export}
        contains
          integer function width()
            integer :: work(sum({array}))
            width = sum(shape(work))
          end function
          integer function direct()
            direct = sum({array})
          end function
        end module
        """)
    summaries = summarize_changes([source])
    for routine in ("m::width", "m::direct"):
        assert not summaries.may_access_external_state(routine)
        assert summaries.with_openmp.may_access_external_state(routine)
        for reading in (summaries, summaries.with_openmp):
            assert reading[routine].changes_nothing()


@pytest.mark.parametrize(
    ("rename", "alias", "use", "direct"),
    [
        (
            "use expose",
            "size",
            "use relay, only: x => size",
            "use expose, only: size",
        ),
        ("use expose, only: x => size", "x", "use relay", "use expose"),
        (
            "use expose, x => size",
            "x",
            "use relay, y => x",
            "use expose, only: size",
        ),
    ],
)
def test_asynchronous_alias_exposes_same_variable_from_second_module(
    rename, alias, use, direct
):
    source = dedent(f"""\
        module expose
          integer :: size(1) = [1]
        end module
        module relay
          {rename}
          !$ asynchronous :: {alias}
        end module
        module m
        contains
          integer function width()
            {use}
            {direct}
            width = size(1)
          end function
        end module
        """)
    summaries = summarize_changes([source])
    assert not summaries.may_access_external_state("m::width")
    assert summaries.with_openmp.may_access_external_state("m::width")
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::width"].changes_nothing()


@pytest.mark.parametrize(
    ("local", "exposed"),
    [
        ("", True),
        ("use expose, only: x => size", True),
        ("integer :: x", False),
    ],
)
def test_asynchronous_statement_applies_to_host_variable_under_other_name(
    local, exposed
):
    source = dedent(f"""\
        module expose
          integer :: size(1) = [1]
        end module
        module m
          use expose, only: x => size, size
        contains
          integer function width()
            {local}
            !$ asynchronous :: x
            width = size(1)
          end function
        end module
        """)
    summaries = summarize_changes([source])
    assert not summaries.may_access_external_state("m::width")
    assert (
        summaries.with_openmp.may_access_external_state("m::width") is exposed
    )
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::width"].changes_nothing()


@pytest.mark.parametrize(
    ("host", "block", "local", "exposed"),
    [
        ("relay", "expose", "", True),
        ("expose", "relay", "", True),
        ("relay", "expose", "integer :: x", False),
    ],
)
def test_block_sees_asynchronous_alias_until_hidden(
    host, block, local, exposed
):
    source = dedent(f"""\
        module expose
          integer :: sensor(1) = [1]
        end module
        module relay
          use expose, only: x => sensor
          !$ asynchronous :: x
        end module
        module m
          use {host}
        contains
          integer function width()
            block
              use {block}
              {local}
              integer :: work(sensor(1))
              width = sum(shape(work))
            end block
          end function
        end module
        """)
    summaries = summarize_changes([source])
    assert not summaries.may_access_external_state("m::width")
    assert (
        summaries.with_openmp.may_access_external_state("m::width") is exposed
    )


def test_only_public_aliases_expose_original_declaration():
    source = (
        RESIDENT / "change_summaries/asynchronous_aliases.f90"
    ).read_text()
    summaries = summarize_changes([source])
    assert summaries.may_access_external_state("m::width")
    assert not summaries.may_access_external_state("m::restricted")
    assert not summaries.may_access_external_state("m::unrelated")
    assert not summaries.may_access_external_state("m::local")


@pytest.mark.parametrize("name", ["n", "result_width"])
def test_block_save_hiding_dummy_or_result_prevents_repeated_calls(name):
    source = dedent(f"""\
        module m
        contains
          integer function width(n) result(result_width)
            integer, intent(in) :: n
            !$ block
            !$   integer :: {name} = 0
            !$   {name} = {name} + 1
            !$ end block
            result_width = n
          end function
          integer function wrapped()
            wrapped = width(2)
          end function
        end module
        """)
    summaries = summarize_changes([source])
    for routine in ("m::width", "m::wrapped"):
        assert not summaries.may_access_external_state(routine)
        assert summaries.with_openmp.may_access_external_state(routine)
        for reading in (summaries, summaries.with_openmp):
            assert reading[routine].changes_nothing()


def test_asynchronous_read_in_block_accesses_state_without_changing_variables():
    source = dedent("""\
        module expose
          integer :: sensor(1) = [1]
          !$ asynchronous :: sensor
        end module
        module m
        contains
          integer function width()
            block
              use expose, only: size => sensor
              integer :: work(size(1))
              width = sum(shape(work))
            end block
          end function
        end module
        """)
    summaries = summarize_changes([source])
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::width"].changes_nothing()
    assert not summaries.may_access_external_state("m::width")
    assert summaries.with_openmp.may_access_external_state("m::width")


@pytest.mark.parametrize(
    "routine",
    [
        dedent("""\
            integer function width()
              integer :: work(calc(1))
              width = size(work)
            end function
            """),
        dedent("""\
            integer function width()
              integer :: i
              integer :: work(sum([(i, i=1,calc(1))]))
              width = size(work)
            end function
            """),
        dedent("""\
            integer function width()
              integer :: work
              dimension work(calc(1))
              width = size(work)
            end function
            """),
        dedent("""\
            integer function width()
              block
                integer :: work(calc(1))
                width = size(work)
              end block
            end function
            """),
        dedent("""\
            character(calc(1)) function width()
              width = 'x'
            end function
            """),
    ],
    ids=["array", "implied DO", "dimension", "block", "character"],
)
def test_specification_function_reads_ieee_state_without_changing_variables(
    routine,
):
    source = dedent("""\
        module m
        use, intrinsic :: ieee_exceptions, read_flag => ieee_get_flag
        contains
          pure integer function calc(n)
            integer, intent(in) :: n
            logical :: flag
            call read_flag(ieee_overflow, flag)
            calc = merge(n + 1, n, flag)
          end function
          {routine}
        end module
        """).format(routine=routine)

    summaries = summarize_changes([source])
    assert summaries.list_called_routines("m::width") == {"m::calc"}
    for name in ("m::calc", "m::width"):
        assert summaries[name].changes_nothing()
        assert summaries.may_access_external_state(name)


@pytest.mark.parametrize(
    "constructor",
    [
        "[(i, i=counted(1),1)]",
        "[(i, i=1,counted(1))]",
        "[(i, i=1,1,counted(1))]",
        "[(counted(i), i=1,1)]",
    ],
    ids=["lower", "upper", "step", "value"],
)
def test_array_constructor_call_changes_counter_through_wrapper(constructor):
    source = dedent(f"""\
        module lines
          implicit none
          integer :: calls = 0
        contains
          integer function wrapped()
            wrapped = width()
          end function
          integer function width()
            integer :: i, y(1)
            y = {constructor}
            width = y(1)
          end function
          integer function counted(n)
            integer, intent(in) :: n
            calls = calls + 1
            counted = n
          end function
        end module
        """)

    summaries = summarize_changes([source])
    assert summaries.list_called_routines("lines::width") == {"lines::counted"}
    for name in ("lines::width", "lines::wrapped"):
        assert summaries[name].variables == {Variable("lines", "calls")}
        assert not summaries[name].changes_nothing()


@pytest.mark.parametrize(
    ("selector", "exposed"), [("1", False), ("size(1)", True)]
)
def test_implied_do_call_with_associate_name_changes_counter(selector, exposed):
    source = dedent(f"""\
        module expose
          integer, asynchronous :: size(1) = [1]
        end module
        module lines
          implicit none
          integer :: calls = 0
        contains
          integer function width()
            use expose
            integer :: i, y(1)
            associate (k => {selector})
              y = [(i, i=1,counted(k))]
            end associate
            width = y(1)
          end function
          integer function counted(n)
            integer, intent(in) :: n
            calls = calls + 1
            counted = n
          end function
        end module
        """)

    summaries = summarize_changes([source])
    assert summaries["lines::width"].variables == {Variable("lines", "calls")}
    assert summaries.may_access_external_state("lines::width") is exposed


@pytest.mark.parametrize(
    ("array", "actual"),
    [
        ("size", "size(1)"),
        ("size", "k"),
        ("sensor", "sensor(1)"),
        ("sensor", "k"),
    ],
)
def test_implied_do_call_changes_imported_array_element(array, actual):
    source = dedent(f"""\
        module expose
          integer :: {array}(1) = [1]
        end module
        module lines
          implicit none
        contains
          integer function width()
            use expose
            integer :: i, y(1)
            associate (k => {array}(1))
              y = [(i, i=1,counted({actual}))]
            end associate
            width = y(1)
          end function
          integer function counted(n)
            integer, intent(inout) :: n
            n = n + 1
            counted = 1
          end function
        end module
        """)

    summaries = summarize_changes([source])
    for reading in (summaries, summaries.with_openmp):
        summary = reading["lines::width"]
        assert summary.variables == {Variable("expose", array)}
        assert not summary.stores_aliased


@pytest.mark.parametrize("array", ["size", "sensor"])
@pytest.mark.parametrize("index", ["j", "1"])
@pytest.mark.parametrize(
    "write",
    [
        dedent("""\
            associate (z => {array}({index}))
              z = z + 1
            end associate
            """),
        "read *, {array}({index})",
    ],
    ids=["associate", "read"],
)
def test_write_to_element_changes_imported_array(array, index, write):
    source = dedent(f"""\
        module expose
          integer :: {array}(1) = [1]
        end module
        module lines
        contains
          subroutine update()
            use expose
            integer :: j
            j = 1
            {write.format(array=array, index=index)}
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])
    for reading in (summaries, summaries.with_openmp):
        summary = reading["lines::update"]
        assert summary.variables == {Variable("expose", array)}
        assert not summary.stores_aliased


def test_read_only_call_receives_array_storage_only_for_element():
    source = dedent("""\
        module expose
          integer :: size(1) = [1]
        end module
        module lines
          implicit none
          integer :: work(1)
          interface
            subroutine observe(n) bind(c)
              integer, intent(in) :: n
            end subroutine
          end interface
        contains
          subroutine element()
            use expose
            call observe(size(1))
          end subroutine
          subroutine inquiry()
            call observe(size(work))
          end subroutine
          subroutine via_associate()
            associate (n => size(work))
              call observe(n)
            end associate
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])
    assert summaries["lines::element"].changes_nothing()
    assert summaries["lines::element"].handed.variables == {
        Variable("expose", "size")
    }
    for routine in ("lines::inquiry", "lines::via_associate"):
        assert summaries[routine].changes_nothing()
        assert not summaries[routine].handed.variables
        assert not summaries[routine].handed.aliased


STEP = dedent("""\
    module config
      implicit none
    contains
      subroutine step(v)
        integer, intent(out) :: v
        integer :: k
        k = 0
        call inner()
        v = k
      contains
        subroutine inner()
          integer :: j
          j = 1
          k = j
        end subroutine
      end subroutine
    end module
    """)


def test_own_locals_are_left_out():
    summaries = summarize_changes([STEP])

    assert Variable("config::step::inner", "j") not in (
        summaries["config::step::inner"].variables
    )
    assert summaries["config::step"].variables == set()


ARGUMENTS = dedent("""\
    module fields
      implicit none
      integer :: a, b, c, d, e
    contains
      subroutine update()
        call give(a, b, c, d)
        e = twice(e)
      end subroutine

      subroutine give(out, inout, in, by_value)
        integer, intent(out) :: out
        integer, intent(inout) :: inout
        integer, intent(in) :: in
        integer, value :: by_value
        out = in
        inout = inout + by_value
        by_value = 0
      end subroutine

      integer function twice(x)
        integer, intent(in) :: x
        twice = 2 * x
      end function
    end module
    """)


def test_actual_argument_changes_through_intent_out_or_inout_dummy():
    summaries = summarize_changes([ARGUMENTS])

    assert summaries["fields::give"].changed_dummies == {"out", "inout"}
    assert summaries["fields::update"].variables == {
        Variable("fields", "a"),
        Variable("fields", "b"),
        Variable("fields", "e"),
    }


POINTERS = dedent("""\
    module pointers
      implicit none
      integer, target :: t = 1
      integer :: x = 1
      integer, pointer :: p => null()
    contains
      subroutine store()
        p = 2
      end subroutine
    end module
    """)


def test_store_aliased_counts_against_targets_only():
    summary = summarize_changes([POINTERS])["pointers::store"]
    (store,) = (
        routine
        for routine in list_routines(parse_fortran(POINTERS))
        if routine.qualified == "pointers::store"
    )
    names = Names(store, Modules.read(POINTERS, []))

    assert summary.stores_aliased
    for name, changed in (("t", True), ("x", False)):
        aliasing = names.read_aliasing([[name]])
        assert (
            summary.may_change(
                Variable("pointers", name), aliasing.target or aliasing.pointer
            )
            == changed
        )


def test_actual_function_reference_with_pointer_result_stores_through_it():
    source = dedent("""\
        module m
          implicit none
          integer, target :: t = 1
        contains
          function get() result(p)
            integer, pointer :: p
            p => t
          end function
          subroutine set_out(v)
            integer, intent(out) :: v
            v = 5
          end subroutine
          subroutine caller()
            call set_out(get())
          end subroutine
          subroutine via_associate()
            associate (x => get())
              associate (y => x)
                call set_out(y)
              end associate
            end associate
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::caller"].stores_aliased
        assert reading["m::via_associate"].stores_aliased


def test_type_bound_pointer_result_passes_target_to_writable_dummy():
    source = dedent("""\
        module m
          implicit none
          integer, target :: counts(2) = 0
          type box
          contains
            procedure :: get
          end type
          type(box) :: obj
        contains
          function get(self, i) result(p)
            class(box), intent(in) :: self
            integer, intent(in) :: i
            integer, pointer :: p
            p => counts(i)
          end function
          subroutine bump(n)
            integer, intent(inout) :: n
            n = n + 1
          end subroutine
          subroutine caller()
            call bump(obj%get(1))
          end subroutine
          subroutine via_associate()
            associate (n => obj%get(1))
              call bump(n)
            end associate
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::caller"].stores_aliased
        assert reading["m::via_associate"] == reading["m::caller"]


MUTUAL = dedent("""\
    module ping
      implicit none
      integer :: a = 0, b = 0
    contains
      recursive subroutine even(n)
        integer, intent(in) :: n
        a = n
        if (n > 0) call odd(n - 1)
      end subroutine

      recursive subroutine odd(n)
        integer, intent(in) :: n
        b = n
        if (n > 0) call even(n - 1)
      end subroutine
    end module
    """)


def test_routines_calling_each_other_share_their_changes():
    summaries = summarize_changes([MUTUAL])

    both = {Variable("ping", "a"), Variable("ping", "b")}
    assert summaries["ping::even"].variables == both
    assert summaries["ping::odd"].variables == both


def test_call_that_no_source_defines_gives_reason():
    source = dedent("""\
        module outside
          implicit none
          integer :: mode = 1
        contains
          subroutine step()
            call configure(mode)
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["outside::step"]

    assert summary.reasons == {
        Reason(
            "outside::step",
            ReasonKind.UNRESOLVED_CALL,
            "calls configure, which no source defines",
        )
    }
    assert summary.may_change(Variable("outside", "mode"), aliased=False)


def test_function_reference_adds_what_function_changes():
    source = dedent("""\
        module config
          use settings, only: mode
          implicit none
        contains
          subroutine step(v)
            integer, intent(out) :: v
            v = inner()
          contains
            integer function inner()
              mode = 2
              inner = 1
            end function
          end subroutine
        end module
        """)

    summaries = summarize_changes([SETTINGS, source])

    assert summaries["config::step::inner"].variables == {
        Variable("settings", "mode")
    }
    assert summaries["config::step"].variables == {Variable("settings", "mode")}
    assert summaries["config::step"].changed_dummies == {"v"}


def test_host_dummy_changed_by_internal_routine_is_changed_dummy():
    source = dedent("""\
        module config
          implicit none
        contains
          subroutine step(mode)
            integer, intent(inout) :: mode
            call inner()
          contains
            subroutine inner()
              mode = 2
            end subroutine
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["config::step::inner"].variables == {
        Variable("config::step", "mode")
    }
    assert summaries["config::step"].variables == set()
    assert summaries["config::step"].changed_dummies == {"mode"}


def test_callees_are_listed():
    summaries = summarize_changes([MUTUAL])

    assert summaries.list_called_routines("ping::even") == {"ping::odd"}


# ``caller`` changes nothing.
NO_CHANGE = dedent("""\
    module m
      implicit none
      integer :: mode = 1
    contains
      subroutine caller()
      end subroutine
    end module
    """)


def test_line_that_only_openmp_compiles_changes_only_with_openmp():
    source = dedent("""\
        module m
          implicit none
          integer :: mode = 1
        contains
          subroutine caller()
        !$  mode = 2
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["m::caller"] == summarize_changes([NO_CHANGE])["m::caller"]
    with_openmp = summaries.with_openmp["m::caller"]
    assert with_openmp.is_known()
    assert with_openmp.variables == {Variable("m", "mode")}


def test_summaries_without_lines_that_only_openmp_compiles_read_same_with_openmp():
    summaries = summarize_changes([NO_CHANGE])

    assert summaries.with_openmp is summaries


def test_declaration_that_only_openmp_compiles_gives_own_variable():
    source = dedent("""\
        module m
          implicit none
          integer :: mode = 1
        contains
          subroutine caller()
            !$ integer :: mode
            !$ mode = 2
          end subroutine
        end module
        """)

    summary = summarize_changes([source]).with_openmp["m::caller"]

    assert summary.is_known()
    assert not summary.variables


@pytest.mark.parametrize(
    ("holder", "variable"),
    [
        ("arr(1)", "arr"),
        ("arr(i)", "arr"),
        ("obj%w", "obj"),
        ("scalar", "scalar"),
    ],
)
def test_pointer_assignment_changes_holder(holder, variable):
    source = dedent(f"""\
        module m
          implicit none
          type box
            integer, pointer :: p => null()
          end type
          type container
            type(box) :: w
          end type
          type(box) :: arr(2), scalar
          type(container) :: obj
          integer, target :: x = 1
        contains
          subroutine point(i)
            integer, intent(in) :: i
            {holder}%p => x
          end subroutine
        end module
        """)
    summaries = summarize_changes([source])
    for reading in (summaries, summaries.with_openmp):
        assert reading["m::point"].variables == {Variable("m", variable)}
        assert not reading["m::point"].stores_aliased


def test_reassociation_through_pointer_stores_aliased():
    source = dedent("""\
        module m
          implicit none
          type :: holder
            integer, pointer :: p => null()
          end type
          type(holder), pointer :: through => null()
          type(holder) :: plain
          integer, target :: x = 1
        contains
          subroutine repoint()
            through%p => x
          end subroutine
          subroutine point()
            plain%p => x
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["m::repoint"].stores_aliased
    assert not summaries["m::point"].stores_aliased


def test_use_statement_that_only_openmp_compiles_brings_name_with_openmp():
    source = dedent("""\
        module n
          implicit none
          integer :: k = 0
        end module
        module m
        !$ use n, only: k
        contains
          subroutine s()
            k = 1
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    # Without OpenMP, `k` is an implicit variable of `s`.
    assert summaries["m::s"].is_known()
    assert not summaries["m::s"].variables
    assert summaries.with_openmp["m::s"].variables == {Variable("n", "k")}


# ``step`` sets ``v`` by what ``mode`` is after the OpenMP directive
# ``{directive}``.
# ``nt`` sets ``mode`` to 2.
STEP_AFTER_DIRECTIVE = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
    contains
      integer function nt()
        mode = 2
        nt = 2
      end function
    end module
    module config
      use settings
      implicit none
    contains
      subroutine step(v)
        integer, intent(out) :: v
        integer :: n, s
        logical :: nan
        n = 2
        s = 0
        nan = .false.
    {directive}
        !$omp end parallel
        if (mode == 1) then
          v = 1
        else
          v = 2
        end if
      end subroutine
    end module
    """)

# A directive whose lines go on, with a comment between them.
CONTINUED = indent(
    dedent("""\
        !$omp task & ! deferred
        ! or not
        !$omp& if(nt() > 0)"""),
    "    ",
)


@pytest.mark.parametrize(
    ("directive", "written"),
    [
        # With `end task` in place of `end parallel`, gfortran -fopenmp prints
        # 2 for `v`, and gfortran without it prints 1.
        pytest.param(
            "    !$omp task if(nt() > 0)",
            "task if(nt() > 0)",
            id="if",
        ),
        # As for `if`.
        pytest.param(
            "    !$omp task priority(nt())",
            "task priority(nt())",
            id="priority",
        ),
        # As for `if`.
        pytest.param(CONTINUED, "task if(nt() > 0)", id="continued"),
    ],
)
def test_openmp_directive_that_may_run_routine_gives_reason(directive, written):
    source = STEP_AFTER_DIRECTIVE.format(directive=directive)

    summary = summarize_changes([source])["config::step"]

    assert summary.reasons == {
        Reason(
            "config::step",
            ReasonKind.UNRECOGNIZED_STATEMENT,
            "has an OpenMP directive that may run a routine: !$omp " + written,
        )
    }


@pytest.mark.parametrize(
    "directive",
    [
        "    !$omp task priority(n) if(n > 1)",
        "    !$omp parallel do schedule(dynamic, 1000) collapse(3)",
        "    !$omp parallel reduction(max: s) reduction(.or.: nan)",
        "    !$omp parallel reduction(task, +: s) proc_bind(close)",
        "    !$omp parallel default(shared) private(v) copyin(/shared/)",
        "    !$omp task if(task: n >= 2 .and. .true.) priority(2_8)",
        "    !$omp critical (update)",
        "    !$omp parallel do collapse(2) shared(n) firstprivate(mode)",
        "    !$omp end do nowait",
        "    !$omp enddo",
        "    !$omp endparallel",
        "    !$OMP END PARALLEL DO",
        "    !$omp end single",
        "    !$omp atomic update",
        "    !$omp section",
        "    !$omp barrier",
        "    !$omp parallel workshare",
        "    !$omp task depend(inout: mode) untied",
        "    !$omp flush(mode)",
        "    !$omp threadprivate(mode)",
    ],
)
def test_openmp_directive_of_literals_and_names_changes_nothing(directive):
    source = STEP_AFTER_DIRECTIVE.format(directive=directive)

    summary = summarize_changes([source])["config::step"]

    assert summary.is_known()
    assert not summary.variables


# A directive whose clause on the next line changes `mode`.
CONTINUED_CLAUSE = indent(
    dedent("""\
        !$omp parallel &
        !$omp& private(n, mode)"""),
    "    ",
)


@pytest.mark.parametrize(
    "directive",
    [
        "    !$omp parallel do linear(mode)",
        "    !$omp simd linear(mode: 2)",
        "    !$omp parallel reduction(+: mode)",
        "    !$omp parallel reduction(task, max: s, mode)",
        "    !$omp task in_reduction(+: mode)",
        "    !$omp taskgroup task_reduction(+: mode)",
        "    !$omp parallel private(n, mode)",
        "    !$omp parallel do lastprivate(conditional: mode)",
        "    !$omp end single copyprivate(mode)",
        "    !$omp task detach(mode)",
        "    !$omp depobj(mode) depend(in: n)",
        "    !$omp depobj(mode) destroy",
        pytest.param(CONTINUED_CLAUSE, id="continued"),
    ],
)
def test_openmp_clause_changes_its_list_items(directive):
    source = STEP_AFTER_DIRECTIVE.format(directive=directive)

    summary = summarize_changes([source])["config::step"]

    assert summary.is_known()
    assert summary.variables == {Variable("settings", "mode")}


@pytest.mark.parametrize(
    "directive",
    [
        pytest.param("    !$omp parallel reduction(.myop.: s)", id="operator"),
        pytest.param("    !$omp parallel reduction(join: s)", id="identifier"),
        pytest.param("    !$omp task if(n .add. 1)", id="defined operator"),
        pytest.param(
            "    !$omp declare reduction(join : integer : omp_out = omp_out)",
            id="declared",
        ),
        pytest.param("    !$omp target map(from: mode)", id="target"),
        pytest.param("    !$omp parallel private(/work/)", id="common block"),
        pytest.param("    !$omp parallel copyout(mode)", id="clause"),
        pytest.param("    !$omp cancel parallel", id="directive"),
    ],
)
def test_openmp_directive_that_summary_cannot_tell_gives_reason(directive):
    source = STEP_AFTER_DIRECTIVE.format(directive=directive)

    summary = summarize_changes([source])["config::step"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRECOGNIZED_STATEMENT
    }


def test_default_firstprivate_changes_nothing():
    source = dedent("""\
        module config
          implicit none
          integer :: mode = 1
        contains
          subroutine step(v)
            integer, intent(out) :: v
            integer :: k
            v = 0
            !$omp parallel default(firstprivate) shared(v)
            k = mode
            !$omp end parallel
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["config::step"]

    assert summary.is_known()
    assert not summary.variables
    assert summary.changed_dummies == {"v"}


# ``reset`` sets only its dummy, beside the OpenMP directives
# ``{in_module}`` of its module and ``{in_routine}`` of its own.
RESET_BESIDE_DIRECTIVES = dedent("""\
    module kernels
      implicit none
      integer :: table(4) = 0
    {in_module}
    contains
      subroutine reset(v)
        integer, intent(out) :: v
    {in_routine}
        v = 0
      end subroutine
      subroutine other(v)
        integer, intent(out) :: v
        v = 1
        table = 1
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("in_module", "in_routine"),
    [
        pytest.param("  !$omp declare target(table)", "", id="declare target"),
        pytest.param(
            "  !$omp declare target enter(table) device_type(host)",
            "",
            id="declare target clauses",
        ),
        pytest.param("", "    !$omp declare target", id="declare target own"),
        pytest.param(
            "", "    !$omp declare simd(reset) notinbranch", id="declare simd"
        ),
        pytest.param(
            "  !$omp requires atomic_default_mem_order(seq_cst)",
            "",
            id="requires",
        ),
        pytest.param(
            "  !$omp requires reverse_offload", "", id="requires flag"
        ),
    ],
)
def test_declaring_directive_changes_nothing(in_module, in_routine):
    source = RESET_BESIDE_DIRECTIVES.format(
        in_module=in_module, in_routine=in_routine
    )

    summary = summarize_changes([source])["kernels::reset"]

    assert summary.is_known()
    assert not summary.variables


@pytest.mark.parametrize(
    ("in_module", "in_routine"),
    [
        pytest.param(
            "",
            "    !$omp declare variant(other) match(construct={parallel})",
            id="routine",
        ),
        pytest.param(
            "  !$omp declare variant(reset: other) match(construct={parallel})",
            "",
            id="module",
        ),
    ],
)
def test_declare_variant_gives_reason(in_module, in_routine):
    source = RESET_BESIDE_DIRECTIVES.format(
        in_module=in_module, in_routine=in_routine
    )

    summary = summarize_changes([source])["kernels::reset"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRECOGNIZED_STATEMENT
    }


def test_openmp_only_call_can_change_counter_through_imported_interface():
    interface = (RESIDENT / "private_arrays/dispatch.f90").read_text()
    caller = dedent("""\
        module lines
        contains
          integer function width()
            use expose, only: read_width => stable
            width = 1
            !$ width = read_width(1)
          end function
        end module
        """)
    summaries = summarize_changes([interface, caller])
    assert summaries["lines::width"].changes_nothing()
    assert summaries.with_openmp["lines::width"].may_change(
        Variable("expose", "calls"), aliased=False
    )
    for reading in (summaries, summaries.with_openmp):
        assert reading["$external::stable"].changes_nothing()


# ``step`` runs ``{body}``, where ``mode``, ``other`` and ``after`` are
# module variables.
STEP_OF_BODY = dedent("""\
    module settings
      implicit none
      integer :: mode = 1, other = 1, after = 1
    end module
    module config
      use settings
      implicit none
    contains
      subroutine step(v)
        integer, intent(out) :: v
        integer :: i, k
    {body}
        v = 0
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("body", "changed"),
    [
        pytest.param(
            """\
            !$omp parallel default(private)
            k = mode
            !$omp end parallel
            k = other""",
            {"mode"},
            id="named",
        ),
        pytest.param(
            """\
            !$omp parallel default(private) shared(mode)
            k = mode
            !$omp end parallel""",
            set(),
            id="shared",
        ),
        pytest.param(
            """\
            !$omp parallel default(private) shared(mode, other)
            mode = 2
            k = other
            !$omp end parallel""",
            {"mode"},
            id="shared but changed",
        ),
        pytest.param(
            """\
            !$omp parallel do default(private)
            do i = 1, 2
              k = mode
            end do
            k = other""",
            {"mode"},
            id="do",
        ),
        pytest.param(
            """\
            !$omp parallel do default(private)
            do 10 i = 1, 2
              k = mode
            10 continue
            k = other""",
            {"mode"},
            id="labeled do",
        ),
        pytest.param(
            """\
            !$omp parallel default(private)
            do i = 1, 2
              k = mode
            end do
            !$omp end parallel
            k = other""",
            {"mode"},
            id="around do",
        ),
        pytest.param(
            """\
            if (k == 0) then
              !$omp parallel default(private)
              if (k == 0) k = mode
              !$omp end parallel
            end if
            k = other""",
            {"mode"},
            id="in if",
        ),
        pytest.param(
            """\
            !$omp parallel default(private)
            !$omp parallel
            k = mode
            !$omp end parallel
            k = other
            !$omp endparallel
            k = after""",
            {"mode", "other"},
            id="nested",
        ),
    ],
)
def test_default_private_changes_what_construct_names(body, changed):
    source = STEP_OF_BODY.format(body=indent(dedent(body), "    "))

    summary = summarize_changes([source])["config::step"]

    assert summary.is_known()
    assert summary.variables == {Variable("settings", name) for name in changed}


@pytest.mark.parametrize("clauses", ["default(private)", "private(gp, mode)"])
def test_private_clauses_change_procedure_pointer_that_construct_names(
    clauses,
):
    source = dedent(f"""\
        module config
          implicit none
          integer :: mode = 0
          procedure(sub_i), pointer :: gp => null()
          abstract interface
            subroutine sub_i()
            end subroutine
          end interface
        contains
          subroutine step(v)
            integer, intent(inout) :: v
            !$omp parallel {clauses} shared(v)
            if (associated(gp)) mode = 1
            !$omp end parallel
          end subroutine
        end module
        """)

    summary = summarize_changes([source])["config::step"]

    assert summary.is_known()
    assert summary.variables == {
        Variable("config", "gp"),
        Variable("config", "mode"),
    }


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            """\
            !$omp parallel default(private)
            k = mode""",
            id="no end",
        ),
        pytest.param(
            """\
            !$omp parallel do default(private)
            k = mode""",
            id="no loop",
        ),
    ],
)
def test_default_private_without_extent_gives_reason(body):
    source = STEP_OF_BODY.format(body=indent(dedent(body), "    "))

    summary = summarize_changes([source])["config::step"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRECOGNIZED_STATEMENT
    }


def test_openmp_directive_that_does_not_end_gives_reason():
    directive = dedent("""\
            !$omp parallel shared(n) &
            n = 1""")
    source = STEP_AFTER_DIRECTIVE.format(directive=indent(directive, "    "))

    summary = summarize_changes([source])["config::step"]

    assert summary.reasons == {
        Reason(
            "config::step",
            ReasonKind.UNRECOGNIZED_STATEMENT,
            "has an OpenMP directive that does not end: "
            "!$omp parallel shared(n) &",
        )
    }


@pytest.mark.parametrize(
    "directive",
    [
        pytest.param("!$acc parallel loop", id="OpenACC construct"),
        # It changes `mode` to the device's copy with no statement doing it.
        pytest.param("!$acc update self(mode)", id="OpenACC update"),
        pytest.param("!$ACC KERNELS", id="upper case"),
        pytest.param("!$dir ivdep", id="other sentinel"),
    ],
)
def test_directive_of_other_sentinel_than_openmp_gives_reason(directive):
    source = STEP_AFTER_DIRECTIVE.format(
        directive="    " + directive + "\n    !$omp parallel"
    )

    summary = summarize_changes([source])["config::step"]

    assert summary.reasons == {
        Reason(
            "config::step",
            ReasonKind.UNRECOGNIZED_STATEMENT,
            "has a directive that is not OpenMP's: " + directive,
        )
    }


@pytest.mark.parametrize(
    "directive",
    [
        pytest.param("    !$OMP PARALLEL", id="upper case"),
        pytest.param(
            "    !$omp parallel &\n    !$omp& shared(n)", id="continued"
        ),
        # `configure` leaves these in the sources that `specialize` reads.
        pytest.param(
            "    !$fort private(n)\n    !$omp parallel", id="own directive"
        ),
    ],
)
def test_openmp_or_own_directive_is_no_directive_of_other_sentinel(directive):
    source = STEP_AFTER_DIRECTIVE.format(directive=directive)

    assert summarize_changes([source])["config::step"].is_known()


@pytest.mark.parametrize(
    "opening",
    [
        "!$omp declare",
        dedent("""\
        !$omp decl&
        !$omp&are"""),
    ],
)
def test_declared_reduction_gives_reason(opening):
    declaring = dedent("""\
        module reductions
          implicit none
          !$omp declare reduction(+ : logical : omp_out = omp_out .or. omp_in)
        end module
        """)
    source = STEP_AFTER_DIRECTIVE.format(
        directive="    !$omp parallel reduction(+: s)"
    )

    declaring = declaring.replace("!$omp declare", opening)
    summary = summarize_changes([declaring, source])["config::step"]

    assert {reason.kind for reason in summary.reasons} == {
        ReasonKind.UNRECOGNIZED_STATEMENT
    }


def test_two_routines_of_one_qualified_name_are_refused():
    source = dedent("""\
        subroutine f()
        end subroutine
        """)

    with pytest.raises(ValueError, match=r"\$external::f"):
        summarize_changes([source, source])


def test_statement_changes_follow_calls():
    summaries = summarize_changes([MUTUAL])
    (even,) = (
        routine
        for routine in list_routines(parse_fortran(MUTUAL))
        if routine.qualified == "ping::even"
    )
    scopes = Scopes(even, Names(even, summaries.modules))
    (call,) = (node for node in walk(even.node) if kind_of(node) == "Call_Stmt")

    changes = summaries.list_statement_changes(call, scopes)

    assert changes.variables == {Variable("ping", "a"), Variable("ping", "b")}
    assert not changes.reasons


def test_openmp_directive_changes_by_line_opening_it():
    source = STEP_AFTER_DIRECTIVE.format(directive=CONTINUED)
    summaries = summarize_changes([source])
    (step,) = (
        routine
        for routine in list_routines(parse_fortran(source))
        if routine.qualified == "config::step"
    )
    scopes = Scopes(step, Names(step, summaries.modules))
    opening, _, continuing, _ = (
        node for node in walk(step.node) if kind_of(node) == "Comment"
    )

    assert summaries.list_statement_changes(opening, scopes).reasons
    assert not summaries.list_statement_changes(continuing, scopes).reasons


@pytest.mark.skipif(
    ELMM_CONFIGURED is None, reason="ELMM_CONFIGURED names no sources"
)
def test_elmm_assumed_routines_have_known_summaries():
    description = tomllib.loads(
        (ROOT / "benchmarks/elmm/master.toml").read_text()
    )
    summaries = summarize_changes(
        (
            path.read_text()
            for path in sorted(Path(ELMM_CONFIGURED or "").glob("*.f90"))
        ),
        description.get("outside_code", ()),
    )

    assumed = [
        qualified
        for assumption in description["assume"]
        for name in assumption["routines"]
        for qualified in summaries
        if qualified.endswith("::" + name.lower())
    ]

    # Each of them has one summary.
    assert len(assumed) == sum(
        len(assumption["routines"]) for assumption in description["assume"]
    )
    reasons = {
        reason
        for qualified in assumed
        for reason in summaries[qualified].reasons
        | summaries.with_openmp[qualified].reasons
    }
    assert not reasons


COUNTERS = dedent("""\
    module counters
      implicit none
      integer :: ints = 0, reals = 0
      interface pick
        module procedure pick_int, pick_real
      end interface
    contains
      subroutine pick_int(x)
        integer, intent(in) :: x
        ints = ints + x
      end subroutine
      subroutine pick_real(x)
        real, intent(in) :: x
        reals = reals + 1
      end subroutine
    end module
    """)


SHAPES = (RESIDENT / "change_summaries/shapes.f90").read_text()


def test_bound_function_writes_through_visible_keyword_by_position():
    source = RESIDENT / "application/binding_interface.f90"
    summaries = summarize_changes([source.read_text()])

    for caller in ("counters::advance", "counters::clear"):
        assert summaries[caller].is_known()
    assert summaries["counters::advance"].variables == {
        Variable("counters", "x")
    }
    assert summaries["counters::clear"].variables == {Variable("counters", "x")}


def test_outside_binding_passes_object_at_named_dummy():
    source = dedent("""\
        module work
          type box
          contains
            procedure, pass(self) :: update => put
          end type
          interface
            subroutine put(n, self, values)
              import box
              integer, intent(in) :: n
              class(box), intent(inout) :: self
              integer, intent(out) :: values
            end subroutine
          end interface
          type(box) :: b
          integer :: n, a
        contains
          subroutine step()
            call b%update(n, values=a)
          end subroutine
        end module
        """)
    summary = summarize_changes([source], outside_code=["put"])["work::step"]
    assert summary.is_known()
    assert summary.variables == {Variable("work", "a"), Variable("work", "b")}


def test_type_bound_call_runs_every_binding_of_its_name():
    source = dedent("""\
        module user
          use shapes, only: shape, board
          implicit none
        contains
          subroutine s(other)
            class(shape), intent(inout) :: other
            integer :: k
            call board%grow(1)
            call other%grow(by=2)
            k = board%count()
          end subroutine
        end module
        """)

    summaries = summarize_changes([SHAPES, source])

    assert summaries["user::s"].is_known()
    assert summaries["user::s"].variables == {
        Variable("shapes", "board"),
        Variable("shapes", "grown"),
        Variable("shapes", "shrunk"),
    }
    assert summaries["user::s"].changed_dummies == {"other"}


# A generic `set` of another module than the one that holds the call.
OTHER_SET = dedent("""\
    module other
      implicit none
      integer :: mode = 1
      interface set
        module procedure set_integer
      end interface
    contains
      subroutine set_integer(k)
        integer, intent(in) :: k
        mode = k
      end subroutine
    end module
    """)

OPERATORS = dedent("""\
    module vectors
      implicit none
      integer :: added = 0, twiced = 0
      type :: vec
        real :: x = 0
      end type
      interface operator(+)
        module procedure add
      end interface
      interface operator(.twice.)
        module procedure twice
      end interface
    contains
      function add(a, b) result(c)
        type(vec), intent(in) :: a, b
        type(vec) :: c
        added = added + 1
        c%x = a%x + b%x
      end function
      function twice(a) result(c)
        type(vec), intent(in) :: a
        type(vec) :: c
        twiced = twiced + 1
        c%x = 2 * a%x
      end function
    end module
    """)


# A call of an MPI routine beside `use mpi`, which no source holds.
BROADCAST = dedent("""\
    module exchange
      use mpi
      implicit none
      integer :: buffer(8) = 0, count = 8, mode = 1
    contains
      subroutine s()
        integer :: ierr
        call mpi_bcast(buffer, count, mpi_integer, 0, mpi_comm_world, ierr)
      end subroutine
    end module
    """)


def test_routine_of_module_that_no_source_holds_changes_its_arguments():
    summaries = summarize_changes([BROADCAST], ("MPI_*",))

    assert summaries["exchange::s"].is_known()
    assert summaries["exchange::s"].variables == {
        Variable("exchange", "buffer"),
        Variable("exchange", "count"),
    }
    assert summaries.handed.may_keep(Variable("exchange", "buffer"), False)
    assert not summaries.handed.may_keep(Variable("exchange", "mode"), False)


@pytest.mark.parametrize(
    ("use", "outside_code"),
    [
        pytest.param("use lib", (), id="no patterns"),
        pytest.param("use lib", ("lib_*",), id="patterns match neither"),
        pytest.param("", (), id="no module"),
    ],
)
def test_intrinsic_function_beside_module_that_brings_no_such_name(
    use, outside_code
):
    # `lib` brings neither `size` nor `max`: they are intrinsics, which change
    # and keep none of their arguments.
    source = dedent("""\
        module user
          {use}
          implicit none
          integer :: a(4) = 0, n = 0, y = 1, z = 2
        contains
          subroutine s()
            n = size(a) + max(y, z)
          end subroutine
        end module
        """).format(use=use)

    summaries = summarize_changes([source], outside_code)

    assert summaries["user::s"].is_known()
    assert summaries["user::s"].variables == {Variable("user", "n")}
    assert summaries.handed.variables == set()


C_SORT = (RESIDENT / "change_summaries/sorting.f90").read_text()


def test_bind_c_interface_without_body_is_outside_code():
    summaries = summarize_changes([C_SORT])

    assert summaries["sorting::fill"].is_known()
    assert summaries["sorting::fill"].variables == {
        Variable("sorting", "keys"),
        Variable("sorting", "compared"),
    }


def test_routine_handed_to_outside_code_counts_as_called_by_it():
    summaries = summarize_changes([C_SORT])

    assert summaries.handed.routines == {"sorting::compare"}
    assert summaries.handed.may_keep(Variable("sorting", "keys"), True)
    assert summaries["sorting::sort"].is_known()
    assert summaries["sorting::sort"].variables == {
        Variable("sorting", "compared")
    }


def test_variable_handed_through_dummy_argument_is_kept():
    source = dedent("""\
        module exchange
          use mpi
          implicit none
          integer :: field(8) = 0
        contains
          subroutine receive(a)
            integer, intent(inout) :: a(:)
            integer :: request, ierr
            call mpi_irecv(a, 8, mpi_integer, 0, 0, mpi_comm_world, request, ierr)
          end subroutine
          subroutine s()
            call receive(field)
          end subroutine
        end module
        """)

    summaries = summarize_changes([source], ("MPI_*",))

    assert summaries.handed.may_keep(Variable("exchange", "field"), False)


def test_dummy_routine_handed_to_outside_code_makes_its_calls_unknown():
    source = dedent("""\
        module app
          use lib
          implicit none
          integer :: mode = 1
        contains
          subroutine callback()
            mode = 2
          end subroutine
          subroutine register(f)
            external :: f
            call lib_register(f)
          end subroutine
          subroutine run()
            call lib_run()
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert not summaries["app::run"].is_known()


def test_binding_of_type_extending_outside_type_is_outside_code():
    source = dedent("""\
        module app
          use lib, only: base
          implicit none
          type, extends(base) :: mine
            integer :: k = 1
          end type
          type :: other
          contains
            procedure :: go => other_go
          end type
          type(mine), target :: state
        contains
          subroutine other_go(self)
            class(other), intent(in) :: self
          end subroutine
          subroutine s()
            call state%go()
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["app::s"].variables == {Variable("app", "state")}
    assert summaries.handed.may_keep(Variable("app", "state"), False)


def test_outside_assignment_keeps_derived_operands_through_pointers_only():
    # Once the routine of `assignment(=)` returns, only a pointer to `kept`,
    # which has TARGET, may stay; `count = count + 1` runs none.
    source = dedent("""\
        module app
          use lib, only: handle
          implicit none
          type(handle), target :: kept
          type(handle) :: plain
          integer :: count = 0
        contains
          subroutine s(h)
            type(handle), intent(in) :: h
            kept = h
            plain = h
            count = count + 1
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries.handed.may_keep(Variable("app", "kept"), True)
    assert not summaries.handed.may_keep(Variable("app", "plain"), False)
    assert not summaries.handed.may_keep(Variable("app", "count"), False)


# Beside a wholesale USE of a module that no source holds, the variables of
# `settings` resolve only through the origins of their names.
SETTINGS_BESIDE_LIB = dedent("""\
    module settings
      implicit none
      integer :: mode = 1
      logical :: flag = .false.
    end module
    """)


def test_intrinsic_operations_beside_outside_module_run_no_outside_code():
    # Intrinsic assignment and intrinsic operators on intrinsic types have no
    # generic interface of their own: no routine of `lib` runs for them.
    source = dedent("""\
        module app
          use settings
          use lib
          implicit none
        contains
          subroutine on_event() bind(c)
            flag = .true.
          end subroutine
          subroutine check(k)
            integer, intent(out) :: k
            k = 0
            mode = 0
            if (mode <= 0 .and. .not. flag) k = 1
          end subroutine
        end module
        """)

    summaries = summarize_changes([SETTINGS_BESIDE_LIB, source])

    assert not summaries.handed.may_keep(Variable("settings", "mode"), False)
    assert not summaries.handed.may_keep(Variable("settings", "flag"), False)

    # No statement of `check` runs `on_event`, which outside code may call.
    check = next(
        routine
        for routine in list_routines(parse_fortran(source))
        if routine.qualified == "app::check"
    )
    scopes = Scopes(check, Names(check, summaries.modules))
    assert all(
        Variable("settings", "flag")
        not in summaries.list_statement_changes(statement, scopes).variables
        for statement in list_own_statements(check)
    )


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("k = merge(1, 0, shared + flag)", id="operator"),
        pytest.param("k = shared", id="assignment"),
    ],
)
def test_operation_without_intrinsic_meaning_may_keep_targets_of_operands(
    statement,
):
    # `lib` may give `+` for two LOGICAL operands, or assignment of a LOGICAL
    # to an INTEGER, a routine of its own, which may keep a pointer to the
    # TARGET `shared`.
    source = dedent("""\
        module app
          use settings
          use lib
          implicit none
          logical, target :: shared = .false.
        contains
          subroutine s(k)
            integer, intent(out) :: k
            {statement}
          end subroutine
        end module
        """).format(statement=statement)

    summaries = summarize_changes([SETTINGS_BESIDE_LIB, source])

    assert summaries.handed.may_keep(Variable("app", "shared"), True)
    assert not summaries.handed.may_keep(Variable("settings", "flag"), False)


# A generic `set` of the sources, which a module that no source holds may
# extend with routines of its own.
ARRAYS_WITH_SET = dedent("""\
    module kinds
      implicit none
      integer, parameter :: rp = kind(1.0d0)
    end module
    module arrays
      use kinds
      implicit none
      interface set
        module procedure set_1d
      end interface
    contains
      subroutine set_1d(to, from)
        real(rp), intent(out) :: to(:)
        real(rp), intent(in) :: from
        to = from
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("declarations", "kept"),
    [
        pytest.param(
            "real(rp) :: field(4), value = 1",
            False,
            id="source routine matches",
        ),
        pytest.param("real :: field(4), value = 1", True, id="other kind"),
        pytest.param(
            "real(rp) :: field(len('..')), value = 1",
            True,
            id="uncertain rank for generic resolution",
        ),
        pytest.param(
            "real(rp) :: field(merge(4,3,.true..and..false.)), value = 1",
            True,
            id="adjacent dots in logical expression",
        ),
        pytest.param(
            "real(rp) :: field(len(')..'),4), value = 1",
            True,
            id="parenthesis in character literal",
        ),
        pytest.param(
            "real(rp) :: field(4, 4), value = 1", True, id="other rank"
        ),
    ],
)
def test_generic_call_that_routine_of_sources_matches_runs_no_outside_code(
    declarations, kept
):
    # Routines of one generic interface must differ in the type, kind or
    # rank of an argument: where `set_1d` takes the call's arguments, no
    # routine of `lib` that extends `set` takes them too.
    # `lib` may bring any name, as the pattern says.
    source = dedent("""\
        module app
          use kinds
          use arrays
          use lib
          implicit none
          {declarations}
        contains
          subroutine s()
            call set(field, value)
          end subroutine
        end module
        """).format(declarations=declarations)

    summaries = summarize_changes([ARRAYS_WITH_SET, source], ("*",))

    assert summaries.handed.may_keep(Variable("app", "value"), False) == kept


@pytest.mark.parametrize("alias", ["alias", "value"])
@pytest.mark.parametrize(
    ("type_spec", "kept"), [("integer", True), ("real(rp)", False)]
)
def test_generic_call_uses_associate_selector_type(alias, type_spec, kept):
    source = dedent(f"""\
        module app
          use arrays
          use lib, only: set
          implicit none
          real(rp) :: field(4), value = 1
          {type_spec} :: different = 42
        contains
          subroutine s()
            associate({alias} => different)
              call set(field, {alias})
            end associate
          end subroutine
        end module
        """)

    summaries = summarize_changes([ARRAYS_WITH_SET, source], ("*",))
    variable = Variable("app", "different")
    assert (variable in summaries["app::s"].variables) == kept
    assert summaries.handed.may_keep(variable, False) == kept


@pytest.mark.parametrize(
    ("argument", "kept"), [("local", True), ("value", False)]
)
def test_generic_call_resolves_kind_in_declaring_scope(argument, kept):
    source = dedent(f"""\
        module app
          use arrays
          use lib, only: set
          implicit none
          real(rp) :: field(4), value = 1
        contains
          subroutine s()
            block
              integer, parameter :: rp = kind(1.0)
              real(rp) :: local
              local = 1
              call set(field, {argument})
            end block
          end subroutine
        end module
        """)

    summaries = summarize_changes([ARRAYS_WITH_SET, source], ("*",))
    assert summaries.handed.may_keep(Variable("app", "field"), False) == kept


def test_renamed_c_loc_hands_its_argument():
    source = dedent("""\
        module app
          use iso_c_binding, only: c_ptr, address => c_loc
          implicit none
          integer, target :: buffer(4) = 0
          type(c_ptr) :: kept
        contains
          subroutine keep()
            kept = address(buffer)
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries.handed.may_keep(Variable("app", "buffer"), False)


def test_pointer_of_outside_code_hands_its_target():
    source = dedent("""\
        module app
          use hooks, only: hook
          implicit none
          integer, target :: mode = 1
        contains
          subroutine attach()
            hook => mode
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries.handed.may_keep(Variable("app", "mode"), True)


LISTED_OUTSIDE = dedent("""\
    module exchange
      implicit none
      integer :: field(8) = 0, count = 8, mode = 1
      interface
        subroutine MPI_Send(buf, count, ierror)
          integer :: buf(*)
          integer, intent(in) :: count
          integer :: ierror
        end subroutine
        subroutine custom(k)
          integer :: k
        end subroutine
      end interface
    contains
      subroutine send()
        integer :: ierr
        call MPI_Send(field, count, ierr)
      end subroutine
      subroutine other()
        call custom(mode)
      end subroutine
    end module
    """)


def test_interface_that_description_lists_as_outside_code_is_outside_code():
    summaries = summarize_changes([LISTED_OUTSIDE], outside_code=["MPI_*"])

    assert summaries["exchange::send"].is_known()
    assert summaries["exchange::send"].variables == {
        Variable("exchange", "field")
    }
    assert summaries.handed.may_keep(Variable("exchange", "field"), False)
    assert not summaries.handed.may_keep(Variable("exchange", "mode"), False)
    assert not summaries["exchange::other"].is_known()


def test_binding_of_closed_source_type_runs_no_outside_code():
    source = dedent("""\
        module app
          use lib, only: lib_t
          implicit none
          integer :: visited = 0
          type :: list
          contains
            procedure :: for_each
          end type
          type(list) :: items
        contains
          subroutine for_each(self, f)
            class(list), intent(in) :: self
            external :: f
          end subroutine
          subroutine visit()
            visited = visited + 1
          end subroutine
          subroutine s()
            call items%for_each(visit)
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries.handed.routines == set()
    assert summaries["app::s"].variables == set()


def test_bind_c_variable_may_change_in_any_call_of_outside_code():
    source = dedent("""\
        module m
          use iso_c_binding, only: c_int
          implicit none
          integer(c_int), bind(c, name='mode') :: mode = 1
          interface
            subroutine poke() bind(c)
            end subroutine
          end interface
        contains
          subroutine s()
            call poke()
          end subroutine
        end module
        """)

    summaries = summarize_changes([source])

    assert summaries["m::s"].variables == {Variable("m", "mode")}
    assert summaries.handed.may_keep(Variable("m", "mode"), False)


# The declarations and the body of `s(h, k)`, whose integer `k` has
# INTENT(OUT); `h` has INTENT(IN) unless they declare it.
@pytest.mark.parametrize(
    ("declarations", "body", "finalized"),
    [
        pytest.param("", "k = 0", False, id="intrinsic types only"),
        pytest.param("type(handle) :: x", "", True, id="local"),
        pytest.param("type(handle), save :: x", "", False, id="saved local"),
        pytest.param(
            "",
            "block\n  type(handle) :: x\nend block",
            True,
            id="local of block",
        ),
        pytest.param(
            "type(handle), intent(out) :: h", "", True, id="intent(out) dummy"
        ),
        pytest.param(
            "type(handle), intent(inout) :: h",
            "",
            False,
            id="intent(inout) dummy",
        ),
    ],
)
def test_routine_end_runs_outside_code_where_it_may_finalize_object(
    declarations, body, finalized
):
    # `lib` brings `handle`, whose FINAL binding may be outside code.
    if ":: h" not in declarations:
        declarations = "type(handle), intent(in) :: h\n" + declarations
    source = dedent("""\
        module app
          use settings
          use lib, only: handle
          implicit none
        contains
          subroutine on_event() bind(c)
            flag = .true.
          end subroutine
          subroutine s(h, k)
            integer, intent(out) :: k
        {declarations}
        {body}
          end subroutine
        end module
        """).format(
        declarations=indent(declarations, " " * 4),
        body=indent(body, " " * 4),
    )

    summary = summarize_changes([SETTINGS_BESIDE_LIB, source])["app::s"]

    assert (Variable("settings", "flag") in summary.variables) == finalized


# Generic bindings of `operator(+)`, which takes two objects of `base`, and
# of assignment of an integer to one.
BASE_WITH_OPERATIONS = dedent("""\
    module types
      implicit none
      integer :: count = 0
      type :: base
      contains
        procedure :: add
        procedure :: assign
        generic :: operator(+) => add
        generic :: assignment(=) => assign
      end type
    contains
      integer function add(x, y)
        class(base), intent(in) :: x, y
        count = count + 1
        add = 0
      end function
      subroutine assign(x, y)
        class(base), intent(inout) :: x
        integer, intent(in) :: y
        count = count + y
      end subroutine
    end module
    """)


@pytest.mark.parametrize(
    ("statement", "changed"),
    [
        pytest.param(
            "k = k + 1", {Variable("user", "k")}, id="integer operands"
        ),
        pytest.param(
            "k = a + b",
            {Variable("user", "k"), Variable("types", "count")},
            id="operands of base",
        ),
        pytest.param(
            "print *, [(i, i=1,a+b)]",
            {Variable("types", "count")},
            id="implied DO bound",
        ),
    ],
)
def test_defined_operation_runs_only_where_intrinsic_one_takes_no_operands(
    statement, changed
):
    # A defined `operator(+)` cannot take two integer scalars, which the
    # intrinsic `+` takes, nor a defined assignment an integer to an integer
    # (Fortran 2018, 15.4.3.4.2 and 15.4.3.4.3).
    source = dedent("""\
        module user
          use types, only: base
          implicit none
          integer :: k = 0
        contains
          subroutine s(a, b)
            class(base), intent(in) :: a, b
            integer :: i
            {statement}
          end subroutine
        end module
        """).format(statement=statement)

    summary = summarize_changes([BASE_WITH_OPERATIONS, source])["user::s"]

    assert summary.is_known()
    assert summary.variables == changed


# A function of the sources with the name of an intrinsic one.
FUNCS = dedent("""\
    module funcs
      implicit none
    contains
      logical function any(mask)
        logical, intent(in) :: mask(:)
        any = .true.
      end function
    end module
    """)


@pytest.mark.parametrize(
    ("uses", "runs"),
    [
        pytest.param("", False, id="intrinsic any"),
        pytest.param("use funcs", True, id="any of a source"),
    ],
)
@pytest.mark.parametrize("outside_code", [(), ("lib_*",)])
def test_operand_of_intrinsic_function_has_its_result_type(
    uses, runs, outside_code
):
    # `any` gives a LOGICAL, so `.and.` is the intrinsic operator, which runs
    # no routine of `lib`; a function of the sources may give another type.
    source = dedent("""\
        module app
          use settings
          use lib
          {uses}
          implicit none
        contains
          subroutine on_event() bind(c)
            flag = .true.
          end subroutine
          subroutine anyuse(k, a)
            integer, intent(out) :: k
            integer, intent(in) :: a(3)
            k = 0
            if (any(a > 0) .and. mode > 0) k = 1
          end subroutine
        end module
        """).format(uses=uses)

    summaries = summarize_changes(
        [SETTINGS_BESIDE_LIB, FUNCS, source], outside_code
    )

    anyuse = next(
        routine
        for routine in list_routines(parse_fortran(source))
        if routine.qualified == "app::anyuse"
    )
    scopes = Scopes(anyuse, Names(anyuse, summaries.modules))
    statement = next(
        statement
        for statement in list_own_statements(anyuse)
        if kind_of(statement) == "If_Stmt"
    )
    changes = summaries.list_statement_changes(statement, scopes)
    assert (Variable("settings", "flag") in changes.variables) == runs


PROCEDURE_DECLARATIONS = dedent("""\
    module m
      implicit none
      integer :: k = 0, buf(4) = 0
      abstract interface
        subroutine work_i(n)
          integer, intent(in) :: n
        end subroutine
        subroutine send_i(b, n)
          integer, intent(in) :: b(*), n
        end subroutine
      end interface
      procedure(work_i) :: work
      procedure(send_i) :: mpi_send
    contains
      subroutine s_work()
        call work(1)
      end subroutine
      subroutine s_send()
        call mpi_send(buf, 4)
      end subroutine
    end module
    subroutine work(n)
      use m, only: k
      integer, intent(in) :: n
      k = n
    end subroutine
    """)


def test_described_outside_code_of_procedure_declaration_is_handed_arguments():
    summary = summarize_changes([PROCEDURE_DECLARATIONS], ["MPI_*"])[
        "m::s_send"
    ]

    assert summary.is_known()
    assert summary.handed.may_keep(Variable("m", "buf"), False)
    assert not summary.may_change(Variable("m", "buf"), aliased=False)


# Namelist objects that the scope of their group does not declare, and names
# that held modules bring beside USE statements of modules that no source
# holds (`outside` and `mpi`).
BESIDE_OUTSIDE = (RESIDENT / "change_summaries/beside_outside.f90").read_text()


@pytest.mark.parametrize(
    ("routine", "variables"),
    [
        # A namelist READ changes the objects of its group, not the group.
        ("config::read_config", {Variable("settings", "mode")}),
        ("config::bump", {Variable("settings", "mode")}),
        ("reader::read_mode", {Variable("settings", "mode")}),
        ("stepping::step", set()),
        ("user::total", set()),
    ],
)
def test_names_beside_outside_modules_and_namelists_are_summarized(
    routine, variables, mpi_patterns
):
    summaries = summarize_changes([BESIDE_OUTSIDE], mpi_patterns)

    assert summaries[routine].is_known()
    assert summaries[routine].variables == variables
    assert not summaries.handed.may_keep(Variable("grid", "f"), False)
    assert not summaries.handed.may_keep(Variable("settings", "mode"), False)


# `inspect` hands `set` of `settings` to `run_it` beside `use outside`.
HANDING_SET = dedent("""\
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


@pytest.mark.parametrize(
    "outside_code",
    [
        pytest.param(("run_it", "ext"), id="patterns of its names"),
        # `set` may be that of `settings` or one of `outside`.
        pytest.param(("run_it", "ext", "set"), id="a pattern names set"),
    ],
)
def test_routine_handed_beside_outside_module_is_run(outside_code):
    summaries = summarize_changes([SETTINGS, HANDING_SET], outside_code)

    assert summaries["config::inspect"].is_known()
    assert summaries["config::inspect"].variables == {
        Variable("settings", "mode")
    }
    assert summaries.handed.described_routines == {"settings::set"}


# A call of an MPI routine that hands names that only `mpi` brings, beside a
# TARGET that no call hands.
RECEIVING = dedent("""\
    module m
      use mpi
      implicit none
      integer :: w(4) = 0
      integer, target :: t = 1
    contains
      subroutine s()
        integer :: req, ierr
        call mpi_irecv(w, 4, mpi_integer, 0, 0, mpi_comm_world, req, ierr)
      end subroutine
    end module
    """)


def test_names_only_outside_module_brings_are_handed_as_its_own():
    handed = summarize_changes([RECEIVING], ("MPI_*",)).handed

    assert not handed.aliased
    assert not handed.may_keep(Variable("m", "t"), True)
    assert Variable("m", "w") in handed.variables
    assert Variable("m::s", "mpi_integer") not in handed.variables
    assert Variable("m::s", "mpi_comm_world") not in handed.variables


def test_program_keeps_all_locals_but_data_only_keeps_named_variable():
    source = (RESIDENT / "change_summaries/saved_locals.f90").read_text()
    summaries = summarize_changes([source])
    assert summaries["$program::check"].variables == {
        Variable("$program::check", "i")
    }
    assert summaries["$external::run"].variables == {
        Variable("$external::run", "state")
    }


@pytest.mark.parametrize(
    ("sources", "routine", "expected", "outside_code"),
    [
        pytest.param(
            [SETTINGS],
            "settings::set",
            {Variable("settings", "mode")},
            (),
            id="module_variable_change_is_summarized",
        ),
        pytest.param(
            [STEP],
            "config::step::inner",
            {Variable("config::step", "k")},
            (),
            id="host_variable_change_from_internal_routine_is_summarized",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: x = 1
                    contains
                      subroutine s(d)
                        integer, target :: d
                        integer, pointer :: p
                        p => d
                        p = 3
                      end subroutine
                      subroutine caller()
                        call s(x)
                      end subroutine
                    end module
                    """)
            ],
            "m::caller",
            {Variable("m", "x")},
            (),
            id="target_dummy_changed_aliased_changes_actual",
        ),
        pytest.param(
            [
                dedent("""\
                    module report
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine check(k)
                        integer, intent(in) :: k
                        if (k > mode) stop 1
                        print *, k
                        write (*, *) k
                        !$omp parallel do
                        do mode = 1, k
                        end do
                        !$omp end parallel do
                      end subroutine
                    end module
                    """)
            ],
            "report::check",
            {Variable("report", "mode")},
            (),
            id="statements_that_change_nothing_give_no_reason",
        ),
        pytest.param(
            [
                SETTINGS,
                dedent("""\
                    module config
                      use settings, only: m2 => mode
                      implicit none
                    contains
                      subroutine step()
                        m2 = 2
                      end subroutine
                    end module
                    """),
            ],
            "config::step",
            {Variable("settings", "mode")},
            (),
            id="renamed_module_variable_is_one_variable",
        ),
        pytest.param(
            [
                SETTINGS,
                dedent("""\
                    module config
                      use settings, only: mode
                      implicit none
                    contains
                      subroutine step()
                        associate (m => mode)
                          m = 2
                        end associate
                      end subroutine
                    end module
                    """),
            ],
            "config::step",
            {Variable("settings", "mode")},
            (),
            id="associate_name_changes_variable_of_its_selector",
        ),
        pytest.param(
            [
                dedent("""\
                    module shapes
                      implicit none
                      type point
                        integer :: x, y
                      end type
                      type(point) :: origin
                    contains
                      subroutine reset()
                        origin = point(0, 0)
                      end subroutine
                    end module
                    """)
            ],
            "shapes::reset",
            {Variable("shapes", "origin")},
            (),
            id="structure_constructor_calls_nothing",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: made = 0
                      type point
                        integer :: x
                      end type
                      interface point
                        module procedure make_point
                      end interface
                    contains
                      function make_point(x) result(p)
                        integer, intent(in) :: x
                        type(point) :: p
                        made = made + 1
                        p%x = x
                      end function
                      subroutine caller()
                        type(point) :: q
                        q = point(3)
                      end subroutine
                    end module
                    """)
            ],
            "m::caller",
            {Variable("m", "made")},
            (),
            id="constructor_of_generic_interface_runs_specific_routine",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine caller()
                        character(len=4) :: g, text, y
                        text = 'abcd'
                        y = g(1)
                        y = text(1:2)
                      end subroutine
                    end module
                    character(len=4) function g(n)
                      use m, only: mode
                      integer :: n
                      mode = n
                      g = 'abcd'
                    end function
                    """)
            ],
            "m::caller",
            {Variable("m", "mode")},
            (),
            id="character_function_reference_is_call_and_range_is_substring",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine caller()
                        external :: ext
                        call ext()
                      end subroutine
                    end module
                    subroutine ext()
                      use m, only: mode
                      mode = 2
                    end subroutine
                    """)
            ],
            "m::caller",
            {Variable("m", "mode")},
            (),
            id="routine_declared_external_resolves_to_its_body",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                    contains
                      subroutine s()
                        block
                          integer, save :: n = 0
                          integer :: k
                          k = 1
                          n = n + k
                        end block
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {Variable("m::s", "n")},
            (),
            id="saved_variable_of_block_counts_as_routine_own",
        ),
        pytest.param(
            [
                dedent("""\
                    module ops
                      implicit none
                      integer :: hits = 0
                      type :: w
                        integer :: v = 0
                      end type
                      interface assignment(=)
                        module procedure assign_w
                      end interface
                    contains
                      subroutine assign_w(a, b)
                        type(w), intent(out) :: a
                        type(w), intent(in) :: b
                        hits = hits + 1
                        a%v = b%v
                      end subroutine
                    end module
                    module user
                      implicit none
                    contains
                      subroutine s()
                        block
                          use ops, only: w, assignment(=)
                          type(w) :: x, y
                          x = y
                        end block
                      end subroutine
                    end module
                    """)
            ],
            "user::s",
            {Variable("ops", "hits")},
            (),
            id="defined_assignment_of_block_runs_routine",
        ),
        pytest.param(
            [
                dedent("""\
                    subroutine count()
                      k = 0
                      do i = 1, 3
                        k = k + i
                      end do
                    end subroutine
                    """)
            ],
            "$external::count",
            set(),
            (),
            id="implicit_locals_are_left_out",
        ),
        pytest.param(
            [
                dedent("""\
                    module settings
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine poke(x)
                        integer, intent(inout) :: x
                        x = x + 1
                      end subroutine
                      integer function twice(x)
                        integer, intent(in) :: x
                        twice = 2 * x
                      end function
                    end module
                    module config
                      use settings
                      implicit none
                    contains
                      subroutine step(v)
                        integer, intent(out) :: v
                        integer :: k
                        !$omp parallel default(private)
                        k = twice(mode)
                        call poke(k)
                        !$omp end parallel
                        v = 0
                      end subroutine
                    end module
                    """)
            ],
            "config::step",
            {Variable("settings", "mode")},
            (),
            id="default_private_changes_no_routine_that_construct_names",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                    contains
                      subroutine show(text)
                        character(*), intent(inout) :: text
                        text = 'x'
                      end subroutine
                      subroutine caller()
                        call show('abcdef'(2:3))
                      end subroutine
                    end module
                    """)
            ],
            "m::caller",
            set(),
            (),
            id="literal_substring_as_actual_argument_designates_nothing",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer, allocatable :: a(:), b(:)
                      integer :: rate = 0, n = 4
                    contains
                      subroutine s()
                        call move_alloc(a, b)
                        call system_clock(count_rate=rate)
                        call mvbits(n, 0, 1, rate, 2)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {
                Variable("m", "a"),
                Variable("m", "b"),
                Variable("m", "rate"),
            },
            (),
            id="intrinsic_subroutine_changes_out_and_inout_arguments",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: a(4) = 0, k = 0
                    contains
                      subroutine s()
                        k = rank(a)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {Variable("m", "k")},
            (),
            id="intrinsic_function_changes_nothing",
        ),
        pytest.param(
            [
                COUNTERS,
                dedent("""\
                    module user
                      use counters, only: choose => pick
                      implicit none
                    contains
                      subroutine s()
                        call choose(1)
                      end subroutine
                    end module
                    """),
            ],
            "user::s",
            {
                Variable("counters", "ints"),
                Variable("counters", "reals"),
            },
            (),
            id="generic_interface_runs_each_specific_routine",
        ),
        pytest.param(
            [
                COUNTERS,
                dedent("""\
                    module more
                      use counters, only: pick
                      implicit none
                      integer :: logicals = 0
                      interface pick
                        module procedure pick_logical
                      end interface
                    contains
                      subroutine pick_logical(x)
                        logical, intent(in) :: x
                        logicals = logicals + 1
                      end subroutine
                      subroutine s()
                        call pick(.true.)
                      end subroutine
                    end module
                    """),
            ],
            "more::s",
            {
                Variable("counters", "ints"),
                Variable("counters", "reals"),
                Variable("more", "logicals"),
            },
            (),
            id="generic_interface_extended_by_another_module_runs_both",
        ),
        pytest.param(
            [
                OPERATORS,
                dedent("""\
                    module user
                      use vectors
                      implicit none
                    contains
                      subroutine s(u, v)
                        type(vec), intent(inout) :: u
                        type(vec), intent(in) :: v
                        u = u + .twice. v
                      end subroutine
                    end module
                    """),
            ],
            "user::s",
            {
                Variable("vectors", "added"),
                Variable("vectors", "twiced"),
            },
            (),
            id="defined_and_extended_operators_run_their_routines",
        ),
        pytest.param(
            [
                OPERATORS,
                dedent("""\
                    module user
                      use vectors, only: vec
                      implicit none
                    contains
                      subroutine s(k)
                        integer, intent(inout) :: k
                        k = k + 1
                      end subroutine
                    end module
                    """),
            ],
            "user::s",
            set(),
            (),
            id="intrinsic_operator_without_extension_runs_nothing",
        ),
        pytest.param(
            [
                dedent("""\
                    module checks
                      use iso_c_binding
                      implicit none
                      real(c_double) :: total = 0
                      integer :: mode = 1
                      interface is_bad
                        logical(c_bool) function is_bad_float(x) bind(c, name='isnanf')
                          import :: c_float, c_bool
                          real(c_float), value :: x
                        end function
                        logical(c_bool) function is_bad_double(x) bind(c, name='isnan')
                          import :: c_double, c_bool
                          real(c_double), value :: x
                        end function
                      end interface
                    contains
                      subroutine s()
                        if (is_bad(total)) mode = 2
                      end subroutine
                    end module
                    """)
            ],
            "checks::s",
            {Variable("checks", "mode")},
            (),
            id="generic_interface_of_bind_c_bodies_is_outside_code",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: one = 0, two = 0
                      interface bump
                        module procedure bump_one, bump_two
                      end interface
                    contains
                      subroutine bump_one(a)
                        integer, intent(in) :: a
                        one = one + a
                      end subroutine
                      subroutine bump_two(a, b)
                        integer, intent(in) :: a, b
                        two = two + a + b
                      end subroutine
                      subroutine s()
                        call bump(1, b=2)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {Variable("m", "two")},
            (),
            id="specific_routine_that_cannot_take_arguments_is_left_out",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                    contains
                      integer function last_byte(x)
                        integer, intent(in) :: x
                        character(4) :: bytes
                        integer :: t
                        equivalence (t, bytes)
                        t = x
                        last_byte = ichar(bytes(4:4))
                      end function
                    end module
                    """)
            ],
            "m::last_byte",
            {Variable("m::last_byte", "t")},
            (),
            id="substring_of_equivalenced_variable_calls_nothing",
        ),
        pytest.param(
            [
                dedent("""\
                    module app
                      use lib, only: lib_run
                      implicit none
                      integer :: mode = 1
                      procedure(callback), pointer :: hook => callback
                    contains
                      subroutine callback()
                        mode = 2
                      end subroutine
                      subroutine run()
                        call lib_run()
                      end subroutine
                    end module
                    """)
            ],
            "app::run",
            {Variable("app", "mode")},
            (),
            id="procedure_pointer_target_is_called_by_outside_code",
        ),
        pytest.param(
            [
                dedent("""\
                    module app
                      use lib, only: lib_run
                      implicit none
                      integer :: mode = 1
                      character(*), parameter :: label = 'on_event'
                    contains
                      subroutine on_event() bind(c, name=label)
                        mode = 2
                      end subroutine
                      subroutine run()
                        call lib_run()
                      end subroutine
                    end module
                    """)
            ],
            "app::run",
            {Variable("app", "mode")},
            (),
            id="bind_c_routine_is_called_by_outside_code",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine s()
                        call scale(mode)
                      end subroutine
                    end module
                    subroutine scale(k)
                      integer :: k
                      k = 2 * k
                    end subroutine
                    """)
            ],
            "m::s",
            {Variable("m", "mode")},
            (),
            id="call_of_intrinsic_function_name_calls_external_subroutine",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      real :: x = 0
                      interface random_number
                        module procedure random_integer
                      end interface
                    contains
                      subroutine random_integer(k)
                        integer, intent(in) :: k
                      end subroutine
                      subroutine s()
                        call random_number(x)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {Variable("m", "x")},
            (),
            id="generic_interface_of_intrinsic_name_keeps_intrinsic",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                      interface set
                        module procedure set_real
                      end interface
                    contains
                      subroutine set_real(x)
                        real, intent(in) :: x
                        mode = 2
                      end subroutine
                      subroutine set_int(k)
                        integer, intent(in) :: k
                      end subroutine
                      subroutine s()
                        interface set
                          module procedure set_int
                        end interface
                        call set(1.0)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {Variable("m", "mode")},
            (),
            id="generic_interface_of_host_stays_candidate",
        ),
        pytest.param(
            [
                OTHER_SET,
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                      interface set
                        module procedure set_logical
                      end interface
                    contains
                      subroutine set_logical(x)
                        logical, intent(in) :: x
                        mode = 2
                      end subroutine
                      subroutine s()
                        use other
                        call set(.true.)
                      end subroutine
                    end module
                    """),
            ],
            "m::s",
            {Variable("m", "mode"), Variable("other", "mode")},
            (),
            id="generic_interface_around_use_stays_candidate",
        ),
        pytest.param(
            [
                OTHER_SET,
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                      interface set
                        module procedure set_logical
                      end interface
                    contains
                      subroutine set_logical(x)
                        logical, intent(in) :: x
                        mode = 2
                      end subroutine
                      subroutine s()
                        block
                          use other, only: set
                          call set(.true.)
                        end block
                      end subroutine
                    end module
                    """),
            ],
            "m::s",
            {Variable("m", "mode"), Variable("other", "mode")},
            (),
            id="generic_interface_around_use_in_block_stays_candidate",
        ),
        pytest.param(
            [
                OTHER_SET.replace("interface set", "interface place"),
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine set_logical(x)
                        logical, intent(in) :: x
                        mode = 2
                      end subroutine
                      subroutine host()
                        interface set
                          module procedure set_logical
                        end interface
                      contains
                        subroutine s()
                          use other, only: set => place
                          call set(.true.)
                        end subroutine
                      end subroutine
                    end module
                    """),
            ],
            "m::host::s",
            {Variable("m", "mode"), Variable("other", "mode")},
            (),
            id="generic_interface_of_host_around_renamed_one_stays_candidate",
        ),
        pytest.param(
            [
                OTHER_SET,
                dedent("""\
                    module m
                      use other, only: set
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine set_logical(x)
                        logical, intent(in) :: x
                        mode = 2
                      end subroutine
                      subroutine s()
                        block
                          use m2, only: set => set_logical
                          call set(.true.)
                        end block
                      end subroutine
                    end module
                    module m2
                      implicit none
                      integer :: mode = 1
                    contains
                      subroutine set_logical(x)
                        logical, intent(in) :: x
                        mode = 2
                      end subroutine
                    end module
                    """),
            ],
            "m::s",
            {Variable("m2", "mode")},
            (),
            id="name_of_one_routine_hides_generic_interface_around_it",
        ),
        pytest.param(
            [
                dedent("""\
                    module app
                      use lib, only: base, run
                      implicit none
                      integer :: other = 1
                      type, extends(base) :: worker
                      contains
                        procedure :: work => my_work
                      end type
                    contains
                      subroutine my_work(self)
                        class(worker), intent(inout) :: self
                        other = 5
                      end subroutine
                      subroutine callback(w)
                        type(worker), intent(inout) :: w
                        call run(w)
                      end subroutine
                    end module
                    """)
            ],
            "app::callback",
            {Variable("app", "other")},
            (),
            id="override_of_outside_type_is_called_by_outside_code",
        ),
        pytest.param(
            [
                dedent("""\
                    module app
                      use lib, only: lib_t
                      implicit none
                      integer :: mode = 1
                      type :: mine
                      contains
                        procedure :: step => my_step
                      end type
                    contains
                      subroutine my_step(self, k)
                        class(mine), intent(in) :: self
                        integer, intent(in) :: k
                      end subroutine
                      subroutine s(x)
                        type(lib_t), intent(inout) :: x
                        call x%step(mode)
                      end subroutine
                    end module
                    """)
            ],
            "app::s",
            {Variable("app", "mode")},
            (),
            id="binding_name_of_source_type_may_be_outside_type_binding",
        ),
        pytest.param(
            [
                dedent("""\
                    module state
                      implicit none
                      integer :: mode = 1
                    end module
                    module app
                      implicit none
                    contains
                      subroutine s()
                        integer :: p
                        p = 0
                        call split('a b', ' ', p)
                      end subroutine
                    end module
                    subroutine split(text, set, pos)
                      use state, only: mode
                      character(*), intent(in) :: text, set
                      integer, intent(inout) :: pos
                      mode = 2
                    end subroutine
                    """)
            ],
            "app::s",
            {Variable("state", "mode")},
            (),
            id="external_routine_of_intrinsic_name_stays_candidate",
        ),
        pytest.param(
            [
                dedent("""\
                    module app
                      use iso_c_binding, only: c_funloc, c_funptr
                      implicit none
                      integer :: buffer(4) = 0, threads = 0, combined = 0
                      type(c_funptr) :: started
                      interface
                        subroutine MPI_Op_create(fn, ierror)
                          external :: fn
                          integer :: ierror
                        end subroutine
                        subroutine MPI_Allreduce(buf, ierror)
                          integer :: buf(*)
                          integer :: ierror
                        end subroutine
                      end interface
                    contains
                      subroutine combine()
                        combined = combined + 1
                      end subroutine
                      subroutine thread()
                        threads = threads + 1
                      end subroutine
                      subroutine setup()
                        integer :: ierr
                        started = c_funloc(thread)
                        call MPI_Op_create(combine, ierr)
                      end subroutine
                      subroutine reduce()
                        integer :: ierr
                        call MPI_Allreduce(buffer, ierr)
                      end subroutine
                    end module
                    """)
            ],
            "app::reduce",
            {
                Variable("app", "buffer"),
                Variable("app", "combined"),
            },
            ["mpi_*"],
            id="described_outside_code_runs_only_routines_handed_to_it",
        ),
        pytest.param(
            [
                dedent("""\
                    module user
                      implicit none
                      integer :: x = 0, count = 0
                    contains
                      subroutine bar(k)
                        integer, intent(inout) :: k
                        count = count + 1
                      end subroutine
                      subroutine s()
                        use lib
                        x = 5
                        call bar(x)
                      end subroutine
                    end module
                    """)
            ],
            "user::s",
            {Variable("user", "x"), Variable("user", "count")},
            (),
            id="use_of_outside_module_in_routine_leaves_host_names_seen",
        ),
        pytest.param(
            [
                dedent("""\
                    module state
                      implicit none
                      integer :: count = 0
                    end module
                    module user
                      use lib
                      implicit none
                    contains
                      subroutine s()
                        call foo()
                      end subroutine
                    end module
                    subroutine foo()
                      use state, only: count
                      count = count + 1
                    end subroutine
                    """)
            ],
            "user::s",
            {Variable("state", "count")},
            (),
            id="external_routine_beside_use_of_outside_module_stays_candidate",
        ),
        pytest.param(
            [
                dedent("""\
                    module exchange
                      use mpi
                      implicit none
                      integer :: field(8) = 0
                    contains
                      subroutine send()
                        call post()
                      contains
                        subroutine post()
                          integer :: ierr
                          call mpi_send(field, 8, mpi_integer, 0, mpi_comm_world, ierr)
                        end subroutine
                      end subroutine
                    end module
                    """)
            ],
            "exchange::send::post",
            {Variable("exchange", "field")},
            ("MPI_*",),
            id="name_of_outside_module_in_internal_routine_is_outside_code",
        ),
        pytest.param(
            [
                dedent("""\
                    module exchange
                      implicit none
                      integer :: field(8) = 0
                    contains
                      subroutine send()
                        use mpi
                        integer :: ierr
                        call mpi_barrier(mpi_comm_world, ierr)
                        call post()
                      contains
                        subroutine post()
                          integer :: ierr
                          call mpi_send(field, 8, mpi_integer, 0, mpi_comm_world, ierr)
                        end subroutine
                      end subroutine
                    end module
                    """)
            ],
            "exchange::send::post",
            {Variable("exchange", "field")},
            ("MPI_*",),
            id="name_of_outside_module_beside_host_reference_is_outside_code",
        ),
        # Beside `use lib`, only the finalization of an object may run outside
        # code at the end of `quiet`, and `quiet` has no object of a derived
        # type: nothing runs `on_event`.
        pytest.param(
            [
                SETTINGS_BESIDE_LIB,
                dedent("""\
                    module app
                      use settings
                      use lib
                      implicit none
                    contains
                      subroutine on_event() bind(c)
                        flag = .true.
                      end subroutine
                      subroutine quiet(k)
                        integer, intent(out) :: k
                        k = 0
                      end subroutine
                    end module
                    """),
            ],
            "app::quiet",
            set(),
            (),
            id="routine_end_without_derived_objects_runs_no_outside_code",
        ),
        pytest.param(
            [PROCEDURE_DECLARATIONS],
            "m::s_work",
            {Variable("m", "k")},
            ["MPI_*"],
            id="routine_of_procedure_declaration_resolves_to_external_routine",
        ),
    ],
)
def test_known_changes(sources, routine, expected, outside_code):
    summary = summarize_changes(sources, outside_code)[routine]
    assert summary.is_known()
    assert summary.variables == expected


@pytest.mark.parametrize(
    ("sources", "routine", "expected", "outside_code"),
    [
        pytest.param(
            [
                dedent("""\
                    subroutine jump(k)
                      integer, intent(inout) :: k
                      go to 10
                      k = 1
                    10 continue
                    end subroutine
                    """)
            ],
            "$external::jump",
            {
                Reason(
                    "$external::jump",
                    ReasonKind.UNRECOGNIZED_STATEMENT,
                    "has a statement that the summary does not recognize: GO TO 10",
                ),
                Reason(
                    "$external::jump",
                    ReasonKind.UNRECOGNIZED_STATEMENT,
                    "has a branch to a label, which is not accepted",
                ),
            },
            (),
            id="unrecognized_statement_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: count = 0
                      type :: t
                        integer :: a
                      contains
                        procedure :: wf
                        generic :: write(formatted) => wf
                      end type
                    contains
                      subroutine wf(dtv, unit, iotype, vlist, iostat, iomsg)
                        class(t), intent(in) :: dtv
                        integer, intent(in) :: unit
                        character(*), intent(in) :: iotype
                        integer, intent(in) :: vlist(:)
                        integer, intent(out) :: iostat
                        character(*), intent(inout) :: iomsg
                        count = count + 1
                        iostat = 0
                      end subroutine
                      subroutine caller()
                        type(t) :: o
                        o%a = 1
                        print *, o
                      end subroutine
                    end module
                    """)
            ],
            "m::caller",
            {
                Reason(
                    "m::caller",
                    ReasonKind.UNRESOLVED_CALL,
                    "may run a routine of defined input or output: PRINT *, o",
                )
            },
            (),
            id="output_where_sources_define_input_or_output_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    subroutine host()
                      k = 1
                      call inner()
                    contains
                      subroutine inner()
                        k = 2
                      end subroutine
                    end subroutine
                    """)
            ],
            "$external::host::inner",
            {
                Reason(
                    "$external::host::inner",
                    ReasonKind.UNSEEN_VARIABLE,
                    "changes k, which the sources do not show",
                )
            },
            (),
            id="undeclared_name_of_internal_routine_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    subroutine f()
                    end subroutine
                    subroutine g()
                    end subroutine
                    subroutine caller()
                      external :: f, g
                      pointer :: f
                      f => g
                      call f()
                    end subroutine
                    """)
            ],
            "$external::caller",
            {
                Reason(
                    "$external::caller",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls the procedure pointer f",
                )
            },
            (),
            id="procedure_pointer_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    module config
                      implicit none
                      interface operator(==)
                        module procedure same
                      end interface
                    contains
                      logical function same(a, b)
                        logical, intent(in) :: a, b
                        same = a .eqv. b
                      end function
                      subroutine step(on)
                        logical, intent(in) :: on
                        !$omp task if(on == .true.)
                        !$omp end task
                      end subroutine
                    end module
                    """)
            ],
            "config::step",
            {
                Reason(
                    "config::step",
                    ReasonKind.UNRECOGNIZED_STATEMENT,
                    "has an OpenMP directive that may run a routine: !$omp task if(on == .true.)",
                )
            },
            (),
            id="operator_of_generic_interface_in_clause_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      abstract interface
                        subroutine action()
                        end subroutine
                      end interface
                      type :: holder
                        procedure(action), pointer, nopass :: run => null()
                      end type
                      type(holder) :: h
                    contains
                      subroutine s()
                        call h%run()
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {
                Reason(
                    "m::s",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls the procedure pointer component run",
                )
            },
            (),
            id="procedure_pointer_component_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                    contains
                      subroutine apply(f)
                        external :: f
                        call f()
                      end subroutine
                    end module
                    """)
            ],
            "m::apply",
            {
                Reason(
                    "m::apply",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls the dummy routine f",
                )
            },
            (),
            id="dummy_routine_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer :: mode = 1
                      interface
                        subroutine custom(k)
                          integer :: k
                        end subroutine
                      end interface
                    contains
                      subroutine s()
                        call custom(mode)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {
                Reason(
                    "m::s",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls custom, which has an interface but no body in the sources",
                )
            },
            (),
            id="interface_without_body_gives_reason",
        ),
        pytest.param(
            [BROADCAST],
            "exchange::s",
            {
                Reason(
                    "exchange::s",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls mpi_bcast, which no source defines",
                )
            },
            (),
            id="module_that_no_source_holds_brings_no_name_without_patterns",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      character(len=16) :: arg = ''
                    contains
                      subroutine s()
                        intrinsic :: getarg
                        call getarg(0, arg)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {
                Reason(
                    "m::s",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls the intrinsic getarg, which the summary does not know",
                )
            },
            (),
            id="unknown_intrinsic_subroutine_gives_reason",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      abstract interface
                        real function f_i(x)
                          real, intent(in) :: x
                        end function
                      end interface
                      procedure(f_i), pointer :: gp => null()
                      real :: y = 0
                    contains
                      subroutine s()
                        y = gp(1.0)
                      end subroutine
                    end module
                    """)
            ],
            "m::s",
            {
                Reason(
                    "m::s",
                    ReasonKind.UNRESOLVED_CALL,
                    "calls the procedure pointer gp",
                )
            },
            (),
            id="procedure_pointer_of_procedure_declaration_gives_reason",
        ),
    ],
)
def test_reasons_for_unknown_changes(sources, routine, expected, outside_code):
    summary = summarize_changes(sources, outside_code)[routine]
    assert not summary.is_known()
    assert summary.reasons == expected


@pytest.mark.parametrize(
    ("sources", "routine", "expected", "outside_code"),
    [
        # A pointer to ``t`` sees the change under another name.
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer, target :: t = 1
                    contains
                      subroutine set()
                        t = 2
                      end subroutine
                    end module
                    """)
            ],
            "m::set",
            Variable("m", "p"),
            (),
            id="change_of_target_stores_aliased",
        ),
        pytest.param(
            [
                dedent("""\
                    module m
                      implicit none
                      integer, target :: t = 1
                    contains
                      subroutine change(x)
                        integer, intent(out) :: x
                        x = 2
                      end subroutine
                      subroutine caller()
                        call change(t)
                      end subroutine
                    end module
                    """)
            ],
            "m::caller",
            Variable("m", "p"),
            (),
            id="target_changed_as_actual_argument_stores_aliased",
        ),
        pytest.param(
            [
                dedent("""\
                    module app
                      use lib, only: poke
                      implicit none
                      type :: box
                        integer, pointer :: p => null()
                      end type
                      type(box) :: b
                    contains
                      subroutine s()
                        call poke(b)
                      end subroutine
                    end module
                    """)
            ],
            "app::s",
            Variable("app", "mode"),
            (),
            id="outside_code_stores_through_pointer_component_of_argument",
        ),
    ],
)
def test_may_change_through_pointer(sources, routine, expected, outside_code):
    summary = summarize_changes(sources, outside_code)[routine]
    assert summary.may_change(expected, aliased=True)


@pytest.mark.parametrize("arguments", ["a, v", "values=v, x=a"])
@pytest.mark.parametrize("bound", [False, True])
def test_interface_keywords_identify_written_argument(arguments, bound):
    interface = dedent("""\
        interface update
          subroutine put(x, values)
            integer, intent(out) :: x(6)
            integer, intent(in) :: values
          end subroutine
        end interface""")
    name, implementation = "update", "put(values, x)"
    if bound:
        interface = dedent("""\
            abstract interface
              subroutine api(x, values) bind(c)
                use iso_c_binding
                integer(c_int), intent(out) :: x(6)
                integer(c_int), intent(in) :: values
              end subroutine
            end interface
            procedure(api), bind(c, name='write_bound') :: put""")
        name, implementation = (
            "put",
            "write_array(values, x) bind(c, name='write_bound')",
        )
    source = dedent(f"""\
        module m
          use iso_c_binding
          integer(c_int) :: a(6), v
        {indent(interface, "        ").lstrip()}
        contains
          subroutine step()
            call {name}({arguments})
          end subroutine
        end module
        subroutine {implementation}
          use iso_c_binding
          integer(c_int), intent(out) :: values(6)
          integer(c_int), intent(in) :: x
          values = x
        end subroutine
        """)
    summary = summarize_changes([source])["m::step"]
    assert summary.variables == {Variable("m", "a")}
    assert not summary.reasons


class HostTyping(NamedTuple):
    """Typing rules and whether the effects of inner are known."""

    module_typing: str
    host_typing: str
    known: bool


@pytest.mark.parametrize(
    "case",
    [
        HostTyping("", "implicit none ()", known=True),
        HostTyping("", "implicit none (type)", known=True),
        HostTyping("", "implicit none (external, type)", known=True),
        HostTyping("", "implicit none (external)", known=False),
        HostTyping("implicit none", "implicit none (external)", known=True),
    ],
)
@pytest.mark.usefixtures("parse_anew")
def test_host_implicit_typing_controls_possible_host_writes(case):
    # The host mentions k as a keyword.
    # Only implicit typing could make an undeclared name of the host
    # a variable shared with inner.
    source = dedent(f"""\
        module m
        {case.module_typing}
        contains
          subroutine host()
            {case.host_typing}
            call use_value(k=1)
          contains
            subroutine inner()
              implicit integer (k)
              k = 2
            end subroutine
          end subroutine
          subroutine use_value(k)
            integer :: k
          end subroutine
        end module
        """)
    assert (
        summarize_changes([source])["m::host::inner"].is_known() is case.known
    )


@pytest.mark.usefixtures("parse_anew")
def test_contiguous_statement_preserves_intent_in_across_calls():
    source = dedent("""\
        module m
        real :: values(10)
        contains
          subroutine read_values(x)
            real, intent(in) :: x(:)
            contiguous :: x
          end subroutine
          subroutine step()
            call read_values(values)
          end subroutine
        end module
        """)
    summary = summarize_changes([source])["m::step"]
    assert summary.is_known()
    assert not summary.variables


@pytest.mark.usefixtures("parse_anew")
def test_contiguous_statement_in_block_has_no_writes():
    source = dedent("""\
        module m
        contains
          subroutine step()
            block
              real, pointer :: p(:)
              contiguous :: p
            end block
          end subroutine
        end module
        """)
    summary = summarize_changes([source])["m::step"]
    assert summary.is_known()
    assert not summary.variables
