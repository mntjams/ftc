"""Routines that C may run on a thread of its own ask for no Host access."""

from pathlib import Path
from textwrap import dedent, indent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    fit_lines,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

HANDED = RESIDENT / "handed_routines"
SAVES = HANDED / "saves.f90"
OTHERS = HANDED / "others.f90"
WORK = HANDED / "work.f90"

# How `step` starts `save_p`, which it also calls directly.
START = "if (pthread_create(thread, c_null_ptr, c_funloc(save_p), c_null_ptr) /= 0) error stop"
CONDITIONAL_START = (
    "!$ i = pthread_create(thread, c_null_ptr, c_funloc(save_p), c_null_ptr)"
)


class Edit(NamedTuple):
    """Text that `work.f90` has once, and what stands there instead."""

    old: str
    new: str


RENAMED_FUNCTION = Edit("only: c_funloc", "only: address => c_funloc")
RENAMED_ROUTINE = Edit("only: save_p", "only: save_p, note => save_p")


class Case(NamedTuple):
    """A module `work`, and what differs from the checked-in one."""

    # What starts `save_p`.
    start: str = START

    # Further declarations of `step` and of the module, and Routines.
    locals: str = ""
    declarations: str = ""
    routines: str = ""

    # Further program units, in a file of their own.
    units: str = ""

    edits: tuple[Edit, ...] = ()


def write_work(case: Case) -> str:
    """Write the module of a case."""

    source = WORK.read_text()
    for old, new in (
        Edit(
            "  interface\n",
            f"  {fit_lines(case.declarations, 2)}\n  interface\n",
        ),
        Edit("end module", f"  {fit_lines(case.routines, 2)}\nend module"),
        Edit(
            "integer :: i\n", f"integer :: i\n    {fit_lines(case.locals, 4)}\n"
        ),
        Edit(START, fit_lines(case.start, 4)),
        *case.edits,
    ):
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


def write_sources(case: Case) -> dict[str, Path | str]:
    """Write the sources in the order in which they compile."""
    return {
        "saves.f90": SAVES,
        "others.f90": OTHERS,
        "work.f90": write_work(case),
        **({"units.f90": case.units} if case.units else {}),
    }


def prepare_case(tmp_path, case, *, reach=False):
    sources = write_sources(case)
    return (
        prepare_sources(tmp_path, sources, (), reach=("step",))
        if reach
        else prepare_sources(tmp_path, sources, ("work::step",))
    )


def list_accesses(prepared):
    """List each Host access by its Routine, kind and arrays."""
    return [
        (finding["routine"], finding["access"], finding["arrays"])
        for finding in prepared["audit"]
    ]


@pytest.mark.parametrize("reach", [False, True], ids=["selected", "reached"])
@pytest.mark.parametrize(
    "case",
    [
        Case(),
        Case(START.replace("c_funloc", "address"), edits=(RENAMED_FUNCTION,)),
        Case(START.replace("save_p", "note"), edits=(RENAMED_ROUTINE,)),
    ],
    ids=["own names", "renamed c_funloc", "renamed Routine"],
)
def test_routine_handed_to_c_asks_for_nothing(tmp_path, case, reach):
    prepared, texts = prepare_case(tmp_path, case, reach=reach)
    assert prepared["selection"]["entries"] == 2

    # The start of the thread, the direct call and the join.
    assert list_accesses(prepared) == [("work::step", "arrays", ["v"])] * 3
    assert "resident" not in read_routine_text(texts["saves.f90"], "save_p")


# A Routine for C that calls another one.
RELAY = dedent("""\
    recursive subroutine relay(p) bind(c)
      type(c_ptr), value :: p
      call {}
    end subroutine
    """)


def test_callee_of_handed_routine_asks_for_nothing(tmp_path):
    prepared, texts = prepare_case(
        tmp_path,
        Case(
            START.replace("save_p", "relay"),
            routines=RELAY.format("save_p(p)"),
        ),
    )
    assert prepared["selection"]["entries"] == 2
    assert list_accesses(prepared) == [("work::step", "arrays", ["v"])] * 3
    assert "resident" not in read_routine_text(texts["saves.f90"], "save_p")


@pytest.mark.parametrize("calls", ["call double(n)", ""])
def test_reach_selects_what_selection_also_calls(tmp_path, calls):
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            f"{calls}\n{START.replace('save_p', 'relay')}",
            routines=RELAY.format("double(size(v))")
            + dedent("""\
                subroutine double(n)
                  integer, intent(in) :: n
                  integer :: k
                  do k = 1, n
                    v(k) = 2 * v(k)
                  end do
                end subroutine
                """),
        ),
        reach=True,
    )
    # An Entry may run in the thread, so the epoch ends before it starts.
    assert prepared["selection"]["entries"] == (3 if calls else 2)
    ends = [
        finding["access"] == "leave"
        for finding in prepared["audit"]
        if "pthread_create" in finding["text"].lower()
    ]
    assert ends == [bool(calls)]


# `step` calls the Routine of `others` that has the name `save_p` as well.
USE_OTHER = Edit(
    "  use saves", "  use others, only: other => save_p, w\n  use saves"
)
CHANGE_OTHER = Edit("v(i) = v(i) + 1", "v(i) = v(i) + 1\n      w(i) = v(i)")


@pytest.mark.parametrize("reach", [False, True], ids=["selected", "reached"])
@pytest.mark.parametrize(
    "start", [START, "call save_p(c_null_ptr)"], ids=["handed", "called"]
)
def test_unrelated_routine_of_same_name_asks_for_its_arrays(
    tmp_path, start, reach
):
    prepared, _ = prepare_case(
        tmp_path,
        Case(
            f"call other(c_null_ptr)\n{start}", edits=(USE_OTHER, CHANGE_OTHER)
        ),
        reach=reach,
    )
    # The `PRINT` statement and the assignment.
    accesses = list_accesses(prepared)
    assert [
        access
        for access in accesses
        if access[0] == "others::save_p" or "w" in access[2]
    ] == [("others::save_p", "arrays", ["w"])] * 2
    assert (("saves::save_p", "arrays", ["v"]) in accesses) == (start != START)

    if not reach:
        assert "others::save_p" in prepared["followed"]


@pytest.mark.cuda
def test_handed_and_followed_routines_have_latest_values(
    tmp_path, resident_builder
):
    start = START.replace("c_funloc(save_p)", "address(note)")
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        write_sources(
            Case(
                f"call other(c_null_ptr)\n{start}",
                edits=(
                    *(RENAMED_FUNCTION, RENAMED_ROUTINE),
                    *(USE_OTHER, CHANGE_OTHER),
                ),
            )
        ),
        {"main": HANDED / "main.f90"},
        ("work::step",),
    )
    assert prepared["selection"]["entries"] == 2
    assert prepared["followed"] == ["$program::main", "others::save_p"]

    # Both Routines print in each of three steps, which run two Nests.
    output = check_queue_modes(binaries, "main", tmp_path, launches=6)
    assert len(output.splitlines()) == 7


POINTER = "procedure(save_p), pointer :: run"
TASK = dedent("""\
    type task
      procedure(save_p), pointer, nopass :: run => null()
    end type
    """)
REGISTER = dedent("""\
    interface
      subroutine register(run) bind(c)
        interface
          subroutine run(p) bind(c)
            use iso_c_binding
            type(c_ptr), value :: p
          end subroutine
        end interface
      end subroutine
    end interface
    """)

# A Routine that hands its Dummy argument to C.
LAUNCH = dedent(f"""\
    subroutine launch(run)
      procedure(save_p) :: run
      integer(c_intptr_t) :: thread
      {START.replace("save_p", "run")}
    end subroutine
    """)

LAUNCH_INSIDE = dedent(f"""\
    subroutine launch(run)
      procedure(save_p) :: run
      call start()
    contains
      subroutine start()
        integer(c_intptr_t) :: thread
        {START.replace("save_p", "run")}
      end subroutine
    end subroutine
    """)

# A Routine that takes the address of `save_p`.
SETUP = dedent("""\
    subroutine setup()
      {}
      type(c_funptr) :: address
      address = c_funloc(save_p)
    end subroutine
    """)
USES = "use work\nuse saves"

# A Routine that has nothing to do with `v`, and one that runs what it gets.
REPORT = dedent("""\
    subroutine report(p) bind(c)
      type(c_ptr), value :: p
    end subroutine
    """)
APPLY = dedent("""\
    subroutine apply(run)
      procedure(save_p) :: run
      call run(c_null_ptr)
    end subroutine
    """)

HANDING = {
    "keyword": Case(START.replace("(save_p)", "(x=save_p)")),
    "kept address": Case(
        "address = c_funloc(save_p)", locals="type(c_funptr) :: address"
    ),
    "list of addresses": Case(
        "addresses = [c_funloc(save_p)]",
        locals="type(c_funptr) :: addresses(1)",
    ),
    "interface with label": Case(
        START.replace("save_p", "alias"),
        locals=dedent("""\
            interface
              subroutine alias(p) bind(c, name="save_v")
                import
                type(c_ptr), value :: p
              end subroutine
            end interface
            """),
    ),
    "renamed in BLOCK": Case(
        dedent(f"""\
            block
              use saves, only: note => save_p
              {START.replace("save_p", "note")}
            end block"""),
    ),
    # Other Routines and program units.
    "Dummy argument": Case("call launch(save_p)", routines=LAUNCH),
    "other Routine": Case("", routines=SETUP.format("")),
    "internal Routine": Case(
        "",
        routines=dedent("""\
            subroutine outer()
            contains
              {}
            end subroutine
            """).format(indent(SETUP.format(""), "  ").strip()),
    ),
    "external Routine": Case("", units=SETUP.format(USES)),
    "main program": Case(
        "",
        units=SETUP.format(USES)
        .replace("subroutine setup()", "program main")
        .replace("end subroutine", "end program"),
    ),
    # Pointers.
    "pointer": Case(
        "run => save_p\n" + START.replace("save_p", "run"), locals=POINTER
    ),
    "pointer component": Case(
        "job%run => save_p\n" + START.replace("save_p", "job%run"),
        locals="type(task) :: job",
        declarations=TASK,
    ),
    "constructor": Case(
        "job = task(save_p)\n" + START.replace("save_p", "job%run"),
        locals="type(task) :: job",
        declarations=TASK,
    ),
    "copy of pointer": Case(
        f"first => save_p\nrun => first\n{START.replace('save_p', 'run')}",
        locals=f"{POINTER}, first",
    ),
    "initial target": Case(
        START.replace("save_p", "run"), locals=f"{POINTER} => save_p"
    ),
    "pointer in BLOCK": Case(
        dedent(f"""\
            block
              {POINTER}
              run => save_p
              {START.replace("save_p", "run")}
            end block"""),
    ),
    # The interface of `register` has BIND(C).
    "Routine itself": Case("call register(save_p)", locals=REGISTER),
    # The missing module may give a name any meaning.
    "function of missing module": Case(
        START.replace("c_funloc", "address"),
        edits=(
            Edit("  use saves", "  use missing, only: address\n  use saves"),
        ),
    ),
    # Lines that only OpenMP compiles are ordinary statements.
    "with OpenMP": Case(CONDITIONAL_START),
    "with OpenMP, renamed": Case(
        CONDITIONAL_START.replace("c_funloc(save_p)", "address(note)"),
        edits=(RENAMED_FUNCTION, RENAMED_ROUTINE),
    ),
    "with OpenMP in BLOCK": Case(
        dedent(f"""\
            block
              use saves, only: note => save_p
              {CONDITIONAL_START.replace("save_p", "note")}
            end block"""),
    ),
    "with OpenMP, continued": Case(
        CONDITIONAL_START.replace(
            "c_funloc(save_p)", "& ! now\n!$ & c_funloc(sav&\n!$ &e_p)"
        )
    ),
    "with OpenMP, component": Case(
        "job = task(save_p)\n" + CONDITIONAL_START.replace("save_p", "job%run"),
        locals="type(task) :: job",
        declarations=TASK,
    ),
}


@pytest.mark.parametrize("case", HANDING.values(), ids=HANDING.keys())
def test_equivalent_forms_hand_routine_to_c(tmp_path, case):
    prepared, texts = prepare_case(tmp_path, case)
    assert "saves::save_p" not in prepared["followed"]
    assert "resident" not in read_routine_text(texts["saves.f90"], "save_p")
    assert {routine for routine, *_ in list_accesses(prepared)} == {
        "work::step"
    }


# What does not give C the Routine `save_p`.
KEEPING = {
    "other Routine": Case(START.replace("save_p", "report"), routines=REPORT),
    "wrapper of other Routine": Case(
        "call launch(report)\ncall apply(save_p)",
        routines=LAUNCH + REPORT + APPLY,
    ),
    # An internal Routine hands over the Dummy argument of its host.
    "wrapper with internal Routine": Case(
        "call launch(report)\ncall apply(save_p)",
        routines=LAUNCH_INSIDE + REPORT + APPLY,
    ),
    "pointer at other Routine": Case(
        "run => report\ncall apply(save_p)\n" + START.replace("save_p", "run"),
        locals=POINTER,
        routines=REPORT + APPLY,
    ),
    "array of same name": Case(
        "i = address(save_i)", locals="integer :: address(3), save_i = 1"
    ),
    "Routine of sources": Case("call apply(save_p)", routines=APPLY),
    # A library runs what it gets while it is called.
    "library": Case("call solve(save_p)", locals="external :: solve"),
    "library with interface": Case(
        "call register(save_p)",
        locals=REGISTER.replace("register(run) bind(c)", "register(run)"),
    ),
    "function of library": Case(
        "i = solve(save_p)", locals="integer, external :: solve"
    ),
    "binding beside pointer": Case(
        START.replace("save_p", "run"),
        locals="procedure(), pointer :: run",
        declarations=dedent("""\
            type task
            contains
              procedure, nopass :: run => save_p
            end type
            """),
    ),
    "call with OpenMP": Case("!$ call save_p(c_null_ptr)"),
}


@pytest.mark.parametrize("case", KEEPING.values(), ids=KEEPING.keys())
def test_routine_that_c_does_not_get_is_followed(tmp_path, case):
    prepared, _ = prepare_case(tmp_path, case)
    assert "saves::save_p" in prepared["followed"]
