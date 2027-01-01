"""
OpenMP threads that may call a selected routine, whose arrays and Entries
serve one thread.
"""

import re
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.project import Assumption
from compiler.resident.storage import keep_automatic_arrays
from compiler.scopes.resident_entries import list_threaded_routines
from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
    read_routine_text,
    run_before_and_after,
)
from compiler.tests.source_paths import RESIDENT

FIELDS = dedent("""\
    module fields
    implicit none
    contains
    subroutine fill(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: i, j
    do j = 1, m
      do i = 1, n
        q(i,j) = i + 1000*j
      end do
    end do
    end subroutine
    subroutine double(q)
    real(8), contiguous, intent(inout) :: q(:)
    if (size(q) > 0) print '(a)', 'doubling'
    q = 2*q
    end subroutine
    end module
    """)


def write_epoch(statements: str) -> str:
    """Write a main program that runs the statements in an epoch."""
    return dedent("""\
        program main
        use fields
        implicit none
        real(8) :: q(4,8)
        integer :: j
        !$fort enter
        {statements}
        !$fort leave
        print *, q
        !$fort close
        end program
        """).format(statements=dedent(statements).rstrip())


SECTIONS = dedent("""\
    !$omp parallel sections private(j)
    !$omp section
    do j = 1, 8
      call double(q(:,j))
    end do
    !$omp end parallel sections""")


def test_sections_of_main_program_get_one_host_access(tmp_path):
    prepared, text = prepare_sources(
        tmp_path,
        {
            "fields.f90": FIELDS,
            "main.f90": write_epoch(f"call fill(q, 8, 4)\n{SECTIONS}"),
        },
        ("fields::fill",),
    ).select_source("main.f90")
    assert prepared["selection"]["entries"] == 1

    # The host takes the array before the threads start.
    before, _, after = text.partition(SECTIONS)
    assert before.count("resident%held(q)") == 1
    assert after.count("resident%held(q)") == 0
    check_prepared_fortran(tmp_path, prepared)


# `column` triples its argument with an automatic array.
COLUMNS = (RESIDENT / "threads/columns.f90").read_text()

COLUMN = ("columns::column",)


def write_sweep(
    statements: str, *, declared: str = "", contains: str = ""
) -> str:
    """Write a module whose routine `sweep` runs the statements."""
    return dedent("""\
        module sweeps
        use columns
        implicit none
        contains
        subroutine sweep(q, m, n)
        integer, intent(in) :: m, n
        real(8), contiguous, intent(inout) :: q(:,:)
        integer :: j
        {declared}
        {statements}
        {contains}
        end subroutine
        end module
        """).format(declared=declared, statements=statements, contains=contains)


CALLS = dedent("""\
    do j = 1, m
      call column(q(:,j), n)
    end do""")

# Each gives every column of `q` to `column` once.
CONSTRUCTS = {
    "serial": CALLS,
    "parallel do": f"!$omp parallel do\n{CALLS}",
    "through": f"!$omp parallel do\n{CALLS.replace('column', 'through', 1)}",
    "task": dedent("""\
        !$omp parallel
        !$omp single
        do j = 1, m
          !$omp task firstprivate(j)
          call column(q(:,j), n)
          !$omp end task
        end do
        !$omp end single
        !$omp end parallel"""),
    "sections": dedent("""\
        !$omp parallel sections private(j)
        !$omp section
        do j = 1, m/2
          call column(q(:,j), n)
        end do
        !$omp section
        do j = m/2 + 1, m
          call column(q(:,j), n)
        end do
        !$omp end parallel sections"""),
}


def keep_arrays(source: str, routines=COLUMN):
    """Keep the arrays of the routines, but for the **Threaded routines**."""
    threaded = list_threaded_routines([source]).holders
    return keep_automatic_arrays(source, routines, threaded=threaded)


@pytest.mark.parametrize("construct", CONSTRUCTS)
def test_threads_get_arrays_of_their_own(tmp_path, monkeypatch, construct):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    source = COLUMNS + write_sweep(CONSTRUCTS[construct])
    text, records = keep_arrays(source)
    assert len(records) == (construct == "serial")
    assert (text == source) == (construct != "serial")

    # The threads of the original program give the right values, too.
    before, after = run_before_and_after(
        tmp_path, source, RESIDENT / "threads/main.f90", text, ["-fopenmp"]
    )
    assert before == after == ["0"]


def test_passes_can_read_trees_of_thread_analysis():
    # fparser ends the declarations of `sweep` with the directive.
    source = COLUMNS + write_sweep(CONSTRUCTS["parallel do"])
    tree = parse_fortran(source)
    written = repr(tree)
    assert "columns::column" in list_threaded_routines([source]).holders
    assert parse_fortran(source) is tree
    assert repr(tree) == written


# Directives before a loop that calls `column`.
THREADING = [
    "!$omp paralleldo",
    "!$OMP PARALLEL &\n!$OMP DO PRIVATE(j)",
    "!$omp teams distribute parallel do simd",
    "!$omp parallel loop",
    "!$omp taskloop",
    "!$omp masked taskloop",
    "!$omp target teams loop",
    # The compiler takes one of several directives.
    "!$omp metadirective when(user={condition(m > 1)}: parallel do)",
    # No list of FTC names this one.
    "!$omp unheard of",
]
SERIAL = [
    "!$omp simd",
    "!$omp do ordered schedule(static)",
    "!$omp distribute simd",
    "!$omp cancel do if(m > 1)",
    "! !$omp parallel do",
]


@pytest.mark.parametrize(
    ("directive", "kept"),
    [
        *((directive, False) for directive in THREADING),
        *((directive, True) for directive in SERIAL),
    ],
)
def test_directive_starts_threads_unless_known_not_to(directive, kept):
    _, records = keep_arrays(COLUMNS + write_sweep(f"{directive}\n{CALLS}"))
    assert len(records) == kept


# Statements that call `column` within a construct.
COVERED = [
    """
    !$omp parallel do
    do 10 j = 1, m
    call column(q(:,j), n)
    10 continue
    """,
    # The outer loop of two on a line holds the call.
    """
    !$omp parallel do
    do j = 1, m; do n2 = 1, 1
    q(n2,j) = 0
    end do
    call column(q(:,j), n)
    end do
    """,
    """
    !$omp parallel master
    call column(q(:,1), n)
    !$omp end parallel master
    """,
    """
    !$omp parallel
    !$omp parallel
    n2 = 2
    !$omp end parallel
    call column(q(:,1), n)
    !$omp end parallel
    """,
    """
    !$omp task
    call column(q(:,1), n)
    !$omp end task
    """,
    """
    !$omp target nowait
    call column(q(:,1), n)
    !$omp end target
    """,
    """
    block
    !$omp parallel do
    do j = 1, m
    call column(q(:,j), n)
    end do
    end block
    """,
    """
    !$omp parallel do
    do j = 1, m
    !$ call column(q(:,j), n)
    end do
    """,
    """
    !$omp parallel
    if (n > 0) call column(q(:,1), n)
    !$omp end parallel
    """,
    # Without an end, any statement after the directive may stand in it.
    """
    !$omp parallel
    n2 = 1
    if (m > 1) then
    call column(q(:,1), n)
    end if
    """,
]

# Statements that call `column` beside a construct alone.
BESIDE = [
    """
    !$omp parallel
    n2 = 1
    !$omp end parallel
    call column(q(:,1), n)
    """,
    # The end of a loop needs no directive.
    """
    !$omp parallel
    !$omp parallel do
    do j = 1, m
    q(1,j) = 0
    end do
    !$omp endparallel
    call column(q(:,1), n)
    """,
    """
    call column(q(:,1), n)
    !$omp parallel do
    do j = 1, m
    q(1,j) = 0
    end do
    call column(q(:,1), n)
    """,
    """
    !$omp task
    n2 = 1
    !$omp end task
    !$omp taskwait
    !$omp critical (update)
    call column(q(:,1), n)
    !$omp end critical (update)
    """,
]


@pytest.mark.parametrize(
    ("statements", "kept"),
    [
        *((statements, False) for statements in COVERED),
        *((statements, True) for statements in BESIDE),
    ],
)
def test_construct_covers_statements_that_threads_run(statements, kept):
    sweep = write_sweep(dedent(statements), declared="integer :: n2")
    _, records = keep_arrays(COLUMNS + sweep)
    assert len(records) == kept


# Routines that can be called in several ways, each with an automatic array.
FORMS = (RESIDENT / "threads/forms.f90").read_text()

FORM_ROUTINES = {
    "column",
    "plane",
    "count_large",
    "triple_field",
    "triple_wide",
    "scale_field",
    "set_field",
}


class CallForm(NamedTuple):
    """A call that threads make, and the routines that it may run."""

    statement: str
    reached: set[str]
    declared: str = ""
    contains: str = ""
    clause: str = ""


FIELD = "type(field) :: fields(8)"

ASSIGNING = dedent("""\
    interface assignment(=)
      procedure set_field
    end interface""")

NEGATING = dedent("""\
    interface operator(-)
      procedure scale_field
    end interface""")

CALL_FORMS = {
    "direct": CallForm("call column(q(:,j), n)", {"column"}),
    "function": CallForm(
        "if (count_large(q(:,j), n) > 1) q(1,j) = 0", {"count_large"}
    ),
    # Only a routine that takes the arguments may run.
    "generic": CallForm("call scale(q(:,j), n)", {"column"}),
    "generic with unknown argument": CallForm(
        "block\nuse lib, only: seen\ncall scale(seen, n)\nend block",
        {"column", "plane"},
    ),
    "assignment": CallForm(
        "fields(j) = 1d0", {"set_field"}, f"{ASSIGNING}\n{FIELD}"
    ),
    # Numbers have intrinsic assignment and operations.
    "numbers": CallForm("q(1,j) = 2*q(2,j) + n", set(), ASSIGNING),
    "bound": CallForm("call fields(j)%triple()", {"triple_field"}, FIELD),
    "bound to any type": CallForm(
        "call one%triple()",
        {"triple_field", "triple_wide"},
        "class(field), allocatable :: one",
    ),
    "bound without object": CallForm(
        "call fields(j)%apply(q(:,j), n)", {"column"}, FIELD
    ),
    "operator": CallForm("q(1,j) = .scaled. fields(j)", {"scale_field"}, FIELD),
    "internal": CallForm(
        "call inner(j)",
        {"column"},
        contains=dedent("""\
            contains
            subroutine inner(k)
            integer, intent(in) :: k
            call column(q(:,k), n)
            end subroutine"""),
    ),
    # What the statements of a refused routine call counts, too.
    "refused": CallForm(
        "call inner(j)",
        {"column"},
        contains=dedent("""\
            contains
            subroutine inner(k)
            integer, intent(in) :: k
            if (k < 0) goto 10
            call column(q(:,k), n)
            10 continue
            end subroutine"""),
    ),
    "named as the OpenMP library": CallForm(
        "call omp_inner(j)",
        {"column"},
        contains=dedent("""\
            contains
            subroutine omp_inner(k)
            integer, intent(in) :: k
            call column(q(:,k), n)
            end subroutine"""),
    ),
    # The routine called runs what it is handed.
    "handed on": CallForm("call run(column, q(:,j), n)", {"column"}),
    "in clause": CallForm(
        "q(1,j) = 0",
        {"count_large"},
        clause="schedule(static, count_large(q(:,1), n))",
    ),
    "operator in clause": CallForm(
        "q(1,j) = 0",
        {"scale_field"},
        FIELD,
        clause="schedule(static, int(.scaled. fields(1)))",
    ),
    "redefined operator in clause": CallForm(
        "q(1,j) = 0",
        {"scale_field"},
        f"{NEGATING}\n{FIELD}",
        clause="schedule(static, int(-fields(1)))",
    ),
    # Threads make no call of a routine of the module.
    "intrinsic": CallForm("call random_number(q(:,j))", set()),
    "OpenMP library": CallForm(
        "q(1,j) = omp_get_thread_num()",
        set(),
        "integer, external :: omp_get_thread_num",
    ),
}


def list_keeping(source: str) -> set[str]:
    """List the routines of `columns` whose arrays live from call to call."""
    _, records = keep_arrays(source, ("columns::*",))
    return {record["routine"].removeprefix("columns::") for record in records}


@pytest.mark.parametrize("name", CALL_FORMS)
def test_call_of_any_form_keeps_routine_from_sharing_arrays(name):
    form = CALL_FORMS[name]
    source = FORMS + write_sweep(
        f"!$omp parallel do {form.clause}\ndo j = 1, m\n{form.statement}\nend do",
        declared=form.declared,
        contains=form.contains,
    )
    assert list_keeping(source) == FORM_ROUTINES - form.reached


# `column` with the `!$omp do` of a construct in its caller.
SHARED = (RESIDENT / "threads/shared.f90").read_text()

# `column` without an array of its own, and without a directive.
PLAIN = SHARED.replace("!$omp", "!")

# One team for each column.
TEAMS = dedent("""\
    do j = 1, m
      !$omp parallel
      call column(q(:,j), n)
      !$omp end parallel
    end do""")

MAIN = RESIDENT / "threads/main.f90"


def write_reason(holders: str) -> str:
    """Write why a **Threaded routine** of these constructs stays as it is."""
    return (
        f"threads of an OpenMP construct in {holders} may run this routine; "
        f"selecting {holders} too avoids this rejection, unless an edit writes "
        "the construct"
    )


# What marks such a reason.
REFUSAL = "may run this routine"


def prepare_sweeps(
    directory, construct, routines=COLUMN, *, columns=COLUMNS, **selection
):
    """Prepare `columns`, `sweeps` with a construct, and the main program."""
    return prepare_sources(
        directory,
        {
            "columns.f90": columns,
            "sweeps.f90": write_sweep(construct),
            "main.f90": MAIN.read_text(),
        },
        routines,
        **selection,
    )


@pytest.mark.parametrize(
    ("columns", "construct"),
    [
        *((COLUMNS, name) for name in CONSTRUCTS if name != "serial"),
        (PLAIN, "parallel do"),
        (SHARED, "teams"),
    ],
)
def test_routine_that_threads_call_stays_as_written(
    tmp_path, columns, construct
):
    statements = {**CONSTRUCTS, "teams": TEAMS}[construct]
    prepared, texts = prepare_sweeps(tmp_path, statements, columns=columns)
    assert prepared["selection"]["entries"] == 0
    assert prepared["automatic"] == []
    assert read_routine_text(
        texts["columns.f90"], "column"
    ) == read_routine_text(columns, "column")


def write_threading_main(construct: str) -> str:
    """Write the main program with the construct in place of its sweeps."""
    return (
        MAIN.read_text()
        .replace("use sweeps", "use columns")
        .replace("call sweep(q, m, n)", CONSTRUCTS[construct])
    )


@pytest.mark.parametrize("construct", CONSTRUCTS)
def test_construct_of_main_program_counts(tmp_path, construct):
    prepared, texts = prepare_sources(
        tmp_path,
        {
            "columns.f90": COLUMNS,
            "main.f90": write_threading_main(construct),
        },
        COLUMN,
    )
    serial = construct == "serial"
    assert prepared["selection"]["entries"] == serial
    assert ("resident" in texts["columns.f90"]) == serial


def test_routine_of_shared_name_that_threads_cannot_call_gets_entry(tmp_path):
    prepared, texts = prepare_sweeps(
        tmp_path,
        "!$omp parallel do\ndo j = 1, m\ncall scale(q(:,j), n)\nend do",
        ("columns::column", "columns::plane"),
        columns=FORMS,
    )
    rejected = prepared["selection"]["rejected"]
    assert prepared["selection"]["entries"] == 1
    assert "resident" in read_routine_text(texts["columns.f90"], "plane")
    assert {(item["routine"], item["reason"]) for item in rejected} == {
        ("columns::column", write_reason("sweeps::sweep"))
    }


def test_rejection_names_construct_that_keeps_nest_on_host(tmp_path):
    prepared, _ = prepare_sweeps(tmp_path, CONSTRUCTS["through"])
    rejected = prepared["selection"]["rejected"]

    # Each nest has a record, though they stand together.
    lines = COLUMNS.splitlines()
    assert [
        (
            item["routine"],
            Path(item["source"]).name,
            lines[item["first_line"] - 1],
            lines[item["last_line"] - 1],
        )
        for item in rejected
    ] == [("columns::column", "columns.f90", "do k = 1, n", "end do")] * 2
    assert rejected[0]["last_line"] < rejected[1]["first_line"]
    assert {item["reason"] for item in rejected} == {
        write_reason("sweeps::sweep")
    }


def test_rejection_names_every_construct(tmp_path):
    task = dedent("""\
        !$fort close
        !$omp task
        call column(q(:,1), n)
        !$omp end task""")
    main = MAIN.read_text().replace("!$fort close", task)
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "columns.f90": COLUMNS,
            "sweeps.f90": write_sweep(CONSTRUCTS["parallel do"]),
            "main.f90": main,
        },
        COLUMN,
    )
    assert {item["reason"] for item in prepared["selection"]["rejected"]} == {
        write_reason("$program::main and sweeps::sweep")
    }


@pytest.mark.parametrize(
    ("columns", "construct", "routines"),
    [
        (COLUMNS, "serial", COLUMN),
        (COLUMNS, "parallel do", (*COLUMN, "sweeps::sweep")),
        (COLUMNS, "through", ("columns::*", "sweeps::sweep")),
        (SHARED, "teams", (*COLUMN, "sweeps::sweep")),
    ],
)
def test_routine_that_one_thread_calls_gets_entry(
    tmp_path, columns, construct, routines
):
    statements = {**CONSTRUCTS, "teams": TEAMS}[construct]
    prepared, texts = prepare_sweeps(
        tmp_path, statements, routines, columns=columns
    )
    assert prepared["selection"]["entries"] == 1
    assert REFUSAL not in str(prepared["selection"]["rejected"])
    assert "!$omp" not in "".join(texts.values())


WORK = RESIDENT / "threads/work.f90"


@pytest.mark.parametrize(
    "selection",
    [
        {"routines": ("work::driver",)},
        {"routines": ("work::driver", *COLUMN)},
        {"routines": (), "reach": ("work::driver",)},
    ],
)
def test_caller_sees_to_arrays_of_routine_that_threads_run(tmp_path, selection):
    prepared, texts = prepare_sources(
        tmp_path, {"columns.f90": COLUMNS, "work.f90": WORK}, **selection
    )
    assert prepared["selection"]["entries"] == 1
    assert prepared["followed"] == []
    assert read_routine_text(
        texts["columns.f90"], "column"
    ) == read_routine_text(COLUMNS, "column")

    # `driver` takes the array for the host before it calls the routine.
    before, after = read_routine_text(texts["work.f90"], "driver").split(
        "call column"
    )
    assert "resident%held(q)" in before
    assert "resident" not in after


# `driver` calls `column` in a nest, and so do the threads of `share`.
HELPED = dedent("""\
    module work
    implicit none
    contains
    subroutine column(q, n, j)
    integer, intent(in) :: n, j
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: k
    {directive}
    do k = 1, n
      q(k,j) = 3*q(k,j)
    end do
    end subroutine
    subroutine driver(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: j
    do j = 1, m
      call column(q, n, j)
    end do
    end subroutine
    subroutine share(q, m, n)
    integer, intent(in) :: m, n
    real(8), contiguous, intent(inout) :: q(:,:)
    integer :: j
    !$omp parallel do
    do j = 1, m
      call column(q, n, j)
    end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize("directive", ["", "!$omp simd", "!$omp parallel do"])
def test_routine_on_host_can_be_helper(tmp_path, directive):
    source = HELPED.format(directive=directive)
    prepared, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::driver", "work::column")
    ).select_source("work.f90")
    assert read_routine_text(text, "column") == read_routine_text(
        source, "column"
    )

    # An Entry takes in no routine that starts threads of its own.
    helps = directive != "!$omp parallel do"
    assert prepared["selection"]["entries"] == helps
    reasons = {
        item["routine"]: item["reason"]
        for item in prepared["selection"]["rejected"]
    }
    assert "work::share" in reasons.pop("work::column")
    assert list(reasons.values()) == [
        "nested inline OpenMP directives require a synchronization proof"
    ] * (not helps)


NESTED = RESIDENT / "threads/nested.f90"


@pytest.mark.parametrize("routines", ["nested::outer", "nested::outer*"])
def test_internal_routine_that_threads_run_stays_as_written(tmp_path, routines):
    prepared, text = prepare_sources(
        tmp_path, (NESTED,), (routines,)
    ).select_source("nested.f90")
    assert prepared["selection"]["entries"] == 1
    assert read_routine_text(text, "inner") == read_routine_text(
        NESTED.read_text(), "inner"
    )
    host = read_routine_text(text, "outer").partition("contains")[0]
    assert "!$omp" not in host


def test_internal_routine_behind_pointer_stays_as_written(tmp_path):
    columns = dedent("""\
        module columns
        implicit none
        type :: solver
          procedure(column), pointer, nopass :: step => null()
        end type
        contains
        subroutine column(q, n)
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: q(:)
        type(solver) :: s
        s = solver(inner)
        call s%step(q, n)
        contains
        subroutine inner(q, n)
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: q(:)
        real(8) :: f(n)
        integer :: k
        !$omp parallel do
        do k = 1, n
          f(k) = 2*q(k)
        end do
        !$omp parallel do
        do k = 1, n
          q(k) = q(k) + f(k)
        end do
        end subroutine
        end subroutine
        end module
        """)
    prepared, texts = prepare_sweeps(
        tmp_path,
        CONSTRUCTS["parallel do"],
        ("columns::*",),
        columns=columns,
    )
    assert texts["columns.f90"] == columns
    assert "columns::column::inner" in {
        item["routine"] for item in prepared["selection"]["rejected"]
    }


def test_assumption_leaves_routine_that_threads_run(tmp_path):
    columns = COLUMNS.replace("q(k) = q(k) + f(k)", "if (n > 3) q(k) = f(k)")
    prepared, texts = prepare_sweeps(
        tmp_path,
        CONSTRUCTS["parallel do"],
        (),
        columns=columns,
        assumptions=(Assumption(COLUMN, ("n > 3",)),),
    )
    assert len(prepared["selection"]["rejected"]) == 2
    assert read_routine_text(
        texts["columns.f90"], "column"
    ) == read_routine_text(columns, "column")


@pytest.mark.parametrize("directive", ["", "!$omp parallel do"])
def test_construct_of_edit_counts(tmp_path, directive):
    prepared, _ = prepare_sources(
        tmp_path,
        {"columns.f90": COLUMNS, "sweeps.f90": write_sweep(CALLS)},
        COLUMN,
        project_options={
            "edit": lambda texts: {
                path: text.replace("do j = 1, m", f"{directive}\ndo j = 1, m")
                for path, text in texts.items()
            }
        },
    )
    assert prepared["selection"]["entries"] == (not directive)


def test_included_file_of_edit_may_hold_call(tmp_path):
    _, texts = prepare_sources(
        tmp_path,
        {
            "columns.f90": COLUMNS,
            "sweeps.f90": write_sweep("!$omp simd\n" + CALLS),
        },
        COLUMN,
        project_options={
            "edit": lambda texts: {
                path: text.replace(
                    "!$omp simd", "include 'more.inc'\n!$omp simd"
                )
                for path, text in texts.items()
            }
        },
    )
    assert CHECK in texts["columns.f90"]


def test_rejection_names_construct_behind_selected_one(tmp_path):
    # Threads of `sweep` run `through`, which keeps its own construct.
    task = dedent("""\
        !$omp task
        call column(q, n)
        !$omp end task""")
    prepared, _ = prepare_sweeps(
        tmp_path,
        CONSTRUCTS["through"],
        ("columns::*",),
        columns=COLUMNS.replace("call column(q, n)", task),
    )
    rejected = prepared["selection"]["rejected"]
    assert {item["routine"] for item in rejected} == {
        "columns::column",
        "columns::through",
    }
    assert {item["reason"] for item in rejected} == {
        write_reason("sweeps::sweep")
    }


def test_rejection_asks_for_no_selection_of_refused_routine(tmp_path):
    parallel = dedent("""\
        if (n < 0) goto 10
        !$omp parallel
        call column(q, n)
        !$omp end parallel
        10 continue""")
    prepared, _ = prepare_sweeps(
        tmp_path,
        CONSTRUCTS["serial"],
        ("columns::*",),
        columns=COLUMNS.replace("call column(q, n)", parallel),
    )
    assert {item["reason"] for item in prepared["selection"]["rejected"]} == {
        "threads of an OpenMP construct in columns::through may run this routine"
    }


def test_rejection_covers_array_statements(tmp_path):
    nests = [
        "q = q + 1",
        "if (n > 1) q(2:n) = 0",
        "where (q > 9) q = 9",
        "do k = 1, n; q(k:k) = 0; end do",
    ]
    columns = dedent("""\
        module columns
        implicit none
        contains
        subroutine column(q, n)
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: q(:)
        integer :: k
        k = 1
        q(k) = 1
        {nests}
        end subroutine
        end module
        """).format(nests="\n".join(nests))
    prepared, _ = prepare_sweeps(
        tmp_path, CONSTRUCTS["parallel do"], columns=columns
    )
    rejected = prepared["selection"]["rejected"]
    lines = columns.splitlines()
    assert [lines[item["first_line"] - 1] for item in rejected] == nests
    assert [lines[item["last_line"] - 1] for item in rejected] == nests
    assert {item["reason"] for item in rejected} == {
        write_reason("sweeps::sweep")
    }


def test_rejection_covers_routine_that_calls_alone(tmp_path):
    prepared, _ = prepare_sweeps(
        tmp_path, CONSTRUCTS["through"], ("columns::through",)
    )
    (rejection,) = prepared["selection"]["rejected"]
    lines = COLUMNS.splitlines()
    assert rejection["first_line"] == rejection["last_line"]
    assert lines[rejection["first_line"] - 1] == "call column(q, n)"


class OpaqueCall(NamedTuple):
    """An **Opaque call** that threads of `sweep` make."""

    statement: str
    declared: str = ""

    # What `sweep` runs before.
    before: str = ""

    clause: str = ""


TESTS = dedent("""\
    type :: tests
      procedure(count_large), pointer, nopass :: above
    end type
    type(tests) :: test""")

OPAQUE_CALLS = {
    "pointer": OpaqueCall(
        "call at(q(:,j), n)",
        "procedure(column), pointer :: at",
        "at => column",
    ),
    "pointer named as the OpenMP library": OpaqueCall(
        "call omp_at(q(:,j), n)",
        "procedure(column), pointer :: omp_at",
        "omp_at => column",
    ),
    "handed pointer": OpaqueCall(
        "call run(at, q(:,j), n)",
        "procedure(column), pointer :: at",
        "at => column",
    ),
    "given pointer": OpaqueCall("call run(choose(), q(:,j), n)"),
    "pointer in clause": OpaqueCall(
        "q(1,j) = 0",
        TESTS,
        "test%above => count_large",
        "schedule(static, test%above(q(:,1), n))",
    ),
    "unknown": OpaqueCall("call elsewhere(q(:,j), n)", "external :: elsewhere"),
    "refused": OpaqueCall("call jump(q(:,j), n)"),
    "handed refused": OpaqueCall("call run(jump, q(:,j), n)"),
}

CHECK = "call resident_require_one_thread("


def write_opaque_sweep(form: str, directive: str = "!$omp parallel do") -> str:
    """Write `sweep` with an Opaque call in its construct."""
    call = OPAQUE_CALLS[form]
    statements = dedent(f"""\
        {call.before}
        {directive} {call.clause}
        do j = 1, m
          {call.statement}
        end do""")
    return write_sweep(statements, declared=call.declared)


@pytest.mark.parametrize("form", OPAQUE_CALLS)
def test_opaque_call_of_threads_gets_check_where_routine_begins(tmp_path, form):
    prepared, texts = prepare_sources(
        tmp_path,
        {
            "columns.f90": FORMS,
            "sweeps.f90": write_opaque_sweep(form),
        },
        tuple(f"columns::{name}" for name in FORM_ROUTINES),
    )
    assert prepared["selection"]["entries"] > 0
    assert REFUSAL not in str(prepared["selection"]["rejected"])
    text = texts["columns.f90"]
    for name in sorted(FORM_ROUTINES):
        # The check comes before the kept array is allocated.
        routine = read_routine_text(text, name)
        check = f"{CHECK}'columns::{name}')"
        assert routine.count(check) == 1
        assert routine.index(check) < routine.index("allocated(f)")

    # These have no Entry and keep no array.
    for name in ("run", "run_next"):
        assert CHECK not in read_routine_text(text, name)
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize("name", ["work", "omp_work"])
@pytest.mark.parametrize(
    "call",
    [
        dedent("""\
            !$omp parallel
            call run_next(work, q, n)
            !$omp end parallel"""),
        dedent("""\
            !$omp parallel
            call inner()
            !$omp end parallel
            contains
            subroutine inner()
            call work(q, n)
            end subroutine"""),
    ],
)
def test_caller_can_supply_routine_to_threads(tmp_path, call, name):
    columns = FORMS.replace("call run_next(work, q, n)", call)
    columns = re.sub(r"\bwork\b", name, columns)
    prepared, texts = prepare_sources(
        tmp_path,
        {
            "columns.f90": columns,
            "sweeps.f90": write_sweep("call run(column, q(:,1), n)"),
        },
        tuple(f"columns::{name}" for name in FORM_ROUTINES),
    )
    assert {
        item["routine"]
        for item in prepared["selection"]["rejected"]
        if REFUSAL in item["reason"]
    } == {"columns::column"}

    # Another caller could hand `run` any of the others.
    text = texts["columns.f90"]
    assert CHECK not in read_routine_text(text, "column")
    assert text.count(CHECK) == len(FORM_ROUTINES) - 1


@pytest.mark.parametrize(
    "sweep",
    [
        write_sweep(CALLS),
        write_sweep(CONSTRUCTS["parallel do"]),
        # One thread makes these Opaque calls.
        write_opaque_sweep("pointer", directive=""),
        write_opaque_sweep(
            "pointer", directive="!$omp parallel\n!$omp end parallel\n"
        ),
    ],
)
def test_no_check_without_opaque_call_of_threads(tmp_path, sweep):
    _, texts = prepare_sources(
        tmp_path, {"columns.f90": COLUMNS, "sweeps.f90": sweep}, COLUMN
    )
    assert CHECK not in "".join(texts.values())


# `column` without what an Entry can hold.
PRINTING = SHARED.replace(
    "q(k) = 3*q(k)", "q(k) = 3*q(k)\n  if (q(k) < 0) print *, 'negative'"
)
PLAIN_PRINTING = PRINTING.replace("!$omp", "!")


def write_column(statements: str) -> str:
    """Write `columns` with a routine `column` that runs the statements."""
    return dedent("""\
        module columns
        implicit none
        contains
        subroutine column(q, n)
        {statements}
        end subroutine
        end module
        """).format(statements=statements)


# The sum of `column` lives from call to call.
SUMMING = write_column(
    dedent("""\
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: q(:)
        integer :: k, total
        total = 0
        do k = 1, n
          total = total + nint(q(k))
        end do
        do k = 1, n
          if (total > 0) q(k) = 3*q(k)
        end do""")
)

# FTC only makes the array a TARGET.
UNCHANGED = write_column(
    dedent("""\
        integer, intent(in) :: n
        real(8), contiguous, intent(inout) :: q(:)
        real(8), allocatable :: f(:)
        if (n < 0) print *, 'negative'""")
)

# The same behind another routine.
CALLED = dedent("""\
    module columns
    implicit none
    type :: scale
      real(8) :: factor
    end type
    type(scale) :: scales(4)
    contains
    subroutine through(q, n)
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: q(:)
    call column({arguments})
    end subroutine
    subroutine column({dummies})
    integer, intent(in) :: n
    real(8), contiguous, intent(inout) :: q(:)
    {body}
    end subroutine
    end module
    """)

# The rest of `column`.
SHARING = dedent("""\
    integer :: k
    !$omp do
    do k = 1, n
      q(k) = 3*q(k)
      if (q(k) < 0) print *, 'negative'
    end do
    !$omp end do""")
SHARING_INSIDE = dedent("""\
    call inner()
    contains
    subroutine inner()
    {sharing}
    end subroutine""").format(sharing=SHARING)
OPTIONAL = "logical, intent(in), optional :: given"

# Threads run `at`, which can point to any routine.
RUNNING = dedent("""\
    subroutine share(at)
    interface
    subroutine at()
    end subroutine
    end interface
    procedure(at), pointer :: work
    work => at
    !$omp parallel
    call work()
    !$omp end parallel
    end subroutine
    """)


RESET = dedent("""\
    contains
    subroutine reset(q)
    real(8), contiguous, intent(inout) :: q(:)
    integer :: k
    do k = 1, size(q)
      q(k) = 0
    end do
    end subroutine
    """)


def prepare_beside_entry(directory, columns: str, **options):
    """
    Prepare `columns` with an Entry of another routine, and an Opaque call of
    threads.
    """
    prepared = prepare_sources(
        directory,
        {
            "columns.f90": columns.replace("contains\n", RESET),
            "share.f90": RUNNING,
        },
        ("columns::*",),
        project_options=options,
    )
    assert prepared.project["selection"]["entries"] == 1
    return prepared


def list_checked(texts) -> set[str]:
    """List the routines that stop the program where several threads call."""
    return set(
        re.findall(rf"{re.escape(CHECK)}'(.*)'\)", "".join(texts.values()))
    )


@pytest.mark.parametrize(
    "columns",
    [
        # It lost the directive by which threads share the loop.
        PRINTING,
        # It gets Host access.
        PLAIN_PRINTING,
    ],
)
def test_check_covers_routine_that_changes(tmp_path, columns):
    prepared, texts = prepare_beside_entry(tmp_path, columns)
    assert "!$omp" not in texts["columns.f90"]
    assert list_checked(texts) == {"columns::reset", "columns::column"}
    check_prepared_fortran(tmp_path, prepared)


def test_check_covers_routine_that_keeps_sums(tmp_path):
    # `column` has no Entry, since FTC does not see the module.
    columns = SUMMING.replace("integer", "use unseen\ninteger", 1)
    _, texts = prepare_beside_entry(tmp_path, columns)
    assert "fort_kept1" in texts["columns.f90"]
    assert list_checked(texts) == {"columns::reset", "columns::column"}


@pytest.mark.parametrize(
    "columns",
    [
        UNCHANGED,
        # No threads share the iterations of a SIMD loop, whose directive is
        # all that a PURE routine may have.
        PLAIN.replace("subroutine column", "pure subroutine column", 1).replace(
            "do k", "!$omp simd\ndo k"
        ),
    ],
)
def test_no_check_of_routine_that_threads_can_share(tmp_path, columns):
    prepared, texts = prepare_beside_entry(tmp_path, columns)
    assert "!$omp" not in texts["columns.f90"]
    assert list_checked(texts) == {"columns::reset"}
    check_prepared_fortran(tmp_path, prepared)


def test_edit_changes_no_routine_for_one_thread(tmp_path):
    def edit(texts):
        return {
            path: text.replace("'negative'", "'none'")
            for path, text in texts.items()
        }

    _, texts = prepare_beside_entry(tmp_path, UNCHANGED, edit=edit)
    column = read_routine_text(texts["columns.f90"], "column")
    assert "TARGET :: f(:)" in column
    assert "print *, 'none'" in column
    assert list_checked(texts) == {"columns::reset"}


def rename_column(texts):
    """Give `column` and its versions other names, as an edit may."""
    return {
        path: re.sub(r"\bcolumn(?!s)", "column_gpu", text)
        for path, text in texts.items()
    }


@pytest.mark.parametrize(
    ("columns", "sweep", "checked"),
    [
        (COLUMNS, write_opaque_sweep("pointer"), set()),
        # Threads call the new name, which no pass has seen.
        (COLUMNS, write_sweep(CONSTRUCTS["parallel do"]), set()),
        # The routine lost its directive, and nothing else changes it.
        (UNCHANGED.replace("if (n", "!$omp barrier\nif (n"), RUNNING, set()),
        # `through` calls the version without the optional argument.
        (
            CALLED.format(
                arguments="q, n",
                dummies="q, n, given",
                body=f"{OPTIONAL}\n{SHARING}",
            ),
            RUNNING,
            {"columns::column_gpu_fort_1", "columns::through"},
        ),
    ],
    ids=["pointer", "direct", "lost", "version"],
)
def test_check_covers_routine_that_edit_renames(
    tmp_path, columns, sweep, checked
):
    prepared, texts = prepare_sources(
        tmp_path,
        {"columns.f90": columns, "sweeps.f90": sweep},
        ("columns::*",),
        project_options={"edit": rename_column},
    )
    assert list_checked(texts) == {"columns::column_gpu", *checked}
    check_prepared_fortran(tmp_path, prepared)


def test_routine_that_edit_adds_gets_no_check(tmp_path):
    # `column` lost its directive, and threads may run `note` as well.
    note = dedent("""\
        contains
        subroutine note()
        print *, 1
        end subroutine
        """)
    _, texts = prepare_beside_entry(
        tmp_path,
        PRINTING,
        edit=lambda texts: {
            path: text.replace("contains\n", note, 1)
            for path, text in texts.items()
            if path.name == "columns.f90"
        },
    )
    assert "subroutine note()" in texts["columns.f90"]
    assert list_checked(texts) == {"columns::reset", "columns::column"}


@pytest.mark.parametrize(
    "directive",
    [
        "!GCC$ ivdep",
        "!DIR$ ivdep",
        "!DEC$ ivdep",
        # Without the OpenMP directive, an empty line is left.
        "!GCC$ ivdep\n!$omp do\n! Four at once.\n!GCC$ unroll 4",
    ],
)
def test_directive_stays_above_first_loop(tmp_path, directive):
    # The array that `column` keeps is allocated there as well.
    columns = COLUMNS.replace(
        "do k",
        dedent("""\
            !$ integer :: id
            !GCC$ attributes noinline :: column
            {}
            do k = 1, n
              if (k < 0) stop 3
            end do
            do k""").format(directive),
        1,
    )
    prepared, texts = prepare_sources(
        tmp_path,
        {"columns.f90": columns, "sweeps.f90": write_opaque_sweep("pointer")},
        COLUMN,
    )
    column = read_routine_text(texts["columns.f90"], "column")
    places = [
        column.index(text)
        for text in (
            *("integer :: id", "!GCC$ attributes", CHECK, "allocated(f)"),
            *(directive.partition("\n")[0], "do k"),
        )
    ]
    assert places == sorted(places)
    check_prepared_fortran(tmp_path, prepared)


@pytest.mark.parametrize(
    ("columns", "selection", "checked"),
    [
        # `through` takes in the statements of `column`.
        (
            CALLED.format(arguments="q, n", dummies="q, n", body=SHARING),
            {"routines": ("columns::through",), "inline": COLUMN},
            {"columns::through"},
        ),
        # The call in `through` now names a version of `column` without the
        # optional argument.
        (
            CALLED.format(
                arguments="q, n",
                dummies="q, n, given",
                body=f"{OPTIONAL}\n{SHARING}",
            ),
            {"routines": ("columns::*",)},
            {"columns::through", "columns::column", "columns::column_fort_1"},
        ),
        # The internal routine of `column` lost them.
        (
            CALLED.format(
                arguments="q, n",
                dummies="q, n, given",
                body=f"{OPTIONAL}\n{SHARING_INSIDE}",
            ),
            {"routines": ("columns::*",)},
            {
                "columns::through",
                "columns::column::inner",
                "columns::column_fort_1",
                "columns::column_fort_1::inner",
            },
        ),
        # The version for an element of `scales` has one without the argument.
        (
            CALLED.format(
                arguments="q, n, scales(1)",
                dummies="q, n, by, given",
                body=f"type(scale), intent(in) :: by\n{OPTIONAL}\n"
                + SHARING.replace("3*", "by%factor*"),
            ),
            {"routines": ("columns::*",)},
            {
                "columns::through",
                "columns::column",
                "columns::column_fort_1",
                "columns::column_fort_1_fort_1",
            },
        ),
    ],
)
def test_check_covers_copies_of_routine_that_lost_directives(
    tmp_path, columns, selection, checked
):
    prepared, texts = prepare_sources(
        tmp_path, {"columns.f90": columns, "share.f90": RUNNING}, **selection
    )
    assert list_checked(texts) == checked
    check_prepared_fortran(tmp_path, prepared)


def test_version_of_routine_that_threads_run_gets_no_entry(tmp_path):
    columns = CALLED.format(
        arguments="q, n",
        dummies="q, n, given",
        body=f"{OPTIONAL}\n{SHARING}",
    )
    prepared, texts = prepare_sources(
        tmp_path,
        {
            # An Entry could hold these statements.
            "columns.f90": columns.replace("!$omp", "!").replace(
                "print *, 'negative'", "q(k) = 0"
            ),
            "work.f90": WORK.read_text().replace("column(", "through("),
        },
        ("columns::*", "work::driver"),
    )

    # `driver` calls `through` as well, which calls the version for both.
    assert "call column_fort_1(q, n)" in texts["columns.f90"]
    assert {
        item["routine"]
        for item in prepared["selection"]["rejected"]
        if REFUSAL in item["reason"]
    } == {"columns::through", "columns::column", "columns::column_fort_1"}
    assert prepared["selection"]["entries"] == 1


# `sweep` triples the columns of a module array.
# It has no array of its own, so only its directive changes.
ARRAY_COLUMNS = dedent("""\
    module columns
    implicit none
    real(8), allocatable :: q(:,:)
    contains
    subroutine column(j)
    integer, intent(in) :: j
    real(8) :: f(size(q, 1))
    integer :: k
    do k = 1, size(q, 1)
      f(k) = 2*q(k,j)
    end do
    do k = 1, size(q, 1)
      q(k,j) = q(k,j) + f(k)
    end do
    end subroutine
    end module
    """)
ARRAY_SWEEPS = dedent("""\
    module sweeps
    use columns
    implicit none
    contains
    subroutine sweep(m)
    integer, intent(in) :: m
    integer :: j
    !$omp parallel do
    do j = 1, m
      call column(j)
    end do
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "selection",
    [
        {"routines": ("columns::column", "sweeps::sweep")},
        {"routines": (), "reach": ("sweeps::sweep",)},
    ],
)
def test_source_loses_directives_without_other_change(tmp_path, selection):
    prepared, texts = prepare_sources(
        tmp_path,
        {"columns.f90": ARRAY_COLUMNS, "sweeps.f90": ARRAY_SWEEPS},
        **selection,
    )
    assert prepared["selection"]["entries"] == 1
    assert "!$omp" not in texts["sweeps.f90"]
    check_prepared_fortran(tmp_path, prepared)


# Threads of `sweep` call C code.
# An earlier statement can hand it a routine.
CALLING_C = dedent("""\
    module sweeps
    use columns
    use iso_c_binding
    implicit none
    interface
    subroutine register(work) bind(c)
    import
    type(c_funptr), value :: work
    end subroutine
    subroutine keep(work) bind(c)
    external :: work
    end subroutine
    subroutine notify() bind(c)
    end subroutine
    end interface
    type(c_funptr) :: kept
    type :: hooks
      procedure(column), pointer, nopass :: work
    end type
    type(hooks) :: hook
    contains
    subroutine sweep(m)
    integer, intent(in) :: m
    integer, external :: omp_get_thread_num
    external :: unknown
    integer :: j
    {before}
    !$omp parallel do
    do j = 1, m
      {call}
    end do
    end subroutine
    end module
    """)


# How C code can call `column`: a statement takes its address, or C code uses
# the routine's binding label.
ADDRESSED = [
    "call register(c_funloc(column))",
    "kept = c_funloc(column)",
    "call keep(column)",
    "call unknown(column)",
    "hook%work => column",
    "hook = hooks(column)",
]
LABEL = ""

# GNU Fortran accepts this one since version 16.
INITIAL = "type(hooks) :: hook = hooks(column)"


@pytest.mark.parametrize("before", [*ADDRESSED, INITIAL, LABEL])
@pytest.mark.parametrize(
    ("call", "outside_code", "running"),
    [
        ("call notify()", (), [*ADDRESSED, INITIAL, LABEL]),
        # What the description names runs only what it is handed.
        ("call notify()", ("notify",), [*ADDRESSED, INITIAL]),
        ("print *, omp_get_thread_num()", (), []),
    ],
)
def test_c_code_that_threads_call_may_call_back(
    tmp_path, before, call, outside_code, running
):
    columns = COLUMNS
    if before == LABEL:
        columns = columns.replace(
            "subroutine column(q, n)", "subroutine column(q, n) bind(c)"
        )
    sweeps = CALLING_C.format(before=before, call=call)
    if before == INITIAL:
        sweeps = sweeps.replace(before, "").replace(
            "type(hooks) :: hook", before
        )
    prepared, texts = prepare_sources(
        tmp_path,
        {"columns.f90": columns, "sweeps.f90": sweeps},
        COLUMN,
        outside_code=outside_code,
    )
    assert prepared["selection"]["entries"] == (before not in running)
    assert CHECK not in texts["columns.f90"]


# Routines that give C code what their caller gives them.
HANDING = {
    # An internal routine does so for its host.
    "dummy": dedent("""\
        subroutine hand(work)
        procedure(column) :: work
        call inner()
        contains
        subroutine inner()
        call register(c_funloc(work))
        end subroutine
        end subroutine
        end module"""),
    "pointer dummy": dedent("""\
        subroutine hand(work)
        procedure(column), pointer, intent(in) :: work
        hook%work => work
        end subroutine
        end module"""),
}


@pytest.mark.parametrize("name", HANDING)
def test_c_code_may_call_routine_behind_dummy(tmp_path, name):
    sweeps = CALLING_C.format(before="call hand(column)", call="call notify()")
    prepared, _ = prepare_sources(
        tmp_path,
        {
            "columns.f90": COLUMNS,
            "sweeps.f90": sweeps.replace("end module", HANDING[name]),
        },
        COLUMN,
    )
    assert prepared["selection"]["entries"] == 0


ARRAYS = RESIDENT / "local_arrays/arrays.f90"
TEAM_SOURCES = (
    ARRAYS,
    RESIDENT / "copies/values.f90",
    RESIDENT / "threads/teams.f90",
)
TEAM_MAIN = RESIDENT / "threads/teams_main.f90"

# The routines that the threads run.
TEAM_ROUTINES = (
    *("arrays::end_allocatable", "arrays::end_automatic", "arrays::end_block"),
    *("arrays::return_in_branch", "arrays::divide"),
    *("values::step", "values::divide"),
)
TEAM_SELECTION = (*TEAM_ROUTINES, "teams::grow")


def test_threads_release_no_array_and_manage_no_temporary(tmp_path):
    prepared, texts = prepare_sources(
        tmp_path, (*TEAM_SOURCES, TEAM_MAIN), TEAM_SELECTION
    )
    assert prepared["selection"]["entries"] == 1
    for routine in TEAM_ROUTINES:
        module, name = routine.split("::")
        text = read_routine_text(texts[f"{module}.f90"], name)
        assert "resident" not in text


def test_check_comes_before_release(tmp_path):
    _, texts = prepare_sources(
        tmp_path,
        {"arrays.f90": ARRAYS, "share.f90": RUNNING},
        ("arrays::end_*", "arrays::divide"),
    )
    checked = list_checked(texts)
    assert "arrays::end_allocatable" in checked
    for name in checked:
        routine = read_routine_text(
            texts["arrays.f90"], name.rpartition("::")[2]
        )
        assert routine.index(CHECK) < routine.index("resident%")


# Sources with threads that may run what FTC does not read or find.
UNREAD = {
    # The construct stands in a refused routine.
    "refused": write_sweep(
        dedent("""\
            if (n < 0) goto 10
            !$omp parallel
            print *, 1
            !$omp end parallel
            10 continue""")
    ),
    # The combiner of a reduction can run any function.
    "reducing": write_sweep(
        dedent("""\
            !$omp declare reduction(join: integer: omp_out = omp_in)
            !$omp parallel
            print *, 1
            !$omp end parallel""")
    ),
    "operator in clause": write_sweep(
        dedent("""\
            !$omp task if((1 .elsewhere. 2) > 0)
            print *, 1
            !$omp end task""")
    ),
}


@pytest.mark.parametrize("name", UNREAD)
def test_threads_may_call_any_routine_unseen(tmp_path, name):
    _, texts = prepare_sources(
        tmp_path, {"columns.f90": COLUMNS, "sweeps.f90": UNREAD[name]}, COLUMN
    )
    assert CHECK in texts["columns.f90"]
