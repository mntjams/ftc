"""
A host statement whose calls come to entries keeps the values on the device
where all it does with the arrays entries keep is read them, or hand them whole
to routines that see to their own.
"""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    prepare_sources,
    run_program,
)
from compiler.tests.source_paths import RESIDENT

FLOW = RESIDENT / "reaching_calls/flow/flow.f90"

MAIN = RESIDENT / "reaching_calls/flow/main.f90"

SELECTED = ("flow::axpy", "flow::grow", "flow::total", "flow::stage")


def _read_audit(tmp_path, source: Path | str = FLOW):
    prepared, _ = prepare_sources(tmp_path, {"flow.f90": source}, SELECTED)
    return {
        (item["routine"], item["text"]): (item["access"], item["arrays"])
        for item in prepared["audit"]
    }


@pytest.fixture(scope="module")
def read_flow_audit(tmp_path_factory):
    return _read_audit(tmp_path_factory.mktemp("flow"))


def test_function_referenced_without_arguments_is_call(read_flow_audit):
    # total's entry needs w on the device, and the statement writes w once it
    # returns: no hand-over of w to the host covers that.
    assert read_flow_audit["flow::stage", "w(2) = total()"] == ("leave", ["w"])


def test_array_statement_only_reads_comes_back_before_its_calls_and_stay_goes_on(
    read_flow_audit,
):
    # beta(k) is read for the argument before axpy runs; u and w are axpy's.
    assert read_flow_audit["flow::stage", "CALL axpy(u, w, beta(k))"] == (
        "arrays",
        ["beta"],
    )


def test_array_that_host_code_behind_call_reads_ends_stay(tmp_path):
    # OpenMP SINGLE keeps peek on the host without following its calls.
    source = FLOW.read_text().replace(
        "w(1) = beta(k)",
        dedent("""\
            !$omp single
            w(1) = beta(k)
            !$omp end single"""),
    )
    audit = _read_audit(tmp_path, source)

    # peek reads beta after its entry ran, where the call cannot see when.
    assert audit["flow::stage", "CALL peek(k)"][0] == "leave"


@pytest.mark.cuda
def test_values_statement_reads_before_its_calls_are_newest(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (FLOW,),
        {"main": MAIN},
        SELECTED,
        minimum_nests=3,
    )

    # grow changes beta on the device in every stage; the argument of the next
    # call reads it on the host.
    assert (
        run_program(binaries["main"], cwd=tmp_path).output
        == run_program(binaries["main-native"], cwd=tmp_path).output
    )


PARTS = dedent("""\
    module parts
    implicit none
    contains
    subroutine double(v)
    real(8), intent(inout) :: v(:)
    integer :: i
    do i = 1, size(v)
      v(i) = 2 * v(i)
    end do
    end subroutine
    subroutine triple(v, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: v(n)
    integer :: i
    do i = 1, n
      v(i) = 3 * v(i)
    end do
    end subroutine
    subroutine run(line, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: line(:)
    call double(line)
    call double(line(2:n-1))
    call double(line(1:n:2))
    call triple(line(2:n-1), n-2)
    end subroutine
    end module
    """)


def test_assumed_shape_dummy_keeps_section_on_device(
    tmp_path,
):
    prepared, _ = prepare_sources(tmp_path, {"parts.f90": PARTS}, ("parts::*",))
    audit = {item["text"]: item["access"] for item in prepared["audit"]}

    # double's entry binds the part, or gives the values back first and runs its
    # loop where it cannot: the stay goes on.
    # triple's dummy of explicit shape may get a copy of the section, made from
    # host memory.
    assert audit == {"CALL triple(line(2 : n - 1), n - 2)": "leave"}


HELD = RESIDENT / "reaching_calls/held/held.f90"

HELD_MAIN = RESIDENT / "reaching_calls/held/main.f90"


def test_array_component_passed_whole_belongs_to_routine(tmp_path):
    prepared, _ = prepare_sources(tmp_path, (HELD,), ("held::*",))
    audit = {item["text"]: item["access"] for item in prepared["audit"]}

    # A component of an object stands in memory as an array does: handed whole,
    # or as a section that a dummy of assumed shape takes where it stands, it is
    # double's, as a whole array would be.
    assert audit == {"CALL triple(current % other(2 : n - 1), n - 2)": "leave"}


@pytest.mark.cuda
def test_array_component_handed_whole_keeps_its_newest_values(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (HELD,),
        {"main": HELD_MAIN},
        ("held::*",),
        minimum_nests=1,
    )

    assert (
        run_program(binaries["main"], cwd=tmp_path).output
        == run_program(binaries["main-native"], cwd=tmp_path).output
    )


HISTORY = RESIDENT / "reaching_calls/history/history.f90"

HISTORY_MAIN = RESIDENT / "reaching_calls/history/main.f90"


def test_only_reads_after_calls_ask_for_what_entries_got(tmp_path):
    prepared, text = prepare_sources(
        tmp_path, (HISTORY,), ("history::*",)
    ).select_source("history.f90")
    asked = [
        (item["routine"], item["text"].split("(")[0], item["arrays"])
        for item in prepared["audit"]
        if item["routine"] != "history::pass_level"
    ]

    # Only a loop names `work` in a call, and `flat(1, 1)` hands on its array.
    # `total` is PURE and cannot ask for its Dummy argument.
    assert asked == [
        ("history::pass_first_element", "PRINT *, INT", ["flat"]),
        ("history::pass_first_element", "norm = total", ["flat"]),
        ("history::pass_in_loop", "PRINT *, INT", ["work"]),
        ("history::pass_in_loop", "DEALLOCATE", ["work"]),
    ]

    # No access could stand between a launch in this loop and the next read.
    loop = text.split("subroutine sample")[1].split("do k")[0]
    assert "resident%end_epoch" in loop


def _prepare_run(tmp_path, body, *, routines=""):
    """
    Prepare a Routine `run` with `body` and check that its Fortran compiles.

    `step` reads its first argument on the host and changes `u` in an Entry,
    which `fill` does with its argument. `relax` changes `u` and `count`. A loop
    that stores into `seen` or `copies` point by point gets one Host access for
    all of it.
    """
    source = dedent("""\
        module steps
        implicit none
        type cell
          real(8) :: x = 1
        end type
        type(cell) :: cells(8)
        type(cell), allocatable :: copies(:)
        real(8) :: u(8) = 1, control(4) = 1, resident(8) = 0, present(8)
        real(8), allocatable :: seen(:)
        integer :: count(8) = 4
        character(len=8) :: names(3) = "a"
        contains
        subroutine step(values, n)
        integer, intent(in) :: n
        real(8), intent(in) :: values(2)
        real(8) :: factor
        integer :: i
        factor = values(1) + values(2)
        do i = 1, n
          u(i) = u(i) * factor
        end do
        end subroutine
        subroutine fill(a, n)
        integer, intent(in) :: n
        real(8), intent(inout) :: a(n)
        integer :: i
        do i = 1, n
          a(i) = a(i) + i
        end do
        end subroutine
        real(8) function relax(factor)
        real(8), intent(in) :: factor
        integer :: i
        do i = 1, 8
          u(i) = u(i) * factor
          count(i) = count(i) + 1
        end do
        relax = factor
        end function
        {routines}
        subroutine run(s)
        real(8), intent(inout) :: s
        integer :: k
        {body}
        end subroutine
        end module
        """).format(routines=routines, body=dedent(body))
    prepared, text = prepare_sources(
        tmp_path, {"steps.f90": source}, ("steps::*",)
    ).select_source("steps.f90")
    check_prepared_fortran(tmp_path, prepared)
    return prepared, text.split("subroutine run")[1]


def _audit_run(tmp_path, body, *, routines=""):
    prepared, _ = _prepare_run(tmp_path, body, routines=routines)
    return [
        (item["access"], item["arrays"])
        for item in prepared["audit"]
        if item["routine"] == "steps::run"
    ]


FORWARD = dedent("""\
    subroutine forward(x, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: x(2)
    call {callee}(x, n)
    end subroutine
    """)

LABEL = dedent("""\
    subroutine label(tags)
    character(len=*), intent(in) :: tags(*)
    if (tags(1) == "a") print *, "first"
    u(1) = relax(2d0)
    end subroutine
    """)


@pytest.mark.parametrize(
    ("body", "routines"),
    [
        (
            """\
            do k = 1, 5
              control(2) = relax(0.5d0)
              call step(control(2), 8)
            end do
            """,
            "",
        ),
        (
            """\
            do while (control(3) < 5)
              call step(control(3), 8)
            end do
            """,
            "",
        ),
        (
            "control(2) = relax(0.5d0)\ncall forward(control(2), 8)",
            FORWARD.format(callee="step"),
        ),
        ('call label(names(1))\nprint *, names\nnames = "b"', LABEL),
    ],
    ids=["loop", "while", "forwarded", "characters"],
)
def test_part_that_no_entry_gets_needs_no_access(tmp_path, body, routines):
    """The device never holds the array: only host code reads the part."""
    assert _audit_run(tmp_path, body, routines=routines) == []


PARTS_ELSEWHERE = {
    "while": """\
        do while (control(3) < 5)
          call step(control(3), 8)
        end do
        """,
    "loop": """\
        do k = 1, 3
          control(2) = k
          call step(control(2), 8)
          seen(k) = k
        end do
        """,
}


@pytest.mark.parametrize(
    "body", PARTS_ELSEWHERE.values(), ids=PARTS_ELSEWHERE.keys()
)
def test_part_that_only_other_entries_get_keeps_epoch(tmp_path, body):
    """`fill` leaves `control` on the device. No Entry in the loop uses it."""
    body = "call fill(control(1), 4)\n" + dedent(body)
    _, run = _prepare_run(tmp_path, body)
    assert "resident%held(control)" in run
    assert "resident%end_epoch" not in run


def test_generic_that_cannot_mean_scalar_routine_keeps_epoch(tmp_path):
    """`x` is an array by a separate DIMENSION, and `scalar` takes none."""
    source = RESIDENT / "entry_compilation/separate_dimension.f90"
    prepared, _ = prepare_sources(tmp_path, (source,), ("work::*",))
    assert prepared["selection"]["entries"] == 1
    assert prepared["audit"] == []


def test_part_that_forwarded_call_gives_to_entry_needs_access(tmp_path):
    body = "call forward(control(2), 2)\nprint *, control"
    assert _audit_run(
        tmp_path, body, routines=FORWARD.format(callee="fill")
    ) == [("arrays", ["control"])]


def test_array_named_like_runtime_import_still_compiles(tmp_path):
    _audit_run(tmp_path, "call fill(resident(1), 8)\nprint *, resident")


@pytest.mark.parametrize(
    ("body", "array"),
    [
        (
            """\
            do 10 k = 1, count(1)
              s = s + relax(2d0)
            10 continue
            """,
            "count",
        ),
        ("if (u(1) < 9) s = relax(2d0)", "u"),
        ("s = relax(2d0) + count(1)", "count"),
    ],
    ids=["labelled_loop_bound", "one_line_if", "same_statement"],
)
def test_array_read_only_before_launch_keeps_epoch(tmp_path, body, array):
    """Within a statement no function may change what the rest of it reads."""
    assert _audit_run(tmp_path, body) == [("arrays", [array])]


def test_access_in_branch_follows_launch_of_condition(tmp_path):
    prepared, run = _prepare_run(tmp_path, "if (relax(2d0) > 0) s = u(1)")
    assert [
        item["access"]
        for item in prepared["audit"]
        if item["routine"] == "steps::run"
    ] == ["arrays"]
    run = run.lower()
    assert run.index("relax(") < run.index("resident%observe")


CELLS = dedent("""\
    subroutine shift(p)
    type(cell), intent(inout) :: p(:)
    integer :: i
    do i = 1, ubound(p, 1)
      p(i)%x = p(i)%x + 1
    end do
    end subroutine
    subroutine sweep()
    call shift(cells)
    end subroutine
    subroutine shift_all()
    integer :: i
    do i = 1, 8
      cells(i)%x = cells(i)%x + 1
    end do
    end subroutine
    """)


@pytest.mark.parametrize(
    ("call", "read"),
    [
        ("sweep()", "seen(k) = cells(1)%x"),
        ("shift_all()", "copies(k) = cells(1)"),
    ],
    ids=["field_of_changed_table", "table_of_changed_field"],
)
def test_field_and_its_table_count_as_one_array(tmp_path, call, read):
    """The loop reads what the Entry behind its call changed."""
    body = f"""\
        do k = 1, 3
          call {call}
          {read}
        end do
        """
    _, run = _prepare_run(tmp_path, body, routines=CELLS)
    assert "resident%end_epoch" in run


@pytest.mark.parametrize(
    ("call", "ends"),
    [("fill(control, 4)", False), ("change()", True)],
    ids=["other_dummy_of_same_name", "dummy_of_host"],
)
def test_loop_reads_dummy_that_entry_behind_call_may_change(
    tmp_path, call, ends
):
    """`fill` changes an `a` of its own, `change` the one of `visit`."""
    visit = dedent("""\
        subroutine visit(a)
        real(8), intent(inout) :: a(:)
        integer :: k
        do k = 1, 3
          call {call}
          seen(k) = a(1)
        end do
        contains
        subroutine change()
        integer :: i
        do i = 1, ubound(a, 1)
          a(i) = a(i) + 1
        end do
        end subroutine
        end subroutine
        """).format(call=call)
    prepared, _ = _prepare_run(tmp_path, "call visit(u)", routines=visit)
    (source,) = prepared["sources"]
    text = Path(source["resident"]).read_text()
    visit = text.split("subroutine visit")[1].split("contains")[0]
    assert ("resident%end_epoch" in visit) is ends


def test_unselected_routine_gives_array_to_entry(tmp_path):
    """The device keeps `u` and `w`, though no Entry names them."""
    steps = dedent("""\
        module steps
        implicit none
        real(8), allocatable :: u(:), w(:), seen(:)
        contains
        subroutine fill(a, n)
        integer, intent(in) :: n
        real(8), intent(inout) :: a(n)
        integer :: i
        do i = 1, n
          a(i) = a(i) + i
        end do
        end subroutine
        end module
        """)
    forwards = dedent("""\
        module forwards
        use steps
        implicit none
        contains
        subroutine forward()
        call fill(u, 8)
        end subroutine
        subroutine pass_on(x)
        real(8), intent(inout) :: x(4)
        call fill(x, 4)
        end subroutine
        end module
        """)
    drives = dedent("""\
        module drives
        use forwards
        implicit none
        contains
        subroutine drive()
        integer :: k
        call forward()
        print *, u(1)
        do k = 1, 3
          call forward()
          seen(k) = u(1)
        end do
        call pass_on(w(1))
        print *, w(2)
        end subroutine
        end module
        """)
    prepared, texts = prepare_sources(
        tmp_path,
        {"steps.f90": steps, "forwards.f90": forwards, "drives.f90": drives},
        ("steps::*", "drives::*"),
    )
    check_prepared_fortran(tmp_path, prepared)
    before, after, _ = texts["drives.f90"].split("call forward")
    assert "resident%observe" not in before
    assert after.index("resident%observe") < after.index("print *")
    assert after.index("print *") < after.index("resident%end_epoch")
    assert "resident%held(w)" in texts["drives.f90"]


def test_loop_calls_routine_whose_declaration_reads_changed_array(tmp_path):
    """The Entry of `sized` changes `u` before the next trip declares it."""
    sized = dedent("""\
        subroutine sized(s)
        real(8), intent(inout) :: s
        real(8) :: scratch(int(u(1)))
        integer :: i
        do i = 1, 8
          u(i) = u(i) + 1
        end do
        scratch = 1
        s = s + sum(scratch)
        end subroutine
        """)
    body = """\
        do k = 1, 3
          call sized(s)
          seen(k) = k
        end do
        """
    _, run = _prepare_run(tmp_path, body, routines=sized)
    assert "resident%end_epoch" in run


INHERITED = {
    "both_short": ("raise_values(tab(l))", "tab(2)%b(1)"),
    "parent_passed": ("raise_values(tab(l)%base)", "tab(2)%b(1)"),
    "parent_read": ("raise_values(tab(l))", "tab(2)%base%b(1)"),
    "named_like_its_type": ("raise_part(tab(l)%part)", "tab(2)%part%b(1)"),
}


@pytest.mark.parametrize(
    ("call", "read"), INHERITED.values(), ids=INHERITED.keys()
)
def test_loop_reads_inherited_component_under_each_name(tmp_path, call, read):
    """`tab(2)%base%b` and `tab(2)%b` are one array."""
    source = dedent("""\
        module shapes
        implicit none
        type base
          real(8), allocatable :: b(:)
        end type
        type part
          real(8), allocatable :: b(:)
        end type
        type, extends(base) :: ext
          type(part) :: part
        end type
        type(ext), allocatable :: tab(:)
        real(8), allocatable :: seen(:)
        contains
        subroutine raise_values(x)
        class(base), intent(inout) :: x
        integer :: i
        do i = 1, 8
          x%b(i) = x%b(i) + 1
        end do
        end subroutine
        subroutine raise_part(x)
        type(part), intent(inout) :: x
        integer :: i
        do i = 1, 8
          x%b(i) = x%b(i) + 1
        end do
        end subroutine
        subroutine visit(l)
        integer, intent(in) :: l
        integer :: k
        do k = 1, 3
          call {call}
          seen(k) = {read}
        end do
        end subroutine
        end module
        """).format(call=call, read=read)
    prepared, text = prepare_sources(
        tmp_path, {"shapes.f90": source}, ("shapes::*",)
    ).select_source("shapes.f90")
    check_prepared_fortran(tmp_path, prepared)
    assert prepared["selection"]["entries"] == 2
    assert "resident%end_epoch" in text.split("subroutine visit")[1]


READ_IN_OTHER_WORDS = {
    "namelist": "write (10, nml=values)",
    "array_named_like_inquiry": "seen(k) = present(1)",
}


@pytest.mark.parametrize(
    "read", READ_IN_OTHER_WORDS.values(), ids=READ_IN_OTHER_WORDS.keys()
)
def test_loop_reads_changed_array_in_other_words(tmp_path, read):
    visit = dedent("""\
        subroutine grow()
        integer :: i
        do i = 1, 8
          present(i) = present(i) + 1
          u(i) = u(i) + 1
        end do
        end subroutine
        subroutine visit()
        namelist /values/ u
        integer :: k
        do k = 1, 3
          call grow()
          seen(k) = k
          {read}
        end do
        end subroutine
        """).format(read=read)
    prepared, _ = _prepare_run(tmp_path, "call visit()", routines=visit)
    (source,) = prepared["sources"]
    text = Path(source["resident"]).read_text()
    visit = text.split("subroutine visit")[1].split("end subroutine")[0]
    assert "resident%end_epoch" in visit


def test_external_routine_gives_array_to_entry_in_loop(tmp_path):
    levels = dedent("""\
        module levels
        implicit none
        real(8), allocatable :: u(:), seen(:)
        contains
        subroutine step()
        integer :: i
        do i = 1, 8
          u(i) = u(i) + 1
        end do
        end subroutine
        end module
        """)
    forward = dedent("""\
        subroutine forward()
        use levels, only: step
        call step()
        end subroutine
        """)
    drives = dedent("""\
        module drives
        use levels
        implicit none
        contains
        subroutine drive()
        integer :: k
        do k = 1, 3
          call forward()
          seen(k) = u(1)
        end do
        end subroutine
        end module
        """)
    prepared, texts = prepare_sources(
        tmp_path,
        {"levels.f90": levels, "forward.f90": forward, "drives.f90": drives},
        ("levels::*", "drives::*"),
    )
    check_prepared_fortran(tmp_path, prepared)
    assert "resident%end_epoch" in texts["drives.f90"]


def test_part_that_declaration_reads_comes_back_before_call(tmp_path):
    """`sized` cannot ask for it before its declarations use it."""
    sized = dedent("""\
        subroutine sized(a, n)
        integer, intent(in) :: n
        real(8), intent(inout) :: a(n)
        real(8) :: scratch(int(a(1)))
        scratch = 1
        a(2) = sum(scratch)
        end subroutine
        """)
    body = "call fill(control(1), 4)\ncall sized(control(1), 4)"
    findings = _audit_run(tmp_path, body, routines=sized)
    assert [arrays for _, arrays in findings] == [["control"]]


@pytest.mark.parametrize(
    "launch",
    ["call shift_all()", "call shift(cells)"],
    ids=["table", "dummy_table"],
)
def test_object_whose_field_entry_behind_call_binds_ends_epoch(
    tmp_path, launch
):
    """`lift` changes `c%x` on the host after its Entry got all `cells%x`."""
    lift = dedent("""\
        subroutine lift(c)
        type(cell), intent(inout) :: c
        {launch}
        c%x = c%x + 1
        end subroutine
        """).format(launch=launch)
    body = "call shift_all()\ncall lift(cells(2))"
    findings = _audit_run(tmp_path, body, routines=CELLS + lift)
    assert findings == [("leave", ["cells"])]


def test_object_of_gathered_table_ends_epoch(tmp_path):
    """`lift` changes a List after its Entry gathered those of the table."""
    walls = RESIDENT / "list_gathers/mutate_in_stay/walls.f90"
    lift = dedent("""\
        subroutine lift(p)
          type(point), intent(inout) :: p
          call interpolate()
          p%ip(1)%coef = 6
        end subroutine
        """)
    source = (
        walls.read_text()
        .replace("subroutine run_stay()", lift + "subroutine run_stay()")
        .replace("call mutate_points()", "call lift(points(3))")
    )
    prepared, _ = prepare_sources(
        tmp_path, {"walls.f90": source}, ("walls::*",)
    )
    accesses = {item["text"]: item["access"] for item in prepared["audit"]}
    assert accesses["CALL lift(points(3))"] == "leave"


def test_object_whose_fields_entry_behind_call_binds_ends_epoch(tmp_path):
    """`smooth` changes `x%h` after an Entry behind it got all `levels%h`."""
    prepared, _ = prepare_sources(tmp_path, (HISTORY,), ("history::*",))
    accesses = {
        item["text"]: item["access"]
        for item in prepared["audit"]
        if item["routine"] == "history::pass_level"
    }
    assert accesses["CALL smooth(levels(3), 3)"] == "leave"


@pytest.mark.cuda
def test_host_reads_what_entries_in_loop_or_by_element_change(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (HISTORY,),
        {"main": HISTORY_MAIN},
        ("history::*",),
        minimum_nests=4,
    )

    assert (
        run_program(binaries["main"], cwd=tmp_path).output
        == run_program(binaries["main-native"], cwd=tmp_path).output
    )
