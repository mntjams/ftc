"""Callbacks can launch Entries before reading module data on the host."""

from textwrap import dedent, indent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    write_if_action,
)
from compiler.tests.source_paths import RESIDENT

REENTRY = RESIDENT / "reentry"


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("callback.f90", "3\n3\n6\n6\n"),
        ("external.f90", "1\n2\n2\n3\n4\n4\n"),
    ],
)
def test_pointer_callback_reads_latest_increment(
    tmp_path, resident_builder, source, expected
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (REENTRY / source,),
        {"main": REENTRY / "main.f90"},
        ("work::step", "work::advance"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output == expected


def test_forwarded_callback_keeps_target_and_uncertainty(tmp_path):
    source = (
        (REENTRY / "callback.f90")
        .read_text()
        .replace(
            "  subroutine step(k)",
            dedent("""\
            subroutine relay(g)
              procedure(touch) :: g
              call apply(g)
            end subroutine
            subroutine step(k)
            """),
        )
        .replace("call apply(touch)", "call relay(touch)")
    )
    check_dispatch(tmp_path, source, "CALL f")


def check_dispatch(tmp_path, source, statement):
    """Keep the supplied callback visible and guard unknown targets."""
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step", "work::advance")
    )
    assert "work::touch" in report["followed"]
    (call,) = [item for item in report["audit"] if item["text"] == statement]
    assert call["calls"] == ["$unresolved", "work::touch"]
    assert call["access"] == "leave"


@pytest.mark.parametrize(
    "declaration",
    [
        "integer, external :: g",
        "procedure(touch) :: g",
        dedent("""\
            interface
              integer function g()
              end function
            end interface"""),
    ],
    ids=["external", "procedure", "interface"],
)
def test_function_callback_guards_unseen_caller(tmp_path, declaration):
    source = dedent(f"""\
        module work
          implicit none
          integer, allocatable :: a(:)
        contains
          subroutine advance()
            integer i
            do i = 1, size(a)
              a(i) = a(i) + 1
            end do
          end subroutine
          integer function touch()
            touch = a(1)
          end function
          integer function other()
            call advance()
            other = a(1)
          end function
          subroutine apply(g)
            {declaration}
            integer k
            k = g()
            print *, k
          end subroutine
          subroutine step()
            call advance()
            call apply(touch)
          end subroutine
        end module
        """)
    check_dispatch(tmp_path, source, "k = g()")


def test_external_function_can_reenter_before_read(tmp_path):
    report, _ = prepare_sources(
        tmp_path, (REENTRY / "external.f90",), ("work::step", "work::advance")
    )
    assert any(
        item["text"] == "CALL p(other)" and item["access"] == "leave"
        for item in report["audit"]
    )


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "forwarded"])
@pytest.mark.parametrize(
    "separate", [True, False], ids=["statement", "attribute"]
)
def test_outside_code_retains_typed_function_argument(
    tmp_path, direct, separate
):
    interface = dedent("""\
        interface
          subroutine register(p)
            integer, external :: p
          end subroutine
        end interface
        contains""")
    source = (
        (REENTRY / "external.f90")
        .read_text()
        .replace("contains", interface)
        .replace("procedure(touch) :: f", "integer, external :: f")
        .replace("k = f()", "call register(f)")
        .replace("    print '(i0)', k", "")
        .replace("    p => apply", "    call advance()")
        .replace("call p(other)", "call finish()")
    )
    if direct:
        source = source.replace("call apply(touch)", "call register(other)")
    if separate:
        name = "other" if direct else "f"
        source = source.replace(
            f"integer, external :: {name}",
            dedent(f"""\
                integer :: {name}
                external :: {name}"""),
        )

    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance"),
        outside_code=("register", "finish"),
    )
    assert [
        item["text"] for item in report["audit"] if item["access"] == "leave"
    ] == [
        "CALL register(other)" if direct else "CALL apply(touch)",
        "CALL finish",
    ]


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize(
    ("interface", "statement", "access"),
    [
        # No Entry runs in `apply`, so the values come back before its call.
        ("read_at", "CALL apply(read_at)", "publish"),
        ("other", "k = f(1)", "leave"),
    ],
)
def test_callback_interface_controls_reentry(
    tmp_path, internal, interface, statement, access
):
    source = (
        (REENTRY / "pure.f90")
        .read_text()
        .replace("procedure(read_at)", f"procedure({interface})")
    )
    scope = "work"
    if internal:
        scope = "work::step"
        source = source.replace("end subroutine step", "contains").replace(
            "end module",
            dedent("""\
                end subroutine step
                end module"""),
        )

    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance", f"{scope}::apply"),
    )
    assert [
        item["text"] for item in report["audit"] if item["access"] == access
    ] == [statement]


@pytest.mark.cuda
def test_pure_callback_reads_device_write_and_keeps_epoch(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (REENTRY / "pure.f90",),
        {"main": REENTRY / "main.f90"},
        ("work::step", "work::advance"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=4)
    assert output == "1\n2\n3\n4\n"


def test_intrinsic_result_type_does_not_prove_pure_callback(tmp_path):
    source = (REENTRY / "pure.f90").read_text().replace("read_at", "integer")
    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance", "work::apply"),
    )
    (call,) = [item for item in report["audit"] if item["text"] == "k = f(1)"]
    assert call["access"] == "leave"


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("array", ["i", "value"])
def test_array_callback_keeps_guard_for_both_declarations(
    tmp_path, array, separate
):
    source = (REENTRY / "pure.f90").read_text()
    declaration = (
        "integer, intent(in) :: i" if array == "i" else "integer :: value"
    )
    shaped = (
        dedent(f"""\
            {declaration}
            dimension {array}(1)""")
        if separate
        else f"{declaration}(1)"
    )
    expression = "f([1])" if array == "i" else "sum(f(1))"
    source = (
        source.replace(declaration, shaped, 1)
        .replace("value = a(i)", "value = a(1)")
        .replace("k = f(1)", f"k = {expression}")
    )
    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance", "work::apply"),
    )
    (call,) = [
        item for item in report["audit"] if item["text"].startswith("k = ")
    ]
    assert call["access"] == "leave"


FORWARD = REENTRY / "forward.f90"
SELECTED = (
    "work::step",
    "work::step::stage",
    "work::step::extra",
    "work::forward",
    "boundaries::left",
    "boundaries::right",
)


def test_internal_dispatch_covers_direct_callers(tmp_path):
    report, _ = prepare_sources(tmp_path, (FORWARD,), SELECTED)
    assert not [
        item
        for item in report["audit"]
        if item["routine"] == "work::step::stage"
    ]


@pytest.mark.parametrize(
    ("declaration", "target", "dispatch"),
    [
        ("stage", "stage", "p(other, extra)"),
        ("face", "other", "stage(p, extra)"),
    ],
)
def test_indirect_caller_or_actual_keeps_guard(
    tmp_path, declaration, target, dispatch
):
    source = FORWARD.read_text().replace(
        "    if (k == 1) then\n      call stage(left, extra)",
        dedent(f"""\
            procedure({declaration}), pointer :: p
            if (k == 1) then
              p => {target}
              call {dispatch}"""),
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, SELECTED)
    (call,) = [
        item for item in report["audit"] if item["text"] == "CALL boundary(a)"
    ]
    assert call["access"] == "leave"
    assert call["calls"] == ["$unresolved", "boundaries::right"]


def test_public_dispatch_checks_forwarded_targets(tmp_path):
    report, _ = prepare_sources(tmp_path, (FORWARD,), SELECTED)
    (call,) = [
        item for item in report["audit"] if item["text"] == "CALL callback(x)"
    ]
    assert call["access"] == "leave"
    assert call["calls"] == [
        "$unresolved",
        "boundaries::left",
        "boundaries::right",
    ]
    assert call.get("unless") == "callback is left or right"


def test_generic_name_cannot_test_callback_identity(tmp_path):
    source = (
        FORWARD.read_text()
        .replace(
            "  abstract interface",
            dedent("""\
                interface generic
                  module procedure left
                end interface
                abstract interface"""),
        )
        .replace(
            "use boundaries",
            "use boundaries, left => generic, specific => left",
        )
        .replace("stage(left, extra)", "stage(specific, extra)")
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, SELECTED)
    (call,) = [
        item for item in report["audit"] if item["text"] == "CALL callback(x)"
    ]
    assert call["access"] == "leave"
    assert "unless" not in call


@pytest.mark.cuda
@pytest.mark.parametrize("unknown", [False, True])
def test_forwarded_callback_launches_only_for_guarded_targets(
    tmp_path, resident_builder, unknown
):
    main = (REENTRY / "main.f90").read_text()
    if unknown:
        main = main.replace(
            "  allocate(a(1000))",
            dedent("""\
                procedure(face), pointer :: chosen
                chosen => other
                allocate(a(1000))"""),
        ).replace(
            "  call step(2)",
            dedent("""\
                call left(a)
                call forward(a, chosen)"""),
        )
    _, binaries = build_programs(
        tmp_path, resident_builder, (FORWARD,), {"main": main}, SELECTED
    )
    output = check_queue_modes(
        binaries, "main", tmp_path, launches=4 if unknown else 6
    )
    assert output == ("3\n5\n5\n" if unknown else "3\n8\n")


@pytest.mark.parametrize("extra", [(), ("work::other",)])
def test_callback_can_deallocate_before_its_first_statement(tmp_path, extra):
    report, _ = prepare_sources(
        tmp_path,
        (REENTRY / "reset.f90",),
        (
            "work::step",
            "work::step::stage",
            "work::forward",
            "work::reset",
            *extra,
        ),
    )
    assert {
        item["text"]
        for item in report["audit"]
        if item["access"] == "leave" and "unless" not in item
    } >= {"CALL f(a)", "CALL callback(a)"}


RELAY = REENTRY / "relay.f90"
RELAYED = ("m::step", "m::step::stage", "m::step::relay", "m::step::bump")


def find_audit(report, statement):
    """Find the audit entries of one statement."""
    return [item for item in report["audit"] if item["text"] == statement]


def apply_edits(source, edits):
    """Replace each old text, which must occur, with its new text."""
    for old, new in edits:
        assert old in source
        source = source.replace(old, new)
    return source


@pytest.mark.parametrize("actual", ["f", "bump"])
@pytest.mark.parametrize("unselected", ["call step()", "continue"])
def test_internal_forwarding_keeps_complete_targets(
    tmp_path, actual, unselected
):
    source = (
        RELAY.read_text()
        .replace("call relay(f)", f"call relay({actual})")
        .replace("    call step()", f"    {unselected}")
    )
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, RELAYED)
    assert not find_audit(report, "CALL g")


# Forward g back to stage, around a cycle.
CYCLE = [
    ("    subroutine stage", "    recursive subroutine stage"),
    ("    subroutine relay", "    recursive subroutine relay"),
    (
        "      call g()",
        dedent("""\
                  call g()
                  if (a(1) < 0) call stage(g)"""),
    ),
]


def test_grounded_cycle_keeps_complete_targets(tmp_path):
    source = apply_edits(RELAY.read_text(), CYCLE)
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, RELAYED)
    assert not find_audit(report, "CALL g")


# Each keeps a target of relay's dummy unproven.
OPEN_FORWARDING = {
    "pointer": [
        (
            "    call stage(bump)",
            dedent("""\
                call stage(bump)
                call pick()"""),
        ),
        (
            "    subroutine bump()",
            dedent("""\
                subroutine pick()
                  procedure(tick), pointer :: p
                  p => bump
                  call stage(p)
                end subroutine
                subroutine bump()"""),
        ),
    ],
    "pointer to relay": [
        (
            "    subroutine bump()",
            dedent("""\
                subroutine pick()
                  procedure(tick), pointer :: p
                  p => relay
                end subroutine
                subroutine bump()"""),
        ),
    ],
    "relay passed on": [
        (
            "    subroutine bump()",
            dedent("""\
                subroutine hand()
                  call pass(relay)
                end subroutine
                subroutine pass(r)
                  external :: r
                end subroutine
                subroutine bump()"""),
        ),
    ],
}


# A pointer passed into the cycle leaves it without proof.
OPEN_FORWARDING["cycle"] = [*CYCLE, *OPEN_FORWARDING["pointer"]]


@pytest.mark.parametrize("edits", OPEN_FORWARDING.values(), ids=OPEN_FORWARDING)
def test_open_forwarding_keeps_guard(tmp_path, edits):
    source = apply_edits(RELAY.read_text(), edits)
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, RELAYED)
    (call,) = find_audit(report, "CALL g")
    assert call["access"] == "leave"
    assert call["calls"] == ["$unresolved", "m::step::bump"]


def test_module_routine_in_forwarding_keeps_guard(tmp_path):
    source = (
        RELAY.read_text()
        .replace("call relay(f)", "call mid(f)")
        .replace(
            "  subroutine other()",
            dedent("""\
              subroutine mid(h)
                procedure(tick) :: h
                call relay(h)
              contains
                subroutine relay(g)
                  procedure(tick) :: g
                  call g()
                end subroutine
              end subroutine
              subroutine other()"""),
        )
    )
    report, _ = prepare_sources(
        tmp_path, {"m.f90": source}, (*RELAYED, "m::mid", "m::mid::relay")
    )
    (call,) = [
        item
        for item in find_audit(report, "CALL g")
        if item["routine"] == "m::mid::relay"
    ]
    assert call["access"] == "leave"
    assert call["calls"] == ["$unresolved", "m::step::bump"]


# An unselected callback launches an Entry and reads its result.
UNSEEN = [
    (
        "    call stage(bump)",
        dedent("""\
            call stage(bump)
            call pick()"""),
    ),
    (
        "    subroutine bump()",
        dedent("""\
            subroutine pick()
              procedure(tick), pointer :: p
              p => peek
              call stage(p)
            end subroutine
            subroutine peek()
              call bump()
              print '(i0)', a(1)
            end subroutine
            subroutine bump()"""),
    ),
]


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("edits", "launches", "expected"),
    [
        ([], 1, "1\n"),
        (CYCLE, 1, "1\n"),
        # The epoch ends before each call of g where it may be unseen.
        (UNSEEN, 0, "2\n2\n"),
    ],
    ids=["forwarded", "cycle", "unseen"],
)
def test_forwarded_callback_launches_with_native_result(
    tmp_path, resident_builder, edits, launches, expected
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"m.f90": apply_edits(RELAY.read_text(), edits)},
        {"main": REENTRY / "relay_main.f90"},
        RELAYED,
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=launches)
    assert output == expected


def check_guarded_dispatch(
    tmp_path, source, statement, targets="left or right"
):
    """Test the callback's identity at a public dispatch, none inside."""
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, SELECTED)
    assert not [
        item
        for item in report["audit"]
        if item["routine"] == "work::step::stage"
    ]
    (call,) = find_audit(report, statement)
    assert call["access"] == "leave"
    assert call.get("unless") == f"callback is {targets}"
    return report


def continue_dispatch(source):
    """Spread the public dispatch over two lines."""
    return source.replace(
        "call callback(x)",
        dedent("""\
            call callback( &
              x)"""),
    )


def name_arguments(source):
    """Pass the array arguments of both dispatches by keyword."""
    return source.replace("call callback(x)", "call callback(x=x)").replace(
        "call boundary(a)", "call boundary(x=a)"
    )


def test_continued_dispatch_keeps_identity_test(tmp_path):
    source = continue_dispatch(FORWARD.read_text())
    check_guarded_dispatch(tmp_path, source, "CALL callback(x)")


def test_statement_sharing_dispatch_line_gets_own_line(tmp_path):
    # Configuration splits the line, so the test goes around the call alone.
    source = FORWARD.read_text().replace(
        "call callback(x)",
        dedent("""\
            call callback( &
              x); x(1) = x(1) + 0"""),
    )
    report = check_guarded_dispatch(tmp_path, source, "CALL callback(x)")
    (call,) = find_audit(report, "CALL callback(x)")
    (other,) = find_audit(report, "x(1) = x(1) + 0")

    # The report names the user's lines: the statement split from the call's
    # last line stands on that line.
    assert other["first_line"] == other["last_line"] == call["last_line"]


def test_keyword_dispatch_pairs_through_interface(tmp_path):
    source = name_arguments(FORWARD.read_text())
    check_guarded_dispatch(tmp_path, source, "CALL callback(x = x)")


def test_unknown_keyword_keeps_exit(tmp_path):
    source = FORWARD.read_text().replace(
        "call callback(x)", "call callback(y=x)"
    )
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, SELECTED)
    (call,) = find_audit(report, "CALL callback(y = x)")
    assert call["access"] == "leave"
    assert "unless" not in call


def rename_left(source):
    """Import left as inc and refer to it by that name throughout work."""
    return (
        source.replace(
            "  use boundaries\n",
            "  use boundaries, only: face, inc => left, right\n",
        )
        .replace("call left(", "call inc(")
        .replace("stage(left, extra)", "stage(inc, extra)")
    )


def test_renamed_target_tests_identity_by_local_name(tmp_path):
    report = check_guarded_dispatch(
        tmp_path,
        rename_left(FORWARD.read_text()),
        "CALL callback(x)",
        targets="inc or right",
    )
    (call,) = find_audit(report, "CALL callback(x)")
    assert call["calls"] == [
        "$unresolved",
        "boundaries::left",
        "boundaries::right",
    ]


def rename_generic(source):
    """See left in work only through a generic name, but pass it from step."""
    return (
        source.replace(
            "  abstract interface",
            dedent("""\
                interface generic
                  module procedure left
                end interface
                abstract interface"""),
        )
        .replace(
            "  use boundaries, only: face, inc => left, right\n",
            "  use boundaries, only: face, inc => generic, right\n",
        )
        .replace(
            "    integer, intent(in) :: k\n",
            dedent("""\
                use boundaries, only: specific => left
                integer, intent(in) :: k
                """),
        )
        .replace("stage(inc, extra)", "stage(specific, extra)")
    )


def shadow_rename(source):
    """Give inc a meaning of its own where the callback is called."""
    return source.replace(
        "    procedure(face) :: callback\n",
        dedent("""\
            procedure(face) :: callback
            integer :: inc
            """),
    )


@pytest.mark.parametrize(
    "edit", [rename_generic, shadow_rename], ids=["generic", "shadowed"]
)
def test_ambiguous_renamed_target_keeps_exit(tmp_path, edit):
    source = rename_left(FORWARD.read_text())
    assert edit(source) != source
    source = edit(source)
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, SELECTED)
    (call,) = find_audit(report, "CALL callback(x)")
    assert call["access"] == "leave"
    assert call["calls"] == [
        "$unresolved",
        "boundaries::left",
        "boundaries::right",
    ]
    assert "unless" not in call


SCALAR = REENTRY / "scalar.f90"


def write_conditional_dispatch():
    return SCALAR.read_text().replace(
        "call callback(x, n)", "if (n > 0) call callback(x, n)"
    )


@pytest.mark.parametrize(
    ("dispatch", "statement"),
    [
        ("call callback(x, n)", "CALL callback(x, n)"),
        ("call callback(n=n, x=x)", "CALL callback(n = n, x = x)"),
    ],
    ids=["position", "keywords"],
)
def test_scalar_input_keeps_identity_test(tmp_path, dispatch, statement):
    source = SCALAR.read_text().replace("call callback(x, n)", dispatch)
    check_guarded_dispatch(tmp_path, source, statement)


# Each passes a scalar that may need evaluation or change.
OPEN_SCALARS = {
    "expression": [("call callback(x, n)", "call callback(x, n + 1)")],
    "pointer": [
        (
            "    call callback(x, n)",
            dedent("""\
                integer, pointer :: m
                allocate(m)
                m = n
                call callback(x, m)"""),
        ),
    ],
    "asynchronous statement": [
        (
            "    call callback(x, n)",
            dedent("""\
                asynchronous :: n
                call callback(x, n)"""),
        ),
    ],
    "inout": [
        ("integer, intent(in) :: n", "integer, intent(inout) :: n"),
        ("integer, intent(in) :: k", "integer :: k"),
    ],
}


@pytest.mark.parametrize("edits", OPEN_SCALARS.values(), ids=OPEN_SCALARS)
def test_open_scalar_input_keeps_exit(tmp_path, edits):
    source = apply_edits(SCALAR.read_text(), edits)
    report, _ = prepare_sources(tmp_path, {"work.f90": source}, SELECTED)
    (call,) = [
        item
        for item in report["audit"]
        if item["text"].startswith("CALL callback(x, ")
    ]
    assert call["access"] == "leave"
    assert "unless" not in call


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (continue_dispatch(FORWARD.read_text()), "3\n8\n"),
        (name_arguments(FORWARD.read_text()), "3\n8\n"),
        (rename_left(FORWARD.read_text()), "3\n8\n"),
        (SCALAR.read_text(), "3\n13\n"),
        (write_conditional_dispatch(), "3\n13\n"),
    ],
    ids=["continued", "keywords", "renamed", "scalar", "conditional"],
)
def test_equivalent_dispatch_launches_for_guarded_targets(
    tmp_path, resident_builder, source, expected
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": source},
        {"main": REENTRY / "main.f90"},
        SELECTED,
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=6)
    assert output == expected


def write_guarded_callback(block=False):
    action = "call p(other)"
    guarded = write_if_action(action, block=block)
    calls = dedent("""\
        if (k == 2) {guarded}
        call advance()""").format(guarded=guarded)
    return (
        (REENTRY / "external.f90")
        .read_text()
        .replace("call apply(touch)", "")
        .replace(f"    {action}", indent(calls, "    "))
    )


@pytest.mark.parametrize("block", [False, True])
def test_conditional_reentry_leaves_inside_branch(tmp_path, block):
    _, text = prepare_sources(
        tmp_path,
        {"work.f90": write_guarded_callback(block)},
        ("work::step", "work::advance"),
    ).select_source("work.f90")
    run = "".join(text.lower().split()).split("p=>apply")[1]
    assert (
        run.index("if(k==2)then")
        < run.index("resident%end_epoch()")
        < run.index("callp(other)")
        < run.index("endif")
    )


@pytest.mark.cuda
def test_untaken_callback_preserves_later_launch(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"work.f90": write_guarded_callback()},
        {"main": REENTRY / "main.f90"},
        ("work::step", "work::advance"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=3)
    assert output.split() == ["2", "4", "5"]


def test_reentrant_condition_leaves_before_evaluation(tmp_path):
    source = (
        (REENTRY / "external.f90")
        .read_text()
        .replace("k = f()", "if (f() > 0) call advance()")
    )
    _, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step", "work::advance")
    ).select_source("work.f90")
    run = (
        "".join(text.lower().split())
        .split("subroutineapply(f)")[1]
        .split("endsubroutine")[0]
    )
    assert run.count("f()") == 1
    assert run.index("resident%end_epoch()") < run.index("if(f()>0)")


def test_conditional_dispatch_keeps_identity_test(tmp_path):
    check_guarded_dispatch(
        tmp_path, write_conditional_dispatch(), "IF (n > 0) CALL callback(x, n)"
    )
