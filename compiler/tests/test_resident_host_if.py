"""Host access for conditions and actions of one-line IF statements."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

WORK = RESIDENT / "host_if/work.f90"
MAIN = RESIDENT / "host_if/main.f90"
ROUTINES = ("work::fill",)


@pytest.mark.cuda
def test_pure_condition_sees_device_write(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path, resident_builder, (WORK,), {"main": MAIN}, ROUTINES
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=4)
    assert output.split() == ["9", "9", "2"]


@pytest.mark.parametrize(
    ("test", "action", "access"),
    [
        ("w(1) > 0", "total = 9", "observe"),
        ("first_w() > 0", "total = 9", "observe"),
        ("first_w() > 0", "then\n  total = 9\nend if", "observe"),
        ("unknown()", "total = 9", "publish"),
        ("first_w() < 0", "deallocate(w)", "observe"),
    ],
)
def test_condition_gets_access_before_evaluation(
    tmp_path, test, action, access
):
    main = dedent(f"""\
        program main
          use work
          implicit none
          integer :: total
          interface
            pure logical function unknown()
            end function
          end interface
          allocate(w(n))
          !$fort enter
          call fill(w, 2)
          if ({test}) {action}
          !$fort leave
          !$fort close
        end program""")
    _, texts = prepare_sources(
        tmp_path, {"work.f90": WORK, "main.f90": main}, ROUTINES
    )
    host = texts["main.f90"].lower().split("call fill(w, 2)")[1]
    assert host.count(test) == 1
    assert host.index(f"resident%{access}(") < host.index(test)
    if action.startswith("deallocate"):
        assert host.index(test) < host.index("resident%release(")
    else:
        assert "resident%release(" not in host


def test_array_free_function_guards_action_access(tmp_path):
    _, texts = prepare_sources(tmp_path, (WORK, MAIN), ROUTINES)
    host = texts["main.f90"].lower().split("call fill(d%s, -5)")[1]
    host = host.replace(" % ", "%")
    assert host.count("negative(d%k)") == 1
    assert (
        host.index("if (negative(d%k)) then")
        < host.index("resident%host_takes(")
        < host.index("resident%held(d%s)")
        < host.index("end if")
    )
