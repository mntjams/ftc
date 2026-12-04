"""Check the limits on how deep and how many calls to helpers are inlined."""

from pathlib import Path
from textwrap import dedent

import pytest

from compiler.frontend import lower_file
from compiler.ir import CompilationError, SourceLocation


def write_nested_calls(path: Path, depth: int) -> None:
    """
    Write an entry and `depth` helpers, where each one calls the next.

    For a depth of 2:

    module example
    contains
    subroutine entry(a)
        real(8), intent(inout) :: a(:)
        call helper_1(a)
    end subroutine entry
    subroutine helper_1(a)
        real(8), intent(inout) :: a(:)
        call helper_2(a)
    end subroutine helper_1
    subroutine helper_2(a)
        real(8), intent(inout) :: a(:)
        a(1) = 1
    end subroutine helper_2
    end module example
    """
    names = ["entry", *(f"helper_{level}" for level in range(1, depth + 1))]
    statements = [*(f"call {name}(a)" for name in names[1:]), "a(1) = 1"]
    routines = "".join(
        dedent(f"""\
            subroutine {name}(a)
                real(8), intent(inout) :: a(:)
                {statement}
            end subroutine {name}
            """)
        for name, statement in zip(names, statements, strict=True)
    )
    source = dedent("""\
        module example
        contains
        {routines}
        end module example
        """)
    path.write_text(source.format(routines=routines))


def find_line(path: Path, statement: str) -> int:
    """Find the line number of the only line that holds `statement`."""
    lines = [line.strip() for line in path.read_text().splitlines()]
    assert lines.count(statement) == 1
    return lines.index(statement) + 1


def test_calls_nested_8_deep_are_inlined(tmp_path: Path) -> None:
    path = tmp_path / "example.f90"
    write_nested_calls(path, depth=8)

    function = lower_file(path, "entry")

    # Tuple unpacking
    # Checks there is exactly one elemnent and unpacks it into the variable
    (assignment,) = function.body.statements

    assert assignment.location.line == find_line(path, "a(1) = 1")
    assert len(assignment.location.call_stack) == 8


def test_calls_nested_9_deep_are_rejected_at_the_last_call(
    tmp_path: Path,
) -> None:
    path = tmp_path / "example.f90"
    write_nested_calls(path, depth=9)

    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    callers = ["entry", *(f"helper_{level}" for level in range(1, 8))]
    callees = [f"helper_{level}" for level in range(1, 9)]

    assert failure.value.message == (
        "calls to helpers are nested more than 8 deep"
    )
    assert failure.value.location == SourceLocation(
        str(path),
        find_line(path, "call helper_9(a)"),
        tuple(
            f"{caller} at {path}:{find_line(path, f'call {callee}(a)')}"
            f" -> {callee}"
            for caller, callee in zip(callers, callees, strict=True)
        ),
    )


def write_repeated_calls(path: Path, count: int) -> None:
    """
    Write an entry that calls the same helper `count` times.

    For a count of 2:

    module example
    contains
    subroutine helper(a)
        real(8), intent(inout) :: a(:)
        a(1) = 1
    end subroutine helper
    subroutine entry(a)
        real(8), intent(inout) :: a(:)
        call helper(a)
        call helper(a)
    end subroutine entry
    end module example
    """
    source = dedent("""\
        module example
        contains
        subroutine helper(a)
            real(8), intent(inout) :: a(:)
            a(1) = 1
        end subroutine helper
        subroutine entry(a)
            real(8), intent(inout) :: a(:)
            {calls}
        end subroutine entry
        end module example
        """)
    calls = "\n    ".join(["call helper(a)"] * count)
    path.write_text(source.format(calls=calls))


def test_128_calls_are_inlined(tmp_path: Path) -> None:
    path = tmp_path / "example.f90"
    write_repeated_calls(path, count=128)

    function = lower_file(path, "entry")

    assert len(function.body.statements) == 128


def test_129_calls_are_rejected_at_the_last_call(tmp_path: Path) -> None:
    path = tmp_path / "example.f90"
    write_repeated_calls(path, count=129)

    # Checks that code raised exception
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    last_call_line = find_line(path, "end subroutine entry") - 1

    assert failure.value.message == (
        "more than 128 calls to helpers are inlined"
    )
    assert failure.value.location == SourceLocation(str(path), last_call_line)
