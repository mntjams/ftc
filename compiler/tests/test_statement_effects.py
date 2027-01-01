"""What a statement or an expression reads, changes and calls."""

from textwrap import dedent, indent

import pytest

from compiler.frontend.changed_references import ChangeKind
from compiler.frontend.control_flow import UnknownPart
from compiler.frontend.syntax import (
    list_children,
    parse_fortran,
    require_part,
)
from compiler.source_analysis.associations import Scopes
from compiler.source_analysis.names import Modules, Names
from compiler.source_analysis.routines import list_routines
from compiler.source_analysis.statement_effects import (
    ReadKind,
    describe,
)

UNKNOWN = "unknown"

# The names that the statements below use.
MODULE = dedent("""\
    module work
      implicit none
      type box
        integer :: n = 0
        integer, allocatable :: v(:)
      contains
        procedure :: count => count_box
      end type
      type plain
        integer :: n
      end type
      interface operator(.twice.)
        module procedure twice
      end interface
      interface operator(==)
        module procedure equals
      end interface
      interface abs
        module procedure abs_box
      end interface
      interface assignment(=)
        module procedure take
      end interface
      integer, pointer :: p(:)
      integer :: a(9), idx(9), k, m, n
      logical :: flag
      character(9) :: text
      type(box) :: b, c
      type(plain) :: r, s
    contains
      subroutine step()
        integer :: i, j
        namelist /group/ k, a
        {statements}
      end subroutine
      integer function pick(x)
        integer, intent(in) :: x
        pick = x
      end function
      integer function twice(x)
        integer, intent(in) :: x
        twice = 2 * x
      end function
      logical function equals(x, y)
        type(box), intent(in) :: x, y
        equals = x%n == y%n
      end function
      integer function abs_box(x)
        type(box), intent(in) :: x
        abs_box = abs(x%n)
      end function
      integer function count_box(self)
        class(box), intent(in) :: self
        count_box = self%n
      end function
      subroutine take(x, y)
        type(box), intent(inout) :: x
        integer, intent(in) :: y
        x%n = x%n + y
      end subroutine
      subroutine change(x, y)
        integer, intent(inout) :: x
        integer, intent(in) :: y
        x = y
      end subroutine
    end module
    """)


def _describe(statements, module=MODULE):
    """Describe the statements of ``step``."""
    body = indent(dedent(statements), " " * 4).strip()
    tree = parse_fortran(module.replace("{statements}", body))
    modules = Modules.read(module.replace("{statements}", body), [])
    (routine,) = (
        routine
        for routine in list_routines(tree)
        if routine.qualified == "work::step"
    )
    execution = require_part(routine.node, "Execution_Part")
    return describe(
        list_children(execution), Scopes(routine, Names(routine, modules))
    )


def _write_calls(statements, module=MODULE):
    calls = _describe(statements, module).calls
    if isinstance(calls, UnknownPart):
        return UNKNOWN
    return [f"{call.kind.value}: {call.node}" for call in calls]


def _write_variables(answer):
    """Write variables as ``k n``, those not read or stored with their kind."""
    if isinstance(answer, UnknownPart):
        return UNKNOWN
    return " ".join(
        item.name
        if item.kind in {ReadKind.VALUE, ChangeKind.STORE}
        else f"{item.name}:{item.kind.value}"
        for item in answer
    )


@pytest.mark.parametrize(
    ("statements", "calls"),
    [
        pytest.param("m = a(k) + idx(n)", [], id="elements"),
        pytest.param("m = max(k, 1) + size(a)", [], id="intrinsic"),
        pytest.param("m = pick(k)", ["function: pick(k)"], id="function"),
        pytest.param("m = pick(x=k)", ["function: pick(x = k)"], id="keyword"),
        pytest.param("m = .twice. k", ["operator: .TWICE. k"], id="operator"),
        pytest.param("flag = k == n", [], id="integers-compared"),
        pytest.param(
            "flag = b == c", ["redefinition: b == c"], id="redefined-operator"
        ),
        pytest.param("m = b%count()", ["function: b % count()"], id="binding"),
        pytest.param("m = b%v(k)", [], id="component"),
        pytest.param("m = abs(b)", ["function: ABS(b)"], id="own-abs"),
        pytest.param("m = make()", ["function: make()"], id="undeclared"),
        pytest.param(
            "associate (z => plain(k), y => plain(n=k))\nend associate",
            [],
            id="constructor",
        ),
        pytest.param(
            "call change(k, pick(n))",
            ["CALL: CALL change(k, pick(n))", "function: pick(n)"],
            id="call",
        ),
        pytest.param("m = k", [], id="integers-assigned"),
        pytest.param("b = k", ["redefinition: b = k"], id="defined-assignment"),
        pytest.param(
            "if (b == c) m = k", ["redefinition: b == c"], id="condition"
        ),
        pytest.param(
            "do i = 1, pick(n)\n  a(i) = i\nend do",
            ["function: pick(n)"],
            id="bound",
        ),
        pytest.param("print *, k, a(1)", [], id="plain-output"),
        pytest.param(
            "print *, b%n, c",
            ["input or output: PRINT *, b % n, c"],
            id="output-of-object",
        ),
        pytest.param("read (5, *) k", [], id="input"),
        pytest.param("goto 10\n10 continue", UNKNOWN, id="goto"),
        pytest.param("m = k\n!$omp cancel do", UNKNOWN, id="cancel"),
        pytest.param("m = k\n!$fort host\n! pick(k)", [], id="comments"),
    ],
)
def test_calls_of_statements(statements, calls):
    assert _write_calls(statements) == calls


@pytest.mark.parametrize(
    ("of_module", "of_step", "name", "calls"),
    [
        ("use, intrinsic :: ieee_arithmetic", "", "ieee_is_nan", []),
        (
            "use elsewhere; use ieee_arithmetic, only: bad => ieee_is_nan",
            "",
            "bad",
            [],
        ),
        # The name may be one of `elsewhere`, which hides that of the host.
        (
            "use, intrinsic :: ieee_arithmetic",
            "use elsewhere",
            "ieee_is_nan",
            ["function: ieee_is_nan(1.0)"],
        ),
        (
            "use, non_intrinsic :: ieee_arithmetic",
            "",
            "ieee_is_nan",
            ["function: ieee_is_nan(1.0)"],
        ),
    ],
    ids=["whole", "renamed", "hidden", "program's own"],
)
def test_function_of_ieee_module_runs_no_routine(
    of_module, of_step, name, calls
):
    module = MODULE.replace("implicit none", f"{of_module}; implicit none", 1)
    module = module.replace("integer :: i, j", f"{of_step}; integer :: i, j")
    assert _write_calls(f"if ({name}(1.0)) return", module) == calls


@pytest.mark.parametrize(
    ("statements", "reads", "changes"),
    [
        pytest.param("m = a(k) + n", "a k n", "m", id="assignment"),
        pytest.param("a(k) = b%v(n)", "k b n", "a", id="element"),
        pytest.param("m = size(a) + a(1)", "a:inquiry a", "m", id="inquiry"),
        pytest.param("b = k", "b k", "b:hand", id="defined-assignment"),
        pytest.param(
            "call change(k, a(n))", "k a n", "k:hand a:hand", id="call"
        ),
        pytest.param("call change(k + 1, (n))", "k n", "", id="call-of-values"),
        pytest.param("call b%grow(k)", "b k", "b:hand k:hand", id="receiver"),
        pytest.param("m = pick(x=k)", "k", "m k:hand", id="keyword"),
        pytest.param("m = b%count(k)", "b k", "m b:hand k:hand", id="binding"),
        pytest.param(
            "allocate (b%v(n), source=a, stat=k)",
            "n a",
            "b:allocate k",
            id="allocate",
        ),
        pytest.param(
            "allocate (b%v, mold=a)", "a:inquiry", "b:allocate", id="mold"
        ),
        pytest.param("p => a", "a", "p:associate", id="pointer"),
        pytest.param("nullify (p)", "", "p:associate", id="nullify"),
        pytest.param("deallocate (p)", "", "p:deallocate", id="deallocate"),
        pytest.param("read (k, *) m, a(n)", "k n", "m a", id="read"),
        pytest.param("read (k, *) b", "k b", "b", id="read-of-object"),
        pytest.param("write (text, *) k", "k", "text", id="internal-file"),
        pytest.param("write (k, *) m", "k m", "", id="unit"),
        pytest.param(
            "write (unseen, *) m", "unseen m", "unseen", id="unknown-unit"
        ),
        pytest.param("read (5, nml=group)", "", "a k", id="namelist-read"),
        pytest.param("write (6, group)", "a k", "", id="namelist-write"),
        pytest.param(
            "do i = k, n\n  a(i) = i\nend do", "k n i i", "i a", id="loop"
        ),
        pytest.param(
            "forall (i = 1:n) a(i) = idx(i)", "n idx", "a", id="forall"
        ),
        pytest.param(
            "associate (z => a(k))\n  z = m\nend associate",
            "a k m",
            "z",
            id="associate",
        ),
        pytest.param("goto 10\n10 m = k", UNKNOWN, UNKNOWN, id="goto"),
    ],
)
def test_variables_of_statements(statements, reads, changes):
    found = _describe(statements)
    assert (_write_variables(found.reads), _write_variables(found.changes)) == (
        reads,
        changes,
    )


# Modules that the sources do not hold may bring arrays with the names of
# intrinsic functions.
ELSEWHERE = MODULE.replace("implicit none", "use elsewhere\n  implicit none", 1)


@pytest.mark.parametrize(
    ("module", "reads", "changes"),
    [
        (MODULE, "k", ""),
        (ELSEWHERE, "sign k", "sign:hand k:hand"),
    ],
    ids=["known", "unseen"],
)
def test_name_of_intrinsic_function_may_be_unseen_array(module, reads, changes):
    found = _describe("call change(sign(1, k), 2)", module)
    assert (_write_variables(found.reads), _write_variables(found.changes)) == (
        reads,
        changes,
    )


def test_each_question_has_answer_of_its_own():
    found = _describe("read (k, nml=hidden)", ELSEWHERE)
    assert _write_variables(found.reads) == "k"
    assert _write_variables(found.changes) == UNKNOWN
    assert found.jumps == ()
    assert [str(part) for part in found.unknown] == [
        "reads the namelist group hidden, whose objects the sources do not"
        " show: READ(k, NML = hidden)"
    ]


def test_directives_are_named_apart():
    found = _describe("m = k\n! pick(k)\n!$fort host\n!$omp barrier")
    assert (found.calls, list(map(str, found.unknown))) == (
        (),
        ["has a directive: !$omp barrier"],
    )


def test_namelist_object_is_not_associate_name_around_its_read():
    found = _describe("""\
        associate (k => m)
          read (5, nml=group)
        end associate
        """)
    changes = found.changes
    assert not isinstance(changes, UnknownPart)
    assert [
        found.scopes.find_standing_for(change.name, change.at).name
        for change in changes
    ] == ["a", "k"]
