"""Preparation refuses Fortran outside the accepted forms before any rewrite."""

import re
import subprocess
import sys
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.utils import Base

from compiler.frontend.accepted_forms import ACCEPTED, REFUSED
from compiler.frontend.syntax import load_parser
from compiler.ir import CompilationError
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    require_fortran,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.usefixtures("parse_anew")

PROGRAM = RESIDENT / "refused_routines"
WORK = PROGRAM / "work.f90"
ORDERED_PROGRAM = RESIDENT / "ordering_clauses"

# `flow::advance` runs an **Entry**.
# `{module}`, `{declaration}` and `{statement}` add a form to the module or to
# `flow::other`.
FLOW = dedent("""\
    module flow
      implicit none
      {module}
    contains
      subroutine advance(a)
        real(8), intent(inout) :: a(:)
        integer :: i
        do i = 1, size(a)
          a(i) = 2*a(i)
        end do
      end subroutine
      subroutine other(x, n)
        real(8), intent(inout) :: x(:)
        integer, intent(in) :: n
        {declaration}
        {statement}
      end subroutine
    end module
    """)


class Form(NamedTuple):
    """A refused form, and how the message names it."""

    message: str

    # The text of the line that the message names.
    line: str

    module: str = ""
    declaration: str = ""
    statement: str = ""

    def write_source(self) -> str:
        return FLOW.format(
            module=self.module,
            declaration=self.declaration,
            statement=self.statement,
        )

    def find_line(self) -> int:
        lines = self.write_source().splitlines()
        return 1 + next(
            index for index, line in enumerate(lines) if self.line in line
        )


FINAL_TYPE = dedent("""\
    type :: handle
      integer :: id
    contains
      final :: close_handle
    end type""")

# These stop preparation wherever they stand.
SOURCE_FORMS = {
    "final": Form("a FINAL binding", "final ::", module=FINAL_TYPE),
    "common in module": Form(
        "COMMON", "common", module="real(8) :: c(4)\ncommon /shared/ c"
    ),
    "volatile in module": Form(
        "VOLATILE", "volatile", module="real(8), volatile :: c(4)"
    ),
    "equivalence in module": Form(
        "EQUIVALENCE outside a routine",
        "equivalence",
        module="integer :: c, d\nequivalence (c, d)",
    ),
    "component coarray": Form(
        "a coarray",
        "codimension",
        module="type :: t\nreal, allocatable, codimension[:] :: a\nend type",
    ),
    "include in type": Form(
        "an INCLUDE line",
        "include",
        module="type :: t\ninclude 'parts.inc'\nend type",
    ),
    "include in interface": Form(
        "an INCLUDE line",
        "include",
        module="interface\ninclude 'bodies.inc'\nend interface",
    ),
    "include in routine": Form(
        "an INCLUDE line", "include", statement="include 'body.inc'"
    ),
    "final on OpenMP line": Form(
        "a FINAL binding",
        "!$ final",
        module=FINAL_TYPE.replace("  final ::", "  !$ final ::"),
    ),
}


def write_loop(directive):
    return dedent("""\
        {directive}
        do i = 1, n
          x(i) = i
        end do""").format(directive=directive)


# A **Routine** with one of these is not selected or followed.
ROUTINE_FORMS = {
    "entry": Form("an ENTRY statement", "entry", statement="entry second(x)"),
    "goto": Form(
        "a branch to a label",
        "goto",
        statement="if (n > 1) goto 10\nx(1) = 1\n10 continue",
    ),
    "computed goto": Form(
        "a branch to a label",
        "go to",
        statement="go to (10, 20), n\n10 x(1) = 1\n20 continue",
    ),
    "arithmetic if": Form(
        "a branch to a label",
        "if (n)",
        statement="if (n) 10, 20, 20\n10 x(1) = 1\n20 continue",
    ),
    "goto on OpenMP lines": Form(
        "a branch to a label",
        "!$ if",
        statement="!$ if (n > 1 .and. &\n!$   n < 9) go to 10\n10 continue",
    ),
    "error label": Form(
        "a branch to a label",
        "err=",
        statement="read (5, *, err=10) x(1)\n10 continue",
    ),
    "alternate return": Form(
        "a branch to a label",
        "call check",
        statement="call check(n, *10)\n10 continue",
    ),
    "return value": Form("a branch to a label", "return", statement="return n"),
    "common": Form(
        "COMMON", "common", declaration="real(8) :: c(4)\ncommon /shared/ c"
    ),
    "volatile attribute": Form(
        "VOLATILE", "volatile", declaration="integer, volatile :: c"
    ),
    "volatile statement": Form(
        "VOLATILE", "volatile", declaration="volatile x"
    ),
    "coarray": Form(
        "a coarray",
        "codimension",
        declaration="real, codimension[*], save :: c",
    ),
    "critical": Form(
        "a coarray",
        "critical",
        statement="critical\nx(1) = 1\nend critical",
    ),
    "assumed rank": Form(
        "assumed rank",
        "select rank",
        statement="select rank (x)\nrank (1)\nx(1) = 1\nend select",
    ),
    "statement function": Form(
        "a statement function",
        "half(y) =",
        declaration="real(8) :: half, y",
        statement="half(y) = y/2\nx(1) = half(x(1))",
    ),
    "statement function on OpenMP line": Form(
        "a statement function",
        "!$ twice(z) =",
        declaration="integer :: twice, z",
        statement="!$ twice(z) = 2 * z\nx(1) = 2",
    ),
    "data after statement": Form(
        "DATA after an executable statement",
        "data",
        declaration="real(8) :: t(4)",
        statement="x(1) = 1\ndata t /4*3/\nx(2) = t(1)",
    ),
    "data in loop": Form(
        "DATA after an executable statement",
        "data",
        declaration="integer :: i\nreal(8) :: t(4)",
        statement="do i = 1, 4\ndata t /4*3/\nx(i) = t(i)\nend do",
    ),
    # fparser takes the comment and DATA for another specification part.
    "data in block": Form(
        "DATA after an executable statement",
        "data",
        statement=(
            "block\nreal(8) :: t(4)\nt = t + 1\n! Now 4.\n"
            "data t /4*3/\nx(1) = t(1)\nend block"
        ),
    ),
    "unknown form": Form(
        "an unknown form (Type_Param_Name_List)",
        "type :: t(k)",
        declaration="type :: t(k)\ninteger, kind :: k\nend type",
    ),
    "threads of loop": Form(
        "an OpenMP NUM_THREADS clause",
        "num_threads",
        declaration="integer :: i",
        statement=write_loop("!$omp parallel do private(i) num_threads(4)"),
    ),
    "threads of team": Form(
        "an OpenMP NUM_THREADS clause",
        "PARALLEL",
        statement=dedent("""\
            !$OMP PARALLEL Num_Threads (n)
            x(1) = 1
            !$OMP END PARALLEL"""),
    ),
    "condition of combined directive": Form(
        "an OpenMP IF clause",
        "parallel workshare",
        statement=dedent("""\
            !$omp parallel workshare shared(x) if(parallel: n > 1)
            x = 1
            !$omp end parallel workshare"""),
    ),
    "clause on continued directive": Form(
        "an OpenMP IF clause",
        "!$omp parallel do",
        declaration="integer :: i",
        statement=write_loop(
            dedent("""\
                !$omp parallel do private(i) & ! ordered
                ! num_threads(1)
                !$omp& schedule(static) i&
                !$omp&f(.false.)""")
        ),
    ),
    "directive in one word": Form(
        "an OpenMP IF clause",
        "paralleldo",
        declaration="integer :: i",
        statement=write_loop("!$omp paralleldo if(.false.)"),
    ),
    "ordered loop of team": Form(
        "an OpenMP ORDERED clause",
        "!$omp do",
        declaration="integer :: i",
        statement=dedent("""\
            !$omp parallel private(i)
            {loop}
            !$omp end parallel""").format(loop=write_loop("!$omp do ordered")),
    ),
    "ordered loop inside loop": Form(
        "an OpenMP ORDERED clause",
        "!$omp dosimd",
        declaration="integer :: i, k",
        statement=dedent("""\
            do k = 1, n
            {loop}
            end do""").format(loop=write_loop("!$omp dosimd ordered(1)")),
    ),
}


FIXED = """\
      subroutine scale(x, n)
      integer n, i
      real*8 x(n)
{line}
      do 10 i = 1, n
        x(i) = 2*x(i)
 10   continue
      end
"""


@pytest.mark.parametrize(
    "line", ["C$OMP PARALLEL DO", "*$omp simd", "c$    n = 1", "C$ 20 n = 1"]
)
def test_openmp_line_of_fixed_form_stops_preparation(tmp_path, line):
    with pytest.raises(ValueError, match=r"scale.f:4: .* starts with C\$ or"):
        prepare_sources(tmp_path, {"scale.f": FIXED.format(line=line)}, ())


@pytest.mark.parametrize("line", ["!$OMP PARALLEL DO", "C$Id: scale.f$"])
def test_other_line_of_fixed_form_is_accepted(tmp_path, line):
    prepared, _ = prepare_sources(
        tmp_path, {"scale.f": FIXED.format(line=line)}, ()
    )
    assert prepared["refused"] == []


@pytest.mark.parametrize("form", SOURCE_FORMS.values(), ids=SOURCE_FORMS)
def test_form_stops_preparation_at_its_line(tmp_path, form):
    place = re.escape(f"flow.f90:{form.find_line()}: ")
    with pytest.raises(ValueError, match=f"{place}.*{re.escape(form.message)}"):
        prepare_sources(
            tmp_path, {"flow.f90": form.write_source()}, ("flow::advance",)
        )


@pytest.mark.parametrize("form", ROUTINE_FORMS.values(), ids=ROUTINE_FORMS)
def test_named_routine_with_refused_form_stops_preparation(tmp_path, form):
    place = re.escape(f"flow.f90:{form.find_line()}: flow::other")
    with pytest.raises(ValueError, match=f"{place}.*{re.escape(form.message)}"):
        prepare_sources(
            tmp_path, {"flow.f90": form.write_source()}, ("flow::other",)
        )


@pytest.mark.parametrize("form", ROUTINE_FORMS.values(), ids=ROUTINE_FORMS)
def test_pattern_leaves_out_and_reports_routine_with_refused_form(
    tmp_path, form
):
    report, texts = prepare_sources(
        tmp_path, {"flow.f90": form.write_source()}, ("flow::*",)
    )

    (refused,) = report["refused"]
    assert refused["routine"] == "flow::other"
    assert refused["line"] == form.find_line()
    assert refused["source"] == str(tmp_path / "flow.f90")
    assert form.message in refused["form"]
    assert report["selection"]["entries"] == 1

    # The refused **Routine** keeps its statements.
    statements = f"{form.declaration}\n{form.statement}".replace("!$ ", "   ")
    for line in statements.splitlines():
        assert line in texts["flow.f90"]


def test_unusual_accepted_forms_are_prepared(tmp_path):
    source = dedent("""\
        module flow
          implicit none
          real(8) :: scale = 2
          protected :: scale
          interface operator(.plus.)
            module procedure plus
          end interface
        contains
          pure real(8) function plus(x, y)
            real(8), intent(in) :: x, y
            plus = x + y
          end function
          subroutine other(x)
            real(8), intent(inout) :: x(:)
            x(1) = x(1) .plus. scale
            write (6, 10) x(1)
        10  format (bn, bz, dc, dp, f8.3)
          end subroutine
        end module
        """)
    report, _ = prepare_sources(tmp_path, {"flow.f90": source}, ("flow::*",))
    assert report["refused"] == []


def test_every_form_of_parser_is_accepted_or_refused_by_name():
    load_parser()
    pending: list[type] = [Base]
    kinds: set[str] = set()
    while pending:
        for kind in pending.pop().__subclasses__():
            pending.append(kind)

            # Any other class only says which kinds may stand in its place.
            if "match" in kind.__dict__:
                kinds.add(kind.__name__.removesuffix("_List"))

    unknown = {
        kind
        for kind in kinds - ACCEPTED - REFUSED.keys()
        # Classes that others extend, and parts of refused statements.
        if not kind.endswith("Base")
        and not kind.startswith(("Type_Param_", "Submodule", "End_Submodule"))
    }
    assert unknown == {
        "Common_Block_Object",
        "Coshape_Spec",
        "Critical_Stmt",
        "Deferred_Coshape_Spec",
        "End_Critical_Stmt",
        "End_Routine_Stmt",
        "Explicit_Coshape_Spec",
        "Final_Subroutine_Name",
        "Implicit_Part_C1112",
        "Include_Filename",
        "Module_Routine_Stmt",
        "Parent_Identifier",
        "Select_Rank_Case_Stmt",
        "Select_Rank_Stmt",
        "Specification_Part_C1112",
    }


def test_refused_program_units_stop_preparation(tmp_path):
    accepted = FLOW.format(module="", declaration="", statement="")
    units = {
        "a submodule": "submodule (flow) impl\nend submodule\n",
        "a main program without a PROGRAM statement": "integer :: i\ni = 1\nend\n",
    }
    for number, (message, unit) in enumerate(units.items()):
        with pytest.raises(ValueError, match=rf"unit\.f90:1: .*{message}"):
            prepare_sources(
                tmp_path / str(number),
                {"flow.f90": accepted, "unit.f90": unit},
                ("flow::advance",),
            )


def test_modules_in_file_of_main_program_stop_preparation(tmp_path):
    source = dedent("""\
        module steps
          use flow
        end module
        module other
        end module
        program main
          use steps
        end program
        """)
    accepted = FLOW.format(module="", declaration="", statement="")
    with pytest.raises(ValueError, match="FTC does not accept") as error:
        prepare_sources(
            tmp_path,
            {"flow.f90": accepted, "main.f90": source},
            ("flow::advance",),
        )
    assert str(error.value).splitlines() == [
        f"{tmp_path}/main.f90:{line}: FTC does not accept module {module} in"
        " the file of the main program (give it a file of its own)"
        for module, line in (("steps", 1), ("other", 4))
    ]


def test_separate_module_procedure_stops_preparation(tmp_path):
    source = dedent("""\
        module flow
          implicit none
          interface
            module subroutine set(a)
              real(8), intent(inout) :: a(:)
            end subroutine
          end interface
        contains
          module subroutine set(a)
            real(8), intent(inout) :: a(:)
            a = 1
          end subroutine
        end module
        """)
    with pytest.raises(
        ValueError, match=r"flow\.f90:9: .*a separate module procedure"
    ):
        prepare_sources(tmp_path, {"flow.f90": source}, ("flow::*",))


def test_forms_that_resemble_refused_ones_are_accepted(tmp_path):
    # Labels that nothing branches to, and names of refused statements.
    report, _ = prepare_sources(
        tmp_path,
        {
            "flow.f90": FLOW.format(
                module=(
                    "type :: finalizer\ninteger :: final, entry\nend type\n"
                    "integer :: volatile, common"
                ),
                declaration=(
                    "integer :: i, goto\nreal(8) :: r, t\ninteger(8) :: b\n"
                    "equivalence (r, b)\ndata t /3/"
                ),
                statement=(
                    "goto = 1\ndo 10 i = 1, n\nx(i) = goto\n10 continue\n"
                    "block\ninteger :: k\ndata k /3/\nx(1) = k + t\nend block\n"
                    "write (6, 20) x(1)\n20 format (f8.3)\n"
                    "!$ goto = 2\n!$ call common(goto)\n!$ if (n > 2) volatile = 1"
                ),
            )
        },
        ("flow::*",),
    )
    assert report["refused"] == []


def test_refused_internal_routine_keeps_directives_that_host_loses(tmp_path):
    source = dedent("""\
        module flow
          implicit none
        contains
          subroutine step(x)
            real(8), intent(inout) :: x(:)
            integer :: i
            !$omp parallel do private(i)
            do i = 1, size(x)
              x(i) = 2*x(i)
            end do
            call add_up()
          contains
            subroutine add_up()
              integer :: k
              !$omp parallel do private(k) num_threads(1)
              do k = 2, size(x)
                x(k) = x(k) + x(k-1)
              end do
            end subroutine
          end subroutine
        end module
        """)
    report, texts = prepare_sources(
        tmp_path, {"flow.f90": source}, ("flow::step",)
    )
    (refused,) = report["refused"]
    assert (refused["routine"], refused["line"]) == ("flow::step::add_up", 15)
    assert report["selection"]["entries"] == 1

    (directive,) = re.findall(r"!\$omp.*", texts["flow.f90"])
    assert directive == "!$omp parallel do private(k) num_threads(1)"


@pytest.mark.parametrize("routine", ["flow::advance", "flow::other"])
@pytest.mark.parametrize("place", ["routine", "refused", "interface"])
def test_string_continued_in_directive_stops_preparation_and_is_listed(
    tmp_path, place, routine
):
    # Taken for a comment, the rest of the string would hide the clause.
    loop = write_loop(
        dedent("""\
            !$omp parallel do schedule(static, len("a))&
            !$omp&!")) num_threads(1)""")
    )
    statements = {
        "routine": {"statement": loop},
        "refused": {
            "statement": f"select rank (x)\nrank (1)\n{loop}\nend select"
        },
        "interface": {
            "module": dedent("""\
                interface
                  subroutine outside(n)
                    !$omp declare variant(inside) &
                    !$omp& match(implementation={vendor("a&
                    !$omp&md")})
                    integer, intent(in) :: n
                  end subroutine
                end interface""")
        },
    }
    form = Form(
        "an OpenMP directive whose continuation FTC cannot read",
        "!$omp",
        declaration="integer :: i",
        **statements[place],
    )
    line = f"flow.f90:{form.find_line()}: "
    with pytest.raises(ValueError, match=f"{line}.*{form.message}"):
        prepare_sources(tmp_path, {"flow.f90": form.write_source()}, (routine,))

    (tmp_path / "sources").mkdir()
    (tmp_path / "sources/flow.f90").write_text(form.write_source())
    listed = run_check(tmp_path / "sources").stdout.splitlines()
    assert sum(item.endswith(f"{line}{form.message}") for item in listed) == 1


@pytest.mark.cuda
def test_routines_that_rely_on_one_thread_match_native(
    tmp_path, resident_builder
):
    report, binaries = build_programs(
        tmp_path,
        resident_builder,
        (ORDERED_PROGRAM / "work.f90",),
        {"main": ORDERED_PROGRAM / "main.f90"},
        ("work::*",),
    )
    assert [(item["routine"], item["form"]) for item in report["refused"]] == [
        (f"work::{name}", "an OpenMP NUM_THREADS clause")
        for name in ("tiles", "scalar_sum", "array_sum")
    ]

    # Only the tiles that may run in any order are joined and launch.
    (joined,) = report["strips"]
    assert joined["routine"] == "work::free_tiles"
    check_queue_modes(binaries, "main", tmp_path, launches=3)


def test_words_of_ordering_clauses_elsewhere_are_accepted(tmp_path):
    source = FLOW.format(
        module="",
        declaration="integer :: i, ordered, num_threads",
        statement=dedent("""\
            !$omp parallel do private(i, ordered) ! num_threads(1) if(.false.)
            do i = 1, n
              x(i) = i !$omp parallel num_threads(1)
            end do
            !$omp parallel shared(num_threads)
            !$omp do
            do i = 1, n
              !$omp cancel do if(x(i) > n)
              x(i) = i
            end do
            !$omp end do
            !$omp cancel parallel if(n > 9)
            !$omp single
            !$omp task if(n > 1)
            x(1) = 1
            !$omp end task
            !$omp taskloop if(n > 1)
            do i = 1, n
              x(i) = i
            end do
            !$omp end single
            !$omp end parallel
            !$omp simd if(n > 1)
            do i = 1, n
              x(i) = i
            end do
            !$omp ordered
            x(1) = 2
            !$omp end ordered
            !$fort stay if(n > 1)
            call advance(x)
            !$fort end stay"""),
    )
    report, _ = prepare_sources(tmp_path, {"flow.f90": source}, ("flow::*",))
    assert report["refused"] == []


@pytest.mark.parametrize(
    ("host", "own", "accepted"),
    [
        ("implicit none", "integer :: f(9), i\ni = 1", True),
        ("implicit none", "integer :: f, i\ndimension f(9)", True),
        ("implicit none", "integer, dimension(9) :: f\ninteger :: i", True),
        ("implicit none", "integer :: i", True),
        ("integer :: f(9)", "integer :: i", True),
        ("use other, only: f => g", "integer :: i", True),
        ("implicit none", "integer :: f, i", False),
        ("integer :: f(9)", "integer :: f, i", False),
    ],
)
def test_first_assignment_to_element_is_told_from_statement_function(
    tmp_path, host, own, accepted
):
    source = dedent("""\
        module flow
          use other
          {host}
        contains
          subroutine step()
            {own}
            f(i) = 2*i
          end subroutine
        end module
        """)
    if host.startswith("use"):
        source = source.replace("  use other\n", "")
    report, _ = prepare_sources(
        tmp_path,
        {"flow.f90": source.format(host=host, own=own)},
        ("flow::*",),
    )
    assert [item["form"] for item in report["refused"]] == (
        [] if accepted else ["a statement function"]
    )


@pytest.mark.parametrize(
    ("host", "own"),
    [
        ("", "use other"),
        ("implicit none", "implicit integer (f)"),
        # The module may bring an array that hides the variable of the host.
        ("integer :: f", "use other"),
    ],
)
def test_unclear_first_assignment_stops_preparation(tmp_path, host, own):
    source = dedent(f"""\
        module flow
          {host}
        contains
          subroutine step()
            {own}
            f(i) = 2*i
          end subroutine
        end module
        """)
    with pytest.raises(
        ValueError,
        match=r"flow\.f90:6: .*declare its name or add IMPLICIT NONE",
    ):
        prepare_sources(tmp_path, {"flow.f90": source}, ("flow::*",))


def test_rewritten_routine_is_not_taken_for_statement_function(tmp_path):
    # The copy for a call without ``value`` starts with the second statement.
    fields = dedent("""\
        module fields
          real(8), allocatable :: u(:), v(:)
        end module
        """)
    source = dedent("""\
        module flow
          use fields
        contains
          subroutine step(n)
            integer, intent(in) :: n
            integer :: i
            do i = 1, n
              v(i) = 2*v(i)
            end do
            call set_wall(n)
            do i = 1, n
              v(i) = v(i) + 1
            end do
          end subroutine
          subroutine set_wall(n, value)
            integer, intent(in) :: n
            real(8), intent(in), optional :: value
            integer :: i
            if (present(value)) u(1) = value
            u(n) = 0
            do i = 1, n
              u(i) = u(i) + 1
            end do
          end subroutine
        end module
        """)
    report, _ = prepare_sources(
        tmp_path, {"fields.f90": fields, "flow.f90": source}, ("flow::*",)
    )
    assert report["refused"] == []
    assert report["selection"]["entries"] >= 3


def test_calls_of_refused_routines_end_epoch(tmp_path):
    report, _ = prepare_sources(tmp_path, (WORK,), ("work::*", "fields::*"))

    assert {item["routine"] for item in report["refused"]} == {
        "legacy::first",
        "legacy::halve",
        "legacy::jump",
        "legacy::label_jump",
        "legacy::launch",
        "legacy::renew",
        "legacy::total",
    }
    assert {item["routine"]: item["access"] for item in report["audit"]} == {
        "work::apply": "leave",
        "work::by_binding": "leave",
        "work::by_entry": "leave",
        "work::by_function": "leave",
        "work::by_label": "leave",
        "work::by_name": "leave",
        "work::by_statement_function": "leave",
        "work::that_frees": "leave",
        "work::that_launches": "leave",
    }
    assert not any(name.startswith("legacy::") for name in report["followed"])


@pytest.mark.cuda
def test_refused_routines_between_entries_match_native(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (WORK,),
        {"main": PROGRAM / "main.f90"},
        ("work::*", "fields::*"),
    )
    # Each call ends the stay, so only the Entries before it launch.
    check_queue_modes(binaries, "main", tmp_path, launches=9)


# Threads that run `flow::other`.
RUNNING = dedent("""\
    subroutine share(x)
      use flow
      real(8), intent(inout) :: x(:)
      !$omp parallel
      call other(x, 1)
      !$omp end parallel
    end subroutine
    """)


@pytest.mark.parametrize("caller", ["", RUNNING])
def test_stay_in_refused_routine_stops_preparation(tmp_path, caller):
    form = Form(
        "a branch to a label",
        "goto",
        statement=(
            "!$fort enter\nif (n > 1) goto 10\ncall advance(x)\n10 continue"
        ),
    )
    with pytest.raises(
        CompilationError, match=r"a stay may be open in flow::other"
    ):
        prepare_sources(
            tmp_path,
            {"flow.f90": form.write_source() + caller},
            ("flow::advance",),
        )


def run_check(folder, *options):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler.resident.refusals",
            str(folder),
            "--fortran",
            require_fortran(),
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_command_lists_refused_forms_of_folder(tmp_path):
    goto = ROUTINE_FORMS["goto on OpenMP lines"]
    final = SOURCE_FORMS["final"]
    (tmp_path / "deep").mkdir()
    (tmp_path / "jump.f90").write_text(
        "#ifdef PAR\n#endif\n" + goto.write_source()
    )
    (tmp_path / "deep/final.F90").write_text(final.write_source())
    (tmp_path / "notes.txt").write_text("goto 10\n")

    result = run_check(tmp_path, "--jobs", "2")

    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [
        f"{tmp_path}/deep/final.F90:{final.find_line()}: a FINAL binding",
        f"{tmp_path}/jump.f90:{goto.find_line() + 2}:"
        " a branch to a label in flow::other",
        "2 refused forms in 2 sources",
    ]


def test_command_accepts_names_that_resemble_forms(tmp_path):
    (tmp_path / "cells.f90").write_text(
        dedent("""\
            module cells
              implicit none
              integer :: entry_count, common_size
            contains
              subroutine FinalizeCutCellData(final)
                logical, intent(in) :: final
                integer :: goto_label
                goto_label = 1
                if (final) entry_count = goto_label
              end subroutine
            end module
            """)
    )

    result = run_check(tmp_path)

    assert (result.returncode, result.stdout) == (
        0,
        "0 refused forms in 1 source\n",
    )


def test_command_names_source_that_does_not_parse(tmp_path):
    source = tmp_path / "broken.f90"
    source.write_text("module m\n\n\n\n!$ x = = 1\nend module\n")

    result = run_check(tmp_path)

    assert result.returncode == 2
    assert result.stderr == f"{source}:5: invalid Fortran syntax: x = = 1\n"


def test_pattern_that_matches_only_refused_routine_reports_it(tmp_path):
    legacy = dedent("""\
        module legacy
        contains
          subroutine old(x)
            real(8), intent(inout) :: x(:)
            if (x(1) < 0) goto 10
            x(1) = 1
        10  continue
          end subroutine
        end module
        """)
    accepted = FLOW.format(module="", declaration="", statement="")
    report, _ = prepare_sources(
        tmp_path,
        {"flow.f90": accepted, "legacy.f90": legacy},
        ("flow::advance", "legacy::*"),
    )
    assert report["selection"]["entries"] == 1
    assert [item["routine"] for item in report["refused"]] == ["legacy::old"]


def write_printing_step(nest, printed, via="show"):
    """Write a routine whose refused internal routine prints ``printed``."""
    return dedent("""\
        module m
          implicit none
        contains
          subroutine step(a, n)
            real(8), intent(inout) :: a(:)
            integer, intent(in) :: n
            real(8) :: t, w(2)
            integer :: i
            do i = 1, n
              {nest}
            end do
            call {via}(n)
          contains
            subroutine outer(k)
              integer, intent(in) :: k
              call show(k)
            end subroutine
            subroutine show(k)
              integer, intent(in) :: k
              if (k < 0) goto 10
              print *, {printed}
        10    continue
            end subroutine
          end subroutine
        end module
        """).format(nest=nest, printed=printed, via=via)


@pytest.mark.parametrize(
    ("nest", "printed", "via"),
    [
        ("t = a(i)\na(i) = 2*t", "t", "show"),
        ("t = a(i)\na(i) = 2*t", "t", "outer"),
        ("w(1) = a(i)\nw(2) = i\na(i) = w(1) + w(2)", "w", "show"),
    ],
    ids=["scalar", "through accepted routine", "array"],
)
def test_nest_whose_value_refused_routine_reads_stays_on_host(
    tmp_path, nest, printed, via
):
    source = write_printing_step(nest, printed, via)
    report, _ = prepare_sources(tmp_path, {"m.f90": source}, ("m::step",))
    assert report["selection"]["entries"] == 0
    (rejected,) = report["selection"]["rejected"]
    assert "live after" in rejected["reason"]


def test_loop_variable_that_refused_routine_reads_keeps_its_value(tmp_path):
    source = write_printing_step("a(i) = 2*a(i)", "i")
    report, text = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step",)
    ).select_source("m.f90")
    assert report["selection"]["entries"] == 1

    # The host counts the variable up after the **Entry** has run.
    launch = text.index("fort_device_run(")
    assert re.match(
        r"do i = 1, n\s+end do", text[text.index("do i = 1, n", launch) :]
    )


def test_entry_statement_as_actual_argument_is_refused(tmp_path):
    source = dedent("""\
        module m
          implicit none
          abstract interface
            subroutine op(y)
              real(8), intent(inout) :: y(:)
            end subroutine
          end interface
        contains
          subroutine step(y)
            real(8), intent(inout) :: y(:)
            integer :: i
            do i = 1, size(y)
              y(i) = 2*y(i)
            end do
          end subroutine
          subroutine first(x)
            real(8), intent(inout) :: x(:), y(:)
            x(1) = 1
            return
            entry second(y)
            y(1) = 2
          end subroutine
          subroutine apply(f, y)
            procedure(op) :: f
            real(8), intent(inout) :: y(:)
            call f(y)
          end subroutine
          subroutine run(a)
            real(8), intent(inout) :: a(:)
            call apply(step, a)
            call apply(second, a)
          end subroutine
        end module
        """)
    with pytest.raises(ValueError, match="second"):
        prepare_sources(tmp_path, {"m.f90": source}, ("m::step", "m::apply"))
