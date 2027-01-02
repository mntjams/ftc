"""Fortran declarations shared by lowering and resident preparation."""

from textwrap import dedent, indent

import pytest
from fparser.two.utils import FortranSyntaxError

from compiler.frontend import lower_file
from compiler.frontend.syntax import parse_fortran
from compiler.ir import CompilationError
from compiler.source_analysis.routines import list_routines, read_declarations
from compiler.source_analysis.source_effects import SourceEffects
from compiler.tests.frontend_support import write_module
from compiler.tests.resident_application_support import (
    check_prepared_fortran,
    prepare_sources,
)

pytestmark = pytest.mark.usefixtures("parse_anew")


def prepare_fill(tmp_path, source):
    """Prepare only m::fill and return the report and host sources."""
    return prepare_sources(tmp_path, {"m.f90": source}, ("m::fill",))


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize(
    ("statement", "b_is_contiguous"),
    [
        ("contiguous :: a", False),
        ("contiguous a", False),
        ("contiguous A, b", True),
    ],
)
def test_contiguous_applies_only_to_listed_names(
    tmp_path, statement, b_is_contiguous, before
):
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine fill(a, b)
        {statement if before else ""}
        real, intent(inout) :: a(:), b(:)
        {"" if before else statement}
        integer :: i
        do i = 1, 10
          a(i) = b(i)
        end do
        end subroutine
        subroutine other(a)
        real :: a(:)
        end subroutine
        """),
    )
    routines = SourceEffects([path]).routines
    fill = routines["example::fill"]
    assert not fill.issues
    assert fill.scope.bindings["a"].contiguous
    assert fill.scope.bindings["b"].contiguous is b_is_contiguous
    assert not routines["example::other"].scope.bindings["a"].contiguous
    lower_file(path, "fill")


@pytest.mark.parametrize(
    "spec",
    ["()", "(type)", "(external, type)", "(type, external)", "(external)"],
)
def test_lowering_accepts_implicit_none_lists(tmp_path, spec):
    path = write_module(
        tmp_path,
        dedent(f"""\
        subroutine fill(a)
        implicit none {spec}
        real, intent(out) :: a(:)
        integer :: i
        do i = 1, 10
          a(i) = 1
        end do
        end subroutine
        """),
    )
    lower_file(path, "fill")


@pytest.mark.parametrize(
    "statement",
    [
        "contiguous ::",
        "contiguous :: a,",
        "contiguous :: a(1)",
        "implicit none (type, type)",
        "implicit none (other)",
        "implicit none (external,)",
        "real :: x(..,:)",
        "type(**) :: x",
    ],
)
def test_malformed_statements_fail_parsing(statement):
    source = dedent(f"""\
        subroutine read_values(x)
        {statement}
        end subroutine
        """)
    with pytest.raises(FortranSyntaxError):
        parse_fortran(source)


@pytest.mark.parametrize(
    "expression",
    [
        "values(i)",
        dedent("""\
            val&
            &ues(i)"""),
        "values(i) + obj%w",
        dedent("""\
            values(i) + &
            obj%w"""),
    ],
)
def test_unrelated_continuation_keeps_entry(tmp_path, expression):
    expression = indent(expression, " " * 14).lstrip()
    source = dedent(f"""\
        module m
        implicit none
        type p
          real :: w
        end type
        contains
        subroutine fill(a, values, obj)
          real, intent(inout) :: a(:)
          real, intent(in) :: values(:)
          type(p), intent(in) :: obj
          integer :: i
          do i = 1, 10
            associate (w => a)
              w(i) = {expression}
            end associate
          end do
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    check_prepared_fortran(tmp_path, prepared)


def test_unused_associate_labels_keep_entry(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(a)
          real :: a(:)
          integer :: i
        10 associate (v => a)
          do i = 1, 10
            v(i) = v(i) + 1
          end do
        20 end associate
        end subroutine
        end module
        """)
    prepared, _ = prepare_fill(tmp_path, source)
    assert prepared["selection"]["entries"] == 1
    check_prepared_fortran(tmp_path, prepared)


def test_separate_attributes_after_statement_function():
    tree = parse_fortran(
        dedent("""\
        subroutine fill(a, b)
        real :: a(:), b
        real twice, z
        twice(z) = 2*z
        contiguous :: a
        dimension b(3)
        end subroutine
        """)
    )
    (routine,) = list_routines(tree)
    declared = read_declarations(routine.node)
    assert declared["a"].attributes == "contiguous"
    assert declared["a"].rank == 1
    assert declared["b"].attributes == ""


def test_contiguous_statement_allows_inlining(tmp_path):
    source = dedent("""\
        module m
        implicit none
        contains
        subroutine fill(a)
          real, intent(inout) :: a(:)
          contiguous :: a
          integer :: i
          do i = 1, 10
            a(i) = a(i) + 1
          end do
        end subroutine
        subroutine step(values)
          real, contiguous, intent(inout) :: values(:)
          call fill(values)
        end subroutine
        end module
        """)
    prepared, _ = prepare_sources(
        tmp_path, {"m.f90": source}, ("m::step",), inline=("m::fill",)
    )
    assert prepared["selection"]["entries"] == 1


@pytest.mark.parametrize(
    ("attribute", "statement"),
    [(", contiguous", ""), ("", "contiguous :: x")],
)
@pytest.mark.parametrize(
    ("shape", "error"),
    [
        ("", "CONTIGUOUS requires an array"),
        (
            "dimension x(:)",
            "unsupported specification statement Dimension_Stmt",
        ),
        ("target x(:)", "unsupported specification statement Target_Stmt"),
        ("pointer x(:)", "unsupported specification statement Pointer_Stmt"),
    ],
)
def test_lowering_checks_contiguous_shape(
    tmp_path, attribute, statement, shape, error
):
    routine = dedent(f"""\
        subroutine fill(x)
        real{attribute} :: x
        {shape}
        {statement}
        end subroutine
        """)
    with pytest.raises(CompilationError, match=error):
        lower_file(write_module(tmp_path, routine), "fill")
