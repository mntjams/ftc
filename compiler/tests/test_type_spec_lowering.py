"""
Lowering transforms Fortran types into their compiler representations.
This happens in several places:
    1. Variable declaration
    integer :: x

    2. Function return type
    real(8) function foo(i)
        ...
    end function foo

    3. Array constructor type
    a(1:2) = [real(4) :: 1, 2]

We test both success and failure of these transformations.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.analysis.semantics import expression_type
from compiler.frontend import lower_file
from compiler.ir import (
    Assignment,
    CompilationError,
    FunctionIR,
    ScalarType,
    format_ir,
)
from compiler.tests.test_frontend import source_file


@dataclass(frozen=True)
class Rejected:
    """The compiler rejects the type with this error message."""

    message: str


INTEGER, LOGICAL, REAL32, REAL = (
    ScalarType.INTEGER,
    ScalarType.LOGICAL,
    ScalarType.REAL32,
    ScalarType.REAL,
)

# Raised by `convert_declared_type_spec`, which reads the type spec of a
# declaration.
NOT_A_DECLARATION_TYPE = Rejected(
    "only default INTEGER, LOGICAL, and REAL kinds 4 and 8 are supported"
)
# Raised by `build_result_declaration`, which builds a function's result
# declaration from the type spec in its header.
NOT_A_RESULT_TYPE = Rejected("unsupported function result type")
# Raised by `array_constructor`.
NOT_A_CONSTRUCTOR_TYPE = Rejected(
    "array constructors require a supported numeric type"
)
# Raised by `_KindScope.real_type`, which all three places use for the kind
# of a REAL.
NOT_A_REAL_KIND = Rejected(
    "unsupported REAL kind 16; supported kinds are 4 and 8"
)


class Row(NamedTuple):
    """
    A Fortran type spec, and what each place gives for it:
    a scalar type, or a rejection.
    """

    type_spec: str
    declaration: ScalarType | Rejected
    function_result: ScalarType | Rejected
    array_constructor: ScalarType | Rejected


# `source_file` puts every test's routines in a module that declares
# `integer, parameter :: knd = kind(1.0d0)`.
# `1.0d0` is a double precision literal, whose kind is 8,
# so there `real(knd)` means `real(8)`.
TYPES = [
    Row("integer", INTEGER, INTEGER, INTEGER),
    Row(
        "integer(8)",
        NOT_A_DECLARATION_TYPE,
        NOT_A_RESULT_TYPE,
        NOT_A_CONSTRUCTOR_TYPE,
    ),
    Row("logical", LOGICAL, LOGICAL, NOT_A_CONSTRUCTOR_TYPE),
    Row(
        "logical(4)",
        NOT_A_DECLARATION_TYPE,
        NOT_A_RESULT_TYPE,
        NOT_A_CONSTRUCTOR_TYPE,
    ),
    Row("real", REAL32, REAL32, REAL32),
    Row("real(4)", REAL32, REAL32, REAL32),
    Row("real(8)", REAL, REAL, REAL),
    Row("real(kind=8)", REAL, REAL, REAL),
    Row("real(knd)", REAL, REAL, REAL),
    Row("real*8", REAL, REAL, REAL),
    Row("double precision", REAL, REAL, REAL),
    Row(
        "complex",
        NOT_A_DECLARATION_TYPE,
        NOT_A_RESULT_TYPE,
        NOT_A_CONSTRUCTOR_TYPE,
    ),
    Row("real(16)", NOT_A_REAL_KIND, NOT_A_REAL_KIND, NOT_A_REAL_KIND),
    # A derived type, which the module never defines: each place rejects it
    # before it reads the type. A function header rejects it even earlier, as
    # a word it does not allow before FUNCTION.
    Row(
        "type(pair)",
        Rejected("only INTEGER, LOGICAL, and REAL declarations are supported"),
        Rejected("unsupported subroutine prefix PURE TYPE(pair)"),
        NOT_A_CONSTRUCTOR_TYPE,
    ),
]


class Source(NamedTuple):
    """Tested Fortran source code."""

    # There may be multiple routines in the source
    routines: str
    # The line that writes the type; an error about the type points to it.
    type_line: str


def write_declaration_source(type_spec: str) -> Source:
    """
    Write an entry routine that declares a local scalar of type `type_spec`.

    For `real(8)`:

    subroutine entry(a)
        real(8), intent(out) :: a(:)
        real(8) :: x
        a(1) = 1
    end subroutine entry
    """
    type_line = f"{type_spec} :: x"
    routines = dedent(f"""\
        subroutine entry(a)
        real(8), intent(out) :: a(:)
        {type_line}
        a(1) = 1
        end subroutine entry
        """)

    return Source(routines, type_line)


def write_function_result_source(type_spec: str) -> Source:
    """
    Write a helper function with `type_spec` return type and
    an entry routine calling the helper.

    We need an entry routine because lowering reads a helper only
    when it inlines a call to it.

    For `real(8)`:

    pure real(8) function f(i)
        integer, intent(in) :: i
        f = 1
    end function f
    subroutine entry(a)
        real(8), intent(out) :: a(:)
        logical :: flag
        a(1) = f(1)
    end subroutine entry
    """
    header = f"pure {type_spec} function f(i)"
    # Lowering rejects assigning a number to a LOGICAL or a LOGICAL to a number,
    # so a LOGICAL `f` is set to `.true.` and its result goes to `flag`.
    logical = type_spec.startswith("logical")
    value, target = (".true.", "flag") if logical else ("1", "a(1)")

    routines = dedent(f"""\
        {header}
        integer, intent(in) :: i
        f = {value}
        end function f
        subroutine entry(a)
        real(8), intent(out) :: a(:)
        logical :: flag
        {target} = f(1)
        end subroutine entry
        """)

    return Source(routines, header)


def write_array_constructor_source(type_spec: str) -> Source:
    """
    Write an entry routine that assigns a two-element array
    constructed with `type_spec` array constructor.

    For `real(4)`:

    subroutine entry(a)
        real(8), intent(out) :: a(:)
        a(1:2) = [real(4) :: 1, 2]
    end subroutine entry
    """
    # Fortran names a derived type in a constructor as `[pair :: ...]`,
    # without TYPE( ).
    constructor_type_spec = (
        type_spec.removeprefix("type(").removesuffix(")")
        if type_spec.startswith("type(")
        else type_spec
    )

    # The elements must not already have the constructor's type. Otherwise the
    # row passes even when lowering ignores the type the constructor names.
    # Therefore we assign real values if the `type_spec` is integer.
    elements = "1.5, 2.5" if type_spec.startswith("integer") else "1, 2"
    type_line = f"a(1:2) = [{constructor_type_spec} :: {elements}]"
    routines = dedent(f"""\
        subroutine entry(a)
        real(8), intent(out) :: a(:)
        {type_line}
        end subroutine entry
        """)

    return Source(routines, type_line)


def find_symbol_type(function: FunctionIR, name: str) -> ScalarType:
    """Find the scalar type of the symbol `name` in the lowered entry.

    For example, if the entry declares `real(8) :: x`, the type of `x` is REAL.
    """
    return next(
        symbol.dtype for symbol in function.symbols if symbol.name == name
    )


def find_first_assigned_value_type(function: FunctionIR) -> ScalarType:
    """
    Find the scalar type of the value the entry's first statement assigns.

    For an array constructor, that is the type the constructor gives its
    elements.
    """
    first = function.body.statements[0]
    # If lowering no longer starts with the first element's assignment,
    # fail with the lowered entry to look at.
    assert isinstance(first, Assignment), format_ir(function)
    return expression_type(first.value, first.location)


@dataclass(frozen=True)
class Place:
    """One place where lowering reads a type."""

    # E.g. "declaration".
    name: str

    # Reads, from a row of TYPES, the result expected in this place.
    get_expected: Callable[[Row], ScalarType | Rejected]

    # Writes Fortran that uses a type spec in this place.
    write_source: Callable[[str], Source]

    # Finds, in the lowered entry, the scalar type that this place gave.
    find_scalar_type: Callable[[FunctionIR], ScalarType]

    def __str__(self) -> str:
        return self.name


DECLARATION = Place(
    name="declaration",
    get_expected=lambda row: row.declaration,
    write_source=write_declaration_source,
    find_scalar_type=lambda function: find_symbol_type(function, "x"),
)
# Lowering inlines `f` into the entry; its result becomes a symbol named `f`.
FUNCTION_RESULT = Place(
    name="function_result",
    get_expected=lambda row: row.function_result,
    write_source=write_function_result_source,
    find_scalar_type=lambda function: find_symbol_type(function, "f"),
)
ARRAY_CONSTRUCTOR = Place(
    name="array_constructor",
    get_expected=lambda row: row.array_constructor,
    write_source=write_array_constructor_source,
    find_scalar_type=find_first_assigned_value_type,
)
PLACES = (DECLARATION, FUNCTION_RESULT, ARRAY_CONSTRUCTOR)


def make_cases_expecting(outcome: type) -> list:
    """
    Make the test cases whose expected result is an instance of `outcome`.

    For `ScalarType`, one case is `real(8)` in a declaration, which expects
    REAL.
    Its id is `declaration-real(8)`.
    """
    return [
        pytest.param(
            place,
            row.type_spec,
            place.get_expected(row),
            id=f"{place}-{row.type_spec}",
        )
        for row in TYPES
        for place in PLACES
        if isinstance(place.get_expected(row), outcome)
    ]


@pytest.mark.parametrize(
    ("place", "type_spec", "expected"), make_cases_expecting(ScalarType)
)
def test_accepted_type_gives_expected_scalar_type(
    tmp_path: Path, place: Place, type_spec: str, expected: ScalarType
) -> None:
    source = place.write_source(type_spec)
    assert (
        place.find_scalar_type(
            lower_file(source_file(tmp_path, source.routines), "entry")
        )
        is expected
    )


@pytest.mark.parametrize(
    ("place", "type_spec", "expected"),
    [
        # Unpacks rejected combinations
        *make_cases_expecting(Rejected),
        # Add another param:
        # A function header with no type,
        # and no declaration of the result in the body
        pytest.param(
            FUNCTION_RESULT,
            "",
            Rejected("function result requires an explicit scalar declaration"),
            id="function_result-untyped",
        ),
    ],
)
def test_rejected_type_raises_expected_message(
    tmp_path: Path, place: Place, type_spec: str, expected: Rejected
) -> None:
    source = place.write_source(type_spec)
    path = source_file(tmp_path, source.routines)
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")
    assert failure.value.message == expected.message
    assert failure.value.location is not None
    assert (
        failure.value.location.line
        == path.read_text().splitlines().index(source.type_line) + 1
    )
