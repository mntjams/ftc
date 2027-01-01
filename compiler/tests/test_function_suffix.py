import re
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest
from fparser.two.Fortran2003 import (
    Derived_Type_Stmt,
    Function_Stmt,
    Function_Subprogram,
    Module,
    Subroutine_Stmt,
)
from fparser.two.utils import walk

from compiler.frontend import lower_file
from compiler.frontend.syntax import (
    HeaderBinding,
    get_extended_type,
    get_header_binding,
    get_module_name,
    get_result_name,
    get_routine_name,
    kind_of,
    list_prefix_specs,
    parse_fortran,
    require_part,
)
from compiler.ir import CompilationError
from compiler.resident.helpers import prepare_helpers
from compiler.resident.reductions import lower_reductions
from compiler.scopes.regions import extract_entry_nests
from compiler.scopes.resident_facts import ExportFacts
from compiler.source_analysis.routines import collect_escaping_names
from compiler.source_analysis.source_effects import SourceEffects

pytestmark = pytest.mark.usefixtures("parse_anew")


class FunctionSuffix(NamedTuple):
    """A **Function suffix** of `f`, and `f`'s result name with it."""

    # Empty for no suffix.
    text: str

    result_name: str

    def get_result_name_in(self, function_name: str) -> str:
        """
        Get result name in `function_name`, a copy of `f`.

        Without a RESULT clause: `function_name`. With `result(r)`: `r`.
        """
        return function_name if self.result_name == "f" else self.result_name


# Suffixes with a BIND clause and no RESULT clause.
BIND_ALONE = (
    FunctionSuffix("bind(c)", "f"),
    FunctionSuffix("bind(c, name='x')", "f"),
    # Sources going past parsing declare `label` as a **Named constant**.
    FunctionSuffix("bind(c, name=label)", "f"),
)

SUFFIXES = (
    FunctionSuffix("", "f"),
    FunctionSuffix("result(r)", "r"),
    FunctionSuffix("result(r) bind(c)", "r"),
    FunctionSuffix("bind(c) result(r)", "r"),
    *BIND_ALONE,
)

each_suffix = pytest.mark.parametrize(
    "suffix", SUFFIXES, ids=lambda suffix: suffix.text or "no suffix"
)

each_bind = pytest.mark.parametrize(
    "suffix",
    [suffix for suffix in SUFFIXES if "bind" in suffix.text],
    ids=lambda suffix: suffix.text,
)

each_bind_alone = pytest.mark.parametrize(
    "suffix", BIND_ALONE, ids=lambda suffix: suffix.text
)


@each_suffix
def test_header_gives_result_name(
    suffix: FunctionSuffix,
) -> None:
    tree = parse_fortran(
        dedent(f"""\
            REAL(8) FUNCTION F(I) {suffix.text.upper()}
            END FUNCTION
            """)
    )
    (statement,) = walk(tree, Function_Stmt)
    assert get_result_name(statement) == suffix.result_name


class BindingCase(NamedTuple):
    """Routine suffix, and what `get_header_binding` returns for its header."""

    # Empty for no suffix.
    suffix: str

    has_binding: bool

    # Expected text of `HeaderBinding.name`, or None without a C name.
    name_text: str | None = None

    # Expected syntax class of `HeaderBinding.name`, or None without a C name.
    name_kind: str | None = None

    # Routine keyword: "function" or "subroutine".
    keyword: str = "function"


BINDING_CASES = (
    pytest.param(
        BindingCase(
            dedent("""\
                &
                & result(r) &
                & bind(c, &
                & name='x')"""),
            True,
            "'x'",
            "Char_Literal_Constant",
        ),
        id="header_gives_binding_across_continuation_lines",
    ),
    BindingCase("", False),
    BindingCase("result(r)", False),
    BindingCase("", False, keyword="subroutine"),
    BindingCase("bind(c)", True),
    BindingCase("bind(c)", True, keyword="subroutine"),
    BindingCase("bind(c, name='x')", True, "'x'", "Char_Literal_Constant"),
    BindingCase('BIND(C,NAME="x")', True, '"x"', "Char_Literal_Constant"),
    BindingCase("bind(c, name=label)", True, "label", "Name"),
    BindingCase(
        "result(r) bind(c, name='x')", True, "'x'", "Char_Literal_Constant"
    ),
    BindingCase(
        "bind(c, name='x') result(r)", True, "'x'", "Char_Literal_Constant"
    ),
    BindingCase(
        "bind(c, name='x')",
        True,
        "'x'",
        "Char_Literal_Constant",
        keyword="subroutine",
    ),
)


@pytest.mark.parametrize(
    "case",
    BINDING_CASES,
    ids=lambda case: f"{case.keyword} {case.suffix or 'no suffix'}",
)
def test_header_gives_binding(case: BindingCase) -> None:
    tree = parse_fortran(
        dedent("""\
            {keyword} f(i) {suffix}
            end {keyword}
            """).format(keyword=case.keyword, suffix=case.suffix)
    )
    (statement,) = walk(tree, (Function_Stmt, Subroutine_Stmt))
    binding = get_header_binding(statement)
    if not case.has_binding:
        assert binding is None
        return

    assert isinstance(binding, HeaderBinding)
    if case.name_text is None:
        assert binding.name is None
    else:
        assert binding.name is not None
        assert str(binding.name) == case.name_text
        assert kind_of(binding.name) == case.name_kind


def test_name_getters_keep_written_case_when_asked() -> None:
    tree = parse_fortran(
        dedent("""\
            module FlowStep
            contains
            subroutine ScaleGrid(x)
                real(8), intent(inout) :: x(:)
            end subroutine
            end module
            """)
    )
    (module,) = walk(tree, Module)
    (statement,) = walk(tree, Subroutine_Stmt)
    assert get_module_name(module) == "flowstep"
    assert get_module_name(module, lower=False) == "FlowStep"
    assert get_routine_name(statement) == "scalegrid"
    assert get_routine_name(statement, lower=False) == "ScaleGrid"


def write_example_module(routines: str, *, specification: str = "") -> str:
    """Wrap routines in a module that defines the C binding label."""
    return dedent("""\
        module example
        character(*), parameter :: label = 'x'
        {specification}contains
        {routines}
        end module
        """).format(specification=specification, routines=routines.rstrip())


def write_called_function(tmp_path: Path, suffix: FunctionSuffix) -> Path:
    path = tmp_path / "example.f90"
    path.write_text(
        write_example_module(
            dedent(f"""\
                subroutine entry(a)
                    real(8), intent(out) :: a(:)
                    call middle(a)
                end subroutine
                subroutine middle(a)
                    real(8), intent(out) :: a(:)
                    a(1) = f(1)
                end subroutine
                subroutine alone(a)
                    real(8), intent(out) :: a(:)
                    a(1) = 1
                end subroutine
                pure real(8) function f(i) {suffix.text}
                    integer, intent(in) :: i
                    {suffix.result_name} = i
                end function
                """)
        )
    )
    return path


@each_bind
def test_lowering_rejects_helper_with_bind(
    tmp_path: Path, suffix: FunctionSuffix
) -> None:
    path = write_called_function(tmp_path, suffix)
    with pytest.raises(CompilationError) as failure:
        lower_file(path, "entry")

    # Line 16: header of `f`.
    assert str(failure.value) == (
        f"{path}:16 (inlined through entry at {path}:6 -> middle"
        f" -> middle at {path}:10 -> f):"
        " BIND function suffixes are unsupported"
    )


@each_bind
def test_lowering_ignores_uncalled_helper_with_bind(
    tmp_path: Path, suffix: FunctionSuffix
) -> None:
    path = write_called_function(tmp_path, suffix)
    assert lower_file(path, "alone").name == "alone"


def analyze_loop_setting_result(
    tmp_path: Path, suffix: FunctionSuffix
) -> SourceEffects:
    path = tmp_path / "example.f90"
    path.write_text(
        write_example_module(
            dedent(f"""\
                real(8) function f(a) {suffix.text}
                    real(8), intent(inout) :: a(:)
                    integer :: k
                    do k = 1, size(a)
                        {suffix.result_name} = a(k)
                        a(k) = 2
                    end do
                end function
                """)
        )
    )
    return SourceEffects([path])


@each_suffix
def test_header_declares_result(tmp_path: Path, suffix: FunctionSuffix) -> None:
    analysis = analyze_loop_setting_result(tmp_path, suffix)

    bindings = analysis.numerical_helpers["example::f"].scope.bindings
    assert bindings.keys() == {"a", "k", suffix.result_name}

    result = bindings[suffix.result_name]
    assert (result.root, result.dtype, result.kind, result.rank) == (
        f"example::f::{suffix.result_name}",
        "real",
        8,
        0,
    )


@each_suffix
def test_loop_setting_result_cannot_become_entry(
    tmp_path: Path, suffix: FunctionSuffix
) -> None:
    # `extract_entry_nests` makes an entry from a selected routine's loops,
    # here `f`.
    # The entry does not pass back scalars, such as `f`'s result.
    # So the loop must be rejected, or `f`'s caller would get a wrong value.
    analysis = analyze_loop_setting_result(tmp_path, suffix)
    function = analysis.numerical_helpers["example::f"]
    assert function.execution is not None
    loop = require_part(function.execution, "Block_Nonlabel_Do_Construct")

    with pytest.raises(
        CompilationError,
        match="loop-written scalar is live after the entry nests",
    ):
        extract_entry_nests(
            analysis,
            function,
            (loop,),
            scopes=ExportFacts(analysis).get_routine_scopes(function),
        )


@each_suffix
def test_embedded_helper_assigns_to_own_result(
    tmp_path: Path, suffix: FunctionSuffix
) -> None:
    path = tmp_path / "example.f90"

    # `extract_entry_nests` makes an entry from the loop in selected routine
    # `fill`.
    # The entry gets `fort_helper_0`, an embedded helper copied from `f`.
    # Without a RESULT clause, `f = i` must become `fort_helper_0 = i`.
    path.write_text(
        write_example_module(
            dedent(f"""\
                subroutine fill(a)
                    real(8), intent(inout) :: a(:)
                    integer :: k
                    do k = 1, size(a)
                        a(k) = f(k)
                    end do
                end subroutine
                pure real(8) function f(i) {suffix.text}
                    integer, intent(in) :: i
                    {suffix.result_name} = i
                end function
                """)
        )
    )
    analysis = SourceEffects([path])
    routine = analysis.routines["example::fill"]
    assert routine.execution is not None
    loop = require_part(routine.execution, "Block_Nonlabel_Do_Construct")
    source = extract_entry_nests(
        analysis,
        routine,
        (loop,),
        scopes=ExportFacts(analysis).get_routine_scopes(routine),
    ).source

    result_name = suffix.get_result_name_in("fort_helper_0")
    copy = source[source.index("FUNCTION fort_helper_0") :]
    assert f"\n{result_name} = i\n" in copy


@each_suffix
def test_result_leaves_function_by_own_name(
    suffix: FunctionSuffix,
) -> None:
    tree = parse_fortran(
        dedent(f"""\
            real(8) function f(i) {suffix.text}
                integer, intent(in) :: i
                {suffix.result_name} = i
            end function
            """)
    )
    (function,) = walk(tree, Function_Subprogram)
    assert collect_escaping_names(function) == {"i", suffix.result_name}


def write_sum_into_result(suffix: FunctionSuffix) -> str:
    return write_example_module(
        dedent(f"""\
            real(8) function f() {suffix.text}
                integer :: q
                {suffix.result_name} = 0
                !$fort reduction(+: {suffix.result_name})
                do q = 1, size(mass)
                    {suffix.result_name} = {suffix.result_name} + mass(q)
                end do
            end function
            """),
        specification="real(8), allocatable :: mass(:)\n",
    )


@each_bind_alone
def test_sum_into_result_is_rewritten_as_without_bind(
    suffix: FunctionSuffix,
) -> None:
    expected, (expected_record,) = lower_reductions(
        write_sum_into_result(FunctionSuffix("", "f")), ["example::f"]
    )

    # Loop was rewritten: otherwise the record would hold a reason.
    assert "variables" in expected_record
    assert expected_record["variables"] == ["f"]

    text, (record,) = lower_reductions(
        write_sum_into_result(suffix), ["example::f"]
    )
    assert record == expected_record
    assert text == expected.replace(
        "real(8) function f() \n",
        f"real(8) function f() {suffix.text}\n",
    )


@each_suffix
def test_pruned_copy_assigns_to_own_result(
    suffix: FunctionSuffix,
) -> None:
    # Selected routine `fill` calls `f` without its optional `factor`.
    # For that call, `prepare_helpers` writes `f_fort_1`, a pruned copy of `f`
    # without `factor`.
    source = write_example_module(
        dedent(f"""\
            subroutine fill(a)
                real(8), intent(inout) :: a(:)
                integer :: k
                do k = 1, size(a)
                    a(k) = f(a(k))
                end do
            end subroutine
            pure real(8) function f(x, factor) {suffix.text}
                real(8), intent(in) :: x
                real(8), intent(in), optional :: factor
                {suffix.result_name} = x
                if (present(factor)) {suffix.result_name} = factor * x
            end function
            """)
    )
    text, (record,) = prepare_helpers(source, ["example::fill"])
    assert "version" in record
    assert record["version"] == "f_fort_1"

    result_name = suffix.get_result_name_in("f_fort_1")

    # `present(factor)` line is gone, since `factor` is never passed.
    # The copy keeps a RESULT clause, and leaves the BIND clause to `f` for its
    # C callers.
    header = re.sub(
        r" bind\([^)]*\)", "", f"function f_fort_1(x) {suffix.text}"
    )
    pruned_copy = dedent(f"""\
        pure real(8) {header}
            real(8), intent(in) :: x
            {result_name} = x
        end function
        """)
    assert pruned_copy in text


@pytest.mark.parametrize(
    ("prefix", "specs"),
    [
        ("", set()),
        ("pure", {"pure"}),
        ("PURE Elemental", {"pure", "elemental"}),
        ("recursive integer", {"recursive", "integer"}),
    ],
)
def test_header_lists_prefix_specs(prefix: str, specs: set[str]) -> None:
    tree = parse_fortran(f"{prefix} function f(i)\nend function\n")
    (statement,) = walk(tree, Function_Stmt)
    assert list_prefix_specs(statement) == specs


@pytest.mark.parametrize(
    ("attributes", "extended"),
    [
        ("", None),
        (", public", None),
        (", public, EXTENDS ( Base )", "base"),
        (", extends(base), abstract", "base"),
    ],
)
def test_type_statement_gives_extended_type(
    attributes: str, extended: str | None
) -> None:
    tree = parse_fortran(
        dedent(f"""\
            module shapes
            type :: base
            end type
            type{attributes} :: point
            end type
            end module
            """)
    )
    statement = walk(tree, Derived_Type_Stmt)[-1]
    assert get_extended_type(statement) == extended
